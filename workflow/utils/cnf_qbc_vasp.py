"""VASP-only labels for CNF-QBC: frozen inputs, single points, durable commits.

VASP runs sequentially on the main allocation's GPU in a disposable shell.
The immutable geometry pool contains NaN labels; only verified DFT results can
populate the in-memory training pool. No teacher-label fallback or cross-run cache.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET

import numpy as np

from workflow.utils.cnf_qbc_common import (
    atomic_json, atomic_npz, load_npz, pool_atoms, read_json, sha256, thread_env,
)

INPUTS = ("POSCAR", "INCAR", "KPOINTS", "POTCAR")
RUNNER = Path(__file__).with_suffix(".sh")
ENERGY_CONVENTION = "VASP_TOTEN_force_consistent"
# Numerical solver fallbacks only. EDIFF and every physical setting stay frozen.
# Almost-linear mixing for magnetic clusters: https://vasp.at/wiki/AMIX_MAG
SCF_RETRY_POLICY = (
    {},
    {"ALGO": "Normal", "NELM": "400", "AMIX": "0.2", "BMIX": "0.0001",
     "AMIX_MAG": "0.8", "BMIX_MAG": "0.0001"},
    {"ALGO": "Normal", "NELM": "600", "AMIX": "0.1", "BMIX": "0.0001",
     "AMIX_MAG": "0.4", "BMIX_MAG": "0.0001"},
)


def incar_values(text):
    values = {}
    for line in text.splitlines():
        for assignment in re.split(r"[#!]", line, maxsplit=1)[0].split(";"):
            if not assignment.strip():
                continue
            key, separator, value = assignment.partition("=")
            key = key.strip().upper()
            if not separator or not value.strip() or key in values:
                raise ValueError(f"Invalid or duplicate INCAR assignment: {assignment}")
            values[key] = value.strip()
    return values


def potcar_species(path):
    text = Path(path).read_text()
    species = re.findall(r"TITEL\s*=\s*\S+\s+([A-Z][a-z]?)(?:_\S+)?\s", text)
    if not species or len(set(species)) != len(species):
        raise ValueError("POTCAR must contain one potential per species in POSCAR order")
    if text.count("End of Dataset") != len(species):
        raise ValueError("Incomplete or inconsistent concatenated POTCAR")
    return species


def input_protocol(config):
    if config.get("label_backend", "vasp") == "vasp_two_step":
        from workflow.utils.vasp_two_step import input_protocol as two_step_protocol
        return two_step_protocol(config)
    settings = config["vasp"]
    if not settings["module"] or not re.fullmatch(r"[\w./+\-]+", settings["module"]):
        raise ValueError("An explicit vasp.module is required")
    if settings["binary"] not in ("vasp_gam", "vasp_std"):
        raise ValueError("Use vasp_gam or vasp_std (collinear, fixed-geometry single points)")
    if settings["dipol_mode"] not in ("geometry_center", "incar"):
        raise ValueError("vasp.dipol_mode must be geometry_center or incar")
    values = incar_values(Path(settings["incar"]).read_text())
    for key, expected in {"NSW": 0, "IBRION": -1, "ISTART": 0, "ICHARG": 2, "ISIF": 2}.items():
        if int(values.get(key, "999")) != expected:
            raise ValueError(f"VASP single-point labeling requires explicit {key}={expected}")
    if int(values.get("ISPIN", "1")) not in (1, 2):
        raise ValueError("Unsupported ISPIN")
    for key in ("LSORBIT", "LNONCOLLINEAR"):
        if values.get(key, "F").upper() not in ("F", ".FALSE.", "FALSE"):
            raise ValueError("Noncollinear/SOC labeling is not implemented")
    for key in ("ENCUT", "EDIFF", "NELM"):
        if key not in values or float(values[key]) <= 0:
            raise ValueError(f"An explicit positive {key} is required")
    if settings["binary"] == "vasp_gam":
        kpoints = Path(settings["kpoints"]).read_text().splitlines()
        if (len(kpoints) < 5 or kpoints[1].strip() != "0"
                or not kpoints[2].strip().lower().startswith("g")
                or kpoints[3].split() != ["1", "1", "1"]
                or [float(x) for x in kpoints[4].split()] != [0., 0., 0.]):
            raise ValueError("vasp_gam requires an explicit Gamma-only 1x1x1 KPOINTS")
    return {"input_sha256": {name.upper(): sha256(settings[name]) for name in ("incar", "kpoints", "potcar")},
            "potcar_species": potcar_species(settings["potcar"]),
            "module": settings["module"], "binary": settings["binary"],
            "dipol_mode": settings["dipol_mode"], "incar": values,
            "energy_convention": ENERGY_CONVENTION}


def snapshot_inputs(config, protocol):
    if config.get("label_backend", "vasp") == "vasp_two_step":
        from workflow.utils.vasp_two_step import snapshot_inputs as two_step_snapshot
        return two_step_snapshot(config, protocol)
    if input_protocol(config) != protocol["vasp"]:
        raise ValueError("Configured VASP inputs changed after protocol creation")
    root = Path(config["workdir"]) / "vasp_inputs"
    root.mkdir(parents=True, exist_ok=True)
    for name, checksum in protocol["vasp"]["input_sha256"].items():
        target = root / name
        if not target.exists():
            shutil.copyfile(config["vasp"][name.lower()], target)
        if sha256(target) != checksum:
            raise ValueError(f"Frozen VASP input changed: {target}")
    return root


def geometry_hash(atoms):
    digest = hashlib.sha256()
    for value, dtype in ((atoms.numbers, "<i8"), (atoms.positions, "<f8"),
                         (atoms.cell.array, "<f8"), (atoms.pbc, "u1")):
        digest.update(np.asarray(value, dtype=dtype).tobytes())
    return digest.hexdigest()


def ordered_geometry(atoms, settings, species):
    symbols = atoms.get_chemical_symbols()
    if set(symbols) != set(species):
        raise ValueError("Each structure must contain exactly the species provided in POTCAR")
    order = np.asarray([i for symbol in species for i, current in enumerate(symbols) if current == symbol])
    values = dict(settings)
    if "MAGMOM" in values:
        moments = []
        for item in values["MAGMOM"].split():
            count, separator, value = item.partition("*")
            moments.extend([float(value)] * int(count) if separator else [float(count)])
        if len(moments) != len(atoms) or not np.isfinite(moments).all():
            raise ValueError("INCAR MAGMOM must specify one initial moment per atom")
        values["MAGMOM"] = " ".join(f"{moments[i]:.12g}" for i in order)
    return order, values


def prepare_attempt(config, pool, index, order_number, attempt, protocol, *, scf_retry_level=0):
    from ase.io import read, write

    template = snapshot_inputs(config, protocol)
    atoms = pool_atoms(pool, index, labels=False)
    order, values = ordered_geometry(atoms, protocol["vasp"]["incar"], protocol["vasp"]["potcar_species"])
    if not 0 <= scf_retry_level < len(SCF_RETRY_POLICY):
        raise ValueError("SCF numerical retries exhausted")
    overrides = dict(SCF_RETRY_POLICY[scf_retry_level])
    if overrides:
        overrides["NELM"] = str(max(int(values["NELM"]), int(overrides["NELM"])))
        values.update(overrides)
    if config["vasp"]["dipol_mode"] == "geometry_center":
        values["DIPOL"] = " ".join(f"{v:.12f}" for v in atoms.get_scaled_positions(wrap=False).mean(axis=0))
    values["SYSTEM"] = f"CNF-QBC selection {order_number} pool {index} VASP single point"
    attempt.mkdir(parents=True, exist_ok=False)
    write(attempt / "POSCAR", atoms[order], format="vasp", direct=False, sort=False, vasp5=True)
    (attempt / "INCAR").write_text("\n".join(f"{key} = {value}" for key, value in values.items()) + "\n")
    shutil.copyfile(template / "KPOINTS", attempt / "KPOINTS")
    (attempt / "POTCAR").symlink_to(template / "POTCAR")
    saved = read(attempt / "POSCAR", format="vasp")
    if not np.allclose(saved.positions, atoms.positions[order], rtol=0, atol=1e-12):
        raise ValueError("POSCAR changed input coordinates")
    request = {"pool_index": int(index), "selection_order": order_number,
               "global_frame_index": int(pool["global_frame_index"][index]),
               "geometry_sha256": geometry_hash(atoms), "vasp_atom_order": order.tolist(),
               "protocol_sha256": sha256(Path(config["workdir"]) / "protocol.json"),
               "input_sha256": {name: sha256(attempt / name) for name in INPUTS},
               "scf_retry_level": scf_retry_level, "numerical_overrides": overrides,
               "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
               "prepared_unix": time.time()}
    atomic_json(attempt / "request.json", request)
    return request


def verify_inputs(attempt, request):
    for name, checksum in request["input_sha256"].items():
        if sha256(attempt / name) != checksum:
            raise ValueError(f"VASP calculation input changed: {attempt / name}")


def validate_output(attempt, original, order, binary):
    """Require both complete XML and converged OUTCAR; energy is TOTEN, not ASE's default."""
    from ase.io import read

    if (attempt / "vasp.exitcode").read_text().strip() != "0":
        raise ValueError("VASP returned a nonzero exit status")
    out = (attempt / "OUTCAR").read_text()
    if binary == "vasp_gam" and "gamma-only" not in out.splitlines()[0]:
        raise ValueError("Unexpected VASP binary")
    if "General timing and accounting informations for this job" not in out:
        raise ValueError("Incomplete OUTCAR")
    if out.count("aborting loop because EDIFF is reached") != 1:
        raise ValueError("VASP electronic convergence was not confirmed")
    if "WARNING: Sub-Space-Matrix is not hermitian in DAV" in out:
        raise ValueError("Non-Hermitian DAV subspace warning")
    xml = ET.parse(attempt / "vasprun.xml").getroot()
    calculations = xml.findall("calculation")
    if len(calculations) != 1:
        raise ValueError("VASP did not perform exactly one fixed-geometry single point")
    settings = incar_values((attempt / "INCAR").read_text())
    for key in ("ISPIN", "NSW", "IBRION", "ISIF", "NELM", "ENCUT", "EDIFF", "ISMEAR", "SIGMA",
                "AMIX", "BMIX", "AMIX_MAG", "BMIX_MAG"):
        if key in settings:
            actual = xml.find(f"parameters//i[@name='{key}']")
            if actual is None:
                # VASP 6.5.1 writes ENCUT under <incar>, not <parameters>.
                actual = xml.find(f"incar/i[@name='{key}']")
            if actual is None or not np.isclose(float(actual.text), float(settings[key]), rtol=1e-7, atol=1e-12):
                raise ValueError(f"VASP effective {key} differs from INCAR")
    cutoff = re.search(r"ENCUT\s*=\s*([\d.]+)\s+eV", out)
    if cutoff is None or not np.isclose(float(cutoff[1]), float(settings["ENCUT"]), rtol=0, atol=.051):
        raise ValueError("OUTCAR ENCUT differs from INCAR (allowing its one-decimal print precision)")
    scf_steps = len(calculations[0].findall("scstep"))
    if not 1 <= scf_steps <= int(settings["NELM"]):
        raise ValueError("Invalid number of electronic steps")
    result = read(attempt / "vasprun.xml", format="vasp-xml")
    order = np.asarray(order, dtype=int)
    if (not np.array_equal(result.numbers, original.numbers[order])
            or not np.allclose(result.positions, original.positions[order], rtol=0, atol=2e-6)
            or not np.allclose(result.cell.array, original.cell.array, rtol=0, atol=1e-10)):
        raise ValueError("VASP output geometry does not match the selected pool frame")
    forces = np.empty_like(result.get_forces())
    forces[order] = result.get_forces()  # Map back to ORIGINAL pool atom order.
    stress = result.get_stress(voigt=False)
    energy = float(result.calc.results["free_energy"])
    sigma0 = float(result.calc.results["energy"])
    blocks = re.split(r"POSITION\s+TOTAL-FORCE", out)
    if len(blocks) != 2:
        raise ValueError("Expected exactly one force block")
    totens = re.findall(r"free\s+energy\s+TOTEN\s*=\s*([-+\d.Ee]+)", blocks[1])
    other = re.findall(r"energy\s+without entropy=\s*([-+\d.Ee]+)\s+energy\(sigma->0\)\s*=\s*([-+\d.Ee]+)", blocks[1])
    if (len(totens) != 1 or len(other) != 1 or abs(float(totens[0]) - energy) > 2e-7
            or abs(float(other[0][1]) - sigma0) > 2e-7):
        raise ValueError("OUTCAR/XML energy mismatch")
    without_entropy = float(other[0][0])
    if not all(np.isfinite(value).all() for value in (forces, stress, [energy, sigma0, without_entropy])):
        raise ValueError("Nonfinite VASP labels")
    mags = re.findall(r"mag=\s*([-+\d.Ee]+)", (attempt / "OSZICAR").read_text())
    if int(settings.get("ISPIN", "1")) == 2 and len(mags) != 1:
        raise ValueError("Missing spin-polarized single-point magnetization")
    summary = {"label_source": "VASP", "energy_convention": ENERGY_CONVENTION,
               "energy_TOTEN_eV": energy, "energy_sigma0_eV": sigma0,
               "energy_without_entropy_eV": without_entropy,
               "magnetization_muB": float(mags[0]) if mags else 0.,
               "max_force_eV_A": float(np.linalg.norm(forces, axis=1).max()),
               "electronic_steps": scf_steps, "electronic_converged": True,
               "vasp_version": out.splitlines()[0].strip()}
    arrays = dict(offsets=np.asarray([0, len(original)], dtype=np.int64),
                  pos=original.positions, atomic_numbers=original.numbers, forces=forces,
                  cell=np.asarray([original.cell.array]), pbc=np.asarray([original.pbc]),
                  energy=np.asarray([energy]), stress=np.asarray([stress]),
                  sid=np.asarray([original.info["pool_index"]]),
                  energy_sigma0=np.asarray([sigma0]), energy_without_entropy=np.asarray([without_entropy]))
    return arrays, summary


def labeling_semantics_match(previous, current):
    """Solver retry scheduling does not change a converged label's definition."""
    old = {k: v for k, v in previous["semantics"].items() if k != "vasp_execution"}
    new = {k: v for k, v in current["semantics"].items() if k != "vasp_execution"}
    return (previous["vasp"] == current["vasp"]
            and previous["pool_sha256"] == current["pool_sha256"] and old == new
            and all(previous["config"][key] == current["config"][key]
                    for key in ("vasp", "pool_xyz", "label_source")))


def pending_protocol_matches(config, attempt, request):
    """Only an explicitly hash-bound recovery ledger may migrate a failed attempt."""
    root = Path(config["workdir"])
    current_hash = sha256(root / "protocol.json")
    if request["protocol_sha256"] == current_hash:
        return True
    path = root / "vasp_pending_protocol_history.json"
    if not path.exists():
        return False
    ledger = read_json(path)
    if ledger.get("version") != 1 or ledger.get("active_protocol_sha256") != current_hash:
        raise ValueError("Pending VASP recovery ledger does not match the active protocol")
    identity = dict(attempt=str(attempt.relative_to(root)), request_sha256=sha256(attempt / "request.json"))
    for entry in ledger["entries"]:
        if entry["protocol_sha256"] != request["protocol_sha256"] or identity not in entry["attempts"]:
            continue
        previous = (root / entry["protocol_path"]).resolve()
        if not previous.is_relative_to(root.resolve()) or sha256(previous) != entry["protocol_sha256"]:
            raise ValueError("Pending VASP historical protocol checksum mismatch")
        if not labeling_semantics_match(read_json(previous), read_json(root / "protocol.json")):
            raise ValueError("Pending VASP labeling semantics changed")
        return True
    return False


def completed_label_protocol_matches(config, request, completed):
    """Accept only explicitly migrated completed labels with unchanged DFT inputs.

    A CNF loss change does not invalidate already converged VASP labels. Keep
    their original requests immutable and require a hash-bound migration ledger
    scoped to the exact completed labels; pending calculations remain strict.
    """
    root = Path(config["workdir"])
    current_hash = sha256(root / "protocol.json")
    if request["protocol_sha256"] == current_hash:
        return True
    ledger_path = root / "vasp_label_protocol_history.json"
    if not ledger_path.exists():
        return False
    ledger = read_json(ledger_path)
    if ledger.get("version") != 1 or ledger.get("active_protocol_sha256") != current_hash:
        raise ValueError("VASP label migration ledger does not match the active protocol")
    current = read_json(root / "protocol.json")
    identity = {key: completed[key] for key in
                ("pool_index", "selection_order", "request_sha256", "label_sha256")}
    for entry in ledger["entries"]:
        if entry["protocol_sha256"] != request["protocol_sha256"]:
            continue
        previous_path = (root / entry["protocol_path"]).resolve()
        if not previous_path.is_relative_to(root.resolve()):
            raise ValueError("Historical VASP protocol must be inside this run")
        if sha256(previous_path) != entry["protocol_sha256"]:
            raise ValueError("Historical VASP protocol checksum mismatch")
        previous = read_json(previous_path)
        if not labeling_semantics_match(previous, current):
            raise ValueError("VASP labeling semantics changed across protocol migration")
        return identity in entry["labels"]
    return False


def load_label(config, pool, index, order_number):
    directory = Path(config["workdir"]) / "vasp" / f"{index:06d}"
    completed = read_json(directory / "completed.json")
    attempt = directory / completed["attempt"]
    request = read_json(attempt / "request.json")
    original = pool_atoms(pool, index, labels=False)
    if (request["pool_index"] != index or request["selection_order"] != order_number
            or request["geometry_sha256"] != geometry_hash(original)
            or not completed_label_protocol_matches(config, request, completed)
            or completed["request_sha256"] != sha256(attempt / "request.json")
            or completed["label_source"] != "VASP" or not completed["electronic_converged"]
            or completed["energy_convention"] != ENERGY_CONVENTION):
        raise ValueError("Cached VASP label provenance differs from the requested selection")
    verify_inputs(attempt, request)
    for name, checksum in completed["output_sha256"].items():
        if sha256(attempt / name) != checksum:
            raise ValueError(f"Validated VASP output was modified: {attempt / name}")
    label_path = directory / "label.npz"
    if sha256(label_path) != completed["label_sha256"]:
        raise ValueError("Validated VASP label.npz was modified")
    label = load_npz(label_path)
    if (not np.array_equal(label["pos"], original.positions)
            or not np.array_equal(label["atomic_numbers"], original.numbers)
            or label["sid"].tolist() != [index]):
        raise ValueError("Packed VASP label geometry/index mismatch")
    if "label_source" not in pool:
        pool["label_source"] = np.full(len(pool["energy"]), "", dtype="U4")
        pool["energy_sigma0"] = np.full(len(pool["energy"]), np.nan)
        pool["energy_without_entropy"] = np.full(len(pool["energy"]), np.nan)
    first, last = pool["offsets"][index:index + 2]
    pool["forces"][first:last] = label["forces"]
    for key in ("energy", "stress", "energy_sigma0", "energy_without_entropy"):
        pool[key][index] = label[key][0]
    pool["label_source"][index] = "VASP"
    pool_atoms(pool, index, labels=True)  # Fail closed on nonfinite supervision.
    return completed


def scf_exhausted(attempt):
    """Retry only a complete, successful VASP execution that exhausted NELM.

    Missing/truncated output, process errors and corrupt inputs are not evidence
    of slow SCF convergence, and must never trigger automatic numerical retries.
    """
    try:
        if (attempt / "vasp.exitcode").read_text().strip() != "0":
            return False
        out = (attempt / "OUTCAR").read_text()
        if ("General timing and accounting informations for this job" not in out
                or "aborting loop because EDIFF is reached" in out
                or "WARNING: Sub-Space-Matrix is not hermitian in DAV" in out):
            return False
        calculations = ET.parse(attempt / "vasprun.xml").getroot().findall("calculation")
        limit = int(incar_values((attempt / "INCAR").read_text())["NELM"])
        return len(calculations) == 1 and len(calculations[0].findall("scstep")) == limit
    except (OSError, ValueError, KeyError, ET.ParseError):
        return False


def ensure_label(config, pool, index, order_number, protocol):
    """Reuse committed labels; bounded SCF retries never commit an unconverged label."""
    snapshot_inputs(config, protocol)
    directory = Path(config["workdir"]) / "vasp" / f"{index:06d}"
    if (directory / "completed.json").exists():
        return load_label(config, pool, index, order_number)
    original = pool_atoms(pool, index, labels=False)
    attempts = sorted(directory.glob("attempt_*"))
    attempt = attempts[-1] if attempts else None
    arrays, summary = None, None
    retry_level = 0
    if attempt is not None and not (attempt / "request.json").exists():
        if any((attempt / name).exists() for name in ("OUTCAR", "vasprun.xml", "vasp.exitcode")):
            raise ValueError("VASP output without an input manifest; inspect before resuming")
        attempt = None  # Interrupted preparation; preserve it and prepare a new attempt.
    if attempt is not None:
        request = read_json(attempt / "request.json")
        if (request["geometry_sha256"] != geometry_hash(original)
                or request["selection_order"] != order_number
                or request["pool_index"] != index
                or not pending_protocol_matches(config, attempt, request)):
            raise ValueError("Pending VASP attempt differs from the requested selection")
        verify_inputs(attempt, request)
        try:
            arrays, summary = validate_output(attempt, original, request["vasp_atom_order"], config["vasp"]["binary"])
        except (OSError, ValueError, ET.ParseError) as error:
            # Preserve all prior output; only an explicit workflow restart gets here.
            exhausted = (isinstance(error, ValueError)
                         and str(error) == "VASP electronic convergence was not confirmed"
                         and scf_exhausted(attempt))
            retry_level = int(request.get("scf_retry_level", 0)) + int(exhausted)
            attempt = None
    while arrays is None:
        if not os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOB_PARTITION") != "4V100":
            raise RuntimeError("VASP must run inside the main 1-GPU 4V100 allocation")
        if retry_level >= len(SCF_RETRY_POLICY):
            raise RuntimeError(f"VASP SCF numerical retries exhausted for pool index {index}; no teacher fallback")
        attempt = directory / f"attempt_{len(attempts) + 1:03d}"
        request = prepare_attempt(config, pool, index, order_number, attempt, protocol, scf_retry_level=retry_level)
        attempts.append(attempt)
        print(f"VASP START: selection={order_number} pool_index={index} retry_level={retry_level} {attempt}", flush=True)
        started = time.monotonic()
        try:
            with (attempt / "runner.log").open("a") as log:
                subprocess.run(["bash", str(RUNNER), str(attempt), config["vasp"]["module"], config["vasp"]["binary"]],
                               stdout=log, stderr=subprocess.STDOUT, env=thread_env(), check=True)
            verify_inputs(attempt, request)
            arrays, summary = validate_output(attempt, original, request["vasp_atom_order"], config["vasp"]["binary"])
        except Exception as error:
            exhausted = (isinstance(error, ValueError)
                         and str(error) == "VASP electronic convergence was not confirmed"
                         and scf_exhausted(attempt))
            atomic_json(attempt / "failed.json", {"error": str(error), "wall_seconds": time.monotonic() - started,
                                                  "scf_exhausted": exhausted, "scf_retry_level": retry_level})
            if exhausted and retry_level + 1 < len(SCF_RETRY_POLICY):
                retry_level += 1
                print(f"VASP SCF RETRY: pool_index={index}; numerical level {retry_level}; unchanged EDIFF", flush=True)
                continue
            raise RuntimeError(f"VASP label failed for pool index {index}; no teacher fallback. See {attempt}") from error
        atomic_json(attempt / "timing.json", {"wall_seconds": time.monotonic() - started})
    atomic_npz(directory / "label.npz", **arrays)
    summary.update(pool_index=int(index), selection_order=order_number, attempt=attempt.name,
                   scf_retry_level=request.get("scf_retry_level", 0),
                   numerical_overrides=request.get("numerical_overrides", {}),
                   request_sha256=sha256(attempt / "request.json"), label_sha256=sha256(directory / "label.npz"),
                   slurm_job_id=request["slurm_job_id"],
                   wall_seconds=read_json(attempt / "timing.json")["wall_seconds"] if (attempt / "timing.json").exists() else None,
                   output_sha256={name: sha256(attempt / name) for name in
                                  ("OUTCAR", "vasprun.xml", "OSZICAR", "vasp.exitcode", "executable.sha256")})
    atomic_json(directory / "completed.json", summary)
    print(f"VASP VALID: pool_index={index} TOTEN={summary['energy_TOTEN_eV']:.8f} eV; SCF={summary['electronic_steps']}", flush=True)
    return load_label(config, pool, index, order_number)


def training_manifest(config, indices, train_path):
    root = Path(config["workdir"])
    return {"label_source": "VASP", "energy_convention": ENERGY_CONVENTION,
            "train_sha256": sha256(train_path),
            "labels": [{"pool_index": int(index), "path": str(root / "vasp" / f"{index:06d}" / "label.npz"),
                        "sha256": read_json(root / "vasp" / f"{index:06d}" / "completed.json")["label_sha256"]}
                       for index in indices]}


def verify_training_labels(round_dir):
    from ase.io import read

    manifest = read_json(round_dir / "train_labels.json")
    if (manifest["label_source"] != "VASP" or manifest["energy_convention"] != ENERGY_CONVENTION
            or manifest["train_sha256"] != sha256(round_dir / "train.xyz")):
        raise ValueError("Committee training labels are not the frozen VASP labels")
    frames = read(round_dir / "train.xyz", index=":")
    indices = read_json(round_dir / "round.json")["selected_before"]
    if len(frames) != len(indices) or [row["pool_index"] for row in manifest["labels"]] != indices:
        raise ValueError("VASP training manifest does not match the selected indices")
    for atoms, entry in zip(frames, manifest["labels"], strict=True):
        if sha256(entry["path"]) != entry["sha256"]:
            raise ValueError("VASP source label changed before committee training")
        label = load_npz(entry["path"])
        if (atoms.info.get("label_source") != "VASP" or atoms.info.get("energy_convention") != ENERGY_CONVENTION
                or atoms.info["pool_index"] != entry["pool_index"]
                or not np.array_equal(atoms.numbers, label["atomic_numbers"])
                or not np.allclose(atoms.positions, label["pos"], rtol=0, atol=1e-8)
                or not np.allclose(atoms.cell.array, label["cell"][0], rtol=0, atol=1e-8)
                or not np.array_equal(atoms.pbc, label["pbc"][0])
                or atoms.info["REF_energy"] != float(label["energy"][0])
                or not np.isfinite(label["forces"]).all() or not np.isfinite(label["energy"]).all()
                or not np.allclose(atoms.arrays["REF_forces"], label["forces"], rtol=0, atol=1e-8)):
            raise ValueError("Committee training energy/forces differ from validated VASP labels")
    return manifest["train_sha256"]
