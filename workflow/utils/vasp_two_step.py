"""Two-step VASP labels: converged GGA wavefunction seed, then the static hybrid single point.

This reproduces the water revPBE0-D3 labeling campaign (h2o/vasp/pool-selection-1000ev-20261012/label.py).
A seed calculation (ISTART=0, ICHARG=2, LWAVE=.TRUE., no exact exchange) writes a WAVECAR that the hybrid
single point reads (ISTART=1, ICHARG=0, LWAVE=.FALSE.). Both run through the site VASP GPU wrapper with one
MPI rank per GPU inside a separate four-GPU allocation per label. Labels: OUTCAR force-consistent free
energy TOTEN, forces returned to the original pool atom order, symmetric tensile-positive stress in
eV/A^3. Any failure stops the workflow; there are no automatic numerical retries. A validated label of an
earlier campaign is reused only if its pool, inputs and geometry are identical, and it is re-parsed with
the same checks before use.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET

import numpy as np

from workflow.utils.cnf_qbc_common import atomic_json, atomic_npz, load_npz, pool_atoms, read_json, sha256
from workflow.utils.cnf_qbc_vasp import ENERGY_CONVENTION, geometry_hash, incar_values, ordered_geometry, potcar_species

RUNNER = Path(__file__).with_suffix(".sh")
BACKEND = "vasp_two_step"
STEPS = ("seed", "hybrid")
STEP_INPUTS = ("INCAR", "POSCAR", "POTCAR", "KPOINTS")
STEP_OUTPUTS = ("OUTCAR", "vasprun.xml", "OSZICAR", "vasp.exitcode")
SNAPSHOT = {"INCAR_SEED": "incar_seed", "INCAR": "incar", "KPOINTS": "kpoints", "POTCAR": "potcar",
            "WRAPPER": "wrapper"}
SHARED = ("ENCUT", "EDIFF", "NBANDS", "PREC", "LREAL", "GGA", "ISPIN", "ISMEAR", "SIGMA", "ISYM", "NCORE", "KPAR")
HYBRID_KEYS = ("AEXX", "AGGAX", "AGGAC", "ALDAC", "HFSCREEN", "HFRCUT", "PRECFOCK", "LFOCKACE", "IVDW",
               "VDW_SR", "VDW_S8", "VDW_RADIUS", "VDW_CNRADIUS", "PSTRESS")


def _true(value):
    return str(value).strip().upper().strip(".") in ("T", "TRUE")


def input_protocol(config):
    """CPU-only validation of the two INCARs, KPOINTS, POTCAR and the site wrapper."""
    settings = config["vasp"]
    for key in ("incar_seed", "incar", "kpoints", "potcar", "wrapper"):
        if not settings.get(key) or not Path(settings[key]).is_file():
            raise ValueError(f"vasp_two_step requires an existing vasp.{key}")
    if settings["binary"] != "vasp_gam":
        raise ValueError("vasp_two_step uses the Gamma-only binary (vasp_gam)")
    seed = incar_values(Path(settings["incar_seed"]).read_text())
    hybrid = incar_values(Path(settings["incar"]).read_text())
    for name, values in (("seed", seed), ("hybrid", hybrid)):
        for key, expected in {"NSW": 0, "IBRION": -1, "ISIF": 2}.items():
            if int(values.get(key, "999")) != expected:
                raise ValueError(f"{name} INCAR must be a fixed-geometry single point with {key}={expected}")
        for key in ("ENCUT", "EDIFF", "NELM", "NBANDS"):
            if key not in values or float(values[key]) <= 0:
                raise ValueError(f"{name} INCAR needs an explicit positive {key}")
        for key in ("LSORBIT", "LNONCOLLINEAR"):
            if _true(values.get(key, "F")):
                raise ValueError("Noncollinear/SOC labeling is not implemented")
    if (int(seed.get("ISTART", "-1")) != 0 or int(seed.get("ICHARG", "-1")) != 2
            or not _true(seed.get("LWAVE", "F")) or _true(seed.get("LHFCALC", "F"))):
        raise ValueError("seed INCAR must start from scratch (ISTART=0, ICHARG=2), write WAVECAR and use no exact exchange")
    if (int(hybrid.get("ISTART", "-1")) != 1 or int(hybrid.get("ICHARG", "-1")) != 0
            or _true(hybrid.get("LWAVE", "T")) or not _true(hybrid.get("LHFCALC", "F"))):
        raise ValueError("hybrid INCAR must read the seed WAVECAR (ISTART=1, ICHARG=0), not overwrite it, and use LHFCALC")
    for key in SHARED:
        if seed.get(key) != hybrid.get(key):
            raise ValueError(f"seed and hybrid INCAR must agree on {key}")
    missing = [key for key in HYBRID_KEYS if key not in hybrid]
    if missing:
        raise ValueError(f"hybrid INCAR is missing {missing}")
    kpoints = Path(settings["kpoints"]).read_text().splitlines()
    if (len(kpoints) < 5 or kpoints[1].strip() != "0" or not kpoints[2].strip().lower().startswith("g")
            or kpoints[3].split() != ["1", "1", "1"] or [float(x) for x in kpoints[4].split()] != [0., 0., 0.]):
        raise ValueError("vasp_gam requires an explicit Gamma-only 1x1x1 KPOINTS")
    return {"backend": BACKEND, "input_sha256": {name: sha256(settings[key]) for name, key in SNAPSHOT.items()},
            "potcar_species": potcar_species(settings["potcar"]), "binary": "vasp_gam",
            "wrapper": str(settings["wrapper"]), "gpus_per_label": 4, "incar_seed": seed, "incar": hybrid,
            "reuse_roots": [str(root) for root in settings.get("reuse_roots") or []],
            "energy_convention": ENERGY_CONVENTION}


def snapshot_inputs(config, protocol):
    if input_protocol(config) != protocol["vasp"]:
        raise ValueError("Configured VASP inputs changed after protocol creation")
    root = Path(config["workdir"]) / "vasp_inputs"
    root.mkdir(parents=True, exist_ok=True)
    for name, checksum in protocol["vasp"]["input_sha256"].items():
        target = root / name
        if not target.exists():
            shutil.copyfile(config["vasp"][SNAPSHOT[name]], target)
        if sha256(target) != checksum:
            raise ValueError(f"Frozen VASP input changed: {target}")
    return root


# ---- parsing: the campaign's checks, unchanged in substance -------------------------------------
def _array(parent, path):
    return np.array([[float(v) for v in row.text.split()] for row in parent.findall(path)])


def parse(directory, hybrid, natoms):
    """Validate one finished step and return its labels in VASP atom order."""
    from ase.io import read
    from ase.units import GPa

    directory = Path(directory)
    expected = incar_values((directory / "INCAR").read_text())
    if (directory / "vasp.exitcode").exists() and (directory / "vasp.exitcode").read_text().strip() != "0":
        raise ValueError(f"VASP returned a nonzero exit status in {directory}")
    out = (directory / "OUTCAR").read_text(errors="replace")
    if "General timing and accounting informations" not in out:
        raise ValueError("Missing normal termination")
    if out.count("aborting loop because EDIFF is reached") != 1:
        raise ValueError("VASP electronic convergence was not confirmed")
    if "PSMAXN" in out:
        raise ValueError("Projector range warning")
    root = ET.parse(directory / "vasprun.xml").getroot()
    calculations = root.findall("calculation")
    if len(calculations) != 1:
        raise ValueError("VASP did not perform exactly one fixed-geometry single point")
    calc = calculations[0]
    params = {x.attrib["name"]: " ".join(x.text.split()) for x in root.find("parameters").iter()
              if x.tag in ("i", "v") and x.text}
    inc = {x.attrib["name"]: x.text.strip() for x in root.find("incar") if x.text}
    for key in ("NBANDS", "IBRION", "ISIF", "ISTART", "ICHARG", "ISPIN", "ISMEAR", "ISYM"):
        if int(params[key]) != int(expected[key]):
            raise ValueError(f"Effective {key} differs from INCAR")
    if int(re.search(r"distr:.*NCORE=\s*(\d+)", out)[1]) != int(expected["NCORE"]):
        raise ValueError("Effective NCORE differs from INCAR")
    if int(re.search(r"distrk:.*cores,\s*(\d+)\s+groups", out)[1]) != int(expected["KPAR"]):
        raise ValueError("Effective KPAR differs from INCAR")
    if float(params["ENMAX"]) != float(expected["ENCUT"]):
        raise ValueError("Effective ENCUT differs from INCAR")
    if not np.isclose(float(params["EDIFF"]), float(expected["EDIFF"]), rtol=1e-10, atol=0):
        raise ValueError("Effective EDIFF differs from INCAR")
    if params["PREC"].lower() != "normal" or params["LREAL"] != "T" or inc["GGA"] != "RE":
        raise ValueError("Unexpected PREC/LREAL/GGA")
    if params["LHFCALC"] != ("T" if hybrid else "F"):
        raise ValueError("Unexpected LHFCALC for this step")
    if hybrid:
        if params["PRECFOCK"].lower() != "normal" or params["LFOCKACE"] != "T":
            raise ValueError("Unexpected PRECFOCK/LFOCKACE")
        for key in ("AEXX", "AGGAX", "AGGAC", "ALDAC", "HFSCREEN", "HFRCUT"):
            if not np.isclose(float(params.get(key, inc.get(key))), float(expected[key]), rtol=1e-10, atol=1e-12):
                raise ValueError(f"Effective {key} differs from INCAR")
        if int(inc["IVDW"]) != 11:
            raise ValueError("Expected zero-damping D3 (IVDW=11)")
        for key in ("VDW_SR", "VDW_S8", "VDW_RADIUS", "VDW_CNRADIUS"):
            if float(inc[key]) != float(expected[key]):
                raise ValueError(f"Effective {key} differs from INCAR")
        if float(inc["PSTRESS"]) != 0:
            raise ValueError("PSTRESS must be zero")
    scf = calc.findall("scstep")
    lines = [line.split() for line in (directory / "OSZICAR").read_text().splitlines()
             if re.match(r"\s*(DAV|RMM|CG):", line)]
    last = lines[-1]
    if not len(scf) == int(last[1]) <= int(expected["NELM"]):
        raise ValueError("Invalid number of electronic steps")
    if not (abs(float(last[3])) < float(expected["EDIFF"]) and abs(float(last[4])) < float(expected["EDIFF"])):
        raise ValueError("Final SCF step is above EDIFF")
    final = out.split("FREE ENERGIE OF THE ION-ELECTRON SYSTEM")
    if len(final) != 2:
        raise ValueError("Expected exactly one final energy block")
    totens = re.findall(r"free\s+energy\s+TOTEN\s*=\s*([-+\d.Ee]+)", final[1])
    other = re.findall(r"energy\s+without entropy\s*=\s*([-+\d.Ee]+)\s+energy\(sigma->0\)\s*=\s*([-+\d.Ee]+)", final[1])
    if len(totens) != 1 or len(other) != 1:
        raise ValueError("Missing final TOTEN/sigma->0 energies")
    energy = float(totens[0])
    if abs(energy - float(calc.find('energy/i[@name="e_fr_energy"]').text)) >= 2e-6:
        raise ValueError("OUTCAR/XML energy mismatch")
    forces = _array(calc, 'varray[@name="forces"]/v')
    stress_kbar = _array(calc, 'varray[@name="stress"]/v')
    cell = _array(calc, 'structure/crystal/varray[@name="basis"]/v')
    scaled = _array(calc, 'structure/varray[@name="positions"]/v')
    if forces.shape != (natoms, 3) or scaled.shape != (natoms, 3) or stress_kbar.shape != (3, 3) or cell.shape != (3, 3):
        raise ValueError("Unexpected output array shapes")
    if not all(np.isfinite(x).all() for x in (forces, stress_kbar, cell, scaled, [energy])):
        raise ValueError("Nonfinite VASP output")
    original = read(directory / "POSCAR", format="vasp")
    if not np.allclose(cell, original.cell.array, atol=1e-7, rtol=0):
        raise ValueError("Output cell differs from POSCAR")
    delta = scaled - original.get_scaled_positions(wrap=False)
    if np.max(np.abs((delta - np.rint(delta)) @ cell)) >= 2e-6:
        raise ValueError("Output positions differ from POSCAR")
    # VASP prints compression-positive kbar; ASE/MACE use tensile-positive eV/A^3.
    stress = -0.1 * GPa * stress_kbar
    asymmetry = float(np.max(np.abs(stress - stress.T)))
    stress = np.triu(stress) + np.triu(stress, 1).T
    if hybrid:
        check = read(directory / "vasprun.xml", index=-1, format="vasp-xml")
        if (not np.allclose(check.get_forces(), forces, rtol=0, atol=1e-10)
                or not np.allclose(check.get_stress(voigt=False), stress, rtol=0, atol=1e-10)):
            raise ValueError("Independent ASE parser disagrees on forces/stress")
    return {"energy": energy, "energy_sigma0": float(other[0][1]), "energy_without_entropy": float(other[0][0]),
            "forces": forces, "stress": stress, "scf_steps": len(scf), "stress_raw_asymmetry": asymmetry,
            "vasp_version": out.splitlines()[0].strip()}


# ---- staging and execution ----------------------------------------------------------------------
def _write_step(directory, incar, template, atoms_vasp=None, poscar=None, wave=None):
    """Stage one step; the hybrid step copies the seed POSCAR byte for byte and hard-links its WAVECAR."""
    from ase.io import read, write

    directory.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(incar, directory / "INCAR")
    if poscar is not None:
        shutil.copyfile(poscar, directory / "POSCAR")
    else:
        write(directory / "POSCAR", atoms_vasp, format="vasp", direct=False, sort=False, vasp5=True)
        saved = read(directory / "POSCAR", format="vasp")
        if not np.allclose(saved.positions, atoms_vasp.positions, rtol=0, atol=1e-12):
            raise ValueError("POSCAR changed input coordinates")
    shutil.copyfile(template / "KPOINTS", directory / "KPOINTS")
    shutil.copyfile(template / "POTCAR", directory / "POTCAR")
    if wave is not None:
        os.link(wave, directory / "WAVECAR")


def prepare_attempt(config, pool, index, order_number, attempt, protocol):
    template = snapshot_inputs(config, protocol)
    atoms = pool_atoms(pool, index, labels=False)
    order, _ = ordered_geometry(atoms, protocol["vasp"]["incar"], protocol["vasp"]["potcar_species"])
    attempt.mkdir(parents=True, exist_ok=False)
    _write_step(attempt / "seed", template / "INCAR_SEED", template, atoms_vasp=atoms[order])
    request = {"backend": BACKEND, "pool_index": int(index), "selection_order": order_number,
               "global_frame_index": int(pool["global_frame_index"][index]),
               "geometry_sha256": geometry_hash(atoms), "vasp_atom_order": order.tolist(),
               "protocol_sha256": sha256(Path(config["workdir"]) / "protocol.json"),
               "seed_input_sha256": {name: sha256(attempt / "seed" / name) for name in STEP_INPUTS},
               "hybrid_incar_sha256": protocol["vasp"]["input_sha256"]["INCAR"],
               "prepared_unix": time.time()}
    atomic_json(attempt / "request.json", request)
    return request


def run_step(directory, wrapper):
    """Run one step through the site wrapper (inside the four-GPU allocation)."""
    started = time.monotonic()
    with (directory / "runner.log").open("a") as log:
        subprocess.run(["bash", str(RUNNER), str(directory), str(wrapper)], stdout=log, stderr=subprocess.STDOUT,
                       check=True)
    return time.monotonic() - started


def verify_step_inputs(attempt, request, protocol, steps=STEPS):
    """Seed inputs as staged; hybrid INCAR/KPOINTS/POTCAR as frozen and its POSCAR equal to the seed's."""
    for name, checksum in request["seed_input_sha256"].items():
        if sha256(attempt / "seed" / name) != checksum:
            raise ValueError(f"Seed input changed: {name}")
    if "hybrid" in steps and (attempt / "hybrid").exists():
        frozen = protocol["vasp"]["input_sha256"]
        expected = {"INCAR": frozen["INCAR"], "KPOINTS": frozen["KPOINTS"], "POTCAR": frozen["POTCAR"],
                    "POSCAR": request["seed_input_sha256"]["POSCAR"]}
        for name, checksum in expected.items():
            if sha256(attempt / "hybrid" / name) != checksum:
                raise ValueError(f"Hybrid input differs from the frozen/seed input: {name}")


def run_attempt(attempt, protocol):
    """Worker entry inside the label allocation: seed, then hybrid from the seed WAVECAR."""
    request = read_json(attempt / "request.json")
    natoms = len(request["vasp_atom_order"])
    verify_step_inputs(attempt, request, protocol, steps=("seed",))
    seed, hybrid = attempt / "seed", attempt / "hybrid"
    if not (seed / "complete.json").exists():
        seconds = run_step(seed, protocol["vasp"]["wrapper"])
        result = parse(seed, hybrid=False, natoms=natoms)
        if not (seed / "WAVECAR").is_file() or (seed / "WAVECAR").stat().st_size == 0:
            raise ValueError("Seed did not write a WAVECAR")
        atomic_json(seed / "complete.json", {"elapsed_s": seconds, "scf_steps": result["scf_steps"],
                                             "WAVECAR_sha256": sha256(seed / "WAVECAR")})
    wave_sha = read_json(seed / "complete.json")["WAVECAR_sha256"]
    if not hybrid.exists():
        template = Path(protocol["config"]["workdir"]) / "vasp_inputs"
        _write_step(hybrid, template / "INCAR", template, poscar=seed / "POSCAR", wave=seed / "WAVECAR")
    verify_step_inputs(attempt, request, protocol)
    seconds = run_step(hybrid, protocol["vasp"]["wrapper"])
    if sha256(seed / "WAVECAR") != wave_sha:
        raise ValueError("Seed WAVECAR changed during the hybrid step")
    parse(hybrid, hybrid=True, natoms=natoms)
    atomic_json(attempt / "timing.json", {"hybrid_s": seconds, "seed_s": read_json(seed / "complete.json")["elapsed_s"]})


def _arrays(original, index, order, result):
    forces = np.empty_like(result["forces"])
    forces[np.asarray(order, dtype=int)] = result["forces"]      # back to the ORIGINAL pool atom order
    return dict(offsets=np.asarray([0, len(original)], dtype=np.int64), pos=original.positions,
                atomic_numbers=original.numbers, forces=forces, cell=np.asarray([original.cell.array]),
                pbc=np.asarray([original.pbc]), energy=np.asarray([result["energy"]]),
                stress=np.asarray([result["stress"]]), sid=np.asarray([index]),
                energy_sigma0=np.asarray([result["energy_sigma0"]]),
                energy_without_entropy=np.asarray([result["energy_without_entropy"]]))


def _output_hashes(directory):
    return {str(directory / name): sha256(directory / name) for name in STEP_OUTPUTS + STEP_INPUTS
            if (directory / name).exists()}


# ---- reuse of an earlier campaign with identical inputs ----------------------------------------
def _same_except_nblock_fock(first, second):
    """Two INCARs equal line for line apart from NBLOCK_FOCK, the Fock-exchange blocking (memory) setting."""
    keep = lambda path: [line for line in Path(path).read_text().splitlines()
                         if not re.match(r"\s*NBLOCK_FOCK\s*=", line)]
    return keep(first) == keep(second)


def find_reusable(config, protocol, index, original):
    from ase.io import read

    pool_sha = protocol["pool_sha256"]
    inputs = protocol["vasp"]["input_sha256"]
    for root in protocol["vasp"]["reuse_roots"]:
        root = Path(root)
        campaign = read_json(root / "input-manifest.json")
        if campaign["sha256"].get(campaign["source"]) != pool_sha:
            continue                                            # a different pool: never reuse
        key = read_json(root / "selection/manifest.json")["pool_index_to_geometry"].get(str(index))
        job = root / "labels" / str(key)
        if key is None or not (job / "complete.json").exists():
            continue
        calc, seed = job / "calculation", job / "seed"
        rest_identical = (sha256(seed / "INCAR") == inputs["INCAR_SEED"]
                          and sha256(calc / "KPOINTS") == inputs["KPOINTS"] and sha256(calc / "POTCAR") == inputs["POTCAR"]
                          and sha256(seed / "KPOINTS") == inputs["KPOINTS"] and sha256(seed / "POTCAR") == inputs["POTCAR"])
        if sha256(calc / "INCAR") != inputs["INCAR"] or not rest_identical:
            if rest_identical and _same_except_nblock_fock(calc / "INCAR", config["vasp"]["incar"]):
                continue        # the campaign used another Fock blocking (64 before its nblock32 switch): recompute
            raise ValueError(f"Reusable label {job} was computed with different VASP inputs")
        order, _ = ordered_geometry(original, protocol["vasp"]["incar"], protocol["vasp"]["potcar_species"])
        poscar = read(calc / "POSCAR", format="vasp")
        if (not np.array_equal(poscar.numbers, original.numbers[order])
                or not np.allclose(poscar.positions, original.positions[order], rtol=0, atol=1e-8)
                or not np.allclose(poscar.cell.array, original.cell.array, rtol=0, atol=1e-10)):
            raise ValueError(f"Reusable label {job} has a different geometry")
        result = parse(calc, hybrid=True, natoms=len(original))
        arrays = _arrays(original, index, order, result)
        label = read(job / "label.xyz")
        if sha256(job / "label.xyz") != read_json(job / "complete.json")["label_sha256"]:
            raise ValueError(f"Campaign label {job / 'label.xyz'} changed after completion")
        if (abs(label.info["REF_energy"] - result["energy"]) > 1e-8
                or not np.allclose(label.arrays["REF_forces"], arrays["forces"], rtol=0, atol=1e-7)
                or not np.allclose(label.info["REF_stress"], result["stress"], rtol=0, atol=1e-12)):
            raise ValueError(f"Re-parsed labels differ from the campaign's {job / 'label.xyz'}")
        provenance = {"reused_from": str(job), "campaign_label_sha256": read_json(job / "complete.json")["label_sha256"],
                      "output_sha256": {**_output_hashes(calc), str(seed / "INCAR"): sha256(seed / "INCAR")},
                      "scf_steps": result["scf_steps"], "vasp_version": result["vasp_version"]}
        return arrays, provenance
    return None


# ---- commit and reload ----------------------------------------------------------------------------
def _commit(config, directory, index, order_number, arrays, provenance):
    atomic_npz(directory / "label.npz", **arrays)
    summary = {"backend": BACKEND, "label_source": "VASP", "energy_convention": ENERGY_CONVENTION,
               "electronic_converged": True, "pool_index": int(index), "selection_order": order_number,
               "geometry_sha256": provenance.pop("geometry_sha256"),
               "energy_TOTEN_eV": float(arrays["energy"][0]),
               "max_force_eV_A": float(np.linalg.norm(arrays["forces"], axis=1).max()),
               "label_sha256": sha256(directory / "label.npz"),
               "protocol_sha256": sha256(Path(config["workdir"]) / "protocol.json"), **provenance}
    atomic_json(directory / "completed.json", summary)
    return summary


def load_label(config, pool, index, order_number):
    directory = Path(config["workdir"]) / "vasp" / f"{index:06d}"
    completed = read_json(directory / "completed.json")
    original = pool_atoms(pool, index, labels=False)
    if (completed.get("backend") != BACKEND or completed["pool_index"] != index
            or completed["selection_order"] != order_number or completed["geometry_sha256"] != geometry_hash(original)
            or completed["label_source"] != "VASP" or not completed["electronic_converged"]
            or completed["energy_convention"] != ENERGY_CONVENTION
            or completed["protocol_sha256"] != sha256(Path(config["workdir"]) / "protocol.json")):
        raise ValueError("Cached VASP label provenance differs from the requested selection")
    for path, checksum in completed["output_sha256"].items():
        if sha256(path) != checksum:
            raise ValueError(f"Validated VASP file was modified: {path}")
    if sha256(directory / "label.npz") != completed["label_sha256"]:
        raise ValueError("Validated VASP label.npz was modified")
    label = load_npz(directory / "label.npz")
    if (not np.array_equal(label["pos"], original.positions) or not np.array_equal(label["atomic_numbers"], original.numbers)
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
    pool_atoms(pool, index, labels=True)            # fail closed on nonfinite supervision
    return completed


def ensure_label(config, pool, index, order_number, protocol, run_allocation=None, worker=()):
    """Reuse a committed or an identical earlier label, else run both steps in a four-GPU allocation.

    worker is the command prefix of the label worker (python -u cnf_qbc_worker.py); run_allocation is the
    Slurm helper. Both are injected by the engine so this module stays importable on the login node.
    """
    snapshot_inputs(config, protocol)
    directory = Path(config["workdir"]) / "vasp" / f"{index:06d}"
    if (directory / "completed.json").exists():
        return load_label(config, pool, index, order_number)
    directory.mkdir(parents=True, exist_ok=True)
    original = pool_atoms(pool, index, labels=False)
    reused = find_reusable(config, protocol, index, original)
    if reused is not None:
        arrays, provenance = reused
        provenance["geometry_sha256"] = geometry_hash(original)
        _commit(config, directory, index, order_number, arrays, provenance)
        print(f"VASP REUSED: pool_index={index} from {provenance['reused_from']}", flush=True)
        completed = load_label(config, pool, index, order_number)
        completed["wall_seconds"] = 0.
        return completed
    attempts = sorted(directory.glob("attempt_*"))
    attempt = attempts[-1] if attempts else None
    if attempt is not None and (attempt / "request.json").exists():
        request = read_json(attempt / "request.json")
        if (request["geometry_sha256"] != geometry_hash(original) or request["pool_index"] != index
                or request["selection_order"] != order_number
                or request["protocol_sha256"] != sha256(Path(config["workdir"]) / "protocol.json")):
            raise ValueError("Pending VASP attempt differs from the requested selection")
        if any((attempt / step / name).exists() for step in STEPS for name in ("OUTCAR", "vasp.exitcode")) \
                and not (attempt / "timing.json").exists():
            raise RuntimeError(f"Interrupted or failed VASP attempt {attempt}; inspect it before resuming")
    else:
        attempt = directory / f"attempt_{len(attempts) + 1:03d}"
        request = prepare_attempt(config, pool, index, order_number, attempt, protocol)
    started = time.monotonic()
    if not (attempt / "timing.json").exists():
        print(f"VASP START: selection={order_number} pool_index={index} {attempt}", flush=True)
        run_allocation([*worker, "vasp2", str(attempt)], attempt / "slurm", gpus=4,
                       walltime=config["slurm"]["label_time"],
                       name=f"{config['slurm']['job_name']}-{os.environ.get('SLURM_JOB_ID', 'x')}-v{index}")
    verify_step_inputs(attempt, request, protocol)
    result = parse(attempt / "hybrid", hybrid=True, natoms=len(original))
    parse(attempt / "seed", hybrid=False, natoms=len(original))
    arrays = _arrays(original, index, request["vasp_atom_order"], result)
    provenance = {"attempt": attempt.name, "request_sha256": sha256(attempt / "request.json"),
                  "geometry_sha256": geometry_hash(original), "scf_steps": result["scf_steps"],
                  "vasp_version": result["vasp_version"],
                  "output_sha256": {**_output_hashes(attempt / "hybrid"), **_output_hashes(attempt / "seed")}}
    _commit(config, directory, index, order_number, arrays, provenance)
    print(f"VASP VALID: pool_index={index} TOTEN={result['energy']:.8f} eV; SCF={result['scf_steps']}", flush=True)
    completed = load_label(config, pool, index, order_number)
    completed["wall_seconds"] = time.monotonic() - started
    return completed
