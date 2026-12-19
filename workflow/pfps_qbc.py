#!/usr/bin/env python3
"""pFPS-QBC: progressive FPS-gated query by committee with VASP labels.

Selects target_size frames from a pool of Ru55/Ru135 clusters with N and H (pool_xyz) with the protocol
agreed on 2026-12-04/05; the VASP inputs and the element set are specific to that pool
(workflow/utils/pfps_vasp.py). A round that starts from N committed VASP labels:

1. Gate. pCNF's cosine-log schedule gives w(N) and f(N) = f_min ** (1 - w(N))
   (workflow/utils/pcnf_schedule.py). While f < 1, anchored k-center greedy FPS (workflow/utils/fps.py),
   anchored on the N labeled frames, keeps max(1, floor(remaining * f)) frames of the remaining eligible
   pool in z-scored MACE-OMAT-0-small mean node features; at f = 1 the whole remaining pool passes.
2. Committee. pCNF-QBC's committee (workflow/utils/cnf_qbc_worker.py, run through
   workflow/utils/pfps_committee.py): four MACE-OMAT-0-small members, each fine-tuned on its own bootstrap
   resample of the N labels, start in round 1 from the complete foundation model (trunk and readout) and
   later from their own models of the previous round; they score every gated frame by force_std_mean.
3. Batch. The shortlist_size most uncertain gated frames are ordered by anchored FPS; the first
   batch_size of them are labeled. A frame whose label still fails after the VASP ladder is excluded for
   good and replaced by the next frame of that ordering; more than max_failures_per_round failures in
   one round stop the run.
4. Commit. Labels are validated by workflow/utils/pfps_vasp.py and the batch joins the selection.

Round 0 labels a seeded random draw of initial_size eligible frames (q_min >= qmin_threshold).

  python workflow/pfps_qbc.py --config CONFIG --dry-run      read-only preview on the login node
  python workflow/pfps_qbc.py --config CONFIG --submit [--stop-after-round R]
                                                             login-node supervisor of the 1-GPU main allocation
  python workflow/pfps_qbc.py --config CONFIG [--stop-after-round R]
                                                             the main workflow, inside that allocation

CONFIG is a YAML (or JSON) file with absolute paths; workflow/configs/pfps_qbc.runh.yaml is the runh
pool with the settings of the 2026-12-06 run.

The reused pCNF modules (SNAPSHOT_FILES) are copied once to WORKDIR/snapshot and imported from there only,
so edits to them during a run cannot change it; a run never puts the repository itself on sys.path. The
pFPS files (OWN_FILES) are checksummed into WORKDIR/sources.json and may change mid-run only with
--allow-source-change. Every step is resumable: rerun the same --submit command. The 1024-frame selection
of 2026-12-06 used the same gate, batch and VASP labels with a committee of its own (every member started
from the foundation model in every round, bootstrap draws default_rng([seed, round, member])); a run of
this code does not reproduce it, but can reuse its labels (workflow/utils/pfps_reuse.py).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent  # workflow/
REPO = HERE.parent
UTILS = HERE / "utils"                  # pFPS helpers, imported as top-level modules (REPO stays off sys.path)
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))
import pfps_vasp  # noqa: E402

WORKER = UTILS / "pfps_worker.py"
SNAPSHOT_FILES = (
    "workflow/utils/cnf_engine.py", "workflow/utils/cnf_qbc_common.py", "workflow/utils/cnf_qbc_slurm.py",
    "workflow/utils/cnf_qbc_vasp.py", "workflow/utils/cnf_qbc_worker.py", "workflow/utils/fps_qbc_ops.py",
    "workflow/utils/fps.py", "workflow/utils/extract.py", "workflow/utils/pcnf_schedule.py",
)
OWN_FILES = ("workflow/pfps_qbc.py", "workflow/utils/pfps_worker.py", "workflow/utils/pfps_vasp.py",
             "workflow/utils/pfps_vasp_run.sh", "workflow/utils/pfps_extract.py", "workflow/utils/pfps_committee.py")
EXTRACT = UTILS / "pfps_extract.py"
COMMITTEE = UTILS / "pfps_committee.py"
COMMITTEE_MODE = "finetune"  # mace.init_mode: pCNF-QBC's committee, fine-tuned from the foundation model
ENERGY_CONVENTION = "VASP_TOTEN_force_consistent"
FIELDS = ("selection_order", "pool_index", "acquisition_round", "selection_source", "gate_fraction",
          "candidate_count", "force_uncertainty", "scf_steps", "retry_level", "vasp_gpus", "vasp_seconds")
OOM = re.compile(r"out of memory|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation", re.I)
NUMERICAL = ("SCF did not converge", "non-Hermitian Davidson subspace")
MAX_ATTEMPTS = 8           # per frame, whatever the outcomes
STAGNANT_WAVES = 3         # consecutive VASP waves in which no calculation finished
Z = {"H": 1, "N": 7, "Ru": 44}
REQUIRED = {"pool_xyz", "pool_geometry_csv", "workdir", "output_xyz", "expected_pool_sha256", "qmin_threshold",
            "covalent_radii", "seed", "initial_size", "batch_size", "target_size", "shortlist_size",
            "max_failures_per_round", "uncertainty_metric", "schedule", "descriptor", "mace", "vasp", "slurm"}
NESTED = {"descriptor": {"model", "batch_size"},
          "mace": {"seeds", "epochs", "batch_size", "eval_batch_size", "lr", "init_mode", "foundation_model",
                   "enable_cueq", "energy_weight", "forces_weight", "stress_weight", "e0s"},
          "vasp": {"potcar_dir", "workers_per_wave", "stall_seconds", "max_transient_retries", "acc_sync"},
          "slurm": {"job_name", "main_time", "committee_time", "vasp_time"}}
SEMANTICS = {
    "pool": "frames of pool_xyz with q_min = min d_ij / (r_i + r_j) >= qmin_threshold (covalent radii, minimum "
            "image, as in pool_geometry_csv); the other frames are never selected",
    "initial": "numpy default_rng(seed).choice(eligible pool indices, initial_size, replace=False); a failed "
               "initial label is replaced from default_rng([seed, 1]).permutation of the other eligible frames",
    "gate": "N = committed labels before the round; w(N), f(N) = f_min**(1-w) from pcnf_schedule (cosine_log); "
            "f < 1: anchored k-center greedy FPS (workflow/utils/fps.py) on the N labeled frames keeps "
            "max(1, floor(remaining * f)) remaining eligible frames; f = 1: the whole remaining pool",
    "descriptor": "MACE-OMAT-0-small node_feats averaged over atoms (workflow/utils/extract.py, e3nn backend), "
                  "z-scored with the mean and population std of the eligible pool (std < 1e-12 -> 1); Euclidean distance",
    "committee": "pCNF-QBC's committee (workflow/utils/cnf_qbc_worker.py): four MACE members, member s of round r "
                 "fine-tuned on its own bootstrap resample of the N labeled frames, N draws with replacement from "
                 "numpy default_rng([seed, s, r]); round 1 starts from the complete MACE-OMAT-0-small (trunk and "
                 "readout), later rounds from the member's own model of round r - 1 with a fresh optimizer, "
                 "schedule and EMA; the full labeled set is the validation file, for monitoring only; final-epoch "
                 "EMA weights",
    "uncertainty": "force_std_mean: per atom the norm of the population std over members of each force "
                   "component, averaged over the atoms of the frame",
    "batch": "the shortlist_size most uncertain gated frames (ties: smaller pool index) are ordered by anchored FPS "
             "on the N labeled frames; the first batch_size frames that do not fail are labeled",
    "failure": "SCF not converged -> next SCF_RETRY level; out of GPU memory on 2 GPUs -> 4 GPUs -> 4 x 32 GB "
               "4V100; other errors retried once at the same settings; a frame that still fails is excluded "
               "for good and replaced by the next frame of the same ordering; more than "
               "max_failures_per_round failed frames in one round stop the run",
    "labels": "VASP single points (workflow/utils/pfps_vasp.py); REF_energy = force-consistent TOTEN (PBE, no D3); "
              "forces in pool atom order; stress in eV/A^3, ASE sign; pool labels (MACE+D3) are not used",
    "ties": "smaller pool index",
    "output": "selected frames keep the pool geometry, cell, PBC and atom order",
}


# ---------------------------------------------------------------- small helpers

def log(message):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")
    os.replace(temporary, path)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def write_csv(path, rows, fields):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def write_frames(path, frames):
    from ase.io import write

    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    write(temporary, frames, format="extxyz")
    os.replace(temporary, path)


# ---------------------------------------------------------------- configuration and protocol

def load_config(path):
    """YAML (.yaml, .yml) or JSON. The config is used as its JSON image, so both formats give the same dict."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) if path.suffix in (".yaml", ".yml") else json.loads(path.read_text())
    try:
        config = json.loads(json.dumps(raw))
    except TypeError as error:  # a value JSON cannot hold, e.g. a YAML date
        raise ValueError(f"{path}: {error}") from None
    if not isinstance(config, dict):
        raise ValueError(f"{path}: expected a mapping of settings")
    missing, unknown = REQUIRED - set(config), set(config) - REQUIRED
    if missing or unknown:
        raise ValueError(f"config keys: missing {sorted(missing)}, unknown {sorted(unknown)}")
    for section, keys in NESTED.items():
        if set(config[section]) != keys:
            raise ValueError(f"config.{section} needs exactly the keys {sorted(keys)}")
    mace, vasp = config["mace"], config["vasp"]
    numbers = [config[k] for k in ("qmin_threshold", "seed", "initial_size", "batch_size", "target_size",
                                   "shortlist_size", "max_failures_per_round")]
    numbers += [*config["covalent_radii"].values(), *mace["e0s"].values(), config["descriptor"]["batch_size"]]
    numbers += [value for key, value in config["schedule"].items() if key != "kind"]
    numbers += [mace[k] for k in ("epochs", "batch_size", "eval_batch_size", "lr", "energy_weight", "forces_weight",
                                  "stress_weight")]
    numbers += [vasp[k] for k in ("workers_per_wave", "stall_seconds", "max_transient_retries")]
    if not all(type(value) in (int, float) for value in numbers):
        raise ValueError("numeric settings must be numbers (YAML reads 1e-4 as text: write 1.0e-4 or 0.0001)")
    if not all(isinstance(config["slurm"][k], str) for k in ("main_time", "committee_time", "vasp_time")):
        raise ValueError("Slurm times must be text: quote them in YAML, which reads an unquoted 12:00:00 as a number")
    for key in ("pool_xyz", "pool_geometry_csv", "workdir", "output_xyz"):
        if not Path(config[key]).is_absolute():
            raise ValueError(f"{key} must be an absolute path")
    if not Path(vasp["potcar_dir"]).is_absolute():
        raise ValueError("vasp.potcar_dir must be an absolute path")
    first, batch, target, shortlist = (config[k] for k in ("initial_size", "batch_size", "target_size", "shortlist_size"))
    if not (1 <= first <= target and batch >= 1 and (target - first) % batch == 0 and shortlist >= batch):
        raise ValueError("need target_size = initial_size + k * batch_size and shortlist_size >= batch_size")
    if config["uncertainty_metric"] not in ("force_std_mean", "force_std_p95"):
        raise ValueError("uncertainty_metric must be force_std_mean or force_std_p95")
    if mace.get("init_mode") != COMMITTEE_MODE or len(set(mace.get("seeds", ()))) != 4:
        raise ValueError(f"the committee is pCNF-QBC's four members fine-tuned from the foundation model "
                         f"(mace.init_mode {COMMITTEE_MODE!r}, four distinct seeds)")
    if {int(z): float(e) for z, e in mace["e0s"].items()} != {Z[s]: e for s, e in pfps_vasp.E0.items()}:
        raise ValueError("mace.e0s must equal pfps_vasp.E0")
    if set(config["covalent_radii"]) != set(Z):
        raise ValueError("covalent_radii needs H, N and Ru")
    return config


def ensure_snapshot(root):
    """Copy the reused workflow modules once; every later import comes from this frozen copy."""
    snap = Path(root) / "snapshot"
    manifest = snap / "snapshot.json"
    if not manifest.exists():
        if snap.exists():
            raise FileExistsError(f"{snap} exists without snapshot.json")
        staging = Path(root) / f".snapshot.{os.getpid()}"
        shutil.rmtree(staging, ignore_errors=True)
        for rel in SNAPSHOT_FILES:
            (staging / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / rel, staging / rel)
        atomic_json(staging / "snapshot.json", {"source_root": str(REPO), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                "sha256": {rel: sha256(staging / rel) for rel in SNAPSHOT_FILES}})
        os.replace(staging, snap)
    recorded = read_json(manifest)["sha256"]
    if sorted(recorded) != sorted(SNAPSHOT_FILES) or any(sha256(snap / rel) != digest for rel, digest in recorded.items()):
        raise ValueError(f"{snap} differs from its snapshot.json")
    if str(snap) not in sys.path:
        sys.path.insert(0, str(snap))
    return snap


def vasp_protocol(config):
    """The VASP inputs of every label; POTCARs by content, so labels stay reusable wherever they are kept."""
    source = Path(config["vasp"]["potcar_dir"])
    return {"incar": pfps_vasp.INCAR, "scf_retry": list(pfps_vasp.SCF_RETRY), "kpoints": pfps_vasp.KPOINTS,
            "species_order": list(pfps_vasp.SPECIES), "e0_eV": pfps_vasp.E0,
            "gpus_per_label": {str(k): v for k, v in pfps_vasp.GPUS_PER_LABEL.items()},
            "potcar_sha256": {s: sha256(source / s / "POTCAR") for s in pfps_vasp.SPECIES},
            "runner": str(pfps_vasp.RUNNER), "runner_sha256": sha256(pfps_vasp.RUNNER)}


def make_protocol(config):
    mace_root = Path(importlib.util.find_spec("mace").origin).parent
    snap = Path(config["workdir"]) / "snapshot"
    protocol = {
        "version": 2, "config": config,
        "pool_sha256": sha256(config["pool_xyz"]),
        "pool_geometry_sha256": sha256(config["pool_geometry_csv"]),
        "foundation_sha256": sha256(config["mace"]["foundation_model"]),
        "descriptor_model_sha256": sha256(config["descriptor"]["model"]),
        "vasp": vasp_protocol(config),
        "snapshot_sha256": read_json(snap / "snapshot.json")["sha256"],
        "mace_source_sha256": {name: sha256(mace_root / name) for name in (
            "cli/run_train.py", "tools/train.py", "tools/model_script_utils.py", "tools/finetuning_utils.py")},
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "mace-torch", "numpy", "ase", "numba")},
        "semantics": SEMANTICS,
    }
    return json.loads(json.dumps(protocol))


def check_sources(root, allow_change):
    """The pFPS sources (OWN_FILES) may change mid-run only with --allow-source-change; every change is recorded."""
    current = {name: sha256(REPO / name) for name in OWN_FILES}
    path = root / "sources.json"
    if not path.exists():
        atomic_json(path, {"current": current, "history": []})
        return current
    record = read_json(path)
    if record["current"] != current:
        if not allow_change:
            raise RuntimeError("pFPS sources changed since the run started; rerun with --allow-source-change "
                               "to continue with them")
        record["history"].append({"until": time.strftime("%Y-%m-%d %H:%M:%S"), "sha256": record["current"]})
        record["current"] = current
        atomic_json(path, record)
        log("Continuing with changed pFPS sources (recorded in sources.json)")
    return current


# ---------------------------------------------------------------- Slurm bookkeeping

def guard_main(root, job):
    from workflow.utils.cnf_qbc_slurm import active_job

    path = root / "main.json"
    if path.exists():
        previous = read_json(path)
        if str(previous["job_id"]) != str(job) and active_job(previous["job_id"]):
            raise RuntimeError(f"main allocation {previous['job_id']} is still active; cancel it first")
    atomic_json(path, {"job_id": str(job), "host": os.uname().nodename, "pid": os.getpid(),
                       "started": time.strftime("%Y-%m-%d %H:%M:%S")})


def cleanup_children(root):
    """Cancel committee or VASP allocations of an earlier main that are still alive, and verify release."""
    release([*Path(root).glob("rounds/*/slurm/command.json"),
             *Path(root).glob("rounds/*/waves/*/worker_*/command.json")])


def release(commands):
    """For each recorded srun command.json: cancel its allocation if it is still alive and verify release.

    An allocation whose ID was never recorded is found by its job name, which carries the main job ID."""
    from workflow.utils import cnf_qbc_slurm as slurm

    for command in sorted(commands):
        directory = command.parent
        active, released = directory / "active.json", directory / "allocation.json"
        if active.exists():
            job_id = read_json(active)["job_id"]
            if released.exists() and read_json(released).get("job_id") == job_id:
                continue
            job_ids = [job_id]
        else:
            name = next(arg.split("=", 1)[1] for arg in read_json(command) if arg.startswith("--job-name="))
            query = subprocess.run(["squeue", "-h", "--me", "-n", name, "-o", "%A|%j"], capture_output=True,
                                   text=True, check=True, env=slurm.clean_slurm_env())
            job_ids = [int(line.split("|", 1)[0]) for line in query.stdout.splitlines() if line.split("|", 1)[1] == name]
        for job_id in job_ids:
            if slurm.active_job(job_id):
                log(f"Cancelling leftover allocation {job_id} ({directory})")
                slurm.cancel_job(job_id)
                slurm.verify_release(job_id, directory, -15)


# ---------------------------------------------------------------- pool and descriptors

def frame_qmin(numbers, positions, cell, radii):
    """Smallest d_ij / (r_i + r_j) under the minimum image of an orthorhombic cell (the q_min of pool_geometry_csv)."""
    box = np.diag(cell)
    diff = positions[:, None, :] - positions[None, :, :]
    diff -= box * np.round(diff / box)
    distance = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(distance, np.inf)
    radius = radii[numbers]
    return float((distance / (radius[:, None] + radius[None, :])).min())


def ensure_pool(config, root):
    """Packed pool geometry with the eligibility mask, cross-checked against pool_geometry.csv.

    pool.json also lists the pool's elements, which pCNF's committee gives MACE as its element table."""
    path, meta = root / "pool.npz", root / "pool.json"
    if meta.exists():
        record = read_json(meta)
        if sha256(path) != record["sha256"]:
            raise ValueError("pool.npz changed")
        pool = load_npz(path)
        if "atomic_numbers" not in record:  # pool.json reused from a run before pCNF's committee
            atomic_json(meta, {**record, "atomic_numbers": np.unique(pool["atomic_numbers"]).tolist()})
        return pool
    from ase.io import iread

    log(f"Packing {config['pool_xyz']}")
    radii = np.zeros(119)
    for symbol, value in config["covalent_radii"].items():
        radii[Z[symbol]] = value
    offsets, positions, numbers, cells, pbcs, qmin = [0], [], [], [], [], []
    for atoms in iread(config["pool_xyz"], index=":"):
        cell = atoms.cell.array
        if not np.array_equal(cell, np.diag(np.diag(cell))) or not atoms.pbc.all():
            raise ValueError(f"frame {len(cells)}: expected an orthorhombic periodic cell")
        if not set(atoms.numbers.tolist()) <= set(Z.values()):
            raise ValueError(f"frame {len(cells)}: unexpected elements")
        offsets.append(offsets[-1] + len(atoms))
        positions.append(atoms.positions)
        numbers.append(atoms.numbers)
        cells.append(cell)
        pbcs.append(atoms.pbc.copy())
        qmin.append(frame_qmin(atoms.numbers, atoms.positions, cell, radii))
    offsets = np.asarray(offsets, dtype=np.int64)
    numbers = np.concatenate(numbers).astype(np.int64)
    n_ru = np.add.reduceat((numbers == Z["Ru"]).astype(np.int64), offsets[:-1])
    qmin = np.asarray(qmin)
    eligible = qmin >= config["qmin_threshold"]
    with open(config["pool_geometry_csv"]) as handle:
        rows = list(csv.DictReader(handle))
    reference = np.asarray([float(row["qmin"]) for row in rows])
    if (len(rows) != len(qmin) or [int(row["n_Ru"]) for row in rows] != n_ru.tolist()
            or np.abs(reference - qmin).max() > 1e-12
            or not np.array_equal(reference >= config["qmin_threshold"], eligible)):
        raise ValueError("pool q_min differs from pool_geometry.csv")
    if not set(n_ru.tolist()) <= set(pfps_vasp.GPUS_PER_LABEL):
        raise ValueError(f"unexpected Ru counts {sorted(set(n_ru.tolist()))}")
    atomic_npz(path, offsets=offsets, pos=np.concatenate(positions), atomic_numbers=numbers, cell=np.asarray(cells),
               pbc=np.asarray(pbcs), n_ru=n_ru, qmin=qmin, eligible=eligible)
    atomic_json(meta, {"sha256": sha256(path), "frames": int(len(qmin)), "eligible": int(eligible.sum()),
                       "masked": int((~eligible).sum()), "atomic_numbers": np.unique(numbers).tolist()})
    log(f"Pool: {len(qmin)} frames, {int(eligible.sum())} eligible")
    return load_npz(path)


def ensure_features(config, root, pool):
    """Structure descriptors of every pool frame (workflow/utils/extract.py on the main GPU), z-scored."""
    path, meta = root / "features.npz", root / "features.json"
    if meta.exists():
        if sha256(path) != read_json(meta)["sha256"]:
            raise ValueError("features.npz changed")
        return load_npz(path)
    settings = config["descriptor"]
    raw = root / "features_raw.npz"
    started = time.monotonic()
    if not raw.exists():
        partial = root / "features_raw.partial.npz"
        partial.unlink(missing_ok=True)
        (root / "tmp").mkdir(exist_ok=True)
        command = [sys.executable, "-u", str(EXTRACT), str(root / "snapshot"), "--input", config["pool_xyz"],
                   "--output", str(partial), "--model", settings["model"], "--device", "cuda",
                   "--batch_size", str(settings["batch_size"]), "--pool", "mean",
                   "--tmp_feature_file", str(root / "tmp" / "structure_features.npy")]
        log("Descriptors: " + " ".join(command))
        with (root / "features.log").open("a") as handle:
            subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=True,
                           env=dict(os.environ, TQDM_DISABLE="1"))
        os.replace(partial, raw)
        log(f"Descriptors done in {time.monotonic() - started:.0f} s")
    data = load_npz(raw)
    features = data["structure_features"].astype(np.float64)
    if (features.shape[0] != len(pool["eligible"]) or not np.array_equal(data["n_atoms"], np.diff(pool["offsets"]))
            or not np.isfinite(features).all()):
        raise ValueError("descriptors do not match the pool")
    eligible = pool["eligible"]
    mean, std = features[eligible].mean(axis=0), features[eligible].std(axis=0)
    z = ((features - mean) / np.where(std > 1e-12, std, 1.0)).astype(np.float32)
    atomic_npz(path, z=z, mean=mean, std=std)
    atomic_json(meta, {"sha256": sha256(path), "raw_sha256": sha256(raw), "frames": int(features.shape[0]),
                       "dimension": int(features.shape[1]), "model": settings["model"],
                       "backend": "e3nn (workflow/utils/pfps_extract.py)", "seconds": time.monotonic() - started,
                       "normalization": "eligible-pool mean and population std; std < 1e-12 -> 1"})
    return load_npz(path)


def frame_atoms(pool, index):
    from ase import Atoms

    start, stop = pool["offsets"][index:index + 2]
    return Atoms(numbers=pool["atomic_numbers"][start:stop], positions=pool["pos"][start:stop],
                 cell=pool["cell"][index], pbc=pool["pbc"][index])


def element_set(pool, indices):
    offsets = pool["offsets"]
    return set(np.unique(np.concatenate([pool["atomic_numbers"][offsets[i]:offsets[i + 1]] for i in indices])).tolist())


# ---------------------------------------------------------------- selection

def initial_order(config, pool):
    """The initial random draw followed by its refill reserve."""
    eligible = np.flatnonzero(pool["eligible"])
    first = np.random.default_rng(config["seed"]).choice(eligible, size=config["initial_size"], replace=False)
    reserve = np.random.default_rng([config["seed"], 1]).permutation(np.setdiff1d(eligible, first))
    return [int(i) for i in first] + [int(i) for i in reserve[:2 * config["initial_size"]]]


def anchored_fps(z, anchors, pool_indices, k):
    """Up to K pool frames in k-center greedy order (workflow/utils/fps.py), anchored on ANCHORS.

    POOL_INDICES must ascend, so that ties go to the smaller pool index. Frames at zero distance from
    everything already chosen are never reached, so fewer than K may come back."""
    from workflow.utils.fps import CoreSetSelectorMemoryEfficient

    anchors = np.asarray(anchors, dtype=np.int64)
    pool_indices = np.asarray(pool_indices, dtype=np.int64)
    if not len(anchors) or not len(pool_indices) or np.any(np.diff(pool_indices) <= 0):
        raise ValueError("anchored FPS needs anchors and ascending, distinct pool indices")
    k = min(int(k), len(pool_indices))
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        picked = CoreSetSelectorMemoryEfficient(np.concatenate([z[anchors], z[pool_indices]])).select_batch(
            k=len(anchors) + k, s0=list(range(len(anchors))))
    order, seen = [], set()
    for position in picked[len(anchors):]:
        local = int(position) - len(anchors)
        if local >= 0 and local not in seen:
            seen.add(local)
            order.append(local)
    return pool_indices[np.asarray(order, dtype=np.int64)]


def choose_order(config, z, committed, candidates, scores):
    """Shortlist (most uncertain first) and its anchored-FPS labeling order."""
    count = min(config["shortlist_size"], len(candidates))
    ranking = np.lexsort((candidates, -scores))
    shortlist = candidates[ranking[:count]]
    order = [int(i) for i in anchored_fps(z, committed, np.sort(shortlist), count)]
    chosen = set(order)
    order += [int(i) for i in shortlist if int(i) not in chosen]
    return shortlist, order


# ---------------------------------------------------------------- committee

def run_committee(config, root, rd, round_number, main_job):
    from workflow.utils.cnf_qbc_slurm import active_job, run_allocation

    if all((rd / "mace" / f"seed_{seed}" / "result.json").is_file() for seed in config["mace"]["seeds"]):
        return
    active = rd / "slurm" / "active.json"
    if active.exists() and active_job(read_json(active)["job_id"]):
        raise RuntimeError("A prior committee allocation is still live; refusing duplicate submission")
    run_allocation([sys.executable, "-u", str(COMMITTEE), "committee", str(rd)],
                   rd / "slurm", gpus=4, walltime=config["slurm"]["committee_time"],
                   name=f"{config['slurm']['job_name']}-{main_job}-r{round_number:03d}")


def committee_uncertainty(config, rd, candidates):
    """pCNF-QBC's committee_scores (workflow/utils/cnf_engine.py of the snapshot), unchanged.

    It checks every member's labels, bootstrap sample, starting model (the foundation in round 1, the
    member's previous-round model later), model and predictions, the candidate order and the CPUs, and
    computes the uncertainty. An uncertainty that is zero for every candidate is refused as well."""
    from workflow.utils.cnf_engine import committee_scores

    scores, results = committee_scores(rd, config, np.asarray(candidates))
    if not np.any(scores > 0):
        raise ValueError("Degenerate committee uncertainty; refusing an arbitrary acquisition")
    return scores, results


def prune_round(rd):
    """After selection.json: keep each member's result, predictions, bootstrap.json and exported
    checkpoints/*.model, which the member of the next round starts from; drop the .pt checkpoints, the
    duplicate models/*.model, bootstrap.xyz (bootstrap.json and train.xyz rebuild it) and candidates.xyz."""
    for path in [*rd.glob("mace/seed_*/checkpoints/*.pt"), *rd.glob("mace/seed_*/models/*.model"),
                 *rd.glob("mace/seed_*/bootstrap.xyz"), rd / "candidates.xyz"]:
        path.unlink(missing_ok=True)


# ---------------------------------------------------------------- labels

def label_dir(root, index):
    return Path(root) / "labels" / f"{int(index):06d}"


def new_attempt(config, root, pool, index, number, retry_level, gpus, partition, round_number):
    calc = label_dir(root, index) / f"attempt_{number:02d}"
    pfps_vasp.write_inputs(calc, frame_atoms(pool, index), f"pFPS-QBC pool frame {index} attempt {number}",
                           Path(root) / "potcars", retry_level=retry_level, gpus=gpus,
                           meta={"pool_index": int(index), "attempt": number, "partition": partition,
                                 "round": round_number}, potcar_source=config["vasp"]["potcar_dir"])
    return calc


def classify(calc, atoms):
    """valid | numerical | oom | transient | interrupted (killed with its allocation; retried, not counted)
    | not_run (never claimed by a worker; run again as it is)."""
    worker_file = calc / "worker_result.json"
    worker = read_json(worker_file) if worker_file.exists() else None
    exitcode = calc / "vasp.exitcode"
    code = exitcode.read_text().strip() if exitcode.exists() else None
    if code == "0":  # VASP finished: its output decides, whatever happened to the worker afterwards
        try:
            label = pfps_vasp.read_label(calc, atoms)
        except Exception as error:  # damaged output of any kind counts as one failed attempt
            reason = str(error) or type(error).__name__
            return {"status": "numerical" if reason in NUMERICAL else "transient", "reason": reason}
        return {"status": "valid", "label": label}
    if worker is not None and worker.get("stalled"):
        return {"status": "transient", "reason": "stalled: OUTCAR unchanged"}
    if worker is not None and worker.get("killed"):
        return {"status": "interrupted"}
    if code is None:
        if worker is not None:
            return {"status": "transient", "reason": f"runner exit {worker.get('exit')} without vasp.exitcode"}
        started = any((calc / name).exists() for name in ("runner.log", "vasp.stdout", "OUTCAR"))
        return {"status": "interrupted" if started else "not_run"}
    stdout = calc / "vasp.stdout"
    if stdout.exists() and OOM.search(stdout.read_text(errors="replace")):
        return {"status": "oom", "reason": f"exit {code}"}
    return {"status": "transient", "reason": f"exit {code}"}


def commit_label(root, pool, index, calc, label):
    """label.npz in pCNF's single-frame layout (cnf_qbc_vasp.validate_output) and completed.json."""
    directory = label_dir(root, index)
    start, stop = pool["offsets"][index:index + 2]
    atomic_npz(directory / "label.npz", offsets=np.asarray([0, stop - start], dtype=np.int64),
               pos=pool["pos"][start:stop], atomic_numbers=pool["atomic_numbers"][start:stop], forces=label["forces"],
               cell=pool["cell"][index][None], pbc=pool["pbc"][index][None], energy=np.asarray([label["energy"]]),
               stress=np.asarray([label["stress"]]), sid=np.asarray([index], dtype=np.int64),
               energy_sigma0=np.asarray([label["energy_sigma0"]]),
               energy_without_entropy=np.asarray([label["energy_without_entropy"]]))
    request = read_json(calc / "request.json")
    worker = read_json(calc / "worker_result.json") if (calc / "worker_result.json").exists() else {}
    atomic_json(directory / "completed.json", {
        "pool_index": int(index), "attempt": calc.name, "retry_level": request["retry_level"],
        "gpus": request.get("gpus"), "partition": request.get("partition"), "label_sha256": sha256(directory / "label.npz"),
        "label_source": "VASP", "energy_convention": ENERGY_CONVENTION,
        "energy_TOTEN_eV": label["energy"], "energy_sigma0_eV": label["energy_sigma0"],
        "energy_without_entropy_eV": label["energy_without_entropy"], "electronic_steps": label["scf_steps"],
        "max_force_eV_A": label["max_force"], "vasp_version": label.get("vasp_version"),
        "vasp_seconds": worker.get("elapsed_s"), "host": worker.get("host"), "job_id": worker.get("job_id"),
        "gpu_mib_peak": worker.get("gpu_mib_peak"), "hwm_kib_peak": worker.get("hwm_kib_peak")})


def settle(root, pool, index, calc):
    """Outcome of one attempt, cached in outcome.json; a valid label is committed to the label store."""
    path = calc / "outcome.json"
    if path.exists():
        outcome = read_json(path)
    else:
        outcome = classify(calc, frame_atoms(pool, index))
        if outcome["status"] == "not_run":
            return outcome
        label = outcome.pop("label", None)
        if label is not None:
            commit_label(root, pool, index, calc, label)
        atomic_json(path, outcome)
    if outcome["status"] == "valid" and not (label_dir(root, index) / "completed.json").exists():
        commit_label(root, pool, index, calc, pfps_vasp.read_label(calc, frame_atoms(pool, index)))
    return outcome


def next_attempt(config, root, pool, index, round_number):
    """Attempt directory to run next for INDEX, or None once it is labeled or has failed for good."""
    directory = label_dir(root, index)
    if (directory / "completed.json").exists() or (directory / "failed.json").exists():
        return None
    attempts = sorted(directory.glob("attempt_*")) if directory.exists() else []
    if attempts and not (attempts[-1] / "request.json").exists():
        shutil.rmtree(attempts[-1])  # inputs never finished, so it was never launched
        attempts.pop()
    if not attempts:
        return new_attempt(config, root, pool, index, 1, 0, pfps_vasp.GPUS_PER_LABEL[int(pool["n_ru"][index])], "16V100",
                           round_number)
    history = []
    for calc in attempts:
        outcome = settle(root, pool, index, calc)
        if outcome["status"] == "not_run":
            if calc != attempts[-1]:
                raise RuntimeError(f"{calc} never ran but is not the last attempt")
            return calc
        history.append((read_json(calc / "request.json"), outcome))
    if (directory / "completed.json").exists():
        return None
    request, outcome = history[-1]
    level, gpus, partition, status = request["retry_level"], request["gpus"], request["partition"], outcome["status"]
    failure = None
    if status == "numerical":
        if level + 1 < len(pfps_vasp.SCF_RETRY):
            level += 1
        else:
            failure = f"SCF ladder exhausted ({outcome['reason']})"
    elif status == "oom":
        if gpus < 4:
            gpus = 4
        elif partition == "16V100":
            partition = "4V100"
        else:
            failure = "out of GPU memory on 4 x 32 GB"
    elif status == "transient":
        repeats = sum(1 for r, o in history if o["status"] == "transient" and
                      (r["retry_level"], r["gpus"], r["partition"]) == (level, gpus, partition))
        if repeats > config["vasp"]["max_transient_retries"]:
            failure = f"repeated failure ({outcome['reason']})"
    elif status != "interrupted":
        raise RuntimeError(f"unexpected outcome {status} of {attempts[-1]}")
    if failure is None and len(attempts) >= MAX_ATTEMPTS:
        failure = f"{len(attempts)} attempts"
    if failure is not None:
        atomic_json(directory / "failed.json", {
            "pool_index": int(index), "round": round_number, "reason": failure,
            "attempts": [{"attempt": calc.name, "retry_level": r["retry_level"], "gpus": r["gpus"],
                          "partition": r["partition"], **o} for calc, (r, o) in zip(attempts, history)]})
        log(f"Frame {index}: excluded after {len(attempts)} attempts ({failure})")
        return None
    return new_attempt(config, root, pool, index, len(attempts) + 1, level, gpus, partition, round_number)


def run_wave(config, root, rd, round_number, runs, main_job):
    """One set of VASP worker allocations for RUNS [(pool index, attempt directory)]; returns when all ended."""
    waves = rd / "waves"
    number = 1 + max((int(p.name) for p in waves.iterdir() if p.name.isdigit()), default=0) if waves.exists() else 1
    wave = waves / f"{number:02d}"
    wave.mkdir(parents=True, exist_ok=False)
    tasks = []
    for index, calc in runs:
        request = read_json(calc / "request.json")
        task = {"task": f"{int(index):06d}_{calc.name}", "calc": str(calc), "pool_index": int(index),
                "ngpu": int(request["gpus"]), "partition": request["partition"],
                "n_atoms": len(request["vasp_atom_order"]),
                "env": {} if config["vasp"]["acc_sync"] else {"PFPS_ACC_SYNC": "0"}}
        atomic_json(wave / "tasks" / f"{task['task']}.json", task)
        tasks.append(task)
    (wave / "claims").mkdir(parents=True, exist_ok=True)
    (wave / "results").mkdir(parents=True, exist_ok=True)
    helpers, stopped = [], set()
    try:
        for partition, code in (("16V100", "g"), ("4V100", "v")):
            mine = [t for t in tasks if t["partition"] == partition]
            if not mine:
                continue
            count = min(config["vasp"]["workers_per_wave"], math.ceil(sum(t["ngpu"] for t in mine) / 4), len(mine))
            for k in range(count):
                directory = wave / f"worker_{partition}_{k}"
                directory.mkdir(parents=True, exist_ok=True)
                handle = (directory / "allocate.log").open("a")
                name = f"{config['slurm']['job_name']}-{main_job}-r{round_number:03d}w{number:02d}{code}{k}"
                process = subprocess.Popen(
                    [sys.executable, "-u", str(WORKER), "allocate", str(wave), "--partition", partition,
                     "--worker", str(k), "--walltime", config["slurm"]["vasp_time"], "--name", name,
                     "--stall-seconds", str(config["vasp"]["stall_seconds"])],
                    stdout=handle, stderr=subprocess.STDOUT)
                helpers.append((process, handle, directory))
        log(f"Round {round_number}: VASP wave {number}: {len(tasks)} runs, "
            f"{sum(t['ngpu'] for t in tasks)} GPU slots, {len(helpers)} allocations")
        while any(process.poll() is None for process, _, _ in helpers):
            if all((wave / "results" / f"{t['task']}.json").exists() for t in tasks):
                for process, _, directory in helpers:
                    if process.poll() is None and directory not in stopped:
                        process.terminate()  # still queued or idle: cancel and verify release
                        stopped.add(directory)
            time.sleep(10)
    finally:
        for process, _, directory in helpers:
            if process.poll() is None:
                process.terminate()
                stopped.add(directory)
        for process, _, _ in helpers:
            try:
                process.wait(timeout=180)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for _, handle, _ in helpers:
            handle.close()
        release([directory / "command.json" for _, _, directory in helpers if (directory / "command.json").exists()])
    failed = [d.name for process, _, d in helpers if process.returncode != 0 and d not in stopped]
    if failed:
        log(f"Round {round_number}: wave {number}: allocation helpers failed: {failed} (see allocate.log)")


def label_batch(config, root, pool, rd, round_number, order, size, main_job):
    """Label the first SIZE frames of ORDER that do not fail; returns them in ORDER."""
    stagnant = 0
    while True:
        failed = {i for i in order if (label_dir(root, i) / "failed.json").exists()}
        if len(failed) > config["max_failures_per_round"]:
            raise RuntimeError(f"Round {round_number}: {len(failed)} frames failed VASP "
                               f"(limit {config['max_failures_per_round']}): {sorted(failed)}")
        batch = [i for i in order if i not in failed][:size]
        if len(batch) < size:
            raise RuntimeError(f"Round {round_number}: only {len(batch)} labelable frames left in the ordering")
        runs = []
        for index in batch:
            calc = next_attempt(config, root, pool, index, round_number)
            if calc is not None:
                runs.append((index, calc))
        if any((label_dir(root, i) / "failed.json").exists() for i in batch):
            continue  # a newly failed frame moves the batch on to the next frame of the ordering
        if not runs:
            return batch
        run_wave(config, root, rd, round_number, runs, main_job)
        outcomes = [settle(root, pool, index, calc)["status"] for index, calc in runs]
        stagnant = 0 if any(s not in ("not_run", "interrupted") for s in outcomes) else stagnant + 1
        if stagnant >= STAGNANT_WAVES:
            raise RuntimeError(f"Round {round_number}: {STAGNANT_WAVES} VASP waves in a row finished no calculation")


def labeled_atoms(root, pool, index):
    directory = label_dir(root, index)
    completed = read_json(directory / "completed.json")
    if sha256(directory / "label.npz") != completed["label_sha256"]:
        raise ValueError(f"label of pool frame {index} changed")
    label = load_npz(directory / "label.npz")
    atoms = frame_atoms(pool, index)
    atoms.info.update({"label_source": "VASP", "energy_convention": ENERGY_CONVENTION,
                       "REF_energy": float(label["energy"][0]), "REF_stress": label["stress"][0],
                       "vasp_energy_sigma0_eV": float(label["energy_sigma0"][0]),
                       "vasp_energy_without_entropy_eV": float(label["energy_without_entropy"][0]),
                       "pool_index": int(index)})
    atoms.arrays["REF_forces"] = label["forces"].copy()
    return atoms, completed


def write_training_set(root, pool, rd, committed):
    """train.xyz and the train_labels.json manifest that pCNF's verify_training_labels checks."""
    frames, labels = [], []
    for index in committed:
        atoms, completed = labeled_atoms(root, pool, index)
        frames.append(atoms)
        labels.append({"pool_index": int(index), "path": str(label_dir(root, index) / "label.npz"),
                       "sha256": completed["label_sha256"]})
    write_frames(rd / "train.xyz", frames)
    atomic_json(rd / "train_labels.json", {"label_source": "VASP", "energy_convention": ENERGY_CONVENTION,
                                           "train_sha256": sha256(rd / "train.xyz"), "labels": labels})


def frame_blocks(path):
    """The extxyz text of every frame of PATH, byte for byte."""
    lines = Path(path).read_text().splitlines(keepends=True)
    blocks, start = [], 0
    while start < len(lines):
        count = int(lines[start])
        if start + count + 2 > len(lines):
            raise ValueError(f"{path}: truncated frame at line {start + 1}")
        blocks.append("".join(lines[start:start + count + 2]))
        start += count + 2
    return blocks


def write_bootstraps(config, rd, round_number):
    """Each member's bootstrap sample of train.xyz, frozen before the committee as pCNF-QBC's
    write_bootstraps (workflow/utils/cnf_engine.py) freezes it: the same draw and the same bootstrap.json.
    bootstrap.xyz holds the drawn frames of train.xyz byte for byte, which pCNF's verify_bootstrap
    compares with the labels before a member trains or is reused."""
    from workflow.utils.cnf_qbc_common import bootstrap_positions

    selected = read_json(rd / "round.json")["selected_before"]
    blocks = frame_blocks(rd / "train.xyz")
    if len(blocks) != len(selected):
        raise ValueError(f"{rd}/train.xyz has {len(blocks)} frames for {len(selected)} labels")
    labeled_sha256 = sha256(rd / "train.xyz")
    for seed in config["mace"]["seeds"]:
        root = rd / "mace" / f"seed_{seed}"
        root.mkdir(parents=True, exist_ok=True)
        positions = bootstrap_positions(config["seed"], seed, round_number, len(selected)).tolist()
        indices = [int(selected[position]) for position in positions]
        temporary = root / f".bootstrap.xyz.{os.getpid()}.tmp"
        temporary.write_text("".join(blocks[position] for position in positions))
        os.replace(temporary, root / "bootstrap.xyz")
        record = {"seed": seed, "round": round_number, "rng_entropy": [config["seed"], seed, round_number],
                  "positions": positions, "pool_indices": indices, "distinct": len(set(indices)),
                  "labeled_sha256": labeled_sha256, "sha256": sha256(root / "bootstrap.xyz")}
        if (root / "bootstrap.json").exists() and read_json(root / "bootstrap.json") != record:
            raise ValueError(f"Bootstrap sample of seed {seed} changed on round recovery")
        atomic_json(root / "bootstrap.json", record)


def write_candidates(pool, rd, candidates):
    frames = []
    for index in candidates:
        atoms = frame_atoms(pool, int(index))
        atoms.info["pool_index"] = int(index)
        frames.append(atoms)
    write_frames(rd / "candidates.xyz", frames)


# ---------------------------------------------------------------- rounds

def load_state(root, pool):
    path = root / "state.json"
    if not path.exists():
        return {"status": "running", "records": [], "excluded": [], "committed_round": -1}
    state = read_json(path)
    indices = [row["pool_index"] for row in state["records"]]
    if len(set(indices)) != len(indices) or not pool["eligible"][np.asarray(indices, dtype=np.int64)].all():
        raise ValueError("state.json: repeated or ineligible frames")
    for index in indices:  # a committed frame must keep its validated label
        if sha256(label_dir(root, index) / "label.npz") != read_json(label_dir(root, index) / "completed.json")["label_sha256"]:
            raise ValueError(f"label of committed frame {index} changed")
    return state


def save_request(rd, request):
    if (rd / "round.json").exists():
        if read_json(rd / "round.json") != json.loads(json.dumps(request)):
            raise ValueError(f"{rd}: saved round request differs from the committed history")
    else:
        atomic_json(rd / "round.json", request)


def commit_round(config, root, state, rd, round_number, batch, order, extra, timing):
    failed = [i for i in order if (label_dir(root, i) / "failed.json").exists()]
    rows = []
    for position, index in enumerate(batch):
        completed = read_json(label_dir(root, index) / "completed.json")
        rows.append({"selection_order": len(state["records"]) + position + 1, "pool_index": int(index),
                     "acquisition_round": round_number,
                     "selection_source": "random_initial" if round_number == 0 else "pfps_qbc", **extra(index),
                     "scf_steps": completed["electronic_steps"], "retry_level": completed["retry_level"],
                     "vasp_gpus": completed["gpus"], "vasp_seconds": completed["vasp_seconds"]})
    atomic_json(rd / "result.json", {"round": round_number, "records": rows, "failed": failed, **timing,
                                     "sources": read_json(root / "sources.json")["current"]})
    state["records"] = state["records"] + rows
    state["excluded"] = sorted(set(state["excluded"]) | set(failed))
    state["committed_round"] = round_number
    atomic_json(root / "state.json", state)
    write_csv(root / "selected_progress.csv", state["records"], FIELDS)
    log(f"Round {round_number} committed: {len(state['records'])}/{config['target_size']} labeled"
        + (f", excluded {failed}" if failed else ""))


def round_zero(config, root, pool, state, main_job):
    rd = root / "rounds" / "0000"
    order = initial_order(config, pool)
    save_request(rd, {"round": 0, "initial": order[:config["initial_size"]], "reserve": order[config["initial_size"]:],
                      "seed": config["seed"], "protocol_sha256": sha256(root / "protocol.json")})
    started = time.monotonic()
    batch = label_batch(config, root, pool, rd, 0, order, config["initial_size"], main_job)
    commit_round(config, root, state, rd, 0, batch, order,
                 lambda index: {"gate_fraction": None, "candidate_count": None, "force_uncertainty": None},
                 {"labeling_seconds_since_resume": time.monotonic() - started})


def acquisition_round(config, root, pool, z, state, round_number, main_job):
    from workflow.utils.pcnf_schedule import gate_count, gate_record

    rd = root / "rounds" / f"{round_number:04d}"
    committed = [int(row["pool_index"]) for row in state["records"]]
    excluded = [int(i) for i in state["excluded"]]
    remaining = np.setdiff1d(np.flatnonzero(pool["eligible"]), np.asarray(committed + excluded, dtype=np.int64))
    gate = gate_record(len(committed), config["schedule"])
    count = gate_count(len(remaining), len(committed), config["schedule"])
    save_request(rd, {"round": round_number, "selected_before": committed, "excluded_before": excluded,
                      "n_labeled": len(committed), "qbc_weight": gate["qbc_weight"],
                      "gate_fraction": gate["gate_fraction"], "remaining": int(len(remaining)),
                      "candidate_count": int(count), "protocol_sha256": sha256(root / "protocol.json")})
    timing = {}
    if not (rd / "selection.json").exists():
        started = time.monotonic()
        if (rd / "gate.json").exists():
            if sha256(rd / "gate.npz") != read_json(rd / "gate.json")["sha256"]:
                raise ValueError(f"{rd}/gate.npz changed")
        else:
            if gate["gate_fraction"] < 1.0:
                fps_order = anchored_fps(z, committed, remaining, count)
                if len(fps_order) != count:
                    raise RuntimeError(f"gate FPS returned {len(fps_order)} of {count} frames")
            else:
                fps_order = remaining.copy()
            atomic_npz(rd / "gate.npz", candidates=np.sort(fps_order), fps_order=fps_order)
            atomic_json(rd / "gate.json", {"sha256": sha256(rd / "gate.npz"), "fps": gate["gate_fraction"] < 1.0,
                                           "count": int(count), "seconds": time.monotonic() - started})
        gate_data = load_npz(rd / "gate.npz")
        candidates = gate_data["candidates"]
        if len(candidates) != count or np.intersect1d(candidates, committed + excluded).size:
            raise ValueError(f"{rd}: gate does not match the committed history")
        manifest = rd / "train_labels.json"
        if not (manifest.exists() and read_json(manifest)["train_sha256"] == sha256(rd / "train.xyz")):
            write_training_set(root, pool, rd, committed)
        missing = element_set(pool, candidates) - element_set(pool, committed)
        if missing:
            raise ValueError(f"round {round_number}: candidates contain elements {sorted(missing)} absent from the training set")
        write_bootstraps(config, rd, round_number)
        seeds = config["mace"]["seeds"]
        if not all((rd / "mace" / f"seed_{s}" / "result.json").is_file() for s in seeds) and not (rd / "candidates.xyz").exists():
            write_candidates(pool, rd, candidates)
        log(f"Round {round_number}: N={len(committed)}, w={gate['qbc_weight']:.4f}, f={gate['gate_fraction']:.4f}, "
            f"{len(candidates)} of {len(remaining)} remaining frames gated; committee")
        committee_started = time.monotonic()
        run_committee(config, root, rd, round_number, main_job)
        committee_seconds = time.monotonic() - committee_started
        scores, members = committee_uncertainty(config, rd, candidates)
        shortlist, order = choose_order(config, z, committed, candidates, scores)
        gate_rank = {int(i): r for r, i in enumerate(gate_data["fps_order"], start=1)} if gate["gate_fraction"] < 1.0 else {}
        short_rank = {int(i): r for r, i in enumerate(shortlist, start=1)}
        order_rank = {int(i): r for r, i in enumerate(order, start=1)}
        rows = [{"pool_index": int(i), "n_ru": int(pool["n_ru"][i]), "gate_fps_rank": gate_rank.get(int(i)),
                 "force_uncertainty": float(u), "shortlist_rank": short_rank.get(int(i)),
                 "batch_fps_rank": order_rank.get(int(i))} for i, u in zip(candidates, scores)]
        write_csv(rd / "candidates.csv", rows, list(rows[0]))
        uncertainty = dict(zip((int(i) for i in candidates), (float(u) for u in scores)))
        atomic_json(rd / "selection.json", {
            "shortlist": [int(i) for i in shortlist], "order": order,
            "uncertainty": {str(i): uncertainty[i] for i in order},
            "committee_seconds_including_queue": committee_seconds,
            "members": [{"seed": m["seed"], "model": m["model"], "training_seconds": m["training_seconds"],
                         "evaluation_seconds": m["evaluation_seconds"]} for m in members],
            "selection_seconds": time.monotonic() - started})
        prune_round(rd)
    selection = read_json(rd / "selection.json")
    labeling_started = time.monotonic()
    batch = label_batch(config, root, pool, rd, round_number, selection["order"], config["batch_size"], main_job)
    timing["labeling_seconds_since_resume"] = time.monotonic() - labeling_started
    commit_round(config, root, state, rd, round_number, batch, selection["order"],
                 lambda index: {"gate_fraction": gate["gate_fraction"], "candidate_count": int(count),
                                "force_uncertainty": selection["uncertainty"][str(index)]},
                 timing)


def finalize(config, root, pool, state):
    records = state["records"]
    indices = [row["pool_index"] for row in records]
    if len(indices) != config["target_size"] or len(set(indices)) != len(indices):
        raise ValueError("final selection has the wrong size or repeats")
    frames = []
    for row in records:
        atoms, _ = labeled_atoms(root, pool, row["pool_index"])
        atoms.info.update({key: row[key] for key in ("selection_order", "acquisition_round", "selection_source",
                                                     "gate_fraction", "candidate_count", "force_uncertainty")
                           if row[key] is not None})
        frames.append(atoms)
    output = Path(config["output_xyz"])
    write_frames(output, frames)
    write_csv(output.with_suffix(".indices.csv"), records, FIELDS)
    from ase.io import read

    saved = read(output, index=":")
    if len(saved) != len(records):
        raise ValueError("final XYZ count differs from the selection")
    for atoms, row, frame in zip(saved, records, frames):
        if (atoms.info["pool_index"] != row["pool_index"] or atoms.info["selection_order"] != row["selection_order"]
                or not np.allclose(atoms.positions, frame.positions, rtol=0, atol=1e-8)
                or not np.array_equal(atoms.numbers, frame.numbers)
                or not np.allclose(atoms.arrays["REF_forces"], frame.arrays["REF_forces"], rtol=0, atol=1e-8)
                or atoms.info["REF_energy"] != frame.info["REF_energy"]):
            raise ValueError(f"final XYZ differs from the labels at selection {row['selection_order']}")
    state.update(status="complete", output_xyz=str(output), output_sha256=sha256(output),
                 output_csv=str(output.with_suffix(".indices.csv")))
    atomic_json(root / "state.json", state)
    log(f"COMPLETE: {output} ({len(records)} frames)")


def run(config, args):
    root = Path(config["workdir"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_snapshot(root)
        from workflow.utils.cnf_qbc_slurm import announce_job
        from workflow.utils.pcnf_schedule import validate_schedule

        validate_schedule(config["schedule"])
        announce_job()
        main_job = os.environ["SLURM_JOB_ID"]
        visible = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g]
        if len(visible) != 1:
            raise RuntimeError("the main workflow needs exactly one allocated GPU")
        os.environ.setdefault("NUMBA_NUM_THREADS", str(len(os.sched_getaffinity(0))))
        os.environ["TQDM_DISABLE"] = "1"
        guard_main(root, main_job)
        protocol = make_protocol(config)
        if config["expected_pool_sha256"] not in (None, protocol["pool_sha256"]):
            raise ValueError("pool checksum differs from expected_pool_sha256")
        if (root / "protocol.json").exists():
            if read_json(root / "protocol.json") != protocol:
                raise ValueError("config, pool, VASP inputs, snapshot or packages changed: use a new workdir")
        else:
            if Path(config["output_xyz"]).exists():
                raise FileExistsError("refusing to overwrite an unrelated final selection")
            atomic_json(root / "protocol.json", protocol)
        sources = check_sources(root, args.allow_source_change)

        def interrupt(signum, _frame):
            raise InterruptedError(f"main workflow received signal {signum}")

        signal.signal(signal.SIGTERM, interrupt)   # so that run_wave terminates its allocation helpers
        signal.signal(signal.SIGINT, interrupt)
        cleanup_children(root)
        pool = ensure_pool(config, root)
        z = ensure_features(config, root, pool)["z"]
        state = load_state(root, pool)
        if state.get("status") == "complete":
            log(f"Already complete: {state['output_xyz']}")
            return
        if state["committed_round"] < 0:
            round_zero(config, root, pool, state, main_job)
        while len(state["records"]) < config["target_size"]:
            if args.stop_after_round is not None and state["committed_round"] >= args.stop_after_round:
                log(f"Stopping after round {state['committed_round']} as requested "
                    f"({len(state['records'])} labels); rerun to continue")
                return
            if {name: sha256(REPO / name) for name in OWN_FILES} != sources:
                raise RuntimeError("pFPS sources changed during the run; stopped at a committed round "
                                   "(rerun with --allow-source-change to continue with them)")
            acquisition_round(config, root, pool, z, state, state["committed_round"] + 1, main_job)
        finalize(config, root, pool, state)


def submit(config, args):
    """Login-node supervisor: one 1-GPU main allocation (pCNF's helper records and verifies it)."""
    root = Path(config["workdir"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_snapshot(root)
        from workflow.utils.cnf_qbc_slurm import run_allocation

        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--config", str(args.config.resolve())]
        if args.stop_after_round is not None:
            command += ["--stop-after-round", str(args.stop_after_round)]
        if args.allow_source_change:
            command.append("--allow-source-change")
        try:
            run_allocation(command, root / "main_slurm", gpus=1, walltime=config["slurm"]["main_time"],
                           name=config["slurm"]["job_name"])
        finally:
            cleanup_children(root)


def dry_run(config):
    """Read-only preview: pool, initial draw, gate schedule, the first INCAR and the Slurm commands."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from workflow.utils.cnf_qbc_slurm import allocation_command
    from workflow.utils.pcnf_schedule import gate_count, gate_record, validate_schedule

    validate_schedule(config["schedule"])
    checksum = sha256(config["pool_xyz"])
    if config["expected_pool_sha256"] not in (None, checksum):
        raise ValueError("pool checksum differs from expected_pool_sha256")
    with open(config["pool_geometry_csv"]) as handle:
        rows = list(csv.DictReader(handle))
    qmin = np.asarray([float(row["qmin"]) for row in rows])
    n_ru = np.asarray([int(row["n_Ru"]) for row in rows])
    eligible = qmin >= config["qmin_threshold"]
    order = initial_order(config, {"eligible": eligible})
    first = order[:config["initial_size"]]
    print(f"pool {config['pool_xyz']}: {len(rows)} frames, sha256 {checksum}")
    print(f"eligible (q_min >= {config['qmin_threshold']}): {int(eligible.sum())}; masked {int((~eligible).sum())}")
    print(f"initial {len(first)} (seed {config['seed']}): Ru55 {int((n_ru[first] == 55).sum())}, "
          f"Ru135 {int((n_ru[first] == 135).sum())}: {sorted(first)}")
    print("round  N_labeled  w       f       gated (no failures)")
    labeled = config["initial_size"]
    for number in range(1, (config["target_size"] - config["initial_size"]) // config["batch_size"] + 1):
        gate = gate_record(labeled, config["schedule"])
        remaining = int(eligible.sum()) - labeled
        print(f"{number:5d}  {labeled:9d}  {gate['qbc_weight']:.4f}  {gate['gate_fraction']:.4f}  "
              f"{gate_count(remaining, labeled, config['schedule'])}")
        labeled += config["batch_size"]
    from ase.io import read

    index = first[0]
    with open(config["pool_xyz"]) as handle:
        for position in range(index + 1):
            n = int(handle.readline())
            lines = [handle.readline() for _ in range(n + 1)]
    atoms = read(io.StringIO(f"{n}\n" + "".join(lines)), format="extxyz")
    print(f"\nINCAR of pool frame {index} (Ru{n_ru[index]}, {pfps_vasp.GPUS_PER_LABEL[int(n_ru[index])]} GPUs), retry level 0:")
    print(pfps_vasp.incar_text(pfps_vasp.incar_values(atoms, f"pFPS-QBC pool frame {index} attempt 1")), end="")
    for level, extra in enumerate(pfps_vasp.SCF_RETRY[1:], start=1):
        print(f"retry level {level} replaces: {extra}")
    root = Path(config["workdir"])
    job = config["slurm"]["job_name"]
    print("\nmain allocation (from --submit on the login node):")
    print(" ".join(allocation_command([sys.executable, "-u", str(Path(__file__).resolve()), "--config", "CONFIG"],
                                      gpus=1, walltime=config["slurm"]["main_time"], name=job)))
    print("committee allocation per round:")
    print(" ".join(allocation_command([sys.executable, "-u", str(COMMITTEE), "committee", str(root / "rounds/NNNN")], gpus=4,
                                      walltime=config["slurm"]["committee_time"], name=f"{job}-MAIN-rNNN")))
    print(f"VASP worker allocations per wave (up to {config['vasp']['workers_per_wave']}, each started by "
          f"pfps_worker.py allocate on the main node):")
    import pfps_worker

    for partition, code in (("16V100", "g"), ("4V100", "v")):
        worker = [sys.executable, "-u", str(WORKER), "vasp", str(root / "rounds/NNNN/waves/WW"), "--partition",
                  partition, "--worker", "K", "--walltime-seconds", str(pfps_worker.seconds(config["slurm"]["vasp_time"])),
                  "--stall-seconds", str(config["vasp"]["stall_seconds"])]
        build = allocation_command if partition == "16V100" else pfps_worker.allocation_4v100
        if partition == "4V100":
            print("  out-of-memory fallback, 32 GB cards:")
        print(" ".join(build(worker, gpus=4, walltime=config["slurm"]["vasp_time"], name=f"{job}-MAIN-rNNNwWW{code}K")))


def main():
    parser = argparse.ArgumentParser(description="pFPS-QBC with VASP labels")
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="read-only preview, login node")
    mode.add_argument("--submit", action="store_true", help="supervise a new 1-GPU main allocation, login node")
    parser.add_argument("--stop-after-round", type=int, help="stop once this round is committed")
    parser.add_argument("--allow-source-change", action="store_true",
                        help="continue a run although the pFPS files (OWN_FILES) changed (recorded in sources.json)")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.dry_run:
        dry_run(config)
        return
    tmp = Path(config["workdir"]) / "tmp"  # TMPDIR of this process and the processes it starts
    tmp.mkdir(parents=True, exist_ok=True)
    for name in ("TMPDIR", "TMP", "TEMP"):
        os.environ[name] = str(tmp)
    if args.submit:
        submit(config, args)
    else:
        run(config, args)


if __name__ == "__main__":
    main()
