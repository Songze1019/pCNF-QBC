"""Configuration, packed data and deterministic selection for CNF and progressive CNF-QBC."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from workflow.utils.pcnf_schedule import SCHEDULE_DEFAULTS, validate_schedule

REPO = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "pool_xyz": None, "workdir": None, "output_xyz": None,
    "initial_size": 1, "target_size": 128, "seed": 42,
    "candidate_fraction": 1.0,
    "uncertainty_metric": "force_std_mean",   # U_F: atom mean of the committee force standard deviation
    "label_source": "VASP", "expected_pool_sha256": None,
    "initial_indices": None,      # explicit initial pool indices instead of the seeded random draw
    "label_backend": "vasp",      # vasp (one step on the main GPU) | vasp_two_step (seed + hybrid, 4-GPU job)
    "vasp": {"incar": None, "kpoints": None, "potcar": None,
             "module": None, "binary": "vasp_gam", "dipol_mode": "geometry_center",
             "incar_seed": None, "wrapper": None, "reuse_roots": []},
    "cnf": {
        "epochs": 50, "seed": 42, "batch_size": 128, "eval_batch_size": 128,
        "steps": 200, "probes": 1, "pbc": False, "hidden_channels": 128,
        "num_layers": 4, "num_rbf": 64, "cutoff": 5.0, "num_elements": 83,
        "prior_std": 1.0, "lr": 0.0005, "loss_type": "mse",
        "cutoff_mode": "smooth", "allow_legacy_cutoff": False,
        "nll_gpus": 1,            # 1: main GPU; a multiple of 4: concurrent four-GPU NLL allocations
        "warm_start": True,       # continue each round from the previous round's CNF parameters
    },
    # Fine-tuning settings shared by the committee and the final potential.
    "mace": {
        "init_mode": "scratch", "foundation_model": None,
        "seeds": [0, 1, 2, 3],
        "epochs": 20,             # committee epochs per round, continuing from the previous round
        "batch_size": 4,
        "eval_batch_size": 32, "lr": None, "r_max": 6.0,
        "hidden_irreps": "32x0e + 32x1o", "energy_weight": 100.0,
        "forces_weight": 1000.0, "stress_weight": 0.0, "enable_cueq": False,
        "e0s": "average",         # or {atomic number: isolated-atom energy in eV}
    },
    "slurm": {"main_time": "2-00:00:00", "committee_time": "01:00:00",
              "job_name": "cnf-qbc", "nll_time": "02:00:00", "label_time": "01:00:00"},
}
# pCNF-QBC only: fine-tune the final potential on all selected configurations.
FINAL_DEFAULTS = {
    "enabled": True,
    "max_epochs": 200,            # the exported weights are those of the best validation epoch
    "valid_fraction": 0.1,        # random hold-out from the selected set when valid_xyz is null
    "valid_xyz": None,            # optional labeled validation set instead of the hold-out
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text())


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


def load_config(path, method):
    import yaml

    if method not in ("cnf", "pcnf_qbc"):
        raise ValueError(f"Unknown acquisition method: {method}")
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError("Config must be a YAML mapping")
    config = json.loads(json.dumps(DEFAULTS))
    if method == "pcnf_qbc":
        # The gate width comes from the schedule; a fixed fraction would be silently ignored.
        if "candidate_fraction" in raw:
            raise ValueError("pcnf_qbc derives the density gate from schedule; remove candidate_fraction")
        del config["candidate_fraction"]
        config["schedule"] = dict(SCHEDULE_DEFAULTS)
        config["final"] = dict(FINAL_DEFAULTS)
        config["mace"]["init_mode"] = "finetune"
    for key, value in raw.items():
        if key not in config:
            raise ValueError(f"Unknown config key: {key}")
        if isinstance(config[key], dict):
            if not isinstance(value, dict) or set(value) - set(config[key]):
                raise ValueError(f"Unknown or invalid {key} settings")
            config[key].update(value)
        else:
            config[key] = value
    config["method"] = method
    if method == "cnf" and config["candidate_fraction"] != 1.0:
        raise ValueError(f"{method} searches the full remaining pool; candidate_fraction must be 1.0")
    if method == "pcnf_qbc":
        validate_schedule(config["schedule"])
    if config["cnf"]["loss_type"] != "mse":
        raise ValueError("cnf.loss_type must be 'mse'")
    if config["cnf"]["cutoff_mode"] not in ("smooth", "legacy"):
        raise ValueError("cnf.cutoff_mode must be smooth or legacy")
    if type(config["cnf"]["allow_legacy_cutoff"]) is not bool:
        raise ValueError("cnf.allow_legacy_cutoff must be a boolean")
    if type(config["cnf"]["warm_start"]) is not bool:
        raise ValueError("cnf.warm_start must be a boolean")
    if (config["cnf"]["cutoff_mode"] == "legacy"
            and not config["cnf"]["allow_legacy_cutoff"]):
        raise ValueError("legacy CNF requires cnf.allow_legacy_cutoff: true")
    for key in ("pool_xyz", "workdir", "output_xyz"):
        if not config[key] and key != "output_xyz":
            raise ValueError(f"Missing {key}")
        if config[key]:
            config[key] = str((path.parent / config[key]).resolve())
    if not config["output_xyz"]:
        config["output_xyz"] = str(Path(config["workdir"]) / "selected.xyz")
    if not Path(config["pool_xyz"]).is_file():
        raise FileNotFoundError(config["pool_xyz"])
    if config["pool_xyz"] == config["output_xyz"]:
        raise ValueError("Output must not overwrite the pool")
    if config["label_source"] != "VASP":
        raise ValueError("CNF-QBC requires VASP labels; pool/teacher labels are never used")
    for key in ("incar", "kpoints", "potcar"):
        if not config["vasp"][key]:
            raise ValueError(f"Explicit vasp.{key} is required before submission")
        config["vasp"][key] = str((path.parent / config["vasp"][key]).resolve())
        if not Path(config["vasp"][key]).is_file():
            raise FileNotFoundError(config["vasp"][key])
    if config["label_backend"] not in ("vasp", "vasp_two_step"):
        raise ValueError("label_backend must be vasp or vasp_two_step")
    if config["label_backend"] == "vasp_two_step":
        for key in ("incar_seed", "wrapper"):
            if not config["vasp"][key]:
                raise ValueError(f"vasp_two_step requires vasp.{key}")
            config["vasp"][key] = str((path.parent / config["vasp"][key]).resolve())
            if not Path(config["vasp"][key]).is_file():
                raise FileNotFoundError(config["vasp"][key])
        if not isinstance(config["vasp"]["reuse_roots"], list):
            raise ValueError("vasp.reuse_roots must be a list of earlier campaign directories")
        config["vasp"]["reuse_roots"] = [str((path.parent / root).resolve()) for root in config["vasp"]["reuse_roots"]]
        for root in config["vasp"]["reuse_roots"]:
            if not (Path(root) / "input-manifest.json").is_file() or not (Path(root) / "labels").is_dir():
                raise FileNotFoundError(f"Not a labeling campaign directory: {root}")
    elif config["vasp"]["incar_seed"] or config["vasp"]["wrapper"] or config["vasp"]["reuse_roots"]:
        raise ValueError("vasp.incar_seed, wrapper and reuse_roots are only used by label_backend: vasp_two_step")
    from workflow.utils.cnf_qbc_vasp import input_protocol
    input_protocol(config)  # CPU-only validation; fail before allocating resources.
    for key in ("initial_size", "target_size"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["initial_size"] > config["target_size"]:
        raise ValueError("initial_size exceeds target_size")
    explicit = config["initial_indices"]
    if explicit is not None and (not isinstance(explicit, list) or len(explicit) != config["initial_size"]
                                 or any(type(index) is not int or index < 0 for index in explicit)
                                 or len(set(explicit)) != len(explicit)):
        raise ValueError("initial_indices must list initial_size distinct nonnegative pool indices")
    nll_gpus = config["cnf"]["nll_gpus"]
    if type(nll_gpus) is not int or nll_gpus < 1 or (nll_gpus > 1 and nll_gpus % 4):
        raise ValueError("cnf.nll_gpus must be 1 (main GPU) or a multiple of 4 (four-GPU allocations)")
    if config["uncertainty_metric"] not in ("force_std_p95", "force_std_mean"):
        raise ValueError("Use a force-based uncertainty metric")
    sections = ("cnf",) if method == "cnf" else ("cnf", "mace")
    for section in sections:
        for key in ("epochs", "batch_size", "eval_batch_size"):
            if type(config[section][key]) is not int or config[section][key] < 1:
                raise ValueError(f"{section}.{key} must be positive integer")
    for key in ("steps", "probes"):
        if type(config["cnf"][key]) is not int or config["cnf"][key] < 1:
            raise ValueError(f"cnf.{key} must be positive integer")
    if method == "cnf":
        return config
    mace = config["mace"]
    if len(mace["seeds"]) != 4 or len(set(mace["seeds"])) != 4:
        raise ValueError("This 1+4 GPU workflow requires four distinct MACE seeds")
    if any(type(seed) is not int or seed < 0 for seed in mace["seeds"]):
        raise ValueError("MACE seeds must be nonnegative integers")
    if mace["init_mode"] == "finetune":
        if not mace["foundation_model"]:
            raise ValueError("finetune requires mace.foundation_model")
        mace["foundation_model"] = str((path.parent / mace["foundation_model"]).resolve())
        if not Path(mace["foundation_model"]).is_file():
            raise FileNotFoundError(mace["foundation_model"])
    elif mace["init_mode"] != "scratch" or mace["foundation_model"] is not None:
        raise ValueError("scratch must not specify a foundation_model")
    if mace["lr"] is None:
        mace["lr"] = 0.01 if mace["init_mode"] == "scratch" else 0.0001
    for key in ("lr", "energy_weight", "forces_weight", "stress_weight"):
        if isinstance(mace[key], str):
            raise ValueError(f"mace.{key} must be a number; YAML reads 1e-3 as text, write 0.001")
        if type(mace[key]) not in (int, float) or not math.isfinite(mace[key]) or mace[key] < 0:
            raise ValueError(f"mace.{key} must be a nonnegative number")
    if mace["lr"] <= 0 or mace["forces_weight"] <= 0:
        raise ValueError("mace.lr and mace.forces_weight must be positive")
    final = config["final"]
    if type(final["enabled"]) is not bool:
        raise ValueError("final.enabled must be a boolean")
    if type(final["max_epochs"]) is not int or final["max_epochs"] < 1:
        raise ValueError("final.max_epochs must be a positive integer")
    if type(final["valid_fraction"]) not in (int, float) or not 0 < final["valid_fraction"] < 1:
        raise ValueError("final.valid_fraction must lie strictly between 0 and 1")
    if final["valid_xyz"] is not None:
        final["valid_xyz"] = str((path.parent / final["valid_xyz"]).resolve())
        if not Path(final["valid_xyz"]).is_file():
            raise FileNotFoundError(final["valid_xyz"])
    if mace["e0s"] != "average":
        if not isinstance(mace["e0s"], dict) or not mace["e0s"]:
            raise ValueError("mace.e0s must be 'average' or a mapping {atomic number: energy in eV}")
        normalized = {}
        for z, value in mace["e0s"].items():
            if type(z) is bool or type(value) is bool or not str(z).isdigit() or not np.isfinite(float(value)):
                raise ValueError("mace.e0s needs integer atomic numbers and finite energies")
            normalized[str(int(z))] = float(value)
        mace["e0s"] = dict(sorted(normalized.items(), key=lambda item: int(item[0])))
    return config


def source_hashes():
    paths = [Path(__file__), REPO / "workflow/utils/cnf_engine.py", REPO / "workflow/cnf.py",
             REPO / "workflow/pcnf_qbc.py", REPO / "workflow/utils/pcnf_schedule.py",
             REPO / "workflow/utils/cnf_qbc_worker.py",
             REPO / "workflow/utils/cnf_qbc_slurm.py",
             REPO / "workflow/utils/cnf_qbc_vasp.py",
             REPO / "workflow/utils/cnf_qbc_vasp.sh",
             REPO / "workflow/utils/vasp_two_step.py",
             REPO / "workflow/utils/vasp_two_step.sh",
             REPO / "workflow/utils/fps_qbc_ops.py", REPO / "src/train.py",
             REPO / "src/estimate.py"]
    paths += list((REPO / "src/model").glob("*.py"))
    return {str(path.relative_to(REPO)): sha256(path) for path in sorted(paths)}


def initial_indices(config, size):
    explicit = config.get("initial_indices")
    if explicit is not None:
        if any(not 0 <= int(index) < size for index in explicit):
            raise ValueError("initial_indices lie outside the pool")
        return [int(index) for index in explicit]
    rng = np.random.default_rng(config["seed"])
    if config["initial_size"] == 1:
        return [int(rng.choice(size))]
    return rng.choice(size, size=config["initial_size"], replace=False).tolist()


def candidate_indices(nll, selected, fraction):
    nll = np.asarray(nll)
    if nll.ndim != 1 or not np.isfinite(nll).all():
        raise ValueError("NLL must be a finite 1-D array")
    mask = np.ones(len(nll), dtype=bool)
    mask[np.asarray(selected, dtype=int)] = False
    remaining = np.flatnonzero(mask)
    if not len(remaining):
        raise ValueError("No remaining candidates")
    count = max(1, math.floor(len(remaining) * fraction))
    return remaining[np.lexsort((remaining, -nll[remaining]))[:count]]


def acquire(candidates, scores):
    candidates, scores = np.asarray(candidates), np.asarray(scores)
    if scores.shape != candidates.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid committee uncertainty")
    # Equal uncertainty goes to the earlier candidate: gated candidates are in descending NLL
    # (then pool index) order, and an ungated pool is in pool-index order.
    return int(candidates[np.lexsort((np.arange(len(candidates)), -scores))[0]])


def bootstrap_positions(seed, member_seed, round_number, size):
    """One committee member's bootstrap sample: `size` draws with replacement from the labeled set."""
    if size < 1:
        raise ValueError("Bootstrap needs at least one labeled configuration")
    return np.random.default_rng([int(seed), int(member_seed), int(round_number)]).integers(0, size, size=size)


def foundation_source(config):
    """The pretrained model that fine-tuning starts from (no model in scratch mode)."""
    if config["mace"]["init_mode"] == "finetune":
        return {"kind": "foundation", "round": None, "path": config["mace"]["foundation_model"],
                "sha256": sha256(config["mace"]["foundation_model"])}
    return {"kind": "scratch", "round": None, "path": None, "sha256": None}


def committee_source(round_dir, config, seed):
    """Initial parameters of one committee member in this round.

    Round 1 starts from the foundation model (or a random initialization in scratch mode); every
    later round continues from the same member's exported model of the previous round.
    """
    round_dir = Path(round_dir)
    number = int(round_dir.name)
    if number > 1:
        result = read_json(round_dir.parent / f"{number - 1:04d}" / "mace" / f"seed_{seed}" / "result.json")
        return {"kind": "previous_round", "round": number - 1, "path": result["model"],
                "sha256": result["model_sha256"]}
    return foundation_source(config)


def nll_batch_starts(size, batch_size):
    """Fixed evaluation batches over the whole pool in pool order."""
    return list(range(0, size, batch_size))


def slot_batches(size, batch_size, slot, slots):
    """Batches evaluated by one GPU slot of a sharded NLL: batch b goes to slot b mod slots."""
    return [b for b in range(len(nll_batch_starts(size, batch_size))) if b % slots == slot]


def merge_nll_parts(directory, size, batch_size, slots):
    """Assemble per-slot NLL parts; every pool frame must be covered exactly once with a finite value."""
    starts = nll_batch_starts(size, batch_size)
    nll = np.full(size, np.nan, dtype=np.float32)
    covered = np.zeros(size, dtype=bool)
    for slot in range(slots):
        path = Path(directory) / f"slot_{slot:02d}.npz"
        record = read_json(path.with_suffix(".json"))
        if sha256(path) != record["sha256"]:
            raise ValueError(f"NLL part changed after completion: {path}")
        part = load_npz(path)
        if part["meta"].tolist() != [size, batch_size, slots, slot]:
            raise ValueError(f"NLL part {path} was computed for a different layout")
        batches = part["batch"].tolist()
        if batches != slot_batches(size, batch_size, slot, slots):
            raise ValueError(f"NLL part {path} covers the wrong batches")
        expected = (np.concatenate([np.arange(starts[b], min(size, starts[b] + batch_size)) for b in batches])
                    if batches else np.zeros(0, dtype=np.int64))
        if not np.array_equal(part["pool_index"], expected) or len(part["nll"]) != len(expected):
            raise ValueError(f"NLL part {path} has inconsistent pool indices")
        if covered[expected].any():
            raise ValueError("NLL parts overlap")
        nll[expected] = part["nll"]
        covered[expected] = True
    if not covered.all() or not np.isfinite(nll).all():
        raise ValueError("Sharded NLL is incomplete or nonfinite")
    return nll


def pack_pool(config, path):
    """Only called inside Slurm; import geometry, NEVER the pool's ML labels."""
    from ase.io import iread
    from workflow.utils.cnf_qbc_vasp import input_protocol, ordered_geometry

    vasp = input_protocol(config)
    offsets, pos, numbers, forces, cells, pbcs, energies, info, global_ids = [0], [], [], [], [], [], [], [], []
    for index, atoms in enumerate(iread(config["pool_xyz"], index=":")):
        energy = np.nan
        force = np.full((len(atoms), 3), np.nan)
        if not np.isfinite(atoms.positions).all() or len(atoms) < 2:
            raise ValueError(f"Invalid coordinates at pool index {index}")
        if config["cnf"]["pbc"] != bool(np.all(atoms.pbc)) or (np.any(atoms.pbc) and not np.all(atoms.pbc)):
            raise ValueError("CNF pbc setting must match every frame; mixed PBC is unsupported")
        if atoms.numbers.max() > config["cnf"]["num_elements"]:
            raise ValueError("cnf.num_elements does not cover this dataset")
        if not np.isfinite(atoms.cell.array).all() or abs(atoms.cell.volume) < 1e-8:
            raise ValueError("VASP needs an explicit, nonzero cell on every pool frame")
        ordered_geometry(atoms, vasp["incar"], vasp["potcar_species"])
        offsets.append(offsets[-1] + len(atoms))
        pos.append(atoms.positions.copy())
        numbers.append(atoms.numbers.copy())
        forces.append(force)
        cells.append(np.asarray(atoms.cell))
        pbcs.append(atoms.pbc.copy())
        energies.append(float(energy))
        global_ids.append(int(atoms.info.get("global_frame_index", index)))
        # Do not carry teacher energies, forces or ambiguous label metadata.
        info.append("{}")
    count = len(energies)
    if count < config["target_size"]:
        raise ValueError("target_size exceeds pool size")
    atomic_npz(path, offsets=np.asarray(offsets, dtype=np.int64), pos=np.concatenate(pos),
               atomic_numbers=np.concatenate(numbers), forces=np.concatenate(forces),
               cell=np.asarray(cells), pbc=np.asarray(pbcs), energy=np.asarray(energies),
               stress=np.full((count, 3, 3), np.nan), sid=np.arange(count),
               global_frame_index=np.asarray(global_ids), info_json=np.asarray(info))


def pool_atoms(pool, index, labels=True):
    from ase import Atoms

    start, stop = pool["offsets"][index:index + 2]
    atoms = Atoms(numbers=pool["atomic_numbers"][start:stop], positions=pool["pos"][start:stop],
                  cell=pool["cell"][index], pbc=pool["pbc"][index])
    if labels:
        if (not np.isfinite(pool["energy"][index])
                or not np.isfinite(pool["forces"][start:stop]).all()
                or "label_source" not in pool or pool["label_source"][index] != "VASP"):
            raise ValueError(f"Pool index {index} has no validated VASP label")
        atoms.info.update(json.loads(str(pool["info_json"][index])))
        atoms.info.pop("energy", None)
        atoms.info["REF_energy"] = float(pool["energy"][index])
        atoms.arrays["REF_forces"] = pool["forces"][start:stop].copy()
        atoms.info["label_source"] = "VASP"
        atoms.info["energy_convention"] = "VASP_TOTEN_force_consistent"
        atoms.info["vasp_energy_sigma0_eV"] = float(pool["energy_sigma0"][index])
        atoms.info["vasp_energy_without_entropy_eV"] = float(pool["energy_without_entropy"][index])
        atoms.info["REF_stress"] = pool["stress"][index].copy()
    atoms.info["pool_index"] = int(index)
    atoms.info["global_frame_index"] = int(pool["global_frame_index"][index])
    return atoms


def write_xyz(path, pool, indices, labels=True, records=None):
    from ase.io import write

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [pool_atoms(pool, int(index), labels=labels) for index in indices]
    if records is not None:
        for frame, record in zip(frames, records, strict=True):
            frame.info.update({key: value for key, value in record.items() if value is not None})
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    write(temporary, frames, format="extxyz")
    os.replace(temporary, path)


def clean_slurm_env(env=None):
    """Nested srun must create a NEW allocation, never a step of the CNF job."""
    env = dict(os.environ if env is None else env)
    for key in list(env):
        if key.startswith(("SLURM_", "SRUN_", "SBATCH_")) or key in ("CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
            env.pop(key)
    return env


def thread_env(env=None, threads=8):
    env = dict(os.environ if env is None else env)
    env.update(OMP_NUM_THREADS=str(threads), OMP_THREAD_LIMIT=str(threads),
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               OMP_DYNAMIC="FALSE", OMP_MAX_ACTIVE_LEVELS="1", MKL_DYNAMIC="FALSE", PYTHONUNBUFFERED="1",
               MALLOC_ARENA_MAX="2", MPLBACKEND="Agg", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    return env


def cpu_groups(allowed, workers=4, per_worker=8, topology=None):
    """Disjoint groups of physical cores, including SMT siblings together."""
    groups = {}
    for cpu in sorted(allowed):
        if topology is None:
            root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
            key = (root.joinpath("physical_package_id").read_text().strip(),
                   root.joinpath("core_id").read_text().strip())
        else:
            key = topology[cpu]
        groups.setdefault(key, []).append(cpu)
    result = [[] for _ in range(workers)]
    for group in groups.values():
        suitable = [i for i in range(workers) if len(result[i]) + len(group) <= per_worker]
        if suitable:
            result[min(suitable, key=lambda i: len(result[i]))].extend(group)
    if any(not group for group in result):
        raise RuntimeError("Not enough distinct physical CPU cores for all GPU workers")
    return result
