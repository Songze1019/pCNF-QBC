"""GPU workers for the CNF and progressive CNF-QBC workflows."""
from __future__ import annotations

import argparse
import gc
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from workflow.utils.cnf_qbc_common import (
    atomic_json, atomic_npz, bootstrap_positions, committee_source, cpu_groups, foundation_source, load_npz,
    nll_batch_starts, read_json, sha256, slot_batches, thread_env,
)
from workflow.utils.cnf_qbc_slurm import announce_job
from workflow.utils.cnf_qbc_vasp import verify_training_labels


def setup_cpu(cpus=None):
    allowed = os.sched_getaffinity(0)
    cpus = set(cpus) if cpus is not None else set(cpu_groups(allowed, workers=1)[0])
    if not cpus or not cpus <= allowed:
        raise ValueError(f"Requested CPUs {cpus} outside allocation {allowed}")
    os.sched_setaffinity(0, cpus)
    os.environ.update(thread_env(threads=min(8, len(cpus))))
    import torch
    torch.set_num_threads(min(8, len(cpus)))
    torch.set_num_interop_threads(1)
    return sorted(cpus)


def require_gpus(count):
    announce_job()
    import torch
    if torch.cuda.device_count() != count:
        raise RuntimeError(f"Expected {count} visible GPUs, got {torch.cuda.device_count()}")


def flow_batch(pool, indices, pbc):
    import torch
    from mace.tools.torch_geometric import Batch
    from src.model.utils import AtomicData

    class PackedAtomicData(AtomicData):
        @classmethod
        def from_dict(cls, mapping):
            # Vendored PyG calls cls() without AtomicData's required fields.
            return cls(**mapping)

    samples = []
    for index in indices:
        start, stop = pool["offsets"][index:index + 2]
        pos = pool["pos"][start:stop].copy()
        if not pbc:
            pos -= pos.mean(axis=0)
        pos = torch.tensor(pos, dtype=torch.float32)
        z = torch.tensor(pool["atomic_numbers"][start:stop], dtype=torch.long)
        samples.append(PackedAtomicData.from_dict({
            "node_attrs": z, "atomic_numbers": z, "positions": pos, "pos": pos,
            "edge_index": torch.empty((2, 0), dtype=torch.long),
            "shifts": torch.empty((0, 3)), "unit_shifts": torch.empty((0, 3)),
            "cell": torch.tensor(pool["cell"][index], dtype=torch.float32),
            "pbc": torch.tensor(pool["pbc"][index], dtype=torch.bool),
        }))
    return Batch.from_data_list(samples)


def previous_cnf(round_dir):
    """The previous round's trained CNF, whose parameters this round continues from (None in round 1)."""
    number = int(round_dir.name)
    if number <= 1:
        return None
    previous = round_dir.parent / f"{number - 1:04d}"
    for name in ("cnf_train.json", "cnf.json"):
        if (previous / name).is_file():
            record = read_json(previous / name)
            if sha256(record["checkpoint"]) != record["checkpoint_sha256"]:
                raise ValueError(f"The CNF checkpoint of round {number - 1} changed")
            return {"checkpoint": record["checkpoint"], "sha256": record["checkpoint_sha256"]}
    raise FileNotFoundError(f"Round {number - 1} has no trained CNF to continue from")


def _train_cnf(round_dir, config):
    """Train this round's CNF, or reuse a fully trained checkpoint: (checkpoint, seconds, reused, init)."""
    import torch
    from src.train import DEFAULT_CONFIG, run_training

    settings = config["cnf"]
    init = previous_cnf(round_dir) if settings["warm_start"] else None
    train_size = len(read_json(round_dir / "round.json")["selected_before"])
    train_config = {
        **DEFAULT_CONFIG,
        **{key: value for key, value in settings.items() if key in DEFAULT_CONFIG},
        "data_path": str(round_dir / "train.xyz"), "out_root": str(round_dir / "cnf"),
        "max_epochs": settings["epochs"], "batch_size": min(settings["batch_size"], train_size),
        "carry_over_batch_sampler": True, "num_workers": 0,
        "checkpoint_every_n_epochs": settings["epochs"], "print_every_n_epochs": settings["epochs"],
        "nll_every_n_epochs": 0, "sample_every_n_epochs": 0,
        "enable_progress_bar": False, "log_every_n_steps": 100,
        "init_checkpoint": init["checkpoint"] if init else None,
    }
    started = time.monotonic()
    # If a prior evaluation was interrupted, reuse only a fully trained checkpoint
    # that started from the same parameters.
    checkpoint = None
    for path in sorted((round_dir / "cnf").glob("*/checkpoints/last.ckpt"), reverse=True):
        try:
            if (torch.load(path, map_location="cpu", weights_only=False)["epoch"] == settings["epochs"] - 1
                    and read_json(path.parents[1] / "config.json").get("init_checkpoint")
                    == train_config["init_checkpoint"]):
                checkpoint = path
                break
        except (EOFError, RuntimeError, KeyError, OSError, ValueError):
            continue
    reused = checkpoint is not None
    if checkpoint is None:
        checkpoint = run_training(train_config) / "checkpoints/last.ckpt"
    if torch.load(checkpoint, map_location="cpu", weights_only=False)["epoch"] != settings["epochs"] - 1:
        raise RuntimeError("CNF did not finish the requested epochs")
    return checkpoint, time.monotonic() - started, reused, init


def cnf(round_dir, config, evaluate=True):
    """Train the CNF; with evaluate=False stop after training (sharded NLL evaluates elsewhere)."""
    import numpy as np
    import torch
    from src.estimate import _batch_nll, _load_model, _seed_everything

    settings = config["cnf"]
    result_path = round_dir / "cnf.json"
    if result_path.exists():
        result = read_json(result_path)
        if sha256(result["checkpoint"]) != result["checkpoint_sha256"]:
            raise ValueError("Changed CNF checkpoint")
        if sha256(round_dir / "nll.npz") != result["nll_sha256"]:
            raise ValueError("Changed cached NLL")
        return
    if not evaluate:
        train_path = round_dir / "cnf_train.json"
        if train_path.exists():
            record = read_json(train_path)
            if sha256(record["checkpoint"]) != record["checkpoint_sha256"]:
                raise ValueError("Changed CNF checkpoint")
            return
        checkpoint, train_seconds, reused, init = _train_cnf(round_dir, config)
        atomic_json(train_path, {
            "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint), "epochs": settings["epochs"],
            "initialized_from": init, "train_seconds": train_seconds, "training_reused": reused,
            "cpu_affinity": sorted(os.sched_getaffinity(0)), "torch_threads": torch.get_num_threads(),
        })
        return
    checkpoint, train_seconds, reused, init = _train_cnf(round_dir, config)
    gc.collect()
    torch.cuda.empty_cache()
    pool = load_npz(Path(config["workdir"]) / "pool.npz")
    model = _load_model(checkpoint, torch.device("cuda"),
                        allow_legacy_cutoff=settings.get("allow_legacy_cutoff", False))
    if model.cutoff_mode != settings.get("cutoff_mode", "smooth"):
        raise ValueError("CNF checkpoint cutoff mode differs from the configured mode")
    _seed_everything(settings["seed"])
    values = []
    torch.cuda.synchronize()
    started = time.monotonic()
    size = len(pool["energy"])
    for first in range(0, size, settings["eval_batch_size"]):
        stop = min(size, first + settings["eval_batch_size"])
        # Edges are recomputed by BaseFlow at each ODE step; no cached graph list.
        batch = flow_batch(pool, range(first, stop), settings["pbc"])
        nll, _, _ = _batch_nll(model, batch, settings["steps"], settings["probes"])
        values.append(nll.cpu().numpy().astype(np.float32))
        if not np.isfinite(values[-1]).all():
            raise FloatingPointError(f"Nonfinite NLL at batch starting {first}")
        batch.cpu()
        if first % (10 * settings["eval_batch_size"]) == 0:
            print(f"NLL {stop}/{size}", flush=True)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    atomic_npz(round_dir / "nll.npz", nll=np.concatenate(values), pool_index=np.arange(size))
    atomic_json(result_path, {
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "cutoff_mode": model.cutoff_mode, "initialized_from": init,
        "epochs": settings["epochs"], "train_seconds": train_seconds,
        "training_reused": reused, "evaluation_seconds": elapsed,
        "nll_sha256": sha256(round_dir / "nll.npz"),
        "cpu_affinity": sorted(os.sched_getaffinity(0)), "torch_threads": torch.get_num_threads(),
    })


def nll_part(round_dir, config, slot, slots):
    """One GPU of a sharded NLL: batches b with b mod slots == slot, each seeded with cnf.seed + b."""
    import numpy as np
    import torch
    from src.estimate import _batch_nll, _load_model, _seed_everything

    settings = config["cnf"]
    out = round_dir / "nll_parts" / f"slot_{slot:02d}.npz"
    if out.with_suffix(".json").exists():
        if sha256(out) != read_json(out.with_suffix(".json"))["sha256"]:
            raise ValueError(f"Changed NLL part {out}")
        return
    train = read_json(round_dir / "cnf_train.json")
    if sha256(train["checkpoint"]) != train["checkpoint_sha256"]:
        raise ValueError("Changed CNF checkpoint")
    pool = load_npz(Path(config["workdir"]) / "pool.npz")
    size, batch_size = len(pool["energy"]), settings["eval_batch_size"]
    model = _load_model(Path(train["checkpoint"]), torch.device("cuda"),
                        allow_legacy_cutoff=settings.get("allow_legacy_cutoff", False))
    if model.cutoff_mode != settings.get("cutoff_mode", "smooth"):
        raise ValueError("CNF checkpoint cutoff mode differs from the configured mode")
    starts = nll_batch_starts(size, batch_size)
    batches = slot_batches(size, batch_size, slot, slots)
    values, indices = [], []
    torch.cuda.synchronize()
    started = time.monotonic()
    for number in batches:
        first = starts[number]
        stop = min(size, first + batch_size)
        _seed_everything(settings["seed"] + number)      # probes depend on the batch, not on the shard layout
        batch = flow_batch(pool, range(first, stop), settings["pbc"])
        nll, _, _ = _batch_nll(model, batch, settings["steps"], settings["probes"])
        value = nll.cpu().numpy().astype(np.float32)
        if not np.isfinite(value).all():
            raise FloatingPointError(f"Nonfinite NLL in batch {number}")
        values.append(value)
        indices.append(np.arange(first, stop))
        batch.cpu()
        print(f"NLL slot {slot}/{slots}: batch {number} ({stop}/{size})", flush=True)
    torch.cuda.synchronize()
    atomic_npz(out, batch=np.asarray(batches, dtype=np.int64),
               pool_index=np.concatenate(indices) if indices else np.zeros(0, dtype=np.int64),
               nll=np.concatenate(values) if values else np.zeros(0, dtype=np.float32),
               meta=np.asarray([size, batch_size, slots, slot], dtype=np.int64))
    atomic_json(out.with_suffix(".json"), {
        "sha256": sha256(out), "slot": slot, "slots": slots, "batches": len(batches),
        "evaluation_seconds": time.monotonic() - started, "checkpoint_sha256": train["checkpoint_sha256"],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    })


def _run_gpu_children(commands, logs_dir, label):
    """Run one child per assigned GPU with disjoint CPU groups; any failure stops the others."""
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(devices) != len(commands) or any(not device for device in devices):
        raise RuntimeError(f"{label} requires {len(commands)} assigned GPU identifiers")
    affinities = cpu_groups(os.sched_getaffinity(0), workers=len(commands))
    processes, logs = [], []

    def stop(signum, _frame):
        raise InterruptedError(f"{label} received signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for (command, log_name), gpu, cpus in zip(commands, devices, affinities, strict=True):
            log = (Path(logs_dir) / log_name).open("a")
            logs.append(log)
            env = thread_env(threads=len(cpus))
            env["CUDA_VISIBLE_DEVICES"] = gpu
            processes.append(subprocess.Popen(command + ["--cpus", ",".join(map(str, cpus))], env=env,
                                              stdout=log, stderr=subprocess.STDOUT))
        while any(process.poll() is None for process in processes):
            if any(process.poll() not in (None, 0) for process in processes):
                raise RuntimeError(f"{label} child failed; see {logs_dir}")
            time.sleep(1)
        if any(process.returncode != 0 for process in processes):
            raise RuntimeError(f"{label} child failed; see {logs_dir}")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for log in logs:
            log.close()


def nll_shard(round_dir, config, shard, shards):
    """Inside one four-GPU allocation: four NLL slots of the sharded evaluation."""
    slots = 4 * shards
    parts = round_dir / "nll_parts"
    parts.mkdir(parents=True, exist_ok=True)
    commands = [([sys.executable, "-u", str(Path(__file__).resolve()), "nll-part", str(round_dir),
                  "--slot", str(4 * shard + gpu), "--slots", str(slots)], f"slot_{4 * shard + gpu:02d}.log")
                for gpu in range(4)]
    _run_gpu_children(commands, parts, "NLL shard")


def nll_allocate(round_dir, config, shard, shards):
    """Child of the main workflow: request one four-GPU allocation for one NLL shard (skip if done)."""
    from workflow.utils.cnf_qbc_slurm import run_allocation

    if all((round_dir / "nll_parts" / f"slot_{slot:02d}.json").exists() for slot in range(4 * shard, 4 * shard + 4)):
        return
    run_allocation([sys.executable, "-u", str(Path(__file__).resolve()), "nll-shard", str(round_dir),
                    "--shard", str(shard), "--shards", str(shards)],
                   round_dir / "slurm_nll" / str(shard), gpus=4, walltime=config["slurm"]["nll_time"],
                   name=f"{config['slurm']['job_name']}-{os.environ['SLURM_JOB_ID']}-r{int(round_dir.name):03d}n{shard}")
    missing = [slot for slot in range(4 * shard, 4 * shard + 4)
               if not (round_dir / "nll_parts" / f"slot_{slot:02d}.json").exists()]
    if missing:
        raise RuntimeError(f"NLL shard {shard} finished without slots {missing}")


def e0s_argument(value):
    """MACE --E0s: 'average' or a literal {Z: E0} mapping."""
    if value == "average":
        return value
    return "{" + ",".join(f"{int(z)}:{float(e)!r}" for z, e in sorted(value.items(), key=lambda kv: int(kv[0]))) + "}"


def parameter_hash(model, readout):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if name.startswith("readouts.") == readout:
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def finetune_arguments(config, root, *, name, seed, train_file, epochs, batch_size, source):
    """MACE settings shared by the committee members and the final potential."""
    settings = config["mace"]
    stress = settings["stress_weight"] > 0
    elements = read_json(Path(config["workdir"]) / "pool.json")["atomic_numbers"]
    values = {
        "name": name, "seed": seed, "work_dir": root,
        "log_dir": root / "logs", "model_dir": root / "models",
        "checkpoints_dir": root / "checkpoints", "results_dir": root / "results",
        "downloads_dir": root / "downloads", "train_file": train_file,
        "batch_size": batch_size, "valid_batch_size": batch_size, "max_num_epochs": epochs,
        "scheduler_patience": 5, "lr": settings["lr"], "E0s": e0s_argument(settings["e0s"]),
        # Every element of the pool, so a bootstrap sample cannot change the element table.
        "atomic_numbers": "[" + ",".join(str(int(z)) for z in elements) + "]",
        "energy_key": "REF_energy", "forces_key": "REF_forces", "stress_key": "REF_stress",
        "loss": "stress" if stress else "weighted",
        "energy_weight": settings["energy_weight"], "forces_weight": settings["forces_weight"],
        "stress_weight": settings["stress_weight"], "compute_stress": stress, "model": "MACE",
        "device": "cuda", "default_dtype": "float32", "num_workers": 0,
        "enable_cueq": settings["enable_cueq"], "ema_decay": 0.99,
    }
    flags = ["--ema", "--amsgrad", "--save_cpu"]
    if source["path"] is None:
        values.update(r_max=settings["r_max"], hidden_irreps=settings["hidden_irreps"])
        flags.append("--pair_repulsion")
    else:
        values.update(foundation_model=source["path"],
                      foundation_filter_elements=True, foundation_model_elements=False,
                      multiheads_finetuning=False)
    return values, flags


def mace_arguments(round_dir, config, seed, train_size, source):
    settings = config["mace"]
    root = round_dir / "mace" / f"seed_{seed}"
    values, flags = finetune_arguments(
        config, root, name="committee", seed=seed, train_file=root / "bootstrap.xyz",
        epochs=settings["epochs"], batch_size=min(train_size, settings["batch_size"]), source=source)
    # Monitoring only, on the full labeled set: no early stopping, and the final epoch is exported.
    values.update(valid_file=round_dir / "train.xyz", eval_interval=max(1, settings["epochs"] - 1),
                  patience=settings["epochs"] + 1)
    return [f"--{key}={value}" for key, value in values.items()] + flags + ["--save_all_checkpoints"]


def mismatched_state(model, source, readout_only):
    """State entries of `model` that differ from `source` (readouts only, or every entry)."""
    import torch

    reference = source.state_dict()
    mismatched = []
    for name, value in model.state_dict().items():
        if readout_only and not name.startswith("readouts."):
            continue
        other = reference.get(name)
        if (other is None or other.shape != value.shape
                or not torch.equal(value.detach().cpu(), other.detach().cpu().to(value.dtype))):
            mismatched.append(name)
    return mismatched


def run_mace(arguments, root, source, record):
    """Run MACE training that starts from every parameter of `source`, readouts included."""
    from mace.cli import run_train
    from mace.tools import build_default_arg_parser, model_script_utils

    original_load = model_script_utils.load_foundations_elements
    original_configure = run_train.configure_model
    continued = source["kind"] == "previous_round"
    verified = []

    def load_all_parameters(model, foundation, z_table, **kwargs):
        # MACE 0.3.16 takes load_readout from --foundation_filter_elements; set it explicitly.
        kwargs["load_readout"] = True
        model = original_load(model, foundation, z_table, **kwargs)
        # The foundation transfer filters elements, so only its readouts are compared. A
        # previous-round model has the same elements, so every entry must carry over unchanged.
        mismatched = mismatched_state(model, foundation, readout_only=not continued)
        if mismatched:
            raise RuntimeError(f"Parameters not carried over from {source['path']}: {mismatched[:5]}")
        verified.append(True)
        return model

    def record_initialization(*args, **kwargs):
        model, outputs = original_configure(*args, **kwargs)
        if source["path"] is not None and not verified:
            raise RuntimeError(f"MACE did not transfer the parameters of {source['path']}")
        atomic_json(root / "initialization.json", {
            **record, "source": source, "transfer_verified": bool(verified),
            "readout_sha256": parameter_hash(model, readout=True),
            "trunk_sha256": parameter_hash(model, readout=False),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "frozen_parameters": sum(p.numel() for p in model.parameters() if not p.requires_grad),
        })
        return model, outputs

    try:
        # Process-local adapters; do not patch the shared package or alter any model file.
        if source["path"] is not None:
            model_script_utils.load_foundations_elements = load_all_parameters
        run_train.configure_model = record_initialization
        run_train.run(build_default_arg_parser().parse_args(arguments))
    finally:
        model_script_utils.load_foundations_elements = original_load
        run_train.configure_model = original_configure


def verify_bootstrap(round_dir, config, seed, train_sha256):
    """The member's bootstrap file must be the protocol's draw from the verified labeled set."""
    import numpy as np
    from ase.io import read

    root = round_dir / "mace" / f"seed_{seed}"
    record = read_json(root / "bootstrap.json")
    selected = read_json(round_dir / "round.json")["selected_before"]
    positions = bootstrap_positions(config["seed"], seed, int(round_dir.name), len(selected)).tolist()
    if (record["labeled_sha256"] != train_sha256 or record["positions"] != positions
            or record["pool_indices"] != [selected[position] for position in positions]
            or sha256(root / "bootstrap.xyz") != record["sha256"]):
        raise ValueError(f"Bootstrap sample of seed {seed} is not the protocol's draw from the VASP labels")
    labeled = read(round_dir / "train.xyz", index=":")
    sample = read(root / "bootstrap.xyz", index=":")
    if len(sample) != len(positions):
        raise ValueError(f"Bootstrap sample of seed {seed} has the wrong size")
    for atoms, position in zip(sample, positions, strict=True):
        reference = labeled[position]
        same = (atoms.info["pool_index"] == reference.info["pool_index"]
                and atoms.info["REF_energy"] == reference.info["REF_energy"]
                and np.array_equal(atoms.numbers, reference.numbers)
                and np.array_equal(atoms.positions, reference.positions)
                and np.array_equal(atoms.cell.array, reference.cell.array)
                and np.array_equal(atoms.pbc, reference.pbc)
                and np.array_equal(atoms.arrays["REF_forces"], reference.arrays["REF_forces"])
                and np.array_equal(np.asarray(atoms.info["REF_stress"], dtype=float),
                                   np.asarray(reference.info["REF_stress"], dtype=float), equal_nan=True))
        if not same:
            raise ValueError(f"Bootstrap sample of seed {seed} differs from the verified labels")
    return record


EVAL_CHUNK_BATCHES = 32   # evaluation batches whose neighbour lists are held in host memory at once


def predict_candidates(path, model_path, settings, chunk_batches=EVAL_CHUNK_BATCHES):
    """One member's energies and forces on every candidate, in file order.

    Frames are streamed in chunks of whole evaluation batches, so the batches (and the
    predictions) are those of a single pass while host memory stays bounded: a 384-atom
    water frame carries about 2 MB of neighbour lists, and four members of a full
    12,800-frame pool would exceed the 60 GB of a four-GPU allocation.
    """
    from itertools import islice
    import numpy as np
    from ase.io import iread
    from workflow.utils.fps_qbc_ops import build_calculators, _predict_committee_batch

    calculators = build_calculators([str(model_path)], "cuda", str(settings["enable_cueq"]))
    batch_size = settings["eval_batch_size"]
    stream = iread(str(path), index=":")
    energies, forces, sizes, pool_index = [], [], [], []
    while frames := list(islice(stream, chunk_batches * batch_size)):
        energy, force = _predict_committee_batch(frames, calculators, "cuda", batch_size)
        energies.append(energy[0])
        forces.extend(force[0])
        sizes.extend(len(frame) for frame in frames)
        pool_index.extend(frame.info["pool_index"] for frame in frames)
    if not sizes:
        raise ValueError(f"No candidate frames in {path}")
    return (np.concatenate(energies), np.concatenate(forces),
            np.concatenate(([0], np.cumsum(sizes))), np.asarray(pool_index))


def mace_member(round_dir, config, seed):
    train_sha256 = verify_training_labels(round_dir)
    bootstrap = verify_bootstrap(round_dir, config, seed, train_sha256)
    import numpy as np
    import torch

    root = round_dir / "mace" / f"seed_{seed}"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "result.json").exists():
        result = read_json(root / "result.json")
        if result.get("train_sha256") != train_sha256 or result.get("bootstrap_sha256") != bootstrap["sha256"]:
            raise ValueError("Cached committee member used different VASP labels or bootstrap sample")
        if sha256(result["model"]) != result["model_sha256"] or sha256(root / "predictions.npz") != result["predictions_sha256"]:
            raise ValueError("Changed cached committee member")
        return
    settings = config["mace"]
    # Round 1 starts from the foundation model; later rounds continue from this member's previous model.
    source = committee_source(round_dir, config, seed)
    if source["path"] is not None and sha256(source["path"]) != source["sha256"]:
        raise ValueError(f"Initial model changed: {source['path']}")
    args = mace_arguments(round_dir, config, seed, len(bootstrap["positions"]), source)
    atomic_json(root / "arguments.json", args)
    started = time.monotonic()
    run_mace(args, root, source, {"mode": settings["init_mode"], "seed": seed, "round": int(round_dir.name),
                                  "bootstrap_sha256": bootstrap["sha256"]})
    epoch = settings["epochs"] - 1
    checkpoint = root / "checkpoints" / f"committee_run-{seed}_epoch-{epoch}.pt"
    model_path = root / "checkpoints" / f"committee_run-{seed}.model"
    if not checkpoint.is_file() or not model_path.is_file():
        raise RuntimeError(f"Missing final-epoch MACE artifact in {root}")
    exported = torch.load(model_path, map_location="cpu", weights_only=False)
    if settings["enable_cueq"]:
        # MACE exports e3nn but checkpoints contain CuEq layouts and buffers.
        from mace.cli.convert_e3nn_cueq import run as to_cueq
        exported = to_cueq(exported, device="cpu")
    final_state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    for key, value in exported.state_dict().items():
        if key not in final_state or not torch.equal(value, final_state[key]):
            raise RuntimeError(f"Export is not the final-epoch checkpoint: {key}")
    del exported, final_state
    gc.collect()
    torch.cuda.empty_cache()
    training_seconds = time.monotonic() - started
    started = time.monotonic()
    energy, force_array, offsets, pool_index = predict_candidates(round_dir / "candidates.xyz", model_path, settings)
    if not np.isfinite(energy).all() or not np.isfinite(force_array).all():
        raise FloatingPointError("Nonfinite MACE prediction")
    atomic_npz(root / "predictions.npz", energy=energy, forces=force_array, offsets=offsets, pool_index=pool_index)
    atomic_json(root / "result.json", {
        "seed": seed, "model": str(model_path), "model_sha256": sha256(model_path),
        "label_source": "VASP", "train_sha256": train_sha256, "bootstrap_sha256": bootstrap["sha256"],
        "initialized_from": source, "checkpoint": str(checkpoint), "epoch": epoch,
        "predictions_sha256": sha256(root / "predictions.npz"),
        "training_seconds": training_seconds, "evaluation_seconds": time.monotonic() - started,
        "cpu_affinity": sorted(os.sched_getaffinity(0)), "torch_threads": torch.get_num_threads(),
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
    })


def final_model(final_dir, config):
    """Fine-tune the final potential from the foundation model on every selected configuration."""
    from ase.io import read

    settings, final = config["mace"], config["final"]
    train_path = Path(config["output_xyz"])
    train_sha256 = sha256(train_path)
    result_path = final_dir / "result.json"
    if result_path.exists():
        result = read_json(result_path)
        if result["train_sha256"] != train_sha256 or sha256(result["model"]) != result["model_sha256"]:
            raise ValueError("Cached final potential used other configurations or changed")
        return
    frames = read(train_path, index=":")
    if any(atoms.info.get("label_source") != "VASP" for atoms in frames):
        raise ValueError("The final potential is trained on VASP labels only")
    size = len(frames)
    # MACE holds out int(valid_fraction * size) configurations, but at least one.
    train_count = size if final["valid_xyz"] else min(size - int(final["valid_fraction"] * size), size - 1)
    if train_count < 1:
        raise ValueError("Too few selected configurations for a validation hold-out; set final.valid_xyz")
    source = foundation_source(config)
    values, flags = finetune_arguments(
        config, final_dir, name="final", seed=config["seed"], train_file=train_path,
        epochs=final["max_epochs"], batch_size=min(settings["batch_size"], train_count), source=source)
    if final["valid_xyz"]:
        values["valid_file"] = final["valid_xyz"]
    else:
        values["valid_fraction"] = final["valid_fraction"]
    args = [f"--{key}={value}" for key, value in values.items()] + flags
    atomic_json(final_dir / "arguments.json", args)
    if (final_dir / "checkpoints").exists():
        # An interrupted earlier fit: MACE exports the highest-epoch checkpoint it finds, so set the old ones aside.
        (final_dir / "checkpoints").rename(final_dir / f"checkpoints.interrupted-{time.strftime('%Y%m%d-%H%M%S')}")
    started = time.monotonic()
    run_mace(args, final_dir, source, {"mode": settings["init_mode"], "seed": config["seed"],
                                       "train_sha256": train_sha256})
    # Without --save_all_checkpoints MACE keeps only the best validation checkpoint and exports it.
    tag = f"final_run-{config['seed']}"
    model_path = final_dir / "checkpoints" / f"{tag}.model"
    epochs = sorted(int(path.stem.rsplit("-", 1)[1]) for path in final_dir.glob(f"checkpoints/{tag}_epoch-*.pt"))
    if not model_path.is_file() or not epochs:
        raise RuntimeError(f"Missing final MACE artifact in {final_dir}")
    atomic_json(result_path, {
        "model": str(model_path), "model_sha256": sha256(model_path),
        "train_xyz": str(train_path), "train_sha256": train_sha256, "configurations": size,
        "validation": final["valid_xyz"] or f"random hold-out, valid_fraction={final['valid_fraction']}",
        "max_epochs": final["max_epochs"], "best_epoch": epochs[-1], "initialized_from": source,
        "training_seconds": time.monotonic() - started,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    })


def committee(round_dir, config):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(devices) != 4 or any(not device for device in devices):
        raise RuntimeError("Committee requires four assigned GPU identifiers")
    affinities = cpu_groups(os.sched_getaffinity(0), workers=4)
    atomic_json(round_dir / "cpu_gpu_mapping.json", [
        {"seed": seed, "gpu": gpu, "cpus": cpus}
        for seed, gpu, cpus in zip(config["mace"]["seeds"], devices, affinities, strict=True)
    ])
    processes, logs = [], []

    def stop(signum, _frame):
        raise InterruptedError(f"Committee received signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for seed, gpu, cpus in zip(config["mace"]["seeds"], devices, affinities, strict=True):
            root = round_dir / "mace" / f"seed_{seed}"
            root.mkdir(parents=True, exist_ok=True)
            log = (root / "worker.log").open("a")
            logs.append(log)
            env = thread_env(threads=len(cpus))
            env["CUDA_VISIBLE_DEVICES"] = gpu
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "mace", str(round_dir),
                       "--seed", str(seed), "--cpus", ",".join(map(str, cpus))]
            processes.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
        while any(process.poll() is None for process in processes):
            if any(process.poll() not in (None, 0) for process in processes):
                raise RuntimeError(f"MACE member failed; see {round_dir}/mace/seed_*/worker.log")
            time.sleep(1)
        if any(process.returncode != 0 for process in processes):
            raise RuntimeError("MACE member failed")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for log in logs:
            log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("cnf", "cnf-train", "committee", "mace", "nll-allocate", "nll-shard",
                                         "nll-part", "vasp2", "final"))
    parser.add_argument("round_dir", type=Path,
                        help="round directory (vasp2: the label attempt directory; final: workdir/final)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cpus")
    parser.add_argument("--shard", type=int)
    parser.add_argument("--shards", type=int)
    parser.add_argument("--slot", type=int)
    parser.add_argument("--slots", type=int)
    args = parser.parse_args()
    announce_job()
    round_dir = args.round_dir.resolve()
    if args.task == "vasp2":
        # Inside the four-GPU label allocation; workdir/vasp/<index>/attempt_NNN.
        from workflow.utils.vasp_two_step import run_attempt
        run_attempt(round_dir, read_json(round_dir.parents[2] / "protocol.json"))
        return
    workdir = round_dir.parent if args.task == "final" else round_dir.parents[1]
    config = read_json(workdir / "protocol.json")["config"]
    if args.task == "committee":
        # Do not restrict the orchestrator to eight CPUs before dividing its 32 CPUs.
        committee(round_dir, config)
    elif args.task == "nll-shard":
        nll_shard(round_dir, config, args.shard, args.shards)
    elif args.task == "nll-allocate":
        nll_allocate(round_dir, config, args.shard, args.shards)
    else:
        setup_cpu([int(cpu) for cpu in args.cpus.split(",")] if args.cpus else None)
        require_gpus(1)
        if args.task == "cnf":
            cnf(round_dir, config)
        elif args.task == "cnf-train":
            cnf(round_dir, config, evaluate=False)
        elif args.task == "nll-part":
            nll_part(round_dir, config, args.slot, args.slots)
        elif args.task == "final":
            final_model(round_dir, config)
        else:
            if args.seed not in config["mace"]["seeds"]:
                raise ValueError("Seed is not a configured committee member")
            mace_member(round_dir, config, args.seed)


if __name__ == "__main__":
    main()
