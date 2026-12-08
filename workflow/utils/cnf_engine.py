"""Shared VASP-labeled acquisition engine for CNF and progressive CNF-QBC."""
from __future__ import annotations

import argparse
import csv
import fcntl
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from workflow.utils.cnf_qbc_common import (
    REPO, acquire, atomic_json, atomic_npz, candidate_indices, initial_indices, load_config, load_npz,
    merge_nll_parts, pack_pool, read_json, sha256, source_hashes, thread_env, write_xyz,
)
from workflow.utils.cnf_qbc_slurm import announce_job, active_job, run_allocation
from workflow.utils.pcnf_schedule import SEMANTICS as GATE_SEMANTICS, gate_count, gate_record, preview
from workflow.utils.fps_qbc_ops import _compute_uncertainty_from_predictions, select_metric_scores
from workflow.utils.cnf_qbc_vasp import (
    ensure_label, input_protocol, load_label, ordered_geometry, snapshot_inputs, training_manifest,
    SCF_RETRY_POLICY,
)

WORKER = REPO / "workflow/utils/cnf_qbc_worker.py"
FIELDS = ("selection_order", "pool_index", "global_frame_index", "acquisition_round",
          "selection_source", "acquisition_nll_nats", "force_uncertainty")


def dry_run(config):
    count = 0
    with Path(config["pool_xyz"]).open() as handle:
        while first := handle.readline():
            atoms = int(first)
            header = handle.readline()
            if not header:
                raise ValueError("Incomplete XYZ header")
            for _ in range(atoms):
                if not handle.readline():
                    raise ValueError("Incomplete XYZ frame")
            count += 1
    if count < config["target_size"]:
        raise ValueError("target_size exceeds pool size")
    checksum = sha256(config["pool_xyz"])
    if config["expected_pool_sha256"] not in (None, checksum):
        raise ValueError("The pool differs from the confirmed dataset")
    vasp = input_protocol(config)
    from ase.io import read
    for index in initial_indices(config, count):
        atoms = read(config["pool_xyz"], index=index)
        ordered_geometry(atoms, vasp["incar"], vasp["potcar_species"])
        if atoms.cell.volume < 1e-8:
            raise ValueError("VASP requires a nonzero cell in the pool")
    method = config["method"]
    remaining = count - config["initial_size"]
    if method == "pcnf_qbc":
        candidate_count = gate_count(remaining, config["initial_size"], config["schedule"]) if remaining else 0
    else:
        candidate_count = min(1, remaining)
    result = {"method": method, "pool_size": count, "pool_sha256": checksum,
              "initial_indices": initial_indices(config, count),
              "acquisition_rounds": config["target_size"] - config["initial_size"],
              "first_candidate_count": candidate_count,
              "vasp": vasp, "config": config}
    if method == "pcnf_qbc":
        result["gate_preview"] = preview(config["initial_size"], config["target_size"], count, config["schedule"])
    print(__import__("json").dumps(result, indent=2), flush=True)
    return result


def label_ops(config):
    """(ensure_label, load_label) of the configured label backend."""
    if config.get("label_backend", "vasp") == "vasp_two_step":
        from workflow.utils import vasp_two_step
        worker = (sys.executable, "-u", str(WORKER))

        def ensure(conf, pool, index, order, protocol):
            return vasp_two_step.ensure_label(conf, pool, index, order, protocol,
                                              run_allocation=run_allocation, worker=worker)
        return ensure, vasp_two_step.load_label
    return ensure_label, load_label


def sharded_nll(round_dir, config, pool_size):
    """Train the CNF on the main GPU, evaluate the NLL in concurrent four-GPU allocations, then merge."""
    settings = config["cnf"]
    if (round_dir / "cnf.json").exists():
        result = read_json(round_dir / "cnf.json")
        if (sha256(round_dir / "nll.npz") != result["nll_sha256"]
                or sha256(result["checkpoint"]) != result["checkpoint_sha256"]):
            raise ValueError("Changed cached sharded NLL or CNF checkpoint")
        return load_npz(round_dir / "nll.npz")["nll"]
    with (round_dir / "cnf.log").open("a") as log:
        subprocess.run([sys.executable, "-u", str(WORKER), "cnf-train", str(round_dir)],
                       stdout=log, stderr=subprocess.STDOUT, env=thread_env(), check=True)
    shards = settings["nll_gpus"] // 4
    started = time.monotonic()
    processes, logs = [], []
    try:
        for shard in range(shards):
            directory = round_dir / "slurm_nll" / str(shard)
            directory.mkdir(parents=True, exist_ok=True)
            log = (directory / "allocate.log").open("a")
            logs.append(log)
            # Separate processes: each allocation helper owns signal handlers in its own main thread.
            processes.append(subprocess.Popen([sys.executable, "-u", str(WORKER), "nll-allocate", str(round_dir),
                                               "--shard", str(shard), "--shards", str(shards)],
                                              stdout=log, stderr=subprocess.STDOUT))
        while any(process.poll() is None for process in processes):
            if any(process.poll() not in (None, 0) for process in processes):
                raise RuntimeError(f"Sharded NLL allocation failed; see {round_dir / 'slurm_nll'}")
            time.sleep(5)
        if any(process.returncode != 0 for process in processes):
            raise RuntimeError(f"Sharded NLL allocation failed; see {round_dir / 'slurm_nll'}")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for log in logs:
            log.close()
    nll = merge_nll_parts(round_dir / "nll_parts", pool_size, settings["eval_batch_size"], settings["nll_gpus"])
    atomic_npz(round_dir / "nll.npz", nll=nll, pool_index=np.arange(pool_size))
    parts = [read_json(round_dir / "nll_parts" / f"slot_{slot:02d}.json") for slot in range(settings["nll_gpus"])]
    atomic_json(round_dir / "cnf.json", {
        **read_json(round_dir / "cnf_train.json"), "nll_gpus": settings["nll_gpus"],
        "evaluation_seconds_including_queue": time.monotonic() - started,
        "slot_evaluation_seconds": [part["evaluation_seconds"] for part in parts],
        "nll_sha256": sha256(round_dir / "nll.npz"),
    })
    return nll


def make_protocol(config):
    import importlib.util
    method = config["method"]
    uses_committee = method == "pcnf_qbc"
    two_step = config.get("label_backend", "vasp") == "vasp_two_step"
    sharded = config["cnf"].get("nll_gpus", 1) > 1
    mace_root = Path(importlib.util.find_spec("mace").origin).parent
    return {
        "version": 3, "config": config, "pool_sha256": sha256(config["pool_xyz"]),
        "vasp": input_protocol(config),
        "vasp_numerical_retry_policy": [] if two_step else [dict(profile) for profile in SCF_RETRY_POLICY],
        "foundation_sha256": sha256(config["mace"]["foundation_model"]) if uses_committee and config["mace"]["foundation_model"] else None,
        "source_sha256": source_hashes(),
        "mace_source_sha256": {str(path): sha256(path) for path in (
            mace_root / "cli/run_train.py", mace_root / "tools/train.py",
            mace_root / "tools/model_script_utils.py", mace_root / "tools/finetuning_utils.py")},
        "packages": {package: importlib.metadata.version(package)
                     for package in ("torch", "mace-torch", "numpy", "ase")},
        "semantics": {
            "method": method,
            "nll": "nats with prior constant; backward explicit Euler; fresh Gaussian probe per step",
            "nll_order": "entire pool in fixed order and batches, reset evaluation seed each round",
            "cutoff_mode": config["cnf"].get("cutoff_mode", "smooth"),
            "candidate_count": {"cnf": "one maximum-NLL point from the entire remaining pool",
                                "pcnf_qbc": "max(1, floor(remaining_count * f_min ** (1 - w(N)))); "
                                            "entire remaining pool once w = 1"}[method],
            "gate_schedule": GATE_SEMANTICS if method == "pcnf_qbc" else None,
            "density": "sort descending NLL; do not exponentiate or normalize density",
            "uncertainty": "population force std (ddof=0), component norm, atomwise p95 or mean" if uses_committee else None,
            "ties": "smaller original zero-based pool index",
            "mace_initialization": "fresh every round; finetune retains independently randomized readouts" if uses_committee else None,
            "mace_monitoring": "training set only, no independent validation; no early stopping" if uses_committee else None,
            "mace_checkpoint": "EMA weights at the final requested epoch, not the best earlier epoch" if uses_committee else None,
            "final_fit": "none after target_size points have been selected",
            "labels": ("VASP two-step: GGA wavefunction seed, then static hybrid single point from its WAVECAR; "
                       "force-consistent TOTEN; tensile-positive stress; original pool labels ignored") if two_step
                      else "VASP single points only; force-consistent TOTEN; original pool labels ignored",
            "label_commit": "label initial points before fitting; label each acquisition before state commit, including final point",
            "vasp_execution": ("one four-GPU 16V100 allocation per label through the site wrapper; no numerical retries, stop "
                               "on failure; an identical earlier campaign label is re-parsed and reused") if two_step
                              else "sequential on the main GPU; no overlap with CNF; at most two numerical SCF retries, then stop; no surrogate fallback",
            "nll_sharding": ("batches of cnf.eval_batch_size in pool order; batch b seeded with cnf.seed + b and evaluated "
                             "on slot b mod nll_gpus; nll_gpus/4 concurrent four-GPU allocations") if sharded else None,
            "initial_selection": "explicit initial_indices" if config.get("initial_indices") is not None else "seeded random draw",
            "mace_e0s": config["mace"].get("e0s", "average") if uses_committee else None,
            "vasp_geometry": "pool positions, cell and original atom order retained; output dataset keeps original PBC",
            "threads": "at most 8 threads per worker, disjoint physical-core groups, BLAS=1, workers=0",
        },
    }


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def record(pool, index, order, round_number, nll=None, uncertainty=None, method="cnf"):
    return dict(zip(FIELDS, (order, int(index), int(pool["global_frame_index"][index]),
                            round_number, "random_initial" if round_number == 0 else method,
                            nll, uncertainty), strict=True))


def validate_records(records, config, pool_size):
    indices = [row["pool_index"] for row in records]
    if not config["initial_size"] <= len(indices) <= config["target_size"]:
        raise ValueError("Invalid selected count")
    if len(set(indices)) != len(indices) or any(not 0 <= index < pool_size for index in indices):
        raise ValueError("Repeated or invalid pool index")
    if indices[:config["initial_size"]] != initial_indices(config, pool_size):
        raise ValueError("Changed initial selection")
    for order, row in enumerate(records, start=1):
        if row["selection_order"] != order or row["acquisition_round"] != max(0, order - config["initial_size"]):
            raise ValueError("Broken selection order")


def committee_scores(round_dir, config, candidates):
    energies, forces, readouts, results = [], [], [], []
    offsets = None
    for seed in config["mace"]["seeds"]:
        root = round_dir / "mace" / f"seed_{seed}"
        result = read_json(root / "result.json")
        if (result.get("label_source") != "VASP"
                or result.get("train_sha256") != sha256(round_dir / "train.xyz")):
            raise ValueError("Committee predictions came from different/non-VASP training labels")
        if sha256(root / "predictions.npz") != result["predictions_sha256"] or sha256(result["model"]) != result["model_sha256"]:
            raise ValueError("Changed member model/predictions")
        predictions = load_npz(root / "predictions.npz")
        if not np.array_equal(predictions["pool_index"], candidates):
            raise ValueError("Member predictions are in the wrong candidate order")
        if offsets is not None and not np.array_equal(predictions["offsets"], offsets):
            raise ValueError("Member atom offsets differ")
        offsets = predictions["offsets"]
        energies.append(predictions["energy"])
        forces.append([predictions["forces"][start:stop] for start, stop in zip(offsets[:-1], offsets[1:])])
        initialization = read_json(root / "initialization.json")
        if config["mace"]["init_mode"] == "finetune" and not initialization["random_readout_preserved"]:
            raise ValueError("Fine-tuning did not preserve random readout initialization")
        readouts.append(initialization["readout_sha256"])
        results.append(result)
    if len(set(readouts)) != 4:
        raise ValueError("Committee members do not have four distinct random readouts")
    for index, first in enumerate(results):
        for second in results[index + 1:]:
            if set(first["cpu_affinity"]) & set(second["cpu_affinity"]):
                raise RuntimeError("MACE members shared logical CPUs")
    arrays = _compute_uncertainty_from_predictions(np.asarray(energies), forces)
    scores = select_metric_scores(config["uncertainty_metric"], arrays)
    if not np.isfinite(scores).all() or not np.any(scores > 0):
        raise ValueError("Degenerate/nonfinite committee uncertainty; refusing an arbitrary acquisition")
    return scores, results


def run_round(config, pool, records, round_number):
    method = config["method"]
    uses_committee = method == "pcnf_qbc"
    gate = gate_record(len(records), config["schedule"]) if uses_committee else None
    uses_cnf = gate is None or gate["trains_cnf"]
    root = Path(config["workdir"])
    round_dir = root / "rounds" / f"{round_number:04d}"
    round_dir.mkdir(parents=True, exist_ok=True)
    request = {"round": round_number, "selected_before": [row["pool_index"] for row in records],
               "protocol_sha256": sha256(root / "protocol.json")}
    if (round_dir / "round.json").exists() and read_json(round_dir / "round.json") != request:
        raise ValueError("Round history differs from the committed state")
    atomic_json(round_dir / "round.json", request)
    write_xyz(round_dir / "train.xyz", pool, request["selected_before"], labels=uses_committee)
    if uses_committee:
        manifest = training_manifest(config, request["selected_before"], round_dir / "train.xyz")
        if (round_dir / "train_labels.json").exists() and read_json(round_dir / "train_labels.json") != manifest:
            raise ValueError("VASP training labels changed on round recovery")
        atomic_json(round_dir / "train_labels.json", manifest)
    started = time.monotonic()
    print(f"Round {round_number}: training on {len(records)} selected frames", flush=True)
    nll = None
    if uses_cnf:
        if config["cnf"].get("nll_gpus", 1) > 1:
            nll = sharded_nll(round_dir, config, len(pool["energy"]))
        else:
            with (round_dir / "cnf.log").open("a") as log:
                subprocess.run([sys.executable, "-u", str(WORKER), "cnf", str(round_dir)],
                               stdout=log, stderr=subprocess.STDOUT, env=thread_env(), check=True)
            nll = load_npz(round_dir / "nll.npz")["nll"]
        fraction = gate["gate_fraction"] if gate is not None else 1.0
        candidates = candidate_indices(nll, request["selected_before"], fraction)
        if method == "cnf":
            candidates = candidates[:1]
    else:
        available = np.ones(len(pool["energy"]), dtype=bool)
        available[request["selected_before"]] = False
        candidates = np.flatnonzero(available)
        if not len(candidates):
            raise ValueError("No remaining candidates")
    if gate is not None:
        gate["candidate_count"] = int(len(candidates))
        print(f"Round {round_number}: pCNF-QBC w={gate['qbc_weight']:.3f}, gate={gate['gate_fraction']:.4f}, "
              f"candidates={len(candidates)}, CNF={'yes' if uses_cnf else 'skipped'}", flush=True)
    write_xyz(round_dir / "candidates.xyz", pool, candidates, labels=False)
    atomic_json(round_dir / "candidate_indices.json", candidates.tolist())
    members, committee_seconds = [], 0.0
    scores = [None] * len(candidates)
    chosen, chosen_score = int(candidates[0]), None
    if uses_committee:
        committee_started = time.monotonic()
        complete = all((round_dir / "mace" / f"seed_{seed}" / "result.json").is_file()
                       for seed in config["mace"]["seeds"])
        active = round_dir / "slurm/active.json"
        if active.exists() and active_job(read_json(active)["job_id"]):
            raise RuntimeError("A prior committee allocation is still live; refusing duplicate submission")
        if not complete:
            run_allocation([sys.executable, "-u", str(WORKER), "committee", str(round_dir)],
                           round_dir / "slurm", gpus=4, walltime=config["slurm"]["committee_time"],
                           name=f"{config['slurm']['job_name']}-{os.environ['SLURM_JOB_ID']}-r{round_number:03d}")
        scores, members = committee_scores(round_dir, config, candidates)
        chosen = acquire(candidates, scores)
        chosen_score = float(scores[np.flatnonzero(candidates == chosen)[0]])
        committee_seconds = time.monotonic() - committee_started
    rows = [{"pool_index": int(index), "global_frame_index": int(pool["global_frame_index"][index]),
             "nll_nats": float(nll[index]) if nll is not None else None,
             "log_density": -float(nll[index]) if nll is not None else None,
             "force_uncertainty": float(score) if score is not None else None, "selected": int(index == chosen)}
            for index, score in zip(candidates, scores, strict=True)]
    write_csv(round_dir / "candidates.csv", rows, list(rows[0]))
    chosen_record = record(pool, chosen, len(records) + 1, round_number,
                           float(nll[chosen]) if nll is not None else None, chosen_score, method=method)
    result = {
        "record": chosen_record, "candidate_count": len(candidates),
        "cnf": read_json(round_dir / "cnf.json") if uses_cnf else None, "members": members,
        "committee_wall_seconds_including_queue": committee_seconds,
        "round_wall_seconds_including_queue": time.monotonic() - started,
    }
    if gate is not None:
        result["gate"] = gate
    atomic_json(round_dir / "result.json", result)
    return chosen_record


def run(config):
    announce_job()
    if len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) != 1 or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("The selection/labeling main workflow requires exactly one allocated GPU")
    root = Path(config["workdir"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = make_protocol(config)
        if config["expected_pool_sha256"] not in (None, protocol["pool_sha256"]):
            raise ValueError("Pool checksum mismatch")
        if (root / "protocol.json").exists():
            if read_json(root / "protocol.json") != protocol:
                raise ValueError("Config, source, package or pool changed: use a new workdir")
        else:
            if Path(config["output_xyz"]).exists() or Path(config["output_xyz"]).with_suffix(".indices.csv").exists():
                raise FileExistsError("Refusing to overwrite an unrelated final selection")
            atomic_json(root / "protocol.json", protocol)
        snapshot_inputs(config, protocol)
        ensure, load = label_ops(config)
        if not (root / "pool.json").is_file():
            pack_pool(config, root / "pool.npz")
            atomic_json(root / "pool.json", {"sha256": sha256(root / "pool.npz")})
        if sha256(root / "pool.npz") != read_json(root / "pool.json")["sha256"]:
            raise ValueError("Packed pool was modified")
        pool = load_npz(root / "pool.npz")
        state_path = root / "state.json"
        if state_path.exists():
            state = read_json(state_path)
            validate_records(state["records"], config, len(pool["energy"]))
            # A committed point must already have a validated label; corruption
            # is an error, not permission to silently relabel a training set.
            for row in state["records"]:
                load(config, pool, row["pool_index"], row["selection_order"])
        else:
            state = {"status": "running", "records": [record(pool, index, order, 0)
                     for order, index in enumerate(initial_indices(config, len(pool["energy"])), start=1)]}
            for row in state["records"]:
                ensure(config, pool, row["pool_index"], row["selection_order"], protocol)
            state["label_count"] = len(state["records"])
            atomic_json(state_path, state)
        validate_records(state["records"], config, len(pool["energy"]))
        write_csv(root / "selected_progress.csv", state["records"], FIELDS)
        while len(state["records"]) < config["target_size"]:
            if source_hashes() != protocol["source_sha256"]:
                raise RuntimeError("Workflow source changed mid-run; stopping at a committed boundary")
            round_number = len(state["records"]) - config["initial_size"] + 1
            result_file = root / "rounds" / f"{round_number:04d}" / "result.json"
            if result_file.exists():
                saved_request = read_json(result_file.parent / "round.json")
                if (saved_request["selected_before"] != [row["pool_index"] for row in state["records"]]
                        or saved_request["protocol_sha256"] != sha256(root / "protocol.json")):
                    raise ValueError("Recovered round does not match selection history")
                next_record = read_json(result_file)["record"]
            else:
                next_record = run_round(config, pool, state["records"], round_number)
            proposed = state["records"] + [next_record]
            validate_records(proposed, config, len(pool["energy"]))
            # result.json is a durable pending acquisition. If VASP fails, keep
            # that choice but do NOT add it to the committed training set.
            label = ensure(config, pool, next_record["pool_index"], next_record["selection_order"], protocol)
            result = read_json(result_file)
            result["vasp_label"] = label
            atomic_json(result_file, result)
            state["records"] = proposed
            state["label_count"] = len(proposed)
            state["status"] = "running"
            atomic_json(state_path, state)
            write_csv(root / "selected_progress.csv", state["records"], FIELDS)
            cost = read_json(result_file)["round_wall_seconds_including_queue"]
            print(f"VASP-labeled {len(state['records'])}/{config['target_size']}: pool_index={next_record['pool_index']}; acquisition={cost:.1f}s; VASP={label['wall_seconds']}s", flush=True)
        records = state["records"]
        output = Path(config["output_xyz"])
        write_xyz(output, pool, [row["pool_index"] for row in records], labels=True, records=records)
        write_csv(output.with_suffix(".indices.csv"), records, FIELDS)
        # Validate the actual written artifact, including the energy/force labels.
        from ase.io import read
        saved = read(output, index=":")
        if len(saved) != len(records):
            raise ValueError("Final XYZ count differs from committed selection")
        for atoms, row in zip(saved, records, strict=True):
            index = row["pool_index"]
            first, last = pool["offsets"][index:index + 2]
            if atoms.info["pool_index"] != index or atoms.info["selection_order"] != row["selection_order"]:
                raise ValueError("Final XYZ order mismatch")
            if not np.allclose(atoms.positions, pool["pos"][first:last], atol=1e-8, rtol=0):
                raise ValueError("Final XYZ coordinates mismatch")
            if not np.allclose(atoms.arrays["REF_forces"], pool["forces"][first:last], atol=1e-8, rtol=0):
                raise ValueError("Final XYZ forces mismatch")
            if atoms.info["REF_energy"] != pool["energy"][index]:
                raise ValueError("Final XYZ energy mismatch")
        state.update(status="complete", output_xyz=str(output), output_sha256=sha256(output),
                     output_csv=str(output.with_suffix(".indices.csv")))
        atomic_json(state_path, state)
        print(f"COMPLETE: {output}", flush=True)


def main(method, entrypoint):
    entrypoint = Path(entrypoint).resolve()
    parser = argparse.ArgumentParser(description=f"{method}: configurable acquisition with VASP labels")
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Read-only CPU preflight, no GPU or training")
    mode.add_argument("--submit", action="store_true", help="Supervise a new 1-GPU interactive allocation")
    args = parser.parse_args()
    config = load_config(args.config, method=method)
    if args.dry_run:
        dry_run(config)
    elif args.submit:
        root = Path(config["workdir"])
        root.mkdir(parents=True, exist_ok=True)
        with (root / "submit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_allocation([sys.executable, "-u", str(entrypoint), "--config", str(args.config.resolve())],
                           root / "main_slurm", gpus=1, walltime=config["slurm"]["main_time"],
                           name=config["slurm"]["job_name"], watch_dir=root)
    else:
        run(config)
