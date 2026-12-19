#!/usr/bin/env python3
"""pFPS-QBC committee: pCNF-QBC's committee worker with edge-limited candidate evaluation.

The committee is pCNF-QBC's own (WORKDIR/snapshot/workflow/utils/cnf_qbc_worker.py), unchanged: member s
of round r fine-tunes on the bootstrap sample that pfps_qbc.write_bootstraps froze from numpy
default_rng([seed, s, r]), starting in round 1 from the complete foundation model (trunk and readout) and
in later rounds from its own model of round r - 1; the full labeled set is MACE's validation file, for
monitoring only, and the exported model is the final-epoch EMA model. Only candidate evaluation differs:
every batch is held to EDGE_BUDGET MACE edges. This process and the member processes it starts replace
three names, nothing on disk:
  cnf_qbc_worker.predict_candidates   evaluation batches of at most EDGE_BUDGET edges
  cnf_qbc_worker.mace_member          pCNF's member, plus evaluation_batches.json for a member trained here
  cnf_qbc_worker.__file__             committee() starts the members through this file

  python pfps_committee.py committee ROUND_DIR                   inside the 4-GPU committee allocation
  python pfps_committee.py mace ROUND_DIR --seed S --cpus LIST   one member, started by committee
"""
import json
import os
import sys
from pathlib import Path

EDGE_BUDGET = 262_144           # MACE edges per candidate evaluation batch (predict_candidates)
ORIGINAL_MEMBER = None          # pCNF's mace_member of the run's snapshot (install)
LAST_EVALUATION = None          # batches of this process's last predict_candidates call


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")
    os.replace(temporary, path)


def batches(frames, edge_count, max_frames, budget):
    """Consecutive batches of FRAMES, in order, each with its edge count.

    A batch closes at MAX_FRAMES frames or before the frame that would take it past BUDGET edges; a frame
    with more than BUDGET edges is a batch of its own."""
    batch, edges = [], 0
    for frame in frames:
        count = edge_count(frame)
        if batch and (len(batch) == max_frames or edges + count > budget):
            yield batch, edges
            batch, edges = [], 0
        batch.append(frame)
        edges += count
    if batch:
        yield batch, edges


def predict_candidates(path, model_path, settings):
    """pCNF's predict_candidates with every evaluation batch held to EDGE_BUDGET MACE edges.

    pCNF evaluates candidates.xyz in file order, eval_batch_size frames per batch. In round 10 of the
    2026-12-06 run a batch of 32 Ru135 frames with 455,224 edges ran out of memory on a 16 GB V100 after
    batches of up to 411,910 edges had fit; 32 consecutive frames of the pool reach 560,212 edges. Here a
    batch also closes before the frame that would take it past EDGE_BUDGET edges, counted as
    mace.data.config_from_atoms and AtomicData.from_config build them (get_neighborhood at the model's
    r_max). Each batch goes through pCNF's _predict_committee_batch unchanged, and a frame's prediction
    does not depend on the other frames of its batch. Frames are read one batch at a time."""
    global LAST_EVALUATION
    import numpy as np
    from ase.io import iread
    from mace.data.neighborhood import get_neighborhood
    from workflow.utils.fps_qbc_ops import _predict_committee_batch, build_calculators

    calculators = build_calculators([str(model_path)], "cuda", str(settings["enable_cueq"]))
    cutoff = float(calculators[0].r_max)

    def edge_count(atoms):
        edge_index, *_ = get_neighborhood(atoms.get_positions(), cutoff, pbc=tuple(atoms.get_pbc().tolist()),
                                          cell=np.array(atoms.get_cell()))
        return int(edge_index.shape[1])

    energies, forces, sizes, pool_index, record = [], [], [], [], []
    for batch, edges in batches(iread(str(path), index=":"), edge_count, settings["eval_batch_size"], EDGE_BUDGET):
        energy, force = _predict_committee_batch(batch, calculators, "cuda", len(batch))
        energies.append(energy[0])
        forces.extend(force[0])
        sizes.extend(len(frame) for frame in batch)
        pool_index.extend(frame.info["pool_index"] for frame in batch)
        record.append((len(batch), edges))
    if not sizes:
        raise ValueError(f"No candidate frames in {path}")
    LAST_EVALUATION = {"edge_budget": EDGE_BUDGET, "max_frames": settings["eval_batch_size"], "cutoff": cutoff,
                       "batches": len(record), "max_batch_edges": max(edges for _, edges in record),
                       "frames": [n for n, _ in record], "edges": [edges for _, edges in record]}
    return (np.concatenate(energies), np.concatenate(forces),
            np.concatenate(([0], np.cumsum(sizes))), np.asarray(pool_index))


def member(round_dir, config, seed):
    """pCNF's mace_member; a member trained (not just checked) here also gets evaluation_batches.json."""
    global LAST_EVALUATION
    LAST_EVALUATION = None
    ORIGINAL_MEMBER(round_dir, config, seed)
    if LAST_EVALUATION is not None:
        atomic_json(round_dir / "mace" / f"seed_{seed}" / "evaluation_batches.json", LAST_EVALUATION)


def install(worker):
    """Route pCNF's committee and its member processes through member and predict_candidates."""
    global ORIGINAL_MEMBER
    if ORIGINAL_MEMBER is None:
        ORIGINAL_MEMBER = worker.mace_member
        worker.mace_member = member
        worker.predict_candidates = predict_candidates
        worker.__file__ = str(Path(__file__).resolve())  # committee() starts `python <__file__> mace ...`


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("committee", "mace"):
        raise SystemExit(__doc__)
    round_dir = Path(sys.argv[2]).resolve()  # WORKDIR/rounds/NNNN
    sys.path.insert(0, str(round_dir.parents[1] / "snapshot"))
    from workflow.utils import cnf_qbc_worker

    install(cnf_qbc_worker)
    cnf_qbc_worker.main()


if __name__ == "__main__":
    main()
