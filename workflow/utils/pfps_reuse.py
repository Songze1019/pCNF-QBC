#!/usr/bin/env python3
"""Seed a new pFPS-QBC workdir with the pool, descriptors and VASP labels of an earlier run (login node).

A VASP label depends only on the frame and the VASP inputs, so the labels of an earlier run are reused
when its protocol.json records the same VASP section (INCAR, SCF ladder, KPOINTS, species order, E0, GPU
counts, POTCAR checksums, runner) and the same pool checksum as the new run will. pool.npz and the
descriptors are reused when the pool geometry table, the q_min rule, the descriptor model and the
descriptor settings are the same too. Only labels that pfps_qbc.py committed (completed.json with a
matching label.npz checksum) are copied, with their attempt directories; failed or unfinished frames are
not carried over. Each copied label directory gets reused_from.json, and WORKDIR/reused.json lists
everything. Which frames are selected is still decided by the new run alone: a reused label only saves
the VASP calculation of a frame that the new run selects, and the committee is retrained. The runner
script is compared by content: the 2026-12-06 run (its own pfps_qbc.py) records only its path. A copied
pool.json without the pool's element list gets it on the new run's first start (pfps_qbc.ensure_pool).

A workdir is seeded once, before its first --submit; one with protocol.json, state.json or labels/ is
refused. Everything is staged in WORKDIR/.reuse.PID and moved into place at the end.

  python workflow/utils/pfps_reuse.py --config NEW_CONFIG --source OLD_WORKDIR
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # workflow/, for pfps_qbc
import pfps_qbc as q  # noqa: E402

POOL_FILES = ("pool.npz", "pool.json")
FEATURE_FILES = ("features_raw.npz", "features.npz", "features.json")


def same_vasp(old, new):
    """Equal VASP sections, the runner script compared by content (an old protocol may record only its path)."""
    def rest(section):
        return {key: value for key, value in section.items() if key not in ("runner", "runner_sha256")}

    digest = old.get("runner_sha256")
    if digest is None and Path(old["runner"]).is_file():
        digest = q.sha256(old["runner"])
    return rest(old) == rest(new) and digest is not None and digest == new["runner_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="workdir of the earlier run")
    args = parser.parse_args()
    config = q.load_config(args.config)
    root, source = Path(config["workdir"]), args.source.resolve()
    if root.resolve() == source:
        raise ValueError("the source is the new workdir")
    if any((root / name).exists() for name in ("protocol.json", "state.json", "labels", "reused.json")):
        raise FileExistsError(f"{root} has already started or been seeded")

    old = q.read_json(source / "protocol.json")
    if not same_vasp(old["vasp"], json.loads(json.dumps(q.vasp_protocol(config)))):
        raise ValueError("the VASP inputs differ from the source run: its labels cannot be reused")
    if old["pool_sha256"] != q.sha256(config["pool_xyz"]) or old["config"]["pool_xyz"] != config["pool_xyz"]:
        raise ValueError("the pool differs from the source run")
    same_pool = (old["pool_geometry_sha256"] == q.sha256(config["pool_geometry_csv"])
                 and all(old["config"][key] == config[key]
                         for key in ("pool_geometry_csv", "qmin_threshold", "covalent_radii")))
    same_features = (same_pool and old["config"]["descriptor"] == config["descriptor"]
                     and old["descriptor_model_sha256"] == q.sha256(config["descriptor"]["model"]))

    root.mkdir(parents=True, exist_ok=True)
    for stale in root.glob(".reuse.*"):
        shutil.rmtree(stale)
    stage = root / f".reuse.{os.getpid()}"
    (stage / "labels").mkdir(parents=True)
    copied = {"pool": [], "features": []}
    if same_pool and q.sha256(source / "pool.npz") == q.read_json(source / "pool.json")["sha256"]:
        for name in POOL_FILES:
            shutil.copy2(source / name, stage / name)
        copied["pool"] = list(POOL_FILES)
    if (same_features and copied["pool"]
            and q.sha256(source / "features.npz") == q.read_json(source / "features.json")["sha256"]
            and q.sha256(source / "features_raw.npz") == q.read_json(source / "features.json")["raw_sha256"]):
        for name in FEATURE_FILES:
            shutil.copy2(source / name, stage / name)
        copied["features"] = list(FEATURE_FILES)

    labels, skipped = [], []
    for directory in sorted((source / "labels").iterdir()):
        completed = directory / "completed.json"
        if not completed.exists():
            skipped.append({"pool_index": int(directory.name),
                            "reason": "failed" if (directory / "failed.json").exists() else "unfinished"})
            continue
        record = q.read_json(completed)
        if record["pool_index"] != int(directory.name) or q.sha256(directory / "label.npz") != record["label_sha256"]:
            raise ValueError(f"{directory}: label.npz does not match completed.json")
        target = stage / "labels" / directory.name
        shutil.copytree(directory, target)
        q.atomic_json(target / "reused_from.json", {"source": str(directory), "label_sha256": record["label_sha256"]})
        labels.append(record["pool_index"])

    for item in sorted(stage.iterdir()):
        os.replace(item, root / item.name)
    stage.rmdir()
    q.atomic_json(root / "reused.json", {
        "source": str(source), "source_protocol_sha256": q.sha256(source / "protocol.json"),
        "checked": "VASP protocol section and pool checksum equal" + (", pool rule equal" if same_pool else "")
                   + (", descriptor model and settings equal" if same_features else ""),
        "copied_pool_files": copied["pool"], "copied_feature_files": copied["features"],
        "labels": labels, "skipped": skipped, "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(f"{root}: {len(labels)} labels, pool {bool(copied['pool'])}, descriptors {bool(copied['features'])}, "
          f"skipped {len(skipped)}")


if __name__ == "__main__":
    main()
