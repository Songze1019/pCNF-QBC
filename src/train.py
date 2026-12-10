#!/usr/bin/env python3
"""Unified flow-matching CNF training entry point.

All hyperparameters come from one YAML config file; see `src/configs/*.yaml`
for per-dataset examples.

Usage:
    python src/train.py --config src/configs/nacl.yaml
    python src/train.py --config src/configs/nacl.yaml --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


DEFAULT_CONFIG: dict = {
    # data
    "data_path": None,  # required: xyz file with training structures
    "out_root": None,  # required: run dir becomes <out_root>/<timestamp>
    "limit_configs": 0,  # >0: only read the first N frames
    "pbc": False,
    # model
    "network": "PaiNN",
    "hidden_channels": 128,
    "num_layers": 4,
    "num_rbf": 64,
    "cutoff": 5.0,
    "cutoff_mode": "smooth",
    "allow_legacy_cutoff": False,
    "num_elements": 83,
    "prior_std": 1.0,
    # optimization
    "batch_size": 16,
    "num_workers": 0,
    "carry_over_batch_sampler": False,
    "optimizer": "AdamW",
    "lr": 5.0e-4,
    "loss_type": "mse",  # standard squared flow-matching objective
    "scheduler_factor": 0.98,
    "scheduler_patience": 20,
    "lr_scheduler_monitor": "train/loss",
    "max_epochs": 1000,
    "seed": 42,
    "limit_train_batches": 1.0,
    # Lightning checkpoint whose CNF parameters initialize this fit (null: random initialization).
    # The optimizer and learning-rate schedule always start afresh.
    "init_checkpoint": None,
    # checkpointing / logging
    "checkpoint_every_n_epochs": 50,
    "print_every_n_epochs": 20,
    "log_every_n_steps": 1,
    "enable_progress_bar": True,
    # in-training monitoring on one fixed batch (0 disables)
    "nll_every_n_epochs": 0,
    "sample_every_n_epochs": 0,
    "nll_timesteps": 200,
    "hutchinson_samples": 1,
    "sample_timesteps": 50,
}

REQUIRED_KEYS = ("data_path", "out_root")


def load_config(path: Path) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        user_config = yaml.safe_load(fh) or {}
    if not isinstance(user_config, dict):
        raise ValueError(f"Config root must be a mapping: {path}")

    unknown = sorted(set(user_config) - set(DEFAULT_CONFIG))
    if unknown:
        raise ValueError(f"Unknown config keys in {path}: {unknown}")

    config = {**DEFAULT_CONFIG, **user_config}
    if config["loss_type"] != "mse":
        raise ValueError("loss_type must be 'mse'")
    if config["cutoff_mode"] not in ("smooth", "legacy"):
        raise ValueError("cutoff_mode must be smooth or legacy")
    if type(config["allow_legacy_cutoff"]) is not bool:
        raise ValueError("allow_legacy_cutoff must be a boolean")
    if config["cutoff_mode"] == "legacy" and not config["allow_legacy_cutoff"]:
        raise ValueError("legacy training requires allow_legacy_cutoff: true")
    missing = [key for key in REQUIRED_KEYS if not config.get(key)]
    if missing:
        raise ValueError(f"Missing required config keys in {path}: {missing}")
    return config


def validate_pbc_data(atomic_datas) -> None:
    """Backward-compatible import for the shared periodic-data validator."""
    from src.model.utils import validate_pbc_data as validate

    validate(atomic_datas)


ARCHITECTURE_KEYS = ("pbc", "network_type", "hidden_channels", "num_layers", "num_rbf",
                     "cutoff", "num_elements", "prior_std")


def initialize_from_checkpoint(model, path: Path) -> None:
    """Copy every CNF parameter from a checkpoint with the same architecture into `model`."""
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    mode = checkpoint.get("cnf_cutoff_mode", "legacy")
    if mode != model.cutoff_mode:
        raise ValueError(f"init_checkpoint cutoff mode {mode!r} differs from {model.cutoff_mode!r}")
    saved = checkpoint.get("hyper_parameters", {})
    changed = [key for key in ARCHITECTURE_KEYS if key in saved and saved[key] != model.hparams[key]]
    if changed:
        raise ValueError(f"init_checkpoint has a different CNF architecture: {changed}")
    model.load_state_dict(checkpoint["state_dict"], strict=True)


def run_training(config: dict) -> Path:
    if config["loss_type"] != "mse":
        raise ValueError("loss_type must be 'mse'")
    import torch
    from lightning.pytorch import Trainer, seed_everything
    from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
    from mace.tools import torch_geometric as tg

    from src.model.callbacks import (
        CarryOverBatchSampler,
        EpochPrintCallback,
        FlowMonitorCallback,
    )
    from src.model.normalizing_flow import BaseFlow
    from src.model.utils import load_atomic_datas

    torch.set_float32_matmul_precision("high")

    data_path = Path(config["data_path"])
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = Path(config["out_root"]) / timestamp
    ckpt_dir = run_dir / "checkpoints"
    sample_dir = run_dir / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8"
    )

    seed_everything(int(config["seed"]), workers=True)

    atomic_datas = load_atomic_datas(
        str(data_path),
        cutoff=float(config["cutoff"]),
        limit_configs=int(config["limit_configs"]),
        require_pbc=bool(config["pbc"]),
    )
    print(f"Loaded {len(atomic_datas)} configurations from {data_path}")

    if bool(config["carry_over_batch_sampler"]):
        batch_sampler = CarryOverBatchSampler(
            atomic_datas,
            batch_size=int(config["batch_size"]),
            shuffle=True,
            seed=int(config["seed"]),
        )
        train_loader = tg.dataloader.DataLoader(
            dataset=atomic_datas,
            batch_sampler=batch_sampler,
            num_workers=int(config["num_workers"]),
        )
    else:
        train_loader = tg.dataloader.DataLoader(
            dataset=atomic_datas,
            batch_size=int(config["batch_size"]),
            shuffle=True,
            drop_last=True,
            num_workers=int(config["num_workers"]),
        )

    model = BaseFlow(
        pbc=bool(config["pbc"]),
        network_type=str(config["network"]),
        hidden_channels=int(config["hidden_channels"]),
        num_layers=int(config["num_layers"]),
        num_rbf=int(config["num_rbf"]),
        cutoff=float(config["cutoff"]),
        num_elements=int(config["num_elements"]),
        cutoff_mode=str(config.get("cutoff_mode", "smooth")),
        allow_legacy_cutoff=bool(config.get("allow_legacy_cutoff", False)),
        prior_std=float(config["prior_std"]),
        loss_type=str(config["loss_type"]),
        optimizer_type=str(config["optimizer"]),
        lr=float(config["lr"]),
        lr_scheduler_monitor=str(config["lr_scheduler_monitor"]),
        factor=float(config["scheduler_factor"]),
        patience=int(config["scheduler_patience"]),
        sample_dir=sample_dir,
        data_path=data_path,
    )
    if config.get("init_checkpoint"):
        initialize_from_checkpoint(model, Path(config["init_checkpoint"]))
        print(f"Initialized CNF parameters from {config['init_checkpoint']}")

    callbacks = [
        ModelCheckpoint(
            dirpath=ckpt_dir,
            filename="flow-{epoch:03d}",
            every_n_epochs=int(config["checkpoint_every_n_epochs"]),
            save_top_k=-1,
            save_last=True,
        ),
        LearningRateMonitor(logging_interval="epoch"),
        EpochPrintCallback(every_n_epochs=int(config["print_every_n_epochs"])),
    ]

    nll_every = int(config["nll_every_n_epochs"])
    sample_every = int(config["sample_every_n_epochs"])
    if nll_every > 0 or sample_every > 0:
        sample_batch = next(iter(train_loader), None)
        if sample_batch is None:
            raise ValueError(
                "Cannot create the monitor callback with an empty train loader."
            )
        callbacks.append(
            FlowMonitorCallback(
                sample_batch=sample_batch,
                sample_dir=sample_dir,
                nll_every_n_epochs=nll_every,
                sample_every_n_epochs=sample_every,
                nll_timesteps=int(config["nll_timesteps"]),
                hutchinson_samples=int(config["hutchinson_samples"]),
                sample_timesteps=int(config["sample_timesteps"]),
            )
        )

    trainer = Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        max_epochs=int(config["max_epochs"]),
        default_root_dir=str(run_dir),
        callbacks=callbacks,
        log_every_n_steps=int(config["log_every_n_steps"]),
        enable_progress_bar=bool(config["enable_progress_bar"]),
        limit_train_batches=config["limit_train_batches"],
    )
    trainer.fit(model, train_dataloaders=train_loader)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a flow-matching CNF on an xyz dataset (YAML-config driven)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="YAML config file; see src/configs/*.yaml",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the resolved config, then exit",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    print("Resolved training configuration:")
    print(json.dumps(config, indent=2, default=str))
    if args.dry_run:
        return

    run_dir = run_training(config)
    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()
