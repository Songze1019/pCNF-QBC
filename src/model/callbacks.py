"""Lightning callbacks and samplers shared by the unified training entry point."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import torch
from lightning.pytorch.callbacks import Callback

from src.model.normalizing_flow import BaseFlow


class CarryOverBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Fixed-size batch sampler that carries the leftover tail into the next epoch."""

    def __init__(self, data_source, batch_size: int, shuffle: bool, seed: int):
        self.data_source = data_source
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._carry: list[int] = []

    def __iter__(self):
        num_samples = len(self.data_source)
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(num_samples, generator=generator).tolist()
        else:
            indices = list(range(num_samples))
        self.epoch += 1

        if self._carry:
            indices = self._carry + indices
            self._carry = []

        for i in range(0, len(indices), self.batch_size):
            batch = indices[i : i + self.batch_size]
            if len(batch) < self.batch_size:
                self._carry = batch
                break
            yield batch

    def __len__(self) -> int:
        return len(self.data_source) // self.batch_size


class EpochPrintCallback(Callback):
    """Print one training summary line every `every_n_epochs`."""

    def __init__(self, every_n_epochs: int = 20):
        super().__init__()
        self.every_n_epochs = every_n_epochs

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        epoch = trainer.current_epoch + 1
        if epoch % self.every_n_epochs != 0 and epoch != 1:
            return

        loss = trainer.callback_metrics.get("train/loss", float("nan"))
        lr = trainer.optimizers[0].param_groups[0]["lr"]
        print(
            f"Epoch {epoch}/{trainer.max_epochs}  loss={float(loss):.4f}  lr={lr:.2e}"
        )


class FlowMonitorCallback(Callback):
    """Periodically estimate NLL/BPD on one fixed batch and/or sample structures.

    The two periods are independent; a period of 0 disables that action. NLL
    uses CNF-style likelihood estimation with a Hutchinson divergence
    estimator, so it is much more expensive than the flow-matching MSE loss.
    """

    def __init__(
        self,
        sample_batch,
        sample_dir: Path,
        nll_every_n_epochs: int = 0,
        sample_every_n_epochs: int = 0,
        nll_timesteps: int = 200,
        hutchinson_samples: int = 1,
        sample_timesteps: int = 50,
    ):
        super().__init__()
        self.sample_batch = sample_batch
        self.sample_dir = Path(sample_dir)
        self.nll_every_n_epochs = nll_every_n_epochs
        self.sample_every_n_epochs = sample_every_n_epochs
        self.nll_timesteps = nll_timesteps
        self.hutchinson_samples = hutchinson_samples
        self.sample_timesteps = sample_timesteps

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        epoch = trainer.current_epoch + 1
        do_nll = self.nll_every_n_epochs > 0 and epoch % self.nll_every_n_epochs == 0
        do_sample = (
            self.sample_every_n_epochs > 0
            and epoch % self.sample_every_n_epochs == 0
        )
        if not (do_nll or do_sample):
            return

        flow = cast(BaseFlow, pl_module)
        flow.eval()
        batch = self.sample_batch.to(flow.device)
        batch_index = batch.batch if hasattr(batch, "batch") else batch["batch"]
        cell = batch["cell"] if hasattr(batch, "cell") else None

        if do_nll:
            self._log_nll(flow, batch, batch_index, cell)

        if do_sample:
            self.sample_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.sample_dir / f"epoch_{epoch:04d}.xyz"
            with torch.no_grad():
                flow.sample(
                    atomic_numbers=batch["atomic_numbers"],
                    batch=batch_index,
                    cell=cell if flow.pbc else None,
                    n_timesteps=self.sample_timesteps,
                    out_path=out_path,
                )

        flow.train()

    def _log_nll(self, flow: BaseFlow, batch, batch_index, cell) -> None:
        num_graphs = int(batch_index.max().item()) + 1
        n_atoms = torch.bincount(batch_index, minlength=num_graphs).to(flow.device)

        with torch.enable_grad():
            nll, nll_noconst = flow.nll(
                atomic_numbers=batch["atomic_numbers"],
                pos=batch["pos"],
                batch=batch_index,
                cell=cell,
                n_timesteps=self.nll_timesteps,
                hutchinson_samples=self.hutchinson_samples,
                include_prior_constant=None,
            )

        def _log(key: str, value, prog_bar: bool = False) -> None:
            flow.log(
                key,
                value,
                on_step=False,
                on_epoch=True,
                prog_bar=prog_bar,
                logger=True,
                batch_size=num_graphs,
            )

        _log("train/nll_est", nll.mean(), prog_bar=True)
        _log("train/nll_est_noconst", nll_noconst.mean())
        _log("train/nll_est_per_atom", (nll / n_atoms.clamp(min=1)).mean())

        if flow.pbc:
            if cell is None:
                raise ValueError("cell is required for PBC NLL logging.")
            cell_graph = flow._reshape_batched_cell(cell, batch=batch_index)
            volumes = torch.linalg.det(cell_graph).abs().clamp_min(1e-12)
            prior_const = -n_atoms.to(nll.dtype) * torch.log(volumes.to(nll.dtype))
            _log("train/nll_prior_const", (-prior_const).mean())
        else:
            dof = (3 * n_atoms - 3).clamp(min=1).to(dtype=nll.dtype)
            ln2 = torch.log(
                torch.tensor(2.0, device=flow.device, dtype=nll.dtype)
            )
            _log("train/bpd_est", (nll / (dof * ln2)).mean())
