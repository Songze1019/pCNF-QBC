#!/usr/bin/env python3
"""Unified estimation entry point for trained flow-matching CNF checkpoints.

Subcommands:
    nll     Label every frame of an xyz file with CNF NLL/BPD estimates.
    sample  Generate structures with the trained flow, using template frames
            for composition (and cell when the model is periodic).
    check   BPD ranking-consistency check across Hutchinson sample counts,
            optionally across two checkpoints.

Usage:
    python src/estimate.py nll --ckpt <ckpt> --xyz <frames.xyz>
    python src/estimate.py sample --ckpt <ckpt> --template-xyz <frames.xyz> --out samples.xyz
    python src/estimate.py check --ckpt-a <ckpt> [--ckpt-b <ckpt>] --xyz <frames.xyz>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------


def _resolve_device(device_arg: str):
    import torch

    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _seed_everything(seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_model(ckpt_path: Path, device, allow_legacy_cutoff: bool = False):
    from src.model.normalizing_flow import BaseFlow

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    model = BaseFlow.load_from_checkpoint(
        str(ckpt_path), map_location=device, allow_legacy_cutoff=allow_legacy_cutoff
    )
    model.to(device)
    model.eval()
    return model


def _load_batches(
    xyz_path: Path, cutoff: float, batch_size: int, require_pbc: bool = False
) -> list:
    from src.model.utils import get_data_loader, load_atomic_datas

    atomic_datas = load_atomic_datas(str(xyz_path), cutoff=cutoff, require_pbc=require_pbc)
    loader = get_data_loader(atomic_datas, batch_size=batch_size, shuffle=False)
    return list(loader)


def _batch_nll(model, batch, nll_timesteps: int, hutchinson_samples: int):
    """Per-graph (nll, nll_noconst, n_atoms) tensors for one batch."""
    import torch

    batch = batch.to(model.device)
    batch_index = batch.batch if hasattr(batch, "batch") else batch["batch"]
    num_graphs = int(batch_index.max().item()) + 1
    if model.pbc:
        pbc = getattr(batch, "pbc", None)
        if pbc is None or pbc.numel() != 3 * num_graphs or not bool((pbc == True).all()):
            raise ValueError("Periodic NLL requires pbc=[True, True, True] for every graph.")
    n_atoms = torch.bincount(batch_index, minlength=num_graphs).to(model.device)

    with torch.enable_grad():
        nll, nll_noconst = model.nll(
            atomic_numbers=batch["atomic_numbers"],
            pos=batch["pos"],
            batch=batch_index,
            cell=batch["cell"] if hasattr(batch, "cell") else None,
            n_timesteps=nll_timesteps,
            hutchinson_samples=hutchinson_samples,
            include_prior_constant=None,
        )
    return nll.detach(), nll_noconst.detach(), n_atoms


def _bpd_from_nll(model, nll, n_atoms):
    """Full bits-per-dimension over the effective coordinate degrees of freedom.

    Non-periodic graphs live in the zero-COM subspace (3N-3 dof); periodic
    graphs keep all 3N coordinates.
    """
    import torch

    dof = (3 * n_atoms) if model.pbc else (3 * n_atoms - 3)
    dof = dof.clamp(min=1).to(nll.dtype)
    ln2 = torch.log(
        torch.tensor(2.0, device=nll.device, dtype=nll.dtype)
    )
    return nll / (dof * ln2)


def _evaluate_bpd_list(
    model, batches, nll_timesteps: int, hutchinson_samples: int, progress_desc: str
) -> list[float]:
    from tqdm import tqdm

    values: list[float] = []
    for batch in tqdm(batches, desc=progress_desc, leave=False):
        nll, _nll_noconst, n_atoms = _batch_nll(
            model, batch, nll_timesteps=nll_timesteps, hutchinson_samples=hutchinson_samples
        )
        bpd = _bpd_from_nll(model, nll, n_atoms)
        values.extend(float(v) for v in bpd.float().cpu().tolist())
    return values


def _stats(values: list[float]) -> dict:
    import torch

    t = torch.tensor(values)
    return {
        "n": int(t.numel()),
        "mean": float(t.mean().item()),
        "std": float(t.std(unbiased=False).item()),
        "min": float(t.min().item()),
        "max": float(t.max().item()),
    }


# --------------------------------------------------------------------------
# nll: label xyz frames with NLL/BPD
# --------------------------------------------------------------------------


def cmd_nll(args: argparse.Namespace) -> None:
    from ase.io import read, write
    from tqdm import tqdm

    device = _resolve_device(args.device)
    _seed_everything(args.seed)

    model = _load_model(Path(args.ckpt), device, args.allow_legacy_cutoff)
    cutoff = args.cutoff if args.cutoff is not None else float(model.cutoff)

    xyz_path = Path(args.xyz)
    batches = _load_batches(
        xyz_path, cutoff=cutoff, batch_size=args.batch_size, require_pbc=model.pbc
    )

    nlls: list[float] = []
    per_atom: list[float] = []
    bpds: list[float] = []
    for batch in tqdm(batches, desc="nll batches"):
        nll, _nll_noconst, n_atoms = _batch_nll(
            model,
            batch,
            nll_timesteps=args.nll_timesteps,
            hutchinson_samples=args.hutchinson_samples,
        )
        bpd = _bpd_from_nll(model, nll, n_atoms)
        nlls.extend(float(v) for v in nll.float().cpu().tolist())
        per_atom.extend(
            float(v)
            for v in (nll / n_atoms.clamp(min=1)).float().cpu().tolist()
        )
        bpds.extend(float(v) for v in bpd.float().cpu().tolist())

    atoms_list = read(str(xyz_path), index=":")
    if len(atoms_list) != len(bpds):
        raise RuntimeError(
            f"Length mismatch: xyz has {len(atoms_list)} frames, "
            f"estimates have {len(bpds)} values"
        )

    for atoms, nll_v, per_atom_v, bpd_v in zip(atoms_list, nlls, per_atom, bpds):
        atoms.info = dict(atoms.info)
        atoms.info["nll"] = float(nll_v)
        atoms.info["nll_per_atom"] = float(per_atom_v)
        atoms.info["bpd"] = float(bpd_v)
        atoms.info["cnf_cutoff_mode"] = model.cutoff_mode

    out_xyz = (
        Path(args.out)
        if args.out
        else xyz_path.with_name(xyz_path.stem + "_with_bpd.xyz")
    )
    out_xyz.parent.mkdir(parents=True, exist_ok=True)
    write(str(out_xyz), atoms_list, format="extxyz")

    summary = {
        "configs": {
            "ckpt": str(args.ckpt),
            "xyz": str(xyz_path),
            "cutoff": cutoff,
            "batch_size": args.batch_size,
            "nll_timesteps": args.nll_timesteps,
            "hutchinson_samples": args.hutchinson_samples,
            "seed": args.seed,
            "device": str(device),
            "pbc": bool(model.pbc),
            "cutoff_mode": model.cutoff_mode,
            "legacy_cutoff_nll_risk": model.cutoff_mode == "legacy",
        },
        "out_xyz": str(out_xyz),
        "nll": _stats(nlls),
        "bpd": _stats(bpds),
    }
    summary_path = out_xyz.with_suffix(".json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote labeled frames: {out_xyz}")
    print(f"Wrote summary: {summary_path}")
    print(
        f"bpd: n={summary['bpd']['n']} mean={summary['bpd']['mean']:.6f} "
        f"std={summary['bpd']['std']:.6f}"
    )


# --------------------------------------------------------------------------
# sample: generate structures from the trained flow
# --------------------------------------------------------------------------


def cmd_sample(args: argparse.Namespace) -> None:
    import torch
    from mace.tools import torch_geometric as tg

    from src.model.utils import load_atomic_datas

    device = _resolve_device(args.device)
    _seed_everything(args.seed)

    model = _load_model(Path(args.ckpt), device, args.allow_legacy_cutoff)

    templates = load_atomic_datas(
        str(args.template_xyz), cutoff=float(model.cutoff), require_pbc=model.pbc
    )
    if args.repeat > 1:
        templates = [t for t in templates for _ in range(args.repeat)]

    loader = tg.dataloader.DataLoader(
        dataset=templates, batch_size=len(templates), shuffle=False
    )
    batch = next(iter(loader)).to(device)
    batch_index = batch.batch

    out_path = Path(args.out)
    with torch.no_grad():
        model.sample(
            atomic_numbers=batch["atomic_numbers"],
            batch=batch_index,
            cell=batch["cell"] if model.pbc else None,
            n_timesteps=args.timesteps,
            sampler_type=args.sampler,
            s_churn=args.s_churn,
            out_path=out_path,
        )

    num_samples = int(batch_index.max().item()) + 1
    print(f"Wrote {num_samples} sampled structures: {out_path}")


# --------------------------------------------------------------------------
# check: BPD ranking consistency across hutchinson_samples / checkpoints
# --------------------------------------------------------------------------


def _rank_desc(values: list[float]) -> list[int]:
    return sorted(range(len(values)), key=lambda i: (values[i], -i), reverse=True)


def _spearman(rank_a: dict[int, int], rank_b: dict[int, int], n: int) -> float:
    sum_d2 = 0
    for i in range(n):
        d = rank_a[i] - rank_b[i]
        sum_d2 += d * d
    return 1.0 - (6.0 * sum_d2) / (n * (n * n - 1))


def _kendall_tau(values_a: list[float], values_b: list[float]) -> float:
    n = len(values_a)
    concordant = 0
    discordant = 0
    for i in range(n):
        ai = values_a[i]
        bi = values_b[i]
        for j in range(i + 1, n):
            prod = (ai - values_a[j]) * (bi - values_b[j])
            if prod > 0:
                concordant += 1
            elif prod < 0:
                discordant += 1
    denom = n * (n - 1) / 2
    if denom == 0:
        return 0.0
    return (concordant - discordant) / denom


def _compare_pair(
    name_a: str, vals_a: list[float], name_b: str, vals_b: list[float]
) -> dict:
    if len(vals_a) != len(vals_b):
        raise RuntimeError(
            f"Length mismatch: {name_a}={len(vals_a)} vs {name_b}={len(vals_b)}"
        )

    n = len(vals_a)
    order_a = _rank_desc(vals_a)
    order_b = _rank_desc(vals_b)

    rank_a = {idx: r + 1 for r, idx in enumerate(order_a)}
    rank_b = {idx: r + 1 for r, idx in enumerate(order_b)}

    topk = {}
    for k in [5, 10, 20, 30, 50]:
        kk = min(k, n)
        set_a = set(order_a[:kk])
        set_b = set(order_b[:kk])
        inter = len(set_a & set_b)
        union = len(set_a | set_b)
        topk[str(kk)] = {
            "overlap": inter,
            "jaccard": float(inter / union) if union > 0 else 0.0,
        }

    abs_rank_diff = [abs(rank_a[i] - rank_b[i]) for i in range(n)]
    abs_rank_diff_sorted = sorted(abs_rank_diff)

    return {
        "a": name_a,
        "b": name_b,
        "same_full_order": order_a == order_b,
        "spearman": float(_spearman(rank_a, rank_b, n)),
        "kendall_tau": float(_kendall_tau(vals_a, vals_b)),
        "topk": topk,
        "rank_diff": {
            "mean": float(sum(abs_rank_diff) / n),
            "p50": int(abs_rank_diff_sorted[n // 2]),
            "max": int(max(abs_rank_diff_sorted)),
        },
        "top10_a": order_a[: min(10, n)],
        "top10_b": order_b[: min(10, n)],
    }


def _print_pairs(title: str, pairs: list[dict]) -> None:
    print(f"\n=== {title} ===")
    for row in pairs:
        print(
            f"{row['a']} vs {row['b']} | "
            f"same_full_order={row['same_full_order']} | "
            f"spearman={row['spearman']:.4f} | "
            f"kendall={row['kendall_tau']:.4f} | "
            f"top10_overlap={row['topk']['10']['overlap']}"
        )


def cmd_check(args: argparse.Namespace) -> None:
    device = _resolve_device(args.device)

    hutchinson_list = [int(x) for x in args.hutchinson]
    if len(hutchinson_list) < 2:
        raise ValueError("Need at least two --hutchinson values to compare.")

    ckpts = [(args.label_a, Path(args.ckpt_a))]
    if args.ckpt_b:
        ckpts.append((args.label_b, Path(args.ckpt_b)))

    xyz_path = Path(args.xyz)
    first_model = _load_model(ckpts[0][1], device, args.allow_legacy_cutoff)
    cutoff = args.cutoff if args.cutoff is not None else float(first_model.cutoff)
    batches = _load_batches(
        xyz_path, cutoff=cutoff, batch_size=args.batch_size, require_pbc=first_model.pbc
    )
    print(f"Prepared data: {len(batches)} batches from {xyz_path}")
    print(f"Device: {device}")

    bpd_table: dict[str, dict[str, list[float]]] = {}
    cutoff_modes: dict[str, str] = {}
    for tag_idx, (ckpt_tag, ckpt_path) in enumerate(ckpts):
        model = first_model if tag_idx == 0 else _load_model(
            ckpt_path, device, args.allow_legacy_cutoff
        )
        if tag_idx > 0 and model.pbc != first_model.pbc:
            # Reload original metadata: synthetic non-periodic cells cannot be
            # reused as physical periodic cells for the second checkpoint.
            batches = _load_batches(
                xyz_path, cutoff=cutoff, batch_size=args.batch_size, require_pbc=model.pbc
            )
        cutoff_modes[ckpt_tag] = model.cutoff_mode
        bpd_table[ckpt_tag] = {}
        for hs in hutchinson_list:
            print(f"Evaluating {ckpt_tag} with hutchinson_samples={hs} ...")
            # Reseed per evaluation so every (checkpoint, hs) pair sees the
            # same probe sequence.
            _seed_everything(args.seed)
            bpd_table[ckpt_tag][str(hs)] = _evaluate_bpd_list(
                model,
                batches,
                nll_timesteps=args.nll_timesteps,
                hutchinson_samples=hs,
                progress_desc=f"{ckpt_tag} h{hs}",
            )

    comparisons: dict[str, list[dict]] = {}
    for ckpt_tag, _ in ckpts:
        pairs = []
        for i in range(len(hutchinson_list)):
            for j in range(i + 1, len(hutchinson_list)):
                a = str(hutchinson_list[i])
                b = str(hutchinson_list[j])
                pairs.append(
                    _compare_pair(
                        name_a=f"h{a}",
                        vals_a=bpd_table[ckpt_tag][a],
                        name_b=f"h{b}",
                        vals_b=bpd_table[ckpt_tag][b],
                    )
                )
        comparisons[ckpt_tag] = pairs
        _print_pairs(f"{ckpt_tag} ranking consistency", pairs)

    cross_checkpoint_same_h = []
    if len(ckpts) == 2:
        label_a, label_b = ckpts[0][0], ckpts[1][0]
        for hs in hutchinson_list:
            hs_key = str(hs)
            cross_checkpoint_same_h.append(
                _compare_pair(
                    name_a=f"{label_a}_h{hs_key}",
                    vals_a=bpd_table[label_a][hs_key],
                    name_b=f"{label_b}_h{hs_key}",
                    vals_b=bpd_table[label_b][hs_key],
                )
            )
        _print_pairs(
            "Cross-checkpoint consistency at same hutchinson_samples",
            cross_checkpoint_same_h,
        )

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else Path(args.ckpt_a).parent.parent / f"check_hutchinson_{timestamp}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "configs": {
            "ckpt_a": str(args.ckpt_a),
            "ckpt_b": str(args.ckpt_b) if args.ckpt_b else None,
            "label_a": args.label_a,
            "label_b": args.label_b if args.ckpt_b else None,
            "xyz": str(xyz_path),
            "cutoff": cutoff,
            "batch_size": args.batch_size,
            "nll_timesteps": args.nll_timesteps,
            "hutchinson": hutchinson_list,
            "seed": args.seed,
            "device": str(device),
        },
        "bpd": bpd_table,
        "cutoff_modes": cutoff_modes,
        "legacy_cutoff_nll_risk": any(mode == "legacy" for mode in cutoff_modes.values()),
        "comparisons": comparisons,
        "cross_checkpoint_same_h": cross_checkpoint_same_h,
    }
    out_json = out_dir / "check_hutchinson.json"
    out_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(f"\nWrote results to: {out_json}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    _add_legacy_arg(parser)
    parser.add_argument(
        "--cutoff",
        type=float,
        default=None,
        help="Neighbor cutoff; defaults to the value stored in the checkpoint",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--nll-timesteps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", choices=("auto", "cuda", "cpu"), default="auto"
    )


def _add_legacy_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--allow-legacy-cutoff", action="store_true",
        help="Explicitly load old checkpoints with their original discontinuous "
             "cutoff; NLL/BPD may be unreliable",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Estimate with a trained flow-matching CNF checkpoint."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_nll = subparsers.add_parser(
        "nll", help="Label xyz frames with per-frame NLL/BPD estimates"
    )
    p_nll.add_argument("--ckpt", required=True)
    p_nll.add_argument("--xyz", required=True)
    p_nll.add_argument(
        "--out",
        default="",
        help="Output extxyz path. Default: <xyz-stem>_with_bpd.xyz next to input",
    )
    p_nll.add_argument("--hutchinson-samples", type=int, default=1)
    _add_common_args(p_nll)
    p_nll.set_defaults(func=cmd_nll)

    p_sample = subparsers.add_parser(
        "sample", help="Generate structures from the trained flow"
    )
    p_sample.add_argument("--ckpt", required=True)
    p_sample.add_argument(
        "--template-xyz",
        required=True,
        help="Frames providing atomic numbers (and cells for periodic models)",
    )
    p_sample.add_argument("--out", required=True, help="Output xyz path")
    p_sample.add_argument(
        "--repeat", type=int, default=1, help="Samples per template frame"
    )
    p_sample.add_argument("--timesteps", type=int, default=50)
    p_sample.add_argument("--sampler", choices=("ode", "stochastic"), default="ode")
    p_sample.add_argument("--s-churn", type=float, default=0.0)
    p_sample.add_argument("--seed", type=int, default=42)
    p_sample.add_argument(
        "--device", choices=("auto", "cuda", "cpu"), default="auto"
    )
    p_sample.set_defaults(func=cmd_sample)
    _add_legacy_arg(p_sample)

    p_check = subparsers.add_parser(
        "check",
        help="BPD ranking-consistency check across hutchinson_samples values",
    )
    p_check.add_argument("--ckpt-a", required=True)
    p_check.add_argument("--ckpt-b", default="", help="Optional second checkpoint")
    p_check.add_argument("--label-a", default="ckpt_a")
    p_check.add_argument("--label-b", default="ckpt_b")
    p_check.add_argument("--xyz", required=True)
    p_check.add_argument(
        "--hutchinson",
        type=int,
        nargs="+",
        default=[1, 2, 4, 6],
        help="hutchinson_samples values to compare",
    )
    p_check.add_argument(
        "--out-dir",
        default="",
        help="Output directory. Default: sibling of ckpt-a's checkpoints dir",
    )
    _add_common_args(p_check)
    p_check.set_defaults(func=cmd_check)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
