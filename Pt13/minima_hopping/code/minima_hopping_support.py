#!/usr/bin/env python3
"""Shared geometry, quench, MACE, and recall helpers for Pt13 minima hopping."""

from __future__ import annotations

import json
import logging
import os
import time
import traceback
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import networkx as nx
import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
from ase.optimize import FIRE
from dscribe.descriptors import SOAP
from networkx.algorithms.isomorphism import GraphMatcher, categorical_node_match
from scipy.special import sph_harm_y


SCRIPT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = SCRIPT_ROOT.parent / "inputs/cnf-qbc.model"
DEFAULT_REFERENCES = (
    SCRIPT_ROOT.parent / "prepared/references.extxyz"
)

PLUMED_SWITCH_FLOOR = 1.0e-5
ENERGY_TOLERANCE_EV = 0.01
RMSD_TOLERANCE_A = 0.075
SOAP_DUPLICATE_DISTANCE = 0.01
PRACTICAL_ENERGY_TOLERANCE_EV = 0.05
PRACTICAL_RMSD_TOLERANCE_A = 0.10
PRACTICAL_SOAP_DISTANCE = 0.02
TOPOLOGY_CUTOFF_A = 3.2
TARGET_TOPOLOGY_CUTOFF_A = 2.9
TARGET_ALLOW_MIRROR = True


class NumericalSafetyError(RuntimeError):
    """Raised when an MD escape or quench becomes numerically unsafe."""


@dataclass(frozen=True)
class RunConfig:
    """Minimal MACE and descriptor configuration used by this workflow."""

    model: str = str(DEFAULT_MODEL)
    device: str = "cuda"
    default_dtype: str = "float32"
    enable_cueq: bool = False
    enable_oeq: bool = False
    head: str = ""
    cell_a: float = 20.0
    coordination_r0_a: float = 3.2
    coordination_nn: int = 12
    topology_cutoff_a: float = TOPOLOGY_CUTOFF_A


@dataclass(frozen=True)
class QuenchConfig:
    """Quench and geometry settings shared by minima-hopping moves."""

    model: str = str(DEFAULT_MODEL)
    references: str = str(DEFAULT_REFERENCES)
    device: str = "cuda"
    default_dtype: str = "float32"
    enable_cueq: bool = False
    enable_oeq: bool = False
    head: str = ""
    seed: int = 20260821
    target_steps: int = 1_000
    cell_a: float = 20.0
    quench_fmax_ev_a: float = 0.02
    quench_max_steps: int = 2_000
    max_force_guard_ev_a: float = 10_000.0
    proposal_min_pair_a: float = 1.5
    proposal_max_radius_a: float = 6.0
    connectivity_cutoff_a: float = 3.4


@dataclass
class QuenchResult:
    status: str
    converged: bool
    connected: bool
    atoms: Atoms | None
    energy_ev: float | None
    forces: np.ndarray | None
    max_force_ev_a: float | None
    optimization_steps: int
    error: str | None
    wall_time_s: float


@dataclass
class MinimumCandidate:
    atoms: Atoms
    energy_ev: float
    source_run: str
    source_step: int
    source_candidate_id: int
    frame_path: str
    graph: nx.Graph
    soap: np.ndarray


@dataclass
class LiteratureTarget:
    reference_id: str
    label: str
    energy_ev: float
    candidate: MinimumCandidate


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_write_atoms(path: Path, atoms: Atoms) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp{path.suffix}")
    write(temporary, atoms, format="extxyz")
    os.replace(temporary, path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def make_mace_calculator(config: RunConfig) -> Any:
    if config.device.startswith("cuda"):
        if not os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError(
                "Refusing CUDA model evaluation outside Slurm. For one GPU use: "
                "srun -p 4V100 --gres=gpu:1 --qos=improper-gpu --pty bash"
            )
        partition = os.environ.get("SLURM_JOB_PARTITION")
        if partition and partition not in {"4V100", "16V100"}:
            raise RuntimeError(
                f"Expected 4V100 or 16V100 partition, got {partition}"
            )

    model = Path(config.model)
    if not model.is_file():
        raise FileNotFoundError(f"Missing MACE model: {model}")

    from mace.calculators import MACECalculator

    kwargs: dict[str, Any] = {
        "model_paths": str(model),
        "device": config.device,
        "default_dtype": config.default_dtype,
        "enable_cueq": config.enable_cueq,
        "enable_oeq": config.enable_oeq,
    }
    if config.head:
        kwargs["head"] = config.head
    return MACECalculator(**kwargs)


def mace_run_config(config: QuenchConfig) -> RunConfig:
    return RunConfig(
        model=config.model,
        device=config.device,
        default_dtype=config.default_dtype,
        enable_cueq=config.enable_cueq,
        enable_oeq=config.enable_oeq,
        head=config.head,
        cell_a=config.cell_a,
        topology_cutoff_a=TOPOLOGY_CUTOFF_A,
    )


def smooth_contacts(distances: np.ndarray, config: RunConfig) -> np.ndarray:
    x = np.asarray(distances, dtype=float) / config.coordination_r0_a
    raw_contacts = 1.0 / (1.0 + np.power(x, config.coordination_nn))
    switch_xmax = (
        (1.0 / PLUMED_SWITCH_FLOOR) - 1.0
    ) ** (1.0 / config.coordination_nn)
    contacts = np.where(
        x < switch_xmax,
        (raw_contacts - PLUMED_SWITCH_FLOOR) / (1.0 - PLUMED_SWITCH_FLOOR),
        0.0,
    )
    return np.clip(contacts, 0.0, 1.0)


def steinhardt_order(
    positions: np.ndarray,
    adjacency: np.ndarray,
    degree: int,
) -> float:
    pairs = np.argwhere(np.triu(adjacency, k=1))
    if not pairs.size:
        return 0.0
    vectors = positions[pairs[:, 1]] - positions[pairs[:, 0]]
    norms = np.linalg.norm(vectors, axis=1)
    theta = np.arccos(np.clip(vectors[:, 2] / norms, -1.0, 1.0))
    phi = np.mod(np.arctan2(vectors[:, 1], vectors[:, 0]), 2.0 * np.pi)
    qlm = np.asarray(
        [
            np.mean(sph_harm_y(degree, order, theta, phi))
            for order in range(-degree, degree + 1)
        ]
    )
    return float(
        np.sqrt(4.0 * np.pi * np.sum(np.abs(qlm) ** 2) / (2 * degree + 1))
    )


def geometric_descriptors(atoms: Atoms, config: RunConfig) -> dict[str, Any]:
    distance_matrix = atoms.get_all_distances(mic=False)
    upper_indices = np.triu_indices(len(atoms), k=1)
    distances = distance_matrix[upper_indices]
    pair_contacts = smooth_contacts(distances, config)
    contact_matrix = np.zeros_like(distance_matrix)
    contact_matrix[upper_indices] = pair_contacts
    contact_matrix[(upper_indices[1], upper_indices[0])] = pair_contacts
    atomic_coordination = np.sum(contact_matrix, axis=1)

    center = atoms.get_center_of_mass()
    centered_positions = atoms.positions - center
    radii = np.linalg.norm(centered_positions, axis=1)
    gyration_tensor = centered_positions.T @ centered_positions / len(atoms)
    eigenvalues = np.clip(np.linalg.eigvalsh(gyration_tensor), 0.0, None)
    eigenvalue_sum = float(np.sum(eigenvalues))
    pair_products = (
        eigenvalues[0] * eigenvalues[1]
        + eigenvalues[1] * eigenvalues[2]
        + eigenvalues[2] * eigenvalues[0]
    )
    kappa2 = 1.0 - 3.0 * pair_products / eigenvalue_sum**2

    adjacency = (distance_matrix < config.topology_cutoff_a) & (
        distance_matrix > 0.0
    )
    graph = nx.from_numpy_array(adjacency)
    nx.set_node_attributes(graph, "Pt", "element")
    topology_hash = nx.weisfeiler_lehman_graph_hash(
        graph,
        node_attr="element",
        iterations=len(atoms),
    )
    return {
        "zbar_python": float(2.0 * np.sum(pair_contacts) / len(atoms)),
        "rg_python_A": float(np.sqrt(eigenvalue_sum)),
        "min_atomic_coordination": float(np.min(atomic_coordination)),
        "max_atomic_coordination": float(np.max(atomic_coordination)),
        "relative_shape_anisotropy": float(np.clip(kappa2, 0.0, 1.0)),
        "q4": steinhardt_order(atoms.positions, adjacency, 4),
        "q6": steinhardt_order(atoms.positions, adjacency, 6),
        "topology_hash": topology_hash,
        "topology_edges": int(np.count_nonzero(np.triu(adjacency, k=1))),
        "min_pair_distance_A": float(np.min(distances)),
        "max_pair_distance_A": float(np.max(distances)),
        "max_radius_A": float(np.max(radii)),
    }


def pair_geometry(atoms: Atoms) -> tuple[float, float]:
    distances = atoms.get_all_distances(mic=False)
    upper = distances[np.triu_indices(len(atoms), k=1)]
    center = atoms.get_center_of_mass()
    radii = np.linalg.norm(atoms.positions - center, axis=1)
    return float(np.min(upper)), float(np.max(radii))


def connectivity_graph(atoms: Atoms, cutoff_a: float) -> nx.Graph:
    distances = atoms.get_all_distances(mic=False)
    adjacency = (distances < cutoff_a) & (distances > 0.0)
    graph = nx.from_numpy_array(adjacency)
    nx.set_node_attributes(graph, "Pt", "element")
    return graph


def is_connected(atoms: Atoms, cutoff_a: float) -> bool:
    return nx.is_connected(connectivity_graph(atoms, cutoff_a))


def center_on_cell(atoms: Atoms, cell_a: float) -> None:
    target = np.full(3, cell_a / 2.0)
    atoms.positions += target - atoms.get_center_of_mass()


def atoms_from_positions(positions: np.ndarray, cell_a: float) -> Atoms:
    atoms = Atoms("Pt13", positions=np.asarray(positions, dtype=float))
    atoms.set_cell([cell_a] * 3)
    atoms.pbc = (False, False, False)
    center_on_cell(atoms, cell_a)
    atoms.info.update(
        {
            "charge": 0,
            "spin": 1,
            "external_field": [0.0, 0.0, 0.0],
        }
    )
    return atoms


def centered_result_image(
    atoms: Atoms,
    energy_ev: float,
    forces: np.ndarray,
    config: QuenchConfig,
) -> Atoms:
    image = atoms.copy()
    image.set_cell([config.cell_a] * 3)
    image.pbc = (False, False, False)
    center_on_cell(image, config.cell_a)
    image.calc = SinglePointCalculator(
        image,
        energy=energy_ev,
        forces=np.asarray(forces, dtype=float).copy(),
    )
    return image


def quench(
    atoms: Atoms,
    calculator: Any,
    config: QuenchConfig,
    step_callback: (
        Callable[[Atoms, int, float, np.ndarray], None] | None
    ) = None,
) -> QuenchResult:
    start = time.monotonic()
    working = atoms.copy()
    working.calc = calculator
    optimizer = FIRE(working, logfile=None)

    def numerical_guard() -> None:
        energy = float(np.asarray(working.get_potential_energy()).reshape(-1)[0])
        forces = np.asarray(working.get_forces(), dtype=float)
        if not np.isfinite(energy) or not np.all(np.isfinite(forces)):
            raise NumericalSafetyError("non-finite MACE energy or force")
        observed = float(np.max(np.linalg.norm(forces, axis=1)))
        if observed > config.max_force_guard_ev_a:
            raise NumericalSafetyError(
                f"max force {observed:.6g} eV/A exceeds guard"
            )

    optimizer.attach(numerical_guard, interval=1)
    if step_callback is not None:
        def record_step() -> None:
            energy = float(
                np.asarray(working.get_potential_energy()).reshape(-1)[0]
            )
            forces = np.asarray(working.get_forces(), dtype=float)
            step_callback(
                working,
                int(optimizer.nsteps),
                energy,
                forces,
            )

        optimizer.attach(record_step, interval=1)
    try:
        optimizer_converged = bool(
            optimizer.run(
                fmax=config.quench_fmax_ev_a,
                steps=config.quench_max_steps,
            )
        )
        energy = float(np.asarray(working.get_potential_energy()).reshape(-1)[0])
        forces = np.asarray(working.get_forces(), dtype=float)
        maximum_force = float(np.max(np.linalg.norm(forces, axis=1)))
        if not np.isfinite(energy) or not np.all(np.isfinite(forces)):
            raise NumericalSafetyError("non-finite final MACE result")
        converged = bool(
            optimizer_converged and maximum_force <= config.quench_fmax_ev_a
        )
        image = centered_result_image(working, energy, forces, config)
        connected = bool(
            converged and is_connected(image, config.connectivity_cutoff_a)
        )
        if not converged:
            status = "max_steps"
        elif not connected:
            status = "fragmented"
        else:
            status = "converged"
        return QuenchResult(
            status=status,
            converged=converged,
            connected=connected,
            atoms=image,
            energy_ev=energy,
            forces=forces,
            max_force_ev_a=maximum_force,
            optimization_steps=int(optimizer.nsteps),
            error=None,
            wall_time_s=time.monotonic() - start,
        )
    except Exception as error:
        error_text = "".join(
            traceback.format_exception_only(type(error), error)
        ).strip()
        status = (
            "numerical_guard"
            if isinstance(error, NumericalSafetyError)
            else "optimizer_error"
        )
        logging.warning("Quench failed: %s", error_text)
        return QuenchResult(
            status=status,
            converged=False,
            connected=False,
            atoms=None,
            energy_ev=None,
            forces=None,
            max_force_ev_a=None,
            optimization_steps=int(optimizer.nsteps),
            error=error_text,
            wall_time_s=time.monotonic() - start,
        )


def topology_graph(atoms: Atoms, cutoff_a: float = TOPOLOGY_CUTOFF_A) -> nx.Graph:
    distances = atoms.get_all_distances(mic=False)
    adjacency = (distances < cutoff_a) & (distances > 0.0)
    graph = nx.from_numpy_array(adjacency)
    nx.set_node_attributes(graph, "Pt", "element")
    return graph


def normalized_soap(descriptor: SOAP, atoms: Atoms) -> np.ndarray:
    vector = np.asarray(descriptor.create(atoms, n_jobs=1), dtype=float).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise RuntimeError("SOAP descriptor has zero norm")
    return vector / norm


def soap_distance_between(reference: np.ndarray, target: np.ndarray) -> float:
    cosine_similarity = float(np.clip(reference @ target, -1.0, 1.0))
    return float(np.sqrt(max(0.0, 2.0 - 2.0 * cosine_similarity)))


def kabsch_rmsd(reference: np.ndarray, target: np.ndarray, allow_mirror: bool = False) -> float:
    reference = reference - np.mean(reference, axis=0)
    target = target - np.mean(target, axis=0)
    covariance = reference.T @ target
    left, _, right_t = np.linalg.svd(covariance)
    sign = 1.0 if allow_mirror else np.sign(np.linalg.det(left @ right_t))
    correction = np.diag([1.0, 1.0, sign])
    rotation = left @ correction @ right_t
    difference = reference @ rotation - target
    return float(np.sqrt(np.mean(np.sum(difference * difference, axis=1))))


def permutation_invariant_rmsd(
    reference: MinimumCandidate,
    target: MinimumCandidate,
    early_stop: float = RMSD_TOLERANCE_A,
    allow_mirror: bool = False,
) -> float:
    node_match = categorical_node_match("element", "")
    matcher = GraphMatcher(reference.graph, target.graph, node_match=node_match)
    best = float("inf")
    for mapping in matcher.isomorphisms_iter():
        reordered = np.asarray(
            [target.atoms.positions[mapping[index]] for index in range(13)]
        )
        rmsd = kabsch_rmsd(reference.atoms.positions, reordered, allow_mirror=allow_mirror)
        best = min(best, rmsd)
        if best <= early_stop:
            break
    return best


def make_soap() -> SOAP:
    return SOAP(
        species=["Pt"],
        periodic=False,
        r_cut=6.0,
        n_max=8,
        l_max=6,
        sigma=0.3,
        average="inner",
        sparse=False,
    )


def make_candidate(
    atoms: Atoms,
    energy_ev: float,
    name: str,
    descriptor: SOAP,
) -> MinimumCandidate:
    return MinimumCandidate(
        atoms=atoms,
        energy_ev=energy_ev,
        source_run=name,
        source_step=0,
        source_candidate_id=0,
        frame_path=name,
        graph=topology_graph(atoms),
        soap=normalized_soap(descriptor, atoms),
    )


def load_targets(path: Path) -> tuple[list[LiteratureTarget], SOAP]:
    if not path.is_file():
        raise FileNotFoundError(path)
    images = read(path, index=":")
    descriptor = make_soap()
    targets: list[LiteratureTarget] = []
    for image in images:
        if not bool(image.info.get("include_in_recall", False)):
            continue
        reference_id = str(image.info["reference_id"])
        label = str(image.info["reference_label"])
        energy_ev = float(image.info["mace_energy_eV"])
        targets.append(
            LiteratureTarget(
                reference_id=reference_id,
                label=label,
                energy_ev=energy_ev,
                candidate=make_candidate(
                    image,
                    energy_ev,
                    reference_id,
                    descriptor,
                ),
            )
        )
    if len(targets) != 4:
        raise RuntimeError(
            f"Expected four included literature targets, found {len(targets)}"
        )
    return targets, descriptor


def load_single_target(path: Path, descriptor: SOAP) -> LiteratureTarget:
    """Load one structure target without changing the literature recall set."""
    if not path.is_file():
        raise FileNotFoundError(path)
    images = read(path, index=":")
    if len(images) != 1:
        raise RuntimeError(f"Expected one target in {path}, found {len(images)}")
    image = images[0]
    reference_id = str(image.info["reference_id"])
    label = str(image.info["reference_label"])
    energy_ev = float(image.info["mace_energy_eV"])
    return LiteratureTarget(
        reference_id=reference_id,
        label=label,
        energy_ev=energy_ev,
        candidate=make_candidate(
            image,
            energy_ev,
            reference_id,
            descriptor,
        ),
    )


def target_diagnostics(
    atoms: Atoms,
    energy_ev: float,
    name: str,
    targets: list[LiteratureTarget],
    descriptor: SOAP,
) -> dict[str, dict[str, Any]]:
    candidate = make_candidate(atoms, energy_ev, name, descriptor)
    candidate = replace(candidate, graph=topology_graph(atoms, TARGET_TOPOLOGY_CUTOFF_A))
    diagnostics: dict[str, dict[str, Any]] = {}
    for target in targets:
        reference = replace(target.candidate, graph=topology_graph(
            target.candidate.atoms, TARGET_TOPOLOGY_CUTOFF_A))
        energy_difference = abs(energy_ev - target.energy_ev)
        soap_distance = soap_distance_between(
            candidate.soap,
            target.candidate.soap,
        )
        graph_isomorphic = nx.is_isomorphic(
            candidate.graph,
            reference.graph,
            node_match=categorical_node_match("element", ""),
        )
        rmsd: float | None = None
        if graph_isomorphic:
            rmsd = permutation_invariant_rmsd(
                reference,
                candidate,
                early_stop=0.0,
                allow_mirror=TARGET_ALLOW_MIRROR,
            )
        practical_match = bool(
            energy_difference <= PRACTICAL_ENERGY_TOLERANCE_EV
            and soap_distance <= PRACTICAL_SOAP_DISTANCE
            and graph_isomorphic
            and rmsd is not None
            and rmsd <= PRACTICAL_RMSD_TOLERANCE_A
        )
        strict_match = bool(
            energy_difference <= ENERGY_TOLERANCE_EV
            and soap_distance <= SOAP_DUPLICATE_DISTANCE
            and graph_isomorphic
            and rmsd is not None
            and rmsd <= RMSD_TOLERANCE_A
        )
        diagnostics[target.reference_id] = {
            "label": target.label,
            "energy_difference_eV": energy_difference,
            "soap_distance": soap_distance,
            "graph_isomorphic": graph_isomorphic,
            "permutation_invariant_rmsd_A": rmsd,
            "practical_match": practical_match,
            "strict_match": strict_match,
        }
    return diagnostics


def slurm_gpu_tokens() -> list[str]:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError(
            "Four-GPU minima hopping must run inside: "
            "srun -p 16V100 --gres=gpu:4 --qos=huge-gpu --pty bash"
        )
    partition = os.environ.get("SLURM_JOB_PARTITION")
    if partition and partition != "16V100":
        raise RuntimeError(f"Expected 16V100 partition, got {partition}")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    tokens = [token.strip() for token in visible.split(",") if token.strip()]
    if not tokens:
        tokens = [str(index) for index in range(4)]
    if len(tokens) < 4:
        raise RuntimeError(
            f"Four GPUs requested, but CUDA_VISIBLE_DEVICES={visible!r}"
        )
    return tokens[:4]
