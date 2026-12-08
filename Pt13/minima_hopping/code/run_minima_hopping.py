#!/usr/bin/env python3
"""Run one restartable Pt13 MACE minima-hopping pilot.

The main move is a short NVE molecular-dynamics escape followed immediately by
FIRE quenching. Returns to the current or an accepted historical minimum
raise the escape temperature and retry without changing the energy window.
Unvisited minima enter the outer energy acceptance test. A strict match to the
designated stop target also enters that test, even if the coarser archive calls
it a revisit. All candidates are archived separately from accepted history.
Core-shell rescue is disabled.
Literature coordinates are starting points and hold-out evaluators; the start
frame is excluded from recall. Each logged step remains one escape attempt.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
import traceback
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
from ase import Atoms, units
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
from ase.md.velocitydistribution import (
    MaxwellBoltzmannDistribution,
    Stationary,
    ZeroRotation,
)
from ase.md.verlet import VelocityVerlet
from mirror_rmsd import matching_rmsd

from minima_hopping_support import (
    DEFAULT_MODEL,
    DEFAULT_REFERENCES,
    ENERGY_TOLERANCE_EV,
    SOAP_DUPLICATE_DISTANCE,
    QuenchConfig,
    NumericalSafetyError,
    QuenchResult,
    append_jsonl,
    atomic_write_atoms,
    center_on_cell,
    load_single_target,
    load_targets,
    mace_run_config,
    pair_geometry,
    quench,
    target_diagnostics,
    atomic_write_json,
    geometric_descriptors,
    make_mace_calculator,
    make_candidate,
    now_iso,
)


SCRIPT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = SCRIPT_ROOT / "minima_hopping"
DEFAULT_MACE_GM = SCRIPT_ROOT / "validation/mace_gm/mace_gm.extxyz"
STATE_SCHEMA_VERSION = 6
ACCEPTANCE_POLICY = "near_target_refinement_dual_history_v6"


@dataclass(frozen=True)
class MinimaHoppingConfig:
    model: str = str(DEFAULT_MODEL)
    references: str = str(DEFAULT_REFERENCES)
    device: str = "cuda"
    default_dtype: str = "float32"
    enable_cueq: bool = False
    enable_oeq: bool = False
    head: str = ""
    seed: int = 20260821
    start_reference_id: str = "pavan_2013_ih"
    target_steps: int = 1_000
    stop_target: str = ""
    stop_on_target: bool = True
    record_phase_trajectory: bool = False
    cell_a: float = 20.0

    dt_fs: float = 1.0
    initial_md_temperature_k: float = 600.0
    min_md_temperature_k: float = 100.0
    max_md_temperature_k: float = 5_000.0
    revisit_temperature_factor: float = 1.10
    new_temperature_factor: float = 1.02
    md_target_minima: int = 2
    md_min_steps: int = 10
    md_max_steps: int = 500
    md_temperature_abort_k: float = 20_000.0

    initial_energy_window_ev: float = 1.0
    min_energy_window_ev: float = 0.10
    max_energy_window_ev: float = 3.0
    energy_window_factor: float = 1.05

    quench_fmax_ev_a: float = 0.02
    quench_max_steps: int = 2_000
    refine_near_target: bool = True
    target_refinement_fmax_ev_a: float = 0.001
    max_force_guard_ev_a: float = 10_000.0
    connectivity_cutoff_a: float = 3.4
    proposal_min_pair_a: float = 1.5
    proposal_max_radius_a: float = 6.0

    novelty_energy_tolerance_ev: float = 0.05
    novelty_soap_distance: float = 0.02
    novelty_rmsd_tolerance_a: float = 0.075
    novelty_relaxed_energy_tolerance_ev: float = 0.01
    novelty_relaxed_soap_distance: float = 0.05



@dataclass
class EscapeResult:
    status: str
    atoms: Atoms | None
    md_steps: int
    potential_minima_seen: int
    initial_temperature_k: float
    maximum_temperature_k: float | None
    initial_total_energy_ev: float | None
    final_total_energy_ev: float | None
    energy_drift_ev: float | None
    min_pair_distance_a: float | None
    max_radius_a: float | None
    error: str | None
    wall_time_s: float


class CalculatorCallCounter:
    """Count actual calculator ``calculate`` invocations without recaching."""

    def __init__(self, calculator: Any, initial_count: int = 0) -> None:
        self.count = int(initial_count)
        original_calculate = calculator.calculate

        def counted_calculate(*args: Any, **kwargs: Any) -> Any:
            self.count += 1
            return original_calculate(*args, **kwargs)

        calculator.calculate = counted_calculate


def phase_frame(
    atoms: Atoms,
    energy_ev: float,
    forces: np.ndarray,
    metadata: dict[str, Any],
) -> Atoms:
    """Create a self-contained extxyz image from one NVE or FIRE state."""
    image = atoms.copy()
    image.info.clear()
    image.info.update(metadata)
    image.info["mace_energy_eV"] = float(energy_ev)
    image.info["max_force_eV_A"] = float(
        np.max(np.linalg.norm(np.asarray(forces, dtype=float), axis=1))
    )
    image.calc = SinglePointCalculator(
        image,
        energy=float(energy_ev),
        forces=np.asarray(forces, dtype=float).copy(),
    )
    return image


def atomic_write_phase_frames(path: Path, frames: list[Atoms]) -> None:
    """Write all frames from one committed MH step atomically."""
    if not frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    write(temporary, frames, format="extxyz")
    os.replace(temporary, path)


def escape_metadata(result: EscapeResult) -> dict[str, Any]:
    """Return the JSON-safe portion of an MD escape result."""
    return {
        key: value
        for key, value in asdict(result).items()
        if key != "atoms"
    }


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        force=True,
    )


def validate_config(config: MinimaHoppingConfig) -> None:
    if config.target_steps < 0:
        raise ValueError("target_steps must be nonnegative")
    if config.dt_fs <= 0.0:
        raise ValueError("dt_fs must be positive")
    if not (
        0.0
        < config.min_md_temperature_k
        <= config.initial_md_temperature_k
        <= config.max_md_temperature_k
    ):
        raise ValueError("MD-temperature bounds are inconsistent")
    if config.revisit_temperature_factor <= 1.0:
        raise ValueError("revisit temperature factor must exceed one")
    if config.new_temperature_factor <= 1.0:
        raise ValueError("new temperature factor must exceed one")
    if not (
        0 < config.md_min_steps <= config.md_max_steps
        and config.md_target_minima > 0
    ):
        raise ValueError("MD escape-step settings are inconsistent")
    if not (
        0.0
        < config.min_energy_window_ev
        <= config.initial_energy_window_ev
        <= config.max_energy_window_ev
    ):
        raise ValueError("energy-window bounds are inconsistent")
    if config.energy_window_factor <= 1.0:
        raise ValueError("energy-window factor must exceed one")
    if config.quench_fmax_ev_a <= 0.0 or config.quench_max_steps <= 0:
        raise ValueError("quench thresholds must be positive")
    if config.refine_near_target and not (
        0 < config.target_refinement_fmax_ev_a <= config.quench_fmax_ev_a
    ):
        raise ValueError("target refinement must be positive and at least as tight as ordinary quenching")
    if min(config.novelty_energy_tolerance_ev, config.novelty_soap_distance,
           config.novelty_rmsd_tolerance_a, config.novelty_relaxed_energy_tolerance_ev,
           config.novelty_relaxed_soap_distance) <= 0:
        raise ValueError("archive identity thresholds must be positive")


def quench_config(config: MinimaHoppingConfig) -> QuenchConfig:
    return QuenchConfig(
        model=config.model,
        references=config.references,
        device=config.device,
        default_dtype=config.default_dtype,
        enable_cueq=config.enable_cueq,
        enable_oeq=config.enable_oeq,
        head=config.head,
        seed=config.seed,
        target_steps=config.target_steps,
        cell_a=config.cell_a,
        quench_fmax_ev_a=config.quench_fmax_ev_a,
        quench_max_steps=config.quench_max_steps,
        max_force_guard_ev_a=config.max_force_guard_ev_a,
        proposal_min_pair_a=config.proposal_min_pair_a,
        proposal_max_radius_a=config.proposal_max_radius_a,
        connectivity_cutoff_a=config.connectivity_cutoff_a,
    )


def scalar_energy(atoms: Atoms) -> float:
    return float(np.asarray(atoms.get_potential_energy()).reshape(-1)[0])


def refine_target_candidate(result, calculator, config, targets, stop_target_id,
                            descriptor, directory, step, callback=None):
    """Screen before history; only a converged strict refinement replaces the raw candidate.

    Both endpoints and diagnostics are retained. A failed refinement leaves the
    ordinary candidate eligible for the unchanged history/energy decision.
    """
    diagnostics = target_diagnostics(
        result.atoms, result.energy_ev, f"mh_step_{step}", targets, descriptor)
    record = {"attempted": False, "selected": False, "optimization_steps": 0}
    if not config.refine_near_target or stop_target_id is None:
        return result, diagnostics, record
    screen = diagnostics[stop_target_id]
    if not (screen["energy_difference_eV"] <= ENERGY_TOLERANCE_EV
            and screen["soap_distance"] <= SOAP_DUPLICATE_DISTANCE):
        return result, diagnostics, record
    raw_path = directory / f"step_{step:09d}_raw.extxyz"
    atomic_write_atoms(raw_path, result.atoms)
    refined = quench(result.atoms, calculator,
                     replace(quench_config(config),
                             quench_fmax_ev_a=config.target_refinement_fmax_ev_a),
                     callback)
    record.update(attempted=True, raw_frame=str(raw_path.resolve()),
                  raw_energy_eV=result.energy_ev, raw_fmax_eV_A=result.max_force_ev_a,
                  raw_quench_steps=result.optimization_steps,
                  raw_target_diagnostics=diagnostics, status=refined.status,
                  converged=refined.converged, connected=refined.connected,
                  error=refined.error, optimization_steps=refined.optimization_steps,
                  wall_time_s=refined.wall_time_s, energy_eV=refined.energy_ev,
                  fmax_eV_A=refined.max_force_ev_a)
    if refined.atoms is not None:
        refined_path = directory / f"step_{step:09d}_refined.extxyz"
        atomic_write_atoms(refined_path, refined.atoms)
        record["refined_frame"] = str(refined_path.resolve())
    if refined.converged and refined.connected:
        refined_diagnostics = target_diagnostics(
            refined.atoms, refined.energy_ev, f"mh_step_{step}_refined", targets, descriptor)
        record["target_diagnostics"] = refined_diagnostics
        if refined_diagnostics[stop_target_id]["strict_match"]:
            record["selected"] = True
            return refined, refined_diagnostics, record
    return result, diagnostics, record


def rescale_exact_temperature(atoms: Atoms, temperature_k: float) -> None:
    observed = float(atoms.get_temperature())
    if not np.isfinite(observed) or observed <= 0.0:
        raise RuntimeError("Cannot rescale degenerate velocities")
    atoms.set_momenta(
        atoms.get_momenta() * math.sqrt(temperature_k / observed)
    )


def initialize_escape_velocities(
    atoms: Atoms,
    temperature_k: float,
    rng: np.random.Generator,
) -> None:
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_k, rng=rng)
    Stationary(atoms, preserve_temperature=True)
    ZeroRotation(atoms, preserve_temperature=True)
    Stationary(atoms, preserve_temperature=True)
    rescale_exact_temperature(atoms, temperature_k)


def md_escape(
    minimum: Atoms,
    calculator: Any,
    temperature_k: float,
    rng: np.random.Generator,
    config: MinimaHoppingConfig,
    step_callback: (
        Callable[[Atoms, int, float, np.ndarray], None] | None
    ) = None,
) -> EscapeResult:
    """Perform a short NVE escape, stopping after potential-energy minima."""
    start = time.monotonic()
    atoms = minimum.copy()
    atoms.calc = calculator
    try:
        initialize_escape_velocities(atoms, temperature_k, rng)
        initial_potential = scalar_energy(atoms)
        initial_forces = np.asarray(atoms.get_forces(), dtype=float)
        initial_total = initial_potential + float(atoms.get_kinetic_energy())
        previous_potential = initial_potential
        previous_slope: float | None = None
        minima_seen = 0
        maximum_temperature = float(atoms.get_temperature())
        minimum_pair, maximum_radius = pair_geometry(atoms)
        if step_callback is not None:
            step_callback(
                atoms,
                0,
                initial_potential,
                initial_forces,
            )
        dynamics = VelocityVerlet(
            atoms,
            timestep=config.dt_fs * units.fs,
            logfile=None,
        )
        md_steps = 0
        for md_steps in range(1, config.md_max_steps + 1):
            dynamics.run(1)
            potential = scalar_energy(atoms)
            forces = np.asarray(atoms.get_forces(), dtype=float)
            force_max = float(np.max(np.linalg.norm(forces, axis=1)))
            temperature = float(atoms.get_temperature())
            minimum_pair, maximum_radius = pair_geometry(atoms)
            if step_callback is not None:
                step_callback(
                    atoms,
                    md_steps,
                    potential,
                    forces,
                )
            if (
                not np.isfinite(potential)
                or not np.isfinite(force_max)
                or not np.isfinite(temperature)
            ):
                raise NumericalSafetyError("non-finite MD energy/force/temperature")
            if force_max > config.max_force_guard_ev_a:
                raise NumericalSafetyError(
                    f"MD force {force_max:.6g} eV/A exceeds guard"
                )
            if temperature > config.md_temperature_abort_k:
                raise NumericalSafetyError(
                    f"MD temperature {temperature:.6g} K exceeds guard"
                )
            if minimum_pair < config.proposal_min_pair_a:
                raise NumericalSafetyError(
                    f"MD minimum pair {minimum_pair:.6g} A below guard"
                )
            if maximum_radius > config.proposal_max_radius_a:
                raise NumericalSafetyError(
                    f"MD radius {maximum_radius:.6g} A exceeds guard"
                )
            maximum_temperature = max(maximum_temperature, temperature)
            slope = potential - previous_potential
            if previous_slope is not None and previous_slope < 0.0 <= slope:
                minima_seen += 1
            previous_slope = slope
            previous_potential = potential
            if (
                md_steps >= config.md_min_steps
                and minima_seen >= config.md_target_minima
            ):
                break
        final_total = scalar_energy(atoms) + float(atoms.get_kinetic_energy())
        escaped = atoms.copy()
        escaped.set_cell([config.cell_a] * 3)
        escaped.pbc = (False, False, False)
        escaped.set_momenta(None)
        center_on_cell(escaped, config.cell_a)
        return EscapeResult(
            status=(
                "target_minima_reached"
                if minima_seen >= config.md_target_minima
                else "max_steps"
            ),
            atoms=escaped,
            md_steps=md_steps,
            potential_minima_seen=minima_seen,
            initial_temperature_k=temperature_k,
            maximum_temperature_k=maximum_temperature,
            initial_total_energy_ev=initial_total,
            final_total_energy_ev=final_total,
            energy_drift_ev=final_total - initial_total,
            min_pair_distance_a=minimum_pair,
            max_radius_a=maximum_radius,
            error=None,
            wall_time_s=time.monotonic() - start,
        )
    except Exception as error:
        error_text = "".join(
            traceback.format_exception_only(type(error), error)
        ).strip()
        return EscapeResult(
            status="numerical_guard" if isinstance(error, NumericalSafetyError) else "md_error",
            atoms=None,
            md_steps=int(locals().get("md_steps", 0)),
            potential_minima_seen=int(locals().get("minima_seen", 0)),
            initial_temperature_k=temperature_k,
            maximum_temperature_k=locals().get("maximum_temperature"),
            initial_total_energy_ev=locals().get("initial_total"),
            final_total_energy_ev=None,
            energy_drift_ev=None,
            min_pair_distance_a=locals().get("minimum_pair"),
            max_radius_a=locals().get("maximum_radius"),
            error=error_text,
            wall_time_s=time.monotonic() - start,
        )


def coordination_stratum(max_coordination: float) -> str:
    if max_coordination < 8.0:
        return "low_lt8"
    if max_coordination < 10.0:
        return "middle_8to10"
    return "high_ge10"


def candidate_data(
    atoms: Atoms,
    energy_ev: float,
    descriptor: Any,
    config: MinimaHoppingConfig,
) -> tuple[dict[str, Any], np.ndarray]:
    descriptors = geometric_descriptors(atoms, mace_run_config(quench_config(config)))
    soap = np.asarray(
        make_candidate(atoms, energy_ev, "mh_candidate", descriptor).soap,
        dtype=float,
    )
    return descriptors, soap


def archive_descriptor_match(energy_difference, soap_distance, config):
    """Two descriptor branches; the mirror RMSD gate is required afterwards."""
    return ((energy_difference <= config.novelty_energy_tolerance_ev
             and soap_distance <= config.novelty_soap_distance)
            or (energy_difference < config.novelty_relaxed_energy_tolerance_ev
                and soap_distance <= config.novelty_relaxed_soap_distance))


def find_archive_match(
    atoms: Atoms,
    energy_ev: float,
    soap: np.ndarray,
    archive: list[dict[str, Any]],
    config: MinimaHoppingConfig,
) -> int | None:
    """First matching fixed anchor: energy, SOAP and mirror/permutation RMSD.

    Topology descriptors remain useful output metadata but do not veto identity.
    Both current/history decisions use the resulting archive identity.
    """
    if not np.all(atoms.numbers == 78):
        raise ValueError("Mirror/permutation archive matching is configured for Pt-only clusters")
    for index, entry in enumerate(archive):
        if abs(float(entry["mace_energy_eV"]) - energy_ev) > (
            max(config.novelty_energy_tolerance_ev, config.novelty_relaxed_energy_tolerance_ev)
        ):
            continue
        reference_soap = np.asarray(entry["soap"], dtype=float)
        distance = float(np.linalg.norm(reference_soap - soap))
        if (archive_descriptor_match(abs(float(entry["mace_energy_eV"]) - energy_ev), distance, config)
                and matching_rmsd(entry["positions_A"], atoms.positions,
                                  config.novelty_rmsd_tolerance_a) is not None):
            return index
    return None


def archive_entry(
    descriptors: dict[str, Any],
    soap: np.ndarray,
    energy_ev: float,
    step: int,
    frame: str,
    move_kind: str,
    atoms: Atoms,
) -> dict[str, Any]:
    max_coordination = float(descriptors["max_atomic_coordination"])
    return {
        "archive_id": -1,
        "first_step": step,
        "first_frame": frame,
        "first_move_kind": move_kind,
        "mace_energy_eV": energy_ev,
        "topology_hash": str(descriptors["topology_hash"]),
        "topology_edges": int(descriptors["topology_edges"]),
        "max_atomic_coordination": max_coordination,
        "coordination_stratum": coordination_stratum(max_coordination),
        "soap": soap.tolist(),
        "positions_A": atoms.positions.tolist(),
        "visit_count": 1,
    }


def stratum_counts(archive: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"low_lt8": 0, "middle_8to10": 0, "high_ge10": 0}
    for entry in archive:
        counts[str(entry["coordination_stratum"])] += 1
    return counts


def history_relation(state: dict[str, Any], archive_id: int) -> str:
    """Classify against accepted history, not the archive of all candidates."""
    if archive_id == state["current"]["archive_id"]:
        return "returned_current"
    if archive_id in state["accepted_history_ids"]:
        return "revisited_accepted"
    return "unvisited_minimum"


def apply_acceptance_feedback(
    state: dict[str, Any],
    archive_id: int,
    delta_energy_ev: float,
    config: MinimaHoppingConfig,
    *,
    strict_stop_match: bool = False,
) -> dict[str, Any]:
    """Decide an inner retry or outer acceptance; caller persists every attempt.

    Archive membership alone is not a visit: previously rejected candidates
    remain eligible for the outer energy test. The current geometry is updated
    by the caller only when this function returns accepted=True. A strict match
    to the designated stop target enters the energy test even when the coarser
    archive calls it a revisit. It must still pass that energy test to stop.
    """
    counters = state["counters"]
    outcome = history_relation(state, archive_id)
    historical = outcome != "unvisited_minimum"
    if historical:
        state["md_temperature_K"] = min(
            config.max_md_temperature_k,
            float(state["md_temperature_K"]) * config.revisit_temperature_factor,
        )
    else:
        state["md_temperature_K"] = max(
            config.min_md_temperature_k,
            float(state["md_temperature_K"]) / config.new_temperature_factor,
        )
    if strict_stop_match:
        counters["strict_target_energy_tests"] += 1
        if historical:
            counters["strict_target_history_overrides"] += 1
    elif historical:
        counter = ("returned_current_minima" if outcome == "returned_current"
                   else "revisited_accepted_minima")
        counters[counter] += 1
        return {"escape_outcome": outcome, "history_match": outcome,
                "energy_acceptance_tested": False,
                "strict_stop_match": False, "accepted": False}

    counters["energy_acceptance_trials"] += 1
    accepted = delta_energy_ev <= float(state["energy_window_eV"])
    if accepted:
        counters["accepted_transitions"] += 1
        if archive_id != state["current"]["archive_id"]:
            counters["accepted_structure_changes"] += 1
        if archive_id not in state["accepted_history_ids"]:
            state["accepted_history_ids"].append(archive_id)
        state["energy_window_eV"] = max(
            config.min_energy_window_ev,
            float(state["energy_window_eV"]) / config.energy_window_factor,
        )
    else:
        counters["rejected_transitions"] += 1
        state["energy_window_eV"] = min(
            config.max_energy_window_ev,
            float(state["energy_window_eV"]) * config.energy_window_factor,
        )
    return {"escape_outcome": "strict_stop_target" if strict_stop_match else outcome,
            "history_match": outcome, "strict_stop_match": strict_stop_match,
            "energy_acceptance_tested": True,
            "accepted": bool(accepted)}


def decide_candidate(
    state: dict[str, Any], archive_id: int, delta_energy_ev: float,
    diagnostics: dict[str, dict[str, Any]], stop_target_id: str | None,
    config: MinimaHoppingConfig,
) -> dict[str, Any]:
    """Single decision path: strict target, history, energy test, then stopping.

    Diagnostics come from target_diagnostics, which requires energy, exact
    graph isomorphism, SOAP and permutation-aligned RMSD simultaneously.
    A missing configured target diagnostic is an error, never a silent miss.
    """
    strict = bool(stop_target_id is not None
                  and diagnostics[stop_target_id]["strict_match"])
    decision = apply_acceptance_feedback(
        state, archive_id, delta_energy_ev, config, strict_stop_match=strict,
    )
    decision["stop_target_hit"] = bool(strict and decision["accepted"])
    return decision


def validate_checkpoint_state(state: dict[str, Any]) -> None:
    if state.get("schema_version") != STATE_SCHEMA_VERSION:
        raise RuntimeError(
            "Unsupported minima-hopping checkpoint schema: v5 uses energy, SOAP and "
            "mirror/permutation RMSD for archive identity. Start a new run; use the "
            "original code snapshot for a legacy checkpoint."
        )
    history = state.get("accepted_history_ids")
    if (not isinstance(history, list) or not history or history[0] != 0
            or any(type(i) is not int or not 0 <= i < len(state["archive"]) for i in history)
            or len(history) != len(set(history))
            or state["current"]["archive_id"] not in history):
        raise RuntimeError("Invalid accepted-history checkpoint; cannot infer visits from archive")
    for entry in state["archive"]:
        positions = np.asarray(entry.get("positions_A"), dtype=float)
        if (positions.ndim != 2 or positions.shape[1] != 3
                or not np.isfinite(positions).all()):
            raise RuntimeError("Archive positions are required for v5 RMSD identity")


def make_snapshot(
    result: QuenchResult,
    descriptors: dict[str, Any],
    config: MinimaHoppingConfig,
    step: int,
    move_kind: str,
    accepted: bool,
    is_new: bool,
    archive_id: int,
    diagnostics: dict[str, dict[str, Any]],
    output_path: Path,
    escape_outcome: str,
    energy_acceptance_tested: bool,
) -> None:
    assert result.atoms is not None
    assert result.energy_ev is not None
    image = result.atoms.copy()
    practical_ids = sorted(
        key for key, value in diagnostics.items() if value["practical_match"]
    )
    strict_ids = sorted(
        key for key, value in diagnostics.items() if value["strict_match"]
    )
    image.info.update(
        {
            "mh_step": step,
            "mh_seed": config.seed,
            "mh_start_reference_id": config.start_reference_id,
            "mh_move_kind": move_kind,
            "mh_accepted": accepted,
            "mh_archive_new": is_new,
            "mh_archive_id": archive_id,
            "mh_escape_outcome": escape_outcome,
            "mh_energy_acceptance_tested": energy_acceptance_tested,
            "quench_status": result.status,
            "quench_steps": result.optimization_steps,
            "quench_fmax_eV_A": result.max_force_ev_a,
            "mace_energy_eV": result.energy_ev,
            "practical_hit_ids": ";".join(practical_ids),
            "strict_hit_ids": ";".join(strict_ids),
            "coordination_stratum": coordination_stratum(
                float(descriptors["max_atomic_coordination"])
            ),
            **descriptors,
        }
    )
    if result.forces is not None:
        image.calc = SinglePointCalculator(
            image,
            energy=result.energy_ev,
            forces=np.asarray(result.forces, dtype=float),
        )
    atomic_write_atoms(output_path, image)


def initial_state(
    config: MinimaHoppingConfig,
    target_ids: list[str],
    stop_target_id: str | None,
    initial_entry: dict[str, Any],
    initial_frame: str,
    initial_energy_ev: float,
    initial_force_evaluations: int,
) -> dict[str, Any]:
    initial_entry["archive_id"] = 0
    return {
        "schema_version": STATE_SCHEMA_VERSION,
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "status": "running",
        "seed": config.seed,
        "start_reference_id": config.start_reference_id,
        "target_ids": target_ids,
        "stop_target_id": stop_target_id,
        "stop_hit": None,
        "stop_on_target": config.stop_on_target,
        "target_steps": config.target_steps,
        "completed_step": 0,
        "force_evaluations": int(initial_force_evaluations),
        "trajectory_frame_count": 0,
        "current": {
            "step": 0,
            "frame": initial_frame,
            "mace_energy_eV": initial_energy_ev,
            "archive_id": 0,
        },
        "md_temperature_K": config.initial_md_temperature_k,
        "energy_window_eV": config.initial_energy_window_ev,
        "has_exited_start_basin": False,
        "archive": [initial_entry],
        "accepted_history_ids": [0],
        "post_start_practical_hits": {},
        "post_start_strict_hits": {},
        "cross_practical_hits": {},
        "cross_strict_hits": {},
        "self_rediscovery_after_exit": None,
        "nearest_by_soap": {},
        "counters": {
            "mh_steps_attempted": 0,
            "md_escape_attempts": 0,
            "md_escape_failures": 0,
            "quench_failures": 0,
            "fragmented_quenches": 0,
            "converged_connected_quenches": 0,
            "new_minima": 1,
            "revisited_minima": 0,
            "returned_current_minima": 0,
            "revisited_accepted_minima": 0,
            "energy_acceptance_trials": 0,
            "accepted_transitions": 0,
            "accepted_structure_changes": 0,
            "strict_target_energy_tests": 0,
            "strict_target_history_overrides": 0,
            "rejected_transitions": 0,
            "nve_steps": 0,
            "fire_steps": 0,
            "target_refinement_attempts": 0,
            "target_refinement_matches": 0,
            "target_refinement_steps": 0,
        },
    }


def record_target_observations(
    state: dict[str, Any],
    diagnostics: dict[str, dict[str, Any]],
    step: int,
    frame: str,
    accepted: bool,
    energy_ev: float,
) -> tuple[list[str], list[str]]:
    practical_ids: list[str] = []
    strict_ids: list[str] = []
    for reference_id, diagnostic in diagnostics.items():
        observation = {
            "step": step,
            "frame": frame,
            "accepted": accepted,
            "mace_energy_eV": energy_ev,
            **diagnostic,
        }
        nearest = state["nearest_by_soap"].get(reference_id)
        if nearest is None or (
            float(observation["soap_distance"]),
            float(observation["energy_difference_eV"]),
            step,
        ) < (
            float(nearest["soap_distance"]),
            float(nearest["energy_difference_eV"]),
            int(nearest["step"]),
        ):
            state["nearest_by_soap"][reference_id] = observation
        if diagnostic["practical_match"]:
            practical_ids.append(reference_id)
            state["post_start_practical_hits"].setdefault(
                reference_id, observation
            )
            if reference_id != state["start_reference_id"]:
                state["cross_practical_hits"].setdefault(
                    reference_id, observation
                )
            elif (
                state["has_exited_start_basin"]
                and state["self_rediscovery_after_exit"] is None
            ):
                state["self_rediscovery_after_exit"] = observation
        if diagnostic["strict_match"]:
            strict_ids.append(reference_id)
            state["post_start_strict_hits"].setdefault(
                reference_id, observation
            )
            if reference_id != state["start_reference_id"]:
                state["cross_strict_hits"].setdefault(
                    reference_id, observation
                )
    return sorted(practical_ids), sorted(strict_ids)


def save_state(path: Path, state: dict[str, Any], rng: np.random.Generator) -> None:
    state["updated_at"] = now_iso()
    state["rng_state"] = rng.bit_generator.state
    state["coordination_strata"] = stratum_counts(state["archive"])
    atomic_write_json(path, state)


def snapshot_initial(
    atoms: Atoms,
    energy_ev: float,
    forces: np.ndarray,
    descriptors: dict[str, Any],
    config: MinimaHoppingConfig,
    path: Path,
) -> None:
    image = atoms.copy()
    image.info.update(
        {
            "mh_step": 0,
            "mh_seed": config.seed,
            "mh_start_reference_id": config.start_reference_id,
            "mh_move_kind": "reference_start_excluded_from_recall",
            "mh_accepted": True,
            "mh_archive_new": True,
            "mh_archive_id": 0,
            "mace_energy_eV": energy_ev,
            "coordination_stratum": coordination_stratum(
                float(descriptors["max_atomic_coordination"])
            ),
            **descriptors,
        }
    )
    image.calc = SinglePointCalculator(
        image, energy=energy_ev, forces=np.asarray(forces, dtype=float)
    )
    atomic_write_atoms(path, image)


def run(config: MinimaHoppingConfig, run_dir: Path, resume: bool) -> None:
    configure_logging()
    validate_config(config)
    run_dir = run_dir.resolve()
    state_path = run_dir / "checkpoint/state.json"
    records_path = run_dir / "output/steps.jsonl"
    parameters_path = run_dir / "input/run_parameters.json"
    minima_dir = run_dir / "output/minima"
    trajectory_steps_dir = run_dir / "output/trajectory_steps"
    minima_dir.mkdir(parents=True, exist_ok=True)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    parameters_path.parent.mkdir(parents=True, exist_ok=True)

    if resume:
        if not state_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {state_path}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        validate_checkpoint_state(state)

    targets, descriptor = load_targets(Path(config.references).resolve())
    stop_target = None
    evaluation_targets = list(targets)
    if config.stop_target:
        stop_target = load_single_target(
            Path(config.stop_target).resolve(),
            descriptor,
        )
        if any(
            target.reference_id == stop_target.reference_id
            for target in targets
        ):
            raise RuntimeError(
                f"Stop target duplicates recall target: "
                f"{stop_target.reference_id}"
            )
        evaluation_targets.append(stop_target)
    target_ids = [target.reference_id for target in evaluation_targets]
    target_by_id = {target.reference_id: target for target in targets}
    if config.start_reference_id not in target_by_id:
        raise ValueError(f"Unknown start reference: {config.start_reference_id}")
    calculator = make_mace_calculator(mace_run_config(quench_config(config)))
    call_counter = CalculatorCallCounter(calculator)
    rng = np.random.default_rng(config.seed)

    if resume:
        if int(state["seed"]) != config.seed:
            raise RuntimeError("Seed changed while resuming")
        if state["start_reference_id"] != config.start_reference_id:
            raise RuntimeError("Starting reference changed while resuming")
        stored = json.loads(parameters_path.read_text(encoding="utf-8"))["config"]
        comparable = asdict(config)
        default_values = asdict(MinimaHoppingConfig())
        for key, value in comparable.items():
            if key == "target_steps":
                continue
            if key == "stop_on_target" and not value:
                continue  # Explicitly allow extending a stopped run to its budget.
            if value != stored.get(key, default_values[key]):
                raise RuntimeError(f"Configuration changed while resuming: {key}")
        if config.target_steps < int(state["completed_step"]):
            raise RuntimeError("Cannot resume to fewer than completed steps")
        state["target_steps"] = config.target_steps
        state["stop_on_target"] = config.stop_on_target
        atomic_write_json(run_dir / "input/resume_parameters.json", {
            "config": asdict(config), "resumed_from_step": state["completed_step"],
            "time": now_iso(), "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        })
        rng.bit_generator.state = state["rng_state"]
        call_counter.count = int(state.get("force_evaluations", 0))
        state.setdefault("trajectory_frame_count", 0)
        state.setdefault("stop_target_id", None)
        state.setdefault("stop_hit", None)
        expected_stop_id = (
            stop_target.reference_id if stop_target is not None else None
        )
        if state["stop_target_id"] != expected_stop_id:
            raise RuntimeError("Stop target changed while resuming")
        state["counters"].setdefault("nve_steps", 0)
        state["counters"].setdefault("fire_steps", 0)
        current = read(state["current"]["frame"])
        current_energy = float(state["current"]["mace_energy_eV"])
    else:
        if state_path.exists() or records_path.exists():
            raise FileExistsError(
                f"Existing run requires --resume or a new directory: {run_dir}"
            )
        source = target_by_id[config.start_reference_id].candidate.atoms.copy()
        source.set_cell([config.cell_a] * 3)
        source.pbc = (False, False, False)
        center_on_cell(source, config.cell_a)
        source.calc = calculator
        current_energy = scalar_energy(source)
        forces = np.asarray(source.get_forces(), dtype=float)
        current = source.copy()
        current.calc = SinglePointCalculator(
            current, energy=current_energy, forces=forces
        )
        initial_frame = minima_dir / "step_000000000.extxyz"
        descriptors, soap = candidate_data(
            current, current_energy, descriptor, config
        )
        snapshot_initial(
            current,
            current_energy,
            forces,
            descriptors,
            config,
            initial_frame,
        )
        entry = archive_entry(
            descriptors,
            soap,
            current_energy,
            0,
            str(initial_frame.resolve()),
            "reference_start_excluded_from_recall",
            current,
        )
        state = initial_state(
            config,
            target_ids,
            stop_target.reference_id if stop_target is not None else None,
            entry,
            str(initial_frame.resolve()),
            current_energy,
            call_counter.count,
        )
        atomic_write_json(
            parameters_path,
            {
                "schema_version": 1,
                "created_at": now_iso(),
                "method": "MACE minima hopping with NVE escape and FIRE quench",
                "acceptance_policy": ACCEPTANCE_POLICY,
                "step_definition": "one MD escape attempt including inner retries",
                "start_frame_excluded_from_recall": True,
                "config": asdict(config),
                "target_ids": target_ids,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
                "slurm_partition": os.environ.get("SLURM_JOB_PARTITION", ""),
            },
        )
        append_jsonl(
            records_path,
            {
                "schema_version": 1,
                "time": now_iso(),
                "step": 0,
                "seed": config.seed,
                "kind": "reference_start_excluded_from_recall",
                "reference_id": config.start_reference_id,
                "frame": str(initial_frame.resolve()),
                "mace_energy_eV": current_energy,
                "coordination_stratum": entry["coordination_stratum"],
                "max_atomic_coordination": entry["max_atomic_coordination"],
            },
        )
        save_state(state_path, state, rng)

    qconfig = quench_config(config)
    if config.stop_on_target and state.get("stop_hit") is not None:
        start_step = config.target_steps + 1
    else:
        start_step = int(state["completed_step"]) + 1
    for step in range(start_step, config.target_steps + 1):
        force_evaluations_before = call_counter.count
        phase_frames: list[Atoms] = []
        state["counters"]["mh_steps_attempted"] += 1
        move_kind = "md_escape"
        record: dict[str, Any] = {
            "schema_version": 1,
            "time": now_iso(),
            "step": step,
            "seed": config.seed,
            "move_kind": move_kind,
            "escape_outcome": "failed",
            "energy_acceptance_tested": False,
            "strict_stop_match": False,
            "current_energy_before_eV": current_energy,
            "md_temperature_before_K": float(state["md_temperature_K"]),
            "energy_window_before_eV": float(state["energy_window_eV"]),
        }

        def capture_phase(
            phase: str,
            atoms: Atoms,
            phase_step: int,
            energy_ev: float,
            forces: np.ndarray,
        ) -> None:
            metadata: dict[str, Any] = {
                "run_id": run_dir.name,
                "start_reference_id": config.start_reference_id,
                "seed": config.seed,
                "mh_step": step,
                "move_kind": move_kind,
                "phase": phase,
                "phase_step": int(phase_step),
                "force_evaluation_index": call_counter.count,
            }
            if phase == "nve":
                metadata["temperature_K"] = float(atoms.get_temperature())
            phase_frames.append(
                phase_frame(atoms, energy_ev, forces, metadata)
            )

        def capture_nve(
            atoms: Atoms,
            phase_step: int,
            energy_ev: float,
            forces: np.ndarray,
        ) -> None:
            capture_phase(
                "nve", atoms, phase_step, energy_ev, forces
            )

        def capture_fire(
            atoms: Atoms,
            phase_step: int,
            energy_ev: float,
            forces: np.ndarray,
        ) -> None:
            capture_phase(
                "fire", atoms, phase_step, energy_ev, forces
            )

        def capture_refinement(atoms, phase_step, energy_ev, forces):
            capture_phase("target_refinement", atoms, phase_step, energy_ev, forces)

        proposal: Atoms | None = None
        escape: EscapeResult | None = None
        accepted = False
        is_new = False
        stop_hit = False
        diagnostics: dict[str, dict[str, Any]] = {}
        practical_ids: list[str] = []
        strict_ids: list[str] = []
        state["counters"]["md_escape_attempts"] += 1
        escape = md_escape(
            current,
            calculator,
            float(state["md_temperature_K"]),
            rng,
            config,
            capture_nve if config.record_phase_trajectory else None,
        )
        record["md_escape"] = escape_metadata(escape)
        state["counters"]["nve_steps"] += int(escape.md_steps)
        proposal = escape.atoms
        if proposal is None:
            state["counters"]["md_escape_failures"] += 1
            state["md_temperature_K"] = max(
                config.min_md_temperature_k,
                float(state["md_temperature_K"])
                / config.revisit_temperature_factor,
            )

        result: QuenchResult | None = None
        if proposal is not None:
            result = quench(
                proposal,
                calculator,
                qconfig,
                capture_fire if config.record_phase_trajectory else None,
            )
            state["counters"]["fire_steps"] += int(
                result.optimization_steps
            )
        if result is None:
            record.update(
                {
                    "quench_status": "not_attempted",
                    "accepted": False,
                    "archive_new": False,
                }
            )
        elif not result.converged or not result.connected:
            record.update(
                {
                    "quench_status": result.status,
                    "quench_steps": result.optimization_steps,
                    "quench_fmax_eV_A": result.max_force_ev_a,
                    "accepted": False,
                    "archive_new": False,
                    "error": result.error,
                }
            )
            if result.status == "fragmented":
                state["counters"]["fragmented_quenches"] += 1
            else:
                state["counters"]["quench_failures"] += 1
            state["md_temperature_K"] = max(
                config.min_md_temperature_k,
                float(state["md_temperature_K"])
                / config.revisit_temperature_factor,
            )
        else:
            assert result.atoms is not None
            assert result.energy_ev is not None
            state["counters"]["converged_connected_quenches"] += 1
            result, diagnostics, refinement = refine_target_candidate(
                result, calculator, config, evaluation_targets,
                stop_target.reference_id if stop_target is not None else None,
                descriptor, run_dir / "output/target_refinements", step,
                capture_refinement if config.record_phase_trajectory else None,
            )
            record["target_refinement"] = refinement
            state["counters"]["target_refinement_attempts"] += int(refinement["attempted"])
            state["counters"]["target_refinement_matches"] += int(refinement["selected"])
            state["counters"]["target_refinement_steps"] += refinement["optimization_steps"]
            state["counters"]["fire_steps"] += refinement["optimization_steps"]
            descriptors, soap = candidate_data(
                result.atoms, result.energy_ev, descriptor, config
            )
            archive_match = find_archive_match(
                result.atoms,
                result.energy_ev,
                soap,
                state["archive"],
                config,
            )
            is_new = archive_match is None
            if is_new:
                archive_id = len(state["archive"])
            else:
                archive_id = int(archive_match)
                state["archive"][archive_id]["visit_count"] = (
                    int(state["archive"][archive_id]["visit_count"]) + 1
                )
            delta_energy = result.energy_ev - current_energy
            frame_path = minima_dir / f"step_{step:09d}.extxyz"
            decision = decide_candidate(
                state, archive_id, delta_energy, diagnostics,
                stop_target.reference_id if stop_target is not None else None,
                config,
            )
            accepted = decision["accepted"]
            stop_hit = decision["stop_target_hit"]
            record.update(decision)
            practical_ids, strict_ids = record_target_observations(
                state,
                diagnostics,
                step,
                str(frame_path.resolve()),
                accepted,
                result.energy_ev,
            )
            if stop_target is not None:
                stop_diagnostic = diagnostics[stop_target.reference_id]
                if stop_hit and state.get("stop_hit") is None:
                    state["stop_hit"] = {
                        "step": step,
                        "frame": str(frame_path.resolve()),
                        "accepted": True,
                        "mace_energy_eV": result.energy_ev,
                        **stop_diagnostic,
                    }
            if is_new:
                entry = archive_entry(
                    descriptors,
                    soap,
                    result.energy_ev,
                    step,
                    str(frame_path.resolve()),
                    move_kind,
                    result.atoms,
                )
                entry["archive_id"] = archive_id
                state["archive"].append(entry)
                state["counters"]["new_minima"] += 1
            else:
                state["counters"]["revisited_minima"] += 1
            if accepted:
                current = result.atoms
                current_energy = result.energy_ev
                state["current"] = {
                    "step": step,
                    "frame": str(frame_path.resolve()),
                    "mace_energy_eV": current_energy,
                    "archive_id": archive_id,
                }
            if accepted and archive_id != 0:
                state["has_exited_start_basin"] = True
            make_snapshot(
                result,
                descriptors,
                config,
                step,
                move_kind,
                accepted,
                is_new,
                archive_id,
                diagnostics,
                frame_path,
                decision["escape_outcome"],
                decision["energy_acceptance_tested"],
            )
            record.update(
                {
                    "quench_status": result.status,
                    "quench_steps": result.optimization_steps,
                    "quench_fmax_eV_A": result.max_force_ev_a,
                    "quench_wall_time_s": result.wall_time_s,
                    "mace_energy_eV": result.energy_ev,
                    "delta_energy_eV": delta_energy,
                    "accepted": accepted,
                    "archive_new": is_new,
                    "archive_id": archive_id,
                    "frame": str(frame_path.resolve()),
                    "coordination_stratum": coordination_stratum(
                        float(descriptors["max_atomic_coordination"])
                    ),
                    "max_atomic_coordination": float(
                        descriptors["max_atomic_coordination"]
                    ),
                    "topology_hash": str(descriptors["topology_hash"]),
                    "topology_edges": int(descriptors["topology_edges"]),
                    "practical_hit_ids": practical_ids,
                    "strict_hit_ids": strict_ids,
                    "target_diagnostics": diagnostics,
                }
            )

        for image in phase_frames:
            image.info.update(
                {
                    "mh_accepted": bool(accepted),
                    "mh_escape_outcome": record["escape_outcome"],
                    "mh_energy_acceptance_tested": record["energy_acceptance_tested"],
                    "mh_archive_new": bool(is_new),
                    "quench_status": str(
                        record.get("quench_status", "not_attempted")
                    ),
                    "strict_stop_target_hit": bool(stop_hit),
                }
            )
            if stop_target is not None:
                image.info["stop_target_id"] = stop_target.reference_id

        if config.record_phase_trajectory and phase_frames:
            trajectory_step_path = (
                trajectory_steps_dir / f"step_{step:09d}.xyz"
            )
            atomic_write_phase_frames(trajectory_step_path, phase_frames)
            record["trajectory_file"] = str(trajectory_step_path.resolve())
        record["trajectory_frame_count"] = len(phase_frames)
        state["trajectory_frame_count"] = int(
            state["trajectory_frame_count"]
        ) + len(phase_frames)
        state["force_evaluations"] = call_counter.count
        record["force_evaluations_step"] = (
            call_counter.count - force_evaluations_before
        )
        record["force_evaluations_total"] = call_counter.count
        record["stop_target_hit"] = bool(stop_hit)
        state["completed_step"] = step
        state["status"] = "target_hit" if stop_hit and config.stop_on_target else "running"
        record["md_temperature_after_K"] = float(state["md_temperature_K"])
        record["energy_window_after_eV"] = float(state["energy_window_eV"])
        record["current_energy_after_eV"] = current_energy
        record["archive_size"] = len(state["archive"])
        record["coordination_strata"] = stratum_counts(state["archive"])
        append_jsonl(records_path, record)
        save_state(state_path, state, rng)
        if step == 1 or step % 10 == 0 or record.get("practical_hit_ids"):
            logging.info(
                "seed=%d step=%d/%d move=%s current=%.6f Tmd=%.1f "
                "archive=%d strata=%s hits=%d cross=%d",
                config.seed,
                step,
                config.target_steps,
                move_kind,
                current_energy,
                state["md_temperature_K"],
                len(state["archive"]),
                stratum_counts(state["archive"]),
                len(state["post_start_practical_hits"]),
                len(state["cross_practical_hits"]),
            )
        if stop_hit and config.stop_on_target:
            logging.info(
                "seed=%d accepted strict stop-target hit at step=%d "
                "force_evaluations=%d",
                config.seed,
                step,
                call_counter.count,
            )
            break

    if config.stop_on_target and state.get("stop_hit") is not None:
        state["status"] = "target_hit"
    elif stop_target is not None:
        state["status"] = "max_steps"
    else:
        state["status"] = "complete"
    state["force_evaluations"] = call_counter.count
    save_state(state_path, state, rng)
    trials = state["counters"]["energy_acceptance_trials"]
    attempts = state["counters"]["mh_steps_attempted"]
    summary = {
        "acceptance_policy": ACCEPTANCE_POLICY,
        "step_definition": "one MD escape attempt including inner retries",
        "energy_acceptance_rate": state["counters"]["accepted_transitions"] / trials if trials else None,
        "accepted_change_per_attempt": state["counters"]["accepted_structure_changes"] / attempts if attempts else None,
        "accepted_history_size": len(state["accepted_history_ids"]),
        "status": state["status"],
        "seed": config.seed,
        "start_reference_id": config.start_reference_id,
        "completed_step": state["completed_step"],
        "stop_target_id": state.get("stop_target_id"),
        "stop_hit": state.get("stop_hit"),
        "stop_on_target": config.stop_on_target,
        "force_evaluations": state["force_evaluations"],
        "trajectory_frame_count": state["trajectory_frame_count"],
        "nve_steps": state["counters"]["nve_steps"],
        "fire_steps": state["counters"]["fire_steps"],
        "archive_size": len(state["archive"]),
        "coordination_strata": state["coordination_strata"],
        "post_start_practical_hits": sorted(state["post_start_practical_hits"]),
        "cross_practical_hits": sorted(state["cross_practical_hits"]),
        "self_rediscovered_after_exit": state["self_rediscovery_after_exit"] is not None,
        "counters": state["counters"],
    }
    atomic_write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--start-reference-id", required=True)
    parser.add_argument("--target-steps", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--references", type=Path, default=DEFAULT_REFERENCES)
    parser.add_argument("--stop-target", type=Path)
    parser.add_argument("--continue-after-hit", action="store_true",
                        help="Record the first accepted target match and continue to --target-steps")
    parser.add_argument("--record-phase-trajectory", action="store_true")
    parser.add_argument("--initial-md-temperature-k", type=float, default=600.0)
    parser.add_argument("--md-max-steps", type=int, default=500)
    parser.add_argument("--enable-oeq", action="store_true")
    parser.add_argument("--enable-cueq", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = MinimaHoppingConfig(
        model=str(args.model.resolve()),
        references=str(args.references.resolve()),
        device=args.device,
        seed=args.seed,
        start_reference_id=args.start_reference_id,
        target_steps=args.target_steps,
        stop_target=(
            str(args.stop_target.resolve()) if args.stop_target else ""
        ),
        stop_on_target=not args.continue_after_hit,
        record_phase_trajectory=args.record_phase_trajectory,
        initial_md_temperature_k=args.initial_md_temperature_k,
        md_max_steps=args.md_max_steps,
        enable_oeq=args.enable_oeq,
        enable_cueq=args.enable_cueq,
    )
    run(config, args.run_dir, args.resume)


if __name__ == "__main__":
    main()
