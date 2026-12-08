"""Progressive CNF-QBC (pCNF-QBC): a CNF density gate that opens as labeled data accumulate.

N is the number of committed, VASP-labeled configurations before an acquisition round. The QBC
weight rises from 0 to 1 with a cosine ramp in log N between n_on and n_off,

    w(N) = 0.5 * (1 - cos(pi * u)),  u = clip(ln(N / n_on) / ln(n_off / n_on), 0, 1),

and the density gate keeps the f(N) = f_min ** (1 - w(N)) highest-NLL fraction of the remaining
pool, i.e. max(1, floor(remaining * f)) candidates, which the committee then ranks. w = 0 is the
fixed-filter CNF-QBC with candidate_fraction = f_min. w = 1 is pure QBC over the whole remaining
pool, and the CNF is not trained in that round.
"""
from __future__ import annotations

import math

KINDS = ("cosine_log",)
ROUND_DIGITS = 12   # w and f are rounded to 1e-12 so the gate width is platform independent
SCHEDULE_DEFAULTS = {"kind": "cosine_log", "f_min": 0.05, "n_on": None, "n_off": None}
SEMANTICS = ("w(N) = 0.5*(1 - cos(pi*u)), u = clip(ln(N/n_on)/ln(n_off/n_on), 0, 1), N = committed labeled "
             "configurations before the round; gate fraction f = f_min**(1 - w); w and f rounded to 1e-12; "
             "candidates = max(1, floor(remaining * f)) highest NLL; w = 1: entire remaining pool, no CNF training")


def validate_schedule(schedule):
    """Raise ValueError unless the schedule is complete and well defined."""
    if not isinstance(schedule, dict) or set(schedule) != set(SCHEDULE_DEFAULTS):
        raise ValueError(f"schedule needs exactly the keys {sorted(SCHEDULE_DEFAULTS)}")
    if schedule["kind"] not in KINDS:
        raise ValueError(f"schedule.kind must be one of {KINDS}")
    f_min = schedule["f_min"]
    if type(f_min) not in (int, float) or not 0 < f_min <= 1:
        raise ValueError("schedule.f_min must be a number in (0, 1]")
    for key in ("n_on", "n_off"):
        if type(schedule[key]) is not int or schedule[key] < 1:
            raise ValueError(f"schedule.{key} must be a positive integer")
    if schedule["n_on"] >= schedule["n_off"]:
        raise ValueError("schedule.n_on must be smaller than schedule.n_off")
    return schedule


def qbc_weight(n_labeled, schedule):
    """Committee weight in [0, 1] for a round that starts with n_labeled committed configurations."""
    n_on, n_off = schedule["n_on"], schedule["n_off"]
    if n_labeled <= n_on:
        return 0.0
    if n_labeled >= n_off:
        return 1.0
    u = math.log(n_labeled / n_on) / math.log(n_off / n_on)
    # Rounded so that e.g. cos(pi/2) = 6e-17 cannot move the floored candidate count.
    return round(0.5 * (1.0 - math.cos(math.pi * u)), ROUND_DIGITS)


def gate_fraction(n_labeled, schedule):
    """Fraction of the remaining pool admitted by the density gate; exactly 1 once w = 1."""
    weight = qbc_weight(n_labeled, schedule)
    return 1.0 if weight >= 1.0 else round(float(schedule["f_min"]) ** (1.0 - weight), ROUND_DIGITS)


def gate_count(remaining, n_labeled, schedule):
    """Number of gated candidates, using the same floor rule as candidate_indices."""
    if remaining < 1:
        raise ValueError("No remaining candidates")
    return max(1, math.floor(remaining * gate_fraction(n_labeled, schedule)))


def gate_record(n_labeled, schedule):
    """Per-round gate parameters stored with the acquisition result."""
    weight = qbc_weight(n_labeled, schedule)
    return {"n_labeled": int(n_labeled), "qbc_weight": weight, "gate_fraction": gate_fraction(n_labeled, schedule),
            "trains_cnf": weight < 1.0}


def preview(initial_size, target_size, pool_size, schedule):
    """Gate parameters at the rounds where the schedule changes regime (for --dry-run)."""
    last = target_size - 1
    if last < initial_size:
        return []
    n_on, n_off = schedule["n_on"], schedule["n_off"]
    marks = {initial_size, last, n_on, n_off, round(math.sqrt(n_on * n_off))}
    rows = []
    for n in sorted(m for m in marks if initial_size <= m <= last):
        row = gate_record(n, schedule)
        row["candidate_count"] = gate_count(pool_size - n, n, schedule)
        rows.append(row)
    return rows
