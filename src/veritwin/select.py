"""Plan selection (M8): pick one plan among the (repaired) candidates.

Rule (PHASE2_6_DESIGN.md, section R): feasible plans first; among them the lowest objective
score; ties (within ``tie_tol``) broken by the largest minimum slack. When no plan is feasible
the selection's ``index`` is None and the caller falls back to the safe schedule.

Objective score per plan, in INR (``objective``):

- ``"cost"``: predicted total cost of the day (energy + demand charge), INR;
- ``"energy"``: predicted energy cost only (no demand charge), INR;
- ``"co2"``: predicted grid emissions, kg CO2 (the score is then in kg, not INR);

plus ``co2_weight`` (INR per kg CO2) x predicted emissions, so a carbon price can be added to a
cost objective. Emissions are summed over the simulated steps (``outputs["co2_kg"]``; steps
before a measured start are zero there, so every candidate of one call is compared over the
same remaining horizon).

Robust selection: ``scenario_results`` is a sequence of extra ratings of the same N plans (for
example the same candidates re-simulated on perturbed forecast contexts). A plan then counts as
feasible only if it is feasible in the nominal rating and in every scenario; its score is the mean
over nominal + scenarios and its slack the minimum over them.

``results`` may be one batched `RolloutResult` (N plans) or a sequence of N single-plan results
(N = 1 each, e.g. the ``result`` of every `RepairOutcome`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from veritwin.twin.model import RolloutResult

OBJECTIVES: tuple[str, ...] = ("cost", "energy", "co2")


@dataclass
class Selection:
    """Outcome of `select_plan`.

    ``index`` is the chosen plan (None when nothing is feasible); ``scores`` [N] the objective
    score per plan (INR, or kg CO2 for objective "co2"); ``feasible`` [N] and ``min_slack`` [N]
    the per-plan feasibility and normalised minimum slack used for ranking; ``ranking`` all plan
    indices best first (feasible ones before infeasible ones, infeasible ones by their largest
    margin); ``report`` a JSON-serialisable summary including the chosen plan's
    constraint report.
    """

    index: int | None
    feasible_count: int
    scores: NDArray[np.float64]
    report: dict[str, Any]
    feasible: NDArray[np.bool_] = field(default_factory=lambda: np.zeros(0, dtype=bool))
    min_slack: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    ranking: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    @property
    def found(self) -> bool:
        """True when a feasible plan was selected."""
        return self.index is not None


@dataclass
class _Rating:
    """Per-plan numbers of one rating (nominal or one scenario), arrays [N]."""

    feasible: NDArray[np.bool_]
    max_margin: NDArray[np.float64]
    min_slack: NDArray[np.float64]
    total_cost: NDArray[np.float64]
    energy_cost: NDArray[np.float64]
    co2_kg: NDArray[np.float64]


def _np(t: Any) -> NDArray[np.float64]:
    return np.asarray(t.detach().cpu().numpy(), dtype=np.float64).reshape(-1)


def _rate_one(r: RolloutResult, tol: float) -> _Rating:
    return _Rating(
        feasible=np.asarray(r.feasible(tol).cpu().numpy(), dtype=bool).reshape(-1),
        max_margin=_np(r.max_margin()),
        min_slack=_np(r.min_slack()),
        total_cost=_np(r.total_cost),
        energy_cost=_np(r.energy_cost),
        co2_kg=_np(r.outputs["co2_kg"].sum(dim=1)),
    )


def _rate(results: RolloutResult | Sequence[RolloutResult], tol: float) -> _Rating:
    """Ratings [N] from one batched result or a list of single-plan results."""
    if isinstance(results, RolloutResult):
        return _rate_one(results, tol)
    parts = [_rate_one(r, tol) for r in results]
    if not parts:
        return _Rating(*(np.zeros(0, dtype=bool if k == 0 else np.float64) for k in range(6)))
    return _Rating(*(np.concatenate([getattr(p, f) for p in parts])
                     for f in ("feasible", "max_margin", "min_slack", "total_cost",
                               "energy_cost", "co2_kg")))


def _score(r: _Rating, objective: str, co2_weight: float) -> NDArray[np.float64]:
    base = {"cost": r.total_cost, "energy": r.energy_cost, "co2": r.co2_kg}[objective]
    return base + float(co2_weight) * r.co2_kg


def _report_of(results: RolloutResult | Sequence[RolloutResult], i: int) -> dict[str, Any]:
    if isinstance(results, RolloutResult):
        return results.report(i)
    return results[i].report(0)


def select_plan(
    results: RolloutResult | Sequence[RolloutResult],
    *,
    objective: str = "cost",
    co2_weight: float = 0.0,
    scenario_results: Sequence[RolloutResult | Sequence[RolloutResult]] | None = None,
    tol: float = 0.0,
    tie_tol: float = 1e-6,
) -> Selection:
    """Choose the best plan (module docstring).

    Args:
        results: twin ratings of the N candidates (batched, or a list of N single-plan results).
        objective: "cost" (total, INR) | "energy" (energy cost, INR) | "co2" (kg CO2).
        co2_weight: carbon price added to the score, INR per kg CO2.
        scenario_results: optional extra ratings of the same N plans (robust selection).
        tol: margins > tol count as violations.
        tie_tol: scores closer than this (score units) are ties, broken by the larger slack.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective!r}")
    nominal = _rate(results, tol)
    n = int(nominal.feasible.shape[0])
    ratings = [nominal]
    for sr in scenario_results or ():
        r = _rate(sr, tol)
        if r.feasible.shape[0] != n:
            raise ValueError(f"scenario rating has {r.feasible.shape[0]} plans, expected {n}")
        ratings.append(r)
    feasible = np.logical_and.reduce([r.feasible for r in ratings]) if n else np.zeros(0, bool)
    scores = np.mean([_score(r, objective, co2_weight) for r in ratings], axis=0) if n \
        else np.zeros(0)
    slack = np.min([r.min_slack for r in ratings], axis=0) if n else np.zeros(0)
    worst = np.max([r.max_margin for r in ratings], axis=0) if n else np.zeros(0)

    # ranking key: feasible first; feasible by (score bucket, -slack, index); infeasible by
    # their largest margin (closest to feasible first), then score
    bucket = np.floor(scores / tie_tol) if tie_tol > 0 else scores
    slack_key = np.where(np.isfinite(slack), -slack, np.inf)
    idx = np.arange(n)
    feas_order = idx[feasible][np.lexsort((idx[feasible], slack_key[feasible],
                                           bucket[feasible]))]
    inf_order = idx[~feasible][np.lexsort((idx[~feasible], scores[~feasible],
                                          worst[~feasible]))]
    ranking = np.concatenate([feas_order, inf_order]).astype(np.int64)
    index = int(feas_order[0]) if feas_order.size else None

    report: dict[str, Any] = {
        "objective": objective,
        "co2_weight_inr_per_kg": float(co2_weight),
        "n_candidates": n,
        "n_scenarios": len(ratings) - 1,
        "feasible_count": int(feasible.sum()),
        "selected": index,
        "scores": [float(s) for s in scores],
        "min_slack": [None if not np.isfinite(s) else float(s) for s in slack],
        "feasible": [bool(f) for f in feasible],
        "ranking": [int(i) for i in ranking],
    }
    if index is not None:
        report["selected_score"] = float(scores[index])
        report["selected_min_slack"] = (float(slack[index]) if np.isfinite(slack[index])
                                        else None)
        report["selected_total_cost_inr"] = float(nominal.total_cost[index])
        report["selected_co2_kg"] = float(nominal.co2_kg[index])
        report["constraint_report"] = _report_of(results, index)
    return Selection(index=index, feasible_count=int(feasible.sum()), scores=scores,
                     report=report, feasible=feasible, min_slack=slack, ranking=ranking)


__all__ = ["OBJECTIVES", "Selection", "select_plan"]
