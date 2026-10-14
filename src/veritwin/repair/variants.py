"""Repair baselines B4-B6, run on the same candidates as `BoundedRepair` (experiment X1).

All share the `BoundedRepair.repair(u, day, x_start, ctx, start, prefix_result)` call and return
a `RepairOutcome` whose ``step_evals`` counts every twin step evaluation spent (plans x
simulated steps), excluding the candidate's own initial rating when it is passed in as
``prefix_result`` (that rollout is shared by every method), exactly like `BoundedRepair`.

- B4 `rejection_only`: no repair; a candidate is kept only if the twin already rates it feasible.
- B5 `full_regeneration(proposer, max_draws)`: discard the infeasible candidate and draw fresh
  plans from the generator (``proposer.propose(day, x_start, n, start_step=start,
  executed=u, seed=...)``, the `GenerativeProposer.propose` signature) in batches of
  ``batch`` until one is feasible or ``max_draws`` plans were drawn; every batch is rated by a
  full rollout from ``start``. Each `repair` call draws from its own stream
  (``stream_seed(seed, REGEN_TAG, call, batch index)``, ``call`` = the ``seed=`` argument or
  an internal call counter), so different candidates get different redraws and none of the
  streams is a plain small integer: a proposer that drew the candidates with ``seed=0`` (both
  defaults) is not replayed. Experiments should still pass a ``seed`` per candidate.
- B6 `global_projection`: the same linearised QP as M6, but over *all* free action entries at
  steps >= start (no attribution, no mask, no budget) and each round re-simulates the whole
  remaining day from ``start`` (no suffix reuse).
"""

from __future__ import annotations

import time
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from veritwin.config_defaults import REPAIR_DELTA_FRAC, REPAIR_EPS, REPAIR_ROUNDS_K
from veritwin.repair.attribution import plan_row
from veritwin.repair.repair import (
    REGEN_TAG,
    BoundedRepair,
    RepairOutcome,
    initial_result,
    is_feasible,
    max_margin,
    qp_step,
    rating_key,
    stream_seed,
    to_ctx,
)
from veritwin.schema import D_U, DayContext
from veritwin.spec import PlantSpec
from veritwin.twin.model import RolloutResult, TwinModel


class DraftProposer(Protocol):
    """What full regeneration needs from a generator (GenerativeProposer satisfies it)."""

    def propose(self, day: DayContext, x0: Any, n: int, *, start_step: int = 0,
                executed: Any = None, seed: int = 0) -> NDArray[np.float64]: ...


class RejectionOnly:
    """B4: keep the candidate as is; feasible only if the twin already says so."""

    name = "rejection"

    def __init__(self, twin: TwinModel, spec: PlantSpec, *, tol: float = 0.0) -> None:
        self.twin, self.spec, self.tol = twin, spec, float(tol)

    def repair(self, u: Any, day: DayContext, x_start: Any = None, ctx: Any = None,
               start: int = 0, prefix_result: RolloutResult | None = None, *,
               seed: int | None = None) -> RepairOutcome:
        """Same call as `BoundedRepair.repair`; ``seed`` is accepted and unused (deterministic)."""
        t0 = time.perf_counter()
        up = plan_row(u)
        res, _, evals = initial_result(self.twin, up, day, x_start, to_ctx(ctx, day), start,
                                       prefix_result)
        ok = is_feasible(res, 0, self.tol)
        return RepairOutcome(u=up, feasible=ok, rounds_used=0, step_evals=int(evals),
                             history=[], result=res.detach(), method=self.name,
                             wall_time_s=time.perf_counter() - t0, initially_feasible=ok)


class FullRegeneration:
    """B5: redraw whole plans (from ``start``) until one is feasible or the budget is spent."""

    name = "regeneration"

    def __init__(self, twin: TwinModel, spec: PlantSpec, proposer: DraftProposer, *,
                 max_draws: int = 32, batch: int = 8, seed: int = 0, tol: float = 0.0) -> None:
        if max_draws < 1 or batch < 1:
            raise ValueError("max_draws and batch must be >= 1")
        self.twin, self.spec, self.proposer = twin, spec, proposer
        self.max_draws, self.batch = int(max_draws), int(batch)
        self.seed, self.tol = int(seed), float(tol)
        self._calls = 0  # repair() calls so far (default per-call random stream)

    def repair(self, u: Any, day: DayContext, x_start: Any = None, ctx: Any = None,
               start: int = 0, prefix_result: RolloutResult | None = None, *,
               seed: int | None = None) -> RepairOutcome:
        """Redraw plans for one candidate; ``seed`` picks this call's stream (default: the
        number of earlier calls, so every call draws independently)."""
        t0 = time.perf_counter()
        call = self._calls if seed is None else int(seed)
        self._calls += 1
        up = plan_row(u)
        c = to_ctx(ctx, day)
        T = up.shape[0]
        res, x, evals = initial_result(self.twin, up, day, x_start, c, start, prefix_result)
        init_ok = is_feasible(res, 0, self.tol)
        best_u, best_res = up.copy(), res
        hist: list[dict[str, Any]] = []
        drawn, rounds = 0, 0
        while not is_feasible(best_res, 0, self.tol) and drawn < self.max_draws:
            n = min(self.batch, self.max_draws - drawn)
            drafts = np.asarray(
                self.proposer.propose(day, x, n, start_step=start,
                                      executed=up if start > 0 else None,
                                      seed=stream_seed(self.seed, REGEN_TAG, call, rounds)),
                dtype=np.float64).reshape(-1, T, D_U).copy()
            drafts[:, :start] = up[:start]  # executed history stays
            rb = self.twin.predict(drafts, None, c, day, start=start, x_start=x)
            evals += rb.step_evals
            drawn += len(drafts)
            rounds += 1
            feas = rb.feasible(self.tol).cpu().numpy()
            if feas.any():
                cand = np.flatnonzero(feas)
                b = int(cand[np.argmax(rb.min_slack().cpu().numpy()[cand])])
            else:
                b = int(np.argmin(rb.max_margin().cpu().numpy()))
            rsel = rb.select(b)
            hist.append({"round": rounds, "n_drafts": len(drafts), "call": call,
                         "n_feasible_drafts": int(feas.sum()), "resim_start": start,
                         "resim_step_evals": rb.step_evals, "best_max_margin": max_margin(rsel)})
            if rating_key(rsel) < rating_key(best_res):
                best_u, best_res = drafts[b].copy(), rsel
        return RepairOutcome(u=best_u, feasible=is_feasible(best_res, 0, self.tol),
                             rounds_used=rounds, step_evals=int(evals), history=hist,
                             result=best_res.detach(), method=self.name,
                             wall_time_s=time.perf_counter() - t0, initially_feasible=init_ok)


class GlobalProjection:
    """B6: linearised QP over all free entries at steps >= start, full re-simulation."""

    name = "global"

    def __init__(self, twin: TwinModel, spec: PlantSpec, *, rounds: int = REPAIR_ROUNDS_K,
                 delta_frac: float = REPAIR_DELTA_FRAC, eps: float = REPAIR_EPS,
                 lin_window: float | None = None, tol: float = 0.0) -> None:
        self.twin, self.spec = twin, spec
        self.rounds, self.delta_frac, self.eps = int(rounds), float(delta_frac), float(eps)
        self.lin_window = self.eps if lin_window is None else float(lin_window)
        self.tol = float(tol)

    def repair(self, u: Any, day: DayContext, x_start: Any = None, ctx: Any = None,
               start: int = 0, prefix_result: RolloutResult | None = None, *,
               seed: int | None = None) -> RepairOutcome:
        """Same call as `BoundedRepair.repair`; ``seed`` is accepted and unused (deterministic)."""
        t0 = time.perf_counter()
        up = plan_row(u)
        c = to_ctx(ctx, day)
        T = up.shape[0]
        res, x, evals = initial_result(self.twin, up, day, x_start, c, start, prefix_result)
        init_ok = is_feasible(res, 0, self.tol)
        box_lo, box_hi = self.twin.constraints_for(day, T).action_bounds()
        best_u, best_res = up.copy(), res
        hist: list[dict[str, Any]] = []
        jac_total, rounds_used = 0, 0
        for rnd in range(self.rounds):
            if is_feasible(res, 0, self.tol):
                break
            rounds_used += 1
            # every entry at steps >= start that can move (skip fixed entries already in box)
            free = np.zeros((T, D_U), dtype=bool)
            free[start:] = True
            fixed = (box_hi <= box_lo) & (up >= box_lo) & (up <= box_hi)
            ent_t, ent_a = np.nonzero(free & ~fixed)
            u_new, info, jev = qp_step(self.twin, up, c, day, res, start, ent_t, ent_a,
                                       delta_frac=self.delta_frac, eps=self.eps,
                                       lin_window=self.lin_window)
            r_new = self.twin.predict(u_new[None], None, c, day, start=start, x_start=x)
            evals += jev + r_new.step_evals
            jac_total += jev
            rec: dict[str, Any] = {"round": rnd + 1, "max_margin_before": max_margin(res)}
            rec.update(info)
            rec.update({"jac_step_evals": jev, "resim_start": start,
                        "resim_step_evals": r_new.step_evals,
                        "max_margin_after": max_margin(r_new),
                        "feasible_after": is_feasible(r_new, 0, self.tol)})
            hist.append(rec)
            up, res = u_new, r_new
            if rating_key(res) < rating_key(best_res):
                best_u, best_res = up.copy(), res
        return RepairOutcome(u=best_u, feasible=is_feasible(best_res, 0, self.tol),
                             rounds_used=rounds_used, step_evals=int(evals), history=hist,
                             result=best_res.detach(), method=self.name,
                             wall_time_s=time.perf_counter() - t0, initially_feasible=init_ok,
                             jac_step_evals=jac_total)


# ---- factories with the design's names ---------------------------------------------------------
def rejection_only(twin: TwinModel, spec: PlantSpec, **kw: Any) -> RejectionOnly:
    """B4 repairer."""
    return RejectionOnly(twin, spec, **kw)


def full_regeneration(twin: TwinModel, spec: PlantSpec, proposer: DraftProposer,
                      max_draws: int = 32, **kw: Any) -> FullRegeneration:
    """B5 repairer drawing at most ``max_draws`` fresh plans per candidate."""
    return FullRegeneration(twin, spec, proposer, max_draws=max_draws, **kw)


def global_projection(twin: TwinModel, spec: PlantSpec, **kw: Any) -> GlobalProjection:
    """B6 repairer (same QP as M6 over every entry, full re-simulation)."""
    return GlobalProjection(twin, spec, **kw)


Repairer = BoundedRepair | RejectionOnly | FullRegeneration | GlobalProjection
VARIANTS: tuple[str, ...] = ("qp", "inpaint", "rejection", "regeneration", "global")


def make_repairer(kind: str, twin: TwinModel, spec: PlantSpec, *, proposer: Any = None,
                  **kw: Any) -> Repairer:
    """Repairer by name: "qp" | "inpaint" (ours, M6) | "rejection" (B4) | "regeneration" (B5)
    | "global" (B6). ``proposer`` is needed for "inpaint" and "regeneration"."""
    if kind in ("qp", "inpaint"):
        return BoundedRepair(twin, spec, mode=kind, proposer=proposer, **kw)
    if kind == "rejection":
        return RejectionOnly(twin, spec, **kw)
    if kind == "regeneration":
        if proposer is None:
            raise ValueError("regeneration needs a proposer")
        return FullRegeneration(twin, spec, proposer, **kw)
    if kind == "global":
        return GlobalProjection(twin, spec, **kw)
    raise ValueError(f"unknown repair variant {kind!r}; choose from {VARIANTS}")
