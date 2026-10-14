"""Bounded, attribution-guided plan repair (M6) with suffix re-simulation (feature F2).

`BoundedRepair.repair` takes one candidate plan ``u`` [T, D_U] (physical units) that the twin
rates infeasible and runs up to ``rounds`` repair rounds. Each round:

1. attribution (M5, `attribute`): the earliest violation ``t*`` and a mask of at most
   ``budget`` (step, action) entries holding a share ``rho`` of the attribution score;
2. a bounded change of the masked entries only:

   - ``mode="qp"``: every active state/output margin ``g`` at steps ``>= min(steps)`` that is
     within ``lin_window`` of violation (``g > -lin_window``; default ``eps``, as in the design)
     is linearised around ``u`` with respect to the masked entries (exact Jacobian through the
     twin: forward-mode AD with one tangent per masked entry, or reverse mode with one copy per
     margin row, whichever needs fewer plan copies), and the QP

         min ||dz||^2  s.t.  g + J du <= -eps,  du = dz * range,
                             box_lo <= u + du <= box_hi,  |du| <= delta_frac * range

     is solved with CVXPY/OSQP. Action box constraints (run windows, t_chws limits, battery
     power) are variable bounds, not rows. The rows carry a non-negative slack with an exact
     L1 penalty (``soft_weight``), so a step that cannot reach every row still makes progress
     (``slack_used`` in the history). ``dz`` is the change in range-normalised units, so kW_th,
     K, kW and run fractions are weighted alike. An entry already outside its box is first
     projected onto it and may then move ``delta`` from there;
   - ``mode="inpaint"``: the proposer regenerates the masked entries with every other entry
     known (``proposer.inpaint(day, x_start, u, keep_mask, n, start_step=start, seed=...)``,
     the `veritwin.gen.planner.GenerativeProposer.inpaint` signature); the ``n_inpaint``
     drafts are rated in one batched suffix rollout and the best kept (feasible with the
     largest slack, else the smallest maximum margin); if it is still infeasible and
     ``polish`` is True, one QP step on the same mask follows;

3. suffix re-simulation: ``twin.rollout(u_new, start=min(steps), prefix=<current result>)``,
   which re-simulates only steps ``min(steps)..T-1`` (exact, because no entry before
   ``min(steps)`` changed; the twin checks this). With ``suffix_reuse=False`` (ablation X6,
   "suffix reuse off") every twin rollout of the round (Jacobian passes, inpainting drafts,
   polish and re-simulation) instead runs the whole remaining day from ``start`` and
   ``x_start``; the plans are the same, only ``step_evals`` grows.

Randomness (inpainting drafts, the "random" attribution ablation) comes from a stream that is
different for every `repair` call: pass ``seed=`` per candidate for reproducible experiments,
otherwise an internal call counter is used. Streams are derived with `stream_seed` from
``(self.seed, tag, call seed, round)`` through `numpy.random.SeedSequence`, so they never
coincide with the plain integer seeds (0, 1, ...) a proposer used to draw the candidates.

In QP mode a round whose step leaves the plan unchanged (every masked entry pinned by its box
or the QP returning ``du = 0``) ends the repair with ``history[-1]["stopped"] = "no
progress"``: the next round would rebuild the same mask from the same plan and spend its
evaluations for nothing.

The plan with the best rating over all rounds (feasible first, then the smallest maximum active
margin) is returned. ``step_evals`` counts every twin step evaluation the repair spent
(attribution rollouts, Jacobian rollouts, inpainting batches and re-simulations; plans x
simulated steps, as `TwinModel.rollout` counts them). It excludes the candidate's initial
simulation when the caller passes it as ``prefix_result`` (that rollout is shared by all
repair methods), and includes it otherwise.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

import cvxpy as cp
import numpy as np
import torch
import torch.autograd.forward_ad as fwAD
from numpy.typing import NDArray

from veritwin.config_defaults import (
    ATTRIB_RHO,
    REPAIR_BUDGET_B,
    REPAIR_DELTA_FRAC,
    REPAIR_EPS,
    REPAIR_ROUNDS_K,
)
from veritwin.repair.attribution import (
    Attribution,
    action_ranges,
    attribute,
    plan_row,
    state_row,
)
from veritwin.schema import D_U, DayContext
from veritwin.spec import PlantSpec
from veritwin.twin.model import RolloutResult, TwinModel

MODES: tuple[str, ...] = ("qp", "inpaint")
JAC_CHUNK = 256          # plan copies per Jacobian rollout
SOFT_WEIGHT = 1.0e3      # L1 penalty on row slack, per normalised margin unit
NO_PROGRESS_FRAC = 1e-9  # QP step below this fraction of every range: the plan did not move
ZERO_ROW_TOL = 1e-12     # |J row| below this: the row does not depend on the entries
INPAINT_TAG, ATTRIB_TAG, REGEN_TAG = 1, 2, 5  # stream_seed tags of the random streams
PREFIX_STATE_RTOL, PREFIX_STATE_ATOL = 1e-6, 1e-6  # x_start vs prefix_result state agreement


def stream_seed(base: int, tag: int, call: int, rnd: int = 0) -> int:
    """Independent 63-bit seed for (base seed, method tag, call, round) via SeedSequence."""
    ss = np.random.SeedSequence([int(base) & 0xFFFFFFFF, int(tag), int(call), int(rnd)])
    return int(ss.generate_state(1, dtype=np.uint64)[0]) & ((1 << 63) - 1)


class InpaintProposer(Protocol):
    """What inpaint mode needs from a generator (GenerativeProposer satisfies it)."""

    def inpaint(self, day: DayContext, x0: Any, u: Any, mask: Any, n: int, *,
                start_step: int = 0, seed: int = 0) -> NDArray[np.float64]: ...


@dataclass
class RepairOutcome:
    """Result of repairing one candidate (also returned by the B4-B6 variants).

    ``u`` is the full-day plan [T, D_U] (rows < start unchanged); ``history`` has one dict per
    round; ``result`` is the twin's (detached, N = 1) rating of ``u``.
    """

    u: NDArray[np.float64]
    feasible: bool
    rounds_used: int
    step_evals: int
    attributions: list[Attribution] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    result: RolloutResult | None = None
    method: str = ""
    wall_time_s: float = 0.0
    initially_feasible: bool = False
    jac_step_evals: int = 0          # part of step_evals spent on Jacobian (linearisation) passes

    @property
    def sim_step_evals(self) -> int:
        """Part of ``step_evals`` spent on plain simulation (attribution, drafts, re-sims)."""
        return int(self.step_evals - self.jac_step_evals)

    def summary(self) -> dict[str, Any]:
        """JSON-serialisable summary (no arrays)."""
        r = self.result
        return {
            "method": self.method,
            "feasible": bool(self.feasible),
            "initially_feasible": bool(self.initially_feasible),
            "rounds_used": int(self.rounds_used),
            "step_evals": int(self.step_evals),
            "jac_step_evals": int(self.jac_step_evals),
            "wall_time_s": float(self.wall_time_s),
            "total_cost_inr": None if r is None else float(r.total_cost[0]),
            "max_margin": None if r is None else float(r.max_margin()[0]),
            "history": self.history,
        }


# ---- shared building blocks (also used by variants.py) ----------------------------------------
def to_ctx(ctx: Any, day: DayContext) -> NDArray[np.float64]:
    """Context [T, D_C] as float64 (``day.context_array()`` when None)."""
    if ctx is None:
        return day.context_array()
    if isinstance(ctx, torch.Tensor):
        return ctx.detach().cpu().numpy().astype(np.float64)
    return np.asarray(ctx, dtype=np.float64)


def initial_result(
    twin: TwinModel, u: NDArray[np.float64], day: DayContext, x_start: Any, ctx: NDArray[np.float64],
    start: int, prefix_result: RolloutResult | None,
) -> tuple[RolloutResult, NDArray[np.float64], int]:
    """The candidate's rating (N = 1, detached), its state at ``start`` and the evals spent.

    Every repair method rates a candidate from ``start`` only: steps < ``start`` are executed
    history that no method can change, so their margins never count. A ``prefix_result`` that
    started earlier (e.g. a full-day rollout, ``valid_from < start``) is converted with
    `anchor_at` into exactly the rating ``twin.predict(..., start=start, x_start=x)`` gives.

    Raises:
        ValueError: ``prefix_result`` holds more than one plan, has no simulated state at
            ``start`` (``valid_from > start``), rates a different plan than ``u`` (steps
            ``>= valid_from``), or its state at ``start`` disagrees with ``x_start``.
    """
    if prefix_result is not None:
        if prefix_result.n != 1:
            raise ValueError("prefix_result must hold one plan (use RolloutResult.select(i))")
        res = prefix_result.detach()
        v = int(res.valid_from)
        if v > start:
            raise ValueError(f"prefix_result starts at step {v} > start={start}; it holds no "
                             "simulated state at start")
        if res.u is not None:
            pu = res.u[0].detach().cpu().numpy().astype(np.float64)
            if pu.shape != u.shape or not np.allclose(pu[v:], u[v:], rtol=1e-6, atol=1e-9):
                raise ValueError("prefix_result rates a different plan than u")
        x_res = state_row(res.states[0, start])
        if x_start is not None:
            x = state_row(x_start)
            if not np.allclose(x, x_res, rtol=PREFIX_STATE_RTOL, atol=PREFIX_STATE_ATOL):
                raise ValueError(
                    f"x_start disagrees with prefix_result.states[0, {start}] (max abs diff "
                    f"{float(np.max(np.abs(x - x_res))):.3g}); pass matching inputs or only one")
        else:
            x = x_res
        return anchor_at(res, start), x, 0
    if x_start is None:
        raise ValueError("give x_start or prefix_result")
    x = state_row(x_start)
    res = twin.predict(u[None], None, ctx, day, start=start, x_start=x)
    return res, x, res.step_evals


def anchor_at(res: RolloutResult, start: int) -> RolloutResult:
    """Detached copy of ``res`` re-based to a measured start at ``start``.

    The result equals (to rounding) ``twin.predict(u, None, ctx, day, start=start,
    x_start=res.states[:, start])``: for steps < ``start`` states repeat the state at
    ``start``, outputs and margins are zero and constraints inactive; costs count steps
    ``>= start`` only (the demand charge uses the final peak, which carries the history's peak);
    ``valid_from = start``. Returned unchanged (detached) when ``res.valid_from >= start``.
    """
    res = res.detach()
    s = int(start)
    if s <= 0 or int(res.valid_from) >= s:
        return res
    n, T = res.n, res.horizon
    states = res.states.clone()
    states[:, :s] = states[:, s:s + 1].expand(n, s, states.shape[2])
    outputs = {}
    for k, v in res.outputs.items():
        o = v.clone()
        o[:, :s] = 0
        outputs[k] = o
    margins = res.margins.clone()
    margins[:, :s] = 0
    active = (np.ones(tuple(res.margins.shape[1:]), dtype=bool) if res.active is None
              else np.asarray(res.active, dtype=bool).copy())
    active[:s] = False
    energy = outputs["cost_inr"].sum(dim=1)
    demand = res.demand_cost  # depends only on the final peak state, unchanged
    assert T == states.shape[1] - 1
    return replace(res, states=states, outputs=outputs, margins=margins, active=active,
                   energy_cost=energy, total_cost=energy + demand, start=s, valid_from=s,
                   step_evals=n * (T - s))


def max_margin(res: RolloutResult, i: int = 0) -> float:
    """Largest active normalised margin of plan ``i`` (action bounds included)."""
    return float(res.max_margin()[i])


def is_feasible(res: RolloutResult, i: int = 0, tol: float = 0.0) -> bool:
    return bool(res.feasible(tol)[i])


def rating_key(res: RolloutResult, i: int = 0) -> tuple[int, float]:
    """Sort key, smaller is better: feasible first, then the smallest maximum margin."""
    return (0 if is_feasible(res, i) else 1, max_margin(res, i))


def linearisation_rows(res: RolloutResult, s: int, lin_window: float
                       ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """Active state/output margins of plan 0 at steps >= s with ``g > -lin_window``.

    Returns ``(t [M], k [M], g [M])``.
    """
    g = res.margins[0].detach().cpu().numpy().astype(np.float64)
    act = np.ones_like(g, dtype=bool) if res.active is None else np.asarray(res.active).copy()
    act[:s] = False
    if res.constraint_action_bound:
        bound = np.asarray(res.constraint_action_bound, dtype=bool)
        act[:, bound] = False
    sel = act & (g > -lin_window)
    t, k = np.nonzero(sel)
    return t.astype(np.int64), k.astype(np.int64), g[t, k]


def margin_jacobian(
    twin: TwinModel, u: NDArray[np.float64], ctx: NDArray[np.float64], day: DayContext,
    res: RolloutResult, s: int, ent_t: NDArray[np.int64], ent_a: NDArray[np.int64],
    row_t: NDArray[np.int64], row_k: NDArray[np.int64],
) -> tuple[NDArray[np.float64], int, str]:
    """Exact Jacobian ``d g[row] / d u[entry]`` [M, E] of plan 0, re-simulating from step ``s``.

    All entries must lie at steps >= s (earlier steps come detached from ``res``). Uses forward
    mode (E tangent copies) when E <= M, else reverse mode (M copies). Returns
    ``(J, step_evals, mode)``.
    """
    n_e, n_r = len(ent_t), len(row_t)
    J = np.zeros((n_r, n_e))
    if n_e == 0 or n_r == 0:
        return J, 0, "none"
    if np.any(ent_t < s):
        raise ValueError("Jacobian entries must lie at steps >= s")
    evals = 0
    dev, dt = twin.device, twin.dtype
    base = torch.tensor(u, dtype=dt, device=dev)
    rt = torch.as_tensor(row_t, device=dev)
    rk = torch.as_tensor(row_k, device=dev)
    if n_e <= n_r:
        for lo in range(0, n_e, JAC_CHUNK):
            idx = np.arange(lo, min(lo + JAC_CHUNK, n_e))
            nb = len(idx)
            tang = torch.zeros(nb, *u.shape, dtype=dt, device=dev)
            tang[torch.arange(nb), torch.as_tensor(ent_t[idx]), torch.as_tensor(ent_a[idx])] = 1.0
            with fwAD.dual_level():
                dual = fwAD.make_dual(base.expand(nb, *u.shape).clone(), tang)
                r = twin.rollout(dual, None, ctx, day, start=s, prefix=res, check_prefix=False)
                tg = fwAD.unpack_dual(r.margins).tangent
            evals += r.step_evals
            if tg is not None:
                J[:, idx] = tg[:, rt, rk].detach().cpu().numpy().T
        return J, evals, "forward"
    et = torch.as_tensor(ent_t, device=dev)
    ea = torch.as_tensor(ent_a, device=dev)
    for lo in range(0, n_r, JAC_CHUNK):
        idx = np.arange(lo, min(lo + JAC_CHUNK, n_r))
        nb = len(idx)
        U = base.expand(nb, *u.shape).clone().requires_grad_(True)
        r = twin.rollout(U, None, ctx, day, start=s, prefix=res, check_prefix=False)
        evals += r.step_evals
        sel = r.margins[torch.arange(nb), rt[idx], rk[idx]].sum()
        (gU,) = torch.autograd.grad(sel, U, allow_unused=True)
        if gU is not None:
            J[idx] = gU[:, et, ea].detach().cpu().numpy()
    return J, evals, "reverse"


def entry_box(
    u: NDArray[np.float64], ent_t: NDArray[np.int64], ent_a: NDArray[np.int64],
    box_lo: NDArray[np.float64], box_hi: NDArray[np.float64], delta: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Bounds on ``du`` per entry: box ∩ [proj(u) - delta, proj(u) + delta], minus u."""
    lo, hi = box_lo[ent_t, ent_a], box_hi[ent_t, ent_a]
    cur = u[ent_t, ent_a]
    base = np.clip(cur, lo, hi)
    d = delta[ent_a]
    return np.maximum(lo, base - d) - cur, np.minimum(hi, base + d) - cur


def solve_step_qp(
    g: NDArray[np.float64], J: NDArray[np.float64], du_lo: NDArray[np.float64],
    du_hi: NDArray[np.float64], scale: NDArray[np.float64], eps: float,
    soft_weight: float = SOFT_WEIGHT,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Solve ``min ||dz||^2 + w sum(slack)`` s.t. ``g + J (dz * scale) <= -eps + slack``,
    ``du_lo <= dz * scale <= du_hi``, slack >= 0. Returns ``(du, info)``."""
    n = J.shape[1]
    keep = np.abs(J).max(axis=1) > ZERO_ROW_TOL if J.size else np.zeros(len(g), dtype=bool)
    info: dict[str, Any] = {"n_rows": int(keep.sum()), "n_rows_unreachable": int((~keep).sum()),
                            "qp_status": "trivial", "slack_used": 0.0}
    if n == 0 or not keep.any():
        return np.zeros(n), info
    Jn = J[keep] * scale[None, :]
    gk = g[keep]
    z_lo, z_hi = du_lo / scale, du_hi / scale
    z = cp.Variable(n)
    sl = cp.Variable(len(gk), nonneg=True)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(z) + soft_weight * cp.sum(sl)),
                      [Jn @ z <= -eps - gk + sl, z >= z_lo, z <= z_hi])
    status = "error"
    for solver, opts in ((cp.OSQP, {"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iter": 50000,
                                    "polishing": True}),
                         (cp.CLARABEL, {})):
        try:
            prob.solve(solver=solver, **opts)
        except cp.error.SolverError:
            continue
        status = str(prob.status)
        if z.value is not None and status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            break
    if z.value is None:
        info["qp_status"] = status
        return np.zeros(n), info
    zv = np.clip(np.asarray(z.value, dtype=np.float64), z_lo, z_hi)
    du = np.clip(zv * scale, du_lo, du_hi)
    info["qp_status"] = status
    info["slack_used"] = float(np.maximum(np.asarray(sl.value, dtype=np.float64), 0.0).sum())
    info["max_abs_dz"] = float(np.abs(zv).max())
    return du, info


def qp_step(
    twin: TwinModel, u: NDArray[np.float64], ctx: NDArray[np.float64], day: DayContext,
    res: RolloutResult, s: int, ent_t: NDArray[np.int64], ent_a: NDArray[np.int64], *,
    delta_frac: float, eps: float, lin_window: float, soft_weight: float = SOFT_WEIGHT,
    jac_start: int | None = None,
) -> tuple[NDArray[np.float64], dict[str, Any], int]:
    """One linearised QP step on the given entries (all at steps >= s).

    The margins at steps >= s are linearised; the Jacobian rollout resumes at ``jac_start``
    (default ``s``; an earlier step gives the same Jacobian at a higher ``step_evals``).
    Returns ``(u_new, info, jacobian step_evals)``; only the given entries change.
    """
    box_lo, box_hi = twin.constraints_for(day, u.shape[0]).action_bounds()
    rng = action_ranges(twin.spec)
    row_t, row_k, g = linearisation_rows(res, s, max(lin_window, eps))
    js = s if jac_start is None else min(int(jac_start), s)
    J, evals, jmode = margin_jacobian(twin, u, ctx, day, res, js, ent_t, ent_a, row_t, row_k)
    du_lo, du_hi = entry_box(u, ent_t, ent_a, box_lo, box_hi, delta_frac * rng)
    du, info = solve_step_qp(g, J, du_lo, du_hi, rng[ent_a], eps, soft_weight)
    u_new = u.copy()
    u_new[ent_t, ent_a] = np.clip(u[ent_t, ent_a] + du, box_lo[ent_t, ent_a],
                                  box_hi[ent_t, ent_a])
    info.update({"jacobian_mode": jmode, "n_entries": len(ent_t),
                 "max_abs_du_frac": float(np.max(np.abs(du) / rng[ent_a])) if len(du) else 0.0})
    return u_new, info, evals


class BoundedRepair:
    """Attribution-guided bounded repair (M6); see the module docstring.

    Args:
        twin: the digital twin.
        spec: plant specification (action ranges and boxes).
        rounds: maximum repair rounds K.
        rho, budget: attribution mask share and size cap (M5).
        delta_frac: largest change per entry and round, fraction of the action's range.
        eps: slack demanded below zero on the linearised margins (normalised units).
        mode: "qp" | "inpaint".
        proposer: generator with an ``inpaint`` method (needed for mode "inpaint").
        method: attribution method ("grad" | "ig" | "counterfactual" | "random"; the last is
            the X6 "attribution randomised" ablation).
        lin_window: margins with ``g > -lin_window`` are linearised (default ``eps``).
        n_inpaint: drafts per inpainting round.
        polish: inpaint mode, follow an infeasible draft with one QP step on the same mask.
        seed: base seed of the random streams (inpainting, random attribution).
        tol: margins > tol count as violations.
        suffix_reuse: re-simulate only from ``min(steps)`` (True, F2) or the whole remaining
            day from ``start`` (False, X6 ablation).
        respect_bounds: attribution skips entries that cannot move in the helpful direction
            inside the action box (`attribute`); False only for diagnostics.
    """

    def __init__(
        self,
        twin: TwinModel,
        spec: PlantSpec,
        *,
        rounds: int = REPAIR_ROUNDS_K,
        rho: float = ATTRIB_RHO,
        budget: int = REPAIR_BUDGET_B,
        delta_frac: float = REPAIR_DELTA_FRAC,
        eps: float = REPAIR_EPS,
        mode: str = "qp",
        proposer: InpaintProposer | None = None,
        method: str = "grad",
        lin_window: float | None = None,
        n_inpaint: int = 8,
        polish: bool = True,
        seed: int = 0,
        tol: float = 0.0,
        suffix_reuse: bool = True,
        respect_bounds: bool = True,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode == "inpaint" and proposer is None:
            raise ValueError("inpaint mode needs a proposer")
        self.twin, self.spec = twin, spec
        self.rounds, self.rho, self.budget = int(rounds), float(rho), int(budget)
        self.delta_frac, self.eps = float(delta_frac), float(eps)
        self.mode, self.proposer, self.method = mode, proposer, method
        self.lin_window = self.eps if lin_window is None else float(lin_window)
        self.n_inpaint, self.polish = int(n_inpaint), bool(polish)
        self.seed, self.tol = int(seed), float(tol)
        self.suffix_reuse = bool(suffix_reuse)
        self.respect_bounds = bool(respect_bounds)
        self._calls = 0  # repair() calls so far (default per-call random stream)

    @property
    def name(self) -> str:
        return f"bounded_{self.mode}"

    def _qp(self, u: NDArray[np.float64], ctx: NDArray[np.float64], day: DayContext,
            res: RolloutResult, s: int, ent_t: NDArray[np.int64], ent_a: NDArray[np.int64],
            start: int) -> tuple[NDArray[np.float64], dict[str, Any], int]:
        return qp_step(self.twin, u, ctx, day, res, s, ent_t, ent_a, delta_frac=self.delta_frac,
                       eps=self.eps, lin_window=self.lin_window,
                       jac_start=s if self.suffix_reuse else start)

    def _resim(self, u: NDArray[np.float64], ctx: NDArray[np.float64], day: DayContext,
               res: RolloutResult, x: NDArray[np.float64], start: int, s: int) -> RolloutResult:
        """Rate plans u [N, T, D_U] that differ from ``res`` only at steps >= s: from ``s``
        reusing the prefix of ``res`` (suffix reuse) or from ``start`` and ``x`` (ablation)."""
        if self.suffix_reuse:
            return self.twin.predict(u, None, ctx, day, start=s, prefix=res)
        return self.twin.predict(u, None, ctx, day, start=start, x_start=x)

    def _inpaint(self, u: NDArray[np.float64], ctx: NDArray[np.float64], day: DayContext,
                 res: RolloutResult, x: NDArray[np.float64], start: int, s: int,
                 att: Attribution, seed: int
                 ) -> tuple[NDArray[np.float64], RolloutResult, dict[str, Any], int]:
        """One inpainting round: drafts, batched suffix rating, optional QP polish."""
        assert self.proposer is not None
        T = u.shape[0]
        keep = ~att.mask
        keep[:start] = True
        drafts = np.asarray(
            self.proposer.inpaint(day, x, u, keep, self.n_inpaint, start_step=start,
                                  seed=seed),
            dtype=np.float64).reshape(-1, T, D_U).copy()
        box_lo, box_hi = self.twin.constraints_for(day, T).action_bounds()
        drafts = np.clip(drafts, box_lo[None], box_hi[None])
        drafts[:, keep] = u[keep]  # only the masked entries may change
        rb = self._resim(drafts, ctx, day, res, x, start, s)
        evals = rb.step_evals
        feas = rb.feasible(self.tol).cpu().numpy()
        mm = rb.max_margin().cpu().numpy()
        slack = rb.min_slack().cpu().numpy()
        if feas.any():
            cand = np.flatnonzero(feas)
            best = int(cand[np.argmax(slack[cand])])
        else:
            best = int(np.argmin(mm))
        u_new, r_new = drafts[best].copy(), rb.select(best)
        info: dict[str, Any] = {"n_drafts": len(drafts), "n_feasible_drafts": int(feas.sum()),
                                "inpaint_step_evals": evals, "polished": False}
        if self.polish and not is_feasible(r_new, 0, self.tol):
            ent_t, ent_a = np.nonzero(att.mask)
            u_pol, qinfo, jev = self._qp(u_new, ctx, day, r_new, s, ent_t, ent_a, start)
            r_pol = self._resim(u_pol[None], ctx, day, r_new, x, start, s)
            evals += jev + r_pol.step_evals
            info.update(qinfo)
            info.update({"polished": True, "jac_step_evals": jev,
                         "polish_step_evals": r_pol.step_evals})
            u_new, r_new = u_pol, r_pol
        return u_new, r_new, info, evals

    def repair(
        self,
        u: Any,
        day: DayContext,
        x_start: Any = None,
        ctx: Any = None,
        start: int = 0,
        prefix_result: RolloutResult | None = None,
        *,
        seed: int | None = None,
    ) -> RepairOutcome:
        """Repair one plan.

        Args:
            u: plan [T, D_U] (full day; rows < start are executed history and never change).
            day: the day (quotas, deadlines, windows).
            x_start: twin state at step ``start`` (taken from ``prefix_result`` when None).
            ctx: context [T, D_C] (default ``day.context_array()``).
            start: first step that may change.
            prefix_result: the candidate's existing rating (N = 1) from ``x_start`` at
                ``start`` or an earlier-starting (e.g. full-day) rollout of the same plan;
                re-simulations resume from it. It is re-based to ``start`` (`anchor_at`), so
                history margins (steps < start) never count; ``ValueError`` when it rates a
                different plan or its state at ``start`` disagrees with ``x_start``.
            seed: this call's random stream (e.g. the candidate index); default: the number
                of earlier `repair` calls, so every call draws independently.
        """
        t0 = time.perf_counter()
        call = self._calls if seed is None else int(seed)
        self._calls += 1
        twin = self.twin
        up = plan_row(u)
        c = to_ctx(ctx, day)
        res, x, evals = initial_result(twin, up, day, x_start, c, start, prefix_result)
        init_feasible = is_feasible(res, 0, self.tol)
        best_u, best_res = up.copy(), res
        atts: list[Attribution] = []
        hist: list[dict[str, Any]] = []
        rounds_used = 0
        for rnd in range(self.rounds):
            if is_feasible(res, 0, self.tol):
                break
            rounds_used += 1
            att = attribute(twin, up, x, c, day, start=start, method=self.method, rho=self.rho,
                            budget=self.budget, tol=self.tol, result=res,
                            seed=stream_seed(self.seed, ATTRIB_TAG, call, rnd),
                            respect_bounds=self.respect_bounds)
            evals += att.step_evals
            atts.append(att)
            rec: dict[str, Any] = {"round": rnd + 1, "t_star": att.t_star,
                                   "constraint": att.constraint, "margin": float(att.margin),
                                   "n_mask": att.n_entries, "attrib_step_evals": att.step_evals,
                                   "max_margin_before": max_margin(res)}
            if att.t_star is None or att.n_entries == 0:
                rec["stopped"] = "no attribution"
                hist.append(rec)
                break
            s = int(att.steps.min())
            if self.mode == "qp":
                ent_t, ent_a = np.nonzero(att.mask)
                u_new, info, jev = self._qp(up, c, day, res, s, ent_t, ent_a, start)
                if np.all(np.abs(u_new - up) <= NO_PROGRESS_FRAC * action_ranges(self.spec)):
                    # the QP cannot move any masked entry: the next round would rebuild the
                    # same mask from the same plan, so stop instead of re-simulating
                    evals += jev
                    rec.update(info)
                    rec.update({"jac_step_evals": jev, "stopped": "no progress"})
                    hist.append(rec)
                    break
                r_new = self._resim(u_new[None], c, day, res, x, start, s)
                evals += jev + r_new.step_evals
                rec.update(info)
                rec["jac_step_evals"] = jev
                resim = r_new.step_evals
            else:
                u_new, r_new, info, ev = self._inpaint(
                    up, c, day, res, x, start, s, att,
                    stream_seed(self.seed, INPAINT_TAG, call, rnd))
                evals += ev
                rec.update(info)
                resim = ev
            rec.update({"resim_start": s if self.suffix_reuse else start,
                        "resim_step_evals": int(resim),
                        "full_resim_step_evals": int(up.shape[0] - start),
                        "max_margin_after": max_margin(r_new),
                        "feasible_after": is_feasible(r_new, 0, self.tol)})
            hist.append(rec)
            up, res = u_new, r_new
            if rating_key(res) < rating_key(best_res):
                best_u, best_res = up.copy(), res
        return RepairOutcome(
            u=best_u, feasible=is_feasible(best_res, 0, self.tol), rounds_used=rounds_used,
            step_evals=int(evals), attributions=atts, history=hist, result=best_res.detach(),
            method=self.name, wall_time_s=time.perf_counter() - t0,
            initially_feasible=init_feasible,
            jac_step_evals=int(sum(h.get("jac_step_evals", 0) for h in hist)))
