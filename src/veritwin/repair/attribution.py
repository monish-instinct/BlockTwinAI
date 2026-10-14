"""Causal violation attribution (M5): which (step, action) entries caused the earliest violation.

For one candidate plan ``u`` [T, D_U] simulated by the twin from the state ``x_start`` at step
``start``, `earliest_violation` finds the first step ``t*`` with any active normalised margin
``g_k(t*) > 0`` (terminal constraints count at the step they are placed on). `attribute` then
scores every action entry (j, a) for its share in ``g_k(t*)``:

- ``"grad"``: ``|d g_k(t*) / d u[j, a]| x range_a`` (the gradient with respect to the
  range-normalised action, so kW_th, degC, kW and run fractions are comparable; one rollout
  with a backward pass);
- ``"ig"``: integrated gradients ``|(u - u_b) x mean_alpha grad(u_b + alpha (u - u_b))|`` with
  32 midpoint steps, from the *start-state-hold* baseline ``u_b`` (`hold_baseline`: from step
  ``start`` on, machines idle and the battery idle so production and battery SOC hold, chillers
  make exactly the idle-plant cooling load plus the tank's standby gain so the tank SOC holds,
  ``t_chws`` at the reference setpoint); one batched rollout of 32 plans;
- ``"counterfactual"``: per entry, substitute the previous step's action ``u[j-1, a]`` (the hold
  baseline at ``j = start = 0``) and score ``|g_k(t*) - g_k(t*)_substituted|``; entries equal to
  their predecessor score 0 and are not simulated (batched rollouts of the rest);
- ``"random"`` (ablation X6, "attribution randomised"): i.i.d. uniform (0, 1] scores from a
  ``seed``-ed generator over the entries at steps ``start..t*``. The mask is built by the same
  rule with the same ``rho`` and ``budget``, so it is a random set of about the same size as the
  real masks; it costs only the rollout that locates ``t*`` (none when ``result`` is given).
  Random scores carry no physical meaning (they are not normalised margin units).

All scores except ``"random"`` are in normalised margin units (>= 0). The twin is causal, so entries after ``t*``
cannot matter, and entries before ``start`` are executed history; both are set to exactly zero.

Blocked entries (``respect_bounds=True``, the default): an entry that cannot move in the
direction that lowers ``g_k(t*)`` inside the day's action box
(``twin.constraints_for(day).action_bounds()``) is useless to the repair, so its score is set
to zero before the mask is built. That is an entry whose box is a single point
(``lo == hi``, e.g. a machine outside its allowed window), an entry at (or above) ``hi`` whose
helpful direction is up, and an entry at (or below) ``lo`` whose helpful direction is down.
The helpful direction is ``-sign(d g / d u)``: the gradient for ``"grad"``, the path-mean
gradient for ``"ig"`` and the finite difference ``(g - g_sub) / (u - u_prev)`` for
``"counterfactual"``. ``"random"`` has no direction, so only point-box entries are blocked.
Without this, e.g. a missed production quota is attributed to the run entries just before the
deadline, which already run at 1.0, and every repair round rebuilds the same unmovable mask.
``meta["n_blocked"]`` counts the entries zeroed this way. An entry *outside* its box (e.g. a
run fraction of 1e-3 left by diffusion noise at a step outside the machine's window, whose box
is the point [0, 0]) is never blocked: moving it onto the box is always possible and removes
its box violation. Out-of-box entries at steps ``start..t*`` also score at least their
range-normalised distance to the box, so they enter the mask even without a gradient;
``meta["n_out_of_box"]`` counts them. The repair (M6) projects masked entries onto the box.

The repair mask is the smallest set of top-scoring entries whose scores hold a share ``rho`` of
the total, capped at ``budget`` entries. Ties are broken towards later steps (closer to ``t*``,
so the suffix re-simulation in M6 starts later), then by action order. When every score is 0
(e.g. the violation sits on a clamp with no gradient) the mask falls back to the entries of the
steps ``t*, t*-1, ...`` (all actions) up to the budget, and ``fallback`` is True.

``step_evals`` counts twin step evaluations exactly as `TwinModel.rollout` does
(plans x simulated steps).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from veritwin.config_defaults import ATTRIB_RHO, REPAIR_BUDGET_B
from veritwin.schema import D_U, D_X, MACHINE_IDS, RUN_ACTIONS, A, C, DayContext
from veritwin.spec import PlantSpec
from veritwin.twin.model import RolloutResult, TwinModel

METHODS: tuple[str, ...] = ("grad", "ig", "counterfactual", "random")
IG_STEPS = 32
CF_CHUNK = 256  # plans per batched counterfactual rollout


@dataclass
class Attribution:
    """Attribution of one plan's earliest violation (M5).

    ``scores`` and ``mask`` are [T, D_U]; ``steps`` are the sorted unique steps in the mask.
    ``t_star`` / ``constraint`` are None when the plan has no violation (empty mask).
    """

    t_star: int | None
    constraint: str | None
    k: int | None
    margin: float                    # g_k(t*), normalised (0.0 when feasible)
    scores: NDArray[np.float64]      # [T, D_U] >= 0
    mask: NDArray[np.bool_]          # [T, D_U]
    steps: NDArray[np.int64]         # sorted unique steps of the mask
    method: str
    rho: float
    budget: int
    share: float                     # share of the total score the mask holds (0-1)
    step_evals: int                  # twin step evaluations spent
    fallback: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_entries(self) -> int:
        return int(self.mask.sum())

    def summary(self) -> dict[str, Any]:
        """JSON-serialisable summary (no arrays except the mask entries as [step, action])."""
        return {
            "t_star": self.t_star,
            "constraint": self.constraint,
            "margin": float(self.margin),
            "method": self.method,
            "n_entries": self.n_entries,
            "steps": [int(s) for s in self.steps],
            "entries": [[int(t), int(a)] for t, a in np.argwhere(self.mask)],
            "share": float(self.share),
            "step_evals": int(self.step_evals),
            "fallback": bool(self.fallback),
        }


# ---- helpers shared with repair.py / variants.py ------------------------------------------------
def action_ranges(spec: PlantSpec) -> NDArray[np.float64]:
    """Full range of every action [D_U] in its physical unit (kW_th, K, kW, run fraction)."""
    r = np.ones(D_U)
    r[A["q_ch_kw"]] = spec.chillers.total_capacity_kw_th
    r[A["t_chws_c"]] = spec.chillers.t_chws_max_c - spec.chillers.t_chws_min_c
    r[A["p_bat_kw"]] = 2.0 * spec.battery.p_max_kw
    for a in RUN_ACTIONS:
        r[A[a]] = 1.0
    return np.maximum(r, 1e-9)


def plan_row(u: Any, i: int = 0) -> NDArray[np.float64]:
    """Plan ``i`` of ``u`` ([N, T, D_U] or [T, D_U]) as a float64 [T, D_U] copy."""
    a = u.detach().cpu().numpy() if isinstance(u, torch.Tensor) else np.asarray(u)
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 3:
        a = a[i]
    if a.ndim != 2 or a.shape[1] != D_U:
        raise ValueError(f"u must be [T, {D_U}] or [N, T, {D_U}], got {a.shape}")
    return a.copy()


def state_row(x: Any, i: int = 0) -> NDArray[np.float64]:
    """State ``i`` of ``x`` ([N, D_X] or [D_X]) as a float64 [D_X] copy."""
    a = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 2:
        a = a[i if a.shape[0] > 1 else 0]
    if a.shape != (D_X,):
        raise ValueError(f"x_start must be [D_X] or [N, D_X] with D_X={D_X}, got {a.shape}")
    return a.copy()


def earliest_violation(result: RolloutResult, i: int = 0, tol: float = 0.0) -> tuple[int, int] | None:
    """Earliest violation ``(t_star, k)`` of plan ``i`` or None when it is feasible.

    ``t_star`` is the smallest step with an *active* normalised margin ``> tol``; among the
    constraints violated at that step, ``k`` is the most violated one (largest margin).
    """
    g = result.margins[i].detach().cpu().numpy().astype(np.float64)  # [T, K]
    act = np.ones_like(g, dtype=bool) if result.active is None else np.asarray(result.active)
    viol = (g > tol) & act
    if not viol.any():
        return None
    t_star = int(np.argmax(viol.any(axis=1)))
    row = np.where(viol[t_star], g[t_star], -np.inf)
    return t_star, int(np.argmax(row))


def hold_baseline(twin: TwinModel, u: NDArray[np.float64], ctx: NDArray[np.float64],
                  start: int) -> NDArray[np.float64]:
    """Start-state-hold baseline plan [T, D_U] (see the module docstring); rows < start = u."""
    spec = twin.spec
    p = twin.to_params()
    idle_heat = float(sum(pi * hf for pi, hf in zip(p.machine("p_idle"), p.machine("heat_frac"),
                                                    strict=True)))
    q_hold = ctx[:, C["space_cooling_kw"]] * p.space_cooling_scale + idle_heat + p.tes_gain_kw
    ub = np.array(u, dtype=np.float64, copy=True)
    ub[start:, A["q_ch_kw"]] = np.clip(q_hold[start:], 0.0, spec.chillers.total_capacity_kw_th)
    ub[start:, A["t_chws_c"]] = float(np.clip(spec.chillers.ref_t_chws_c, spec.chillers.t_chws_min_c,
                                              spec.chillers.t_chws_max_c))
    ub[start:, A["p_bat_kw"]] = 0.0
    for m in MACHINE_IDS:
        ub[start:, A[f"run_{m}"]] = 0.0
    return ub


def _rollout(twin: TwinModel, u: torch.Tensor | NDArray[np.float64], x_start: NDArray[np.float64],
             ctx: NDArray[np.float64], day: DayContext, start: int) -> RolloutResult:
    """Rollout of [N, T, D_U] plans from the state ``x_start`` at step ``start``."""
    return twin.rollout(u, None, ctx, day, start=start, x_start=x_start)


def _scores_ig(twin: TwinModel, u: NDArray[np.float64], x: NDArray[np.float64],
               ctx: NDArray[np.float64], day: DayContext, start: int, t_star: int, k: int,
               n_steps: int = IG_STEPS
               ) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """IG scores [T, D_U], path-mean gradient [T, D_U] and step evals."""
    ub = hold_baseline(twin, u, ctx, start)
    alphas = (np.arange(n_steps) + 0.5) / n_steps
    path = ub[None] + alphas[:, None, None] * (u - ub)[None]
    pt = torch.tensor(path, dtype=twin.dtype, device=twin.device, requires_grad=True)
    res = _rollout(twin, pt, x, ctx, day, start)
    (grad,) = torch.autograd.grad(res.margins[:, t_star, k].sum(), pt)
    mean_grad = grad.detach().cpu().numpy().mean(axis=0)
    return np.abs((u - ub) * mean_grad), mean_grad, res.step_evals


def _scores_counterfactual(twin: TwinModel, u: NDArray[np.float64], x: NDArray[np.float64],
                           ctx: NDArray[np.float64], day: DayContext, start: int, t_star: int,
                           k: int, g_ref: float
                           ) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Counterfactual scores [T, D_U], finite-difference slope ``(g - g_sub) / (u - u_prev)``
    [T, D_U] (0 for unsimulated entries) and step evals."""
    prev = np.empty_like(u)
    prev[1:] = u[:-1]
    prev[0] = hold_baseline(twin, u, ctx, 0)[0]
    entries = [(j, a) for j in range(start, t_star + 1) for a in range(D_U)
               if prev[j, a] != u[j, a]]
    scores = np.zeros_like(u)
    slope = np.zeros_like(u)
    evals = 0
    for lo in range(0, len(entries), CF_CHUNK):
        chunk = entries[lo: lo + CF_CHUNK]
        batch = np.repeat(u[None], len(chunk), axis=0)
        for b, (j, a) in enumerate(chunk):
            batch[b, j, a] = prev[j, a]
        res = twin.predict(batch, None, ctx, day, start=start, x_start=x)
        evals += res.step_evals
        g = res.margins[:, t_star, k].cpu().numpy()
        for b, (j, a) in enumerate(chunk):
            scores[j, a] = abs(g_ref - float(g[b]))
            slope[j, a] = (g_ref - float(g[b])) / (u[j, a] - prev[j, a])
    return scores, slope, evals


def blocked_entries(u: NDArray[np.float64], box_lo: NDArray[np.float64],
                    box_hi: NDArray[np.float64], slope: NDArray[np.float64] | None,
                    ranges: NDArray[np.float64], rtol: float = 1e-9) -> NDArray[np.bool_]:
    """Entries [T, D_U] that cannot move in the direction lowering the margin (see module doc).

    ``slope`` is (an estimate of) ``d g / d u``; None means no direction is known and only
    point-box entries (``hi - lo <= rtol x range``) are blocked. ``u``, ``box_lo`` and
    ``box_hi`` are [T, D_U] in physical units; ``ranges`` [D_U] sets the tolerance.

    An entry *outside* its box (``u < lo - tol`` or ``u > hi + tol``, e.g. a run fraction of
    1e-3 at a step outside the machine's window) is never blocked, whatever the slope says:
    projecting it onto the box is always possible and is what removes its box violation.
    """
    tol = rtol * ranges[None, :]
    blocked = (box_hi - box_lo) <= tol
    if slope is not None:
        need_up = slope < 0.0     # raising u lowers g
        need_down = slope > 0.0   # lowering u lowers g
        blocked |= need_up & (u >= box_hi - tol)
        blocked |= need_down & (u <= box_lo + tol)
    return blocked & ~outside_box(u, box_lo, box_hi, ranges, rtol)


def outside_box(u: NDArray[np.float64], box_lo: NDArray[np.float64],
                box_hi: NDArray[np.float64], ranges: NDArray[np.float64],
                rtol: float = 1e-9) -> NDArray[np.bool_]:
    """Entries [T, D_U] outside their action box by more than ``rtol x range``."""
    tol = rtol * ranges[None, :]
    return (u < box_lo - tol) | (u > box_hi + tol)


def build_mask(scores: NDArray[np.float64], rho: float, budget: int, t_star: int, start: int,
               blocked: NDArray[np.bool_] | None = None
               ) -> tuple[NDArray[np.bool_], float, bool]:
    """Smallest top-score mask holding share ``rho`` of the total (at most ``budget`` entries).

    ``blocked`` [T, D_U] marks entries the step-back fallback must skip (their scores are
    expected to be zero already). Returns ``(mask [T, D_U], share held, fallback used)``; see the module docstring.
    """
    T, d = scores.shape
    mask = np.zeros((T, d), dtype=bool)
    budget = int(budget)
    if budget <= 0:
        return mask, 0.0, False
    total = float(scores.sum())
    if not np.isfinite(total) or total <= 0.0:
        n = 0
        for j in range(t_star, start - 1, -1):
            for a in range(d):
                if n < budget and (blocked is None or not blocked[j, a]):
                    mask[j, a] = True
                    n += 1
        return mask, 0.0, True
    flat = scores.reshape(-1)
    steps = np.repeat(np.arange(T), d)
    acts = np.tile(np.arange(d), T)
    # sort by score desc, then later step first, then action order
    order = np.lexsort((acts, -steps, -flat))
    cum = np.cumsum(flat[order])
    need = int(np.searchsorted(cum, rho * total * (1.0 - 1e-12))) + 1
    n = min(need, budget, int((flat > 0).sum()))
    chosen = order[:n]
    mask.reshape(-1)[chosen] = True
    return mask, float(flat[chosen].sum() / total), False


def attribute(
    twin: TwinModel,
    u: Any,
    x_start: Any,
    ctx: Any,
    day: DayContext,
    i: int = 0,
    *,
    start: int = 0,
    method: str = "grad",
    rho: float = ATTRIB_RHO,
    budget: int = REPAIR_BUDGET_B,
    tol: float = 0.0,
    result: RolloutResult | None = None,
    seed: int = 0,
    respect_bounds: bool = True,
) -> Attribution:
    """Attribute the earliest violation of plan ``i`` to its action entries (module docstring).

    Args:
        twin: the digital twin.
        u: plans [N, T, D_U] (or one plan [T, D_U]) in physical units.
        x_start: twin state at step ``start`` ([D_X] or [N, D_X]); the start-of-day state when
            ``start == 0``.
        ctx: context [T, D_C] the plan is evaluated on.
        day: the day (quotas, deadlines, allowed windows).
        i: which plan of ``u``.
        start: first step that may change (earlier rows are executed history).
        method: "grad" | "ig" | "counterfactual" | "random" (ablation).
        rho: share of the total score the mask must hold (0-1).
        budget: maximum number of mask entries.
        tol: margins > tol count as violations.
        result: optional precomputed (detached) rollout of these plans from ``x_start`` at
            ``start``; used by "ig", "counterfactual" and "random" to locate ``t*`` without another
            rollout ("grad" always runs its own rollout with a backward pass, which also locates
            ``t*``).
        seed: seed of the "random" method's scores (ignored by the others).
        respect_bounds: zero the scores of entries that cannot move in the helpful direction
            inside the day's action box (module docstring); False keeps the raw scores.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if not 0.0 < rho <= 1.0:
        raise ValueError("rho must be in (0, 1]")
    up = plan_row(u, i)
    x = state_row(x_start, i)
    c = np.asarray(ctx.detach().cpu().numpy() if isinstance(ctx, torch.Tensor) else ctx,
                   dtype=np.float64)
    T = up.shape[0]
    ut: torch.Tensor | None = None
    if method == "grad":
        ut = torch.tensor(up[None], dtype=twin.dtype, device=twin.device, requires_grad=True)
        res = _rollout(twin, ut, x, c, day, start)
        evals, ri = res.step_evals, 0
    elif result is not None:
        res, evals, ri = result, 0, (i if result.n > 1 else 0)
    else:
        res = twin.predict(up[None], None, c, day, start=start, x_start=x)
        evals, ri = res.step_evals, 0
    ev = earliest_violation(res, ri, tol)
    zeros = np.zeros((T, D_U))
    if ev is None:
        return Attribution(None, None, None, 0.0, zeros, zeros.astype(bool),
                           np.zeros(0, dtype=np.int64), method, rho, int(budget), 0.0, evals)
    t_star, k = ev
    g_ref = float(res.margins[ri, t_star, k].detach())
    ranges = action_ranges(twin.spec)
    slope: NDArray[np.float64] | None
    if method == "grad":
        assert ut is not None
        (grad,) = torch.autograd.grad(res.margins[0, t_star, k], ut)
        slope = grad[0].detach().cpu().numpy().astype(np.float64)
        scores = np.abs(slope) * ranges[None, :]
        e = 0
    elif method == "ig":
        scores, slope, e = _scores_ig(twin, up, x, c, day, start, t_star, k)
    elif method == "random":
        rng = np.random.default_rng(int(seed))
        scores = np.zeros((T, D_U))
        scores[start: t_star + 1] = 1.0 - rng.random((t_star + 1 - start, D_U))  # (0, 1]
        slope, e = None, 0
    else:
        scores, slope, e = _scores_counterfactual(twin, up, x, c, day, start, t_star, k, g_ref)
    evals += e
    scores = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=0.0)
    scores[:start] = 0.0
    scores[t_star + 1:] = 0.0
    blocked: NDArray[np.bool_] | None = None
    n_blocked = n_out = 0
    if respect_bounds:
        box_lo, box_hi = twin.constraints_for(day, T).action_bounds()
        lo = np.asarray(box_lo, dtype=np.float64)
        hi = np.asarray(box_hi, dtype=np.float64)
        blocked = blocked_entries(up, lo, hi, None if slope is None else np.nan_to_num(slope),
                                  ranges)
        n_blocked = int((blocked & (scores > 0)).sum())
        scores[blocked] = 0.0
        # out-of-box entries in [start, t*] score at least their range-normalised distance to
        # the box, so they are in the mask even where the margin has no gradient for them
        # (e.g. the second machine of a tied amax); the repair projects them onto the box
        out = outside_box(up, lo, hi, ranges)
        out[:start] = False
        out[t_star + 1:] = False
        dist = (np.maximum(lo - up, 0.0) + np.maximum(up - hi, 0.0)) / ranges[None, :]
        scores = np.where(out, np.maximum(scores, dist), scores)
        n_out = int(out.sum())
    mask, share, fallback = build_mask(scores, rho, budget, t_star, start, blocked)
    steps = np.unique(np.nonzero(mask)[0]).astype(np.int64)
    return Attribution(t_star, res.constraint_names[k], k, g_ref, scores, mask, steps, method,
                       float(rho), int(budget), share, evals, fallback,
                       meta={"n_blocked": n_blocked, "n_out_of_box": n_out})
