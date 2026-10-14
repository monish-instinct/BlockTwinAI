"""Twin constraints (M2): margins ``g`` per step with ``g <= 0`` satisfied, ``g > 0`` violated.

Each `Constraint` has a ``name``, a ``kind`` (``"step"`` or ``"terminal"``), a ``scale`` and a
function ``fn(states, outputs, u, ctx) -> [N, T]`` returning *raw* margins in the constraint's
physical unit. `ConstraintSet.evaluate` divides by ``scale`` so that a normalised margin of 1.0
is one meaningful unit of violation; `RolloutResult.margins` always holds normalised margins.

Indexing (T steps, states [N, T+1, D_X]): the margin at step t refers to action ``u[:, t]``,
the per-step outputs of step t and the state *after* the step, ``states[:, t + 1]`` (the ramp
limit compares with ``states[:, t]``, the output of the step before). Terminal constraints are
zero except at their step (``production_quota``: step ``deadline_step - 1``, i.e. checked on
the state after that step). `ConstraintSet.active_mask` marks where margins are meaningful;
`constraint_report` uses it so that zero-filled terminal entries do not hide real slack.

Scales: 5 % of the governing rating unless noted (SOC 0.05; chiller kW quantities 5 % of one
unit's rated capacity; battery power 5 % of ``p_max_kw``; grid 5 % of the import limit;
supply temperature 0.25 K; run fractions 0.05; production 1 % of the quota).

Box constraints on the actions themselves (``run_bounds``, ``machine_window``,
``t_chws_bounds``, ``bat_power_limit``) are flagged ``action_bound=True``: their margin is
exactly 0 when an action sits on its bound (a machine off, ``t_chws`` at 9 degC), so a repair
step should enforce them as variable bounds (`ConstraintSet.action_bounds`) rather than tighten
them by a slack. They are left out of the overall ``max_margin`` / ``min_slack`` of
`constraint_report` (still part of ``feasible``), since they would pin the slack at 0 for any plan
with an idle machine. ``chiller_min_plr`` is ``min(q - MIN_PLR_DEADBAND_KW, q_min - q)``: positive
only inside the forbidden band (except a 1 kW_th sliver above 0) and clearly negative at q = 0.

Tank SOC margins (``tes_soc_min``, ``tes_soc_max``, ``tes_charge_temp``) read the rollout output
``tes_soc_st``: the exact SOC after the step in value, with the gradient of the unclamped balance
``soc0 + sum (q_ch - q_load - gain) dt / capacity`` (straight-through). The exact SOC has zero
gradient once the tank's rate limits or its empty/full clamps bind, which would hide every action
from attribution and repair exactly when the tank over- or under-charges. Callers that pass
outputs without ``tes_soc_st`` fall back to ``states``.

Extra constraint beyond the contract minimum (`EXTRA_CONSTRAINTS`): ``tes_charge_temp``. The twin's
lumped tank stores cooling independent of the supply temperature, but the plant's stratified tank
(module A) charges with chiller supply water at ``t_chws``: water warmer than ``t_charged_c``
cannot bring the tank above ``soc_ceiling(t) = (t_discharged - t) / (t_discharged - t_charged)``,
and the port-flow limit caps the rate at ``TES_PORT_FLOW_MARGIN * max_charge * (t_discharged - t)
/ (t_discharged - t_charged)``. While the tank charges (realised ``q_tes > TES_CHARGE_DEADBAND_KW``)
the applied ``t_chws`` must not exceed the warmest supply temperature that allows both the SOC
after the step and the charge rate: margin (K) ``min(t_chws - min(t_dis - soc * dT, t_dis - q_tes
* dT / (margin * max_charge)), (q_tes - deadband) * dT / max_charge)``, the second term a gate
that is <= 0 whenever the tank is not charging. The SOC ceiling is conservative (a tank whose cold
part is already colder than ``t`` can end slightly higher in the plant). Scale 0.25 K.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from veritwin.schema import D_U, MACHINE_IDS, RUN_ACTIONS, A, DayContext, X
from veritwin.spec import PlantSpec

MarginFn = Callable[[Tensor, dict[str, Tensor], Tensor, Tensor], Tensor]

# The contract's minimum set (PHASE1_DESIGN.md, module E), in margin order.
REQUIRED_CONSTRAINTS: tuple[str, ...] = (
    "tes_soc_min",
    "tes_soc_max",
    "bat_soc_min",
    "bat_soc_max",
    "cooling_unmet",
    "chiller_capacity",
    "chiller_min_plr",
    "chiller_ramp",
    "t_chws_bounds",
    "bat_power_limit",
    "grid_import_limit",
    "run_bounds",
    "machine_window",
    "production_quota",
)
# Added after review (see the module docstring); appended so required indices do not move.
EXTRA_CONSTRAINTS: tuple[str, ...] = ("tes_charge_temp",)
ALL_CONSTRAINTS: tuple[str, ...] = REQUIRED_CONSTRAINTS + EXTRA_CONSTRAINTS
TERMINAL_CONSTRAINTS: tuple[str, ...] = ("production_quota",)

# Outputs of `TwinModel.rollout` that the constraint functions read.
REQUIRED_OUTPUTS: tuple[str, ...] = (
    "q_ch_kw", "cap_unit_kw", "cap_total_kw", "q_unmet_kw", "q_cool_headroom_kw", "p_grid_kw",
    "q_tes_kw", "t_chws_c",
)
# Optional output: straight-through tank SOC after each step (falls back to the states).
SOC_ST_OUTPUT = "tes_soc_st"

SOC_SCALE = 0.05
T_CHWS_SCALE_K = 0.25
RUN_SCALE = 0.05
QUOTA_SCALE_FRAC = 0.01
RATING_SCALE_FRAC = 0.05
MIN_PLR_DEADBAND_KW = 1.0  # kW_th: a command this small counts as "off" for the min-PLR band
TES_CHARGE_DEADBAND_KW = 1.0  # kW_th: realised charging this small does not count as charging
# Port flow limit / design flow at the rated rate; mirrors module A's StratifiedTank default
# (DEFAULT_PORT_FLOW_MARGIN, not a spec field), which the twin may not import.
TES_PORT_FLOW_MARGIN = 1.2
ACTION_BOUND_CONSTRAINTS: tuple[str, ...] = (
    "t_chws_bounds", "bat_power_limit", "run_bounds", "machine_window",
)


@dataclass(frozen=True)
class Constraint:
    """One constraint. ``fn`` returns raw margins [N, T] in ``unit`` (``g <= 0`` satisfied)."""

    name: str
    kind: str          # "step" | "terminal"
    scale: float       # raw margin per unit of normalised violation, in ``unit``
    unit: str
    fn: MarginFn
    active: np.ndarray  # bool [T]: steps where the margin is meaningful
    description: str = ""
    action_bound: bool = False  # True: a box bound on u itself (enforce as a variable bound)


def _after(states: Tensor, name: str) -> Tensor:
    """State ``name`` after each step, [N, T]."""
    return states[:, 1:, X[name]]


def _before(states: Tensor, name: str) -> Tensor:
    """State ``name`` at the start of each step, [N, T]."""
    return states[:, :-1, X[name]]


def _tes_soc(states: Tensor, outputs: dict[str, Tensor]) -> Tensor:
    """Tank SOC after each step [N, T]: the straight-through output when present."""
    st = outputs.get(SOC_ST_OUTPUT)
    return _after(states, "tes_soc") if st is None else st


def _runs(u: Tensor) -> Tensor:
    """Run fractions [N, T, 3] in MACHINE_IDS order."""
    return u[..., [A[a] for a in RUN_ACTIONS]]


class ConstraintSet:
    """The required constraints for one plant and one day (quotas, deadlines, windows)."""

    def __init__(self, constraints: Sequence[Constraint], horizon: int) -> None:
        self.constraints: tuple[Constraint, ...] = tuple(constraints)
        self.horizon = int(horizon)
        self.names: tuple[str, ...] = tuple(c.name for c in self.constraints)
        if len(set(self.names)) != len(self.names):
            raise ValueError("duplicate constraint names")
        self.kinds: tuple[str, ...] = tuple(c.kind for c in self.constraints)
        self.scales: tuple[float, ...] = tuple(float(c.scale) for c in self.constraints)
        self.action_bound: tuple[bool, ...] = tuple(c.action_bound for c in self.constraints)
        for c in self.constraints:
            if c.active.shape != (self.horizon,):
                raise ValueError(f"{c.name}: active mask must have shape ({self.horizon},)")
        self._bounds: tuple[np.ndarray, np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self.constraints)

    def index(self, name: str) -> int:
        """Position of constraint ``name`` along the K axis of the margins."""
        return self.names.index(name)

    def active_mask(self, start: int = 0) -> np.ndarray:
        """Bool [T, K]: where margins are meaningful; steps before ``start`` are inactive."""
        m = np.stack([c.active for c in self.constraints], axis=1).copy()
        m[: max(int(start), 0)] = False
        return m

    def action_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-step action box ``(lo, hi)``, each [T, D_U] in physical units: q_ch in
        [0, count x capacity], t_chws in [t_chws_min, t_chws_max], p_bat in [-p_max, p_max],
        run in [0, 1] inside the machine's allowed steps and [0, 0] outside."""
        if self._bounds is None:
            raise ValueError("action bounds are only known for sets built by from_spec")
        return self._bounds[0].copy(), self._bounds[1].copy()

    def evaluate(
        self, states: Tensor, outputs: dict[str, Tensor], u: Tensor, ctx: Tensor
    ) -> Tensor:
        """Normalised margins [N, T, K] (raw margin / scale)."""
        cols = [c.fn(states, outputs, u, ctx) / c.scale for c in self.constraints]
        return torch.stack(cols, dim=-1)

    def evaluate_raw(
        self, states: Tensor, outputs: dict[str, Tensor], u: Tensor, ctx: Tensor
    ) -> dict[str, Tensor]:
        """Raw margins in physical units, ``{name: [N, T]}``."""
        return {c.name: c.fn(states, outputs, u, ctx) for c in self.constraints}

    @classmethod
    def from_spec(
        cls, spec: PlantSpec, day: DayContext, horizon: int | None = None
    ) -> ConstraintSet:
        """Build ALL_CONSTRAINTS (required + extra) from the spec and the day's quotas and windows."""
        T = int(spec.time.horizon_steps if horizon is None else horizon)
        ch, st, bat = spec.chillers, spec.storage, spec.battery
        every = np.ones(T, dtype=bool)
        kw_scale_ch = RATING_SCALE_FRAC * ch.capacity_kw_th
        q_cmd_max = ch.total_capacity_kw_th

        def tes_soc_min(s: Tensor, o: dict[str, Tensor], u: Tensor, c: Tensor) -> Tensor:
            return st.soc_min - _tes_soc(s, o)

        def tes_soc_max(s: Tensor, o: dict[str, Tensor], u: Tensor, c: Tensor) -> Tensor:
            return _tes_soc(s, o) - st.soc_max

        d_t = st.t_discharged_c - st.t_charged_c
        q_ch_ref = max(st.max_charge_kw_th, 1e-9)

        def tes_charge_temp(s: Tensor, o: dict[str, Tensor], u: Tensor, c: Tensor) -> Tensor:
            q = o["q_tes_kw"]
            t_soc = st.t_discharged_c - _tes_soc(s, o) * d_t
            t_rate = st.t_discharged_c - q * d_t / (TES_PORT_FLOW_MARGIN * q_ch_ref)
            g = o["t_chws_c"] - torch.minimum(t_soc, t_rate)
            gate = (q - TES_CHARGE_DEADBAND_KW) * d_t / q_ch_ref
            return torch.minimum(g, gate)

        def bat_soc_min(s: Tensor, o: dict[str, Tensor], u: Tensor, c: Tensor) -> Tensor:
            return bat.soc_min - _after(s, "bat_soc")

        def bat_soc_max(s: Tensor, o: dict[str, Tensor], u: Tensor, c: Tensor) -> Tensor:
            return _after(s, "bat_soc") - bat.soc_max

        def cooling_unmet(s: Tensor, o: dict[str, Tensor], u: Tensor, c: Tensor) -> Tensor:
            # unmet load when there is any, otherwise minus the remaining discharge headroom
            unmet = o["q_unmet_kw"]
            return torch.where(unmet > 0.0, unmet, -o["q_cool_headroom_kw"])

        def chiller_capacity(s: Tensor, o: dict[str, Tensor], u: Tensor, c: Tensor) -> Tensor:
            limit = torch.clamp(o["cap_total_kw"], max=q_cmd_max)
            return u[..., A["q_ch_kw"]] - limit

        def chiller_min_plr(s: Tensor, o: dict[str, Tensor], u: Tensor, c: Tensor) -> Tensor:
            # tent: > 0 only for DEADBAND < q < min_plr * one unit's available capacity
            q = o["q_ch_kw"]
            q_min = ch.min_plr * o["cap_unit_kw"]
            return torch.minimum(q - MIN_PLR_DEADBAND_KW, q_min - q)

        def chiller_ramp(s: Tensor, o: dict[str, Tensor], u: Tensor, c: Tensor) -> Tensor:
            dq = o["q_ch_kw"] - _before(s, "q_ch_prev_kw")
            return torch.abs(dq) - ch.ramp_kw_th_per_step

        def t_chws_bounds(s: Tensor, o: dict[str, Tensor], u: Tensor, c: Tensor) -> Tensor:
            t = u[..., A["t_chws_c"]]
            return torch.maximum(ch.t_chws_min_c - t, t - ch.t_chws_max_c)

        def bat_power_limit(s: Tensor, o: dict[str, Tensor], u: Tensor, c: Tensor) -> Tensor:
            return torch.abs(u[..., A["p_bat_kw"]]) - bat.p_max_kw

        def grid_import_limit(s: Tensor, o: dict[str, Tensor], u: Tensor, c: Tensor) -> Tensor:
            return o["p_grid_kw"] - spec.grid.import_limit_kw

        def run_bounds(s: Tensor, o: dict[str, Tensor], u: Tensor, c: Tensor) -> Tensor:
            r = _runs(u)
            return torch.maximum(-r, r - 1.0).amax(dim=-1)

        allowed = np.stack(
            [_mask(day.allowed_steps.get(m), T, f"allowed_steps[{m}]") for m in MACHINE_IDS],
            axis=1,
        ).astype(np.float64)  # [T, 3]

        def machine_window(s: Tensor, o: dict[str, Tensor], u: Tensor, c: Tensor) -> Tensor:
            ub = torch.as_tensor(allowed, dtype=u.dtype, device=u.device)
            return (_runs(u) - ub).amax(dim=-1)

        quota_fn, quota_active = _quota_constraint(spec, day, T)

        specs: list[tuple[str, str, float, str, MarginFn, np.ndarray, str]] = [
            ("tes_soc_min", "step", SOC_SCALE, "SOC", tes_soc_min, every,
             "tank SOC after the step >= storage.soc_min"),
            ("tes_soc_max", "step", SOC_SCALE, "SOC", tes_soc_max, every,
             "tank SOC after the step <= storage.soc_max"),
            ("bat_soc_min", "step", SOC_SCALE, "SOC", bat_soc_min, every,
             "battery SOC after the step >= battery.soc_min"),
            ("bat_soc_max", "step", SOC_SCALE, "SOC", bat_soc_max, every,
             "battery SOC after the step <= battery.soc_max"),
            ("cooling_unmet", "step", kw_scale_ch, "kW_th", cooling_unmet, every,
             "no unmet cooling (negative margin = remaining tank discharge headroom)"),
            ("chiller_capacity", "step", kw_scale_ch, "kW_th", chiller_capacity, every,
             "q_ch command <= available capacity of all chillers (and the action bound)"),
            ("chiller_min_plr", "step", kw_scale_ch, "kW_th", chiller_min_plr, every,
             "q_ch not inside (0, min_plr x one unit's available capacity)"),
            ("chiller_ramp", "step", kw_scale_ch, "kW_th", chiller_ramp, every,
             "|q_ch - q_ch_prev| <= ramp_kw_th_per_step"),
            ("t_chws_bounds", "step", T_CHWS_SCALE_K, "K", t_chws_bounds, every,
             "t_chws_min_c <= t_chws setpoint <= t_chws_max_c"),
            ("bat_power_limit", "step", RATING_SCALE_FRAC * bat.p_max_kw, "kW", bat_power_limit,
             every, "|p_bat command| <= p_max_kw"),
            ("grid_import_limit", "step", RATING_SCALE_FRAC * spec.grid.import_limit_kw, "kW",
             grid_import_limit, every, "p_grid <= grid.import_limit_kw"),
            ("run_bounds", "step", RUN_SCALE, "-", run_bounds, every,
             "0 <= run fraction <= 1 for every machine"),
            ("machine_window", "step", RUN_SCALE, "-", machine_window, every,
             "run fraction <= 1 inside each machine's allowed steps and 0 outside"),
            ("production_quota", "terminal", QUOTA_SCALE_FRAC, "fraction of quota", quota_fn,
             quota_active, "units made by the deadline >= quota (at step deadline_step - 1)"),
            ("tes_charge_temp", "step", T_CHWS_SCALE_K, "K", tes_charge_temp, every,
             "while charging, t_chws <= warmest supply that reaches the SOC and the rate"),
        ]
        constraints = [Constraint(n, k, float(sc), un, fn, act, d,
                                  action_bound=n in ACTION_BOUND_CONSTRAINTS)
                       for n, k, sc, un, fn, act, d in specs]
        cset = cls(constraints, T)
        lo = np.zeros((T, D_U))
        hi = np.zeros((T, D_U))
        hi[:, A["q_ch_kw"]] = q_cmd_max
        lo[:, A["t_chws_c"]], hi[:, A["t_chws_c"]] = ch.t_chws_min_c, ch.t_chws_max_c
        lo[:, A["p_bat_kw"]], hi[:, A["p_bat_kw"]] = -bat.p_max_kw, bat.p_max_kw
        for i, a in enumerate(RUN_ACTIONS):
            hi[:, A[a]] = allowed[:, i]
        cset._bounds = (lo, hi)
        return cset


def _mask(mask: Any, T: int, what: str) -> np.ndarray:
    """Bool mask of length T (all True when the day gives none)."""
    if mask is None:
        return np.ones(T, dtype=bool)
    m = np.asarray(mask, dtype=bool).reshape(-1)
    if m.shape[0] != T:
        raise ValueError(f"{what} has length {m.shape[0]}, expected {T}")
    return m


def _quota_constraint(spec: PlantSpec, day: DayContext, T: int) -> tuple[MarginFn, np.ndarray]:
    """Terminal production-quota margin and its active mask.

    For machine m with quota Q and deadline step d (state index, clipped to 1..T) the margin is
    ``(Q - prod_m[d]) / max(Q, 1)`` (shortfall as a fraction of the quota) placed at step
    ``d - 1``; machines due at the same step share it through a max; zero at all other steps.
    """
    items: list[tuple[int, float, int]] = []  # (state index of prod_m, quota, deadline state idx)
    for mid in MACHINE_IDS:
        if mid not in day.quotas or mid not in day.deadline_step:
            continue
        d = min(max(int(day.deadline_step[mid]), 1), T)
        items.append((X[f"prod_{mid}"], float(day.quotas[mid]), d))
    active = np.zeros(T, dtype=bool)
    onehot = np.zeros((len(items), T), dtype=bool)
    for i, (_, _, d) in enumerate(items):
        onehot[i, d - 1] = True
        active[d - 1] = True

    def production_quota(s: Tensor, o: dict[str, Tensor], u: Tensor, c: Tensor) -> Tensor:
        n = s.shape[0]
        if not items:
            return torch.zeros(n, T, dtype=s.dtype, device=s.device)
        vals = torch.stack(
            [(q - s[:, d, k]) / max(q, 1.0) for k, q, d in items], dim=1
        )  # [N, M]
        e = torch.as_tensor(onehot, device=s.device)  # [M, T]
        masked = torch.where(e.unsqueeze(0), vals.unsqueeze(-1), -1e30)  # [N, M, T]
        best = masked.amax(dim=1)  # [N, T]
        return torch.where(e.any(dim=0).unsqueeze(0), best, torch.zeros_like(best))

    return production_quota, active


def _num(v: float) -> float:
    """Plain float with -0.0 normalised to 0.0 (canonical JSON for report hashes)."""
    return float(v) + 0.0


def constraint_report(
    margins: Tensor | np.ndarray,
    names: Sequence[str],
    *,
    active: np.ndarray | Tensor | None = None,
    kinds: Sequence[str] | None = None,
    action_bound: Sequence[bool] | None = None,
    tol: float = 0.0,
) -> dict[str, Any]:
    """JSON-serialisable summary of one plan's normalised margins [T, K] (or [1, T, K]).

    Args:
        margins: normalised margins of one plan.
        names: constraint names (K).
        active: bool [T, K] where margins are meaningful (`RolloutResult.active`). Without it,
            terminal constraints (``kinds`` "terminal", or a name in `TERMINAL_CONSTRAINTS`) count
            only their non-zero entries, so zero-filled steps do not pose as slack.
        kinds: "step" | "terminal" per constraint (also copied into each entry).
        action_bound: per constraint, True for a box bound on the actions (default: the name is
            in `ACTION_BOUND_CONSTRAINTS`).
        tol: margins > tol count as violations.

    Per constraint: ``max_margin`` (over active steps; None if none is active), ``argmax_step``,
    ``first_violating_step`` (None if none), ``n_violating_steps`` (margin > ``tol``) and
    ``action_bound``. Overall: ``feasible`` (no active violation of any constraint, action bounds
    included), ``max_margin`` / ``min_slack`` (= -max_margin) over the active entries of the
    state and output constraints only (action bounds sit at exactly 0 whenever an action is on
    its bound, e.g. an idle machine, and would pin the slack at 0), ``max_action_bound_margin``,
    ``action_bounds_ok``, ``n_violations`` and ``first_violation`` ({"step", "constraint"} of the
    earliest violation, ties broken by constraint order, or None). -0.0 is reported as 0.0.
    """
    g = margins.detach().cpu().numpy() if isinstance(margins, Tensor) else np.asarray(margins)
    g = np.asarray(g, dtype=np.float64)
    if g.ndim == 3:
        if g.shape[0] != 1:
            raise ValueError("constraint_report takes one plan: pass margins[i]")
        g = g[0]
    if g.ndim != 2 or g.shape[1] != len(names):
        raise ValueError(f"margins must be [T, {len(names)}], got {g.shape}")
    if kinds is not None and len(kinds) != len(names):
        raise ValueError("kinds must have one entry per constraint")
    if action_bound is None:
        bound = [str(n) in ACTION_BOUND_CONSTRAINTS for n in names]
    else:
        bound = [bool(b) for b in action_bound]
        if len(bound) != len(names):
            raise ValueError("action_bound must have one entry per constraint")
    if active is None:
        act = np.ones_like(g, dtype=bool)
        for k, name in enumerate(names):
            terminal = (kinds[k] == "terminal") if kinds is not None else (
                str(name) in TERMINAL_CONSTRAINTS)
            if terminal:
                act[:, k] = g[:, k] != 0.0
    else:
        act = active.cpu().numpy() if isinstance(active, Tensor) else np.asarray(active)
        act = act.astype(bool)
        if act.shape != g.shape:
            raise ValueError(f"active must have shape {g.shape}, got {act.shape}")
    viol = (g > tol) & act
    per: dict[str, Any] = {}
    overall_max: float | None = None
    bound_max: float | None = None
    first: dict[str, Any] | None = None
    for k, name in enumerate(names):
        col_act = act[:, k]
        entry: dict[str, Any] = {
            "max_margin": None,
            "argmax_step": None,
            "first_violating_step": None,
            "n_violating_steps": int(viol[:, k].sum()),
            "action_bound": bound[k],
        }
        if kinds is not None:
            entry["kind"] = str(kinds[k])
        if col_act.any():
            vals = np.where(col_act, g[:, k], -np.inf)
            t_max = int(np.argmax(vals))
            m = _num(vals[t_max])
            entry["max_margin"] = m
            entry["argmax_step"] = t_max
            if bound[k]:
                bound_max = m if bound_max is None else max(bound_max, m)
            else:
                overall_max = m if overall_max is None else max(overall_max, m)
        if viol[:, k].any():
            t_first = int(np.argmax(viol[:, k]))
            entry["first_violating_step"] = t_first
            if first is None or t_first < first["step"]:
                first = {"step": t_first, "constraint": str(name)}
        per[str(name)] = entry
    n_viol = int(viol.sum())
    n_bound_viol = int(sum(int(viol[:, k].sum()) for k in range(len(names)) if bound[k]))
    return {
        "feasible": n_viol == 0,
        "max_margin": overall_max,
        "min_slack": None if overall_max is None else _num(-overall_max),
        "max_action_bound_margin": bound_max,
        "action_bounds_ok": n_bound_viol == 0,
        "n_violations": n_viol,
        "first_violation": first,
        "tol": _num(tol),
        "constraints": per,
    }
