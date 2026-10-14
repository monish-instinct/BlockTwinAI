"""Differentiable digital twin of the plant (M2): batched 24-h rollouts in PyTorch.

One step (``dt = spec.time.dt_h`` hours, 0.25 h) for each of N candidate plans
------------------------------------------------------------------------------
Machines m (run fraction ``r`` clamped to [0, 1]):
    p_m = p_idle + (p_run - p_idle) * r                           [kW]
    units_m = rate * r * dt                                        [units]
    heat_m = heat_frac * p_m                                       [kW_th into chilled water]
Cooling load: ``q_load = space_cooling * space_cooling_scale + sum_m heat_m``     [kW_th]
Chillers (same EIR model and ASHRAE 90.1 App. G curves as ``veritwin.plant.chiller``):
    t_chws = clamp(setpoint, t_chws_min, t_chws_max); t_cws = t_wb + tower_approach  [degC]
    cap_unit = chiller_capacity * cap_ft(t_chws, t_cws)                       [kW_th]
    q_ch = min(clamp(command, 0, count * capacity), count * cap_unit)        [kW_th]
    n_on = ceil(q_ch / cap_unit) (straight-through: forward ceil, gradient of q/cap_unit)
    plr = q_ch / (n_on * cap_unit); p_full = cap_unit / (cop_ref * cop_scale) * eir_ft
    p_unit = p_full * eir_fplr(plr) for plr >= min_plr, else the AHRI 550/590 cycling
             penalty (1.13 - 0.13 LF) * LF * p_full * eir_fplr(min_plr), LF = plr / min_plr
    p_chiller = n_on * p_unit [kW]; p_aux = aux_kw_per_on * n_on [kW]
    The curves are clamped to t_chws 4.44..12.22 degC and t_cws 15.56..35 degC, with tangent
    extension above 29.44 degC (Amendment 6), exactly as in module A.
Tank (lumped SOC, fraction of tes_capacity_kwh):
    q_tes_req = q_ch - q_load; q_tes_rate = clamp(q_tes_req, -max_discharge, max_charge)
    s_flow = soc + q_tes_rate * dt / cap; soc' = clamp(clamp(s_flow, 0, 1) - gain*dt/cap, 0, 1)
    unmet = relu(-q_tes_req - max_discharge) + relu(-s_flow) * cap / dt     [kW_th]
    spill = relu(q_tes_req - max_charge) + relu(s_flow - 1) * cap / dt      [kW_th]
    q_tes = q_tes_rate + relu(-s_flow)*cap/dt - relu(s_flow - 1)*cap/dt  (realised, + charging)
    tes_soc_st = soc' in value, with the gradient of the rate-unlimited balance
             sum (q_tes_req - gain) * dt / cap accumulated since the last step where an
             empty/full clamp bound strictly (that step itself still carries the gradient back
             to the previous restart); straight-through, used by the SOC margins
Battery (command clamped to +/- p_max; SOC limits are constraints, not clamps):
    p_load = base_load + base_load_bias + sum_m p_m + p_chiller + p_aux              [kW]
    p_bat = max(command, -max(p_load - pv_avail * pv_scale, 0))  (plant zero-export interlock:
            PV serves the load first, the battery discharges only into the remainder)
    soc' = soc + (eff_ch * p if p >= 0 else p / eff_dis) * dt / bat_capacity
Electric balance:
    p_site = p_load + p_bat                                                          [kW]
    pv_used = clamp(min(pv_avail * pv_scale, p_site), 0); p_grid = relu(p_site - pv_used)
    (no export; ``p_export_kw`` = relu(-(p_site - pv_used)) is a diagnostic, 0 by the interlock)
    cost = p_grid * dt * price [INR]; co2 = p_grid * dt * factor [kg]; peak' = max(peak, p_grid)
Day cost: ``energy_cost = sum_t cost``, ``demand_cost = peak_T / power_factor *
demand_inr_per_kva_month / days_per_month`` (INR/day), ``total_cost = energy + demand``.

Rollout modes (feature F2 and Amendment 7)
-----------------------------------------
- full: ``rollout(u, x0, ctx, day)`` simulates steps 0..T-1 from ``x0``;
- suffix re-simulation: ``rollout(u, x0, ctx, day, start=s, prefix=earlier)`` simulates only
  s..T-1 from ``earlier.states[:, s]`` and reuses the prefix's states, outputs and margins for
  steps < s (detached: gradients reach only ``u[:, s:]``). Exact when ``u[:, :s]`` is unchanged,
  so it is checked: ``ValueError`` when ``s < earlier.valid_from`` (the prefix itself started
  from a measured state later than s, so it holds no simulated state at s) or when
  ``u[:, valid_from:s]`` differs from the actions the prefix simulated (``check_prefix=False``
  skips the action comparison);
- measured start: ``rollout(u, None, ctx, day, start=s, x_start=x)`` simulates s..T-1 from
  ``x`` ([D_X] or [N, D_X]); for steps < s outputs and margins are zero, states repeat ``x``
  and constraints are inactive. ``x`` carries production counts and ``peak_grid_kw`` so the
  quota and the demand charge stay correct mid-day.
``step_evals`` = N x (number of simulated steps).

Only the tank SOC needs a sequential loop (its clamps); the other states are exact cumulative
sums / maxima, so a suffix rollout reproduces the full rollout to rounding (bit-for-bit on CPU).

Gradients: action clamps (q_ch, t_chws, p_bat, run) pass the gradient on the closed interval,
so an action sitting exactly on a bound (chiller off, machine idle) still shows its effect;
``p_chiller`` uses ``max(n_on, 1) * p_unit`` (identical values, since ``p_unit = 0`` at q = 0)
so switching a chiller on from q = 0 has the cycling-regime slope. The exact tank state
``states[..., tes_soc]`` has zero gradient wherever the tank's rate limits bind (``q_tes_req``
beyond ``max_charge`` / ``max_discharge``) and through its empty/full clamps (also for every
earlier step once a clamp bound). The SOC constraints therefore use ``tes_soc_st`` (same value,
straight-through gradient of the balance since the last clamp event), which stays causal:
d tes_soc_st[t] / d u[j] is zero for j > t, and relevant: zero for j before a strictly binding
empty/full clamp at a step < t. The battery interlock gives the command zero gradient where it
discharges beyond the load. Other zero-gradient places: outside the action bounds, beyond the chillers'
available capacity, the unmet/spill split and where grid import is 0.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from veritwin.schema import (
    D_C,
    D_U,
    D_X,
    MACHINE_IDS,
    RUN_ACTIONS,
    STATES,
    A,
    C,
    DayContext,
    X,
)
from veritwin.spec import PlantSpec
from veritwin.twin.constraints import ConstraintSet, constraint_report
from veritwin.twin.params import (
    FRACTION_FIELDS,
    PLR_CURVE_RANGE,
    T_CHWS_CURVE_RANGE_C,
    T_CWS_CURVE_RANGE_C,
    T_CWS_FIT_MAX_C,
    TwinParams,
)
from veritwin.twin.versioning import TWIN_CODE_VERSION, twin_version

# Outputs every rollout returns ([N, T] each). The first ten are the contract minimum.
OUTPUT_KEYS: tuple[str, ...] = (
    "p_grid_kw",           # grid import, kW (>= 0)
    "p_chiller_kw",        # compressor power of all chillers, kW
    "p_aux_kw",            # pumps and tower fans, kW
    "q_load_kw",           # cooling load (space + process), kW_th
    "q_tes_kw",            # realised tank flow, kW_th (+ charging)
    "q_unmet_kw",          # cooling load not served, kW_th
    "q_spill_kw",          # chiller output the tank could not take, kW_th
    "pv_used_kw",          # PV used on site, kW
    "cost_inr",            # energy cost of the step, INR
    "co2_kg",              # grid emissions of the step, kg CO2
    "q_ch_kw",             # cooling delivered by chillers, kW_th
    "q_tes_req_kw",        # q_ch - q_load before tank limits, kW_th
    "q_cool_headroom_kw",  # extra discharge the tank could still serve this step, kW_th
    "cap_unit_kw",         # available capacity of one chiller, kW_th
    "cap_total_kw",        # available capacity of all chillers, kW_th
    "n_chillers_on",       # running chillers (ceil, straight-through gradient)
    "plr",                 # part-load ratio of each running chiller, -
    "cop",                 # q_ch / p_chiller (0 when off), -
    "t_chws_c",            # applied chilled-water supply temperature, degC
    "t_cws_c",             # condenser water in, degC
    "p_bat_kw",            # applied battery power, kW (+ charging)
    "p_machines_kw",       # all machines, kW
    "p_base_kw",           # base load incl. bias, kW
    "p_site_kw",           # total site electric load incl. battery, kW
    "pv_avail_kw",         # available PV after pv_scale, kW
    "p_export_kw",         # would-be export (not allowed, not paid), kW
    "tes_soc_st",          # tank SOC after the step, straight-through gradient (see docstring)
)

_RUN_IDX = [A[a] for a in RUN_ACTIONS]


@dataclass
class RolloutResult:
    """Batched rollout of N plans over T steps (tensors keep the autograd graph)."""

    states: Tensor                      # [N, T+1, D_X]
    outputs: dict[str, Tensor]          # each [N, T]
    margins: Tensor                     # [N, T, K], normalised (g <= 0 satisfied)
    constraint_names: tuple[str, ...]
    energy_cost: Tensor                 # [N] INR
    demand_cost: Tensor                 # [N] INR (one day's share)
    total_cost: Tensor                  # [N] INR
    step_evals: int                     # N x simulated steps
    start: int = 0
    active: np.ndarray | None = None    # bool [T, K]: margins that are meaningful
    constraint_kinds: tuple[str, ...] = ()
    constraint_scales: tuple[float, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)
    u: Tensor | None = None             # [N, T, D_U] simulated actions (detached)
    valid_from: int = 0                 # first step whose state is genuine (x_start mode: start)
    constraint_action_bound: tuple[bool, ...] = ()  # per constraint: a box bound on u

    @property
    def n(self) -> int:
        return int(self.states.shape[0])

    @property
    def horizon(self) -> int:
        return int(self.states.shape[1] - 1)

    def margin(self, name: str) -> Tensor:
        """Normalised margins [N, T] of constraint ``name``."""
        return self.margins[..., self.constraint_names.index(name)]

    def _active_tensor(self) -> Tensor:
        if self.active is None:
            return torch.ones(self.margins.shape[1:], dtype=torch.bool, device=self.margins.device)
        return torch.as_tensor(self.active, device=self.margins.device)

    def max_margin(self, include_action_bounds: bool = True) -> Tensor:
        """Largest active normalised margin per plan [N] (-inf when nothing is active).

        With ``include_action_bounds=False`` the action box constraints (``run_bounds``,
        ``machine_window``, ``t_chws_bounds``, ``bat_power_limit``) are left out: they are exactly
        0 whenever an action sits on its bound and would pin every plan's slack at 0.
        """
        act = self._active_tensor()
        if not include_action_bounds and self.constraint_action_bound:
            keep = torch.as_tensor([not b for b in self.constraint_action_bound],
                                   device=act.device)
            act = act & keep.unsqueeze(0)
        g = torch.where(act.unsqueeze(0), self.margins, torch.full_like(self.margins, -math.inf))
        return g.flatten(1).amax(dim=1)

    def min_slack(self) -> Tensor:
        """Smallest slack per plan [N] (= -max margin over the state and output constraints).

        Positive: every state/output constraint holds with that much normalised room. Use with
        `feasible` (which also checks the action bounds) to rank feasible plans.
        """
        return -self.max_margin(include_action_bounds=False)

    def feasible(self, tol: float = 0.0) -> Tensor:
        """Bool [N]: every active margin <= ``tol``."""
        return self.max_margin().detach() <= tol

    def report(self, i: int = 0, tol: float = 0.0) -> dict[str, Any]:
        """`constraint_report` of plan ``i`` plus its costs (JSON-serialisable)."""
        rep = constraint_report(self.margins[i], self.constraint_names, active=self.active,
                                kinds=self.constraint_kinds or None,
                                action_bound=self.constraint_action_bound or None, tol=tol)
        rep["energy_cost_inr"] = float(self.energy_cost[i].detach())
        rep["demand_cost_inr"] = float(self.demand_cost[i].detach())
        rep["total_cost_inr"] = float(self.total_cost[i].detach())
        rep["start_step"] = int(self.start)
        return rep

    def detach(self) -> RolloutResult:
        """Copy with every tensor detached from the graph."""
        return replace(
            self,
            states=self.states.detach(),
            outputs={k: v.detach() for k, v in self.outputs.items()},
            margins=self.margins.detach(),
            energy_cost=self.energy_cost.detach(),
            demand_cost=self.demand_cost.detach(),
            total_cost=self.total_cost.detach(),
        )

    def select(self, idx: int | Sequence[int] | Tensor) -> RolloutResult:
        """Sub-batch of plans (keeps N as a dimension; ``step_evals`` scaled accordingly)."""
        index = torch.as_tensor([idx] if isinstance(idx, int) else idx,
                                device=self.states.device, dtype=torch.long)
        n_sel = int(index.numel())
        per_plan = self.step_evals // max(self.n, 1)
        return replace(
            self,
            states=self.states[index],
            outputs={k: v[index] for k, v in self.outputs.items()},
            margins=self.margins[index],
            energy_cost=self.energy_cost[index],
            demand_cost=self.demand_cost[index],
            total_cost=self.total_cost[index],
            step_evals=per_plan * n_sel,
            u=None if self.u is None else self.u[index],
        )


def _biquad_ext(c: Sequence[Tensor], x: Tensor, y: Tensor) -> Tensor:
    """Biquadratic in (x, y) with tangent (linear) extension in y above T_CWS_FIT_MAX_C."""
    y_hi = T_CWS_FIT_MAX_C
    yc = torch.clamp(y, max=y_hi)
    inside = c[0] + c[1] * x + c[2] * x * x + c[3] * yc + c[4] * yc * yc + c[5] * x * yc
    slope = c[3] + 2.0 * y_hi * c[4] + c[5] * x
    return inside + slope * torch.relu(y - y_hi)


def _quad(c: Sequence[Tensor], p: Tensor) -> Tensor:
    return c[0] + c[1] * p + c[2] * p * p


def _clamp_incl(x: Tensor, lo: float | Tensor, hi: float | Tensor) -> Tensor:
    """Clamp whose gradient is 1 on the closed interval [lo, hi] and 0 outside.

    ``torch.clamp`` has zero gradient *at* its bounds, which would hide the effect of an action
    sitting exactly on a bound (chiller off at q = 0, machine idle at run = 0, t_chws at its
    limit) from attribution and repair.
    """
    inside = (x >= lo) & (x <= hi)
    return torch.where(inside, x, torch.clamp(x, lo, hi).detach())


class TwinModel(nn.Module):
    """Differentiable plant twin. See the module docstring for the equations and units.

    Calibratable `TwinParams` fields are ``nn.Parameter`` s: positive ones (kind ``"log"``) in
    log space under ``log_params[name]``, signed ones (``"lin"``) under ``lin_params[name]``;
    fixed ratings and curve coefficients are buffers ``fixed_<name>``. Efficiencies and heat
    fractions are clamped to <= 1 in the forward pass.

    Args:
        spec: plant specification (ratings, limits, tariff).
        params: twin parameters (default ``TwinParams.from_spec(spec)``).
        dtype: tensor dtype (float64 recommended; MPS does not support it).
        device: torch device (default CPU).
    """

    def __init__(
        self,
        spec: PlantSpec,
        params: TwinParams | None = None,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        dev = torch.device("cpu" if device is None else device)
        if dev.type == "mps" and dtype == torch.float64:
            raise ValueError("MPS does not support float64; use dtype=torch.float32")
        self.spec = spec
        self.dt_h = float(spec.time.dt_h)
        self.horizon = int(spec.time.horizon_steps)
        self.n_chillers = int(spec.chillers.count)
        p = TwinParams.from_spec(spec) if params is None else params
        self.log_params = nn.ParameterDict()
        self.lin_params = nn.ParameterDict()
        for name, value in p.to_dict().items():
            kind = TwinParams.kind(name)
            if kind == "log":
                t = torch.tensor(math.log(value), dtype=dtype, device=dev)
                self.log_params[name] = nn.Parameter(t)
            elif kind == "lin":
                self.lin_params[name] = nn.Parameter(torch.tensor(value, dtype=dtype, device=dev))
            else:
                self.register_buffer(f"fixed_{name}", torch.tensor(value, dtype=dtype, device=dev))
        self._cset_cache: tuple[DayContext, int, ConstraintSet] | None = None

    # ---- parameters ------------------------------------------------------------------------------
    @property
    def dtype(self) -> torch.dtype:
        return self.fixed_cop_ref.dtype

    @property
    def device(self) -> torch.device:
        return self.fixed_cop_ref.device

    def value(self, name: str) -> Tensor:
        """Physical value of parameter ``name`` (0-d tensor, differentiable)."""
        kind = TwinParams.kind(name)
        if kind == "log":
            v = torch.exp(self.log_params[name])
        elif kind == "lin":
            v = self.lin_params[name]
        else:
            v = getattr(self, f"fixed_{name}")
        if name in FRACTION_FIELDS:
            v = torch.clamp(v, max=1.0)
        return v

    def resolved(self) -> dict[str, Tensor]:
        """All parameter values in physical units, ``{name: 0-d tensor}``."""
        return {name: self.value(name) for name in TwinParams.names()}

    def to_params(self) -> TwinParams:
        """Current values as a `TwinParams` (fractions clamped to <= 1 as the model uses them)."""
        with torch.no_grad():
            return TwinParams.from_dict({k: float(v) for k, v in self.resolved().items()})

    def set_params(self, params: TwinParams) -> None:
        """Overwrite every parameter and buffer with ``params`` (in place, no graph)."""
        with torch.no_grad():
            for name, value in params.to_dict().items():
                kind = TwinParams.kind(name)
                # fill_ with a Python float keeps the full float64 precision (torch.tensor(v)
                # would round through the default float32 dtype)
                if kind == "log":
                    self.log_params[name].fill_(math.log(value))
                elif kind == "lin":
                    self.lin_params[name].fill_(float(value))
                else:
                    getattr(self, f"fixed_{name}").fill_(float(value))

    def set_trainable(self, names: Sequence[str] | None = None) -> tuple[str, ...]:
        """Make only ``names`` (default: every calibratable field) require gradients."""
        allowed = TwinParams.calibratable_names()
        chosen = allowed if names is None else tuple(names)
        bad = [n for n in chosen if n not in allowed]
        if bad:
            raise ValueError(f"not calibratable: {bad}; choose from {allowed}")
        for n, prm in [*self.log_params.items(), *self.lin_params.items()]:
            prm.requires_grad_(n in chosen)
        return tuple(chosen)

    def version(self, code_version: str = TWIN_CODE_VERSION) -> str:
        """Twin version hash of the current parameters, code version and plant spec."""
        return twin_version(self.to_params(), code_version, spec=self.spec)

    # ---- chiller model -------------------------------------------------------------------------
    def chiller_performance(
        self,
        q_cmd_kw: Tensor,
        t_chws_set_c: Tensor,
        t_wb_c: Tensor,
        params: dict[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        """Chiller plant performance for a total cooling command (broadcasting tensors).

        Args:
            q_cmd_kw: total cooling command, kW_th.
            t_chws_set_c: chilled-water supply setpoint, degC.
            t_wb_c: outdoor wet-bulb temperature, degC.
            params: resolved parameters (default: current values).

        Returns dict of tensors: ``q_ch_kw`` delivered (kW_th), ``cap_unit_kw``,
        ``cap_total_kw`` (kW_th), ``n_on`` (hard count), ``n_on_st`` (straight-through count),
        ``plr`` (-), ``p_chiller_kw`` compressors (kW), ``p_aux_kw`` (kW), ``cop`` (-),
        ``t_chws_c`` applied and ``t_cws_c`` condenser water in (degC).
        """
        P = self.resolved() if params is None else params
        ch = self.spec.chillers
        n_max = float(self.n_chillers)
        t_chws = _clamp_incl(t_chws_set_c, ch.t_chws_min_c, ch.t_chws_max_c)
        t_cws = t_wb_c + P["tower_approach_k"]
        cap_c = [P[f"cap_ft_c{i}"] for i in range(6)]
        eir_c = [P[f"eir_ft_c{i}"] for i in range(6)]
        plr_c = [P[f"eir_fplr_c{i}"] for i in range(3)]

        x = torch.clamp(t_chws, *T_CHWS_CURVE_RANGE_C)
        y = torch.clamp(t_cws, *T_CWS_CURVE_RANGE_C)
        x_ref = torch.clamp(P["t_chws_ref_c"], *T_CHWS_CURVE_RANGE_C)
        y_ref = torch.clamp(P["t_cws_ref_c"], *T_CWS_CURVE_RANGE_C)
        cap_ft = _biquad_ext(cap_c, x, y) / _biquad_ext(cap_c, x_ref, y_ref)
        eir_ft = _biquad_ext(eir_c, x, y) / _biquad_ext(eir_c, x_ref, y_ref)
        plr_norm = _quad(plr_c, torch.ones_like(P["min_plr"]))

        cap_unit = P["chiller_capacity_kw"] * cap_ft
        cap_total = n_max * cap_unit
        q = torch.minimum(_clamp_incl(q_cmd_kw, 0.0, ch.total_capacity_kw_th), cap_total)
        r = q / cap_unit
        n_hard = torch.clamp(torch.ceil(r.detach() - 1e-9), 0.0, n_max)
        n_st = n_hard + (r - r.detach())
        n_div = torch.clamp(n_hard, min=1.0)
        plr = q / (n_div * cap_unit)

        p_full = cap_unit / (P["cop_ref"] * P["cop_scale"]) * eir_ft
        p_loaded = p_full * _quad(plr_c, torch.clamp(plr, *PLR_CURVE_RANGE)) / plr_norm
        min_plr = torch.clamp(P["min_plr"], min=1e-6)
        lf = _clamp_incl(plr / min_plr, 0.0, 1.0)
        p_min = p_full * _quad(plr_c, torch.clamp(min_plr, *PLR_CURVE_RANGE)) / plr_norm
        p_cyc = (P["cd_intercept"] + P["cd_slope"] * lf) * lf * p_min
        p_unit = torch.where(plr < min_plr, p_cyc, p_loaded)
        # n_div * p_unit equals n_on * p_unit (p_unit = 0 at q = 0) but keeps the right-hand
        # derivative of switching a chiller on from q = 0
        p_comp = n_div * p_unit
        cop = torch.where(p_comp > 0.0, q / torch.clamp(p_comp, min=1e-12),
                          torch.zeros_like(p_comp))
        return {
            "q_ch_kw": q,
            "cap_unit_kw": cap_unit,
            "cap_total_kw": cap_total,
            "n_on": n_hard,
            "n_on_st": n_st,
            "plr": plr,
            "p_chiller_kw": p_comp,
            "p_aux_kw": P["aux_kw_per_on"] * n_st,
            "cop": cop,
            "t_chws_c": t_chws,
            "t_cws_c": t_cws,
        }

    def chiller_power_np(
        self, q_cmd_kw: Any, t_chws_set_c: Any, t_wb_c: Any
    ) -> dict[str, np.ndarray]:
        """NumPy convenience wrapper of `chiller_performance` (no graph), e.g. for the MILP."""
        with torch.no_grad():
            args = [self._tensor(a) for a in (q_cmd_kw, t_chws_set_c, t_wb_c)]
            out = self.chiller_performance(*args)
            return {k: v.cpu().numpy() for k, v in out.items()}

    # ---- one step, vectorised over [N, S] -------------------------------------------------------
    def _algebraic(self, P: dict[str, Tensor], u: Tensor, ctx: Tensor) -> dict[str, Tensor]:
        """Everything that does not depend on the recurrent state, for u [N, S, D_U]."""
        n, s = u.shape[0], u.shape[1]
        dt = self.dt_h
        bat = self.spec.battery
        run = _clamp_incl(u[..., _RUN_IDX], 0.0, 1.0)                        # [N, S, 3]
        p_run = torch.stack([P[f"p_run_{m}"] for m in MACHINE_IDS])
        p_idle = torch.stack([P[f"p_idle_{m}"] for m in MACHINE_IDS])
        heat = torch.stack([P[f"heat_frac_{m}"] for m in MACHINE_IDS])
        rate = torch.stack([P[f"rate_{m}"] for m in MACHINE_IDS])
        p_m = p_idle + (p_run - p_idle) * run                                 # [N, S, 3] kW
        units = rate * run * dt                                               # [N, S, 3]
        h_m = heat * p_m
        q_proc = h_m[..., 0] + h_m[..., 1] + h_m[..., 2]                      # fixed order
        p_mach = p_m[..., 0] + p_m[..., 1] + p_m[..., 2]
        q_load = ctx[:, C["space_cooling_kw"]] * P["space_cooling_scale"] + q_proc

        chp = self.chiller_performance(u[..., A["q_ch_kw"]], u[..., A["t_chws_c"]],
                                       ctx[:, C["t_wb_c"]], P)
        p_bat_cmd = _clamp_incl(u[..., A["p_bat_kw"]], -bat.p_max_kw, bat.p_max_kw)
        p_base = (ctx[:, C["base_load_kw"]] + P["base_load_bias_kw"]).expand(n, s)
        p_load = p_base + p_mach + chp["p_chiller_kw"] + chp["p_aux_kw"]        # kW, no battery
        pv_avail = (ctx[:, C["pv_avail_kw"]] * P["pv_scale"]).expand(n, s)
        # zero-export interlock (as the plant): PV serves the load first, the battery may only
        # discharge into the remainder, room = max(load - pv_avail, 0). Closed-interval gradient
        # to the command (like _clamp_incl); beyond the limit the gradient goes to the room.
        room = torch.relu(p_load - pv_avail)
        p_bat = torch.where(p_bat_cmd >= -room, p_bat_cmd, -room)
        p_site = p_load + p_bat
        pv_used = torch.clamp(torch.minimum(pv_avail, p_site), min=0.0)
        p_net = p_site - pv_used
        p_grid = torch.relu(p_net)
        e_grid = p_grid * dt
        q_req = chp["q_ch_kw"] - q_load
        q_rate = torch.minimum(torch.maximum(q_req, -P["tes_max_discharge_kw"]),
                               P["tes_max_charge_kw"])
        d_bat = torch.where(p_bat >= 0.0, P["bat_eff_ch"] * p_bat, p_bat / P["bat_eff_dis"])
        return {
            "units": units,
            "d_bat": d_bat * (dt / P["bat_capacity_kwh"]),
            "q_tes_rate": q_rate,
            "p_grid_kw": p_grid,
            "p_chiller_kw": chp["p_chiller_kw"],
            "p_aux_kw": chp["p_aux_kw"],
            "q_load_kw": q_load,
            "pv_used_kw": pv_used,
            "cost_inr": e_grid * ctx[:, C["price_inr_per_kwh"]],
            "co2_kg": e_grid * ctx[:, C["co2_kg_per_kwh"]],
            "q_ch_kw": chp["q_ch_kw"],
            "q_tes_req_kw": q_req,
            "cap_unit_kw": chp["cap_unit_kw"],
            "cap_total_kw": chp["cap_total_kw"],
            "n_chillers_on": chp["n_on_st"],
            "plr": chp["plr"],
            "cop": chp["cop"],
            "t_chws_c": chp["t_chws_c"],
            "t_cws_c": chp["t_cws_c"].expand(n, s),
            "p_bat_kw": p_bat,
            "p_machines_kw": p_mach,
            "p_base_kw": p_base,
            "p_site_kw": p_site,
            "pv_avail_kw": pv_avail,
            "p_export_kw": torch.relu(-p_net),
        }

    def _integrate(
        self, P: dict[str, Tensor], x: Tensor, alg: dict[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Recurrent states [N, S+1, D_X] from x [N, D_X], plus the tank-dependent outputs."""
        k = self.dt_h / P["tes_capacity_kwh"]          # SOC change per kW_th held for one step
        gk = P["tes_gain_kw"] * k
        s = x[:, X["tes_soc"]]
        q_req = alg["q_tes_req_kw"]
        # gradient carrier of the straight-through SOC (its value is never used): the unclamped
        # balance soc0 + sum (q_tes_req - gain) * dt / cap, restarted (detached) after every step
        # where an empty/full clamp binds strictly, because the clamp erases the physical effect
        # of everything before it on later SOC values. The binding step's own value keeps the
        # gradient back to the previous restart (so a violated margin there is never gradient-free)
        lin = x[:, X["tes_soc"]]
        flows: list[Tensor] = []
        socs: list[Tensor] = [s]
        lins: list[Tensor] = []
        for qk, ik in zip((alg["q_tes_rate"] * k).unbind(dim=1),
                          ((q_req - P["tes_gain_kw"]) * k).unbind(dim=1), strict=True):
            sf = s + qk
            s_box = torch.clamp(sf, 0.0, 1.0) - gk
            s = torch.clamp(s_box, 0.0, 1.0)
            flows.append(sf)
            socs.append(s)
            lin = lin + ik
            lins.append(lin)
            bound = (sf < 0.0) | (sf > 1.0) | (s_box < 0.0) | (s_box > 1.0)
            lin = torch.where(bound, lin.detach(), lin)
        s_flow = torch.stack(flows, dim=1)               # [N, S]
        unmet_soc = torch.relu(-s_flow) / k
        spill_soc = torch.relu(s_flow - 1.0) / k
        out = {
            "q_unmet_kw": torch.relu(-q_req - P["tes_max_discharge_kw"]) + unmet_soc,
            "q_spill_kw": torch.relu(q_req - P["tes_max_charge_kw"]) + spill_soc,
            "q_tes_kw": alg["q_tes_rate"] + unmet_soc - spill_soc,
            "q_cool_headroom_kw": torch.minimum(q_req + P["tes_max_discharge_kw"], s_flow / k),
        }
        # straight-through SOC: exact value, gradient of the balance without rate limits since
        # the last clamp event, so SOC margins keep a causal, relevant gradient
        lin = torch.stack(lins, dim=1)
        soc_after = torch.stack(socs[1:], dim=1)
        out["tes_soc_st"] = soc_after.detach() + (lin - lin.detach())
        prod0 = x[:, [X[f"prod_{m}"] for m in MACHINE_IDS]]
        cols = {
            "tes_soc": torch.stack(socs, dim=1),
            "bat_soc": torch.cat([x[:, X["bat_soc"], None], alg["d_bat"]], dim=1).cumsum(dim=1),
            "q_ch_prev_kw": torch.cat([x[:, X["q_ch_prev_kw"], None], alg["q_ch_kw"]], dim=1),
            "peak_grid_kw": torch.cat([x[:, X["peak_grid_kw"], None], alg["p_grid_kw"]],
                                      dim=1).cummax(dim=1).values,
        }
        prod = torch.cat([prod0.unsqueeze(1), alg["units"]], dim=1).cumsum(dim=1)  # [N, S+1, 3]
        for i, m in enumerate(MACHINE_IDS):
            cols[f"prod_{m}"] = prod[..., i]
        return torch.stack([cols[name] for name in STATES], dim=-1), out

    # ---- inputs ---------------------------------------------------------------------------------
    def _tensor(self, a: Any) -> Tensor:
        if isinstance(a, Tensor):
            return a.to(device=self.device, dtype=self.dtype)
        return torch.tensor(np.asarray(a, dtype=np.float64), dtype=self.dtype,
                            device=self.device)

    def _state(self, x: Any, n: int, what: str) -> Tensor:
        t = self._tensor(x)
        if t.dim() == 1:
            t = t.unsqueeze(0)
        if t.dim() != 2 or t.shape[1] != D_X or t.shape[0] not in (1, n):
            raise ValueError(f"{what} must be [D_X] or [N, D_X] with D_X={D_X}, N={n}; "
                             f"got {tuple(t.shape)}")
        return t.expand(n, D_X)

    def constraints_for(self, day: DayContext, horizon: int | None = None) -> ConstraintSet:
        """The day's `ConstraintSet` (cached for the most recent day object)."""
        T = self.horizon if horizon is None else int(horizon)
        cached = self._cset_cache
        if cached is not None and cached[0] is day and cached[1] == T:
            return cached[2]
        cset = ConstraintSet.from_spec(self.spec, day, T)
        self._cset_cache = (day, T, cset)
        return cset

    # ---- rollout --------------------------------------------------------------------------------
    def rollout(
        self,
        u: Any,
        x0: Any,
        ctx: Any,
        day: DayContext,
        *,
        start: int = 0,
        prefix: RolloutResult | None = None,
        x_start: Any = None,
        check_prefix: bool = True,
    ) -> RolloutResult:
        """Simulate N plans; see the module docstring for the three modes.

        Args:
            u: actions [N, T, D_U] (or [T, D_U] for N = 1), physical units (schema.ACTIONS).
            x0: start-of-day state [D_X] or [N, D_X] (unused with ``prefix`` or ``x_start``).
            ctx: context [T, D_C] (schema.CONTEXT), usually ``day.context_array()``.
            day: quotas, deadlines and allowed masks for the constraints.
            start: first simulated step s (0 <= s < T).
            prefix: earlier result whose steps < s are reused (suffix re-simulation).
            x_start: state at step s ([D_X] or [N, D_X]); mutually exclusive with ``prefix``.
            check_prefix: with ``prefix``, require ``u[:, prefix.valid_from:s]`` to equal the
                actions the prefix simulated (``ValueError`` otherwise).
        """
        ut = self._tensor(u)
        if ut.dim() == 2:
            ut = ut.unsqueeze(0)
        if ut.dim() != 3 or ut.shape[2] != D_U:
            raise ValueError(f"u must be [N, T, {D_U}], got {tuple(ut.shape)}")
        n, T = int(ut.shape[0]), int(ut.shape[1])
        c = self._tensor(ctx)
        if tuple(c.shape) != (T, D_C):
            raise ValueError(f"ctx must be [{T}, {D_C}], got {tuple(c.shape)}")
        s = int(start)
        if not 0 <= s < T:
            raise ValueError(f"start must be in [0, {T}), got {s}")
        if prefix is not None and x_start is not None:
            raise ValueError("prefix= and x_start= are mutually exclusive")

        p_states = None
        if prefix is not None:
            if prefix.horizon != T or prefix.n not in (1, n):
                raise ValueError(f"prefix has N={prefix.n}, T={prefix.horizon}; need N in "
                                 f"(1, {n}) and T={T}")
            v = int(prefix.valid_from)
            if s < v:
                raise ValueError(
                    f"prefix only holds simulated states from step {v} (it started from a "
                    f"measured state there); cannot resume at start={s} < {v}")
            if check_prefix and prefix.u is not None and s > v:
                pu = prefix.u[:, v:s].to(device=ut.device, dtype=ut.dtype).expand(n, s - v, D_U)
                if not torch.equal(ut[:, v:s].detach(), pu):
                    raise ValueError(
                        f"u[:, {v}:{s}] differs from the actions the prefix simulated; suffix "
                        "re-simulation is exact only when the prefix actions are unchanged "
                        "(re-run from an earlier start, or pass check_prefix=False)")
            p_states = prefix.states.detach().expand(n, T + 1, D_X)
            x = p_states[:, s]
        elif x_start is not None:
            x = self._state(x_start, n, "x_start")
        else:
            if s != 0:
                raise ValueError("start > 0 needs prefix= (suffix re-simulation) or x_start=")
            if x0 is None:
                raise ValueError("x0 is required for a full rollout")
            x = self._state(x0, n, "x0")

        if prefix is not None:
            valid_from = int(prefix.valid_from)
        elif x_start is not None:
            valid_from = s
        else:
            valid_from = 0
        P = self.resolved()
        alg = self._algebraic(P, ut[:, s:], c[s:])
        states_s, tank_out = self._integrate(P, x, alg)
        outs_s = {k: (tank_out[k] if k in tank_out else alg[k]) for k in OUTPUT_KEYS}

        cset = self.constraints_for(day, T)
        active = cset.active_mask(0)
        if s == 0:
            states, outputs = states_s, outs_s
        elif prefix is not None:
            assert p_states is not None
            states = torch.cat([p_states[:, :s], states_s], dim=1)
            outputs = {k: torch.cat([prefix.outputs[k].detach()[:, :s].expand(n, s), v], dim=1)
                       for k, v in outs_s.items()}
            if prefix.active is not None:
                active[:s] = prefix.active[:s]
        else:
            states = torch.cat([x.unsqueeze(1).expand(n, s, D_X), states_s], dim=1)
            outputs = {k: torch.cat([v.new_zeros(n, s), v], dim=1) for k, v in outs_s.items()}
            active[:s] = False

        margins = cset.evaluate(states, outputs, ut, c)
        if s > 0:
            if prefix is not None:
                head = prefix.margins.detach()[:, :s].expand(n, s, len(cset))
            else:
                head = margins.new_zeros(n, s, len(cset))
            margins = torch.cat([head, margins[:, s:]], dim=1)

        tariff = self.spec.tariff
        energy = outputs["cost_inr"].sum(dim=1)
        demand = (states[:, -1, X["peak_grid_kw"]] / self.spec.grid.power_factor
                  * (tariff.demand_inr_per_kva_month / tariff.days_per_month))
        return RolloutResult(
            states=states,
            outputs=outputs,
            margins=margins,
            constraint_names=cset.names,
            energy_cost=energy,
            demand_cost=demand,
            total_cost=energy + demand,
            step_evals=n * (T - s),
            start=s,
            active=active,
            constraint_kinds=cset.kinds,
            constraint_scales=cset.scales,
            u=ut.detach(),
            valid_from=valid_from,
            constraint_action_bound=cset.action_bound,
        )

    def forward(
        self,
        u: Any,
        x0: Any,
        ctx: Any,
        day: DayContext,
        *,
        start: int = 0,
        prefix: RolloutResult | None = None,
        x_start: Any = None,
        check_prefix: bool = True,
    ) -> RolloutResult:
        """Same as `rollout`."""
        return self.rollout(u, x0, ctx, day, start=start, prefix=prefix, x_start=x_start,
                            check_prefix=check_prefix)

    def predict(self, u: Any, x0: Any, ctx: Any, day: DayContext, **kw: Any) -> RolloutResult:
        """`rollout` without autograd (detached result)."""
        with torch.no_grad():
            return self.rollout(u, x0, ctx, day, **kw)


def initial_state(spec: PlantSpec, **overrides: float) -> np.ndarray:
    """Start-of-day state [D_X] from spec initial SOCs (zero production, q_ch_prev, peak)."""
    x = np.zeros(D_X)
    x[X["tes_soc"]] = spec.storage.soc_initial
    x[X["bat_soc"]] = spec.battery.soc_initial
    for name, value in overrides.items():
        if name not in X:
            raise ValueError(f"unknown state {name!r}; choose from {STATES}")
        x[X[name]] = float(value)
    return x
