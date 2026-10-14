"""Expert day-ahead planner (baseline B2): a mixed-integer linear program (Pyomo + HiGHS).

The MILP plans steps ``start .. T-1`` (15-minute steps, ``dt = spec.time.dt_h`` hours) on the
planner's view of the day (``day.frame``; ``use_actual=True`` plans on ``day.actual``, perfect
information, the X2 upper bound). It mirrors the digital twin's equations
(``veritwin.twin.model``) so that the twin rates its plans feasible:

Per step t (local index i = t - start) and supply-temperature level k (a small grid
``t_chws_levels``, default ``(t_charged_c, t_chws_max_c)``, clipped to the setpoint bounds):

- one binary ``z[i,k]`` picks the level (``sum_k z = 1``); integer running-chiller count
  ``n[i,k] in {0..count}``, ``n <= count * z``; chiller output ``q[i,k]`` kW_th with
  ``(min_plr * cap + m_plr) * n <= q <= (cap - m_cap) * n`` (min part load per running unit,
  capacity ``cap = Q_ref * cap_ft(t_k, t_wb + approach)`` exactly as in the twin), and minimal
  staging ``q >= (cap + m_cap) * (n - z)`` so that ``n = ceil(q / cap)`` as the twin and the
  plant's sequencer stage units; the total output also respects the command bound
  ``sum_k q <= count * capacity_kw_th - m_cap`` (with a cold condenser a unit's available
  capacity exceeds its rating, but the setpoint range does not);
- compressor power with equal load sharing over n units,
  ``P = n * P_full * f(q / (n cap))`` with ``f(p) = (e0 + e1 p + e2 p^2) / f(1)``, is the
  perspective of a convex quadratic. It is outer-approximated by tangent planes at
  ``n_tangents`` part-load ratios in ``[min_plr, 1]``:
  ``P >= P_full / f(1) * ((e0 - e2 p_j^2) n + (e1 + 2 e2 p_j) q / cap)``. The planes are exact
  at ``p_j`` and underestimate in between by at most ``e2 h^2 / 4 * P_full / f(1)`` per unit
  (h = spacing; ~0.04 kW per unit with 8 planes): the *linearisation tolerance*. If a calibrated
  ``e2 <= 0`` the chord on ``[min_plr, 1]`` is used instead (exact at both ends);
- aux power ``aux_kw_per_on * n``; tank charging (``q_tes > 0``) only at a level no warmer than
  ``t_charged_c`` (water warmer than the charged temperature cannot raise the tank's SOC in the
  plant's stratified tank, see ``veritwin.plant.storage``). The valid inequality
  ``sum_{k warm} q[i,k] <= q_load`` (redundant for integer z) keeps the LP relaxation from
  charging at the warm, more efficient level and cuts solve times about threefold;
- tank: ``q_tes = sum_k q - q_load``, ``-max_discharge <= q_tes <= max_charge``,
  ``soc' = soc + (q_tes - tes_gain) dt / tes_capacity`` within ``[soc_min, soc_max]`` (tightened
  by ``soc_margin``); ``q_load = space_cooling * scale + sum_m heat_frac_m * p_m``;
- battery: ``p_bat = p_ch - p_dis`` with a direction binary, ``soc' = soc + (eff_ch p_ch -
  p_dis / eff_dis) dt / capacity`` within the SOC limits (tightened by ``soc_margin``); the
  plant's zero-export interlock (the battery discharges only into ``p_load - pv_avail``) as
  ``p_dis <= p_load - pv_avail + pv_avail * b_charge`` (p_load without the battery, with the
  tangent-plane compressor power, which never exceeds the twin's, so the bound is safe);
- machines: ``p_m = p_idle + (p_run - p_idle) * run``, run fraction 0 outside the allowed
  window, ``prod0 + sum_{t < deadline} rate * run * dt >= quota * (1 + quota_margin_frac)``;
- electric balance: ``p_grid = base + bias + sum_m p_m + P + aux + p_bat - pv_used >= 0``,
  ``pv_used <= pv_avail * pv_scale`` (curtailment, no export), ``p_grid <= import_limit -
  grid_margin``; peak ``>= p_grid`` and ``>= x0[peak_grid_kw]``;
- ramp ``|sum_k q[t] - sum_k q[t-1]| <= ramp - m_ramp`` with ``q[start-1] = x0[q_ch_prev_kw]``;
  minimum up time of ``ceil(min_on_minutes / step_minutes)`` steps for started units.

Objective (INR): ``w_energy * sum price * p_grid * dt + w_demand * demand_rate * peak`` (the
tariff's energy and demand charges, ``demand_rate = demand_inr_per_kva_month / power_factor /
days_per_month`` INR per kW per day) ``+ co2 price + small switching penalties`` (per kW_th of
chiller-output change, per unit of run-fraction change, per chiller start, per kWh of battery
throughput) ``+ large penalties on slack variables`` ``+ the value of an end-of-day storage
shortfall`` (below the tank's and battery's spec ``soc_initial`` by default, so that multi-day
runs do not drain the storage at midnight). The shortfall is priced at its expected refill cost
(`refill_values`: the day's cheapest price, divided by the chiller plant COP for the tank and by
the charge efficiency for the battery), so it is an economic term, not a rule the twin or the
plant would enforce; ``terminal_value="firm"`` restores a near-hard target. Because the
default lets the plan end the day with storage drained, its bill (``MilpResult.tariff_inr``,
``PlanSimulation.total_inr``) is not storage-neutral: compare controllers' day costs with
``PlanSimulation.storage_adjusted_inr(storage_values(spec, day))`` (or ``MilpResult.adjusted_inr``
for the MILP's own valuation). Slacks on the SOC
limits, grid limit, unmet cooling and quotas keep the model feasible from any measured state; on
a feasible day they are zero (the terminal shortfall is not a slack).

All coefficients come from `TwinParams` (nominal ``TwinParams.from_spec(spec)`` unless a
calibrated set is passed), so the MILP and the twin share one plant model. `simulate_plan`
re-simulates a plan with the twin's nonlinear equations (numpy, no torch: battery interlock,
tank rate and fill clamps, staging, cycling) and returns the raw margins of the twin's
constraints, ``tes_charge_temp`` included, and the tariff cost. It matches
``veritwin.twin.model.TwinModel`` in value; dataset feasibility labels should still come from the
twin itself (its ``constraint_report``), which is the authority.

Units: kW electric, kW_th thermal, kWh, degC, fractions 0-1, INR, kg CO2.
"""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pyomo.environ as pyo
from numpy.typing import NDArray
from pyomo.contrib.solver.common.factory import SolverFactory
from pyomo.contrib.solver.common.results import SolutionStatus

from veritwin.context.tariff import TariffModel
from veritwin.plant.chiller import ChillerCurves
from veritwin.schema import (
    D_U,
    D_X,
    MACHINE_IDS,
    PROD_STATES,
    RUN_ACTIONS,
    A,
    C,
    DayContext,
    X,
)
from veritwin.spec import PlantSpec
from veritwin.twin.params import TwinParams

FloatArray = NDArray[np.float64]

# Normalised violation (one twin "scale" unit) that costs SLACK_PENALTY_INR. Twin constraint
# scales: SOC 0.05, chiller kW 5 % of one unit, grid 5 % of the import limit, quota 1 %.
SLACK_PENALTY_INR = 1.0e5
SOC_SCALE = 0.05
RATING_SCALE_FRAC = 0.05
QUOTA_SCALE_FRAC = 0.01
BAND_FRAC = 0.01   # a band (margin) slack costs this fraction of a hard slack, -

# HiGHS options applied to every solve (the planner's ``highs_options`` override them). More
# primal-heuristic effort finds good incumbents early, which matters with the level binaries.
DEFAULT_HIGHS_OPTIONS: dict[str, float | int | str | bool] = {"mip_heuristic_effort": 0.5}

# Constants of the twin's constraint set (``veritwin.twin.constraints``, which imports torch;
# the tests check they agree): tank port-flow margin (-), charging and min-PLR deadbands (kW_th).
TES_PORT_FLOW_MARGIN = 1.2
TES_CHARGE_DEADBAND_KW = 1.0
MIN_PLR_DEADBAND_KW = 1.0

# Numerical tolerance used when reading a solution back (kW_th, -).
_ZERO_KW = 1e-6
_ZERO_FRAC = 1e-7


@dataclass(frozen=True)
class MilpWeights:
    """Objective weights. Money in INR; the defaults give the tariff bill plus tie-breakers.

    The switching terms are deliberately small (a few INR per day against a bill of ~1e5 INR):
    they only break ties between equally cheap schedules so plans are smooth. The dataset
    builder jitters these weights for diversity.
    """

    energy: float = 1.0                     # multiplier on the energy charge, -
    demand: float = 1.0                     # multiplier on the demand charge, -
    co2_inr_per_kg: float = 0.0             # optional carbon price, INR/kg CO2
    switch_q_inr_per_kw: float = 0.01       # per kW_th change of total chiller output
    switch_run_inr: float = 2.0             # per unit change of a machine's run fraction
    start_inr: float = 5.0                  # per chiller start
    bat_throughput_inr_per_kwh: float = 0.05  # per kWh charged plus discharged (wear proxy)

    def __post_init__(self) -> None:
        for name, v in self.__dict__.items():
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"MilpWeights.{name} must be finite and >= 0, got {v!r}")


@dataclass
class MilpResult:
    """One MILP solve: the plan, its predicted trajectories and the solver statistics.

    Arrays over the planned steps have length ``n = T - start_step`` (index i = t - start);
    state arrays (``tes_soc``, ``bat_soc``, ``prod``) have ``n + 1`` entries (before step
    ``start`` .. after step ``T - 1``).
    """

    plan: FloatArray                 # [n, D_U] physical setpoints
    start_step: int
    status: str                      # "optimal" | "feasible" (time or gap limit) | "empty"
    termination: str                 # solver termination condition
    objective_inr: float             # full objective incl. penalties (incumbent)
    bound_inr: float                 # best bound reported by HiGHS
    energy_inr: float                # sum price * p_grid * dt over the planned steps
    demand_inr: float                # demand charge on the MILP's peak (incl. x0 peak)
    co2_kg: float                    # grid CO2 over the planned steps
    penalty_inr: float               # switching and throughput tie-breakers
    slack_inr: float                 # slack penalties (0 on a feasible day)
    terminal_inr: float              # value of the end-of-day SOC shortfall (not a slack)
    slacks: dict[str, float]         # largest slack per family, in physical units
    mip_gap: float                   # achieved relative gap
    build_time_s: float
    solve_time_s: float
    predicted: dict[str, FloatArray] = field(default_factory=dict)
    terminal_soc: str | None = None  # the planner's terminal_soc setting
    terminal_value: dict[str, float] = field(default_factory=dict)  # INR per SOC fraction short
    rescued: bool = False            # a rescue solve replaced a time-limited incumbent with slacks

    @property
    def tariff_inr(self) -> float:
        """Energy plus demand charge as the MILP sees it (the tariff part of the objective).

        Not storage-neutral: a plan that ends the day with the tank or battery below its start
        looks cheaper than it is. Compare day costs with `adjusted_inr` or
        `PlanSimulation.storage_adjusted_inr` instead.
        """
        return self.energy_inr + self.demand_inr

    @property
    def adjusted_inr(self) -> float:
        """Tariff bill plus the priced end-of-day storage shortfall (``terminal_inr``), INR.

        The cost the MILP actually minimised, without tie-breakers and slacks. It only charges
        a shortfall below the planner's terminal target; for a controller-independent,
        storage-neutral comparison use `PlanSimulation.storage_adjusted_inr`.
        """
        return self.tariff_inr + self.terminal_inr

    @property
    def slack_free(self) -> bool:
        """True when every slack is (numerically) zero, i.e. the MILP met all its limits.

        The end-of-day storage target is an economic term, not a plant limit: missing it is
        reported in ``terminal_inr`` and ``slacks["terminal_soc"]``, not here.
        """
        return self.slack_inr <= 1e-6


# ---- chiller performance shared with the twin ---------------------------------------------------
def chiller_curves(params: TwinParams) -> ChillerCurves:
    """The EIR curve set with the twin's (possibly calibrated) coefficients and reference point."""
    return ChillerCurves(
        params.t_chws_ref_c,
        params.t_cws_ref_c,
        cap_ft_coeffs=tuple(getattr(params, f"cap_ft_c{i}") for i in range(6)),
        eir_ft_coeffs=tuple(getattr(params, f"eir_ft_c{i}") for i in range(6)),
        eir_fplr_coeffs=tuple(getattr(params, f"eir_fplr_c{i}") for i in range(3)),
    )


def unit_capacity_and_full_power(
    params: TwinParams, t_chws_c: FloatArray | float, t_wb_c: FloatArray | float
) -> tuple[FloatArray, FloatArray]:
    """Available capacity per unit (kW_th) and its full-load compressor power (kW).

    ``t_cws = t_wb + tower_approach``; ``cap = Q_ref * cap_ft``; ``P_full = cap / (cop_ref *
    cop_scale) * eir_ft``. Broadcasts over its inputs.
    """
    curves = chiller_curves(params)
    t_chws = np.asarray(t_chws_c, dtype=np.float64)
    t_cws = np.asarray(t_wb_c, dtype=np.float64) + params.tower_approach_k
    cap = params.chiller_capacity_kw * np.asarray(curves.cap_ft(t_chws, t_cws))
    p_full = cap / (params.cop_ref * params.cop_scale) * np.asarray(curves.eir_ft(t_chws, t_cws))
    return np.asarray(cap, dtype=np.float64), np.asarray(p_full, dtype=np.float64)


def chiller_plant_power(
    params: TwinParams,
    count: int,
    q_kw: FloatArray,
    t_chws_c: FloatArray,
    t_wb_c: FloatArray,
) -> dict[str, FloatArray]:
    """Exact (nonlinear) chiller-plant electric power, as the twin computes it.

    Args:
        params: twin parameters.
        count: number of installed chillers.
        q_kw: total chiller output command, kW_th (clipped to [0, count * capacity] and to the
            available capacity of all units).
        t_chws_c: supply-temperature setpoint, degC (the caller clips it to its bounds).
        t_wb_c: wet-bulb temperature, degC.

    Returns ``q_ch_kw`` (delivered), ``n_on`` (= ceil(q / cap_unit)), ``plr``, ``cap_unit_kw``,
    ``p_chiller_kw`` (compressors, with the AHRI 550/590 cycling penalty below ``min_plr``) and
    ``p_aux_kw``.
    """
    cap, p_full = unit_capacity_and_full_power(params, t_chws_c, t_wb_c)
    curves = chiller_curves(params)
    q_cmd = np.clip(np.asarray(q_kw, dtype=np.float64), 0.0, count * params.chiller_capacity_kw)
    q = np.minimum(q_cmd, count * cap)
    n_on = np.where(q > 0.0, np.ceil(q / cap - 1e-9), 0.0)
    n_on = np.clip(n_on, 0.0, float(count))
    n_safe = np.maximum(n_on, 1.0)
    plr = np.where(n_on > 0.0, q / (n_safe * cap), 0.0)
    f = np.asarray(curves.eir_fplr(plr))
    min_plr = params.min_plr
    p_loaded = p_full * f
    if min_plr > 0.0:
        lf = np.clip(plr / min_plr, 0.0, 1.0)
        p_min = p_full * float(curves.eir_fplr(min_plr))
        p_cyc = (params.cd_intercept + params.cd_slope * lf) * lf * p_min
        p_unit = np.where(plr < min_plr, p_cyc, p_loaded)
    else:
        p_unit = p_loaded
    p_chiller = np.where(n_on > 0.0, n_on * p_unit, 0.0)
    return {
        "q_ch_kw": q,
        "n_on": n_on,
        "plr": plr,
        "cap_unit_kw": cap,
        "p_chiller_kw": p_chiller,
        "p_aux_kw": params.aux_kw_per_on * n_on,
    }


def default_t_chws_levels(spec: PlantSpec) -> tuple[float, ...]:
    """Default supply-temperature grid: the tank's charged temperature and the efficient bound.

    Both are clipped to ``[t_chws_min_c, t_chws_max_c]``; duplicates collapse to one level.
    """
    ch = spec.chillers
    lo = min(max(spec.storage.t_charged_c, ch.t_chws_min_c), ch.t_chws_max_c)
    return tuple(sorted({float(lo), float(ch.t_chws_max_c)}))


# ---- problem data -------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Data:
    """Numbers the MILP needs for one solve (arrays over the n planned steps)."""

    start: int
    n: int
    dt_h: float
    levels: tuple[float, ...]       # t_chws grid, degC
    chargeable: tuple[bool, ...]    # level may charge the tank
    cap: FloatArray                 # [n, K] available capacity per unit, kW_th
    p_full: FloatArray              # [n, K] full-load compressor power per unit, kW
    price: FloatArray               # [n] INR/kWh
    co2: FloatArray                 # [n] kg/kWh
    base_kw: FloatArray             # [n] base load incl. bias, kW (as the twin: no clipping)
    pv_kw: FloatArray               # [n] available PV incl. pv_scale, kW
    space_kw: FloatArray            # [n] space cooling incl. scale, kW_th
    allowed: FloatArray             # [n, 3] 1.0 where a machine may run
    deadline: tuple[int, ...]       # per machine, global step index
    quota: tuple[float, ...]        # the day's quota per machine, units
    quota_req: tuple[float, ...]    # units still to make by the deadline (incl. margin)
    x0: FloatArray                  # [D_X]
    n_prev: int                     # chillers on before the first planned step
    tes_target: float | None        # end-of-day tank SOC target (soft), fraction
    bat_target: float | None        # end-of-day battery SOC target (soft), fraction
    tes_value: float                # INR per tank SOC fraction short of its target
    bat_value: float                # INR per battery SOC fraction short of its target


def _context_frame(day: DayContext, use_actual: bool) -> pd.DataFrame:
    return day.actual if use_actual else day.frame


def refill_values(
    spec: PlantSpec,
    params: TwinParams,
    ctx: pd.DataFrame,
    levels: tuple[float, ...],
    chargeable: tuple[bool, ...],
) -> tuple[float, float]:
    """Expected cost of refilling one SOC fraction of tank and battery, INR per SOC fraction.

    The refill happens at the day's cheapest grid price ``p_min`` (INR/kWh; with a daily ToD
    tariff this is tomorrow's night-rebate price) over the whole day's context ``ctx``. Tank:
    ``tes_capacity_kwh / COP * p_min`` with the plant COP (kW_th per kW_e, compressor at full
    load plus aux power per unit) at the coldest chargeable level and the wet bulb of the
    cheapest step. Battery: ``bat_capacity_kwh / eff_ch * p_min``.
    """
    price = ctx["price_inr_per_kwh"].to_numpy(dtype=np.float64)
    t_wb = ctx["t_wb_c"].to_numpy(dtype=np.float64)
    i = int(np.argmin(price))
    p_min = max(float(price[i]), 0.0)
    ok = [t for t, c in zip(levels, chargeable, strict=True) if c] or [min(levels)]
    cap, p_full = unit_capacity_and_full_power(params, min(ok), float(t_wb[i]))
    cop = float(cap) / max(float(p_full) + params.aux_kw_per_on, 1e-9)
    tes = params.tes_capacity_kwh / max(cop, 1e-9) * p_min
    bat = params.bat_capacity_kwh / max(min(params.bat_eff_ch, 1.0), 1e-9) * p_min
    return float(tes), float(bat)


def chargeable_levels(
    spec: PlantSpec, levels: tuple[float, ...], restrict_charging: bool = True
) -> tuple[bool, ...]:
    """Which supply-temperature levels (degC) may charge the tank (<= ``t_charged_c``)."""
    if not restrict_charging:
        return (True,) * len(levels)
    ok = tuple(t <= spec.storage.t_charged_c + 1e-9 for t in levels)
    if not any(ok):          # no level cold enough: the coldest one may charge
        ok = tuple(t == min(levels) for t in levels)
    return ok


def storage_values(
    spec: PlantSpec,
    day: DayContext,
    *,
    params: TwinParams | None = None,
    use_actual: bool = False,
    t_chws_levels: tuple[float, ...] | None = None,
) -> tuple[float, float]:
    """Refill value of one SOC fraction of tank and battery on ``day``, INR per SOC fraction.

    Controller-independent `refill_values` with the default level grid; the prices to pass to
    `PlanSimulation.storage_adjusted_inr` when comparing day costs of different controllers.
    """
    p = TwinParams.from_spec(spec) if params is None else params
    ch = spec.chillers
    raw = default_t_chws_levels(spec) if t_chws_levels is None else t_chws_levels
    levels = tuple(sorted({float(min(max(t, ch.t_chws_min_c), ch.t_chws_max_c)) for t in raw}))
    if not levels:
        raise ValueError("t_chws_levels must not be empty")
    return refill_values(spec, p, _context_frame(day, use_actual), levels,
                         chargeable_levels(spec, levels))


def _initial_units_on(q_prev_kw: float, capacity_kw: float, count: int) -> int:
    """Chillers on before the first step, as the plant stages them for ``q_prev_kw``."""
    if q_prev_kw <= _ZERO_KW:
        return 0
    return int(min(count, math.ceil(q_prev_kw / capacity_kw - 1e-9)))


class MilpPlanner:
    """Expert MILP planner (B2) implementing `veritwin.interfaces.Controller`.

    Args:
        spec: plant specification.
        time_limit_s: HiGHS wall-clock limit per solve, s.
        mip_gap: relative MIP gap at which HiGHS stops, -.
        use_actual: plan on ``day.actual`` (perfect information) instead of ``day.frame``.
        params: twin parameters (default nominal ``TwinParams.from_spec(spec)``).
        weights: objective weights (`MilpWeights`).
        t_chws_levels: supply-temperature grid, degC (default `default_t_chws_levels`).
        restrict_charging: allow tank charging only at levels <= ``storage.t_charged_c``.
        quota_margin_frac: plan this fraction above each quota (production noise), -.
        soc_margin: tighten tank and battery SOC limits by this much, fraction.
        grid_margin_frac: tighten the grid import limit by this fraction of it, -.
        n_tangents: tangent planes per (step, level) for the compressor-power curve.
        enforce_min_up: keep started chillers on for ``min_on_minutes``.
        terminal_soc: end-of-day storage target, soft: ``"spec"`` (tank and battery back to
            their spec ``soc_initial``, the default, so multi-day runs do not drain storage),
            ``"x0"`` (back to the plan's start state) or ``None`` (no terminal condition).
        terminal_value: price of an end-of-day SOC shortfall below the target. ``"refill"``
            (default): what it costs to put the energy back at the day's cheapest price
            (`refill_values`), so the planner only draws storage down when that saves money
            today, as a controller without a terminal rule would. ``"firm"``: the band-slack
            price (``SLACK_PENALTY_INR / SOC_SCALE * 0.01``, ~2e4 INR per SOC fraction), a
            near-hard target. A float: INR per SOC fraction for both stores.
        threads: HiGHS threads (None = solver default).
        highs_options: extra HiGHS options (merged over `DEFAULT_HIGHS_OPTIONS`).
        rescue_time_s: extra HiGHS time, s, when the first solve stops at its time limit with an
            incumbent that still uses slacks (default ``2 * time_limit_s``; 0 disables). The
            solve continues from that incumbent and the better of the two is kept. On a loaded
            machine the wall-clock limit can expire before HiGHS finds a slack-free plan although
            one exists (all observed twin-infeasible day plans were such incumbents); a solve that
            proves optimality with slacks (a state no plan can rescue) is not retried.
    """

    def __init__(
        self,
        spec: PlantSpec,
        *,
        time_limit_s: float = 30.0,
        mip_gap: float = 0.01,
        use_actual: bool = False,
        params: TwinParams | None = None,
        weights: MilpWeights | None = None,
        t_chws_levels: tuple[float, ...] | None = None,
        restrict_charging: bool = True,
        quota_margin_frac: float = 0.02,
        soc_margin: float = 0.01,
        grid_margin_frac: float = 0.01,
        n_tangents: int = 8,
        enforce_min_up: bool = True,
        terminal_soc: str | None = "spec",
        terminal_value: str | float = "refill",
        threads: int | None = None,
        highs_options: dict[str, float | int | str | bool] | None = None,
        rescue_time_s: float | None = None,
    ) -> None:
        if time_limit_s <= 0.0 or mip_gap < 0.0:
            raise ValueError("time_limit_s must be > 0 and mip_gap >= 0")
        if n_tangents < 2:
            raise ValueError("n_tangents must be >= 2")
        self.spec = spec
        self.time_limit_s = float(time_limit_s)
        self.mip_gap = float(mip_gap)
        self.use_actual = bool(use_actual)
        self.params = TwinParams.from_spec(spec) if params is None else params
        self.weights = MilpWeights() if weights is None else weights
        ch = spec.chillers
        levels = default_t_chws_levels(spec) if t_chws_levels is None else t_chws_levels
        levels = tuple(sorted({float(min(max(t, ch.t_chws_min_c), ch.t_chws_max_c))
                               for t in levels}))
        if not levels:
            raise ValueError("t_chws_levels must not be empty")
        self.t_chws_levels = levels
        self.chargeable = chargeable_levels(spec, levels, restrict_charging)
        self.quota_margin_frac = float(quota_margin_frac)
        self.soc_margin = float(soc_margin)
        self.grid_margin_kw = float(grid_margin_frac) * spec.grid.import_limit_kw
        self.n_tangents = int(n_tangents)
        self.enforce_min_up = bool(enforce_min_up)
        if terminal_soc not in ("spec", "x0", None):
            raise ValueError("terminal_soc must be 'spec', 'x0' or None")
        self.terminal_soc = terminal_soc
        if isinstance(terminal_value, str):
            if terminal_value not in ("refill", "firm"):
                raise ValueError("terminal_value must be 'refill', 'firm' or a float >= 0")
        elif not (math.isfinite(float(terminal_value)) and float(terminal_value) >= 0.0):
            raise ValueError("terminal_value must be 'refill', 'firm' or a float >= 0")
        self.terminal_value = terminal_value
        self.threads = threads
        self.highs_options = {**DEFAULT_HIGHS_OPTIONS, **(highs_options or {})}
        self.rescue_time_s = (2.0 * self.time_limit_s if rescue_time_s is None
                              else max(float(rescue_time_s), 0.0))
        # small absolute margins (kW_th) that keep twin margins strictly <= 0 after round-off
        self.m_cap_kw = 1.0
        self.m_plr_kw = 1.0
        self.m_ramp_kw = 1.0
        self.last_result: MilpResult | None = None

    # ---- Controller -----------------------------------------------------------------------------
    def plan(self, day: DayContext, x0: np.ndarray, start_step: int = 0) -> np.ndarray:
        """Plan [T - start_step, D_U] (physical units) from the state ``x0`` before ``start_step``.

        ``x0`` is the twin state (`veritwin.schema.STATES`) at the start of ``start_step``:
        tank and battery SOC, units produced so far today, the previous step's chiller output
        and the running peak grid import. The full result is kept in ``self.last_result``.
        """
        result = self.solve(day, x0, start_step)
        return result.plan

    # ---- data -----------------------------------------------------------------------------------
    def _data(self, day: DayContext, x0: np.ndarray, start: int) -> _Data:
        spec, p = self.spec, self.params
        T = spec.time.horizon_steps
        x0 = np.asarray(x0, dtype=np.float64).reshape(-1)
        if x0.shape != (D_X,):
            raise ValueError(f"x0 must have shape ({D_X},), got {x0.shape}")
        if not np.all(np.isfinite(x0)):
            raise ValueError("x0 must be finite")
        if not 0 <= start <= T:
            raise ValueError(f"start_step must be in [0, {T}], got {start}")
        ctx = _context_frame(day, self.use_actual)
        if len(ctx) != T:
            raise ValueError(f"day context has {len(ctx)} rows, expected {T}")
        cols = {name: ctx[name].to_numpy(dtype=np.float64)[start:] for name in C}
        n = T - start
        lv = np.asarray(self.t_chws_levels)
        cap, p_full = unit_capacity_and_full_power(p, lv[None, :], cols["t_wb_c"][:, None])
        allowed = np.stack(
            [np.asarray(day.allowed_steps[m], dtype=bool)[start:] for m in MACHINE_IDS], axis=1
        ).astype(np.float64)
        rates = p.machine("rate")
        deadline, quota_req = [], []
        for j, m in enumerate(MACHINE_IDS):
            d = int(day.deadline_step[m])
            deadline.append(d)
            need = float(day.quotas[m]) * (1.0 + self.quota_margin_frac) - float(
                x0[X[PROD_STATES[j]]]
            )
            quota_req.append(max(need, 0.0) if d > start and rates[j] > 0 else 0.0)
        return _Data(
            start=start,
            n=n,
            dt_h=spec.time.dt_h,
            levels=self.t_chws_levels,
            chargeable=self.chargeable,
            cap=np.asarray(cap, dtype=np.float64).reshape(n, len(lv)),
            p_full=np.asarray(p_full, dtype=np.float64).reshape(n, len(lv)),
            price=cols["price_inr_per_kwh"],
            co2=cols["co2_kg_per_kwh"],
            base_kw=cols["base_load_kw"] + p.base_load_bias_kw,
            pv_kw=np.clip(cols["pv_avail_kw"] * p.pv_scale, 0.0, None),
            space_kw=np.clip(cols["space_cooling_kw"] * p.space_cooling_scale, 0.0, None),
            allowed=allowed,
            deadline=tuple(deadline),
            quota=tuple(float(day.quotas[mid]) for mid in MACHINE_IDS),
            quota_req=tuple(quota_req),
            x0=x0,
            n_prev=_initial_units_on(x0[X["q_ch_prev_kw"]], p.chiller_capacity_kw,
                                     spec.chillers.count),
            tes_target=self._target(spec.storage.soc_initial, x0[X["tes_soc"]],
                                    spec.storage.soc_min, spec.storage.soc_max),
            bat_target=self._target(spec.battery.soc_initial, x0[X["bat_soc"]],
                                    spec.battery.soc_min, spec.battery.soc_max),
            **self._terminal_values(ctx),
        )

    def _terminal_values(self, ctx: pd.DataFrame) -> dict[str, float]:
        """INR per SOC fraction short of the end-of-day target (``tes_value``, ``bat_value``)."""
        tv = self.terminal_value
        if isinstance(tv, str) and tv == "refill":
            tes, bat = refill_values(self.spec, self.params, ctx, self.t_chws_levels,
                                     self.chargeable)
            return {"tes_value": tes, "bat_value": bat}
        if isinstance(tv, str):  # "firm": the band-slack price
            v = SLACK_PENALTY_INR / SOC_SCALE * BAND_FRAC
        else:
            v = float(tv)
        return {"tes_value": v, "bat_value": v}

    def _target(self, spec_soc: float, x0_soc: float, lo: float, hi: float) -> float | None:
        """End-of-day SOC target inside the tightened limits, or None."""
        if self.terminal_soc is None:
            return None
        target = spec_soc if self.terminal_soc == "spec" else float(x0_soc)
        return min(max(target, lo + self.soc_margin), hi - self.soc_margin)

    # ---- model ----------------------------------------------------------------------------------
    def _build(self, d: _Data) -> pyo.ConcreteModel:
        """The Pyomo model for one solve (see the module docstring for the formulation)."""
        spec, p, w = self.spec, self.params, self.weights
        ch, st, bat = spec.chillers, spec.storage, spec.battery
        count = int(ch.count)
        n, n_lv, dt = d.n, len(d.levels), d.dt_h
        x0 = d.x0
        p_run, p_idle = p.machine("p_run"), p.machine("p_idle")
        heat, rate = p.machine("heat_frac"), p.machine("rate")
        heat = tuple(min(h, 1.0) for h in heat)
        eff_ch, eff_dis = min(p.bat_eff_ch, 1.0), min(p.bat_eff_dis, 1.0)
        e0, e1, e2 = p.eir_fplr_c0, p.eir_fplr_c1, p.eir_fplr_c2
        f_norm = e0 + e1 + e2
        min_plr = min(max(p.min_plr, 0.0), 1.0)
        limit = spec.grid.import_limit_kw
        demand_rate = (spec.tariff.demand_inr_per_kva_month / spec.grid.power_factor
                       / spec.tariff.days_per_month)          # INR per kW of daily peak
        pen_soc = SLACK_PENALTY_INR / SOC_SCALE                 # INR per SOC fraction
        pen_grid = SLACK_PENALTY_INR / (RATING_SCALE_FRAC * limit)        # INR per kW
        pen_cool = SLACK_PENALTY_INR / (RATING_SCALE_FRAC * ch.capacity_kw_th)  # per kW_th
        band = BAND_FRAC                                        # band slacks cost 1 % of hard

        m = pyo.ConcreteModel(name="veritwin_milp")
        m.I = pyo.RangeSet(0, n - 1)
        m.S = pyo.RangeSet(0, n)
        m.K = pyo.RangeSet(0, n_lv - 1)
        m.M = pyo.RangeSet(0, len(MACHINE_IDS) - 1)
        m.J = pyo.RangeSet(0, self.n_tangents - 1)

        # ---- chillers: level choice, running count, output, compressor power ----
        m.z = pyo.Var(m.I, m.K, domain=pyo.Binary)
        m.nu = pyo.Var(m.I, m.K, domain=pyo.NonNegativeIntegers, bounds=(0, count))
        q_cmd_max = ch.total_capacity_kw_th - self.m_cap_kw     # action bound, kW_th
        m.q = pyo.Var(m.I, m.K, domain=pyo.NonNegativeReals,
                      bounds=lambda _m, i, k: (0.0, min(count * float(d.cap[i, k]), q_cmd_max)))
        m.pc = pyo.Var(m.I, m.K, domain=pyo.NonNegativeReals)
        if n_lv == 1:
            for i in range(n):
                m.z[i, 0].fix(1)
        else:
            m.one_level = pyo.Constraint(
                m.I, rule=lambda _m, i: sum(_m.z[i, k] for k in _m.K) == 1)
        m.n_level = pyo.Constraint(
            m.I, m.K, rule=lambda _m, i, k: _m.nu[i, k] <= count * _m.z[i, k])
        m.q_cap = pyo.Constraint(
            m.I, m.K,
            rule=lambda _m, i, k: _m.q[i, k] <= (d.cap[i, k] - self.m_cap_kw) * _m.nu[i, k])
        m.q_min = pyo.Constraint(
            m.I, m.K,
            rule=lambda _m, i, k: _m.q[i, k]
            >= (min_plr * d.cap[i, k] + self.m_plr_kw) * _m.nu[i, k])
        m.q_stage = pyo.Constraint(
            m.I, m.K, rule=lambda _m, i, k: _m.q[i, k]
            >= (d.cap[i, k] + self.m_cap_kw) * (_m.nu[i, k] - _m.z[i, k]))
        coef = d.p_full / f_norm                                  # [n, K] kW per unit of f
        if e2 > 0.0:
            pts = np.linspace(min_plr, 1.0, self.n_tangents)

            def _cut(_m: pyo.ConcreteModel, i: int, k: int, j: int) -> pyo.Expression:
                pj = float(pts[j])
                return _m.pc[i, k] >= coef[i, k] * (
                    (e0 - e2 * pj * pj) * _m.nu[i, k]
                    + (e1 + 2.0 * e2 * pj) * _m.q[i, k] / d.cap[i, k])

            m.pc_cut = pyo.Constraint(m.I, m.K, m.J, rule=_cut)
        else:  # concave or linear part-load curve: chord on [min_plr, 1]
            m.pc_chord = pyo.Constraint(
                m.I, m.K, rule=lambda _m, i, k: _m.pc[i, k] == coef[i, k] * (
                    (e0 - e2 * min_plr) * _m.nu[i, k]
                    + (e1 + e2 * (1.0 + min_plr)) * _m.q[i, k] / d.cap[i, k]))

        def q_tot(_m: pyo.ConcreteModel, i: int) -> pyo.Expression:
            if i < 0:
                return float(x0[X["q_ch_prev_kw"]])
            return sum(_m.q[i, k] for k in _m.K)

        # the command bound holds even where cold condenser water lifts a unit above its rating
        m.q_bound = pyo.Constraint(m.I, rule=lambda _m, i: q_tot(_m, i) <= q_cmd_max)

        def n_tot(_m: pyo.ConcreteModel, i: int) -> pyo.Expression:
            if i < 0:
                return float(d.n_prev)
            return sum(_m.nu[i, k] for k in _m.K)

        # ramp limit and chiller-output switching
        r_max = ch.ramp_kw_th_per_step - self.m_ramp_kw
        m.dq_p = pyo.Var(m.I, domain=pyo.NonNegativeReals)
        m.dq_n = pyo.Var(m.I, domain=pyo.NonNegativeReals)
        m.dq_def = pyo.Constraint(
            m.I, rule=lambda _m, i: q_tot(_m, i) - q_tot(_m, i - 1) == _m.dq_p[i] - _m.dq_n[i])
        for i in range(n):
            m.dq_p[i].setub(r_max)
            m.dq_n[i].setub(r_max)
        if self.enforce_min_up:
            up = math.ceil(ch.min_on_minutes / spec.time.step_minutes)
            down = math.ceil(ch.min_off_minutes / spec.time.step_minutes)
        else:
            up = down = 1
        m.y = pyo.Var(m.I, domain=pyo.NonNegativeReals, bounds=(0, count))       # starts
        m.y_def = pyo.Constraint(
            m.I, rule=lambda _m, i: _m.y[i] >= n_tot(_m, i) - n_tot(_m, i - 1))
        if up > 1:
            m.min_up = pyo.Constraint(
                m.I, rule=lambda _m, i: n_tot(_m, i)
                >= sum(_m.y[tau] for tau in range(max(0, i - up + 1), i + 1)))
        if down > 1:
            m.sd = pyo.Var(m.I, domain=pyo.NonNegativeReals, bounds=(0, count))  # stops
            m.sd_def = pyo.Constraint(
                m.I, rule=lambda _m, i: _m.sd[i] >= n_tot(_m, i - 1) - n_tot(_m, i))
            m.min_down = pyo.Constraint(
                m.I, rule=lambda _m, i: count - n_tot(_m, i)
                >= sum(_m.sd[tau] for tau in range(max(0, i - down + 1), i + 1)))

        # ---- machines ----
        m.run = pyo.Var(m.I, m.M, domain=pyo.NonNegativeReals,
                        bounds=lambda _m, i, j: (0.0, float(d.allowed[i, j])))
        m.dr_p = pyo.Var(m.I, m.M, domain=pyo.NonNegativeReals)
        m.dr_n = pyo.Var(m.I, m.M, domain=pyo.NonNegativeReals)
        m.dr_def = pyo.Constraint(
            m.I, m.M, rule=lambda _m, i, j: pyo.Constraint.Skip if i == 0
            else _m.run[i, j] - _m.run[i - 1, j] == _m.dr_p[i, j] - _m.dr_n[i, j])

        def p_mach(_m: pyo.ConcreteModel, i: int, j: int) -> pyo.Expression:
            return p_idle[j] + (p_run[j] - p_idle[j]) * _m.run[i, j]

        # quota: the margin part (quota * quota_margin_frac) is a cheap band slack, the rest hard
        m.qb_band = pyo.Var(m.M, domain=pyo.NonNegativeReals)
        m.qb_hard = pyo.Var(m.M, domain=pyo.NonNegativeReals)
        m.quota = pyo.ConstraintList()
        pen_quota = [0.0] * len(MACHINE_IDS)
        for j in range(len(MACHINE_IDS)):
            steps = [i for i in range(n) if d.start + i < d.deadline[j]]
            if d.quota_req[j] <= 0.0 or not steps:
                m.qb_band[j].fix(0.0)
                m.qb_hard[j].fix(0.0)
                continue
            m.qb_band[j].setub(self.quota_margin_frac * d.quota[j])
            made = sum(rate[j] * dt * m.run[i, j] for i in steps)
            m.quota.add(made + m.qb_band[j] + m.qb_hard[j] >= d.quota_req[j])
            pen_quota[j] = SLACK_PENALTY_INR / (QUOTA_SCALE_FRAC * max(d.quota[j], 1.0))

        # ---- tank ----
        m.unmet = pyo.Var(m.I, domain=pyo.NonNegativeReals)
        m.tes = pyo.Var(m.S, domain=pyo.Reals)
        m.tes[0].fix(float(x0[X["tes_soc"]]))

        def q_load(_m: pyo.ConcreteModel, i: int) -> pyo.Expression:
            return d.space_kw[i] + sum(heat[j] * p_mach(_m, i, j) for j in _m.M)

        def q_tes(_m: pyo.ConcreteModel, i: int) -> pyo.Expression:
            return q_tot(_m, i) - q_load(_m, i) + _m.unmet[i]

        chargeable = [k for k in range(n_lv) if d.chargeable[k]]
        all_charge = len(chargeable) == n_lv
        m.tes_bal = pyo.Constraint(
            m.I, rule=lambda _m, i: _m.tes[i + 1]
            == _m.tes[i] + (q_tes(_m, i) - p.tes_gain_kw) * dt / p.tes_capacity_kwh)
        m.tes_dis = pyo.Constraint(m.I, rule=lambda _m, i: q_tes(_m, i) >= -p.tes_max_discharge_kw)
        m.tes_chg = pyo.Constraint(
            m.I, rule=lambda _m, i: q_tes(_m, i) <= p.tes_max_charge_kw * (
                1.0 if all_charge else sum(_m.z[i, k] for k in chargeable)))
        if not all_charge:
            # valid inequality (one level is active per step): output at a level that may not
            # charge never exceeds the load. Redundant for integer z, but it stops the LP
            # relaxation from charging the tank at the warmer, more efficient level.
            warm = [k for k in range(n_lv) if not d.chargeable[k]]
            m.warm_cap = pyo.Constraint(
                m.I, rule=lambda _m, i: sum(_m.q[i, k] for k in warm) <= q_load(_m, i))
        self._soc_limits(m, "tes", st.soc_min, st.soc_max)

        # ---- battery ----
        m.p_ch = pyo.Var(m.I, domain=pyo.NonNegativeReals, bounds=(0.0, bat.p_max_kw))
        m.p_dis = pyo.Var(m.I, domain=pyo.NonNegativeReals, bounds=(0.0, bat.p_max_kw))
        m.b_dir = pyo.Var(m.I, domain=pyo.Binary)
        m.ch_dir = pyo.Constraint(m.I, rule=lambda _m, i: _m.p_ch[i] <= bat.p_max_kw * _m.b_dir[i])
        m.dis_dir = pyo.Constraint(
            m.I, rule=lambda _m, i: _m.p_dis[i] <= bat.p_max_kw * (1 - _m.b_dir[i]))
        m.bat = pyo.Var(m.S, domain=pyo.Reals)
        m.bat[0].fix(float(x0[X["bat_soc"]]))
        m.bat_bal = pyo.Constraint(
            m.I, rule=lambda _m, i: _m.bat[i + 1] == _m.bat[i] + (
                eff_ch * _m.p_ch[i] - _m.p_dis[i] / eff_dis) * dt / p.bat_capacity_kwh)
        self._soc_limits(m, "bat", bat.soc_min, bat.soc_max)

        # ---- end-of-day storage targets (soft; band-level penalty) ----
        m.term_tes = pyo.Var(domain=pyo.NonNegativeReals)
        m.term_bat = pyo.Var(domain=pyo.NonNegativeReals)
        if d.tes_target is None:
            m.term_tes.fix(0.0)
        else:
            m.term_tes_c = pyo.Constraint(expr=m.tes[n] + m.term_tes >= d.tes_target)
        if d.bat_target is None:
            m.term_bat.fix(0.0)
        else:
            m.term_bat_c = pyo.Constraint(expr=m.bat[n] + m.term_bat >= d.bat_target)

        # ---- electric balance, grid limit, peak ----
        m.pv = pyo.Var(m.I, domain=pyo.NonNegativeReals, bounds=lambda _m, i: (0.0, d.pv_kw[i]))
        m.grid = pyo.Var(m.I, domain=pyo.NonNegativeReals)
        m.grid_bal = pyo.Constraint(
            m.I, rule=lambda _m, i: _m.grid[i] == d.base_kw[i]
            + sum(p_mach(_m, i, j) for j in _m.M)
            + sum(_m.pc[i, k] for k in _m.K) + p.aux_kw_per_on * n_tot(_m, i)
            + _m.p_ch[i] - _m.p_dis[i] - _m.pv[i])
        # zero-export interlock: discharge only into the load PV leaves (b_dir = 1: charging)
        m.bat_interlock = pyo.Constraint(
            m.I, rule=lambda _m, i: _m.p_dis[i] <= d.base_kw[i]
            + sum(p_mach(_m, i, j) for j in _m.M)
            + sum(_m.pc[i, k] for k in _m.K) + p.aux_kw_per_on * n_tot(_m, i)
            - d.pv_kw[i] * (1 - _m.b_dir[i]))
        m.sg_band = pyo.Var(m.I, domain=pyo.NonNegativeReals, bounds=(0.0, self.grid_margin_kw))
        m.sg_hard = pyo.Var(m.I, domain=pyo.NonNegativeReals)
        m.grid_lim = pyo.Constraint(
            m.I, rule=lambda _m, i: _m.grid[i]
            <= limit - self.grid_margin_kw + _m.sg_band[i] + _m.sg_hard[i])
        m.peak = pyo.Var(domain=pyo.NonNegativeReals,
                         bounds=(max(float(x0[X["peak_grid_kw"]]), 0.0), None))
        m.peak_def = pyo.Constraint(m.I, rule=lambda _m, i: _m.peak >= _m.grid[i])

        # ---- objective ----
        m.energy = pyo.Expression(expr=sum(d.price[i] * dt * m.grid[i] for i in m.I))
        m.demand = pyo.Expression(expr=demand_rate * m.peak)
        m.co2 = pyo.Expression(expr=sum(d.co2[i] * dt * m.grid[i] for i in m.I))
        m.penalty = pyo.Expression(expr=(
            w.switch_q_inr_per_kw * sum(m.dq_p[i] + m.dq_n[i] for i in m.I)
            + w.switch_run_inr * sum(m.dr_p[i, j] + m.dr_n[i, j] for i in m.I for j in m.M)
            + w.start_inr * sum(m.y[i] for i in m.I)
            + w.bat_throughput_inr_per_kwh * dt * sum(m.p_ch[i] + m.p_dis[i] for i in m.I)))
        quota_pen = sum(pen_quota[j] * (band * m.qb_band[j] + m.qb_hard[j]) for j in m.M)
        m.slack = pyo.Expression(expr=(
            pen_soc * sum(band * (m.tes_lb[i] + m.tes_ub[i] + m.bat_lb[i] + m.bat_ub[i])
                          + m.tes_lh[i] + m.tes_uh[i] + m.bat_lh[i] + m.bat_uh[i] for i in m.I)
            + pen_grid * sum(band * m.sg_band[i] + m.sg_hard[i] for i in m.I)
            + pen_cool * sum(m.unmet[i] for i in m.I)
            + quota_pen))
        # end-of-day shortfall, valued once (not a slack: it is no plant limit)
        m.terminal = pyo.Expression(expr=d.tes_value * m.term_tes + d.bat_value * m.term_bat)
        m.obj = pyo.Objective(
            expr=w.energy * m.energy + w.demand * m.demand + w.co2_inr_per_kg * m.co2
            + m.penalty + m.slack + m.terminal,
            sense=pyo.minimize)
        return m

    def _soc_limits(self, m: pyo.ConcreteModel, name: str, lo: float, hi: float) -> None:
        """Soft SOC limits on state ``m.<name>`` after each step.

        ``lo + soc_margin <= soc <= hi - soc_margin``, relaxed by a band slack (up to
        ``soc_margin``, cheap) and a hard slack (expensive). Creates ``<name>_lb``/``_lh``
        (lower band/hard) and ``<name>_ub``/``_uh`` (upper).
        """
        mg = self.soc_margin
        state = getattr(m, name)
        for suffix in ("lb", "ub"):
            setattr(m, f"{name}_{suffix}",
                    pyo.Var(m.I, domain=pyo.NonNegativeReals, bounds=(0.0, mg)))
        for suffix in ("lh", "uh"):
            setattr(m, f"{name}_{suffix}", pyo.Var(m.I, domain=pyo.NonNegativeReals))
        lb, lh = getattr(m, f"{name}_lb"), getattr(m, f"{name}_lh")
        ub, uh = getattr(m, f"{name}_ub"), getattr(m, f"{name}_uh")
        setattr(m, f"{name}_min", pyo.Constraint(
            m.I, rule=lambda _m, i: state[i + 1] >= lo + mg - lb[i] - lh[i]))
        setattr(m, f"{name}_max", pyo.Constraint(
            m.I, rule=lambda _m, i: state[i + 1] <= hi - mg + ub[i] + uh[i]))

    # ---- solve ----------------------------------------------------------------------------------
    def solve(self, day: DayContext, x0: np.ndarray, start_step: int = 0) -> MilpResult:
        """Build and solve the MILP; return the plan with its predictions and statistics.

        Raises ``RuntimeError`` if HiGHS returns no feasible solution within the time limit
        (the slack variables make the model itself always feasible).
        """
        t0 = time.perf_counter()
        d = self._data(day, x0, int(start_step))
        if d.n == 0:
            result = self._empty_result(d)
            self.last_result = result
            return result
        m = self._build(d)
        t1 = time.perf_counter()
        opt = SolverFactory("highs")
        options: dict[str, object] = {
            "time_limit": max(self.time_limit_s - (t1 - t0), 1.0),
            "rel_gap": self.mip_gap,
            "load_solutions": False,
            "raise_exception_on_nonoptimal_result": False,
            "solver_options": dict(self.highs_options),
        }
        if self.threads is not None:
            options["threads"] = int(self.threads)
        res = opt.solve(m, **options)
        t2 = time.perf_counter()
        has_sol = res.solution_status in (SolutionStatus.optimal, SolutionStatus.feasible)
        result: MilpResult | None = None
        if has_sol:
            res.solution_loader.load_vars()
            result = self._extract(m, d, res, build_time_s=t1 - t0, solve_time_s=t2 - t1)
        if self.rescue_time_s > 0.0 and (
                result is None or (result.status != "optimal" and not result.slack_free)):
            rescued = self._rescue(m, d, opt, options, t1 - t0, t2 - t1, result)
            if rescued is not None:
                result = rescued
        if result is None:
            raise RuntimeError(
                f"HiGHS found no feasible plan (termination {res.termination_condition}, "
                f"status {res.solution_status}) within "
                f"{self.time_limit_s + self.rescue_time_s:.0f} s")
        self.last_result = result
        return result

    def _rescue(
        self, m: pyo.ConcreteModel, d: _Data, opt: object, options: dict[str, object],
        build_time_s: float, first_solve_s: float, first: MilpResult | None,
    ) -> MilpResult | None:
        """Continue a time-limited solve for ``rescue_time_s`` more seconds.

        The first incumbent (if any) is handed back to HiGHS as a starting solution, so the
        rescue can only improve on it. Returns the rescue result when it is better (lower
        objective, or slack-free where the first was not), else ``None``. Solve times add up.
        """
        hm = getattr(opt, "_solver_model", None)      # the persistent highspy.Highs instance
        if first is not None and hm is not None:
            with contextlib.suppress(Exception):   # a warm start is an optimisation only
                hm.setSolution(hm.getSolution())
        t0 = time.perf_counter()
        solve = opt.solve  # type: ignore[attr-defined]
        res = solve(m, **{**options, "time_limit": self.rescue_time_s})
        t1 = time.perf_counter()
        if res.solution_status not in (SolutionStatus.optimal, SolutionStatus.feasible):
            return None
        res.solution_loader.load_vars()
        second = self._extract(m, d, res, build_time_s=build_time_s,
                               solve_time_s=first_solve_s + (t1 - t0))
        second.rescued = True
        if first is not None:
            better = (second.slack_free and not first.slack_free) or (
                second.objective_inr < first.objective_inr - 1e-9)
            if not better:
                first.solve_time_s = second.solve_time_s
                # the model holds the rescue's values now; the first result is self-contained
                return first
        return second

    def _empty_result(self, d: _Data) -> MilpResult:
        x0 = d.x0
        return MilpResult(
            plan=np.zeros((0, D_U)), start_step=d.start, status="empty", termination="emptyModel",
            objective_inr=0.0, bound_inr=0.0, energy_inr=0.0,
            demand_inr=float(TariffModel(self.spec).demand_charge_per_day(
                max(float(x0[X["peak_grid_kw"]]), 0.0))),
            co2_kg=0.0, penalty_inr=0.0, slack_inr=0.0, terminal_inr=0.0, slacks={}, mip_gap=0.0,
            build_time_s=0.0, solve_time_s=0.0, terminal_soc=self.terminal_soc,
            terminal_value={"tes_inr_per_soc": d.tes_value, "bat_inr_per_soc": d.bat_value},
        )

    def _extract(
        self, m: pyo.ConcreteModel, d: _Data, res: object, *, build_time_s: float,
        solve_time_s: float,
    ) -> MilpResult:
        """Read the incumbent back into a physical plan [n, D_U] and predicted trajectories."""
        spec = self.spec
        n, n_lv = d.n, len(d.levels)

        def arr(var: pyo.Var, *shape: int) -> FloatArray:
            vals = [pyo.value(v, exception=False) for v in var.values()]
            out = np.array([0.0 if v is None else float(v) for v in vals], dtype=np.float64)
            return out.reshape(shape) if shape else out

        q = np.clip(arr(m.q, n, n_lv), 0.0, None)
        z = arr(m.z, n, n_lv)
        nu = np.rint(arr(m.nu, n, n_lv))
        q_tot = q.sum(axis=1)
        q_tot[q_tot < _ZERO_KW] = 0.0
        level = np.argmax(z, axis=1)
        levels = np.asarray(d.levels)
        t_chws = np.where(q_tot > 0.0, levels[level], levels.max())
        p_bat = np.clip(arr(m.p_ch, n) - arr(m.p_dis, n), -spec.battery.p_max_kw,
                        spec.battery.p_max_kw)
        p_bat[np.abs(p_bat) < _ZERO_KW] = 0.0
        run = np.clip(arr(m.run, n, len(MACHINE_IDS)), 0.0, 1.0) * d.allowed
        run[run < _ZERO_FRAC] = 0.0

        plan = np.zeros((n, D_U), dtype=np.float64)
        plan[:, A["q_ch_kw"]] = q_tot
        plan[:, A["t_chws_c"]] = t_chws
        plan[:, A["p_bat_kw"]] = p_bat
        for j, name in enumerate(RUN_ACTIONS):
            plan[:, A[name]] = run[:, j]

        rates = np.asarray(self.params.machine("rate"))
        prod = d.x0[[X[s] for s in PROD_STATES]][None, :] + np.vstack(
            [np.zeros((1, len(MACHINE_IDS))), np.cumsum(run * rates * d.dt_h, axis=0)])
        predicted = {
            "tes_soc": arr(m.tes, n + 1),
            "bat_soc": arr(m.bat, n + 1),
            "prod": prod,
            "p_grid_kw": arr(m.grid, n),
            "p_chiller_kw": arr(m.pc, n, n_lv).sum(axis=1),
            "p_aux_kw": self.params.aux_kw_per_on * nu.sum(axis=1),
            "n_on": nu.sum(axis=1),
            "pv_used_kw": arr(m.pv, n),
            "q_unmet_kw": arr(m.unmet, n),
            "t_chws_level": level.astype(np.float64),
        }
        objective = float(pyo.value(m.obj))
        bound = getattr(res, "objective_bound", None)
        bound_f = float(bound) if bound is not None and math.isfinite(float(bound)) else math.nan
        gap = (abs(objective - bound_f) / max(abs(objective), 1e-9)
               if math.isfinite(bound_f) else math.nan)
        slacks = {
            "tes_soc": float(np.max(arr(m.tes_lb, n) + arr(m.tes_lh, n)
                                    + arr(m.tes_ub, n) + arr(m.tes_uh, n))),
            "bat_soc": float(np.max(arr(m.bat_lb, n) + arr(m.bat_lh, n)
                                    + arr(m.bat_ub, n) + arr(m.bat_uh, n))),
            "grid_kw": float(np.max(arr(m.sg_band, n) + arr(m.sg_hard, n))),
            "unmet_kw": float(np.max(arr(m.unmet, n))),
            "quota_units": float(np.max(arr(m.qb_band, 3) + arr(m.qb_hard, 3))),
            "terminal_soc": float(max(pyo.value(m.term_tes), pyo.value(m.term_bat))),
        }
        term = getattr(res, "termination_condition", None)
        status = "optimal" if getattr(term, "name", "") == "convergenceCriteriaSatisfied" \
            else "feasible"
        return MilpResult(
            plan=plan,
            start_step=d.start,
            status=status,
            termination=str(getattr(term, "name", term)),
            objective_inr=objective,
            bound_inr=bound_f,
            energy_inr=float(pyo.value(m.energy)),
            demand_inr=float(pyo.value(m.demand)),
            co2_kg=float(pyo.value(m.co2)),
            penalty_inr=float(pyo.value(m.penalty)),
            slack_inr=float(pyo.value(m.slack)),
            terminal_inr=float(pyo.value(m.terminal)),
            slacks=slacks,
            mip_gap=gap,
            terminal_soc=self.terminal_soc,
            terminal_value={"tes_inr_per_soc": d.tes_value, "bat_inr_per_soc": d.bat_value},
            build_time_s=build_time_s,
            solve_time_s=solve_time_s,
            predicted=predicted,
        )


# ---- reference re-simulation (the twin's equations, numpy) --------------------------------------
@dataclass
class PlanSimulation:
    """A plan re-simulated with the twin's exact (nonlinear) equations.

    Arrays over the simulated steps have length ``n = T - start_step``; ``states`` is
    [n + 1, D_X] (before ``start_step`` .. after ``T - 1``). ``margins`` are raw margins in
    physical units (``g <= 0`` satisfied) named after the twin's required constraints;
    ``production_quota`` is ``quota - units made`` at the deadline step and 0 elsewhere.
    """

    start_step: int
    states: FloatArray
    outputs: dict[str, FloatArray]
    margins: dict[str, FloatArray]
    energy_inr: float      # energy charge over the simulated steps, INR
    demand_inr: float      # demand charge on max(x0 peak, simulated peak), INR
    co2_kg: float
    active: dict[str, NDArray[np.bool_]] = field(default_factory=dict)  # terminal-step masks

    @property
    def total_inr(self) -> float:
        """Tariff bill (energy plus demand charge) of the simulated steps, INR.

        Not storage-neutral; see `storage_adjusted_inr` for day-cost comparisons.
        """
        return self.energy_inr + self.demand_inr

    def storage_delta(
        self, tes_ref: float | None = None, bat_ref: float | None = None
    ) -> tuple[float, float]:
        """SOC drawn from tank and battery over the run: ``ref - end SOC``, fraction.

        ``ref`` defaults to the start SOC (``states[0]``); positive means storage was drained.
        """
        tes0 = float(self.states[0, X["tes_soc"]]) if tes_ref is None else float(tes_ref)
        bat0 = float(self.states[0, X["bat_soc"]]) if bat_ref is None else float(bat_ref)
        return (tes0 - float(self.states[-1, X["tes_soc"]]),
                bat0 - float(self.states[-1, X["bat_soc"]]))

    def storage_adjusted_inr(
        self,
        values: tuple[float, float],
        tes_ref: float | None = None,
        bat_ref: float | None = None,
    ) -> float:
        """Storage-neutral day cost: the bill plus the drawn SOC valued at ``values``, INR.

        ``values`` are INR per SOC fraction (tank, battery), normally `storage_values` of the
        day. A drawn-down store is charged its refill cost and a surplus is credited at the
        same price, so plans that end with different SOCs are compared fairly. Day-cost
        comparisons between controllers (B1, B2, VeriTwin; experiment X2) must use this, with
        the same ``values`` and references for every controller.
        """
        d_tes, d_bat = self.storage_delta(tes_ref, bat_ref)
        return self.total_inr + float(values[0]) * d_tes + float(values[1]) * d_bat

    def worst(self) -> dict[str, float]:
        """Largest raw margin per constraint over its active steps (> 0 means violated)."""
        out: dict[str, float] = {}
        for k, v in self.margins.items():
            vals = v[self.active[k]] if k in self.active else v
            out[k] = float(vals.max()) if vals.size else -math.inf
        return out

    def violations(self, tol: float = 1e-6) -> dict[str, float]:
        """Constraints whose largest raw margin exceeds ``tol`` (physical units)."""
        return {k: v for k, v in self.worst().items() if v > tol}

    def feasible(self, tol: float = 1e-6) -> bool:
        return not self.violations(tol)


def simulate_plan(
    spec: PlantSpec,
    day: DayContext,
    plan: np.ndarray,
    x0: np.ndarray,
    start_step: int = 0,
    *,
    params: TwinParams | None = None,
    use_actual: bool = False,
) -> PlanSimulation:
    """Simulate ``plan`` [T - start_step, D_U] from state ``x0`` with the twin's equations.

    Follows ``veritwin.twin.model`` step by step (machines, cooling load, EIR chillers with
    ceil staging and the cycling penalty, lumped tank with rate and fill limits, battery with
    efficiencies behind the plant's zero-export interlock ``p_bat = max(cmd, -max(p_load -
    pv_avail, 0))``, PV self-consumption without export, grid, running peak) and the margins of
    the twin's constraint set (``tes_charge_temp`` included, on the exact tank SOC). Context is
    ``day.frame`` (or ``day.actual`` with ``use_actual``). A full-day plan [T, D_U] is also
    accepted; its first ``start_step`` rows are ignored.
    """
    p = TwinParams.from_spec(spec) if params is None else params
    ch, st, bat = spec.chillers, spec.storage, spec.battery
    T, dt = spec.time.horizon_steps, spec.time.dt_h
    u = np.asarray(plan, dtype=np.float64)
    if u.ndim != 2 or u.shape[1] != D_U:
        raise ValueError(f"plan must be [n, {D_U}], got {u.shape}")
    if u.shape[0] == T and start_step > 0:
        u = u[start_step:]
    n = T - start_step
    if u.shape[0] != n:
        raise ValueError(f"plan has {u.shape[0]} rows, expected {n}")
    x0 = np.asarray(x0, dtype=np.float64).reshape(D_X)
    ctx = _context_frame(day, use_actual)
    col = {name: ctx[name].to_numpy(dtype=np.float64)[start_step:] for name in C}

    runs_cmd = u[:, [A[a] for a in RUN_ACTIONS]]
    runs = np.clip(runs_cmd, 0.0, 1.0)
    p_run, p_idle = np.asarray(p.machine("p_run")), np.asarray(p.machine("p_idle"))
    heat = np.minimum(np.asarray(p.machine("heat_frac")), 1.0)
    rate = np.asarray(p.machine("rate"))
    p_m = p_idle + (p_run - p_idle) * runs                               # [n, 3] kW
    q_load = col["space_cooling_kw"] * p.space_cooling_scale + (heat * p_m).sum(axis=1)

    t_chws = np.clip(u[:, A["t_chws_c"]], ch.t_chws_min_c, ch.t_chws_max_c)
    chp = chiller_plant_power(p, ch.count, u[:, A["q_ch_kw"]], t_chws, col["t_wb_c"])
    q_ch = chp["q_ch_kw"]

    # tank (sequential: fill clamps)
    cap_tes, gain = p.tes_capacity_kwh, p.tes_gain_kw
    soc = np.empty(n + 1)
    soc[0] = x0[X["tes_soc"]]
    unmet, spill, q_tes = np.zeros(n), np.zeros(n), np.zeros(n)
    q_req = q_ch - q_load
    for i in range(n):
        rate_kw = min(max(q_req[i], -p.tes_max_discharge_kw), p.tes_max_charge_kw)
        s_flow = soc[i] + rate_kw * dt / cap_tes
        under, over = max(-s_flow, 0.0), max(s_flow - 1.0, 0.0)
        unmet[i] = max(-q_req[i] - p.tes_max_discharge_kw, 0.0) + under * cap_tes / dt
        spill[i] = max(q_req[i] - p.tes_max_charge_kw, 0.0) + over * cap_tes / dt
        q_tes[i] = rate_kw + (under - over) * cap_tes / dt
        soc[i + 1] = min(max(min(max(s_flow, 0.0), 1.0) - gain * dt / cap_tes, 0.0), 1.0)

    # electric load without the battery, and the zero-export interlock (as the twin and plant)
    p_load = (col["base_load_kw"] + p.base_load_bias_kw + p_m.sum(axis=1)
              + chp["p_chiller_kw"] + chp["p_aux_kw"])
    pv_avail = col["pv_avail_kw"] * p.pv_scale
    room = np.maximum(p_load - pv_avail, 0.0)
    p_bat_cmd = np.clip(u[:, A["p_bat_kw"]], -bat.p_max_kw, bat.p_max_kw)
    p_bat = np.maximum(p_bat_cmd, -room)

    # battery (no SOC clamps: the limits are constraints)
    eff_ch, eff_dis = min(p.bat_eff_ch, 1.0), min(p.bat_eff_dis, 1.0)
    d_bat = np.where(p_bat >= 0.0, eff_ch * p_bat, p_bat / eff_dis) * dt / p.bat_capacity_kwh
    bat_soc = x0[X["bat_soc"]] + np.concatenate([[0.0], np.cumsum(d_bat)])

    # electric balance
    p_site = p_load + p_bat
    pv_used = np.clip(np.minimum(pv_avail, p_site), 0.0, None)
    p_grid = np.clip(p_site - pv_used, 0.0, None)
    peak = np.maximum.accumulate(np.concatenate([[max(x0[X["peak_grid_kw"]], 0.0)], p_grid]))
    cost = p_grid * dt * col["price_inr_per_kwh"]
    co2 = p_grid * dt * col["co2_kg_per_kwh"]

    prod = x0[[X[s] for s in PROD_STATES]][None, :] + np.vstack(
        [np.zeros((1, 3)), np.cumsum(rate * runs * dt, axis=0)])
    states = np.zeros((n + 1, D_X))
    states[:, X["tes_soc"]] = soc
    states[:, X["bat_soc"]] = bat_soc
    for j, s in enumerate(PROD_STATES):
        states[:, X[s]] = prod[:, j]
    states[:, X["q_ch_prev_kw"]] = np.concatenate([[x0[X["q_ch_prev_kw"]]], q_ch])
    states[:, X["peak_grid_kw"]] = peak

    # raw margins (physical units)
    d_t = st.t_discharged_c - st.t_charged_c
    q_ref = max(st.max_charge_kw_th, 1e-9)
    allowed = np.stack([np.asarray(day.allowed_steps[m], dtype=bool)[start_step:]
                        for m in MACHINE_IDS], axis=1).astype(np.float64)
    quota_g = np.full(n, -math.inf)
    for j, mid in enumerate(MACHINE_IDS):
        k = int(day.deadline_step[mid]) - 1 - start_step
        if 0 <= k < n:
            quota_g[k] = max(quota_g[k], float(day.quotas[mid]) - prod[k + 1, j])
    quota_active = np.isfinite(quota_g)
    quota_g[~quota_active] = 0.0
    margins = {
        "tes_soc_min": st.soc_min - soc[1:],
        "tes_soc_max": soc[1:] - st.soc_max,
        "tes_charge_temp": np.minimum(
            t_chws - np.minimum(st.t_discharged_c - soc[1:] * d_t,
                                st.t_discharged_c - q_tes * d_t / (TES_PORT_FLOW_MARGIN * q_ref)),
            (q_tes - TES_CHARGE_DEADBAND_KW) * d_t / q_ref),
        "bat_soc_min": bat.soc_min - bat_soc[1:],
        "bat_soc_max": bat_soc[1:] - bat.soc_max,
        "cooling_unmet": unmet,
        "chiller_capacity": u[:, A["q_ch_kw"]] - np.minimum(ch.count * chp["cap_unit_kw"],
                                                            ch.total_capacity_kw_th),
        "chiller_min_plr": np.minimum(q_ch - MIN_PLR_DEADBAND_KW,
                                      p.min_plr * chp["cap_unit_kw"] - q_ch),
        "chiller_ramp": np.abs(q_ch - states[:-1, X["q_ch_prev_kw"]]) - ch.ramp_kw_th_per_step,
        "t_chws_bounds": np.maximum(ch.t_chws_min_c - u[:, A["t_chws_c"]],
                                    u[:, A["t_chws_c"]] - ch.t_chws_max_c),
        "bat_power_limit": np.abs(u[:, A["p_bat_kw"]]) - bat.p_max_kw,
        "grid_import_limit": p_grid - spec.grid.import_limit_kw,
        "run_bounds": np.maximum(-runs_cmd, runs_cmd - 1.0).max(axis=1),
        "machine_window": (runs_cmd - allowed).max(axis=1),
        "production_quota": quota_g,
    }
    outputs = {
        "p_grid_kw": p_grid, "p_chiller_kw": chp["p_chiller_kw"], "p_aux_kw": chp["p_aux_kw"],
        "q_load_kw": q_load, "q_tes_kw": q_tes, "q_unmet_kw": unmet, "q_spill_kw": spill,
        "pv_used_kw": pv_used, "cost_inr": cost, "co2_kg": co2, "q_ch_kw": q_ch,
        "n_chillers_on": chp["n_on"], "plr": chp["plr"], "cap_unit_kw": chp["cap_unit_kw"],
        "p_machines_kw": p_m.sum(axis=1), "p_site_kw": p_site, "p_load_kw": p_load,
        "p_bat_kw": p_bat, "pv_avail_kw": pv_avail, "t_chws_c": t_chws,
    }
    demand = float(TariffModel(spec).demand_charge_per_day(float(peak[-1])))
    return PlanSimulation(
        start_step=int(start_step), states=states, outputs=outputs, margins=margins,
        energy_inr=float(cost.sum()), demand_inr=demand, co2_kg=float(co2.sum()),
        active={"production_quota": quota_active},
    )
