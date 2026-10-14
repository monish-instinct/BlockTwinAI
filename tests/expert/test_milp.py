"""Tests for the expert MILP planner (B2): feasibility, limits, measured starts, cost agreement."""

from __future__ import annotations

import math

import numpy as np
import pytest

from veritwin.context.scenarios import make_day
from veritwin.context.tariff import TariffModel
from veritwin.expert.milp import (
    MilpPlanner,
    MilpResult,
    MilpWeights,
    chiller_plant_power,
    default_t_chws_levels,
    simulate_plan,
    storage_values,
    unit_capacity_and_full_power,
)
from veritwin.interfaces import Controller
from veritwin.plant.chiller import ChillerUnit
from veritwin.schema import D_U, D_X, MACHINE_IDS, PROD_STATES, RUN_ACTIONS, A, X
from veritwin.spec import load_spec
from veritwin.twin.params import TwinParams

TIME_LIMIT_S = 30.0
DATE = "2025-04-15"
# Tangent planes underestimate compressor power by < 0.1 kW per unit; allow 0.5 kW on p_grid
# and 0.1 % on the bill.
P_GRID_TOL_KW = 0.5
COST_TOL_FRAC = 1e-3


@pytest.fixture(scope="module")
def spec():
    return load_spec()


@pytest.fixture(scope="module")
def day(spec):
    return make_day(spec, DATE, seed=3)


def start_state(spec) -> np.ndarray:
    x0 = np.zeros(D_X)
    x0[X["tes_soc"]] = spec.storage.soc_initial
    x0[X["bat_soc"]] = spec.battery.soc_initial
    return x0


@pytest.fixture(scope="module")
def solved(spec, day):
    planner = MilpPlanner(spec, time_limit_s=TIME_LIMIT_S)
    x0 = start_state(spec)
    plan = planner.plan(day, x0)
    result = planner.last_result
    assert result is not None
    sim = simulate_plan(spec, day, plan, x0)
    return planner, x0, plan, result, sim


# ---- solving ------------------------------------------------------------------------------------
def test_controller_protocol(spec):
    assert isinstance(MilpPlanner(spec), Controller)


def test_solves_synthetic_day_within_time_limit(solved):
    _, _, plan, result, _ = solved
    assert isinstance(result, MilpResult)
    assert plan.shape == (96, D_U)
    assert np.all(np.isfinite(plan))
    assert result.status in ("optimal", "feasible")
    assert result.build_time_s + result.solve_time_s <= TIME_LIMIT_S + 5.0
    assert result.slack_free, result.slacks
    assert result.terminal_inr >= -1e-9
    assert result.terminal_soc == "spec"
    assert set(result.terminal_value) == {"tes_inr_per_soc", "bat_inr_per_soc"}
    assert math.isfinite(result.mip_gap) and result.mip_gap <= 0.011


def test_plan_within_action_bounds_and_windows(spec, day, solved):
    _, _, plan, _, _ = solved
    ch, bat = spec.chillers, spec.battery
    q = plan[:, A["q_ch_kw"]]
    assert q.min() >= 0.0 and q.max() <= ch.total_capacity_kw_th
    t = plan[:, A["t_chws_c"]]
    assert np.all((t >= ch.t_chws_min_c) & (t <= ch.t_chws_max_c))
    assert set(np.round(t, 6)) <= set(np.round(default_t_chws_levels(spec), 6))
    assert np.abs(plan[:, A["p_bat_kw"]]).max() <= bat.p_max_kw + 1e-9
    for j, mid in enumerate(MACHINE_IDS):
        run = plan[:, A[RUN_ACTIONS[j]]]
        assert run.min() >= 0.0 and run.max() <= 1.0
        assert np.all(run[~day.allowed_steps[mid]] == 0.0)


def test_quotas_met_by_deadline(spec, day, solved):
    planner, _, _, _, sim = solved
    for j, mid in enumerate(MACHINE_IDS):
        d = day.deadline_step[mid]
        made = sim.states[d, X[PROD_STATES[j]]]       # state after step d - 1
        assert made >= day.quotas[mid] * (1.0 + planner.quota_margin_frac) - 1e-4


def test_soc_and_grid_limits(spec, solved):
    _, _, _, result, sim = solved
    st, bat = spec.storage, spec.battery
    tes, soc_b = sim.states[1:, X["tes_soc"]], sim.states[1:, X["bat_soc"]]
    assert tes.min() >= st.soc_min and tes.max() <= st.soc_max
    assert soc_b.min() >= bat.soc_min and soc_b.max() <= bat.soc_max
    assert sim.outputs["p_grid_kw"].max() <= spec.grid.import_limit_kw
    # the MILP's own SOC prediction is exact (the tank and battery models are linear)
    np.testing.assert_allclose(result.predicted["tes_soc"], sim.states[:, X["tes_soc"]],
                               atol=1e-6)
    np.testing.assert_allclose(result.predicted["bat_soc"], sim.states[:, X["bat_soc"]],
                               atol=1e-6)


def test_ramp_limit(spec, solved):
    _, x0, plan, _, _ = solved
    q = np.concatenate([[x0[X["q_ch_prev_kw"]]], plan[:, A["q_ch_kw"]]])
    assert np.abs(np.diff(q)).max() <= spec.chillers.ramp_kw_th_per_step


def test_min_part_load_with_integer_chiller_count(spec, day, solved):
    planner, _, plan, result, sim = solved
    q = plan[:, A["q_ch_kw"]]
    cap, _ = unit_capacity_and_full_power(planner.params, plan[:, A["t_chws_c"]],
                                          day.frame["t_wb_c"].to_numpy())
    n_on = result.predicted["n_on"]
    assert np.all(n_on == np.round(n_on)) and n_on.min() >= 0 and n_on.max() <= 2
    on = q > 0.0
    assert on.any() and (~on).any()
    # the MILP's integer count is the twin's ceil staging, and every running unit is loaded
    # at or above min_plr (no cycling)
    np.testing.assert_array_equal(n_on, sim.outputs["n_chillers_on"])
    plr = q[on] / (n_on[on] * cap[on])
    assert plr.min() >= spec.chillers.min_plr
    assert np.all(n_on[~on] == 0)
    assert sim.worst()["chiller_min_plr"] <= 0.0


def test_reference_simulation_feasible(solved):
    *_, sim = solved
    assert sim.feasible(), sim.violations()


def test_cost_matches_tariff_model(spec, day, solved):
    """The tariff bill of the re-simulated plan equals the MILP's tariff objective."""
    _, _, _, result, sim = solved
    bill = TariffModel(spec).day_cost(sim.outputs["p_grid_kw"], day.frame.index)
    assert bill["total_inr"] == pytest.approx(sim.total_inr, rel=1e-12)
    assert np.abs(sim.outputs["p_grid_kw"] - result.predicted["p_grid_kw"]).max() < P_GRID_TOL_KW
    assert bill["energy_inr"] == pytest.approx(result.energy_inr, rel=COST_TOL_FRAC)
    assert bill["demand_inr"] == pytest.approx(result.demand_inr, rel=COST_TOL_FRAC)
    assert bill["total_inr"] == pytest.approx(result.tariff_inr, rel=COST_TOL_FRAC)
    # the tangent planes can only underestimate compressor power
    assert bill["total_inr"] >= result.tariff_inr - 1e-6
    # the objective is the bill plus small tie-breakers
    assert result.objective_inr == pytest.approx(
        result.tariff_inr + result.penalty_inr + result.slack_inr + result.terminal_inr, rel=1e-9)
    assert result.penalty_inr < 0.01 * result.tariff_inr


def terminal_shortfall(spec, result: MilpResult) -> tuple[float, float]:
    """End-of-day SOC shortfall of tank and battery below their spec targets, fraction."""
    tes = max(spec.storage.soc_initial - result.predicted["tes_soc"][-1], 0.0)
    bat = max(spec.battery.soc_initial - result.predicted["bat_soc"][-1], 0.0)
    return tes, bat


def test_end_of_day_shortfall_valued_at_refill_cost(spec, solved):
    """Default: a shortfall is priced at its refill cost, once, and is not a slack."""
    _, _, _, result, _ = solved
    tes, bat = terminal_shortfall(spec, result)
    v = result.terminal_value
    assert result.terminal_inr == pytest.approx(
        v["tes_inr_per_soc"] * tes + v["bat_inr_per_soc"] * bat, rel=1e-6, abs=1e-6)
    assert result.slacks["terminal_soc"] == pytest.approx(max(tes, bat), abs=1e-6)


def test_refill_values_are_energy_prices(spec, day):
    """Refill value: capacity / COP (tank) or / eff_ch (battery) at the day's cheapest price."""
    planner = MilpPlanner(spec)
    d = planner._data(day, start_state(spec), 0)
    p = planner.params
    p_min = float(day.frame["price_inr_per_kwh"].min())
    assert d.bat_value == pytest.approx(p.bat_capacity_kwh / p.bat_eff_ch * p_min)
    cop = p.tes_capacity_kwh * p_min / d.tes_value
    assert 2.0 < cop < 8.0                                      # a chiller plant's COP
    # far below the old near-hard price (2e4 INR per SOC fraction)
    assert max(d.tes_value, d.bat_value) < 0.25 * 2.0e4
    firm = MilpPlanner(spec, terminal_value="firm")._data(day, start_state(spec), 0)
    assert firm.tes_value == firm.bat_value == pytest.approx(2.0e4)
    fixed = MilpPlanner(spec, terminal_value=123.0)._data(day, start_state(spec), 0)
    assert fixed.tes_value == fixed.bat_value == 123.0


def test_firm_end_of_day_storage_target(spec, day):
    planner = MilpPlanner(spec, time_limit_s=TIME_LIMIT_S, terminal_value="firm")
    planner.plan(day, start_state(spec))
    result = planner.last_result
    assert result.predicted["tes_soc"][-1] >= spec.storage.soc_initial - 1e-6
    assert result.predicted["bat_soc"][-1] >= spec.battery.soc_initial - 1e-6
    assert result.slack_free and result.terminal_inr == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("terminal_value", ["firm", "refill"])
def test_unreachable_terminal_target_is_counted_once_and_not_a_slack(spec, day, terminal_value):
    """Regression: the terminal shortfall was also folded into slack_inr (counted twice)."""
    planner = MilpPlanner(spec, time_limit_s=TIME_LIMIT_S, terminal_value=terminal_value)
    s = 94
    x = start_state(spec)
    x[X["tes_soc"]] = 0.30                            # 2 steps cannot recharge 0.2 of the tank
    for j, mid in enumerate(MACHINE_IDS):
        x[X[PROD_STATES[j]]] = 2.0 * day.quotas[mid]  # quotas already met
    plan = planner.plan(day, x, start_step=s)
    res = planner.last_result
    tes, bat = terminal_shortfall(spec, res)
    assert tes > 0.1
    assert res.slack_free and res.slack_inr == pytest.approx(0.0, abs=1e-6), res.slacks
    v = res.terminal_value
    assert res.terminal_inr == pytest.approx(
        v["tes_inr_per_soc"] * tes + v["bat_inr_per_soc"] * bat, rel=1e-6)
    assert res.objective_inr == pytest.approx(
        res.tariff_inr + res.penalty_inr + res.terminal_inr, rel=1e-9)
    assert simulate_plan(spec, day, plan, x, start_step=s).feasible()


def test_storage_values_match_planner_refill_values(spec, day):
    """The controller-independent refill prices are the default planner's terminal prices."""
    d = MilpPlanner(spec)._data(day, start_state(spec), 0)
    assert storage_values(spec, day) == pytest.approx((d.tes_value, d.bat_value), rel=1e-12)
    actual = MilpPlanner(spec, use_actual=True)._data(day, start_state(spec), 0)
    assert storage_values(spec, day, use_actual=True) == pytest.approx(
        (actual.tes_value, actual.bat_value), rel=1e-12)


def test_storage_adjusted_cost_arithmetic(spec, day, solved):
    """Drawn SOC is charged at the given prices, a surplus credited; refs default to start."""
    _, x0, _, _, sim = solved
    d_tes, d_bat = sim.storage_delta()
    assert d_tes == pytest.approx(x0[X["tes_soc"]] - sim.states[-1, X["tes_soc"]])
    assert d_bat == pytest.approx(x0[X["bat_soc"]] - sim.states[-1, X["bat_soc"]])
    assert sim.storage_adjusted_inr((0.0, 0.0)) == pytest.approx(sim.total_inr)
    assert sim.storage_adjusted_inr((100.0, 10.0)) == pytest.approx(
        sim.total_inr + 100.0 * d_tes + 10.0 * d_bat)
    end_tes = float(sim.states[-1, X["tes_soc"]])
    assert sim.storage_adjusted_inr((100.0, 0.0), tes_ref=end_tes - 0.1) == pytest.approx(
        sim.total_inr - 10.0)                           # 0.1 surplus credited


def test_default_bill_is_compared_storage_neutrally(spec, day, solved):
    """Regression: the default ('refill') plan drains storage, so its raw bill flatters B2.

    The storage-adjusted cost of the re-simulated plan equals the MILP's ``adjusted_inr`` and
    is no better than a storage-neutral ('firm') plan by more than the MIP gap, while the raw
    bills differ by about the refill value of the drained storage.
    """
    _, x0, _, result, sim = solved
    values = storage_values(spec, day)
    assert result.adjusted_inr == pytest.approx(result.tariff_inr + result.terminal_inr)
    d_tes, d_bat = sim.storage_delta()
    assert max(d_tes, d_bat) > 0.05                     # the default plan does drain storage
    adjusted = sim.storage_adjusted_inr(values)
    # start SOC is the spec target and the plan ends below it: the two valuations agree
    assert adjusted == pytest.approx(result.adjusted_inr, rel=COST_TOL_FRAC)
    assert adjusted > sim.total_inr

    firm = MilpPlanner(spec, time_limit_s=TIME_LIMIT_S, terminal_value="firm")
    firm_sim = simulate_plan(spec, day, firm.plan(day, x0), x0)
    firm_adjusted = firm_sim.storage_adjusted_inr(values)
    assert firm_adjusted <= firm_sim.total_inr + 1e-6   # it ends at or above its start
    # raw bills: 'refill' looks cheaper by (roughly) its drained storage
    assert sim.total_inr < firm_sim.total_inr
    # storage-neutral: the advantage is at most the solver's gap tolerance
    assert adjusted <= firm_adjusted * (1.0 + 0.011)
    assert abs(adjusted - firm_adjusted) < 0.5 * (firm_sim.total_inr - sim.total_inr)


def test_no_terminal_target(spec, day):
    planner = MilpPlanner(spec, time_limit_s=TIME_LIMIT_S, terminal_soc=None)
    planner.plan(day, start_state(spec))
    res = planner.last_result
    assert res.terminal_soc is None and res.terminal_inr == 0.0 and res.slack_free


# ---- measured start, frames, robustness ---------------------------------------------------------
def test_start_step_from_measured_state(spec, day, solved):
    planner, _, _, _, sim = solved
    s = 40                                            # 10:00
    x = sim.states[s].copy()
    x[X["tes_soc"]] = 0.35                            # the plant drifted from the plan
    x[X["bat_soc"]] = 0.30
    x[X["prod_m1"]] -= 40.0                           # behind schedule on m1
    x[X["q_ch_prev_kw"]] = 300.0
    x[X["peak_grid_kw"]] = 400.0                      # a peak already set this morning
    plan = planner.plan(day, x, start_step=s)
    result = planner.last_result
    assert plan.shape == (96 - s, D_U)
    assert result.start_step == s and result.slack_free, result.slacks
    sim2 = simulate_plan(spec, day, plan, x, start_step=s)
    assert sim2.feasible(), sim2.violations()
    # continuity with the measured state
    assert result.predicted["tes_soc"][0] == pytest.approx(0.35)
    assert result.predicted["bat_soc"][0] == pytest.approx(0.30)
    assert abs(plan[0, A["q_ch_kw"]] - 300.0) <= spec.chillers.ramp_kw_th_per_step
    # quotas count what was already made
    for j, mid in enumerate(MACHINE_IDS):
        made = sim2.states[day.deadline_step[mid] - s, X[PROD_STATES[j]]]
        assert made >= day.quotas[mid] - 1e-4
    # the demand charge covers the morning's peak; the remaining plan does not exceed it
    assert result.demand_inr >= TariffModel(spec).demand_charge_per_day(400.0) - 1e-6
    assert result.predicted["p_grid_kw"].max() <= 400.0 + 1e-6
    # a full-day array is accepted by the simulator too
    full = np.vstack([np.zeros((s, D_U)), plan])
    sim3 = simulate_plan(spec, day, full, x, start_step=s)
    np.testing.assert_allclose(sim3.states, sim2.states)


def test_use_actual_switches_the_frame(spec):
    day = make_day(spec, DATE, seed=11, forecast_noise=True)
    assert not np.allclose(day.frame["pv_avail_kw"], day.actual["pv_avail_kw"])
    x0 = start_state(spec)
    forecast = MilpPlanner(spec, time_limit_s=TIME_LIMIT_S)
    actual = MilpPlanner(spec, time_limit_s=TIME_LIMIT_S, use_actual=True)
    d_f, d_a = forecast._data(day, x0, 0), actual._data(day, x0, 0)
    np.testing.assert_allclose(d_f.pv_kw, day.frame["pv_avail_kw"].clip(lower=0.0))
    np.testing.assert_allclose(d_a.pv_kw, day.actual["pv_avail_kw"].clip(lower=0.0))
    np.testing.assert_allclose(d_a.base_kw, day.actual["base_load_kw"].clip(lower=0.0))
    plan = actual.plan(day, x0)
    res = actual.last_result
    on_actual = simulate_plan(spec, day, plan, x0, use_actual=True)
    on_frame = simulate_plan(spec, day, plan, x0)
    gap_actual = np.abs(on_actual.outputs["p_grid_kw"] - res.predicted["p_grid_kw"]).max()
    gap_frame = np.abs(on_frame.outputs["p_grid_kw"] - res.predicted["p_grid_kw"]).max()
    assert gap_actual < P_GRID_TOL_KW < gap_frame
    assert on_actual.feasible(), on_actual.violations()


def test_chiller_command_capped_at_rating_on_cool_heavy_day(spec, day):
    """At 9 degC supply and a cool condenser a unit exceeds its rating; the command may not."""
    from dataclasses import replace

    frame = day.frame.copy()
    frame["t_wb_c"] = 20.0                             # cap_ft(9, 24) > 1: ~385 kW_th per unit
    frame["space_cooling_kw"] = 560.0                  # with machine heat: > 700 kW_th by day
    hot = replace(day, frame=frame, actual=frame)
    planner = MilpPlanner(spec, time_limit_s=TIME_LIMIT_S)
    x0 = start_state(spec)
    x0[X["tes_soc"]] = 0.9
    plan = planner.plan(hot, x0)
    cap, _ = unit_capacity_and_full_power(planner.params, 9.0, 20.0)
    assert 2 * float(cap) > spec.chillers.total_capacity_kw_th
    q = plan[:, A["q_ch_kw"]]
    assert q.max() <= spec.chillers.total_capacity_kw_th + 1e-9
    assert q.max() > 0.95 * spec.chillers.total_capacity_kw_th   # the cap binds
    sim = simulate_plan(spec, hot, plan, x0)
    assert sim.worst()["chiller_capacity"] <= 0.0
    assert planner.last_result.slack_free == sim.feasible()


def test_infeasible_measured_state_still_returns_a_plan(spec, day):
    planner = MilpPlanner(spec, time_limit_s=TIME_LIMIT_S)
    x = start_state(spec)
    x[X["tes_soc"]] = 0.05                            # far below soc_min
    s = 80                                            # 20:00: too late for the quotas
    plan = planner.plan(day, x, start_step=s)
    res = planner.last_result
    assert plan.shape == (96 - s, D_U) and np.all(np.isfinite(plan))
    assert not res.slack_free
    assert res.slacks["tes_soc"] > 0.0 and res.slacks["quota_units"] > 0.0
    # it does what it can: chillers on to recover the tank, machines flat out until 22:00
    assert plan[:, A["q_ch_kw"]].max() > 0.0
    d = day.deadline_step["m1"] - s
    assert np.all(plan[:d, A["run_m1"]] > 0.99)


def test_start_at_horizon_returns_empty_plan(spec, day):
    planner = MilpPlanner(spec)
    plan = planner.plan(day, start_state(spec), start_step=96)
    assert plan.shape == (0, D_U)
    assert planner.last_result.status == "empty"


def test_input_validation(spec, day):
    with pytest.raises(ValueError):
        MilpPlanner(spec, time_limit_s=0.0)
    with pytest.raises(ValueError):
        MilpPlanner(spec, terminal_soc="tomorrow")
    with pytest.raises(ValueError):
        MilpPlanner(spec, terminal_value="hard")
    with pytest.raises(ValueError):
        MilpPlanner(spec, terminal_value=-1.0)
    with pytest.raises(ValueError):
        MilpWeights(energy=-1.0)
    planner = MilpPlanner(spec)
    with pytest.raises(ValueError):
        planner.plan(day, np.zeros(D_X - 1))
    with pytest.raises(ValueError):
        planner.plan(day, start_state(spec), start_step=97)


# ---- chiller model consistency ------------------------------------------------------------------
def test_chiller_power_matches_plant_unit(spec):
    """The MILP's exact power model agrees with module A's chiller for one running unit."""
    params = TwinParams.from_spec(spec)
    unit = ChillerUnit(spec.chillers)
    t_wb = np.array([18.0, 24.0, 27.0, 29.0])
    for t_chws in (6.0, 9.0):
        t = np.full_like(t_wb, t_chws)
        cap, _ = unit_capacity_and_full_power(params, t, t_wb)
        for frac in (0.15, 0.3, 0.6, 1.0):
            q = frac * cap
            out = chiller_plant_power(params, spec.chillers.count, q, t, t_wb)
            assert np.all(out["n_on"] == 1)
            ref = unit.compressor_power_kw(q, t, t_wb + spec.chillers.tower_approach_k)
            np.testing.assert_allclose(out["p_chiller_kw"], ref, rtol=1e-10)
        # two units share a load above one unit's capacity equally
        out = chiller_plant_power(params, 2, 1.5 * cap, t, t_wb)
        assert np.all(out["n_on"] == 2)
        ref = 2 * unit.compressor_power_kw(0.75 * cap, t, t_wb + spec.chillers.tower_approach_k)
        np.testing.assert_allclose(out["p_chiller_kw"], ref, rtol=1e-10)


# ---- the digital twin's verdict (module E) ------------------------------------------------------
def twin_verdict(spec, day, plan: np.ndarray, x: np.ndarray, start: int = 0) -> dict:
    """Constraint report of ``plan`` [T - start, D_U] in the torch twin (skips if absent)."""
    model = pytest.importorskip("veritwin.twin.model")
    torch = pytest.importorskip("torch")
    from veritwin.twin.constraints import constraint_report

    twin = model.TwinModel(spec)
    u = np.vstack([np.zeros((start, D_U)), plan])[None]
    ctx = torch.as_tensor(day.context_array("frame"), dtype=torch.float64)
    with torch.no_grad():
        if start == 0:
            res = twin.rollout(torch.as_tensor(u), torch.as_tensor(x), ctx, day)
        else:
            res = twin.rollout(torch.as_tensor(u), None, ctx, day, start=start,
                               x_start=torch.as_tensor(x))
    kwargs = {}
    if getattr(res, "active", None) is not None:
        kwargs["active"] = res.active
    rep = constraint_report(res.margins[0], res.constraint_names, **kwargs)
    rep["total_cost"] = float(res.total_cost[0])
    return rep


def test_twin_rates_plan_feasible(spec, day, solved):
    _, x0, plan, result, sim = solved
    rep = twin_verdict(spec, day, plan, x0)
    assert rep["feasible"], rep
    assert rep["total_cost"] == pytest.approx(sim.total_inr, rel=1e-9)
    assert rep["total_cost"] == pytest.approx(result.tariff_inr, rel=COST_TOL_FRAC)


@pytest.mark.slow
def test_twin_feasible_on_twenty_synthetic_days(spec):
    """Acceptance (GEN-b): the twin rates the MILP's plans feasible on >= 95 % of 20 days."""
    from veritwin.context.scenarios import make_days

    days = make_days(spec, "2025-03-01", 20, seed=2026)
    rng = np.random.default_rng(7)
    planner = MilpPlanner(spec, time_limit_s=TIME_LIMIT_S)
    ok = []
    for day in days:
        x0 = start_state(spec)
        x0[X["tes_soc"]] = rng.uniform(0.3, 0.8)
        x0[X["bat_soc"]] = rng.uniform(0.2, 0.8)
        plan = planner.plan(day, x0)
        ok.append(bool(twin_verdict(spec, day, plan, x0)["feasible"]))
    assert np.mean(ok) >= 0.95, ok


def twin_rollout(spec, day, plan: np.ndarray, x: np.ndarray):
    """Full-day torch-twin rollout of ``plan`` [T, D_U] from ``x`` (skips if absent)."""
    model = pytest.importorskip("veritwin.twin.model")
    torch = pytest.importorskip("torch")
    twin = model.TwinModel(spec)
    ctx = torch.as_tensor(day.context_array("frame"), dtype=torch.float64)
    with torch.no_grad():
        return twin.rollout(torch.as_tensor(plan[None]), torch.as_tensor(x), ctx, day)


def test_twin_constraint_constants_match():
    constraints = pytest.importorskip("veritwin.twin.constraints")
    from veritwin.expert import milp

    assert milp.TES_PORT_FLOW_MARGIN == constraints.TES_PORT_FLOW_MARGIN
    assert milp.TES_CHARGE_DEADBAND_KW == constraints.TES_CHARGE_DEADBAND_KW
    assert milp.MIN_PLR_DEADBAND_KW == constraints.MIN_PLR_DEADBAND_KW


def test_simulate_plan_applies_battery_interlock(spec, day):
    """Regression: discharging into PV surplus is blocked by the plant/twin interlock."""
    plan = np.zeros((96, D_U))
    plan[:, A["t_chws_c"]] = spec.chillers.t_chws_max_c
    plan[40:56, A["p_bat_kw"]] = -spec.battery.p_max_kw
    x0 = start_state(spec)
    x0[X["bat_soc"]] = 0.9
    sim = simulate_plan(spec, day, plan, x0)
    res = twin_rollout(spec, day, plan, x0)
    np.testing.assert_allclose(sim.states[:, X["bat_soc"]],
                               res.states[0, :, X["bat_soc"]].numpy(), atol=1e-9)
    np.testing.assert_allclose(sim.outputs["p_grid_kw"], res.outputs["p_grid_kw"][0].numpy(),
                               atol=1e-6)
    assert sim.outputs["p_bat_kw"][40:56].min() > -spec.battery.p_max_kw   # clipped somewhere
    assert np.all(sim.outputs["p_bat_kw"] >= -np.maximum(
        sim.outputs["p_load_kw"] - sim.outputs["pv_avail_kw"], 0.0) - 1e-9)


def test_simulate_plan_margins_match_twin(spec, day, solved):
    """Every constraint shared with the twin has the twin's raw margin (tes_charge_temp too)."""
    _, x0, plan, _, sim = solved
    res = twin_rollout(spec, day, plan, x0)
    np.testing.assert_allclose(sim.states, res.states[0].numpy(), atol=1e-6)
    names = list(res.constraint_names)
    scales = res.constraint_scales
    assert "tes_charge_temp" in sim.margins
    for k, name in enumerate(names):
        if name not in sim.margins or name == "cooling_unmet":
            continue                     # cooling_unmet: the twin reports headroom when met
        twin_raw = res.margins[0, :, k].numpy() * scales[k]
        if name == "production_quota":
            mask = sim.active[name]
            # the twin normalises the quota margin per machine: compare the verdict only
            assert np.array_equal(sim.margins[name][mask] > 0, twin_raw[mask] > 0)
        else:
            np.testing.assert_allclose(sim.margins[name], twin_raw, atol=1e-6, err_msg=name)


def test_milp_never_discharges_into_pv_surplus(spec, solved):
    """The MILP models the interlock: the twin never has to clip its battery command."""
    _, _, plan, _, sim = solved
    np.testing.assert_allclose(sim.outputs["p_bat_kw"], plan[:, A["p_bat_kw"]], atol=1e-6)


# ---- rescue of time-limited incumbents ----------------------------------------------------------
def _degrade_first_extract(monkeypatch):
    """Make the first `_extract` of a solve look like a time-limited incumbent with slacks."""
    real = MilpPlanner._extract
    calls = {"n": 0}

    def fake(self, m, d, res, **kw):
        out = real(self, m, d, res, **kw)
        calls["n"] += 1
        if calls["n"] == 1:
            out.status, out.slack_inr = "feasible", 1.0e4
            out.objective_inr += 1.0e4
        return out

    monkeypatch.setattr(MilpPlanner, "_extract", fake)
    return calls


def test_rescue_replaces_time_limited_incumbent_with_slacks(spec, day, monkeypatch):
    calls = _degrade_first_extract(monkeypatch)
    planner = MilpPlanner(spec, time_limit_s=TIME_LIMIT_S, rescue_time_s=TIME_LIMIT_S)
    planner.plan(day, start_state(spec))
    res = planner.last_result
    assert calls["n"] == 2
    assert res.rescued and res.slack_free
    assert res.solve_time_s > 0.0


def test_rescue_disabled_keeps_first_incumbent(spec, day, monkeypatch):
    calls = _degrade_first_extract(monkeypatch)
    planner = MilpPlanner(spec, time_limit_s=TIME_LIMIT_S, rescue_time_s=0.0)
    assert planner.rescue_time_s == 0.0
    planner.plan(day, start_state(spec))
    assert calls["n"] == 1
    assert not planner.last_result.rescued and not planner.last_result.slack_free


def test_rescue_default_budget(spec):
    assert MilpPlanner(spec, time_limit_s=10.0).rescue_time_s == pytest.approx(20.0)
