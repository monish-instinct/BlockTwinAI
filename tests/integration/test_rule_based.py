"""RuleBasedController (baseline B1 and safe schedule): plan structure and feasibility on the
emulator, from 00:00 and from a disturbed mid-day state."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from tests.integration.conftest import DayRun, run_day
from veritwin.baselines import RuleBasedController, TimeOfDayController, machine_schedule
from veritwin.context.scenarios import make_day, make_days
from veritwin.context.tariff import TariffModel, local_hours
from veritwin.context.weather import fetch_openmeteo, openmeteo_cache_path
from veritwin.plant.chiller import ChillerUnit
from veritwin.plant.emulator import PythonPlant
from veritwin.schema import D_U, D_X, MACHINE_IDS, RUN_ACTIONS, A, DayContext, X
from veritwin.spec import REPO_ROOT, PlantSpec

DATE = "2025-04-14"


def _x0(spec: PlantSpec, **kw: float) -> np.ndarray:
    x = np.zeros(D_X)
    x[X["tes_soc"]] = spec.storage.soc_initial
    x[X["bat_soc"]] = spec.battery.soc_initial
    for k, v in kw.items():
        x[X[k]] = v
    return x


def _openmeteo_day(spec: PlantSpec, date: str, seed: int) -> DayContext:
    lat, lon = spec.site.latitude, spec.site.longitude
    cache = REPO_ROOT / "data" / "weather"
    if not openmeteo_cache_path(lat, lon, "2025-01-01", "2025-12-31", cache).exists():
        pytest.skip("cached Open-Meteo 2025 weather not available")
    wx = fetch_openmeteo(lat, lon, "2025-01-01", "2025-12-31", cache, allow_network=False)
    return make_day(spec, date, weather=wx, seed=seed)


def assert_feasible(spec: PlantSpec, day: DayContext, run: DayRun, start: int = 0) -> None:
    """Plant-side check of the safe-schedule promise on the true telemetry."""
    tes, bat = run.series("tes_soc"), run.series("bat_soc")
    assert tes.min() >= spec.storage.soc_min and tes.max() <= spec.storage.soc_max
    assert bat.min() >= spec.battery.soc_min - 1e-6 and bat.max() <= spec.battery.soc_max
    assert run.series("p_grid_kw").max() <= spec.grid.import_limit_kw
    assert run.series("q_unmet_kw").sum() * spec.time.dt_h < 1.0  # kWh_th
    # served cooling must also arrive cold enough (q_unmet alone misses a draining tank)
    assert sum(i.t_chws_excess_kh for i in run.info) == 0.0
    for i, mid in enumerate(MACHINE_IDS):
        units = run.truth[day.deadline_step[mid] - 1 - start].units_produced[i]
        assert units >= day.quotas[mid], (mid, units)


def test_plan_structure_and_bounds(spec: PlantSpec) -> None:
    ctrl = RuleBasedController(spec)
    day = make_day(spec, DATE, seed=0)
    x0 = _x0(spec, q_ch_prev_kw=120.0)
    u = ctrl.plan(day, x0, 0)
    n = len(day.frame)
    assert u.shape == (n, D_U) and np.all(np.isfinite(u))
    assert np.array_equal(u, ctrl.plan(day, x0, 0))  # deterministic
    ch, bat = spec.chillers, spec.battery
    q, t_set = u[:, A["q_ch_kw"]], u[:, A["t_chws_c"]]
    assert np.all((q >= 0) & (q <= ch.total_capacity_kw_th))
    assert np.all((t_set >= ch.t_chws_min_c) & (t_set <= ch.t_chws_max_c))
    assert np.all(np.abs(u[:, A["p_bat_kw"]]) <= bat.p_max_kw)
    assert np.all(np.abs(np.diff(np.concatenate([[120.0], q]))) <= ch.ramp_kw_th_per_step)
    unit = ChillerUnit(ch)
    t_cws = day.frame["t_wb_c"].to_numpy() + ch.tower_approach_k
    cap_unit = np.array([unit.available_capacity_kw(a, b) for a, b in zip(t_set, t_cws,
                                                                           strict=True)])
    assert np.all((q <= 1e-9) | (q >= ch.min_plr * cap_unit))  # never in the min-PLR band
    assert np.all(q <= ch.count * cap_unit)
    for i, (mid, m) in enumerate(zip(MACHINE_IDS, spec.machines, strict=True)):
        r = u[:, A[RUN_ACTIONS[i]]]
        assert np.all((r >= 0) & (r <= 1))
        assert np.all(r[~day.allowed_steps[mid]] == 0)
        planned = r[: day.deadline_step[mid]].sum() * m.units_per_hour * spec.time.dt_h
        assert planned >= 1.05 * day.quotas[mid] - 1e-6
        first = int(np.flatnonzero(day.allowed_steps[mid])[0])
        assert r[first] == 1.0  # as early as allowed
    pred = ctrl.last_prediction
    assert pred["tes_soc"].min() >= spec.storage.soc_min
    assert pred["tes_soc"].max() <= spec.storage.soc_max
    # mid-day plan has the right length and respects production already made
    u40 = ctrl.plan(day, _x0(spec, prod_m1=700.0, prod_m2=100.0, prod_m3=150.0), 40)
    assert u40.shape == (n - 40, D_U)
    with pytest.raises(ValueError):
        ctrl.plan(day, x0, n)
    with pytest.raises(ValueError):
        ctrl.plan(day, x0[:-1], 0)


@pytest.mark.parametrize(
    ("weather", "date", "seed"),
    [("synthetic", DATE, 0), ("synthetic", DATE, 1), ("synthetic", "2025-05-20", 2),
     ("synthetic", "2025-12-10", 3), ("openmeteo", "2025-05-08", 4),
     ("openmeteo", "2025-01-15", 5)],
)
def test_closed_loop_day_is_feasible(spec: PlantSpec, weather: str, date: str, seed: int) -> None:
    day = make_day(spec, date, seed=seed) if weather == "synthetic" else \
        _openmeteo_day(spec, date, seed)
    run = run_day(PythonPlant(spec), day, RuleBasedController(spec), seed=seed)
    assert_feasible(spec, day, run)


def test_open_loop_plan_is_feasible_under_forecast_error(spec: PlantSpec) -> None:
    """Plan once at 00:00 from the forecast frame; the plant sees the actual frame."""
    day = make_day(spec, DATE, seed=6)
    assert not day.frame["space_cooling_kw"].equals(day.actual["space_cooling_kw"])
    run = run_day(PythonPlant(spec), day, RuleBasedController(spec), seed=6, replan_every=0)
    assert_feasible(spec, day, run)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_plan_from_mid_day_state_stays_feasible(spec: PlantSpec, seed: int) -> None:
    """Disturb the morning (no night charging, deep tank and battery discharge, m2/m3 two hours
    late), then plan once from step 40 with the measured state and execute it open loop."""
    day = make_day(spec, DATE, seed=seed)
    plant = PythonPlant(spec)
    plant.reset(day, seed, tes_soc=0.55)
    for t in range(40):
        u = np.zeros(D_U)
        u[A["q_ch_kw"]] = 160.0 if t < 24 else 200.0
        u[A["t_chws_c"]] = spec.chillers.ref_t_chws_c
        u[A["p_bat_kw"]] = -150.0 if t >= 24 else 0.0
        u[A["run_m1"]] = 1.0
        u[A["run_m2"]] = u[A["run_m3"]] = 1.0 if t >= 32 else 0.0
        plant.step(u)
    x40 = plant.state_vector()
    assert 0.2 <= x40[X["tes_soc"]] <= 0.35 and x40[X["bat_soc"]] <= 0.15  # disturbed state
    ctrl = RuleBasedController(spec)
    run = run_day(plant, day, ctrl, start=40, replan_every=0, reset=False)
    assert len(run.truth) == len(day.frame) - 40
    assert_feasible(spec, day, run, start=40)
    pred = ctrl.last_prediction
    assert pred["tes_soc"].min() >= spec.storage.soc_min
    assert pred["bat_soc"].min() >= min(spec.battery.soc_min, x40[X["bat_soc"]])  # noisy x0


# ---- battery cycling, inventory accounting and the plain time-of-day controller ---------------

def _load_simulate_day() -> ModuleType:
    path = REPO_ROOT / "scripts" / "simulate_day.py"
    mod_spec = importlib.util.spec_from_file_location("vt_simulate_day", path)
    assert mod_spec is not None and mod_spec.loader is not None
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("date", ["2025-01-15", "2025-04-14", "2025-07-10", "2025-12-10"])
def test_battery_charges_from_grid_in_rebate_window(spec: PlantSpec, date: str) -> None:
    """PV never exceeds site load here, so without night charging the battery would drain on
    day 0 and then idle. The plan must refill it to the ceiling in the 00-05 h rebate window,
    below the charging grid cap, and discharge it in the evening peak."""
    day = make_day(spec, date, seed=0)
    x0 = _x0(spec, bat_soc=0.15)
    ctrl = RuleBasedController(spec)
    u = ctrl.plan(day, x0, 0)
    p_b, pred = u[:, A["p_bat_kw"]], ctrl.last_prediction
    hours = day.frame["hour"].to_numpy()
    rebate = (hours < 5.0) | (hours >= 22.0)
    end_morning = int(np.flatnonzero(hours < 5.0)[-1])
    assert p_b[rebate].sum() * spec.time.dt_h > 300.0  # kWh AC
    assert pred["bat_soc"][end_morning] == pytest.approx(ctrl.bat_ceiling, abs=1e-6)
    assert np.all(pred["p_grid_kw"][rebate] <= ctrl.charge_grid_cap + 1e-6)
    evening = (hours >= 18.0) & (hours < 22.0)
    assert -p_b[evening].sum() * spec.time.dt_h > 300.0
    assert pred["bat_soc"].min() >= ctrl.bat_floor - 1e-9
    # the old PV-surplus-only behaviour is still available and never charges at this plant
    u_pv = RuleBasedController(spec, grid_charge=False).plan(day, x0, 0)
    assert u_pv[:, A["p_bat_kw"]].max() <= 1e-9


@pytest.fixture(scope="module")
def two_day_rule_run(spec: PlantSpec) -> tuple[ModuleType, list[DayContext], pd.DataFrame,
                                                 tuple]:
    """Two carried days of the enhanced controller through ``simulate_day.run``."""
    sim = _load_simulate_day()
    days = make_days(spec, pd.Timestamp(DATE), 2, seed=0)
    out = sim.run(spec, days, 0, 4, RuleBasedController(spec))
    _, tr, info, starts = out
    return sim, days, sim.daily_summary(spec, days, tr, info, starts), out


def test_battery_cycles_every_day_closed_loop(spec: PlantSpec, two_day_rule_run: tuple) -> None:
    _, _, summ, _ = two_day_rule_run
    for d in range(2):
        r = summ.iloc[d]
        assert r["bat_charge_kwh"] > 300.0 and r["bat_discharge_kwh"] > 300.0, d
        assert r["bat_soc_max"] > 0.8 and r["bat_soc_min"] < 0.2, d
        assert r["grid_limit_excursion_steps"] == 0 and r["bat_soc_excursion_steps"] == 0
        assert r["t_chws_excursion_steps"] == 0 and r["t_chws_excess_kh"] == 0.0
        assert r["warm_cooling_kwh_th"] == 0.0
        assert r["t_chws_supply_max_c"] <= spec.chillers.t_chws_max_c + 1e-6


def test_daily_summary_accounts_for_storage_inventory(spec: PlantSpec,
                                                      two_day_rule_run: tuple) -> None:
    sim, days, summ, _ = two_day_rule_run
    st, bat = spec.storage, spec.battery
    r0, r1 = summ.iloc[0], summ.iloc[1]
    assert r0["tes_soc_start"] == pytest.approx(st.soc_initial, abs=1e-9)
    assert r0["bat_soc_start"] == pytest.approx(bat.soc_initial, abs=1e-9)
    for c in ("tes_soc", "bat_soc"):  # carried across midnight
        assert r1[f"{c}_start"] == pytest.approx(r0[f"{c}_end"], abs=1e-9)
    cop = sim.inventory_cop(spec)
    assert 3.0 < cop < spec.chillers.ref_cop
    night = spec.tariff.energy_inr_per_kwh * min(p[2] for p in spec.tariff.periods)
    for _, r in summ.iterrows():
        tes_d = (r["tes_soc_end"] - r["tes_soc_start"]) * st.capacity_kwh_th
        bat_d = (r["bat_soc_end"] - r["bat_soc_start"]) * bat.capacity_kwh
        inv = tes_d / cop + bat_d / bat.eff_charge
        assert r["tes_delta_kwh_th"] == pytest.approx(tes_d)
        assert r["bat_delta_kwh"] == pytest.approx(bat_d)
        assert r["inventory_grid_kwh"] == pytest.approx(inv)
        # stored surplus was bought today for a later day: it comes off today's account
        assert r["grid_kwh_adj"] == pytest.approx(r["grid_kwh"] - inv)
        assert r["total_inr_adj"] == pytest.approx(r["total_inr"] - inv * night)
        assert r["inventory_inr"] == pytest.approx(inv * night)
        assert r["grid_kwh_per_unit_adj"] == pytest.approx(r["grid_kwh_adj"] / r["units_total"])
    # day 0 fills the storage from the initial SOCs: its adjusted kWh is below the raw kWh
    assert r0["inventory_grid_kwh"] > 50.0
    assert r0["grid_kwh_adj"] < r0["grid_kwh"]
    # without starts, the summary falls back to spec initial / previous-day end SOCs
    _, tr, info, _ = two_day_rule_run[3]
    fallback = sim.daily_summary(spec, days, tr, info)
    for c in ("tes_soc_start", "bat_soc_start"):
        assert fallback[c].tolist() == pytest.approx(summ[c].tolist(), abs=1e-9)


def test_storage_adjustment_neutralises_energy_put_into_storage(
        spec: PlantSpec, two_day_rule_run: tuple) -> None:
    """Two versions of a day with the same real consumption, one of which also buys extra
    night-rebate grid energy and leaves it in the tank and battery, must get the same adjusted
    kWh and the same adjusted energy cost (regression: the adjustment had the wrong sign)."""
    sim, days, _, out = two_day_rule_run
    _, tr, info, starts = out
    tr0, info0 = tr[tr["day"] == 0].copy(), info[info["day"] == 0]
    day = days[0]
    dt, st, bat = spec.time.dt_h, spec.storage, spec.battery
    mult = TariffModel(spec).multiplier_at_hours(
        local_hours(day.actual.index[: len(tr0)], spec.site.timezone))
    night = mult == mult.min()
    assert mult.min() < 1.0 and night.sum() > 4
    e_tes, e_bat = 60.0, 30.0  # extra grid kWh into the tank / battery
    extra_kw = (e_tes + e_bat) / (night.sum() * dt)
    assert tr0["p_grid_kw"].to_numpy()[night].max() + extra_kw < tr0["p_grid_kw"].max()
    filled = tr0.copy()
    filled.loc[night, "p_grid_kw"] += extra_kw
    cop = sim.inventory_cop(spec)
    filled.iloc[-1, filled.columns.get_loc("tes_soc")] += e_tes * cop / st.capacity_kwh_th
    filled.iloc[-1, filled.columns.get_loc("bat_soc")] += e_bat * bat.eff_charge / bat.capacity_kwh
    a = sim.daily_summary(spec, days[:1], tr0, info0, starts[:1]).iloc[0]
    b = sim.daily_summary(spec, days[:1], filled, info0, starts[:1]).iloc[0]
    assert b["grid_kwh"] == pytest.approx(a["grid_kwh"] + e_tes + e_bat)
    assert b["inventory_grid_kwh"] == pytest.approx(a["inventory_grid_kwh"] + e_tes + e_bat)
    assert b["grid_kwh_adj"] == pytest.approx(a["grid_kwh_adj"])
    assert b["demand_inr"] == pytest.approx(a["demand_inr"])  # extra import stays off-peak
    assert b["total_inr"] > a["total_inr"]
    assert b["total_inr_adj"] == pytest.approx(a["total_inr_adj"])


def test_time_of_day_controller_plan(spec: PlantSpec) -> None:
    """Plain practice: fixed rates by tariff period, no forecast-error model."""
    day = make_day(spec, DATE, seed=0)
    x0 = _x0(spec, bat_soc=0.15)
    ctrl = TimeOfDayController(spec)
    u = ctrl.plan(day, x0, 0)
    n = len(day.frame)
    assert u.shape == (n, D_U) and np.all(np.isfinite(u))
    hours = day.frame["hour"].to_numpy()
    p_b = u[:, A["p_bat_kw"]]
    rebate = (hours < 5.0) | (hours >= 22.0)
    evening = (hours >= 18.0) & (hours < 22.0)
    assert np.all(p_b[~rebate & ~evening] == 0.0)
    assert np.all((p_b[rebate] >= 0.0) & (p_b[rebate] <= ctrl.bat_charge_kw + 1e-9))
    assert np.all((p_b[evening] <= 0.0) & (p_b[evening] >= -ctrl.bat_discharge_kw - 1e-9))
    assert p_b[rebate].max() == pytest.approx(ctrl.bat_charge_kw)
    pred = ctrl.last_prediction
    assert pred["bat_soc"].max() <= ctrl.bat_ceiling + 1e-9
    assert pred["bat_soc"].min() >= ctrl.bat_floor - 1e-9
    assert pred["tes_soc"].max() <= ctrl.tes_target + 1e-9
    assert pred["tes_soc"].min() >= ctrl.tes_floor - 1e-9
    q, load = u[:, A["q_ch_kw"]], pred["q_load_kw"]
    peak = (hours >= 6.0) & (hours < 10.0) | evening
    assert np.all(q[peak] <= load[peak] + 1e-9)  # the tank helps in peak hours
    assert np.all(q[rebate] >= load[rebate] - 1e-9)  # and is charged in the rebate hours
    machine = machine_schedule(spec, day, x0, 0)
    for i, name in enumerate(RUN_ACTIONS):
        assert np.array_equal(u[:, A[name]], machine[:, i])
    # no forecast-error model: the plan ignores the forecast-error statistics
    spec2 = spec.model_copy(update={"faults": spec.faults.model_copy(
        update={"load_forecast_error_std_frac": 0.5})})
    assert np.array_equal(u, TimeOfDayController(spec2).plan(day, x0, 0))


@pytest.mark.parametrize(("date", "seed"), [(DATE, 0), ("2025-12-10", 3)])
def test_time_of_day_controller_closed_loop_is_feasible(spec: PlantSpec, date: str,
                                                        seed: int) -> None:
    day = make_day(spec, date, seed=seed)
    run = run_day(PythonPlant(spec), day, TimeOfDayController(spec), seed=seed)
    assert_feasible(spec, day, run)
    p_b = run.series("p_bat_kw")
    assert p_b.max() > 0.0 and p_b.min() < 0.0  # the battery cycles


def _sunny_day(spec: PlantSpec, factor: float = 4.0) -> DayContext:
    """A day whose forecast and actual PV are scaled so PV exceeds the site load at midday."""
    day = make_day(spec, DATE, seed=0)
    frame, actual = day.frame.copy(), day.actual.copy()
    frame["pv_avail_kw"] *= factor
    actual["pv_avail_kw"] *= factor
    return dataclasses.replace(day, frame=frame, actual=actual)


@pytest.mark.parametrize("cls", [RuleBasedController, TimeOfDayController])
def test_contract_pv_surplus_battery_rule(spec: PlantSpec, cls: type) -> None:
    """The contract's battery rule (``grid_charge=False``): charge only from forecast PV
    surplus, never from the grid, and discharge in the evening peak."""
    day = _sunny_day(spec)
    x0 = _x0(spec, bat_soc=0.3)
    ctrl = cls(spec, grid_charge=False)
    u = ctrl.plan(day, x0, 0)
    p_b = u[:, A["p_bat_kw"]]
    f = day.frame
    run = machine_schedule(spec, day, x0, 0)
    p_mach = np.array([m.p_idle_kw + (m.p_run_kw - m.p_idle_kw) * run[:, i]
                       for i, m in enumerate(spec.machines)]).sum(0)
    non_chiller = f["base_load_kw"].to_numpy() + p_mach - f["pv_avail_kw"].to_numpy()
    charging = p_b > 1e-9
    assert p_b[charging].sum() * spec.time.dt_h > 50.0  # kWh, surplus is used
    assert np.all(non_chiller[charging] < 0.0)  # only when PV exceeds the site load
    assert np.all(p_b[charging] <= -non_chiller[charging] + 1e-9)
    hours = f["hour"].to_numpy()
    assert np.all(p_b[(hours < 5.0) | (hours >= 22.0)] <= 1e-9)  # no night grid charging
    if cls is RuleBasedController:
        assert np.all(ctrl.last_prediction["p_grid_kw"][charging] <= 1e-9)
    assert ctrl.config()["battery_rule"] == "pv_surplus_only"


def test_contract_battery_rule_is_idle_at_reference_plant(spec: PlantSpec) -> None:
    """Documents the contract issue: PV never exceeds site load at the reference plant, so the
    PV-surplus-only rule never charges; the default ``grid_charge=True`` does."""
    day = make_day(spec, DATE, seed=0)
    x0 = _x0(spec, bat_soc=0.15)
    for cls in (RuleBasedController, TimeOfDayController):
        assert cls(spec, grid_charge=False).plan(day, x0, 0)[:, A["p_bat_kw"]].max() <= 1e-9
        assert cls(spec).plan(day, x0, 0)[:, A["p_bat_kw"]].max() > 0.0


def test_controller_config_names_variant(spec: PlantSpec) -> None:
    for cls, label in ((RuleBasedController, "enhanced rule-based"),
                       (TimeOfDayController, "plain time-of-day")):
        cfg = cls(spec).config()
        assert cfg["class"] == cls.__name__ and cfg["label"] == label
        assert cfg["battery_rule"] == "pv_surplus+grid_rebate"
        assert cfg["params"]["grid_charge"] is True
        cfg = cls(spec, grid_charge=False).config()
        assert cfg["battery_rule"] == "pv_surplus_only" and "PV-surplus" in cfg["label"]
        assert cfg["params"]["grid_charge"] is False


def test_simulate_day_records_controller_config(tmp_path: Path) -> None:
    sim = _load_simulate_day()
    out = sim.main(["--days", "1", "--controller", "tod", "--no-grid-charge", "--name", "t",
                    "--out-root", str(tmp_path)])
    meta = json.loads((out / "daily_summary.json").read_text())["run"]
    assert meta["controller"] == "TimeOfDayController"
    cfg = meta["controller_config"]
    assert cfg["class"] == "TimeOfDayController"
    assert cfg["battery_rule"] == "pv_surplus_only" and cfg["params"]["grid_charge"] is False


def test_daily_summary_counts_supply_temperature_excursions(spec: PlantSpec) -> None:
    """A controller that drains the tank gets q_unmet ~ 0 but must show supply excursions."""
    sim = _load_simulate_day()
    days = make_days(spec, pd.Timestamp(DATE), 1, seed=0)

    class Drain:
        """Chillers off and machine 1 on: the load is served from the tank only."""

        def plan(self, day: DayContext, x0: np.ndarray, start_step: int = 0) -> np.ndarray:
            u = np.zeros((len(day.frame) - start_step, D_U))
            u[:, A["t_chws_c"]] = spec.chillers.ref_t_chws_c
            u[:, A["run_m1"]] = 1.0
            return u

    _, tr, info, starts = sim.run(spec, days, 0, 0, Drain())
    r = sim.daily_summary(spec, days, tr, info, starts).iloc[0]
    assert r["t_chws_excursion_steps"] > 0
    assert r["t_chws_excursion_steps"] == int((info["t_chws_excess_kh"] > 0).sum())
    assert r["t_chws_excess_kh"] == pytest.approx(float(info["t_chws_excess_kh"].sum()))
    assert r["t_chws_supply_max_c"] > spec.chillers.t_chws_max_c
    assert r["warm_cooling_kwh_th"] > 0.0


def test_enhanced_controller_uses_injected_chiller_model(spec: PlantSpec) -> None:
    """The default chiller model is the nameplate one; a calibrated model can replace it."""
    ch = spec.chillers

    class Derated:
        def __init__(self) -> None:
            self.base = ChillerUnit(ch)

        def available_capacity_kw(self, t_chws_c: float, t_cws_c: float) -> float:
            return 0.5 * float(self.base.available_capacity_kw(t_chws_c, t_cws_c))

        def compressor_power_kw(self, q_kw_th: float, t_chws_c: float, t_cws_c: float) -> float:
            return float(self.base.compressor_power_kw(q_kw_th, t_chws_c, t_cws_c))

    day = make_day(spec, DATE, seed=0)
    x0 = _x0(spec)
    ctrl = RuleBasedController(spec, chiller_model=Derated())
    assert ctrl.config()["chiller_model"] == "Derated"
    assert "nameplate" in RuleBasedController(spec).config()["chiller_model"]
    q = ctrl.plan(day, x0, 0)[:, A["q_ch_kw"]]
    assert q.max() <= ch.count * 0.5 * ch.capacity_kw_th * 1.2  # derated cap (cap_ft <= ~1.2)
    assert q.max() < RuleBasedController(spec).plan(day, x0, 0)[:, A["q_ch_kw"]].max()


def test_baseline_roles_are_explicit(spec: PlantSpec) -> None:
    from veritwin.baselines import PRACTICE_BASELINE, SAFE_SCHEDULE
    assert PRACTICE_BASELINE is TimeOfDayController and SAFE_SCHEDULE is RuleBasedController
    assert PRACTICE_BASELINE(spec).config()["role"] == "today's practice"
    assert "safe schedule" in str(SAFE_SCHEDULE(spec).config()["role"])


@pytest.mark.parametrize("choice,cls", [("rule", RuleBasedController),
                                        ("enhanced", RuleBasedController),
                                        ("tod", TimeOfDayController),
                                        ("practice", TimeOfDayController)])
def test_simulate_day_controller_choices_are_explicit(choice: str, cls: type) -> None:
    """The CLI names map to the explicit baseline roles, not to whatever a name suggests."""
    sim = _load_simulate_day()
    assert sim.CONTROLLERS[choice] is cls
