"""PythonPlant (contract F): protocol, physics balances, interlocks, faults, determinism, carry."""

from __future__ import annotations

import math
from dataclasses import fields

import numpy as np
import pandas as pd
import pytest

from tests.integration.conftest import DayRun, run_day
from veritwin.baselines import RuleBasedController
from veritwin.context.scenarios import make_day, make_days
from veritwin.data.telemetry import measurement_to_record
from veritwin.interfaces import Controller, PlantBackend
from veritwin.plant.emulator import PythonPlant
from veritwin.schema import D_U, MACHINE_IDS, A, FaultEvent, Measurement
from veritwin.spec import PlantSpec

DATE = "2025-04-14"


def _u(q: float = 0.0, t_chws: float = 6.7, p_bat: float = 0.0,
       runs: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    u = np.zeros(D_U)
    u[A["q_ch_kw"]], u[A["t_chws_c"]], u[A["p_bat_kw"]] = q, t_chws, p_bat
    for mid, r in zip(MACHINE_IDS, runs, strict=True):
        u[A[f"run_{mid}"]] = r
    return u


def _numbers(m: Measurement) -> np.ndarray:
    rec = measurement_to_record(m)
    return np.array([v for k, v in rec.items()
                     if isinstance(v, int | float) and not isinstance(v, bool) and k != "t"],
                    dtype=np.float64)


@pytest.fixture(scope="module")
def rule_day(spec: PlantSpec) -> DayRun:
    """One synthetic day, rule-based closed loop, noise-free plant."""
    day = make_day(spec, DATE, seed=1)
    return run_day(PythonPlant(spec, sensor_noise=False), day, RuleBasedController(spec), seed=5)


def test_protocol_conformance(spec: PlantSpec) -> None:
    plant = PythonPlant(spec)
    assert isinstance(plant, PlantBackend)
    assert isinstance(RuleBasedController(spec), Controller)
    with pytest.raises(RuntimeError):
        plant.step(_u())
    day = make_day(spec, DATE, seed=0)
    m0 = plant.reset(day, 3)
    assert isinstance(m0, Measurement)
    assert m0.t == -1 and plant.t == 0
    assert m0.timestamp == day.actual.index[0]
    assert m0.units_produced == (0.0, 0.0, 0.0)
    assert m0.tes_soc == pytest.approx(spec.storage.soc_initial, abs=0.03)
    assert m0.bat_soc == pytest.approx(spec.battery.soc_initial, abs=0.03)
    m = plant.step(_u(200.0, runs=(1.0, 0.0, 0.0)))
    assert m.t == 0 and plant.t == 1
    assert m.timestamp == day.actual.index[0] + pd.Timedelta(minutes=spec.time.step_minutes)
    assert m.applied.shape == (D_U,)
    assert len(m.tes_node_temps_c) == spec.storage.nodes
    assert len(m.p_chillers_kw) == len(m.chillers_on) == spec.chillers.count
    with pytest.raises(ValueError):
        plant.step(np.zeros(D_U - 1))
    with pytest.raises(ValueError):
        plant.step(np.full(D_U, np.nan))
    for _ in range(len(day.frame) - 1):
        plant.step(_u(200.0))
    with pytest.raises(RuntimeError):
        plant.step(_u())


def test_full_day_has_no_nans_and_meets_quotas(spec: PlantSpec, rule_day: DayRun) -> None:
    for m in [rule_day.reset, *rule_day.truth, *rule_day.measured]:
        assert np.all(np.isfinite(_numbers(m))), m.t
        assert np.all(np.isfinite(m.applied))
    day = make_day(spec, DATE, seed=1)
    for i, mid in enumerate(MACHINE_IDS):
        at_deadline = rule_day.truth[day.deadline_step[mid] - 1].units_produced[i]
        assert at_deadline >= day.quotas[mid], mid
    for name in ("tes_soc", "bat_soc"):
        s = rule_day.series(name)
        assert np.all((s >= 0.0) & (s <= 1.0))
    assert rule_day.series("q_unmet_kw").max() < 1e-6


def test_site_electric_balance_closes_each_step(rule_day: DayRun) -> None:
    for m in rule_day.truth:
        rhs = (m.p_base_kw + sum(m.p_machines_kw) + sum(m.p_chillers_kw) + m.p_aux_kw
               + max(m.p_bat_kw, 0.0) - max(-m.p_bat_kw, 0.0) - m.p_pv_kw)
        assert m.p_grid_kw >= 0.0
        assert m.p_grid_kw == pytest.approx(rhs, rel=0.01, abs=1e-6), m.t
        assert m.p_pv_kw >= 0.0 and m.p_pv_curtailed_kw >= -1e-9


def test_cooling_balance_closes_each_step(spec: PlantSpec, rule_day: DayRun) -> None:
    for m, info in zip(rule_day.truth, rule_day.info, strict=True):
        served = m.q_ch_kw - m.q_tes_kw - info.q_spill_kw
        assert served + m.q_unmet_kw == pytest.approx(m.q_load_kw, rel=1e-6, abs=1e-6), m.t
        assert m.q_ch_kw <= spec.chillers.total_capacity_kw_th + 1e-6
        assert info.q_spill_kw < 1e-6


def test_applied_reflects_interlocks(spec: PlantSpec) -> None:
    plant = PythonPlant(spec, sensor_noise=False)
    day = make_day(spec, DATE, seed=0)
    plant.reset(day, 0)
    # allowed hours: m2/m3 may only run 06:00-22:00; 00:00 commands are forced to 0
    full = spec.chillers.total_capacity_kw_th
    m = plant.step(_u(full, runs=(1.0, 1.0, 1.0)))
    assert m.applied[A["run_m1"]] == pytest.approx(1.0)
    assert m.applied[A["run_m2"]] == 0.0 and m.applied[A["run_m3"]] == 0.0
    assert m.units_produced[1] == 0.0 and m.machine_state[1] == "idle"
    # chiller ramp limit: from 0 the plant may only reach ramp_kw_th_per_step
    assert m.applied[A["q_ch_kw"]] == pytest.approx(spec.chillers.ramp_kw_th_per_step, rel=1e-6)
    assert m.applied[A["q_ch_kw"]] < full
    # min-on timer: a chiller started 15 min ago stays on (aux drawn) although commanded 0
    on_before = m.chillers_on
    assert sum(on_before) >= 1
    m = plant.step(_u(0.0))
    assert m.chillers_on == on_before and m.p_aux_kw > 0.0
    assert m.applied[A["q_ch_kw"]] == pytest.approx(0.0, abs=1e-9)
    m = plant.step(_u(0.0))  # 30 min after the start the timer has expired
    assert sum(m.chillers_on) == 0 and m.p_aux_kw == 0.0
    # setpoint range clipping
    m = plant.step(_u(0.0, t_chws=2.0, p_bat=1e4))
    assert m.applied[A["t_chws_c"]] == spec.chillers.t_chws_min_c
    assert m.applied[A["p_bat_kw"]] <= spec.battery.p_max_kw + 1e-9


def _run_fixed(spec: PlantSpec, faults: tuple[FaultEvent, ...], us: list[np.ndarray],
               seed: int = 0, noise: bool = False) -> tuple[list[Measurement], PythonPlant]:
    plant = PythonPlant(spec, sensor_noise=noise)
    plant.reset(make_day(spec, DATE, seed=2, faults=faults), seed)
    out = []
    for u in us:
        out.append(plant.step(u))
    return out, plant


def test_fouling_raises_chiller_power_for_same_load(spec: PlantSpec) -> None:
    us = [_u(300.0, runs=(1.0, 0.0, 0.0))] * 8
    clean, _ = _run_fixed(spec, (), us)
    foul = tuple(FaultEvent("chiller_fouling", f"chiller{i + 1}", 0, 1, 1.0)
                 for i in range(spec.chillers.count))
    fouled, plant = _run_fixed(spec, foul, us)
    assert plant.info is not None and plant.info.fouling == (1.0,) * spec.chillers.count
    ratio = 1.0 / (1.0 - spec.faults.chiller_fouling_cop_loss)
    for a, b in zip(clean, fouled, strict=True):
        assert b.q_ch_kw == pytest.approx(a.q_ch_kw, rel=1e-12)
        assert sum(b.p_chillers_kw) == pytest.approx(ratio * sum(a.p_chillers_kw), rel=1e-9)
        assert sum(b.p_chillers_kw) > sum(a.p_chillers_kw)
        assert b.p_grid_kw > a.p_grid_kw


def test_breakdown_stops_a_machine(spec: PlantSpec) -> None:
    us = [_u(250.0, runs=(1.0, 0.0, 0.0))] * 10
    ev = (FaultEvent("machine_breakdown", "m1", 3, 7),)
    ms, _ = _run_fixed(spec, ev, us)
    p_idle = spec.machines[0].p_idle_kw
    for t in range(3, 7):
        assert ms[t].machine_state[0] == "down"
        assert ms[t].applied[A["run_m1"]] == 0.0
        assert ms[t].units_produced[0] == pytest.approx(ms[2].units_produced[0])
        assert ms[t].p_machines_kw[0] == pytest.approx(p_idle)
    assert ms[2].machine_state[0] == "run" and ms[7].machine_state[0] == "run"
    assert ms[7].units_produced[0] > ms[6].units_produced[0]


def test_same_seed_gives_identical_telemetry(spec: PlantSpec) -> None:
    us = [_u(250.0 + 10 * k, runs=(1.0, 0.0, 0.0)) for k in range(12)]
    a, _ = _run_fixed(spec, (), us, seed=7, noise=True)
    b, _ = _run_fixed(spec, (), us, seed=7, noise=True)
    c, _ = _run_fixed(spec, (), us, seed=8, noise=True)
    fa = pd.DataFrame([measurement_to_record(m) for m in a])
    fb = pd.DataFrame([measurement_to_record(m) for m in b])
    fc = pd.DataFrame([measurement_to_record(m) for m in c])
    pd.testing.assert_frame_equal(fa, fb)
    assert not fa["p_grid_kw"].equals(fc["p_grid_kw"])


def test_sensor_pipeline_noise_bias_and_stuck(spec: PlantSpec) -> None:
    us = [_u(250.0, runs=(1.0, 0.0, 0.0))] * 6
    ev = (FaultEvent("sensor_bias", "p_grid_kw", 1, 3, 50.0),
          FaultEvent("sensor_stuck", "tes_soc", 2, None))
    ms, plant = _run_fixed(spec, ev, us, noise=False)
    # noise off: a biased tag is exactly truth + bias; reported tes_soc holds the step-1 value
    clean, _ = _run_fixed(spec, (), us, noise=False)
    assert ms[0].p_grid_kw == pytest.approx(clean[0].p_grid_kw)
    assert ms[1].p_grid_kw == pytest.approx(clean[1].p_grid_kw + 50.0)
    assert ms[3].p_grid_kw == pytest.approx(clean[3].p_grid_kw)
    assert all(m.tes_soc == ms[1].tes_soc for m in ms[2:])
    assert plant.truth is not None and plant.truth.tes_soc != ms[1].tes_soc
    # noise on: sensors move, setpoint echoes do not
    noisy, plant = _run_fixed(spec, (), us, noise=True)
    assert plant.truth is not None
    assert np.array_equal(noisy[-1].applied, plant.truth.applied)
    assert noisy[-1].p_grid_kw != plant.truth.p_grid_kw


def test_unmet_cooling_raises_supply_temperature(spec: PlantSpec) -> None:
    plant = PythonPlant(spec, sensor_noise=False)
    plant.reset(make_day(spec, DATE, seed=0), 0, tes_soc=0.0)
    m = plant.step(_u(0.0, runs=(1.0, 0.0, 0.0)))
    assert m.q_unmet_kw == pytest.approx(m.q_load_kw, rel=1e-6)
    assert m.t_chws_c == pytest.approx(spec.storage.t_discharged_c, abs=1e-6)
    assert m.t_chwr_c > m.t_chws_c
    plant.reset(make_day(spec, DATE, seed=0), 0, tes_soc=0.6)
    m_ok = plant.step(_u(0.0, runs=(1.0, 0.0, 0.0)))
    assert m_ok.q_unmet_kw == pytest.approx(0.0, abs=1e-6)
    assert m_ok.t_chws_c < spec.chillers.t_chws_max_c


def test_pv_derate_curtailment_and_no_export(spec: PlantSpec) -> None:
    day = make_day(spec, DATE, seed=0, faults=(FaultEvent("pv_derate", "pv", 40, 56, 0.5),))
    plant = PythonPlant(spec, sensor_noise=False)
    plant.reset(day, 0)
    avail = day.actual["pv_avail_kw"].to_numpy()
    limited = False
    for t in range(64):
        p_bat = -spec.battery.p_max_kw if t >= 44 else 0.0  # discharge hard at midday
        plant.step(_u(0.0 if t < 2 else 150.0, p_bat=p_bat))
        tr, info = plant.truth, plant.info
        assert tr is not None and info is not None
        limited |= info.p_bat_export_limited
        factor = 0.5 if 40 <= t < 56 else 1.0
        assert info.pv_avail_kw == pytest.approx(avail[t] * factor)
        assert tr.p_pv_kw + tr.p_pv_curtailed_kw == pytest.approx(avail[t] * factor)
        assert tr.p_grid_kw >= -1e-9
        if t >= 44:  # battery discharges, but never into export and never curtailing PV
            assert tr.p_bat_kw < 0.0 or tr.bat_soc <= spec.battery.soc_min + 1e-3
            assert tr.p_pv_curtailed_kw == pytest.approx(0.0, abs=1e-9)
    assert limited  # the zero-export interlock cut the 250 kW discharge command


def test_three_day_carry_is_continuous(spec: PlantSpec) -> None:
    days = make_days(spec, DATE, 3, seed=4, faults={
        0: (FaultEvent("chiller_fouling", "chiller1", 0, None, 0.6),
            FaultEvent("machine_breakdown", "m1", 94, 99)),
    })
    plant = PythonPlant(spec, sensor_noise=False)
    ctrl = RuleBasedController(spec)
    runs: list[DayRun] = []
    for d, day in enumerate(days):
        if d > 0:
            end_temps = plant.tank.temps_c.copy()
            end_bat, end_on = plant.battery.soc, plant.chillers.on
            end_fouling = plant.faults.fouling(0, len(day.frame) - 1)
        runs.append(run_day(plant, day, ctrl, seed=d, carry=d > 0))
        if d == 0:
            continue
        m0 = runs[-1].reset
        prev = runs[-2]
        # the reset keeps the physical state exactly
        assert m0.t == -1 and m0.timestamp == day.actual.index[0]
        assert np.allclose(m0.tes_node_temps_c, end_temps, atol=1e-12)
        assert m0.bat_soc == pytest.approx(end_bat, abs=1e-12)
        assert m0.chillers_on == end_on
        assert m0.units_produced == (0.0, 0.0, 0.0)
        # first step continues smoothly from the last step of the previous day
        last, first = prev.truth[-1], runs[-1].truth[0]
        assert abs(first.tes_soc - last.tes_soc) < 0.1
        assert abs(first.bat_soc - last.bat_soc) < 0.1
        typical = np.abs(np.diff(prev.series("tes_soc"))).max()
        assert abs(first.tes_soc - last.tes_soc) <= typical + 1e-9
        # fault memory: fouling keeps ramping, the breakdown continues past midnight
        assert runs[-1].info[0].fouling[0] > end_fouling
        if d == 1:
            assert all(runs[-1].truth[t].machine_state[0] == "down" for t in range(3))
            assert runs[-1].truth[3].machine_state[0] != "down" or plant.line.breakdowns
    # fouling ramp has the same slope as on day 0 (open-ended ramp over chiller_fouling_days)
    f = [r.info[k].fouling[0] for r in runs for k in range(len(r.info))]
    assert np.allclose(np.diff(f), f[0], rtol=1e-9)
    # a fresh reset forgets everything
    m0 = plant.reset(days[0], 0, carry=False)
    assert m0.tes_soc == pytest.approx(spec.storage.soc_initial, abs=1e-9)
    assert m0.bat_soc == pytest.approx(spec.battery.soc_initial, abs=1e-9)
    assert sum(m0.chillers_on) == 0
    assert math.isclose(plant.faults.fouling(0, 0), f[0])  # day 0's own ramp starts afresh


def test_measurement_fields_are_all_populated(rule_day: DayRun) -> None:
    m = rule_day.truth[50]
    for f in fields(Measurement):
        assert getattr(m, f.name) is not None


def test_draining_tank_flags_supply_temperature_excursion(spec: PlantSpec) -> None:
    """A nearly empty tank serves the load with thermocline water warmer than t_chws_max_c.
    q_unmet stays 0 (SOC accounting), but StepInfo must report the excursion and the load
    served with too-warm water."""
    plant = PythonPlant(spec, sensor_noise=False)
    plant.reset(make_day(spec, DATE, seed=0), 0, tes_soc=0.03)
    m = plant.step(_u(q=0.0, runs=(1.0, 0.0, 0.0)))
    info = plant.info
    assert info is not None
    t_max = spec.chillers.t_chws_max_c
    assert m.t_chws_c > t_max
    assert info.t_sup_max_c >= m.t_chws_c - 1e-9
    assert info.t_chws_excursion
    # mean excess over the step is at least the mean-supply excess times the step length
    assert info.t_chws_excess_kh >= (m.t_chws_c - t_max) * spec.time.dt_h - 1e-9
    assert 0.0 < info.q_warm_kw <= m.q_load_kw - m.q_unmet_kw + 1e-9


def test_normal_day_has_no_supply_temperature_excursion(spec: PlantSpec, rule_day: DayRun) -> None:
    for m, info in zip(rule_day.truth, rule_day.info, strict=True):
        assert not info.t_chws_excursion, m.t
        assert info.q_warm_kw == 0.0
        assert info.t_sup_max_c <= spec.chillers.t_chws_max_c + 1e-6
