"""Tests for veritwin.plant.storage: stratified chilled-water tank."""

from __future__ import annotations

import math

import numpy as np
import pytest

from veritwin.plant.storage import CP_WATER_KJ_PER_KG_K, StratifiedTank, mix_inversions
from veritwin.spec import PlantSpec, load_spec


@pytest.fixture(scope="module")
def spec() -> PlantSpec:
    return load_spec()


@pytest.fixture()
def tank(spec: PlantSpec) -> StratifiedTank:
    return StratifiedTank(spec.storage)


def _energy_from_temps_kwh(tank: StratifiedTank, spec: PlantSpec) -> float:
    """Stored cooling recomputed independently from layer temperatures, kWh_th."""
    return float(np.sum(tank.node_mass_kg * CP_WATER_KJ_PER_KG_K
                        * (spec.storage.t_discharged_c - tank.temps_c)) / 3600.0)


def test_mass_matches_capacity(spec: PlantSpec, tank: StratifiedTank) -> None:
    st = spec.storage
    cap = tank.mass_kg * CP_WATER_KJ_PER_KG_K * (st.t_discharged_c - st.t_charged_c) / 3600.0
    assert cap == pytest.approx(st.capacity_kwh_th, rel=1e-12)
    assert tank.temps_c.shape == (st.nodes,)
    assert tank.soc() == pytest.approx(st.soc_initial, abs=1e-9)


@pytest.mark.parametrize("soc", [0.0, 0.03, 0.2, 0.5, 0.77, 0.95, 1.0])
def test_set_soc_profile(spec: PlantSpec, tank: StratifiedTank, soc: float) -> None:
    st = spec.storage
    tank.set_soc(soc)
    t = tank.temps_c
    assert tank.soc() == pytest.approx(soc, abs=1e-9)
    assert tank.stored_energy_kwh() == pytest.approx(soc * st.capacity_kwh_th, rel=1e-6, abs=1e-6)
    assert np.all(np.diff(t) >= 0)  # cold end first, monotone
    assert t.min() >= st.t_charged_c - 1e-12 and t.max() <= st.t_discharged_c + 1e-12
    if 0.2 <= soc <= 0.8:  # a thermocline: some layers strictly between the end temperatures
        inner = (t > st.t_charged_c + 1e-6) & (t < st.t_discharged_c - 1e-6)
        assert inner.any()


@pytest.mark.parametrize("dt_s", [60.0, 900.0])
def test_energy_balance_random_day(spec: PlantSpec, dt_s: float) -> None:
    """Change in stored energy = net charging heat - standby gain, within 0.5 % (in fact ~1e-12)."""
    st = spec.storage
    rng = np.random.default_rng(1234)
    tank = StratifiedTank(st, soc=0.5)
    e0 = _energy_from_temps_kwh(tank, spec)
    n = round(24 * 3600 / dt_s)
    e_port = e_gain = throughput = 0.0
    q_cmd = 0.0
    for k in range(n):
        if k % max(1, int(900 / dt_s)) == 0:  # new random command each 15-min step
            q_cmd = float(rng.uniform(-1.2 * st.max_discharge_kw_th, 1.2 * st.max_charge_kw_th))
        t_sup = float(rng.uniform(5.5, 9.0))
        t_ret = float(rng.uniform(10.0, 16.0))
        t_amb = float(rng.uniform(24.0, 38.0))
        r = tank.step(q_cmd, t_sup, t_ret, t_amb, dt_s)
        assert 0.0 <= r.soc <= 1.0
        assert abs(r.q_tes_kw) <= abs(r.q_request_kw) + 1e-9
        assert np.all(np.diff(tank.temps_c) >= -1e-12)  # no inversions survive
        e_port += r.q_tes_kw * dt_s / 3600.0
        e_gain += r.q_standby_kw * dt_s / 3600.0
        throughput += abs(r.q_tes_kw) * dt_s / 3600.0
    d_e = _energy_from_temps_kwh(tank, spec) - e0
    err = d_e - (e_port - e_gain)
    assert throughput > st.capacity_kwh_th  # the day really exercised the tank
    assert abs(err) <= 0.005 * throughput  # the contract's 0.5 % criterion
    assert abs(err) < 1e-6                 # the scheme is conservative to round-off


def test_mix_inversions_conserves_energy() -> None:
    t = np.array([6.0, 6.0, 12.0, 8.0, 14.0, 13.0, 9.0, 14.0])
    m = mix_inversions(t)
    assert np.all(np.diff(m) >= 0)
    assert m.mean() == pytest.approx(t.mean(), abs=1e-12)
    assert m[0] == 6.0 and m[-1] == 14.0
    assert mix_inversions(t[::-1].copy()).mean() == pytest.approx(t.mean())
    full = mix_inversions(np.array([14.0, 12.0, 10.0, 8.0]))
    assert full == pytest.approx(np.full(4, 11.0))


def test_set_temperatures_mixes_inversion(spec: PlantSpec, tank: StratifiedTank) -> None:
    n = spec.storage.nodes
    t = np.linspace(6.0, 14.0, n)
    t[2], t[3] = 12.0, 7.0  # a cold layer beyond a warm one
    e_before = float(np.sum(t))
    tank.set_temperatures(t)
    assert np.all(np.diff(tank.temps_c) >= 0)
    assert float(np.sum(tank.temps_c)) == pytest.approx(e_before)


def test_warm_supply_charging_mixes_cold_end(spec: PlantSpec, tank: StratifiedTank) -> None:
    """Supply warmer than the cold end would create an inversion; it must mix, conserving energy."""
    tank.set_soc(0.6)
    e0 = _energy_from_temps_kwh(tank, spec)
    r = tank.step(300.0, 9.0, 13.0, 30.0, 900.0)
    assert r.q_tes_kw > 0
    assert np.all(np.diff(tank.temps_c) >= 0)
    assert tank.temps_c[0] > spec.storage.t_charged_c
    d_e = _energy_from_temps_kwh(tank, spec) - e0
    assert d_e == pytest.approx((r.q_tes_kw - r.q_standby_kw) * 900.0 / 3600.0, abs=1e-9)


def test_cold_return_discharging_mixes_warm_end(spec: PlantSpec, tank: StratifiedTank) -> None:
    tank.set_soc(0.4)
    r = tank.step(-300.0, 6.0, 10.0, 30.0, 900.0)
    assert r.q_tes_kw < 0
    assert np.all(np.diff(tank.temps_c) >= 0)
    assert tank.temps_c[-1] < spec.storage.t_discharged_c


def test_flow_directions_and_leaving_temperatures(spec: PlantSpec, tank: StratifiedTank) -> None:
    st = spec.storage
    tank.set_soc(0.5)
    soc0 = tank.soc()
    r = tank.step(400.0, st.t_charged_c, 13.0, 30.0, 900.0)
    assert r.q_tes_kw == pytest.approx(400.0, rel=1e-9)
    assert r.t_leave_c == pytest.approx(st.t_discharged_c, abs=0.05)  # warm water leaves
    assert r.soc > soc0
    m_expected = 400.0 / (CP_WATER_KJ_PER_KG_K * (r.t_leave_c - st.t_charged_c))
    assert r.m_flow_kg_s == pytest.approx(m_expected, rel=1e-6)
    soc1 = r.soc
    r = tank.step(-400.0, st.t_charged_c, 13.0, 30.0, 900.0)
    assert r.q_tes_kw == pytest.approx(-400.0, rel=1e-9)
    assert r.t_leave_c == pytest.approx(st.t_charged_c, abs=0.05)  # cold water leaves
    assert r.soc < soc1


def test_full_tank_cannot_charge(spec: PlantSpec, tank: StratifiedTank) -> None:
    st = spec.storage
    tank.set_soc(1.0)
    assert tank.max_charge_kw(st.t_charged_c) == pytest.approx(0.0, abs=1e-6)
    # no standby gain (ambient at the charged temperature): nothing at all is accepted
    r = tank.step(st.max_charge_kw_th, st.t_charged_c, 13.0, st.t_charged_c, 900.0)
    assert r.q_tes_kw == pytest.approx(0.0, abs=1e-9)
    assert r.limited
    assert r.soc == pytest.approx(1.0, abs=1e-12)
    # with standby gain the full tank only takes the trickle that flushes gain-warmed water
    r = tank.step(st.max_charge_kw_th, st.t_charged_c, 13.0, 30.0, 900.0)
    assert 0.0 <= r.q_tes_kw <= r.q_standby_kw
    assert r.limited
    assert r.soc <= 1.0
    # supply warmer than the tank: still nothing to charge
    assert tank.max_charge_kw(8.0) == 0.0


def test_empty_tank_cannot_discharge(spec: PlantSpec, tank: StratifiedTank) -> None:
    st = spec.storage
    tank.set_soc(0.0)
    assert tank.max_discharge_kw(st.t_discharged_c) == pytest.approx(0.0, abs=1e-6)
    r = tank.step(-st.max_discharge_kw_th, st.t_charged_c, st.t_discharged_c, 30.0, 900.0)
    assert r.q_tes_kw == pytest.approx(0.0, abs=1e-6)
    assert r.limited
    assert r.soc == pytest.approx(0.0, abs=1e-6)


def test_near_full_charge_tapers(spec: PlantSpec, tank: StratifiedTank) -> None:
    st = spec.storage
    tank.set_soc(0.97)
    r = tank.step(st.max_charge_kw_th, st.t_charged_c, 13.0, 30.0, 900.0)
    assert 0.0 < r.q_tes_kw < st.max_charge_kw_th
    assert r.limited
    tank.set_soc(0.03)
    r = tank.step(-st.max_discharge_kw_th, st.t_charged_c, st.t_discharged_c, 30.0, 900.0)
    assert -st.max_discharge_kw_th < r.q_tes_kw < 0.0


def test_rate_limits(spec: PlantSpec, tank: StratifiedTank) -> None:
    st = spec.storage
    tank.set_soc(0.5)
    r = tank.step(10 * st.max_charge_kw_th, st.t_charged_c, 13.0, 30.0, 900.0)
    assert r.q_request_kw == st.max_charge_kw_th
    assert r.q_tes_kw <= st.max_charge_kw_th + 1e-9
    tank.set_soc(0.5)
    r = tank.step(-10 * st.max_discharge_kw_th, st.t_charged_c, st.t_discharged_c, 30.0, 900.0)
    assert r.q_request_kw == -st.max_discharge_kw_th
    assert r.q_tes_kw >= -st.max_discharge_kw_th - 1e-9
    tank.set_soc(1.0)
    assert tank.max_discharge_kw(st.t_discharged_c) == pytest.approx(st.max_discharge_kw_th)
    tank.set_soc(0.0)
    assert tank.max_charge_kw(st.t_charged_c) == pytest.approx(st.max_charge_kw_th)


def test_max_rates_with_energy_horizon(spec: PlantSpec, tank: StratifiedTank) -> None:
    st = spec.storage
    tank.set_soc(0.1)
    dt = 3600.0
    lim = tank.max_discharge_kw(st.t_discharged_c, dt_s=dt)
    assert lim == pytest.approx(0.1 * st.capacity_kwh_th, rel=1e-6)  # 200 kWh over 1 h
    tank.set_soc(0.9)
    lim = tank.max_charge_kw(st.t_charged_c, dt_s=dt)
    assert lim == pytest.approx(0.1 * st.capacity_kwh_th, rel=1e-6)


def test_charge_from_empty_to_full(spec: PlantSpec, tank: StratifiedTank) -> None:
    st = spec.storage
    tank.set_soc(0.0)
    charged = 0.0
    for _ in range(48):  # 12 h at the rate limit is far more than one capacity
        r = tank.step(st.max_charge_kw_th, st.t_charged_c, st.t_discharged_c, 30.0, 900.0)
        charged += r.q_tes_kw * 0.25
    assert tank.soc() > 0.99
    assert charged == pytest.approx(st.capacity_kwh_th, rel=0.05)


def test_standby_gain_warms_idle_tank(spec: PlantSpec, tank: StratifiedTank) -> None:
    st = spec.storage
    tank.set_soc(0.8)
    mean_t = float(tank.temps_c.mean())
    dt = 900.0
    r = tank.step(0.0, st.t_charged_c, 13.0, 35.0, dt)
    # every layer relaxes exactly as T -> t_amb + (T - t_amb) exp(-k t), so the interval-mean
    # gain is the initial UA * (t_amb - mean T) times (1 - exp(-k dt)) / (k dt)
    kdt = tank.k_standby_per_s * dt
    q0 = st.ua_w_per_k * (35.0 - mean_t) / 1000.0
    assert r.q_standby_kw == pytest.approx(q0 * -math.expm1(-kdt) / kdt, rel=1e-9)
    assert r.q_standby_kw == pytest.approx(q0, rel=1e-3)  # ~ the initial rate (k dt ~ 1.5e-4)
    assert r.q_tes_kw == 0.0 and r.m_flow_kg_s == 0.0
    soc_before = r.soc
    for _ in range(95):
        tank.step(0.0, st.t_charged_c, 13.0, 35.0, 900.0)
    assert tank.soc() < soc_before
    # a day of standby loses only a small fraction of capacity (UA = 150 W/K)
    assert soc_before - tank.soc() < 0.05


def _run_schedule(
    st_spec: PlantSpec, schedule: list[tuple[float, float, float, float]], dt_s: float,
    soc0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run 15-min steps (q, t_sup, t_ret, t_amb) with calls of dt_s; return per-step mean q_tes,
    end-of-step SOC and the final layer temperatures."""
    tank = StratifiedTank(st_spec.storage, soc=soc0)
    n_sub = round(900.0 / dt_s)
    q_mean, socs = [], []
    for q, t_sup, t_ret, t_amb in schedule:
        e = 0.0
        for _ in range(n_sub):
            e += tank.step(q, t_sup, t_ret, t_amb, dt_s).q_tes_kw * dt_s
        q_mean.append(e / 900.0)
        socs.append(tank.soc())
    return np.array(q_mean), np.array(socs), tank.temps_c


def test_discharge_capacity_independent_of_dt(spec: PlantSpec) -> None:
    """Review finding: the same 15-min discharge must give the same realised rate whether the
    caller steps every 60 s (emulator) or every 900 s, and the rated rate must hold down to the
    operating floor soc_min that the twin assumes."""
    st = spec.storage
    schedule = [(-st.max_discharge_kw_th, st.t_charged_c, st.t_discharged_c, 30.0)] * 14
    q900, s900, t900 = _run_schedule(spec, schedule, 900.0, 0.9)
    for dt in (60.0, 300.0):
        q, s, t = _run_schedule(spec, schedule, dt, 0.9)
        np.testing.assert_allclose(q, q900, rtol=0, atol=1e-9)
        np.testing.assert_allclose(s, s900, rtol=0, atol=1e-12)
        np.testing.assert_allclose(t, t900, rtol=0, atol=1e-9)
    soc_start = np.concatenate(([0.9], s900[:-1]))
    full_rate = soc_start - st.max_discharge_kw_th * 0.25 / st.capacity_kwh_th >= st.soc_min
    assert full_rate.sum() >= 9
    np.testing.assert_allclose(q900[full_rate], -st.max_discharge_kw_th, rtol=1e-9)
    assert s900[-1] == pytest.approx(0.0, abs=1e-6) and q900[-1] == pytest.approx(0.0, abs=1e-6)


def test_random_schedule_independent_of_dt(spec: PlantSpec) -> None:
    """A random day of mixed charging/discharging with standby gain: 60 s and 900 s calls agree
    to round-off (standby gain is split on the tank's own 60 s clock, not the caller's dt)."""
    st = spec.storage
    rng = np.random.default_rng(3)
    schedule = [
        (float(rng.uniform(-1.2 * st.max_discharge_kw_th, 1.2 * st.max_charge_kw_th)),
         float(rng.uniform(5.5, 9.0)), float(rng.uniform(10.0, 16.0)),
         float(rng.uniform(24.0, 38.0)))
        for _ in range(96)
    ]
    q900, s900, t900 = _run_schedule(spec, schedule, 900.0, 0.5)
    q60, s60, t60 = _run_schedule(spec, schedule, 60.0, 0.5)
    np.testing.assert_allclose(q60, q900, rtol=0, atol=1e-9)
    np.testing.assert_allclose(s60, s900, rtol=0, atol=1e-12)
    np.testing.assert_allclose(t60, t900, rtol=0, atol=1e-9)
    # call lengths off the gain clock differ only by the O(k dt) splitting error of the gain
    q45, s45, _ = _run_schedule(spec, schedule, 45.0, 0.5)
    np.testing.assert_allclose(q45, q900, rtol=0, atol=0.05)  # kW_th, vs rates of ~100s of kW
    np.testing.assert_allclose(s45, s900, rtol=0, atol=1e-5)


def test_empty_tank_rejects_warm_return(spec: PlantSpec, tank: StratifiedTank) -> None:
    """Review finding: return water above t_discharged must not discharge an empty tank further
    (the inlet is taken at the band edge), so soc() and stored energy stay consistent."""
    st = spec.storage
    tank.set_soc(0.0)
    assert tank.max_discharge_kw(16.0) == 0.0
    assert tank.max_discharge_kw(16.0, dt_s=900.0) == 0.0
    r = tank.step(-st.max_discharge_kw_th, st.t_charged_c, 16.0, 30.0, 900.0)
    assert r.q_tes_kw == pytest.approx(0.0, abs=1e-9)
    assert r.t_inlet_c == st.t_discharged_c
    tank.set_soc(0.5)
    out = 0.0
    for _ in range(40):  # ambient at t_discharged: standby gain cannot push layers above it
        r = tank.step(-st.max_discharge_kw_th, st.t_charged_c, 16.0, st.t_discharged_c, 900.0)
        out -= r.q_tes_kw * 0.25
        assert tank.stored_energy_kwh() >= -1e-9
        assert tank.soc() * st.capacity_kwh_th == pytest.approx(tank.stored_energy_kwh(),
                                                                abs=1e-6)
    assert tank.soc() == pytest.approx(0.0, abs=1e-6)
    assert out <= 0.5 * st.capacity_kwh_th + 1e-6  # never more than was stored (no gain here)


def test_full_tank_rejects_cold_supply(spec: PlantSpec, tank: StratifiedTank) -> None:
    """Review finding: supply below t_charged (t_chws_min < t_charged) must not overfill."""
    st = spec.storage
    t_sup = spec.chillers.t_chws_min_c
    assert t_sup < st.t_charged_c
    tank.set_soc(1.0)
    assert tank.max_charge_kw(t_sup) == 0.0
    r = tank.step(st.max_charge_kw_th, t_sup, 13.0, st.t_charged_c, 900.0)
    assert r.q_tes_kw == pytest.approx(0.0, abs=1e-9)
    assert r.t_inlet_c == st.t_charged_c
    tank.set_soc(0.5)
    for _ in range(40):  # ambient at t_charged: no standby gain to offset
        tank.step(st.max_charge_kw_th, t_sup, 13.0, st.t_charged_c, 900.0)
        assert tank.stored_energy_kwh() <= st.capacity_kwh_th + 1e-9
        assert tank.soc() * st.capacity_kwh_th == pytest.approx(tank.stored_energy_kwh(),
                                                                abs=1e-6)
    assert tank.soc() == pytest.approx(1.0, abs=1e-6)
    assert tank.max_charge_kw(t_sup) == pytest.approx(0.0, abs=1e-6)


def test_port_flow_headroom_holds_rated_rate(spec: PlantSpec) -> None:
    """With the default 20 % port-flow headroom a slightly warmed outlet still gives the rated
    rate; without headroom the rate drops as soon as the outlet warms."""
    st = spec.storage
    temps = np.linspace(7.0, st.t_discharged_c, st.nodes)  # cold end 1 K above t_charged
    roomy = StratifiedTank(st)
    roomy.set_temperatures(temps)
    assert roomy.max_discharge_kw(st.t_discharged_c) == pytest.approx(st.max_discharge_kw_th)
    tight = StratifiedTank(st, port_flow_margin=1.0)
    tight.set_temperatures(temps)
    expected = st.max_discharge_kw_th * (st.t_discharged_c - 7.0) / (
        st.t_discharged_c - st.t_charged_c)
    assert tight.max_discharge_kw(st.t_discharged_c) == pytest.approx(expected)
    with pytest.raises(ValueError):
        StratifiedTank(st, port_flow_margin=0.9)


def test_rejects_bad_inputs(spec: PlantSpec, tank: StratifiedTank) -> None:
    with pytest.raises(ValueError):
        tank.step(math.nan, 6.0, 13.0, 30.0, 900.0)
    with pytest.raises(ValueError):
        tank.step(100.0, 6.0, 13.0, 30.0, 0.0)
    with pytest.raises(ValueError):
        tank.set_soc(1.5)
    with pytest.raises(ValueError):
        StratifiedTank(spec.storage, gain_substep_s=0.0)
