"""Tests for veritwin.plant.faults (contract section B)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from veritwin.plant.faults import FaultCarry, FaultInjector, is_active, sensor_noise_kind
from veritwin.plant.production import DOWN, RUN, ProductionLine
from veritwin.schema import CONTEXT, DayContext, FaultEvent
from veritwin.spec import PlantSpec, load_spec


@pytest.fixture(scope="module")
def spec() -> PlantSpec:
    return load_spec()


def sample_record() -> dict:
    """A flat telemetry record with the tag naming of the contract (section D)."""
    return {
        "t": 3,
        "timestamp": pd.Timestamp("2025-05-01 00:45", tz="Asia/Kolkata"),
        "p_grid_kw": 420.0,
        "p_chiller1_kw": 55.0,
        "p_chiller2_kw": 0.0,
        "q_tes_kw": -120.0,
        "t_chws_c": 6.7,
        "tes_node01_c": 6.2,
        "tes_soc": 0.55,
        "bat_soc": 0.999,
        "units_m1": 45.0,
        "chiller1_on": 1,
        "rh_pct": 62.0,
        "ghi_wm2": 0.0,
        "state_m1": "run",
        "flag": True,
        "applied_t_chws_c": 6.7,
        "p_base_kw": float("nan"),
    }


# ---- event windows and validation ----------------------------------------------------------------
def test_event_window_is_half_open() -> None:
    ev = FaultEvent("pv_derate", "pv", start_step=5, end_step=8, magnitude=0.5)
    assert [is_active(ev, k) for k in range(4, 10)] == [False, True, True, True, False, False]
    open_ev = FaultEvent("pv_derate", "pv", start_step=5)
    assert is_active(open_ev, 10_000) and not is_active(open_ev, 4)


@pytest.mark.parametrize(
    "event",
    [
        FaultEvent("meteor_strike", "roof", 0, 1, 1.0),
        FaultEvent("chiller_fouling", "chiller3", 0, 10, 0.5),
        FaultEvent("chiller_fouling", "chiller0", 0, 10, 0.5),
        FaultEvent("chiller_fouling", "chiller1", 0, 10, 1.5),
        FaultEvent("machine_breakdown", "m9", 0, 10),
        FaultEvent("pv_derate", "pv", 0, 10, -0.1),
        FaultEvent("sensor_bias", "", 0, 10, 1.0),
        FaultEvent("sensor_bias", "t_chws_c", 10, 10, 1.0),
        FaultEvent("sensor_bias", "t_chws_c", -1, 10, 1.0),
        FaultEvent("sensor_bias", "t_chws_c", 0, 10, float("nan")),
    ],
)
def test_invalid_events_rejected(spec: PlantSpec, event: FaultEvent) -> None:
    with pytest.raises(ValueError):
        FaultInjector([event], spec, np.random.default_rng(0))


# ---- chiller fouling ----------------------------------------------------------------------------
def test_fouling_ramps_linearly(spec: PlantSpec) -> None:
    ev = FaultEvent("chiller_fouling", "chiller2", start_step=10, end_step=30, magnitude=0.4)
    inj = FaultInjector([ev], spec, np.random.default_rng(0))
    f = np.array([inj.fouling(1, k) for k in range(60)])
    np.testing.assert_array_equal(f[:10], 0.0)
    ramp = f[10:30]
    np.testing.assert_allclose(np.diff(ramp), 0.4 / 20)  # constant slope
    assert ramp[0] == pytest.approx(0.4 / 20)
    assert f[29] == pytest.approx(0.4)  # magnitude reached at the last event step
    np.testing.assert_allclose(f[30:], 0.4)  # fouling persists after the event
    # the other chiller is clean
    np.testing.assert_array_equal([inj.fouling(0, k) for k in range(60)], 0.0)
    np.testing.assert_allclose(inj.foulings(20), [0.0, 0.4 * 11 / 20])
    with pytest.raises(IndexError):
        inj.fouling(spec.chillers.count, 0)


def test_open_ended_fouling_uses_spec_ramp(spec: PlantSpec) -> None:
    """One injector queried with absolute steps (the reference the day chain must reproduce)."""
    ev = FaultEvent("chiller_fouling", "chiller1", start_step=0, magnitude=0.6)
    inj = FaultInjector([ev], spec, np.random.default_rng(0))
    n = round(spec.faults.chiller_fouling_days * 24 * 60 / spec.time.step_minutes)
    assert inj.fouling(0, n - 1) == pytest.approx(0.6)
    assert inj.fouling(0, n // 2 - 1) == pytest.approx(0.3)
    assert inj.fouling(0, 10 * n) == pytest.approx(0.6)


# ---- multi-day runs: one injector per DayContext, chained with carry_over -----------------------
def run_days(
    spec: PlantSpec, faults_by_day: dict[int, tuple[FaultEvent, ...]], n_days: int
) -> list[FaultInjector]:
    """Day injectors as the emulator builds them: day i gets ``faults[i]`` (day-local steps,
    the way ``context.scenarios.make_days`` attaches them) plus the previous day's carry."""
    injectors: list[FaultInjector] = []
    carry = None
    for d in range(n_days):
        inj = FaultInjector(faults_by_day.get(d, ()), spec, np.random.default_rng(d), carry=carry)
        injectors.append(inj)
        carry = inj.carry_over()
    return injectors


def absolute_injector(
    spec: PlantSpec, faults_by_day: dict[int, tuple[FaultEvent, ...]]
) -> FaultInjector:
    """One injector holding every day's events shifted to absolute steps day * T + t."""
    T = spec.time.horizon_steps
    events = [
        FaultEvent(
            ev.kind,
            ev.target,
            ev.start_step + d * T,
            None if ev.end_step is None else ev.end_step + d * T,
            ev.magnitude,
        )
        for d, evs in faults_by_day.items()
        for ev in evs
    ]
    return FaultInjector(events, spec, np.random.default_rng(0))


def test_open_ended_fouling_continues_across_days(spec: PlantSpec) -> None:
    """Regression: per-day injectors used to restart fouling at 0 every midnight, so the
    14-day ramp never got past 96 / 1344 of its magnitude."""
    T = spec.time.horizon_steps
    ramp = round(spec.faults.chiller_fouling_days * 24 * 60 / spec.time.step_minutes)
    n_days = ramp // T + 2  # past the end of the ramp
    mag = 0.6
    faults = {0: (FaultEvent("chiller_fouling", "chiller1", 0, None, mag),)}
    days = run_days(spec, faults, n_days)
    f = np.array([[inj.fouling(0, t) for t in range(T)] for inj in days]).ravel()
    ref = absolute_injector(spec, faults)
    np.testing.assert_allclose(f, [ref.fouling(0, k) for k in range(n_days * T)], atol=1e-12)
    # constant slope through every midnight until the ramp ends, then flat at the magnitude
    np.testing.assert_allclose(np.diff(f[:ramp]), mag / ramp, atol=1e-12)
    assert days[1].fouling(0, 0) == pytest.approx(days[0].fouling(0, T - 1) + mag / ramp)
    assert days[ramp // T // 2 - 1].fouling(0, T - 1) == pytest.approx(mag / 2)  # halfway
    assert f[ramp - 1] == pytest.approx(mag)
    np.testing.assert_allclose(f[ramp:], mag, atol=1e-12)
    # COP loss at the end of the ramp is the full loss fraction times the magnitude
    loss = spec.faults.chiller_fouling_cop_loss
    assert loss * days[-1].fouling(0, T - 1) == pytest.approx(loss * mag)
    # the other chiller stays clean all along
    assert all(inj.fouling(1, t) == 0.0 for inj in days for t in range(T))


def test_finished_fouling_holds_on_following_days(spec: PlantSpec) -> None:
    T = spec.time.horizon_steps
    faults = {
        0: (
            FaultEvent("chiller_fouling", "chiller1", 0, 48, 0.5),  # over by noon
            FaultEvent("chiller_fouling", "chiller2", 80, 112, 0.4),  # crosses midnight
        )
    }
    days = run_days(spec, faults, 3)
    assert days[0].fouling(0, T - 1) == pytest.approx(0.5)
    for inj in days[1:]:
        np.testing.assert_allclose([inj.fouling(0, t) for t in range(T)], 0.5)
    # chiller 2: same slope on both sides of midnight, magnitude reached at day-1 step 15
    f2 = np.array([[inj.fouling(1, t) for t in range(T)] for inj in days[:2]]).ravel()
    np.testing.assert_allclose(np.diff(f2[80:112]), 0.4 / 32, atol=1e-12)
    assert days[1].fouling(1, 15) == pytest.approx(0.4)
    np.testing.assert_allclose([days[2].fouling(1, t) for t in range(T)], 0.4)
    assert days[1].carry_over().events == ()  # nothing left to carry once the ramps are done


def test_day_chain_matches_absolute_steps_for_all_kinds(spec: PlantSpec) -> None:
    T = spec.time.horizon_steps
    faults = {
        0: (
            FaultEvent("chiller_fouling", "chiller1", 20, None, 0.5),
            FaultEvent("chiller_fouling", "chiller1", 90, 250, 0.95),  # sum hits the cap on day 2
            FaultEvent("machine_breakdown", "m2", 90, 100),  # repair runs past midnight
            FaultEvent("pv_derate", "pv", 60, None, 0.2),  # open-ended: to the end of the run
            FaultEvent("pv_derate", "pv", 150, 160, 0.5),  # listed on day 0, happens on day 1
        ),
        2: (
            FaultEvent("chiller_fouling", "chiller2", 10, 40, 0.3),
            FaultEvent("machine_breakdown", "m1", 0, 5),
        ),
    }
    n_days = 4
    days = run_days(spec, faults, n_days)
    ref = absolute_injector(spec, faults)
    for d, inj in enumerate(days):
        for t in range(T):
            k = d * T + t
            np.testing.assert_allclose(inj.foulings(t), ref.foulings(k), atol=1e-12)
            assert inj.pv_factor(t) == pytest.approx(ref.pv_factor(k))
            for m in ("m1", "m2", "m3"):
                assert inj.machine_forced_down(m, t) == ref.machine_forced_down(m, k)
    assert days[1].machine_forced_down("m2", 3) and not days[1].machine_forced_down("m2", 4)
    assert days[1].pv_factor(55) == pytest.approx(0.8 * 0.5)
    assert days[3].pv_factor(0) == pytest.approx(0.8)
    assert days[2].fouling(0, 0) < 1.0
    assert days[3].fouling(0, 0) == 1.0  # capped during day 2, stays capped after midnight


def test_stuck_sensor_holds_across_midnight(spec: PlantSpec) -> None:
    T = spec.time.horizon_steps
    stuck = FaultEvent("sensor_stuck", "tes_soc", T - 2, T + 3)  # 23:30 to 00:45 next day
    day0 = FaultInjector([stuck], spec, None)
    out = [day0.apply_to_measurement({"tes_soc": 0.001 * t}, t)["tes_soc"] for t in range(T)]
    # carry_over after the day's last record has been reported
    day1 = FaultInjector((), spec, None, carry=day0.carry_over())
    out += [day1.apply_to_measurement({"tes_soc": 0.001 * (T + t)}, t)["tes_soc"] for t in range(5)]
    held = 0.001 * (T - 3)  # reading of the step before the fault started
    assert out[T - 2 : T + 3] == pytest.approx([held] * 5)
    assert out[T + 3] == pytest.approx(0.001 * (T + 3))


def test_carry_initial_fouling_and_validation(spec: PlantSpec) -> None:
    n = spec.chillers.count
    pre = (0.3,) + (0.0,) * (n - 1)
    inj = FaultInjector(
        [FaultEvent("chiller_fouling", "chiller1", 0, 10, 0.2)],
        spec,
        None,
        carry=FaultCarry(fouling=pre),
    )
    assert inj.fouling(0, 0) == pytest.approx(0.3 + 0.02)
    assert inj.fouling(0, 50) == pytest.approx(0.5)
    assert inj.carry_over().fouling == pytest.approx((0.5,) + (0.0,) * (n - 1))
    full = FaultInjector([], spec, None, carry=FaultCarry(fouling=(0.9,) * n))
    big = FaultInjector(
        [FaultEvent("chiller_fouling", "chiller1", 0, 1, 0.5)], spec, None, carry=full.carry_over()
    )
    assert big.fouling(0, 0) == 1.0  # capped
    for bad in ((0.1,) * (n + 1), (1.5,) * n, (-0.1,) * n, (float("nan"),) * n):
        with pytest.raises(ValueError):
            FaultInjector([], spec, None, carry=FaultCarry(fouling=bad))
    with pytest.raises(ValueError):
        inj.carry_over(0)
    with pytest.raises(ValueError):  # carried events are validated like the day's own
        FaultInjector([], spec, None, carry=FaultCarry(events=(FaultEvent("x", "y", 0, 1),)))


def test_fouling_events_add_and_cap(spec: PlantSpec) -> None:
    evs = [
        FaultEvent("chiller_fouling", "chiller1", 0, 4, 0.7),
        FaultEvent("chiller_fouling", "chiller1", 2, 4, 0.7),
    ]
    inj = FaultInjector(evs, spec, np.random.default_rng(0))
    assert inj.fouling(0, 1) == pytest.approx(0.35)
    assert inj.fouling(0, 3) == 1.0


# ---- machine breakdown and PV derate ------------------------------------------------------------
def test_machine_forced_down_window(spec: PlantSpec) -> None:
    ev = FaultEvent("machine_breakdown", "m2", start_step=40, end_step=44)
    inj = FaultInjector([ev], spec, np.random.default_rng(0))
    down = [inj.machine_forced_down("m2", k) for k in range(38, 46)]
    assert down == [False, False, True, True, True, True, False, False]
    assert not any(inj.machine_forced_down("m1", k) for k in range(96))


def test_machine_breakdown_drives_production_line(spec: PlantSpec) -> None:
    """FaultInjector.machine_forced_down plugs into ProductionLine as its forced-down hook."""
    reliable = spec.model_copy(
        update={"machines": tuple(m.model_copy(update={"mtbf_hours": 1e12}) for m in spec.machines)}
    )
    n = reliable.time.horizon_steps
    idx = pd.date_range("2025-05-01", periods=n, freq="15min", tz="Asia/Kolkata")
    frame = pd.DataFrame(0.0, index=idx, columns=list(CONTEXT))
    machines = reliable.machines
    day = DayContext(
        date=pd.Timestamp("2025-05-01", tz="Asia/Kolkata"),
        frame=frame,
        actual=frame,
        quotas={m.id: m.daily_quota_units for m in machines},
        deadline_step={m.id: reliable.time.step_of_hour(m.deadline_hour) for m in machines},
        allowed_steps={m.id: np.ones(n, dtype=bool) for m in machines},
    )
    inj = FaultInjector(
        [FaultEvent("machine_breakdown", "m3", 4, 8)], reliable, np.random.default_rng(0)
    )
    line = ProductionLine(reliable, day, seed=0, forced_down=inj.machine_forced_down)
    states = [line.advance([1.0, 1.0, 1.0]).state for _ in range(10)]
    assert [s[2] for s in states] == [RUN] * 4 + [DOWN] * 4 + [RUN] * 2
    assert all(s[0] == RUN and s[1] == RUN for s in states)


def test_pv_derate(spec: PlantSpec) -> None:
    evs = [
        FaultEvent("pv_derate", "pv", 10, 20, 0.3),
        FaultEvent("pv_derate", "pv", 15, None, 0.5),
    ]
    inj = FaultInjector(evs, spec, np.random.default_rng(0))
    assert inj.pv_factor(9) == 1.0
    assert inj.pv_factor(10) == pytest.approx(0.7)
    assert inj.pv_factor(15) == pytest.approx(0.7 * 0.5)
    assert inj.pv_factor(20) == pytest.approx(0.5)
    assert inj.pv_factor(95) == pytest.approx(0.5)
    full = FaultInjector([FaultEvent("pv_derate", "pv", 0, 5, 1.0)], spec, None)
    assert full.pv_factor(2) == 0.0


# ---- sensor faults ------------------------------------------------------------------------------
def test_sensor_bias(spec: PlantSpec) -> None:
    ev = FaultEvent("sensor_bias", "t_chws_c", start_step=2, end_step=4, magnitude=1.5)
    inj = FaultInjector([ev], spec, np.random.default_rng(0))
    rec = sample_record()
    original = dict(rec)
    outs = [inj.apply_to_measurement(rec, k) for k in range(6)]
    assert [o["t_chws_c"] for o in outs] == pytest.approx([6.7, 6.7, 8.2, 8.2, 6.7, 6.7])
    for o in outs:  # only the target tag changes
        assert {k for k in rec if o[k] is not rec[k] and o[k] != rec[k]} <= {"t_chws_c"}
    assert rec == original  # input not mutated (same NaN object compares equal in a dict)
    assert rec["t_chws_c"] == 6.7


def test_sensor_stuck_holds_last_value(spec: PlantSpec) -> None:
    ev = FaultEvent("sensor_stuck", "tes_soc", start_step=3, end_step=6)
    inj = FaultInjector([ev], spec, np.random.default_rng(0))
    soc = [0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.64]
    out = []
    for k, s in enumerate(soc):
        rec = sample_record()
        rec["tes_soc"] = s
        out.append(inj.apply_to_measurement(rec, k)["tes_soc"])
    assert out == pytest.approx([0.50, 0.52, 0.54, 0.54, 0.54, 0.54, 0.62, 0.64])


def test_sensor_stuck_from_first_step_holds_first_value(spec: PlantSpec) -> None:
    ev = FaultEvent("sensor_stuck", "p_grid_kw", start_step=0, end_step=None)
    inj = FaultInjector([ev], spec, np.random.default_rng(0))
    vals = [inj.apply_to_measurement({"p_grid_kw": 100.0 + k}, k)["p_grid_kw"] for k in range(5)]
    assert vals == [100.0] * 5


def test_stuck_sensor_after_noise_repeats_exactly(spec: PlantSpec) -> None:
    """Recommended order: noise first, then faults; a stuck tag is then exactly constant."""
    ev = FaultEvent("sensor_stuck", "t_chws_c", start_step=2, end_step=7)
    rng = np.random.default_rng(1)
    inj = FaultInjector([ev], spec, rng)
    vals = []
    for k in range(8):
        rec = inj.add_sensor_noise(sample_record())
        vals.append(inj.apply_to_measurement(rec, k)["t_chws_c"])
    assert len(set(vals[1:7])) == 1  # held value = noisy reading of step 1
    assert vals[7] != vals[1]


def test_missing_sensor_tag_raises(spec: PlantSpec) -> None:
    ev = FaultEvent("sensor_bias", "no_such_tag", 0, 2, 1.0)
    inj = FaultInjector([ev], spec, np.random.default_rng(0))
    with pytest.raises(KeyError):
        inj.apply_to_measurement(sample_record(), 0)
    assert inj.apply_to_measurement(sample_record(), 5)["t_chws_c"] == 6.7  # inactive: fine


# ---- sensor noise -------------------------------------------------------------------------------
def test_sensor_noise_kind() -> None:
    assert sensor_noise_kind("t_chws_c") == "temperature"
    assert sensor_noise_kind("tes_node07_c") == "temperature"
    assert sensor_noise_kind("p_grid_kw") == "power"
    assert sensor_noise_kind("q_load_kw") == "power"
    assert sensor_noise_kind("tes_soc") == "soc"
    assert sensor_noise_kind("bat_soc") == "soc"
    for tag in ("units_m1", "rh_pct", "ghi_wm2", "chiller1_on", "applied_t_chws_c", "t"):
        assert sensor_noise_kind(tag) is None


def test_sensor_noise_statistics(spec: PlantSpec) -> None:
    noise = spec.faults.sensor_noise
    inj = FaultInjector([], spec, np.random.default_rng(0))
    rng = np.random.default_rng(123)
    base = sample_record()
    base["bat_soc"] = 0.5
    n = 4000
    samples = {k: [] for k in ("t_chws_c", "p_grid_kw", "q_tes_kw", "tes_soc", "p_chiller2_kw")}
    for _ in range(n):
        rec = inj.add_sensor_noise(base, rng)
        for k, values in samples.items():
            values.append(rec[k])
        # untouched tags
        for k in ("units_m1", "rh_pct", "ghi_wm2", "chiller1_on", "state_m1", "flag", "t",
                  "timestamp", "applied_t_chws_c"):
            assert rec[k] is base[k] or rec[k] == base[k]
        assert np.isnan(rec["p_base_kw"])
    arr = {k: np.array(v) for k, v in samples.items()}
    # std of a sample std with n = 4000 is ~1.1 %; 5 % tolerance.
    assert arr["t_chws_c"].mean() == pytest.approx(6.7, abs=4 * noise.temperature_c / n**0.5)
    assert arr["t_chws_c"].std() == pytest.approx(noise.temperature_c, rel=0.05)
    assert (arr["p_grid_kw"] / 420.0 - 1).std() == pytest.approx(noise.power_frac, rel=0.05)
    assert (arr["q_tes_kw"] / -120.0 - 1).std() == pytest.approx(noise.power_frac, rel=0.05)
    assert np.all(arr["q_tes_kw"] < 0)  # multiplicative noise keeps the sign
    np.testing.assert_array_equal(arr["p_chiller2_kw"], 0.0)  # zero power stays zero
    assert arr["tes_soc"].std() == pytest.approx(noise.soc_abs, rel=0.05)


def test_sensor_noise_soc_clipped_and_reproducible(spec: PlantSpec) -> None:
    inj = FaultInjector([], spec, np.random.default_rng(0))
    rec = sample_record()  # bat_soc = 0.999, close to full
    socs = [inj.add_sensor_noise(rec, np.random.default_rng(s))["bat_soc"] for s in range(500)]
    assert max(socs) <= 1.0 and min(socs) >= 0.0
    assert max(socs) == 1.0  # some draws hit the clip
    a = inj.add_sensor_noise(rec, np.random.default_rng(42))
    b = inj.add_sensor_noise(rec, np.random.default_rng(42))
    assert a.keys() == b.keys()
    for k in a:
        assert a[k] == b[k] or (isinstance(a[k], float) and np.isnan(a[k]) and np.isnan(b[k]))


def test_sensor_noise_needs_generator(spec: PlantSpec) -> None:
    inj = FaultInjector([], spec, None)
    with pytest.raises(ValueError):
        inj.add_sensor_noise(sample_record())
