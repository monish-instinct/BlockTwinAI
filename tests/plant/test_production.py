"""Tests for veritwin.plant.production (contract section B)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from veritwin.plant.production import (
    DOWN,
    IDLE,
    POWER_NOISE_FRAC,
    RATE_NOISE_FRAC,
    RUN,
    ProductionLine,
    StepResult,
)
from veritwin.schema import CONTEXT, MACHINE_IDS, DayContext
from veritwin.spec import PlantSpec, load_spec


# ---- helpers ------------------------------------------------------------------------------------
def make_day(
    spec: PlantSpec,
    date: str = "2025-05-01",
    allowed_override: dict[str, np.ndarray] | None = None,
) -> DayContext:
    """A minimal DayContext built straight from veritwin.schema (no context package)."""
    n = spec.time.horizon_steps
    tz = spec.site.timezone
    idx = pd.date_range(pd.Timestamp(date, tz=tz), periods=n, freq=f"{spec.time.step_minutes}min")
    hour = np.arange(n) * spec.time.dt_h
    frame = pd.DataFrame(0.0, index=idx, columns=list(CONTEXT))
    frame["t_out_c"] = 30.0
    frame["rh_pct"] = 60.0
    frame["t_wb_c"] = 24.0
    frame["base_load_kw"] = spec.base_load.day_kw
    frame["price_inr_per_kwh"] = spec.tariff.energy_inr_per_kwh
    frame["co2_kg_per_kwh"] = spec.emissions.grid_kg_co2_per_kwh
    frame["hour"] = hour
    allowed = {
        m.id: (hour >= m.allowed_hours[0]) & (hour < m.allowed_hours[1]) for m in spec.machines
    }
    if allowed_override:
        allowed.update(allowed_override)
    return DayContext(
        date=pd.Timestamp(date, tz=tz),
        frame=frame,
        actual=frame,
        quotas={m.id: m.daily_quota_units for m in spec.machines},
        deadline_step={m.id: spec.time.step_of_hour(m.deadline_hour) for m in spec.machines},
        allowed_steps=allowed,
    )


def with_reliability(spec: PlantSpec, mtbf_h: list[float], mttr_h: list[float]) -> PlantSpec:
    """Copy of ``spec`` with per-machine MTBF / MTTR replaced (hours)."""
    machines = tuple(
        m.model_copy(update={"mtbf_hours": b, "mttr_hours": r})
        for m, b, r in zip(spec.machines, mtbf_h, mttr_h, strict=True)
    )
    return spec.model_copy(update={"machines": machines})


@pytest.fixture(scope="module")
def spec() -> PlantSpec:
    return load_spec()


@pytest.fixture(scope="module")
def reliable_spec(spec: PlantSpec) -> PlantSpec:
    """No random breakdowns (MTBF ~ 1e12 h), for deterministic behaviour checks."""
    return with_reliability(spec, [1e12] * 3, [1.0] * 3)


def step_hour(spec: PlantSpec, t: int) -> float:
    return t * spec.time.dt_h


# ---- tests --------------------------------------------------------------------------------------
def test_reproducible_with_seed(spec: PlantSpec) -> None:
    fast = with_reliability(spec, [3.0, 4.0, 2.0], [0.5, 0.5, 0.5])  # breakdowns happen
    day = make_day(fast)
    cmds = np.random.default_rng(7).uniform(0, 1, size=(fast.time.horizon_steps, 3))

    def run(seed: int) -> list[StepResult]:
        line = ProductionLine(fast, day, seed=seed)
        return [line.advance(u) for u in cmds]

    a, b, c = run(11), run(11), run(12)
    for ra, rb in zip(a, b, strict=True):
        np.testing.assert_array_equal(ra.p_kw, rb.p_kw)
        np.testing.assert_array_equal(ra.units_cum, rb.units_cum)
        np.testing.assert_array_equal(ra.down_minutes, rb.down_minutes)
        assert ra.state == rb.state
    p_a = np.array([r.p_kw for r in a])
    p_c = np.array([r.p_kw for r in c])
    assert not np.array_equal(p_a, p_c)


def test_machines_have_independent_random_streams(spec: PlantSpec) -> None:
    """Changing m1's commands must not change m2/m3's realisation (common random numbers)."""
    fast = with_reliability(spec, [3.0, 4.0, 2.0], [0.5, 0.5, 0.5])
    day = make_day(fast)
    line_a = ProductionLine(fast, day, seed=3)
    line_b = ProductionLine(fast, day, seed=3)
    for _ in range(fast.time.horizon_steps):
        ra = line_a.advance([1.0, 1.0, 1.0])
        rb = line_b.advance([0.2, 1.0, 1.0])
        np.testing.assert_array_equal(ra.p_kw[1:], rb.p_kw[1:])
        np.testing.assert_array_equal(ra.units[1:], rb.units[1:])


@pytest.mark.parametrize("r", [0.0, 0.03, 0.1, 1 / 3, 0.5, 0.62, 0.97, 1.0])
def test_run_fraction_to_minutes_units_power_heat(reliable_spec: PlantSpec, r: float) -> None:
    spec = reliable_spec
    day = make_day(spec)
    line = ProductionLine(spec, day, seed=5)
    t_test = spec.time.step_of_hour(10.0)  # inside every machine's allowed window
    for _ in range(t_test):
        line.advance([0.0, 0.0, 0.0])
    res = line.advance([r, r, r])
    assert res.t == t_test
    step_min = spec.time.step_minutes
    expected_min = round(step_min * r)
    np.testing.assert_allclose(res.run_minutes, expected_min, atol=1e-9)
    np.testing.assert_allclose(res.run_minutes_cmd, expected_min)
    np.testing.assert_allclose(res.run_frac_applied, expected_min / step_min, atol=1e-12)
    np.testing.assert_allclose(res.down_minutes, 0.0)
    assert res.p_kw_minute.shape == (3, step_min)

    for i, m in enumerate(spec.machines):
        # Units: rate/60 per running minute, +/- RATE_NOISE_FRAC.
        nominal_units = m.units_per_hour / 60.0 * expected_min
        assert nominal_units * (1 - RATE_NOISE_FRAC) - 1e-12 <= res.units[i]
        assert res.units[i] <= nominal_units * (1 + RATE_NOISE_FRAC) + 1e-12
        # Power: running minutes at p_run +/- 3 %, the rest at p_idle exactly.
        lo = (expected_min * m.p_run_kw * (1 - POWER_NOISE_FRAC) + (step_min - expected_min)
              * m.p_idle_kw) / step_min
        hi = (expected_min * m.p_run_kw * (1 + POWER_NOISE_FRAC) + (step_min - expected_min)
              * m.p_idle_kw) / step_min
        assert lo - 1e-9 <= res.p_kw[i] <= hi + 1e-9
        idle_minutes = res.p_kw_minute[i, expected_min:]
        np.testing.assert_allclose(idle_minutes, m.p_idle_kw)
        # Heat to chilled water.
        np.testing.assert_allclose(res.heat_kw_th[i], m.heat_to_chw_frac * res.p_kw[i])
        np.testing.assert_allclose(
            res.heat_kw_th_minute[i], m.heat_to_chw_frac * res.p_kw_minute[i]
        )
    expected_state = RUN if expected_min == step_min else IDLE
    assert res.state == (expected_state,) * 3
    np.testing.assert_allclose(res.units_cum, res.units)


def test_long_run_means_match_nominal(reliable_spec: PlantSpec) -> None:
    """Noise is zero-mean: a day at full run averages to p_run and units_per_hour."""
    spec = reliable_spec
    day = make_day(spec, allowed_override={m: np.ones(96, dtype=bool) for m in MACHINE_IDS})
    line = ProductionLine(spec, day, seed=1)
    results = [line.advance([1.0, 1.0, 1.0]) for _ in range(spec.time.horizon_steps)]
    p_mean = np.mean([r.p_kw for r in results], axis=0)
    hours = spec.time.horizon_steps * spec.time.dt_h
    for i, m in enumerate(spec.machines):
        # Per-minute uniform noise: std of the day mean is ~3%/sqrt(3)/sqrt(1440) = 0.05 %.
        assert p_mean[i] == pytest.approx(m.p_run_kw, rel=3e-3)
        assert results[-1].units_cum[i] == pytest.approx(m.units_per_hour * hours, rel=2e-3)
    np.testing.assert_allclose(
        results[-1].units_cum, np.sum([r.units for r in results], axis=0), rtol=1e-12
    )


def test_allowed_hours_interlock(reliable_spec: PlantSpec) -> None:
    spec = reliable_spec
    line = ProductionLine(spec, make_day(spec), seed=2)
    for t in range(spec.time.horizon_steps):
        res = line.advance([1.0, 1.0, 1.0])
        h = step_hour(spec, t)
        for i, m in enumerate(spec.machines):
            allowed = m.allowed_hours[0] <= h < m.allowed_hours[1]
            if allowed:
                assert res.run_minutes[i] == pytest.approx(spec.time.step_minutes)
                assert res.state[i] == RUN
            else:
                assert res.run_minutes_cmd[i] == 0.0
                assert res.run_minutes[i] == 0.0
                assert res.units[i] == 0.0
                assert res.p_kw[i] == pytest.approx(m.p_idle_kw)
                assert res.state[i] == IDLE


def test_interlock_uses_day_masks(reliable_spec: PlantSpec) -> None:
    """A custom window in day.allowed_steps overrides the spec's allowed_hours."""
    spec = reliable_spec
    mask = np.ones(spec.time.horizon_steps, dtype=bool)
    mask[10:20] = False
    line = ProductionLine(spec, make_day(spec, allowed_override={"m1": mask}), seed=2)
    for t in range(30):
        res = line.advance([1.0, 0.0, 0.0])
        assert (res.run_minutes[0] > 0) == bool(mask[t])


def test_breakdown_statistics_match_mtbf_mttr(spec: PlantSpec) -> None:
    """Accelerated reliability (MTBF / 20, real MTTR) over 500 simulated days.

    Estimators (exponential MLE): MTBF = run hours / failures, MTTR = down hours / failures.
    With >= ~350 failures per machine the relative standard error is <= ~5.5 %, so the 20 %
    tolerance is more than 3.5 sigma and the seeded run is deterministic. m2 runs half of each
    step to check that the failure clock advances only while running (MTBF is in operating
    hours).
    """
    mtbf = [m.mtbf_hours / 20.0 for m in spec.machines]
    mttr = [m.mttr_hours for m in spec.machines]
    fast = with_reliability(spec, mtbf, mttr)
    day = make_day(fast)
    line = ProductionLine(fast, day, seed=2024)
    cmd = np.array([1.0, 0.5, 1.0])
    run_min = np.zeros(3)
    down_min = np.zeros(3)
    n_days = 500
    for _ in range(n_days):
        line.start_day(day)
        for _ in range(fast.time.horizon_steps):
            res = line.advance(cmd)
            run_min += res.run_minutes
            down_min += res.down_minutes
            # a machine that is down cannot run in the same minute
            assert np.all(res.run_minutes + res.down_minutes <= fast.time.step_minutes + 1e-9)

    for i, mid in enumerate(MACHINE_IDS):
        events = [b for b in line.breakdowns if b.machine_id == mid]
        n_fail = len(events)
        assert n_fail >= 300, (mid, n_fail)
        mtbf_est = run_min[i] / 60.0 / n_fail
        mttr_est = down_min[i] / 60.0 / n_fail
        assert mtbf_est == pytest.approx(mtbf[i], rel=0.20), (mid, mtbf_est)
        assert mttr_est == pytest.approx(mttr[i], rel=0.20), (mid, mttr_est)
        # Repair durations are exponential with mean MTTR (KS test on sampled durations).
        durations_h = np.array([b.repair_minutes for b in events]) / 60.0
        assert stats.kstest(durations_h, "expon", args=(0, mttr[i])).pvalue > 0.01


def test_breakdown_statistics_real_spec(spec: PlantSpec) -> None:
    """Real MTBF / MTTR over 1000 days: >= ~80 failures per machine, 35 % tolerance (~3 sigma)."""
    day = make_day(spec)
    line = ProductionLine(spec, day, seed=99)
    run_min = np.zeros(3)
    down_min = np.zeros(3)
    for _ in range(1000):
        line.start_day(day)
        for _ in range(spec.time.horizon_steps):
            res = line.advance([1.0, 1.0, 1.0])
            run_min += res.run_minutes
            down_min += res.down_minutes
    for i, m in enumerate(spec.machines):
        n_fail = sum(b.machine_id == m.id for b in line.breakdowns)
        assert n_fail >= 60
        assert run_min[i] / 60.0 / n_fail == pytest.approx(m.mtbf_hours, rel=0.35)
        assert down_min[i] / 60.0 / n_fail == pytest.approx(m.mttr_hours, rel=0.35)


def test_no_failures_while_idle(spec: PlantSpec) -> None:
    fragile = with_reliability(spec, [0.01] * 3, [0.5] * 3)  # 36 s MTBF while running
    line = ProductionLine(fragile, make_day(fragile), seed=0)
    for _ in range(fragile.time.horizon_steps):
        res = line.advance([0.0, 0.0, 0.0])
        assert res.state == (IDLE, IDLE, IDLE)
    assert line.breakdowns == []


def test_down_machine_cannot_run_and_repair_continues(spec: PlantSpec) -> None:
    fragile = with_reliability(spec, [0.05, 1e12, 1e12], [3.0, 1.0, 1.0])
    line = ProductionLine(fragile, make_day(fragile), seed=4)
    res = line.advance([1.0, 0.0, 0.0])
    assert len(line.breakdowns) >= 1
    first = line.breakdowns[0]
    assert first.machine_id == "m1" and first.day_step == 0
    # The machine ran only until it failed.
    assert res.run_minutes[0] == pytest.approx(first.t_fail_min, abs=1e-9)
    assert res.run_minutes[0] < fragile.time.step_minutes
    # While the repair lasts, the run command is ignored and the machine draws idle power.
    step_min = fragile.time.step_minutes
    t = 1
    while (t + 1) * step_min <= first.t_repaired_min:
        r = line.advance([1.0, 0.0, 0.0])
        assert r.state[0] == DOWN
        assert r.run_minutes[0] == 0.0
        assert r.down_minutes[0] == pytest.approx(step_min)
        assert r.units[0] == 0.0
        assert r.p_kw[0] == pytest.approx(fragile.machines[0].p_idle_kw)
        t += 1
    assert line.is_down("m1") or line.now_min >= first.t_repaired_min


def test_forced_down_hook_and_override(reliable_spec: PlantSpec) -> None:
    spec = reliable_spec
    calls: list[tuple[str, int]] = []

    def hook(machine_id: str, step: int) -> bool:
        calls.append((machine_id, step))
        return machine_id == "m1" and 10 <= step < 20

    line = ProductionLine(spec, make_day(spec), seed=1, forced_down=hook)
    m1 = spec.machines[0]
    for t in range(30):
        override = [False, t == 25, False]
        res = line.advance([1.0, 1.0, 1.0], forced_down=override)
        if 10 <= t < 20:
            assert res.state[0] == DOWN
            assert res.run_minutes[0] == 0.0
            assert res.units[0] == 0.0
            assert res.down_minutes[0] == pytest.approx(spec.time.step_minutes)
            assert res.p_kw[0] == pytest.approx(m1.p_idle_kw)
        else:
            assert res.state[0] == RUN
            assert res.run_minutes[0] == pytest.approx(spec.time.step_minutes)
        if t == 25:
            assert res.state[1] == DOWN and res.units[1] == 0.0
    assert ("m1", 0) in calls and ("m3", 29) in calls
    assert line.breakdowns == []  # forced downs are not random breakdowns


def test_start_day_resets_counters_and_keeps_condition(spec: PlantSpec) -> None:
    fragile = with_reliability(spec, [0.05, 1e12, 1e12], [100.0, 1.0, 1.0])
    day = make_day(fragile)
    line = ProductionLine(fragile, day, seed=4)
    for _ in range(fragile.time.horizon_steps):
        last = line.advance([1.0, 0.0, 0.0])
    assert line.t == fragile.time.horizon_steps
    with pytest.raises(RuntimeError):
        line.advance([0.0, 0.0, 0.0])
    assert last.units_cum[0] > 0
    repaired_at = line.breakdowns[-1].t_repaired_min
    line.start_day(day)
    assert line.t == 0
    np.testing.assert_array_equal(line.units_cum, 0.0)
    if repaired_at > line.now_min:  # a long repair carries over midnight
        assert line.state[0] == DOWN
        res = line.advance([1.0, 0.0, 0.0])
        assert res.state[0] == DOWN and res.units[0] == 0.0


def test_input_validation(reliable_spec: PlantSpec) -> None:
    line = ProductionLine(reliable_spec, make_day(reliable_spec), seed=0)
    with pytest.raises(ValueError):
        line.advance([1.0, 1.0])
    with pytest.raises(ValueError):
        line.advance([np.nan, 0.0, 0.0])
    with pytest.raises(ValueError):
        line.advance([0.0, 0.0, 0.0], forced_down=[True])
    res = line.advance([1.7, -0.3, 0.0])  # clipped to [0, 1]
    assert res.run_minutes_cmd[0] == reliable_spec.time.step_minutes
    assert res.run_minutes_cmd[1] == 0.0


def test_missing_day_mask_falls_back_to_spec_hours(reliable_spec: PlantSpec) -> None:
    spec = reliable_spec
    day = make_day(spec)
    masks = {k: v for k, v in day.allowed_steps.items() if k != "m2"}
    day_no_m2 = DayContext(
        date=day.date,
        frame=day.frame,
        actual=day.actual,
        quotas=day.quotas,
        deadline_step=day.deadline_step,
        allowed_steps=masks,
    )
    line = ProductionLine(spec, day_no_m2, seed=0)
    ran = np.array([line.advance([0.0, 1.0, 0.0]).run_minutes[1] > 0 for _ in range(96)])
    np.testing.assert_array_equal(ran, day.allowed_steps["m2"])


def test_bad_mask_shape_rejected(reliable_spec: PlantSpec) -> None:
    day = make_day(reliable_spec, allowed_override={"m1": np.ones(10, dtype=bool)})
    with pytest.raises(ValueError):
        ProductionLine(reliable_spec, day, seed=0)
