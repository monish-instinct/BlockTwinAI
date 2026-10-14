"""Tests for veritwin.plant.chiller: EIR curves, ChillerUnit performance, ChillerPlant PLC logic."""

from __future__ import annotations

import math

import numpy as np
import pytest

from veritwin.plant.chiller import (
    CAP_FT_COEFFS,
    CD_INTERCEPT,
    CD_SLOPE,
    EIR_FPLR_COEFFS,
    EIR_FT_COEFFS,
    ChillerCurves,
    ChillerPlant,
    ChillerUnit,
)
from veritwin.spec import PlantSpec, load_spec


@pytest.fixture(scope="module")
def spec() -> PlantSpec:
    return load_spec()


@pytest.fixture()
def unit(spec: PlantSpec) -> ChillerUnit:
    return ChillerUnit(spec.chillers, fouling_cop_loss=spec.faults.chiller_fouling_cop_loss)


def _fast_ramp_spec(spec: PlantSpec) -> PlantSpec:
    """Same plant with an effectively unlimited ramp, to test staging and timers in isolation."""
    return spec.model_copy(
        update={"chillers": spec.chillers.model_copy(update={"ramp_kw_th_per_step": 1e6})}
    )


# ---- curves -------------------------------------------------------------------------------------
def test_raw_published_curves_are_unity_at_ahri_rating(spec: PlantSpec) -> None:
    """Transcription check: the published set is ~1.0 at AHRI 550/590 (6.67 / 29.44 degC)."""
    def bq(c: tuple[float, ...], x: float, y: float) -> float:
        return c[0] + c[1] * x + c[2] * x * x + c[3] * y + c[4] * y * y + c[5] * x * y

    assert bq(CAP_FT_COEFFS, 6.67, 29.44) == pytest.approx(1.0, abs=0.01)
    assert bq(EIR_FT_COEFFS, 6.67, 29.44) == pytest.approx(1.0, abs=0.01)
    assert sum(EIR_FPLR_COEFFS) == pytest.approx(1.0, abs=0.02)


def test_curves_renormalised_at_reference(spec: PlantSpec) -> None:
    c = ChillerCurves.from_spec(spec.chillers)
    ch = spec.chillers
    assert c.cap_ft(ch.ref_t_chws_c, ch.ref_t_cws_c) == pytest.approx(1.0, abs=1e-12)
    assert c.eir_ft(ch.ref_t_chws_c, ch.ref_t_cws_c) == pytest.approx(1.0, abs=1e-12)
    assert c.eir_fplr(1.0) == pytest.approx(1.0, abs=1e-12)


def test_curves_vectorised_match_scalar(spec: PlantSpec) -> None:
    c = ChillerCurves.from_spec(spec.chillers)
    x = np.array([5.5, 6.7, 9.0])
    y = np.array([22.0, 29.4, 33.0])
    vec = c.eir_ft(x, y)
    assert isinstance(vec, np.ndarray)
    assert vec == pytest.approx([c.eir_ft(float(a), float(b)) for a, b in zip(x, y, strict=True)])


def test_extrapolation_above_fit_range_is_monotone(spec: PlantSpec) -> None:
    """Above the published t_cws limit capacity keeps falling and EIR keeps rising."""
    c = ChillerCurves.from_spec(spec.chillers)
    y = np.linspace(26.0, 35.0, 46)
    for x in (spec.chillers.t_chws_min_c, spec.chillers.ref_t_chws_c, spec.chillers.t_chws_max_c):
        assert np.all(np.diff(c.cap_ft(x, y)) < 0)
        assert np.all(np.diff(c.eir_ft(x, y)) > 0)
        assert np.all(c.cap_ft(x, y) > 0.7)


# ---- unit performance ---------------------------------------------------------------------------
def test_cop_at_reference_full_load_matches_ref_cop(spec: PlantSpec, unit: ChillerUnit) -> None:
    ch = spec.chillers
    cop = unit.cop(ch.capacity_kw_th, ch.ref_t_chws_c, ch.ref_t_cws_c)
    assert abs(cop - ch.ref_cop) / ch.ref_cop < 0.01
    op = unit.operate(ch.capacity_kw_th, ch.ref_t_chws_c, ch.ref_t_cws_c)
    assert op.q_kw_th == pytest.approx(ch.capacity_kw_th)
    assert op.plr == pytest.approx(1.0)
    assert op.cop == pytest.approx(ch.ref_cop, rel=0.01)
    assert not op.cycling


def test_cop_at_half_load_is_below_full_load(spec: PlantSpec, unit: ChillerUnit) -> None:
    """Constant-speed centrifugal: fixed losses make 50 % load less efficient than full load."""
    ch = spec.chillers
    cop50 = unit.cop(0.5 * ch.capacity_kw_th, ch.ref_t_chws_c, ch.ref_t_cws_c)
    assert 0.85 * ch.ref_cop < cop50 < ch.ref_cop
    assert cop50 == pytest.approx(5.02, abs=0.02)  # regression on the published curve set


def test_cop_rises_with_chilled_water_temperature(spec: PlantSpec, unit: ChillerUnit) -> None:
    ch = spec.chillers
    t_chws = np.linspace(ch.t_chws_min_c, ch.t_chws_max_c, 15)
    t_cws = np.linspace(18.0, 35.0, 18)
    for y in t_cws:
        for plr in (0.3, 0.5, 0.8, 1.0):  # fixed part-load ratio
            cap = unit.available_capacity_kw(t_chws, y)
            assert np.all(np.diff(unit.cop(plr * cap, t_chws, y)) > 0)
        for q in (175.0, 250.0, ch.capacity_kw_th * 0.95):  # fixed load, unit loaded
            cap = unit.available_capacity_kw(t_chws, y)
            mask = (q >= ch.min_plr * cap) & (q <= cap)
            cop = unit.cop(q, t_chws[mask], y)
            assert np.all(np.diff(cop) > 0)


def test_cop_falls_with_wet_bulb(spec: PlantSpec, unit: ChillerUnit) -> None:
    ch = spec.chillers
    plant = ChillerPlant(spec)
    wet_bulb = np.linspace(12.0, 31.0, 39)
    t_cws = np.array([plant.condenser_water_in_c(w) for w in wet_bulb])
    for x in np.linspace(ch.t_chws_min_c, ch.t_chws_max_c, 8):
        for plr in (0.3, 0.6, 1.0):
            cap = unit.available_capacity_kw(x, t_cws)
            assert np.all(np.diff(unit.cop(plr * cap, x, t_cws)) < 0)
        for q in (30.0, 105.0, 175.0, 250.0):  # fixed loads, including the cycling band
            cop = unit.cop(q, x, t_cws)
            assert np.all(np.diff(cop) < 0)


def test_power_monotonic_and_continuous_in_load(spec: PlantSpec, unit: ChillerUnit) -> None:
    ch = spec.chillers
    for x, y in ((ch.ref_t_chws_c, ch.ref_t_cws_c), (5.5, 32.0), (9.0, 22.0)):
        cap = unit.available_capacity_kw(x, y)
        q = np.linspace(0.0, cap, 401)
        p = unit.compressor_power_kw(q, x, y)
        assert p[0] == 0.0
        assert np.all(np.diff(p) > 0)
        # continuity at min_plr (cycling and loaded branches meet)
        q_min = ch.min_plr * cap
        below = unit.compressor_power_kw(q_min * (1 - 1e-9), x, y)
        above = unit.compressor_power_kw(q_min, x, y)
        assert below == pytest.approx(above, rel=1e-6)


def test_cycling_below_min_plr(spec: PlantSpec, unit: ChillerUnit) -> None:
    ch = spec.chillers
    x, y = ch.ref_t_chws_c, ch.ref_t_cws_c
    cap = unit.available_capacity_kw(x, y)
    q_min = ch.min_plr * cap
    p_min = unit.compressor_power_kw(q_min, x, y)
    cop_min = q_min / p_min
    op = unit.operate(0.5 * q_min, x, y)
    assert op.cycling
    assert op.q_kw_th == pytest.approx(0.5 * q_min)  # load still delivered
    lf = 0.5
    assert op.p_kw == pytest.approx((CD_INTERCEPT + CD_SLOPE * lf) * lf * p_min)
    assert op.cop < cop_min
    # penalty bounded by the AHRI degradation coefficient at LF -> 0
    tiny = unit.operate(1e-6 * q_min, x, y)
    assert tiny.cop == pytest.approx(cop_min / CD_INTERCEPT, rel=1e-4)
    assert not unit.operate(q_min * 1.01, x, y).cycling


def test_fouling_reduces_cop_not_capacity(spec: PlantSpec, unit: ChillerUnit) -> None:
    ch = spec.chillers
    loss = spec.faults.chiller_fouling_cop_loss
    x, y = ch.ref_t_chws_c, ch.ref_t_cws_c
    cap_clean = unit.available_capacity_kw(x, y)
    for f in (0.0, 0.5, 1.0):
        unit.fouling = f
        cop = unit.cop(ch.capacity_kw_th, x, y)
        assert cop == pytest.approx(ch.ref_cop * (1 - loss * f), rel=1e-12)
        assert unit.available_capacity_kw(x, y) == pytest.approx(cap_clean)
    unit.fouling = 3.0
    assert unit.fouling == 1.0


def test_operate_capacity_limit_and_setpoint_clip(spec: PlantSpec, unit: ChillerUnit) -> None:
    ch = spec.chillers
    op = unit.operate(2 * ch.capacity_kw_th, 2.0, 33.0)
    assert op.t_chws_c == ch.t_chws_min_c
    assert op.q_kw_th == pytest.approx(op.cap_avail_kw_th)
    assert op.cap_avail_kw_th < ch.capacity_kw_th  # hot condenser, cold supply
    assert op.q_shortfall_kw_th == pytest.approx(2 * ch.capacity_kw_th - op.cap_avail_kw_th)
    assert unit.operate(100.0, 20.0, 25.0).t_chws_c == ch.t_chws_max_c


def test_condenser_leaving_temperature(spec: PlantSpec, unit: ChillerUnit) -> None:
    ch = spec.chillers
    op = unit.operate(ch.capacity_kw_th, ch.ref_t_chws_c, ch.ref_t_cws_c)
    rise = op.t_cws_out_c - op.t_cws_in_c
    assert 4.5 < rise < 6.0  # ~10 degF range at the AHRI 3 gpm/ton condenser flow
    assert unit.operate(0.0, ch.ref_t_chws_c, ch.ref_t_cws_c).t_cws_out_c == op.t_cws_in_c


def test_unit_rejects_non_finite(unit: ChillerUnit) -> None:
    with pytest.raises(ValueError):
        unit.operate(math.nan, 6.7, 29.4)


# ---- plant controller ---------------------------------------------------------------------------
def test_ramp_limit_per_step(spec: PlantSpec) -> None:
    ch = spec.chillers
    plant = ChillerPlant(spec)
    total = ch.total_capacity_kw_th
    delivered = []
    for _ in range(5):
        r = plant.step(total, ch.ref_t_chws_c, 20.0)
        delivered.append(r.q_delivered_kw)
    steps = np.diff([0.0, *delivered])
    assert np.all(steps <= ch.ramp_kw_th_per_step + 1e-9)
    assert delivered[0] == pytest.approx(ch.ramp_kw_th_per_step)
    # down-ramp
    r = plant.step(0.0, ch.ref_t_chws_c, 20.0)
    assert delivered[-1] - r.q_delivered_kw == pytest.approx(ch.ramp_kw_th_per_step)


def _step_means(
    plant: ChillerPlant, q_cmd: float, t_wb: float, dt_s: float, step_s: float
) -> dict[str, object]:
    """Run one planning step as calls of dt_s; return step means and end-of-step flags."""
    n = round(step_s / dt_s)
    rs = [plant.step(q_cmd, 6.7, t_wb, dt_s=dt_s) for _ in range(n)]
    return {
        "targets": [r.q_target_kw for r in rs],
        "q": float(np.mean([r.q_delivered_kw for r in rs])),
        "p": np.mean([r.p_chillers_kw for r in rs], axis=0),
        "aux": float(np.mean([r.p_aux_kw for r in rs])),
        "on": rs[-1].on,
        "ref": rs[0].q_ref_kw,
    }


def test_ramp_band_held_over_substeps(spec: PlantSpec) -> None:
    """Review finding: with 60 s calls a twin-feasible +250 kW step must be delivered as a
    +250 kW step mean, not as a ramp inside the step."""
    ch = spec.chillers
    step_s = spec.time.step_minutes * 60.0
    dt = float(spec.time.emulator_substep_seconds)
    plant = ChillerPlant(spec)
    first = _step_means(plant, 250.0, 24.0, dt, step_s)
    assert first["targets"] == pytest.approx([250.0] * round(step_s / dt))
    assert first["q"] == pytest.approx(250.0)
    assert plant.q_prev_kw == pytest.approx(250.0)  # the twin's q_ch_prev_kw after the step
    second = _step_means(plant, 500.0, 24.0, dt, step_s)
    assert second["ref"] == pytest.approx(250.0)
    assert second["q"] == pytest.approx(500.0)
    # a command beyond the ramp is held at the band edge for the whole step
    third = _step_means(plant, 0.0, 24.0, dt, step_s)
    assert third["q"] == pytest.approx(500.0 - ch.ramp_kw_th_per_step)


def test_ramp_identical_for_substeps_and_steps(spec: PlantSpec) -> None:
    """The same command schedule gives the same per-step targets, step-mean cooling, compressor
    and aux power and end-of-step staging with 60 s calls as with 900 s calls."""
    step_s = spec.time.step_minutes * 60.0
    schedule = [(600.0, 24.0), (600.0, 25.0), (700.0, 26.0), (100.0, 26.0), (0.0, 25.0),
                (0.0, 24.0), (450.0, 23.0), (300.0, 23.0), (700.0, 27.0), (50.0, 27.0),
                (350.0, 22.0), (0.0, 21.0)]
    coarse, fine = ChillerPlant(spec), ChillerPlant(spec)
    for q_cmd, t_wb in schedule:
        a = _step_means(coarse, q_cmd, t_wb, step_s, step_s)
        b = _step_means(fine, q_cmd, t_wb, float(spec.time.emulator_substep_seconds), step_s)
        assert b["targets"] == pytest.approx([a["targets"][0]] * len(b["targets"]))
        assert b["q"] == pytest.approx(a["q"], abs=1e-9)
        assert b["p"] == pytest.approx(a["p"], abs=1e-9)
        assert b["aux"] == pytest.approx(a["aux"], abs=1e-9)
        assert b["on"] == a["on"]
        assert fine.q_prev_kw == pytest.approx(coarse.q_prev_kw, abs=1e-9)


def test_ramp_band_fixed_within_step(spec: PlantSpec) -> None:
    """A command change inside a step is clipped to the band fixed at the step start."""
    ch = spec.chillers
    r = ch.ramp_kw_th_per_step
    plant = ChillerPlant(spec, q_prev_kw=300.0)
    assert plant.q_prev_kw == 300.0
    assert plant.ramp_band_kw == (300.0 - r, 300.0 + r)
    dt = 60.0
    for _ in range(5):
        assert plant.step(0.0, ch.ref_t_chws_c, 22.0, dt_s=dt).q_target_kw == pytest.approx(
            300.0 - r)
    for _ in range(10):  # the reference does not move to the low output delivered so far
        res = plant.step(ch.total_capacity_kw_th, ch.ref_t_chws_c, 22.0, dt_s=dt)
        assert res.q_target_kw == pytest.approx(300.0 + r)
        assert res.q_ref_kw == 300.0
    mean = (5 * (300.0 - r) + 10 * (300.0 + r)) / 15
    assert plant.q_prev_kw == pytest.approx(mean)
    assert plant.q_last_kw == pytest.approx(300.0 + r)


def test_ramp_with_calls_longer_than_a_step(spec: PlantSpec) -> None:
    """A 30-min call is one group bounded by one ramp, so consecutive step means never differ
    by more than the twin's per-step ramp."""
    ch = spec.chillers
    plant = ChillerPlant(spec)
    out = [plant.step(ch.total_capacity_kw_th, ch.ref_t_chws_c, 22.0, dt_s=1800.0).q_delivered_kw
           for _ in range(3)]
    assert out == pytest.approx([250.0, 500.0, 700.0])


def test_staging_and_equal_split(spec: PlantSpec) -> None:
    s = _fast_ramp_spec(spec)
    ch = s.chillers
    plant = ChillerPlant(s)
    r = plant.step(300.0, ch.ref_t_chws_c, 22.0)
    assert r.on == (1, 0)
    assert r.q_delivered_kw == pytest.approx(300.0)
    r = plant.step(500.0, ch.ref_t_chws_c, 22.0)
    assert r.on == (1, 1)
    assert r.q_units_kw == pytest.approx((250.0, 250.0))
    assert r.p_chillers_kw[0] == pytest.approx(r.p_chillers_kw[1])
    assert r.p_aux_kw == pytest.approx(2 * ch.aux_kw_per_chiller_on)
    assert r.t_cws_in_c == pytest.approx(22.0 + ch.tower_approach_k)
    assert r.q_shortfall_kw == pytest.approx(0.0)
    assert r.p_total_kw == pytest.approx(sum(r.p_chillers_kw) + r.p_aux_kw)
    # stage down once min-on has elapsed
    plant.step(500.0, ch.ref_t_chws_c, 22.0)
    r = plant.step(200.0, ch.ref_t_chws_c, 22.0)
    assert r.n_on == 1
    assert r.q_delivered_kw == pytest.approx(200.0)


def test_min_on_timer_holds_unit(spec: PlantSpec) -> None:
    s = _fast_ramp_spec(spec)
    ch = s.chillers
    plant = ChillerPlant(s)
    dt = spec.time.step_minutes * 60.0
    assert plant.step(300.0, ch.ref_t_chws_c, 22.0, dt_s=dt).on == (1, 0)
    held = math.ceil(ch.min_on_minutes * 60 / dt) - 1  # further steps the unit must stay on
    for _ in range(held):
        r = plant.step(0.0, ch.ref_t_chws_c, 22.0, dt_s=dt)
        assert r.on == (1, 0)
        assert r.q_delivered_kw == 0.0
        assert r.p_chillers_kw[0] == 0.0  # compressor cycled off at zero load
        assert r.p_aux_kw == ch.aux_kw_per_chiller_on  # still enabled
    r = plant.step(0.0, ch.ref_t_chws_c, 22.0, dt_s=dt)
    assert r.on == (0, 0)
    assert r.p_aux_kw == 0.0


def test_min_off_timer_delays_restart(spec: PlantSpec) -> None:
    s = _fast_ramp_spec(spec)
    ch = s.chillers
    dt = 60.0
    plant = ChillerPlant(s, q_prev_kw=ch.total_capacity_kw_th)  # both on, timers satisfied
    assert plant.on == (1, 1)
    plant.step(0.0, ch.ref_t_chws_c, 22.0, dt_s=dt)
    assert plant.on == (0, 0)
    n_wait = 0
    while True:
        r = plant.step(300.0, ch.ref_t_chws_c, 22.0, dt_s=dt)
        if r.n_on:
            break
        assert r.q_delivered_kw == 0.0
        assert r.q_shortfall_kw == pytest.approx(300.0)
        n_wait += 1
        assert n_wait < 1000
    # restart allowed exactly when min_off has elapsed
    assert (n_wait + 1) * dt == pytest.approx(ch.min_off_minutes * 60.0)
    assert r.q_delivered_kw == pytest.approx(300.0)


def test_lead_lag_rotation_by_run_hours(spec: PlantSpec) -> None:
    s = _fast_ramp_spec(spec)
    ch = s.chillers
    plant = ChillerPlant(s)
    for _ in range(4):
        assert plant.step(300.0, ch.ref_t_chws_c, 22.0).on == (1, 0)
    plant.step(0.0, ch.ref_t_chws_c, 22.0)
    assert plant.on == (0, 0)
    plant.step(0.0, ch.ref_t_chws_c, 22.0)
    r = plant.step(300.0, ch.ref_t_chws_c, 22.0)
    assert r.on == (0, 1)  # the unit with fewer run hours leads
    assert plant.starts == (1, 1)
    assert plant.run_hours[0] == pytest.approx(1.0)


def test_plant_cycling_at_low_load(spec: PlantSpec) -> None:
    s = _fast_ramp_spec(spec)
    ch = s.chillers
    plant = ChillerPlant(s)
    r = plant.step(50.0, ch.ref_t_chws_c, 22.0)
    assert r.on == (1, 0)
    assert r.cycling == (True, False)
    assert r.q_delivered_kw == pytest.approx(50.0)
    assert math.isnan(r.cop[1])


def test_capacity_shortfall_on_hot_day(spec: PlantSpec) -> None:
    s = _fast_ramp_spec(spec)
    ch = s.chillers
    plant = ChillerPlant(s)
    r = plant.step(ch.total_capacity_kw_th, ch.t_chws_min_c, 30.0)
    assert r.n_on == ch.count
    assert r.q_delivered_kw == pytest.approx(sum(r.cap_avail_kw))
    assert r.q_delivered_kw < ch.total_capacity_kw_th
    assert r.q_shortfall_kw == pytest.approx(ch.total_capacity_kw_th - r.q_delivered_kw)


def test_plant_fouling_argument(spec: PlantSpec) -> None:
    s = _fast_ramp_spec(spec)
    ch = s.chillers
    plant = ChillerPlant(s)
    r = plant.step(500.0, ch.ref_t_chws_c, 22.0, fouling=(1.0, 0.0))
    loss = spec.faults.chiller_fouling_cop_loss
    assert r.p_chillers_kw[0] == pytest.approx(r.p_chillers_kw[1] / (1 - loss))
    assert r.cop[0] == pytest.approx(r.cop[1] * (1 - loss))


def test_command_clipped_and_inputs_checked(spec: PlantSpec) -> None:
    s = _fast_ramp_spec(spec)
    ch = s.chillers
    plant = ChillerPlant(s)
    r = plant.step(-100.0, ch.ref_t_chws_c, 22.0)
    assert r.q_cmd_kw == 0.0 and r.q_delivered_kw == 0.0
    r = plant.step(1e5, 100.0, 22.0)
    assert r.q_cmd_kw == ch.total_capacity_kw_th
    assert r.t_chws_c == ch.t_chws_max_c
    with pytest.raises(ValueError):
        plant.step(100.0, ch.ref_t_chws_c, math.nan)
    with pytest.raises(ValueError):
        plant.step(100.0, ch.ref_t_chws_c, 22.0, dt_s=0.0)
