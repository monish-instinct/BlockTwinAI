"""Tests for the state estimator and twin calibration (contract section G). Offline.

Fast tests use two short synthetic-weather blocks (about 1 s of emulation); the full
Open-Meteo calibration run is marked slow.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from veritwin.data.telemetry import measurement_to_record, tes_node_tag
from veritwin.plant.emulator import PythonPlant
from veritwin.schema import D_X, FaultEvent, X
from veritwin.spec import REPO_ROOT, PlantSpec
from veritwin.twin import calibrate as cal
from veritwin.twin.estimator import StateEstimator, estimate_states, tes_soc_from_nodes
from veritwin.twin.model import TwinModel
from veritwin.twin.params import TwinParams
from veritwin.twin.versioning import load_params_file

TRAIN = (("2025-02-03", 1), ("2025-05-12", 1))
TEST = (("2025-03-17", 1),)


@pytest.fixture(scope="module")
def train(spec: PlantSpec) -> pd.DataFrame:
    return cal.generate_dataset(spec, TRAIN, weather="synthetic", seed=3)


@pytest.fixture(scope="module")
def test_frame(spec: PlantSpec) -> pd.DataFrame:
    return cal.generate_dataset(spec, TEST, weather="synthetic", seed=4)


# ---- estimator ------------------------------------------------------------------------------
def test_tes_soc_from_nodes_matches_plant(spec: PlantSpec, day) -> None:
    plant = PythonPlant(spec, sensor_noise=False)
    plant.reset(day, seed=0, tes_soc=0.37)
    m = plant.truth
    assert m is not None
    assert tes_soc_from_nodes(m.tes_node_temps_c, spec) == pytest.approx(m.tes_soc, abs=1e-9)
    assert math.isnan(tes_soc_from_nodes([np.nan] * spec.storage.nodes, spec))


def test_estimator_fallbacks_and_day_logic(spec: PlantSpec, day) -> None:
    plant = PythonPlant(spec, sensor_noise=False)
    est = StateEstimator(spec)
    x = est.update(plant.reset(day, seed=0))
    assert x.shape == (D_X,)
    u = np.array([400.0, 6.7, 100.0, 1.0, 0.0, 0.0])
    m1 = plant.step(u)
    x1 = est.update(m1)
    assert x1[X["tes_soc"]] == pytest.approx(m1.tes_soc)
    assert x1[X["peak_grid_kw"]] == pytest.approx(m1.p_grid_kw)
    assert x1[X["q_ch_prev_kw"]] == pytest.approx(m1.q_ch_kw)
    m2 = plant.step(u)
    rec = measurement_to_record(m2)
    # bad tank SOC -> from the layer temperatures; bad battery SOC -> integrated power
    rec["tes_soc"] = float("nan")
    q = {"bat_soc": "bad", "units_m1": "bad"}
    x2 = est.update(rec, q)
    assert x2[X["tes_soc"]] == pytest.approx(m2.tes_soc, abs=1e-3)
    e = spec.battery.eff_charge * m2.p_bat_kw * spec.time.dt_h / spec.battery.capacity_kwh
    # (the plant also self-discharges and tapers, so the prediction is close, not exact)
    assert x2[X["bat_soc"]] == pytest.approx(x1[X["bat_soc"]] + e, abs=1e-4)
    assert x2[X["bat_soc"]] == pytest.approx(m2.bat_soc, abs=1e-3)
    assert x2[X["prod_m1"]] == pytest.approx(x1[X["prod_m1"]])  # held
    assert est.fallbacks["tes_soc_from_nodes"] == 1
    # all tank tags bad -> predicted from q_tes
    rec3 = measurement_to_record(plant.step(u))
    for k in range(spec.storage.nodes):
        rec3[tes_node_tag(k + 1, spec.storage.nodes)] = float("nan")
    rec3["tes_soc"] = float("nan")
    x3 = est.update(rec3)
    dq = rec3["q_tes_kw"] * spec.time.dt_h / spec.storage.capacity_kwh_th
    assert x3[X["tes_soc"]] == pytest.approx(x2[X["tes_soc"]] + dq)
    # a counter that drops (sensor glitch) never lowers the estimate
    rec4 = measurement_to_record(plant.step(u))
    rec4["units_m1"] = 0.0
    assert est.update(rec4)[X["prod_m1"]] >= x3[X["prod_m1"]]
    # new day (t == 0): counters and peak restart
    rec5 = dict(rec4, t=0, units_m1=2.0, p_grid_kw=10.0)
    x5 = est.update(rec5)
    assert x5[X["prod_m1"]] == 2.0 and x5[X["peak_grid_kw"]] == 10.0


def test_estimate_states_frame(spec: PlantSpec, train: pd.DataFrame) -> None:
    xs = estimate_states(train, spec)
    assert xs.shape == (len(train), D_X)
    np.testing.assert_allclose(xs[:, X["tes_soc"]], train["tes_soc"].clip(0, 1))
    assert np.all(np.diff(xs[1:97, X["prod_m1"]]) >= 0)


# ---- dataset and windows --------------------------------------------------------------------
def test_dataset_layout_and_reproducible(spec: PlantSpec, train: pd.DataFrame) -> None:
    T = spec.time.horizon_steps
    assert len(train) == len(TRAIN) * (T + 1)
    assert (train["t"] == -1).sum() == len(TRAIN)
    again = cal.generate_dataset(spec, TRAIN[:1], weather="synthetic", seed=3)
    pd.testing.assert_frame_equal(again, train.iloc[: T + 1])
    # the perturbations excite the supply setpoint and both battery directions
    assert train["applied_t_chws_c"].std() > 0.3
    assert (train["applied_p_bat_kw"] > 20).any() and (train["applied_p_bat_kw"] < -20).any()


def test_perturb_plan_stays_in_range(spec: PlantSpec) -> None:
    rng = np.random.default_rng(0)
    plan = np.tile([300.0, 6.7, 0.0, 1.0, 0.5, 0.0], (96, 1))
    u = cal.perturb_plan(plan, spec, rng, cal.PerturbConfig())
    ch, bat = spec.chillers, spec.battery
    assert u.shape == plan.shape
    assert np.all((u[:, 0] >= 0) & (u[:, 0] <= ch.total_capacity_kw_th))
    assert np.all((u[:, 1] >= ch.t_chws_min_c) & (u[:, 1] <= ch.t_chws_max_c))
    assert np.all(np.abs(u[:, 2]) <= bat.p_max_kw)
    assert np.all((u[:, 3:] >= 0) & (u[:, 3:] <= 1))
    assert not np.allclose(u, plan)


def test_windows_resync_and_boundaries(spec: PlantSpec, train: pd.DataFrame) -> None:
    b = cal.window_batch(train, spec, 16)
    T = spec.time.horizon_steps
    assert b.rows.shape[1] == 16
    assert b.n_steps == len(TRAIN) * T  # every step row predicted once, reset rows never
    t = train["t"].to_numpy()
    first = b.rows[:, 0]
    assert np.all(t[first - 1] >= -1) and np.all(t[b.rows[b.mask]] >= 0)
    assert np.all(t[first] % 16 == 0)
    xs = estimate_states(train, spec)
    np.testing.assert_allclose(b.x0[:, X["tes_soc"]], xs[first - 1, X["tes_soc"]])
    # a gap in the telemetry ends a window
    gap = train.drop(train.index[40])
    bg = cal.window_batch(gap, spec, 16)
    assert bg.n_steps == b.n_steps - 2  # the dropped row and the one after it


def test_predict_windows_matches_rollout(spec: PlantSpec, train: pd.DataFrame, day) -> None:
    """The batched window prediction equals TwinModel.rollout from the same measured state."""
    twin = TwinModel(spec, TwinParams.from_spec(spec).replace(cop_scale=0.9))
    b = cal.window_batch(train, spec, 16)
    pred = cal.predict_windows(twin, b)
    j = 3
    rows = b.rows[j]
    s = int(train["t"].to_numpy()[rows[0]])
    T = spec.time.horizon_steps
    u = np.zeros((T, b.u.shape[1]))
    c = np.tile(b.ctx[rows[0]], (T, 1))
    u[s:s + 16] = b.u[rows]
    c[s:s + 16] = b.ctx[rows]
    res = twin.predict(u, None, c, day, start=s, x_start=b.x0[j])
    np.testing.assert_allclose(pred["p_grid_kw"][j].detach().numpy(),
                               res.outputs["p_grid_kw"][0, s:s + 16].numpy(), rtol=1e-12)
    np.testing.assert_allclose(pred["tes_soc"][j].detach().numpy(),
                               res.states[0, s + 1:s + 17, X["tes_soc"]].numpy(), rtol=1e-12)
    np.testing.assert_allclose(pred["bat_soc"][j].detach().numpy(),
                               res.states[0, s + 1:s + 17, X["bat_soc"]].numpy(), rtol=1e-12)


def test_context_from_telemetry(spec: PlantSpec, train: pd.DataFrame) -> None:
    ctx = cal.context_from_telemetry(train, spec)
    assert ctx.shape[0] == len(train) and np.all(np.isfinite(ctx))
    starts = cal.step_start_index(train, spec)
    assert starts[1] == starts[0]  # reset row at 00:00 and the first step start at 00:00
    assert ctx[1, 9] == 0.0 and ctx[2, 9] == 0.25  # hour column


# ---- metrics --------------------------------------------------------------------------------
def test_ashrae_hourly_known_values() -> None:
    idx = pd.date_range("2025-01-01", periods=8, freq="15min", tz="Asia/Kolkata")
    meas = np.array([100.0] * 4 + [200.0] * 4)
    pred = np.array([90.0] * 4 + [210.0] * 4)
    m = cal.ashrae_hourly(meas, pred, idx, 4)
    # hourly errors +10, -10; mean 150; n - p = 1
    assert m["n_hours"] == 2
    assert m["cv_rmse_pct"] == pytest.approx(100 * math.sqrt(200 / 1) / 150)
    assert m["nmbe_pct"] == pytest.approx(0.0)
    m2 = cal.ashrae_hourly(meas, meas * 0.9, idx, 4)
    assert m2["nmbe_pct"] == pytest.approx(100 * 30 / 150)
    # incomplete hours are dropped
    m3 = cal.ashrae_hourly(meas, np.r_[np.nan, pred[1:]], idx, 4)
    assert m3["n_hours"] == 1


def test_ashrae_hourly_zero_mean_is_undefined_not_an_error() -> None:
    """All chillers off over the window: CV / NMBE undefined (NaN), RMSE still reported."""
    idx = pd.date_range("2025-01-01", periods=8, freq="15min", tz="Asia/Kolkata")
    m = cal.ashrae_hourly(np.zeros(8), np.ones(8), idx, 4)
    assert math.isnan(m["cv_rmse_pct"]) and math.isnan(m["nmbe_pct"])
    assert m["rmse"] == pytest.approx(1.0) and m["n_hours"] == 2
    m2 = cal.ashrae_hourly(np.full(8, 1e-6), np.ones(8), idx, 4)  # near zero: no huge values
    assert math.isnan(m2["cv_rmse_pct"])
    m3 = cal.ashrae_hourly(np.full(8, 5.0), np.full(8, 5.0), idx, 4)  # above the floor
    assert m3["cv_rmse_pct"] == pytest.approx(0.0)


def test_evaluate_fails_g14_when_metric_undefined(spec: PlantSpec, test_frame: pd.DataFrame
                                                  ) -> None:
    night = test_frame.copy()
    for i in range(spec.chillers.count):
        night[f"p_chiller{i + 1}_kw"] = 0.0
    m = cal.evaluate(TwinModel(spec), night)
    assert math.isnan(m["chiller"]["cv_rmse_pct"])
    assert m["ashrae_pass"] is False


# ---- evaluation modes -----------------------------------------------------------------------
def test_dataset_records_commanded_plan_and_forecast(spec: PlantSpec, train: pd.DataFrame
                                                     ) -> None:
    step = train["t"].to_numpy() >= 0
    u_cmd = cal.commanded_from_dataset(train, spec)
    u_app = cal.actions_from_telemetry(train, spec)
    assert np.all(np.isfinite(u_cmd))
    assert train.loc[~step, "cmd_q_ch_kw"].isna().all()  # reset rows carry no command
    # the plant's local controllers do not deliver the command exactly (staging, interlocks)
    assert np.abs(u_cmd[step] - u_app[step]).max() > 1.0
    fc = cal.forecast_context_from_dataset(train)
    meas = cal.context_from_telemetry(train, spec)
    assert fc.shape == meas.shape and np.all(np.isfinite(fc))
    from veritwin.schema import C
    assert not np.allclose(fc[step, C["base_load_kw"]], meas[step, C["base_load_kw"]])
    plain = train.drop(columns=[c for c in train.columns if c.startswith(("cmd_", "fc_"))])
    with pytest.raises(KeyError):
        cal.commanded_from_dataset(plain, spec)
    with pytest.raises(KeyError):
        cal.evaluate(TwinModel(spec), plain, actions="commanded")


def test_evaluate_modes_commanded_is_harder_and_discriminates(
    spec: PlantSpec, test_frame: pd.DataFrame
) -> None:
    """On perturbed plans (``test_frame``) the commanded open-loop modes are harder than the
    applied-echo upper bound (partly through plant overrides of perturbed commands) and still
    tell a wrong twin from the right one."""
    good = cal.evaluate_modes(TwinModel(spec), test_frame)
    assert set(good) == set(cal.EVAL_MODES)
    T = spec.time.horizon_steps
    ub = good["applied_resync"]
    for mode in ("commanded_measured_open_loop_day", "commanded_forecast_open_loop_day"):
        m = good[mode]
        assert m["window_steps"] == T and m["actions"] == "commanded"
        assert m["grid"]["cv_rmse_pct"] > ub["grid"]["cv_rmse_pct"]
        assert m["chiller"]["cv_rmse_pct"] > ub["chiller"]["cv_rmse_pct"]
    assert good["commanded_forecast_open_loop_day"]["context"] == "forecast"
    bad_twin = TwinModel(spec, TwinParams.from_spec(spec).replace(cop_scale=0.75))
    bad = cal.evaluate_modes(bad_twin, test_frame, ["commanded_forecast_open_loop_day"])
    g, b = good["commanded_forecast_open_loop_day"], bad["commanded_forecast_open_loop_day"]
    assert abs(b["chiller"]["nmbe_pct"]) > abs(g["chiller"]["nmbe_pct"]) + 5.0
    assert not b["ashrae_pass"]


@pytest.fixture(scope="module")
def plain_frame(spec: PlantSpec) -> pd.DataFrame:
    """Held-out day with unperturbed (rule-based, constraint-respecting) plans."""
    return cal.generate_dataset(spec, TEST, weather="synthetic", seed=4, perturb=None)


def test_unperturbed_plans_are_not_overridden(spec: PlantSpec, plain_frame: pd.DataFrame,
                                              train: pd.DataFrame) -> None:
    """Perturbed plans get overridden by the plant (BMS at SOC bounds, chiller staging);
    the unperturbed held-out plans must not, or commanded-mode metrics measure overrides."""
    ov = cal.command_overrides(plain_frame, spec)
    assert ov["n_steps"] == spec.time.horizon_steps
    assert ov["p_bat_kw"] == 0 and ov["q_ch_kw"] == 0
    ov_p = cal.command_overrides(train, spec)
    assert ov_p["p_bat_kw"] + ov_p["q_ch_kw"] > 0


def test_commanded_modes_near_noise_floor_on_unperturbed_plans(
    spec: PlantSpec, plain_frame: pd.DataFrame
) -> None:
    """The twin shares the emulator's equations: on constraint-respecting plans the nominal
    twin of the fault-free plant is near the noise floor in commanded mode too."""
    m = cal.evaluate_modes(TwinModel(spec), plain_frame)["commanded_measured_open_loop_day"]
    assert m["grid"]["cv_rmse_pct"] < 5.0
    assert m["chiller"]["cv_rmse_pct"] < 2.0
    assert m["bat_soc_mae_open_loop_day"] < 0.02
    assert m["ashrae_pass"]


def test_degraded_plant_commanded_forecast_needs_calibration(spec: PlantSpec) -> None:
    """In the Phase 2+ mode (commanded plan, forecast context, 24 h open loop) on unperturbed
    plans, the nominal twin fails G14 on a fouled-chiller plant and a twin with the true
    degradation passes."""
    fouling = 1.0
    T = spec.time.horizon_steps
    faults = {(0, 0): tuple(
        [FaultEvent("pv_derate", "pv", 0, T, 0.1)]
        + [FaultEvent("chiller_fouling", f"chiller{i + 1}", 0, 1, fouling)
           for i in range(spec.chillers.count)])}
    frame = cal.generate_dataset(spec, TEST, weather="synthetic", seed=5, perturb=None,
                                 faults=faults)
    assert cal.command_overrides(frame, spec)["p_bat_kw"] == 0
    mode = "commanded_forecast_open_loop_day"
    nom = cal.evaluate_modes(TwinModel(spec), frame, [mode])[mode]
    true_p = TwinParams.from_spec(spec).replace(
        cop_scale=1.0 - spec.faults.chiller_fouling_cop_loss * fouling, pv_scale=0.9)
    good = cal.evaluate_modes(TwinModel(spec, true_p), frame, [mode])[mode]
    assert not nom["ashrae_pass"]
    assert nom["chiller"]["nmbe_pct"] > cal.ASHRAE_NMBE_MAX_PCT
    assert good["ashrae_pass"]
    assert abs(good["chiller"]["nmbe_pct"]) < 3.0


def test_g14_margins_report_headroom_and_bias_reduction() -> None:
    def m(cv_g: float, nm_g: float, cv_c: float, nm_c: float, ok: bool) -> dict:
        return {"grid": {"cv_rmse_pct": cv_g, "nmbe_pct": nm_g},
                "chiller": {"cv_rmse_pct": cv_c, "nmbe_pct": nm_c}, "ashrae_pass": ok}
    g = cal.g14_margins(m(5.7, 2.9, 12.1, 10.7, False), m(4.2, -0.2, 1.2, 0.1, True))
    assert g["chiller"]["nmbe_headroom_pp"]["nominal"] == pytest.approx(-0.7)
    assert g["chiller"]["nmbe_headroom_pp"]["calibrated"] == pytest.approx(9.9)
    assert g["chiller"]["bias_reduction_pp"] == pytest.approx(10.6)
    assert g["grid"]["bias_reduction_pp"] == pytest.approx(2.7)
    assert g["grid"]["cv_headroom_pp"]["nominal"] == pytest.approx(24.3)
    assert g["ashrae_pass"] == {"nominal": False, "calibrated": True}


def test_severe_degradation_breaches_g14_clearly(spec: PlantSpec) -> None:
    """The sweep's severe level is not a borderline case: the nominal chiller NMBE is several
    points beyond the 10 % limit, and the true-parameter twin removes almost all of it."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        import calibrate_twin as ct
    finally:
        sys.path.pop(0)
    fouling, pv_derate = ct.DEGRADATION_LEVELS["severe"]
    mod_f, _ = ct.DEGRADATION_LEVELS["moderate"]
    assert min(fouling) > max(mod_f)
    faults = ct.degraded_faults(spec, TEST, fouling, pv_derate)
    kinds = sorted(e.kind for e in faults[(0, 0)])
    assert kinds == ["chiller_fouling"] * spec.chillers.count + ["pv_derate"]
    frame = cal.generate_dataset(spec, TEST, weather="synthetic", seed=5, perturb=None,
                                 faults=faults)
    mode = ct.CITED_MODE
    nom = cal.evaluate_modes(TwinModel(spec), frame, [mode])[mode]
    cop = 1.0 - spec.faults.chiller_fouling_cop_loss * float(np.mean(fouling))
    true_p = TwinParams.from_spec(spec).replace(cop_scale=cop, pv_scale=1.0 - pv_derate)
    good = cal.evaluate_modes(TwinModel(spec, true_p), frame, [mode])[mode]
    g = cal.g14_margins(nom, good)
    assert g["chiller"]["nmbe_headroom_pp"]["nominal"] < -4.0   # > 14 % against 10 %
    assert g["chiller"]["bias_reduction_pp"] > 10.0
    assert g["ashrae_pass"] == {"nominal": False, "calibrated": True}


# ---- calibration ----------------------------------------------------------------------------
def test_default_subset_excludes_non_identifiable_tower_approach() -> None:
    assert "tower_approach_k" in cal.NON_IDENTIFIABLE
    assert not set(cal.NON_IDENTIFIABLE) & set(cal.DEFAULT_SUBSET)
    assert "cop_scale" in cal.DEFAULT_SUBSET and "pv_scale" in cal.DEFAULT_SUBSET


def test_fouling_only_fault_is_attributed_to_cop_not_tower(spec: PlantSpec) -> None:
    """A chiller-only fault (fouling, no tower or PV fault) must move ``cop_scale`` and leave
    the tower approach at nominal (within 0.1 K) and PV at nominal: fitted parameters are read
    as a diagnosis by INT-a recalibration and Phase 3 attribution."""
    fouling = (0.8, 0.6)
    faults = {(b, 0): tuple(FaultEvent("chiller_fouling", f"chiller{i + 1}", 0, 1, f)
                            for i, f in enumerate(fouling[: spec.chillers.count]))
              for b in range(len(TRAIN))}
    frame = cal.generate_dataset(spec, TRAIN, weather="synthetic", seed=11, faults=faults)
    _, res = cal.calibrate(spec, frame, max_seconds=60.0, adam_iters=150, lbfgs_iters=40)
    p = res.params
    nominal = TwinParams.from_spec(spec)
    assert abs(p.tower_approach_k - nominal.tower_approach_k) <= 0.1
    loss = spec.faults.chiller_fouling_cop_loss
    lo, hi = sorted(1.0 - loss * f for f in fouling)
    assert lo - 0.02 <= p.cop_scale <= hi + 0.02
    assert p.pv_scale == pytest.approx(1.0, abs=0.03)
    assert res.loss_after < 0.2 * res.loss_before


def test_fit_params_returns_best_seen_with_large_step(spec: PlantSpec, test_frame: pd.DataFrame
                                                     ) -> None:
    """Adam with a large step oscillates: the returned parameters must be the best scored ones
    (the loss in ``history`` belongs to the parameters it was computed at)."""
    frame = test_frame.iloc[:200]
    subset = ("cop_scale", "tes_capacity_kwh", "aux_kw_per_on")
    for lr in (0.3, 1.0):
        twin = TwinModel(spec, TwinParams.from_spec(spec).replace(cop_scale=0.85))
        b = cal.window_batch(frame, spec, 16)
        res = cal.fit_params(twin, b, subset, adam_iters=40, adam_lr=lr, lbfgs_iters=0,
                             max_seconds=60.0)
        assert res.loss_after <= min(res.history) + 1e-9 * max(1.0, min(res.history))
        assert res.loss_after <= res.loss_before + 1e-12



def test_calibration_recovers_perturbed_parameters(
    spec: PlantSpec, train: pd.DataFrame, test_frame: pd.DataFrame
) -> None:
    wrong = TwinParams.from_spec(spec).replace(cop_scale=0.8, tes_capacity_kwh=2600.0,
                                               aux_kw_per_on=35.0, bat_eff_dis=0.85)
    twin = TwinModel(spec, wrong)
    before = cal.evaluate(twin, test_frame)
    subset = ("cop_scale", "tes_capacity_kwh", "aux_kw_per_on", "bat_eff_dis")
    res = cal.calibrate_window(twin, train, subset, max_seconds=15.0)
    p = res.params
    assert p.cop_scale == pytest.approx(1.0, abs=0.02)
    assert p.tes_capacity_kwh == pytest.approx(spec.storage.capacity_kwh_th, rel=0.05)
    assert p.aux_kw_per_on == pytest.approx(spec.chillers.aux_kw_per_chiller_on, rel=0.08)
    assert p.bat_eff_dis == pytest.approx(spec.battery.eff_discharge, abs=0.02)
    assert res.loss_after < 0.2 * res.loss_before
    assert res.twin_version == twin.version()
    after = cal.evaluate(twin, test_frame)
    assert abs(after["chiller"]["nmbe_pct"]) < abs(before["chiller"]["nmbe_pct"])
    assert after["chiller"]["cv_rmse_pct"] <= cal.ASHRAE_CVRMSE_MAX_PCT
    assert abs(after["grid"]["nmbe_pct"]) <= cal.ASHRAE_NMBE_MAX_PCT
    assert after["tes_soc_mae_resync"] < before["tes_soc_mae_resync"]
    assert after["ashrae_pass"]
    # untouched parameters stay as they were, requires_grad flags restored
    assert p.pv_scale == wrong.pv_scale
    assert all(prm.requires_grad for prm in twin.log_params.values())


def test_calibrate_window_time_budget_and_no_worse(spec: PlantSpec, train: pd.DataFrame) -> None:
    twin = TwinModel(spec)
    res = cal.calibrate_window(twin, train, None, max_seconds=0.5)
    assert res.seconds < 5.0
    assert res.loss_after <= res.loss_before + 1e-12
    # fractions stay physical
    assert res.params.bat_eff_ch <= 1.0 and res.params.heat_frac_m1 <= 1.0


def test_fit_on_last_day_without_reset_row(spec: PlantSpec, train: pd.DataFrame) -> None:
    """INT-a's use: a plain telemetry tail (no reset row); the first row only gives the state."""
    tail = train.iloc[-60:].drop(columns=["block", "day"])
    twin = TwinModel(spec)
    res = cal.calibrate_window(twin, tail, ("cop_scale", "tes_gain_kw"), max_seconds=2.0)
    assert res.n_steps == 59
    assert math.isfinite(res.loss_after)


def test_loss_gradient_reaches_parameters(spec: PlantSpec, train: pd.DataFrame) -> None:
    twin = TwinModel(spec, TwinParams.from_spec(spec).replace(cop_scale=0.9))
    b = cal.window_batch(train, spec, 16)
    loss, terms = cal.window_loss(twin, b)
    loss.backward()
    g = twin.log_params["cop_scale"].grad
    assert g is not None and float(g) < 0.0  # COP too low -> raise it
    assert set(terms) == set(cal.SIGNALS)
    assert torch.isfinite(loss)


# ---- full run -------------------------------------------------------------------------------
@pytest.mark.slow
def test_full_calibration_run(tmp_path) -> None:
    params = tmp_path / "twin_params_v1.json"
    out = tmp_path / "calibration_v1"
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "calibrate_twin.py"),
                    "--out-dir", str(out), "--params-out", str(params)], check=True,
                   cwd=REPO_ROOT, timeout=900)
    m = json.loads((out / "metrics.json").read_text())
    assert len(m["train_dates"]) >= 10 and len(m["test_dates"]) >= 4
    assert not set(m["train_dates"]) & set(m["test_dates"])
    assert m["heldout_calibrated"]["ashrae_pass"]
    _, header = load_params_file(params)
    assert header["twin_version"] == m["twin_version"]
    deg = m["degraded_plant"]
    assert deg["heldout_calibrated"]["ashrae_pass"]
    lo, hi = sorted(deg["expected_cop_scale_range"])
    assert lo - 0.02 <= deg["fitted_params"]["cop_scale"] <= hi + 0.02
    # identifiability: no tower fault injected, tower approach not fitted
    assert "tower_approach_k" not in deg["fitted_params"]
    # margins, not a borderline flip: the severe level breaches the NMBE limit clearly
    sweep = m["degradation_sweep"]
    assert set(sweep) >= {"moderate", "severe"}
    sev = sweep["severe"]["g14_margins"]
    assert sev["chiller"]["nmbe_headroom_pp"]["nominal"] < -4.0
    assert sev["chiller"]["nmbe_headroom_pp"]["calibrated"] > 5.0
    assert sev["chiller"]["bias_reduction_pp"] > 10.0
    assert sweep["severe"]["fitted"]["pv_scale"] == pytest.approx(
        sweep["severe"]["expected_pv_scale"], abs=0.03)
    assert "g14_margins" in deg
    # cited held-out set: unperturbed plans, no command overrides
    assert m["heldout_overrides"]["unperturbed"]["p_bat_kw"] == 0
    assert deg["heldout_overrides"]["unperturbed"]["p_bat_kw"] == 0
    assert "heldout_modes_perturbed" in m and "heldout_modes_perturbed" in deg
    # Phase 2+ mode on the degraded plant: calibration is needed
    mode = "commanded_forecast_open_loop_day"
    assert not deg["heldout_modes"]["nominal"][mode]["ashrae_pass"]
    assert deg["heldout_modes"]["calibrated"][mode]["ashrae_pass"]
    assert (abs(deg["heldout_modes"]["calibrated"][mode]["grid"]["nmbe_pct"])
            <= abs(deg["heldout_modes"]["nominal"][mode]["grid"]["nmbe_pct"]))
    rep = tmp_path / "report"
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "phase1_report.py"),
                    "--cal-dir", str(out), "--params", str(params), "--out-dir", str(rep)],
                   check=True, cwd=REPO_ROOT, timeout=600)
    assert (rep / "power_heldout.png").exists() and (rep / "metrics.csv").exists()
