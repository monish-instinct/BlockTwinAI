"""Tests for the expert dataset builder (M15): scenario sampling, rows, twin labels, saving."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from veritwin.expert.dataset import (
    DEFAULT_PARAMS_PATH,
    WEIGHT_FIELDS,
    DatasetConfig,
    build_dataset,
    file_sha256,
    load_dataset,
    make_scenarios,
    make_worker_context,
    manifest_path,
    sample_weights,
    save_dataset,
    solve_scenario,
    state_in_limits,
    twin_check,
)
from veritwin.expert.milp import MilpWeights
from veritwin.schema import D_C, D_U, D_X, MACHINE_IDS, X
from veritwin.spec import load_spec

# keys the generator trainer requires (scripts/train_generator.py, GEN-b layout)
GEN_B_KEYS = ("u", "ctx", "x0", "allowed", "quota", "deadline", "feasible", "date")
FAST = {"time_limit_s": 20.0, "mip_gap": 0.05}


@pytest.fixture(scope="module")
def spec():
    return load_spec()


def openmeteo_cached(cfg: DatasetConfig) -> bool:
    from pathlib import Path

    return any(Path(cfg.weather_cache_dir).glob("openmeteo_*_2025-01-01_2025-12-31_hourly.parquet"))


# ---- scenario sampling --------------------------------------------------------------------------
def test_scenarios_reproducible_and_in_range(spec):
    cfg = DatasetConfig(n_days=40, n_replans=2, seed=11)
    a, b = make_scenarios(spec, cfg), make_scenarios(spec, cfg)
    assert a == b
    assert make_scenarios(spec, dataclasses.replace(cfg, seed=12)) != a
    assert sum(s.source == "openmeteo" for s in a) == 20
    for s in a:
        x0 = np.asarray(s.x0)
        assert x0.shape == (D_X,)
        assert cfg.tes_soc_range[0] <= x0[X["tes_soc"]] < cfg.tes_soc_range[1]
        assert cfg.bat_soc_range[0] <= x0[X["bat_soc"]] < cfg.bat_soc_range[1]
        assert x0[X["peak_grid_kw"]] == 0.0 and x0[X["prod_m1"]] == 0.0
        assert 0.0 <= x0[X["q_ch_prev_kw"]] <= spec.chillers.total_capacity_kw_th
        assert all(0.8 <= q < 1.1 for q in s.quota_scale)
        assert len(s.replan_starts) == 2 and len(set(s.replan_starts)) == 2
        assert all(cfg.replan_steps[0] <= t < cfg.replan_steps[1] for t in s.replan_starts)
        assert "2025-01-01" <= s.date <= "2025-12-31"
        MilpWeights(**s.weights)                    # valid weights
    assert len({s.day_seed for s in a}) == len(a)


def test_weight_jitter(spec):
    rng = np.random.default_rng(0)
    cfg = DatasetConfig()
    ws = [sample_weights(rng, cfg) for _ in range(200)]
    assert all(w.energy == 1.0 for w in ws)
    d = MilpWeights()
    sw = np.array([w.switch_q_inr_per_kw for w in ws])
    assert sw.min() >= d.switch_q_inr_per_kw / 3.0 - 1e-12
    assert sw.max() <= d.switch_q_inr_per_kw * 3.0 + 1e-12
    assert sw.std() > 0
    co2 = np.array([w.co2_inr_per_kg for w in ws])
    assert 0.1 < np.mean(co2 > 0) < 0.5


def test_bad_replan_range_rejected(spec):
    with pytest.raises(ValueError):
        make_scenarios(spec, DatasetConfig(n_days=1, replan_steps=(0, 10)))


# ---- one scenario end to end --------------------------------------------------------------------
@pytest.fixture(scope="module")
def solved(spec):
    cfg = DatasetConfig(n_days=1, openmeteo_frac=0.0, n_replans=1, seed=5, **FAST)
    wc = make_worker_context(spec, cfg, DEFAULT_PARAMS_PATH, torch_threads=None)
    sc = make_scenarios(spec, cfg)[0]
    return wc, sc, solve_scenario(wc, sc)


def test_scenario_rows(spec, solved):
    _wc, sc, res = solved
    T = spec.time.horizon_steps
    assert not res.errors
    assert [r.kind for r in res.rows] == ["day", "replan"]
    day_row, rep = res.rows
    assert day_row.start_step == 0 and rep.start_step == sc.replan_starts[0]
    for r in res.rows:
        assert r.u.shape == (T, D_U) and r.ctx.shape == (T, D_C) and r.states.shape == (T + 1, D_X)
        assert r.allowed.shape == (3, T)
        np.testing.assert_allclose(r.quota, [m.daily_quota_units * s for m, s in
                                             zip(spec.machines, sc.quota_scale, strict=True)])
        assert np.all(r.u[:, 3:][~r.allowed.T] == 0.0)
        np.testing.assert_array_equal(r.x0, np.asarray(sc.x0))
    s = rep.start_step
    np.testing.assert_array_equal(rep.u[:s], day_row.u[:s])          # executed prefix
    np.testing.assert_array_equal(rep.states[s], rep.x_start)
    np.testing.assert_array_equal(rep.states[0], np.asarray(sc.x0))
    assert day_row.feasible, day_row.violated                        # the expert's day plan
    assert day_row.solve_time_s > 0 and np.isfinite(day_row.total_cost_inr)


def test_planner_sees_only_the_forecast(solved):
    """No leakage: rows store the forecast frame as ``ctx`` and the expert's inputs ignore
    ``day.actual`` (perturbing the realised context leaves the MILP data unchanged)."""
    from veritwin.expert.dataset import _planner, build_day

    wc, sc, res = solved
    day = build_day(wc, sc)
    for r in res.rows:
        np.testing.assert_array_equal(r.ctx, day.context_array("frame"))
        np.testing.assert_array_equal(r.ctx_actual, day.context_array("actual"))
        assert not np.array_equal(r.ctx, r.ctx_actual)
    garbage = day.actual * 3.0 + 7.0
    day_g = dataclasses.replace(day, actual=garbage)
    planner = _planner(wc, sc)
    for s, x in ((0, np.asarray(sc.x0)), (res.rows[1].start_step, res.rows[1].x_start)):
        a, b = planner._data(day, x, s), planner._data(day_g, x, s)
        for f in dataclasses.fields(a):
            va, vb = getattr(a, f.name), getattr(b, f.name)
            if isinstance(va, np.ndarray):
                np.testing.assert_array_equal(va, vb, err_msg=f.name)
            else:
                assert va == vb, f.name


def test_feasible_label_is_the_twins_verdict(solved):
    from veritwin.expert.dataset import build_day

    wc, sc, res = solved
    day = build_day(wc, sc)
    for r in res.rows:
        x = r.x0 if r.start_step == 0 else r.x_start
        chk = twin_check(wc.twin, day, r.u, x, start=r.start_step)
        assert chk.feasible == r.feasible
        assert chk.total_cost_inr == pytest.approx(r.total_cost_inr)
    # a plan that ignores the quotas is labelled infeasible
    lazy = res.rows[0].u.copy()
    lazy[:, 3:] = 0.0
    chk = twin_check(wc.twin, day, lazy, res.rows[0].x0)
    assert not chk.feasible and "production_quota" in chk.violated


def test_state_in_limits(spec):
    x = np.zeros(D_X)
    x[X["tes_soc"]], x[X["bat_soc"]] = 0.5, 0.5
    assert state_in_limits(spec, x)
    x[X["tes_soc"]] = spec.storage.soc_min - 0.01
    assert not state_in_limits(spec, x)


# ---- tiny dataset, saved and reloaded -----------------------------------------------------------
def test_build_save_load(spec, tmp_path):
    cfg = DatasetConfig(n_days=2, openmeteo_frac=0.5, n_replans=1, seed=3, **FAST)
    if not openmeteo_cached(cfg):
        cfg = dataclasses.replace(cfg, openmeteo_frac=0.0)
    arrays, manifest = build_dataset(cfg, workers=1)
    m, T = arrays["u"].shape[:2]
    assert m == 4 and T == spec.time.horizon_steps
    for k in GEN_B_KEYS:
        assert k in arrays
    assert arrays["allowed"].shape == (m, 3, T) and arrays["allowed"].dtype == bool
    assert arrays["deadline"].shape == (m, 3) and arrays["quota"].shape == (m, 3)
    assert arrays["weights"].shape == (m, len(WEIGHT_FIELDS))
    assert list(arrays["kind"]) == ["day", "replan", "day", "replan"]
    assert list(arrays["scenario"]) == [0, 0, 1, 1]
    deadline_expected = [spec.time.step_of_hour(mc.deadline_hour) for mc in spec.machines]
    assert np.all(arrays["deadline"] == np.asarray(deadline_expected))
    assert len(MACHINE_IDS) == 3

    out = tmp_path / "ds.npz"
    man = save_dataset(arrays, out, manifest)
    assert man["sha256"] == file_sha256(out)
    on_disk = json.loads(manifest_path(out).read_text())
    assert on_disk["sha256"] == man["sha256"]
    assert on_disk["summary"]["n_rows"] == 4
    assert on_disk["summary"]["by_kind"]["day"]["n_rows"] == 2
    assert on_disk["config"]["n_days"] == 2 and on_disk["twin_version"]
    wc = make_worker_context(spec, cfg, DEFAULT_PARAMS_PATH, torch_threads=None)
    assert on_disk["twin_version"] == wc.twin.version()        # spec-bound, as the ledger uses
    if DEFAULT_PARAMS_PATH.exists():
        assert on_disk["twin_params_sha256"] == file_sha256(DEFAULT_PARAMS_PATH)
    back = load_dataset(out)
    assert set(back) == set(arrays)
    for k, v in arrays.items():
        np.testing.assert_array_equal(back[k], v)
    assert back["date"].dtype.kind == "U"


@pytest.mark.slow
def test_day_plans_twin_feasible_on_twenty_synthetic_days():
    """Acceptance (GEN-b), calibrated twin: >= 95 % of 20 synthetic day-ahead plans feasible."""
    cfg = DatasetConfig(n_days=20, openmeteo_frac=0.0, n_replans=0, seed=2026)
    arrays, manifest = build_dataset(cfg, workers=6)
    assert len(arrays["u"]) == 20 and manifest["n_errors"] == 0
    assert arrays["feasible"].mean() >= 0.95, manifest["summary"]
