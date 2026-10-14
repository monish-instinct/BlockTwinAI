"""Tests of the post-denoising structural projection."""

from __future__ import annotations

import numpy as np

from veritwin.gen.projection import project_plans
from veritwin.gen.scaling import ActionScaler
from veritwin.schema import ACTIONS, CONTEXT, D_C, D_U, D_X, STATES

A = {n: i for i, n in enumerate(ACTIONS)}
C = {n: i for i, n in enumerate(CONTEXT)}
X = {n: i for i, n in enumerate(STATES)}


def _case(spec, n=8, t_len=96, seed=0):
    rng = np.random.default_rng(seed)
    sc = ActionScaler(spec)
    u = sc.denormalize(rng.uniform(-1, 1, size=(n, t_len, D_U)))
    ctx = np.zeros((t_len, D_C))
    ctx[:, C["space_cooling_kw"]] = 150.0
    ctx[:, C["t_out_c"]] = 30.0
    x0 = np.zeros(D_X)
    x0[X["tes_soc"]], x0[X["bat_soc"]] = 0.5, 0.5
    allowed = np.ones((3, t_len), bool)
    allowed[1:, :24] = False
    quota = np.array([300.0, 100.0, 150.0])
    deadline = np.array([88, 88, 88])
    return u, ctx, x0, allowed, quota, deadline


def test_projection_windows_band_ramp_and_known(spec):
    u, ctx, x0, allowed, quota, deadline = _case(spec)
    keep = np.zeros((96, D_U), bool)
    keep[:10] = True
    u[:, :10] = u[0, :10]                       # one executed prefix shared by all samples
    x0[X["q_ch_prev_kw"]] = u[0, 9, A["q_ch_kw"]]
    out = project_plans(u, keep, x0, ctx, allowed, quota, deadline, 10, spec)
    np.testing.assert_array_equal(out[:, :10], u[:, :10])
    for k, m in enumerate(("run_m1", "run_m2", "run_m3")):
        r = out[:, 10:, A[m]]
        assert np.all((r >= 0) & (r <= 1))
        assert np.all(r[:, ~allowed[k, 10:]] == 0)
    q = out[:, 10:, A["q_ch_kw"]]
    q_min = spec.chillers.min_plr * spec.chillers.capacity_kw_th
    assert not np.any((q > 1.0) & (q < q_min))
    dq = np.abs(np.diff(out[:, 9:, A["q_ch_kw"]], axis=1))
    assert np.all(dq <= spec.chillers.ramp_kw_th_per_step + 1e-6)
    t = out[:, :, A["t_chws_c"]]
    assert np.all((t >= spec.chillers.t_chws_min_c) & (t <= spec.chillers.t_chws_max_c))


def test_projection_meets_quotas_nominally(spec):
    u, ctx, x0, allowed, quota, deadline = _case(spec, seed=1)
    u[..., [A["run_m1"], A["run_m2"], A["run_m3"]]] *= 0.1
    out = project_plans(u, np.zeros((96, D_U), bool), x0, ctx, allowed, quota, deadline, 0, spec)
    rate = np.array([m.units_per_hour for m in spec.machines])
    runs = out[:, :88, [A["run_m1"], A["run_m2"], A["run_m3"]]]
    prod = (runs * rate * spec.time.dt_h).sum(axis=1)
    assert np.all(prod >= quota - 1e-6)
