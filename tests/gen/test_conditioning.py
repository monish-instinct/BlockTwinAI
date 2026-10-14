"""Conditioning tensors, nominal state propagation and DayContext <-> array conversion."""

from __future__ import annotations

import numpy as np
import pytest

from tests.gen.synth import T, synthetic_context
from veritwin.context.scenarios import make_day
from veritwin.gen.conditioning import (
    D_GLOB,
    D_SEQ,
    GLOB_FEATURES,
    SEQ_FEATURES,
    build_condition,
    build_condition_batch,
    day_arrays,
    day_context_from_arrays,
    nominal_states,
    normalize_context,
)
from veritwin.schema import D_U, D_X, MACHINE_IDS, A, X
from veritwin.spec import PlantSpec


@pytest.fixture(scope="module")
def day(spec: PlantSpec):
    return make_day(spec, "2025-04-15", seed=3)


def _x0(tes: float = 0.5, bat: float = 0.5) -> np.ndarray:
    x = np.zeros(D_X)
    x[X["tes_soc"]], x[X["bat_soc"]] = tes, bat
    return x


def test_shapes_dtypes_and_feature_names(spec: PlantSpec, day) -> None:
    seq, glob = build_condition(day, _x0(), 0, spec)
    assert seq.shape == (T, D_SEQ) and glob.shape == (D_GLOB,)
    assert seq.dtype == np.float32 and glob.dtype == np.float32
    assert len(SEQ_FEATURES) == D_SEQ and len(GLOB_FEATURES) == D_GLOB
    assert np.isfinite(seq).all() and np.isfinite(glob).all()
    # normalised context stays in a modest range
    assert np.abs(seq[:, :10]).max() < 3.0


def test_masks_deadlines_and_prefix_flag(spec: PlantSpec, day) -> None:
    s = 37
    seq, glob = build_condition(day, _x0(), s, spec)
    col = {name: i for i, name in enumerate(SEQ_FEATURES)}
    np.testing.assert_array_equal(seq[:, col["known_prefix"]], (np.arange(T) < s).astype(float))
    for m in MACHINE_IDS:
        np.testing.assert_array_equal(seq[:, col[f"allowed_{m}"]], day.allowed_steps[m])
        expect = (np.arange(T) < day.deadline_step[m]).astype(float)
        np.testing.assert_array_equal(seq[:, col[f"before_deadline_{m}"]], expect)
    g = {name: i for i, name in enumerate(GLOB_FEATURES)}
    assert glob[g["start_frac"]] == pytest.approx(s / T)
    assert glob[g["x_tes_soc"]] == pytest.approx(0.0)       # SOC 0.5 -> 0


def test_remaining_quota_and_required_run(spec: PlantSpec, day) -> None:
    g = {name: i for i, name in enumerate(GLOB_FEATURES)}
    _, glob0 = build_condition(day, _x0(), 0, spec)
    x = _x0()
    x[X["prod_m1"]] = 450.0                                    # half of m1's quota done
    _, glob1 = build_condition(day, x, 0, spec)
    assert glob0[g["remaining_m1"]] == pytest.approx(1.0)
    assert glob1[g["remaining_m1"]] == pytest.approx(0.5)
    assert glob1[g["required_run_m1"]] < glob0[g["required_run_m1"]]
    # m1 may run 0-24 h; deadline 22 h = 88 steps, 60 units/h -> 1320 units possible
    assert glob0[g["required_run_m1"]] == pytest.approx(900.0 / (60.0 * 0.25 * 88), rel=1e-6)
    # past the deadline with quota left the feature saturates at the cap
    _, late = build_condition(day, _x0(), 90, spec)
    assert late[g["required_run_m2"]] == pytest.approx(2.0)
    for m in MACHINE_IDS:
        assert 0.0 <= late[g[f"required_run_{m}"]] <= 2.0


def test_batch_matches_single(spec: PlantSpec, day) -> None:
    allowed, quota, deadline = day_arrays(day)
    ctx = day.context_array()
    starts = np.array([0, 10, 50])
    xs = np.stack([_x0(0.3), _x0(0.6), _x0(0.9)])
    seq_b, glob_b = build_condition_batch(
        np.stack([ctx] * 3), np.stack([allowed] * 3), np.stack([quota] * 3),
        np.stack([deadline] * 3), xs, starts, spec,
    )
    for i in range(3):
        seq, glob = build_condition(day, xs[i], int(starts[i]), spec)
        np.testing.assert_array_equal(seq_b[i], seq)
        np.testing.assert_array_equal(glob_b[i], glob)


def test_day_round_trip_through_arrays(spec: PlantSpec, day) -> None:
    allowed, quota, deadline = day_arrays(day)
    rebuilt = day_context_from_arrays(
        spec, day.context_array("frame"), allowed, quota, deadline, day.date
    )
    assert rebuilt.date == day.date
    assert rebuilt.frame.index.equals(day.frame.index)
    for s in (0, 40):
        a = build_condition(day, _x0(), s, spec)
        b = build_condition(rebuilt, _x0(), s, spec)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])


def test_actual_vs_forecast_frame(spec: PlantSpec, day) -> None:
    seq_f, _ = build_condition(day, _x0(), 0, spec, which="frame")
    seq_a, _ = build_condition(day, _x0(), 0, spec, which="actual")
    assert not np.array_equal(seq_f, seq_a)                    # forecast noise differs


def test_nominal_states(spec: PlantSpec) -> None:
    m = 2
    ctx = synthetic_context(m)
    u = np.zeros((m, T, D_U))
    u[:, :, A["t_chws_c"]] = 7.0
    u[0, :, A["run_m1"]] = 1.0                                 # sample 0 runs m1 all day
    u[0, :8, A["p_bat_kw"]] = 100.0                            # and charges the battery 2 h
    u[1, :, A["q_ch_kw"]] = 400.0                              # sample 1 over-produces cooling
    x0 = np.stack([_x0(), _x0()])
    st = nominal_states(u, x0, ctx, spec)
    assert st.shape == (m, T + 1, D_X)
    np.testing.assert_array_equal(st[:, 0], x0)
    rate = spec.machines[0].units_per_hour
    np.testing.assert_allclose(st[0, :, X["prod_m1"]], rate * 0.25 * np.arange(T + 1))
    assert st[1, -1, X["prod_m1"]] == 0.0
    expect_bat = 0.5 + 100.0 * spec.battery.eff_charge * 2.0 / spec.battery.capacity_kwh
    assert st[0, 8, X["bat_soc"]] == pytest.approx(expect_bat)
    assert st[1, -1, X["tes_soc"]] > st[0, -1, X["tes_soc"]]
    assert ((st[..., X["tes_soc"]] >= 0) & (st[..., X["tes_soc"]] <= 1)).all()
    assert st[1, 5, X["q_ch_prev_kw"]] == 400.0
    assert (np.diff(st[..., X["peak_grid_kw"]], axis=1) >= 0).all()


def test_normalize_context_rejects_bad_shape(spec: PlantSpec) -> None:
    with pytest.raises(ValueError):
        normalize_context(np.zeros((T, 3)), spec)
    with pytest.raises(ValueError):
        build_condition_batch(
            synthetic_context(1), np.ones((1, 3, T - 1), bool), np.ones((1, 3)),
            np.ones((1, 3)), np.zeros((1, D_X)), 0, spec,
        )
