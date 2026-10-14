"""ActionScaler: bounds from the spec, round trips, clipping (numpy and torch)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from veritwin.gen.scaling import ActionScaler, action_bounds
from veritwin.schema import D_U, RUN_ACTIONS, A
from veritwin.spec import PlantSpec


def test_bounds_follow_spec(spec: PlantSpec) -> None:
    lo, hi = action_bounds(spec)
    assert lo[A["q_ch_kw"]] == 0.0
    assert hi[A["q_ch_kw"]] == spec.chillers.count * spec.chillers.capacity_kw_th
    assert (lo[A["t_chws_c"]], hi[A["t_chws_c"]]) == (
        spec.chillers.t_chws_min_c,
        spec.chillers.t_chws_max_c,
    )
    assert (lo[A["p_bat_kw"]], hi[A["p_bat_kw"]]) == (-spec.battery.p_max_kw, spec.battery.p_max_kw)
    for r in RUN_ACTIONS:
        assert (lo[A[r]], hi[A[r]]) == (0.0, 1.0)


def test_bounds_map_to_unit_interval(spec: PlantSpec) -> None:
    sc = ActionScaler(spec)
    np.testing.assert_allclose(sc.normalize(sc.lo), -np.ones(D_U))
    np.testing.assert_allclose(sc.normalize(sc.hi), np.ones(D_U))
    np.testing.assert_allclose(sc.denormalize(np.zeros(D_U)), 0.5 * (sc.lo + sc.hi))


def test_round_trip_numpy_and_torch(spec: PlantSpec) -> None:
    sc = ActionScaler(spec)
    rng = np.random.default_rng(0)
    u = sc.lo + rng.uniform(-0.2, 1.2, (5, 96, D_U)) * sc.range   # includes out-of-range values
    np.testing.assert_allclose(sc.denormalize(sc.normalize(u)), u, rtol=0, atol=1e-9)
    z = rng.uniform(-1, 1, (4, D_U))
    np.testing.assert_allclose(sc.normalize(sc.denormalize(z)), z, atol=1e-12)

    ut = torch.as_tensor(u, dtype=torch.float64)
    zt = sc.normalize(ut)
    assert isinstance(zt, torch.Tensor) and zt.dtype == torch.float64
    np.testing.assert_allclose(zt.numpy(), sc.normalize(u), atol=1e-12)
    torch.testing.assert_close(sc.denormalize(zt), ut)
    # float32 tensors stay float32 and keep their device
    z32 = sc.normalize(ut.float())
    assert z32.dtype == torch.float32


def test_clip_physical(spec: PlantSpec) -> None:
    sc = ActionScaler(spec)
    u = np.vstack([sc.lo - 10.0, sc.hi + 10.0, 0.5 * (sc.lo + sc.hi)])
    c = sc.clip_physical(u)
    np.testing.assert_array_equal(c[0], sc.lo)
    np.testing.assert_array_equal(c[1], sc.hi)
    np.testing.assert_array_equal(c[2], u[2])
    ct = sc.clip_physical(torch.as_tensor(u))
    np.testing.assert_array_equal(ct.numpy(), c)
    # clipped values normalise into [-1, 1]
    z = sc.normalize(c)
    assert z.min() >= -1.0 and z.max() <= 1.0
    np.testing.assert_array_equal(sc.clip_norm(np.array([-3.0, 0.2, 4.0])), [-1.0, 0.2, 1.0])


def test_wrong_last_axis_raises(spec: PlantSpec) -> None:
    sc = ActionScaler(spec)
    with pytest.raises(ValueError):
        sc.normalize(np.zeros((3, D_U + 1)))
    with pytest.raises(ValueError):
        sc.clip_physical(np.zeros(D_U - 1))


def test_package_lazy_exports() -> None:
    from veritwin import gen

    assert gen.ActionScaler is ActionScaler
    for name in gen.__all__:
        assert getattr(gen, name) is not None
    with pytest.raises(AttributeError):
        _ = gen.does_not_exist
