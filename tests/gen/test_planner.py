"""GenerativeProposer and device selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tests.gen.synth import make_tiny_diffusion
from veritwin.context.scenarios import make_day
from veritwin.gen.planner import GenerativeProposer, default_device, resolve_device
from veritwin.gen.registry import model_hash, save_model
from veritwin.gen.scaling import ActionScaler
from veritwin.schema import D_U, D_X, A, X
from veritwin.spec import PlantSpec

MPS = torch.backends.mps.is_available()


@pytest.fixture(scope="module")
def day(spec: PlantSpec):
    return make_day(spec, "2025-05-02", seed=11)


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
    d = make_tiny_diffusion(seed=2)
    with torch.no_grad():
        for p in d.denoiser.out_conv.parameters():
            p.normal_(0.0, 0.2)
    path = tmp_path / "gen_test.pt"
    save_model(path, d, {"settings": {"test": True}})
    return path


def _x0() -> np.ndarray:
    x = np.zeros(D_X)
    x[X["tes_soc"]], x[X["bat_soc"]] = 0.5, 0.5
    return x


def test_resolve_device_cpu_and_auto() -> None:
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(None).type == default_device()
    assert resolve_device("auto").type == ("mps" if MPS else "cpu")


@pytest.mark.skipif(not MPS, reason="needs Apple MPS")
def test_resolve_device_mps() -> None:
    assert resolve_device("mps").type == "mps"


@pytest.mark.skipif(MPS, reason="only meaningful where MPS is missing")
def test_resolve_device_mps_falls_back() -> None:
    with pytest.warns(RuntimeWarning):
        assert resolve_device("mps") == torch.device("cpu")


def test_propose_shape_bounds_and_hash(spec: PlantSpec, day, model_path: Path) -> None:
    prop = GenerativeProposer(spec, model_path, device="cpu", steps=5, resample=1)
    assert prop.model_hash == model_hash(model_path)
    u = prop.propose(day, _x0(), 7, seed=3)
    assert u.shape == (7, spec.time.horizon_steps, D_U) and u.dtype == np.float64
    sc = ActionScaler(spec)
    assert np.isfinite(u).all()
    assert (u >= sc.lo - 1e-9).all() and (u <= sc.hi + 1e-9).all()
    np.testing.assert_array_equal(prop.propose(day, _x0(), 7, seed=3), u)
    assert not np.array_equal(prop.propose(day, _x0(), 7, seed=4), u)


def test_propose_chunks_batches(spec: PlantSpec, day, model_path: Path) -> None:
    prop = GenerativeProposer(spec, model_path, device="cpu", steps=3, batch_size=4)
    assert prop.propose(day, _x0(), 10, seed=0).shape == (10, spec.time.horizon_steps, D_U)


def test_executed_prefix_is_kept(spec: PlantSpec, day, model_path: Path) -> None:
    prop = GenerativeProposer(spec, model_path, device="cpu", steps=5, resample=2)
    sc = ActionScaler(spec)
    rng = np.random.default_rng(0)
    s = 33
    executed = sc.lo + rng.uniform(0, 1, (s, D_U)) * sc.range
    executed[3, A["q_ch_kw"]] = -50.0                       # out of bounds -> clipped
    x_s = _x0()
    x_s[X["prod_m1"]] = 120.0
    u = prop.propose(day, x_s, 5, start_step=s, executed=executed, seed=1)
    expect = sc.clip_physical(executed)
    for i in range(5):
        np.testing.assert_array_equal(u[i, :s], expect)
    assert not np.array_equal(u[0, s:], u[1, s:])
    # a full-day array is accepted as the executed source as well
    full = np.vstack([executed, np.zeros((spec.time.horizon_steps - s, D_U))])
    u2 = prop.propose(day, x_s, 2, start_step=s, executed=full, seed=1)
    np.testing.assert_array_equal(u2[:, :s], np.broadcast_to(expect, (2, s, D_U)))


def test_executed_prefix_required(spec: PlantSpec, day, model_path: Path) -> None:
    prop = GenerativeProposer(spec, model_path, device="cpu", steps=2)
    with pytest.raises(ValueError, match="executed"):
        prop.propose(day, _x0(), 2, start_step=10)
    with pytest.raises(ValueError):
        prop.propose(day, _x0(), 2, start_step=10, executed=np.zeros((5, D_U)))
    with pytest.raises(ValueError):
        prop.propose(day, _x0(), 2, start_step=spec.time.horizon_steps)
    with pytest.raises(ValueError):
        prop.propose(day, _x0(), 0)


def test_inpaint_keeps_masked_entries(spec: PlantSpec, day, model_path: Path) -> None:
    prop = GenerativeProposer(spec, model_path, device="cpu", steps=4)
    base = prop.propose(day, _x0(), 1, seed=0)[0]
    keep = np.ones_like(base, dtype=bool)
    keep[50:60] = False                                     # regenerate a 2.5 h window only
    out = prop.inpaint(day, _x0(), base, keep, 3, seed=9)
    assert out.shape == (3, spec.time.horizon_steps, D_U)
    for i in range(3):
        np.testing.assert_array_equal(out[i][keep], base[keep])
    assert not np.array_equal(out[0, 50:60], base[50:60])
    # with a start step, the executed prefix of u is kept too
    keep2 = np.zeros_like(keep)
    out2 = prop.inpaint(day, _x0(), base, keep2, 2, start_step=20, seed=1)
    np.testing.assert_array_equal(out2[:, :20], np.broadcast_to(base[:20], (2, 20, D_U)))


def test_in_memory_diffusion(spec: PlantSpec, day) -> None:
    prop = GenerativeProposer(spec, diffusion=make_tiny_diffusion(), device="cpu", steps=2)
    assert len(prop.model_hash) == 64
    assert prop.propose(day, _x0(), 2).shape == (2, spec.time.horizon_steps, D_U)
    with pytest.raises(ValueError):
        GenerativeProposer(spec)


@pytest.mark.skipif(not MPS, reason="needs Apple MPS")
def test_propose_on_mps(spec: PlantSpec, day, model_path: Path) -> None:
    cpu = GenerativeProposer(spec, model_path, device="cpu", steps=4)
    mps = GenerativeProposer(spec, model_path, device="mps", steps=4)
    assert mps.device.type == "mps"
    assert next(mps.diffusion.parameters()).device.type == "mps"
    u_cpu = cpu.propose(day, _x0(), 4, seed=5)
    u_mps = mps.propose(day, _x0(), 4, seed=5)
    assert u_mps.shape == u_cpu.shape and np.isfinite(u_mps).all()
    # same noise (drawn on CPU), different kernels: plans agree to float32 accuracy
    sc = ActionScaler(spec)
    np.testing.assert_allclose(sc.normalize(u_mps), sc.normalize(u_cpu), atol=1e-3)
    # executed prefix is kept exactly on MPS as well
    u_pref = mps.propose(day, _x0(), 3, start_step=12, executed=u_cpu[0], seed=6)
    assert np.isfinite(u_pref).all()
    np.testing.assert_array_equal(u_pref[:, :12], np.broadcast_to(u_cpu[0, :12], (3, 12, D_U)))
