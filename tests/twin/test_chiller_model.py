"""The twin's differentiable COP model against module A's chiller (same curves, same shape)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from veritwin.plant.chiller import ChillerPlant, ChillerUnit
from veritwin.spec import PlantSpec
from veritwin.twin.model import TwinModel
from veritwin.twin.params import TwinParams


def _expected_plant_power(unit: ChillerUnit, n_max: int, q_tot: np.ndarray, t_chws: float,
                          t_cws: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal sharing over ceil(q / cap) running units, as ChillerPlant does."""
    cap = float(unit.available_capacity_kw(t_chws, t_cws))
    q = np.minimum(q_tot, n_max * cap)
    n = np.clip(np.ceil(q / cap - 1e-9), 0, n_max)
    per_unit = q / np.maximum(n, 1.0)
    p = n * np.asarray(unit.compressor_power_kw(per_unit, t_chws, t_cws))
    return q, n, p


@pytest.mark.parametrize("t_wb", [12.0, 18.0, 24.0, 25.4, 27.0, 29.0, 31.0, 34.0])
@pytest.mark.parametrize("t_chws", [5.5, 6.7, 8.1, 9.0])
def test_power_matches_module_a(spec: PlantSpec, twin: TwinModel, t_wb: float,
                                t_chws: float) -> None:
    unit = ChillerUnit(spec.chillers)
    t_cws = t_wb + spec.chillers.tower_approach_k   # 16..38 degC: covers the 35 degC clamp
    q_tot = np.linspace(0.0, spec.chillers.total_capacity_kw_th, 281)
    out = twin.chiller_power_np(q_tot, np.full_like(q_tot, t_chws), np.full_like(q_tot, t_wb))
    q, n, p = _expected_plant_power(unit, spec.chillers.count, q_tot, t_chws, t_cws)
    np.testing.assert_allclose(out["q_ch_kw"], q, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(out["n_on"], n)
    np.testing.assert_allclose(out["p_chiller_kw"], p, rtol=1e-11, atol=1e-9)
    np.testing.assert_allclose(out["cap_unit_kw"],
                               unit.available_capacity_kw(t_chws, t_cws), rtol=1e-12)
    np.testing.assert_allclose(out["p_aux_kw"], n * spec.chillers.aux_kw_per_chiller_on)


@pytest.mark.parametrize(("q", "t_chws", "t_wb"),
                         [(300.0, 6.7, 25.4), (120.0, 7.5, 27.0), (610.0, 9.0, 30.5),
                          (50.0, 6.0, 22.0), (700.0, 5.5, 26.0)])
def test_matches_chiller_plant_step(spec: PlantSpec, twin: TwinModel, q: float, t_chws: float,
                                    t_wb: float) -> None:
    """One 15-min step of the local plant controller (no ramp, timers satisfied)."""
    plant = ChillerPlant(spec, q_prev_kw=q)
    res = plant.step(q, t_chws, t_wb)
    out = twin.chiller_power_np(q, t_chws, t_wb)
    assert float(out["q_ch_kw"]) == pytest.approx(res.q_delivered_kw, rel=1e-12)
    assert float(out["p_chiller_kw"]) == pytest.approx(res.p_compressors_kw, rel=1e-11)
    assert float(out["p_aux_kw"]) == pytest.approx(res.p_aux_kw, rel=1e-12)
    assert float(out["n_on"]) == res.n_on


def test_fouling_equals_cop_scale(spec: PlantSpec) -> None:
    loss, f = spec.faults.chiller_fouling_cop_loss, 0.6
    unit = ChillerUnit(spec.chillers, fouling_cop_loss=loss, fouling=f)
    tw = TwinModel(spec, TwinParams.from_spec(spec).replace(cop_scale=1.0 - loss * f))
    q_tot = np.linspace(0.0, 700.0, 71)
    out = tw.chiller_power_np(q_tot, np.full_like(q_tot, 7.0), np.full_like(q_tot, 26.0))
    _, _, p = _expected_plant_power(unit, 2, q_tot, 7.0, 30.0)
    np.testing.assert_allclose(out["p_chiller_kw"], p, rtol=1e-11, atol=1e-9)


def test_reference_cop(spec: PlantSpec, twin: TwinModel) -> None:
    ch = spec.chillers
    out = twin.chiller_power_np(ch.capacity_kw_th, ch.ref_t_chws_c,
                                ch.ref_t_cws_c - ch.tower_approach_k)
    assert float(out["cop"]) == pytest.approx(ch.ref_cop, rel=1e-9)
    assert float(out["plr"]) == pytest.approx(1.0)


def test_cop_trends(twin: TwinModel) -> None:
    t = np.linspace(5.5, 9.0, 15)
    cop_t = twin.chiller_power_np(np.full_like(t, 300.0), t, np.full_like(t, 25.0))["cop"]
    assert np.all(np.diff(cop_t) > 0)                      # warmer supply water: higher COP
    wb = np.linspace(14.0, 31.0, 35)                       # condenser water 18..35 degC
    cop_wb = twin.chiller_power_np(np.full_like(wb, 300.0), np.full_like(wb, 7.0), wb)["cop"]
    assert np.all(np.diff(cop_wb) < 0)                     # hotter wet bulb: lower COP


def test_extension_to_35c_condenser_water(spec: PlantSpec, twin: TwinModel) -> None:
    """Amendment 6: t_wb + approach in (29.44, 35] degC is covered, smoothly and monotonically."""
    approach = spec.chillers.tower_approach_k
    wb = np.linspace(29.44 - approach, 35.0 - approach, 40)
    out = twin.chiller_power_np(np.full_like(wb, 250.0), np.full_like(wb, 7.0), wb)
    assert np.all(np.isfinite(out["cop"])) and np.all(out["cop"] > 2.0)
    assert np.all(np.diff(out["cop"]) < 0) and np.all(np.diff(out["cap_unit_kw"]) < 0)
    # tangent extension: slope continuous across the 29.44 degC fit limit
    h = 1e-4
    lo = twin.chiller_power_np([250.0] * 2, [7.0] * 2, [29.44 - approach - h, 29.44 - approach])
    hi = twin.chiller_power_np([250.0] * 2, [7.0] * 2, [29.44 - approach, 29.44 - approach + h])
    s_lo = np.diff(lo["p_chiller_kw"])[0] / h
    s_hi = np.diff(hi["p_chiller_kw"])[0] / h
    assert s_hi == pytest.approx(s_lo, rel=1e-3)
    # gradient with respect to wet bulb is non-zero inside the extension band
    t_wb = torch.tensor([33.0 - approach], dtype=torch.float64, requires_grad=True)
    p = twin.chiller_performance(torch.tensor([250.0], dtype=torch.float64),
                                 torch.tensor([7.0], dtype=torch.float64), t_wb)["p_chiller_kw"]
    p.sum().backward()
    assert t_wb.grad is not None and float(t_wb.grad) > 0.0
    # clamped above 35 degC condenser water
    clamp = twin.chiller_power_np([250.0] * 2, [7.0] * 2, [35.0 - approach, 38.0 - approach])
    assert clamp["p_chiller_kw"][0] == pytest.approx(clamp["p_chiller_kw"][1], rel=1e-12)


def test_cycling_penalty_and_continuity(spec: PlantSpec, twin: TwinModel) -> None:
    out = twin.chiller_power_np(0.0, 7.0, 25.0)
    assert float(out["p_chiller_kw"]) == 0.0 and float(out["n_on"]) == 0.0
    cap = float(twin.chiller_power_np(100.0, 7.0, 25.0)["cap_unit_kw"])
    q_min = spec.chillers.min_plr * cap
    pts = twin.chiller_power_np([q_min - 1e-7, q_min + 1e-7], [7.0] * 2, [25.0] * 2)
    assert pts["p_chiller_kw"][0] == pytest.approx(pts["p_chiller_kw"][1], rel=1e-6)
    q = np.linspace(1.0, 2 * cap, 400)
    p = twin.chiller_power_np(q, np.full_like(q, 7.0), np.full_like(q, 25.0))["p_chiller_kw"]
    one_unit = q <= cap
    assert np.all(np.diff(p[one_unit]) > 0)                 # monotonic with one unit running
    cyc = twin.chiller_power_np(0.5 * q_min, 7.0, 25.0)
    loaded = twin.chiller_power_np(q_min, 7.0, 25.0)
    assert float(cyc["cop"]) < float(loaded["cop"])         # cycling costs efficiency


def test_straight_through_running_count(spec: PlantSpec, twin: TwinModel) -> None:
    q = torch.tensor([0.0, 100.0, 349.0, 360.0, 650.0], dtype=torch.float64, requires_grad=True)
    out = twin.chiller_performance(q, torch.full_like(q, 6.7), torch.full_like(q, 25.4))
    assert out["n_on"].tolist() == [0.0, 1.0, 1.0, 2.0, 2.0]
    assert torch.equal(out["n_on_st"].detach(), out["n_on"])
    out["p_aux_kw"].sum().backward()
    expected = spec.chillers.aux_kw_per_chiller_on / out["cap_unit_kw"].detach()
    torch.testing.assert_close(q.grad, expected)   # also at q = 0 (chiller off)
    assert math.isfinite(float(q.grad.sum()))


def test_compressor_gradient_at_chiller_off(spec: PlantSpec, twin: TwinModel) -> None:
    """Switching on from q = 0 has the cycling-regime slope, not a zero gradient."""
    q = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    out = twin.chiller_performance(q, torch.tensor([7.0], dtype=torch.float64),
                                   torch.tensor([25.0], dtype=torch.float64))
    out["p_chiller_kw"].sum().backward()
    h = 1e-6
    fd = float(twin.chiller_power_np(h, 7.0, 25.0)["p_chiller_kw"]) / h
    assert float(q.grad) == pytest.approx(fd, rel=1e-4)
    assert float(q.grad) > 0.0
