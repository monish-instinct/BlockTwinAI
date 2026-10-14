from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from veritwin.context.psychro import (
    relative_humidity_from_dewpoint,
    saturation_vapour_pressure_hpa,
    wet_bulb_stull,
)


def _psychrometric_wet_bulb(t_c: float, rh_pct: float, p_hpa: float = 1013.25) -> float:
    """Reference: solve e = es(Tw) - A * P * (T - Tw) for an aspirated psychrometer."""
    a = 6.53e-4  # psychrometer coefficient, 1/K
    e = rh_pct / 100.0 * float(saturation_vapour_pressure_hpa(t_c))

    def f(tw: float) -> float:
        return float(saturation_vapour_pressure_hpa(tw)) - a * p_hpa * (t_c - tw) - e

    return float(brentq(f, -40.0, t_c + 1e-9))


def test_stull_known_value() -> None:
    # Stull (2011) worked example: 20 degC, 50 % RH -> 13.7 degC.
    assert float(wet_bulb_stull(20.0, 50.0)) == pytest.approx(13.7, abs=0.05)


@pytest.mark.parametrize(
    ("t_c", "rh", "expected"),
    [(30.0, 50.0, 22.0), (35.0, 40.0, 24.0), (25.0, 80.0, 22.4)],
)
def test_stull_against_tabulated_values(t_c: float, rh: float, expected: float) -> None:
    # Psychrometric-chart values at sea level; Stull is within about +/-0.7 degC.
    assert float(wet_bulb_stull(t_c, rh)) == pytest.approx(expected, abs=0.7)


def test_stull_matches_psychrometric_equation_over_grid() -> None:
    temps = np.arange(10.0, 46.0, 5.0)
    rhs = np.arange(20.0, 100.0, 10.0)
    tt, rr = np.meshgrid(temps, rhs)
    tw = wet_bulb_stull(tt, rr)
    ref = np.vectorize(_psychrometric_wet_bulb)(tt, rr)
    assert tw.shape == tt.shape
    assert np.max(np.abs(tw - ref)) < 1.0


def test_wet_bulb_bounds_and_monotonicity() -> None:
    t = np.linspace(5.0, 45.0, 41)
    for rh in (10.0, 40.0, 70.0, 99.0):
        tw = wet_bulb_stull(t, rh)
        assert np.all(tw <= t)
        assert np.all(np.diff(tw) > 0)  # rises with dry bulb
    rh = np.linspace(10.0, 100.0, 91)
    tw = wet_bulb_stull(30.0, rh)
    assert np.all(np.diff(tw) >= 0)  # rises with humidity
    assert float(wet_bulb_stull(30.0, 100.0)) == pytest.approx(30.0, abs=0.1)


def test_wet_bulb_nan_propagates() -> None:
    out = wet_bulb_stull(np.array([20.0, np.nan]), np.array([50.0, 50.0]))
    assert np.isfinite(out[0]) and np.isnan(out[1])


def test_saturation_and_dewpoint_helpers() -> None:
    assert float(saturation_vapour_pressure_hpa(20.0)) == pytest.approx(23.37, rel=5e-3)
    assert float(saturation_vapour_pressure_hpa(0.0)) == pytest.approx(6.11, rel=5e-3)
    assert float(relative_humidity_from_dewpoint(25.0, 25.0)) == pytest.approx(100.0)
    # dew point below air temperature -> RH < 100 and falling with temperature
    rh = relative_humidity_from_dewpoint(np.array([24.0, 30.0, 36.0]), 21.0)
    assert np.all(np.diff(rh) < 0) and np.all(rh < 100.0)
