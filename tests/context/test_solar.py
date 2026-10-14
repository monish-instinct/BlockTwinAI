from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from veritwin.context.solar import cell_temperature_c, clear_sky_ghi_wm2, cos_zenith, pv_ac_kw
from veritwin.spec import PV, PlantSpec


def test_cell_temperature_noct() -> None:
    # At NOCT conditions (800 W/m2, 20 degC) the cell sits at NOCT.
    assert float(cell_temperature_c(800.0, 20.0, 45.0)) == pytest.approx(45.0)
    assert float(cell_temperature_c(0.0, 31.0, 45.0)) == pytest.approx(31.0)


def test_pv_zero_without_sun(spec: PlantSpec) -> None:
    out = pv_ac_kw(np.array([0.0, -5.0]), np.array([30.0, 30.0]), spec.pv)
    np.testing.assert_array_equal(out, [0.0, 0.0])


def test_pv_at_stc_cell_temperature(spec: PlantSpec) -> None:
    pv = spec.pv
    # Air temperature that puts the cell at 25 degC under 1000 W/m2.
    t_air = 25.0 - (pv.noct_c - 20.0) / 800.0 * 1000.0
    expected = pv.capacity_kwp * pv.system_derate * pv.inverter_eff
    assert float(pv_ac_kw(1000.0, t_air, pv)) == pytest.approx(expected, rel=1e-12)


def test_pv_hot_day_hand_calculation(spec: PlantSpec) -> None:
    pv = spec.pv
    t_cell = 35.0 + (pv.noct_c - 20.0) / 800.0 * 1000.0
    expected = (
        pv.capacity_kwp
        * (1.0 + pv.temp_coeff_per_k * (t_cell - 25.0))
        * pv.system_derate
        * pv.inverter_eff
    )
    got = float(pv_ac_kw(1000.0, 35.0, pv))
    assert got == pytest.approx(expected, rel=1e-12)
    assert 200.0 < got < 230.0  # ~73 % of nameplate on a hot Vellore noon


def test_pv_falls_with_temperature_and_rises_with_irradiance(spec: PlantSpec) -> None:
    t = np.linspace(20.0, 45.0, 6)
    p_t = pv_ac_kw(np.full_like(t, 800.0), t, spec.pv)
    assert np.all(np.diff(p_t) < 0)
    g = np.linspace(0.0, 1000.0, 11)
    p_g = pv_ac_kw(g, np.full_like(g, 30.0), spec.pv)
    assert np.all(np.diff(p_g) > 0)


def test_pv_clipped_to_capacity() -> None:
    pv = PV(
        capacity_kwp=100.0,
        temp_coeff_per_k=-0.004,
        noct_c=45.0,
        inverter_eff=1.0,
        system_derate=1.0,
    )
    assert float(pv_ac_kw(1300.0, -20.0, pv)) == pytest.approx(100.0)


def test_cos_zenith_solstice_noon_vellore(spec: PlantSpec) -> None:
    idx = pd.date_range("2025-06-21 00:00", periods=24 * 60, freq="min", tz="Asia/Kolkata")
    cz = cos_zenith(idx, spec.site.latitude, spec.site.longitude)
    # Zenith at solar noon = |latitude - declination| = |12.92 - 23.44| ~ 10.5 deg.
    assert float(cz.max()) == pytest.approx(np.cos(np.deg2rad(10.52)), abs=3e-3)
    # Solar noon near 12:20 IST (longitude 79.13 E is ~13.5 min behind 82.5 E, EoT ~ -1.7 min).
    noon = idx[int(np.argmax(cz))]
    assert abs((noon.hour * 60 + noon.minute) - (12 * 60 + 15)) <= 4
    assert cz[0] < 0  # midnight


def test_clear_sky_envelope(spec: PlantSpec) -> None:
    idx = pd.date_range("2025-03-21", periods=96, freq="15min", tz="Asia/Kolkata")
    ghi = clear_sky_ghi_wm2(idx, spec.site.latitude, spec.site.longitude)
    assert np.all(ghi >= 0)
    assert np.all(ghi[:20] == 0) and np.all(ghi[-16:] == 0)  # before 05:00, after 20:00
    assert 950.0 < ghi.max() < 1050.0


def test_naive_timestamps_rejected() -> None:
    with pytest.raises(ValueError):
        cos_zenith(pd.date_range("2025-01-01", periods=4, freq="h"), 12.9, 79.1)
