from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from veritwin.context.forecasts import make_forecast
from veritwin.schema import CONTEXT
from veritwin.spec import PlantSpec

EXACT = ("t_out_c", "rh_pct", "t_wb_c", "price_inr_per_kwh", "co2_kg_per_kwh", "hour")


def _actual(n: int = 96, pv: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range("2025-04-01", periods=n, freq="15min", tz="Asia/Kolkata")
    hour = (idx.hour + idx.minute / 60.0).to_numpy(dtype=float)
    pv_kw = np.where((hour >= 6) & (hour < 18), pv, 0.0)
    return pd.DataFrame(
        {
            "t_out_c": 30.0 + np.sin(hour),
            "rh_pct": 60.0 + np.cos(hour),
            "t_wb_c": 24.0 + 0.1 * hour,
            "ghi_wm2": pv_kw * 4.0,
            "pv_avail_kw": pv_kw,
            "base_load_kw": np.full(n, 110.0),
            "space_cooling_kw": np.full(n, 200.0),
            "price_inr_per_kwh": np.full(n, 7.5),
            "co2_kg_per_kwh": np.full(n, 0.71),
            "hour": hour,
        },
        index=idx,
    )


def _zero_error_spec(spec: PlantSpec) -> PlantSpec:
    faults = spec.faults.model_copy(
        update={"pv_forecast_error_std_frac": 0.0, "load_forecast_error_std_frac": 0.0}
    )
    return spec.model_copy(update={"faults": faults})


def test_structure_and_exact_columns(spec: PlantSpec) -> None:
    actual = _actual()
    fc = make_forecast(actual, spec, np.random.default_rng(0))
    assert list(fc.columns) == list(CONTEXT)
    assert fc.index.equals(actual.index)
    assert not fc.isna().to_numpy().any()
    for c in EXACT:
        np.testing.assert_array_equal(fc[c].to_numpy(), actual[c].to_numpy())
    # it really is a forecast, and the input is untouched
    assert not np.allclose(fc["pv_avail_kw"], actual["pv_avail_kw"])
    assert np.all(actual["base_load_kw"] == 110.0)


def test_pv_bounds_and_night_zero(spec: PlantSpec) -> None:
    actual = _actual(pv=290.0)
    fc = make_forecast(actual, spec, np.random.default_rng(1))
    night = actual["pv_avail_kw"].to_numpy() == 0.0
    assert np.all(fc["pv_avail_kw"].to_numpy()[night] == 0.0)
    assert np.all(fc["pv_avail_kw"] >= 0.0)
    assert np.all(fc["pv_avail_kw"] <= spec.pv.capacity_kwp)
    assert np.all(fc["ghi_wm2"].to_numpy()[night] == 0.0)


def test_reproducible(spec: PlantSpec) -> None:
    a = make_forecast(_actual(), spec, np.random.default_rng(42))
    b = make_forecast(_actual(), spec, np.random.default_rng(42))
    c = make_forecast(_actual(), spec, np.random.default_rng(43))
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_zero_error_spec_is_perfect_and_uses_nominal(spec: PlantSpec) -> None:
    actual = _actual()
    actual["base_load_kw"] = 110.0 + np.random.default_rng(3).normal(0.0, 5.0, len(actual))
    nominal = pd.DataFrame({"base_load_kw": np.full(len(actual), 110.0)}, index=actual.index)
    fc = make_forecast(actual, _zero_error_spec(spec), np.random.default_rng(0), nominal=nominal)
    pd.testing.assert_series_equal(fc["pv_avail_kw"], actual["pv_avail_kw"])
    pd.testing.assert_series_equal(fc["space_cooling_kw"], actual["space_cooling_kw"])
    # base load forecast is built from the noise-free nominal, not the noisy actual
    np.testing.assert_allclose(fc["base_load_kw"], 110.0)


def test_error_statistics(spec: PlantSpec) -> None:
    """Multiplicative errors have the configured std and AR(1) persistence."""
    rng = np.random.default_rng(2024)
    actual = _actual(n=96, pv=100.0)
    day = actual["pv_avail_kw"].to_numpy() > 0
    pv_err, bl_err, sc_err, pv_lag = [], [], [], []
    for _ in range(300):
        fc = make_forecast(actual, spec, rng)
        e_pv = fc["pv_avail_kw"].to_numpy()[day] / 100.0 - 1.0
        pv_err.append(e_pv)
        pv_lag.append(np.column_stack([e_pv[:-1], e_pv[1:]]))
        bl_err.append(fc["base_load_kw"].to_numpy() / 110.0 - 1.0)
        sc_err.append(fc["space_cooling_kw"].to_numpy() / 200.0 - 1.0)
    pv_all = np.concatenate(pv_err)
    assert abs(pv_all.mean()) < 0.01
    assert pv_all.std() == pytest.approx(spec.faults.pv_forecast_error_std_frac, rel=0.08)
    lag = np.concatenate(pv_lag)
    assert np.corrcoef(lag[:, 0], lag[:, 1])[0, 1] == pytest.approx(0.9, abs=0.03)
    sigma_load = spec.faults.load_forecast_error_std_frac
    assert np.concatenate(bl_err).std() == pytest.approx(sigma_load, rel=0.1)
    assert np.concatenate(sc_err).std() == pytest.approx(sigma_load, rel=0.1)
    # base load and space cooling errors are independent
    r = np.corrcoef(np.concatenate(bl_err), np.concatenate(sc_err))[0, 1]
    assert abs(r) < 0.1


def test_missing_column_rejected(spec: PlantSpec) -> None:
    with pytest.raises(ValueError):
        make_forecast(_actual().drop(columns=["hour"]), spec, np.random.default_rng(0))
