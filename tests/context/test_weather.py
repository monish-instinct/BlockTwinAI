from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from veritwin.context.solar import clear_sky_ghi_wm2
from veritwin.context.weather import (
    DEFAULT_CACHE_DIR,
    WEATHER_COLUMNS,
    fetch_openmeteo,
    hourly_to_steps,
    openmeteo_cache_path,
    select_weather,
    synthetic_weather,
)
from veritwin.spec import PlantSpec

TZ = "Asia/Kolkata"
FakeHourly = Callable[[str, str], pd.DataFrame]


# ---- synthetic weather -------------------------------------------------------------------------
def test_synthetic_structure(spec: PlantSpec) -> None:
    wx = synthetic_weather("2025-05-10", 3, spec=spec)
    assert list(wx.columns) == list(WEATHER_COLUMNS)
    assert len(wx) == spec.time.horizon_steps
    assert str(wx.index.tz) == TZ
    assert wx.index[0] == pd.Timestamp("2025-05-10 00:00", tz=TZ)
    assert (wx.index[1] - wx.index[0]) == pd.Timedelta(minutes=15)
    assert not wx.isna().to_numpy().any()


def test_synthetic_reproducible(spec: PlantSpec) -> None:
    a = synthetic_weather("2025-05-10", 11, spec=spec)
    b = synthetic_weather("2025-05-10", 11, spec=spec)
    c = synthetic_weather("2025-05-10", 12, spec=spec)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


@pytest.mark.parametrize("seed", range(12))
def test_synthetic_is_vellore_like(spec: PlantSpec, seed: int) -> None:
    wx = synthetic_weather("2025-04-15", seed, spec=spec)
    t, rh, ghi = (wx[c].to_numpy() for c in WEATHER_COLUMNS)
    assert 20.0 < t.min() < 28.0 and 30.0 < t.max() < 41.0
    assert 4 <= wx.index[int(t.argmin())].hour <= 7  # flat minimum around dawn
    assert 12 <= wx.index[int(t.argmax())].hour <= 16
    assert np.all((rh >= 5.0) & (rh <= 100.0))
    assert np.corrcoef(t, rh)[0, 1] < -0.8  # RH inverse to temperature
    hours = wx.index.hour.to_numpy()
    assert np.all(ghi[(hours < 5) | (hours >= 19)] == 0.0)
    mid = wx.index + pd.Timedelta(minutes=7.5)
    clear = clear_sky_ghi_wm2(mid, spec.site.latitude, spec.site.longitude)
    assert np.all(ghi <= clear + 1e-9)
    assert 300.0 < ghi.max() < 1100.0


def test_synthetic_has_cloud_dips_sometimes(spec: PlantSpec) -> None:
    mid_ratio = []
    for seed in range(30):
        wx = synthetic_weather("2025-04-15", seed, spec=spec)
        mid = wx.index + pd.Timedelta(minutes=7.5)
        clear = clear_sky_ghi_wm2(mid, spec.site.latitude, spec.site.longitude)
        noon = slice(40, 64)  # 10:00-16:00
        mid_ratio.append(np.min(wx["ghi_wm2"].to_numpy()[noon] / clear[noon]))
    mid_ratio = np.array(mid_ratio)
    assert np.any(mid_ratio < 0.6)  # some days have deep cloud dips
    assert np.any(mid_ratio > 0.8)  # and some are nearly clear


# ---- Open-Meteo resampling ---------------------------------------------------------------------
def test_hourly_to_steps_interpolation_and_ghi_shift() -> None:
    idx = pd.date_range("2025-03-01", "2025-03-04", freq="h", tz="UTC")
    secs = (idx - idx[0]) / pd.Timedelta(seconds=1)
    # Linear signals: temperature sampled at the stamp, GHI as the mean of the preceding hour
    # (for a linear signal, the mean over [T-1h, T) equals its value at T-30min).
    hourly = pd.DataFrame(
        {
            "temperature_2m": 20.0 + secs / 36000.0,
            "relative_humidity_2m": np.full(len(idx), 55.0),
            "shortwave_radiation": 100.0 + (secs - 1800.0) / 3600.0,
        },
        index=idx,
    )
    out = hourly_to_steps(hourly, "2025-03-02", "2025-03-02", step_minutes=15, timezone=TZ)
    assert len(out) == 96 and str(out.index.tz) == TZ
    assert out.index[0] == pd.Timestamp("2025-03-02 00:00", tz=TZ)
    mid_secs = ((out.index + pd.Timedelta(minutes=7.5)).tz_convert("UTC") - idx[0]) / pd.Timedelta(
        seconds=1
    )
    np.testing.assert_allclose(out["t_out_c"], 20.0 + mid_secs / 36000.0, atol=1e-9)
    np.testing.assert_allclose(out["ghi_wm2"], 100.0 + mid_secs / 3600.0, atol=1e-9)
    np.testing.assert_allclose(out["rh_pct"], 55.0)


def test_hourly_to_steps_rejects_gaps_and_short_coverage(fake_openmeteo_hourly: FakeHourly) -> None:
    hourly = fake_openmeteo_hourly("2025-03-01", "2025-03-03")
    gappy = hourly.copy()
    gappy.iloc[60:66, 0] = np.nan  # 6 h hole in temperature
    with pytest.raises(ValueError, match="gap"):
        hourly_to_steps(gappy, "2025-03-01", "2025-03-03")
    small = hourly.copy()
    small.iloc[61, 0] = np.nan  # one missing hour is bridged
    assert not hourly_to_steps(small, "2025-03-01", "2025-03-03").isna().to_numpy().any()
    with pytest.raises(ValueError, match="cover"):
        hourly_to_steps(hourly, "2025-03-01", "2025-03-06")


def _mock_client(fake: FakeHourly, calls: list[httpx.Request]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        q = request.url.params
        hourly = fake(q["start_date"], q["end_date"]).loc[q["start_date"] : q["end_date"]]
        secs = (hourly.index - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)
        body = {
            "hourly_units": {
                "time": "unixtime",
                "temperature_2m": "°C",
                "relative_humidity_2m": "%",
                "shortwave_radiation": "W/m²",
            },
            "hourly": {"time": [int(s) for s in secs]}
            | {c: hourly[c].round(2).tolist() for c in hourly.columns},
        }
        return httpx.Response(200, content=json.dumps(body).encode())

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_openmeteo_offline_with_mock(
    tmp_path: Path, fake_openmeteo_hourly: FakeHourly
) -> None:
    calls: list[httpx.Request] = []
    with _mock_client(fake_openmeteo_hourly, calls) as client:
        df = fetch_openmeteo(12.9165, 79.1325, "2025-02-01", "2025-02-03", tmp_path, client=client)
    assert len(calls) == 1
    q = calls[0].url.params
    assert q["start_date"] == "2025-01-31" and q["end_date"] == "2025-02-04"  # padded UTC range
    assert q["timezone"] == "GMT"
    assert set(q["hourly"].split(",")) == {
        "temperature_2m",
        "relative_humidity_2m",
        "shortwave_radiation",
    }
    assert calls[0].url.host == "archive-api.open-meteo.com"
    assert list(df.columns) == list(WEATHER_COLUMNS)
    assert len(df) == 3 * 96 and str(df.index.tz) == TZ
    assert df.index[0] == pd.Timestamp("2025-02-01 00:00", tz=TZ)
    assert df.index[-1] == pd.Timestamp("2025-02-03 23:45", tz=TZ)
    assert not df.isna().to_numpy().any()
    cache = openmeteo_cache_path(12.9165, 79.1325, "2025-02-01", "2025-02-03", tmp_path)
    assert cache.exists()
    # Second call is served from the cache without touching the network.
    again = fetch_openmeteo(
        12.9165, 79.1325, "2025-02-01", "2025-02-03", tmp_path, allow_network=False
    )
    pd.testing.assert_frame_equal(df, again)


def test_fetch_openmeteo_no_cache_no_network(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        fetch_openmeteo(12.9, 79.1, "2025-02-01", "2025-02-02", tmp_path, allow_network=False)


def test_fetch_openmeteo_rejects_wrong_units(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = {"hourly_units": {"temperature_2m": "°F"}, "hourly": {"time": []}}
        return httpx.Response(200, content=json.dumps(body).encode())

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(ValueError, match="°F"),
    ):
        fetch_openmeteo(12.9, 79.1, "2025-02-01", "2025-02-01", tmp_path, client=client)


# ---- select_weather ----------------------------------------------------------------------------
def _day(date: str) -> pd.DatetimeIndex:
    return pd.date_range(date, periods=96, freq="15min", tz=TZ, name="timestamp")


def test_select_weather_from_step_frame(fake_openmeteo_hourly: FakeHourly) -> None:
    steps = hourly_to_steps(
        fake_openmeteo_hourly("2025-02-01", "2025-02-03"), "2025-02-01", "2025-02-03"
    )
    idx = _day("2025-02-02")
    out = select_weather(steps, idx)
    pd.testing.assert_frame_equal(out, steps.loc[idx], check_freq=False)
    # naive index is read as local time
    naive = steps.tz_localize(None)
    pd.testing.assert_frame_equal(select_weather(naive, idx), out, check_freq=False)


def test_select_weather_from_raw_hourly(fake_openmeteo_hourly: FakeHourly) -> None:
    raw = fake_openmeteo_hourly("2025-02-01", "2025-02-03")
    idx = _day("2025-02-02")
    out = select_weather(raw, idx)
    ref = hourly_to_steps(raw, "2025-02-02", "2025-02-02")
    np.testing.assert_allclose(out.to_numpy(), ref.to_numpy())
    assert out.index.equals(idx)


def test_select_weather_interpolates_coarse_frame() -> None:
    hourly_idx = pd.date_range("2025-02-01 23:00", "2025-02-03 01:00", freq="h", tz=TZ)
    x = np.arange(len(hourly_idx), dtype=float)
    coarse = pd.DataFrame({"t_out_c": 25.0 + x, "rh_pct": 60.0, "ghi_wm2": 0.0}, index=hourly_idx)
    idx = _day("2025-02-02")
    out = select_weather(coarse, idx)
    assert out["t_out_c"].iloc[0] == pytest.approx(26.0)
    assert out["t_out_c"].iloc[1] == pytest.approx(26.25)
    with pytest.raises(ValueError):
        select_weather(coarse, _day("2025-02-03"))
    with pytest.raises(ValueError):
        select_weather(coarse.drop(columns=["rh_pct"]), idx)


# ---- the cached real download (offline read) and the live API (network) ------------------------
REAL_CACHE = openmeteo_cache_path(12.9165, 79.1325, "2025-01-01", "2025-12-31", DEFAULT_CACHE_DIR)


@pytest.mark.skipif(not REAL_CACHE.exists(), reason="2025 Open-Meteo cache not downloaded")
def test_cached_2025_site_weather(spec: PlantSpec) -> None:
    df = fetch_openmeteo(
        spec.site.latitude, spec.site.longitude, "2025-01-01", "2025-12-31", allow_network=False
    )
    assert len(df) == 365 * 96
    assert not df.isna().to_numpy().any()
    assert 10.0 < df["t_out_c"].min() and df["t_out_c"].max() < 46.0
    assert 18.0 < df["t_out_c"].mean() < 32.0
    assert df["ghi_wm2"].max() < 1200.0
    # irradiance centroid of the year falls near local solar noon (~12:15 IST)
    h = df.index.hour + df.index.minute / 60.0 + 0.125
    centroid = float(np.sum(h * df["ghi_wm2"]) / df["ghi_wm2"].sum())
    assert centroid == pytest.approx(12.2, abs=0.2)


@pytest.mark.network
def test_fetch_openmeteo_live(tmp_path: Path, spec: PlantSpec) -> None:
    df = fetch_openmeteo(
        spec.site.latitude, spec.site.longitude, "2025-03-01", "2025-03-02", tmp_path
    )
    assert len(df) == 2 * 96
    assert not df.isna().to_numpy().any()
