from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from veritwin.context.psychro import wet_bulb_stull
from veritwin.context.scenarios import (
    base_load_nominal_kw,
    day_seed,
    make_day,
    make_days,
    space_cooling_kw,
)
from veritwin.context.solar import pv_ac_kw
from veritwin.context.tariff import TariffModel
from veritwin.context.weather import (
    DEFAULT_CACHE_DIR,
    fetch_openmeteo,
    openmeteo_cache_path,
)
from veritwin.schema import CONTEXT, DayContext, FaultEvent
from veritwin.spec import PlantSpec

TZ = "Asia/Kolkata"
FakeHourly = Callable[[str, str], pd.DataFrame]


def _check_complete(day: DayContext, spec: PlantSpec) -> None:
    """Every CONTEXT column present, in order, with no NaNs, on the 96-step local grid."""
    for df in (day.frame, day.actual):
        assert list(df.columns) == list(CONTEXT)
        assert len(df) == spec.time.horizon_steps
        assert not df.isna().to_numpy().any()
        assert np.isfinite(df.to_numpy()).all()
        assert str(df.index.tz) == TZ
        assert df.index[0] == day.date
    assert day.context_array("frame").shape == (spec.time.horizon_steps, len(CONTEXT))
    assert day.context_array("actual").shape == (spec.time.horizon_steps, len(CONTEXT))


def _check_physics(day: DayContext, spec: PlantSpec) -> None:
    a = day.actual
    assert np.all(a["t_wb_c"] <= a["t_out_c"])
    assert np.all((a["pv_avail_kw"] >= 0) & (a["pv_avail_kw"] <= spec.pv.capacity_kwp))
    # Sunrise/sunset at Vellore stay within ~05:45-18:45 IST all year; hourly irradiance means
    # interpolated to 15 min can carry twilight values up to an hour beyond that.
    night = (a["hour"] < 5) | (a["hour"] >= 20)
    assert np.all(a.loc[night, "pv_avail_kw"] == 0.0)
    twilight = (a["hour"] >= 19) & (a["hour"] < 20)
    assert np.all(a.loc[twilight, "pv_avail_kw"] < 0.01 * spec.pv.capacity_kwp)
    assert np.all(a["base_load_kw"] >= 0) and np.all(a["space_cooling_kw"] >= 0)


def test_make_day_synthetic_fills_context(spec: PlantSpec) -> None:
    day = make_day(spec, "2025-05-10", seed=3)
    _check_complete(day, spec)
    _check_physics(day, spec)
    assert day.date == pd.Timestamp("2025-05-10", tz=TZ)
    assert day.seed == 3
    np.testing.assert_allclose(day.actual["hour"], np.arange(96) * 0.25)


def test_derived_columns_are_consistent(spec: PlantSpec) -> None:
    day = make_day(spec, "2025-05-10", seed=5)
    a = day.actual
    np.testing.assert_allclose(a["t_wb_c"], wet_bulb_stull(a["t_out_c"], a["rh_pct"]))
    np.testing.assert_allclose(a["pv_avail_kw"], pv_ac_kw(a["ghi_wm2"], a["t_out_c"], spec.pv))
    np.testing.assert_allclose(a["price_inr_per_kwh"], TariffModel(spec).energy_price(a.index))
    np.testing.assert_allclose(a["co2_kg_per_kwh"], spec.emissions.grid_kg_co2_per_kwh)
    np.testing.assert_allclose(
        a["space_cooling_kw"], space_cooling_kw(a["hour"], a["t_out_c"], spec)
    )


def test_space_cooling_and_base_load_formulae(spec: PlantSpec) -> None:
    sc = spec.space_cooling
    hours = np.array([3.0, 6.0, 14.0, 21.75, 22.0])
    t_out = np.array([22.0, 26.0, 36.0, 30.0, 30.0])
    expected = (
        sc.base_kw_th
        + sc.occupied_extra_kw_th * np.array([0, 1, 1, 1, 0])
        + sc.temp_sensitivity_kw_th_per_k * np.clip(t_out - sc.balance_point_c, 0, None)
    )
    np.testing.assert_allclose(space_cooling_kw(hours, t_out, spec), expected)
    # e.g. 14:00 at 36 degC: 60 + 80 + 8 * 12 = 236 kW_th
    assert expected[2] == pytest.approx(236.0)
    bl = spec.base_load
    np.testing.assert_allclose(
        base_load_nominal_kw(np.array([5.75, 6.0, 21.75, 22.0]), spec),
        [bl.night_kw, bl.day_kw, bl.day_kw, bl.night_kw],
    )


def test_base_load_noise_only_in_actual(spec: PlantSpec) -> None:
    resid = []
    for seed in range(20):
        day = make_day(spec, "2025-05-10", seed=seed, forecast_noise=False)
        nominal = base_load_nominal_kw(day.actual["hour"], spec)
        resid.append(day.actual["base_load_kw"].to_numpy() - nominal)
    r = np.concatenate(resid)
    assert abs(r.mean()) < 0.5
    assert r.std() == pytest.approx(spec.base_load.noise_std_kw, rel=0.1)


def test_forecast_noise_switch(spec: PlantSpec) -> None:
    perfect = make_day(spec, "2025-05-10", seed=8, forecast_noise=False)
    assert perfect.frame is perfect.actual
    noisy = make_day(spec, "2025-05-10", seed=8, forecast_noise=True)
    assert noisy.frame is not noisy.actual
    # the forecast switch never changes the realised day
    pd.testing.assert_frame_equal(perfect.actual, noisy.actual)
    for c in ("t_out_c", "rh_pct", "t_wb_c", "price_inr_per_kwh", "co2_kg_per_kwh", "hour"):
        np.testing.assert_array_equal(noisy.frame[c], noisy.actual[c])
    assert not np.allclose(noisy.frame["pv_avail_kw"], noisy.actual["pv_avail_kw"])
    assert not np.allclose(noisy.frame["base_load_kw"], noisy.actual["base_load_kw"])


def test_reproducible_and_seed_sensitive(spec: PlantSpec) -> None:
    a = make_day(spec, "2025-05-10", seed=21)
    b = make_day(spec, "2025-05-10", seed=21)
    c = make_day(spec, "2025-05-10", seed=22)
    pd.testing.assert_frame_equal(a.frame, b.frame)
    pd.testing.assert_frame_equal(a.actual, b.actual)
    assert not a.actual.equals(c.actual)


def test_quotas_deadlines_and_windows(spec: PlantSpec) -> None:
    day = make_day(spec, "2025-05-10", seed=0)
    for m in spec.machines:
        assert day.quotas[m.id] == m.daily_quota_units
        assert day.deadline_step[m.id] == spec.time.step_of_hour(m.deadline_hour)
        mask = day.allowed_steps[m.id]
        assert mask.dtype == bool and mask.shape == (spec.time.horizon_steps,)
    assert day.deadline_step == {"m1": 88, "m2": 88, "m3": 88}  # 22:00
    assert day.allowed_steps["m1"].all()  # [0, 24]
    m2 = day.allowed_steps["m2"]  # [6, 22]
    assert m2.sum() == 64
    assert not m2[23] and m2[24] and m2[87] and not m2[88]  # 05:45 no, 06:00 .. 21:45 yes
    # quotas are reachable inside the allowed window before the deadline
    for m in spec.machines:
        steps = np.count_nonzero(day.allowed_steps[m.id][: day.deadline_step[m.id]])
        assert steps * spec.time.dt_h * m.units_per_hour >= m.daily_quota_units


def test_faults_pass_through(spec: PlantSpec) -> None:
    faults = (FaultEvent("pv_derate", "pv", 40, 60, 0.5),)
    day = make_day(spec, "2025-05-10", seed=0, faults=faults)
    assert day.faults == faults
    # faults are applied by the emulator, not baked into the context
    clean = make_day(spec, "2025-05-10", seed=0)
    pd.testing.assert_frame_equal(day.actual, clean.actual)


def test_make_day_from_cached_openmeteo_frame(
    spec: PlantSpec, tmp_path: Path, fake_openmeteo_hourly: FakeHourly
) -> None:
    """Offline: a cache file in the Open-Meteo raw format -> fetch (no network) -> make_day."""
    lat, lon = spec.site.latitude, spec.site.longitude
    cache = openmeteo_cache_path(lat, lon, "2025-06-01", "2025-06-03", tmp_path)
    fake_openmeteo_hourly("2025-06-01", "2025-06-03").to_parquet(cache)
    weather = fetch_openmeteo(lat, lon, "2025-06-01", "2025-06-03", tmp_path, allow_network=False)
    for date in ("2025-06-01", "2025-06-02", "2025-06-03"):
        day = make_day(spec, date, weather=weather, seed=1)
        _check_complete(day, spec)
        _check_physics(day, spec)
        np.testing.assert_allclose(day.actual["t_out_c"], weather.loc[date, "t_out_c"])
    # the raw hourly frame is accepted directly as well
    raw_day = make_day(
        spec, "2025-06-02", weather=fake_openmeteo_hourly("2025-06-01", "2025-06-03"), seed=1
    )
    pd.testing.assert_frame_equal(
        raw_day.actual, make_day(spec, "2025-06-02", weather=weather, seed=1).actual
    )
    with pytest.raises(ValueError):
        make_day(spec, "2025-06-05", weather=weather, seed=1)


REAL_CACHE = openmeteo_cache_path(12.9165, 79.1325, "2025-01-01", "2025-12-31", DEFAULT_CACHE_DIR)


@pytest.mark.skipif(not REAL_CACHE.exists(), reason="2025 Open-Meteo cache not downloaded")
def test_make_days_from_real_cached_openmeteo(spec: PlantSpec) -> None:
    weather = fetch_openmeteo(
        spec.site.latitude, spec.site.longitude, "2025-01-01", "2025-12-31", allow_network=False
    )
    # first and last days of the year and a monsoon week
    for start, n in (("2025-01-01", 1), ("2025-07-14", 7), ("2025-12-31", 1)):
        for day in make_days(spec, start, n, seed=4, weather=weather):
            _check_complete(day, spec)
            _check_physics(day, spec)


def test_make_days(spec: PlantSpec) -> None:
    faults = {1: [FaultEvent("machine_breakdown", "m2", 30, 40)]}
    days = make_days(spec, "2025-01-30", 3, seed=9, faults=faults)
    assert [d.date for d in days] == [
        pd.Timestamp(s, tz=TZ) for s in ("2025-01-30", "2025-01-31", "2025-02-01")
    ]
    assert [d.seed for d in days] == [day_seed(9, i) for i in range(3)]
    assert len({d.seed for d in days}) == 3
    assert days[0].faults == () and days[1].faults == tuple(faults[1]) and days[2].faults == ()
    for d in days:
        _check_complete(d, spec)
    again = make_days(spec, "2025-01-30", 3, seed=9, faults=faults)
    for a, b in zip(days, again, strict=True):
        pd.testing.assert_frame_equal(a.frame, b.frame)
    # day i of a run equals make_day with the derived seed
    single = make_day(spec, "2025-01-31", seed=day_seed(9, 1))
    pd.testing.assert_frame_equal(single.actual, days[1].actual)


def test_unknown_weather_source(spec: PlantSpec) -> None:
    with pytest.raises(ValueError):
        make_day(spec, "2025-05-10", weather="era5")
