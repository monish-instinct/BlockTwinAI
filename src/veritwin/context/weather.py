"""Site weather: Open-Meteo historical archive (cached) and an offline synthetic generator.

Every weather frame returned here has one row per control step, indexed by tz-aware step-start
timestamps in the site timezone, with columns `WEATHER_COLUMNS`:
- `t_out_c`: outdoor dry-bulb temperature, degC
- `rh_pct`: relative humidity, %
- `ghi_wm2`: global horizontal irradiance, W/m2
Each row represents the mean over the step [t, t + step), approximated by the value at the
step midpoint.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from veritwin.context.psychro import relative_humidity_from_dewpoint
from veritwin.context.solar import clear_sky_ghi_wm2
from veritwin.spec import REPO_ROOT, PlantSpec, load_spec

WEATHER_COLUMNS: tuple[str, ...] = ("t_out_c", "rh_pct", "ghi_wm2")

OPENMETEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
# Open-Meteo hourly variable -> our column name.
OPENMETEO_VARIABLES: dict[str, str] = {
    "temperature_2m": "t_out_c",  # instantaneous at the timestamp, degC
    "relative_humidity_2m": "rh_pct",  # instantaneous at the timestamp, %
    "shortwave_radiation": "ghi_wm2",  # mean over the PRECEDING hour, W/m2
}
_OPENMETEO_UNITS = {
    "temperature_2m": "°C",
    "relative_humidity_2m": "%",
    "shortwave_radiation": "W/m²",
}
# Variables that Open-Meteo reports as a mean over the preceding hour.
_BACKWARD_MEAN_VARIABLES = frozenset({"shortwave_radiation"})
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "weather"

DateLike = str | dt.date | dt.datetime | pd.Timestamp


# ---- time helpers ------------------------------------------------------------------------------
def to_local_midnight(date: DateLike, timezone: str) -> pd.Timestamp:
    """Local 00:00 (tz-aware, in `timezone`) of the calendar day `date`.

    A tz-aware input is converted to `timezone` first; a naive one is read as local.
    """
    ts = pd.Timestamp(date)
    ts = ts.tz_localize(timezone) if ts.tz is None else ts.tz_convert(timezone)
    return ts.normalize()


def day_index(date: DateLike, spec: PlantSpec) -> pd.DatetimeIndex:
    """Step-start timestamps of one planning day: `horizon_steps` steps from local 00:00."""
    start = to_local_midnight(date, spec.site.timezone)
    return pd.date_range(
        start,
        periods=spec.time.horizon_steps,
        freq=pd.Timedelta(minutes=spec.time.step_minutes),
        name="timestamp",
    )


def _epoch_seconds(idx: pd.DatetimeIndex) -> NDArray[np.float64]:
    return idx.tz_convert("UTC").as_unit("ns").asi8.astype(np.float64) / 1e9


def _interp_checked(
    x_target: NDArray[np.float64],
    x_src: NDArray[np.float64],
    y_src: NDArray[np.float64],
    name: str,
    max_gap_s: float,
) -> NDArray[np.float64]:
    """Linear interpolation that refuses to extrapolate or bridge gaps longer than `max_gap_s`."""
    ok = np.isfinite(y_src)
    xs, ys = x_src[ok], y_src[ok]
    if xs.size < 2:
        raise ValueError(f"{name}: fewer than two valid samples")
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    if x_target.min() < xs[0] - 1e-6 or x_target.max() > xs[-1] + 1e-6:
        raise ValueError(f"{name}: weather data does not cover the requested period")
    right = np.clip(np.searchsorted(xs, x_target, side="left"), 1, xs.size - 1)
    gaps = xs[right] - xs[right - 1]
    if np.any(gaps > max_gap_s):
        raise ValueError(f"{name}: data gap longer than {max_gap_s / 3600:.1f} h")
    return np.interp(x_target, xs, ys)


# ---- Open-Meteo --------------------------------------------------------------------------------
def _as_date(d: DateLike) -> dt.date:
    return pd.Timestamp(d).date()


def openmeteo_cache_path(
    lat: float, lon: float, start: DateLike, end: DateLike, cache_dir: str | Path
) -> Path:
    """Parquet cache file for one (site, local date range) request."""
    return Path(cache_dir) / (
        f"openmeteo_{lat:.4f}_{lon:.4f}_{_as_date(start)}_{_as_date(end)}_hourly.parquet"
    )


def _download_openmeteo_hourly(
    lat: float,
    lon: float,
    start_utc: dt.date,
    end_utc: dt.date,
    client: httpx.Client | None,
    timeout_s: float,
) -> pd.DataFrame:
    """Download raw hourly data (UTC index, Open-Meteo variable names and units)."""
    params: dict[str, str | float] = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_utc.isoformat(),
        "end_date": end_utc.isoformat(),
        "hourly": ",".join(OPENMETEO_VARIABLES),
        "timezone": "GMT",
        "timeformat": "unixtime",
    }
    own_client = client is None
    c = httpx.Client(timeout=timeout_s) if client is None else client
    try:
        resp = c.get(OPENMETEO_ARCHIVE_URL, params=params)
        resp.raise_for_status()
        payload = resp.json()
    finally:
        if own_client:
            c.close()
    if "hourly" not in payload:
        raise ValueError(f"unexpected Open-Meteo response: {payload.get('reason', payload)}")
    units = payload.get("hourly_units", {})
    for var, unit in _OPENMETEO_UNITS.items():
        if var in units and units[var] != unit:
            raise ValueError(f"Open-Meteo {var} in {units[var]!r}, expected {unit!r}")
    hourly = payload["hourly"]
    idx = pd.to_datetime(np.asarray(hourly["time"], dtype=np.int64), unit="s", utc=True)
    data = {
        var: np.asarray([np.nan if v is None else v for v in hourly[var]], dtype=np.float64)
        for var in OPENMETEO_VARIABLES
    }
    return pd.DataFrame(data, index=pd.DatetimeIndex(idx, name="time_utc"))


def hourly_to_steps(
    hourly: pd.DataFrame,
    start: DateLike,
    end: DateLike,
    *,
    step_minutes: int = 15,
    timezone: str = "Asia/Kolkata",
    max_gap_h: float = 3.0,
) -> pd.DataFrame:
    """Resample raw Open-Meteo hourly data to step means over local dates start..end inclusive.

    Temperature and RH are instantaneous at the hourly stamp; shortwave radiation is the mean
    over the preceding hour, so it is placed at the middle of that hour (stamp - 30 min). Each
    series is then linearly interpolated to the step midpoints. RH is clipped to [0, 100] % and
    GHI to >= 0 W/m2. A naive index is read as UTC.
    """
    idx = pd.DatetimeIndex(hourly.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    x_src = _epoch_seconds(idx)
    t0 = to_local_midnight(start, timezone)
    t1 = to_local_midnight(_as_date(end) + dt.timedelta(days=1), timezone)
    step = pd.Timedelta(minutes=step_minutes)
    grid = pd.date_range(t0, t1, freq=step, inclusive="left", name="timestamp")
    x_mid = _epoch_seconds(grid + step / 2)
    out = {}
    for var, col in OPENMETEO_VARIABLES.items():
        if var not in hourly.columns:
            raise ValueError(f"hourly weather lacks column {var!r}")
        shift = -1800.0 if var in _BACKWARD_MEAN_VARIABLES else 0.0
        y = hourly[var].to_numpy(dtype=np.float64)
        out[col] = _interp_checked(x_mid, x_src + shift, y, var, max_gap_h * 3600.0)
    df = pd.DataFrame(out, index=grid)
    df["rh_pct"] = df["rh_pct"].clip(0.0, 100.0)
    df["ghi_wm2"] = df["ghi_wm2"].clip(lower=0.0)
    return df.loc[:, list(WEATHER_COLUMNS)]


def fetch_openmeteo(
    lat: float,
    lon: float,
    start: DateLike,
    end: DateLike,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    *,
    step_minutes: int = 15,
    timezone: str = "Asia/Kolkata",
    allow_network: bool = True,
    refresh: bool = False,
    client: httpx.Client | None = None,
    timeout_s: float = 60.0,
) -> pd.DataFrame:
    """Historical site weather for local dates start..end (inclusive) at step resolution.

    Downloads hourly `temperature_2m` (degC), `relative_humidity_2m` (%) and
    `shortwave_radiation` (W/m2) from the Open-Meteo archive API (ERA5-based reanalysis), in UTC
    and padded by one day on each side so the local day boundaries are covered. The raw hourly
    response is cached as parquet in `cache_dir` (see `openmeteo_cache_path`) and reused on later
    calls; `refresh=True` forces a new download, `allow_network=False` raises
    FileNotFoundError instead of downloading. Returns a frame with `WEATHER_COLUMNS` indexed by
    tz-aware step-start timestamps in `timezone` (see `hourly_to_steps`).
    """
    start_d, end_d = _as_date(start), _as_date(end)
    if end_d < start_d:
        raise ValueError(f"end {end_d} is before start {start_d}")
    path = openmeteo_cache_path(lat, lon, start_d, end_d, cache_dir)
    if path.exists() and not refresh:
        hourly = pd.read_parquet(path)
    else:
        if not allow_network:
            raise FileNotFoundError(f"no cached weather at {path} and allow_network=False")
        hourly = _download_openmeteo_hourly(
            lat,
            lon,
            start_d - dt.timedelta(days=1),
            end_d + dt.timedelta(days=1),
            client,
            timeout_s,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        hourly.to_parquet(path)
    return hourly_to_steps(hourly, start_d, end_d, step_minutes=step_minutes, timezone=timezone)


def select_weather(weather: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Weather rows for the step-start timestamps `index` from a longer weather frame.

    Accepts a step-resolution frame with `WEATHER_COLUMNS` (e.g. from `fetch_openmeteo`; a
    naive index is read in the timezone of `index`) or a raw hourly Open-Meteo frame (its
    variable names as columns; converted with `hourly_to_steps`). Timestamps that are not in
    the frame are linearly interpolated in time; extrapolation raises ValueError.
    """
    tz = str(index.tz)
    step = index[1] - index[0] if len(index) > 1 else pd.Timedelta(minutes=15)
    if set(OPENMETEO_VARIABLES).issubset(weather.columns):
        days = hourly_to_steps(
            weather,
            index[0].date(),
            index[-1].date(),
            step_minutes=int(step / pd.Timedelta(minutes=1)),
            timezone=tz,
        )
        return select_weather(days, index)
    missing = [c for c in WEATHER_COLUMNS if c not in weather.columns]
    if missing:
        raise ValueError(f"weather frame lacks columns {missing}")
    src_idx = pd.DatetimeIndex(weather.index)
    src_idx = src_idx.tz_localize(tz) if src_idx.tz is None else src_idx.tz_convert(tz)
    src = weather.loc[:, list(WEATHER_COLUMNS)].set_axis(src_idx, axis=0).sort_index()
    src = src[~src.index.duplicated(keep="first")]
    if index.isin(src.index).all():
        out = src.loc[index].copy()
        if not out.isna().to_numpy().any():
            out.index = index
            return out
    x_src, x_tgt = _epoch_seconds(src.index), _epoch_seconds(index)
    data = {
        c: _interp_checked(x_tgt, x_src, src[c].to_numpy(dtype=np.float64), c, 3 * 3600.0)
        for c in WEATHER_COLUMNS
    }
    return pd.DataFrame(data, index=index)


# ---- synthetic weather -------------------------------------------------------------------------
def _diurnal_temperature(
    hour: NDArray[np.float64], t_min: float, t_max: float, h_min: float = 6.0, h_max: float = 14.5
) -> NDArray[np.float64]:
    """Two half-cosine diurnal temperature cycle, degC: minimum at h_min, maximum at h_max."""
    rise = (hour >= h_min) & (hour <= h_max)
    frac_rise = 0.5 * (1.0 - np.cos(np.pi * (hour - h_min) / (h_max - h_min)))
    since_max = np.mod(hour - h_max, 24.0)
    frac_fall = 0.5 * (1.0 + np.cos(np.pi * since_max / (24.0 - (h_max - h_min))))
    frac = np.where(rise, frac_rise, frac_fall)
    return t_min + (t_max - t_min) * frac


def ar1_series(n: int, std: float, phi: float, rng: np.random.Generator) -> NDArray[np.float64]:
    """Stationary zero-mean AR(1) series e[t] = phi * e[t-1] + w[t], marginal std `std`.

    The innovation std is std * sqrt(1 - phi**2); e[0] is drawn from the stationary law.
    """
    if not 0.0 <= phi < 1.0:
        raise ValueError(f"phi must be in [0, 1), got {phi}")
    e = np.empty(n)
    if n == 0:
        return e
    e[0] = rng.normal(0.0, std)
    innov = rng.normal(0.0, std * np.sqrt(1.0 - phi**2), size=n)
    for i in range(1, n):
        e[i] = phi * e[i - 1] + innov[i]
    return e


def synthetic_weather(
    date: DateLike,
    seed: int | np.random.SeedSequence = 0,
    *,
    spec: PlantSpec | None = None,
) -> pd.DataFrame:
    """A Vellore-like day of weather, generated offline and reproducibly from `seed`.

    - Sky: Haurwitz clear-sky GHI for the site and date, times a daily haze factor (0.85-1.0),
      times Gaussian-shaped cloud dips (Poisson number per day; 0 to ~8, depth 20-80 %, 10-45 min).
    - Temperature: two half-cosine diurnal cycle, minimum ~24 degC near 06:00 and maximum
      ~36 degC near 14:30 (each with random day-to-day spread; cloudy days run a little cooler),
      plus AR(1) noise of 0.3 degC.
    - Humidity: RH from a near-constant dew point (~21 degC, kept below the daily minimum), so RH
      falls as temperature rises (about 80-90 % at dawn, 40-50 % in the afternoon).

    `spec` supplies the site, timezone and step grid (default: `load_spec()`).
    """
    spec = load_spec() if spec is None else spec
    rng = np.random.default_rng(seed)
    idx = day_index(date, spec)
    step = pd.Timedelta(minutes=spec.time.step_minutes)
    mid = idx + step / 2
    mid_local = mid.tz_convert(spec.site.timezone)
    hour = (mid_local.hour + mid_local.minute / 60.0 + mid_local.second / 3600.0).to_numpy(
        dtype=np.float64
    )
    n = len(idx)  # midpoints run 00:07:30 .. 23:52:30 local, so 0 < hour < 24

    # Sky and irradiance.
    clear = clear_sky_ghi_wm2(mid, spec.site.latitude, spec.site.longitude)
    haze = rng.uniform(0.85, 1.0)
    cloud_rate = rng.choice(np.array([0.5, 2.0, 5.0]), p=[0.4, 0.4, 0.2])
    n_clouds = int(rng.poisson(cloud_rate))
    centres = rng.uniform(6.5, 18.0, size=n_clouds)
    widths_h = rng.uniform(10.0, 45.0, size=n_clouds) / 60.0
    depths = rng.uniform(0.2, 0.8, size=n_clouds)
    trans = np.ones(n)
    for c, w, d in zip(centres, widths_h, depths, strict=True):
        trans *= 1.0 - d * np.exp(-0.5 * ((hour - c) / w) ** 2)
    ghi = clear * haze * trans
    sun = clear > 0
    cloud_loss = 1.0 - float(np.sum(clear[sun] * trans[sun]) / np.sum(clear[sun]))

    # Temperature.
    t_min = 24.0 + rng.normal(0.0, 1.0)
    t_max = 36.0 + rng.normal(0.0, 1.5) - 4.0 * cloud_loss
    t_max = max(t_max, t_min + 4.0)
    t_out = _diurnal_temperature(hour, t_min, t_max) + ar1_series(n, 0.3, 0.9, rng)

    # Humidity from a slowly varying dew point that stays below the air temperature.
    t_dew_day = min(rng.normal(21.0, 1.5), t_min - 1.0)
    t_dew = np.minimum(t_dew_day + ar1_series(n, 0.4, 0.95, rng), t_out - 0.5)
    rh = np.clip(relative_humidity_from_dewpoint(t_out, t_dew), 5.0, 100.0)

    return pd.DataFrame(
        {"t_out_c": t_out, "rh_pct": rh, "ghi_wm2": np.clip(ghi, 0.0, None)}, index=idx
    )
