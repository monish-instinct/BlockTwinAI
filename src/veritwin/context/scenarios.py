"""Day scenarios: build a full `DayContext` (actual and forecast context, quotas, windows).

Context columns (`veritwin.schema.CONTEXT`), per 15-minute step starting at the index time:
- weather (`t_out_c` degC, `rh_pct` %, `ghi_wm2` W/m2): synthetic or from a weather frame;
- `t_wb_c`: Stull wet bulb, degC;
- `pv_avail_kw`: PV AC power before curtailment, kW (faults such as `pv_derate` are NOT applied
  here; they travel in `DayContext.faults` for the emulator);
- `base_load_kw`: `day_kw` inside `day_hours`, `night_kw` outside, plus Gaussian noise of
  `noise_std_kw` in the actual frame only, clipped at 0 kW;
- `space_cooling_kw`, kW_th: base + occupied extra inside `occupied_hours` +
  sensitivity * max(0, t_out - balance point);
- `price_inr_per_kwh` from `TariffModel`, `co2_kg_per_kwh` constant from the spec,
  `hour` = local hour of the step start.
Hour windows are [start, end) on the step-start hour (start > end wraps past midnight).

Randomness: `seed` feeds a `numpy.random.SeedSequence` split into independent streams for the
weather, the base-load noise and the forecast errors, so e.g. `forecast_noise` never changes
the actual frame.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from veritwin.context.forecasts import make_forecast
from veritwin.context.psychro import wet_bulb_stull
from veritwin.context.solar import pv_ac_kw
from veritwin.context.tariff import TariffModel, in_hour_window, local_hours
from veritwin.context.weather import (
    DateLike,
    day_index,
    select_weather,
    synthetic_weather,
    to_local_midnight,
)
from veritwin.schema import CONTEXT, DayContext, FaultEvent
from veritwin.spec import PlantSpec


def base_load_nominal_kw(hours: ArrayLike, spec: PlantSpec) -> NDArray[np.float64]:
    """Noise-free non-controllable electric load, kW, at local step-start hours."""
    bl = spec.base_load
    day = in_hour_window(hours, bl.day_hours[0], bl.day_hours[1])
    return np.where(day, bl.day_kw, bl.night_kw).astype(np.float64)


def space_cooling_kw(hours: ArrayLike, t_out_c: ArrayLike, spec: PlantSpec) -> NDArray[np.float64]:
    """Space cooling demand on the chilled-water loop, kW_th."""
    sc = spec.space_cooling
    occupied = in_hour_window(hours, sc.occupied_hours[0], sc.occupied_hours[1])
    excess_k = np.clip(np.asarray(t_out_c, dtype=np.float64) - sc.balance_point_c, 0.0, None)
    return (
        sc.base_kw_th
        + sc.occupied_extra_kw_th * occupied
        + (sc.temp_sensitivity_kw_th_per_k * excess_k)
    )


def allowed_steps_mask(hours: ArrayLike, allowed_hours: tuple[float, float]) -> NDArray[np.bool_]:
    """Bool mask of steps whose start hour lies in the machine's allowed window."""
    return in_hour_window(hours, allowed_hours[0], allowed_hours[1])


def make_day(
    spec: PlantSpec,
    date: DateLike,
    *,
    weather: str | pd.DataFrame = "synthetic",
    seed: int = 0,
    faults: Sequence[FaultEvent] = (),
    forecast_noise: bool = True,
) -> DayContext:
    """Build the `DayContext` for one local calendar day (`horizon_steps` steps from 00:00).

    `weather` is "synthetic" (offline generator, `synthetic_weather`) or a weather DataFrame
    covering the day (e.g. from `fetch_openmeteo`, or a raw hourly Open-Meteo frame).
    With `forecast_noise=False`, `frame` and `actual` are the same object (perfect information).
    Quotas are `daily_quota_units`; `deadline_step = spec.time.step_of_hour(deadline_hour)`, i.e.
    the quota must be met in the state after step `deadline_step - 1`.
    """
    idx = day_index(date, spec)
    weather_ss, load_ss, forecast_ss = np.random.SeedSequence(seed).spawn(3)

    if isinstance(weather, str):
        if weather != "synthetic":
            raise ValueError(f"unknown weather source {weather!r}")
        wx = synthetic_weather(idx[0], weather_ss, spec=spec)
    else:
        wx = select_weather(weather, idx)

    hours = local_hours(idx, spec.site.timezone)
    t_out = wx["t_out_c"].to_numpy(dtype=np.float64)
    rh = wx["rh_pct"].to_numpy(dtype=np.float64)
    ghi = wx["ghi_wm2"].to_numpy(dtype=np.float64)

    base_nominal = base_load_nominal_kw(hours, spec)
    load_rng = np.random.default_rng(load_ss)
    base_actual = np.clip(
        base_nominal + load_rng.normal(0.0, spec.base_load.noise_std_kw, size=len(idx)), 0.0, None
    )

    actual = pd.DataFrame(
        {
            "t_out_c": t_out,
            "rh_pct": rh,
            "t_wb_c": wet_bulb_stull(t_out, rh),
            "ghi_wm2": ghi,
            "pv_avail_kw": pv_ac_kw(ghi, t_out, spec.pv),
            "base_load_kw": base_actual,
            "space_cooling_kw": space_cooling_kw(hours, t_out, spec),
            "price_inr_per_kwh": TariffModel(spec).energy_price(idx),
            "co2_kg_per_kwh": np.full(len(idx), spec.emissions.grid_kg_co2_per_kwh),
            "hour": hours,
        },
        index=idx,
    ).loc[:, list(CONTEXT)]
    if actual.isna().to_numpy().any():
        bad = actual.columns[actual.isna().any()].tolist()
        raise ValueError(f"context has NaNs in {bad}")

    if forecast_noise:
        nominal = pd.DataFrame({"base_load_kw": base_nominal}, index=idx)
        frame = make_forecast(actual, spec, np.random.default_rng(forecast_ss), nominal=nominal)
    else:
        frame = actual

    machines = spec.machines
    return DayContext(
        date=to_local_midnight(date, spec.site.timezone),
        frame=frame,
        actual=actual,
        quotas={m.id: float(m.daily_quota_units) for m in machines},
        deadline_step={m.id: spec.time.step_of_hour(m.deadline_hour) for m in machines},
        allowed_steps={m.id: allowed_steps_mask(hours, m.allowed_hours) for m in machines},
        faults=tuple(faults),
        seed=int(seed),
    )


def day_seed(seed: int, day_offset: int) -> int:
    """Independent per-day seed (uint32) for day `day_offset` of a run seeded with `seed`."""
    return int(np.random.SeedSequence([seed, day_offset]).generate_state(1, dtype=np.uint32)[0])


def make_days(
    spec: PlantSpec,
    start_date: DateLike,
    n_days: int,
    seed: int = 0,
    *,
    weather: str | pd.DataFrame = "synthetic",
    forecast_noise: bool = True,
    faults: Mapping[int, Sequence[FaultEvent]] | None = None,
) -> list[DayContext]:
    """Consecutive days from `start_date`; day i uses `day_seed(seed, i)` and `faults[i]`."""
    start = to_local_midnight(start_date, spec.site.timezone)
    faults = {} if faults is None else faults
    return [
        make_day(
            spec,
            start + pd.DateOffset(days=i),
            weather=weather,
            seed=day_seed(seed, i),
            faults=faults.get(i, ()),
            forecast_noise=forecast_noise,
        )
        for i in range(n_days)
    ]
