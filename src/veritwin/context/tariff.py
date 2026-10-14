"""Time-of-day electricity tariff (TNERC HT-I style) and daily bill arithmetic.

Units: energy price INR/kWh, power kW, demand kVA, money INR.

Price rule: price(t) = energy_inr_per_kwh * m(t), where m(t) is the multiplier of the ToD period
containing the step-start hour (start <= h < end; a period with start > end wraps past midnight)
and 1.0 ("normal") outside all periods. The optional `solar_hours = [start, end, multiplier]`
(a Rule 8A style solar-hours tariff) takes precedence over the ToD periods inside its window,
because that rule fixes the solar-hours tariff relative to the normal tariff.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from veritwin.spec import PlantSpec

_MINUTES_PER_DAY = 24 * 60


def in_hour_window(hours: ArrayLike, start: float, end: float) -> NDArray[np.bool_]:
    """Mask of local hours h in [start, end); start > end wraps past midnight, [0, 24] is all."""
    hours = np.asarray(hours, dtype=np.float64)
    if start <= end:
        return (hours >= start) & (hours < end)
    return (hours >= start) | (hours < end)


def _check_window(start: float, end: float, multiplier: float, what: str) -> None:
    if not (0.0 <= start <= 24.0 and 0.0 <= end <= 24.0):
        raise ValueError(f"{what}: hours must lie in [0, 24], got [{start}, {end}]")
    if start == end:
        raise ValueError(f"{what}: empty window [{start}, {end}]")
    if multiplier <= 0.0:
        raise ValueError(f"{what}: multiplier must be > 0, got {multiplier}")


def local_hours(timestamps: ArrayLike | pd.DatetimeIndex, timezone: str) -> NDArray[np.float64]:
    """Fractional local hour of day (0 <= h < 24) of each timestamp.

    tz-aware timestamps are converted to `timezone`; naive ones are taken as already local.
    """
    idx = pd.DatetimeIndex(timestamps)
    idx = idx.tz_localize(timezone) if idx.tz is None else idx.tz_convert(timezone)
    return (idx.hour + idx.minute / 60.0 + idx.second / 3600.0).to_numpy(dtype=np.float64)


class TariffModel:
    """Energy price, demand charge and day cost from `spec.tariff` and `spec.grid`."""

    def __init__(self, spec: PlantSpec) -> None:
        self.spec = spec
        self.tariff = spec.tariff
        self.timezone = spec.site.timezone
        self.dt_h = spec.time.dt_h
        self.power_factor = spec.grid.power_factor
        self.base_inr_per_kwh = float(spec.tariff.energy_inr_per_kwh)
        self.periods: tuple[tuple[float, float, float], ...] = tuple(
            (float(s), float(e), float(m)) for s, e, m in spec.tariff.periods
        )
        for i, (s, e, m) in enumerate(self.periods):
            _check_window(s, e, m, f"tariff period {i}")
        self._check_no_overlap(self.periods)
        self.solar_hours: tuple[float, float, float] | None = None
        if spec.tariff.solar_hours is not None:
            s, e, m = (float(v) for v in spec.tariff.solar_hours)
            _check_window(s, e, m, "solar_hours")
            self.solar_hours = (s, e, m)

    @staticmethod
    def _check_no_overlap(periods: Sequence[tuple[float, float, float]]) -> None:
        minutes = np.arange(_MINUTES_PER_DAY) / 60.0
        count = np.zeros(_MINUTES_PER_DAY, dtype=int)
        for s, e, _ in periods:
            count += in_hour_window(minutes, s, e)
        if np.any(count > 1):
            raise ValueError("tariff periods overlap")

    def multiplier_at_hours(self, hours: ArrayLike) -> NDArray[np.float64]:
        """Multiplier on the energy charge for fractional local hours of day (dimensionless)."""
        h = np.mod(np.asarray(hours, dtype=np.float64), 24.0)
        mult = np.ones_like(h)
        for s, e, m in self.periods:
            mult = np.where(in_hour_window(h, s, e), m, mult)
        if self.solar_hours is not None:
            s, e, m = self.solar_hours
            mult = np.where(in_hour_window(h, s, e), m, mult)
        return mult

    def energy_price(self, timestamps: ArrayLike | pd.DatetimeIndex) -> NDArray[np.float64]:
        """Energy charge, INR/kWh, for steps starting at `timestamps` (period from the start hour)."""
        return self.base_inr_per_kwh * self.multiplier_at_hours(
            local_hours(timestamps, self.timezone)
        )

    def demand_charge_per_day(self, peak_kw: float | ArrayLike) -> float | NDArray[np.float64]:
        """Demand charge for one day, INR.

        = peak_kw / power_factor (kVA) * demand_inr_per_kva_month / days_per_month, where
        peak_kw is the highest 15-minute mean grid import of the day.
        """
        kva = np.asarray(peak_kw, dtype=np.float64) / self.power_factor
        out = kva * self.tariff.demand_inr_per_kva_month / self.tariff.days_per_month
        return float(out) if out.ndim == 0 else out

    def day_cost(
        self, p_grid_kw: ArrayLike, timestamps: ArrayLike | pd.DatetimeIndex
    ) -> dict[str, float]:
        """Bill for one day: {"energy_inr", "demand_inr", "total_inr"}.

        `p_grid_kw` [T] are 15-minute mean grid imports, kW, for steps starting at `timestamps`.
        Negative values (export) earn nothing (export is not allowed) and are clipped to 0.
        energy = sum(p * dt_h * price); demand = demand_charge_per_day(max p).
        """
        p = np.clip(np.asarray(p_grid_kw, dtype=np.float64), 0.0, None)
        price = self.energy_price(timestamps)
        if p.shape != price.shape:
            raise ValueError(f"p_grid_kw shape {p.shape} != timestamps shape {price.shape}")
        energy = float(np.sum(p * self.dt_h * price))
        demand = float(self.demand_charge_per_day(float(p.max()) if p.size else 0.0))
        return {"energy_inr": energy, "demand_inr": demand, "total_inr": energy + demand}
