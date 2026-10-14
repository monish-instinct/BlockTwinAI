"""Psychrometric helpers (vectorised, numpy).

Units: temperatures in degC, relative humidity in percent (0-100), vapour pressure in hPa.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

# Stull (2011) is fitted for RH 5-99 % and T -20..50 degC; we clip RH into [5, 100] %.
_RH_MIN_PCT = 5.0
_RH_MAX_PCT = 100.0


def wet_bulb_stull(t_c: ArrayLike, rh_pct: ArrayLike) -> NDArray[np.float64]:
    """Wet-bulb temperature, degC, from dry-bulb temperature (degC) and RH (%).

    Empirical fit of Stull, R. (2011), "Wet-Bulb Temperature from Relative Humidity and Air
    Temperature", J. Appl. Meteor. Climatol. 50, 2267-2269, valid at standard sea-level
    pressure for RH 5-99 % and T -20..50 degC (error about -1 to +0.65 degC). RH is clipped to
    [5, 100] %, and the result is capped at the dry-bulb temperature (the fit overshoots by a
    few hundredths of a degree near saturation). NaN inputs propagate.

    Example: 20 degC at 50 % RH gives about 13.7 degC.
    """
    t = np.asarray(t_c, dtype=np.float64)
    rh = np.clip(np.asarray(rh_pct, dtype=np.float64), _RH_MIN_PCT, _RH_MAX_PCT)
    tw = (
        t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * rh**1.5 * np.arctan(0.023101 * rh)
        - 4.686035
    )
    return np.minimum(tw, t)


def saturation_vapour_pressure_hpa(t_c: ArrayLike) -> NDArray[np.float64]:
    """Saturation vapour pressure over water, hPa, Magnus form (Alduchov and Eskridge 1996)."""
    t = np.asarray(t_c, dtype=np.float64)
    return 6.1094 * np.exp(17.625 * t / (t + 243.04))


def relative_humidity_from_dewpoint(t_c: ArrayLike, t_dew_c: ArrayLike) -> NDArray[np.float64]:
    """Relative humidity, %, from dry-bulb and dew-point temperatures (degC), capped at 100 %."""
    rh = 100.0 * saturation_vapour_pressure_hpa(t_dew_c) / saturation_vapour_pressure_hpa(t_c)
    return np.minimum(rh, 100.0)
