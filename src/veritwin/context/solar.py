"""Solar geometry, clear-sky irradiance and PV AC output.

Units: irradiance W/m2, temperatures degC, power kW (AC unless noted), angles in degrees at the
API boundary.

PV model assumption: the array is treated as flat (horizontal), so plane-of-array irradiance
equals global horizontal irradiance (GHI). At Vellore (latitude ~13 degN) a south tilt of ~13 deg
would gain only a few percent annually, which is within the other uncertainties of this
prototype; no transposition model is applied.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from veritwin.spec import PV

# NOCT test conditions: 800 W/m2 irradiance, 20 degC ambient, 1 m/s wind.
_NOCT_IRRADIANCE_WM2 = 800.0
_NOCT_AMBIENT_C = 20.0
# Standard test conditions: 1000 W/m2, 25 degC cell temperature.
_STC_IRRADIANCE_WM2 = 1000.0
_STC_CELL_C = 25.0


def cell_temperature_c(
    poa_wm2: ArrayLike, t_out_c: ArrayLike, noct_c: float
) -> NDArray[np.float64]:
    """PV cell temperature, degC, from the NOCT model: T_cell = T_air + (NOCT - 20) / 800 * G."""
    g = np.asarray(poa_wm2, dtype=np.float64)
    t = np.asarray(t_out_c, dtype=np.float64)
    return t + (noct_c - _NOCT_AMBIENT_C) / _NOCT_IRRADIANCE_WM2 * g


def pv_ac_kw(ghi_wm2: ArrayLike, t_out_c: ArrayLike, pv: PV) -> NDArray[np.float64]:
    """Available PV AC power, kW, before any curtailment.

    plane-of-array = GHI (flat array, see module docstring);
    P_dc = capacity_kwp * G / 1000 * (1 + temp_coeff_per_k * (T_cell - 25)), T_cell from NOCT;
    P_ac = P_dc * system_derate * inverter_eff, clipped to [0, capacity_kwp] (the inverter AC
    rating is taken equal to the DC nameplate).
    """
    g = np.clip(np.asarray(ghi_wm2, dtype=np.float64), 0.0, None)
    t_cell = cell_temperature_c(g, t_out_c, pv.noct_c)
    temp_factor = np.clip(1.0 + pv.temp_coeff_per_k * (t_cell - _STC_CELL_C), 0.0, None)
    p_dc = pv.capacity_kwp * g / _STC_IRRADIANCE_WM2 * temp_factor
    p_ac = p_dc * pv.system_derate * pv.inverter_eff
    return np.clip(p_ac, 0.0, pv.capacity_kwp)


def _utc_index(timestamps: ArrayLike | pd.DatetimeIndex) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(timestamps)
    if idx.tz is None:
        raise ValueError("timestamps must be tz-aware")
    return idx.tz_convert("UTC")


def cos_zenith(
    timestamps: ArrayLike | pd.DatetimeIndex, latitude_deg: float, longitude_deg: float
) -> NDArray[np.float64]:
    """Cosine of the solar zenith angle (dimensionless; negative when the sun is below the horizon).

    Declination and equation of time from Spencer (1971), Fourier series in the day angle;
    hour angle from apparent solar time = UTC + longitude / 15 h + EoT. Accurate to a few
    tenths of a degree, which is ample for a clear-sky GHI envelope.
    """
    idx = _utc_index(timestamps)
    hour_utc = (idx.hour + idx.minute / 60.0 + idx.second / 3600.0).to_numpy(dtype=np.float64)
    doy = idx.dayofyear.to_numpy(dtype=np.float64)
    b = 2.0 * np.pi * (doy - 1.0 + hour_utc / 24.0) / 365.0
    decl = (
        0.006918
        - 0.399912 * np.cos(b)
        + 0.070257 * np.sin(b)
        - 0.006758 * np.cos(2 * b)
        + 0.000907 * np.sin(2 * b)
        - 0.002697 * np.cos(3 * b)
        + 0.00148 * np.sin(3 * b)
    )  # rad
    eot_min = 229.18 * (
        0.000075
        + 0.001868 * np.cos(b)
        - 0.032077 * np.sin(b)
        - 0.014615 * np.cos(2 * b)
        - 0.040849 * np.sin(2 * b)
    )
    solar_time_h = hour_utc + longitude_deg / 15.0 + eot_min / 60.0
    omega = np.deg2rad(15.0 * (solar_time_h - 12.0))
    phi = np.deg2rad(latitude_deg)
    return np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(omega)


def clear_sky_ghi_wm2(
    timestamps: ArrayLike | pd.DatetimeIndex, latitude_deg: float, longitude_deg: float
) -> NDArray[np.float64]:
    """Clear-sky global horizontal irradiance, W/m2, Haurwitz (1945) model.

    GHI = 1098 * cos(z) * exp(-0.057 / cos(z)) for cos(z) > 0, else 0. About 1040 W/m2 with the
    sun overhead.
    """
    cz = cos_zenith(timestamps, latitude_deg, longitude_deg)
    out = np.zeros_like(cz)
    up = cz > 0.0
    out[up] = 1098.0 * cz[up] * np.exp(-0.057 / cz[up])
    return out
