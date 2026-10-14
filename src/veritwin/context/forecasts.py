"""The planner's view of a day: forecasts derived from the realised context.

Error model (all multiplicative, AR(1) in time with stationary marginal std sigma):
- `pv_avail_kw`: actual * (1 + e_pv), sigma = `spec.faults.pv_forecast_error_std_frac`,
  clipped to [0, capacity_kwp]. `ghi_wm2` gets the same factor so the two stay consistent
  (irradiance error is what drives PV forecast error).
- `base_load_kw`: nominal * (1 + e_bl), sigma = `load_forecast_error_std_frac`. The nominal is
  the noise-free profile when the caller passes it (`nominal=`), else the actual.
- `space_cooling_kw`: actual * (1 + e_sc), same sigma, independent of e_bl.
- Known exactly (copied): `t_out_c`, `rh_pct`, `t_wb_c`, `price_inr_per_kwh`, `co2_kg_per_kwh`,
  `hour`.
The AR(1) coefficient per 15-minute step defaults to 0.9 for PV (errors persist ~2.5 h) and
0.95 for loads (~5 h), typical of day-ahead forecast errors that come in weather-driven runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from veritwin.context.weather import ar1_series
from veritwin.schema import CONTEXT
from veritwin.spec import PlantSpec


def make_forecast(
    actual: pd.DataFrame,
    spec: PlantSpec,
    rng: np.random.Generator,
    *,
    nominal: pd.DataFrame | None = None,
    pv_phi: float = 0.9,
    load_phi: float = 0.95,
) -> pd.DataFrame:
    """Forecast frame (same index, columns `CONTEXT`) from the realised context `actual`.

    `rng` drives all errors (draw order: PV, base load, space cooling). `nominal`, if given,
    must hold a `base_load_kw` column on the same index (the profile without random noise).
    """
    missing = [c for c in CONTEXT if c not in actual.columns]
    if missing:
        raise ValueError(f"actual context lacks columns {missing}")
    n = len(actual)
    sigma_pv = spec.faults.pv_forecast_error_std_frac
    sigma_load = spec.faults.load_forecast_error_std_frac
    f_pv = np.clip(1.0 + ar1_series(n, sigma_pv, pv_phi, rng), 0.0, None)
    f_bl = np.clip(1.0 + ar1_series(n, sigma_load, load_phi, rng), 0.0, None)
    f_sc = np.clip(1.0 + ar1_series(n, sigma_load, load_phi, rng), 0.0, None)

    fc = actual.loc[:, list(CONTEXT)].copy()
    fc["pv_avail_kw"] = np.clip(
        actual["pv_avail_kw"].to_numpy(dtype=np.float64) * f_pv, 0.0, spec.pv.capacity_kwp
    )
    fc["ghi_wm2"] = actual["ghi_wm2"].to_numpy(dtype=np.float64) * f_pv
    if nominal is not None:
        if not nominal.index.equals(actual.index):
            raise ValueError("nominal must share the index of actual")
        base = nominal["base_load_kw"].to_numpy(dtype=np.float64)
    else:
        base = actual["base_load_kw"].to_numpy(dtype=np.float64)
    fc["base_load_kw"] = base * f_bl
    fc["space_cooling_kw"] = actual["space_cooling_kw"].to_numpy(dtype=np.float64) * f_sc
    return fc
