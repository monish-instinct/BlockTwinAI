"""Shared fixtures for the context (M3) tests. All offline."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from veritwin.spec import PlantSpec, load_spec


@pytest.fixture(scope="session")
def spec() -> PlantSpec:
    return load_spec()


def _fake_openmeteo_hourly(start: str, end: str) -> pd.DataFrame:
    """Raw-format hourly frame (UTC index, Open-Meteo names) with a plausible diurnal cycle.

    Covers local dates start..end padded by one day each side, like a real download.
    """
    t0 = pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=1)
    t1 = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=2)
    idx = pd.date_range(t0, t1, freq="h", inclusive="left", name="time_utc")
    local_h = ((idx.hour + 5.5) % 24).to_numpy(dtype=float)
    temp = 29.0 + 5.0 * np.sin(2 * np.pi * (local_h - 9.0) / 24.0)
    rh = 95.0 - 1.8 * (temp - 20.0)
    # backward hourly mean, centred half an hour before the stamp
    h_mid = local_h - 0.5
    ghi = np.clip(950.0 * np.sin(np.pi * (h_mid - 6.25) / 12.0), 0.0, None)
    return pd.DataFrame(
        {"temperature_2m": temp, "relative_humidity_2m": rh, "shortwave_radiation": ghi},
        index=idx,
    )


@pytest.fixture
def fake_openmeteo_hourly() -> Callable[[str, str], pd.DataFrame]:
    return _fake_openmeteo_hourly
