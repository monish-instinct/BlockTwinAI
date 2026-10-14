"""Stuck-sensor detection on real emulator days (PythonPlant + rule-based plan).

Regression tests for two failure modes: noise-free signals that legitimately sit exactly
constant (return water at the design return temperature, the night cooling-load floor) must not
be flagged, and a reading frozen at 0 kW (a ``sensor_stuck`` fault that starts at night, or a dead
meter) must be caught once the electric balance contradicts it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from veritwin.baselines import RuleBasedController
from veritwin.context.scenarios import make_day
from veritwin.context.weather import day_index, synthetic_weather
from veritwin.data.telemetry import TelemetryStore
from veritwin.data.validation import BAD, GOOD, validate_detailed
from veritwin.plant.emulator import PythonPlant
from veritwin.schema import A, FaultEvent
from veritwin.spec import PlantSpec


def emulate(
    spec: PlantSpec,
    date: str = "2025-04-14",
    *,
    sensor_noise: bool = False,
    t_out_shift_k: float = 0.0,
    no_cooling: tuple[int, int] | None = None,
    faults: Sequence[FaultEvent] = (),
    seed: int = 1,
) -> pd.DataFrame:
    """Telemetry of one emulated day under a rule-based plan made once at 00:00.

    ``t_out_shift_k`` shifts the synthetic outdoor temperature (K); ``no_cooling = (a, b)``
    zeroes the chiller command on steps ``a..b`` so the tank empties and load goes unmet.
    """
    if t_out_shift_k:
        ss = np.random.SeedSequence(seed).spawn(3)[0]  # the weather stream make_day would use
        wx = synthetic_weather(day_index(date, spec)[0], ss, spec=spec).copy()
        wx["t_out_c"] += t_out_shift_k
        day = make_day(spec, date, weather=wx, seed=seed, faults=faults)
    else:
        day = make_day(spec, date, seed=seed, faults=faults)
    plant = PythonPlant(spec, sensor_noise=sensor_noise)
    store = TelemetryStore()
    store.append(plant.reset(day, seed=5))
    plan = RuleBasedController(spec).plan(day, plant.state_vector(), 0)
    for t in range(len(day.frame)):
        u = plan[t].copy()
        if no_cooling is not None and no_cooling[0] <= t <= no_cooling[1]:
            u[A["q_ch_kw"]] = 0.0
        store.append(plant.step(u))
    return store.to_frame()


def stuck_counts(df: pd.DataFrame, spec: PlantSpec, *, sensor_noise: bool = False
                 ) -> dict[str, int]:
    res = validate_detailed(df, spec, sensor_noise=sensor_noise)
    counts = {c: int(res.reasons[c].str.contains("stuck").sum()) for c in res.reasons.columns}
    return {c: k for c, k in counts.items() if k}


def test_unmet_load_episode_return_water_is_not_stuck(spec: PlantSpec) -> None:
    df = emulate(spec, no_cooling=(40, 70))
    t_ret = df["t_chwr_c"].to_numpy()
    assert (df["q_unmet_kw"] > 0).sum() > 20  # the tank ran empty
    assert (t_ret == spec.storage.t_discharged_c).sum() > 30  # pinned at the design return
    assert (t_ret > spec.storage.t_discharged_c + 1.0).sum() > 10  # ... and moving otherwise
    assert stuck_counts(df, spec) == {}


def test_cool_night_cooling_load_floor_is_not_stuck(spec: PlantSpec) -> None:
    df = emulate(spec, "2026-01-10", t_out_shift_k=-8.0)
    sc = spec.space_cooling
    floor = sc.base_kw_th + sum(m.heat_to_chw_frac * m.p_idle_kw for m in spec.machines)
    at_floor = np.isclose(df["q_load_kw"].to_numpy(), floor, rtol=0.0, atol=1e-9)
    assert at_floor.sum() >= 4 and df["q_load_kw"].nunique() > 20
    assert stuck_counts(df, spec) == {}


@pytest.mark.parametrize("sensor_noise", [False, True])
def test_clean_emulated_day_has_no_stuck_flags(spec: PlantSpec, sensor_noise: bool) -> None:
    for date in ("2025-04-14", "2025-07-01"):
        assert stuck_counts(emulate(spec, date, sensor_noise=sensor_noise), spec,
                            sensor_noise=sensor_noise) == {}, date


@pytest.mark.parametrize("sensor_noise", [False, True])
def test_pv_stuck_fault_starting_at_night_is_caught(spec: PlantSpec, sensor_noise: bool) -> None:
    fault = FaultEvent("sensor_stuck", "p_pv_kw", 10)  # 02:30, the meter holds 0 kW
    df = emulate(spec, sensor_noise=sensor_noise, faults=[fault])
    assert (df["p_pv_kw"].iloc[11:] == 0.0).all()
    res = validate_detailed(df, spec, sensor_noise=sensor_noise)
    q = res.quality["p_pv_kw"].to_numpy()
    sun = np.flatnonzero(df["ghi_wm2"].to_numpy() >= 150.0)
    bad = np.flatnonzero(q == BAD)
    assert bad.size > 40 and bad[0] <= sun[0] + 4  # from shortly after sunrise ...
    assert (q[bad[0]:] == BAD).all()  # ... to the end of the day
    assert (q[: sun[0]] == GOOD).all()  # zeros before sunrise are the true value
    others = {c: k for c, k in stuck_counts(df, spec, sensor_noise=sensor_noise).items()
              if c != "p_pv_kw"}
    assert others == {}


def test_full_pv_outage_is_not_a_stuck_meter(spec: PlantSpec) -> None:
    df = emulate(spec, faults=[FaultEvent("pv_derate", "pv", 40, 60, 1.0)])
    assert (df["p_pv_kw"].iloc[41:60] == 0.0).all()
    assert df["ghi_wm2"].iloc[41:60].max() > 500.0
    assert stuck_counts(df, spec) == {}


@pytest.mark.parametrize("sensor_noise", [False, True])
def test_chiller_stuck_at_zero_while_running_is_caught(spec: PlantSpec,
                                                       sensor_noise: bool) -> None:
    fault = FaultEvent("sensor_stuck", "p_chiller2_kw", 2)  # chiller 2 is off at 00:30
    df = emulate(spec, sensor_noise=sensor_noise, faults=[fault])
    assert (df["p_chiller2_kw"].iloc[3:] == 0.0).all() and df["chiller2_on"].sum() > 20
    counts = stuck_counts(df, spec, sensor_noise=sensor_noise)
    assert counts.keys() == {"p_chiller2_kw"} and counts["p_chiller2_kw"] >= 20
