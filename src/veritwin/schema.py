"""Shared names, index orders, units and data containers.

Every module imports vector layouts from here. Never re-declare an index order elsewhere.

Sign conventions
- q_tes_kw > 0: tank charging (chillers produce more than the cooling load); < 0 discharging.
- p_bat_kw > 0: battery charging (adds to site load); < 0 discharging.
- p_grid_kw > 0: import from the grid. Export is not allowed; surplus PV is curtailed.
- Constraint margins g: g <= 0 is satisfied, g > 0 is a violation (see twin/constraints.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ---- action vector u_t (one row per 15-minute step) -------------------------------------------
ACTIONS: tuple[str, ...] = (
    "q_ch_kw",   # total chiller cooling output command, kW_th, [0, count * capacity]
    "t_chws_c",  # chilled-water supply temperature setpoint, degC, [t_chws_min, t_chws_max]
    "p_bat_kw",  # battery power command, kW, [-p_max, p_max], + = charge
    "run_m1",    # fraction of the step machine m1 runs, [0, 1]
    "run_m2",
    "run_m3",
)
A = {name: i for i, name in enumerate(ACTIONS)}
D_U = len(ACTIONS)

# ---- twin state x_t ----------------------------------------------------------------------------
STATES: tuple[str, ...] = (
    "tes_soc",       # tank state of charge, fraction of capacity_kwh_th
    "bat_soc",       # battery state of charge, fraction of capacity_kwh
    "prod_m1",       # units produced since 00:00
    "prod_m2",
    "prod_m3",
    "q_ch_prev_kw",  # chiller output in the previous step (for ramp limits)
    "peak_grid_kw",  # highest 15-minute mean grid import so far today (demand charge)
)
X = {name: i for i, name in enumerate(STATES)}
D_X = len(STATES)

# ---- per-step context c_t (forecast or actual) --------------------------------------------------
CONTEXT: tuple[str, ...] = (
    "t_out_c",            # outdoor dry-bulb temperature
    "rh_pct",             # relative humidity, %
    "t_wb_c",             # wet-bulb temperature
    "ghi_wm2",            # global horizontal irradiance, W/m2
    "pv_avail_kw",        # available PV AC power before curtailment
    "base_load_kw",       # non-controllable electric load
    "space_cooling_kw",   # space cooling demand, kW_th
    "price_inr_per_kwh",  # energy charge including time-of-day factor
    "co2_kg_per_kwh",     # grid emission factor
    "hour",               # hour of day at step start, 0..23.75
)
C = {name: i for i, name in enumerate(CONTEXT)}
D_C = len(CONTEXT)

MACHINE_IDS: tuple[str, ...] = ("m1", "m2", "m3")
RUN_ACTIONS: tuple[str, ...] = ("run_m1", "run_m2", "run_m3")
PROD_STATES: tuple[str, ...] = ("prod_m1", "prod_m2", "prod_m3")


@dataclass(frozen=True)
class DayContext:
    """Everything known about one planning day except the plant's own state.

    `frame` has one row per step (index = tz-aware step-start timestamps, columns = CONTEXT).
    `actual` holds the realised values the emulator uses; `frame` is what a planner sees
    (a forecast). For a perfect-information run they are the same object.
    """

    date: pd.Timestamp
    frame: pd.DataFrame
    actual: pd.DataFrame
    quotas: dict[str, float]          # units due per machine id
    deadline_step: dict[str, int]     # step index by which the quota is due
    allowed_steps: dict[str, np.ndarray]  # bool mask [T] per machine id
    faults: tuple["FaultEvent", ...] = ()
    seed: int = 0

    def context_array(self, which: str = "frame") -> np.ndarray:
        df = self.frame if which == "frame" else self.actual
        return df.loc[:, list(CONTEXT)].to_numpy(dtype=np.float64)


@dataclass(frozen=True)
class FaultEvent:
    """A fault the emulator injects. kind: chiller_fouling | machine_breakdown | sensor_bias
    | sensor_stuck | pv_derate. `target` names the asset (e.g. "chiller1", "m2", "tes_soc")."""

    kind: str
    target: str
    start_step: int
    end_step: int | None = None
    magnitude: float = 0.0


@dataclass
class Measurement:
    """What the plant reports at the end of step t (means over the step unless noted)."""

    t: int
    timestamp: pd.Timestamp
    applied: np.ndarray                # [D_U] setpoints the local controller actually applied
    p_grid_kw: float
    p_chillers_kw: tuple[float, ...]   # compressor power per chiller
    p_aux_kw: float                    # pumps and tower fans
    chillers_on: tuple[int, ...]       # 0/1 per chiller at end of step
    q_ch_kw: float                     # cooling delivered by chillers, kW_th
    t_chws_c: float
    t_chwr_c: float
    q_load_kw: float                   # total cooling load (process + space), kW_th
    q_unmet_kw: float                  # load the plant could not serve
    q_tes_kw: float                    # + charging
    tes_soc: float
    tes_node_temps_c: tuple[float, ...]  # top (cold) to bottom (warm)
    p_bat_kw: float                    # + charging
    bat_soc: float
    p_pv_kw: float                     # PV used on site
    p_pv_curtailed_kw: float
    p_machines_kw: tuple[float, float, float]
    units_produced: tuple[float, float, float]  # cumulative since 00:00
    machine_state: tuple[str, str, str]         # "run" | "idle" | "down" at end of step
    p_base_kw: float
    t_out_c: float
    rh_pct: float
    t_wb_c: float
    ghi_wm2: float
    quality: dict[str, str] = field(default_factory=dict)  # tag -> "good" | "suspect" | "bad"

    def state_vector(self) -> np.ndarray:
        """Project onto the twin state layout STATES (peak_grid_kw left at 0; tracked by caller)."""
        x = np.zeros(D_X)
        x[X["tes_soc"]] = self.tes_soc
        x[X["bat_soc"]] = self.bat_soc
        for i, s in enumerate(PROD_STATES):
            x[X[s]] = self.units_produced[i]
        x[X["q_ch_prev_kw"]] = self.q_ch_kw
        return x
