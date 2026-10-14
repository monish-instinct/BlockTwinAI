"""Telemetry validation: grid alignment, plausibility checks and gap filling (contract section D).

Input is a telemetry frame as produced by :meth:`veritwin.data.telemetry.TelemetryStore.to_frame`
(index = tz-aware timestamps, columns = ``"t"`` plus flat tags). :func:`validate` returns a
clean frame on the regular 15-minute grid and a per-tag quality frame.

Quality describes how far the *clean* value can be trusted:

- ``"good"``: the raw sample passed every check and is unchanged.
- ``"suspect"``: a value is present but questionable: it failed a soft check (rate of change,
  duplicate timestamp, wet bulb above dry bulb, source quality "suspect") or it was
  reconstructed by interpolation (a gap or a rejected raw sample, at most ``max_fill_steps``
  long and with valid neighbours on both sides).
- ``"bad"``: no trustworthy value: the raw sample failed a hard check (outside the physical
  range, not a finite number, invalid category, stuck sensor, source quality "bad") or was
  missing, and could not be reconstructed. The clean value is NaN.

Physical ranges come from the plant spec with generous margins: they exist to catch gross
errors (sign flips, sentinel values such as -999, unit mistakes, dead sensors), not to
re-check the operating constraints the twin enforces. Weather ranges are generic near-surface
limits because the spec does not describe the climate. Rate-of-change limits are applied only to
slow physical states (states of charge, water and air temperatures, production counters);
electric powers and heat rates may legitimately step between 15-minute samples.

Stuck-sensor detection needs signals that move by physics or sensor noise. It is applied to
temperatures, states of charge, grid / base / chiller power, cooling load, tank heat rate and PV,
but not to signals that track a held command or a discrete state (``q_ch_kw``, ``t_chws_c``,
``p_bat_kw``, ``p_aux_kw``, machine powers, counters, flags, setpoint echoes), which a noise-free
emulator legitimately holds constant for hours. Values a signal may rest at (0 kW, empty / full,
device limits) never count as stuck by themselves. A noise-free source also holds a signal
exactly constant while everything that drives it is constant: the cooling load at night with
every machine idle and the outdoor air below the balance point, the loop return temperature
while the supply temperature is pinned (``TagRule.flat_with``); such runs are not stuck either.
Weather tags need a longer flat run
(``WEATHER_STUCK_HOURS``) because weather sources are often hourly and quantised (0.1 degC,
1 % RH) and interpolated to the 15-minute grid, so identical values repeat for an hour or two.

A flat run of at least ``stuck_min_steps`` identical non-rest samples is a *candidate*. It is
flagged when the tag normally moves, judged only from the pairs outside the candidate runs (a
long or open-ended stuck episode must not hide itself by dominating the window). If fewer than
``MOVING_MIN_PAIRS`` such pairs exist (the sensor froze at the very start of the window) the
window gives no evidence and nothing is flagged, unless ``sensor_noise=True`` says the source
adds measurement noise to every temperature, power and SOC tag (the emulator does, Amendment 5,
and so do real analogue sensors): such a tag moves at every sample except at its rest values,
so every candidate run is stuck, and the command-tracking tags are checked as well. For online
use without that flag, validate a window that reaches back before the current day (e.g. the
last 24 h) so a sensor that froze early in the day is still caught. In that mode only rest values
the noise model preserves exactly stay exempt (0 for multiplicative power noise, 0 and 1 for the
clipped SOC noise; none for additive temperature noise), so e.g. a sensor frozen at a full
battery's ``soc_max`` is caught.

A meter stuck at 0 (the most common dead-meter failure, and a ``sensor_stuck`` fault starting
while the true value is 0) looks like a rest value. It is caught by the site electric balance
``p_base + sum(p_m) + sum(p_chiller) + p_aux + p_bat - p_pv - p_grid = 0`` (exact in the emulator,
step means of a per-substep identity): a run of exact zeros on ``p_grid_kw``, ``p_pv_kw`` (only
while ``ghi_wm2 >= PV_SUN_MIN_WM2``) or ``p_chiller<i>_kw`` (only while ``chiller<i>_on == 1``)
during which the balance residual has the sign that reading would explain, beyond
``BALANCE_TOL_KW + BALANCE_TOL_FRAC * sum(|terms|)``, for ``stuck_min_steps`` consecutive samples
is stuck from the first such sample to the end of the run. Zeros before the conflict starts are
indistinguishable from the true value and stay good. Irradiance alone is not used: a full PV
outage (``pv_derate`` magnitude 1) legitimately gives zero PV under full sun and closes the
balance.

:func:`validate_detailed` additionally returns the reason codes behind every flag.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
import pandas as pd

from veritwin.data.telemetry import (
    MACHINE_STATES,
    META_KEYS,
    QUALITY_PREFIX,
    T_KEY,
    TIMESTAMP_KEY,
    TagSpec,
    action_bounds,
    is_setpoint_tag,
    setpoint_tag,
    tag_specs,
)
from veritwin.spec import PlantSpec

GOOD, SUSPECT, BAD = "good", "suspect", "bad"

# Reason codes (comma-joined in ValidationResult.reasons)
R_GAP = "gap"  # no sample at this grid point
R_MISSING = "missing"  # row present, tag value missing
R_DUPLICATE = "duplicate"  # several raw samples snapped to this grid point
R_RANGE = "range"  # outside physical range, non-finite or invalid category
R_STUCK = "stuck"  # sensor repeats one value while the signal normally moves
R_RATE = "rate"  # change from the previous accepted sample is physically implausible
R_CONSISTENCY = "consistency"  # cross-tag check failed (wet bulb above dry bulb)
R_SOURCE = "source"  # the source already marked the sample suspect or bad
R_FILLED = "filled"  # value reconstructed by interpolation / hold
R_HELD = "held"  # newest value(s) replaced by the last valid one (opt-in, online use)
R_UNFILLED = "unfilled"  # value could not be reconstructed (NaN)

# ---- tuning constants -----------------------------------------------------------------------
MAX_FILL_STEPS = 4
"""Longest run of missing/rejected samples that is filled by interpolation (steps; 1 h)."""
STUCK_MIN_STEPS = 4
"""A sensor repeating one value for this many consecutive samples or more is stuck."""
MOVING_FRACTION_MIN = 0.5
"""A tag "normally moves" if at least this fraction of its consecutive valid non-rest pairs
outside the candidate stuck runs differ."""
MOVING_MIN_PAIRS = 8
"""Minimum number of valid consecutive pairs (outside candidate stuck runs) needed to judge
whether a tag normally moves (8 pairs = 2 h of 15-minute samples)."""
STUCK_REL_TOL = 1e-9
"""Two samples are 'the same value' if they differ by at most this times max(1, |x|)."""
WEATHER_STUCK_HOURS = 3.0
"""Weather tags count as stuck only after a flat run longer than this (h)."""

BALANCE_TOL_KW = 5.0
"""Absolute tolerance on the site electric balance residual (kW)."""
BALANCE_TOL_FRAC = 0.05
"""Relative tolerance on the balance residual, fraction of the sum of |terms| (covers 4-sigma
of 1 % power noise on every term, and meter timing)."""
PV_SUN_MIN_WM2 = 150.0
"""Irradiance above which a PV reading of exactly 0 can be blamed for a balance residual (W/m2)."""

RANGE_MARGIN = 1.25
"""Multiplier on rated/summed design values for upper plausibility bounds (dimensionless)."""
ZERO_TOL_KW = 1.0
"""Allowed reading below zero for powers and heat rates that cannot be negative (kW, kW_th)."""
SETPOINT_TOL = 1e-6
"""Relative tolerance on applied-setpoint bounds (fraction of the setpoint span)."""
CHILLER_POWER_FACTOR = 2.5
"""Upper bound on compressor power relative to capacity / ref_cop (COP down to ref/2.5)."""
MACHINE_POWER_MARGIN = 1.10
"""Machine power bound relative to p_run_kw (covers the +/-3 % process noise)."""
CHW_MARGIN_K = 3.0
"""Chilled-water temperatures may lie this far below min(t_chws_min, t_charged) (K)."""
CHW_ABOVE_DISCHARGED_K = 16.0
"""Chilled-water temperatures may lie this far above the tank discharged temperature (K)."""
AIR_T_MIN_C, AIR_T_MAX_C = -40.0, 60.0
"""Generic near-surface air temperature limits (degC); also bound the wet bulb."""
RH_MAX_PCT = 102.0
"""Relative humidity upper bound (%), small allowance above saturation for sensor error."""
GHI_MIN_WM2, GHI_MAX_WM2 = -10.0, 1400.0
"""Irradiance limits (W/m2): dark offset; solar constant 1361 W/m2 plus cloud enhancement."""
AIR_T_RATE_K_PER_H = 16.0
"""Largest plausible outdoor dry-bulb change (K/h), e.g. a thunderstorm outflow."""
WB_RATE_K_PER_H = 12.0
"""Largest plausible wet-bulb change (K/h)."""
RH_RATE_PCT_PER_H = 100.0
"""Largest plausible relative-humidity change (%/h)."""


@dataclass(frozen=True)
class TagRule:
    """Validation rule for one tag (all values in the tag's own units).

    Attributes:
        lo, hi: inclusive physical range (``None`` = unbounded).
        allowed: allowed values for discrete tags (flags, states); replaces lo/hi.
        max_rise, max_fall: largest plausible increase / decrease per step (positive numbers,
            ``None`` = no rate check). For counters ``max_fall`` is ``None`` and decreases are
            only accepted as a reset to a small value (see ``counter``).
        counter: cumulative counter reset at midnight: a decrease is a reset when the new
            value is at most ``max_rise`` times the steps elapsed.
        stuck_check: run stuck-sensor detection on this tag.
        stuck_min_steps: number of consecutive identical samples that counts as stuck.
        always_moves: the source adds measurement noise to this tag, so it changes at every
            sample except at its rest values; a flat run is then stuck without first checking
            that the tag moves elsewhere in the window.
        rest_values: values a signal may legitimately hold for long (e.g. 0 kW when off).
        flat_with: drivers ``(tag, floor)`` of a noise-free signal: a flat run during which every
            driver (clipped below at ``floor`` if not ``None``) is flat too is plausible. Ignored
            when ``always_moves`` (noise makes a flat run implausible whatever the drivers do)
            and when a driver column is missing.
        fill: ``"linear"`` interpolation, ``"hold"`` (zero-order hold of the previous value) or
            ``"counter"`` (linear unless the counter reset inside the gap, then hold).
    """

    lo: float | None = None
    hi: float | None = None
    allowed: tuple[Any, ...] | None = None
    max_rise: float | None = None
    max_fall: float | None = None
    counter: bool = False
    stuck_check: bool = False
    stuck_min_steps: int = STUCK_MIN_STEPS
    always_moves: bool = False
    rest_values: tuple[float, ...] = ()
    flat_with: tuple[tuple[str, float | None], ...] = ()
    fill: Literal["linear", "hold", "counter"] = "linear"


@dataclass(frozen=True)
class ValidationResult:
    """Output of :func:`validate_detailed`.

    Attributes:
        clean: values on the grid (index = grid timestamps), rejected samples replaced or NaN.
        quality: ``"good" | "suspect" | "bad"`` per grid point and tag.
        reasons: comma-joined reason codes (``R_*``) per grid point and tag, ``""`` if none.
        flags: grid-level flags from :func:`align_to_grid` (gap, duplicate, n_samples, offset_s).
    """

    clean: pd.DataFrame
    quality: pd.DataFrame
    reasons: pd.DataFrame
    flags: pd.DataFrame


# ---- grid alignment -----------------------------------------------------------------------------
def _as_time_indexed(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.index, pd.DatetimeIndex):
        return df
    if TIMESTAMP_KEY in df.columns:
        return df.set_index(TIMESTAMP_KEY)
    raise ValueError("telemetry frame needs a DatetimeIndex or a 'timestamp' column")


def align_to_grid(
    df: pd.DataFrame,
    step_minutes: int,
    *,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Snap samples to a regular grid and flag gaps and duplicates.

    Each raw timestamp is rounded to the nearest multiple of ``step_minutes`` (in local wall
    time for tz-aware indexes). When several samples land on one grid point the one closest to
    it is kept (the earliest on ties) and the point is flagged ``duplicate``. Grid points with
    no sample become all-NaN rows flagged ``gap``.

    Reset echoes are not duplicates: ``PlantBackend.reset`` reports the state at 00:00 with
    ``t = -1``, the same instant as the previous day's last step (``t = horizon - 1``). When a
    ``"t"`` column is present and a ``t = -1`` sample shares its grid point with a regular step
    sample, the step sample is kept and the echo is dropped without a duplicate flag.

    Args:
        df: telemetry frame with a DatetimeIndex (or a ``"timestamp"`` column).
        step_minutes: grid spacing, minutes (``spec.time.step_minutes``).
        start, end: optional grid limits (inclusive, snapped); default first / last sample.
            Samples outside the limits are dropped.

    Returns:
        ``(aligned, flags)``: ``aligned`` has the columns of ``df`` and one row per grid point
        (index named ``"timestamp"``); ``flags`` has bool columns ``gap`` and ``duplicate``,
        int ``n_samples`` and float ``offset_s`` (kept raw time minus grid time, s; NaN at
        gaps).
    """
    if step_minutes <= 0:
        raise ValueError("step_minutes must be positive")
    df = _as_time_indexed(df)
    freq = f"{int(step_minutes)}min"
    raw_idx = pd.DatetimeIndex(df.index)
    keep = ~raw_idx.isna()
    df, raw_idx = df.loc[keep], raw_idx[keep]
    snapped = raw_idx.round(freq)
    offset_s = (raw_idx - snapped).total_seconds().to_numpy(dtype=np.float64)

    lo = snapped.min() if start is None else pd.Timestamp(start).round(freq)
    hi = snapped.max() if end is None else pd.Timestamp(end).round(freq)
    if len(df) == 0 and (start is None or end is None):
        empty_flags = pd.DataFrame(
            {"gap": pd.Series(dtype=bool), "duplicate": pd.Series(dtype=bool),
             "n_samples": pd.Series(dtype="int64"), "offset_s": pd.Series(dtype=float)},
            index=pd.DatetimeIndex([], name=TIMESTAMP_KEY),
        )
        return df.iloc[0:0].rename_axis(TIMESTAMP_KEY), empty_flags
    grid = pd.date_range(lo, hi, freq=freq, name=TIMESTAMP_KEY, unit=snapped.unit)

    inside = np.asarray((snapped >= lo) & (snapped <= hi))
    if T_KEY in df.columns:  # drop reset echoes (t = -1) that collide with a step sample
        t_raw = pd.to_numeric(df[T_KEY], errors="coerce").to_numpy(np.float64, na_value=np.nan)
        reset = t_raw == -1
        echo = inside & reset & np.asarray(snapped.isin(snapped[inside & ~reset]))
        inside &= ~echo
    order_key = pd.DataFrame(
        {"grid": snapped[inside], "absoff": np.abs(offset_s[inside]),
         "pos": np.arange(int(inside.sum()))}
    )
    order_key = order_key.sort_values(["grid", "absoff", "pos"], kind="stable")
    counts = order_key.groupby("grid", sort=True).size()
    first = order_key.drop_duplicates("grid", keep="first")
    pos = first["pos"].to_numpy()

    kept = df.loc[inside].iloc[pos].copy()
    kept.index = pd.DatetimeIndex(first["grid"], name=TIMESTAMP_KEY)
    aligned = kept.reindex(grid)

    n_samples = counts.reindex(grid, fill_value=0).to_numpy(dtype=np.int64)
    kept_off = pd.Series(offset_s[inside][pos], index=kept.index).reindex(grid)
    flags = pd.DataFrame(
        {
            "gap": n_samples == 0,
            "duplicate": n_samples > 1,
            "n_samples": n_samples,
            "offset_s": kept_off.to_numpy(dtype=np.float64),
        },
        index=grid,
    )
    return aligned, flags


# ---- per-tag rules from the spec ----------------------------------------------------------------
def _noise_level(tag: str, spec: PlantSpec) -> float:
    """Sensor-noise level of a tag's class (Amendment 5 naming): temperatures ``*_c`` (K),
    powers and heat rates ``*_kw`` (relative), states of charge ``*soc`` (fraction); 0 for
    setpoint echoes and every other tag (flags, counters, states, RH, irradiance)."""
    noise = spec.faults.sensor_noise
    if is_setpoint_tag(tag):
        return 0.0
    if tag.endswith("_c"):
        return float(noise.temperature_c)
    if tag.endswith(("_kw", "_kw_th")):
        return float(noise.power_frac)
    if tag.endswith("soc"):
        return float(noise.soc_abs)
    return 0.0


def _noise_kept_rests(tag: str, rest: tuple[float, ...]) -> tuple[float, ...]:
    """Rest values that stay exact under the source's sensor noise (Amendment 5 noise model):
    multiplicative power noise keeps 0, SOC noise clipped to [0, 1] keeps 0 and 1, additive
    temperature noise keeps nothing."""
    if tag.endswith(("_kw", "_kw_th")):
        return tuple(v for v in rest if v == 0.0)
    if tag.endswith("soc"):
        return tuple(v for v in rest if v in (0.0, 1.0))
    return ()


def tag_rules(spec: PlantSpec, *, sensor_noise: bool = False) -> dict[str, TagRule]:
    """Physical range, rate and stuck-detection rules for every tag of the spec's layout.

    With ``sensor_noise=True`` every float tag of a noisy class (temperature, power, SOC; see
    :func:`_noise_level`) gets ``stuck_check=True`` and ``always_moves=True``: the source adds
    ``spec.faults.sensor_noise`` to it, so an exactly repeated non-rest reading is a fault;
    its rest values shrink to those the noise keeps exact and its drivers are dropped.
    """
    dt_h = spec.time.dt_h
    ch, st, bat, pv = spec.chillers, spec.storage, spec.battery, spec.pv
    noise = spec.faults.sensor_noise
    p_rel = 4.0 * noise.power_frac  # 4-sigma relative power noise
    t_sig4 = 4.0 * noise.temperature_c  # 4-sigma temperature noise, K
    soc_sig4 = 4.0 * noise.soc_abs  # 4-sigma SOC noise, fraction
    zt = ZERO_TOL_KW

    # electric power bounds, kW
    p_ch_max = ch.capacity_kw_th / ch.ref_cop * CHILLER_POWER_FACTOR
    p_aux_max = ch.count * ch.aux_kw_per_chiller_on
    p_mach_max = sum(m.p_run_kw for m in spec.machines) * MACHINE_POWER_MARGIN
    bl = spec.base_load
    p_base_max = (max(bl.day_kw, bl.night_kw) + 6.0 * bl.noise_std_kw) * RANGE_MARGIN
    site_max = p_base_max + p_mach_max + ch.count * p_ch_max + p_aux_max + bat.p_max_kw
    grid_lo = -pv.capacity_kwp * (1 + p_rel) - zt if spec.grid.export_allowed else -zt

    # thermal bounds, kW_th
    q_ch_max = ch.total_capacity_kw_th * RANGE_MARGIN * (1 + p_rel)
    sc = spec.space_cooling
    space_max = (sc.base_kw_th + sc.occupied_extra_kw_th
                 + sc.temp_sensitivity_kw_th_per_k * max(0.0, AIR_T_MAX_C - sc.balance_point_c))
    heat_max = sum(m.heat_to_chw_frac * m.p_run_kw for m in spec.machines) * MACHINE_POWER_MARGIN
    q_load_max = (space_max + heat_max) * RANGE_MARGIN * (1 + p_rel)
    q_dis_max = st.max_discharge_kw_th * RANGE_MARGIN * (1 + p_rel)

    # chilled-water temperatures, degC
    chw_lo = max(0.5, min(ch.t_chws_min_c, st.t_charged_c) - CHW_MARGIN_K)
    chw_hi = st.t_discharged_c + CHW_ABOVE_DISCHARGED_K
    chw_rate = (st.t_discharged_c - st.t_charged_c) + 2 * t_sig4  # K per step

    # state-of-charge rates, fraction per step
    tes_rate = max(q_ch_max, q_dis_max) * dt_h / st.capacity_kwh_th + 2 * soc_sig4
    bat_rate = (bat.p_max_kw * dt_h / (bat.capacity_kwh * bat.eff_discharge) * RANGE_MARGIN
                + 2 * soc_sig4)

    weather_run = round(WEATHER_STUCK_HOURS / dt_h) + 1  # samples

    def power(hi: float, lo: float = -zt, *, stuck: bool = True,
              rest: tuple[float, ...] = ()) -> TagRule:
        """Power or heat rate; 0 is a legitimate resting value."""
        return TagRule(lo=lo, hi=hi, stuck_check=stuck, rest_values=(0.0, *rest))

    def setpoint(lo: float, hi: float) -> TagRule:
        tol = SETPOINT_TOL * max(hi - lo, 1.0)
        return TagRule(lo=lo - tol, hi=hi + tol, fill="hold")

    def water(*, stuck: bool = True, flat_with: tuple[tuple[str, float | None], ...] = ()
              ) -> TagRule:
        """Chilled water; the tank band edges are exact resting temperatures of the emulator
        (return water at ``t_discharged_c`` while the load is served, fully charged or
        discharged tank layers)."""
        return TagRule(lo=chw_lo, hi=chw_hi, max_rise=chw_rate, max_fall=chw_rate,
                       stuck_check=stuck, rest_values=(st.t_discharged_c, st.t_charged_c),
                       flat_with=flat_with)

    def soc(rate: float, rest: tuple[float, ...] = ()) -> TagRule:
        return TagRule(lo=-soc_sig4, hi=1 + soc_sig4, max_rise=rate, max_fall=rate,
                       stuck_check=True, rest_values=(0.0, 1.0, *rest))

    def weather(lo: float, hi: float, rate: float | None,
                rest: tuple[float, ...] = ()) -> TagRule:
        return TagRule(lo=lo, hi=hi, max_rise=rate, max_fall=rate, stuck_check=True,
                       stuck_min_steps=weather_run, rest_values=rest)

    # cooling load with every machine idle or down (p_idle_kw in both states), kW_th: exact
    # levels of a noise-free source while the outdoor air is below the balance point
    idle_heat = sum(m.heat_to_chw_frac * m.p_idle_kw for m in spec.machines)
    q_load_floors = (sc.base_kw_th + idle_heat,
                     sc.base_kw_th + sc.occupied_extra_kw_th + idle_heat)
    machine_tags = tuple(ts.name for ts in tag_specs(spec) if ts.field == "p_machines_kw")
    q_load_drivers = (*((t, None) for t in machine_tags), ("t_out_c", sc.balance_point_c))

    echo_bounds = {setpoint_tag(a): b for a, b in action_bounds(spec).items()}
    rules: dict[str, TagRule] = {}
    for ts in tag_specs(spec):
        n = ts.name
        if n in echo_bounds:
            r = setpoint(*echo_bounds[n])
        elif n == "p_grid_kw":
            r = power(site_max * (1 + p_rel), grid_lo)
        elif n.startswith("p_chiller"):
            r = power(p_ch_max * (1 + p_rel))
        elif n == "p_aux_kw":  # discrete: aux_kw_per_chiller_on per running chiller
            r = power(p_aux_max * RANGE_MARGIN, stuck=False)
        elif ts.field == "chillers_on":
            r = TagRule(allowed=(0, 1), fill="hold")
        elif n == "q_ch_kw":  # follows the (held) cooling command
            r = power(q_ch_max, stuck=False)
        elif n == "t_chws_c":  # follows the (held) supply-temperature setpoint
            r = water(stuck=False)
        elif n == "t_chwr_c":  # rises with unmet load exactly as the supply temperature does
            r = water(flat_with=(("t_chws_c", None),))
        elif ts.field == "tes_node_temps_c":
            r = water()
        elif n == "q_load_kw":  # space cooling + machine heat; flat at night with idle machines
            r = replace(power(q_load_max, rest=q_load_floors), flat_with=q_load_drivers)
        elif n == "q_unmet_kw":  # zero in normal operation
            r = power(q_load_max, stuck=False)
        elif n == "q_tes_kw":  # may sit at the tank's hydraulic limits
            r = power(q_ch_max, -q_dis_max, rest=(st.max_charge_kw_th, -st.max_discharge_kw_th))
        elif n == "tes_soc":
            r = soc(tes_rate)
        elif n == "p_bat_kw":  # follows the (held) battery command
            lim = bat.p_max_kw * (1 + p_rel) + zt
            r = power(lim, -lim, stuck=False)
        elif n == "bat_soc":  # may sit at its operating limits
            r = soc(bat_rate, rest=(bat.soc_min, bat.soc_max))
        elif n == "p_pv_kw":
            r = power(pv.capacity_kwp * (1 + p_rel))
        elif n == "p_pv_curtailed_kw":  # zero unless PV exceeds the site load
            r = power(pv.capacity_kwp * (1 + p_rel), stuck=False)
        elif ts.field == "p_machines_kw":  # discrete run / idle / down levels
            m = spec.machines[ts.index or 0]
            r = power(m.p_run_kw * MACHINE_POWER_MARGIN * (1 + p_rel) + zt, stuck=False)
        elif ts.field == "units_produced":
            m = spec.machines[ts.index or 0]
            rise = m.units_per_hour * dt_h * MACHINE_POWER_MARGIN + 0.5
            r = TagRule(lo=-0.5, hi=m.units_per_hour * 24.0 * MACHINE_POWER_MARGIN + 0.5,
                        max_rise=rise, counter=True, fill="counter")
        elif ts.field == "machine_state":
            r = TagRule(allowed=MACHINE_STATES, fill="hold")
        elif n == "p_base_kw":
            r = power(p_base_max * (1 + p_rel))
        elif n == "t_out_c":
            r = weather(AIR_T_MIN_C, AIR_T_MAX_C, AIR_T_RATE_K_PER_H * dt_h + 2 * t_sig4)
        elif n == "t_wb_c":
            r = weather(AIR_T_MIN_C, AIR_T_MAX_C, WB_RATE_K_PER_H * dt_h + 2 * t_sig4)
        elif n == "rh_pct":  # saturated air (fog) holds 100 %
            r = weather(0.0, RH_MAX_PCT, RH_RATE_PCT_PER_H * dt_h, rest=(100.0,))
        elif n == "ghi_wm2":  # no rate check: clouds change GHI arbitrarily fast
            r = weather(GHI_MIN_WM2, GHI_MAX_WM2, None, rest=(0.0,))
        else:  # pragma: no cover - every layout tag is handled above
            r = TagRule()
        if sensor_noise and r.allowed is None and _noise_level(n, spec) > 0.0:
            r = replace(r, stuck_check=True, always_moves=True, flat_with=(),
                        rest_values=_noise_kept_rests(n, r.rest_values))
        rules[n] = r
    return rules


# ---- helpers ------------------------------------------------------------------------------------
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive ``(start, end)`` index pairs of the True runs of a bool array."""
    if mask.size == 0:
        return []
    m = np.concatenate(([False], mask.astype(bool), [False]))
    d = np.diff(m.astype(np.int8))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(a - b) <= STUCK_REL_TOL * np.maximum(1.0, np.abs(a))


def _stuck_flags(
    x: np.ndarray, valid: np.ndarray, rule: TagRule, excused: np.ndarray | None = None
) -> np.ndarray:
    """Samples of a stuck sensor (all repeats after the first sample of a long flat run).

    A candidate run is ``rule.stuck_min_steps`` or more consecutive valid samples with the
    same value that is not a rest value and whose pairs are not ``excused`` (per pair ``k``
    joining samples ``k`` and ``k + 1``: the tag's drivers are flat too). Candidates count as stuck if ``rule.always_moves`` or
    if the tag normally moves *outside* them: at least ``MOVING_FRACTION_MIN`` of the valid,
    non-rest consecutive pairs that do not belong to a candidate run differ, judged on at least
    ``MOVING_MIN_PAIRS`` pairs. Leaving the candidates out of that statistic keeps a long or
    open-ended stuck episode from switching its own detection off; a window whose only
    moving evidence is shorter than ``MOVING_MIN_PAIRS`` flags nothing (no evidence).
    """
    n = x.size
    flags = np.zeros(n, dtype=bool)
    if n < 2:
        return flags
    a, b = x[:-1], x[1:]
    pair_valid = valid[:-1] & valid[1:]
    with np.errstate(invalid="ignore"):
        same = pair_valid & _same(a, b)
        at_rest = np.zeros(n, dtype=bool)
        for rv in rule.rest_values:
            at_rest |= np.abs(x - rv) <= STUCK_REL_TOL * max(1.0, abs(rv))
    rest_pair = at_rest[:-1] & at_rest[1:]
    if excused is not None and not rule.always_moves:
        rest_pair = rest_pair | excused  # explained flat pairs count like resting pairs
    # pair k joins samples k and k+1; a run of p flat pairs spans p + 1 samples
    candidates = [(s, e) for s, e in _runs(same & ~rest_pair)
                  if e - s + 2 >= rule.stuck_min_steps]
    if not candidates:
        return flags
    if not rule.always_moves:
        in_candidate = np.zeros(n - 1, dtype=bool)
        for s, e in candidates:
            in_candidate[s : e + 1] = True
        judged = pair_valid & ~rest_pair & ~in_candidate
        n_judged = int(judged.sum())
        if n_judged < MOVING_MIN_PAIRS:
            return flags  # too little data outside the flat runs to call them abnormal
        if (judged & ~same).sum() / n_judged < MOVING_FRACTION_MIN:
            return flags  # the signal does not normally move; long flat runs are plausible
    for s, e in candidates:
        flags[s + 1 : e + 2] = True
    return flags


def _drivers_flat(aligned: pd.DataFrame, rule: TagRule) -> np.ndarray | None:
    """Per consecutive pair: every driver of ``rule.flat_with`` is present and flat (after
    clipping below its floor). ``None`` if the rule has no drivers or one is missing."""
    if not rule.flat_with or any(d not in aligned.columns for d, _ in rule.flat_with):
        return None
    n = len(aligned)
    flat = np.ones(max(n - 1, 0), dtype=bool)
    for d, floor in rule.flat_with:
        v = pd.to_numeric(aligned[d], errors="coerce").to_numpy(dtype=np.float64)
        if floor is not None:
            v = np.maximum(v, floor)  # NaN stays NaN
        with np.errstate(invalid="ignore"):
            flat &= np.isfinite(v[:-1]) & np.isfinite(v[1:]) & _same(v[:-1], v[1:])
    return flat


def _balance_conflicts(
    aligned: pd.DataFrame, valid: dict[str, np.ndarray], spec: PlantSpec
) -> dict[str, np.ndarray]:
    """Samples at which a power reading of exactly 0 contradicts the site electric balance.

    Residual ``r = p_base + sum(p_m) + sum(p_chiller) + p_aux + p_bat - p_pv - p_grid`` (kW,
    NaN where a term is missing or rejected), tolerance
    ``BALANCE_TOL_KW + BALANCE_TOL_FRAC * sum(|terms|)``. A zero reading explains a positive
    residual for the sources (``p_grid_kw``; ``p_pv_kw`` only while ``ghi_wm2 >=
    PV_SUN_MIN_WM2``) and a negative one for a consumer (``p_chiller<i>_kw`` only while
    ``chiller<i>_on == 1``). ``valid`` holds the samples that passed the hard checks.
    Returns ``{tag: bool mask}``; empty if a balance tag is absent.
    """
    specs = tag_specs(spec)
    chillers = [s.name for s in specs if s.field == "p_chillers_kw"]
    on_tags = {s.index: s.name for s in specs if s.field == "chillers_on"}
    machines = [s.name for s in specs if s.field == "p_machines_kw"]
    consumers = ["p_base_kw", "p_aux_kw", "p_bat_kw", *chillers, *machines]
    sources = ["p_pv_kw", "p_grid_kw"]
    if any(t not in valid for t in (*consumers, *sources)):
        return {}
    values = {t: pd.to_numeric(aligned[t], errors="coerce").to_numpy(dtype=np.float64)
              for t in valid}

    def term(t: str) -> np.ndarray:
        return np.where(valid[t], values[t], np.nan)

    resid = sum(term(t) for t in consumers) - sum(term(t) for t in sources)
    gross = sum(np.abs(term(t)) for t in (*consumers, *sources))
    with np.errstate(invalid="ignore"):
        tol = BALANCE_TOL_KW + BALANCE_TOL_FRAC * gross
        over, under = resid > tol, resid < -tol  # False where NaN

        def zero(t: str) -> np.ndarray:
            return valid[t] & (np.abs(values[t]) <= STUCK_REL_TOL)

        out = {"p_grid_kw": over & zero("p_grid_kw")}
        if "ghi_wm2" in values:
            sun = valid["ghi_wm2"] & (values["ghi_wm2"] >= PV_SUN_MIN_WM2)
            out["p_pv_kw"] = over & zero("p_pv_kw") & sun
        for s in specs:
            on = on_tags.get(s.index)
            if s.field == "p_chillers_kw" and on is not None and on in values:
                running = valid[on] & (values[on] == 1)
                out[s.name] = under & zero(s.name) & running
    return out


def _conflict_stuck(x: np.ndarray, valid: np.ndarray, rule: TagRule,
                    conflict: np.ndarray) -> np.ndarray:
    """Zero runs that contradict a cross-tag balance: inside every run of at least
    ``rule.stuck_min_steps`` valid exact zeros, flag from the first of ``rule.stuck_min_steps``
    consecutive ``conflict`` samples (never the run's first sample, the last genuine reading)
    to the end of the run."""
    flags = np.zeros(x.size, dtype=bool)
    with np.errstate(invalid="ignore"):
        zero = valid & (np.abs(x) <= STUCK_REL_TOL)
    k = rule.stuck_min_steps
    for s, e in _runs(zero):
        if e - s + 1 < k:
            continue
        hits = [cs for cs, ce in _runs(conflict[s : e + 1]) if ce - cs + 1 >= k]
        if hits:
            flags[max(s + hits[0], s + 1) : e + 1] = True
    return flags


def _rate_flags(x: np.ndarray, valid: np.ndarray, rule: TagRule) -> np.ndarray:
    """Samples whose change from the last accepted sample exceeds the rule's per-step limits.

    A flagged sample becomes the reference for the next one: if the next sample agrees with
    it, the jump is accepted as a genuine level change (only the first sample stays flagged);
    otherwise it was a spike and the earlier accepted value stays the reference.
    """
    flags = np.zeros(x.size, dtype=bool)
    if rule.max_rise is None:
        return flags
    rise = rule.max_rise
    fall = rule.max_fall if rule.max_fall is not None else (None if rule.counter else rise)

    def ok(prev: float, cur: float, steps: int) -> bool:
        d = cur - prev
        if d > rise * steps:
            return False
        if fall is not None:
            return d >= -fall * steps
        if rule.counter and d < -0.5:
            return cur <= rise * steps  # reset at midnight, then production since
        return True

    idx = np.flatnonzero(valid)
    if idx.size < 2:
        return flags
    last_ok, pending = int(idx[0]), -1
    for j in idx[1:].tolist():
        confirmed = pending >= 0 and ok(x[pending], x[j], j - pending)
        if ok(x[last_ok], x[j], j - last_ok) or confirmed:
            last_ok, pending = j, -1
        else:
            flags[j] = True
            pending = j
    return flags


def _fill(values: np.ndarray, missing: np.ndarray, rule: TagRule, max_steps: int) -> np.ndarray:
    """Positions of ``missing`` that can be reconstructed; ``values`` is filled in place.

    Only runs of at most ``max_steps`` samples with valid neighbours on both sides are filled.
    """
    filled = np.zeros(values.size, dtype=bool)
    for s, e in _runs(missing):
        if s == 0 or e == values.size - 1 or e - s + 1 > max_steps:
            continue
        left, right = values[s - 1], values[e + 1]
        mode = rule.fill
        if mode == "counter":
            mode = "linear" if float(right) >= float(left) else "hold"
        if mode == "hold":
            values[s : e + 1] = left
        else:
            frac = np.arange(1, e - s + 2, dtype=np.float64) / (e - s + 2)
            values[s : e + 1] = float(left) + frac * (float(right) - float(left))
        filled[s : e + 1] = True
    return filled


def _hold_trailing(values: np.ndarray, missing: np.ndarray, max_steps: int) -> np.ndarray:
    """Hold the last valid value over a trailing run of ``missing`` samples (in place).

    Only a run that ends at the newest sample, is at most ``max_steps`` long and has a valid
    sample before it is held. Returns the held positions.
    """
    held = np.zeros(values.size, dtype=bool)
    runs = _runs(missing)
    if not runs:
        return held
    s, e = runs[-1]
    if e == values.size - 1 and s > 0 and e - s + 1 <= max_steps:
        values[s : e + 1] = values[s - 1]
        held[s : e + 1] = True
    return held


def _fill_t(t: pd.Series, horizon: int | None = None) -> pd.Series:
    """Fill missing step indices by counting grid steps from the nearest known neighbour.

    Step indices are day-local: a measurement's ``t`` runs from -1 (state after reset, 00:00)
    to ``horizon - 1`` (end of the last step, 24:00 = next day's 00:00), and the grid point
    after ``horizon - 1`` is the next day's step 0. When ``horizon`` is given and every known
    index lies in ``[-1, horizon - 1]``, filled indices wrap at midnight accordingly.
    """
    vals = t.to_numpy(dtype=np.float64, na_value=np.nan)
    known = np.flatnonzero(np.isfinite(vals))
    if known.size == 0:
        return t
    wrap = (horizon is not None and horizon > 0
            and bool(np.all((vals[known] >= -1) & (vals[known] <= horizon - 1))))
    out = vals.copy()
    for i in np.flatnonzero(~np.isfinite(vals)).tolist():
        left = known[known < i]
        if left.size:
            v = vals[left[-1]] + (i - left[-1])
        else:
            right = known[known > i][0]
            v = vals[right] - (right - i)
        if wrap and horizon is not None and (v >= horizon or v < -1):
            v = v % horizon
        out[i] = v
    return pd.Series(out.astype(np.int64), index=t.index, name=t.name)


def _invalid_category(
    values: np.ndarray, present: np.ndarray, allowed: tuple[Any, ...]
) -> np.ndarray:
    """Present samples whose value is not one of ``allowed`` (numbers compared as floats)."""
    numeric = all(isinstance(a, int | float) and not isinstance(a, bool) for a in allowed)
    out = np.zeros(values.size, dtype=bool)
    for i in np.flatnonzero(present).tolist():
        v = values[i]
        if numeric:
            try:
                fv = float(v)
            except (TypeError, ValueError):
                out[i] = True
                continue
            out[i] = not any(fv == float(a) for a in allowed)
        else:
            out[i] = v not in allowed
    return out


# ---- validation ---------------------------------------------------------------------------------
@dataclass
class _HardChecked:
    """One tag after the hard checks (first validation pass)."""

    rule: TagRule
    is_float: bool
    values: np.ndarray  # float64 for float tags, object otherwise
    present: np.ndarray  # bool, value present at the grid point
    rejected: np.ndarray  # bool, failed a hard check
    rank: np.ndarray  # int8, 0 good, 1 suspect, 2 bad
    why: list[list[str]]  # reason codes per grid point


def _note(why: list[list[str]], mask: np.ndarray, code: str) -> None:
    """Append ``code`` to the reasons of every flagged grid point."""
    for i in np.flatnonzero(mask).tolist():
        why[i].append(code)


def validate_detailed(
    df: pd.DataFrame,
    spec: PlantSpec,
    *,
    max_fill_steps: int = MAX_FILL_STEPS,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    hold_last: bool = False,
    sensor_noise: bool = False,
) -> ValidationResult:
    """Validate a telemetry frame and report the reason for every flag.

    Steps: align to the ``spec.time.step_minutes`` grid; per tag reject hard failures (range,
    invalid category, stuck sensor, source quality "bad"); flag soft failures (rate of change,
    duplicates, wet bulb above dry bulb, source quality "suspect"); fill short runs of missing
    or rejected samples by time-linear interpolation (zero-order hold for discrete tags and
    setpoints). Columns named ``quality/<tag>`` (as written by ``TelemetryStore.save``) are
    read as source quality and dropped from the output. Unknown columns get presence checks and
    filling only.

    Interpolation needs a valid sample on both sides, so missing or rejected *newest* samples
    stay "bad" (NaN). With ``hold_last=True`` (online use, where the newest sample is the one
    that matters) a trailing run of at most ``max_fill_steps`` such samples is instead held at
    the last valid value and marked "suspect" with reason ``"held"``.

    ``sensor_noise=True`` declares that the source adds measurement noise to every
    temperature, power and SOC tag (the emulator, Amendment 5); stuck detection then flags any
    long flat non-rest run of such a tag, also one that starts at the beginning of the window,
    and also covers the command-tracking tags (see :func:`tag_rules`).
    """
    src = _as_time_indexed(df)
    qcols = [c for c in src.columns if str(c).startswith(QUALITY_PREFIX)]
    aligned, flags = align_to_grid(src, spec.time.step_minutes, start=start, end=end)
    source_q = aligned[qcols].rename(columns=lambda c: str(c)[len(QUALITY_PREFIX):])
    aligned = aligned.drop(columns=qcols)

    rules = tag_rules(spec, sensor_noise=sensor_noise)
    specs: dict[str, TagSpec] = {s.name: s for s in tag_specs(spec)}
    tags = [c for c in aligned.columns if c not in META_KEYS]
    n = len(aligned)
    gap = flags["gap"].to_numpy(dtype=bool)
    dup = flags["duplicate"].to_numpy(dtype=bool)

    clean = aligned.copy()
    rank: dict[str, np.ndarray] = {}  # 0 good, 1 suspect, 2 bad
    reasons: dict[str, list[list[str]]] = {}
    valid_by_tag: dict[str, np.ndarray] = {}

    # pass 1: hard checks per tag (range, category, source quality)
    hard: dict[str, _HardChecked] = {}
    for tag in tags:
        col = aligned[tag]
        is_float = tag in rules and rules[tag].allowed is None
        if tag not in rules:
            is_float = pd.api.types.is_numeric_dtype(col.dtype)
        rule = rules.get(tag, TagRule() if is_float else TagRule(fill="hold"))
        r = np.zeros(n, dtype=np.int8)
        why: list[list[str]] = [[] for _ in range(n)]
        missing = col.isna().to_numpy(dtype=bool)
        present = ~missing
        _note(why, gap, R_GAP)
        _note(why, missing & ~gap, R_MISSING)

        if is_float:
            values = pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float64)
            with np.errstate(invalid="ignore"):
                rejected = present & ~np.isfinite(values)  # not a number, inf
                if rule.lo is not None:
                    rejected |= present & (values < rule.lo)
                if rule.hi is not None:
                    rejected |= present & (values > rule.hi)
        else:
            values = col.to_numpy(dtype=object)
            rejected = (_invalid_category(values, present, rule.allowed)
                        if rule.allowed is not None else np.zeros(n, dtype=bool))
        _note(why, rejected, R_RANGE)
        if tag in source_q.columns:
            sq = source_q[tag].to_numpy(dtype=object)
            src_bad = present & np.array([v == BAD for v in sq], dtype=bool)
            src_sus = present & np.array([v == SUSPECT for v in sq], dtype=bool)
            rejected |= src_bad
            r[src_sus] = np.maximum(r[src_sus], 1)
            _note(why, src_bad | src_sus, R_SOURCE)
        hard[tag] = _HardChecked(rule, is_float, values, present, rejected, r, why)

    # cross-tag evidence for stuck readings at a rest value (0 kW)
    conflicts = _balance_conflicts(
        aligned, {t: h.present & ~h.rejected for t, h in hard.items()}, spec)

    # pass 2: stuck sensors, soft checks, reconstruction
    for tag in tags:
        col = aligned[tag]
        h = hard[tag]
        rule, is_float, values, present, r, why = (h.rule, h.is_float, h.values, h.present,
                                                   h.rank, h.why)
        rejected = h.rejected.copy()

        def note(mask: np.ndarray, code: str, why: list[list[str]] = why) -> None:
            _note(why, mask, code)

        if is_float and rule.stuck_check:
            usable = present & ~rejected
            stuck = _stuck_flags(values, usable, rule, _drivers_flat(aligned, rule))
            if tag in conflicts:
                stuck |= _conflict_stuck(values, usable, rule, conflicts[tag])
            rejected |= stuck
            note(stuck, R_STUCK)
        valid = present & ~rejected

        # soft checks: the sample is kept but suspect
        if is_float and rule.max_rise is not None:
            rate = _rate_flags(values, valid, rule)
            r[rate] = np.maximum(r[rate], 1)
            note(rate, R_RATE)
        dup_kept = dup & valid
        r[dup_kept] = np.maximum(r[dup_kept], 1)
        note(dup & present, R_DUPLICATE)

        # reconstruction of missing and rejected samples
        to_fill = ~valid
        out_values = values.copy()
        out_values[to_fill] = np.nan if is_float else None
        filled = _fill(out_values, to_fill, rule, max_fill_steps)
        held = (_hold_trailing(out_values, to_fill & ~filled, max_fill_steps)
                if hold_last else np.zeros(n, dtype=bool))
        unfilled = to_fill & ~filled & ~held
        out_values[unfilled] = np.nan
        r[filled | held] = np.maximum(r[filled | held], 1)
        r[unfilled] = 2
        note(filled, R_FILLED)
        note(held, R_HELD)
        note(unfilled, R_UNFILLED)

        clean[tag] = _typed_column(out_values, aligned.index, specs.get(tag), col.dtype)
        rank[tag] = r
        reasons[tag] = why
        valid_by_tag[tag] = valid

    # cross-tag consistency: the wet bulb cannot exceed the dry bulb (beyond sensor noise)
    if "t_wb_c" in valid_by_tag and "t_out_c" in valid_by_tag:
        tol = 2 * 4.0 * spec.faults.sensor_noise.temperature_c + 0.05  # K
        wb = pd.to_numeric(aligned["t_wb_c"], errors="coerce").to_numpy(np.float64)
        db = pd.to_numeric(aligned["t_out_c"], errors="coerce").to_numpy(np.float64)
        with np.errstate(invalid="ignore"):
            bad_pair = valid_by_tag["t_wb_c"] & valid_by_tag["t_out_c"] & (wb > db + tol)
        for tag in ("t_wb_c", "t_out_c"):
            rank[tag][bad_pair] = np.maximum(rank[tag][bad_pair], 1)
            for i in np.flatnonzero(bad_pair).tolist():
                reasons[tag][i].append(R_CONSISTENCY)

    if T_KEY in clean.columns:
        clean[T_KEY] = _fill_t(clean[T_KEY], spec.time.horizon_steps)

    labels = np.array([GOOD, SUSPECT, BAD], dtype=object)
    qdf = pd.DataFrame({t: labels[rank[t]] for t in tags}, index=aligned.index, dtype=object)
    rdf = pd.DataFrame({t: [",".join(w) for w in reasons[t]] for t in tags},
                       index=aligned.index, dtype=object)
    return ValidationResult(clean=clean, quality=qdf, reasons=rdf, flags=flags)


def _typed_column(
    values: np.ndarray, index: pd.Index, ts: TagSpec | None, raw_dtype: Any
) -> pd.Series:
    """Clean column with the tag's natural dtype: int tags stay int64 when complete (float64
    with NaN otherwise), string tags keep a string dtype if the input had one."""
    if ts is not None and ts.kind == "int":
        arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=np.float64)
        if np.all(np.isfinite(arr)):
            return pd.Series(np.rint(arr).astype(np.int64), index=index)
        return pd.Series(arr, index=index)
    if values.dtype == np.float64:
        return pd.Series(values, index=index)
    out = pd.Series(values, index=index, dtype=object)
    if isinstance(raw_dtype, pd.StringDtype):
        out = out.astype(raw_dtype)
    return out


def validate(
    df: pd.DataFrame,
    spec: PlantSpec,
    *,
    max_fill_steps: int = MAX_FILL_STEPS,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    hold_last: bool = False,
    sensor_noise: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate a telemetry frame (see module docstring and :func:`validate_detailed`).

    Returns:
        ``(clean_df, quality_df)``: both indexed by the regular grid; ``clean_df`` has the
        input's columns (``t`` filled for gap rows), ``quality_df`` has one column per tag with
        values ``"good" | "suspect" | "bad"``.
    """
    res = validate_detailed(df, spec, max_fill_steps=max_fill_steps, start=start, end=end,
                            hold_last=hold_last, sensor_noise=sensor_noise)
    return res.clean, res.quality


def quality_counts(quality: pd.DataFrame, tags: Sequence[str] | None = None) -> pd.DataFrame:
    """Number of good / suspect / bad samples per tag (rows = tags)."""
    cols = list(tags) if tags is not None else list(quality.columns)
    data = {lvl: [(quality[c] == lvl).sum() for c in cols] for lvl in (GOOD, SUSPECT, BAD)}
    return pd.DataFrame(data, index=pd.Index(cols, name="tag"))
