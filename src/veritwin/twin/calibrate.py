"""Twin calibration (contract section G): dataset, windowed prediction error, fit, evaluation.

Dataset
    `generate_dataset` runs the emulator (``PythonPlant``) closed loop with the enhanced
    rule-based controller, re-planning every 16 steps from the estimated state
    (`veritwin.twin.estimator`), and perturbs every plan randomly (`PerturbConfig`: AR(1)
    multiplicative noise and random levels on the chiller command, random supply setpoints,
    hourly battery offsets, dropped / added machine runs) so the data excite the chiller curves
    over load, setpoint and wet bulb, both battery directions and the machine power levels.
    Days are run in blocks of consecutive days (``reset(carry=True)`` inside a block); each block
    starts at random tank / battery SOCs. The result is one telemetry frame
    (``TelemetryStore.to_frame`` layout: index = end-of-step timestamps, ``t`` + tags) that
    includes each block's reset row (``t == -1``) plus ``block`` and ``day`` columns, the
    commanded plan row (``cmd_<action>``) and the planner's forecast context
    (``fc_<context>``, from ``DayContext.frame``) of every step (NaN on reset rows).

Twin inputs from telemetry (`context_from_telemetry`)
    Everything is rebuilt from telemetry and the spec, so the same code serves offline
    calibration and online recalibration (module INT-a): actions = the applied setpoint echoes
    (``applied_*``, what the local controllers actually did); weather and wet bulb = measured;
    base load = measured ``p_base_kw`` (``base_load="nominal"`` uses the spec profile instead,
    so ``base_load_bias_kw`` absorbs the offset); available PV = the PV model of
    ``context.solar`` on measured GHI and dry bulb (so ``pv_scale`` absorbs derating); space
    cooling = the spec model of ``context.scenarios`` on the measured dry bulb (so
    ``space_cooling_scale`` absorbs its error); price, CO2 and hour from the step-start time.

Prediction error (`window_batch`, `predict_windows`, `window_loss`)
    The telemetry is cut into windows of at most ``window_steps`` steps (default 16 = 4 h) that
    never cross a gap, a reset row or a day start. Each window starts from the state estimated
    from the measurement just before it (state re-synchronisation) and is simulated open loop
    with the twin's equations (``TwinModel._algebraic`` / ``_integrate``, batched over all
    windows at once). The loss is the weighted mean of squared normalised errors of grid power,
    chiller compressor power (sum over chillers), tank SOC, battery SOC and (lower weight) the
    cooling load, plus a weak prior pulling each fitted parameter towards its starting value
    (log-space for positive parameters). Power errors are normalised by ``POWER_SCALE_FRAC`` x
    the mean measured value, SOC errors by ``SOC_SCALE``, so both terms sit near 0.1 at the
    sensor-noise floor and neither dominates.

Fit (`fit_params`, `calibrate_window`)
    Adam (``lr`` in log-parameter space) followed by L-BFGS (strong-Wolfe line search) on the
    chosen parameter subset, within a wall-clock budget. The best parameters seen are kept.

Evaluation (`evaluate`)
    ASHRAE Guideline 14 hourly metrics of grid and chiller electric power,
    ``CV(RMSE) = 100 * sqrt(sum (m - p)^2 / (n - 1)) / mean(m)`` and
    ``NMBE = 100 * sum (m - p) / ((n - 1) * mean(m))`` (percent; ``m`` measured, ``p``
    predicted hourly means, only hours with all steps valid; one model parameter, ``p = 1``,
    as Guideline 14 uses for calibrated simulation), targets CV(RMSE) <= 30 % and
    |NMBE| <= 10 %; plus 15-minute MAE of tank and battery SOC, both with re-synchronisation
    every ``window_steps`` and open loop over each whole day (re-synchronised once at 00:00).
    CV(RMSE) / NMBE are NaN (and fail) when the measured mean is below ``ASHRAE_MEAN_FLOOR``.

Evaluation modes (`evaluate_modes`, ``EVAL_MODES``) -- read these before citing a G14 pass
    The twin's grid and chiller power are algebraic in (actions, context): they do not depend
    on its state, so re-synchronisation does not matter for them. Fed the ``applied_*`` echoes
    (the chiller output actually delivered, the battery power actually applied, the realised
    run fractions) and the measured base load, a twin that shares the emulator's chiller /
    PV / space-cooling equations scores near the sensor-noise floor before any calibration:
    ``applied_resync`` is an *upper bound*, not evidence of predictive skill. The commanded
    modes feed the controller's plan as sent (``cmd_*`` columns of `generate_dataset`) and run
    each day open loop from the 00:00 state estimate, with measured (``commanded_measured_*``)
    or the planner's forecast (``commanded_forecast_*``, ``fc_*`` columns) weather, base load
    and PV; the latter is how the optimiser uses the twin. Evaluate the commanded modes on
    *unperturbed* plans (``generate_dataset(..., perturb=None)``): random perturbations push
    battery commands past the SOC bounds (the plant's BMS refuses them, the twin treats SOC
    limits as constraints, not clamps) and chiller commands into re-staging, so on perturbed
    plans the commanded-mode error measures those overrides (`command_overrides`), not the
    twin. Apart from forecast-context error and plant degradation, the twin and the emulator
    are structurally identical, so on unperturbed plans the nominal twin of the fault-free plant
    sits near the noise floor in every mode; the degraded plant (fouled chillers, derated PV)
    is the evidence that calibration matters.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from veritwin.baselines import RuleBasedController
from veritwin.context.psychro import wet_bulb_stull
from veritwin.context.scenarios import base_load_nominal_kw, make_days, space_cooling_kw
from veritwin.context.solar import pv_ac_kw
from veritwin.context.tariff import TariffModel, local_hours
from veritwin.context.weather import fetch_openmeteo
from veritwin.data.telemetry import TelemetryStore, setpoint_tag
from veritwin.plant.emulator import PythonPlant
from veritwin.schema import (
    ACTIONS,
    CONTEXT,
    D_C,
    D_U,
    RUN_ACTIONS,
    A,
    C,
    FaultEvent,
    X,
)
from veritwin.spec import REPO_ROOT, PlantSpec
from veritwin.twin.estimator import StateEstimator, estimate_states
from veritwin.twin.model import TwinModel
from veritwin.twin.params import FRACTION_FIELDS, TwinParams

# ---- defaults ------------------------------------------------------------------------------------
WINDOW_STEPS = 16          # re-synchronise the state every 16 steps (4 h)
SOC_SCALE = 0.02           # SOC error equal to one normalised unit, fraction
POWER_SCALE_FRAC = 0.02    # power error equal to one normalised unit, fraction of mean |measured|
PRIOR_WEIGHT = 1e-4        # weight of the (log-)distance-to-start prior per parameter
LIN_PRIOR_SCALE_KW = 10.0  # normalisation of signed (kW) parameters in the prior

SIGNALS: tuple[str, ...] = ("p_grid_kw", "p_chiller_kw", "tes_soc", "bat_soc", "q_load_kw")
POWER_SIGNALS: tuple[str, ...] = ("p_grid_kw", "p_chiller_kw", "q_load_kw")
SOC_SIGNALS: tuple[str, ...] = ("tes_soc", "bat_soc")
DEFAULT_WEIGHTS: dict[str, float] = {
    "p_grid_kw": 1.0, "p_chiller_kw": 1.0, "tes_soc": 1.0, "bat_soc": 1.0, "q_load_kw": 0.5,
}

# Parameters the telemetry identifies (production rates are counted, not fitted here).
# ``tower_approach_k`` is deliberately NOT fitted: compressor power depends on it only through
# the condenser-water temperature (wet bulb + approach), and over a few days of wet-bulb
# excitation a shift of the approach is nearly collinear with ``cop_scale``. Fitting both lets
# the approach absorb part of a chiller COP loss (fouling) and would point a parameter-based
# diagnosis (INT-a recalibration, Phase 3 attribution) at the cooling tower. It stays at the
# tower's design value; a tower fault shows up as a ``cop_scale`` drop instead.
NON_IDENTIFIABLE: tuple[str, ...] = ("tower_approach_k",)
DEFAULT_SUBSET: tuple[str, ...] = (
    "cop_scale", "aux_kw_per_on",
    "tes_capacity_kwh", "tes_gain_kw",
    "bat_eff_ch", "bat_eff_dis",
    "p_run_m1", "p_run_m2", "p_run_m3", "p_idle_m1", "p_idle_m2", "p_idle_m3",
    "heat_frac_m1", "heat_frac_m2", "heat_frac_m3",
    "pv_scale", "base_load_bias_kw", "space_cooling_scale",
)

# Open-Meteo 2025 dates (Vellore): train and held-out blocks never share a date.
TRAIN_BLOCKS: tuple[tuple[str, int], ...] = (
    ("2025-01-13", 3), ("2025-04-07", 3), ("2025-07-07", 3), ("2025-10-06", 3),
)
TEST_BLOCKS: tuple[tuple[str, int], ...] = (("2025-03-10", 2), ("2025-08-25", 2))

ASHRAE_CVRMSE_MAX_PCT = 30.0
ASHRAE_NMBE_MAX_PCT = 10.0
ASHRAE_MEAN_FLOOR = 1.0    # |mean measured| below this (signal units, kW) -> CV / NMBE undefined

# dataset columns written by `generate_dataset` next to the telemetry tags
CMD_PREFIX = "cmd_"        # commanded plan row sent to the plant, per action (physical units)
FC_PREFIX = "fc_"          # the planner's forecast context (``DayContext.frame``), per CONTEXT

# evaluation modes of `evaluate_modes` (actions, context, window = re-sync period in steps)
EVAL_MODES: dict[str, tuple[str, str, str]] = {
    # upper bound: realised action echoes, measured exogenous inputs, state re-sync every 4 h
    "applied_resync": ("applied", "measured", "resync"),
    # twin response to the commanded plan under the realised weather and base load, 24 h open loop
    "commanded_measured_open_loop_day": ("commanded", "measured", "day"),
    # the Phase 2+ use: commanded plan under the planner's forecast context, 24 h open loop
    "commanded_forecast_open_loop_day": ("commanded", "forecast", "day"),
}


def load_weather_2025(spec: PlantSpec) -> pd.DataFrame:
    """The cached Open-Meteo 2025 hourly weather at the site (offline; FileNotFoundError if absent)."""
    return fetch_openmeteo(spec.site.latitude, spec.site.longitude, "2025-01-01", "2025-12-31",
                           REPO_ROOT / "data" / "weather", allow_network=False)


# ---- dataset ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class PerturbConfig:
    """Random excitation added to every rule-based plan (fractions of ranges, per step / hour).

    q_ch_rel_std: stationary std of the AR(1) multiplicative noise on the chiller command, -.
    q_ch_phi: AR(1) coefficient per step, -.
    q_ch_random_prob: chance per hour that the command is replaced by a uniform random level.
    t_chws_prob: chance per hour that the supply setpoint is drawn uniformly in its range.
    bat_std_frac: std of the hourly battery offset as a fraction of ``p_max_kw``.
    run_drop_prob / run_add_prob: chance per hour that a machine's run fraction is scaled
        by U(0, 1) / set to U(0.3, 1) where it was idle.
    soc_init_range: uniform range of tank and battery SOC at each block start.
    """

    q_ch_rel_std: float = 0.25
    q_ch_phi: float = 0.8
    q_ch_random_prob: float = 0.1
    t_chws_prob: float = 0.5
    bat_std_frac: float = 0.35
    run_drop_prob: float = 0.15
    run_add_prob: float = 0.10
    soc_init_range: tuple[float, float] = (0.3, 0.8)


DEFAULT_PERTURB = PerturbConfig()


def perturb_plan(
    plan: np.ndarray, spec: PlantSpec, rng: np.random.Generator, cfg: PerturbConfig
) -> np.ndarray:
    """Randomly perturbed copy of a plan [S, D_U] (physical units, clipped to action ranges)."""
    u = np.array(plan, dtype=np.float64, copy=True)
    s = u.shape[0]
    ch, bat = spec.chillers, spec.battery
    per_h = max(round(60 / spec.time.step_minutes), 1)
    n_h = -(-s // per_h)

    def hourly(x: np.ndarray) -> np.ndarray:
        return np.repeat(x, per_h)[:s]

    # chiller command: AR(1) multiplicative noise, occasionally a random level
    e = np.zeros(s)
    sd = cfg.q_ch_rel_std * math.sqrt(max(1.0 - cfg.q_ch_phi ** 2, 0.0))
    prev = rng.normal(0.0, cfg.q_ch_rel_std)
    for k in range(s):
        prev = cfg.q_ch_phi * prev + rng.normal(0.0, sd)
        e[k] = prev
    q = u[:, A["q_ch_kw"]] * (1.0 + e)
    rand_lvl = hourly(rng.uniform(0.0, ch.total_capacity_kw_th, n_h))
    use = hourly(rng.random(n_h) < cfg.q_ch_random_prob)
    u[:, A["q_ch_kw"]] = np.clip(np.where(use, rand_lvl, q), 0.0, ch.total_capacity_kw_th)
    # supply setpoint
    t_rand = hourly(rng.uniform(ch.t_chws_min_c, ch.t_chws_max_c, n_h))
    use = hourly(rng.random(n_h) < cfg.t_chws_prob)
    u[:, A["t_chws_c"]] = np.clip(np.where(use, t_rand, u[:, A["t_chws_c"]]),
                                  ch.t_chws_min_c, ch.t_chws_max_c)
    # battery
    off = hourly(rng.normal(0.0, cfg.bat_std_frac * bat.p_max_kw, n_h))
    u[:, A["p_bat_kw"]] = np.clip(u[:, A["p_bat_kw"]] + off, -bat.p_max_kw, bat.p_max_kw)
    # machines
    for name in RUN_ACTIONS:
        r = u[:, A[name]]
        drop = hourly(rng.random(n_h) < cfg.run_drop_prob)
        scale = hourly(rng.uniform(0.0, 1.0, n_h))
        add = hourly(rng.random(n_h) < cfg.run_add_prob)
        lvl = hourly(rng.uniform(0.3, 1.0, n_h))
        r = np.where(drop, r * scale, r)
        r = np.where(add & (r <= 0.0), lvl, r)
        u[:, A[name]] = np.clip(r, 0.0, 1.0)
    return u


def generate_dataset(
    spec: PlantSpec,
    blocks: Sequence[tuple[str, int]],
    *,
    weather: str | pd.DataFrame = "synthetic",
    seed: int = 0,
    perturb: PerturbConfig | None = DEFAULT_PERTURB,
    replan_every: int = WINDOW_STEPS,
    faults: Mapping[tuple[int, int], Sequence[FaultEvent]] | None = None,
    sensor_noise: bool = True,
) -> pd.DataFrame:
    """Closed-loop emulator telemetry for blocks of consecutive days (see module docstring).

    Args:
        blocks: ``(start_date, n_days)`` per block.
        weather: ``"synthetic"`` or a weather frame (e.g. `load_weather_2025`).
        seed: master seed (days, plant, perturbations; same seed, same frame).
        perturb: plan perturbation, ``None`` for the plain rule-based controller.
        faults: optional fault events per ``(block, day_in_block)``.

    Returns the telemetry frame with extra ``block`` and ``day`` (day within the block) columns;
    each block begins with its reset row (``t == -1``).
    """
    ss = np.random.SeedSequence(seed)
    ctrl = RuleBasedController(spec)
    faults = {} if faults is None else dict(faults)
    frames: list[pd.DataFrame] = []
    for b, (start, n_days) in enumerate(blocks):
        b_ss = ss.spawn(1)[0]
        rng = np.random.default_rng(b_ss)
        day_seed = int(rng.integers(0, 2**31 - 1))
        fmap = {d: faults[(b, d)] for d in range(n_days) if (b, d) in faults}
        days = make_days(spec, start, n_days, seed=day_seed, weather=weather, faults=fmap)
        plant = PythonPlant(spec, sensor_noise=sensor_noise)
        store = TelemetryStore()
        block_col: list[int] = []
        day_col: list[int] = []
        lo, hi = (perturb.soc_init_range if perturb is not None
                  else (spec.storage.soc_initial, spec.storage.soc_initial))
        est = StateEstimator(spec)
        cmd_rows: list[np.ndarray] = []   # commanded plan row per telemetry row (NaN on resets)
        fc_rows: list[np.ndarray] = []    # planner's (forecast) context per telemetry row
        nan_u, nan_c = np.full(D_U, np.nan), np.full(D_C, np.nan)
        for d, day in enumerate(days):
            if d == 0:
                m = plant.reset(day, seed=int(rng.integers(0, 2**31 - 1)),
                                tes_soc=float(rng.uniform(lo, hi)),
                                bat_soc=float(rng.uniform(lo, hi)) if perturb is not None
                                else None)
                store.append(m)
                block_col.append(b)
                day_col.append(d)
                cmd_rows.append(nan_u)
                fc_rows.append(nan_c)
            else:
                m = plant.reset(day, seed=int(rng.integers(0, 2**31 - 1)), carry=True)
            est.update(m)
            fc_day = day.context_array("frame")
            plan, p0 = None, 0
            for t in range(len(day.frame)):
                if plan is None or (replan_every > 0 and t % replan_every == 0):
                    plan = ctrl.plan(day, est.x.copy(), t)
                    if perturb is not None:
                        plan = perturb_plan(plan, spec, rng, perturb)
                    p0 = t
                u_cmd = np.asarray(plan[t - p0], dtype=np.float64)
                m = plant.step(u_cmd)
                est.update(m)
                store.append(m)
                block_col.append(b)
                day_col.append(d)
                cmd_rows.append(u_cmd.copy())
                fc_rows.append(fc_day[t])
        df = store.to_frame()
        df.insert(0, "day", day_col)
        df.insert(0, "block", block_col)
        cmd_arr, fc_arr = np.vstack(cmd_rows), np.vstack(fc_rows)
        extra = {f"{CMD_PREFIX}{a}": cmd_arr[:, A[a]] for a in ACTIONS}
        extra |= {f"{FC_PREFIX}{c}": fc_arr[:, C[c]] for c in CONTEXT}
        df = pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)
        frames.append(df)
    return pd.concat(frames)


# ---- twin inputs and targets from telemetry ---------------------------------------------------
def _col(frame: pd.DataFrame, tag: str, quality: pd.DataFrame | None = None) -> np.ndarray:
    """Float column (NaN where missing or quality "bad")."""
    if tag not in frame.columns:
        return np.full(len(frame), np.nan)
    v = pd.to_numeric(frame[tag], errors="coerce").to_numpy(dtype=np.float64).copy()
    if quality is not None and tag in quality.columns:
        v[(quality[tag] == "bad").to_numpy()] = np.nan
    v[~np.isfinite(v)] = np.nan
    return v


def _filled(v: np.ndarray, default: float) -> np.ndarray:
    """Interpolate interior NaNs, hold the ends, ``default`` where all are NaN."""
    s = pd.Series(v)
    if s.notna().sum() == 0:
        return np.full(len(v), float(default))
    return s.interpolate(limit_direction="both").to_numpy(dtype=np.float64)


def step_start_index(frame: pd.DataFrame, spec: PlantSpec) -> pd.DatetimeIndex:
    """Step-start timestamps of telemetry rows (index = end of step; reset rows keep theirs)."""
    idx = pd.DatetimeIndex(frame.index)
    step = pd.Timedelta(minutes=spec.time.step_minutes)
    t = frame["t"].to_numpy() if "t" in frame.columns else np.zeros(len(frame))
    shift = pd.to_timedelta(np.where(t >= 0, step.value, 0), unit="ns")
    return pd.DatetimeIndex(idx - shift)


def context_from_telemetry(
    frame: pd.DataFrame,
    spec: PlantSpec,
    quality: pd.DataFrame | None = None,
    *,
    base_load: str = "measured",
) -> np.ndarray:
    """Twin context [len(frame), D_C] rebuilt from telemetry and the spec (module docstring).

    ``base_load``: ``"measured"`` (``p_base_kw``) or ``"nominal"`` (spec day/night profile).
    """
    starts = step_start_index(frame, spec)
    hours = local_hours(starts, spec.site.timezone)
    t_out = _filled(_col(frame, "t_out_c", quality), spec.space_cooling.balance_point_c)
    rh = _filled(_col(frame, "rh_pct", quality), 60.0)
    t_wb = _col(frame, "t_wb_c", quality)
    t_wb = np.where(np.isfinite(t_wb), t_wb, wet_bulb_stull(t_out, rh))
    ghi = np.clip(_filled(_col(frame, "ghi_wm2", quality), 0.0), 0.0, None)
    if base_load == "measured":
        base = _col(frame, "p_base_kw", quality)
        base = np.where(np.isfinite(base), base, base_load_nominal_kw(hours, spec))
    elif base_load == "nominal":
        base = base_load_nominal_kw(hours, spec)
    else:
        raise ValueError(f"base_load must be 'measured' or 'nominal', got {base_load!r}")
    ctx = np.zeros((len(frame), D_C))
    ctx[:, C["t_out_c"]] = t_out
    ctx[:, C["rh_pct"]] = rh
    ctx[:, C["t_wb_c"]] = t_wb
    ctx[:, C["ghi_wm2"]] = ghi
    ctx[:, C["pv_avail_kw"]] = pv_ac_kw(ghi, t_out, spec.pv)
    ctx[:, C["base_load_kw"]] = base
    ctx[:, C["space_cooling_kw"]] = space_cooling_kw(hours, t_out, spec)
    ctx[:, C["price_inr_per_kwh"]] = TariffModel(spec).energy_price(starts)
    ctx[:, C["co2_kg_per_kwh"]] = spec.emissions.grid_kg_co2_per_kwh
    ctx[:, C["hour"]] = hours
    assert ctx.shape[1] == len(CONTEXT)
    return ctx


def actions_from_telemetry(frame: pd.DataFrame, spec: PlantSpec) -> np.ndarray:
    """Applied setpoints [len(frame), D_U] from the ``applied_*`` echoes (gaps filled)."""
    u = np.zeros((len(frame), D_U))
    defaults = {"t_chws_c": spec.chillers.ref_t_chws_c}
    for a in ACTIONS:
        u[:, A[a]] = _filled(_col(frame, setpoint_tag(a)), defaults.get(a, 0.0))
    return u


def commanded_from_dataset(frame: pd.DataFrame, spec: PlantSpec) -> np.ndarray:
    """Commanded plan rows [len(frame), D_U] from the ``cmd_*`` columns of `generate_dataset`.

    Unlike the ``applied_*`` echoes these are what the controller asked for, before the local
    controllers' staging, interlocks and run-fraction realisation. Raises ``KeyError`` when the
    frame has no commanded columns (plain telemetry).
    """
    missing = [f"{CMD_PREFIX}{a}" for a in ACTIONS if f"{CMD_PREFIX}{a}" not in frame.columns]
    if missing:
        raise KeyError(f"frame has no commanded-plan columns {missing} (use generate_dataset)")
    u = np.zeros((len(frame), D_U))
    defaults = {"t_chws_c": spec.chillers.ref_t_chws_c}
    for a in ACTIONS:
        u[:, A[a]] = _filled(_col(frame, f"{CMD_PREFIX}{a}"), defaults.get(a, 0.0))
    return u


OVERRIDE_TOL: dict[str, float] = {"p_bat_kw": 1.0, "q_ch_kw": 1.0}  # kW


def command_overrides(
    frame: pd.DataFrame, spec: PlantSpec, tol: Mapping[str, float] | None = None
) -> dict[str, int]:
    """Number of step rows where the plant did not apply the commanded action, per action of
    ``tol`` (default `OVERRIDE_TOL`: battery power and chiller output, kW): ``|cmd - applied|``
    above the tolerance, e.g. a BMS refusing a battery command at an SOC bound or the chiller
    staging logic re-staging a command. Also ``"n_steps"``. Commanded-mode metrics on frames
    with many overrides measure the plant's local overrides, not the twin's skill."""
    tol = OVERRIDE_TOL if tol is None else tol
    step = frame["t"].to_numpy() >= 0
    u_cmd = commanded_from_dataset(frame, spec)[step]
    u_app = actions_from_telemetry(frame, spec)[step]
    out = {a: int((np.abs(u_cmd[:, A[a]] - u_app[:, A[a]]) > t).sum()) for a, t in tol.items()}
    out["n_steps"] = int(step.sum())
    return out


def forecast_context_from_dataset(frame: pd.DataFrame) -> np.ndarray:
    """The planner's forecast context [len(frame), D_C] from the ``fc_*`` columns of
    `generate_dataset` (reset rows filled from their neighbours). Raises ``KeyError`` if absent."""
    missing = [f"{FC_PREFIX}{c}" for c in CONTEXT if f"{FC_PREFIX}{c}" not in frame.columns]
    if missing:
        raise KeyError(f"frame has no forecast-context columns {missing} (use generate_dataset)")
    ctx = np.zeros((len(frame), D_C))
    for c in CONTEXT:
        ctx[:, C[c]] = _filled(_col(frame, f"{FC_PREFIX}{c}"), 0.0)
    return ctx


def targets_from_telemetry(
    frame: pd.DataFrame, spec: PlantSpec, quality: pd.DataFrame | None = None
) -> dict[str, np.ndarray]:
    """Measured signals the twin is fitted to, each [len(frame)] (NaN = not usable).

    ``p_chiller_kw`` is the sum of the per-chiller compressor powers (kW).
    """
    p_ch = sum(_col(frame, f"p_chiller{i + 1}_kw", quality) for i in range(spec.chillers.count))
    return {
        "p_grid_kw": _col(frame, "p_grid_kw", quality),
        "p_chiller_kw": np.asarray(p_ch, dtype=np.float64),
        "tes_soc": _col(frame, "tes_soc", quality),
        "bat_soc": _col(frame, "bat_soc", quality),
        "q_load_kw": _col(frame, "q_load_kw", quality),
    }


# ---- windows ----------------------------------------------------------------------------------
@dataclass
class WindowBatch:
    """Telemetry cut into re-synchronised prediction windows.

    ``rows`` [W, K] are frame row positions (padded with the window's last row where
    ``mask`` is False); ``x0`` [W, D_X] the estimated state before each window; ``u`` and
    ``ctx`` the twin inputs of every frame row; ``targets`` the measured signals per row.
    """

    rows: np.ndarray
    mask: np.ndarray
    x0: np.ndarray
    u: np.ndarray
    ctx: np.ndarray
    targets: dict[str, np.ndarray]
    starts: pd.DatetimeIndex
    window_steps: int

    @property
    def n_windows(self) -> int:
        return int(self.rows.shape[0])

    @property
    def n_steps(self) -> int:
        return int(self.mask.sum())


def window_batch(
    frame: pd.DataFrame,
    spec: PlantSpec,
    window_steps: int = WINDOW_STEPS,
    *,
    quality: pd.DataFrame | None = None,
    ctx: np.ndarray | None = None,
    base_load: str = "measured",
    states: np.ndarray | None = None,
    u: np.ndarray | None = None,
) -> WindowBatch:
    """Cut a telemetry frame into windows of at most ``window_steps`` steps.

    A row is predictable when the row before it is its predecessor in time (one step earlier,
    or the reset row of the same instant's day). Windows never cross a gap or reset row and
    always restart at a day's first step (``t == 0``). ``ctx`` overrides the context rebuilt by
    `context_from_telemetry`; ``states`` the estimates of `estimate_states`; ``u`` [n, D_U]
    the actions (default: the applied echoes of `actions_from_telemetry`).
    """
    if window_steps < 1:
        raise ValueError("window_steps must be >= 1")
    n = len(frame)
    if n < 2:
        raise ValueError("need at least two telemetry rows")
    t = frame["t"].to_numpy(dtype=np.int64) if "t" in frame.columns else np.arange(n)
    idx = pd.DatetimeIndex(frame.index)
    step = pd.Timedelta(minutes=spec.time.step_minutes)
    gap_ok = np.zeros(n, dtype=bool)
    gap_ok[1:] = (idx[1:] - idx[:-1]) == step
    ok = gap_ok & (t >= 0)
    windows: list[list[int]] = []
    cur: list[int] = []
    for i in range(n):
        if not ok[i]:
            if cur:
                windows.append(cur)
            cur = []
            continue
        if cur and (len(cur) >= window_steps or t[i] == 0):
            windows.append(cur)
            cur = []
        cur.append(i)
    if cur:
        windows.append(cur)
    if not windows:
        raise ValueError("no predictable rows (need consecutive 15-minute telemetry)")
    k = min(window_steps, max(len(w) for w in windows))
    rows = np.zeros((len(windows), k), dtype=np.int64)
    mask = np.zeros((len(windows), k), dtype=bool)
    for j, w in enumerate(windows):
        rows[j, : len(w)] = w
        rows[j, len(w):] = w[-1]
        mask[j, : len(w)] = True
    xs = estimate_states(frame, spec, quality) if states is None else np.asarray(states)
    x0 = xs[rows[:, 0] - 1].copy()
    # a window that starts a day starts from zero counters and peak
    first_of_day = t[rows[:, 0]] == 0
    for name in ("prod_m1", "prod_m2", "prod_m3", "peak_grid_kw"):
        x0[first_of_day, X[name]] = 0.0
    c = context_from_telemetry(frame, spec, quality, base_load=base_load) if ctx is None \
        else np.asarray(ctx, dtype=np.float64)
    if c.shape != (n, D_C):
        raise ValueError(f"ctx must be [{n}, {D_C}], got {c.shape}")
    uu = actions_from_telemetry(frame, spec) if u is None else np.asarray(u, dtype=np.float64)
    if uu.shape != (n, D_U):
        raise ValueError(f"u must be [{n}, {D_U}], got {uu.shape}")
    return WindowBatch(rows=rows, mask=mask, x0=x0, u=uu,
                       ctx=c, targets=targets_from_telemetry(frame, spec, quality),
                       starts=step_start_index(frame, spec), window_steps=int(k))


def predict_windows(twin: TwinModel, batch: WindowBatch) -> dict[str, Tensor]:
    """Twin predictions [W, K] per signal of `SIGNALS` (differentiable in the parameters).

    All windows are simulated in one batched pass of the twin's step equations: the algebraic
    part (no recurrent state) over every window row at once, then the state integration with
    the windows as the batch dimension. Same equations as ``TwinModel.rollout``.
    """
    w, k = batch.rows.shape
    flat = batch.rows.reshape(-1)
    u = twin._tensor(batch.u[flat]).unsqueeze(0)               # [1, W*K, D_U]
    c = twin._tensor(batch.ctx[flat])                          # [W*K, D_C]
    x0 = twin._tensor(batch.x0)                                # [W, D_X]
    P = twin.resolved()
    alg = twin._algebraic(P, u, c)
    keys = ("units", "d_bat", "q_tes_rate", "q_tes_req_kw", "q_ch_kw", "p_grid_kw")
    alg_w = {key: alg[key].reshape(w, k, *alg[key].shape[2:]) for key in keys}
    states, _ = twin._integrate(P, x0, alg_w)                  # [W, K+1, D_X]
    return {
        "p_grid_kw": alg["p_grid_kw"].reshape(w, k),
        "p_chiller_kw": alg["p_chiller_kw"].reshape(w, k),
        "q_load_kw": alg["q_load_kw"].reshape(w, k),
        "tes_soc": states[:, 1:, X["tes_soc"]],
        "bat_soc": states[:, 1:, X["bat_soc"]],
    }


def signal_scales(batch: WindowBatch) -> dict[str, float]:
    """Error normalisers: ``POWER_SCALE_FRAC`` x mean |measured| for powers (floor 1 kW),
    ``SOC_SCALE`` for SOCs."""
    out: dict[str, float] = {}
    for s in SIGNALS:
        if s in SOC_SIGNALS:
            out[s] = SOC_SCALE
        else:
            v = batch.targets[s][batch.rows[batch.mask]]
            v = v[np.isfinite(v)]
            mean_abs = float(np.mean(np.abs(v))) if v.size else 0.0
            out[s] = max(POWER_SCALE_FRAC * mean_abs, 1.0)
    return out


def window_loss(
    twin: TwinModel,
    batch: WindowBatch,
    weights: Mapping[str, float] | None = None,
    scales: Mapping[str, float] | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Weighted mean squared normalised prediction error (scalar tensor) and its terms."""
    wts = dict(DEFAULT_WEIGHTS if weights is None else weights)
    sc = signal_scales(batch) if scales is None else dict(scales)
    pred = predict_windows(twin, batch)
    total = pred["p_grid_kw"].new_zeros(())
    terms: dict[str, float] = {}
    wsum = 0.0
    for s, wgt in wts.items():
        if wgt <= 0.0:
            continue
        meas = batch.targets[s][batch.rows]
        valid = batch.mask & np.isfinite(meas)
        if not valid.any():
            continue
        m_t = twin._tensor(np.where(valid, meas, 0.0))
        v_t = torch.as_tensor(valid, device=m_t.device)
        err = torch.where(v_t, (pred[s] - m_t) / sc[s], torch.zeros_like(m_t))
        mse = (err * err).sum() / float(valid.sum())
        terms[s] = float(mse.detach())
        total = total + wgt * mse
        wsum += wgt
    return total / max(wsum, 1e-12), terms


# ---- fitting ----------------------------------------------------------------------------------
@dataclass
class CalibrationResult:
    """Outcome of a fit. Losses are `window_loss` values (dimensionless) incl. the prior."""

    params: TwinParams
    twin_version: str
    subset: tuple[str, ...]
    loss_before: float
    loss_after: float
    terms_before: dict[str, float]
    terms_after: dict[str, float]
    n_windows: int
    n_steps: int
    adam_iters: int
    lbfgs_iters: int
    seconds: float
    history: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """JSON-serialisable summary (no parameter values)."""
        return {
            "twin_version": self.twin_version,
            "subset": list(self.subset),
            "loss_before": self.loss_before,
            "loss_after": self.loss_after,
            "terms_before": self.terms_before,
            "terms_after": self.terms_after,
            "n_windows": self.n_windows,
            "n_steps": self.n_steps,
            "adam_iters": self.adam_iters,
            "lbfgs_iters": self.lbfgs_iters,
            "seconds": self.seconds,
        }


def _raw(twin: TwinModel, name: str) -> Tensor:
    kind = TwinParams.kind(name)
    return twin.log_params[name] if kind == "log" else twin.lin_params[name]


def _prior(twin: TwinModel, start: Mapping[str, Tensor], subset: Sequence[str]) -> Tensor:
    """Squared distance of the fitted raw parameters from their start (log-space / 10 kW)."""
    tot = twin.fixed_cop_ref.new_zeros(())
    for name in subset:
        d = _raw(twin, name) - start[name]
        if TwinParams.kind(name) == "lin":
            d = d / LIN_PRIOR_SCALE_KW
        tot = tot + d * d
    return tot


def _physical_params(twin: TwinModel) -> TwinParams:
    """Current twin values as valid `TwinParams` (idle power capped at run power)."""
    with torch.no_grad():
        vals = {k: float(v) for k, v in twin.resolved().items()}
    for mid in ("m1", "m2", "m3"):
        vals[f"p_idle_{mid}"] = min(vals[f"p_idle_{mid}"], vals[f"p_run_{mid}"])
    return TwinParams.from_dict(vals)


def fit_params(
    twin: TwinModel,
    batch: WindowBatch,
    params_subset: Sequence[str] | None = None,
    *,
    max_seconds: float = 60.0,
    adam_iters: int = 200,
    adam_lr: float = 0.03,
    lbfgs_iters: int = 60,
    weights: Mapping[str, float] | None = None,
    prior_weight: float = PRIOR_WEIGHT,
) -> CalibrationResult:
    """Fit ``params_subset`` of ``twin`` (in place) to the windows; Adam then L-BFGS.

    The twin's current parameters are the warm start and the prior's centre. Stops at
    ``max_seconds`` wall time (checked between iterations); keeps the best parameters seen.
    """
    t0 = time.perf_counter()
    subset = tuple(DEFAULT_SUBSET if params_subset is None else params_subset)
    old_flags = {n: p.requires_grad for n, p in
                 [*twin.log_params.items(), *twin.lin_params.items()]}
    twin.set_trainable(subset)
    prm = [_raw(twin, n) for n in subset]
    start = {n: _raw(twin, n).detach().clone() for n in subset}
    scales = signal_scales(batch)

    def objective() -> tuple[Tensor, dict[str, float]]:
        loss, terms = window_loss(twin, batch, weights, scales)
        return loss + prior_weight * _prior(twin, start, subset), terms

    with torch.no_grad():
        l0, terms0 = objective()
    best = (float(l0), [p.detach().clone() for p in prm])
    history = [float(l0)]

    def remember(v: float) -> None:
        nonlocal best
        if math.isfinite(v) and v < best[0]:
            best = (v, [p.detach().clone() for p in prm])

    def out_of_time() -> bool:
        return time.perf_counter() - t0 > max_seconds

    # fractions are clamped to <= 1 in the model, where their gradient vanishes: project the
    # raw log value back onto <= 0 after every step so they cannot get stuck above 1
    frac = [_raw(twin, n) for n in subset if n in FRACTION_FIELDS and TwinParams.kind(n) == "log"]

    def project() -> None:
        with torch.no_grad():
            for p in frac:
                p.clamp_(max=0.0)

    n_adam = 0
    if prm:
        opt = torch.optim.Adam(prm, lr=adam_lr)
        for _ in range(adam_iters):
            if out_of_time():
                break
            opt.zero_grad()
            loss, _ = objective()
            if not torch.isfinite(loss):
                break
            # the loss belongs to the parameters *before* this step: remember those
            v = float(loss.detach())
            history.append(v)
            remember(v)
            loss.backward()
            opt.step()
            project()
            n_adam += 1
        if n_adam > 0 and not out_of_time():
            # score the parameters of the last step too (otherwise never evaluated)
            with torch.no_grad():
                v = float(objective()[0])
            history.append(v)
            remember(v)
        # restart L-BFGS from the best Adam point
        with torch.no_grad():
            for p, b in zip(prm, best[1], strict=True):
                p.copy_(b)
    n_lbfgs = 0
    if prm and lbfgs_iters > 0 and not out_of_time():
        lb = torch.optim.LBFGS(prm, lr=1.0, max_iter=10, history_size=20,
                               line_search_fn="strong_wolfe")

        def closure() -> Tensor:
            lb.zero_grad()
            loss, _ = objective()
            if torch.isfinite(loss):
                loss.backward()
            return loss

        while n_lbfgs < lbfgs_iters and not out_of_time():
            lb.step(closure)
            project()
            n_lbfgs += 10
            with torch.no_grad():
                v = float(objective()[0])
            history.append(v)
            if not math.isfinite(v):
                break
            remember(v)
    with torch.no_grad():
        for p, b in zip(prm, best[1], strict=True):
            p.copy_(b)
    params = _physical_params(twin)
    twin.set_params(params)
    for n, p in [*twin.log_params.items(), *twin.lin_params.items()]:
        p.requires_grad_(old_flags[n])
    with torch.no_grad():
        l1, terms1 = objective()
    return CalibrationResult(
        params=params,
        twin_version=twin.version(),
        subset=subset,
        loss_before=float(l0),
        loss_after=float(l1),
        terms_before=terms0,
        terms_after=terms1,
        n_windows=batch.n_windows,
        n_steps=batch.n_steps,
        adam_iters=n_adam,
        lbfgs_iters=n_lbfgs,
        seconds=time.perf_counter() - t0,
        history=history,
    )


def calibrate_window(
    twin: TwinModel,
    telemetry_frame: pd.DataFrame,
    params_subset: Sequence[str] | None = None,
    max_seconds: float = 60.0,
    *,
    quality: pd.DataFrame | None = None,
    ctx: np.ndarray | None = None,
    window_steps: int = WINDOW_STEPS,
    weights: Mapping[str, float] | None = None,
    base_load: str = "measured",
    adam_iters: int = 150,
    lbfgs_iters: int = 40,
) -> CalibrationResult:
    """Refit a parameter subset of ``twin`` (in place, warm start) on a telemetry window.

    The entry point for online recalibration (module INT-a): ``telemetry_frame`` is e.g. the
    last 24-48 h of validated telemetry (``TelemetryStore.to_frame`` layout, consecutive
    15-minute rows; a leading reset row is optional, the first row then only provides the
    starting state). Returns the new parameters and twin version; ``max_seconds`` bounds the
    optimisation wall time (window building adds well under a second per day of data).
    """
    batch = window_batch(telemetry_frame, twin.spec, window_steps, quality=quality, ctx=ctx,
                         base_load=base_load)
    return fit_params(twin, batch, params_subset, max_seconds=max_seconds,
                      adam_iters=adam_iters, lbfgs_iters=lbfgs_iters, weights=weights)


# ---- evaluation -------------------------------------------------------------------------------
def predict_frame(twin: TwinModel, batch: WindowBatch) -> pd.DataFrame:
    """Per frame row: measured and predicted signals (``meas_<s>``, ``pred_<s>``; NaN where a
    row is not predicted), indexed by step-start time."""
    with torch.no_grad():
        pred = {k: v.cpu().numpy() for k, v in predict_windows(twin, batch).items()}
    n = len(batch.starts)
    data: dict[str, np.ndarray] = {}
    r, m = batch.rows[batch.mask], batch.mask
    for s in SIGNALS:
        p = np.full(n, np.nan)
        p[r] = pred[s][m]
        meas = np.full(n, np.nan)
        meas[r] = batch.targets[s][r]
        data[f"meas_{s}"] = meas
        data[f"pred_{s}"] = p
    return pd.DataFrame(data, index=batch.starts)


def ashrae_hourly(
    meas: np.ndarray, pred: np.ndarray, starts: pd.DatetimeIndex, steps_per_hour: int,
    n_params: int = 1,
    mean_floor: float = ASHRAE_MEAN_FLOOR,
) -> dict[str, float]:
    """ASHRAE Guideline 14 hourly CV(RMSE) and NMBE (percent) plus RMSE / MAE (signal units).

    Steps are averaged per clock hour of their start time; hours with fewer than
    ``steps_per_hour`` valid steps are dropped. CV(RMSE) and NMBE are NaN when
    ``|mean measured| < mean_floor`` (signal units, default 1 kW); RMSE and MAE stay defined.
    """
    df = pd.DataFrame({"m": meas, "p": pred}, index=starts).dropna()
    g = df.groupby(df.index.floor("h"))
    cnt = g.size()
    h = g.mean()[cnt >= steps_per_hour]
    n = len(h)
    if n <= n_params:
        return {"n_hours": n, "cv_rmse_pct": math.nan, "nmbe_pct": math.nan,
                "rmse": math.nan, "mae": math.nan, "mean_measured": math.nan}
    e = (h["m"] - h["p"]).to_numpy()
    mean_m = float(h["m"].mean())
    rmse_dof = math.sqrt(float((e * e).sum()) / (n - n_params))
    # CV and NMBE are relative to the mean: undefined (NaN, so `ashrae_pass` fails) when the
    # measured mean is ~0, e.g. chiller power over a window with every chiller off
    defined = abs(mean_m) >= mean_floor
    return {
        "n_hours": n,
        "cv_rmse_pct": 100.0 * rmse_dof / mean_m if defined else math.nan,
        "nmbe_pct": 100.0 * float(e.sum()) / ((n - n_params) * mean_m) if defined else math.nan,
        "rmse": math.sqrt(float((e * e).mean())),
        "mae": float(np.abs(e).mean()),
        "mean_measured": mean_m,
    }


def soc_mae(meas: np.ndarray, pred: np.ndarray) -> float:
    """Mean absolute SOC error (fraction) over rows where both are finite."""
    ok = np.isfinite(meas) & np.isfinite(pred)
    return float(np.abs(meas[ok] - pred[ok]).mean()) if ok.any() else math.nan


def evaluate(
    twin: TwinModel,
    frame: pd.DataFrame,
    *,
    window_steps: int = WINDOW_STEPS,
    quality: pd.DataFrame | None = None,
    ctx: np.ndarray | None = None,
    base_load: str = "measured",
    actions: str = "applied",
    context: str = "measured",
) -> dict[str, Any]:
    """Held-out metrics of ``twin`` on a telemetry frame (see the module docstring).

    ``actions``: ``"applied"`` (the ``applied_*`` echoes; oracle inputs, an upper bound on
    accuracy) or ``"commanded"`` (the ``cmd_*`` plan of `generate_dataset`). ``context``:
    ``"measured"`` (`context_from_telemetry`) or ``"forecast"`` (the ``fc_*`` planner context);
    an explicit ``ctx`` overrides both. The power metrics come from windows of
    ``window_steps``; pass ``spec.time.horizon_steps`` for open loop over each whole day.

    Returns ``{"grid": {...}, "chiller": {...}, "q_load": {...}, "tes_soc_mae_resync",
    "bat_soc_mae_resync", "tes_soc_mae_open_loop_day", "bat_soc_mae_open_loop_day",
    "ashrae_pass", "window_steps", "n_steps", "actions", "context"}``.
    """
    spec = twin.spec
    states = estimate_states(frame, spec, quality)
    if actions == "applied":
        u = None
    elif actions == "commanded":
        u = commanded_from_dataset(frame, spec)
    else:
        raise ValueError(f"actions must be 'applied' or 'commanded', got {actions!r}")
    if context not in ("measured", "forecast"):
        raise ValueError(f"context must be 'measured' or 'forecast', got {context!r}")
    ctx_label = context if ctx is None else "explicit"
    if ctx is None and context == "forecast":
        ctx = forecast_context_from_dataset(frame)
    kw = {"quality": quality, "ctx": ctx, "base_load": base_load, "states": states, "u": u}
    b_rs = window_batch(frame, spec, window_steps, **kw)
    b_day = window_batch(frame, spec, spec.time.horizon_steps, **kw)
    pf = predict_frame(twin, b_rs)
    pd_day = predict_frame(twin, b_day)
    sph = max(round(60 / spec.time.step_minutes), 1)
    out: dict[str, Any] = {}
    for key, s in (("grid", "p_grid_kw"), ("chiller", "p_chiller_kw"), ("q_load", "q_load_kw")):
        out[key] = ashrae_hourly(pf[f"meas_{s}"].to_numpy(), pf[f"pred_{s}"].to_numpy(),
                                 pf.index, sph)
    for s in SOC_SIGNALS:
        out[f"{s}_mae_resync"] = soc_mae(pf[f"meas_{s}"].to_numpy(), pf[f"pred_{s}"].to_numpy())
        out[f"{s}_mae_open_loop_day"] = soc_mae(pd_day[f"meas_{s}"].to_numpy(),
                                                pd_day[f"pred_{s}"].to_numpy())
    out["ashrae_pass"] = bool(all(
        abs(out[k]["cv_rmse_pct"]) <= ASHRAE_CVRMSE_MAX_PCT
        and abs(out[k]["nmbe_pct"]) <= ASHRAE_NMBE_MAX_PCT for k in ("grid", "chiller")))
    out["window_steps"] = int(b_rs.window_steps)
    out["n_steps"] = b_rs.n_steps
    out["actions"] = actions
    out["context"] = ctx_label
    return out


def evaluate_modes(
    twin: TwinModel,
    frame: pd.DataFrame,
    modes: Sequence[str] | None = None,
    *,
    window_steps: int = WINDOW_STEPS,
) -> dict[str, dict[str, Any]]:
    """`evaluate` in each mode of `EVAL_MODES` (default all; commanded modes need a
    `generate_dataset` frame).

    ``applied_resync`` feeds the realised action echoes and measured exogenous inputs with a
    4 h state re-sync: the power outputs of the twin do not depend on its state, so this is an
    upper bound on accuracy, not evidence that the twin predicts plant response. The
    ``commanded_*`` modes feed the controller's plan (before staging, interlocks and run
    realisation) and simulate each day open loop from the 00:00 estimate, with measured or
    forecast weather / base load / PV; ``commanded_forecast_open_loop_day`` is how the
    optimiser uses the twin.
    """
    names = list(EVAL_MODES) if modes is None else list(modes)
    out: dict[str, dict[str, Any]] = {}
    for name in names:
        acts, ctx_src, win = EVAL_MODES[name]
        k = window_steps if win == "resync" else twin.spec.time.horizon_steps
        out[name] = evaluate(twin, frame, window_steps=k, actions=acts, context=ctx_src)
    return out


G14_SIGNALS: tuple[str, ...] = ("grid", "chiller")


def g14_margins(nominal: Mapping[str, Any], calibrated: Mapping[str, Any]) -> dict[str, Any]:
    """G14 margins of a nominal vs a calibrated twin, from two `evaluate` results.

    Per signal of `G14_SIGNALS`: CV(RMSE) and NMBE of both twins (percent), their headroom to
    the limits (``limit - value``, percentage points; negative = breached) and the bias
    reduction ``|NMBE_nominal| - |NMBE_calibrated|`` (percentage points). Report these rather
    than the pass / fail flip alone: a flip whose nominal NMBE sits a fraction of a point above
    the 10 % limit depends on the fault size and on G14's (n - 1) denominator.
    """
    out: dict[str, Any] = {}
    for sig in G14_SIGNALS:
        n, c = nominal[sig], calibrated[sig]
        out[sig] = {
            "cv_rmse_pct": {"nominal": n["cv_rmse_pct"], "calibrated": c["cv_rmse_pct"]},
            "nmbe_pct": {"nominal": n["nmbe_pct"], "calibrated": c["nmbe_pct"]},
            "cv_headroom_pp": {"nominal": ASHRAE_CVRMSE_MAX_PCT - n["cv_rmse_pct"],
                               "calibrated": ASHRAE_CVRMSE_MAX_PCT - c["cv_rmse_pct"]},
            "nmbe_headroom_pp": {"nominal": ASHRAE_NMBE_MAX_PCT - abs(n["nmbe_pct"]),
                                 "calibrated": ASHRAE_NMBE_MAX_PCT - abs(c["nmbe_pct"])},
            "bias_reduction_pp": abs(n["nmbe_pct"]) - abs(c["nmbe_pct"]),
        }
    out["ashrae_pass"] = {"nominal": bool(nominal["ashrae_pass"]),
                          "calibrated": bool(calibrated["ashrae_pass"])}
    return out


def calibrate(
    spec: PlantSpec,
    train: pd.DataFrame,
    *,
    params: TwinParams | None = None,
    params_subset: Sequence[str] | None = None,
    window_steps: int = WINDOW_STEPS,
    max_seconds: float = 600.0,
    adam_iters: int = 300,
    lbfgs_iters: int = 100,
    weights: Mapping[str, float] | None = None,
) -> tuple[TwinModel, CalibrationResult]:
    """Offline calibration from (nominal) ``params`` on a training telemetry frame."""
    twin = TwinModel(spec, params)
    batch = window_batch(train, spec, window_steps)
    res = fit_params(twin, batch, params_subset, max_seconds=max_seconds,
                     adam_iters=adam_iters, lbfgs_iters=lbfgs_iters, weights=weights)
    return twin, res


def dataset_days(frame: pd.DataFrame) -> list[str]:
    """Local dates (ISO) of the step rows of a telemetry frame."""
    t = frame["t"].to_numpy()
    idx = pd.DatetimeIndex(frame.index)[t >= 0] - pd.Timedelta(minutes=1)
    return sorted({str(d.date()) for d in idx})


__all__ = [
    "DEFAULT_SUBSET",
    "EVAL_MODES",
    "G14_SIGNALS",
    "NON_IDENTIFIABLE",
    "TEST_BLOCKS",
    "TRAIN_BLOCKS",
    "WINDOW_STEPS",
    "CalibrationResult",
    "PerturbConfig",
    "WindowBatch",
    "ashrae_hourly",
    "calibrate",
    "calibrate_window",
    "command_overrides",
    "commanded_from_dataset",
    "context_from_telemetry",
    "dataset_days",
    "evaluate",
    "evaluate_modes",
    "fit_params",
    "forecast_context_from_dataset",
    "g14_margins",
    "generate_dataset",
    "load_weather_2025",
    "perturb_plan",
    "predict_frame",
    "predict_windows",
    "window_batch",
    "window_loss",
]
