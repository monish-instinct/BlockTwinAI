"""Conditioning inputs for the trajectory generator.

`build_condition(day, x0, start_step, spec)` returns
- `seq` [T, D_SEQ] float32, one row per 15-minute step, features `SEQ_FEATURES`:
  the 10 CONTEXT columns normalised to roughly [-1, 1] (`normalize_context`), sin/cos of the
  hour, the 3 machine allowed masks (0/1), 3 deadline indicators (1 while t < deadline_step, i.e.
  the steps that still count towards the quota) and a known-prefix flag (1 for t < start_step);
- `glob` [D_GLOB] float32, features `GLOB_FEATURES`: the state x at `start_step` normalised
  (`normalize_state`), the remaining quota per machine as a fraction of the spec quota, the run
  fraction still required per machine to meet it in the allowed steps before the deadline
  (clipped to [0, 2]), the day's quota relative to the spec quota, and start_step / T.

`x0` is the plant state at `start_step` (for start_step = 0, the state at 00:00), in the
`veritwin.schema.STATES` layout and units. All functions also have batched array forms for
training on the expert dataset (`build_condition_batch`), whose arrays follow the GEN-b dataset
layout: ctx [M, T, D_C], allowed [M, 3, T], quota [M, 3], deadline [M, 3], x0 [M, D_X].

`nominal_states` is a light numpy propagation of the state under a plan with nominal spec
parameters. It is only used to estimate the state at a random training start step when the
dataset holds no simulated states; the planner always conditions on the measured state.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from veritwin.schema import (
    CONTEXT,
    D_C,
    D_X,
    MACHINE_IDS,
    PROD_STATES,
    STATES,
    A,
    C,
    DayContext,
    X,
)
from veritwin.spec import PlantSpec

N_MACHINES = len(MACHINE_IDS)

SEQ_FEATURES: tuple[str, ...] = (
    *(f"ctx_{c}" for c in CONTEXT),
    "hour_sin",
    "hour_cos",
    *(f"allowed_{m}" for m in MACHINE_IDS),
    *(f"before_deadline_{m}" for m in MACHINE_IDS),
    "known_prefix",
)
D_SEQ = len(SEQ_FEATURES)

GLOB_FEATURES: tuple[str, ...] = (
    *(f"x_{s}" for s in STATES),
    *(f"remaining_{m}" for m in MACHINE_IDS),
    *(f"required_run_{m}" for m in MACHINE_IDS),
    *(f"quota_ratio_{m}" for m in MACHINE_IDS),
    "start_frac",
)
D_GLOB = len(GLOB_FEATURES)

REQUIRED_RUN_CAP = 2.0  # cap on the required-run-fraction feature (infeasible quota -> 2)


# ---- context and state normalisation ----------------------------------------------------------
def _context_center_scale(spec: PlantSpec) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per-column (center, half-range) so that (value - center) / half-range is about [-1, 1].

    Weather columns use fixed tropical ranges (t_out 20-40 degC, RH 0-100 %, wet bulb 15-35 degC,
    GHI 0-1000 W/m2); plant-related columns are scaled by the spec.
    """
    center = np.zeros(D_C)
    scale = np.ones(D_C)
    base_peak = max(spec.base_load.day_kw, spec.base_load.night_kw)
    price0 = spec.tariff.energy_inr_per_kwh
    co2 = spec.emissions.grid_kg_co2_per_kwh
    one_chiller = spec.chillers.capacity_kw_th
    table = {
        "t_out_c": (30.0, 10.0),
        "rh_pct": (50.0, 50.0),
        "t_wb_c": (25.0, 10.0),
        "ghi_wm2": (500.0, 500.0),
        "pv_avail_kw": (0.5 * spec.pv.capacity_kwp, 0.5 * spec.pv.capacity_kwp),
        "base_load_kw": (0.5 * base_peak, 0.5 * base_peak),
        "space_cooling_kw": (0.5 * one_chiller, 0.5 * one_chiller),
        "price_inr_per_kwh": (price0, 0.25 * price0),
        "co2_kg_per_kwh": (co2, 0.25 * co2),
        "hour": (12.0, 12.0),
    }
    for name, (c, s) in table.items():
        center[C[name]] = c
        scale[C[name]] = s
    return center, scale


def normalize_context(ctx: ArrayLike, spec: PlantSpec) -> NDArray[np.float64]:
    """CONTEXT columns [..., D_C] (physical units) -> normalised [..., D_C]."""
    ctx = np.asarray(ctx, dtype=np.float64)
    if ctx.shape[-1] != D_C:
        raise ValueError(f"context last axis must be D_C={D_C}, got {ctx.shape}")
    center, scale = _context_center_scale(spec)
    return (ctx - center) / scale


def normalize_state(x: ArrayLike, spec: PlantSpec) -> NDArray[np.float64]:
    """State [..., D_X] -> normalised [..., D_X].

    SOCs map 0..1 -> -1..1, production counts are divided by the spec daily quota, the previous
    chiller output by the total chiller capacity (-> -1..1) and the running grid peak by the
    import limit (-> -1..1).
    """
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] != D_X:
        raise ValueError(f"state last axis must be D_X={D_X}, got {x.shape}")
    z = np.empty_like(x)
    z[..., X["tes_soc"]] = 2.0 * x[..., X["tes_soc"]] - 1.0
    z[..., X["bat_soc"]] = 2.0 * x[..., X["bat_soc"]] - 1.0
    for m, s in zip(spec.machines, PROD_STATES, strict=True):
        z[..., X[s]] = x[..., X[s]] / m.daily_quota_units
    q_tot = spec.chillers.total_capacity_kw_th
    z[..., X["q_ch_prev_kw"]] = 2.0 * x[..., X["q_ch_prev_kw"]] / q_tot - 1.0
    z[..., X["peak_grid_kw"]] = 2.0 * x[..., X["peak_grid_kw"]] / spec.grid.import_limit_kw - 1.0
    return z


# ---- DayContext <-> arrays ---------------------------------------------------------------------
def day_arrays(
    day: DayContext,
) -> tuple[NDArray[np.bool_], NDArray[np.float64], NDArray[np.int64]]:
    """Per-machine arrays of a day in `MACHINE_IDS` order.

    Returns allowed [3, T] bool, quota [3] units and deadline [3] steps.
    """
    allowed = np.stack([np.asarray(day.allowed_steps[m], dtype=bool) for m in MACHINE_IDS])
    quota = np.array([float(day.quotas[m]) for m in MACHINE_IDS])
    deadline = np.array([int(day.deadline_step[m]) for m in MACHINE_IDS], dtype=np.int64)
    return allowed, quota, deadline


def day_context_from_arrays(
    spec: PlantSpec,
    ctx: ArrayLike,
    allowed: ArrayLike,
    quota: ArrayLike,
    deadline: ArrayLike,
    date: str | pd.Timestamp,
    *,
    seed: int = 0,
) -> DayContext:
    """Rebuild a perfect-information `DayContext` (frame is actual) from dataset arrays.

    ctx [T, D_C] physical CONTEXT columns, allowed [3, T] bool, quota [3] units,
    deadline [3] steps, `date` the local calendar day.
    """
    ctx = np.asarray(ctx, dtype=np.float64)
    allowed = np.asarray(allowed, dtype=bool)
    quota = np.asarray(quota, dtype=np.float64)
    deadline = np.asarray(deadline)
    start = pd.Timestamp(date)
    start = start.tz_localize(spec.site.timezone) if start.tz is None else start.tz_convert(
        spec.site.timezone
    )
    start = start.normalize()
    idx = pd.date_range(
        start, periods=ctx.shape[0], freq=pd.Timedelta(minutes=spec.time.step_minutes),
        name="timestamp",
    )
    frame = pd.DataFrame(ctx, index=idx, columns=list(CONTEXT))
    return DayContext(
        date=start,
        frame=frame,
        actual=frame,
        quotas={m: float(quota[i]) for i, m in enumerate(MACHINE_IDS)},
        deadline_step={m: int(deadline[i]) for i, m in enumerate(MACHINE_IDS)},
        allowed_steps={m: allowed[i].copy() for i, m in enumerate(MACHINE_IDS)},
        seed=int(seed),
    )


# ---- nominal state propagation (training-time estimate of x at a start step) ------------------
def nominal_states(
    u: ArrayLike, x0: ArrayLike, ctx: ArrayLike, spec: PlantSpec
) -> NDArray[np.float64]:
    """Propagate the state under plans with nominal spec parameters.

    u [M, T, D_U] physical actions, x0 [M, D_X] state at 00:00, ctx [M, T, D_C] context.
    Returns states [M, T + 1, D_X] where states[:, t] is the state before step t.

    Simplified physics (dt = spec.time.dt_h): machine power p_idle + (p_run - p_idle) * run,
    units rate * run * dt, cooling load = space cooling + heat_frac * machine power (kW_th), tank
    standby gain ua * (t_out - t_tank_mean) / 1000 kW_th, tank SOC += (q_ch - load - gain) dt / cap,
    battery SOC with charge/discharge efficiencies, chiller power q_ch / ref_cop plus aux power per
    running chiller, grid = max(site load - PV, 0); SOCs clipped to [0, 1].
    """
    u = np.asarray(u, dtype=np.float64)
    x0 = np.asarray(x0, dtype=np.float64)
    ctx = np.asarray(ctx, dtype=np.float64)
    m_, t_ = u.shape[0], u.shape[1]
    dt = spec.time.dt_h
    ch, st, bat = spec.chillers, spec.storage, spec.battery
    p_run = np.array([m.p_run_kw for m in spec.machines])
    p_idle = np.array([m.p_idle_kw for m in spec.machines])
    heat = np.array([m.heat_to_chw_frac for m in spec.machines])
    rate = np.array([m.units_per_hour for m in spec.machines])
    run_idx = [A[f"run_{m}"] for m in MACHINE_IDS]
    prod_idx = [X[s] for s in PROD_STATES]

    states = np.empty((m_, t_ + 1, D_X))
    states[:, 0] = x0
    x = x0.copy()
    for t in range(t_):
        run = np.clip(u[:, t, run_idx], 0.0, 1.0)
        p_mach = p_idle + (p_run - p_idle) * run                      # kW [M, 3]
        load = ctx[:, t, C["space_cooling_kw"]] + (heat * p_mach).sum(axis=1)  # kW_th
        q_ch = np.clip(u[:, t, A["q_ch_kw"]], 0.0, ch.total_capacity_kw_th)
        t_tank = st.t_discharged_c - x[:, X["tes_soc"]] * (st.t_discharged_c - st.t_charged_c)
        gain = st.ua_w_per_k * (ctx[:, t, C["t_out_c"]] - t_tank) / 1000.0
        x[:, X["tes_soc"]] = np.clip(
            x[:, X["tes_soc"]] + (q_ch - load - gain) * dt / st.capacity_kwh_th, 0.0, 1.0
        )
        p_bat = np.clip(u[:, t, A["p_bat_kw"]], -bat.p_max_kw, bat.p_max_kw)
        d_e = bat.eff_charge * np.maximum(p_bat, 0.0) - np.maximum(-p_bat, 0.0) / bat.eff_discharge
        x[:, X["bat_soc"]] = np.clip(x[:, X["bat_soc"]] + d_e * dt / bat.capacity_kwh, 0.0, 1.0)
        x[:, prod_idx] += rate * run * dt
        x[:, X["q_ch_prev_kw"]] = q_ch
        n_on = np.ceil(q_ch / ch.capacity_kw_th - 1e-9)
        p_chiller = q_ch / ch.ref_cop + ch.aux_kw_per_chiller_on * n_on
        site = ctx[:, t, C["base_load_kw"]] + p_mach.sum(axis=1) + p_chiller + p_bat
        grid = np.maximum(site - ctx[:, t, C["pv_avail_kw"]], 0.0)
        x[:, X["peak_grid_kw"]] = np.maximum(x[:, X["peak_grid_kw"]], grid)
        states[:, t + 1] = x
    return states


# ---- condition builders ------------------------------------------------------------------------
def build_condition_batch(
    ctx: ArrayLike,
    allowed: ArrayLike,
    quota: ArrayLike,
    deadline: ArrayLike,
    x_start: ArrayLike,
    start_step: int | ArrayLike,
    spec: PlantSpec,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Batched conditioning: returns seq [M, T, D_SEQ] and glob [M, D_GLOB] (float32).

    ctx [M, T, D_C] physical context, allowed [M, 3, T] bool, quota [M, 3] units due,
    deadline [M, 3] steps, x_start [M, D_X] state at the start step, start_step int or [M].
    """
    ctx = np.asarray(ctx, dtype=np.float64)
    allowed = np.asarray(allowed, dtype=bool)
    quota = np.asarray(quota, dtype=np.float64)
    deadline = np.asarray(deadline, dtype=np.int64)
    x_start = np.asarray(x_start, dtype=np.float64)
    m_, t_ = ctx.shape[0], ctx.shape[1]
    s = np.broadcast_to(np.asarray(start_step, dtype=np.int64), (m_,))
    if np.any(s < 0) or np.any(s > t_):
        raise ValueError(f"start_step must be in [0, {t_}]")
    if allowed.shape != (m_, N_MACHINES, t_):
        raise ValueError(f"allowed must be [M, 3, T], got {allowed.shape}")

    steps = np.arange(t_)
    hours = ctx[..., C["hour"]]
    phase = 2.0 * np.pi * hours / 24.0
    before_deadline = steps[None, :, None] < deadline[:, None, :]          # [M, T, 3]
    known = (steps[None, :] < s[:, None])[..., None]                        # [M, T, 1]
    seq = np.concatenate(
        [
            normalize_context(ctx, spec),
            np.sin(phase)[..., None],
            np.cos(phase)[..., None],
            allowed.transpose(0, 2, 1).astype(np.float64),
            before_deadline.astype(np.float64),
            known.astype(np.float64),
        ],
        axis=-1,
    )

    spec_quota = np.array([m.daily_quota_units for m in spec.machines])
    rate = np.array([m.units_per_hour for m in spec.machines])
    prod = x_start[:, [X[p] for p in PROD_STATES]]
    remaining = np.maximum(quota - prod, 0.0)                               # units [M, 3]
    usable = allowed & (steps[None, None, :] >= s[:, None, None]) & (
        steps[None, None, :] < deadline[:, :, None]
    )
    capacity = rate * spec.time.dt_h * usable.sum(axis=2)                   # units [M, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        required = np.where(
            capacity > 0, remaining / np.where(capacity > 0, capacity, 1.0),
            np.where(remaining > 0, REQUIRED_RUN_CAP, 0.0),
        )
    glob = np.concatenate(
        [
            normalize_state(x_start, spec),
            remaining / spec_quota,
            np.clip(required, 0.0, REQUIRED_RUN_CAP),
            quota / spec_quota,
            (s / t_)[:, None],
        ],
        axis=-1,
    )
    return seq.astype(np.float32), glob.astype(np.float32)


def build_condition(
    day: DayContext,
    x0: ArrayLike,
    start_step: int,
    spec: PlantSpec,
    *,
    which: str = "frame",
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Conditioning for one day: seq [T, D_SEQ] and glob [D_GLOB] (float32).

    `x0` [D_X] is the state at `start_step`; `which` picks the planner's forecast ("frame",
    default) or the realised context ("actual").
    """
    allowed, quota, deadline = day_arrays(day)
    seq, glob = build_condition_batch(
        day.context_array(which)[None],
        allowed[None],
        quota[None],
        deadline[None],
        np.asarray(x0, dtype=np.float64).reshape(1, D_X),
        int(start_step),
        spec,
    )
    return seq[0], glob[0]
