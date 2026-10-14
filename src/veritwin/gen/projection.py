"""Deterministic structural projection of sampled plans (applied after denoising).

The diffusion model produces continuous trajectories that are close to the expert's, but the
plant's feasible set has hard, partly discrete structure the raw samples miss by small amounts:
machines running outside their allowed windows, chiller output inside the forbidden
(0, min_plr x unit capacity) band, ramp violations, the tank or battery driven past its SOC
limits, warm supply water while the tank charges, and production quotas a few percent short.
`project_plans` fixes these with a single forward pass over the free (not known) steps using
the nominal spec physics (the same simplified model as `conditioning.nominal_states`) plus
safety margins; known / executed entries are never changed. It is a heuristic projection, not
a guarantee: the twin (with calibrated parameters) still has the final word, and bounded repair
handles what remains.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from veritwin.schema import ACTIONS, CONTEXT, MACHINE_IDS, STATES
from veritwin.spec import PlantSpec

A = {n: i for i, n in enumerate(ACTIONS)}
C = {n: i for i, n in enumerate(CONTEXT)}
X = {n: i for i, n in enumerate(STATES)}
RUN = [A[f"run_{m}"] for m in MACHINE_IDS]
PROD = [X[f"prod_{m}"] for m in MACHINE_IDS]

SOC_MARGIN = 0.03        # SOC headroom kept from the tank and battery limits
QUOTA_MARGIN = 0.02      # produce this share above the quota
T_CHWS_MARGIN_K = 0.3    # supply-temperature headroom while the tank charges
RAMP_MARGIN = 0.97       # use this share of the chiller ramp limit
PLR_MARGIN = 1.25        # above the band edge (a unit's available capacity can exceed rated)
CHARGE_BUFFER_KW = 40.0  # treat the tank as charging when the nominal q_tes exceeds -this


def _fix_quotas(u, free, allowed, quota, deadline, x_start, rate, dt, start_step):
    """Raise run fractions on free allowed steps before each deadline until quotas are met."""
    _n, t_len, _ = u.shape
    steps = np.arange(t_len)
    for k, ri in enumerate(RUN):
        d = int(min(max(deadline[k], 1), t_len))
        target = quota[k] * (1.0 + QUOTA_MARGIN)
        before = steps < d
        counted = (steps >= start_step) & before
        for _ in range(4):
            prod = x_start[:, PROD[k]] + rate[k] * dt * (
                np.clip(u[:, :, ri], 0.0, 1.0) * counted[None, :]
            ).sum(axis=1)
            short = target - prod                                       # [N] units
            if not np.any(short > 1e-9):
                break
            can = free & allowed[k] & before                            # [T]
            head = np.where(can[None, :], 1.0 - u[:, :, ri], 0.0)       # [N, T]
            tot = head.sum(axis=1)
            frac = np.clip(np.where(tot > 0, short / (rate[k] * dt * np.maximum(tot, 1e-9)), 0.0),
                           0.0, 1.0)
            u[:, :, ri] = np.where(
                (short > 0)[:, None], u[:, :, ri] + frac[:, None] * head, u[:, :, ri]
            )
    return u


def project_plans(
    u: ArrayLike,
    keep: ArrayLike,
    x_start: ArrayLike,
    ctx: ArrayLike,
    allowed: ArrayLike,
    quota: ArrayLike,
    deadline: ArrayLike,
    start_step: int,
    spec: PlantSpec,
) -> NDArray[np.float64]:
    """Project plans u [N, T, D_U] (physical) onto the plant's structural constraints.

    keep [T, D_U] bool marks known entries (left untouched); x_start [D_X] is the state at
    `start_step`; ctx [T, D_C]; allowed [3, T]; quota [3]; deadline [3] (state index).
    Steps before `start_step` are never modified.
    """
    u = np.array(u, dtype=np.float64, copy=True)
    keep = np.asarray(keep, dtype=bool)
    ctx = np.asarray(ctx, dtype=np.float64)
    allowed = np.asarray(allowed, dtype=bool)
    quota = np.asarray(quota, dtype=np.float64)
    deadline = np.asarray(deadline)
    n, t_len, _ = u.shape
    x0 = np.broadcast_to(np.asarray(x_start, dtype=np.float64), (n, len(STATES))).copy()
    ch, st, bat = spec.chillers, spec.storage, spec.battery
    dt = spec.time.dt_h
    p_run = np.array([m.p_run_kw for m in spec.machines])
    p_idle = np.array([m.p_idle_kw for m in spec.machines])
    heat = np.array([m.heat_to_chw_frac for m in spec.machines])
    rate = np.array([m.units_per_hour for m in spec.machines])
    steps = np.arange(t_len)
    active = steps >= start_step
    free = ~keep & active[:, None]                                       # [T, D_U]

    # machines: windows (hard zeros), then quotas on the free allowed steps
    for k, ri in enumerate(RUN):
        f = free[:, ri]
        u[:, f, ri] = np.clip(u[:, f, ri], 0.0, 1.0) * allowed[k, f]
    run_free = free[:, RUN].all(axis=1)
    u = _fix_quotas(u, run_free, allowed, quota, deadline, x0, rate, dt, start_step)
    for k, ri in enumerate(RUN):
        f = free[:, ri]
        u[:, f, ri] = np.clip(u[:, f, ri], 0.0, 1.0) * allowed[k, f]

    q_min = PLR_MARGIN * ch.min_plr * ch.capacity_kw_th
    ramp = RAMP_MARGIN * ch.ramp_kw_th_per_step
    q_max = ch.total_capacity_kw_th
    d_t = st.t_discharged_c - st.t_charged_c
    soc_lo, soc_hi = st.soc_min + SOC_MARGIN, st.soc_max - SOC_MARGIN
    b_lo, b_hi = bat.soc_min + SOC_MARGIN, bat.soc_max - SOC_MARGIN
    soc = x0[:, X["tes_soc"]].copy()
    bsoc = x0[:, X["bat_soc"]].copy()
    q_prev = x0[:, X["q_ch_prev_kw"]].copy()
    iq, it, ib = A["q_ch_kw"], A["t_chws_c"], A["p_bat_kw"]
    for t in range(start_step, t_len):
        run = np.clip(u[:, t, RUN], 0.0, 1.0)
        p_mach = p_idle + (p_run - p_idle) * run
        load = ctx[t, C["space_cooling_kw"]] + (heat * p_mach).sum(axis=1)
        t_tank = st.t_discharged_c - soc * d_t
        gain = st.ua_w_per_k * (ctx[t, C["t_out_c"]] - t_tank) / 1000.0
        q = np.clip(u[:, t, iq], 0.0, q_max)
        if free[t, iq]:
            # min-PLR band: snap to off or to the band edge
            q = np.where(q < 0.5 * q_min, 0.0, np.maximum(q, q_min))
            # tank SOC window and charge / discharge rate limits
            lo = np.maximum(load + gain + (soc_lo - soc) * st.capacity_kwh_th / dt,
                            load + gain - 0.95 * st.max_discharge_kw_th)
            hi = np.minimum(load + gain + (soc_hi - soc) * st.capacity_kwh_th / dt,
                            load + gain + 0.95 * st.max_charge_kw_th)
            q = np.clip(q, np.maximum(lo, 0.0), np.maximum(hi, 0.0))
            # ramp limit (wins over the tank window; repair handles the rest)
            q = np.clip(q, q_prev - ramp, q_prev + ramp)
            q = np.clip(q, 0.0, q_max)
            band = (q > 1.0) & (q < q_min)
            up_ok = q_min <= q_prev + ramp
            q = np.where(band & up_ok, q_min, np.where(band, 0.0, q))
            u[:, t, iq] = q
        q_tes = np.clip(q - load - gain, -st.max_discharge_kw_th, st.max_charge_kw_th)
        soc_next = np.clip(soc + q_tes * dt / st.capacity_kwh_th, 0.0, 1.0)
        if free[t, it]:
            tc = u[:, t, it]
            charging = q_tes > -CHARGE_BUFFER_KW
            q_hi = np.minimum(q_tes + CHARGE_BUFFER_KW, st.max_charge_kw_th)
            soc_hi_est = np.clip(soc + q_hi * dt / st.capacity_kwh_th, 0.0, 1.0)
            t_soc = st.t_discharged_c - soc_hi_est * d_t
            t_rate = st.t_discharged_c - q_hi * d_t / (1.2 * st.max_charge_kw_th)
            t_lim = np.minimum(t_soc, t_rate) - T_CHWS_MARGIN_K
            tc = np.where(charging, np.minimum(tc, t_lim), tc)
            u[:, t, it] = np.clip(tc, ch.t_chws_min_c, ch.t_chws_max_c)
        if free[t, ib]:
            pb = np.clip(u[:, t, ib], -bat.p_max_kw, bat.p_max_kw)
            p_ch_max = (b_hi - bsoc) * bat.capacity_kwh / (dt * bat.eff_charge)
            p_dis_max = (bsoc - b_lo) * bat.capacity_kwh * bat.eff_discharge / dt
            pb = np.clip(pb, -np.maximum(p_dis_max, 0.0), np.maximum(p_ch_max, 0.0))
            u[:, t, ib] = pb
        pb = u[:, t, ib]
        d_e = bat.eff_charge * np.maximum(pb, 0.0) - np.maximum(-pb, 0.0) / bat.eff_discharge
        bsoc = np.clip(bsoc + d_e * dt / bat.capacity_kwh, 0.0, 1.0)
        soc = soc_next
        q_prev = u[:, t, iq]
    return u
