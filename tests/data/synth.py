"""Synthetic telemetry for the data-acquisition tests: a plausible, smooth plant day."""

from __future__ import annotations

import numpy as np
import pandas as pd

from veritwin.schema import Measurement
from veritwin.spec import PlantSpec

DAY = pd.Timestamp("2025-05-01", tz="Asia/Kolkata")


def synth_measurement(
    spec: PlantSpec, t: int, rng: np.random.Generator | None = None, day: pd.Timestamp = DAY
) -> Measurement:
    """End-of-step measurement for step ``t`` of a smooth, physically consistent day.

    With ``rng`` the sensor noise of ``spec.faults.sensor_noise`` is added the way the emulator
    does (temperatures additive, powers multiplicative, SOC additive; RH and GHI noise-free).
    """
    dt_h = spec.time.dt_h
    h = (t + 1) * dt_h  # hour at the end of the step
    ch, st = spec.chillers, spec.storage
    noise = spec.faults.sensor_noise

    def tn(x: float) -> float:
        return float(x + (rng.normal(0.0, noise.temperature_c) if rng is not None else 0.0))

    def pn(x: float) -> float:
        return float(x * (1.0 + (rng.normal(0.0, noise.power_frac) if rng is not None else 0.0)))

    def sn(x: float) -> float:
        if rng is None:
            return float(x)
        return float(np.clip(x + rng.normal(0.0, noise.soc_abs), 0.0, 1.0))

    # weather
    t_out = 30.0 + 5.0 * np.sin(2 * np.pi * (h - 9.0) / 24.0)
    rh = float(np.clip(70.0 - 2.5 * (t_out - 30.0), 20.0, 100.0))
    t_wb = t_out - 6.0 + 0.05 * (rh - 60.0)
    ghi = max(0.0, 950.0 * np.sin(np.pi * (h - 6.0) / 12.0)) if 6.0 < h < 18.0 else 0.0

    # cooling plant and tank
    q_ch = 250.0 + 150.0 * np.sin(2 * np.pi * (h - 14.0) / 24.0)
    n_on = 2 if q_ch > ch.capacity_kw_th else 1
    on = tuple(1 if i < n_on else 0 for i in range(ch.count))
    p_ch = tuple(q_ch / n_on / ch.ref_cop if o else 0.0 for o in on)
    q_load = 220.0 + 60.0 * np.sin(2 * np.pi * (h - 15.0) / 24.0)
    q_tes = q_ch - q_load
    tes_soc = 0.55 + 0.25 * np.sin(2 * np.pi * h / 24.0)
    pos = (np.arange(st.nodes) + 0.5) / st.nodes
    nodes = st.t_charged_c + (st.t_discharged_c - st.t_charged_c) / (
        1.0 + np.exp(-(pos - tes_soc) / 0.05)
    )

    # battery and PV
    p_bat = 100.0 * np.sin(2 * np.pi * (h - 3.0) / 24.0)
    bat_soc = 0.5 - 0.15 * np.cos(2 * np.pi * (h - 3.0) / 24.0)
    pv = min(spec.pv.capacity_kwp * 0.85, ghi / 1000.0 * spec.pv.capacity_kwp * 0.85)

    # production: m1 runs all day, m2 and m3 inside their allowed hours
    runs, p_m, units, states = [], [], [], []
    for m in spec.machines:
        lo, hi = m.allowed_hours
        running = lo <= h - dt_h < hi
        runs.append(1.0 if running else 0.0)
        p_m.append(m.p_run_kw if running else m.p_idle_kw)
        run_hours = max(0.0, min(h, hi) - lo)
        units.append(m.units_per_hour * run_hours)
        states.append("run" if running else "idle")
    day_lo, day_hi = spec.base_load.day_hours
    p_base = spec.base_load.day_kw if day_lo <= h < day_hi else spec.base_load.night_kw
    p_aux = n_on * ch.aux_kw_per_chiller_on
    p_grid = max(0.0, p_base + sum(p_m) + sum(p_ch) + p_aux + p_bat - pv)

    return Measurement(
        t=t,
        timestamp=day + pd.Timedelta(minutes=spec.time.step_minutes * (t + 1)),
        applied=np.array([q_ch, ch.ref_t_chws_c, p_bat, *runs], dtype=np.float64),
        p_grid_kw=pn(p_grid),
        p_chillers_kw=tuple(pn(p) for p in p_ch),
        p_aux_kw=pn(p_aux),
        chillers_on=on,
        q_ch_kw=pn(q_ch),
        t_chws_c=tn(ch.ref_t_chws_c),
        t_chwr_c=tn(ch.ref_t_chws_c + 5.0 + 0.004 * q_load),
        q_load_kw=pn(q_load),
        q_unmet_kw=0.0,
        q_tes_kw=pn(q_tes),
        tes_soc=sn(tes_soc),
        tes_node_temps_c=tuple(tn(float(x)) for x in nodes),
        p_bat_kw=pn(p_bat),
        bat_soc=sn(bat_soc),
        p_pv_kw=pn(pv),
        p_pv_curtailed_kw=0.0,
        p_machines_kw=tuple(pn(p) for p in p_m),  # type: ignore[arg-type]
        units_produced=tuple(float(u) for u in units),  # type: ignore[arg-type]
        machine_state=tuple(states),  # type: ignore[arg-type]
        p_base_kw=pn(p_base),
        t_out_c=tn(float(t_out)),
        rh_pct=rh,
        t_wb_c=tn(float(t_wb)),
        ghi_wm2=float(ghi),
    )


def synth_day(spec: PlantSpec, seed: int | None = 0, n: int | None = None) -> list[Measurement]:
    """``n`` (default one day) consecutive noisy measurements."""
    rng = np.random.default_rng(seed) if seed is not None else None
    return [synth_measurement(spec, t, rng) for t in range(n or spec.time.horizon_steps)]


def assert_measurements_equal(a: Measurement, b: Measurement, *, nan_ok: bool = True) -> None:
    """Field-by-field equality (Measurement holds an ndarray, so == is not usable)."""
    for name in a.__dataclass_fields__:
        va, vb = getattr(a, name), getattr(b, name)
        if name == "applied":
            np.testing.assert_array_equal(va, vb)
        elif isinstance(va, float):
            assert (va == vb) or (nan_ok and np.isnan(va) and np.isnan(vb)), (name, va, vb)
        else:
            assert va == vb, (name, va, vb)
            assert type(va) is type(vb), (name, type(va), type(vb))
            if isinstance(va, tuple):
                assert [type(x) for x in va] == [type(x) for x in vb], name
