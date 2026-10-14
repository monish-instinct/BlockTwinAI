"""Hand-made and random action plans for the twin tests."""

from __future__ import annotations

import numpy as np

from veritwin.schema import D_U, A, C
from veritwin.spec import PlantSpec
from veritwin.twin.params import TwinParams


def feasible_plan(spec: PlantSpec, ctx: np.ndarray) -> np.ndarray:
    """Hand-made plan [T, D_U] the nominal twin rates feasible.

    m1 runs 00:00-16:00 (960 units vs 900), m2 06:00-19:00 (325 vs 300), m3 06:00-17:00
    (440 vs 400); chillers follow the predicted cooling load (+5 kW_th to offset standby gain,
    at least 130 kW_th so no unit sits in the min-PLR band); t_chws 7 degC; battery idle.
    """
    p = TwinParams.from_spec(spec)
    T = ctx.shape[0]
    u = np.zeros((T, D_U))
    u[:, A["t_chws_c"]] = 7.0
    u[0:64, A["run_m1"]] = 1.0
    u[24:76, A["run_m2"]] = 1.0
    u[24:68, A["run_m3"]] = 1.0
    p_run, p_idle, heat = (np.array(p.machine(k)) for k in ("p_run", "p_idle", "heat_frac"))
    run = u[:, [A["run_m1"], A["run_m2"], A["run_m3"]]]
    q_load = ctx[:, C["space_cooling_kw"]] + ((p_idle + (p_run - p_idle) * run) * heat).sum(1)
    u[:, A["q_ch_kw"]] = np.maximum(q_load + 5.0, 130.0)
    return u


def random_plans(spec: PlantSpec, n: int, seed: int, T: int = 96) -> np.ndarray:
    """Random plans [n, T, D_U] inside the action bounds (mostly infeasible; for numerics)."""
    rng = np.random.default_rng(seed)
    ch, bat = spec.chillers, spec.battery
    u = np.zeros((n, T, D_U))
    u[..., A["q_ch_kw"]] = rng.uniform(0.0, ch.total_capacity_kw_th, (n, T))
    u[..., A["t_chws_c"]] = rng.uniform(ch.t_chws_min_c, ch.t_chws_max_c, (n, T))
    u[..., A["p_bat_kw"]] = rng.uniform(-bat.p_max_kw, bat.p_max_kw, (n, T))
    for a in ("run_m1", "run_m2", "run_m3"):
        u[..., A[a]] = rng.uniform(0.0, 1.0, (n, T))
    return u
