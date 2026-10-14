"""Plans, stub proposers and a step-counting twin for the track R tests (offline, no generator)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from veritwin.schema import D_U, A, C, DayContext
from veritwin.spec import PlantSpec
from veritwin.twin.model import RolloutResult, TwinModel
from veritwin.twin.params import TwinParams

OVER_DISCHARGE_STEPS = slice(40, 60)  # 10:00-15:00
OVER_DISCHARGE_KW = 200.0             # kW_th less chiller output -> ~1000 kWh_th from the tank


def base_plan(spec: PlantSpec, ctx: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rule-based-like plan [T, D_U] the nominal twin rates feasible.

    Machines run early at full rate until the quota (+ margin) is met; the chillers follow the
    predicted cooling load (+5 kW_th standby gain, at least 130 kW_th so no unit sits in the
    min-PLR band); t_chws 7 degC; battery idle.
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


def over_discharge(spec: PlantSpec, u: NDArray[np.float64],
                   steps: slice = OVER_DISCHARGE_STEPS,
                   kw: float = OVER_DISCHARGE_KW) -> NDArray[np.float64]:
    """Copy of ``u`` whose chillers under-produce by ``kw`` over ``steps`` (tank runs empty)."""
    v = u.copy()
    v[steps, A["q_ch_kw"]] -= kw
    v[:, A["q_ch_kw"]] = np.clip(v[:, A["q_ch_kw"]], 0.0, spec.chillers.total_capacity_kw_th)
    return v


class StubProposer:
    """Stand-in for the generator: known entries plus Gaussian noise elsewhere.

    ``inpaint`` keeps the entries where ``mask`` is True (and rows < start_step) and adds noise
    (``noise_frac`` x action range) to the others; ``propose`` perturbs the reference plan.
    Results are clipped to the action box by the caller.
    """

    def __init__(self, spec: PlantSpec, reference: NDArray[np.float64],
                 noise_frac: float = 0.05) -> None:
        from veritwin.repair.attribution import action_ranges

        self.ref = np.asarray(reference, dtype=np.float64)
        self.range = action_ranges(spec)
        self.noise_frac = float(noise_frac)
        self.calls: list[dict[str, Any]] = []

    def _noise(self, rng: np.random.Generator, n: int, T: int) -> NDArray[np.float64]:
        return rng.normal(0.0, self.noise_frac, (n, T, D_U)) * self.range[None, None, :]

    def inpaint(self, day: DayContext, x0: Any, u: Any, mask: Any, n: int, *,
                start_step: int = 0, seed: int = 0) -> NDArray[np.float64]:
        u = np.asarray(u, dtype=np.float64)
        keep = np.asarray(mask, dtype=bool).copy()
        keep[:start_step] = True
        rng = np.random.default_rng(seed)
        out = u[None] + self._noise(rng, n, u.shape[0])
        out[:, keep] = u[keep]
        self.calls.append({"kind": "inpaint", "n": n, "n_free": int((~keep).sum())})
        return out

    def propose(self, day: DayContext, x0: Any, n: int, *, start_step: int = 0,
                executed: Any = None, seed: int = 0) -> NDArray[np.float64]:
        rng = np.random.default_rng(seed)
        out = self.ref[None] + self._noise(rng, n, self.ref.shape[0])
        if executed is not None and start_step > 0:
            out[:, :start_step] = np.asarray(executed, dtype=np.float64)[:start_step]
        self.calls.append({"kind": "propose", "n": n})
        return out


class CountingTwin(TwinModel):
    """TwinModel that adds up the ``step_evals`` of every rollout it runs (for honesty checks)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.counted = 0

    def rollout(self, *args: Any, **kwargs: Any) -> RolloutResult:
        res = super().rollout(*args, **kwargs)
        self.counted += res.step_evals
        return res


LATE_QUOTA_STEPS = slice(50, 88)  # m3 runs 12:30-22:00, right up to its deadline (step 88)


def late_quota_plan(spec: PlantSpec, ctx: NDArray[np.float64]) -> NDArray[np.float64]:
    """`base_plan` with m3 at full rate only on steps 50..87: m3's 400-unit quota is missed by
    5 units at the deadline while every run entry just before it already sits at 1.0 (its upper
    bound). Chillers are rebalanced to the new machine heat."""
    p = TwinParams.from_spec(spec)
    u = base_plan(spec, ctx)
    u[:, A["run_m3"]] = 0.0
    u[LATE_QUOTA_STEPS, A["run_m3"]] = 1.0
    p_run, p_idle, heat = (np.array(p.machine(k)) for k in ("p_run", "p_idle", "heat_frac"))
    run = u[:, [A["run_m1"], A["run_m2"], A["run_m3"]]]
    q_load = ctx[:, C["space_cooling_kw"]] + ((p_idle + (p_run - p_idle) * run) * heat).sum(1)
    u[:, A["q_ch_kw"]] = np.maximum(q_load + 5.0, 130.0)
    return u


OUT_OF_WINDOW_RUN = 1e-3  # run fraction diffusion noise may leave where the window is closed


def out_of_window_plan(u: NDArray[np.float64], box_hi: NDArray[np.float64],
                       machines: tuple[str, ...] = ("m2",)
                       ) -> tuple[NDArray[np.float64], int]:
    """Copy of the feasible plan ``u`` whose only defect is a run fraction of 1e-3 for each of
    ``machines`` at the first step where all of their windows are closed (point box [0, 0]).
    Returns ``(plan, step)``."""
    cols = [A[f"run_{m}"] for m in machines]
    closed = np.flatnonzero((box_hi[:, cols] <= 0.0).all(axis=1) & (u[:, cols] == 0.0).all(axis=1))
    if closed.size == 0:
        raise ValueError(f"no step with every window of {machines} closed")
    step = int(closed[0])
    v = u.copy()
    v[step, cols] = OUT_OF_WINDOW_RUN
    return v, step
