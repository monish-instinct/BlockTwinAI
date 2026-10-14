"""Online recalibration (M14): refit a few twin parameters on the latest telemetry.

When the execution monitor reports drift (measurements leave the committed bands for
``DRIFT_M_STEPS`` steps), the closed loop calls :meth:`Recalibrator.recalibrate` with the
validated telemetry of the last 24-48 h. It refits a small, well-identified subset of the twin
parameters (:data:`RECAL_SUBSET`):

- ``cop_scale``: chiller COP multiplier (fouling / degradation), -;
- ``tes_gain_kw``: tank standby heat gain, kW_th;
- ``heat_frac_m1..m3``: share of machine electric power rejected to chilled water, -;
- ``base_load_bias_kw``: additive base-load bias, kW,

with module G's :func:`~veritwin.twin.calibrate.calibrate_window` (windowed multi-step
prediction error with state re-synchronisation, Adam then L-BFGS, warm-started from the
current twin, a weak prior towards it). The fit runs on a *copy* of the twin (unless
``in_place``), within a wall-clock budget (default 30 s, capped below 60 s), and the new
parameters are only accepted when they lower the windowed loss; otherwise the current twin is
kept. The result carries the new twin and its version hash (``twin.versioning.twin_version``),
which the next plans commit as their TWIN meta value.

By default the base load in the fit is the spec's nominal profile (``base_load="nominal"``,
what the planner's forecast uses), so ``base_load_bias_kw`` learns the systematic offset of the
real base load from that profile; ``"measured"`` feeds the measured base load instead (the bias
then only absorbs metering offsets).
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch

from veritwin.data.telemetry import TelemetryStore
from veritwin.schema import Measurement
from veritwin.spec import PlantSpec
from veritwin.twin.calibrate import WINDOW_STEPS, CalibrationResult, calibrate_window
from veritwin.twin.model import TwinModel
from veritwin.twin.params import TwinParams

RECAL_SUBSET: tuple[str, ...] = (
    "cop_scale",
    "tes_gain_kw",
    "heat_frac_m1",
    "heat_frac_m2",
    "heat_frac_m3",
    "base_load_bias_kw",
)
"""Parameters refitted online (see module docstring)."""

MAX_RUNTIME_S = 60.0
"""Hard ceiling on the optimisation budget of one recalibration, seconds."""


@dataclass
class RecalibrationResult:
    """Outcome of :meth:`Recalibrator.recalibrate`.

    ``twin`` is the twin to use from now on: the refitted copy when ``accepted``, else the
    unchanged input twin. ``twin_version`` is its version hash, ``previous_version`` the input
    twin's. ``seconds`` is the total wall time (window selection + fit), seconds.
    """

    twin: TwinModel
    params: TwinParams
    twin_version: str
    previous_version: str
    accepted: bool
    reason: str
    calibration: CalibrationResult | None
    n_steps: int
    window_hours: float
    seconds: float
    changes: dict[str, tuple[float, float]]

    @property
    def changed(self) -> bool:
        return self.twin_version != self.previous_version

    def summary(self) -> dict[str, Any]:
        """JSON-ready summary (old -> new value of every refitted parameter)."""
        cal = self.calibration
        return {
            "accepted": self.accepted,
            "reason": self.reason,
            "twin_version": self.twin_version,
            "previous_version": self.previous_version,
            "n_steps": self.n_steps,
            "window_hours": self.window_hours,
            "seconds": self.seconds,
            "loss_before": None if cal is None else cal.loss_before,
            "loss_after": None if cal is None else cal.loss_after,
            "changes": {k: list(v) for k, v in self.changes.items()},
        }


def telemetry_frame(telemetry: pd.DataFrame | TelemetryStore | Iterable[Measurement]
                    ) -> pd.DataFrame:
    """Telemetry as a ``TelemetryStore.to_frame`` frame (index = end-of-step timestamps)."""
    if isinstance(telemetry, pd.DataFrame):
        return telemetry
    if isinstance(telemetry, TelemetryStore):
        return telemetry.to_frame()
    store = TelemetryStore()
    store.extend(telemetry)
    return store.to_frame()


def copy_twin(twin: TwinModel) -> TwinModel:
    """Independent twin with the same spec, parameters, dtype and device."""
    return TwinModel(twin.spec, twin.to_params(), dtype=twin.dtype, device=twin.device)


class Recalibrator:
    """Bounded online refit of :data:`RECAL_SUBSET` (see module docstring).

    Args:
        spec: plant specification.
        params_subset: parameters to refit (default :data:`RECAL_SUBSET`).
        window_hours: telemetry used, the most recent hours (24-48 h recommended).
        min_hours: refuse to fit on less data than this, hours.
        max_seconds: optimisation wall-time budget, seconds (capped at ``MAX_RUNTIME_S``).
        window_steps: state re-synchronisation period of the prediction windows, steps.
        base_load: ``"nominal"`` (default) or ``"measured"`` base load in the fit context.
        min_improvement: required relative loss reduction to accept new parameters, -.
        adam_iters, lbfgs_iters: optimiser iteration limits.
        num_threads: torch intra-op threads during the fit (restored afterwards); default 1.
            The twin batch is small, so extra threads only add synchronisation: on a loaded
            host (load average ~40) 4 threads took 34 s for the *first* loss evaluation and
            did no optimiser step at all, 1 thread converged in 7 s. ``None`` leaves torch's
            setting alone.
    """

    def __init__(
        self,
        spec: PlantSpec,
        *,
        params_subset: Sequence[str] = RECAL_SUBSET,
        window_hours: float = 48.0,
        min_hours: float = 6.0,
        max_seconds: float = 30.0,
        window_steps: int = WINDOW_STEPS,
        base_load: str = "nominal",
        min_improvement: float = 0.0,
        adam_iters: int = 150,
        lbfgs_iters: int = 40,
        num_threads: int | None = 1,
    ) -> None:
        bad = [n for n in params_subset if n not in TwinParams.calibratable_names()]
        if bad:
            raise ValueError(f"not calibratable: {bad}")
        if base_load not in ("nominal", "measured"):
            raise ValueError("base_load must be 'nominal' or 'measured'")
        if window_hours <= 0 or min_hours < 0 or min_hours > window_hours:
            raise ValueError("need 0 <= min_hours <= window_hours and window_hours > 0")
        self.spec = spec
        self.params_subset = tuple(params_subset)
        self.window_hours = float(window_hours)
        self.min_hours = float(min_hours)
        self.max_seconds = float(min(max_seconds, MAX_RUNTIME_S))
        self.window_steps = int(window_steps)
        self.base_load = base_load
        self.min_improvement = float(min_improvement)
        self.adam_iters = int(adam_iters)
        self.lbfgs_iters = int(lbfgs_iters)
        self.num_threads = None if num_threads is None else max(int(num_threads), 1)
        self.steps_per_hour = 60.0 / spec.time.step_minutes
        self.history: list[dict[str, Any]] = []

    def select_window(self, frame: pd.DataFrame) -> pd.DataFrame:
        """The last ``window_hours`` of step rows plus the row before them (it provides the
        starting state of the first prediction window)."""
        if frame.empty:
            return frame
        f = frame.sort_index()
        n = round(self.window_hours * self.steps_per_hour)
        return f.iloc[-(n + 1):] if len(f) > n + 1 else f

    def recalibrate(
        self,
        twin: TwinModel,
        telemetry: pd.DataFrame | TelemetryStore | Iterable[Measurement],
        *,
        quality: pd.DataFrame | None = None,
        in_place: bool = False,
    ) -> RecalibrationResult:
        """Refit the subset on the latest telemetry; returns the twin to use from now on.

        ``telemetry`` is validated telemetry (``TelemetryStore``, its frame, or measurements),
        oldest first; ``quality`` the matching quality frame of ``data.validation`` (``"bad"``
        values are ignored). With ``in_place`` the input twin itself is updated when accepted.
        """
        t0 = time.perf_counter()
        prev_version = twin.version()
        old = twin.to_params()
        win = self.select_window(telemetry_frame(telemetry))
        q = None if quality is None else quality.reindex(win.index)
        # predicted steps: step rows (t >= 0) after the first row, which only gives the state
        if "t" in win.columns:
            n_steps = int((win["t"].iloc[1:] >= 0).sum())
        else:
            n_steps = max(len(win) - 1, 0)

        def done(model: TwinModel, accepted: bool, reason: str,
                 cal: CalibrationResult | None) -> RecalibrationResult:
            new = model.to_params()
            changes = {k: (float(getattr(old, k)), float(getattr(new, k)))
                       for k in self.params_subset}
            res = RecalibrationResult(
                twin=model, params=new, twin_version=model.version(),
                previous_version=prev_version, accepted=accepted, reason=reason,
                calibration=cal, n_steps=n_steps, window_hours=n_steps / self.steps_per_hour,
                seconds=time.perf_counter() - t0, changes=changes,
            )
            self.history.append(res.summary())
            return res

        if n_steps < self.min_hours * self.steps_per_hour:
            return done(twin, False, "insufficient_data", None)
        work = twin if in_place else copy_twin(twin)
        threads = torch.get_num_threads()
        try:
            if self.num_threads is not None:
                torch.set_num_threads(self.num_threads)
            # the budget covers the whole call: subtract window selection / copy time
            budget = max(self.max_seconds - (time.perf_counter() - t0), 0.0)
            cal = calibrate_window(
                work, win, self.params_subset, budget, quality=q,
                window_steps=self.window_steps, base_load=self.base_load,
                adam_iters=self.adam_iters, lbfgs_iters=self.lbfgs_iters,
            )
        except Exception as exc:  # noqa: BLE001 - any fit failure keeps the current twin
            if in_place:
                twin.set_params(old)
            return done(twin, False, f"fit_failed: {type(exc).__name__}: {exc}", None)
        finally:
            torch.set_num_threads(threads)
        new_vals = [float(getattr(work.to_params(), k)) for k in self.params_subset]
        if not all(np.isfinite(new_vals)):
            if in_place:
                twin.set_params(old)
            return done(twin, False, "non_finite_params", cal)
        improved = (np.isfinite(cal.loss_after) and np.isfinite(cal.loss_before)
                    and cal.loss_after < cal.loss_before * (1.0 - self.min_improvement)
                    and work.version() != prev_version)  # an unchanged fit is no new twin
        if not improved:
            if in_place:
                twin.set_params(old)
            no_steps = cal.adam_iters == 0 and cal.lbfgs_iters == 0
            return done(twin, False, "budget_exhausted" if no_steps else "no_improvement", cal)
        return done(work, True, "ok", cal)


__all__ = [
    "MAX_RUNTIME_S",
    "RECAL_SUBSET",
    "RecalibrationResult",
    "Recalibrator",
    "copy_twin",
    "telemetry_frame",
]
