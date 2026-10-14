"""State estimation for the digital twin (contract section G).

Turns validated plant measurements into the twin state ``x_t`` (``veritwin.schema.STATES``):

- ``tes_soc``: the reported tank SOC; if it is missing or of quality ``"bad"``, the SOC computed
  from the tank layer temperatures (the plant's definition on the reported layers: mean of
  ``clip((t_discharged - T) / (t_discharged - t_charged), 0, 1)``); if those are unusable too,
  the previous estimate advanced by the measured tank heat rate (``q_tes_kw * dt / capacity``,
  falling back to holding the value). Clipped to [0, 1].
- ``bat_soc``: the reported battery SOC; fallback the previous estimate advanced by the
  measured battery power with the spec efficiencies. Clipped to [0, 1].
- ``prod_<m>``: cumulative units since 00:00, made monotone within a day (a dropped or stuck
  counter never decreases the estimate); bad values hold the previous estimate.
- ``q_ch_prev_kw``: the measured chiller output of the step (fallback: the applied setpoint
  echo ``applied_q_ch_kw``, then the previous estimate), kW_th.
- ``peak_grid_kw``: running maximum of the measured 15-minute grid import since 00:00, kW.

Day boundaries: a measurement with ``t == -1`` (plant reset at 00:00) or ``t == 0`` (end of the
first step of a day) starts a new day: unit counters and the running peak restart.

Inputs are ``Measurement`` objects or flat records / frame rows with the tags of
``veritwin.data.telemetry`` (``quality`` per tag optional).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from veritwin.data.telemetry import measurement_to_record, tes_node_tag
from veritwin.schema import D_X, MACHINE_IDS, Measurement, X
from veritwin.spec import PlantSpec


def _num(rec: Mapping[str, Any], tag: str, quality: Mapping[str, str] | None) -> float:
    """Float value of ``tag`` or NaN when missing, non-numeric, non-finite or quality bad."""
    if quality is not None and quality.get(tag) == "bad":
        return math.nan
    v = rec.get(tag)
    try:
        f = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return math.nan
    return f if math.isfinite(f) else math.nan


def tes_soc_from_nodes(temps_c: np.ndarray | list[float], spec: PlantSpec) -> float:
    """Tank SOC (fraction) from reported layer temperatures (degC).

    The plant's definition applied to the reported layers; the plant itself evaluates it on
    its finer internal (Lagrangian) segments, so the two agree to about 1e-4 in normal operation
    and exactly for a freshly initialised profile.

    Returns NaN when any layer temperature is NaN.
    """
    t = np.asarray(temps_c, dtype=np.float64)
    if t.size == 0 or not np.all(np.isfinite(t)):
        return math.nan
    st = spec.storage
    frac = (st.t_discharged_c - t) / (st.t_discharged_c - st.t_charged_c)
    return float(np.clip(frac, 0.0, 1.0).mean())


class StateEstimator:
    """Sequential twin-state estimator over a stream of measurements (see module docstring).

    Args:
        spec: plant specification (tank temperatures and capacity, battery, time step).
        x0: initial estimate [D_X] used for fallbacks before the first good reading
            (default: spec initial SOCs, zero counters).
    """

    def __init__(self, spec: PlantSpec, x0: np.ndarray | None = None) -> None:
        self.spec = spec
        self.dt_h = float(spec.time.dt_h)
        self._node_tags = [tes_node_tag(k + 1, spec.storage.nodes)
                           for k in range(spec.storage.nodes)]
        self.x = np.zeros(D_X)
        if x0 is None:
            self.x[X["tes_soc"]] = spec.storage.soc_initial
            self.x[X["bat_soc"]] = spec.battery.soc_initial
        else:
            self.x = np.asarray(x0, dtype=np.float64).reshape(D_X).copy()
        self.fallbacks: dict[str, int] = {}

    def new_day(self) -> None:
        """Restart the daily unit counters and the running grid peak."""
        for m in MACHINE_IDS:
            self.x[X[f"prod_{m}"]] = 0.0
        self.x[X["peak_grid_kw"]] = 0.0

    def _note(self, what: str) -> None:
        self.fallbacks[what] = self.fallbacks.get(what, 0) + 1

    def update(
        self, m: Measurement | Mapping[str, Any], quality: Mapping[str, str] | None = None
    ) -> np.ndarray:
        """Fold in one measurement (end of a step); returns a copy of the new estimate [D_X]."""
        if isinstance(m, Measurement):
            rec: Mapping[str, Any] = measurement_to_record(m)
            q = dict(m.quality) if quality is None else quality
        else:
            rec, q = m, quality
        t_raw = rec.get("t")
        try:
            t = int(t_raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            t = None
        if t is not None and t <= 0:
            self.new_day()
        prev = self.x.copy()
        x = self.x
        st, bat = self.spec.storage, self.spec.battery

        # tank SOC
        soc = _num(rec, "tes_soc", q)
        if math.isnan(soc):
            soc = tes_soc_from_nodes([_num(rec, tg, q) for tg in self._node_tags], self.spec)
            if math.isnan(soc):
                q_tes = _num(rec, "q_tes_kw", q)
                dq = 0.0 if math.isnan(q_tes) else q_tes * self.dt_h / st.capacity_kwh_th
                soc = prev[X["tes_soc"]] + dq
                self._note("tes_soc_predicted")
            else:
                self._note("tes_soc_from_nodes")
        x[X["tes_soc"]] = float(np.clip(soc, 0.0, 1.0))

        # battery SOC
        sb = _num(rec, "bat_soc", q)
        if math.isnan(sb):
            p = _num(rec, "p_bat_kw", q)
            if math.isnan(p):
                p = 0.0
            e = bat.eff_charge * p if p >= 0.0 else p / bat.eff_discharge
            sb = prev[X["bat_soc"]] + e * self.dt_h / bat.capacity_kwh
            self._note("bat_soc_predicted")
        x[X["bat_soc"]] = float(np.clip(sb, 0.0, 1.0))

        # production counters (monotone within the day)
        for mid in MACHINE_IDS:
            k = X[f"prod_{mid}"]
            u = _num(rec, f"units_{mid}", q)
            if math.isnan(u):
                self._note("units_held")
                continue
            x[k] = max(x[k], u, 0.0)

        # previous chiller output
        qc = _num(rec, "q_ch_kw", q)
        if math.isnan(qc):
            qc = _num(rec, "applied_q_ch_kw", None)
        if not math.isnan(qc):
            x[X["q_ch_prev_kw"]] = max(qc, 0.0)

        # running grid peak (a reset row reports zero flows)
        pg = _num(rec, "p_grid_kw", q)
        if not math.isnan(pg) and (t is None or t >= 0):
            x[X["peak_grid_kw"]] = max(x[X["peak_grid_kw"]], pg)
        return x.copy()


def estimate_states(
    frame: pd.DataFrame,
    spec: PlantSpec,
    quality: pd.DataFrame | None = None,
    x0: np.ndarray | None = None,
) -> np.ndarray:
    """Estimated state after each row of a telemetry frame, [len(frame), D_X].

    ``frame`` has the columns of ``TelemetryStore.to_frame`` (``t`` + tags); ``quality`` (same
    index, tag columns of ``"good" | "suspect" | "bad"``) is optional. Rows are processed in
    order with one `StateEstimator`.
    """
    est = StateEstimator(spec, x0)
    out = np.zeros((len(frame), D_X))
    records = frame.to_dict(orient="records")
    qrecs = quality.to_dict(orient="records") if quality is not None else None
    for i, rec in enumerate(records):
        q = None if qrecs is None else {k: v for k, v in qrecs[i].items() if isinstance(v, str)}
        out[i] = est.update(rec, q)
    return out


def estimate_state(
    m: Measurement, spec: PlantSpec, peak_grid_kw: float | None = None
) -> np.ndarray:
    """One-shot twin state [D_X] from a single measurement (no history).

    ``peak_grid_kw`` is the caller's running peak (default: the measurement's own grid power,
    or 0 for a reset measurement).
    """
    x = StateEstimator(spec).update(m)
    if peak_grid_kw is not None:
        x[X["peak_grid_kw"]] = float(peak_grid_kw)
    return x
