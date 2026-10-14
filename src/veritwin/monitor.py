"""Execution monitor (M13): per-step evidence against the committed plan, hourly roots, drift.

For every executed step ``t`` the monitor compares the measured observables
``y = (p_grid_kw kW, tes_soc, bat_soc)`` with the plan's committed predictions ``yhat`` and
deviation bands, all taken from an :class:`~veritwin.ledger.encoding.ObservableReference`
(the SOC predictions and bands come from the step leaves bound to ``S``; the grid prediction
from the REPORT artifact bound to ``V``), so the monitor cannot pick its own reference. The
result is an :class:`~veritwin.ledger.encoding.EvidenceLeaf` (fixed-point, exact
``dev = |y - yhat|`` and ``pass = all(dev <= band)``).

- :meth:`ExecutionMonitor.hour_root` is the Merkle root over one hour's evidence leaves of one
  plan (what ``EvidenceRegistry.attest`` stores); :meth:`ExecutionMonitor.attest_hour` sends it.
- :meth:`ExecutionMonitor.drift` is True once ``m_steps`` consecutive recorded steps were out of
  band (``DRIFT_M_STEPS``); the closed loop then re-plans and recalibrates
  (:meth:`ExecutionMonitor.reset_drift` after acting on it).

A non-finite measurement (a "bad" sensor) is encoded as 0 in ``y`` and the step always counts
as out of band for drift, whatever its leaf says (``invalid_steps``).

Units: kW, fractions of capacity; fixed-point values are physical x 1000.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from veritwin.config_defaults import DRIFT_M_STEPS
from veritwin.ledger.encoding import (
    FIXED_POINT,
    EvidenceLeaf,
    ObservableReference,
    PlanCommitment,
    evidence_tree,
    to_bytes32,
)
from veritwin.ledger.merkle import to_hex
from veritwin.schema import D_U, Measurement
from veritwin.spec import PlantSpec


@dataclass(frozen=True)
class HourEvidence:
    """Evidence of one plan in one clock hour (one ``EvidenceRegistry.attest`` call)."""

    plan_id: bytes
    hour: int
    root: bytes
    leaves: tuple[EvidenceLeaf, ...]

    @property
    def n_steps(self) -> int:
        return len(self.leaves)

    @property
    def n_out_of_band(self) -> int:
        return sum(not e.passed for e in self.leaves)

    def proof(self, t: int) -> list[bytes]:
        """Proof of step ``t``'s evidence leaf against :attr:`root`."""
        tree = evidence_tree(self.leaves)
        ordered = sorted(self.leaves, key=lambda e: e.t)
        idx = [e.t for e in ordered].index(int(t))
        return tree.proof(idx)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": to_hex(self.plan_id),
            "hour": self.hour,
            "root": to_hex(self.root),
            "n_steps": self.n_steps,
            "n_out_of_band": self.n_out_of_band,
            "leaves": [e.to_dict() for e in self.leaves],
        }


def observed(measurement: Measurement) -> np.ndarray:
    """Measured banded observables ``(p_grid_kw kW, tes_soc, bat_soc)`` of a measurement."""
    return np.array(
        [measurement.p_grid_kw, measurement.tes_soc, measurement.bat_soc], dtype=np.float64
    )


def reference_from(bundle: Any, store: Any = None, horizon: int | None = None
                   ) -> tuple[bytes, ObservableReference]:
    """``(plan_id, ObservableReference)`` from a plan package (``governance.PlanPackage``, or
    anything with ``plan_id``, ``commitment`` (wire dict) and ``report`` bytes), a gate's
    ``LoadedPlan``, or an explicit ``(plan_id, ObservableReference)`` pair."""
    if isinstance(bundle, tuple) and len(bundle) == 2:
        pid, ref = bundle
        if not isinstance(ref, ObservableReference):
            raise TypeError("expected (plan_id, ObservableReference)")
        return to_bytes32(pid), ref
    commitment = getattr(bundle, "commitment", None)
    package = getattr(bundle, "package", None)
    if isinstance(commitment, PlanCommitment) and package is not None:  # gate.LoadedPlan
        return to_bytes32(bundle.plan_id), ObservableReference(commitment, package.report)
    if isinstance(commitment, Mapping):  # PlanPackage
        c = PlanCommitment.from_dict(commitment, horizon=horizon)
        report = getattr(bundle, "report", None)
        if report:
            ref = ObservableReference(c, report)
        elif store is not None:
            ref = ObservableReference.from_store(c, store)
        else:
            raise ValueError("the package carries no report and no store was given")
        return to_bytes32(bundle.plan_id), ref
    raise TypeError(f"cannot take a committed reference from {type(bundle).__name__}")


class ExecutionMonitor:
    """Builds evidence leaves step by step and detects drift (see module docstring).

    Args:
        spec: plant specification (steps per hour, horizon).
        m_steps: consecutive out-of-band steps that count as drift.
        store: artifact store to load REPORT artifacts from when a package carries none.
    """

    def __init__(self, spec: PlantSpec, m_steps: int = DRIFT_M_STEPS, *, store: Any = None
                 ) -> None:
        if int(m_steps) < 1:
            raise ValueError("m_steps must be >= 1")
        self.spec = spec
        self.m_steps = int(m_steps)
        self.store = store
        self.horizon = int(spec.time.horizon_steps)
        self.steps_per_hour = max(60 // int(spec.time.step_minutes), 1)
        self._refs: dict[bytes, ObservableReference] = {}
        self._current: tuple[bytes, ObservableReference] | None = None
        self.new_day()

    def new_day(self) -> None:
        """Forget the day's evidence and drift state (plan references stay cached)."""
        self.evidence: list[EvidenceLeaf] = []
        self.invalid_steps: list[int] = []
        self.uncovered_steps: list[int] = []
        self.drift_events: list[int] = []  # steps at which drift() turned true
        self._consecutive = 0
        self._drift = False
        self._steps_seen: set[int] = set()

    # ---- plan references -------------------------------------------------------------------
    def _resolve(self, bundle: Any) -> tuple[bytes, ObservableReference]:
        pid_attr = getattr(bundle, "plan_id", None)
        if pid_attr is not None and not isinstance(bundle, tuple):
            try:
                pid = to_bytes32(pid_attr)
            except (TypeError, ValueError):
                pid = None
            if pid is not None and pid in self._refs:
                return pid, self._refs[pid]
        pid, ref = reference_from(bundle, self.store, self.horizon)
        self._refs[pid] = ref
        return pid, ref

    def set_plan(self, bundle: Any | None) -> None:
        """Make ``bundle`` (package, gate ``LoadedPlan`` or ``(plan_id, reference)``) the plan
        that :meth:`record` uses by default; ``None`` = running on the safe schedule."""
        self._current = None if bundle is None else self._resolve(bundle)

    @property
    def current_plan_id(self) -> str | None:
        return None if self._current is None else to_hex(self._current[0])

    # ---- recording -------------------------------------------------------------------------
    def record(self, t: int, measurement: Measurement, bundle: Any | None = None
               ) -> EvidenceLeaf | None:
        """Evidence for executed step ``t`` from its end-of-step ``measurement``.

        ``bundle`` is the plan the step was dispatched from (default: the one of
        :meth:`set_plan`). Returns None, without touching the drift counter, when no plan
        covers ``t`` (the step ran on the safe schedule).
        """
        ti = int(t)
        if ti in self._steps_seen:
            raise ValueError(f"step {ti} already recorded today")
        cur = self._resolve(bundle) if bundle is not None else self._current
        if cur is None or not cur[1].commitment.start_step <= ti < cur[1].commitment.end_step:
            self.uncovered_steps.append(ti)
            self._steps_seen.add(ti)
            return None
        pid, ref = cur
        y = observed(measurement)
        u = np.asarray(measurement.applied, dtype=np.float64).reshape(-1)
        if u.shape != (D_U,):
            raise ValueError(f"measurement.applied must have {D_U} entries, got {u.shape}")
        bad = not (np.all(np.isfinite(y)) and np.all(np.isfinite(u)))
        leaf = ref.evidence(pid, ti, np.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0),
                            np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0))
        self._steps_seen.add(ti)
        self.evidence.append(leaf)
        if bad:
            self.invalid_steps.append(ti)
        if leaf.passed and not bad:
            self._consecutive = 0
        else:
            self._consecutive += 1
            if self._consecutive >= self.m_steps and not self._drift:
                self._drift = True
                self.drift_events.append(ti)
        return leaf

    # ---- drift -----------------------------------------------------------------------------
    def drift(self) -> bool:
        """True once ``m_steps`` consecutive recorded steps were out of band (until
        :meth:`reset_drift`)."""
        return self._drift

    @property
    def consecutive_out_of_band(self) -> int:
        return self._consecutive

    def reset_drift(self) -> None:
        """Acknowledge drift (after re-planning / recalibrating): clear flag and counter."""
        self._drift = False
        self._consecutive = 0

    # ---- hourly roots ----------------------------------------------------------------------
    def hour_of(self, t: int) -> int:
        return int(t) // self.steps_per_hour

    def hour_evidence(self, hour: int) -> list[HourEvidence]:
        """Evidence of ``hour`` grouped per plan (usually one), in order of first step."""
        groups: dict[bytes, list[EvidenceLeaf]] = {}
        for e in self.evidence:
            if self.hour_of(e.t) == int(hour):
                groups.setdefault(e.plan_id, []).append(e)
        out = [
            HourEvidence(plan_id=pid, hour=int(hour), root=evidence_tree(leaves).root,
                         leaves=tuple(sorted(leaves, key=lambda e: e.t)))
            for pid, leaves in groups.items()
        ]
        return sorted(out, key=lambda h: h.leaves[0].t)

    def hour_root(self, hour: int, plan_id: bytes | str | None = None) -> bytes:
        """Evidence root of ``hour`` (of ``plan_id`` when the hour spans several plans).
        ``KeyError`` when nothing was recorded for it."""
        groups = self.hour_evidence(hour)
        if plan_id is not None:
            pid = to_bytes32(plan_id)
            groups = [g for g in groups if g.plan_id == pid]
        if not groups:
            raise KeyError(f"no evidence recorded for hour {hour}")
        if len(groups) > 1:
            raise ValueError(f"hour {hour} spans {len(groups)} plans; pass plan_id")
        return groups[0].root

    def attest_hour(
        self,
        ledger: Any,
        hour: int,
        *,
        report_deviations: bool = False,
        sender: Any = "gate",
        wait: bool = True,
    ) -> list[Any]:
        """``EvidenceRegistry.attest`` of every plan's evidence for ``hour`` (and, optionally,
        ``reportDeviation`` per out-of-band step with its largest fixed-point deviation).
        Returns the ledger call records."""
        recs: list[Any] = []
        for h in self.hour_evidence(hour):
            recs.append(ledger.attest(h.plan_id, h.hour, h.root, h.n_steps, h.n_out_of_band,
                                      sender=sender, wait=wait))
            if report_deviations:
                for e in h.leaves:
                    if not e.passed:
                        recs.append(ledger.report_deviation(e.plan_id, e.t, max(e.dev),
                                                            sender=sender, wait=wait))
        return recs

    # ---- summary ---------------------------------------------------------------------------
    def out_of_band_steps(self) -> list[int]:
        return [e.t for e in self.evidence if not e.passed]

    def summary(self) -> dict[str, Any]:
        """JSON-ready counts for the daily summary."""
        n = len(self.evidence)
        oob = self.out_of_band_steps()
        return {
            "n_evidence": n,
            "n_out_of_band": len(oob),
            "out_of_band_frac": (len(oob) / n) if n else 0.0,
            "out_of_band_steps": oob,
            "invalid_steps": list(self.invalid_steps),
            "uncovered_steps": list(self.uncovered_steps),
            "drift_events": list(self.drift_events),
            "m_steps": self.m_steps,
        }


def max_dev_physical(leaves: Sequence[EvidenceLeaf]) -> np.ndarray:
    """Largest deviation per observable over ``leaves`` (kW, fraction, fraction)."""
    if not leaves:
        return np.zeros(3)
    return np.max(np.array([e.dev for e in leaves], dtype=np.float64), axis=0) / FIXED_POINT


__all__ = [
    "ExecutionMonitor",
    "HourEvidence",
    "max_dev_physical",
    "observed",
    "reference_from",
]
