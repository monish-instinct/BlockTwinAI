"""Execution gate (M12): only setpoints proven against an authorised on-chain plan reach the plant.

``ExecutionGate.load(package, now_ts)`` re-checks a :class:`~veritwin.governance.PlanPackage`
against the DecisionRegistry and the artifact store and *fails closed*: unless every check
below holds, the plan is refused, an alarm is recorded and :meth:`ExecutionGate.dispatch`
serves the safe schedule (the rule-based plan) instead. Nothing in the package is trusted:
roots are recomputed from the leaves, proofs are folded against the on-chain root and the
report is re-hashed.

Checks, in order (the first failing one is the decision's ``reason``; every failing check is
listed in ``failures``):

1. ``unsigned`` / ``malformed_package`` / ``plan_id_mismatch``: the package is signed, parses,
   commits steps ``start_step..T-1`` and its plan id is ``planId(site, date, start, revision)``
   of this site (and equals the approval's plan id).
2. ``not_on_chain``, ``replayed_closed_plan`` (status CLOSED: an old plan replayed),
   ``revoked``, ``expired_window`` / ``not_yet_valid``: the plan exists and
   ``isExecutable(planId, now_ts)``.
3. ``wrong_signer``: the package signature over the on-chain approval recovers to the on-chain
   approver, which still holds ``APPROVER_ROLE``.
4. ``model_hash_mismatch`` / ``twin_version_mismatch`` / ``approval_mismatch``: the MODEL and
   TWIN digests in the package (meta leaves and approval) equal the on-chain values, and are
   among the gate's ``expected_model_hashes`` / ``expected_twin_versions`` when configured
   (the generator checkpoint and twin actually deployed at the site).
5. ``root_mismatch``: the package's declared root equals the on-chain root ``R``.
6. ``step_proof_invalid``: every committed step leaf verifies with its packaged proof against
   the on-chain ``R`` (``merkle.verify``; the first ``onchain_proof_steps`` also through
   ``DecisionRegistry.verifyStep``).
7. ``root_mismatch``: ``R`` recomputed from the package leaves (``h(S, V)``) equals the chain.
8. ``meta_proof_invalid``: the four meta leaves verify against ``R``.
9. ``report_missing`` / ``report_hash_mismatch``: the report bytes (from the package, else the
   store) hash (sha256) to the proven REPORT meta value and to the on-chain report hash.
10. ``report_infeasible``: the committed report says ``feasible`` and carries a finite
    ``max_margin`` of at most ``threshold`` (normalised margin units, ``GATE_MARGIN_THRESHOLD``);
    a report without ``max_margin`` is refused.
12. ``report_mismatch`` (``verify_report``, on by default): the report is not trusted either.
    The gate loads the INPUTS artifact proven by the INPUTS meta leaf (its ``replay`` section:
    forecast context, allowed windows, quotas, deadlines, plus ``x_start`` / ``start_step``,
    see ``governance.replay_section``) and the twin whose version equals the proven TWIN hash
    (registered with :meth:`ExecutionGate.register_twin`), re-runs one twin rollout of the
    committed setpoints from ``x_start`` and refuses when the recomputed ``max_margin`` exceeds
    ``threshold`` or differs from the committed one by more than ``report_tol``. A missing
    INPUTS artifact / replay section or an unknown twin version is refused too.
11. ``setpoint_out_of_bounds``: every committed setpoint lies inside the hard action bounds
    (``data.telemetry.action_bounds``, +- ``bound_tol``), whatever the (signed) report claims.

Replay defences beyond the on-chain status (checked right after 2): ``superseded_plan`` - the
plan is older (date, start_step, revision) than one this gate already loaded, i.e. a stale
plan that was committed but never closed; ``wrong_day`` - ``now_ts`` is not inside the plan's
own day (``governance.day_start_ts(date)`` + T steps), so a plan with a long validity window
cannot be replayed on another day (``check_plan_day``; also re-checked at dispatch).

Every load and every dispatch is logged (:class:`GateEvent`); refusals and fallbacks also go
to :attr:`ExecutionGate.alarms`. Units: setpoints in ``veritwin.schema.ACTIONS`` physical units
(kW_th, degC, kW, run fractions; committed values are 1/1000 quantised), times in Unix seconds,
check durations in seconds.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from veritwin.config_defaults import GATE_MARGIN_THRESHOLD
from veritwin.data.telemetry import action_bounds
from veritwin.governance import PlanPackage, day_start_ts
from veritwin.ledger.artifacts import ArtifactStore, normalise_digest
from veritwin.ledger.encoding import META_KEYS, PlanCommitment, plan_id, to_bytes32
from veritwin.ledger.merkle import from_hex, to_hex, verify
from veritwin.ledger.signing import PlanApproval, recover_approver
from veritwin.schema import ACTIONS, D_U
from veritwin.spec import PlantSpec

# ---- reasons -----------------------------------------------------------------------------------

OK = "ok"
UNSIGNED = "unsigned"
MALFORMED = "malformed_package"
PLAN_ID_MISMATCH = "plan_id_mismatch"
NOT_ON_CHAIN = "not_on_chain"
REPLAYED_CLOSED = "replayed_closed_plan"
REVOKED = "revoked"
EXPIRED = "expired_window"
NOT_YET_VALID = "not_yet_valid"
WRONG_SIGNER = "wrong_signer"
MODEL_MISMATCH = "model_hash_mismatch"
TWIN_MISMATCH = "twin_version_mismatch"
APPROVAL_MISMATCH = "approval_mismatch"
ROOT_MISMATCH = "root_mismatch"
STEP_PROOF_INVALID = "step_proof_invalid"
META_PROOF_INVALID = "meta_proof_invalid"
REPORT_MISSING = "report_missing"
REPORT_HASH_MISMATCH = "report_hash_mismatch"
REPORT_INFEASIBLE = "report_infeasible"
LEDGER_ERROR = "ledger_error"
SUPERSEDED = "superseded_plan"
WRONG_DAY = "wrong_day"
SETPOINT_OUT_OF_BOUNDS = "setpoint_out_of_bounds"
REPORT_MISMATCH = "report_mismatch"
# dispatch-time reasons
NO_PLAN = "no_plan"
STEP_NOT_COMMITTED = "step_not_committed"

REASONS: tuple[str, ...] = (
    UNSIGNED, MALFORMED, PLAN_ID_MISMATCH, NOT_ON_CHAIN, REPLAYED_CLOSED, REVOKED, EXPIRED,
    NOT_YET_VALID, WRONG_SIGNER, MODEL_MISMATCH, TWIN_MISMATCH, APPROVAL_MISMATCH,
    ROOT_MISMATCH, STEP_PROOF_INVALID, META_PROOF_INVALID, REPORT_MISSING,
    REPORT_HASH_MISMATCH, REPORT_INFEASIBLE, LEDGER_ERROR, NO_PLAN, STEP_NOT_COMMITTED,
    SUPERSEDED, WRONG_DAY, SETPOINT_OUT_OF_BOUNDS, REPORT_MISMATCH,
)
"""Every refusal / fallback reason the gate can record."""


class GateError(RuntimeError):
    """Misuse of the gate (e.g. a fallback is needed but no safe schedule was set)."""


@dataclass(frozen=True)
class GateDecision:
    """Outcome of :meth:`ExecutionGate.load`.

    ``reason`` is ``"ok"`` or the first failing check; ``failures`` lists every failing check
    with details (e.g. the steps whose proofs failed); ``timings_s`` the duration of each check
    group, seconds.
    """

    ok: bool
    reason: str
    plan_id: str | None
    failures: tuple[tuple[str, str], ...] = ()
    now_ts: int = 0
    timings_s: dict[str, float] = field(default_factory=dict)

    @property
    def reasons(self) -> tuple[str, ...]:
        """Failing check names in order (no duplicates)."""
        out: list[str] = []
        for r, _ in self.failures:
            if r not in out:
                out.append(r)
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "plan_id": self.plan_id,
            "failures": [list(f) for f in self.failures],
            "now_ts": self.now_ts,
            "timings_s": dict(self.timings_s),
        }


@dataclass(frozen=True)
class GateEvent:
    """One logged gate action.

    ``kind``: ``"load"``, ``"dispatch"``, ``"close"`` or ``"mark_executing"``; ``source``:
    ``"plan"`` (committed setpoint) or ``"safe"`` (safe schedule) for dispatches; ``wall_s``
    the time the action took, seconds; ``u`` the dispatched setpoint row (physical units) for dispatches.
    """

    kind: str
    ok: bool
    reason: str
    plan_id: str | None
    t: int | None = None
    now_ts: int | None = None
    source: str | None = None
    detail: str = ""
    wall_s: float = 0.0
    u: tuple[float, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _Checks:
    """Collects failing checks of one load."""

    failures: list[tuple[str, str]] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)

    def fail(self, reason: str, detail: str = "") -> None:
        self.failures.append((reason, detail))

    @property
    def ok(self) -> bool:
        return not self.failures


def _hex32(v: Any) -> str:
    """Lowercase 64-char hex (no prefix) of a 32-byte value, or ``"?"`` if malformed."""
    try:
        return to_bytes32(v).hex()
    except (TypeError, ValueError):
        return "?"


@dataclass(frozen=True)
class LoadedPlan:
    """A plan that passed every check: what :meth:`ExecutionGate.dispatch` serves from."""

    package: PlanPackage
    commitment: PlanCommitment
    plan_id: bytes
    root: bytes
    valid_from: int  # Unix s (on-chain value)
    valid_to: int  # Unix s (on-chain value)
    report: dict[str, Any]
    loaded_at: int  # now_ts of the load, Unix s
    day_start: int | None = None  # Unix s of 00:00 of the plan's date (site timezone)
    day_end: int | None = None  # Unix s of the end of the plan's day (day_start + T steps)

    @property
    def start_step(self) -> int:
        return self.commitment.start_step

    @property
    def end_step(self) -> int:
        return self.commitment.end_step

    def covers(self, t: int) -> bool:
        return self.start_step <= int(t) < self.end_step


class ExecutionGate:
    """Fail-closed execution gate between the planner and the plant (see module docstring).

    Args:
        ledger: a deployed ``veritwin.ledger.chain.Ledger`` (any backend).
        store: artifact store holding (or receiving) the REPORT artifacts.
        spec: plant specification (site name, horizon, action layout).
        threshold: largest accepted report ``max_margin``, normalised margin units.
        safe_schedule: full-day safe schedule [T, D_U] (physical units), e.g. the rule-based
            plan; may also be set later with :meth:`set_safe_schedule`.
        expected_model_hashes, expected_twin_versions: digests (hex or bytes) of the generator
            checkpoints and twin versions deployed at the site; ``None`` accepts any committed
            value (the package must still match the chain).
        onchain_proof_steps: how many committed steps (from the first) are additionally
            verified by the contract's ``verifyStep`` (all are verified offline against the
            on-chain root).
        mark_executing: send ``markExecuting`` for a freshly loaded AUTHORISED plan.
        close_superseded: ``close`` the previously loaded plan on chain when a new one loads.
        recheck_chain: on :meth:`dispatch` with ``now_ts``, also ask the chain whether the plan
            is still executable (catches a revocation during execution; one view call).
        sender: ledger signer alias of the gate (needs ``GATE_ROLE`` for the status changes).
        check_plan_day: refuse (``wrong_day``) a plan whose date does not contain ``now_ts``.
        bound_tol: tolerance of the hard action-bound check, physical units (covers the
            1/1000 fixed-point quantisation).
        rpc_retries: attempts of the read-only dispatch-time ``isExecutable`` call when it
            raises a *transient* RPC / connection error (timeouts, dropped connections);
            definitive answers (False, revert) are never retried. All attempts failing still
            fails closed (``ledger_error``). Total sleep is ``sum(rpc_backoff_s)`` (< 2 s).
        rpc_backoff_s: sleep before retry k (seconds); the last value repeats.
        verify_report: re-run the twin and compare with the committed report (check 12).
        twins: twins (``TwinModel``, ``TwinParams`` or parameter-file paths) the gate may use
            for that re-run; more with :meth:`register_twin` (e.g. after recalibration).
        report_tol: largest accepted |recomputed - committed| ``max_margin``, normalised
            margin units (covers fixed-point setpoints and 6-dp canonical JSON inputs).
    """

    def __init__(
        self,
        ledger: Any,
        store: ArtifactStore | None,
        spec: PlantSpec,
        *,
        threshold: float = GATE_MARGIN_THRESHOLD,
        safe_schedule: np.ndarray | None = None,
        expected_model_hashes: Iterable[str | bytes] | None = None,
        expected_twin_versions: Iterable[str | bytes] | None = None,
        onchain_proof_steps: int = 1,
        mark_executing: bool = True,
        close_superseded: bool = True,
        recheck_chain: bool = True,
        sender: Any = "gate",
        check_plan_day: bool = True,
        bound_tol: float = 1e-3,
        rpc_retries: int = 3,
        rpc_backoff_s: tuple[float, ...] = (0.1, 0.3),
        verify_report: bool = True,
        twins: Iterable[Any] | None = None,
        report_tol: float = 1e-3,
    ) -> None:
        self.ledger = ledger
        self.store = store
        self.spec = spec
        self.threshold = float(threshold)
        self.horizon = int(spec.time.horizon_steps)
        self.site = spec.site.name
        self.expected_model_hashes = (
            None if expected_model_hashes is None
            else {normalise_digest(h) for h in expected_model_hashes}
        )
        self.expected_twin_versions = (
            None if expected_twin_versions is None
            else {normalise_digest(h) for h in expected_twin_versions}
        )
        self.onchain_proof_steps = max(int(onchain_proof_steps), 0)
        self.mark_executing = bool(mark_executing)
        self.close_superseded = bool(close_superseded)
        self.recheck_chain = bool(recheck_chain)
        self.sender = sender
        self.check_plan_day = bool(check_plan_day)
        self.rpc_retries = max(int(rpc_retries), 1)
        self.rpc_backoff_s = tuple(float(b) for b in rpc_backoff_s) or (0.0,)
        if sum(self._backoff(k) for k in range(self.rpc_retries - 1)) >= 2.0:
            raise ValueError("rpc retry backoff must total < 2 s")
        bounds = action_bounds(spec)
        self._u_lo = np.array([bounds[a][0] for a in ACTIONS], dtype=np.float64) - bound_tol
        self._u_hi = np.array([bounds[a][1] for a in ACTIONS], dtype=np.float64) + bound_tol
        self.verify_report = bool(verify_report)
        self.report_tol = float(report_tol)
        self._twins: dict[str, Any] = {}
        for tw in twins or ():
            self.register_twin(tw)
        self._latest: tuple[str, int, int] | None = None  # newest (date, start, rev) loaded
        self._latest_pid: bytes | None = None
        dom = ledger.eip712_domain()
        self.chain_id = int(dom["chainId"])
        self.verifying_contract = str(dom["verifyingContract"])
        self._safe: np.ndarray | None = None
        if safe_schedule is not None:
            self.set_safe_schedule(safe_schedule)
        self._plan: LoadedPlan | None = None
        self._fallback_reason: str = NO_PLAN
        self.last_decision: GateDecision | None = None
        self.log: list[GateEvent] = []
        self.alarms: list[GateEvent] = []

    # ---- twins for report re-verification -------------------------------------------------
    def register_twin(self, twin: Any) -> str:
        """Make a twin available for report re-verification; returns its version hash
        (computed here with the gate's spec, so a twin built for another spec never matches).
        ``twin``: a ``TwinModel``, ``TwinParams`` or a parameter-file path."""
        from veritwin.twin.model import TwinModel
        from veritwin.twin.params import TwinParams
        from veritwin.twin.versioning import load_params

        if isinstance(twin, TwinModel):
            params = twin.to_params()
        elif isinstance(twin, TwinParams):
            params = twin
        elif isinstance(twin, str | Path):
            params = load_params(twin)
        else:
            raise TypeError(f"cannot register a twin from {type(twin).__name__}")
        model = TwinModel(self.spec, params)
        version = model.version()
        self._twins[version] = model
        return version

    @property
    def twin_versions(self) -> tuple[str, ...]:
        """Versions of the registered twins (hex)."""
        return tuple(self._twins)

    # ---- safe schedule ---------------------------------------------------------------------
    def set_safe_schedule(self, u: np.ndarray, start_step: int = 0) -> None:
        """Set the safe schedule: a full day [T, D_U], or rows ``start_step..T-1``
        ([T - start_step, D_U]) replacing those rows of the current one."""
        arr = np.asarray(u, dtype=np.float64)
        T, s = self.horizon, int(start_step)
        if arr.shape == (T, D_U) and s == 0:
            new = arr.copy()
        elif arr.shape == (T - s, D_U) and 0 < s < T:
            if self._safe is None:
                raise GateError("a partial safe schedule needs a full-day one set first")
            new = self._safe.copy()
            new[s:] = arr
        else:
            raise ValueError(f"safe schedule must be [{T}, {D_U}] (or [T - start_step, {D_U}])"
                             f", got {arr.shape} with start_step={s}")
        if not np.all(np.isfinite(new)):
            raise ValueError("safe schedule must be finite")
        self._safe = new

    @property
    def safe_schedule(self) -> np.ndarray | None:
        return None if self._safe is None else self._safe.copy()

    # ---- state -----------------------------------------------------------------------------
    @property
    def plan(self) -> LoadedPlan | None:
        """The loaded (verified) plan, or None while on the safe schedule."""
        return self._plan

    @property
    def active(self) -> bool:
        return self._plan is not None

    @property
    def current_plan_id(self) -> str | None:
        return None if self._plan is None else to_hex(self._plan.plan_id)

    def _record(self, ev: GateEvent, *, alarm: bool = False) -> GateEvent:
        self.log.append(ev)
        if alarm:
            self.alarms.append(ev)
        return ev

    # ---- load ------------------------------------------------------------------------------
    def load(self, package: PlanPackage | Mapping[str, Any] | str, now_ts: int) -> GateDecision:
        """Verify ``package`` at time ``now_ts`` (Unix s) and, if every check holds, make it
        the plan :meth:`dispatch` serves. On any failure the gate drops the current plan and
        falls back to the safe schedule (fail closed); the decision says why."""
        t0 = time.perf_counter()
        now = int(now_ts)
        chk = _Checks()
        pid_hex: str | None = None
        loaded: LoadedPlan | None = None
        try:
            pkg = self._parse(package, chk)
            if pkg is not None:
                pid_hex = pkg.plan_id
                loaded = self._check(pkg, now, chk)
        except Exception as exc:  # noqa: BLE001 - anything unexpected must fail closed
            chk.fail(LEDGER_ERROR if _is_ledger_error(exc) else MALFORMED,
                     f"{type(exc).__name__}: {exc}")
            loaded = None
        ok = chk.ok and loaded is not None
        decision = GateDecision(
            ok=ok,
            reason=OK if ok else (chk.failures[0][0] if chk.failures else MALFORMED),
            plan_id=pid_hex,
            failures=tuple(chk.failures),
            now_ts=now,
            timings_s=dict(chk.timings),
        )
        detail = ""
        if ok:
            assert loaded is not None
            detail = self._activate(loaded)
        else:
            self._plan = None
            self._fallback_reason = decision.reason
        self.last_decision = decision
        self._record(
            GateEvent(kind="load", ok=ok, reason=decision.reason, plan_id=pid_hex, now_ts=now,
                      detail=detail or "; ".join(f"{r}: {d}" for r, d in decision.failures),
                      wall_s=time.perf_counter() - t0),
            alarm=not ok,
        )
        return decision

    def _parse(self, package: Any, chk: _Checks) -> PlanPackage | None:
        if isinstance(package, PlanPackage):
            return package
        try:
            if isinstance(package, str):
                return PlanPackage.from_json(package)
            return PlanPackage.from_dict(package)
        except (KeyError, TypeError, ValueError) as exc:
            chk.fail(MALFORMED, f"cannot parse package: {exc}")
            return None

    def _check(self, pkg: PlanPackage, now: int, chk: _Checks) -> LoadedPlan | None:
        """Run every check (module docstring); returns the plan when all hold."""
        tic = time.perf_counter()
        # 1. well-formed, signed, right plan id ------------------------------------------------
        if pkg.signature is None:
            chk.fail(UNSIGNED, "package has no approver signature (pending approval)")
            return None
        try:
            commitment = pkg.plan_commitment(horizon=self.horizon)
            approval = pkg.plan_approval()
            pid = to_bytes32(pkg.plan_id)
        except (KeyError, TypeError, ValueError) as exc:
            chk.fail(MALFORMED, str(exc))
            return None
        if commitment.start_step != pkg.start_step:
            chk.fail(MALFORMED, f"commitment starts at {commitment.start_step}, "
                                f"package says {pkg.start_step}")
            return None
        try:
            expected_pid = plan_id(self.site, pkg.date, pkg.start_step, pkg.revision)
        except (TypeError, ValueError) as exc:
            chk.fail(MALFORMED, f"bad plan id fields: {exc}")
            return None
        if pkg.site != self.site or expected_pid != pid or approval.plan_id != pid:
            chk.fail(PLAN_ID_MISMATCH, f"package plan id {pkg.plan_id} is not "
                                       f"planId({pkg.site!r}, {pkg.date}, {pkg.start_step}, "
                                       f"{pkg.revision}) of site {self.site!r}")
            return None
        chk.timings["parse"] = time.perf_counter() - tic

        # 2. on chain and executable -----------------------------------------------------------
        tic = time.perf_counter()
        rec = self.ledger.get_plan(pid)
        status = int(rec.status)
        if status == 0:
            chk.fail(NOT_ON_CHAIN, f"plan {pkg.plan_id} was never committed")
            return None
        if status == 3:
            chk.fail(REPLAYED_CLOSED, f"plan {pkg.plan_id} is CLOSED (replay of an old plan)")
            return None
        if status == 4:
            chk.fail(REVOKED, f"plan {pkg.plan_id} was revoked")
            return None
        if not self.ledger.is_executable(pid, now):
            if now >= rec.valid_to:
                chk.fail(EXPIRED, f"now {now} >= validTo {rec.valid_to}")
            elif now < rec.valid_from:
                chk.fail(NOT_YET_VALID, f"now {now} < validFrom {rec.valid_from}")
            else:
                chk.fail(NOT_ON_CHAIN, f"isExecutable false (status {status})")
            return None
        # 2b. replay of a stale (never closed) plan / of a plan on another day ---------------
        order = (pkg.date, pkg.start_step, pkg.revision)
        if (self._latest is not None and pid != self._latest_pid and order <= self._latest):
            chk.fail(SUPERSEDED, f"plan {pkg.plan_id} {order} is not newer than the plan "
                                 f"{to_hex(self._latest_pid or b'')} {self._latest} "
                                 f"already loaded (stale plan replay)")
            return None
        day_start, day_end = self._plan_day(pkg.date)
        if self.check_plan_day and not day_start <= now < day_end:
            chk.fail(WRONG_DAY, f"now {now} is outside the plan's day {pkg.date} "
                                f"[{day_start}, {day_end})")
            return None
        chk.timings["chain_status"] = time.perf_counter() - tic

        # 3. signer ----------------------------------------------------------------------------
        tic = time.perf_counter()
        onchain = PlanApproval(
            plan_id=pid, root=rec.root, valid_from=rec.valid_from, valid_to=rec.valid_to,
            twin_version=rec.twin_version, model_hash=rec.model_hash,
            report_hash=rec.report_hash,
        )
        try:
            signer = recover_approver(pkg.signature, onchain, chain_id=self.chain_id,
                                      verifying_contract=self.verifying_contract)
        except (TypeError, ValueError) as exc:
            signer = None
            chk.fail(WRONG_SIGNER, f"signature does not recover: {exc}")
        if signer is not None:
            if signer.lower() != str(rec.approver).lower():
                chk.fail(WRONG_SIGNER, f"package signed by {signer}, plan approved on chain "
                                       f"by {rec.approver}")
            elif not self.ledger.has_role("APPROVER_ROLE", signer):
                chk.fail(WRONG_SIGNER, f"{signer} no longer holds APPROVER_ROLE")
        chk.timings["signer"] = time.perf_counter() - tic

        # 4. model / twin provenance -----------------------------------------------------------
        self._check_provenance(commitment, approval, rec, chk)

        # 5-8. roots and proofs ----------------------------------------------------------------
        tic = time.perf_counter()
        self._check_roots(pkg, commitment, approval, rec.root, pid, chk)
        chk.timings["proofs"] = time.perf_counter() - tic

        # 9-10. report -------------------------------------------------------------------------
        tic = time.perf_counter()
        report = self._check_report(pkg, commitment, rec.report_hash, chk)
        chk.timings["report"] = time.perf_counter() - tic
        if not chk.ok or report is None:
            return None

        # 11. hard action bounds of every committed setpoint -----------------------------------
        u = np.array([leaf.u_physical for leaf in commitment.step_leaves])
        out = np.flatnonzero(np.any((u < self._u_lo) | (u > self._u_hi), axis=1))
        if out.size:
            steps = [commitment.step_leaves[i].t for i in out]
            chk.fail(SETPOINT_OUT_OF_BOUNDS, f"{len(steps)} committed setpoint(s) outside the "
                                             f"hard action bounds, steps {steps[:12]}")
            return None

        # 12. independent re-run of the twin --------------------------------------------------
        if self.verify_report:
            tic = time.perf_counter()
            self._check_replay(pkg, commitment, u, report, chk)
            chk.timings["replay"] = time.perf_counter() - tic
            if not chk.ok:
                return None
        return LoadedPlan(package=pkg, commitment=commitment, plan_id=pid, root=rec.root,
                          valid_from=rec.valid_from, valid_to=rec.valid_to, report=report,
                          loaded_at=now, day_start=day_start, day_end=day_end)

    def _check_replay(self, pkg: PlanPackage, commitment: PlanCommitment, u_committed: np.ndarray,
                      report: dict[str, Any], chk: _Checks) -> None:
        """Re-run the twin on the committed setpoints from the proven INPUTS (check 12)."""
        from veritwin.governance import REPLAY_KEY
        from veritwin.schema import CONTEXT, D_C, DayContext

        meta = commitment.meta
        twin = self._twins.get(meta.twin_version.hex())
        if twin is None:
            chk.fail(REPORT_MISMATCH, f"no registered twin has version "
                                      f"{meta.twin_version.hex()}; cannot re-verify the report")
            return
        if self.store is None or not self.store.has(meta.inputs_hash):
            chk.fail(REPORT_MISMATCH, f"INPUTS artifact {meta.inputs_hash.hex()} not found")
            return
        try:
            inputs = json.loads(self.store.get(meta.inputs_hash).decode("utf-8"))
            rp = inputs[REPLAY_KEY]
            T, s = self.horizon, commitment.start_step
            ctx = np.asarray(rp["context"], dtype=np.float64)
            x_start = np.asarray(inputs["x_start"], dtype=np.float64)
            if ctx.shape != (T, D_C) or not np.all(np.isfinite(ctx)):
                raise ValueError(f"replay context must be finite [{T}, {D_C}]")
            if int(inputs["start_step"]) != s or str(inputs.get("date", pkg.date)) != pkg.date:
                raise ValueError("INPUTS start_step / date differ from the plan's")
            allowed = {k: np.asarray(v, dtype=bool) for k, v in rp["allowed_steps"].items()}
            if any(a.shape != (T,) for a in allowed.values()):
                raise ValueError("allowed_steps masks must have T entries")
            frame = pd.DataFrame(ctx, columns=list(CONTEXT))
            day = DayContext(date=pd.Timestamp(pkg.date), frame=frame, actual=frame,
                             quotas={k: float(v) for k, v in rp["quotas"].items()},
                             deadline_step={k: int(v) for k, v in rp["deadline_step"].items()},
                             allowed_steps=allowed)
        except (KeyError, TypeError, ValueError, UnicodeDecodeError) as exc:
            chk.fail(REPORT_MISMATCH, f"INPUTS artifact has no usable replay section: {exc}")
            return
        u_full = np.zeros((self.horizon, D_U))
        u_full[s:] = u_committed
        res = twin.predict(u_full[None], None, ctx, day, start=s, x_start=x_start)
        recomputed = res.report(0)
        mm = recomputed.get("max_margin")
        committed = report.get("max_margin")
        if (mm is None or not math.isfinite(float(mm)) or not float(mm) <= self.threshold
                or not abs(float(mm) - float(committed)) <= self.report_tol):
            chk.fail(REPORT_MISMATCH, f"twin re-run gives max_margin {mm} (feasible "
                                      f"{recomputed.get('feasible')}), committed report says "
                                      f"{committed}; threshold {self.threshold}, tol "
                                      f"{self.report_tol}")

    def _plan_day(self, date: str) -> tuple[int, int]:
        """Unix s bounds ``[00:00, 00:00 + T steps)`` of ``date`` at the site."""
        start = day_start_ts(self.spec, date)
        return start, start + self.horizon * int(self.spec.time.step_minutes) * 60

    def _check_provenance(
        self, commitment: PlanCommitment, approval: PlanApproval, rec: Any, chk: _Checks
    ) -> None:
        """MODEL / TWIN digests: package meta leaves and approval vs chain vs expected sets;
        approval window vs chain."""
        meta = commitment.meta
        for reason, key, pkg_meta, pkg_appr, chain_v, expected in (
            (MODEL_MISMATCH, "MODEL", meta.model_hash, approval.model_hash, rec.model_hash,
             self.expected_model_hashes),
            (TWIN_MISMATCH, "TWIN", meta.twin_version, approval.twin_version, rec.twin_version,
             self.expected_twin_versions),
        ):
            if pkg_meta != chain_v or pkg_appr != chain_v:
                chk.fail(reason, f"{key} in package {_hex32(pkg_meta)} (approval "
                                 f"{_hex32(pkg_appr)}) != on chain {_hex32(chain_v)}")
            elif expected is not None and chain_v.hex() not in expected:
                chk.fail(reason, f"{key} {chain_v.hex()} is not deployed at this site")
        if (approval.valid_from, approval.valid_to) != (rec.valid_from, rec.valid_to):
            chk.fail(APPROVAL_MISMATCH, f"package window [{approval.valid_from}, "
                                        f"{approval.valid_to}) != on chain "
                                        f"[{rec.valid_from}, {rec.valid_to})")

    def _check_roots(
        self,
        pkg: PlanPackage,
        commitment: PlanCommitment,
        approval: PlanApproval,
        chain_root: bytes,
        pid: bytes,
        chk: _Checks,
    ) -> None:
        """Declared roots, packaged step and meta proofs against the on-chain root, and the
        root recomputed from the leaves."""
        declared = pkg.commitment.get("root")
        try:
            declared_b = from_hex(declared) if declared is not None else None
        except (TypeError, ValueError):
            declared_b = None
        if declared_b != chain_root or approval.root != chain_root:
            chk.fail(ROOT_MISMATCH, f"package declares root {declared} (approval "
                                    f"{to_hex(approval.root)}), chain has {to_hex(chain_root)}")
        # every committed setpoint, with its packaged proof, against the on-chain root
        proofs = pkg.commitment.get("step_proofs") or {}
        bad: list[int] = []
        parsed: dict[int, list[bytes]] = {}
        for leaf in commitment.step_leaves:
            raw = proofs.get(str(leaf.t))
            try:
                proof = [from_hex(p) for p in raw] if raw is not None else None
            except (TypeError, ValueError):
                proof = None
            if proof is None or not verify(proof, chain_root, leaf.hash()):
                bad.append(leaf.t)
            else:
                parsed[leaf.t] = proof
        for leaf in commitment.step_leaves[: self.onchain_proof_steps]:
            if leaf.t in parsed and not self.ledger.verify_step(pid, leaf, parsed[leaf.t]):
                bad.append(leaf.t)
        if bad:
            steps = sorted(set(bad))
            chk.fail(STEP_PROOF_INVALID, f"{len(steps)} step proof(s) fail against the "
                                         f"on-chain root, steps {steps[:12]}")
        if commitment.root != chain_root:
            chk.fail(ROOT_MISMATCH, f"root recomputed from the package leaves "
                                    f"{to_hex(commitment.root)} != on chain {to_hex(chain_root)}")
        meta_proofs = pkg.commitment.get("meta_proofs") or {}
        bad_meta: list[str] = []
        for key in META_KEYS:
            raw = meta_proofs.get(key)
            try:
                proof = [from_hex(p) for p in raw] if raw is not None else None
            except (TypeError, ValueError):
                proof = None
            if proof is None or not verify(proof, chain_root, commitment.meta_leaf(key).hash()):
                bad_meta.append(key)
        if bad_meta:
            chk.fail(META_PROOF_INVALID, f"meta proofs fail for {bad_meta}")

    def _check_report(
        self, pkg: PlanPackage, commitment: PlanCommitment, chain_report_hash: bytes,
        chk: _Checks,
    ) -> dict[str, Any] | None:
        """Report bytes hash to the proven REPORT value and the chain; report is feasible."""
        proven = commitment.meta.report_hash
        data = bytes(pkg.report) if pkg.report else None
        if data is None and self.store is not None:
            try:
                data = self.store.get(proven)
            except (KeyError, ValueError):
                data = None
        if data is None:
            chk.fail(REPORT_MISSING, f"no report artifact for {proven.hex()}")
            return None
        digest = hashlib.sha256(data).digest()
        if digest != proven or digest != chain_report_hash:
            chk.fail(REPORT_HASH_MISMATCH, f"sha256(report) {digest.hex()} != committed "
                                           f"REPORT {proven.hex()} / on chain "
                                           f"{chain_report_hash.hex()}")
            return None
        try:
            report = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            chk.fail(MALFORMED, f"report is not JSON: {exc}")
            return None
        if not isinstance(report, dict):
            chk.fail(MALFORMED, "report is not a JSON object")
            return None
        if self.store is not None:
            self.store.put_bytes(data)  # keep the proven report for auditors
        reasons: list[str] = []
        if report.get("feasible") is not True:
            reasons.append("report says infeasible")
        for key in ("max_margin", "max_action_bound_margin"):
            v = report.get(key)
            if v is None:
                if key == "max_margin":  # the contract needs it: fail closed when absent
                    reasons.append("report has no max_margin")
                continue
            if (isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v)
                    or not v <= self.threshold):
                reasons.append(f"{key} {v!r} is not a number <= threshold {self.threshold}")
        if reasons:
            chk.fail(REPORT_INFEASIBLE, "; ".join(reasons))
            return None
        return report

    def _activate(self, plan: LoadedPlan) -> str:
        """Make ``plan`` current: close the superseded plan and mark the new one executing.
        Ledger failures here are bookkeeping only (the plan is verified) and are reported in
        the returned detail and as alarms."""
        notes: list[str] = []
        prev = self._plan
        if self.close_superseded and prev is not None and prev.plan_id != plan.plan_id:
            try:
                self.ledger.close(prev.plan_id, sender=self.sender)
                notes.append(f"closed superseded {to_hex(prev.plan_id)}")
            except Exception as exc:  # noqa: BLE001
                notes.append(f"close of {to_hex(prev.plan_id)} failed: {exc}")
                self._record(GateEvent(kind="close", ok=False, reason=LEDGER_ERROR,
                                       plan_id=to_hex(prev.plan_id), detail=str(exc)),
                             alarm=True)
        if self.mark_executing:
            try:
                if int(self.ledger.plan_status(plan.plan_id)) == 1:  # AUTHORISED
                    self.ledger.mark_executing(plan.plan_id, sender=self.sender)
                    notes.append("marked executing")
            except Exception as exc:  # noqa: BLE001
                notes.append(f"markExecuting failed: {exc}")
                self._record(GateEvent(kind="mark_executing", ok=False, reason=LEDGER_ERROR,
                                       plan_id=to_hex(plan.plan_id), detail=str(exc)),
                             alarm=True)
        self._plan = plan
        self._fallback_reason = NO_PLAN
        pkg = plan.package
        order = (pkg.date, pkg.start_step, pkg.revision)
        if self._latest is None or order > self._latest:
            self._latest, self._latest_pid = order, plan.plan_id
        return "; ".join(notes)

    def _backoff(self, k: int) -> float:
        return self.rpc_backoff_s[min(k, len(self.rpc_backoff_s) - 1)]

    def _is_executable_retry(self, pid: bytes, now: int) -> tuple[bool, list[str]]:
        """Read-only ``isExecutable`` with a bounded retry on transient RPC errors only.
        Returns (answer, notes on failed attempts); re-raises the last error when every
        attempt failed or immediately for a non-transient error."""
        notes: list[str] = []
        for k in range(self.rpc_retries):
            try:
                return bool(self.ledger.is_executable(pid, now)), notes
            except Exception as exc:
                notes.append(f"attempt {k + 1}: {type(exc).__name__}: {exc}")
                if not _is_transient(exc) or k == self.rpc_retries - 1:
                    exc.add_note("; ".join(notes))
                    raise
                time.sleep(self._backoff(k))
        raise AssertionError("unreachable")  # pragma: no cover

    # ---- dispatch --------------------------------------------------------------------------
    def dispatch(self, t: int, now_ts: int | None = None) -> np.ndarray:
        """Setpoint row [D_U] for step ``t`` (physical units).

        The committed setpoint of the loaded plan, or the safe schedule's row when no plan is
        loaded (failed load), ``t`` is not committed, or (with ``now_ts``, Unix s) the plan's
        validity window has passed or the chain no longer considers it executable (e.g.
        revoked mid-execution; then the plan is dropped). Every call is logged; a fallback
        caused at dispatch time also raises an alarm.
        """
        t0 = time.perf_counter()
        ti = int(t)
        if not 0 <= ti < self.horizon:
            raise ValueError(f"step {ti} outside 0..{self.horizon - 1}")
        plan = self._plan
        reason, alarm, detail = OK, False, ""
        if plan is None:
            reason = self._fallback_reason
        elif not plan.covers(ti):
            reason, alarm = STEP_NOT_COMMITTED, True
        elif now_ts is not None:
            now = int(now_ts)
            if now >= plan.valid_to:
                reason, alarm = EXPIRED, True
            elif now < plan.valid_from:
                reason, alarm = NOT_YET_VALID, True
            elif (self.check_plan_day and plan.day_start is not None
                  and plan.day_end is not None and not plan.day_start <= now < plan.day_end):
                reason, alarm = WRONG_DAY, True
            elif self.recheck_chain:
                try:
                    executable, notes = self._is_executable_retry(plan.plan_id, now)
                    if notes:  # recovered after transient errors: keep the plan, log them
                        detail = "isExecutable retried: " + "; ".join(notes)
                    if not executable:  # a definitive answer: never retried
                        st = int(self.ledger.plan_status(plan.plan_id))
                        reason = {3: REPLAYED_CLOSED, 4: REVOKED}.get(st, NOT_ON_CHAIN)
                        alarm = True
                except Exception as exc:  # noqa: BLE001 - cannot confirm: fail closed
                    reason, alarm = LEDGER_ERROR, True
                    extra = "; ".join(getattr(exc, "__notes__", []) or [])
                    detail = f"{type(exc).__name__}: {exc}" + (f" ({extra})" if extra else "")
            if reason != OK:  # the plan is no longer executable: drop it
                self._plan = None
                self._fallback_reason = reason
        if reason == OK:
            assert plan is not None
            u = plan.commitment.setpoint(ti)
            source = "plan"
        else:
            if self._safe is None:
                raise GateError(f"fallback needed at step {ti} ({reason}) but no safe "
                                "schedule is set")
            u = self._safe[ti].copy()
            source = "safe"
        self._record(
            GateEvent(kind="dispatch", ok=reason == OK, reason=reason,
                      plan_id=None if plan is None else to_hex(plan.plan_id), t=ti,
                      now_ts=None if now_ts is None else int(now_ts), source=source,
                      detail=detail, wall_s=time.perf_counter() - t0,
                      u=tuple(float(v) for v in u)),
            alarm=alarm,
        )
        return u

    def close(self) -> bool:
        """Close the current plan on chain (end of day) and return to the safe schedule.
        Returns True when the close transaction succeeded."""
        plan = self._plan
        if plan is None:
            return False
        ok, detail = True, ""
        try:
            self.ledger.close(plan.plan_id, sender=self.sender)
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, str(exc)
        self._plan = None
        self._fallback_reason = NO_PLAN
        self._record(GateEvent(kind="close", ok=ok, reason=OK if ok else LEDGER_ERROR,
                               plan_id=to_hex(plan.plan_id), detail=detail), alarm=not ok)
        return ok

    # ---- reporting -------------------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        """Counts of loads / refusals by reason and dispatches by source (JSON-ready)."""
        loads = [e for e in self.log if e.kind == "load"]
        disp = [e for e in self.log if e.kind == "dispatch"]
        by_reason: dict[str, int] = {}
        for e in loads:
            if not e.ok:
                by_reason[e.reason] = by_reason.get(e.reason, 0) + 1
        load_s = [e.wall_s for e in loads]
        return {
            "loads": len(loads),
            "loads_ok": sum(e.ok for e in loads),
            "refusals_by_reason": by_reason,
            "dispatches": len(disp),
            "dispatches_plan": sum(e.source == "plan" for e in disp),
            "dispatches_safe": sum(e.source == "safe" for e in disp),
            "alarms": len(self.alarms),
            "mean_load_s": float(np.mean(load_s)) if load_s else None,
            "max_load_s": float(np.max(load_s)) if load_s else None,
        }

    def export_log(self, path: str | Path) -> Path:
        """Write every gate event, the alarms and :meth:`stats` as JSON."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "site": self.site,
            "chain_id": self.chain_id,
            "verifying_contract": self.verifying_contract,
            "threshold": self.threshold,
            "events": [e.to_dict() for e in self.log],
            "alarms": [e.to_dict() for e in self.alarms],
            "stats": self.stats(),
        }
        p.write_text(json.dumps(doc, indent=1, default=str))
        return p


def _is_transient(exc: BaseException) -> bool:
    """True for RPC / transport errors worth retrying (timeouts, dropped connections);
    never for a contract revert or a malformed answer."""
    if type(exc).__name__ == "LedgerRevert":
        return False
    if isinstance(exc, ConnectionError | TimeoutError | OSError):
        return True
    mod = type(exc).__module__
    if mod.startswith(("requests", "urllib3", "aiohttp", "http.client")):
        return True
    names = " ".join(c.__name__ for c in type(exc).__mro__)
    return any(w in names for w in ("Timeout", "TimeExhausted", "Connection"))


def _is_ledger_error(exc: BaseException) -> bool:
    """True for errors raised while talking to the chain (web3 / ledger client)."""
    mod = type(exc).__module__
    return mod.startswith(("web3", "eth_tester", "requests", "veritwin.ledger.chain")) or isinstance(
        exc, ConnectionError | TimeoutError)


__all__ = [
    "REASONS",
    "ExecutionGate",
    "GateDecision",
    "GateError",
    "GateEvent",
    "LoadedPlan",
]
