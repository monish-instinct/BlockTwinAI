"""Plan governance (M9): approval policy, plan packages and the authoriser that signs them.

Flow (docs/PHASE2_6_DESIGN.md, INT-a): the planner (INT-b) produces a plan bundle (full-day
setpoints with the executed prefix, the twin's predicted states and grid import, the twin's
constraint report, deviation bands and the provenance hashes). :class:`Authoriser` turns it
into a :class:`PlanPackage`:

1. the report gets the per-step grid prediction (``encoding.with_grid_prediction``) and is
   stored in the content-addressed :class:`~veritwin.ledger.artifacts.ArtifactStore`; its sha256
   is the REPORT meta value;
2. steps ``start_step..T-1`` are committed (``encoding.build_plan_commitment``) under the plan
   root ``R = h(S, V)`` together with the MODEL / TWIN / REPORT / INPUTS digests;
3. :class:`ApprovalPolicy` decides ``"auto"`` (signed now) or ``"pending"`` (left for a human,
   e.g. the dashboard's Approvals page, which calls :meth:`Authoriser.approve`);
4. the EIP-712 ``PlanApproval`` is signed with the approver key (``signing.sign_approval``).

:func:`commit_package` then sends the signed approval to ``DecisionRegistry.commit``; the
execution gate (:mod:`veritwin.gate`) re-checks everything from the package and the chain.

The package's wire form (:meth:`PlanPackage.to_dict`) carries the commitment *with* its roots
and proofs, the approval, the signature and the canonical report bytes. Nothing in it is
trusted by the gate: roots are recomputed, proofs are verified against the on-chain root and
the report is re-hashed.

Units: setpoints and states in the physical units of ``veritwin.schema`` (kW, kW_th, degC,
fractions, units), costs in INR, times in Unix seconds (UTC), digests as 32-byte values or
64-char hex.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from veritwin.config_defaults import GATE_MARGIN_THRESHOLD
from veritwin.ledger.artifacts import ArtifactStore, canonical_json, sha256_hex
from veritwin.ledger.encoding import (
    D_BAND,
    MetaValues,
    PlanCommitment,
    build_plan_commitment,
    normalise_date,
    plan_id,
    to_bytes32,
    with_grid_prediction,
)
from veritwin.ledger.merkle import to_hex
from veritwin.ledger.signing import PlanApproval, recover_approver, sign_approval
from veritwin.schema import D_U, D_X
from veritwin.spec import PlantSpec

ApprovalStatus = Literal["auto", "pending", "approved", "rejected"]

# ---- deviation bands ---------------------------------------------------------------------------

DEFAULT_BAND_GRID_FRAC = 0.15
"""Default allowed |grid import deviation| as a fraction of the grid import limit (kW/kW)."""
DEFAULT_BAND_TES_SOC = 0.08
"""Default allowed |tank SOC deviation|, fraction of capacity."""
DEFAULT_BAND_BAT_SOC = 0.05
"""Default allowed |battery SOC deviation|, fraction of capacity."""


def default_bands(spec: PlantSpec) -> np.ndarray:
    """Allowed deviation [3] of (p_grid_kw kW, tes_soc, bat_soc) used when a bundle has none.

    The grid band covers base-load noise plus the forecast errors of PV and space cooling
    (``spec.faults``); planners should pass bands sized from their own forecast uncertainty.
    """
    return np.array(
        [
            DEFAULT_BAND_GRID_FRAC * spec.grid.import_limit_kw,
            DEFAULT_BAND_TES_SOC,
            DEFAULT_BAND_BAT_SOC,
        ]
    )


# ---- bundle interface ------------------------------------------------------------------------


@runtime_checkable
class BundleLike(Protocol):
    """What the authoriser needs from a planner's ``PlanBundle`` (INT-b).

    Attributes:
        u: setpoints [T, D_U] for the whole day, executed prefix included, physical units.
        start_step: first step the plan decides (rows ``< start_step`` are not committed).
        states: predicted twin states [T+1, D_X] (``RolloutResult.states`` layout of one plan).
        outputs: twin outputs, at least ``"p_grid_kw"`` [T] in kW.
        report: the twin's constraint report (``RolloutResult.report``: ``feasible``,
            ``max_margin``, ``min_slack``, ``total_cost_inr`` ...), JSON-serialisable.
        bands: allowed deviation of (p_grid_kw, tes_soc, bat_soc), [3] or [T, 3], or None.
        model_hash: sha256 hex of the generator checkpoint (any 32-byte digest).
        twin_version: twin version hash (sha256 hex).
        inputs_hash: sha256 hex of the canonical inputs snapshot.
    """

    u: Any
    start_step: int
    states: Any
    outputs: Any
    report: Any
    bands: Any
    model_hash: Any
    twin_version: Any
    inputs_hash: Any


@dataclass
class CommitBundle:
    """Minimal concrete :class:`BundleLike` (also used for the safe schedule and in tests)."""

    u: np.ndarray
    start_step: int
    states: np.ndarray
    outputs: dict[str, np.ndarray]
    report: dict[str, Any]
    bands: np.ndarray | None
    model_hash: str
    twin_version: str
    inputs_hash: str
    date: str | None = None
    inputs: dict[str, Any] | None = None

    @classmethod
    def from_rollout(
        cls,
        u_full: np.ndarray,
        result: Any,
        *,
        start_step: int,
        model_hash: str | bytes,
        twin_version: str | bytes,
        inputs: Mapping[str, Any] | None = None,
        bands: np.ndarray | None = None,
        date: Any = None,
        index: int = 0,
    ) -> CommitBundle:
        """Bundle for plan ``index`` of a twin ``RolloutResult``.

        ``u_full`` [T, D_U] holds the whole day; ``inputs`` (any JSON-serialisable snapshot of
        what the plan was computed from: x_start, context, quotas ...) is hashed into INPUTS.
        """
        states = result.states[index].detach().cpu().numpy()
        outputs = {k: v[index].detach().cpu().numpy() for k, v in result.outputs.items()}
        snap = dict(inputs) if inputs is not None else {"start_step": int(start_step)}
        return cls(
            u=np.asarray(u_full, dtype=np.float64),
            start_step=int(start_step),
            states=states,
            outputs=outputs,
            report=result.report(index),
            bands=None if bands is None else np.asarray(bands, dtype=np.float64),
            model_hash=_hex(model_hash),
            twin_version=_hex(twin_version),
            inputs_hash=sha256_hex(canonical_json(snap)),
            date=None if date is None else normalise_date(date),
            inputs=snap,
        )


def _hex(v: str | bytes) -> str:
    """64-char lowercase hex (no prefix) of a 32-byte digest given as bytes or hex."""
    return to_bytes32(v).hex()


def text_digest(text: str) -> str:
    """sha256 hex of a UTF-8 label, e.g. the MODEL digest of a non-learned planner
    (``text_digest("veritwin.baselines.rule_based")`` for the safe schedule)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _field(bundle: Any, name: str, default: Any = None) -> Any:
    if isinstance(bundle, Mapping):
        return bundle.get(name, default)
    return getattr(bundle, name, default)


def _as_numpy(v: Any) -> np.ndarray:
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    return np.asarray(v, dtype=np.float64)


# ---- replay inputs (independent report re-verification by the gate) ---------------------------

REPLAY_KEY = "replay"
"""Key of the INPUTS snapshot holding what the gate needs to re-run the twin rollout."""
REPLAY_FORMAT = "veritwin.replay/1"


def replay_section(day: Any) -> dict[str, Any]:
    """The part of a ``DayContext`` the twin rollout depends on, JSON-ready: the planner's
    forecast context [T, D_C] (``day.context_array("frame")``, schema.CONTEXT order), the
    allowed-step masks per machine, quotas and deadlines. Stored in the INPUTS snapshot under
    :data:`REPLAY_KEY`, it lets :class:`veritwin.gate.ExecutionGate` recompute the report."""
    ctx = np.asarray(day.context_array("frame"), dtype=np.float64)
    return {
        "format": REPLAY_FORMAT,
        "context": ctx.tolist(),
        "allowed_steps": {k: [bool(b) for b in np.asarray(v, dtype=bool)]
                          for k, v in sorted(day.allowed_steps.items())},
        "quotas": {k: float(v) for k, v in day.quotas.items()},
        "deadline_step": {k: int(v) for k, v in day.deadline_step.items()},
    }


def with_replay(inputs: Mapping[str, Any] | None, day: Any, *, start_step: int,
                x_start: Any) -> dict[str, Any]:
    """``inputs`` (the planner's snapshot, or {}) plus the replay section, ``start_step`` and
    ``x_start`` (state [D_X] at ``start_step``) when the snapshot lacks them."""
    out = dict(inputs or {})
    out.setdefault("start_step", int(start_step))
    if "x_start" not in out:
        out["x_start"] = [float(v) for v in _as_numpy(x_start).reshape(D_X)]
    out[REPLAY_KEY] = replay_section(day)
    return out


# ---- approval policy ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ApprovalDecision:
    """Outcome of :meth:`ApprovalPolicy.decide`.

    ``status`` is ``"auto"`` (sign now) or ``"pending"`` (needs a human approver);
    ``reasons`` lists every rule that blocked auto-approval (empty when auto).
    """

    status: ApprovalStatus
    reasons: tuple[str, ...] = ()
    min_slack: float | None = None
    cost_inr: float | None = None
    safe_cost_inr: float | None = None

    @property
    def auto(self) -> bool:
        return self.status == "auto"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reasons": list(self.reasons),
            "min_slack": self.min_slack,
            "cost_inr": self.cost_inr,
            "safe_cost_inr": self.safe_cost_inr,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ApprovalDecision:
        return cls(
            status=d["status"],
            reasons=tuple(d.get("reasons", ())),
            min_slack=d.get("min_slack"),
            cost_inr=d.get("cost_inr"),
            safe_cost_inr=d.get("safe_cost_inr"),
        )


@dataclass(frozen=True)
class ApprovalPolicy:
    """When a plan may be authorised without a human.

    Auto-approve when the twin report is feasible, its minimum normalised slack is at least
    ``auto_min_slack`` and its predicted total cost (INR) is at most
    ``max_cost_ratio_vs_safe`` x the safe schedule's predicted cost. Anything else is
    ``"pending"``. Without a safe-schedule cost the cost rule cannot be checked and the plan is
    pending too (fail safe), unless ``require_safe_cost=False``.

    Args:
        auto_min_slack: smallest ``report["min_slack"]`` accepted, normalised margin units.
        max_cost_ratio_vs_safe: largest accepted cost / safe-schedule cost, -.
        require_safe_cost: treat a missing safe-schedule cost as a reason for "pending".
        max_margin: largest accepted ``report["max_margin"]`` when the report carries one
            (the gate's ``GATE_MARGIN_THRESHOLD`` by default), normalised margin units.

    Fail safe: ``feasible`` must be literally ``True``; a non-finite cost, safe cost, slack or
    margin never auto-approves.
    """

    auto_min_slack: float = 0.05
    max_cost_ratio_vs_safe: float = 1.0
    require_safe_cost: bool = True
    max_margin: float = GATE_MARGIN_THRESHOLD

    def decide(
        self, report: Mapping[str, Any], safe_cost_inr: float | None = None
    ) -> ApprovalDecision:
        """Apply the policy to a twin report (``RolloutResult.report`` layout)."""
        reasons: list[str] = []
        if report.get("feasible", False) is not True:  # "false", 1, None ... never auto
            reasons.append("report_infeasible")
        margin = _finite_or_none(report.get("max_margin"))
        if "max_margin" in report and (margin is None or not margin <= self.max_margin):
            reasons.append("margin_above_threshold")
        slack = report.get("min_slack")
        slack_f = _finite_or_none(slack)
        if slack_f is None or slack_f < self.auto_min_slack:
            reasons.append("slack_below_auto_min")
        cost_f = _finite_or_none(report.get("total_cost_inr"))
        safe_f = _finite_or_none(safe_cost_inr)
        if safe_cost_inr is None or safe_f is None:
            if self.require_safe_cost or safe_cost_inr is not None:
                reasons.append("no_safe_cost")
        elif cost_f is None or not cost_f <= self.max_cost_ratio_vs_safe * safe_f:
            reasons.append("cost_above_safe_ratio")
        return ApprovalDecision(
            status="auto" if not reasons else "pending",
            reasons=tuple(reasons),
            min_slack=slack_f,
            cost_inr=cost_f,
            safe_cost_inr=safe_f,
        )


def _finite_or_none(v: Any) -> float | None:
    """``float(v)`` when ``v`` is a finite real number (not a bool), else None."""
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


# ---- plan package --------------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanPackage:
    """Everything the execution gate and the monitor need about one plan, in wire form.

    ``commitment`` is ``PlanCommitment.to_dict(with_proofs=True)`` (fixed-point leaves, the
    declared roots and every proof as hex); ``approval`` is ``PlanApproval.to_dict()``;
    ``report`` the canonical report JSON bytes whose sha256 is the REPORT meta value.
    ``signature`` is None while the plan is pending.
    """

    site: str
    date: str
    start_step: int
    revision: int
    plan_id: str  # 0x hex
    commitment: dict[str, Any]
    approval: dict[str, Any]
    signature: str | None  # 0x hex, 65 bytes
    report: bytes
    decision: ApprovalDecision
    approver: str | None = None  # checksum address of the signer (informative)

    @property
    def status(self) -> ApprovalStatus:
        if self.signature is not None:
            return "auto" if self.decision.auto else "approved"
        return self.decision.status

    @property
    def signed(self) -> bool:
        return self.signature is not None

    @property
    def plan_id_bytes(self) -> bytes:
        return to_bytes32(self.plan_id)

    def plan_commitment(self, horizon: int | None = None) -> PlanCommitment:
        """Rebuild the commitment from its leaves (declared roots and proofs are ignored)."""
        return PlanCommitment.from_dict(self.commitment, horizon=horizon)

    def plan_approval(self) -> PlanApproval:
        return PlanApproval.from_dict(self.approval)

    def report_dict(self) -> dict[str, Any]:
        out = json.loads(self.report.decode("utf-8"))
        if not isinstance(out, dict):
            raise ValueError("report must be a JSON object")  # noqa: TRY004
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "veritwin.plan_package/1",
            "site": self.site,
            "date": self.date,
            "start_step": self.start_step,
            "revision": self.revision,
            "plan_id": self.plan_id,
            "commitment": self.commitment,
            "approval": self.approval,
            "signature": self.signature,
            "report": self.report.decode("ascii"),
            "decision": self.decision.to_dict(),
            "approver": self.approver,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PlanPackage:
        rep = d["report"]
        return cls(
            site=str(d["site"]),
            date=str(d["date"]),
            start_step=int(d["start_step"]),
            revision=int(d["revision"]),
            plan_id=str(d["plan_id"]),
            commitment=dict(d["commitment"]),
            approval=dict(d["approval"]),
            signature=None if d.get("signature") is None else str(d["signature"]),
            report=rep.encode("ascii") if isinstance(rep, str) else bytes(rep),
            decision=ApprovalDecision.from_dict(d["decision"]),
            approver=d.get("approver"),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> PlanPackage:
        return cls.from_dict(json.loads(text))


# ---- authoriser ----------------------------------------------------------------------------------


class Authoriser:
    """Builds, judges and signs plan packages for one site and one DecisionRegistry.

    Args:
        key: approver private key (hex, bytes, ``LocalAccount`` or ``signing.DevKey``); its
            address must hold ``APPROVER_ROLE`` for the commit to succeed.
        spec: plant specification (site name, horizon, default bands).
        chain_id, verifying_contract: EIP-712 domain of the DecisionRegistry.
        store: artifact store receiving the report and inputs snapshot.
        policy: auto-approval policy (default :class:`ApprovalPolicy`).
    """

    def __init__(
        self,
        key: Any,
        spec: PlantSpec,
        *,
        chain_id: int,
        verifying_contract: str,
        store: ArtifactStore,
        policy: ApprovalPolicy | None = None,
    ) -> None:
        self.key = key
        self.spec = spec
        self.chain_id = int(chain_id)
        self.verifying_contract = str(verifying_contract)
        self.store = store
        self.policy = ApprovalPolicy() if policy is None else policy
        self.site = spec.site.name
        self.horizon = int(spec.time.horizon_steps)

    @classmethod
    def for_ledger(
        cls,
        ledger: Any,
        key: Any,
        spec: PlantSpec,
        *,
        store: ArtifactStore,
        policy: ApprovalPolicy | None = None,
    ) -> Authoriser:
        """Authoriser bound to the EIP-712 domain of a deployed ``chain.Ledger``."""
        dom = ledger.eip712_domain()
        return cls(
            key,
            spec,
            chain_id=int(dom["chainId"]),
            verifying_contract=str(dom["verifyingContract"]),
            store=store,
            policy=policy,
        )

    # -- building ----------------------------------------------------------------------------
    def prepare(
        self,
        bundle: Any,
        *,
        valid_from: int,
        valid_to: int,
        revision: int = 0,
        date: Any = None,
        safe_cost_inr: float | None = None,
        day: Any = None,
    ) -> PlanPackage:
        """Commit ``bundle`` and judge it with the policy, without signing.

        ``valid_from``/``valid_to`` are Unix seconds; ``date`` (default ``bundle.date``) is the
        plan day hashed into the plan id; ``revision`` counts re-plans of the same
        (date, start_step).

        ``day`` (the ``DayContext`` the planner saw, e.g. ``planner_view(day)``) adds the
        :func:`replay_section` to the INPUTS snapshot (unless it already has one) so the gate
        can re-run the twin; the INPUTS value is then the sha256 of the extended snapshot.
        Without a replay section the gate's report re-verification refuses the plan.
        """
        H = self.horizon
        start = int(_field(bundle, "start_step"))
        plan_date = date if date is not None else _field(bundle, "date")
        if plan_date is None:
            raise ValueError("the plan date is needed (pass date= or set bundle.date)")
        u = _as_numpy(_field(bundle, "u"))
        if u.shape != (H, D_U):
            raise ValueError(f"bundle.u must be the full day [{H}, {D_U}], got {u.shape}")
        states = _as_numpy(_field(bundle, "states"))
        if states.shape not in ((H + 1, D_X), (H, D_X)):
            raise ValueError(f"bundle.states must be [{H + 1}, {D_X}], got {states.shape}")
        outputs = _field(bundle, "outputs") or {}
        if "p_grid_kw" not in outputs:
            raise ValueError("bundle.outputs needs 'p_grid_kw' (the committed grid reference)")
        p_grid = _as_numpy(outputs["p_grid_kw"]).reshape(-1)
        bands = _field(bundle, "bands")
        band = default_bands(self.spec) if bands is None else _as_numpy(bands)
        if band.shape not in ((D_BAND,), (H, D_BAND)):
            raise ValueError(f"bands must be [{D_BAND}] or [{H}, {D_BAND}], got {band.shape}")

        report = with_grid_prediction(dict(_field(bundle, "report") or {}), p_grid, horizon=H)
        report_hash = self.store.put_json(report)
        report_bytes = canonical_json(report)
        inputs = _field(bundle, "inputs")
        inputs_hash = _field(bundle, "inputs_hash")
        if inputs is not None and _hex(inputs_hash) != sha256_hex(canonical_json(inputs)):
            raise ValueError("bundle.inputs_hash is not the sha256 of the canonical inputs")
        if day is None:
            day = _field(bundle, "day")
        if day is not None and REPLAY_KEY not in (inputs or {}):
            x_start = (inputs or {}).get("x_start")
            if x_start is None:
                x_start = _as_numpy(states)[start]
            inputs = with_replay(inputs, day, start_step=start, x_start=x_start)
            inputs_hash = sha256_hex(canonical_json(inputs))
        if inputs is not None:
            self.store.put_json(inputs)
        meta = MetaValues(
            model_hash=_field(bundle, "model_hash"),
            twin_version=_field(bundle, "twin_version"),
            report_hash=report_hash,
            inputs_hash=inputs_hash,
        )
        commitment = build_plan_commitment(
            u, states, band, start_step=start, meta=meta, horizon=H, layout="full"
        )
        pid = plan_id(self.site, plan_date, start, revision)
        approval = PlanApproval.from_commitment(pid, commitment, int(valid_from), int(valid_to))
        decision = self.policy.decide(report, safe_cost_inr)
        return PlanPackage(
            site=self.site,
            date=normalise_date(plan_date),
            start_step=start,
            revision=int(revision),
            plan_id=to_hex(pid),
            commitment=commitment.to_dict(with_proofs=True),
            approval=approval.to_dict(),
            signature=None,
            report=report_bytes,
            decision=decision,
        )

    def approve(self, package: PlanPackage) -> PlanPackage:
        """Sign ``package`` (a human approval of a pending plan, or the auto path)."""
        approval = package.plan_approval()
        sig = sign_approval(
            self.key, approval, chain_id=self.chain_id, verifying_contract=self.verifying_contract
        )
        signer = recover_approver(
            sig, approval, chain_id=self.chain_id, verifying_contract=self.verifying_contract
        )
        return replace(package, signature=to_hex_sig(sig), approver=signer)

    def sign(
        self,
        bundle: Any,
        *,
        valid_from: int,
        valid_to: int,
        revision: int = 0,
        date: Any = None,
        safe_cost_inr: float | None = None,
        force: bool = False,
        day: Any = None,
    ) -> PlanPackage:
        """:meth:`prepare` then sign when the policy auto-approves (or ``force``, i.e. a human
        approver already accepted it). A pending package comes back unsigned."""
        pkg = self.prepare(
            bundle,
            valid_from=valid_from,
            valid_to=valid_to,
            revision=revision,
            date=date,
            safe_cost_inr=safe_cost_inr,
            day=day,
        )
        if pkg.decision.auto or force:
            return self.approve(pkg)
        return pkg


def to_hex_sig(sig: bytes) -> str:
    """``0x`` hex of a signature."""
    return "0x" + bytes(sig).hex()


def commit_package(
    ledger: Any, package: PlanPackage, *, sender: Any = "committer", wait: bool = True
) -> Any:
    """``DecisionRegistry.commit`` of a signed package; returns the ledger ``CallRecord``.

    Raises ``ValueError`` for an unsigned (pending) package; the contract reverts
    (``LedgerRevert``) when the signer lacks ``APPROVER_ROLE`` or the plan id already exists.
    """
    if package.signature is None:
        raise ValueError(f"plan {package.plan_id} is pending approval and cannot be committed")
    return ledger.commit_approval(
        package.plan_approval(), bytes.fromhex(package.signature[2:]), sender=sender, wait=wait
    )


def day_start_ts(spec: PlantSpec, date: Any) -> int:
    """Unix seconds of 00:00 local time (``spec.site.timezone``) on ``date``."""
    ts = pd.Timestamp(normalise_date(date)).tz_localize(spec.site.timezone)
    return int(ts.timestamp())


def step_ts(spec: PlantSpec, date: Any, step: int) -> int:
    """Unix seconds of the start of ``step`` (0..T) of ``date``."""
    return day_start_ts(spec, date) + int(step) * spec.time.step_minutes * 60


__all__ = [
    "DEFAULT_BAND_BAT_SOC",
    "DEFAULT_BAND_GRID_FRAC",
    "DEFAULT_BAND_TES_SOC",
    "REPLAY_KEY",
    "ApprovalDecision",
    "ApprovalPolicy",
    "ApprovalStatus",
    "Authoriser",
    "BundleLike",
    "CommitBundle",
    "PlanPackage",
    "commit_package",
    "day_start_ts",
    "default_bands",
    "replay_section",
    "step_ts",
    "text_digest",
    "to_hex_sig",
    "with_replay",
]
