"""Execution gate (M12) against the in-process chain: every attack is blocked, normal runs pass.

Each attack test builds a correctly authorised and committed plan, tampers with one thing and
checks that ``ExecutionGate.load`` refuses it with the right reason, raises an alarm and that
``dispatch`` then serves the safe schedule. Offline (eth-tester backend, synthetic weather).
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.twin.plans import feasible_plan
from veritwin import gate as G
from veritwin.baselines.rule_based import RuleBasedController
from veritwin.context.scenarios import make_day
from veritwin.governance import (
    ApprovalPolicy,
    Authoriser,
    CommitBundle,
    PlanPackage,
    commit_package,
    day_start_ts,
    step_ts,
    text_digest,
)
from veritwin.ledger.artifacts import ArtifactStore, canonical_json
from veritwin.ledger.chain import Ledger, LedgerRevert
from veritwin.ledger.signing import PlanApproval, sign_approval
from veritwin.schema import DayContext
from veritwin.spec import PlantSpec, load_spec
from veritwin.twin.model import RolloutResult, TwinModel, initial_state

DATE = "2025-05-01"
MODEL_HASH = text_digest("veritwin.gen.test_model")
OTHER_MODEL_HASH = text_digest("veritwin.gen.swapped_model")


@dataclass
class Env:
    """Shared test environment: plant, twin, a feasible plan, the safe schedule and a chain."""

    spec: PlantSpec
    day: DayContext
    twin: TwinModel
    u: np.ndarray  # feasible full-day plan [T, D_U]
    result: RolloutResult
    safe: np.ndarray  # rule-based safe schedule [T, D_U]
    ledger: Ledger
    store: ArtifactStore
    auth: Authoriser
    t0: int  # Unix s of 00:00 local on DATE
    revision: int = 0

    def next_revision(self) -> int:
        self.revision += 1
        return self.revision

    def bundle(self, start_step: int = 0, *, u: np.ndarray | None = None,
               result: RolloutResult | None = None, model_hash: str = MODEL_HASH
               ) -> CommitBundle:
        return CommitBundle.from_rollout(
            self.u if u is None else u, self.result if result is None else result,
            start_step=start_step, model_hash=model_hash, twin_version=self.twin.version(),
            date=DATE, inputs={"start_step": start_step, "test": True},
        )

    def package(self, start_step: int = 0, *, commit: bool = True, revision: int | None = None,
                bundle: CommitBundle | None = None, valid_from: int | None = None,
                valid_to: int | None = None) -> PlanPackage:
        """A signed (forced) package, committed on chain unless ``commit=False``."""
        rev = self.next_revision() if revision is None else revision
        pkg = self.auth.sign(
            self.bundle(start_step) if bundle is None else bundle,
            valid_from=self.t0 if valid_from is None else valid_from,
            valid_to=self.t0 + 86_400 if valid_to is None else valid_to,
            revision=rev, force=True, day=self.day,
        )
        if commit:
            commit_package(self.ledger, pkg)
        return pkg

    def gate(self, **kw: object) -> G.ExecutionGate:
        kw.setdefault("twins", [self.twin])
        return G.ExecutionGate(self.ledger, self.store, self.spec, safe_schedule=self.safe,
                               **kw)  # type: ignore[arg-type]

    def ts(self, t: int) -> int:
        return step_ts(self.spec, DATE, t)


def make_env(tmp: Path) -> Env:
    """Build the environment (twin rollout of a hand-made feasible plan, tester chain)."""
    spec = load_spec()
    day = make_day(spec, DATE, seed=1, forecast_noise=False)
    ctx = day.context_array()
    x0 = initial_state(spec)
    twin = TwinModel(spec)
    u = feasible_plan(spec, ctx)
    with torch.no_grad():
        result = twin.rollout(torch.tensor(u)[None], x0, ctx, day)
    assert result.report(0)["feasible"]
    safe = RuleBasedController(spec).plan(day, x0, 0)
    ledger = Ledger.connect("tester")
    ledger.deploy(approvers=("approver0", "approver1"))
    store = ArtifactStore(tmp / "artifacts")
    auth = Authoriser.for_ledger(ledger, ledger.accounts["approver0"], spec, store=store,
                                 policy=ApprovalPolicy(require_safe_cost=False))
    return Env(spec, day, twin, u, result, safe, ledger, store, auth, day_start_ts(spec, DATE))


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Env:
    return make_env(tmp_path_factory.mktemp("gate"))


def assert_blocked(env: Env, gate: G.ExecutionGate, decision: G.GateDecision, reason: str,
                   t: int = 10) -> None:
    """The load was refused for ``reason``, alarmed, and dispatch serves the safe schedule."""
    assert not decision.ok
    assert decision.reason == reason, decision.failures
    assert gate.plan is None
    assert gate.alarms and gate.alarms[-1].kind == "load" and gate.alarms[-1].reason == reason
    u = gate.dispatch(t, env.ts(t))
    np.testing.assert_array_equal(u, env.safe[t])
    ev = gate.log[-1]
    assert ev.kind == "dispatch" and ev.source == "safe" and ev.reason == reason


# ---- correct plans -------------------------------------------------------------------------------


def test_correct_plan_full_day_zero_false_blocks(env: Env) -> None:
    """Day plan plus replans every 4 h: every load passes, every step dispatches the plan."""
    gate = env.gate()
    pkgs = []
    for s in range(0, env.spec.time.horizon_steps, 16):
        pkg = env.package(s)
        d = gate.load(pkg, env.ts(s))
        assert d.ok, d.failures
        pkgs.append(pkg)
        for t in range(s, s + 16):
            u = gate.dispatch(t, env.ts(t) + 60)
            np.testing.assert_allclose(u, env.u[t], atol=5e-4)  # 1/1000 fixed point
    st = gate.stats()
    assert st["loads_ok"] == st["loads"] == 6
    assert st["dispatches_plan"] == 96 and st["dispatches_safe"] == 0
    assert gate.alarms == []
    # superseded plans were closed on chain, the current one is executing
    for pkg in pkgs[:-1]:
        assert int(env.ledger.plan_status(pkg.plan_id)) == 3
    assert int(env.ledger.plan_status(pkgs[-1].plan_id)) == 2
    assert gate.close()
    assert int(env.ledger.plan_status(pkgs[-1].plan_id)) == 3


def test_load_from_json_wire_form_and_export(env: Env, tmp_path: Path) -> None:
    gate = env.gate()
    pkg = env.package()
    d = gate.load(pkg.to_json(), env.ts(0))
    assert d.ok and d.plan_id == pkg.plan_id
    assert set(d.timings_s) >= {"parse", "chain_status", "signer", "proofs", "report"}
    gate.dispatch(0, env.ts(0))
    out = json.loads(gate.export_log(tmp_path / "gate.json").read_text())
    assert out["stats"]["loads_ok"] == 1 and len(out["events"]) == 2


# ---- attacks -------------------------------------------------------------------------------------


def test_tampered_setpoint_fails_proof(env: Env) -> None:
    pkg = env.package()
    d = pkg.to_dict()
    c = copy.deepcopy(d["commitment"])
    leaf = c["step_leaves"][40]
    leaf["u"][0] += 50_000  # +50 kW_th chiller command at step 40
    d["commitment"] = c
    gate = env.gate()
    dec = gate.load(PlanPackage.from_dict(d), env.ts(0))
    assert_blocked(env, gate, dec, G.STEP_PROOF_INVALID)
    assert G.ROOT_MISMATCH in dec.reasons  # recomputed root differs as well
    assert "40" in dict(dec.failures)[G.STEP_PROOF_INVALID]


def test_wrong_root_alternative_plan(env: Env) -> None:
    """A self-consistent different plan presented under a committed plan's id and signature."""
    pkg = env.package()
    u2 = env.u.copy()
    u2[50:60, 0] += 20.0
    with torch.no_grad():
        res2 = env.twin.rollout(torch.tensor(u2)[None], initial_state(env.spec),
                                env.day.context_array(), env.day)
    other = env.auth.prepare(env.bundle(u=u2, result=res2), valid_from=env.t0,
                             valid_to=env.t0 + 86_400, revision=pkg.revision)
    forged = replace(other, signature=pkg.signature)
    gate = env.gate()
    dec = gate.load(forged, env.ts(0))
    assert_blocked(env, gate, dec, G.ROOT_MISMATCH)


def test_replayed_closed_plan(env: Env) -> None:
    gate = env.gate()
    old = env.package()
    assert gate.load(old, env.ts(0)).ok
    new = env.package(16)
    assert gate.load(new, env.ts(16)).ok  # closes the superseded plan on chain
    dec = gate.load(old, env.ts(17))
    assert_blocked(env, gate, dec, G.REPLAYED_CLOSED, t=17)


def test_revoked_plan(env: Env) -> None:
    pkg = env.package()
    env.ledger.revoke(pkg.plan_id, "drift", sender="committer")
    gate = env.gate()
    assert_blocked(env, gate, gate.load(pkg, env.ts(0)), G.REVOKED)


def test_revoked_during_execution_falls_back(env: Env) -> None:
    gate = env.gate()
    pkg = env.package()
    assert gate.load(pkg, env.ts(0)).ok
    np.testing.assert_allclose(gate.dispatch(5, env.ts(5)), env.u[5], atol=5e-4)
    env.ledger.revoke(pkg.plan_id, "operator", sender="approver0")
    u = gate.dispatch(6, env.ts(6))
    np.testing.assert_array_equal(u, env.safe[6])
    assert gate.alarms[-1].reason == G.REVOKED and gate.plan is None
    np.testing.assert_array_equal(gate.dispatch(7, env.ts(7)), env.safe[7])


def test_expired_window(env: Env) -> None:
    pkg = env.package(valid_to=env.t0 + 4 * 3600)
    gate = env.gate()
    assert_blocked(env, gate, gate.load(pkg, env.t0 + 5 * 3600), G.EXPIRED, t=20)


def test_not_yet_valid_and_expiry_during_dispatch(env: Env) -> None:
    pkg = env.package(valid_from=env.t0 + 3600, valid_to=env.t0 + 2 * 3600)
    gate = env.gate()
    assert_blocked(env, gate, gate.load(pkg, env.t0), G.NOT_YET_VALID, t=0)
    assert gate.load(pkg, env.t0 + 3600).ok
    np.testing.assert_allclose(gate.dispatch(4, env.ts(4)), env.u[4], atol=5e-4)
    np.testing.assert_array_equal(gate.dispatch(8, env.ts(8)), env.safe[8])
    assert gate.alarms[-1].reason == G.EXPIRED


def test_swapped_model_hash(env: Env) -> None:
    pkg = env.package()
    d = pkg.to_dict()
    c = copy.deepcopy(d["commitment"])
    # replace the MODEL meta value and the approval's modelHash with another checkpoint
    model_leaf = next(m for m in c["meta_leaves"] if m["key"] == "MODEL")
    model_leaf["value"] = "0x" + OTHER_MODEL_HASH
    d["commitment"] = c
    d["approval"] = dict(d["approval"], model_hash="0x" + OTHER_MODEL_HASH)
    gate = env.gate()
    dec = gate.load(PlanPackage.from_dict(d), env.ts(0))
    assert_blocked(env, gate, dec, G.MODEL_MISMATCH)


def test_model_not_deployed_at_site(env: Env) -> None:
    """A consistently committed plan from a checkpoint the site does not run."""
    pkg = env.package(bundle=env.bundle(model_hash=OTHER_MODEL_HASH))
    gate = env.gate(expected_model_hashes=[MODEL_HASH])
    assert_blocked(env, gate, gate.load(pkg, env.ts(0)), G.MODEL_MISMATCH)
    ok_gate = env.gate(expected_model_hashes=[MODEL_HASH],
                       expected_twin_versions=[env.twin.version()])
    assert ok_gate.load(env.package(), env.ts(0)).ok


def test_swapped_twin_version(env: Env) -> None:
    pkg = env.package()
    gate = env.gate(expected_twin_versions=[text_digest("recalibrated twin")])
    assert_blocked(env, gate, gate.load(pkg, env.ts(0)), G.TWIN_MISMATCH)


def test_forged_report_hash_mismatch(env: Env) -> None:
    pkg = env.package()
    rep = pkg.report_dict()
    rep["total_cost_inr"] = rep["total_cost_inr"] * 0.5  # "cheaper" plan
    forged = replace(pkg, report=canonical_json(rep))
    gate = env.gate()
    assert_blocked(env, gate, gate.load(forged, env.ts(0)), G.REPORT_HASH_MISMATCH)


def test_report_missing(env: Env, tmp_path: Path) -> None:
    pkg = env.package()
    gate = G.ExecutionGate(env.ledger, ArtifactStore(tmp_path / "empty"), env.spec,
                           safe_schedule=env.safe)
    assert_blocked(env, gate, gate.load(replace(pkg, report=b""), env.ts(0)), G.REPORT_MISSING)
    # with the store that holds the committed report, the same package loads
    assert env.gate().load(replace(pkg, report=b""), env.ts(0)).ok


def test_infeasible_report(env: Env) -> None:
    """An infeasible plan, approved anyway and committed, is still refused by the gate."""
    u_bad = env.u.copy()
    u_bad[:, 0] = 0.0  # chillers off all day: the tank runs empty
    with torch.no_grad():
        res = env.twin.rollout(torch.tensor(u_bad)[None], initial_state(env.spec),
                               env.day.context_array(), env.day)
    assert not res.report(0)["feasible"]
    pkg = env.package(bundle=env.bundle(u=u_bad, result=res))
    assert pkg.decision.status == "pending"  # policy would not have auto-approved
    gate = env.gate()
    dec = gate.load(pkg, env.ts(0))
    assert_blocked(env, gate, dec, G.REPORT_INFEASIBLE)


def test_margin_above_threshold(env: Env) -> None:
    pkg = env.package()
    max_margin = pkg.report_dict()["max_margin"]
    gate = env.gate(threshold=max_margin - 1.0)
    assert_blocked(env, gate, gate.load(pkg, env.ts(0)), G.REPORT_INFEASIBLE)


def test_wrong_signer_signature(env: Env) -> None:
    pkg = env.package()
    dom = env.ledger.eip712_domain()
    sig = sign_approval(env.ledger.accounts["outsider"], pkg.plan_approval(),
                        chain_id=dom["chainId"], verifying_contract=dom["verifyingContract"])
    forged = replace(pkg, signature="0x" + bytes(sig).hex())
    gate = env.gate()
    assert_blocked(env, gate, gate.load(forged, env.ts(0)), G.WRONG_SIGNER)


def test_outsider_cannot_commit(env: Env) -> None:
    auth = Authoriser.for_ledger(env.ledger, env.ledger.accounts["outsider"], env.spec,
                                 store=env.store)
    pkg = auth.sign(env.bundle(), valid_from=env.t0, valid_to=env.t0 + 86_400,
                    revision=env.next_revision(), force=True)
    with pytest.raises(LedgerRevert):
        commit_package(env.ledger, pkg)
    gate = env.gate()
    assert_blocked(env, gate, gate.load(pkg, env.ts(0)), G.NOT_ON_CHAIN)


def test_approver_role_revoked_after_commit(env: Env) -> None:
    auth1 = Authoriser.for_ledger(env.ledger, env.ledger.accounts["approver1"], env.spec,
                                  store=env.store)
    pkg = auth1.sign(env.bundle(), valid_from=env.t0, valid_to=env.t0 + 86_400,
                     revision=env.next_revision(), force=True)
    commit_package(env.ledger, pkg)
    env.ledger.revoke_role("APPROVER_ROLE", "approver1")
    try:
        gate = env.gate()
        assert_blocked(env, gate, gate.load(pkg, env.ts(0)), G.WRONG_SIGNER)
    finally:
        env.ledger.grant_role("APPROVER_ROLE", "approver1")


def test_unsigned_and_uncommitted(env: Env) -> None:
    gate = env.gate()
    pending = env.auth.prepare(env.bundle(), valid_from=env.t0, valid_to=env.t0 + 86_400,
                               revision=env.next_revision())
    assert_blocked(env, gate, gate.load(pending, env.ts(0)), G.UNSIGNED)
    signed = env.package(commit=False)
    assert_blocked(env, gate, gate.load(signed, env.ts(0)), G.NOT_ON_CHAIN)


def test_plan_id_mismatch_and_malformed(env: Env) -> None:
    pkg = env.package()
    gate = env.gate()
    assert_blocked(env, gate, gate.load(replace(pkg, revision=pkg.revision + 1000), env.ts(0)),
                   G.PLAN_ID_MISMATCH)
    assert_blocked(env, gate, gate.load("{not json", env.ts(0)), G.MALFORMED)
    d = pkg.to_dict()
    d["commitment"] = dict(d["commitment"], step_leaves=d["commitment"]["step_leaves"][:-1])
    assert_blocked(env, gate, gate.load(d, env.ts(0)), G.MALFORMED)


def test_failed_load_drops_previous_plan(env: Env) -> None:
    """Fail closed: a refused new plan does not leave the old one dispatching."""
    gate = env.gate()
    assert gate.load(env.package(), env.ts(0)).ok
    bad = env.package(16)
    env.ledger.revoke(bad.plan_id, "test", sender="committer")
    assert_blocked(env, gate, gate.load(bad, env.ts(16)), G.REVOKED, t=16)


def test_dispatch_outside_committed_steps(env: Env) -> None:
    gate = env.gate()
    assert gate.load(env.package(32), env.ts(32)).ok
    np.testing.assert_array_equal(gate.dispatch(10), env.safe[10])
    assert gate.alarms[-1].reason == G.STEP_NOT_COMMITTED
    assert gate.plan is not None  # the plan stays loaded for its own steps
    np.testing.assert_allclose(gate.dispatch(40), env.u[40], atol=5e-4)


def test_no_safe_schedule_is_an_error(env: Env) -> None:
    gate = G.ExecutionGate(env.ledger, env.store, env.spec)
    with pytest.raises(G.GateError):
        gate.dispatch(0)
    gate.set_safe_schedule(env.safe)
    gate.set_safe_schedule(env.safe[48:] + 0.0, start_step=48)
    np.testing.assert_array_equal(gate.dispatch(50), env.safe[50])
    with pytest.raises(ValueError):
        gate.set_safe_schedule(env.safe[:10])


def test_approval_mismatch_window(env: Env) -> None:
    pkg = env.package()
    appr = PlanApproval.from_dict(pkg.approval)
    d = pkg.to_dict()
    d["approval"] = replace(appr, valid_to=appr.valid_to + 3600).to_dict()
    gate = env.gate()
    dec = gate.load(PlanPackage.from_dict(d), env.ts(0))
    assert not dec.ok and G.APPROVAL_MISMATCH in dec.reasons


# ---- review findings: attacks that previously passed the gate --------------------------------------


def _bundle_with_report(env: Env, **changes: object) -> CommitBundle:
    """A bundle of the feasible plan whose report has ``changes`` (None = key removed)."""
    b = env.bundle()
    rep = dict(b.report)
    for k, v in changes.items():
        if v is None:
            rep.pop(k, None)
        else:
            rep[k] = v
    b.report = rep
    return b


@pytest.mark.parametrize("margin", [None, False, "0.0", 1e9])
def test_report_without_numeric_max_margin_is_refused(env: Env, margin: object) -> None:
    """A signed, committed report must carry a finite numeric max_margin <= threshold."""
    changes = {"max_margin": margin, "max_action_bound_margin": None}
    pkg = env.package(bundle=_bundle_with_report(env, **changes))
    gate = env.gate()
    assert_blocked(env, gate, gate.load(pkg, env.ts(0)), G.REPORT_INFEASIBLE)


def test_stale_authorised_plan_cannot_supersede_newer(env: Env) -> None:
    """Two revisions for the same start are committed; once the newer one runs, the older
    (still AUTHORISED on chain, never closed) is refused as a replay."""
    gate = env.gate()
    old, new = env.package(0), env.package(0)
    assert gate.load(new, env.ts(0)).ok
    dec = gate.load(old, env.ts(3))
    assert_blocked(env, gate, dec, G.SUPERSEDED, t=3)
    # an earlier-start plan after a later-start one is stale too
    early, late = env.package(0), env.package(32)
    assert gate.load(late, env.ts(32)).ok
    assert_blocked(env, gate, gate.load(early, env.ts(33)), G.SUPERSEDED, t=33)
    # reloading the newest plan itself is fine
    assert gate.load(late, env.ts(34)).ok


def test_plan_replayed_on_another_day(env: Env) -> None:
    """A plan with a (too) long validity window is refused outside its own day, at load and
    at dispatch."""
    pkg = env.package(valid_to=env.t0 + 3 * 86_400)
    gate = env.gate()
    assert_blocked(env, gate, gate.load(pkg, env.t0 + 86_400 + 60), G.WRONG_DAY)
    gate2 = env.gate()
    assert gate2.load(pkg, env.ts(0)).ok
    np.testing.assert_allclose(gate2.dispatch(5, env.ts(5)), env.u[5], atol=5e-4)
    u = gate2.dispatch(6, env.t0 + 86_400 + 6 * 900)
    np.testing.assert_array_equal(u, env.safe[6])
    assert gate2.alarms[-1].reason == G.WRONG_DAY and gate2.plan is None


def test_out_of_bounds_setpoint_with_lying_report(env: Env) -> None:
    """A setpoint outside the hard action bounds is blocked even when the signed, committed
    report claims the plan is feasible."""
    u = env.u.copy()
    u[40, 2] = 1e5  # 100 MW battery command
    pkg = env.package(bundle=env.bundle(u=u))  # report of the feasible rollout (a lie)
    gate = env.gate()
    dec = gate.load(pkg, env.ts(0))
    assert_blocked(env, gate, dec, G.SETPOINT_OUT_OF_BOUNDS, t=40)
    assert "40" in dict(dec.failures)[G.SETPOINT_OUT_OF_BOUNDS]


def test_every_reason_is_listed() -> None:
    names = [v for k, v in vars(G).items() if k.isupper() and isinstance(v, str)
             and k not in ("OK",)]
    assert set(names) <= set(G.REASONS)


# ---- transient RPC errors at dispatch (X5 Besu finding) --------------------------------------------


class _FlakyLedger:
    """Wraps the real ledger; ``is_executable`` raises ``fails`` transient errors first
    (``fails < 0``: always)."""

    def __init__(self, inner: Ledger, fails: int, exc: type[Exception] = TimeoutError) -> None:
        self._inner, self.fails, self.exc, self.calls = inner, fails, exc, 0
        self.armed = False

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)

    def is_executable(self, plan_id: object, now_ts: int) -> bool:
        if self.armed:
            self.calls += 1
            if self.fails < 0 or self.calls <= self.fails:
                raise self.exc("JSON-RPC read timed out")
        return self._inner.is_executable(plan_id, now_ts)


def _flaky_gate(env: Env, fails: int, exc: type[Exception] = TimeoutError
                ) -> tuple[G.ExecutionGate, _FlakyLedger]:
    led = _FlakyLedger(env.ledger, fails, exc)
    gate = G.ExecutionGate(led, env.store, env.spec, safe_schedule=env.safe, twins=[env.twin],
                           rpc_backoff_s=(0.01,))
    assert gate.load(env.package(), env.ts(0)).ok
    led.armed = True
    return gate, led


def test_dispatch_retries_transient_rpc_error(env: Env) -> None:
    gate, led = _flaky_gate(env, fails=1)
    u = gate.dispatch(30, env.ts(30))
    np.testing.assert_allclose(u, env.u[30], atol=5e-4)
    assert led.calls == 2 and gate.plan is not None and gate.alarms == []
    ev = gate.log[-1]
    assert ev.source == "plan" and "TimeoutError" in ev.detail


def test_dispatch_fails_closed_when_rpc_keeps_failing(env: Env) -> None:
    gate, led = _flaky_gate(env, fails=-1)
    u = gate.dispatch(30, env.ts(30))
    np.testing.assert_array_equal(u, env.safe[30])
    assert led.calls == gate.rpc_retries == 3 and gate.plan is None
    al = gate.alarms[-1]
    assert al.reason == G.LEDGER_ERROR and al.source == "safe"
    assert "TimeoutError" in al.detail and "JSON-RPC read timed out" in al.detail


def test_dispatch_does_not_retry_non_transient_error(env: Env) -> None:
    gate, led = _flaky_gate(env, fails=-1, exc=ValueError)
    np.testing.assert_array_equal(gate.dispatch(30, env.ts(30)), env.safe[30])
    assert led.calls == 1 and gate.alarms[-1].reason == G.LEDGER_ERROR
    assert "ValueError" in gate.alarms[-1].detail


def test_retry_budget_bounded(env: Env) -> None:
    with pytest.raises(ValueError):
        G.ExecutionGate(env.ledger, env.store, env.spec, rpc_retries=5, rpc_backoff_s=(1.0,))


# ---- independent report re-verification (X6 finding) ----------------------------------------------


def _forged_infeasible_package(env: Env) -> PlanPackage:
    """Chillers off all day (infeasible) committed with the honest plan's "feasible" report
    (forged before signing and commit, so every hash matches)."""
    u_bad = env.u.copy()
    u_bad[:, 0] = 0.0
    b = env.bundle(u=u_bad)  # report, states and grid prediction of the feasible plan
    assert b.report["feasible"] and b.report["max_margin"] <= 0.0
    return env.package(bundle=b)


def test_forged_report_on_infeasible_plan_is_blocked(env: Env) -> None:
    pkg = _forged_infeasible_package(env)
    assert env.gate(verify_report=False).load(pkg, env.ts(0)).ok  # the X6 gap without re-run
    gate = env.gate()
    dec = gate.load(pkg, env.ts(0))
    assert_blocked(env, gate, dec, G.REPORT_MISMATCH)
    assert "replay" in dec.timings_s


def test_honest_plan_replay_matches_and_is_fast(env: Env) -> None:
    gate = env.gate()
    dec = gate.load(env.package(), env.ts(0))
    assert dec.ok, dec.failures
    assert dec.timings_s["replay"] < 2.0


def test_replay_refuses_unknown_twin_and_missing_inputs(env: Env, tmp_path: Path) -> None:
    pkg = env.package()
    gate = env.gate(twins=[])
    assert_blocked(env, gate, gate.load(pkg, env.ts(0)), G.REPORT_MISMATCH)
    # a package whose INPUTS snapshot has no replay section (signed without day=)
    plain = env.auth.sign(env.bundle(), valid_from=env.t0, valid_to=env.t0 + 86_400,
                          revision=env.next_revision(), force=True)
    commit_package(env.ledger, plain)
    gate2 = env.gate()
    dec = gate2.load(plain, env.ts(0))
    assert_blocked(env, gate2, dec, G.REPORT_MISMATCH)
    assert "replay" in dict(dec.failures)[G.REPORT_MISMATCH]
    # twin registered from a parameter file works like the model itself
    from veritwin.twin.versioning import save_params

    path = tmp_path / "twin.json"
    save_params(env.twin.to_params(), path, spec=env.spec)
    gate3 = env.gate(twins=[path])
    assert gate3.twin_versions == (env.twin.version(),)
    assert gate3.load(env.package(), env.ts(0)).ok
