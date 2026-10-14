"""Governance (M9): approval policy, plan packages, signing and commit. Offline (eth-tester)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.test_gate import DATE, MODEL_HASH, Env, make_env
from veritwin.governance import (
    ApprovalDecision,
    ApprovalPolicy,
    Authoriser,
    CommitBundle,
    PlanPackage,
    commit_package,
    day_start_ts,
    default_bands,
    step_ts,
    text_digest,
)
from veritwin.ledger.artifacts import canonical_json, sha256_hex
from veritwin.ledger.chain import LedgerRevert
from veritwin.ledger.encoding import REPORT_GRID_KEY, plan_id, to_bytes32
from veritwin.ledger.merkle import to_hex
from veritwin.ledger.signing import recover_approver


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Env:
    return make_env(tmp_path_factory.mktemp("gov"))


# ---- policy -------------------------------------------------------------------------------------

GOOD = {"feasible": True, "min_slack": 0.5, "total_cost_inr": 900.0}


def test_policy_auto_approves_good_plan() -> None:
    d = ApprovalPolicy(auto_min_slack=0.1, max_cost_ratio_vs_safe=1.0).decide(GOOD, 1000.0)
    assert d.status == "auto" and d.auto and d.reasons == ()
    assert d.min_slack == 0.5 and d.cost_inr == 900.0 and d.safe_cost_inr == 1000.0
    assert ApprovalDecision.from_dict(d.to_dict()) == d


@pytest.mark.parametrize(
    ("report", "safe", "reason"),
    [
        ({**GOOD, "feasible": False}, 1000.0, "report_infeasible"),
        ({**GOOD, "min_slack": 0.05}, 1000.0, "slack_below_auto_min"),
        ({**GOOD, "min_slack": None}, 1000.0, "slack_below_auto_min"),
        ({**GOOD, "total_cost_inr": 1100.0}, 1000.0, "cost_above_safe_ratio"),
        ({**GOOD, "total_cost_inr": None}, 1000.0, "cost_above_safe_ratio"),
        (GOOD, None, "no_safe_cost"),
    ],
)
def test_policy_pending_reasons(report: dict, safe: float | None, reason: str) -> None:
    d = ApprovalPolicy(auto_min_slack=0.1).decide(report, safe)
    assert d.status == "pending" and reason in d.reasons


def test_policy_cost_ratio_and_optional_safe_cost() -> None:
    p = ApprovalPolicy(auto_min_slack=0.1, max_cost_ratio_vs_safe=1.2)
    assert p.decide({**GOOD, "total_cost_inr": 1150.0}, 1000.0).auto
    assert ApprovalPolicy(auto_min_slack=0.1, require_safe_cost=False).decide(GOOD).auto


# ---- packages --------------------------------------------------------------------------------------


def test_prepare_builds_consistent_package(env: Env) -> None:
    pkg = env.auth.prepare(env.bundle(16), valid_from=env.t0, valid_to=env.t0 + 3600,
                           revision=7, safe_cost_inr=1e9)
    assert not pkg.signed and pkg.signature is None
    assert pkg.decision.auto and pkg.status == "auto"  # cheaper than "1e9" and feasible
    c = pkg.plan_commitment(horizon=env.spec.time.horizon_steps)
    assert c.start_step == 16 and c.end_step == env.spec.time.horizon_steps
    assert to_bytes32(pkg.plan_id) == plan_id(env.spec.site.name, DATE, 16, 7)
    appr = pkg.plan_approval()
    assert appr.root == c.root and appr.valid_to == env.t0 + 3600
    assert appr.model_hash.hex() == MODEL_HASH
    assert appr.twin_version.hex() == env.twin.version()
    # the report is stored, hashed into REPORT and carries the committed grid prediction
    assert sha256_hex(pkg.report) == c.meta.report_hash.hex()
    assert env.store.get(c.meta.report_hash) == pkg.report
    rep = pkg.report_dict()
    np.testing.assert_allclose(rep[REPORT_GRID_KEY],
                               env.result.outputs["p_grid_kw"][0].numpy(), atol=1e-6)
    # setpoints and bands of the committed steps
    np.testing.assert_allclose(c.setpoint(20), env.u[20], atol=5e-4)
    np.testing.assert_allclose(c.step_leaf(20).band_physical, default_bands(env.spec),
                               atol=5e-4)
    # inputs snapshot stored too
    assert env.store.has(env.bundle(16).inputs_hash)


def test_package_wire_round_trip(env: Env) -> None:
    pkg = env.auth.sign(env.bundle(), valid_from=env.t0, valid_to=env.t0 + 3600,
                        revision=env.next_revision(), force=True)
    back = PlanPackage.from_json(pkg.to_json())
    assert back == pkg
    assert back.plan_commitment().root == pkg.plan_commitment().root


def test_sign_signs_auto_and_leaves_pending_unsigned(env: Env) -> None:
    strict = Authoriser.for_ledger(env.ledger, env.ledger.accounts["approver0"], env.spec,
                                   store=env.store, policy=ApprovalPolicy())
    pending = strict.sign(env.bundle(), valid_from=env.t0, valid_to=env.t0 + 3600,
                          revision=env.next_revision())  # no safe cost -> pending
    assert pending.status == "pending" and not pending.signed
    with pytest.raises(ValueError, match="pending"):
        commit_package(env.ledger, pending)
    approved = strict.approve(pending)
    assert approved.signed and approved.status == "approved"
    dom = env.ledger.eip712_domain()
    signer = recover_approver(approved.signature, approved.plan_approval(),
                              chain_id=dom["chainId"],
                              verifying_contract=dom["verifyingContract"])
    assert signer == env.ledger.accounts["approver0"].address == approved.approver
    auto = strict.sign(env.bundle(), valid_from=env.t0, valid_to=env.t0 + 3600,
                       revision=env.next_revision(), safe_cost_inr=1e9)
    assert auto.signed and auto.status == "auto"


def test_commit_package_on_chain(env: Env) -> None:
    pkg = env.package(commit=False)
    rec = commit_package(env.ledger, pkg)
    assert rec is not None
    onchain = env.ledger.get_plan(pkg.plan_id)
    appr = pkg.plan_approval()
    assert onchain.root == appr.root and onchain.report_hash == appr.report_hash
    assert onchain.approver == env.ledger.accounts["approver0"].address
    assert int(onchain.status) == 1
    with pytest.raises(LedgerRevert):  # same plan id twice
        commit_package(env.ledger, pkg)


def test_prepare_validates_bundle(env: Env) -> None:
    b = env.bundle()
    with pytest.raises(ValueError, match="full day"):
        env.auth.prepare(CommitBundle(**{**b.__dict__, "u": b.u[10:]}),
                         valid_from=env.t0, valid_to=env.t0 + 1)
    with pytest.raises(ValueError, match="p_grid_kw"):
        env.auth.prepare(CommitBundle(**{**b.__dict__, "outputs": {}}),
                         valid_from=env.t0, valid_to=env.t0 + 1)
    with pytest.raises(ValueError, match="date"):
        env.auth.prepare(CommitBundle(**{**b.__dict__, "date": None}),
                         valid_from=env.t0, valid_to=env.t0 + 1)
    with pytest.raises(ValueError, match="bands"):
        env.auth.prepare(CommitBundle(**{**b.__dict__, "bands": np.ones(2)}),
                         valid_from=env.t0, valid_to=env.t0 + 1)


def test_per_step_bands_and_mapping_bundle(env: Env) -> None:
    T = env.spec.time.horizon_steps
    bands = np.tile([30.0, 0.05, 0.04], (T, 1))
    bands[50] = [60.0, 0.1, 0.08]
    b = env.bundle()
    mapping = {**b.__dict__, "bands": bands}
    pkg = env.auth.prepare(mapping, valid_from=env.t0, valid_to=env.t0 + 1)
    c = pkg.plan_commitment()
    np.testing.assert_allclose(c.step_leaf(50).band_physical, [60.0, 0.1, 0.08])
    np.testing.assert_allclose(c.step_leaf(51).band_physical, [30.0, 0.05, 0.04])


def test_time_helpers_and_digests(env: Env) -> None:
    t0 = day_start_ts(env.spec, DATE)
    assert t0 == 1746037800  # 2025-05-01 00:00 IST = 2025-04-30 18:30 UTC
    assert step_ts(env.spec, DATE, 4) - t0 == 3600
    assert text_digest("x") == sha256_hex(b"x")
    assert to_hex(bytes.fromhex(MODEL_HASH)) == "0x" + MODEL_HASH
    assert sha256_hex(canonical_json({"a": 1})) == sha256_hex(b'{"a":1}')


def test_authoriser_paths_written_to_store(env: Env, tmp_path: Path) -> None:
    pkg = env.package()
    path = tmp_path / "pkg.json"
    path.write_text(pkg.to_json())
    assert PlanPackage.from_json(path.read_text()).signature == pkg.signature


@pytest.mark.parametrize(
    ("report", "safe", "reason"),
    [
        ({**GOOD, "total_cost_inr": float("nan")}, 1000.0, "cost_above_safe_ratio"),
        (GOOD, float("nan"), "no_safe_cost"),
        ({**GOOD, "feasible": "false"}, 1000.0, "report_infeasible"),
        ({**GOOD, "feasible": 1}, 1000.0, "report_infeasible"),
        ({**GOOD, "min_slack": float("inf")}, 1000.0, "slack_below_auto_min"),
        ({**GOOD, "max_margin": 0.3}, 1000.0, "margin_above_threshold"),
        ({**GOOD, "max_margin": float("nan")}, 1000.0, "margin_above_threshold"),
    ],
)
def test_policy_never_auto_approves_non_finite_or_inconsistent(report: dict, safe: float,
                                                               reason: str) -> None:
    """Review finding: NaN costs and truthy non-bool ``feasible`` used to auto-approve."""
    d = ApprovalPolicy(auto_min_slack=0.1).decide(report, safe)
    assert d.status == "pending" and reason in d.reasons
    assert ApprovalPolicy(auto_min_slack=0.1).decide({**GOOD, "max_margin": -0.2}, 1000.0).auto
