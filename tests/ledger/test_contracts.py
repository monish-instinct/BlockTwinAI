"""DecisionRegistry / EvidenceRegistry on the in-process eth-tester chain (module M11).

The test carries its own reference implementations of the EIP-712 PlanApproval hashing and of
the OpenZeppelin-compatible Merkle tree (docs/PHASE2_6_DESIGN.md, L-a), so it checks the
contracts against the design independently of veritwin.ledger.{signing,merkle}; when those
modules are importable the results are cross-checked against them as well.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Sequence
from types import SimpleNamespace

import pytest
from eth_abi import encode
from eth_account import Account
from eth_account.messages import encode_typed_data
from eth_utils import keccak

from veritwin.ledger.chain import (
    PLAN_APPROVAL_TYPES,
    ROLE_IDS,
    Ledger,
    LedgerRevert,
    PlanStatus,
    dev_account,
)
from veritwin.ledger.compile import CONTRACT_NAMES, compile_contracts, source_fingerprint

SECP256K1_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
DOMAIN_TYPEHASH = keccak(
    text="EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)"
)
PLAN_APPROVAL_TYPEHASH = keccak(
    text="PlanApproval(bytes32 planId,bytes32 root,uint64 validFrom,uint64 validTo,"
    "bytes32 twinVersion,bytes32 modelHash,bytes32 reportHash)"
)
DAY0 = 1_767_205_800  # 2026-01-01 00:00 Asia/Kolkata, unix s


# ---------------------------------------------------------------- reference EIP-712


def ref_domain_separator(chain_id: int, contract: str) -> bytes:
    return keccak(
        encode(
            ["bytes32", "bytes32", "bytes32", "uint256", "address"],
            [DOMAIN_TYPEHASH, keccak(text="VeriTwin"), keccak(text="1"), chain_id, contract],
        )
    )


def ref_digest(chain_id: int, contract: str, m: dict) -> bytes:
    struct = keccak(
        encode(
            ["bytes32", "bytes32", "bytes32", "uint64", "uint64", "bytes32", "bytes32", "bytes32"],
            [
                PLAN_APPROVAL_TYPEHASH,
                m["planId"],
                m["root"],
                m["validFrom"],
                m["validTo"],
                m["twinVersion"],
                m["modelHash"],
                m["reportHash"],
            ],
        )
    )
    return keccak(b"\x19\x01" + ref_domain_separator(chain_id, contract) + struct)


def py_sign(ledger: Ledger, key: bytes, m: dict) -> bytes:
    """The Python signer: eth-account EIP-712 typed-data signature (65 bytes r||s||v)."""
    signable = encode_typed_data(
        domain_data=ledger.eip712_domain(), message_types=PLAN_APPROVAL_TYPES, message_data=m
    )
    return bytes(Account.sign_message(signable, key).signature)


# ---------------------------------------------------------------- reference Merkle tree


def hash_pair(a: bytes, b: bytes) -> bytes:
    return keccak(a + b) if a < b else keccak(b + a)


def leaf_of(types: Sequence[str], values: Sequence[object]) -> bytes:
    return keccak(keccak(encode(list(types), list(values))))


def build_levels(leaves: Sequence[bytes]) -> list[list[bytes]]:
    """Pair neighbours level by level; an odd last node is promoted unchanged."""
    levels = [list(leaves)]
    while len(levels[-1]) > 1:
        cur = levels[-1]
        nxt = [hash_pair(cur[i], cur[i + 1]) for i in range(0, len(cur) - 1, 2)]
        if len(cur) % 2:
            nxt.append(cur[-1])
        levels.append(nxt)
    return levels


def proof_of(levels: list[list[bytes]], index: int) -> list[bytes]:
    proof = []
    for level in levels[:-1]:
        sib = index ^ 1
        if sib < len(level):
            proof.append(level[sib])
        index //= 2
    return proof


STEP_TYPES = ("uint16", "int64[6]", "int64[7]", "int64[3]")
META_TYPES = ("bytes32", "bytes32")
EVIDENCE_TYPES = ("bytes32", "uint16", "int64[6]", "int64[3]", "int64[3]", "bool")


def step_values(t: int) -> SimpleNamespace:
    """Fixed-point (x 1000) values of the test plan's step leaf t (StepLeaf-like)."""
    return SimpleNamespace(
        t=t,
        u=[400_000 + 1000 * t, 6_700, -50_000 + 500 * t, 1000, 500 * (t % 2), 0],
        xhat=[500 + t, 500 - t, 15 * t * 1000, 6 * t * 1000, 10 * t * 1000, 400_000, 650_000],
        band=[25_000, 50, 30],
    )


def make_plan_tree(start: int = 40, horizon: int = 96) -> dict:
    """A plan commitment with step leaves start..T-1 and the 4 meta leaves."""
    step_leaves = []
    for t in range(start, horizon):
        v = step_values(t)
        step_leaves.append(leaf_of(STEP_TYPES, [t, v.u, v.xhat, v.band]))
    meta_vals = {
        name: keccak(text=f"digest-{name}") for name in ("MODEL", "TWIN", "REPORT", "INPUTS")
    }
    meta_leaves = [leaf_of(META_TYPES, [keccak(text=k), v]) for k, v in meta_vals.items()]
    s_levels = build_levels(step_leaves)
    v_levels = build_levels(meta_leaves)
    s_root, v_root = s_levels[-1][0], v_levels[-1][0]
    return {
        "start": start,
        "step_leaves": step_leaves,
        "meta_leaves": meta_leaves,
        "S": s_root,
        "V": v_root,
        "R": hash_pair(s_root, v_root),
        "meta_vals": meta_vals,
        "s_levels": s_levels,
        "v_levels": v_levels,
        "step_proof": lambda i: proof_of(s_levels, i) + [v_root],
        "meta_proof": lambda i: proof_of(v_levels, i) + [s_root],
    }


# ---------------------------------------------------------------- fixtures


@pytest.fixture
def ledger() -> Ledger:
    led = Ledger.connect("tester")
    led.deploy(approvers=("approver0", "approver1"))
    return led


def new_plan(**over: object) -> dict:
    m = {
        "planId": os.urandom(32),
        "root": os.urandom(32),
        "validFrom": DAY0,
        "validTo": DAY0 + 86_400,
        "twinVersion": os.urandom(32),
        "modelHash": os.urandom(32),
        "reportHash": os.urandom(32),
    }
    m.update(over)
    return m


def commit_args(m: dict) -> tuple:
    return (
        m["planId"],
        m["root"],
        m["validFrom"],
        m["validTo"],
        m["twinVersion"],
        m["modelHash"],
        m["reportHash"],
    )


def commit_plan(ledger: Ledger, m: dict | None = None, signer: str = "approver0") -> dict:
    m = m or new_plan()
    sig = py_sign(ledger, dev_account(signer).key, m)
    ledger.commit(*commit_args(m), sig)
    return m


def expect_revert(error: str, fn, *args, **kwargs) -> LedgerRevert:
    with pytest.raises(LedgerRevert) as info:
        fn(*args, **kwargs)
    assert info.value.error == error, info.value
    return info.value


# ---------------------------------------------------------------- compile and deploy


def test_compile_cache_and_abi() -> None:
    first = compile_contracts()
    again = compile_contracts()
    assert set(first) == set(CONTRACT_NAMES)
    for name in CONTRACT_NAMES:
        assert first[name].bytecode == again[name].bytecode
        assert first[name].bytecode.startswith("0x") and len(first[name].bytecode) > 1000
    fns = {e["name"] for e in first["DecisionRegistry"].abi if e["type"] == "function"}
    assert {
        "commit",
        "revoke",
        "markExecuting",
        "close",
        "getPlan",
        "isExecutable",
        "verifyStep",
        "approvalDigest",
    } <= fns
    ev_fns = {e["name"] for e in first["EvidenceRegistry"].abi if e["type"] == "function"}
    assert {"attest", "reportDeviation", "getAttestation", "verifyEvidence"} <= ev_fns
    assert len(source_fingerprint()) == 64


def test_deploy_grants_roles(ledger: Ledger) -> None:
    dr = ledger._contract("DecisionRegistry")
    for role in ("APPROVER_ROLE", "COMMITTER_ROLE", "GATE_ROLE"):
        assert bytes(dr.functions[role]().call()) == ROLE_IDS[role]
    assert ledger.has_role("DEFAULT_ADMIN_ROLE", "admin")
    assert ledger.has_role("COMMITTER_ROLE", "committer")
    assert ledger.has_role("GATE_ROLE", "gate")
    assert ledger.has_role("APPROVER_ROLE", "approver0")
    assert ledger.has_role("APPROVER_ROLE", "approver1")
    for role in ("APPROVER_ROLE", "COMMITTER_ROLE", "GATE_ROLE", "DEFAULT_ADMIN_ROLE"):
        assert not ledger.has_role(role, "outsider")
    ev = ledger._contract("EvidenceRegistry")
    assert ev.functions.registry().call() == ledger.deployment.decision_registry
    # only the admin can grant roles
    expect_revert(
        "AccessControlUnauthorizedAccount",
        ledger.grant_role,
        "GATE_ROLE",
        "outsider",
        sender="committer",
    )


# ---------------------------------------------------------------- EIP-712


def test_eip712_digest_matches_python(ledger: Ledger) -> None:
    dr = ledger._contract("DecisionRegistry")
    fields = dr.functions.eip712Domain().call()
    assert fields[1] == "VeriTwin" and fields[2] == "1"
    assert fields[3] == ledger.chain_id and fields[4] == dr.address
    m = new_plan()
    digest = ledger.approval_digest(*commit_args(m))
    assert digest == ref_digest(ledger.chain_id, dr.address, m)
    signable = encode_typed_data(
        domain_data=ledger.eip712_domain(), message_types=PLAN_APPROVAL_TYPES, message_data=m
    )
    assert keccak(b"\x19" + signable.version + signable.header + signable.body) == digest


def test_signature_recovery_matches_python_signer(ledger: Ledger) -> None:
    m = new_plan()
    for label in ("approver0", "approver1", "outsider"):
        acct = dev_account(label)
        sig = py_sign(ledger, acct.key, m)
        assert len(sig) == 65
        on_chain = ledger.recover_approver(*commit_args(m), sig)
        off_chain = Account._recover_hash(
            ref_digest(ledger.chain_id, ledger.eip712_domain()["verifyingContract"], m),
            signature=sig,
        )
        assert on_chain == off_chain == acct.address


def test_signing_module_compat(ledger: Ledger) -> None:
    signing = pytest.importorskip("veritwin.ledger.signing")
    m = new_plan()
    approval = signing.PlanApproval(
        plan_id=m["planId"],
        root=m["root"],
        valid_from=m["validFrom"],
        valid_to=m["validTo"],
        twin_version=m["twinVersion"],
        model_hash=m["modelHash"],
        report_hash=m["reportHash"],
    )
    dom = ledger.eip712_domain()
    kw = {"chain_id": dom["chainId"], "verifying_contract": dom["verifyingContract"]}
    assert signing.approval_digest(approval, **kw) == ledger.approval_digest(*commit_args(m))
    # A key with a zero top byte: valid for any secp256k1 order check (see report: an
    # earlier signing.SECP256K1_N lost a hex digit and rejected most valid keys).
    key = (int.from_bytes(keccak(text="compat-approver"), "big") >> 8).to_bytes(32, "big")
    acct = ledger.add_account("compat_approver", key)
    ledger.grant_role("APPROVER_ROLE", acct)
    sig = signing.sign_approval(key, approval, **kw)
    assert ledger.recover_approver(*commit_args(m), sig) == acct.address
    assert signing.recover_approver(sig, approval, **kw) == acct.address
    ledger.commit_approval(approval, sig)
    assert ledger.get_plan(m["planId"]).approver == acct.address


# ---------------------------------------------------------------- commit checks


def test_commit_records_plan(ledger: Ledger) -> None:
    m = commit_plan(ledger)
    p = ledger.get_plan(m["planId"])
    assert p.status is PlanStatus.AUTHORISED
    assert (p.root, p.twin_version, p.model_hash, p.report_hash) == (
        m["root"],
        m["twinVersion"],
        m["modelHash"],
        m["reportHash"],
    )
    assert (p.valid_from, p.valid_to) == (m["validFrom"], m["validTo"])
    assert p.approver == dev_account("approver0").address
    assert p.committer == dev_account("committer").address
    assert p.committed_at == p.status_changed_at > 0
    assert ledger.plan_exists(m["planId"]) and ledger.plan_ids() == [m["planId"]]
    ev = [e for e in ledger.events if e["event"] == "PlanCommitted"][-1]
    assert ev["args"]["planId"] == "0x" + m["planId"].hex()
    assert ev["args"]["root"] == "0x" + m["root"].hex()
    assert ev["args"]["approver"] == dev_account("approver0").address


def test_commit_requires_committer_role(ledger: Ledger) -> None:
    m = new_plan()
    sig = py_sign(ledger, dev_account("approver0").key, m)
    for sender in ("outsider", "gate", "approver0"):
        err = expect_revert(
            "AccessControlUnauthorizedAccount",
            ledger.commit,
            *commit_args(m),
            sig,
            sender=sender,
        )
        assert err.args_decoded[1] == ROLE_IDS["COMMITTER_ROLE"]
    assert not ledger.plan_exists(m["planId"])


def test_commit_requires_approver_signature(ledger: Ledger) -> None:
    m = new_plan()
    # signed by an account without APPROVER_ROLE
    sig = py_sign(ledger, dev_account("outsider").key, m)
    err = expect_revert("NotApprover", ledger.commit, *commit_args(m), sig)
    assert err.args_decoded[0].lower() == dev_account("outsider").address.lower()
    # a genuine approver signature over different content (root swapped after signing)
    good = py_sign(ledger, dev_account("approver0").key, m)
    tampered = dict(m, root=os.urandom(32))
    expect_revert("NotApprover", ledger.commit, *commit_args(tampered), good)
    # signature for another chain / contract (domain mismatch) recovers someone else
    other_domain = encode_typed_data(
        domain_data=dict(ledger.eip712_domain(), chainId=1),
        message_types=PLAN_APPROVAL_TYPES,
        message_data=m,
    )
    foreign = bytes(Account.sign_message(other_domain, dev_account("approver0").key).signature)
    expect_revert("NotApprover", ledger.commit, *commit_args(m), foreign)
    # malformed and malleable signatures
    expect_revert("ECDSAInvalidSignatureLength", ledger.commit, *commit_args(m), good[:64])
    r, s, v = good[:32], int.from_bytes(good[32:64], "big"), good[64]
    high_s = r + (SECP256K1_N - s).to_bytes(32, "big") + bytes([55 - v])
    expect_revert("ECDSAInvalidSignatureS", ledger.commit, *commit_args(m), high_s)
    # approver role revoked -> its signatures stop working
    ledger.revoke_role("APPROVER_ROLE", "approver0")
    expect_revert("NotApprover", ledger.commit, *commit_args(m), good)
    assert not ledger.plan_exists(m["planId"])


def test_commit_validation(ledger: Ledger) -> None:
    m = commit_plan(ledger)
    expect_revert("PlanAlreadyExists", commit_plan, ledger, m)
    zero_root = new_plan(root=b"\x00" * 32)
    expect_revert("InvalidRoot", commit_plan, ledger, zero_root)
    for vf, vt in ((DAY0, DAY0), (DAY0 + 10, DAY0)):
        expect_revert("InvalidWindow", commit_plan, ledger, new_plan(validFrom=vf, validTo=vt))


# ---------------------------------------------------------------- status machine


def status_events(ledger: Ledger, plan_id: bytes) -> list[tuple[int, int]]:
    pid = "0x" + plan_id.hex()
    return [
        (e["args"]["from"], e["args"]["to"])
        for e in ledger.events
        if e["event"] == "PlanStatusChanged" and e["args"]["planId"] == pid
    ]


def test_status_transitions(ledger: Ledger) -> None:
    m = commit_plan(ledger)
    pid = m["planId"]
    expect_revert(
        "AccessControlUnauthorizedAccount", ledger.mark_executing, pid, sender="committer"
    )
    ledger.mark_executing(pid)
    assert ledger.plan_status(pid) is PlanStatus.EXECUTING
    expect_revert("InvalidStatus", ledger.mark_executing, pid)
    expect_revert("Unauthorized", ledger.close, pid, sender="outsider")
    ledger.close(pid)
    assert ledger.plan_status(pid) is PlanStatus.CLOSED
    for fn in (ledger.mark_executing, ledger.close, ledger.revoke):
        err = expect_revert("InvalidStatus", fn, pid)
        assert err.args_decoded[1] == PlanStatus.CLOSED
    assert status_events(ledger, pid) == [(0, 1), (1, 2), (2, 3)]
    # a superseded plan can be closed by the committer without ever executing
    m2 = commit_plan(ledger)
    ledger.close(m2["planId"], sender="committer")
    assert ledger.plan_status(m2["planId"]) is PlanStatus.CLOSED
    # unknown plans
    unknown = os.urandom(32)
    for fn in (ledger.mark_executing, ledger.close, ledger.revoke):
        expect_revert("UnknownPlan", fn, unknown)
    assert ledger.plan_status(unknown) is PlanStatus.NONE


def test_revoke(ledger: Ledger) -> None:
    a = commit_plan(ledger)
    expect_revert("Unauthorized", ledger.revoke, a["planId"], "nope", sender="outsider")
    expect_revert("Unauthorized", ledger.revoke, a["planId"], "nope", sender="gate")
    ledger.revoke(a["planId"], "drift")
    assert ledger.plan_status(a["planId"]) is PlanStatus.REVOKED
    ev = [e for e in ledger.events if e["event"] == "PlanRevoked"][-1]
    assert ev["args"]["reason"] == "0x" + keccak(text="drift").hex()
    assert ev["args"]["actor"] == dev_account("committer").address
    expect_revert("InvalidStatus", ledger.mark_executing, a["planId"])
    expect_revert("InvalidStatus", ledger.revoke, a["planId"])
    assert not ledger.is_executable(a["planId"], DAY0 + 100)
    # an approver can revoke an executing plan; so can the admin
    b = commit_plan(ledger)
    ledger.mark_executing(b["planId"])
    ledger.revoke(b["planId"], b"tamper", sender="approver1")
    assert ledger.plan_status(b["planId"]) is PlanStatus.REVOKED
    c = commit_plan(ledger)
    ledger.revoke(c["planId"], sender="admin")
    assert status_events(ledger, b["planId"]) == [(0, 1), (1, 2), (2, 4)]
    # a revoked plan id can never be re-committed (replay protection)
    expect_revert("PlanAlreadyExists", commit_plan, ledger, a)


def test_is_executable_window(ledger: Ledger) -> None:
    m = commit_plan(ledger, new_plan(validFrom=DAY0 + 3600, validTo=DAY0 + 7200))
    pid = m["planId"]
    cases = {
        DAY0: False,
        DAY0 + 3599: False,
        DAY0 + 3600: True,
        DAY0 + 5000: True,
        DAY0 + 7199: True,
        DAY0 + 7200: False,
        DAY0 + 86_400: False,
    }
    for ts, ok in cases.items():
        assert ledger.is_executable(pid, ts) is ok, ts
    ledger.mark_executing(pid)
    assert ledger.is_executable(pid, DAY0 + 3600)
    ledger.close(pid)
    assert not ledger.is_executable(pid, DAY0 + 3600)
    assert not ledger.is_executable(os.urandom(32), DAY0 + 3600)


# ---------------------------------------------------------------- Merkle proofs


def test_verify_step_against_python_proofs(ledger: Ledger) -> None:
    tree = make_plan_tree(start=40)
    m = commit_plan(ledger, new_plan(root=tree["R"]))
    pid = m["planId"]
    n = len(tree["step_leaves"])
    assert n == 56
    for i in range(n):
        assert ledger.verify_step(pid, step_values(40 + i), tree["step_proof"](i)), i
    assert ledger.step_leaf_hash(step_values(47)) == tree["step_leaves"][7]
    # tampered values, a shifted step index, another step's proof, a truncated or empty
    # proof and an unknown plan all fail
    v = step_values(45)
    bad = SimpleNamespace(t=v.t, u=[v.u[0] + 1, *v.u[1:]], xhat=v.xhat, band=v.band)
    assert not ledger.verify_step(pid, bad, tree["step_proof"](5))
    wide = SimpleNamespace(t=v.t, u=v.u, xhat=v.xhat, band=[v.band[0] + 1, *v.band[1:]])
    assert not ledger.verify_step(pid, wide, tree["step_proof"](5))
    assert not ledger.verify_step(pid, step_values(46), tree["step_proof"](5))
    assert not ledger.verify_step(pid, v, tree["step_proof"](6))
    assert not ledger.verify_step(pid, v, tree["step_proof"](5)[:-1])
    assert not ledger.verify_step(pid, v, [])
    assert not ledger.verify_step(os.urandom(32), v, tree["step_proof"](5))
    # the earlier name is an alias of the value-level check
    assert ledger.verify_step_data(pid, v, tree["step_proof"](5))


def test_verify_step_rejects_roots_and_internal_nodes(ledger: Ledger) -> None:
    """Second-preimage protection: no public entry point accepts a raw leaf hash, so the
    root, S, an internal node or a meta leaf can never pass as a step."""
    tree = make_plan_tree(start=40)
    pid = commit_plan(ledger, new_plan(root=tree["R"]))["planId"]
    # these WOULD fold to R at hash level (the attack the contract must refuse) ...
    node = tree["s_levels"][1][3]
    upper = proof_of(tree["s_levels"][1:], 3) + [tree["V"]]
    assert merkle_verify(upper, tree["R"], node)
    assert merkle_verify([tree["V"]], tree["R"], tree["S"])
    assert merkle_verify(tree["meta_proof"](0), tree["R"], tree["meta_leaves"][0])
    # ... but the contract ABI has no Merkle check taking a caller-supplied 32-byte leaf
    for name in CONTRACT_NAMES:
        abi = ledger._contract(name).abi
        for e in abi:
            if e["type"] == "function" and e["name"].startswith("verify"):
                assert all(i["name"] != "leaf" for i in e["inputs"]), (name, e["name"])
    dr = ledger._contract("DecisionRegistry")
    with pytest.raises(Exception):  # noqa: B017 - web3 refuses the hash-level signature
        dr.functions.verifyStep(pid, tree["S"], [tree["V"]]).call()
    # and the Python API refuses hashes instead of silently hashing them as values
    for raw in (tree["S"], tree["step_leaves"][0], "0x" + tree["R"].hex()):
        with pytest.raises(TypeError):
            ledger.verify_step(pid, raw, [tree["V"]])
    # a meta leaf's (tag, value) never verifies as a step, nor a step proof as meta
    tag, val = keccak(text="MODEL"), tree["meta_vals"]["MODEL"]
    assert ledger.verify_meta(pid, tag, val, tree["meta_proof"](0))
    assert not ledger.verify_meta(pid, tag, val, tree["step_proof"](0))
    assert not ledger.verify_meta(pid, tag, val, [tree["S"]])
    # meta leaves verify by (tag, value) and only under their own tag
    tags = list(tree["meta_vals"])
    for i, name in enumerate(tags):
        tag, val = keccak(text=name), tree["meta_vals"][name]
        assert ledger.verify_meta(pid, tag, val, tree["meta_proof"](i)), name
        assert not ledger.verify_meta(pid, tag, keccak(text="other"), tree["meta_proof"](i))
        other = keccak(text=tags[(i + 1) % 4])
        assert not ledger.verify_meta(pid, other, val, tree["meta_proof"](i))
    # an unknown tag is refused even with a matching proof
    rogue = leaf_of(META_TYPES, [keccak(text="ROGUE"), b"\x11" * 32])
    t2 = build_levels([rogue, *tree["meta_leaves"][1:]])
    s2 = hash_pair(tree["S"], t2[-1][0])
    pid2 = commit_plan(ledger, new_plan(root=s2))["planId"]
    assert not ledger.verify_meta(
        pid2, keccak(text="ROGUE"), b"\x11" * 32, proof_of(t2, 0) + [tree["S"]]
    )


def test_verify_step_matches_encoding_module(ledger: Ledger) -> None:
    enc = pytest.importorskip("veritwin.ledger.encoding")
    tree = make_plan_tree(start=40)
    pid = commit_plan(ledger, new_plan(root=tree["R"]))["planId"]
    v = step_values(52)
    leaf = enc.StepLeaf(t=v.t, u=tuple(v.u), xhat=tuple(v.xhat), band=tuple(v.band))
    assert leaf.hash() == tree["step_leaves"][12] == ledger.step_leaf_hash(leaf)
    assert ledger.verify_step(pid, leaf, tree["step_proof"](12))


def merkle_verify(proof: Sequence[bytes], root: bytes, leaf: bytes) -> bool:
    node = leaf
    for sib in proof:
        node = hash_pair(node, sib)
    return node == root


def test_reference_tree_matches_merkle_module() -> None:
    merkle = pytest.importorskip("veritwin.ledger.merkle")
    tree = make_plan_tree(start=13)  # 83 step leaves: odd levels exercise promotion
    assert merkle.merkle_root(tree["step_leaves"]) == tree["S"]
    assert merkle.merkle_root(tree["meta_leaves"]) == tree["V"]
    assert merkle.hash_pair(tree["S"], tree["V"]) == tree["R"]
    for i in (0, 1, 41, 82):
        assert merkle.verify(tree["step_proof"](i), tree["R"], tree["step_leaves"][i])


# ---------------------------------------------------------------- evidence


def evidence_values(plan_id: bytes, hour: int, n_out: int = 1) -> list[SimpleNamespace]:
    """EvidenceLeaf-like fixed-point values (x 1000) of the 4 steps of `hour`."""
    out = []
    for k in range(4):
        passed = k >= n_out
        out.append(
            SimpleNamespace(
                plan_id=plan_id,
                t=4 * hour + k,
                u_applied=[400_000, 6_700, 0, 1000, 1000, 0],
                y=[350_000 + 1000 * k, 600, 500],
                dev=[2_000 if passed else 60_000, 5, 3],
                passed=passed,
            )
        )
    return out


def evidence_leaf(v: SimpleNamespace) -> bytes:
    return leaf_of(EVIDENCE_TYPES, [v.plan_id, v.t, v.u_applied, v.y, v.dev, v.passed])


def evidence_hour(plan_id: bytes, hour: int, n_out: int = 1) -> tuple[list[bytes], bytes]:
    leaves = [evidence_leaf(v) for v in evidence_values(plan_id, hour, n_out)]
    return leaves, build_levels(leaves)[-1][0]


def test_attest_requires_existing_plan_and_gate(ledger: Ledger) -> None:
    unknown = os.urandom(32)
    leaves, root = evidence_hour(unknown, 3)
    expect_revert("UnknownPlan", ledger.attest, unknown, 3, root, 4, 1)
    m = commit_plan(ledger)
    pid = m["planId"]
    leaves, root = evidence_hour(pid, 3)
    for sender in ("outsider", "committer", "approver0"):
        expect_revert("Unauthorized", ledger.attest, pid, 3, root, 4, 1, sender=sender)
    rec = ledger.attest(pid, 3, root, 4, 1)
    assert rec.status == 1 and rec.gas_used > 0
    a = ledger.get_attestation(pid, 3)
    assert a.exists and a.evidence_root == root and (a.n_steps, a.n_out_of_band) == (4, 1)
    assert a.attester == dev_account("gate").address and a.attested_at > 0
    assert not ledger.get_attestation(pid, 4).exists
    assert ledger.attestation_count(pid) == 1
    ev = [e for e in ledger.events if e["event"] == "EvidenceAttested"][-1]
    assert ev["args"]["hourIndex"] == 3 and ev["args"]["evidenceRoot"] == "0x" + root.hex()
    # attestations are immutable and validated
    expect_revert("AlreadyAttested", ledger.attest, pid, 3, root, 4, 0)
    expect_revert("InvalidEvidence", ledger.attest, pid, 5, root, 4, 5)
    expect_revert("InvalidEvidence", ledger.attest, pid, 24, root, 4, 0)
    expect_revert("InvalidEvidence", ledger.attest, pid, 5, b"\x00" * 32, 4, 0)
    expect_revert("InvalidEvidence", ledger.attest, pid, 5, root, 0, 0)
    # leaves verify against the attested root
    levels = build_levels(leaves)
    vals = evidence_values(pid, 3)
    for i, v in enumerate(vals):
        assert ledger.verify_evidence(3, v, proof_of(levels, i))
    assert not ledger.verify_evidence(4, vals[0], proof_of(levels, 0))
    assert not ledger.verify_evidence(3, vals[0], proof_of(levels, 1))
    # evidence for hours run before a revocation can still be attested
    ledger.revoke(pid, "drift")
    _, root7 = evidence_hour(pid, 7, n_out=4)
    ledger.attest(pid, 7, root7, 4, 4)
    assert ledger.attestation_count(pid) == 2
    # the gate role lives in DecisionRegistry: revoking it there blocks attestation
    ledger.revoke_role("GATE_ROLE", "gate")
    _, root8 = evidence_hour(pid, 8)
    expect_revert("Unauthorized", ledger.attest, pid, 8, root8, 4, 1)


def test_verify_evidence_value_level(ledger: Ledger) -> None:
    pid = commit_plan(ledger)["planId"]
    vals = evidence_values(pid, 3)
    leaves, root = evidence_hour(pid, 3)
    levels = build_levels(leaves)
    ledger.attest(pid, 3, root, 4, 1)
    # the hour root and its internal nodes fold at hash level but have no entry point
    assert merkle_verify(proof_of(levels[1:], 0), root, levels[1][0])
    with pytest.raises(TypeError):
        ledger.verify_evidence(3, root, [])
    with pytest.raises(Exception):  # noqa: B017 - web3 refuses the hash-level signature
        ledger._contract("EvidenceRegistry").functions.verifyEvidence(
            pid, 3, levels[1][0], proof_of(levels[1:], 0)
        ).call()
    for i, v in enumerate(vals):
        assert ledger.verify_evidence_data(3, v, proof_of(levels, i)), i
    v = vals[0]
    flipped = SimpleNamespace(**{**vars(v), "passed": not v.passed})
    assert not ledger.verify_evidence_data(3, flipped, proof_of(levels, 0))
    other_plan = SimpleNamespace(**{**vars(v), "plan_id": os.urandom(32)})
    assert not ledger.verify_evidence_data(3, other_plan, proof_of(levels, 0))
    assert not ledger.verify_evidence_data(4, v, proof_of(levels, 0))
    assert not ledger.verify_evidence_data(3, v, [])
    # a one-leaf hour: the root is the leaf and the empty proof is valid
    single = evidence_values(pid, 5)[2]
    ledger.attest(pid, 5, evidence_leaf(single), 1, 0)
    assert ledger.verify_evidence_data(5, single, [])
    assert ledger.verify_evidence(5, single, [])


def test_report_deviation(ledger: Ledger) -> None:
    m = commit_plan(ledger)
    pid = m["planId"]
    expect_revert("UnknownPlan", ledger.report_deviation, os.urandom(32), 5, 1000)
    expect_revert("Unauthorized", ledger.report_deviation, pid, 5, 1000, sender="committer")
    ledger.report_deviation(pid, 17, 42_500)
    ledger.report_deviation(pid, 18, -120)
    assert ledger.deviation_count(pid) == 2
    devs = [e["args"] for e in ledger.events if e["event"] == "DeviationDetected"]
    assert [(d["step"], d["magnitudeMilli"]) for d in devs] == [(17, 42_500), (18, -120)]
    assert all(d["reporter"] == dev_account("gate").address for d in devs)


# ---------------------------------------------------------------- events, gas, audit log


def test_events_gas_and_export(ledger: Ledger, tmp_path) -> None:
    tree = make_plan_tree(start=0)
    m = commit_plan(ledger, new_plan(root=tree["R"]))
    pid = m["planId"]
    ledger.mark_executing(pid)
    # pipelined attestations (no wait), then collect receipts
    for hour in range(3):
        _, root = evidence_hour(pid, hour)
        rec = ledger.attest(pid, hour, root, 4, 1, wait=False)
        assert rec.gas_used is None
    done = ledger.wait_pending()
    assert len(done) == 3 and all(r.status == 1 and r.gas_used > 0 for r in done)
    ledger.report_deviation(pid, 9, 1500)
    ledger.close(pid)

    names = [e["event"] for e in ledger.events]
    for ev in (
        "RoleGranted",
        "PlanCommitted",
        "PlanStatusChanged",
        "EvidenceAttested",
        "DeviationDetected",
    ):
        assert ev in names
    # constructor grant (admin) + committer, gate, approver0, approver1 from deploy()
    granted = [e["args"] for e in ledger.events if e["event"] == "RoleGranted"]
    admin = ledger.address_of("admin")
    admin_grant = {"role": "0x" + ROLE_IDS["DEFAULT_ADMIN_ROLE"].hex(), "account": admin}
    assert dict(admin_grant, sender=admin) in granted
    assert len(granted) == 5
    # the chain itself returns the same event stream
    chain_events = ledger.fetch_chain_events()
    assert [(e["event"], e["tx_hash"], e["log_index"]) for e in chain_events] == [
        (e["event"], e["tx_hash"], e["log_index"]) for e in ledger.events
    ]

    txs = [r for r in ledger.records if r.kind == "tx" and r.error is None]
    assert all(r.gas_used and r.gas_used > 21_000 and r.latency_s > 0 for r in txs)
    summary = ledger.gas_summary()
    for key in (
        "DecisionRegistry.constructor",
        "EvidenceRegistry.constructor",
        "DecisionRegistry.commit",
        "DecisionRegistry.markExecuting",
        "DecisionRegistry.close",
        "EvidenceRegistry.attest",
        "EvidenceRegistry.reportDeviation",
    ):
        assert summary[key]["mean_gas"] > 21_000, key
    # gas envelopes (regressions here change the X5 overhead numbers)
    assert summary["DecisionRegistry.commit"]["max_gas"] < 300_000
    assert summary["EvidenceRegistry.attest"]["max_gas"] < 150_000
    assert summary["DecisionRegistry.constructor"]["max_gas"] < 3_000_000
    # view calls (the gate's checks) are timed too, without gas
    assert ledger.verify_step(pid, step_values(7), tree["step_proof"](7))
    calls = ledger.gas_summary()["DecisionRegistry.verifyStep"]
    assert calls["count"] == 1 and calls["mean_latency_s"] > 0 and calls["total_gas"] == 0

    path = ledger.export_log(tmp_path / "ledger_log.json")
    doc = json.loads(path.read_text())
    assert doc["meta"]["backend"] == "tester" and doc["meta"]["chain_id"] == ledger.chain_id
    assert doc["deployment"]["decision_registry"] == ledger.deployment.decision_registry
    assert len(doc["receipts"]) == len(txs)
    assert len(doc["events"]) == len(ledger.events)
    assert doc["gas_summary"]["DecisionRegistry.commit"]["count"] == 1


def test_pipelined_latency_excluded_from_summary(ledger: Ledger, tmp_path) -> None:
    """Caller delay before wait_pending() must not inflate the latency statistics."""
    pid = commit_plan(ledger)["planId"]
    _, r0 = evidence_hour(pid, 0)
    waited = ledger.attest(pid, 0, r0, 4, 1)
    assert not waited.pipelined and waited.send_latency_s is not None
    _, r1 = evidence_hour(pid, 1)
    piped = ledger.attest(pid, 1, r1, 4, 1, wait=False)
    dev = ledger.report_deviation(pid, 5, 1000, wait=False)
    time.sleep(0.4)
    ledger.wait_pending()
    assert piped.pipelined and dev.pipelined and piped.gas_used and piped.gas_used > 21_000
    assert piped.latency_s >= 0.4  # receipt-fetch time: an upper bound, flagged
    assert piped.send_latency_s is not None and piped.send_latency_s < piped.latency_s
    s = ledger.gas_summary()
    att = s["EvidenceRegistry.attest"]
    assert (att["count"], att["latency_count"], att["pipelined_count"]) == (2, 1, 1)
    assert att["mean_latency_s"] == pytest.approx(waited.latency_s)
    assert att["max_latency_s"] < 0.4
    assert att["mean_gas"] == pytest.approx((waited.gas_used + piped.gas_used) / 2)
    rd = s["EvidenceRegistry.reportDeviation"]
    assert rd["latency_count"] == 0 and math.isnan(rd["mean_latency_s"])
    doc = json.loads(ledger.export_log(tmp_path / "log.json").read_text())
    assert doc["gas_summary"]["EvidenceRegistry.reportDeviation"]["mean_latency_s"] is None
    assert any(r["pipelined"] for r in doc["receipts"])


def _fail_first_receipt(ledger: Ledger, monkeypatch: pytest.MonkeyPatch, n_fail: int = 1):
    """Make the first `n_fail` receipts look like on-chain failures (status 0), as a
    pipelined tx can on Besu after passing eth_estimateGas against the latest state."""
    real = ledger._finish
    seen: list[str] = []

    def fake(rec, tx_hash, t0):  # type: ignore[no-untyped-def]
        real(rec, tx_hash, t0)
        seen.append(rec.tx_hash)
        if len(seen) <= n_fail:
            rec.status, rec.error = 0, "TxFailed"
            raise LedgerRevert(rec.fn, "TxFailed", (rec.tx_hash,))

    monkeypatch.setattr(ledger, "_finish", fake)
    return seen


def test_wait_pending_finishes_all_after_failure(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed pipelined tx must not drop the receipts/gas/events of the later ones."""
    pid = commit_plan(ledger)["planId"]
    n_receipts, n_events = len(ledger.receipts), len(ledger.events)
    roots = [evidence_hour(pid, h)[1] for h in range(3)]
    recs = [ledger.attest(pid, h, roots[h], 4, 1, wait=False) for h in range(3)]
    dev = ledger.report_deviation(pid, 9, 500, wait=False)
    _fail_first_receipt(ledger, monkeypatch, n_fail=2)
    with pytest.raises(LedgerRevert) as ei:
        ledger.wait_pending()
    assert ei.value.error == "TxFailed"
    assert ei.value.args_decoded == (recs[0].tx_hash, recs[1].tx_hash)
    # every pipelined tx was finished: receipt, gas and events recorded
    for rec in [*recs, dev]:
        assert rec.gas_used and rec.gas_used > 21_000 and rec.block_number is not None
    assert len(ledger.receipts) == n_receipts + 4
    assert len(ledger.events) - n_events >= 4
    assert ledger._pending == []
    assert ledger.wait_pending() == []
    # failed txs are flagged (and left out of the gas summary); the rest are counted
    assert [r.error for r in recs] == ["TxFailed", "TxFailed", None] and dev.error is None
    s = ledger.gas_summary()
    assert s["EvidenceRegistry.attest"]["count"] == 1
    assert s["EvidenceRegistry.reportDeviation"]["count"] == 1


def test_wait_pending_requeues_on_timeout(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-revert error (e.g. receipt timeout) keeps the unprocessed txs queued."""
    pid = commit_plan(ledger)["planId"]
    recs = [
        ledger.attest(pid, h, evidence_hour(pid, h)[1], 4, 1, wait=False) for h in range(3)
    ]
    real = ledger._finish
    calls = {"n": 0}

    def flaky(rec, tx_hash, t0):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 2:
            raise TimeoutError("receipt timeout")
        real(rec, tx_hash, t0)

    monkeypatch.setattr(ledger, "_finish", flaky)
    with pytest.raises(TimeoutError):
        ledger.wait_pending()
    assert [r for r, _, _ in ledger._pending] == recs[1:]
    done = ledger.wait_pending()
    assert done == recs[1:] and all(r.gas_used for r in recs)


def test_attach_second_client(ledger: Ledger) -> None:
    m = commit_plan(ledger)
    other = Ledger(
        ledger.w3,
        backend="tester",
        url=None,
        accounts=ledger.accounts,
        compiled=ledger.compiled,
    )
    other.attach(ledger.deployment)
    assert other.get_plan(m["planId"]).status is PlanStatus.AUTHORISED
    other.mark_executing(m["planId"])
    assert ledger.plan_status(m["planId"]) is PlanStatus.EXECUTING
