"""EIP-712 plan approvals: known answers, independent digest, sign/recover, dev keys."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import numpy as np
import pytest
from Crypto.Hash import keccak as _pkeccak
from eth_account import Account
from eth_keys import keys as eth_keys

from veritwin.ledger.encoding import MetaValues, build_plan_commitment, plan_id
from veritwin.ledger.signing import (
    DEFAULT_DEV_KEYS_PATH,
    DOMAIN_NAME,
    DOMAIN_VERSION,
    PLAN_APPROVAL_TYPE,
    PLAN_APPROVAL_TYPEHASH,
    SECP256K1_N,
    DevKeys,
    PlanApproval,
    approval_digest,
    domain_separator,
    ensure_dev_keys,
    generate_dev_keys,
    load_dev_keys,
    main,
    make_dev_keys,
    recover_approver,
    sign_approval,
    struct_hash,
    typed_data,
    verify_approval,
)

CHAIN_ID = 131277322940537  # eth-tester default chain id
CONTRACT = "0x5FbDB2315678afecb367f032d93F642f64180aa3"

# ---- independent reference (hand-rolled ABI words + pycryptodome keccak) ---------------------


def kec(data: bytes) -> bytes:
    return _pkeccak.new(digest_bits=256, data=data).digest()


def w_uint(v: int) -> bytes:
    return v.to_bytes(32, "big")


def w_addr(a: str) -> bytes:
    return bytes(12) + bytes.fromhex(a[2:])


def ref_domain(name: str, version: str, chain_id: int, contract: str) -> bytes:
    th = kec(b"EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)")
    return kec(
        th + kec(name.encode()) + kec(version.encode()) + w_uint(chain_id) + w_addr(contract)
    )


def ref_approval_digest(a: PlanApproval, chain_id: int, contract: str) -> bytes:
    th = kec(
        b"PlanApproval(bytes32 planId,bytes32 root,uint64 validFrom,uint64 validTo,"
        b"bytes32 twinVersion,bytes32 modelHash,bytes32 reportHash)"
    )
    sh = kec(
        th
        + a.plan_id
        + a.root
        + w_uint(a.valid_from)
        + w_uint(a.valid_to)
        + a.twin_version
        + a.model_hash
        + a.report_hash
    )
    return kec(b"\x19\x01" + ref_domain("VeriTwin", "1", chain_id, contract) + sh)


def make_approval(seed: int = 0) -> PlanApproval:
    rng = np.random.default_rng(seed)
    b = [bytes(rng.integers(0, 256, 32, dtype=np.uint8)) for _ in range(5)]
    return PlanApproval(
        plan_id=b[0],
        root=b[1],
        valid_from=1_791_830_000,
        valid_to=1_791_916_400,
        twin_version=b[2],
        model_hash=b[3],
        report_hash=b[4],
    )


# ---- known answers --------------------------------------------------------------------------


def test_eip712_spec_mail_example_known_answer() -> None:
    """The worked example of EIP-712 (Ether Mail, signer = keccak256("cow")).

    Checks the reference hashing used below against the published digest and eth-account's
    signature against the published (v, r, s).
    """
    domain = ref_domain("Ether Mail", "1", 1, "0xCcCCccccCCCCcCCCCCCcCcCccCcCCCcCcccccccC")
    assert domain.hex() == "f2cee375fa42b42143804025fc449deafd50cc031ca257e0b194a650a912090f"
    person_t = b"Person(string name,address wallet)"
    mail_t = b"Mail(Person from,Person to,string contents)" + person_t

    def person(name: str, wallet: str) -> bytes:
        return kec(kec(person_t) + kec(name.encode()) + w_addr(wallet))

    mail = kec(
        kec(mail_t)
        + person("Cow", "0xCD2a3d9F938E13CD947Ec05AbC7FE734Df8DD826")
        + person("Bob", "0xbBbBBBBbbBBBbbbBbbBbbbbBBbBbbbbBbBbbBBbB")
        + kec(b"Hello, Bob!")
    )
    assert mail.hex() == "c52c0ee5d84264471806290a3f2c4cecfc5490626bf912d01f240d7a274b371e"
    digest = kec(b"\x19\x01" + domain + mail)
    assert digest.hex() == "be609aee343fb3c4b28e1df9e632fca64fcfaede20f02e86244efddf30957bd2"

    cow = kec(b"cow")
    full = {
        "types": {
            "EIP712Domain": [
                {"name": "name", "type": "string"},
                {"name": "version", "type": "string"},
                {"name": "chainId", "type": "uint256"},
                {"name": "verifyingContract", "type": "address"},
            ],
            "Person": [{"name": "name", "type": "string"}, {"name": "wallet", "type": "address"}],
            "Mail": [
                {"name": "from", "type": "Person"},
                {"name": "to", "type": "Person"},
                {"name": "contents", "type": "string"},
            ],
        },
        "primaryType": "Mail",
        "domain": {
            "name": "Ether Mail",
            "version": "1",
            "chainId": 1,
            "verifyingContract": "0xCcCCccccCCCCcCCCCCCcCcCccCcCCCcCcccccccC",
        },
        "message": {
            "from": {"name": "Cow", "wallet": "0xCD2a3d9F938E13CD947Ec05AbC7FE734Df8DD826"},
            "to": {"name": "Bob", "wallet": "0xbBbBBBBbbBBBbbbBbbBbbbbBBbBbbbbBbBbbBBbB"},
            "contents": "Hello, Bob!",
        },
    }
    signed = Account.sign_typed_data(cow, full_message=full)
    assert bytes(signed.message_hash) == digest
    assert signed.v == 28
    assert signed.r == 0x4355C47D63924E8A72E509B65029052EB6C299D53A04E167C5775FD466751C9D
    assert signed.s == 0x07299936D304C153F6443DFA05F40FF007D72911B6F72307F996231605B91562


def test_curve_order_constant() -> None:
    from eth_keys.constants import SECPK1_N

    assert SECP256K1_N == SECPK1_N
    # OpenZeppelin ECDSA's upper bound for s
    assert SECP256K1_N // 2 == 0x7FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF5D576E7357A4501DDFE92F46681B20A0


def test_type_strings_and_hashes() -> None:
    assert DOMAIN_NAME == "VeriTwin" and DOMAIN_VERSION == "1"
    assert PLAN_APPROVAL_TYPE == (
        "PlanApproval(bytes32 planId,bytes32 root,uint64 validFrom,uint64 validTo,"
        "bytes32 twinVersion,bytes32 modelHash,bytes32 reportHash)"
    )
    assert PLAN_APPROVAL_TYPEHASH == kec(PLAN_APPROVAL_TYPE.encode())
    assert domain_separator(CHAIN_ID, CONTRACT) == ref_domain("VeriTwin", "1", CHAIN_ID, CONTRACT)
    assert domain_separator(CHAIN_ID, CONTRACT.lower()) == domain_separator(CHAIN_ID, CONTRACT)


@pytest.mark.parametrize("seed", range(5))
def test_digest_matches_reference_and_eth_account(seed: int) -> None:
    a = make_approval(seed)
    ref = ref_approval_digest(a, CHAIN_ID, CONTRACT)
    assert approval_digest(a, chain_id=CHAIN_ID, verifying_contract=CONTRACT) == ref
    key = kec(f"key{seed}".encode())
    signed = Account.sign_typed_data(
        key, full_message=typed_data(a, chain_id=CHAIN_ID, verifying_contract=CONTRACT)
    )
    assert bytes(signed.message_hash) == ref
    assert struct_hash(a) == kec(
        PLAN_APPROVAL_TYPEHASH
        + a.plan_id
        + a.root
        + w_uint(a.valid_from)
        + w_uint(a.valid_to)
        + a.twin_version
        + a.model_hash
        + a.report_hash
    )


# ---- sign / recover -------------------------------------------------------------------------


def test_sign_recover_round_trip_all_key_forms() -> None:
    keys = make_dev_keys(seed=42)
    a = make_approval(1)
    kw = {"chain_id": CHAIN_ID, "verifying_contract": CONTRACT}
    for k in keys.approvers:
        for form in (k, k.private_key, bytes.fromhex(k.private_key[2:]), k.account):
            sig = sign_approval(form, a, **kw)
            assert len(sig) == 65 and sig[64] in (27, 28)
            r, s = int.from_bytes(sig[:32], "big"), int.from_bytes(sig[32:64], "big")
            assert s <= SECP256K1_N // 2  # low-s, accepted by OpenZeppelin ECDSA.recover
            assert recover_approver(sig, a, **kw) == k.address
            assert recover_approver("0x" + sig.hex(), a, **kw) == k.address
            assert verify_approval(sig, a, k.address.lower(), **kw)
            # independent ecrecover on the reference digest (what the contract does)
            pub = eth_keys.Signature(vrs=(sig[64] - 27, r, s)).recover_public_key_from_msg_hash(
                ref_approval_digest(a, CHAIN_ID, CONTRACT)
            )
            assert pub.to_checksum_address() == k.address


def test_wrong_message_domain_or_signer_is_detected() -> None:
    keys = make_dev_keys(seed=7)
    a = make_approval(2)
    kw = {"chain_id": CHAIN_ID, "verifying_contract": CONTRACT}
    approver = keys.approvers[0]
    sig = sign_approval(approver, a, **kw)
    tampered = PlanApproval.from_dict({**a.to_dict(), "root": "0x" + "00" * 32})
    assert recover_approver(sig, tampered, **kw) != approver.address
    assert not verify_approval(sig, tampered, approver.address, **kw)
    later = PlanApproval.from_dict({**a.to_dict(), "valid_to": a.valid_to + 1})
    assert not verify_approval(sig, later, approver.address, **kw)
    assert not verify_approval(sig, a, approver.address, chain_id=1, verifying_contract=CONTRACT)
    assert not verify_approval(
        sig, a, approver.address, chain_id=CHAIN_ID, verifying_contract="0x" + "11" * 20
    )
    # a signature by the committer is not an approver signature
    other = sign_approval(keys.committer, a, **kw)
    assert recover_approver(other, a, **kw) == keys.committer.address
    assert not verify_approval(other, a, approver.address, **kw)


def test_malformed_signatures_and_inputs() -> None:
    a = make_approval(3)
    kw = {"chain_id": CHAIN_ID, "verifying_contract": CONTRACT}
    with pytest.raises(ValueError):
        recover_approver(b"\x00" * 64, a, **kw)
    with pytest.raises(ValueError):
        recover_approver(b"\x00" * 64 + b"\x1b", a, **kw)  # r = s = 0
    assert not verify_approval(b"\x01" * 65, a, CONTRACT, **kw)
    # the malleable twin (r, N - s, v flipped) recovers the same key in plain ecrecover, but
    # OpenZeppelin ECDSA rejects it, and so do we
    key = make_dev_keys(seed=11).approvers[0]
    sig = sign_approval(key, a, **kw)
    r, s, v = sig[:32], int.from_bytes(sig[32:64], "big"), sig[64]
    twin = r + (SECP256K1_N - s).to_bytes(32, "big") + bytes([55 - v])
    pub = eth_keys.Signature(
        vrs=(twin[64] - 27, int.from_bytes(r, "big"), SECP256K1_N - s)
    ).recover_public_key_from_msg_hash(ref_approval_digest(a, CHAIN_ID, CONTRACT))
    assert pub.to_checksum_address() == key.address
    with pytest.raises(ValueError):
        recover_approver(twin, a, **kw)
    assert not verify_approval(twin, a, key.address, **kw)
    with pytest.raises(ValueError):
        recover_approver(sig[:64] + bytes([v - 27]), a, **kw)  # v in {0, 1} is not accepted
    with pytest.raises(ValueError):
        sign_approval("0x" + "00" * 32, a, **kw)  # zero key
    with pytest.raises(ValueError):
        sign_approval(SECP256K1_N.to_bytes(32, "big"), a, **kw)
    with pytest.raises(ValueError):
        typed_data(a, chain_id=0, verifying_contract=CONTRACT)
    with pytest.raises(ValueError):
        typed_data(a, chain_id=CHAIN_ID, verifying_contract="0x1234")


def test_plan_approval_validation_and_dict_round_trip() -> None:
    a = make_approval(4)
    assert PlanApproval.from_dict(json.loads(json.dumps(a.to_dict()))) == a
    with pytest.raises(ValueError):
        PlanApproval.from_dict({**a.to_dict(), "valid_to": a.valid_from - 1})
    with pytest.raises(ValueError):
        PlanApproval.from_dict({**a.to_dict(), "valid_to": 2**64})
    with pytest.raises(ValueError):
        PlanApproval.from_dict({**a.to_dict(), "root": "0x1234"})


def test_approval_from_commitment() -> None:
    rng = np.random.default_rng(0)
    meta = MetaValues(*(bytes(rng.integers(0, 256, 32, dtype=np.uint8)) for _ in range(4)))
    c = build_plan_commitment(
        rng.uniform(0, 1, (96, 6)),
        rng.uniform(0, 1, (97, 7)),
        [10.0, 0.05, 0.05],
        start_step=16,
        meta=meta,
    )
    pid = plan_id("VeriTwin reference factory", "2026-10-12", 16, 0)
    a = PlanApproval.from_commitment(pid, c, 100, 200)
    assert a.root == c.root and a.plan_id == pid
    assert (a.twin_version, a.model_hash, a.report_hash) == (
        meta.twin_version,
        meta.model_hash,
        meta.report_hash,
    )
    keys = make_dev_keys(seed=1)
    sig = sign_approval(keys.approvers[2], a, chain_id=CHAIN_ID, verifying_contract=CONTRACT)
    assert verify_approval(
        sig, a, keys.approvers[2].address, chain_id=CHAIN_ID, verifying_contract=CONTRACT
    )


# ---- development keys -----------------------------------------------------------------------


def test_generate_and_load_dev_keys(tmp_path: Path) -> None:
    p = tmp_path / "keys" / "dev_approvers.json"
    keys = generate_dev_keys(p)
    raw = json.loads(p.read_text())
    assert raw["test_only"] is True and "TEST ONLY" in raw["WARNING"]
    assert len(raw["approvers"]) == 3
    assert {raw["committer"]["role"], raw["gate"]["role"]} == {"committer", "gate"}
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    loaded = load_dev_keys(p)
    assert loaded == keys
    assert len({k.address for k in loaded.all()}) == 5
    assert loaded.by_name("gate") == keys.gate
    assert loaded.by_address(keys.committer.address.lower()) == keys.committer
    for k in loaded.all():
        assert Account.from_key(k.private_key).address == k.address
        assert k.private_key not in repr(k)
    with pytest.raises(FileExistsError):
        generate_dev_keys(p)
    replaced = generate_dev_keys(p, overwrite=True)
    assert replaced.gate.address != keys.gate.address  # fresh random keys
    assert ensure_dev_keys(p) == replaced


def test_seeded_keys_are_deterministic(tmp_path: Path) -> None:
    a, b = make_dev_keys(seed=5), make_dev_keys(seed=5)
    assert a == b
    assert make_dev_keys(seed=6).approvers[0].address != a.approvers[0].address
    assert len(make_dev_keys(n_approvers=4, seed=5).approvers) == 4
    with pytest.raises(ValueError):
        make_dev_keys(n_approvers=0)
    p = tmp_path / "k.json"
    assert ensure_dev_keys(p, seed=5) == a  # generated
    assert ensure_dev_keys(p) == a  # loaded


def test_load_rejects_bad_files(tmp_path: Path) -> None:
    keys = make_dev_keys(seed=9)
    d = keys.to_dict()
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({**d, "test_only": False}))
    with pytest.raises(ValueError):
        load_dev_keys(p)
    wrong = json.loads(json.dumps(d))
    wrong["approvers"][0]["address"] = keys.gate.address
    p.write_text(json.dumps(wrong))
    with pytest.raises(ValueError):
        load_dev_keys(p)
    dup = json.loads(json.dumps(d))
    dup["approvers"][1] = dup["approvers"][0]
    p.write_text(json.dumps(dup))
    with pytest.raises(ValueError):
        load_dev_keys(p)
    swapped = json.loads(json.dumps(d))
    swapped["gate"]["role"] = "approver"
    p.write_text(json.dumps(swapped))
    with pytest.raises(ValueError):
        load_dev_keys(p)


def test_cli_writes_key_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = tmp_path / "cli.json"
    assert main(["--path", str(p), "--seed", "3"]) == 0
    out = capsys.readouterr().out
    keys = load_dev_keys(p)
    assert keys == make_dev_keys(seed=3)
    assert keys.gate.address in out and keys.gate.private_key not in out


def test_repository_key_file_is_test_only() -> None:
    """keys/dev_approvers.json, when generated, must be a valid test-only key set."""
    if not DEFAULT_DEV_KEYS_PATH.exists():
        pytest.skip("keys/dev_approvers.json not generated yet")
    keys = load_dev_keys(DEFAULT_DEV_KEYS_PATH)
    assert isinstance(keys, DevKeys)
    assert len(keys.approvers) == 3
