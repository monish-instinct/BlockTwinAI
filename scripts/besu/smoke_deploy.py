"""Smoke test of the VeriTwin contracts on the running Besu QBFT network over HTTP JSON-RPC.

Deploys DecisionRegistry + EvidenceRegistry, commits one EIP-712-approved plan, marks it
executing, verifies a step proof on chain, attests one hour of evidence, reports a deviation and
closes the plan, recording gas and wall-clock latency (seconds) of every call. Also checks that
the network enforces local account permissioning and measures the block period.

Usage (network started with scripts/besu/start.sh):
    uv run python scripts/besu/smoke_deploy.py [--url http://127.0.0.1:8545] [--out FILE]
Prints a JSON summary; writes the full ledger log (receipts, events, records) to --out
(default tools/besu/network/smoke_ledger_log.json).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from eth_abi import encode
from eth_account import Account
from eth_account.messages import encode_typed_data
from eth_utils import keccak

from veritwin.ledger.chain import PLAN_APPROVAL_TYPES, Ledger, PlanStatus, dev_account

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URL = (
    f"http://{os.environ.get('VT_HOST', '127.0.0.1')}:{os.environ.get('VT_RPC_BASE_PORT', '8545')}"
)
DEFAULT_OUT = ROOT / "tools" / "besu" / "network" / "smoke_ledger_log.json"


def _pair(a: bytes, b: bytes) -> bytes:
    return keccak(a + b) if a < b else keccak(b + a)


def _leaf(types: list[str], values: list[Any]) -> bytes:
    return keccak(keccak(encode(types, values)))


def _root_and_proof(leaves: list[bytes], index: int) -> tuple[bytes, list[bytes]]:
    """OpenZeppelin-compatible tree (sorted pairs, odd node promoted): root and proof."""
    level, proof, i = list(leaves), [], index
    while len(level) > 1:
        if i ^ 1 < len(level):
            proof.append(level[i ^ 1])
        nxt = [_pair(level[k], level[k + 1]) for k in range(0, len(level) - 1, 2)]
        if len(level) % 2:
            nxt.append(level[-1])
        level, i = nxt, i // 2
    return level[0], proof


def wait_for_blocks(ledger: Ledger, n: int = 2, timeout_s: float = 60.0) -> list[int]:
    """Wait for `n` new blocks; return the observed block timestamps (unix s)."""
    w3 = ledger.w3
    start = w3.eth.block_number
    deadline = time.time() + timeout_s
    while w3.eth.block_number < start + n:
        if time.time() > deadline:
            raise TimeoutError("chain is not producing blocks")
        time.sleep(0.2)
    head = w3.eth.block_number
    return [int(w3.eth.get_block(b)["timestamp"]) for b in range(max(0, head - 10), head + 1)]


def check_account_permissioning(ledger: Ledger) -> str:
    """Send a correctly priced transaction from an account outside the allow-list; return the
    node's rejection message ("" if it was accepted)."""
    stranger = Account.create()
    base_fee = int(ledger.w3.eth.get_block("latest").get("baseFeePerGas", 0) or 0)
    tx = {
        "to": dev_account("admin").address,
        "value": 0,
        "gas": 21_000,
        "nonce": 0,
        "chainId": ledger.chain_id,
        "maxFeePerGas": 2 * base_fee + 10**9,
        "maxPriorityFeePerGas": 10**9,
    }
    signed = stranger.sign_transaction(tx)
    try:
        ledger.w3.eth.send_raw_transaction(signed.raw_transaction)
    except Exception as exc:  # noqa: BLE001 - any rejection is what we want to report
        return str(exc)
    return ""


def run_smoke(url: str = DEFAULT_URL, out: Path | None = DEFAULT_OUT) -> dict[str, Any]:
    """Deploy, commit, attest and close once on the network at `url`; return measurements."""
    t0 = time.perf_counter()
    ledger = Ledger.connect("http", url, receipt_timeout_s=120.0, poll_s=0.1)
    connect_s = time.perf_counter() - t0
    stamps = wait_for_blocks(ledger, 2)
    periods = [b - a for a, b in itertools.pairwise(stamps)]

    t = time.perf_counter()
    dep = ledger.deploy(approvers=("approver0",))
    deploy_s = time.perf_counter() - t

    # A plan: 8 step leaves + 4 meta leaves, R = commutativeKeccak(S, V).
    step_types = ["uint16", "int64[6]", "int64[7]", "int64[3]"]
    steps = [
        _leaf(step_types, [t_, [400_000, 6_700, 0, 1000, 1000, 0], [500] * 7, [25_000, 50, 30]])
        for t_ in range(88, 96)
    ]
    meta = [
        _leaf(["bytes32", "bytes32"], [keccak(text=k), keccak(text=f"v-{k}")])
        for k in ("MODEL", "TWIN", "REPORT", "INPUTS")
    ]
    s_root, s_proof = _root_and_proof(steps, 3)
    v_root, _ = _root_and_proof(meta, 0)
    root = _pair(s_root, v_root)
    now = int(time.time())
    m = {
        "planId": keccak(
            encode(
                ["string", "string", "uint16", "uint32"],
                ["VeriTwin reference factory", time.strftime("%Y-%m-%d"), 88, int(now)],
            )
        ),
        "root": root,
        "validFrom": now - 60,
        "validTo": now + 3600,
        "twinVersion": keccak(text="twin"),
        "modelHash": keccak(text="model"),
        "reportHash": keccak(text="report"),
    }
    signable = encode_typed_data(
        domain_data=ledger.eip712_domain(), message_types=PLAN_APPROVAL_TYPES, message_data=m
    )
    sig = bytes(Account.sign_message(signable, dev_account("approver0").key).signature)
    args = (
        m["planId"],
        m["root"],
        m["validFrom"],
        m["validTo"],
        m["twinVersion"],
        m["modelHash"],
        m["reportHash"],
    )

    commit = ledger.commit(*args, sig)
    t = time.perf_counter()
    executable = ledger.is_executable(m["planId"], now)
    step3 = SimpleNamespace(
        t=91, u=[400_000, 6_700, 0, 1000, 1000, 0], xhat=[500] * 7, band=[25_000, 50, 30]
    )
    proof_ok = ledger.verify_step(m["planId"], step3, s_proof + [v_root])
    gate_check_s = time.perf_counter() - t
    mark = ledger.mark_executing(m["planId"])
    ev_types = ["bytes32", "uint16", "int64[6]", "int64[3]", "int64[3]", "bool"]
    ev_leaves = [
        _leaf(
            ev_types,
            [
                m["planId"],
                88 + k,
                [400_000, 6_700, 0, 1000, 1000, 0],
                [350_000, 500, 500],
                [1_000, 2, 1],
                True,
            ],
        )
        for k in range(4)
    ]
    ev_root, _ = _root_and_proof(ev_leaves, 0)
    attest = ledger.attest(m["planId"], 22, ev_root, 4, 0)
    deviation = ledger.report_deviation(m["planId"], 90, 12_500)
    close = ledger.close(m["planId"])
    plan = ledger.get_plan(m["planId"])
    attestation = ledger.get_attestation(m["planId"], 22)
    rejection = check_account_permissioning(ledger)

    summary = {
        "url": url,
        "chain_id": ledger.chain_id,
        "client": ledger.w3.client_version,
        "peers": int(ledger.w3.net.peer_count),
        "block_period_s": {"observed": periods, "mean": sum(periods) / max(1, len(periods))},
        "connect_s": connect_s,
        "deploy_total_s": deploy_s,
        "deployment": dep.to_json(),
        "latency_s": {
            "commit": commit.latency_s,
            "mark_executing": mark.latency_s,
            "attest": attest.latency_s,
            "report_deviation": deviation.latency_s,
            "close": close.latency_s,
            "gate_check_views": gate_check_s,
        },
        "gas": {
            "commit": commit.gas_used,
            "mark_executing": mark.gas_used,
            "attest": attest.gas_used,
            "report_deviation": deviation.gas_used,
            "close": close.gas_used,
            **{f"deploy_{k}": v for k, v in dep.deploy_gas.items()},
        },
        "checks": {
            "is_executable": executable,
            "verify_step": proof_ok,
            "final_status": plan.status.name,
            "attested_root_matches": attestation.evidence_root == ev_root,
            "outsider_tx_rejected": "not authorized" in rejection.lower(),
            "outsider_rejection": rejection[:200],
        },
        "events": sorted({e["event"] for e in ledger.events}),
        "gas_summary": ledger.gas_summary(),
    }
    checks = summary["checks"]
    if plan.status is not PlanStatus.CLOSED or not all(
        checks[k]
        for k in ("is_executable", "verify_step", "attested_root_matches", "outsider_tx_rejected")
    ):
        raise RuntimeError(f"smoke checks failed: {summary['checks']}")
    if out is not None:
        ledger.export_log(out)
        summary["log"] = str(out)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    print(json.dumps(run_smoke(args.url, args.out), indent=2, default=str))


if __name__ == "__main__":
    main()
