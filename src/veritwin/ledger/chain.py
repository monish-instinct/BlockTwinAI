"""Ledger client for the VeriTwin contracts (module M11).

`Ledger.connect(backend="tester" | "http", url=None)` returns a client bound to either an
in-process py-evm chain (eth-tester) or a JSON-RPC node (the 4-validator Besu QBFT network of
`scripts/besu/`). `deploy()` deploys `DecisionRegistry` and `EvidenceRegistry` and grants roles;
typed wrappers cover every contract function. Every transaction and every view call is
recorded with gas used and wall-clock latency (seconds), every event is decoded, and
`export_log(path)` writes all of it as JSON for offline audit.

Transactions are always signed locally (eth-account) and sent raw, on both backends, so the
measured latencies are comparable. The default signers are deterministic *development* accounts
derived from public labels (`dev_account("admin")` ...). They are test-only keys: anyone can
derive them. The Besu genesis written by `scripts/besu/generate_network.py` funds the same
addresses.

Units: gas in gas units, latency in seconds, `valid_from`/`valid_to`/`now_ts` in unix seconds,
fixed-point magnitudes in thousandths (`FIXED_POINT = 1000`).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

from eth_account import Account
from eth_account.signers.local import LocalAccount
from eth_utils import function_abi_to_4byte_selector, keccak, to_checksum_address
from hexbytes import HexBytes
from web3 import Web3
from web3.exceptions import ContractLogicError

try:  # eth-tester raises its own exception type for reverts during estimate/call
    from eth_tester.exceptions import TransactionFailed as _TesterFailed
except ImportError:  # pragma: no cover - eth-tester is a project dependency

    class _TesterFailed(Exception):  # type: ignore[no-redef]
        pass


_REVERTS: tuple[type[BaseException], ...] = (ContractLogicError, _TesterFailed)

from veritwin.ledger.compile import CompiledContract, compile_contracts

ROLE_NAMES: tuple[str, ...] = ("APPROVER_ROLE", "COMMITTER_ROLE", "GATE_ROLE")
DEFAULT_ADMIN_ROLE = b"\x00" * 32
ROLE_IDS: dict[str, bytes] = {name: keccak(text=name) for name in ROLE_NAMES}
ROLE_IDS["DEFAULT_ADMIN_ROLE"] = DEFAULT_ADMIN_ROLE

EIP712_NAME = "VeriTwin"
EIP712_VERSION = "1"
PLAN_APPROVAL_TYPES: dict[str, list[dict[str, str]]] = {
    "PlanApproval": [
        {"name": "planId", "type": "bytes32"},
        {"name": "root", "type": "bytes32"},
        {"name": "validFrom", "type": "uint64"},
        {"name": "validTo", "type": "uint64"},
        {"name": "twinVersion", "type": "bytes32"},
        {"name": "modelHash", "type": "bytes32"},
        {"name": "reportHash", "type": "bytes32"},
    ]
}

DEV_ACCOUNT_LABELS: tuple[str, ...] = (
    "admin",
    "committer",
    "gate",
    "approver0",
    "approver1",
    "outsider",
)
DEV_FUNDING_WEI = 10**21  # 1000 ether per development account
# Transaction gas limit = eth_estimateGas x this factor (estimation also surfaces reverts
# before anything is sent).
_GAS_HEADROOM = 1.25


class LedgerError(RuntimeError):
    """Any failure talking to the ledger."""


class LedgerRevert(LedgerError):
    """A contract call reverted. `error` is the custom error name (or "Error"/"Panic")."""

    def __init__(self, fn: str, error: str, args: tuple[Any, ...] = (), raw: str = "") -> None:
        super().__init__(f"{fn} reverted with {error}{tuple(args)!r}")
        self.fn = fn
        self.error = error
        self.args_decoded = args
        self.raw = raw


def _require_values(leaf: Any, attrs: tuple[str, ...], fn: str) -> None:
    """Refuse a raw leaf hash: on-chain Merkle checks take leaf VALUES only (a 32-byte hash
    could be an internal node, i.e. a second preimage)."""
    if isinstance(leaf, (bytes, bytearray, str)) or not all(hasattr(leaf, a) for a in attrs):
        raise TypeError(
            f"{fn}: pass the leaf values (attributes {', '.join(attrs)}), not a leaf hash"
        )


class PlanStatus(IntEnum):
    """Mirror of DecisionRegistry.Status."""

    NONE = 0
    AUTHORISED = 1
    EXECUTING = 2
    CLOSED = 3
    REVOKED = 4


@dataclass(frozen=True)
class PlanRecord:
    """On-chain plan entry. Hashes are raw 32-byte values; times are unix seconds."""

    plan_id: bytes
    root: bytes
    twin_version: bytes
    model_hash: bytes
    report_hash: bytes
    valid_from: int
    valid_to: int
    committed_at: int
    status_changed_at: int
    approver: str
    committer: str
    status: PlanStatus


@dataclass(frozen=True)
class AttestationRecord:
    """On-chain hourly evidence attestation (empty root = not attested)."""

    plan_id: bytes
    hour_index: int
    evidence_root: bytes
    n_steps: int
    n_out_of_band: int
    attested_at: int
    attester: str

    @property
    def exists(self) -> bool:
        return self.evidence_root != b"\x00" * 32


@dataclass
class CallRecord:
    """One ledger interaction. kind is "tx" (state-changing) or "call" (view).

    latency_s is wall time from the start of the wrapper until the receipt (tx) or result
    (call) was available, seconds. gas_used is from the receipt (None for views).

    A transaction sent with ``wait=False`` is ``pipelined``: its receipt is only fetched when
    ``wait_pending()`` runs, so its latency_s is an UPPER BOUND that includes whatever the
    caller did in between. ``gas_summary()`` therefore leaves pipelined records out of the
    latency statistics (their gas still counts). send_latency_s is the time until the node
    accepted the raw transaction, seconds (txs only).
    """

    kind: str
    contract: str
    fn: str
    sender: str | None
    latency_s: float
    started_at: float
    tx_hash: str | None = None
    block_number: int | None = None
    gas_used: int | None = None
    status: int | None = None
    calldata_bytes: int = 0
    error: str | None = None
    pipelined: bool = False
    send_latency_s: float | None = None


@dataclass(frozen=True)
class Deployment:
    """Addresses of a deployed contract pair plus deployment bookkeeping."""

    chain_id: int
    decision_registry: str
    evidence_registry: str
    admin: str
    block_number: int
    deploy_gas: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Deployment:
        return cls(**d)


def dev_account(label: str) -> LocalAccount:
    """Deterministic development account for `label` (TEST ONLY: key = keccak(label tag))."""
    key = keccak(text=f"veritwin-dev-account:{label}")
    return Account.from_key(key)


def dev_accounts(labels: Iterable[str] = DEV_ACCOUNT_LABELS) -> dict[str, LocalAccount]:
    """Development accounts by label (see `dev_account`)."""
    return {label: dev_account(label) for label in labels}


def to_bytes32(value: bytes | bytearray | str | HexBytes) -> bytes:
    """Coerce a 32-byte value given as bytes or hex (with or without 0x) to bytes."""
    if isinstance(value, str):
        s = value[2:] if value.startswith(("0x", "0X")) else value
        out = bytes.fromhex(s)
    else:
        out = bytes(value)
    if len(out) != 32:
        raise ValueError(f"expected 32 bytes, got {len(out)}")
    return out


def _jsonable(obj: Any) -> Any:
    """Recursively convert web3 results (bytes, AttributeDict, tuples) to JSON types."""
    if isinstance(obj, bytes | bytearray | HexBytes):
        return "0x" + bytes(obj).hex()
    if isinstance(obj, dict) or hasattr(obj, "items"):
        return {str(k): _jsonable(v) for k, v in dict(obj).items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, IntEnum):
        return int(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None  # strict JSON has no NaN/Infinity
    return obj


def _revert_bytes(exc: BaseException) -> bytes | None:
    """Raw revert payload (selector + ABI args) from a web3 or eth-tester exception, if any."""
    data = getattr(exc, "data", None)
    if isinstance(data, dict):
        data = data.get("data")
    if isinstance(data, str) and data.startswith("0x"):
        try:
            return bytes.fromhex(data[2:])
        except ValueError:
            pass
    # eth-tester re-raises TransactionFailed("execution reverted: b'...'") from the original
    # TransactionFailed whose first argument is the raw payload.
    seen: BaseException | None = exc
    for _ in range(4):
        if seen is None:
            break
        if seen.args and isinstance(seen.args[0], bytes | bytearray):
            return bytes(seen.args[0])
        seen = seen.__cause__ or seen.__context__
    text = str(exc)
    marker = "execution reverted: b"
    if marker in text:
        import ast

        try:
            lit = ast.literal_eval(text[text.index(marker) + len("execution reverted: ") :])
        except (ValueError, SyntaxError):
            return None
        if isinstance(lit, bytes):
            return lit
    return None


def _event_topics(abi: list[dict[str, Any]]) -> dict[bytes, str]:
    """topic0 -> event name for the non-anonymous events of an ABI (no tuple arguments)."""
    out: dict[bytes, str] = {}
    for entry in abi:
        if entry.get("type") == "event" and not entry.get("anonymous", False):
            sig = f"{entry['name']}({','.join(i['type'] for i in entry['inputs'])})"
            out[keccak(text=sig)] = entry["name"]
    return out


def _error_selectors(abis: Iterable[list[dict[str, Any]]]) -> dict[bytes, tuple[str, list[str]]]:
    """4-byte selector -> (error name, input types) for every custom error in the ABIs."""
    out: dict[bytes, tuple[str, list[str]]] = {
        bytes.fromhex("08c379a0"): ("Error", ["string"]),
        bytes.fromhex("4e487b71"): ("Panic", ["uint256"]),
    }
    for abi in abis:
        for entry in abi:
            if entry.get("type") != "error":
                continue
            types = [i["type"] for i in entry.get("inputs", [])]
            out[function_abi_to_4byte_selector(entry)] = (entry["name"], types)
    return out


class Ledger:
    """Client for DecisionRegistry + EvidenceRegistry on an eth-tester or JSON-RPC chain.

    Create with `Ledger.connect(...)`, then `deploy()` (or `attach(...)` to an existing
    deployment). `records` holds a CallRecord per interaction, `events` every decoded event,
    `receipts` every transaction receipt (JSON-ready dicts).
    """

    def __init__(
        self,
        w3: Web3,
        *,
        backend: str,
        url: str | None,
        accounts: dict[str, LocalAccount],
        compiled: dict[str, CompiledContract],
        receipt_timeout_s: float = 120.0,
        poll_s: float = 0.05,
        record_calls: bool = True,
    ) -> None:
        self.w3 = w3
        self.backend = backend
        self.url = url
        self.accounts: dict[str, LocalAccount] = dict(accounts)
        self.compiled = compiled
        self.receipt_timeout_s = receipt_timeout_s
        self.poll_s = poll_s
        self.record_calls = record_calls
        self.chain_id: int = int(w3.eth.chain_id)
        self.deployment: Deployment | None = None
        self.records: list[CallRecord] = []
        self.events: list[dict[str, Any]] = []
        self.receipts: list[dict[str, Any]] = []
        self._contracts: dict[str, Any] = {}
        self._nonces: dict[str, int] = {}
        self._pending: list[tuple[CallRecord, HexBytes, float]] = []
        self._errors = _error_selectors(c.abi for c in compiled.values())
        self._topics = {name: _event_topics(c.abi) for name, c in compiled.items()}

    # ------------------------------------------------------------------ construction

    @classmethod
    def connect(
        cls,
        backend: str = "tester",
        url: str | None = None,
        *,
        accounts: dict[str, LocalAccount] | None = None,
        compiled: dict[str, CompiledContract] | None = None,
        receipt_timeout_s: float = 120.0,
        poll_s: float | None = None,
        record_calls: bool = True,
        request_timeout_s: float = 30.0,
    ) -> Ledger:
        """Connect to a chain.

        Args:
            backend: "tester" (in-process py-evm via EthereumTesterProvider; development accounts
                are funded automatically) or "http" (JSON-RPC at `url`, e.g. Besu
                http://127.0.0.1:8545; the accounts must already be funded, as the generated
                Besu genesis does).
            url: JSON-RPC endpoint for backend "http".
            accounts: signer accounts by alias; default `dev_accounts()` (admin, committer,
                gate, approver0, approver1, outsider).
            compiled: compiled contracts; default `compile_contracts()` (build cache).
            receipt_timeout_s: max wait for a transaction receipt, seconds.
            poll_s: receipt polling interval, seconds (default 0.01 tester, 0.1 http).
            record_calls: also record view calls (latency) in `records`.
            request_timeout_s: HTTP request timeout, seconds.
        """
        accts = dict(accounts) if accounts is not None else dev_accounts()
        comp = compiled if compiled is not None else compile_contracts()
        if backend == "tester":
            from eth_tester import EthereumTester, PyEVMBackend
            from web3 import EthereumTesterProvider

            evm_backend = PyEVMBackend()
            tester = EthereumTester(evm_backend)
            w3 = Web3(EthereumTesterProvider(tester))
            ledger = cls(
                w3,
                backend=backend,
                url=None,
                accounts=accts,
                compiled=comp,
                receipt_timeout_s=receipt_timeout_s,
                poll_s=0.01 if poll_s is None else poll_s,
                record_calls=record_calls,
            )
            faucet = Account.from_key(evm_backend.account_keys[0])
            ledger._faucet = faucet
            for acct in accts.values():
                ledger.fund(acct.address)
            return ledger
        if backend == "http":
            if not url:
                raise ValueError("backend 'http' needs a url")
            from web3 import HTTPProvider
            from web3.middleware import ExtraDataToPOAMiddleware

            w3 = Web3(HTTPProvider(url, request_kwargs={"timeout": request_timeout_s}))
            # QBFT/IBFT blocks carry > 32 bytes of extraData (validators, seals).
            w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
            if not w3.is_connected():
                raise LedgerError(f"no JSON-RPC node at {url}")
            return cls(
                w3,
                backend=backend,
                url=url,
                accounts=accts,
                compiled=comp,
                receipt_timeout_s=receipt_timeout_s,
                poll_s=0.1 if poll_s is None else poll_s,
                record_calls=record_calls,
            )
        raise ValueError(f"unknown backend {backend!r} (use 'tester' or 'http')")

    _faucet: LocalAccount | None = None

    def add_account(self, alias: str, key: bytes | str, *, fund: bool = True) -> LocalAccount:
        """Register a signer under `alias`; on the tester backend optionally fund it."""
        acct = Account.from_key(key)
        self.accounts[alias] = acct
        if fund and self.backend == "tester":
            self.fund(acct.address)
        return acct

    def fund(self, address: str, wei: int = DEV_FUNDING_WEI) -> None:
        """Send `wei` from the eth-tester faucet (tester backend only)."""
        if self._faucet is None:
            raise LedgerError("funding is only available on the tester backend")
        addr = to_checksum_address(address)
        if self.w3.eth.get_balance(addr) >= wei:
            return
        tx = {
            "to": addr,
            "value": wei,
            "gas": 21000,
            "nonce": self._next_nonce(self._faucet.address),
            "chainId": self.chain_id,
            "maxFeePerGas": 2 * self._base_fee() + 10**9,
            "maxPriorityFeePerGas": 10**9,
        }
        signed = self._faucet.sign_transaction(tx)
        h = self.w3.eth.send_raw_transaction(signed.raw_transaction)
        self.w3.eth.wait_for_transaction_receipt(h, timeout=self.receipt_timeout_s)

    def address_of(self, who: str | LocalAccount) -> str:
        """Checksum address of an alias, a LocalAccount or an address string."""
        if isinstance(who, LocalAccount):
            return who.address
        if who in self.accounts:
            return self.accounts[who].address
        return to_checksum_address(who)

    def _signer(self, who: str | LocalAccount) -> LocalAccount:
        if isinstance(who, LocalAccount):
            return who
        if who in self.accounts:
            return self.accounts[who]
        for acct in self.accounts.values():
            if acct.address.lower() == str(who).lower():
                return acct
        raise LedgerError(f"no local key for sender {who!r}; add it with add_account()")

    # ------------------------------------------------------------------ transport

    def _base_fee(self) -> int:
        block = self.w3.eth.get_block("latest")
        return int(block.get("baseFeePerGas", 0) or 0)

    def _next_nonce(self, address: str) -> int:
        if address not in self._nonces:
            self._nonces[address] = int(self.w3.eth.get_transaction_count(address, "pending"))
        n = self._nonces[address]
        self._nonces[address] = n + 1
        return n

    def _decode_revert(self, fn: str, exc: Exception) -> LedgerRevert:
        """Map a revert (web3 ContractLogicError or eth-tester TransactionFailed) to a
        LedgerRevert carrying the custom error name and decoded arguments."""
        raw = _revert_bytes(exc)
        if raw is not None and len(raw) >= 4 and raw[:4] in self._errors:
            from eth_abi import decode
            from eth_abi.exceptions import DecodingError

            name, types = self._errors[raw[:4]]
            try:
                args = tuple(decode(types, raw[4:]))
            except (DecodingError, ValueError):  # malformed payload
                args = ()
            return LedgerRevert(fn, name, args, "0x" + raw.hex())
        msg = getattr(exc, "message", None) or str(exc)
        return LedgerRevert(fn, "Revert", (msg,), "0x" + raw.hex() if raw else "")

    def _send(
        self,
        contract: str,
        fn_name: str,
        call: Any,
        sender: str | LocalAccount,
        *,
        wait: bool = True,
    ) -> CallRecord:
        """Estimate, sign locally, send raw and (optionally) wait for the receipt."""
        acct = self._signer(sender)
        started = time.time()
        t0 = time.perf_counter()
        rec = CallRecord(
            kind="tx",
            contract=contract,
            fn=fn_name,
            sender=acct.address,
            latency_s=0.0,
            started_at=started,
        )
        try:
            gas = int(call.estimate_gas({"from": acct.address}) * _GAS_HEADROOM)
            tx = call.build_transaction(
                {
                    "from": acct.address,
                    "nonce": self._next_nonce(acct.address),
                    "chainId": self.chain_id,
                    "gas": gas,
                }
            )
        except _REVERTS as exc:
            # Revert caught at estimation: nothing was sent, the reserved nonce is unused.
            self._nonces.pop(acct.address, None)
            err = self._decode_revert(fn_name, exc)
            rec.latency_s = time.perf_counter() - t0
            rec.error = err.error
            self.records.append(rec)
            raise err from exc
        rec.calldata_bytes = (len(tx.get("data", "0x")) - 2) // 2
        signed = acct.sign_transaction(tx)
        try:
            tx_hash = self.w3.eth.send_raw_transaction(signed.raw_transaction)
        except Exception as exc:
            self._nonces.pop(acct.address, None)
            rec.latency_s = time.perf_counter() - t0
            rec.error = type(exc).__name__
            self.records.append(rec)
            raise LedgerError(f"{fn_name}: send failed: {exc}") from exc
        rec.tx_hash = "0x" + bytes(tx_hash).hex()
        rec.send_latency_s = time.perf_counter() - t0
        self.records.append(rec)
        if not wait:
            rec.pipelined = True
            self._pending.append((rec, HexBytes(tx_hash), t0))
            return rec
        self._finish(rec, HexBytes(tx_hash), t0)
        return rec

    def _finish(self, rec: CallRecord, tx_hash: HexBytes, t0: float) -> None:
        receipt = self.w3.eth.wait_for_transaction_receipt(
            tx_hash, timeout=self.receipt_timeout_s, poll_latency=self.poll_s
        )
        rec.latency_s = time.perf_counter() - t0
        rec.block_number = int(receipt["blockNumber"])
        rec.gas_used = int(receipt["gasUsed"])
        rec.status = int(receipt["status"])
        self.receipts.append(
            {
                "tx_hash": rec.tx_hash,
                "contract": rec.contract,
                "fn": rec.fn,
                "from": receipt["from"],
                "to": receipt.get("to"),
                "contract_address": receipt.get("contractAddress"),
                "block_number": rec.block_number,
                "block_hash": "0x" + bytes(receipt["blockHash"]).hex(),
                "gas_used": rec.gas_used,
                "effective_gas_price": int(receipt.get("effectiveGasPrice", 0) or 0),
                "status": rec.status,
                "n_logs": len(receipt["logs"]),
                "latency_s": rec.latency_s,
                "pipelined": rec.pipelined,
            }
        )
        self.events.extend(self._decode_logs(receipt["logs"]))
        if rec.status != 1:
            rec.error = "TxFailed"
            raise LedgerRevert(rec.fn, "TxFailed", (rec.tx_hash,))

    def wait_pending(self) -> list[CallRecord]:
        """Wait for every transaction sent with wait=False; return their records.

        Their latency_s is measured to the moment the receipt is fetched here (an upper bound
        on inclusion latency, flagged ``pipelined``), see :class:`CallRecord`.

        Every pending transaction is finished (receipt, gas and events recorded) even when an
        earlier one failed on chain; failures are collected and raised once at the end as a
        single :class:`LedgerRevert` (reason ``"TxFailed"``, args = the failed tx hashes).
        Non-revert errors (e.g. a receipt timeout) put the unprocessed entries back in the
        queue before propagating, so a later call can still finish them."""
        done: list[CallRecord] = []
        failed: list[CallRecord] = []
        pending, self._pending = self._pending, []
        for k, (rec, tx_hash, t0) in enumerate(pending):
            try:
                self._finish(rec, tx_hash, t0)
            except LedgerRevert:
                failed.append(rec)
            except BaseException:
                self._pending = pending[k:] + self._pending
                raise
            done.append(rec)
        if failed:
            fns = ",".join(r.fn for r in failed)
            raise LedgerRevert(fns, "TxFailed", tuple(r.tx_hash for r in failed))
        return done

    def _call(self, contract: str, fn_name: str, *args: Any) -> Any:
        """Run a view function and record its latency."""
        c = self._contract(contract)
        t0 = time.perf_counter()
        started = time.time()
        try:
            out = c.functions[fn_name](*args).call()
        except _REVERTS as exc:
            raise self._decode_revert(fn_name, exc) from exc
        finally:
            if self.record_calls:
                self.records.append(
                    CallRecord(
                        kind="call",
                        contract=contract,
                        fn=fn_name,
                        sender=None,
                        latency_s=time.perf_counter() - t0,
                        started_at=started,
                    )
                )
        return out

    def _contract(self, name: str) -> Any:
        if name not in self._contracts:
            raise LedgerError("contracts not deployed; call deploy() or attach() first")
        return self._contracts[name]

    def _decode_logs(self, logs: Sequence[Any]) -> list[dict[str, Any]]:
        """Decode logs emitted by the bound contracts (others are ignored)."""
        by_addr = {c.address.lower(): (name, c) for name, c in self._contracts.items()}
        out: list[dict[str, Any]] = []
        for log in logs:
            hit = by_addr.get(str(log["address"]).lower())
            if hit is None or not log["topics"]:
                continue
            name, c = hit
            event = self._topics[name].get(bytes(log["topics"][0]))
            if event is None:
                continue
            decoded = c.events[event]().process_log(log)
            out.append(
                {
                    "contract": name,
                    "event": event,
                    "args": _jsonable(dict(decoded["args"])),
                    "tx_hash": "0x" + bytes(log["transactionHash"]).hex(),
                    "block_number": int(log["blockNumber"]),
                    "log_index": int(log["logIndex"]),
                }
            )
        return out

    # ------------------------------------------------------------------ deployment

    def deploy(
        self,
        *,
        admin: str | LocalAccount = "admin",
        committers: Sequence[str | LocalAccount] = ("committer",),
        gates: Sequence[str | LocalAccount] = ("gate",),
        approvers: Sequence[str | LocalAccount] = ("approver0",),
    ) -> Deployment:
        """Deploy DecisionRegistry(admin) and EvidenceRegistry(registry), then grant roles.

        Role holders may be aliases, LocalAccounts or plain addresses (approvers only need an
        address: they sign off-chain).
        """
        admin_acct = self._signer(admin)
        addrs: dict[str, str] = {}
        gas: dict[str, int] = {}
        first_block: int | None = None
        for name, args in (
            ("DecisionRegistry", (admin_acct.address,)),
            ("EvidenceRegistry", None),
        ):
            comp = self.compiled[name]
            factory = self.w3.eth.contract(abi=comp.abi, bytecode=comp.bytecode)
            ctor_args = args if args is not None else (addrs["DecisionRegistry"],)
            rec = self._send(name, "constructor", factory.constructor(*ctor_args), admin_acct)
            receipt = self.w3.eth.get_transaction_receipt(rec.tx_hash)
            addrs[name] = to_checksum_address(receipt["contractAddress"])
            gas[name] = int(rec.gas_used or 0)
            if first_block is None:
                first_block = int(receipt["blockNumber"])
            self._contracts[name] = self.w3.eth.contract(address=addrs[name], abi=comp.abi)
            # Constructor events (RoleGranted for the admin) could only be decoded now that
            # the contract address is bound.
            self.events.extend(self._decode_logs(receipt["logs"]))
        for role, holders in (
            ("COMMITTER_ROLE", committers),
            ("GATE_ROLE", gates),
            ("APPROVER_ROLE", approvers),
        ):
            for h in holders:
                self.grant_role(role, h, sender=admin_acct)
        self.deployment = Deployment(
            chain_id=self.chain_id,
            decision_registry=addrs["DecisionRegistry"],
            evidence_registry=addrs["EvidenceRegistry"],
            admin=admin_acct.address,
            block_number=int(first_block or 0),
            deploy_gas=gas,
        )
        return self.deployment

    def attach(self, deployment: Deployment) -> None:
        """Bind to contracts deployed earlier (e.g. loaded with Deployment.from_json)."""
        if deployment.chain_id != self.chain_id:
            raise LedgerError(
                f"deployment is for chain {deployment.chain_id}, connected to {self.chain_id}"
            )
        for name, addr in (
            ("DecisionRegistry", deployment.decision_registry),
            ("EvidenceRegistry", deployment.evidence_registry),
        ):
            if len(self.w3.eth.get_code(addr)) == 0:
                raise LedgerError(f"no contract code at {addr} ({name})")
            self._contracts[name] = self.w3.eth.contract(
                address=to_checksum_address(addr), abi=self.compiled[name].abi
            )
        self.deployment = deployment

    # ------------------------------------------------------------------ roles

    def grant_role(
        self, role: str, account: str | LocalAccount, *, sender: str | LocalAccount = "admin"
    ) -> CallRecord:
        """grantRole(ROLE_IDS[role], account) from an admin."""
        c = self._contract("DecisionRegistry")
        call = c.functions.grantRole(ROLE_IDS[role], self.address_of(account))
        return self._send("DecisionRegistry", "grantRole", call, sender)

    def revoke_role(
        self, role: str, account: str | LocalAccount, *, sender: str | LocalAccount = "admin"
    ) -> CallRecord:
        """revokeRole(ROLE_IDS[role], account) from an admin."""
        c = self._contract("DecisionRegistry")
        call = c.functions.revokeRole(ROLE_IDS[role], self.address_of(account))
        return self._send("DecisionRegistry", "revokeRole", call, sender)

    def has_role(self, role: str, account: str | LocalAccount) -> bool:
        return bool(
            self._call("DecisionRegistry", "hasRole", ROLE_IDS[role], self.address_of(account))
        )

    # ------------------------------------------------------------------ EIP-712

    def eip712_domain(self) -> dict[str, Any]:
        """EIP-712 domain of the deployed DecisionRegistry (for signing.py / eth-account)."""
        return {
            "name": EIP712_NAME,
            "version": EIP712_VERSION,
            "chainId": self.chain_id,
            "verifyingContract": self._contract("DecisionRegistry").address,
        }

    def approval_digest(
        self,
        plan_id: bytes | str,
        root: bytes | str,
        valid_from: int,
        valid_to: int,
        twin_version: bytes | str,
        model_hash: bytes | str,
        report_hash: bytes | str,
    ) -> bytes:
        """On-chain EIP-712 digest of a PlanApproval (cross-check for off-chain signers)."""
        return bytes(
            self._call(
                "DecisionRegistry",
                "approvalDigest",
                to_bytes32(plan_id),
                to_bytes32(root),
                int(valid_from),
                int(valid_to),
                to_bytes32(twin_version),
                to_bytes32(model_hash),
                to_bytes32(report_hash),
            )
        )

    def recover_approver(
        self,
        plan_id: bytes | str,
        root: bytes | str,
        valid_from: int,
        valid_to: int,
        twin_version: bytes | str,
        model_hash: bytes | str,
        report_hash: bytes | str,
        approver_sig: bytes | str,
    ) -> str:
        """Signer address the contract recovers from `approver_sig`."""
        return str(
            self._call(
                "DecisionRegistry",
                "recoverApprover",
                to_bytes32(plan_id),
                to_bytes32(root),
                int(valid_from),
                int(valid_to),
                to_bytes32(twin_version),
                to_bytes32(model_hash),
                to_bytes32(report_hash),
                HexBytes(approver_sig),
            )
        )

    # ------------------------------------------------------------------ DecisionRegistry

    def commit(
        self,
        plan_id: bytes | str,
        root: bytes | str,
        valid_from: int,
        valid_to: int,
        twin_version: bytes | str,
        model_hash: bytes | str,
        report_hash: bytes | str,
        approver_sig: bytes | str,
        *,
        sender: str | LocalAccount = "committer",
        wait: bool = True,
    ) -> CallRecord:
        """Commit an approved plan (times in unix seconds, hashes as 32-byte values)."""
        call = self._contract("DecisionRegistry").functions.commit(
            to_bytes32(plan_id),
            to_bytes32(root),
            int(valid_from),
            int(valid_to),
            to_bytes32(twin_version),
            to_bytes32(model_hash),
            to_bytes32(report_hash),
            HexBytes(approver_sig),
        )
        return self._send("DecisionRegistry", "commit", call, sender, wait=wait)

    def commit_approval(
        self,
        approval: Any,
        signature: bytes | str,
        *,
        sender: str | LocalAccount = "committer",
        wait: bool = True,
    ) -> CallRecord:
        """Commit from an approval object with the attributes of
        `veritwin.ledger.signing.PlanApproval` (plan_id, root, valid_from, valid_to,
        twin_version, model_hash, report_hash) and its 65-byte EIP-712 signature."""
        return self.commit(
            approval.plan_id,
            approval.root,
            approval.valid_from,
            approval.valid_to,
            approval.twin_version,
            approval.model_hash,
            approval.report_hash,
            signature,
            sender=sender,
            wait=wait,
        )

    def mark_executing(
        self, plan_id: bytes | str, *, sender: str | LocalAccount = "gate", wait: bool = True
    ) -> CallRecord:
        call = self._contract("DecisionRegistry").functions.markExecuting(to_bytes32(plan_id))
        return self._send("DecisionRegistry", "markExecuting", call, sender, wait=wait)

    def close(
        self, plan_id: bytes | str, *, sender: str | LocalAccount = "gate", wait: bool = True
    ) -> CallRecord:
        call = self._contract("DecisionRegistry").functions.close(to_bytes32(plan_id))
        return self._send("DecisionRegistry", "close", call, sender, wait=wait)

    def revoke(
        self,
        plan_id: bytes | str,
        reason: str | bytes = b"",
        *,
        sender: str | LocalAccount = "committer",
        wait: bool = True,
    ) -> CallRecord:
        """Revoke a plan. `reason` is a 32-byte code or a text hashed with keccak256."""
        if isinstance(reason, str):
            code = keccak(text=reason) if reason else b"\x00" * 32
        else:
            code = bytes(reason).ljust(32, b"\x00")[:32]
        call = self._contract("DecisionRegistry").functions.revoke(to_bytes32(plan_id), code)
        return self._send("DecisionRegistry", "revoke", call, sender, wait=wait)

    def get_plan(self, plan_id: bytes | str) -> PlanRecord:
        pid = to_bytes32(plan_id)
        p = self._call("DecisionRegistry", "getPlan", pid)
        return PlanRecord(
            plan_id=pid,
            root=bytes(p[0]),
            twin_version=bytes(p[1]),
            model_hash=bytes(p[2]),
            report_hash=bytes(p[3]),
            valid_from=int(p[4]),
            valid_to=int(p[5]),
            committed_at=int(p[6]),
            status_changed_at=int(p[7]),
            approver=str(p[8]),
            committer=str(p[9]),
            status=PlanStatus(int(p[10])),
        )

    def plan_status(self, plan_id: bytes | str) -> PlanStatus:
        return PlanStatus(int(self._call("DecisionRegistry", "planStatus", to_bytes32(plan_id))))

    def plan_exists(self, plan_id: bytes | str) -> bool:
        return bool(self._call("DecisionRegistry", "planExists", to_bytes32(plan_id)))

    def plan_ids(self) -> list[bytes]:
        n = int(self._call("DecisionRegistry", "planCount"))
        return [bytes(self._call("DecisionRegistry", "planIdAt", i)) for i in range(n)]

    def is_executable(self, plan_id: bytes | str, now_ts: int) -> bool:
        """AUTHORISED/EXECUTING and valid_from <= now_ts < valid_to (now_ts unix s)."""
        return bool(
            self._call("DecisionRegistry", "isExecutable", to_bytes32(plan_id), int(now_ts))
        )

    def verify_step(
        self, plan_id: bytes | str, leaf: Any, proof: Sequence[bytes | str]
    ) -> bool:
        """Value-level on-chain check that step ``leaf`` is committed under the plan root R.

        The contract hashes the leaf VALUES itself (keccak256(keccak256(abi.encode(t, u,
        xhat, band)))), so the root, an internal node of S, S itself or a meta leaf can never
        pass as a step (second-preimage safe). There is deliberately no hash-level variant.

        ``leaf`` is a ``veritwin.ledger.encoding.StepLeaf`` (or anything with fixed-point
        integer attributes ``t``, ``u`` [6], ``xhat`` [7], ``band`` [3], values x 1000);
        ``proof`` is the proof in S followed by V."""
        _require_values(leaf, ("t", "u", "xhat", "band"), "verify_step")
        return bool(
            self._call(
                "DecisionRegistry",
                "verifyStep",
                to_bytes32(plan_id),
                int(leaf.t),
                [int(v) for v in leaf.u],
                [int(v) for v in leaf.xhat],
                [int(v) for v in leaf.band],
                [to_bytes32(p) for p in proof],
            )
        )

    def verify_step_data(
        self, plan_id: bytes | str, leaf: Any, proof: Sequence[bytes | str]
    ) -> bool:
        """Alias of :meth:`verify_step` (kept for callers of the earlier API)."""
        return self.verify_step(plan_id, leaf, proof)

    def verify_meta(
        self,
        plan_id: bytes | str,
        tag: bytes | str,
        value: bytes | str,
        proof: Sequence[bytes | str],
    ) -> bool:
        """Value-level meta check of (tag, value); tag is keccak256("MODEL"|"TWIN"|"REPORT"|
        "INPUTS") and value the 32-byte sha256 digest (``MetaLeaf.tag``, ``MetaLeaf.value``)."""
        return bool(
            self._call(
                "DecisionRegistry",
                "verifyMeta",
                to_bytes32(plan_id),
                to_bytes32(tag),
                to_bytes32(value),
                [to_bytes32(p) for p in proof],
            )
        )

    def step_leaf_hash(self, leaf: Any) -> bytes:
        """On-chain ``stepLeafHash`` of a StepLeaf-like object (cross-check helper)."""
        return bytes(
            self._call(
                "DecisionRegistry",
                "stepLeafHash",
                int(leaf.t),
                [int(v) for v in leaf.u],
                [int(v) for v in leaf.xhat],
                [int(v) for v in leaf.band],
            )
        )

    # ------------------------------------------------------------------ EvidenceRegistry

    def attest(
        self,
        plan_id: bytes | str,
        hour_index: int,
        evidence_root: bytes | str,
        n_steps: int,
        n_out_of_band: int,
        *,
        sender: str | LocalAccount = "gate",
        wait: bool = True,
    ) -> CallRecord:
        """Attest the evidence root of plan hour `hour_index` (0..23)."""
        call = self._contract("EvidenceRegistry").functions.attest(
            to_bytes32(plan_id),
            int(hour_index),
            to_bytes32(evidence_root),
            int(n_steps),
            int(n_out_of_band),
        )
        return self._send("EvidenceRegistry", "attest", call, sender, wait=wait)

    def report_deviation(
        self,
        plan_id: bytes | str,
        step: int,
        magnitude_milli: int,
        *,
        sender: str | LocalAccount = "gate",
        wait: bool = True,
    ) -> CallRecord:
        """Report an out-of-band deviation at plan step `step` (magnitude x 1000)."""
        call = self._contract("EvidenceRegistry").functions.reportDeviation(
            to_bytes32(plan_id), int(step), int(magnitude_milli)
        )
        return self._send("EvidenceRegistry", "reportDeviation", call, sender, wait=wait)

    def get_attestation(self, plan_id: bytes | str, hour_index: int) -> AttestationRecord:
        pid = to_bytes32(plan_id)
        a = self._call("EvidenceRegistry", "getAttestation", pid, int(hour_index))
        return AttestationRecord(
            plan_id=pid,
            hour_index=int(hour_index),
            evidence_root=bytes(a[0]),
            n_steps=int(a[1]),
            n_out_of_band=int(a[2]),
            attested_at=int(a[3]),
            attester=str(a[4]),
        )

    def attestation_count(self, plan_id: bytes | str) -> int:
        return int(self._call("EvidenceRegistry", "attestationCount", to_bytes32(plan_id)))

    def deviation_count(self, plan_id: bytes | str) -> int:
        return int(self._call("EvidenceRegistry", "deviationCount", to_bytes32(plan_id)))

    def verify_evidence(
        self, hour_index: int, leaf: Any, proof: Sequence[bytes | str]
    ) -> bool:
        """Value-level evidence check: the contract hashes the leaf values itself, binding
        them to ``leaf.plan_id``, so internal nodes or the hour root never pass as a leaf.
        An empty proof is valid only for a one-leaf hour.

        ``leaf`` is a ``veritwin.ledger.encoding.EvidenceLeaf`` (attributes ``plan_id``, ``t``,
        ``u_applied`` [6], ``y`` [3], ``dev`` [3] x 1000 and ``passed``)."""
        _require_values(leaf, ("plan_id", "t", "u_applied", "y", "dev", "passed"), "verify_evidence")
        return bool(
            self._call(
                "EvidenceRegistry",
                "verifyEvidence",
                to_bytes32(leaf.plan_id),
                int(hour_index),
                int(leaf.t),
                [int(v) for v in leaf.u_applied],
                [int(v) for v in leaf.y],
                [int(v) for v in leaf.dev],
                bool(leaf.passed),
                [to_bytes32(p) for p in proof],
            )
        )

    def verify_evidence_data(
        self, hour_index: int, leaf: Any, proof: Sequence[bytes | str]
    ) -> bool:
        """Alias of :meth:`verify_evidence` (kept for callers of the earlier API)."""
        return self.verify_evidence(hour_index, leaf, proof)

    # ------------------------------------------------------------------ audit

    def block_timestamp(self) -> int:
        """Timestamp of the latest block, unix seconds."""
        return int(self.w3.eth.get_block("latest")["timestamp"])

    def fetch_chain_events(self, from_block: int | None = None) -> list[dict[str, Any]]:
        """Read every event of both contracts back from the chain (independent of `events`)."""
        start = self.deployment.block_number if from_block is None and self.deployment else 0
        if from_block is not None:
            start = from_block
        logs = self.w3.eth.get_logs(
            {
                "address": [c.address for c in self._contracts.values()],
                "fromBlock": start,
                "toBlock": "latest",
            }
        )
        return self._decode_logs(logs)

    def gas_summary(self) -> dict[str, dict[str, float]]:
        """Per "<contract>.<fn>": count, mean/max gas and mean/max latency (s) of txs and calls.

        Latency statistics use only records whose latency was measured directly (not
        ``pipelined``); ``latency_count`` says how many, ``pipelined_count`` how many were left
        out. With no such record the latency entries are NaN (``null`` in ``export_log``)."""
        groups: dict[str, list[CallRecord]] = {}
        for r in self.records:
            if r.error is not None:
                continue
            groups.setdefault(f"{r.contract}.{r.fn}", []).append(r)
        out: dict[str, dict[str, float]] = {}
        for key, recs in sorted(groups.items()):
            lat = [r.latency_s for r in recs if not r.pipelined]
            gas = [r.gas_used for r in recs if r.gas_used is not None]
            out[key] = {
                "count": float(len(recs)),
                "latency_count": float(len(lat)),
                "pipelined_count": float(len(recs) - len(lat)),
                "mean_latency_s": (sum(lat) / len(lat)) if lat else math.nan,
                "max_latency_s": max(lat) if lat else math.nan,
                "mean_gas": (sum(gas) / len(gas)) if gas else 0.0,
                "max_gas": float(max(gas)) if gas else 0.0,
                "total_gas": float(sum(gas)),
            }
        return out

    def export_log(self, path: str | Path) -> Path:
        """Write deployment, receipts, events, call records and the gas summary as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        from veritwin.ledger.compile import (
            EVM_VERSION,
            OPENZEPPELIN_VERSION,
            SOLC_VERSION,
            source_fingerprint,
        )

        doc = {
            "meta": {
                "backend": self.backend,
                "url": self.url,
                "chain_id": self.chain_id,
                "exported_at": time.time(),
                "solc_version": SOLC_VERSION,
                "openzeppelin_version": OPENZEPPELIN_VERSION,
                "evm_version": EVM_VERSION,
                "source_fingerprint": source_fingerprint(),
                "accounts": {k: a.address for k, a in self.accounts.items()},
            },
            "deployment": self.deployment.to_json() if self.deployment else None,
            "receipts": self.receipts,
            "events": self.events,
            "records": [asdict(r) for r in self.records],
            "gas_summary": self.gas_summary(),
        }
        path.write_text(json.dumps(_jsonable(doc), indent=1, allow_nan=False))
        return path
