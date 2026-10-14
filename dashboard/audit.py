"""Offline ledger audit: re-verify committed plans from the exported ledger log and artifacts.

Nothing stored is trusted. For one plan package (``governance.PlanPackage`` wire JSON) and the
exported chain log (``Ledger.export_log``) this module:

- re-encodes every step and meta leaf (ABI, fixed point) and re-hashes it (double keccak);
- rebuilds the step tree ``S``, meta tree ``V`` and plan root ``R = h(S, V)`` and compares ``R``
  with the root in the on-chain ``PlanCommitted`` event (not the package's declared root);
- folds every *packaged* Merkle proof against the on-chain root (OpenZeppelin semantics);
- re-hashes the report bytes (sha256) and compares them with the REPORT meta leaf, the on-chain
  ``reportHash`` and the artifact store copy (which is itself re-hashed);
- compares the MODEL / TWIN meta leaves with the on-chain ``modelHash`` / ``twinVersion``;
- recomputes the plan id from (site, date, start_step, revision);
- recovers the EIP-712 approver from the signature and compares it with the on-chain approver;
- recomputes every hourly evidence root from the evidence leaves and compares it with the
  on-chain ``EvidenceAttested`` root, and re-derives each leaf's ``dev``/``pass`` from the
  committed references.

``tamper_package`` produces the attacker's copy for the tamper demo (one setpoint altered,
declared roots and proofs left as they were).
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Check:
    """One audit check: ``name``, pass/fail and a human-readable ``detail``."""

    name: str
    ok: bool
    detail: str = ""


@dataclass
class AuditResult:
    """Outcome of :func:`verify_package`."""

    plan_id: str
    checks: list[Check] = field(default_factory=list)
    step_ok: dict[int, bool] = field(default_factory=dict)  # per committed step: proof verifies
    recomputed: dict[str, str] = field(default_factory=dict)  # S, V, R (hex) and leaf counts
    onchain: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(c.ok for c in self.checks)

    @property
    def failed(self) -> list[Check]:
        return [c for c in self.checks if not c.ok]

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append(Check(name, bool(ok), detail))


def _norm(h: Any) -> str:
    """Lowercase 0x-hex of a 32-byte digest given as hex (with/without 0x) or bytes."""
    if isinstance(h, bytes | bytearray):
        return "0x" + bytes(h).hex()
    s = str(h).lower()
    return s if s.startswith("0x") else "0x" + s


def _short(h: Any, n: int = 10) -> str:
    s = _norm(h)
    return s[: 2 + n] + "..." if len(s) > 2 + n else s


# ---- exported chain log -------------------------------------------------------------------------


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def chain_plans(log: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """On-chain view of every committed plan, rebuilt from the exported events.

    Returns ``{plan_id (0x hex lower): {root, approver, committer, validFrom, validTo,
    twinVersion, modelHash, reportHash, block, tx, status, status_history, revoked,
    attestations: {hour: {...}}, deviations: [...]}}``. Status codes follow the contract
    (0 NONE, 1 AUTHORISED, 2 EXECUTING, 3 CLOSED, 4 REVOKED).
    """
    plans: dict[str, dict[str, Any]] = {}
    for ev in log.get("events", []) or []:
        name, args = ev.get("event"), ev.get("args", {}) or {}
        pid = args.get("planId")
        if pid is None:
            continue
        pid = _norm(pid)
        if name == "PlanCommitted":
            plans.setdefault(pid, {}).update({
                "root": _norm(args["root"]),
                "approver": args.get("approver"),
                "committer": args.get("committer"),
                "validFrom": int(args.get("validFrom", 0)),
                "validTo": int(args.get("validTo", 0)),
                "twinVersion": _norm(args.get("twinVersion", "")),
                "modelHash": _norm(args.get("modelHash", "")),
                "reportHash": _norm(args.get("reportHash", "")),
                "block": ev.get("block_number"),
                "tx": ev.get("tx_hash"),
            })
        p = plans.setdefault(pid, {})
        p.setdefault("status", 0)
        p.setdefault("status_history", [])
        p.setdefault("attestations", {})
        p.setdefault("deviations", [])
        p.setdefault("revoked", False)
        if name == "PlanStatusChanged":
            p["status"] = int(args.get("to", p["status"]))
            p["status_history"].append((int(args.get("from", 0)), int(args.get("to", 0)),
                                        ev.get("block_number")))
        elif name == "PlanRevoked":
            p["revoked"] = True
        elif name == "EvidenceAttested":
            p["attestations"][int(args["hourIndex"])] = {
                "root": _norm(args["evidenceRoot"]),
                "n_steps": int(args.get("nSteps", 0)),
                "n_out_of_band": int(args.get("nOutOfBand", 0)),
                "block": ev.get("block_number"),
            }
        elif name == "DeviationDetected":
            p["deviations"].append({"step": int(args.get("step", -1)),
                                    "magnitude_milli": int(args.get("magnitudeMilli", 0))})
    return {k: v for k, v in plans.items() if "root" in v}


STATUS_NAMES = {0: "NONE", 1: "AUTHORISED", 2: "EXECUTING", 3: "CLOSED", 4: "REVOKED"}


def eip712_domain(log: Mapping[str, Any]) -> tuple[int, str] | None:
    """(chainId, DecisionRegistry address) from the exported log, or None."""
    dep = log.get("deployment") or {}
    meta = log.get("meta") or {}
    cid = dep.get("chain_id", meta.get("chain_id"))
    addr = dep.get("decision_registry")
    if cid is None or not addr:
        return None
    return int(cid), str(addr)


# ---- package verification -----------------------------------------------------------------------


def verify_package(
    package: Mapping[str, Any],
    log: Mapping[str, Any] | None,
    store: Any = None,
    *,
    horizon: int | None = None,
) -> AuditResult:
    """Re-verify one plan package (wire dict) against the exported chain log.

    ``store`` is an ``ArtifactStore`` (or None); ``horizon`` the steps per day (default: the
    reference plant). Never raises for bad data: every problem becomes a failed check.
    """
    from veritwin.ledger.encoding import (
        META_KEYS,
        MetaLeaf,
        StepLeaf,
    )
    from veritwin.ledger.encoding import (
        plan_id as make_plan_id,
    )
    from veritwin.ledger.merkle import MerkleTree, hash_pair, process_proof

    pid = _norm(package.get("plan_id", "0x"))
    res = AuditResult(plan_id=pid)
    onchain = chain_plans(log or {}).get(pid) if log else None
    res.onchain = onchain or {}
    if onchain is None:
        res.add("plan on chain", False, "no PlanCommitted event for this plan id in the log")
    else:
        status = STATUS_NAMES.get(onchain.get("status", 0), "?")
        res.add("plan on chain", True,
                f"committed in block {onchain.get('block')}, status {status}")

    # 1. rebuild leaves and trees from the raw leaf data
    com = package.get("commitment") or {}
    try:
        steps = [StepLeaf.from_dict(s) for s in com["step_leaves"]]
        metas = [MetaLeaf.from_dict(m) for m in com["meta_leaves"]]
        start = int(com["start_step"])
        if [s.t for s in steps] != list(range(start, start + len(steps))):
            raise ValueError("step leaves are not consecutive from start_step")
        if tuple(m.key for m in metas) != META_KEYS:
            raise ValueError(f"meta leaves must be {META_KEYS}")
        if horizon is not None and start + len(steps) != int(horizon):
            raise ValueError(f"commitment ends at step {start + len(steps) - 1}, "
                             f"expected {int(horizon) - 1}")
    except Exception as exc:  # noqa: BLE001
        res.add("leaves parse", False, f"{type(exc).__name__}: {exc}")
        return res
    res.add("leaves parse", True, f"{len(steps)} step leaves (t={start}..{start + len(steps) - 1}),"
            " 4 meta leaves")
    step_hashes = [s.hash() for s in steps]       # keccak(keccak(abi.encode(...)))
    meta_hashes = [m.hash() for m in metas]
    S = MerkleTree(step_hashes).root
    V = MerkleTree(meta_hashes).root
    R = hash_pair(S, V)
    res.recomputed = {"S": _norm(S), "V": _norm(V), "R": _norm(R),
                      "declared_R": _norm(com.get("root", "")) if com.get("root") else "-"}

    onchain_root = bytes.fromhex(onchain["root"][2:]) if onchain else None
    if onchain_root is not None:
        res.add("recomputed root = on-chain root", R == onchain_root,
                f"recomputed {_short(R)} vs on-chain {_short(onchain_root)}")
    if com.get("root"):
        res.add("declared root = recomputed root", _norm(com["root"]) == _norm(R),
                f"package declares {_short(com['root'])}")

    # 2. packaged proofs folded against the on-chain root
    target = onchain_root if onchain_root is not None else R
    proofs = com.get("step_proofs") or {}
    for leaf, h in zip(steps, step_hashes, strict=True):
        pr = proofs.get(str(leaf.t))
        try:
            ok = pr is not None and process_proof([bytes.fromhex(_norm(p)[2:]) for p in pr],
                                                  h) == target
        except Exception:  # noqa: BLE001
            ok = False
        res.step_ok[leaf.t] = bool(ok)
    bad = [t for t, ok in res.step_ok.items() if not ok]
    res.add("step proofs verify", not bad,
            f"{len(res.step_ok) - len(bad)}/{len(res.step_ok)} setpoint proofs fold to the "
            "on-chain root" + (f"; failing steps {bad[:8]}{'...' if len(bad) > 8 else ''}"
                               if bad else ""))
    mproofs = com.get("meta_proofs") or {}
    mbad = []
    for m, h in zip(metas, meta_hashes, strict=True):
        pr = mproofs.get(m.key)
        try:
            ok = pr is not None and process_proof([bytes.fromhex(_norm(p)[2:]) for p in pr],
                                                  h) == target
        except Exception:  # noqa: BLE001
            ok = False
        if not ok:
            mbad.append(m.key)
    res.add("meta proofs verify", not mbad,
            "MODEL, TWIN, REPORT, INPUTS proven" if not mbad else f"failing: {mbad}")

    meta = {m.key: _norm(m.value) for m in metas}
    # 3. report hash
    rep = package.get("report")
    rep_bytes = rep.encode("utf-8") if isinstance(rep, str) else (bytes(rep) if rep else b"")
    rep_hash = "0x" + hashlib.sha256(rep_bytes).hexdigest() if rep_bytes else None
    if rep_hash is None and store is not None and store.has(meta["REPORT"]):
        rep_bytes = store.get(meta["REPORT"], check=False)
        rep_hash = "0x" + hashlib.sha256(rep_bytes).hexdigest()
    res.add("report sha256 = REPORT leaf", rep_hash == meta["REPORT"],
            f"sha256(report) {_short(rep_hash or '-')} vs leaf {_short(meta['REPORT'])}")
    if onchain:
        res.add("REPORT leaf = on-chain reportHash", meta["REPORT"] == onchain["reportHash"])
        res.add("MODEL leaf = on-chain modelHash", meta["MODEL"] == onchain["modelHash"],
                _short(meta["MODEL"]))
        res.add("TWIN leaf = on-chain twinVersion", meta["TWIN"] == onchain["twinVersion"],
                _short(meta["TWIN"]))
    if store is not None:
        if store.has(meta["REPORT"]):
            data = store.get(meta["REPORT"], check=False)
            same = "0x" + hashlib.sha256(data).hexdigest() == meta["REPORT"]
            res.add("artifact store copy intact", same,
                    "content re-hashed" if same else "stored bytes do not match their address")
        else:
            res.add("artifact store copy intact", False, "REPORT artifact not in the store")
    try:
        report = json.loads(rep_bytes.decode("utf-8"))
        mm = report.get("max_margin")
        res.add("committed report feasible", bool(report.get("feasible")) and
                (mm is None or float(mm) <= 0.0),
                f"feasible={report.get('feasible')}, max_margin={mm}")
    except Exception as exc:  # noqa: BLE001
        res.add("committed report feasible", False, f"report unreadable: {exc}")

    # 4. plan id
    try:
        rid = make_plan_id(package["site"], package["date"], int(package["start_step"]),
                           int(package["revision"]))
        res.add("plan id recomputed", _norm(rid) == pid,
                f"keccak(site, {package['date']}, {package['start_step']}, "
                f"rev {package['revision']})")
    except Exception as exc:  # noqa: BLE001
        res.add("plan id recomputed", False, str(exc))

    # 5. approver signature
    sig = package.get("signature")
    dom = eip712_domain(log or {}) if log else None
    if sig and dom is not None:
        try:
            from veritwin.ledger.signing import PlanApproval, recover_approver

            appr = PlanApproval.from_dict(package["approval"])
            signer = recover_approver(bytes.fromhex(sig[2:]), appr, chain_id=dom[0],
                                      verifying_contract=dom[1])
            same_root = _norm(appr.root) == _norm(R)
            want = (onchain or {}).get("approver")
            ok = same_root and (want is None or str(signer).lower() == str(want).lower())
            res.add("EIP-712 approver signature", ok,
                    f"recovers {signer}" + ("" if same_root else
                                             "; approval root differs from recomputed root"))
        except Exception as exc:  # noqa: BLE001
            res.add("EIP-712 approver signature", False, f"{type(exc).__name__}: {exc}")
    elif not sig:
        res.add("EIP-712 approver signature", False, "package is unsigned (pending)")
    return res


def tamper_package(package: Mapping[str, Any], t: int, action: int, delta: float
                   ) -> dict[str, Any]:
    """Attacker's copy: setpoint ``action`` of step ``t`` changed by ``delta`` (physical units);
    declared roots, proofs, report and signature are left untouched."""
    from veritwin.ledger.encoding import FIXED_POINT

    pkg = copy.deepcopy(dict(package))
    leaves = pkg["commitment"]["step_leaves"]
    for leaf in leaves:
        if int(leaf["t"]) == int(t):
            u = list(leaf["u"])
            u[int(action)] = int(u[int(action)]) + round(float(delta) * FIXED_POINT)
            leaf["u"] = u
            return pkg
    raise KeyError(f"step {t} is not committed in this package")


# ---- evidence ------------------------------------------------------------------------------------


def verify_evidence(evidence: Mapping[str, Any], log: Mapping[str, Any] | None,
                    package: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Per attested hour: recompute the evidence root from the leaves and compare it with the
    on-chain ``EvidenceAttested`` root; with ``package`` also re-derive every leaf's dev/pass
    from the committed references (``ObservableReference.check``)."""
    from veritwin.ledger.encoding import EvidenceLeaf, ObservableReference, PlanCommitment
    from veritwin.ledger.merkle import MerkleTree

    plans = chain_plans(log or {})
    ref = None
    if package is not None:
        try:
            com = PlanCommitment.from_dict(package["commitment"])
            rep = package["report"]
            ref = ObservableReference(com, rep.encode("utf-8") if isinstance(rep, str) else rep)
        except Exception:  # noqa: BLE001
            ref = None
    rows: list[dict[str, Any]] = []
    for h in evidence.get("hours", []) or []:
        pid = _norm(h["plan_id"])
        leaves = [EvidenceLeaf.from_dict(d) for d in h.get("leaves", [])]
        ordered = sorted(leaves, key=lambda e: e.t)
        root = MerkleTree([e.hash() for e in ordered]).root if ordered else b""
        att = plans.get(pid, {}).get("attestations", {}).get(int(h["hour"]))
        recheck = None
        if ref is not None and package is not None and _norm(package["plan_id"]) == pid:
            try:
                recheck = all(ref.check(e, pid) for e in leaves)
            except Exception:  # noqa: BLE001
                recheck = False
        rows.append({
            "plan_id": pid,
            "hour": int(h["hour"]),
            "steps": len(leaves),
            "out_of_band": sum(not e.passed for e in leaves),
            "recomputed_root": _norm(root) if root else "-",
            "onchain_root": att["root"] if att else "-",
            "root_matches": bool(att) and att["root"] == _norm(root),
            "leaves_recheck": recheck,
        })
    return rows


def store_integrity(store_root: str | Path, limit: int = 2000) -> tuple[int, list[str]]:
    """Re-hash every artifact file (name = sha256 of content). Returns (n_checked, bad)."""
    root = Path(store_root)
    n, bad = 0, []
    if not root.is_dir():
        return 0, []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or n >= limit:
            continue
        name = p.stem if p.suffix else p.name
        if len(name) != 64:
            continue
        n += 1
        if hashlib.sha256(p.read_bytes()).hexdigest() != name.lower():
            bad.append(str(p.relative_to(root)))
    return n, bad


def setpoints_from_package(package: Mapping[str, Any]) -> tuple[int, np.ndarray, np.ndarray,
                                                               np.ndarray]:
    """(start_step, u [n, D_U], xhat [n, D_X], band [n, 3]) in physical units from the leaves."""
    from veritwin.ledger.encoding import FIXED_POINT

    leaves = package["commitment"]["step_leaves"]
    u = np.array([leaf["u"] for leaf in leaves], dtype=np.float64) / FIXED_POINT
    x = np.array([leaf["xhat"] for leaf in leaves], dtype=np.float64) / FIXED_POINT
    b = np.array([leaf["band"] for leaf in leaves], dtype=np.float64) / FIXED_POINT
    return int(package["commitment"]["start_step"]), u, x, b


# ---- live gate demo -----------------------------------------------------------------------------


def _inputs_of(package: Mapping[str, Any], store: Any) -> dict[str, Any] | None:
    """The INPUTS artifact (proven by the INPUTS meta leaf) of a package, or None."""
    try:
        meta = {m["key"]: m["value"] for m in package["commitment"]["meta_leaves"]}
        if store is None or not store.has(meta["INPUTS"]):
            return None
        return json.loads(store.get(meta["INPUTS"]).decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None


def replay_day(inputs: Mapping[str, Any], date: str) -> Any:
    """``DayContext`` rebuilt from an INPUTS replay section (as the gate does)."""
    import pandas as pd

    from veritwin.governance import REPLAY_KEY
    from veritwin.schema import CONTEXT, DayContext

    rp = inputs[REPLAY_KEY]
    ctx = np.asarray(rp["context"], dtype=np.float64)
    frame = pd.DataFrame(ctx, columns=list(CONTEXT))
    return DayContext(date=pd.Timestamp(date), frame=frame, actual=frame,
                      quotas={k: float(v) for k, v in rp["quotas"].items()},
                      deadline_step={k: int(v) for k, v in rp["deadline_step"].items()},
                      allowed_steps={k: np.asarray(v, dtype=bool)
                                     for k, v in rp["allowed_steps"].items()})


def _twin_for(version_hex: str, spec: Any) -> Any:
    """A TwinModel whose version equals ``version_hex``: the nominal twin, the calibrated
    parameter file, or None."""
    from veritwin.twin.model import TwinModel

    cands = [TwinModel(spec)]
    try:
        from veritwin.twin.versioning import load_params

        pf = Path(__file__).resolve().parents[1] / "params" / "twin_params_v1.json"
        if pf.is_file():
            cands.append(TwinModel(spec, load_params(pf)))
    except Exception:  # noqa: BLE001, S110 - optional calibrated twin
        pass
    want = version_hex.lower().removeprefix("0x")
    return next((tw for tw in cands if tw.version().lower() == want), None)


def _demo_chain(store_root: str | Path) -> tuple[Any, Any, Any, Any]:
    from veritwin.governance import ApprovalPolicy, Authoriser
    from veritwin.ledger.artifacts import ArtifactStore
    from veritwin.ledger.chain import Ledger
    from veritwin.spec import load_spec

    spec = load_spec()
    ledger = Ledger.connect("tester")
    ledger.deploy(approvers=("approver0",))
    store = ArtifactStore(store_root)
    auth = Authoriser.for_ledger(ledger, ledger.accounts["approver0"], spec, store=store,
                                 policy=ApprovalPolicy(require_safe_cost=False))
    return spec, ledger, store, auth


def _safe_u(spec: Any, date: str, safe_u: Any) -> np.ndarray:
    if safe_u is not None:
        return np.asarray(safe_u, dtype=np.float64)
    from veritwin.baselines.rule_based import RuleBasedController
    from veritwin.context.scenarios import make_day
    from veritwin.twin.model import initial_state

    day = make_day(spec, date, seed=0, forecast_noise=False)
    return RuleBasedController(spec).plan(day, initial_state(spec), 0)


def _gate(ledger: Any, store: Any, spec: Any, safe: np.ndarray, twin: Any,
          verify_report: bool) -> Any:
    from veritwin.gate import ExecutionGate

    gate = ExecutionGate(ledger, store, spec, safe_schedule=safe, mark_executing=False,
                         close_superseded=False, verify_report=verify_report)
    if twin is not None:
        gate.register_twin(twin)
    return gate


def live_gate_demo(package: Mapping[str, Any], store_root: str | Path, *, t: int, action: int,
                   delta: float, safe_u: np.ndarray | None = None) -> dict[str, Any]:
    """Run the real :class:`veritwin.gate.ExecutionGate` on the genuine and a tampered copy.

    A fresh in-process chain (eth-tester) is deployed, the genuine package is re-approved with
    the dev approver key for that chain's EIP-712 domain and committed; then a gate loads
    (a) the genuine package and a second, fresh gate (b) the copy with setpoint ``action`` of
    step ``t`` changed by ``delta``. The gates re-run the twin on the committed setpoints
    (report re-verification) when the INPUTS artifact has a replay section and the plan's twin
    version is known; otherwise that check is switched off and ``replay`` says so.
    Returns both decisions and what ``dispatch(t)`` sent to the plant after each.
    """
    import dataclasses

    from veritwin.governance import REPLAY_KEY, PlanPackage, commit_package

    spec, ledger, store, auth = _demo_chain(store_root)
    base = PlanPackage.from_dict(package)
    genuine = auth.approve(dataclasses.replace(base, signature=None, approver=None))
    commit_package(ledger, genuine)
    com = genuine.plan_commitment()
    inputs = _inputs_of(package, store)
    twin = _twin_for(com.meta.twin_version.hex(), spec)
    replay = bool(inputs and REPLAY_KEY in inputs and twin is not None)
    now = int(genuine.plan_approval().valid_from) + 60
    safe = _safe_u(spec, genuine.date, safe_u)
    committed = com.setpoint(int(t))
    g1 = _gate(ledger, store, spec, safe, twin, replay)
    d_ok = g1.load(genuine, now_ts=now)
    sent_ok = g1.dispatch(int(t), now_ts=now)
    bad = PlanPackage.from_dict(tamper_package(genuine.to_dict(), t, action, delta))
    g2 = _gate(ledger, store, spec, safe, twin, replay)
    d_bad = g2.load(bad, now_ts=now)
    sent_bad = g2.dispatch(int(t), now_ts=now)
    return {
        "genuine": d_ok.to_dict(),
        "tampered": d_bad.to_dict(),
        "committed_u": committed,
        "tampered_u": bad.plan_commitment().setpoint(int(t)),
        "dispatched_genuine": sent_ok,
        "dispatched_tampered": sent_bad,
        "safe_u": safe[int(t)],
        "stats": g2.stats(),
        "alarms": [a.to_dict() for a in g1.alarms + g2.alarms],
        "replay": replay,
    }


def forged_report_demo(package: Mapping[str, Any], store_root: str | Path, *,
                       safe_u: np.ndarray | None = None) -> dict[str, Any]:
    """'Signed forged report': an infeasible plan (the genuine plan with chillers 200 kW_th
    lower for 5 h from 10:00, or from the plan start if later, so the tank runs empty) is committed with a fabricated report that
    claims feasibility. Everything is properly hashed, approved and committed on a fresh
    in-process chain, so roots, proofs, report hash and signature all check out; only the
    gate's independent twin re-run (check 12) can catch it (``report_mismatch``).

    Needs the genuine package's INPUTS artifact with a replay section and a known twin version.
    Returns the twin's honest verdict, the fabricated claims and the gate decision.
    """
    import torch

    from dashboard.demo import violating_variant
    from veritwin.governance import REPLAY_KEY, CommitBundle, PlanPackage, commit_package

    spec, ledger, store, auth = _demo_chain(store_root)
    base = PlanPackage.from_dict(package)
    com = base.plan_commitment()
    inputs = _inputs_of(package, store)
    twin = _twin_for(com.meta.twin_version.hex(), spec)
    if not inputs or REPLAY_KEY not in inputs or twin is None:
        raise ValueError("this plan's INPUTS artifact has no replay section (or its twin "
                         "version is unknown), so the gate could not re-run the twin")
    day = replay_day(inputs, base.date)
    s = com.start_step
    T = int(spec.time.horizon_steps)
    u = np.zeros((T, len(com.setpoint(s))))
    for leaf in com.step_leaves:
        u[leaf.t] = leaf.u_physical
    lo = min(max(s, 40), T - 1)  # 10:00, or the plan start when it starts later
    u_bad = violating_variant(spec, u, steps=slice(lo, min(lo + 20, T)))
    if s > 0:
        u_bad[:s] = u[:s]
    x_start = np.asarray(inputs["x_start"], dtype=np.float64)
    ctx = day.context_array()
    with torch.no_grad():
        res = twin.predict(torch.tensor(u_bad)[None], None, ctx, day, start=s, x_start=x_start)
    honest = res.report(0)
    if honest.get("feasible"):
        raise ValueError("cutting the chillers did not make this plan infeasible; pick an "
                         "earlier plan of the day")
    bundle = CommitBundle.from_rollout(
        u_bad, res, start_step=s, model_hash=com.meta.model_hash, twin_version=twin.version(),
        date=base.date, inputs={k: v for k, v in inputs.items() if k != REPLAY_KEY})
    forged = dict(honest)
    forged.update({"feasible": True, "max_margin": -0.05, "min_slack": 0.05,
                   "n_violations": 0, "first_violation": None})
    forged["constraints"] = {k: dict(v, n_violating_steps=0, first_violating_step=None,
                                     max_margin=min(float(v.get("max_margin") or 0.0), -0.05))
                             for k, v in (honest.get("constraints") or {}).items()}
    bundle.report = forged
    day0 = int(base.plan_approval().valid_from)
    pkg = auth.sign(bundle, valid_from=day0, valid_to=int(base.plan_approval().valid_to),
                    revision=int(base.revision) + 1000, force=True, day=day)
    commit_package(ledger, pkg)
    safe = _safe_u(spec, base.date, safe_u)
    gate = _gate(ledger, store, spec, safe, twin, True)
    t = min(lo + 12, T - 1)
    dec = gate.load(pkg, now_ts=day0 + 60)
    sent = gate.dispatch(t, now_ts=day0 + 60)
    # the same forged package through a gate that trusts the signed report (check 12 off)
    trusting = _gate(ledger, store, spec, safe, twin, False)
    dec_trusting = trusting.load(pkg, now_ts=day0 + 60)
    return {
        "plan_id": pkg.plan_id,
        "honest": {k: honest.get(k) for k in ("feasible", "max_margin", "n_violations",
                                              "first_violation")},
        "claimed": {k: forged.get(k) for k in ("feasible", "max_margin", "n_violations",
                                               "first_violation")},
        "decision": dec.to_dict(),
        "decision_without_rerun": dec_trusting.to_dict(),
        "t": t,
        "forged_u": u_bad[t],
        "dispatched": sent,
        "safe_u": safe[t],
    }
