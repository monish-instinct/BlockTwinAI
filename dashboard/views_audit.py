"""Trust pages: Ledger audit (offline re-verification + tamper demo), Approvals, Experiments."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from dashboard import audit as AU
from dashboard import data as D
from dashboard.views_ops import _schema, badge, fmt, select_package, short


def _store(rd: D.RunData) -> Any:
    if rd.artifacts_dir is None:
        return None
    from veritwin.ledger.artifacts import ArtifactStore

    return ArtifactStore(rd.artifacts_dir)


def _horizon() -> int:
    from veritwin.spec import load_spec

    return int(load_spec().time.horizon_steps)


def checks_html(res: AU.AuditResult) -> str:
    rows = "".join(
        f"<tr><td style='padding:3px 10px 3px 0;width:60px'>{badge(c.ok)}</td>"
        f"<td style='padding:3px 12px 3px 0;white-space:nowrap'><b>{html.escape(c.name)}</b></td>"
        f"<td style='padding:3px 0;opacity:0.8'>{html.escape(c.detail)}</td></tr>"
        for c in res.checks)
    return f"<table style='border-collapse:collapse;width:100%'>{rows}</table>"


# ---- Ledger audit ---------------------------------------------------------------------------


def page_ledger(rd: D.RunData, runs: dict[str, Path]) -> None:
    st.title("Ledger audit")
    st.markdown(
        "An auditor needs only the **exported chain log**, the **plan package** and the "
        "**artifact store**. Everything below is recomputed in this page: every leaf is "
        "re-encoded and re-hashed (keccak-256), the Merkle trees and the plan root are rebuilt, "
        "every packaged proof is folded against the root recorded **on chain**, and the report "
        "is re-hashed. No stored 'verified' flag is trusted.")
    log = rd.ledger_log
    if log is None:
        st.info("This run has no exported ledger log (Ledger.export_log JSON). Runs without "
                "the ledger, such as the plain simulations, have nothing to audit; build the "
                "demo run from the sidebar for a committed, executed plan.")
        return
    plans = AU.chain_plans(log)
    meta, dep = log.get("meta") or {}, log.get("deployment") or {}
    n_att = sum(len(p["attestations"]) for p in plans.values())
    c = st.columns(5)
    c[0].metric("Chain backend", f"{meta.get('backend', '?')}", f"chain id {meta.get('chain_id', '?')}",
                delta_color="off", delta_arrow="off")
    c[1].metric("Plans committed", len(plans))
    c[2].metric("Hourly attestations", n_att)
    c[3].metric("Transactions", len(log.get("receipts") or []))
    gas = sum(int(r.get("gas_used") or 0) for r in log.get("receipts") or [])
    c[4].metric("Gas used", f"{gas:,}")
    if dep:
        st.caption(f"DecisionRegistry {dep.get('decision_registry')} - EvidenceRegistry "
                   f"{dep.get('evidence_registry')} - solc {meta.get('solc_version', '?')}, "
                   f"OpenZeppelin {meta.get('openzeppelin_version', '?')}")

    pkg = select_package(rd, "audit_sel")
    if pkg is None:
        st.warning("The chain log is here but no plan package (plans/*.json) was found, so only "
                   "the on-chain records can be listed.")
        _chain_tables(log, plans)
        return
    store = _store(rd)
    res = AU.verify_package(pkg, log, store, horizon=_horizon())
    head = badge(res.ok, "PLAN VERIFIED", "VERIFICATION FAILED")
    st.markdown(f"### {head} &nbsp; <span class='vt-hash'>{html.escape(str(pkg.get('plan_id')))}"
                "</span>",
                unsafe_allow_html=True)
    st.markdown(checks_html(res), unsafe_allow_html=True)
    rc = res.recomputed
    if rc:
        st.markdown(
            f"<div class='vt-hash' style='margin-top:8px'>S (steps root) = {rc['S']}<br>"
            f"V (meta root) = {rc['V']}<br>R = keccak(sort(S, V)) = {rc['R']}<br>"
            f"on-chain root = {html.escape(str(res.onchain.get('root', '-')))}</div>",
            unsafe_allow_html=True)

    _proof_explorer(pkg, res)
    _evidence_section(rd, log, pkg)
    _tamper_section(rd, pkg, log, store)
    _forged_report_section(rd, pkg)
    _chain_tables(log, plans)


def _proof_explorer(pkg: dict, res: AU.AuditResult) -> None:
    from veritwin.ledger.encoding import StepLeaf
    from veritwin.ledger.merkle import hash_pair

    ACTIONS, STATES = _schema()
    st.subheader("Proof explorer: one setpoint, end to end")
    leaves = pkg["commitment"]["step_leaves"]
    ts = [int(x["t"]) for x in leaves]
    t = st.select_slider("Step", options=ts, value=56 if 56 in ts else ts[0], key="pe_t",
                         format_func=lambda v: f"{v} ({v // 4:02d}:{v % 4 * 15:02d})")
    leaf = StepLeaf.from_dict(leaves[ts.index(t)])
    left, right = st.columns([2, 3])
    with left:
        df = pd.DataFrame({"field": [*ACTIONS, *[f"xhat {s}" for s in STATES],
                                     "band p_grid_kw", "band tes_soc", "band bat_soc"],
                           "fixed point": [*leaf.u, *leaf.xhat, *leaf.band],
                           "physical": [*leaf.u_physical, *leaf.xhat_physical,
                                        *leaf.band_physical]})
        st.dataframe(df.style.format({"physical": "{:.3f}"}), hide_index=True,
                     width="stretch", height=380)
    with right:
        enc = leaf.encode()
        h = leaf.hash()
        proof = (pkg["commitment"].get("step_proofs") or {}).get(str(t)) or []
        lines = [(f"abi.encode(uint16 t, int64[6] u, int64[7] xhat, int64[3] band) = "
                  f"{len(enc)} bytes"), f"leaf = keccak(keccak(enc)) = 0x{h.hex()}"]
        node = h
        for i, sib in enumerate(proof):
            sb = bytes.fromhex(AU._norm(sib)[2:])
            node = hash_pair(node, sb)
            role = "V (meta root)" if i == len(proof) - 1 else f"sibling {i + 1}"
            lines.append(f"+ {role} {short(AU._norm(sib), 12)} -> 0x{node.hex()}")
        onchain = res.onchain.get("root")
        ok = onchain is not None and "0x" + node.hex() == onchain
        lines.append(f"folded root {'==' if ok else '!='} on-chain root {onchain}")
        st.markdown("<div class='vt-hash'>" + "<br>".join(html.escape(x) for x in lines) +
                    "</div>",
                    unsafe_allow_html=True)
        st.markdown(badge(ok, "PROOF VALID", "PROOF INVALID") +
                    f" {len(proof)} hashes prove this setpoint row against a 32-byte on-chain "
                    "root; the gate does exactly this before dispatching it.",
                    unsafe_allow_html=True)


def _evidence_section(rd: D.RunData, log: dict, pkg: dict) -> None:
    st.subheader("Execution evidence (hourly attestations)")
    plan = AU.chain_plans(log).get(AU._norm(pkg.get("plan_id")), {})
    atts = plan.get("attestations") or {}
    if rd.evidence is None:
        if atts:
            st.caption(f"{len(atts)} hourly roots are on chain, but this run has no evidence "
                       "file to recompute them from.")
        else:
            st.caption("No evidence attested for this plan.")
        return
    pid = AU._norm(pkg.get("plan_id"))
    rows = [r for r in AU.verify_evidence(rd.evidence, log, pkg) if r["plan_id"] == pid]
    if not rows:
        st.caption("No evidence for this plan in the evidence file.")
        return
    df = pd.DataFrame(rows)
    all_ok = bool(df["root_matches"].all()) and bool(df["leaves_recheck"].fillna(False).all())
    st.markdown(badge(all_ok, "EVIDENCE CONSISTENT", "EVIDENCE MISMATCH") +
                f" {int(df['root_matches'].sum())}/{len(df)} hourly roots recomputed from the "
                f"evidence leaves equal the on-chain roots; {int(df['out_of_band'].sum())} "
                "out-of-band steps.", unsafe_allow_html=True)
    df = df.drop(columns=["plan_id"])
    df["recomputed_root"] = df["recomputed_root"].map(lambda s: short(s, 14))
    df["onchain_root"] = df["onchain_root"].map(lambda s: short(s, 14))
    with st.expander("Per-hour table"):
        st.dataframe(df, hide_index=True, width="stretch")


def _tamper_section(rd: D.RunData, pkg: dict, log: dict, store: Any) -> None:
    ACTIONS, _ = _schema()
    st.subheader("Tamper demo: change one setpoint")
    st.markdown("An attacker with write access to the plan package (or the PLC link) changes "
                "a single committed setpoint. The declared root, proofs, report and approval "
                "signature are left untouched.")
    leaves = pkg["commitment"]["step_leaves"]
    ts = [int(x["t"]) for x in leaves]
    c = st.columns([2, 2, 2, 2])
    t = c[0].selectbox("Step", ts, index=min(len(ts) - 1, max(0, 50 - ts[0])), key="tp_t",
                       format_func=lambda v: f"{v} ({v // 4:02d}:{v % 4 * 15:02d})")
    a = c[1].selectbox("Setpoint", list(range(len(ACTIONS))), key="tp_a",
                       format_func=lambda i: ACTIONS[i])
    default = {0: 25.0, 1: 0.5, 2: 20.0}.get(a, 0.1)
    delta = c[2].number_input("Change by (physical units)", value=default, key=f"tp_d{a}",
                              format="%.3f")
    c[3].markdown("<br>", unsafe_allow_html=True)
    go = c[3].button("Tamper and re-verify", type="primary", key="tp_go")
    if go:
        st.session_state["tamper"] = {"t": int(t), "a": int(a), "d": float(delta),
                                      "pid": pkg.get("plan_id")}
        st.session_state.pop("gate_demo", None)
    tp = st.session_state.get("tamper")
    if not tp or tp.get("pid") != pkg.get("plan_id"):
        return
    if abs(tp["d"]) < 0.0005:
        st.warning("A change below the 1/1000 fixed-point resolution does not alter the "
                   "committed integer; pick a larger change.")
    bad = AU.tamper_package(pkg, tp["t"], tp["a"], tp["d"])
    res = AU.verify_package(bad, log, store, horizon=_horizon())
    before = pkg["commitment"]["step_leaves"][ts.index(tp["t"])]["u"][tp["a"]] / 1000
    after = bad["commitment"]["step_leaves"][ts.index(tp["t"])]["u"][tp["a"]] / 1000
    st.markdown(f"Step {tp['t']} {ACTIONS[tp['a']]}: committed **{before:.3f}** -> tampered "
                f"**{after:.3f}**")
    st.markdown("**Offline re-verification of the tampered package:** " +
                badge(res.ok, "PASSES", "REJECTED"), unsafe_allow_html=True)
    st.markdown(checks_html(AU.AuditResult(pkg.get("plan_id", ""), res.failed)),
                unsafe_allow_html=True)
    bad_steps = [s for s, ok in res.step_ok.items() if not ok]
    st.caption(f"Only step(s) {bad_steps} fail their proof: the other "
               f"{len(res.step_ok) - len(bad_steps)} setpoints still verify, so the gate can "
               "pinpoint exactly what was altered.")

    st.markdown("**Live execution gate** (real `ExecutionGate`, fresh in-process chain): commit "
                "the genuine plan, then try to load the tampered copy and dispatch the step.")
    if st.button("Run the execution gate on it", key="gate_go"):
        safe = None
        if rd.bundle is not None and rd.bundle.get("safe_u") is not None:
            safe = np.asarray(rd.bundle["safe_u"], dtype=float)
        with st.spinner("Deploying contracts, committing, loading through the gate ..."):
            try:
                st.session_state["gate_demo"] = AU.live_gate_demo(
                    pkg, rd.artifacts_dir or D.ARTIFACTS_DIR, t=tp["t"], action=tp["a"],
                    delta=tp["d"], safe_u=safe)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Gate demo failed: {type(exc).__name__}: {exc}")
    g = st.session_state.get("gate_demo")
    if g:
        left, right = st.columns(2)
        with left:
            st.markdown("Genuine package: " + badge(g["genuine"]["ok"], "LOADED", "REFUSED") +
                        f" reason `{g['genuine']['reason']}`", unsafe_allow_html=True)
        with right:
            st.markdown("Tampered package: " + badge(g["tampered"]["ok"], "LOADED", "BLOCKED") +
                        f" reason `{g['tampered']['reason']}`", unsafe_allow_html=True)
            for r, d in g["tampered"]["failures"][:4]:
                st.caption(f"{r}: {d}")
        df = pd.DataFrame({"setpoint": ACTIONS,
                           "committed": g["committed_u"],
                           "tampered package": g["tampered_u"],
                           "dispatched (genuine loaded)": g["dispatched_genuine"],
                           "dispatched (after tampered load)": g["dispatched_tampered"],
                           "safe schedule": g["safe_u"]})
        st.dataframe(df.style.format({c: "{:.3f}" for c in df.columns if c != "setpoint"}),
                     hide_index=True, width="stretch")
        st.caption("After the refused load the gate fails closed: the plant receives the "
                   "rule-based safe schedule, never the tampered value, and an alarm is "
                   f"recorded ({len(g['alarms'])} alarm(s)).")
        if not g.get("replay", True):
            st.caption("Note: this plan's INPUTS artifact has no replay section (or its twin "
                       "version is unknown), so the gates ran without the twin re-run check.")


def _forged_report_section(rd: D.RunData, pkg: dict) -> None:
    st.subheader("Tamper demo 2: a signed forged report")
    st.markdown(
        "A stronger attacker controls the planner itself. It takes the plan above, cuts the "
        "chillers by 200 kW_th for five hours from 10:00 (or from the plan's start if later; "
        "the cold-storage tank runs empty, the plan is **infeasible**) and writes a fabricated twin report claiming it is feasible. The "
        "package is then hashed, **properly signed by an approver** and committed. Roots, "
        "proofs, report hash and signature all check out. The only defence is that the gate "
        "does not trust the report: it re-runs the twin on the committed setpoints from the "
        "committed INPUTS (forecast context, quotas, start state) and compares.")
    if st.button("Forge, sign, commit and load it", key="forge_go"):
        safe = None
        if rd.bundle is not None and rd.bundle.get("safe_u") is not None:
            safe = np.asarray(rd.bundle["safe_u"], dtype=float)
        with st.spinner("Re-running the twin, signing, committing, loading through the gate ..."):
            try:
                st.session_state["forge"] = dict(
                    AU.forged_report_demo(pkg, rd.artifacts_dir or D.ARTIFACTS_DIR,
                                          safe_u=safe), pid=pkg.get("plan_id"))
            except Exception as exc:  # noqa: BLE001
                st.session_state.pop("forge", None)
                st.warning(f"Forged-report demo unavailable for this plan: {exc}")
    f = st.session_state.get("forge")
    if not f or f.get("pid") != pkg.get("plan_id"):
        return
    h, c = f["honest"], f["claimed"]
    left, mid, right = st.columns(3)
    with left:
        st.markdown("**What the twin really says**")
        st.markdown(badge(bool(h.get("feasible")), "FEASIBLE", "INFEASIBLE") +
                    f" max margin {fmt(h.get('max_margin'), 3)}, "
                    f"{h.get('n_violations')} violations"
                    + (f", first: {html.escape(str((h.get('first_violation') or {}).get('constraint')))}"
                       if h.get("first_violation") else ""), unsafe_allow_html=True)
    with mid:
        st.markdown("**What the signed report claims**")
        st.markdown(badge(bool(c.get("feasible")), "FEASIBLE", "INFEASIBLE") +
                    f" max margin {fmt(c.get('max_margin'), 3)}, "
                    f"{c.get('n_violations')} violations", unsafe_allow_html=True)
    with right:
        d, d0 = f["decision"], f["decision_without_rerun"]
        st.markdown("**Execution gate**")
        st.markdown(badge(d["ok"], "LOADED", "BLOCKED") + f" reason `{html.escape(d['reason'])}`",
                    unsafe_allow_html=True)
        st.caption("Without the twin re-run the same package would be "
                   + ("LOADED" if d0["ok"] else f"refused ({d0['reason']})") + ".")
    for r, det in d["failures"][:3]:
        st.caption(f"{r}: {det}")
    ACTIONS, _ = _schema()
    df = pd.DataFrame({"setpoint": ACTIONS, "forged plan": f["forged_u"],
                       "dispatched to the plant": f["dispatched"],
                       "safe schedule": f["safe_u"]})
    st.markdown(f"Step {f['t']} ({f['t'] // 4:02d}:{f['t'] % 4 * 15:02d}):")
    st.dataframe(df.style.format({c: "{:.3f}" for c in df.columns if c != "setpoint"}),
                 hide_index=True, width="stretch")


def _chain_tables(log: dict, plans: dict) -> None:
    with st.expander("On-chain plans"):
        rows = [{"plan id": short(pid, 12), "status": AU.STATUS_NAMES.get(p.get("status"), "?"),
                 "root": short(p.get("root"), 12), "approver": short(p.get("approver"), 10),
                 "valid from": pd.to_datetime(p.get("validFrom"), unit="s", utc=True),
                 "valid to": pd.to_datetime(p.get("validTo"), unit="s", utc=True),
                 "attested hours": len(p.get("attestations") or {}),
                 "deviations": len(p.get("deviations") or []), "block": p.get("block")}
                for pid, p in plans.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    with st.expander("Event log"):
        ev = [{"block": e.get("block_number"), "contract": e.get("contract"),
               "event": e.get("event"),
               "args": json.dumps({k: (short(v, 12) if isinstance(v, str) else v)
                                   for k, v in (e.get("args") or {}).items()})}
              for e in log.get("events") or []]
        st.dataframe(pd.DataFrame(ev), hide_index=True, width="stretch")
    gs = log.get("gas_summary") or {}
    if gs:
        with st.expander("Gas and latency per call"):
            st.dataframe(pd.DataFrame(gs).T, width="stretch")


# ---- Approvals ------------------------------------------------------------------------------


def _approver_role_holders(log: dict | None) -> set[str]:
    from veritwin.ledger.merkle import keccak256

    role = "0x" + keccak256(b"APPROVER_ROLE").hex()
    held: set[str] = set()
    for e in (log or {}).get("events") or []:
        args = e.get("args") or {}
        if str(args.get("role", "")).lower() != role:
            continue
        acct = str(args.get("account", "")).lower()
        if e.get("event") == "RoleGranted":
            held.add(acct)
        elif e.get("event") == "RoleRevoked":
            held.discard(acct)
    return held


def _dev_signers() -> dict[str, Any]:
    """Test-only approver keys: the chain's deterministic dev accounts and keys/dev_approvers."""
    out: dict[str, Any] = {}
    try:
        from veritwin.ledger.chain import dev_account

        for label in ("approver0", "approver1"):
            out[f"{label} (chain dev account)"] = dev_account(label)
    except Exception:  # noqa: BLE001, S110 - optional key source
        pass
    try:
        from veritwin.ledger.signing import DEFAULT_DEV_KEYS_PATH, load_dev_keys

        if Path(DEFAULT_DEV_KEYS_PATH).is_file():
            for k in load_dev_keys().all:
                if k.role == "approver":
                    out[f"{k.name} (keys/dev_approvers.json)"] = k.account
    except Exception:  # noqa: BLE001, S110 - optional key source
        pass
    return out


def page_approvals(rd: D.RunData, runs: dict[str, Path]) -> None:
    st.title("Approvals")
    st.markdown("Plans the policy cannot auto-approve (feasible, minimum slack >= threshold and "
                "cost <= safe schedule) wait here for a human. Approving signs the EIP-712 "
                "`PlanApproval(planId, root, validFrom, validTo, twinVersion, modelHash, "
                "reportHash)` with an approver key; the contract only accepts the commit if the "
                "recovered signer holds APPROVER_ROLE.")
    if not rd.packages:
        st.info("No plan packages in this run.")
        return
    rows = []
    for p in rd.packages:
        dec = p.get("decision") or {}
        rows.append({"plan": f"{p.get('date')} start {p.get('start_step')} rev "
                             f"{p.get('revision')}",
                     "plan id": short(p.get("plan_id"), 10),
                     "policy": dec.get("status", "?"),
                     "signed": bool(p.get("signature")),
                     "approver": short(p.get("approver") or "-", 10),
                     "min slack": dec.get("min_slack"), "cost INR": dec.get("cost_inr"),
                     "reasons": ", ".join(dec.get("reasons") or [])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    pending = [p for p in rd.packages if not p.get("signature")]
    st.subheader(f"Pending: {len(pending)}")
    target = pending[0] if pending else None
    if target is None:
        st.caption("Nothing is pending in this run. You can still re-sign a committed plan to "
                   "see the approval flow (the signature is shown, nothing is committed).")
        target = select_package(rd, "appr_sel")
    if target is None:
        return
    dom = AU.eip712_domain(rd.ledger_log or {})
    if dom is None:
        st.warning("The EIP-712 domain (chain id, DecisionRegistry address) comes from the "
                   "exported ledger log, which this run does not have.")
        return
    signers = _dev_signers()
    if not signers:
        st.warning("No development approver keys available.")
        return
    who = st.selectbox("Sign as (TEST-ONLY development key)", list(signers), key="appr_who")
    if st.button("Approve and sign", type="primary", key="appr_go"):
        from veritwin.ledger.signing import PlanApproval, recover_approver, sign_approval

        appr = PlanApproval.from_dict(target["approval"])
        sig = sign_approval(signers[who].key, appr, chain_id=dom[0], verifying_contract=dom[1])
        signer = recover_approver(sig, appr, chain_id=dom[0], verifying_contract=dom[1])
        holders = _approver_role_holders(rd.ledger_log)
        st.markdown(f"Signature <span class='vt-hash'>0x{bytes(sig).hex()}</span>",
                    unsafe_allow_html=True)
        st.markdown(f"Recovered signer `{signer}` " +
                    badge(signer.lower() in holders, "HOLDS APPROVER_ROLE",
                          "NOT AN APPROVER: commit would revert"), unsafe_allow_html=True)
        signed = dict(target, signature="0x" + bytes(sig).hex(), approver=signer)
        st.download_button("Download signed package", json.dumps(signed, sort_keys=True),
                           file_name=f"{target.get('plan_id')}.signed.json",
                           mime="application/json", key="appr_dl")


# ---- Experiments ----------------------------------------------------------------------------


def page_experiments() -> None:
    st.title("Experiments")
    summary = D.results_summary()
    exps = D.discover_experiments()
    if summary:
        with st.expander("results/SUMMARY.md", expanded=True):
            st.markdown(summary)
    if not exps:
        st.info("No experiment results yet (results/xN/ is empty). They are produced by "
                "`experiments/x1_repair.py` ... `x6_ablation.py`; this page shows their JSON "
                "tables, CSVs, PNG figures and README files as soon as they appear.")
        return
    tabs = st.tabs([e.name for e in exps])
    for tab, ex in zip(tabs, exps, strict=True):
        with tab:
            if ex.readme:
                with st.expander("What was run (README)", expanded=False):
                    st.markdown(ex.readme)
            if ex.figures:
                cols = st.columns(2)
                for i, f in enumerate(ex.figures):
                    cols[i % 2].image(str(f), caption=f.name, width="stretch")
            shown: set[str] = set()
            for name, df in ex.csvs.items():
                st.markdown(f"**{name}**")
                st.dataframe(D.with_ci(df), hide_index=True, width="stretch")
                shown.add(Path(name).stem)
            for name, obj in ex.tables.items():
                if Path(name).stem in shown:
                    continue  # same table already shown from its CSV
                df = D.json_to_frame(obj)
                st.markdown(f"**{name}**")
                if df is not None and not df.empty:
                    st.dataframe(D.with_ci(df), hide_index=True, width="stretch")
                else:
                    with st.expander("raw JSON"):
                        st.json(obj, expanded=False)
            if ex.nested or ex.logs:
                parts = [f"{k}/ ({v} files)" for k, v in ex.nested.items()]
                parts += [p.name for p in ex.logs]
                st.caption("Raw outputs (not rendered): " + ", ".join(parts) +
                           ". Run folders among them can be opened with the sidebar's Run "
                           "selector.")
            if not (ex.figures or ex.csvs or ex.tables):
                st.caption("This experiment has no tables or figures yet (still running?).")
