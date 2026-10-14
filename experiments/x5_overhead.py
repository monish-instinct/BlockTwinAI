"""Experiment X5: overhead of the ledger path (commit, gate, dispatch, attestation, gas, bytes).

What one simulated day does (identical on both backends):

1. Plans: the rule-based controller (B1) plans the day from the start state (step 0) and re-plans
   every ``--replan-every`` steps (default 16 = 4 h) from the plant's measured state; every plan
   is rolled out through the calibrated twin (``params/twin_params_v1.json``) so it carries real
   predicted states, grid import and constraint report, then encoded with the real commitment
   (96-step day plan -> 96 step leaves + 4 meta leaves; re-plans commit steps s..95).
2. Authorise: ``Authoriser.sign`` (report artifact, commitment, EIP-712 signature) - timed
   (off-chain authorisation time).
3. Commit: ``DecisionRegistry.commit`` via ``commit_package`` waiting for the receipt - commit
   latency and gas.
4. Gate load: ``ExecutionGate.load`` (chain status, signer, provenance, root recomputation,
   every proof, report hash/feasibility, then markExecuting / close of the superseded plan) -
   total load time and the check-only time (sum of the decision's check timings).
5. Every 15-min step: ``gate.dispatch(t, now_ts)`` (committed setpoint + on-chain
   ``isExecutable`` re-check), the Python plant emulator is stepped (NOT timed: it stands for
   the physical plant), ``ExecutionMonitor.record`` builds the evidence leaf (timed).
6. Every hour: ``ExecutionMonitor.attest_hour`` (evidence root + ``EvidenceRegistry.attest``,
   waiting for the receipt) - attestation time and gas.
7. End of day: ``gate.close()``. Gas per day = sum of gasUsed of the day's transactions;
   on-chain bytes per day = sum of the day's transaction calldata; artifact bytes per day =
   new files in the content-addressed ArtifactStore + plan package JSON + evidence leaves JSON
   + gate log JSON.

Everything is compared with the 15-minute control step (900 s).

Usage:
    uv run python experiments/x5_overhead.py --backend tester --days 10
    uv run python experiments/x5_overhead.py --backend besu --days 3 --url http://127.0.0.1:8545
    uv run python experiments/x5_overhead.py --summarise   # tables + figures from raw runs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import mean_ci, write_json, write_table

OUT = ROOT / "results" / "x5"
STEP_S = 900.0  # 15-minute control step, seconds
SEED = 20250501
START_DATE = "2025-05-01"


# ---------------------------------------------------------------------------------------------
def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def _model_hash() -> str:
    from veritwin.governance import text_digest

    ckpts = sorted((ROOT / "models").glob("*.pt")) if (ROOT / "models").exists() else []
    if ckpts:
        import hashlib

        return hashlib.sha256(ckpts[0].read_bytes()).hexdigest()
    return text_digest("veritwin.baselines.rule_based")


def _twin(spec: Any) -> Any:
    from veritwin.twin.model import TwinModel
    from veritwin.twin.params import TwinParams

    p = ROOT / "params" / "twin_params_v1.json"
    try:
        params = TwinParams.from_dict(json.loads(p.read_text())["params"])
        return TwinModel(spec, params), "params/twin_params_v1.json"
    except Exception as exc:  # noqa: BLE001
        print(f"[x5] calibrated params unusable ({exc}); nominal twin", flush=True)
        return TwinModel(spec), "nominal"


def run(backend: str, n_days: int, url: str | None, replan_every: int, tag: str,
        out_dir: Path = OUT) -> dict[str, Any]:
    """Run ``n_days`` days on ``backend`` and write raw per-event and per-day records."""
    import torch

    from veritwin.baselines.rule_based import RuleBasedController
    from veritwin.context.scenarios import make_day
    from veritwin.gate import ExecutionGate
    from veritwin.governance import (
        ApprovalPolicy,
        Authoriser,
        CommitBundle,
        commit_package,
        day_start_ts,
        step_ts,
    )
    from veritwin.ledger.artifacts import ArtifactStore, canonical_json
    from veritwin.ledger.chain import Ledger
    from veritwin.monitor import ExecutionMonitor
    from veritwin.planner import planner_view
    from veritwin.plant.emulator import PythonPlant
    from veritwin.spec import load_spec
    from veritwin.twin.model import initial_state

    torch.set_num_threads(1)
    spec = load_spec()
    T = spec.time.horizon_steps
    sph = 60 // spec.time.step_minutes
    twin, twin_src = _twin(spec)
    tv = twin.version()
    mh = _model_hash()
    rule = RuleBasedController(spec)

    raw_dir = out_dir / "raw" / tag
    raw_dir.mkdir(parents=True, exist_ok=True)
    store_dir = raw_dir / "artifacts"
    if store_dir.exists():
        import shutil

        shutil.rmtree(store_dir)
    store = ArtifactStore(store_dir)

    t_conn = time.perf_counter()
    if backend == "tester":
        ledger = Ledger.connect("tester")
    else:
        ledger = Ledger.connect("http", url=url, receipt_timeout_s=180.0)
    ledger.deploy(approvers=("approver0", "approver1"))
    deploy_s = time.perf_counter() - t_conn
    deploy_gas = sum(r.gas_used or 0 for r in ledger.records if r.kind == "tx")
    auth = Authoriser.for_ledger(ledger, ledger.accounts["approver0"], spec, store=store,
                                 policy=ApprovalPolicy(require_safe_cost=False))
    plant = PythonPlant(spec, sensor_noise=True)
    x0 = initial_state(spec)

    events: list[dict[str, Any]] = []
    days: list[dict[str, Any]] = []
    dates = pd.date_range(START_DATE, periods=n_days, freq="D").strftime("%Y-%m-%d").tolist()
    for di, date in enumerate(dates):
        day_seed = SEED + di
        day = make_day(spec, date, seed=day_seed)
        # the planner's view (forecast frame rounded like the INPUTS snapshot), so the gate's
        # independent twin re-run of the report (verify_report) reproduces the rating
        dayv = planner_view(day)
        ctx = dayv.context_array()
        plant.reset(day, seed=day_seed)
        safe = rule.plan(day, x0, 0)
        gate = ExecutionGate(ledger, store, spec, safe_schedule=safe, twins=[twin])
        mon = ExecutionMonitor(spec, store=store)
        rec0 = len(ledger.records)
        store0 = _dir_bytes(store_dir)
        pkg_bytes = 0
        n_plans = n_loaded = 0
        executed = np.zeros((T, safe.shape[1]))
        day_t0 = time.perf_counter()
        x_meas = x0.copy()

        def make_plan(s: int) -> tuple[Any, float]:
            tic = time.perf_counter()
            if s == 0:
                u_full = safe.copy()  # noqa: B023
                with torch.no_grad():
                    res = twin.rollout(torch.tensor(u_full)[None], x0, ctx, day)  # noqa: B023
            else:
                suf = rule.plan(day, x_meas, s)  # noqa: B023
                u_full = np.concatenate([executed[:s], suf], axis=0)  # noqa: B023
                with torch.no_grad():
                    res = twin.rollout(torch.tensor(u_full)[None], x0, ctx, day, start=s,  # noqa: B023
                                       x_start=torch.tensor(x_meas))  # noqa: B023
            b = CommitBundle.from_rollout(
                u_full, res, start_step=s, model_hash=mh, twin_version=tv, date=date,  # noqa: B023
                inputs={"date": date, "start_step": s, "x_start": [float(v) for v in x_meas],  # noqa: B023
                        "controller": "rule_based"})
            return b, time.perf_counter() - tic

        for t in range(T):
            if t % replan_every == 0:
                bundle, plan_s = make_plan(t)
                now = step_ts(spec, date, t)
                tic = time.perf_counter()
                pkg = auth.sign(bundle, valid_from=day_start_ts(spec, date),
                                valid_to=day_start_ts(spec, date) + 86_400, revision=0,
                                force=True, day=dayv)
                sign_s = time.perf_counter() - tic
                n_plans += 1
                pj = pkg.to_json().encode()
                pkg_bytes += len(pj)
                rec = commit_package(ledger, pkg)
                events.append({"backend": backend, "day": di, "date": date, "kind": "authorise", "t": t,
                                   "wall_s": sign_s, "n_step_leaves": T - t, "package_bytes": len(pj),
                                   "plan_build_s": plan_s, "feasible": bool(bundle.report["feasible"])})
                events.append({"backend": backend, "day": di, "date": date, "kind": "commit", "t": t,
                                   "wall_s": rec.latency_s, "gas": rec.gas_used,
                                   "calldata_bytes": rec.calldata_bytes,
                                   "send_s": rec.send_latency_s})
                n0 = len(ledger.records)
                tic = time.perf_counter()
                dec = gate.load(pkg, now)
                load_s = time.perf_counter() - tic
                load_txs = [r for r in ledger.records[n0:] if r.kind == "tx"]
                n_loaded += int(dec.ok)
                events.append(dict(backend=backend, day=di, date=date, kind="gate_load", t=t,
                                   wall_s=load_s, check_s=float(sum(dec.timings_s.values())),
                                   ok=dec.ok, reason=dec.reason,
                                   n_views=sum(r.kind == "call" for r in ledger.records[n0:]),
                                   n_txs=len(load_txs),
                                   gas=sum(r.gas_used or 0 for r in load_txs),
                                   **{f"check_{k}_s": v for k, v in dec.timings_s.items()}))
                if dec.ok:
                    mon.set_plan(gate.plan)
                else:
                    print(f"[x5] {date} t={t}: load refused: {dec.reason} {dec.failures}",
                          flush=True)
            now = step_ts(spec, date, t)
            tic = time.perf_counter()
            u = gate.dispatch(t, now)
            disp_s = time.perf_counter() - tic
            events.append({"backend": backend, "day": di, "date": date, "kind": "dispatch", "t": t,
                               "wall_s": disp_s, "source": gate.log[-1].source})
            executed[t] = u
            m = plant.step(u)  # the physical plant: not part of the overhead
            x_meas = plant.state_vector(measured=True)
            tic = time.perf_counter()
            mon.record(t, m, gate.plan if gate.plan is not None else None)
            events.append({"backend": backend, "day": di, "date": date, "kind": "monitor_record", "t": t,
                               "wall_s": time.perf_counter() - tic})
            if (t + 1) % sph == 0:
                h = t // sph
                n0 = len(ledger.records)
                tic = time.perf_counter()
                try:
                    recs = mon.attest_hour(ledger, h)
                except KeyError:
                    recs = []
                att_s = time.perf_counter() - tic
                events.append({"backend": backend, "day": di, "date": date, "kind": "attest", "t": t,
                                   "hour": h, "wall_s": att_s, "n_txs": len(recs),
                                   "chain_latency_s": float(sum(r.latency_s for r in recs)),
                                   "gas": sum(r.gas_used or 0 for r in recs),
                                   "calldata_bytes": sum(r.calldata_bytes for r in recs)})
        gate.close()
        day_wall = time.perf_counter() - day_t0
        txs = [r for r in ledger.records[rec0:] if r.kind == "tx" and r.error is None]
        views = [r for r in ledger.records[rec0:] if r.kind == "call"]
        ev_bytes = len(canonical_json([e.to_dict() for e in mon.evidence]))
        glog = raw_dir / f"gate_log_day{di}.json"
        gate.export_log(glog)
        gate_bytes = glog.stat().st_size
        art_new = _dir_bytes(store_dir) - store0
        by_fn: dict[str, int] = {}
        for r in txs:
            by_fn[r.fn] = by_fn.get(r.fn, 0) + (r.gas_used or 0)
        days.append(dict(
            backend=backend, day=di, date=date, plans=n_plans, plans_loaded=n_loaded,
            n_txs=len(txs), n_views=len(views),
            gas=sum(r.gas_used or 0 for r in txs),
            **{f"gas_{k}": v for k, v in sorted(by_fn.items())},
            onchain_calldata_bytes=sum(r.calldata_bytes for r in txs),
            artifact_store_bytes=art_new, package_json_bytes=pkg_bytes,
            evidence_json_bytes=ev_bytes, gate_log_bytes=gate_bytes,
            offchain_bytes=art_new + pkg_bytes + ev_bytes + gate_bytes,
            evidence_leaves=len(mon.evidence), n_out_of_band=len(mon.out_of_band_steps()),
            dispatch_plan=sum(e.source == "plan" for e in gate.log if e.kind == "dispatch"),
            alarms=len(gate.alarms), day_wall_s=day_wall,
        ))
        print(f"[x5] {backend} day {di + 1}/{n_days} {date}: {len(txs)} txs, "
              f"gas {days[-1]['gas']}, wall {day_wall:.1f} s, alarms {len(gate.alarms)}",
              flush=True)
    meta = {"backend": backend, "url": url, "days": n_days, "replan_every": replan_every,
                "seed": SEED, "start_date": START_DATE, "twin": twin_src, "twin_version": tv,
                "model_hash": mh, "deploy_s": deploy_s, "deploy_gas": deploy_gas,
                "chain_id": int(ledger.eip712_domain()["chainId"]),
                "gas_summary": ledger.gas_summary()}
    write_table(events, raw_dir, "events")
    write_table(days, raw_dir, "days")
    write_json(raw_dir / "meta.json", meta)
    ledger.export_log(raw_dir / "ledger_log.json")
    return meta


# ---------------------------------------------------------------------------------------------
def summarise(out_dir: Path = OUT) -> list[dict[str, Any]]:
    """Headline table (mean, 95 % t-CI, share of the 15-min step) and figures from raw runs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows: list[dict[str, Any]] = []
    per_backend: dict[str, tuple[pd.DataFrame, pd.DataFrame, dict]] = {}
    for raw in sorted((out_dir / "raw").glob("*/events.csv")):
        tag = raw.parent.name
        ev = pd.read_csv(raw)
        dy = pd.read_csv(raw.parent / "days.csv")
        meta = json.loads((raw.parent / "meta.json").read_text())
        per_backend[tag] = (ev, dy, meta)

        def add(metric: str, unit: str, vals: Any, per: str, ref_s: float | None) -> None:
            st = mean_ci(vals)
            row = dict(backend=tag, metric=metric, unit=unit, per=per, **st)  # noqa: B023
            if ref_s is not None:
                row["pct_of_15min_step"] = 100.0 * st["mean"] / ref_s
                row["pct_ci_high"] = 100.0 * st["ci_high"] / ref_s if st["n"] > 1 else None
            rows.append(row)

        k = ev.groupby("kind")
        add("authorise (commitment + EIP-712 sign)", "s", k.get_group("authorise").wall_s,
            "plan", STEP_S)
        add("commit latency (tx to receipt)", "s", k.get_group("commit").wall_s, "plan", STEP_S)
        gl = k.get_group("gate_load")
        add("gate load total (checks + markExecuting/close)", "s", gl.wall_s, "plan", STEP_S)
        add("gate check only (all fail-closed checks)", "s", gl.check_s, "plan", STEP_S)
        add("dispatch per step (incl. on-chain isExecutable)", "s",
            k.get_group("dispatch").wall_s, "step", STEP_S)
        add("monitor record per step (evidence leaf)", "s",
            k.get_group("monitor_record").wall_s, "step", STEP_S)
        att = k.get_group("attest")
        add("hourly attestation (root + tx to receipt)", "s", att.wall_s, "hour", STEP_S)
        add("commit gas", "gas", k.get_group("commit").gas, "plan", None)
        add("attest gas", "gas", att.gas, "hour", None)
        add("gas per day", "gas", dy.gas, "day", None)
        add("transactions per day", "count", dy.n_txs, "day", None)
        add("on-chain calldata per day", "bytes", dy.onchain_calldata_bytes, "day", None)
        add("off-chain artifact bytes per day", "bytes", dy.offchain_bytes, "day", None)
        add("  of which package JSON", "bytes", dy.package_json_bytes, "day", None)
        add("  of which artifact store (report, inputs)", "bytes", dy.artifact_store_bytes,
            "day", None)
        add("  of which evidence leaves JSON", "bytes", dy.evidence_json_bytes, "day", None)
        add("  of which gate log JSON", "bytes", dy.gate_log_bytes, "day", None)
        # Ledger time per day and the worst-case extra latency at a step boundary
        led = (k.get_group("authorise").groupby("day").wall_s.sum()
               + k.get_group("commit").groupby("day").wall_s.sum()
               + gl.groupby("day").wall_s.sum()
               + k.get_group("dispatch").groupby("day").wall_s.sum()
               + k.get_group("monitor_record").groupby("day").wall_s.sum()
               + att.groupby("day").wall_s.sum())
        add("total ledger-path time per day", "s", led.values, "day", 86_400.0)
        # worst step: a step at which re-plan commit + load + dispatch + record + attest coincide
        worst = (k.get_group("authorise").wall_s.mean() + k.get_group("commit").wall_s.mean()
                 + gl.wall_s.mean() + k.get_group("dispatch").wall_s.mean()
                 + k.get_group("monitor_record").wall_s.mean() + att.wall_s.mean())
        rows.append({"backend": tag, "metric": "busiest step (replan+commit+load+dispatch+"
                         "record+attest), mean of parts", "unit": "s", "per": "step", "mean": worst,
                         "n": None, "pct_of_15min_step": 100.0 * worst / STEP_S})
        print(f"[x5] summarised {tag}: {len(ev)} events, {len(dy)} days", flush=True)

    write_table(rows, out_dir, "x5_headline")
    gas_rows = []
    for tag, (_, dy, meta) in per_backend.items():
        for key, v in meta.get("gas_summary", {}).items():
            gas_rows.append(dict(backend=tag, function=key, **v))
    write_table(gas_rows, out_dir, "x5_gas_by_function")
    write_json(out_dir / "x5_meta.json", {t: m for t, (_, _, m) in per_backend.items()})

    if per_backend:
        # Figure 1: latency per operation, both backends, log scale, with 95 % CI
        ops = [("authorise", "authorise"), ("commit", "commit"), ("gate_load", "gate load"),
               ("dispatch", "dispatch/step"), ("monitor_record", "record/step"),
               ("attest", "attest/hour")]
        fig, ax = plt.subplots(figsize=(8, 4.2))
        tags = list(per_backend)
        w = 0.8 / max(len(tags), 1)
        colors = ["#4C78A8", "#F58518", "#54A24B"]
        for i, tag in enumerate(tags):
            ev = per_backend[tag][0]
            ms, hs = [], []
            for kind, _ in ops:
                st = mean_ci(ev[ev.kind == kind].wall_s)
                ms.append(st["mean"])
                hs.append(0.0 if not np.isfinite(st["half_width"]) else st["half_width"])
            x = np.arange(len(ops)) + (i - (len(tags) - 1) / 2) * w
            ax.bar(x, ms, w, yerr=hs, capsize=3, label=tag, color=colors[i % 3])
        ax.axhline(STEP_S, color="crimson", ls="--", lw=1)
        ax.text(len(ops) - 0.5, STEP_S * 0.6, "15-min control step (900 s)", color="crimson",
                ha="right", fontsize=8)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(len(ops)), [o[1] for o in ops])
        ax.set_ylabel("wall time per operation, s (log)")
        ax.set_title("X5: ledger-path latency vs the 15-min control step (mean, 95% CI)")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "x5_latency.png", dpi=150)
        plt.close(fig)

        # Figure 2: gas per day by function, per backend
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for i, tag in enumerate(tags):
            dy = per_backend[tag][1]
            cols = [c for c in dy.columns if c.startswith("gas_")]
            bottom = 0.0
            for j, c in enumerate(cols):
                v = float(dy[c].mean())
                ax.bar(i, v, 0.5, bottom=bottom, label=c[4:] if i == 0 else None,
                       color=plt.cm.tab10(j))
                bottom += v
        ax.set_xticks(range(len(tags)), tags)
        ax.set_ylabel("gas per day (mean)")
        ax.set_title("X5: gas per day by contract function")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "x5_gas_per_day.png", dpi=150)
        plt.close(fig)

        # Figure 3: bytes per day
        fig, ax = plt.subplots(figsize=(6.5, 4))
        parts = [("onchain_calldata_bytes", "on-chain calldata"),
                 ("package_json_bytes", "plan packages"),
                 ("artifact_store_bytes", "artifact store"),
                 ("evidence_json_bytes", "evidence leaves"),
                 ("gate_log_bytes", "gate log")]
        x = np.arange(len(parts))
        for i, tag in enumerate(tags):
            dy = per_backend[tag][1]
            ax.bar(x + (i - (len(tags) - 1) / 2) * w,
                   [dy[c].mean() / 1024 for c, _ in parts], w, label=tag,
                   color=colors[i % 3])
        ax.set_xticks(x, [p[1] for p in parts], rotation=15)
        ax.set_ylabel("KiB per day (mean)")
        ax.set_title("X5: storage per day")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "x5_bytes_per_day.png", dpi=150)
        plt.close(fig)

        # Figure 4: commit and attest latency distributions (box)
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
        for ax, kind, title in ((axes[0], "commit", "commit latency"),
                                (axes[1], "attest", "hourly attestation")):
            data = [per_backend[t][0].query("kind == @kind").wall_s.values for t in tags]
            ax.boxplot(data, tick_labels=tags)
            ax.set_yscale("log")
            ax.set_ylabel("s (log)")
            ax.set_title(title)
        fig.tight_layout()
        fig.savefig(out_dir / "x5_latency_box.png", dpi=150)
        plt.close(fig)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", choices=("tester", "besu"), default="tester")
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--url", default="http://127.0.0.1:8545")
    ap.add_argument("--replan-every", type=int, default=16)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args(argv)
    if a.summarise:
        summarise()
        return 0
    tag = a.tag or a.backend
    run("tester" if a.backend == "tester" else "http", a.days,
        None if a.backend == "tester" else a.url, a.replan_every, tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
