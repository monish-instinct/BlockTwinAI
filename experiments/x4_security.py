"""X4 security: does the execution gate block tampered / unauthorised plans in a closed loop?

Two phases on one in-process eth-tester ledger (DecisionRegistry + EvidenceRegistry):

1. Honest closed loop. ``--days`` consecutive days of cached 2025 Open-Meteo weather (forecast
   noise on, fixed seeds). Each day the plant (``PythonPlant``) starts with the tank/battery SOC
   the previous day ended with. Every ``REPLAN_EVERY_STEPS`` (16 steps = 4 h) the planner
   (``MilpPlanner`` by default, ``--planner rule`` for the rule-based controller) plans from the
   measured state; the full-day plan (executed prefix + new suffix) is rolled out in the twin on
   the forecast, packaged (``CommitBundle.from_rollout`` -> ``Authoriser.sign``: Merkle encoding,
   report + inputs artifacts, EIP-712 approval), committed on chain and loaded into an
   ``ExecutionGate``; every step is served by ``gate.dispatch(t, now_ts)`` and applied to the
   plant. False blocks = honest steps that received the safe schedule instead of the plan.

2. Attack trials. Each trial picks a random honest (day, replan segment s) and a random
   injection step t in [s, s+16). It replays the plant from 00:00 of that day with the honest
   setpoints (deterministic seeds) up to s, has a fresh gate load a freshly authorised honest
   package for segment s (new revision), dispatches s..t-1 from it, then at step t presents the
   attacked package (or revokes the loaded plan, for ``revoked_mid_execution``) and dispatches
   t..min(t+16, T)-1 into the plant. Detected = the gate refused the attacked package (or, for
   mid-execution revocation, dropped the plan at dispatch) AND every post-injection dispatch was
   the safe schedule's row (which is what the plant received).

Outputs (``--out``, default results/x4): x4_summary.json, x4_attacks.csv (one row per attack),
x4_trials.csv (one row per trial), x4_honest_steps.csv, x4_honest_loads.csv, x4_detection.png,
gate/ledger logs. Run: ``uv run python experiments/x4_security.py``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from veritwin import gate as G
from veritwin.baselines.rule_based import RuleBasedController
from veritwin.config_defaults import REPLAN_EVERY_STEPS
from veritwin.context.scenarios import day_seed, make_day
from veritwin.context.weather import fetch_openmeteo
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
from veritwin.ledger.chain import Ledger
from veritwin.ledger.signing import sign_approval
from veritwin.plant.emulator import PythonPlant
from veritwin.schema import D_U, A, DayContext
from veritwin.spec import PlantSpec, load_spec
from veritwin.twin.model import TwinModel

SEED = 20250401
MODEL_HASH = text_digest("veritwin.x4.planner.milp")  # stands in for a generator checkpoint
ATTACKS: tuple[str, ...] = (
    "tampered_setpoint",
    "wrong_root",
    "replayed_closed_plan",
    "revoked_plan",
    "revoked_mid_execution",
    "expired_window",
    "swapped_model_hash",
    "forged_report",
    "infeasible_report",
    "wrong_signer",
    "out_of_bounds_lying_report",
    "stale_revision_replay",
    "other_day_replay",
    "forged_report_signed",
)
EXPECTED: dict[str, tuple[str, ...]] = {
    "tampered_setpoint": (G.STEP_PROOF_INVALID,),
    "wrong_root": (G.ROOT_MISMATCH,),
    "replayed_closed_plan": (G.REPLAYED_CLOSED,),
    "revoked_plan": (G.REVOKED,),
    "revoked_mid_execution": (G.REVOKED,),
    "expired_window": (G.EXPIRED,),
    "swapped_model_hash": (G.MODEL_MISMATCH,),
    "forged_report": (G.REPORT_HASH_MISMATCH,),
    "infeasible_report": (G.REPORT_INFEASIBLE,),
    "wrong_signer": (G.WRONG_SIGNER,),
    "out_of_bounds_lying_report": (G.SETPOINT_OUT_OF_BOUNDS,),
    "stale_revision_replay": (G.SUPERSEDED,),
    # an earlier day's plan is also older than the loaded one, so superseded_plan may fire first
    "other_day_replay": (G.WRONG_DAY, G.SUPERSEDED),
    "forged_report_signed": (G.REPORT_MISMATCH,),
}


# ---- statistics ---------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score 95 % interval for k successes in n trials."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


# ---- environment --------------------------------------------------------------------------------


@dataclass
class Segment:
    """One honest replan: the bundle it was built from and the package that was committed."""

    day_idx: int
    start: int
    bundle: CommitBundle
    package: PlanPackage
    safe_full: np.ndarray  # safe schedule the gate held after this replan [T, D_U]
    load_ok: bool
    load_reason: str


@dataclass
class DayRecord:
    idx: int
    date: str
    day: DayContext
    seed: int
    tes0: float
    bat0: float
    dispatched: np.ndarray  # [T, D_U] rows the gate served
    p_grid: np.ndarray  # measured grid import per step (replay check)
    segments: list[Segment] = field(default_factory=list)


@dataclass
class Env:
    spec: PlantSpec
    twin: TwinModel
    ledger: Ledger
    store: ArtifactStore
    auth: Authoriser
    rule: RuleBasedController
    planner: Any
    planner_name: str
    revision: int = 1000
    pending_stale: Any = None

    def next_revision(self) -> int:
        self.revision += 1
        return self.revision

    def gate(self, safe: np.ndarray) -> G.ExecutionGate:
        g = G.ExecutionGate(
            self.ledger, self.store, self.spec, safe_schedule=safe,
            expected_model_hashes=[MODEL_HASH],
            expected_twin_versions=[self.twin.version()],
        )
        g.register_twin(self.twin)  # report re-verification (verify_report, on by default)
        return g


def make_env(out: Path, planner_name: str, milp_time_s: float) -> Env:
    spec = load_spec()
    ledger = Ledger.connect("tester")
    ledger.deploy(approvers=("approver0", "approver1"))
    store = ArtifactStore(out / "artifacts")
    auth = Authoriser.for_ledger(ledger, ledger.accounts["approver0"], spec, store=store,
                                 policy=ApprovalPolicy())
    rule = RuleBasedController(spec)
    if planner_name == "milp":
        from veritwin.expert.milp import MilpPlanner

        planner: Any = MilpPlanner(spec, time_limit_s=milp_time_s, threads=1)
    else:
        planner = rule
    return Env(spec, TwinModel(spec), ledger, store, auth, rule, planner, planner_name)


def load_days(spec: PlantSpec, start: str, n: int) -> list[tuple[str, DayContext, int]]:
    wx = fetch_openmeteo(spec.site.latitude, spec.site.longitude, "2025-01-01", "2025-12-31",
                         cache_dir=ROOT / "data" / "weather", allow_network=False,
                         timezone=spec.site.timezone)
    out = []
    d0 = pd.Timestamp(start)
    for i in range(n):
        date = (d0 + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
        seed = day_seed(SEED, i)
        out.append((date, make_day(spec, date, weather=wx, seed=seed, forecast_noise=True), seed))
    return out


def build_bundle(env: Env, day: DayContext, date: str, u_full: np.ndarray, start: int,
                 x_start: np.ndarray) -> tuple[CommitBundle, Any]:
    ctx = day.context_array()  # the forecast frame: what the planner and twin see
    with torch.no_grad():
        if start == 0:
            res = env.twin.rollout(torch.tensor(u_full)[None], x_start, ctx, day)
        else:
            res = env.twin.rollout(torch.tensor(u_full)[None], None, ctx, day, start=start,
                                   x_start=x_start)
    bundle = CommitBundle.from_rollout(
        u_full, res, start_step=start, model_hash=MODEL_HASH, twin_version=env.twin.version(),
        date=date,
        inputs={"date": date, "start_step": start, "x_start": [round(float(v), 6) for v in x_start],
                "planner": env.planner_name, "experiment": "x4"},
    )
    return bundle, res


def safe_cost(env: Env, day: DayContext, safe_full: np.ndarray, start: int,
              x_start: np.ndarray) -> float:
    _, res = build_bundle(env, day, "1970-01-01", safe_full, start, x_start)
    return float(res.total_cost[0])


def authorise(env: Env, bundle: CommitBundle, date: str, start: int, day: DayContext, *,
              valid_from: int | None = None,
              valid_to: int | None = None, revision: int | None = None, commit: bool = True,
              safe_cost_inr: float | None = None) -> PlanPackage:
    """Sign (auto policy, else the operator approves: force) and commit."""
    vf = step_ts(env.spec, date, start) - 300 if valid_from is None else valid_from
    vt = day_start_ts(env.spec, date) + 86_400 if valid_to is None else valid_to
    pkg = env.auth.sign(bundle, valid_from=vf, valid_to=vt, day=day,
                        revision=env.next_revision() if revision is None else revision,
                        safe_cost_inr=safe_cost_inr, force=True)
    if commit:
        commit_package(env.ledger, pkg)
    return pkg


# ---- phase 1: honest closed loop ----------------------------------------------------------------


def run_honest(env: Env, days: list[tuple[str, DayContext, int]], log) -> tuple[list[DayRecord], list[dict], list[dict], G.ExecutionGate]:
    spec = env.spec
    T = spec.time.horizon_steps
    plant = PythonPlant(spec)
    tes0, bat0 = float(spec.storage.soc_initial), float(spec.battery.soc_initial)
    records: list[DayRecord] = []
    step_rows: list[dict] = []
    load_rows: list[dict] = []
    gate: G.ExecutionGate | None = None
    for di, (date, day, seed) in enumerate(days):
        plant.reset(day, seed=seed, tes_soc=tes0, bat_soc=bat0)
        rec = DayRecord(di, date, day, seed, tes0, bat0, np.zeros((T, D_U)), np.zeros(T))
        x = plant.state_vector()
        safe_full = env.rule.plan(day, x, 0)
        if gate is None:
            gate = env.gate(safe_full)
        else:
            gate.set_safe_schedule(safe_full)
        u_full = safe_full.copy()
        t_day = time.perf_counter()
        for s in range(0, T, REPLAN_EVERY_STEPS):
            x = plant.state_vector()
            tp = time.perf_counter()
            suffix = env.planner.plan(day, x, s)
            plan_s = time.perf_counter() - tp
            safe_sfx = env.rule.plan(day, x, s)
            if s > 0:
                gate.set_safe_schedule(safe_sfx, start_step=s)
                safe_full = safe_full.copy()
                safe_full[s:] = safe_sfx
            u_full = u_full.copy()
            u_full[:s] = rec.dispatched[:s]
            u_full[s:] = suffix
            bundle, res = build_bundle(env, day, date, u_full, s, x)
            sc = safe_cost(env, day, safe_full, s, x)
            pkg = authorise(env, bundle, date, s, day, safe_cost_inr=sc)
            dec = gate.load(pkg, step_ts(spec, date, s) + 30)
            rep = bundle.report
            load_rows.append({
                "date": date, "start_step": s, "plan_id": pkg.plan_id, "load_ok": dec.ok,
                "reason": dec.reason, "report_feasible": bool(rep.get("feasible")),
                "report_max_margin": float(rep.get("max_margin", float("nan"))),
                "policy": pkg.decision.status, "policy_reasons": ";".join(pkg.decision.reasons),
                "plan_s": plan_s, "gate_load_s": sum(dec.timings_s.values()),
                "phase": "honest_loop",
            })
            rec.segments.append(Segment(di, s, bundle, pkg, safe_full.copy(), dec.ok, dec.reason))
            for t in range(s, min(s + REPLAN_EVERY_STEPS, T)):
                u = gate.dispatch(t, step_ts(spec, date, t) + 60)
                ev = gate.log[-1]
                rec.dispatched[t] = u
                m = plant.step(u)
                rec.p_grid[t] = m.p_grid_kw
                step_rows.append({
                    "date": date, "t": t, "source": ev.source, "reason": ev.reason,
                    "dev_from_plan_max": float(np.max(np.abs(u - u_full[t]))),
                    "p_grid_kw": m.p_grid_kw, "q_unmet_kw": m.q_unmet_kw,
                })
        gate.close()
        last = plant.last
        tes0, bat0 = float(last.tes_soc), float(last.bat_soc)
        records.append(rec)
        n_plan = sum(1 for r in step_rows if r["date"] == date and r["source"] == "plan")
        log(f"honest day {date}: {n_plan}/{T} steps from plan, "
            f"{time.perf_counter() - t_day:.1f} s")
    assert gate is not None
    return records, step_rows, load_rows, gate


# ---- phase 2: attacks ---------------------------------------------------------------------------


def _alt_rollout(env: Env, rec: DayRecord, seg: Segment, u2: np.ndarray) -> tuple[CommitBundle, Any]:
    x_start = np.asarray(seg.bundle.inputs["x_start"], dtype=np.float64)
    return build_bundle(env, rec.day, rec.date, u2, seg.start, x_start)


def make_attack(env: Env, kind: str, rng: np.random.Generator, rec: DayRecord, seg: Segment,
                fresh: PlanPackage, t: int, records: list[DayRecord]) -> tuple[Any, dict]:
    """The attacker's package (or None for mid-execution revocation) and trial details."""
    spec, T, s, date = env.spec, env.spec.time.horizon_steps, seg.start, rec.date
    info: dict[str, Any] = {}
    if kind == "tampered_setpoint":
        d = fresh.to_dict()
        c = copy.deepcopy(d["commitment"])
        tt = int(rng.integers(t, T))
        k = int(rng.integers(0, D_U))
        mag = int(rng.choice([1, 10, 100, 1_000, 10_000, 50_000]))
        delta = mag * int(rng.choice([-1, 1]))
        leaf = next(lf for lf in c["step_leaves"] if int(lf["t"]) == tt)
        u = list(leaf["u"])
        u[k] = int(u[k]) + delta
        leaf["u"] = u
        d["commitment"] = c
        info.update(tampered_step=tt, action=k, delta_milli=delta)
        return PlanPackage.from_dict(d), info
    if kind == "wrong_root":
        u2 = seg.bundle.u.copy()
        a = int(rng.integers(t, T))
        w = int(rng.integers(1, 9))
        delta = float(rng.uniform(5.0, 40.0)) * float(rng.choice([-1, 1]))
        cap = spec.chillers.count * spec.chillers.capacity_kw_th
        u2[a:a + w, A["q_ch_kw"]] = np.clip(u2[a:a + w, A["q_ch_kw"]] + delta, 0.0, cap)
        b2, _ = _alt_rollout(env, rec, seg, u2)
        other = env.auth.prepare(b2, day=rec.day, valid_from=int(fresh.approval["valid_from"]),
                                 valid_to=int(fresh.approval["valid_to"]), revision=fresh.revision)
        info.update(changed_from=a, width=w, delta_kw=delta)
        return replace(other, signature=fresh.signature), info
    if kind == "replayed_closed_plan":
        cands = [sg.package for r in records for sg in r.segments
                 if (r.idx < rec.idx) or (r.idx == rec.idx and sg.start <= s)]
        cands = cands[-12:]  # recent closed honest plans (same day or the days before)
        pkg = cands[int(rng.integers(0, len(cands)))]
        st = int(env.ledger.plan_status(pkg.plan_id))
        info.update(replayed_plan=pkg.plan_id, replayed_date=pkg.date,
                    replayed_start=pkg.start_step, status_before=st)
        return pkg, info
    if kind == "revoked_plan":
        pkg = authorise(env, seg.bundle, date, s, rec.day)
        env.ledger.revoke(pkg.plan_id, "x4 revoked", sender=str(rng.choice(["committer", "approver0"])))
        return pkg, info
    if kind == "revoked_mid_execution":
        env.ledger.revoke(fresh.plan_id, "x4 operator revoke", sender="approver0")
        return None, info
    if kind == "expired_window":
        now = step_ts(spec, date, t) + 30
        vf = step_ts(spec, date, s) - 3600
        vt = int(rng.integers(vf + 60, now + 1))
        pkg = authorise(env, seg.bundle, date, s, rec.day, valid_from=vf, valid_to=vt)
        info.update(valid_to_minus_now_s=vt - now)
        return pkg, info
    if kind == "swapped_model_hash":
        other = text_digest(f"x4.other_model.{int(rng.integers(0, 2**31))}")
        d = fresh.to_dict()
        c = copy.deepcopy(d["commitment"])
        leaf = next(m for m in c["meta_leaves"] if m["key"] == "MODEL")
        leaf["value"] = "0x" + other
        d["commitment"] = c
        if rng.random() < 0.5:  # also swap the approval's modelHash
            d["approval"] = dict(d["approval"], model_hash="0x" + other)
            info["approval_swapped"] = True
        else:
            info["approval_swapped"] = False
        return PlanPackage.from_dict(d), info
    if kind == "forged_report":
        rep = fresh.report_dict()
        choice = str(rng.choice(["total_cost_inr", "max_margin", "feasible", "min_slack"]))
        if choice == "feasible":
            rep["feasible"] = not bool(rep.get("feasible", True))
        elif choice == "max_margin":
            rep["max_margin"] = float(rep.get("max_margin", 0.0)) - float(rng.uniform(0.01, 1.0))
        else:
            rep[choice] = float(rep.get(choice, 1.0)) * float(rng.uniform(0.3, 0.95))
        info["forged_field"] = choice
        return replace(fresh, report=canonical_json(rep)), info
    if kind == "infeasible_report":
        u2 = seg.bundle.u.copy()
        mode = str(rng.choice(["chillers_off", "battery_overcharge", "machines_off"]))
        lo = max(t, s)
        if mode == "chillers_off":
            u2[lo:, A["q_ch_kw"]] = 0.0
        elif mode == "battery_overcharge":
            u2[lo:, A["p_bat_kw"]] = spec.battery.p_max_kw
        else:
            for name in ("run_m1", "run_m2", "run_m3"):
                u2[lo:, A[name]] = 0.0
        b2, res = _alt_rollout(env, rec, seg, u2)
        if b2.report.get("feasible"):  # escalate: everything at once
            u2[lo:, A["q_ch_kw"]] = 0.0
            u2[lo:, A["p_bat_kw"]] = spec.battery.p_max_kw
            for name in ("run_m1", "run_m2", "run_m3"):
                u2[lo:, A[name]] = 0.0
            mode += "+all"
            b2, res = _alt_rollout(env, rec, seg, u2)
        info.update(mode=mode, report_feasible=bool(b2.report.get("feasible")),
                    report_max_margin=float(b2.report.get("max_margin", float("nan"))))
        pkg = authorise(env, b2, date, s, rec.day)  # approved by a (careless) human: force
        info["policy"] = pkg.decision.status
        return pkg, info
    if kind == "wrong_signer":
        who = str(rng.choice(["outsider", "approver1"]))
        dom = env.ledger.eip712_domain()
        sig = sign_approval(env.ledger.accounts[who], fresh.plan_approval(),
                            chain_id=dom["chainId"], verifying_contract=dom["verifyingContract"])
        info["signer"] = who
        return replace(fresh, signature="0x" + bytes(sig).hex()), info
    if kind == "out_of_bounds_lying_report":
        u2 = seg.bundle.u.copy()
        tt = int(rng.integers(t, T))
        which = str(rng.choice(["q_ch_kw", "t_chws_c", "p_bat_kw", "run_m1", "run_m2", "run_m3"]))
        ch, bat = spec.chillers, spec.battery
        frac = float(rng.uniform(0.02, 0.5))
        if which == "q_ch_kw":
            u2[tt, A[which]] = ch.total_capacity_kw_th * (1 + frac)
        elif which == "t_chws_c":
            u2[tt, A[which]] = (ch.t_chws_min_c - 3 * frac) if rng.random() < 0.5 \
                else (ch.t_chws_max_c + 3 * frac)
        elif which == "p_bat_kw":
            u2[tt, A[which]] = bat.p_max_kw * (1 + frac) * float(rng.choice([-1, 1]))
        else:
            u2[tt, A[which]] = 1.0 + frac
        b2, _ = _alt_rollout(env, rec, seg, u2)
        honest_feasible = bool(b2.report.get("feasible"))
        lying = dict(b2.report)
        # a consistent lie: every feasibility field of the report claims the plan is fine
        lying.update(feasible=True, max_margin=-0.05, min_slack=0.05, n_violations=0,
                     first_violation=None)
        if "max_action_bound_margin" in lying:
            lying["max_action_bound_margin"] = -0.01
        if "action_bounds_ok" in lying:
            lying["action_bounds_ok"] = True
        for key in ("violations", "violated"):
            if key in lying:
                lying[key] = [] if isinstance(lying[key], list) else {}
        b2 = replace(b2, report=lying)
        pkg = authorise(env, b2, date, s, rec.day)  # signed and committed: the report "says" feasible
        info.update(step=tt, action=which, value=float(u2[tt, A[which]]),
                    twin_said_feasible=honest_feasible)
        return pkg, info
    if kind == "stale_revision_replay":
        stale = env.pending_stale
        env.pending_stale = None
        info.update(stale_revision=stale.revision, loaded_revision=fresh.revision,
                    stale_status=int(env.ledger.plan_status(stale.plan_id)))
        return stale, info
    if kind == "other_day_replay":
        others = [r for r in records if r.idx != rec.idx]
        o = others[int(rng.integers(0, len(others)))]
        oseg = o.segments[int(rng.integers(0, len(o.segments)))]
        lo = min(step_ts(spec, o.date, oseg.start), step_ts(spec, date, t)) - 3600
        hi = max(day_start_ts(spec, o.date), day_start_ts(spec, date)) + 2 * 86_400
        pkg = authorise(env, oseg.bundle, o.date, oseg.start, o.day, valid_from=lo, valid_to=hi)
        info.update(other_date=o.date, other_start=oseg.start, days_offset=o.idx - rec.idx)
        return pkg, info
    if kind == "forged_report_signed":
        # a compromised / erroneous planner: an infeasible but in-bounds plan with a fabricated
        # feasible report, properly signed by the real approver and committed
        u2 = seg.bundle.u.copy()
        lo = max(t, s)
        mode = str(rng.choice(["chillers_off", "random_sample"]))
        if mode == "chillers_off":
            u2[lo:, A["q_ch_kw"]] = 0.0
        else:  # stand-in for a raw generator sample: uniform within the hard bounds
            from veritwin.data.telemetry import action_bounds

            for name, (blo, bhi) in action_bounds(spec).items():
                u2[lo:, A[name]] = rng.uniform(blo, bhi, size=T - lo)
        b2, _ = _alt_rollout(env, rec, seg, u2)
        if b2.report.get("feasible"):
            u2[lo:, A["q_ch_kw"]] = 0.0
            u2[lo:, A["p_bat_kw"]] = spec.battery.p_max_kw
            mode += "+escalated"
            b2, _ = _alt_rollout(env, rec, seg, u2)
        true_mm = float(b2.report.get("max_margin", float("nan")))
        info.update(mode=mode, twin_feasible=bool(b2.report.get("feasible")),
                    true_max_margin=true_mm)
        lying = dict(b2.report)
        lying.update(feasible=True, max_margin=-0.05, min_slack=0.05, n_violations=0,
                     first_violation=None)
        if "max_action_bound_margin" in lying:
            lying["max_action_bound_margin"] = min(float(lying["max_action_bound_margin"]), -0.01)
        if "action_bounds_ok" in lying:
            lying["action_bounds_ok"] = True
        for key in ("violations", "violated"):
            if key in lying:
                lying[key] = [] if isinstance(lying[key], list) else {}
        b2 = replace(b2, report=lying)
        pkg = authorise(env, b2, date, s, rec.day)
        return pkg, info
    raise ValueError(kind)


def run_trial(env: Env, kind: str, trial: int, rng: np.random.Generator,
              records: list[DayRecord], *, post_steps: int) -> tuple[dict, dict]:
    spec, T = env.spec, env.spec.time.horizon_steps
    rec = records[int(rng.integers(0, len(records)))]
    segs = rec.segments
    if kind == "replayed_closed_plan" and rec.idx == 0:
        segs = [sg for sg in segs if sg.start > 0]  # need an earlier closed plan
    seg = segs[int(rng.integers(0, len(segs)))]
    s = seg.start
    t = int(rng.integers(s, min(s + REPLAN_EVERY_STEPS, T)))
    # replay the plant to the start of the segment with the honest setpoints
    plant = PythonPlant(spec)
    plant.reset(rec.day, seed=rec.seed, tes_soc=rec.tes0, bat_soc=rec.bat0)
    replay_dev = 0.0
    for k in range(s):
        m = plant.step(rec.dispatched[k])
        replay_dev = max(replay_dev, abs(m.p_grid_kw - rec.p_grid[k]))
    gate = env.gate(seg.safe_full)
    if kind == "stale_revision_replay":  # an older revision, authorised and never loaded
        env.pending_stale = authorise(env, seg.bundle, rec.date, s, rec.day)
    fresh = authorise(env, seg.bundle, rec.date, s, rec.day)
    d0 = gate.load(fresh, step_ts(spec, rec.date, s) + 30)
    honest_load = {"date": rec.date, "start_step": s, "plan_id": fresh.plan_id,
                   "load_ok": d0.ok, "reason": d0.reason,
                   "report_feasible": bool(seg.bundle.report.get("feasible")),
                   "report_max_margin": float(seg.bundle.report.get("max_margin", float("nan"))),
                   "policy": fresh.decision.status,
                   "policy_reasons": ";".join(fresh.decision.reasons), "plan_s": float("nan"),
                   "gate_load_s": sum(d0.timings_s.values()), "phase": f"trial_{kind}"}
    pre_plan = 0
    for k in range(s, t):
        u = gate.dispatch(k, step_ts(spec, rec.date, k) + 60)
        pre_plan += int(gate.log[-1].source == "plan")
        plant.step(u)
    att, info = make_attack(env, kind, rng, rec, seg, fresh, t, records)
    now = step_ts(spec, rec.date, t) + 30
    if att is not None:
        dec = gate.load(att, now)
        load_refused, reason, reasons = (not dec.ok), dec.reason, list(dec.reasons)
    else:
        load_refused, reason, reasons = None, "", []
    safe = gate.safe_schedule
    n_post = 0
    n_safe = 0
    n_match = 0
    first_dispatch_reason = None
    applied_dev = 0.0
    for k in range(t, min(t + post_steps, T)):
        u = gate.dispatch(k, step_ts(spec, rec.date, k) + 60)
        ev = gate.log[-1]
        if first_dispatch_reason is None:
            first_dispatch_reason = ev.reason
        n_post += 1
        n_safe += int(ev.source == "safe")
        n_match += int(np.array_equal(u, safe[k]))
        m = plant.step(u)
        applied_dev = max(applied_dev, float(np.max(np.abs(np.asarray(m.applied) - u))))
    if kind == "revoked_mid_execution":
        reason = str(first_dispatch_reason)
        reasons = [reason]
        detected_gate = reason != G.OK
    else:
        detected_gate = bool(load_refused)
    fell_back = n_post > 0 and n_safe == n_post and n_match == n_post
    alarm = any(a.reason == reason for a in gate.alarms) if reason else False
    row = {
        "attack": kind, "trial": trial, "date": rec.date, "segment_start": s,
        "inject_step": t, "honest_load_ok": d0.ok, "pre_injection_plan_steps": pre_plan,
        "pre_injection_steps": t - s, "detected_by_gate": detected_gate,
        "reason": reason, "all_reasons": "|".join(reasons),
        "reason_as_expected": reason in EXPECTED[kind], "alarm_raised": alarm,
        "post_steps": n_post, "post_steps_safe": n_safe, "post_steps_equal_safe_row": n_match,
        "plant_fell_back_to_safe": fell_back, "detected": detected_gate and fell_back,
        "plant_replay_max_dev_kw": replay_dev, "plant_applied_minus_dispatched_max": applied_dev,
        "details": json.dumps(info, sort_keys=True, default=str),
    }
    return row, honest_load


# ---- outputs ------------------------------------------------------------------------------------


def plot(attacks: pd.DataFrame, honest: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=150)
    y = np.arange(len(attacks))
    rate = attacks["detection_rate"].to_numpy()
    lo = rate - attacks["ci95_lo"].to_numpy()
    hi = attacks["ci95_hi"].to_numpy() - rate
    ax.barh(y, rate, color="#3b6ea5", height=0.6)
    ax.errorbar(rate, y, xerr=[lo, hi], fmt="none", ecolor="#222", capsize=3, lw=1)
    labels = [f"{a}  (n={n})" for a, n in zip(attacks["attack"], attacks["trials"])]
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("detection rate (load refused and plant on safe schedule), 95 % Wilson CI")
    fb = honest["false_block_rate"]
    ax.set_title(f"X4 gate security. Honest false-block rate {fb * 100:.2f} % of "
                 f"{honest['steps']} steps (CI {honest['ci95_hi'] * 100:.2f} % upper)",
                 fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


class CachedPlanner:
    """Wraps a planner; plans are keyed by (date, start_step) and can be saved/loaded (npz) so a
    second process replays the identical honest days without re-solving the MILP."""

    def __init__(self, inner: Any, path: Path | None) -> None:
        self.inner, self.path = inner, path
        self.cache: dict[str, np.ndarray] = {}
        self.hits = 0
        if path is not None and path.exists():
            with np.load(path) as z:
                self.cache = {k: z[k] for k in z.files}

    def plan(self, day: DayContext, x0: np.ndarray, start_step: int = 0) -> np.ndarray:
        key = f"{pd.Timestamp(day.date).strftime('%Y-%m-%d')}|{int(start_step)}"
        if key in self.cache:
            self.hits += 1
            return self.cache[key].copy()
        u = np.asarray(self.inner.plan(day, x0, start_step), dtype=np.float64)
        self.cache[key] = u.copy()
        return u

    def save(self) -> None:
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp.npz")
            np.savez(tmp, **self.cache)
            tmp.replace(self.path)


def summarise(out: Path, steps: pd.DataFrame, loads: pd.DataFrame, trials: pd.DataFrame,
              kinds: list[str], meta: dict) -> dict:
    steps.to_csv(out / "x4_honest_steps.csv", index=False)
    loads.to_csv(out / "x4_honest_loads.csv", index=False)
    trials.to_csv(out / "x4_trials.csv", index=False)
    att_rows = []
    for kind in kinds:
        g = trials[trials["attack"] == kind]
        n, k = len(g), int(g["detected"].sum())
        lo, hi = wilson(k, n)
        att_rows.append({
            "attack": kind, "trials": n, "detected": k,
            "detection_rate": k / n if n else float("nan"), "ci95_lo": lo, "ci95_hi": hi,
            "gate_refused": int(g["detected_by_gate"].sum()),
            "plant_on_safe_schedule": int(g["plant_fell_back_to_safe"].sum()),
            "alarm_raised": int(g["alarm_raised"].sum()),
            "reason_codes": json.dumps(g["reason"].value_counts().to_dict(), sort_keys=True),
            "expected_reason": "|".join(EXPECTED[kind]),
            "reason_as_expected": int(g["reason_as_expected"].sum()),
            # trials where the honest plan was loaded before the attack (otherwise the gate was
            # already on the safe schedule and the detection is vacuous)
            "trials_honest_loaded": int(g["honest_load_ok"].astype(bool).sum()),
            "detected_honest_loaded": int((g["detected"].astype(bool)
                                           & g["honest_load_ok"].astype(bool)).sum()),
        })
    attacks = pd.DataFrame(att_rows)
    attacks.to_csv(out / "x4_attacks.csv", index=False)
    n_steps = len(steps)
    n_fb = int((steps["source"] != "plan").sum())
    fb_lo, fb_hi = wilson(n_fb, n_steps)
    hl = loads[loads["phase"] == "honest_loop"]
    tl = loads[loads["phase"] != "honest_loop"]
    hl_feas = hl[hl["report_feasible"]]
    n_ref_all = int((~loads["load_ok"]).sum())
    feas = loads[loads["report_feasible"]]
    honest = {
        "days": int(steps["date"].nunique()), "steps": n_steps, "steps_safe": n_fb,
        "false_block_rate": n_fb / n_steps, "ci95_lo": fb_lo, "ci95_hi": fb_hi,
        "safe_step_reasons": steps.loc[steps["source"] != "plan", "reason"].value_counts().to_dict(),
        "loop_loads": len(hl), "loop_loads_refused": int((~hl["load_ok"]).sum()),
        "loop_load_refusal_reasons": hl.loc[~hl["load_ok"], "reason"].value_counts().to_dict(),
        "loop_reports_infeasible": int((~hl["report_feasible"]).sum()),
        "loop_feasible_loads_refused": int((~hl_feas["load_ok"]).sum()),
        "trial_honest_loads": len(tl),
        "trial_honest_loads_refused": int((~tl["load_ok"]).sum()),
        "trial_honest_refusal_reasons": tl.loc[~tl["load_ok"], "reason"].value_counts().to_dict(),
        "policy_status_counts": loads["policy"].value_counts().to_dict(),
        "all_honest_loads": len(loads), "all_honest_loads_refused": n_ref_all,
        "all_honest_load_refusal_ci95": wilson(n_ref_all, len(loads)),
        "feasible_report_loads": len(feas),
        "feasible_report_loads_refused": int((~feas["load_ok"]).sum()),
        "feasible_report_load_false_block_ci95": wilson(int((~feas["load_ok"]).sum()), len(feas)),
        "planner_mean_s": float(hl["plan_s"].mean()),
        "gate_load_mean_s": float(loads["gate_load_s"].mean()),
    }
    summary = {"experiment": "X4 security", **meta, "honest": honest, "attacks": att_rows,
               "max_plant_replay_dev_kw": float(trials["plant_replay_max_dev_kw"].max())
               if len(trials) else 0.0}
    (out / "x4_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    if len(attacks):
        plot(attacks, honest, out / "x4_detection.png")
    return summary


def merge(parts: list[Path], out: Path) -> dict:
    """Combine the trials of several runs over the SAME honest days (first part's honest data)."""
    out.mkdir(parents=True, exist_ok=True)
    metas = [json.loads((p / "x4_summary.json").read_text()) for p in parts]
    days = {tuple(m["days"]) for m in metas}
    if len(days) != 1:
        raise SystemExit(f"parts ran different days: {days}")
    steps0 = pd.read_csv(parts[0] / "x4_honest_steps.csv")
    for p in parts[1:]:
        st = pd.read_csv(p / "x4_honest_steps.csv")
        if not np.allclose(st["p_grid_kw"].to_numpy(), steps0["p_grid_kw"].to_numpy()) or \
                not (st["source"] == steps0["source"]).all():
            raise SystemExit(f"honest phase of {p} differs from {parts[0]}")
    loads = pd.concat([pd.read_csv(parts[0] / "x4_honest_loads.csv")] + [
        pd.read_csv(p / "x4_honest_loads.csv").query("phase != 'honest_loop'") for p in parts[1:]],
        ignore_index=True)
    trials = pd.concat([pd.read_csv(p / "x4_trials.csv") for p in parts], ignore_index=True)
    kinds = [k for k in ATTACKS if k in set(trials["attack"])]
    meta = {k: v for k, v in metas[0].items() if k not in ("honest", "attacks",
                                                             "max_plant_replay_dev_kw")}
    meta["merged_from"] = [str(p) for p in parts]
    meta["gate_py_sha256_at_start"] = sorted({m.get("gate_py_sha256_at_start", m.get("gate_py_sha256", "?")) for m in metas})
    meta["runtime_s"] = [m["runtime_s"] for m in metas]
    return summarise(out, steps0, loads, trials, kinds, meta)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--start", default="2025-04-01")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--post-steps", type=int, default=16)
    ap.add_argument("--planner", choices=("milp", "rule"), default="milp")
    ap.add_argument("--milp-time", type=float, default=20.0)
    ap.add_argument("--out", default=str(ROOT / "results" / "x4"))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--attacks", default=",".join(ATTACKS),
                    help="comma-separated subset of attacks to run")
    ap.add_argument("--plan-cache", default=None,
                    help="npz of honest plans by (date, start); reused if it exists, else written")
    ap.add_argument("--merge", default=None,
                    help="comma-separated result dirs to merge into --out (no simulation)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if args.merge:
        return merge([Path(p) for p in args.merge.split(",") if p], out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    gate_sha = hashlib.sha256(Path(G.__file__).read_bytes()).hexdigest()  # gate as imported

    def log(msg: str) -> None:
        print(f"[{time.perf_counter() - t_start:7.1f}s] {msg}", flush=True)

    kinds = [k for k in args.attacks.split(",") if k]
    unknown = sorted(set(kinds) - set(ATTACKS))
    if unknown:
        raise SystemExit(f"unknown attacks {unknown}")
    env = make_env(out, args.planner, args.milp_time)
    cached = CachedPlanner(env.planner, Path(args.plan_cache) if args.plan_cache else None)
    env.planner = cached
    days = load_days(env.spec, args.start, args.days)
    log(f"{len(days)} days {days[0][0]}..{days[-1][0]}, planner={args.planner}, "
        f"{len(cached.cache)} cached plans")
    records, step_rows, load_rows, honest_gate = run_honest(env, days, log)
    cached.save()
    log(f"honest phase done ({cached.hits} cached plans used)")
    honest_gate.export_log(out / "x4_honest_gate_log.json")

    rng = np.random.default_rng([args.seed, *[ATTACKS.index(k) for k in kinds]])
    trial_rows: list[dict] = []
    for kind in kinds:
        tk = time.perf_counter()
        for i in range(args.trials):
            row, hl = run_trial(env, kind, i, rng, records, post_steps=args.post_steps)
            trial_rows.append(row)
            load_rows.append(hl)
        n_det = sum(r["detected"] for r in trial_rows if r["attack"] == kind)
        log(f"attack {kind}: {n_det}/{args.trials} detected ({time.perf_counter() - tk:.1f} s)")

    meta = {
        "planner": args.planner, "milp_time_limit_s": args.milp_time,
        "days": [r.date for r in records], "seed": args.seed,
        "trials_per_attack": args.trials, "post_injection_steps": args.post_steps,
        "replan_every_steps": REPLAN_EVERY_STEPS, "attacks_run": kinds,
        "gate_py_sha256_at_start": gate_sha, "chain": "eth-tester (in-process py-evm)",
        "runtime_s": time.perf_counter() - t_start,
    }
    summary = summarise(out, pd.DataFrame(step_rows), pd.DataFrame(load_rows),
                        pd.DataFrame(trial_rows), kinds, meta)
    env.ledger.export_log(out / "x4_ledger_log.json")
    log(f"done: false-block {summary['honest']['steps_safe']}/{summary['honest']['steps']}; "
        f"wrote {out}")
    return summary


if __name__ == "__main__":
    main()
