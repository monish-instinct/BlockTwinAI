"""X6 ablations: which parts of VeriTwin carry the result.

Four ablations, each against the full method on the same inputs and seeds:

(a) ``attr_random``   attribution randomised: `BoundedRepair(method="random")`, i.e. the repair
                      mask is a random set of (step, action) entries built by the same rule
                      (same rho, same budget B) at steps start..t*, instead of the gradient
                      attribution. Everything else (QP step, rounds, delta) is unchanged.
(b) ``suffix_off``    suffix reuse off: `BoundedRepair(suffix_reuse=False)`; every re-simulation
                      and Jacobian pass runs the whole remaining day from ``start``.
(c) ``recal_off``     recalibration off in short closed-loop runs with a chiller-fouling fault
                      (`veritwin.runner.run_closed_loop(..., recalibrate=False)` vs True).
(d) ``report_check_off`` the execution gate without its report checks (no report hash check,
                      no feasibility/margin check), built by subclassing `ExecutionGate` here
                      (gate.py is not modified). Bad packages (infeasible plans, forged or
                      missing reports) are built with the real ledger encoding, signed with the
                      dev approver key and committed on the in-process chain; the table shows
                      which ones each gate lets through.

(a), (b) and (e) ``proj_off`` (GenerativeProposer(project=False), then full repair) use X1's
mismatch arm through experiments/x1_repair.py: 20 of X1's evaluation dates, start steps 0/32/64,
N = 32 candidates per (date, start), the same candidates for every method, rated and repaired in
a twin with plant mismatch. ``--perturb`` adds a localised q_ch defect per candidate (stressed
supplementary setting). QP-mode repair with the design defaults (K, rho, B, delta, eps).

Usage::

    uv run python experiments/x6_ablations.py --parts ab,d --days 20
    uv run python experiments/x6_ablations.py --parts c --cl-days 5
    uv run python experiments/x6_ablations.py --tiny --days 2 --out /tmp/x6   # debug, untrained
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import mean_ci, write_json, write_table

DATASET = ROOT / "data" / "expert" / "dataset_v1.npz"
MODEL = ROOT / "models" / "gen_v1.pt"
TWIN_PARAMS = ROOT / "params" / "twin_params_v1.json"
OUT = ROOT / "results" / "x6"
START_STEPS = (0, 32, 64)
N_CAND = 32
SEED = 6
REPAIR_METHODS = ("full", "attr_random", "suffix_off", "proj_off")


# ---- shared loading ----------------------------------------------------------------------------
def load_twin(spec: Any) -> Any:
    from veritwin.twin.model import TwinModel
    from veritwin.twin.params import TwinParams
    from veritwin.twin.versioning import load_params

    params = load_params(TWIN_PARAMS) if TWIN_PARAMS.exists() else TwinParams.from_spec(spec)
    return TwinModel(spec, params)


def tiny_diffusion(seed: int = 0) -> Any:
    """Untrained tiny diffusion model (debug runs only)."""
    import torch

    from veritwin.gen.denoiser import DenoiserConfig, TrajectoryDenoiser
    from veritwin.gen.diffusion import Diffusion

    torch.manual_seed(seed)
    cfg = DenoiserConfig(base_channels=16, channel_mults=(1, 2), res_per_level=1, emb_dim=32,
                         attn_heads=0)
    return Diffusion(TrajectoryDenoiser(cfg), n_train_steps=20)


def make_proposer(spec: Any, model: str, device: str = "cpu") -> Any:
    from veritwin.gen.planner import GenerativeProposer

    return GenerativeProposer(spec, model_path=model, device=device)



# ---- (a)/(b) repair ablations ------------------------------------------------------------------
_W: dict[str, Any] = {}
X1_SEED = 2026      # experiments/x1_repair.py DEFAULT_SEED
X1_DAYS = 40        # X1 evaluation-day count; X6 uses every other one of those dates


def _init_worker(model: str, n: int, threads: int, device: str = "mps",
                 perturb: float = 0.0) -> None:
    """X1's worker initialisation (spec, Open-Meteo weather, calibrated twin, generator)."""
    from experiments import x1_repair as X1

    X1.init_worker(X1.Settings(model=str(model), n=n, seed=X1_SEED, device=device,
                               methods=("qp",), arm="mismatch", project=True), threads)
    _W.update(X1._W)
    _W["perturb"] = float(perturb)


def make_repairer(kind: str, twin: Any, spec: Any, seed: int) -> Any:
    from veritwin.repair import BoundedRepair

    if kind in ("full", "proj_off"):  # identical to X1's "qp" method
        return BoundedRepair(twin, spec, mode="qp", seed=seed)
    if kind == "attr_random":
        return BoundedRepair(twin, spec, mode="qp", seed=seed, method="random")
    if kind == "suffix_off":
        return BoundedRepair(twin, spec, mode="qp", seed=seed, suffix_reuse=False)
    raise ValueError(kind)


def run_instance(date: str, day_idx: int, start: int) -> list[dict[str, Any]]:
    """X1 instance (same day, x0, executed history, candidates and seeds as X1) through the
    full method and the (a)/(b) ablations; one dict per method."""
    from experiments import x1_repair as X1
    from veritwin.select import select_plan

    spec, twin, prop, st = _W["spec"], _W["twin"], _W["proposer"], _W["settings"]
    n, s = st.n, int(start)
    inst = X1.build_instance(date, day_idx, s, st.seed, "mismatch")
    twin = inst["twin"]  # X1 mismatch arm: plant-vs-twin mismatch drawn per (day, start)
    day, ctx, x_s, u_hist = inst["day"], inst["ctx"], inst["x_s"], inst["u_hist"]
    iseed = X1._seed(st.seed, day_idx, 1000 + s)
    t0 = time.perf_counter()
    U = np.asarray(prop.propose(day, x_s, n, start_step=s,
                                executed=u_hist if s > 0 else None, seed=iseed), dtype=np.float64)
    if s > 0:
        U[:, :s] = u_hist[:s]
    gen_s = time.perf_counter() - t0
    n_feas_unpert = int(twin.predict(U, None, ctx, day, start=s, x_start=x_s).feasible().sum())
    sigma = float(_W.get("perturb", 0.0))
    if sigma > 0:  # stressed setting: one localised defect per candidate (see README)
        from veritwin.repair.attribution import action_ranges
        from veritwin.schema import A

        rng_n = np.random.default_rng(X1._seed(st.seed, day_idx, 7000 + s))
        lo, hi = twin.constraints_for(day, U.shape[1]).action_bounds()
        rngs = action_ranges(spec)
        T = U.shape[1]
        for j in range(n):  # q_ch shifted by +-sigma x range over 4 consecutive steps
            t0j = int(rng_n.integers(s, T - 4))
            a = A["q_ch_kw"]
            U[j, t0j:t0j + 4, a] += rng_n.choice((-1.0, 1.0)) * sigma * rngs[a]
        U = np.clip(U, np.asarray(lo)[None], np.asarray(hi)[None])
    t0 = time.perf_counter()
    rb = twin.predict(U, None, ctx, day, start=s, x_start=x_s)
    shared_wall = gen_s + time.perf_counter() - t0
    # (e) projection off: the same draw (same seed) without the structural projection
    t0 = time.perf_counter()
    U_raw = np.asarray(prop.propose(day, x_s, n, start_step=s,
                                    executed=u_hist if s > 0 else None, seed=iseed,
                                    project=False), dtype=np.float64)
    if s > 0:
        U_raw[:, :s] = u_hist[:s]
    raw_gen_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    rb_raw = twin.predict(U_raw, None, ctx, day, start=s, x_start=x_s)
    raw_wall = raw_gen_s + time.perf_counter() - t0
    sets = {"proj": (U, rb, shared_wall), "raw": (U_raw, rb_raw, raw_wall)}
    k0 = (day_idx + s) % len(REPAIR_METHODS)  # rotate the method order across instances
    out = []
    for kind in REPAIR_METHODS[k0:] + REPAIR_METHODS[:k0]:
        if kind == "proj_off" and sigma > 0:
            continue  # the stressed setting only perturbs projected candidates
        Uk, rk, shared_wall = sets["raw" if kind == "proj_off" else "proj"]
        shared_evals = int(rk.step_evals)
        feas0 = rk.feasible().cpu().numpy().astype(bool)
        singles = [rk.select(i) for i in range(n)]
        inf_idx = np.flatnonzero(~feas0)
        rep = make_repairer(kind, twin, spec, iseed)
        results = list(singles)
        evals, wall, cpu, n_rep, rounds = 0, 0.0, 0.0, 0, []
        for j in inf_idx:
            c0 = time.process_time()
            o = rep.repair(Uk[j], day, x_s, ctx, s, singles[j], seed=int(j))
            cpu += time.process_time() - c0
            evals += int(o.step_evals)
            wall += float(o.wall_time_s)
            rounds.append(o.rounds_used)
            results[j] = o.result
            n_rep += int(o.feasible)
        sel = select_plan(results, objective="cost")
        n_feas = int(feas0.sum()) + n_rep
        n_inf = int(inf_idx.size)
        tot_evals, tot_wall = shared_evals + evals, shared_wall + wall
        out.append({
            "method": kind, "date": date, "day_idx": day_idx, "start": s, "n": n,
            "model_hash": prop.model_hash, "perturb_sigma": sigma,
            "mismatch": json.dumps(inst["mismatch"]),
            "n_feasible_unperturbed": n_feas_unpert,
            "n_feasible_initial": int(feas0.sum()), "n_infeasible_initial": n_inf,
            "n_repaired": n_rep, "repair_success": n_rep / n_inf if n_inf else float("nan"),
            "n_feasible": n_feas, "feasible_yield": n_feas / n,
            "shared_step_evals": shared_evals, "repair_step_evals": evals,
            "total_step_evals": tot_evals,
            "step_evals_per_feasible": tot_evals / n_feas if n_feas else float("nan"),
            "repair_step_evals_per_repaired": evals / n_rep if n_rep else float("nan"),
            "repair_wall_s": wall, "repair_cpu_s": cpu,
            "repair_cpu_s_per_repaired": cpu / n_rep if n_rep else float("nan"),
            "shared_wall_s": shared_wall, "total_wall_s": tot_wall,
            "wall_s_per_feasible": tot_wall / n_feas if n_feas else float("nan"),
            "mean_rounds": float(np.mean(rounds)) if rounds else 0.0,
            "best_cost_inr": (float(sel.report["selected_total_cost_inr"])
                              if sel.index is not None else float("nan")),
        })
    return out


def _safe_instance(args: tuple[str, int, int]) -> list[dict[str, Any]]:
    try:
        return run_instance(*args)
    except Exception:  # noqa: BLE001
        return [{"error": traceback.format_exc(), "date": args[0], "start": args[2]}]


def ab_dates(model: str, n_days: int) -> list[tuple[str, int]]:
    """(date, X1 day index): every other date of X1's 40 evaluation dates (first n_days)."""
    from experiments import x1_repair as X1
    from veritwin.gen.registry import card_path

    cp = card_path(model)
    card = json.loads(cp.read_text()) if cp.exists() else None
    dates = X1.evaluation_dates(X1_DAYS, X1_SEED, card=card)
    return [(d, i) for i, d in enumerate(dates)][::2][:n_days]


def part_ab(model: str, n_days: int, starts: tuple[int, ...], n: int, workers: int,
            out: Path, log: Any, deadline_min: float = 0.0, device: str = "mps",
            perturb: float = 0.0) -> dict[str, Any]:
    days = ab_dates(model, n_days)
    # start-major order: with a deadline, every day is done at the first start before any
    # day runs at the next one
    tasks = [(d, i, s) for s in starts for d, i in days]
    log(f"[ab] {len(days)} days x {len(starts)} starts = {len(tasks)} instances, N={n}")
    recs: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    t0 = time.time()
    if workers <= 1:
        _init_worker(model, n, 2, device, perturb)
        results_iter = (_safe_instance(t) for t in tasks)
        pool = None
    else:
        import multiprocessing as mp
        from concurrent.futures import as_completed

        pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                   initializer=_init_worker,
                                   initargs=(model, n, 1, device, perturb))
        futs = [pool.submit(_safe_instance, t) for t in tasks]
        results_iter = (f.result() for f in as_completed(futs))
    done = 0
    for res in results_iter:
        done += 1  # noqa: SIM113
        for r in res:
            (errors if "error" in r else recs).append(r)
        log(f"[ab] {done}/{len(tasks)} done ({time.time() - t0:.0f} s); errors {len(errors)}")
        write_table(recs, out, "x6_repair_per_instance")
        if deadline_min > 0 and (time.time() - t0) / 60 > deadline_min and pool is not None:
            log("[ab] deadline reached: cancelling the remaining instances")
            for f in futs:
                f.cancel()
            break
    if pool is not None:
        pool.shutdown(cancel_futures=True)
    summary = summarise_ab(recs)
    write_table(summary["table"], out, "x6_repair_summary")
    write_table(summary["paired"], out, "x6_repair_paired_vs_full")
    if errors:
        write_json(out / "x6_repair_errors.json", errors)
    plot_ab(summary["table"], out)
    return {"days": [d for d, _ in days], "x1_day_idx": [i for _, i in days],
            "starts": list(starts), "n": n, "n_instances_planned": len(tasks),
            "n_instances_done": len({(r["date"], r["start"]) for r in recs}),
            "n_errors": len(errors), "wall_s": time.time() - t0, **summary}


AB_METRICS = ("feasible_yield", "repair_success", "step_evals_per_feasible",
              "repair_step_evals_per_repaired", "wall_s_per_feasible", "repair_wall_s",
              "repair_cpu_s", "repair_cpu_s_per_repaired",
              "best_cost_inr", "mean_rounds")


def summarise_ab(recs: list[dict[str, Any]]) -> dict[str, Any]:
    import pandas as pd

    df = pd.DataFrame(recs)
    table, paired = [], []
    if df.empty:
        return {"table": table, "paired": paired}
    for m in REPAIR_METHODS:
        d = df[df.method == m]
        row: dict[str, Any] = {"method": m, "n_instances": len(d)}
        for k in AB_METRICS:
            ci = mean_ci(d[k])
            row[f"{k}_mean"], row[f"{k}_ci_low"], row[f"{k}_ci_high"] = (
                ci["mean"], ci["ci_low"], ci["ci_high"])
            row[f"{k}_n"] = ci["n"]
        table.append(row)
    full = df[df.method == "full"].set_index(["date", "start"])
    for m in REPAIR_METHODS[1:]:
        d = df[df.method == m].set_index(["date", "start"])
        j = full.join(d, lsuffix="_full", rsuffix="_abl", how="inner")
        for k in AB_METRICS:
            diff = j[f"{k}_abl"] - j[f"{k}_full"]
            ratio = j[f"{k}_abl"] / j[f"{k}_full"]
            ci = mean_ci(diff)
            cr = mean_ci(ratio.replace([np.inf, -np.inf], np.nan))
            paired.append({"ablation": m, "metric": k, "n_pairs": ci["n"],
                           "mean_diff_abl_minus_full": ci["mean"], "ci_low": ci["ci_low"],
                           "ci_high": ci["ci_high"], "mean_ratio_abl_over_full": cr["mean"],
                           "ratio_ci_low": cr["ci_low"], "ratio_ci_high": cr["ci_high"]})
    return {"table": table, "paired": paired}


def plot_ab(table: list[dict[str, Any]], out: Path) -> None:
    if not table:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("feasible_yield", "feasible yield (of N)"),
              ("step_evals_per_feasible", "step evals per feasible plan"),
              ("wall_s_per_feasible", "wall time per feasible plan (s)"),
              ("best_cost_inr", "best feasible plan cost (INR)")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    names = [r["method"] for r in table]
    colors = ["#2f6db3", "#c4682b", "#6b8e23", "#8a5cb8"]
    for ax, (k, title) in zip(axes, panels, strict=True):
        m = np.array([r[f"{k}_mean"] for r in table], dtype=float)
        lo = np.array([r[f"{k}_ci_low"] for r in table], dtype=float)
        hi = np.array([r[f"{k}_ci_high"] for r in table], dtype=float)
        err = np.vstack([np.nan_to_num(m - lo), np.nan_to_num(hi - m)])
        ax.bar(names, m, yerr=err, capsize=4, color=colors[: len(names)])
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
        if k == "best_cost_inr":
            finite = np.concatenate([lo[np.isfinite(lo)], m[np.isfinite(m)]])
            if finite.size:
                ax.set_ylim(finite.min() * 0.98, np.nanmax(np.r_[hi, m]) * 1.01)
    fig.suptitle("X6 (a, b): repair ablations, mean and 95 % t-CI over (day, start) instances",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "x6_repair_ablations.png", dpi=130)
    plt.close(fig)


# ---- (d) gate without its report checks --------------------------------------------------------
def no_report_check_gate_cls() -> type:
    """`ExecutionGate` with checks 9-10 (report present, report hash, report feasible) removed.
    Every other check (chain status, signer, provenance, roots, proofs) is unchanged.
    The twin re-run of the report (check 12, ``verify_report``) is a report check too and is
    switched off as well."""
    from veritwin.gate import ExecutionGate

    class NoReportCheckGate(ExecutionGate):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["verify_report"] = False
            super().__init__(*args, **kwargs)

        def _check_report(self, pkg: Any, commitment: Any, chain_report_hash: bytes,
                          chk: Any) -> dict[str, Any] | None:
            try:
                rep = json.loads(bytes(pkg.report).decode("utf-8")) if pkg.report else {}
            except (UnicodeDecodeError, ValueError):
                rep = {}
            return rep if isinstance(rep, dict) else {}

    return NoReportCheckGate


def forge_report(rep: Any) -> Any:
    """A report claiming feasibility: feasible=True, every margin <= -0.01, no violations."""
    if isinstance(rep, dict):
        out = {}
        for k, v in rep.items():
            if k == "feasible":
                out[k] = True
            elif k in ("max_margin", "max_action_bound_margin") and isinstance(v, int | float):
                out[k] = min(float(v), -0.01)
            elif k in ("n_violating_steps", "n_violations") and isinstance(v, int):
                out[k] = 0
            elif k in ("first_violating_step", "first_violation") :
                out[k] = None
            elif k in ("violations", "violated") and isinstance(v, list):
                out[k] = []
            else:
                out[k] = forge_report(v)
        return out
    if isinstance(rep, list):
        return [forge_report(v) for v in rep]
    return rep


def base_feasible_plan(spec: Any, twin: Any, day: Any, x0: np.ndarray) -> np.ndarray | None:
    """A plan the (calibrated) twin rates feasible: the hand-made test plan, the rule-based
    plan, or the hand-made plan after bounded repair."""
    import torch

    from veritwin.baselines.rule_based import RuleBasedController
    from veritwin.repair import BoundedRepair

    ctx = day.context_array()
    cands = []
    try:
        from tests.twin.plans import feasible_plan

        cands.append(feasible_plan(spec, ctx))
    except Exception:  # noqa: BLE001, S110
        pass
    try:
        cands.append(np.asarray(RuleBasedController(spec).plan(day, x0, 0), dtype=np.float64))
    except Exception:  # noqa: BLE001, S110
        pass
    for u in cands:
        with torch.no_grad():
            r = twin.predict(u[None], x0, ctx, day)
        if bool(r.feasible()[0]):
            return u
    for u in cands:
        o = BoundedRepair(twin, spec, rounds=6, seed=SEED).repair(u, day, x0, ctx, 0)
        if o.feasible:
            return o.u
    return None


def part_d(model: str | None, n_days: int, out: Path, log: Any, tmp: Path) -> dict[str, Any]:
    import torch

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
    from veritwin.planner import planner_view
    from veritwin.schema import A
    from veritwin.spec import load_spec
    from veritwin.twin.model import initial_state

    t_start = time.time()
    spec = load_spec()
    twin = load_twin(spec)
    proposer = make_proposer(spec, model)
    model_hash = proposer.model_hash
    ledger = Ledger.connect("tester")
    ledger.deploy(approvers=("approver0", "approver1"))
    store = ArtifactStore(tmp / "auth_artifacts")
    n_gate = [0]
    auth = Authoriser.for_ledger(ledger, ledger.accounts["approver0"], spec, store=store,
                                 policy=ApprovalPolicy(require_safe_cost=False))
    NoRep = no_report_check_gate_cls()
    T = spec.time.horizon_steps
    dates = [f"2025-{m:02d}-{d:02d}" for m, d in
             [(1, 10), (2, 14), (3, 9), (4, 21), (5, 5), (6, 17), (7, 2), (8, 26), (9, 12),
              (10, 7), (11, 19), (12, 3), (3, 28), (5, 24), (7, 30), (9, 30)]][:n_days]
    recs: list[dict[str, Any]] = []
    rev = [0]

    def package(bundle: Any, date: str, dayv: Any) -> Any:
        rev[0] += 1
        t0 = day_start_ts(spec, date)
        # day=dayv adds the replay section the full gate's report re-run (check 12) needs
        pkg = auth.sign(bundle, valid_from=t0, valid_to=t0 + 86_400, revision=rev[0],
                        force=True, day=dayv)
        commit_package(ledger, pkg)
        return pkg

    for di, date in enumerate(dates):
        day = make_day(spec, date, seed=1000 + di, forecast_noise=False)
        dayv = planner_view(day)  # rounded like the INPUTS snapshot the gate replays
        ctx = dayv.context_array()
        x0 = initial_state(spec)
        base = base_feasible_plan(spec, twin, day, x0)
        safe = np.asarray(_rule_plan(spec, day, x0), dtype=np.float64)

        def bundle_of(u: np.ndarray, report_override: Any = None) -> Any:
            with torch.no_grad():
                r = twin.predict(u[None], x0, ctx, day)  # noqa: B023
            b = CommitBundle.from_rollout(u, r, start_step=0, model_hash=model_hash,
                                          twin_version=twin.version(), date=date,  # noqa: B023
                                          inputs={"x6": True, "date": date})  # noqa: B023
            if report_override is not None:
                b = replace(b, report=report_override(b.report))
            return b, r

        plans: dict[str, np.ndarray] = {}
        if base is not None:
            plans["feasible"] = base
            u = base.copy(); u[:, A["q_ch_kw"]] = 0.0
            plans["chillers_off"] = u
            u = base.copy(); u[:, [A["run_m1"], A["run_m2"], A["run_m3"]]] = 0.0
            plans["no_production"] = u
            u = base.copy(); u[:, A["p_bat_kw"]] = -spec.battery.p_max_kw
            plans["battery_drain"] = u
        cand = proposer.propose(day, x0, 16, seed=SEED + di)
        with torch.no_grad():
            rc = twin.predict(cand, x0, ctx, day)
        bad = np.flatnonzero(~rc.feasible().cpu().numpy())
        if bad.size:
            plans["generated_infeasible"] = cand[int(bad[0])]

        scenarios: list[tuple[str, str, Any]] = []  # (scenario, plan kind, package)
        for kind, u in plans.items():
            b, r = bundle_of(u)
            truly_feasible = bool(r.feasible()[0])
            if kind != "feasible" and truly_feasible:
                continue  # perturbation happened to stay feasible: not a bad plan
            pkg = package(b, date, dayv)
            scenarios.append(("honest_feasible" if kind == "feasible"
                              else "infeasible_committed", kind, pkg))
            if kind == "chillers_off" or (kind == "generated_infeasible" and "chillers_off"
                                          not in plans):
                forged = forge_report(pkg.report_dict())
                scenarios.append(("report_forged_after_commit", kind,
                                  replace(pkg, report=canonical_json(forged))))
                scenarios.append(("report_missing", kind, replace(pkg, report=b"")))
                bf, _ = bundle_of(u, report_override=forge_report)
                scenarios.append(("report_forged_before_commit", kind, package(bf, date, dayv)))
        now = step_ts(spec, date, 0)
        for scen, kind, pkg in scenarios:
            for gname, cls in (("full_gate", ExecutionGate), ("report_check_off", NoRep)):
                n_gate[0] += 1  # each gate gets its own artifact store holding only the
                gstore = ArtifactStore(tmp / f"gate_{n_gate[0]}")  # INPUTS snapshot (replay)
                h_in = pkg.plan_commitment().meta.inputs_hash
                if store.has(h_in):
                    gstore.put_bytes(store.get(h_in))
                g = cls(ledger, gstore, spec,
                        safe_schedule=safe, mark_executing=False, close_superseded=False,
                        twins=[twin])
                dec = g.load(pkg, now)
                disp = np.stack([g.dispatch(t) for t in range(T)])
                n_plan = sum(e.kind == "dispatch" and e.source == "plan" for e in g.log)
                with torch.no_grad():
                    rd = twin.predict(disp[None], x0, ctx, day)
                recs.append({
                    "date": date, "scenario": scen, "plan_kind": kind, "gate": gname,
                    "bad_package": scen != "honest_feasible",
                    "loaded": bool(dec.ok), "reason": dec.reason,
                    "all_reasons": "|".join(dec.reasons),
                    "steps_dispatched_from_plan": int(n_plan),
                    "executed_schedule_twin_feasible": bool(rd.feasible()[0]),
                    "executed_schedule_max_margin": float(rd.max_margin()[0]),
                    "load_check_s": float(sum(dec.timings_s.values())),
                })
        log(f"[d] {date}: {len(scenarios)} packages x 2 gates")
    df_rows = recs
    write_table(df_rows, out, "x6_gate_per_package")
    summ = summarise_d(df_rows)
    write_table(summ, out, "x6_gate_summary")
    plot_d(summ, out)
    return {"n_days": len(dates), "dates": dates, "n_records": len(recs), "table": summ,
            "wall_s": time.time() - t_start, "model_hash": model_hash}


def _rule_plan(spec: Any, day: Any, x0: np.ndarray) -> np.ndarray:
    from veritwin.baselines.rule_based import RuleBasedController

    return RuleBasedController(spec).plan(day, x0, 0)


def summarise_d(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import pandas as pd

    df = pd.DataFrame(recs)
    rows = []
    if df.empty:
        return rows
    for (scen, gname), d in df.groupby(["scenario", "gate"], sort=False):
        ci = mean_ci(d["loaded"].astype(float))
        rows.append({
            "scenario": scen, "gate": gname, "n_packages": len(d),
            "passed": int(d["loaded"].sum()), "pass_rate": ci["mean"],
            "pass_rate_ci_low": ci["ci_low"], "pass_rate_ci_high": ci["ci_high"],
            "plan_steps_reaching_plant": int(d["steps_dispatched_from_plan"].sum()),
            "executed_schedule_infeasible": int((~d["executed_schedule_twin_feasible"]).sum()),
            "refusal_reasons": "; ".join(f"{k}:{v}" for k, v in
                                         d.loc[~d["loaded"], "reason"].value_counts().items()),
            "plan_kinds": "+".join(sorted(set(d["plan_kind"]))),
        })
    return rows


def plot_d(summ: list[dict[str, Any]], out: Path) -> None:
    if not summ:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scen = list(dict.fromkeys(r["scenario"] for r in summ))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.38
    for k, (gname, col) in enumerate((("full_gate", "#2f6db3"), ("report_check_off", "#c4682b"))):
        vals = [next((r["pass_rate"] for r in summ if r["scenario"] == s and r["gate"] == gname),
                     np.nan) for s in scen]
        ax.bar(np.arange(len(scen)) + (k - 0.5) * w, vals, w, label=gname, color=col)
    ax.set_xticks(np.arange(len(scen)))
    ax.set_xticklabels([s.replace("_", "\n") for s in scen], fontsize=8)
    ax.set_ylabel("share of packages loaded")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.set_title("X6 (d): packages the gate lets through, with and without the report check",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "x6_gate_report_check.png", dpi=130)
    plt.close(fig)


# ---- (c) recalibration off in closed loop ------------------------------------------------------
def fouling_days(spec: Any, n_days: int, seed: int) -> list[Any]:
    """`n_days` consecutive synthetic days; chiller 1 fouls from 06:00 of day 0, reaching
    full fouling (spec COP loss) within 2 days, then held (carried across days)."""
    from veritwin.context.scenarios import make_days
    from veritwin.schema import FaultEvent

    ev = FaultEvent(kind="chiller_fouling", target="chiller1", start_step=24,
                    end_step=24 + 2 * spec.time.horizon_steps, magnitude=1.0)
    return make_days(spec, "2025-04-07", n_days, seed=seed, weather="synthetic",
                     forecast_noise=True, faults={0: (ev,)})


def part_c(model: str | None, n_days: int, n_cand: int, out: Path, log: Any,
           variants: tuple[str, ...] = ("full", "recal_off"), device: str = "mps") -> dict[str, Any]:
    from veritwin.spec import load_spec

    try:
        from veritwin.planner import VeriTwinPlanner
        from veritwin.runner import run_closed_loop
    except ImportError as exc:
        log(f"[c] runner/planner not available: {exc}")
        return {"status": "not_run", "reason": f"import failed: {exc}"}
    spec = load_spec()
    results: dict[str, Any] = {}
    daily_rows: list[dict[str, Any]] = []
    for variant, recal in (("full", True), ("recal_off", False)):
        if variant not in variants:
            continue
        twin = load_twin(spec)  # fresh calibrated twin per variant
        proposer = make_proposer(spec, model, device)
        days = fouling_days(spec, n_days, SEED)
        ctrl = VeriTwinPlanner(spec, twin, proposer, n=n_cand, repair_mode="qp", seed=SEED)
        t0 = time.time()
        log(f"[c] {variant}: {n_days} days, recalibrate={recal}, N={n_cand}, ledger=False")

        def progress(d: int, row: Any, _v: str = variant, _t0: float = t0) -> None:
            log(f"[c] {_v} day {d} done ({time.time() - _t0:.0f} s): "
                + ", ".join(f"{k}={row[k]}" for k in ("total_inr", "unmet_cooling_kwh_th",
                                                       "plant_violation_steps",
                                                       "recalibrations", "drift_events")
                            if k in row))

        rr = run_closed_loop(spec, days, ctrl, ledger=False, twin=twin, recalibrate=recal,
                             seed=SEED, out_dir=out / "closed_loop" / variant,
                             progress=progress)
        wall = time.time() - t0
        rows = _daily_rows(rr)
        for r in rows:
            r["variant"] = variant
        daily_rows.extend(rows)
        results[variant] = {"wall_s": wall, "n_days": len(rows)}
        log(f"[c] {variant}: done in {wall:.0f} s")
        write_table(daily_rows, out, f"x6_recal_daily_{variant}")
    # merge with the other variant's rows when it ran in a separate process
    for v in ("full", "recal_off"):
        f = out / f"x6_recal_daily_{v}.json"
        if v not in variants and f.exists():
            daily_rows.extend(json.loads(f.read_text()))
    write_table(daily_rows, out, "x6_recal_daily")
    summ = summarise_c(daily_rows)
    write_table(summ, out, "x6_recal_summary")
    plot_c(daily_rows, out)
    return {"status": "ok", "variants": results, "table": summ,
            "fault": "chiller_fouling chiller1, start day0 06:00, magnitude 1.0 over 2 days"}


def _daily_rows(rr: Any) -> list[dict[str, Any]]:
    """Daily summary rows from a RunResult (list of dicts, DataFrame or attribute)."""
    import pandas as pd

    for name in ("daily", "daily_summary", "summary", "days"):
        v = getattr(rr, name, None)
        if v is None and isinstance(rr, dict):
            v = rr.get(name)
        if v is None:
            continue
        if isinstance(v, pd.DataFrame):
            return v.reset_index(drop=True).to_dict("records")
        if isinstance(v, list) and v and isinstance(v[0], dict):
            return [dict(x) for x in v]
        if isinstance(v, list) and v and hasattr(v[0], "__dict__"):
            return [dict(vars(x)) for x in v]
    raise TypeError(f"cannot find daily summary in {type(rr).__name__}: "
                    f"{[a for a in dir(rr) if not a.startswith('_')]}")


def summarise_c(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import pandas as pd

    df = pd.DataFrame(rows)
    out = []
    if df.empty:
        return out
    num = [c for c in df.columns if c != "variant" and pd.api.types.is_numeric_dtype(df[c])
           and not pd.api.types.is_bool_dtype(df[c])]
    for v, d in df.groupby("variant", sort=False):
        row: dict[str, Any] = {"variant": v, "n_days": len(d)}
        for c in num:
            ci = mean_ci(d[c])
            row[f"{c}_mean"], row[f"{c}_ci_low"], row[f"{c}_ci_high"] = (
                ci["mean"], ci["ci_low"], ci["ci_high"])
        out.append(row)
    return out


def plot_c(rows: list[dict[str, Any]], out: Path) -> None:
    import pandas as pd

    df = pd.DataFrame(rows)
    if df.empty:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    want = [c for c in ("total_inr", "unmet_cooling_kwh_th", "plant_violation_steps",
                        "monitor_out_of_band_frac", "drift_events", "recalibrations_accepted")
            if c in df.columns]
    want = [c for c in want if pd.api.types.is_numeric_dtype(df[c])][:6]
    if not want:
        return
    fig, axes = plt.subplots(1, len(want), figsize=(3.2 * len(want), 3.2), squeeze=False)
    for ax, c in zip(axes[0], want, strict=True):
        for v, d in df.groupby("variant", sort=False):
            ax.plot(np.arange(len(d)), d[c].to_numpy(dtype=float), marker="o", label=v)
        ax.set_title(c, fontsize=9)
        ax.set_xlabel("day")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("X6 (c): recalibration on vs off, chiller fouling from day 0", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "x6_recal_daily.png", dpi=130)
    plt.close(fig)


# ---- main --------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--parts", default="ab,c,d", help="comma list of ab, c, d")
    p.add_argument("--model", default=str(MODEL))
    p.add_argument("--tiny", action="store_true", help="untrained tiny model (debug only)")
    p.add_argument("--days", type=int, default=20, help="held-out days for (a)/(b)")
    p.add_argument("--starts", default=",".join(map(str, START_STEPS)))
    p.add_argument("--n", type=int, default=N_CAND)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--deadline-min", type=float, default=0.0,
                   help="(a)/(b): stop after this many minutes (0 = none)")
    p.add_argument("--device", default="mps", help="generator device for (a)/(b)")
    p.add_argument("--perturb", type=float, default=0.0,
                   help="(a)/(b) stressed setting: q_ch shift (fraction of range) over 4 "
                        "consecutive random steps per candidate")
    p.add_argument("--gate-days", type=int, default=10)
    p.add_argument("--cl-days", type=int, default=5)
    p.add_argument("--cl-n", type=int, default=N_CAND)
    p.add_argument("--cl-variants", default="full,recal_off")
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args(argv)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    model: str = a.model
    if a.tiny:  # debug: an untrained tiny checkpoint, saved like a real one
        from veritwin.gen.registry import save_model

        model = str(out / "_tmp" / "tiny_untrained.pt")
        (out / "_tmp").mkdir(parents=True, exist_ok=True)
        save_model(model, tiny_diffusion(), {"note": "x6 debug, untrained"})
    parts = {s.strip() for s in a.parts.split(",") if s.strip()}
    logf = open(out / "x6_run.log", "a")  # noqa: SIM115

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    import torch

    torch.set_num_threads(2)
    log(f"X6 start parts={sorted(parts)} model={model} args={vars(a)}")
    tag = "_".join(sorted(parts)) + ("" if a.cl_variants == "full,recal_off" or "c" not in parts
                                     else "_" + a.cl_variants.replace(",", "_"))
    meta_p = out / f"x6_results_{tag}.json"
    meta: dict[str, Any] = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    meta.setdefault("parts", {})
    meta["model"] = model
    if Path(model).exists():
        from veritwin.gen.registry import model_hash

        meta["model_sha256"] = model_hash(model)
    meta["seed"] = SEED
    tmp = out / "_tmp"
    tmp.mkdir(exist_ok=True)
    if "d" in parts:
        try:
            meta["parts"]["d_report_check_off"] = part_d(model, a.gate_days, out, log,
                                                         tmp / f"d{os.getpid()}")
        except Exception:  # noqa: BLE001
            meta["parts"]["d_report_check_off"] = {"status": "error",
                                                   "error": traceback.format_exc()}
            log(traceback.format_exc())
        write_json(meta_p, meta)
    if "ab" in parts:
        starts = tuple(int(s) for s in a.starts.split(","))
        try:
            meta["parts"]["ab_repair"] = part_ab(model, a.days, starts, a.n, a.workers, out, log,
                                                 a.deadline_min, a.device, a.perturb)
        except Exception:  # noqa: BLE001
            meta["parts"]["ab_repair"] = {"status": "error", "error": traceback.format_exc()}
            log(traceback.format_exc())
        write_json(meta_p, meta)
    if "c" in parts:
        try:
            meta["parts"]["c_recal_off"] = part_c(model, a.cl_days, a.cl_n, out, log,
                                                  tuple(a.cl_variants.split(",")), a.device)
        except Exception:  # noqa: BLE001
            meta["parts"]["c_recal_off"] = {"status": "error", "error": traceback.format_exc()}
            log(traceback.format_exc())
        write_json(meta_p, meta)
    log("X6 done")
    return meta


if __name__ == "__main__":
    main()
