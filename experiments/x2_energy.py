"""Experiment X2: energy and cost in closed loop, B1 / B2 / B3 / ours on the same days.

All methods run the *same* consecutive days (cached 2025 Open-Meteo weather at the site, scenario
seed ``--seed``, plant noise seed ``seed + day``), chained with ``PythonPlant.reset(carry=True)``
so storage, chiller timers and faults continue across midnight, and every method re-plans every
``--replan-every`` steps (default 16 = 4 h) from the *measured* state.

Methods (``--methods``):

- ``b1``: ``RuleBasedController`` (enhanced rule-based, the safe schedule; battery charged from
  the grid in the night-rebate hours), the X2 reference;
- ``b1_tod``: ``TimeOfDayController`` (plain time-of-day practice), extra context row;
- ``b2``: ``MilpPlanner(use_actual=True)``, perfect information of the day's realised weather,
  PV, base load and space cooling (not of sensor noise or production noise). An UPPER BOUND on
  what a day-ahead planner can achieve, not a deployable method. Re-solved on the same cadence;
- ``b3``: ``GaPlanner`` over the calibrated twin (pop 64 x 60 generations, seeded with the
  rule-based plan, see ``veritwin.baselines.ga``), with a per-day wall-time cap
  (``--ga-day-cap-s``): once a day's GA time exceeds the cap the remaining re-plans of that day
  keep executing the last GA plan (counted as ``ga_capped_replans``);
- ``ours``: ``VeriTwinPlanner`` through ``veritwin.runner.run_closed_loop`` with the ledger on,
  re-planning every 16 steps and on drift (needs ``src/veritwin/runner.py`` and
  ``models/gen_v1.pt``); ``b1_runner``: B1 through the same runner, for consistency.

KPIs per day come from the true (noise-free) plant telemetry with
``scripts/simulate_day.daily_summary`` (the storage-inventory adjusted ``*_adj`` columns are the
ones compared across methods). ``--aggregate`` builds the tables and figures from whatever
method runs exist under ``results/x2/runs/``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", REPO / "scripts", REPO / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import mean_ci, write_json, write_table
from simulate_day import controller_config, daily_summary, inventory_cop, load_weather

from veritwin.context.scenarios import make_days
from veritwin.data.telemetry import TelemetryStore
from veritwin.schema import MACHINE_IDS, DayContext, X
from veritwin.spec import PlantSpec, load_spec

RESULTS = REPO / "results" / "x2"
START_DATE = "2025-04-01"
N_DAYS = 30
SEED = 0
REPLAN_EVERY = 16
PARAMS_PATH = REPO / "params" / "twin_params_v1.json"
METHOD_LABELS = {
    "b1": "B1 enhanced rule-based",
    "b1_runner": "B1 enhanced rule-based (via runner)",
    "b1_tod": "B1' plain time-of-day practice",
    "b2": "B2 MILP, perfect information (upper bound)",
    "b3": "B3 GA over twin (per-day time cap)",
    "ours": "Ours: VeriTwinPlanner + ledger",
}
ORDER = ("b1", "b1_runner", "b1_tod", "b3", "ours", "b2")


# ---- controllers ---------------------------------------------------------------------------------
class TimedController:
    """Wraps a Controller: records the wall time of every plan call and (optionally) caps the
    planning time per day; once the day's budget is spent, later re-plans of that day return the
    tail of the last plan instead of planning again."""

    def __init__(self, inner: Any, day_cap_s: float | None = None) -> None:
        self.inner, self.day_cap_s = inner, day_cap_s
        self._day: DayContext | None = None
        self._used = 0.0
        self._last: tuple[int, np.ndarray] | None = None
        self.calls: list[dict[str, Any]] = []

    def config(self) -> dict[str, Any]:
        cfg = controller_config(self.inner)
        if self.day_cap_s is not None:
            cfg["day_cap_s"] = self.day_cap_s
        return cfg

    def plan(self, day: DayContext, x0: np.ndarray, start_step: int = 0) -> np.ndarray:
        if day is not self._day:
            self._day, self._used, self._last = day, 0.0, None
        if (self.day_cap_s is not None and self._used >= self.day_cap_s
                and self._last is not None):
            s0, u = self._last
            self.calls.append({"date": str(day.date.date()), "start_step": start_step,
                               "wall_s": 0.0, "capped": True})
            return u[start_step - s0:].copy()
        t0 = time.perf_counter()
        u = np.asarray(self.inner.plan(day, x0, start_step), dtype=np.float64)
        dt = time.perf_counter() - t0
        self._used += dt
        self._last = (start_step, u)
        rec: dict[str, Any] = {"date": str(day.date.date()), "start_step": start_step,
                               "wall_s": dt, "capped": False}
        stats = getattr(self.inner, "last_stats", None)
        if isinstance(stats, dict) and "feasible" in stats:
            rec["twin_feasible"] = bool(stats["feasible"])
        res = getattr(self.inner, "last_result", None)
        if res is not None and hasattr(res, "status") and isinstance(res.status, str):
            rec["status"] = res.status
        self.calls.append(rec)
        return u


def make_controller(method: str, spec: PlantSpec, args: argparse.Namespace) -> TimedController:
    import torch

    torch.set_num_threads(1)
    if method == "b1":
        from veritwin.baselines import SAFE_SCHEDULE
        return TimedController(SAFE_SCHEDULE(spec, grid_charge=True))
    if method == "b1_tod":
        from veritwin.baselines import PRACTICE_BASELINE
        return TimedController(PRACTICE_BASELINE(spec, grid_charge=True))
    from veritwin.twin.versioning import load_params
    params = load_params(PARAMS_PATH)
    if method == "b2":
        from veritwin.expert.milp import MilpPlanner
        return TimedController(MilpPlanner(spec, use_actual=True, params=params, threads=1,
                                           time_limit_s=args.milp_time_s))
    if method == "b3":
        from veritwin.baselines.ga import GaPlanner
        from veritwin.twin.model import TwinModel
        return TimedController(GaPlanner(spec, TwinModel(spec, params), seed=args.seed),
                               day_cap_s=args.ga_day_cap_s)
    raise ValueError(f"no direct controller for {method!r}")


# ---- days ----------------------------------------------------------------------------------------
def build_days(spec: PlantSpec, start: str, n_days: int, seed: int) -> list[DayContext]:
    st = pd.Timestamp(start)
    return make_days(spec, st, n_days, seed=seed, weather=load_weather(spec, st, n_days))


# ---- direct closed loop (PythonPlant, same loop as scripts/simulate_day.run) ------------------
def run_direct(spec: PlantSpec, days: list[DayContext], ctrl: TimedController, seed: int,
               replan_every: int, out: Path) -> pd.DataFrame:
    """Closed loop over the days; writes telemetry, diagnostics, plan timings and the daily
    summary under ``out`` after every day (so a partial run is usable)."""
    from veritwin.plant.emulator import PythonPlant

    out.mkdir(parents=True, exist_ok=True)
    plant = PythonPlant(spec)
    starts: list[tuple[float, float]] = []
    truth = TelemetryStore()
    info_rows: list[dict] = []
    day_col: list[int] = []
    summary = pd.DataFrame()
    for d, day in enumerate(days):
        t_day = time.perf_counter()
        plant.reset(day, seed=seed + d, carry=d > 0)
        xt = plant.state_vector(measured=False)
        starts.append((float(xt[X["tes_soc"]]), float(xt[X["bat_soc"]])))
        plan, p0 = None, 0
        for t in range(len(day.frame)):
            if plan is None or (replan_every > 0 and t % replan_every == 0):
                plan, p0 = ctrl.plan(day, plant.state_vector(measured=True), t), t
            plant.step(plan[t - p0])
            truth.append(plant.truth)
            row = dataclasses.asdict(plant.info)
            for key in ("fouling", "run_cmd", "forced_down"):
                for i, v in enumerate(row.pop(key)):
                    row[f"{key}_{i + 1}"] = v
            info_rows.append({"day": d, **row})
            day_col.append(d)
        tr = truth.to_frame()
        tr.insert(0, "day", day_col)
        info = pd.DataFrame(info_rows, index=tr.index)
        summary = daily_summary(spec, days[: d + 1], tr, info, starts)
        calls = pd.DataFrame(ctrl.calls)
        mine = calls[calls["date"] == str(day.date.date())]
        summary.loc[d, "plan_calls"] = int((~mine["capped"]).sum())
        summary.loc[d, "plan_wall_s"] = float(mine["wall_s"].sum())
        summary.loc[d, "capped_replans"] = int(mine["capped"].sum())
        if "twin_feasible" in mine:
            summary.loc[d, "twin_infeasible_plans"] = int((mine["twin_feasible"] == False).sum())
        if "status" in mine:
            summary.loc[d, "solver_nonfeasible"] = int(
                mine["status"].notna().sum() - (mine["status"] == "feasible").sum()
                - (mine["status"] == "optimal").sum())
        # keep the per-day extra columns of earlier days
        if d > 0:
            prev = pd.read_csv(out / "daily_summary.csv")
            for c in ("plan_calls", "plan_wall_s", "capped_replans", "twin_infeasible_plans",
                      "solver_nonfeasible"):
                if c in prev:
                    summary.loc[: d - 1, c] = prev[c].to_numpy()[:d]
        summary.to_csv(out / "daily_summary.csv", index=False)
        calls.to_csv(out / "plan_calls.csv", index=False)
        print(f"[{out.name}] day {d} {day.date.date()} total_inr_adj="
              f"{summary.loc[d, 'total_inr_adj']:.0f} kwh/u={summary.loc[d, 'grid_kwh_per_unit_adj']:.3f}"
              f" quotas={summary.loc[d, 'all_quotas_met']} {time.perf_counter() - t_day:.0f}s",
              flush=True)
    tr.to_parquet(out / "telemetry_true.parquet")
    info.to_parquet(out / "diagnostics.parquet")
    return summary


# ---- ours (and B1) through the closed-loop runner ------------------------------------------------
def run_via_runner(method: str, spec: PlantSpec, days: list[DayContext],
                   args: argparse.Namespace, out: Path) -> pd.DataFrame:
    """Run ``ours`` or ``b1_runner`` through ``veritwin.runner.run_closed_loop``; adapted to the
    runner's API once it exists (see ``_runner_adapter``)."""
    return _runner_adapter(method, spec, days, args, out)


RUNNER_COUNTERS = ("replans_scheduled", "replans_drift", "recalibrations",
                   "recalibrations_accepted", "plans", "plans_fallback", "plans_refused",
                   "plans_pending_skipped", "plans_operator_approved", "steps_dispatched_plan",
                   "steps_dispatched_safe", "drift_events", "day_wall_s")


def _runner_adapter(method: str, spec: PlantSpec, days: list[DayContext],
                    args: argparse.Namespace, out: Path) -> pd.DataFrame:
    """``run_closed_loop`` with the ledger on (in-process chain), re-plan every
    ``replan_every`` steps and on drift, recalibration on drift (runner defaults). KPIs are
    recomputed from the runner's true telemetry with the same ``daily_summary`` as the direct
    runs; the runner's counters (replans, fallbacks, recalibrations, ...) are appended."""
    import inspect

    import torch

    from veritwin.runner import load_twin, run_closed_loop

    torch.set_num_threads(2)
    twin = load_twin(spec, PARAMS_PATH)
    if method == "ours":
        from veritwin.planner import VeriTwinPlanner
        ctrl: Any = VeriTwinPlanner(spec, twin, model_path=REPO / "models" / "gen_v1.pt",
                                    seed=args.seed, device=getattr(args, "device", None))
    else:
        from veritwin.baselines import SAFE_SCHEDULE
        ctrl = SAFE_SCHEDULE(spec, grid_charge=True)
    params = inspect.signature(run_closed_loop).parameters
    use_ledger = method == "ours" or bool(getattr(args, "b1_runner_ledger", False))
    kw: dict[str, Any] = {"ledger": use_ledger, "replan_every": args.replan_every,
                          "drift_replan": True, "recalibrate": True, "seed": args.seed,
                          "out_dir": out / "runner", "twin": twin,
                          "progress": lambda d, r: print(
                              f"[{method}] day {d} total_inr={r.get('total_inr', float('nan')):.0f}"
                              f" quotas={r.get('all_quotas_met')} wall={r.get('day_wall_s', 0):.0f}s"
                              f" fallback={r.get('plans_fallback')} drift={r.get('replans_drift')}",
                              flush=True)}
    kw = {k: v for k, v in kw.items() if k in params}
    res = run_closed_loop(spec, days, ctrl, **kw)
    rdir = Path(getattr(res, "out_dir", out / "runner"))
    tr = pd.read_parquet(rdir / "telemetry_true.parquet")
    info = pd.read_parquet(rdir / "diagnostics.parquet")
    summary = daily_summary(spec, days, tr, info, None)
    rs = res.summary
    for c in RUNNER_COUNTERS:
        if c in rs:
            summary[c] = rs[c].to_numpy()
    plans = pd.DataFrame(res.plans)
    if len(plans):
        plans["plan_s"] = [float(((s or {}).get("timings_s") or {}).get("total", np.nan))
                           for s in plans.get("stats", [None] * len(plans))]
        g = plans.groupby("day")
        summary["plan_calls"] = g.size().reindex(summary["day"]).to_numpy()
        summary["plan_wall_s"] = g["plan_s"].sum().reindex(summary["day"]).to_numpy()
        if "source" in plans:
            summary["plans_from_generator"] = (plans["source"] == "generator").groupby(
                plans["day"]).sum().reindex(summary["day"]).to_numpy()
        if "feasible" in plans:
            summary["twin_infeasible_plans"] = (~plans["feasible"].astype(bool)).groupby(
                plans["day"]).sum().reindex(summary["day"]).to_numpy()
        plans.drop(columns=[c for c in ("stats",) if c in plans]).to_csv(
            out / "plan_calls.csv", index=False)
    summary.to_csv(out / "daily_summary.csv", index=False)
    write_json(out / "runner_meta.json", {"meta": res.meta, "gate_stats": res.gate_stats,
                                          "n_alarms": len(res.alarms),
                                          "controller_config": controller_config(ctrl),
                                          "runner_kwargs": {k: str(v) for k, v in kw.items()
                                                            if k != "twin"}})
    return summary


# ---- aggregation ---------------------------------------------------------------------------------
KPIS: tuple[tuple[str, str], ...] = (
    ("grid_kwh_per_unit_adj", "kWh/unit (grid, storage-adj.)"),
    ("grid_kwh_per_unit", "kWh/unit (grid, raw)"),
    ("grid_kwh_adj", "grid kWh/day (storage-adj.)"),
    ("energy_inr", "energy cost INR/day"),
    ("demand_inr", "demand cost INR/day"),
    ("total_inr", "total cost INR/day (raw)"),
    ("total_inr_adj", "total cost INR/day (storage-adj.)"),
    ("peak_kw", "peak grid kW"),
    ("co2_kg", "CO2 kg/day (raw)"),
    ("units_total", "units produced/day"),
    ("quota_met_frac", "fraction of days all quotas met"),
    ("quota_shortfall_units", "units short of quota at deadline/day"),
    ("unmet_cooling_kwh_th", "unmet cooling kWh_th/day"),
    ("t_chws_excursion_steps", "CHWS-temp excursion steps/day"),
    ("soc_excursion_steps", "tank+battery SOC excursion steps/day"),
    ("grid_limit_excursion_steps", "grid-limit excursion steps/day"),
    ("plant_violation_steps", "plant-side violation steps/day (any)"),
    ("plan_wall_s", "planning wall time s/day"),
)
PAIRED = ("total_inr_adj", "grid_kwh_per_unit_adj", "energy_inr", "demand_inr", "peak_kw",
          "co2_kg", "total_inr")


def load_method(out_root: Path, method: str) -> pd.DataFrame | None:
    p = out_root / "runs" / method / "daily_summary.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df["quota_met_frac"] = df["all_quotas_met"].astype(float)
    df["soc_excursion_steps"] = df["tes_soc_excursion_steps"] + df["bat_soc_excursion_steps"]
    # coarse per-day count; one step can carry several kinds of violation
    df["plant_violation_steps"] = (df["t_chws_excursion_steps"] + df["soc_excursion_steps"]
                                   + df["grid_limit_excursion_steps"])
    df["units_quota"] = sum(df[f"quota_{m}"] for m in MACHINE_IDS)
    df["quota_shortfall_units"] = sum((df[f"quota_{m}"] - df[f"units_at_deadline_{m}"]).clip(
        lower=0.0) for m in MACHINE_IDS)
    return df


def aggregate(out_root: Path) -> dict[str, Any]:
    """Tables over each method's full run, and (``*_common``) over the dates every method ran
    (only those are comparable as plain means; the paired tables always use common dates)."""
    dfs = {m: df for m in ORDER if (df := load_method(out_root, m)) is not None}
    if not dfs:
        raise SystemExit("no method runs found")
    res = _aggregate(dfs, out_root, "")
    common = set.intersection(*(set(df["date"]) for df in dfs.values()))
    if any(len(df) != len(common) for df in dfs.values()) and len(common) >= 2:
        sub = {m: df[df["date"].isin(common)].reset_index(drop=True) for m, df in dfs.items()}
        print(f"\n# common dates only ({len(common)} days)")
        res["common"] = _aggregate(sub, out_root, "_common")
    return res


def _aggregate(dfs: dict[str, pd.DataFrame], out_root: Path, sfx: str) -> dict[str, Any]:
    rows, per_day = [], []
    for m, df in dfs.items():
        row: dict[str, Any] = {"method": m, "label": METHOD_LABELS[m], "days": len(df),
                               "first_date": df["date"].iloc[0], "last_date": df["date"].iloc[-1]}
        for col, _ in KPIS:
            if col in df:
                ci = mean_ci(df[col])
                row[col] = ci["mean"]
                row[f"{col}_ci95"] = ci["half_width"]
        row["units_quota"] = float(df["units_quota"].mean())
        rows.append(row)
        d2 = df.copy()
        d2.insert(0, "method", m)
        per_day.append(d2)
    # paired differences on the common dates
    ref = dfs.get("b1")
    comp_rows = []
    for m, df in dfs.items():
        for base, kind in (("b1", "saving_vs_b1_pct"), ("b2", "gap_to_b2_pct")):
            bdf = dfs.get(base)
            if bdf is None or m == base:
                continue
            j = df.merge(bdf, on="date", suffixes=("", "_base"))
            for col in PAIRED:
                a, b = j[col].to_numpy(float), j[f"{col}_base"].to_numpy(float)
                if kind == "saving_vs_b1_pct":
                    pct = 100.0 * (b - a) / np.abs(b)
                else:
                    pct = 100.0 * (a - b) / np.abs(b)
                ci = mean_ci(pct)
                ci_abs = mean_ci(a - b)
                ratio = 100.0 * (b.sum() - a.sum()) / abs(b.sum()) if kind.startswith("saving") \
                    else 100.0 * (a.sum() - b.sum()) / abs(b.sum())
                comp_rows.append({"method": m, "baseline": base, "kind": kind, "kpi": col,
                                  "n_days": len(j), "mean_pct": ci["mean"],
                                  "ci95_pct": ci["half_width"], "pooled_pct": ratio,
                                  "mean_diff": ci_abs["mean"], "ci95_diff": ci_abs["half_width"]})
    write_table(rows, out_root, f"x2_summary{sfx}")
    write_table(comp_rows, out_root, f"x2_paired{sfx}")
    if not sfx:
        pd.concat(per_day).to_csv(out_root / "x2_per_day.csv", index=False)
        write_json(out_root / "x2_per_day.json", pd.concat(per_day).to_dict(orient="records"))
    plots(dfs, rows, out_root, sfx)
    _ = ref
    print(headline_markdown(rows, comp_rows))
    return {"summary": rows, "paired": comp_rows}


def plots(dfs: dict[str, pd.DataFrame], rows: list[dict[str, Any]], out_root: Path,
          sfx: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7")
    muted, grid = "#52514e", "#e4e3df"
    color = {m: series[i] for i, m in enumerate(ORDER)}

    def style(ax: Any, ylabel: str) -> None:
        ax.set_ylabel(ylabel, color=muted)
        ax.grid(True, axis="y", color=grid)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=muted, labelsize=8)

    panels = (("total_inr_adj", "INR/day (storage-adj.)"), ("grid_kwh_per_unit_adj",
              "kWh/unit (storage-adj.)"), ("peak_kw", "peak grid kW"), ("co2_kg", "kg CO2/day"))
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    names = [r["method"] for r in rows]
    for ax, (col, lab) in zip(axes, panels, strict=True):
        means = [r.get(col, np.nan) for r in rows]
        errs = [r.get(f"{col}_ci95", np.nan) for r in rows]
        ax.bar(range(len(rows)), means, yerr=errs, color=[color[m] for m in names], capsize=3)
        ax.set_xticks(range(len(rows)), names, rotation=30)
        lo = np.nanmin(np.array(means) - np.nan_to_num(errs)) * 0.97
        ax.set_ylim(bottom=max(lo, 0))
        style(ax, lab)
    fig.suptitle("X2 closed loop: mean per day with 95 % t-CI (B2 = perfect-information upper "
                 "bound); y-axes do not start at 0", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out_root / f"x2_kpis{sfx}.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    for m, df in dfs.items():
        ax.plot(pd.to_datetime(df["date"]), df["total_inr_adj"], marker="o", ms=3,
                color=color[m], label=m, linewidth=1.5)
    ax.legend(fontsize=8, frameon=False, ncol=6)
    ax.set_title("Daily total cost (storage-inventory adjusted)", loc="left", fontsize=10)
    style(ax, "INR/day")
    fig.tight_layout()
    fig.savefig(out_root / f"x2_daily_cost{sfx}.png", dpi=120)
    plt.close(fig)


def headline_markdown(rows: list[dict[str, Any]], comp: list[dict[str, Any]]) -> str:
    """Markdown headline table: mean +/- 95 % CI half-width per method."""
    def f(r: dict[str, Any], c: str, nd: int = 0) -> str:
        m, h = r.get(c), r.get(f"{c}_ci95")
        if m is None or not np.isfinite(m):
            return "-"
        return f"{m:,.{nd}f} ± {h:,.{nd}f}" if h is not None and np.isfinite(h) else f"{m:,.{nd}f}"

    def pc(m: str, base: str, kpi: str) -> str:
        for c in comp:
            if c["method"] == m and c["baseline"] == base and c["kpi"] == kpi:
                return f"{c['mean_pct']:+.2f} ± {c['ci95_pct']:.2f}"
        return "-"

    cols = ("method", "days", "kWh/unit adj", "energy INR/d", "demand INR/d", "total INR/d",
            "total adj INR/d", "peak kW", "CO2 kg/d", "units/d (quota)", "quota days",
            "short units/d", "unmet kWh_th/d", "viol. steps/d", "saving vs B1 % (adj cost)",
            "gap to B2 % (adj cost)", "plan s/day")
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        m = r["method"]
        lines.append("| " + " | ".join([
            m, str(r["days"]), f(r, "grid_kwh_per_unit_adj", 3), f(r, "energy_inr"),
            f(r, "demand_inr"), f(r, "total_inr"), f(r, "total_inr_adj"), f(r, "peak_kw", 1),
            f(r, "co2_kg"), f"{r['units_total']:.0f} ({r['units_quota']:.0f})",
            f"{r['quota_met_frac']:.2f}", f(r, "quota_shortfall_units", 2),
            f(r, "unmet_cooling_kwh_th", 2), f(r, "plant_violation_steps", 2),
            pc(m, "b1", "total_inr_adj"), pc(m, "b2", "total_inr_adj"),
            f(r, "plan_wall_s", 0)]) + " |")
    return "\n".join(lines)


# ---- main ----------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--methods", default="b1,b2,b3")
    ap.add_argument("--days", type=int, default=N_DAYS)
    ap.add_argument("--start-date", default=START_DATE)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--replan-every", type=int, default=REPLAN_EVERY)
    ap.add_argument("--milp-time-s", type=float, default=20.0)
    ap.add_argument("--ga-day-cap-s", type=float, default=180.0)
    ap.add_argument("--b1-runner-ledger", action="store_true",
                    help="run b1_runner with the ledger on (default off: same control path, "
                         "no chain overhead)")
    ap.add_argument("--device", default=None, help="generator device for ours (cpu|mps)")
    ap.add_argument("--out", default=str(RESULTS))
    ap.add_argument("--aggregate", action="store_true", help="only build tables and figures")
    ap.add_argument("--no-aggregate", action="store_true")
    args = ap.parse_args(argv)
    out_root = Path(args.out)
    if not args.aggregate:
        spec = load_spec()
        days = build_days(spec, args.start_date, args.days, args.seed)
        for method in [m.strip() for m in args.methods.split(",") if m.strip()]:
            out = out_root / "runs" / method
            t0 = time.perf_counter()
            meta: dict[str, Any] = {
                "method": method, "label": METHOD_LABELS[method], "start_date": args.start_date,
                "days": args.days, "seed": args.seed, "plant_seed": "seed + day index",
                "replan_every": args.replan_every, "weather": "openmeteo 2025 (cached)",
                "plant": "PythonPlant", "inventory_cop": inventory_cop(spec),
                "params": str(PARAMS_PATH.relative_to(REPO)), "status": "running"}
            out.mkdir(parents=True, exist_ok=True)
            write_json(out / "run.json", meta)
            if method in ("ours", "b1_runner"):
                run_via_runner(method, spec, days, args, out)
            else:
                ctrl = make_controller(method, spec, args)
                meta["controller_config"] = ctrl.config()
                if method == "b2":
                    meta["milp_time_limit_s"] = args.milp_time_s
                run_direct(spec, days, ctrl, args.seed, args.replan_every, out)
            meta.update(status="done", wall_s=time.perf_counter() - t0)
            write_json(out / "run.json", meta)
    if not args.no_aggregate:
        res = aggregate(out_root)
        print(json.dumps([{k: (round(v, 3) if isinstance(v, float) else v)
                           for k, v in r.items() if not k.endswith("_ci95")}
                          for r in res["summary"]], indent=1))
    return out_root


if __name__ == "__main__":
    main()
