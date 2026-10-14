"""Experiment X1: repair efficiency (PHASE2_6_DESIGN.md, section EXP).

    uv run python experiments/x1_repair.py --model models/gen_v1.pt            # full run
    uv run python experiments/x1_repair.py --model /tmp/tiny.pt --days 2 --out /tmp/x1  # debug
    uv run python experiments/x1_repair.py --aggregate-only                     # re-tabulate

For every evaluation day (cached 2025 Open-Meteo weather; only calendar dates that never occur
in the generator's training dataset, so no tuning on evaluation days) and every start step in
--starts, one instance is built:

1. start-of-day state x0 drawn like the expert dataset (`expert.dataset.sample_x0`, seeded per
   day); for start s > 0 the executed history u[:s] is the rule-based controller's plan (B1,
   the same for every method) and x_s its twin state at step s (twin on the forecast frame);
2. the generator draws N candidates for steps s..T-1 (one seed per instance), rated once in a
   batched twin rollout from (s, x_s). That shared rating (N x (T - s) step evaluations, plus
   the generation time) is charged to every method;
3. every infeasible candidate goes through each method with ``prefix_result`` = its rating:
   ours `BoundedRepair` mode "qp" and mode "inpaint", B4 `RejectionOnly`, B5 `FullRegeneration`
   (per candidate, ``max_draws = ceil(max(qp, inpaint step_evals of that candidate) / (T - s))``,
   i.e. the same twin step-evaluation budget ours spent; at least 1 draw) and B6
   `GlobalProjection`. Initially feasible candidates are kept unchanged by every method;
4. per method: feasible yield (of N), twin step_evals (shared + method), wall time, step_evals
   and wall time per feasible plan, best plan cost (`select_plan`, objective "cost", over the
   method's N output plans, costs of steps >= s plus the demand charge) and setpoint smoothness
   (mean |u_t - u_{t-1}| / action range over steps >= max(s, 1), averaged over actions) of the
   selected plan.

Raw per-instance JSON goes to <out>/raw/ (re-used on a rerun with the same model hash and
settings); tables (JSON + CSV), figures (PNG) and README.md to <out>/.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

METHODS: tuple[str, ...] = ("qp", "inpaint", "rejection", "regeneration", "global")
LABELS = {"qp": "ours: repair (QP)", "inpaint": "ours: repair (inpaint)",
          "rejection": "B4 rejection only", "regeneration": "B5 full regeneration",
          "global": "B6 global projection"}
OURS = ("qp", "inpaint")
BASELINES_HEADLINE = ("regeneration", "global")
COST_TOL_REL = 1e-3  # "equal or better cost": ours <= baseline * (1 + COST_TOL_REL)
DEFAULT_SEED = 2026
DEFAULT_OUT = ROOT / "results" / "x1"
DEFAULT_MODEL = ROOT / "models" / "gen_v1.pt"
DATASET = ROOT / "data" / "expert" / "dataset_v1.npz"
PARAMS = ROOT / "params" / "twin_params_v1.json"
WEATHER_DIR = ROOT / "data" / "weather"


@dataclass(frozen=True)
class Settings:
    """Everything that changes the numbers (stored in every raw file and the README)."""

    model: str
    n: int = 32
    seed: int = DEFAULT_SEED
    device: str = "cpu"
    params: str = str(PARAMS)
    n_inpaint: int = 8
    regen_batch: int = 8
    methods: tuple[str, ...] = METHODS
    arm: str = "nominal"  # "nominal" | "mismatch" | "raw" (see ARMS)
    project: bool = True  # GenerativeProposer structural projection of samples (gen/projection.py)
    code_hash: str = ""  # sha256 over src/veritwin/{gen,repair,twin}/*.py (see code_hash())

    def key(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["methods"] = list(self.methods)
        d.pop("device")
        return d


def code_hash() -> str:
    """sha256 over the generator, repair and twin source files: a sampler or repair fix
    invalidates cached raw results even when the checkpoint is unchanged."""
    import hashlib

    h = hashlib.sha256()
    for sub in ("gen", "repair", "twin"):
        for f in sorted((ROOT / "src" / "veritwin" / sub).glob("*.py")):
            h.update(f.name.encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def violated(res: Any, i: int = 0, tol: float = 0.0) -> list[str]:
    """Names of the constraints with an active margin > tol for plan i (sorted)."""
    g = res.margins[i].detach().cpu().numpy()
    act = np.ones(g.shape, dtype=bool) if res.active is None else np.asarray(res.active, bool)
    bad = ((g > tol) & act).any(axis=0)
    return sorted(str(res.constraint_names[k]) for k in np.flatnonzero(bad))


# ---- evaluation days --------------------------------------------------------------------------
def training_dates(dataset: Path = DATASET) -> set[str]:
    """Every calendar date that occurs in the expert dataset (train + generator held-out)."""
    with np.load(dataset, allow_pickle=False) as z:
        return {str(d)[:10] for d in z["date"]}


def evaluation_dates(n_days: int, seed: int, dataset: Path = DATASET,
                     card: dict[str, Any] | None = None) -> list[str]:
    """``n_days`` 2025 dates (sorted) that never occur in the generator's training data.

    Excludes every date of the expert dataset and, if the model card lists them, its training
    and held-out dates. Drawn with a fixed seed.
    """
    import pandas as pd

    used = training_dates(dataset) if dataset.exists() else set()
    if card:
        tr = card.get("meta", {}).get("training", {})
        for key in ("heldout_dates", "train_dates", "training_dates"):
            used |= {str(d)[:10] for d in (tr.get(key) or card.get("meta", {}).get(key) or [])}
    all_dates = [d.strftime("%Y-%m-%d") for d in pd.date_range("2025-01-02", "2025-12-30")]
    free = [d for d in all_dates if d not in used]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0xE1]))
    k = min(n_days, len(free))
    return sorted(rng.choice(free, size=k, replace=False).tolist())


# ---- per-worker state ---------------------------------------------------------------------------
_W: dict[str, Any] = {}


def init_worker(settings: Settings, threads: int = 1) -> None:
    """Load spec, weather, twin and generator once per process."""
    import torch

    torch.set_num_threads(int(threads))
    from veritwin.context.weather import fetch_openmeteo
    from veritwin.gen.planner import GenerativeProposer
    from veritwin.spec import load_spec
    from veritwin.twin.model import TwinModel
    from veritwin.twin.versioning import load_params

    spec = load_spec()
    s = spec.site
    weather = fetch_openmeteo(s.latitude, s.longitude, "2025-01-01", "2025-12-31",
                              cache_dir=WEATHER_DIR, step_minutes=spec.time.step_minutes,
                              timezone=s.timezone, allow_network=False)
    twin = TwinModel(spec, load_params(settings.params), dtype=torch.float64)
    twin.eval()
    proposer = GenerativeProposer(spec, settings.model, device=settings.device,
                                  project=settings.project)
    _W.update(spec=spec, weather=weather, twin=twin, proposer=proposer, settings=settings)
    warm_up()


def warm_up() -> None:
    """One untimed QP and global-projection repair on a synthetic-weather day (not an
    evaluation day), so one-off start-up costs (solver set-up, autograd / JIT first calls,
    generator first call) are not charged to the first measured candidate."""
    from veritwin.baselines.rule_based import RuleBasedController
    from veritwin.context.scenarios import make_day
    from veritwin.repair import BoundedRepair, GlobalProjection
    from veritwin.schema import A
    from veritwin.twin.model import initial_state

    spec, twin, prop = _W["spec"], _W["twin"], _W["proposer"]
    day = make_day(spec, "2025-06-01", weather="synthetic", seed=12345)
    x0 = initial_state(spec)
    ctx = day.context_array()
    u = RuleBasedController(spec).plan(day, x0, 0)
    u[64:90, A["q_ch_kw"]] = np.clip(u[64:90, A["q_ch_kw"]] - 200.0, 0.0, None)
    s = 64
    x_s = twin.predict(u, x0, ctx, day).states[0, s].cpu().numpy()
    r = twin.predict(u[None], None, ctx, day, start=s, x_start=x_s)
    for rep in (BoundedRepair(twin, spec, mode="qp"), GlobalProjection(twin, spec, rounds=1)):
        rep.repair(u, day, x_s, ctx, s, r, seed=0)
    prop.propose(day, x_s, 2, start_step=s, executed=u, seed=0)


def _seed(*parts: int) -> int:
    return int(np.random.SeedSequence([int(p) & 0xFFFFFFFF for p in parts])
               .generate_state(1, dtype=np.uint32)[0])


def smoothness(u: np.ndarray, start: int, rng: np.ndarray) -> float:
    """Mean |u_t - u_{t-1}| / range over steps t >= max(start, 1) and all actions (lower =
    smoother); the step from the executed history into the plan counts."""
    lo = max(int(start), 1)
    d = np.abs(np.diff(u[lo - 1:], axis=0)) / rng[None, :]
    return float(d.mean())


# ---- one instance (day, start) --------------------------------------------------------------
MISMATCH_LEVELS: dict[str, dict[str, tuple[float, float]]] = {
    # plant-vs-twin mismatch drawn per (day, start); factors on the nominal values
    "mismatch": {                           # "mild"
        "cop_scale_factor": (0.85, 0.90),   # chiller COP -10 to -15 % (fouling)
        "tes_gain_factor": (1.10, 1.30),    # tank standby gain (UA) +10 to +30 %
        "base_load_factor": (1.05, 1.10),   # base load +5 to +10 %
        "pv_factor": (1.0, 1.0),            # x realised PV
    },
    "strong": {
        "cop_scale_factor": (0.70, 0.75),   # COP -25 to -30 %
        "tes_gain_factor": (1.40, 1.40),    # UA +40 %
        "base_load_factor": (1.15, 1.15),   # base load +15 %
        "pv_factor": (0.70, 0.70),          # realised PV -30 %
    },
}
MISMATCH_RANGES = MISMATCH_LEVELS["mismatch"]
ARMS = ("nominal", "mismatch", "strong", "actual", "raw")


def draw_mismatch(seed: int, day_idx: int, start: int, level: str = "mismatch"
                  ) -> dict[str, Any]:
    rng = np.random.default_rng(_seed(seed, day_idx, 3000 + int(start)))
    mm: dict[str, Any] = {k: float(rng.uniform(*v)) for k, v in MISMATCH_LEVELS[level].items()}
    mm["level"] = level
    mm["pv"] = "realised PV (day.actual) x pv_factor instead of the forecast"
    return mm


def build_instance(date: str, day_idx: int, start: int, seed: int,
                   arm: str = "nominal") -> dict[str, Any]:
    """Day context, x0, executed history (rule-based plan), the state at ``start`` and the
    twin + context the candidates are rated / repaired in.

    Arm "mismatch": the twin's parameters and context differ from the nominal ones the
    generator and its projection used (COP scale, tank standby gain, base load, realised PV;
    `draw_mismatch`); the executed history is simulated in that twin too, so x_s is the state
    the mismatched plant reaches. Other arms: the nominal calibrated twin on the forecast frame.
    """
    import torch

    from veritwin.baselines.rule_based import RuleBasedController
    from veritwin.context.scenarios import make_day
    from veritwin.expert.dataset import DatasetConfig, sample_x0
    from veritwin.schema import C
    from veritwin.twin.model import TwinModel

    spec, twin = _W["spec"], _W["twin"]
    day = make_day(spec, date, weather=_W["weather"], seed=_seed(seed, day_idx, 1))
    x0 = sample_x0(np.random.default_rng(_seed(seed, day_idx, 2)), spec, DatasetConfig())
    ctx = day.context_array()
    mm = None
    if arm == "actual":
        # realistic replan check: nominal twin on the realised (actual) day context
        ctx = day.context_array("actual")
    elif arm in MISMATCH_LEVELS:
        mm = draw_mismatch(seed, day_idx, start, arm)
        p = twin.to_params()
        twin = TwinModel(spec, p.replace(cop_scale=p.cop_scale * mm["cop_scale_factor"],
                                         tes_gain_kw=p.tes_gain_kw * mm["tes_gain_factor"]),
                         dtype=torch.float64)
        twin.eval()
        ctx = ctx.copy()
        ctx[:, C["pv_avail_kw"]] = (day.context_array("actual")[:, C["pv_avail_kw"]]
                                    * mm["pv_factor"])
        ctx[:, C["base_load_kw"]] *= mm["base_load_factor"]
    u_hist = RuleBasedController(spec).plan(day, x0, 0)
    r_hist = twin.predict(u_hist, x0, ctx, day)
    x_s = r_hist.states[0, start].cpu().numpy().astype(np.float64)
    return {"day": day, "x0": x0, "ctx": ctx, "u_hist": u_hist, "x_s": x_s, "twin": twin,
            "mismatch": mm, "hist_feasible": bool(r_hist.feasible()[0])}


def run_instance(date: str, day_idx: int, start: int) -> dict[str, Any]:
    """Run every method on the same N candidates of one (day, start); JSON-ready summary."""
    from veritwin.repair import BoundedRepair, FullRegeneration, GlobalProjection, RejectionOnly
    from veritwin.repair.attribution import action_ranges
    from veritwin.select import select_plan

    st: Settings = _W["settings"]
    spec, twin, prop = _W["spec"], _W["twin"], _W["proposer"]
    T = spec.time.horizon_steps
    n, s = st.n, int(start)
    inst = build_instance(date, day_idx, s, st.seed, st.arm)
    twin = inst["twin"]
    day, ctx, x_s, u_hist = inst["day"], inst["ctx"], inst["x_s"], inst["u_hist"]
    rng_a = action_ranges(spec)
    iseed = _seed(st.seed, day_idx, 1000 + s)

    # shared: generation + one batched rating
    t0 = time.perf_counter()
    U = prop.propose(day, x_s, n, start_step=s, executed=u_hist if s > 0 else None, seed=iseed)
    U = np.asarray(U, dtype=np.float64)
    if s > 0:
        U[:, :s] = u_hist[:s]
    gen_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    rb = twin.predict(U, None, ctx, day, start=s, x_start=x_s)
    rate_s = time.perf_counter() - t0
    shared_evals = int(rb.step_evals)
    shared_wall = gen_s + rate_s
    init_feas = rb.feasible().cpu().numpy().astype(bool)
    init_cost = rb.total_cost.cpu().numpy()
    singles = [rb.select(i) for i in range(n)]

    repairers: dict[str, Any] = {
        "qp": BoundedRepair(twin, spec, mode="qp", seed=iseed),
        "inpaint": BoundedRepair(twin, spec, mode="inpaint", proposer=prop,
                                 n_inpaint=st.n_inpaint, seed=iseed),
        "rejection": RejectionOnly(twin, spec),
        "global": GlobalProjection(twin, spec),
    }
    per: dict[str, list[dict[str, Any]]] = {m: [] for m in st.methods}
    results: dict[str, list[Any]] = {m: [] for m in st.methods}
    plans: dict[str, list[np.ndarray]] = {m: [] for m in st.methods}
    order = [m for m in ("qp", "inpaint", "rejection", "global", "regeneration")
             if m in st.methods]
    for i in range(n):
        own_evals: dict[str, int] = {}
        for m in order:
            if init_feas[i]:
                rec = {"cand": i, "feasible": True, "initially_feasible": True,
                       "step_evals": 0, "jac_step_evals": 0, "wall_s": 0.0, "rounds": 0,
                       "max_draws": 0}
                results[m].append(singles[i])
                plans[m].append(U[i])
            else:
                max_draws = 0
                if m == "regeneration":
                    budget = max([own_evals.get(k, 0) for k in OURS] + [0])
                    max_draws = max(1, math.ceil(budget / (T - s)))
                    rep = FullRegeneration(twin, spec, prop, max_draws=max_draws,
                                           batch=st.regen_batch, seed=iseed)
                else:
                    rep = repairers[m]
                out = rep.repair(U[i], day, x_s, ctx, s, singles[i], seed=i)
                own_evals[m] = int(out.step_evals)
                rec = {"cand": i, "feasible": bool(out.feasible), "initially_feasible": False,
                       "step_evals": int(out.step_evals),
                       "jac_step_evals": int(out.jac_step_evals),
                       "wall_s": float(out.wall_time_s), "rounds": int(out.rounds_used),
                       "max_draws": int(max_draws),
                       "max_margin": float(out.result.max_margin()[0])}
                results[m].append(out.result)
                plans[m].append(np.asarray(out.u, dtype=np.float64))
            r = results[m][-1]
            rec["total_cost_inr"] = float(r.total_cost[0])
            rec["violated"] = [] if rec["feasible"] else violated(r)
            rec["min_slack"] = float(r.min_slack()[0])  # state/output constraints, normalised
            per[m].append(rec)

    methods_out: dict[str, Any] = {}
    for m in st.methods:
        recs = per[m]
        sel = select_plan(results[m], objective="cost")
        n_feas = int(sum(r["feasible"] for r in recs))
        m_evals = int(sum(r["step_evals"] for r in recs))
        m_wall = float(sum(r["wall_s"] for r in recs))
        feas_idx = [r["cand"] for r in recs if r["feasible"]]
        smooth_all = [smoothness(plans[m][j], s, rng_a) for j in feas_idx]
        methods_out[m] = {
            "n_feasible": n_feas,
            "yield": n_feas / n,
            "n_repaired": int(sum(r["feasible"] and not r["initially_feasible"] for r in recs)),
            "method_step_evals": m_evals,
            "total_step_evals": shared_evals + m_evals,
            "method_wall_s": m_wall,
            "total_wall_s": shared_wall + m_wall,
            "step_evals_per_feasible": ((shared_evals + m_evals) / n_feas) if n_feas else None,
            "wall_s_per_feasible": ((shared_wall + m_wall) / n_feas) if n_feas else None,
            "best_cost_inr": (float(sel.report["selected_total_cost_inr"])
                              if sel.index is not None else None),
            "selected": sel.index,
            "smooth_selected": (smoothness(plans[m][sel.index], s, rng_a)
                                if sel.index is not None else None),
            "smooth_mean_feasible": float(np.mean(smooth_all)) if smooth_all else None,
            "candidates": recs,
        }
    return {
        "date": date, "day_idx": int(day_idx), "start": s, "n": n,
        "settings": st.key(), "model_hash": prop.model_hash,
        "x0": inst["x0"].tolist(), "hist_feasible": inst["hist_feasible"],
        "arm": st.arm, "mismatch": inst["mismatch"],
        "n_initially_feasible": int(init_feas.sum()),
        "initial_violated": [violated(rb, i) for i in range(n)],
        "initial_best_cost_inr": (float(init_cost[init_feas].min()) if init_feas.any()
                                  else None),
        "shared_step_evals": shared_evals, "gen_wall_s": gen_s, "rate_wall_s": rate_s,
        "methods": methods_out,
    }


def _task(date: str, day_idx: int, start: int, out_path: str) -> str:
    t0 = time.perf_counter()
    res = run_instance(date, day_idx, start)
    res["instance_wall_s"] = time.perf_counter() - t0
    from experiments.common import write_json

    tmp = Path(out_path + ".tmp")
    write_json(tmp, res)
    os.replace(tmp, out_path)
    return out_path


# ---- aggregation ------------------------------------------------------------------------------
METRICS = ("yield", "n_feasible", "total_step_evals", "method_step_evals",
           "step_evals_per_feasible", "total_wall_s", "wall_s_per_feasible", "best_cost_inr",
           "smooth_selected", "smooth_mean_feasible")


def load_raw(raw_dir: Path, settings_key: dict[str, Any] | None = None,
             model_hash: str | None = None) -> list[dict[str, Any]]:
    out = []
    for p in sorted(raw_dir.glob("*.json")):
        r = json.loads(p.read_text())
        if model_hash is not None and r.get("model_hash") != model_hash:
            continue
        if settings_key is not None and r.get("settings") != settings_key:
            continue
        out.append(r)
    return out


def instance_rows(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for r in raw:
        for m, d in r["methods"].items():
            row = {"date": r["date"], "start": r["start"], "method": m,
                   "n_initially_feasible": r["n_initially_feasible"],
                   "shared_step_evals": r["shared_step_evals"], "n_repaired": d["n_repaired"]}
            row.update({k: d[k] for k in METRICS})
            rows.append(row)
    return rows


def _f(v: Any) -> float:
    return math.nan if v is None else float(v)


def summary_rows(raw: list[dict[str, Any]], methods: tuple[str, ...]) -> list[dict[str, Any]]:
    from experiments.common import mean_ci

    rows = []
    groups: list[tuple[str, list[dict[str, Any]]]] = [("all", raw)]
    for s in sorted({r["start"] for r in raw}):
        groups.append((str(s), [r for r in raw if r["start"] == s]))
    for gname, rs in groups:
        for m in methods:
            row: dict[str, Any] = {"start": gname, "method": m, "label": LABELS[m],
                                   "n_instances": len(rs),
                                   "n_instances_no_feasible": int(sum(
                                       r["methods"][m]["n_feasible"] == 0 for r in rs))}
            for k in METRICS:
                ci = mean_ci([_f(r["methods"][m][k]) for r in rs])
                row[f"{k}_mean"] = ci["mean"]
                row[f"{k}_ci_low"] = ci["ci_low"]
                row[f"{k}_ci_high"] = ci["ci_high"]
                row[f"{k}_n"] = ci["n"]
            rows.append(row)
    return rows


def violation_rows(raw: list[dict[str, Any]], methods: tuple[str, ...]) -> list[dict[str, Any]]:
    """Per method (and "initial" = the raw candidates before any method), how many output plans
    are infeasible and how many of those violate each constraint (a plan counts once per
    constraint it violates anywhere in steps >= start)."""
    from collections import Counter

    rows = []
    sources: list[tuple[str, list[list[str]]]] = [
        ("initial", [v for r in raw for v in r.get("initial_violated", [])])]
    for m in methods:
        sources.append((m, [c.get("violated", []) for r in raw
                            for c in r["methods"][m]["candidates"] if not c["feasible"]]))
    for name, lists in sources:
        lists = [v for v in lists if v]
        cnt = Counter(c for v in lists for c in v)
        n_inf = len(lists)
        for c, k in sorted(cnt.items(), key=lambda kv: -kv[1]):
            rows.append({"method": name, "constraint": c, "n_plans_violating": k,
                         "n_infeasible_plans": n_inf,
                         "frac_of_infeasible": k / n_inf if n_inf else math.nan})
        if not cnt:
            rows.append({"method": name, "constraint": "(none)", "n_plans_violating": 0,
                         "n_infeasible_plans": 0, "frac_of_infeasible": math.nan})
    return rows


def violation_markdown(rows: list[dict[str, Any]]) -> str:
    out = [("### Constraints violated by infeasible plans (share of that method's infeasible "
           "output plans)"), "", "| Plans | Infeasible plans | Constraints violated |",
           "| --- | --- | --- |"]
    for m in dict.fromkeys(r["method"] for r in rows):
        rs = [r for r in rows if r["method"] == m]
        lab = "raw candidates (before any method)" if m == "initial" else LABELS[m]
        txt = ", ".join(f"{r['constraint']} {r['frac_of_infeasible']:.0%}" for r in rs
                        if r["n_plans_violating"])
        out.append(f"| {lab} | {rs[0]['n_infeasible_plans']} | {txt or '-'} |")
    return "\n".join(out) + "\n"


def headline_rows(raw: list[dict[str, Any]], methods: tuple[str, ...]) -> list[dict[str, Any]]:
    """Paired comparison of ours (qp, inpaint) vs B5 and B6 on the same instances."""
    from experiments.common import mean_ci

    rows = []
    for o in [m for m in OURS if m in methods]:
        for b in [m for m in BASELINES_HEADLINE if m in methods]:
            both, ok = [], []
            only_o = only_b = neither = 0
            for r in raw:
                ro, rb = r["methods"][o], r["methods"][b]
                fo, fb = ro["n_feasible"] > 0, rb["n_feasible"] > 0
                if fo and fb:
                    d = {"cost_diff": ro["best_cost_inr"] - rb["best_cost_inr"],
                         "cost_diff_pct": 100.0 * (ro["best_cost_inr"] - rb["best_cost_inr"])
                         / abs(rb["best_cost_inr"]),
                         "saved_total": rb["total_step_evals"] - ro["total_step_evals"],
                         "saved_method": rb["method_step_evals"] - ro["method_step_evals"],
                         "saved_per_feasible": (rb["step_evals_per_feasible"]
                                                - ro["step_evals_per_feasible"]),
                         "ratio_per_feasible": (rb["step_evals_per_feasible"]
                                                / ro["step_evals_per_feasible"]),
                         "yield_diff": ro["yield"] - rb["yield"]}
                    both.append(d)
                    if ro["best_cost_inr"] <= rb["best_cost_inr"] * (1 + COST_TOL_REL):
                        ok.append(d)
                elif fo:
                    only_o += 1
                elif fb:
                    only_b += 1
                else:
                    neither += 1
            row: dict[str, Any] = {
                "ours": o, "baseline": b, "n_instances": len(raw), "n_both_feasible": len(both),
                "n_ours_cost_equal_or_better": len(ok),
                "frac_ours_cost_equal_or_better": (len(ok) / len(both)) if both else math.nan,
                "n_only_ours_feasible": only_o, "n_only_baseline_feasible": only_b,
                "n_neither_feasible": neither,
                "yield_diff_all_mean": mean_ci([r["methods"][o]["yield"]
                                                - r["methods"][b]["yield"] for r in raw])["mean"],
            }
            for key, src in (("both", both), ("cost_ok", ok)):
                for k in ("saved_total", "saved_method", "saved_per_feasible",
                          "ratio_per_feasible", "cost_diff", "cost_diff_pct", "yield_diff"):
                    ci = mean_ci([d[k] for d in src])
                    row[f"{key}_{k}_mean"] = ci["mean"]
                    row[f"{key}_{k}_ci_low"] = ci["ci_low"]
                    row[f"{key}_{k}_ci_high"] = ci["ci_high"]
            rows.append(row)
    return rows


# ---- figures ----------------------------------------------------------------------------------
COLORS = {"qp": "#2a78d6", "inpaint": "#eb6834", "rejection": "#1baf7a",
          "regeneration": "#eda100", "global": "#e87ba4"}  # validated default palette, fixed order


def plot_summary(summary: list[dict[str, Any]], methods: tuple[str, ...], out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    panels = [("yield", "Feasible yield (fraction of N)", False),
              ("step_evals_per_feasible", "Twin step evals per feasible plan (log)", True),
              ("wall_s_per_feasible", "Wall time per feasible plan, s (log)", True),
              ("best_cost_inr", "Best plan cost, INR", False)]
    starts = [g for g in dict.fromkeys(r["start"] for r in summary)]
    paths = []
    for g in starts:
        rows = {r["method"]: r for r in summary if r["start"] == g}
        fig, axes = plt.subplots(1, len(panels), figsize=(16, 3.6))
        for ax, (k, title, logx) in zip(axes, panels, strict=True):
            ys = np.arange(len(methods))[::-1]
            for y, m in zip(ys, methods, strict=True):
                r = rows[m]
                mu, lo, hi = r[f"{k}_mean"], r[f"{k}_ci_low"], r[f"{k}_ci_high"]
                if mu is None or not np.isfinite(mu):
                    ax.text(0.02, y, "no feasible plan", va="center", fontsize=8,
                            color="#52514e", transform=ax.get_yaxis_transform())
                    continue
                if np.isfinite(lo) and np.isfinite(hi):
                    ax.errorbar(mu, y, xerr=[[mu - lo], [hi - mu]], fmt="none",
                                ecolor="#52514e", elinewidth=1.2, capsize=3)
                ax.plot(mu, y, "o", ms=8, color=COLORS[m], mec="white", mew=2)
                ax.text(hi if np.isfinite(hi) else mu, y, f"  {mu:,.3g}", va="center",
                        fontsize=8, color="#0b0b0b")
            his = [rows[m][f"{k}_ci_high"] if np.isfinite(rows[m][f"{k}_ci_high"] or np.nan)
                   else rows[m][f"{k}_mean"] for m in methods]
            los = [rows[m][f"{k}_ci_low"] if np.isfinite(rows[m][f"{k}_ci_low"] or np.nan)
                   else rows[m][f"{k}_mean"] for m in methods]
            fin = [v for v in his + los if v is not None and np.isfinite(v) and v > 0]
            if logx and fin and max(fin) / min(fin) > 20:
                ax.set_xscale("log")
                ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            if ax.get_xscale() == "linear":
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            ax.set_ylim(-0.6, len(methods) - 0.4)
            ax.set_yticks(np.arange(len(methods))[::-1])
            ax.set_yticklabels([LABELS[m] for m in methods] if ax is axes[0] else [])
            ax.set_title(title, fontsize=9, loc="left")
            ax.grid(axis="x", color="#e6e5e0", linewidth=0.6)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        n = rows[methods[0]]["n_instances"]
        fig.suptitle(f"X1 repair efficiency - start step {g} ({n} instances, mean and 95 % "
                     "t-CI)" if g != "all" else
                     f"X1 repair efficiency - all start steps ({n} instances, mean and 95 % "
                     "t-CI)", fontsize=10, x=0.01, ha="left")
        fig.tight_layout()
        p = out / f"x1_summary_start_{g}.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths.append(p)
    return paths


# ---- README -------------------------------------------------------------------------------------
def _fmt(r: dict[str, Any], k: str, nd: str = ".3g") -> str:
    mu, lo, hi = r.get(f"{k}_mean"), r.get(f"{k}_ci_low"), r.get(f"{k}_ci_high")
    if mu is None or not np.isfinite(mu):
        return "n/a"
    if lo is None or not np.isfinite(lo):
        return f"{mu:{nd}}"
    return f"{mu:{nd}} [{lo:{nd}}, {hi:{nd}}]"


def markdown_tables(summary: list[dict[str, Any]], headline: list[dict[str, Any]],
                    methods: tuple[str, ...]) -> str:
    lines = []
    for g in dict.fromkeys(r["start"] for r in summary):
        rows = [r for r in summary if r["start"] == g]
        lines += [f"### Start step: {g} ({rows[0]['n_instances']} instances)", "",
                  ("| Method | Feasible yield | Twin step_evals (total) | Step_evals per feasible "
                  "plan | Wall s per feasible plan | Best plan cost, INR (n) | Smoothness of "
                  "selected plan | Instances with no feasible plan |"),
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in rows:
            lines.append(
                f"| {r['label']} | {_fmt(r, 'yield')} | {_fmt(r, 'total_step_evals', '.4g')} | "
                f"{_fmt(r, 'step_evals_per_feasible', '.4g')} | "
                f"{_fmt(r, 'wall_s_per_feasible')} | {_fmt(r, 'best_cost_inr', '.5g')} "
                f"({r['best_cost_inr_n']}) | {_fmt(r, 'smooth_selected')} | "
                f"{r['n_instances_no_feasible']} |")
        lines.append("")
    lines += ["### Headline: ours vs B5 / B6, paired on the same instances", "",
              ("| Ours vs baseline | Both feasible | Ours cost <= baseline (+0.1 %) | Step_evals "
              "saved per instance where ours is cost-equal-or-better | Step_evals saved per "
              "feasible plan (same instances) | Baseline/ours step_evals per feasible plan "
              "(same) | Cost diff, % (all both-feasible) | Yield diff (all instances) | Only "
              "ours feasible / only baseline feasible |"),
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for h in headline:
        lines.append(
            f"| {h['ours']} vs {h['baseline']} | {h['n_both_feasible']}/{h['n_instances']} | "
            f"{h['n_ours_cost_equal_or_better']} | {_fmt(h, 'cost_ok_saved_total', '.4g')} | "
            f"{_fmt(h, 'cost_ok_saved_per_feasible', '.4g')} | "
            f"{_fmt(h, 'cost_ok_ratio_per_feasible')} | {_fmt(h, 'both_cost_diff_pct')} | "
            f"{h['yield_diff_all_mean']:+.3f} | {h['n_only_ours_feasible']} / "
            f"{h['n_only_baseline_feasible']} |")
    return "\n".join(lines) + "\n"


def write_readme(out: Path, meta: dict[str, Any], tables_md: str, notes: list[str]) -> None:
    from veritwin.config_defaults import (
        ATTRIB_RHO,
        REPAIR_BUDGET_B,
        REPAIR_DELTA_FRAC,
        REPAIR_EPS,
        REPAIR_ROUNDS_K,
    )

    st = meta["settings"]
    txt = f"""# X1 - repair efficiency

Generated by `experiments/x1_repair.py` ({meta['finished_utc']}). Command:
`{meta['command']}`

## What ran

- Generator: `{st['model']}`, sha256 `{meta['model_hash']}`; DDIM 20 steps, RePaint resample 2
  (`GenerativeProposer` defaults), device `{meta['device']}`; structural projection of the
  samples (`veritwin.gen.projection.project_plans`, nominal physics, no twin evaluations):
  **{'on' if st.get('project', True) else 'off (raw samples)'}** - it applies to the
  candidates, the inpainting drafts and the B5 redraws alike. Source hash of
  `src/veritwin/{{gen,repair,twin}}`: `{st.get('code_hash', '')[:16]}`.
- Arm: **{st.get('arm', 'nominal')}**. Twin: `TwinModel` with `{Path(st['params']).name}` (float64,
  CPU). Arms "nominal" and "raw" rate and repair on that twin and the day's forecast frame. Arm
  "mismatch" (mild) and "strong" rate and repair (and simulate the executed history) in a twin
  that differs from the nominal physics the generator and its projection used, drawn per
  (day, start) with a fixed seed and stored in every raw file (`mismatch`), factors on the
  nominal values (uniform ranges): mild {MISMATCH_LEVELS['mismatch']}; strong
  {MISMATCH_LEVELS['strong']} (cop_scale = chiller COP, tes_gain = tank standby gain / UA,
  base_load and pv on the context; PV = realised PV from `day.actual` x pv_factor). Arm
  "actual": the nominal twin on the realised day context (`day.actual`) instead of the
  forecast (realistic replan check).
  The generator always conditions on the forecast frame and the state x_s.
- Days: {len(meta['dates'])} calendar dates of 2025 with cached Open-Meteo weather
  (`make_day`, forecast noise on, per-day seed), drawn with seed {st['seed']} from the dates that
  do **not** occur anywhere in `data/expert/dataset_v1.npz` (the generator's training data,
  including its own held-out dates), so no evaluation day was seen in training or used for
  tuning. Dates: {', '.join(meta['dates'])}.
- Start steps: {meta['starts']} (00:00, 08:00, 16:00). For s > 0 the executed history is the
  rule-based controller's plan (B1) from the same x0, and x_s is its twin state at step s.
  x0 is drawn per day like the expert dataset (`expert.dataset.sample_x0`).
- Instances: {meta['n_instances']} (day x start); N = {st['n']} candidates per instance from one
  seeded `propose` call. The **same** candidates go through every method.
- Methods (repair defaults from `config_defaults`: K = {REPAIR_ROUNDS_K} rounds, rho = {ATTRIB_RHO},
  budget B = {REPAIR_BUDGET_B}, delta = {REPAIR_DELTA_FRAC} of range, eps = {REPAIR_EPS}):
  - ours `BoundedRepair(mode="qp")` (grad attribution, suffix re-simulation);
  - ours `BoundedRepair(mode="inpaint")` ({st['n_inpaint']} drafts per round, QP polish);
  - B4 `RejectionOnly`;
  - B5 `FullRegeneration`, batches of {st['regen_batch']}, per candidate
    `max_draws = max(1, ceil(max(step_evals_qp, step_evals_inpaint) / (T - s)))`, i.e. the
    same twin step-evaluation budget our better-funded mode spent on that candidate;
  - B6 `GlobalProjection` (same QP over every free entry at steps >= s, full re-simulation,
    K rounds).
- Step_evals are counted honestly for every method: every twin step simulated (attribution,
  Jacobian passes, inpainting / regeneration batches, re-simulations; plans x steps). The shared
  generation + initial batched rating (N x (T - s) step evals and its wall time) is added to
  every method's totals. Generator sampling time is part of the wall time (inpaint, B5).
- Per instance and method: feasible yield = feasible plans / N; best plan cost =
  `select_plan(objective="cost")` over that method's N output plans (energy cost of steps >= s
  plus the demand charge on the final peak); smoothness = mean |u_t - u_(t-1)| / action range
  over steps >= max(s, 1) and all actions, of the selected plan (lower = smoother).
- Statistics: mean and 95 % CI with the t-distribution over instances (`experiments/common.py`
  `mean_ci`). Means of best cost and per-feasible-plan metrics are over instances where that
  method found a feasible plan (n in brackets), so they are not paired across methods; the
  headline table is paired.
- Headline "saved": for instances where both ours and the baseline have a feasible plan and
  ours' best cost <= baseline's x (1 + {COST_TOL_REL}), saved = baseline total step_evals - ours
  total step_evals (per instance) and the same per feasible plan.
- Seeds: master seed {st['seed']}; every day / instance / candidate stream is derived from it
  (`SeedSequence`). Workers: {meta['workers']} processes, 1 torch thread each. Total wall time
  {meta['total_wall_min']:.1f} min.

## Results

{tables_md}
Files: `x1_instances.{{json,csv}}` (one row per instance x method), `x1_summary.{{json,csv}}`,
`x1_headline.{{json,csv}}`, `x1_violations.{{json,csv}}`, `x1_summary_start_*.png`, `raw/*.json` (per-candidate records),
`x1_meta.json`.

## Notes and limitations

""" + "\n".join(f"- {n}" for n in notes) + "\n"
    (out / "README.md").write_text(txt)


# ---- driver -----------------------------------------------------------------------------------
def auto_notes(summary: list[dict[str, Any]], headline: list[dict[str, Any]]) -> list[str]:
    """Plain statements of where ours does and does not win (generated from the numbers)."""
    notes = []
    allr = {r["method"]: r for r in summary if r["start"] == "all"}
    for o in OURS:
        if o not in allr:
            continue
        for b in [m for m in ("rejection", "regeneration", "global") if m in allr]:
            yo, yb = allr[o]["yield_mean"], allr[b]["yield_mean"]
            eo, eb = allr[o]["step_evals_per_feasible_mean"], allr[b]["step_evals_per_feasible_mean"]
            wo, wb = allr[o]["wall_s_per_feasible_mean"], allr[b]["wall_s_per_feasible_mean"]
            notes.append(
                f"{LABELS[o]} vs {LABELS[b]}: yield {yo:.3f} vs {yb:.3f} "
                f"({'higher' if yo > yb else 'NOT higher'}); step_evals per feasible plan "
                f"{eo:.4g} vs {eb:.4g} ({'fewer' if eo < eb else 'NOT fewer'}); wall s per "
                f"feasible plan {wo:.3g} vs {wb:.3g} ({'faster' if wo < wb else 'NOT faster'}).")
    for h in headline:
        if h["n_both_feasible"]:
            notes.append(
                f"{h['ours']} vs {h['baseline']}: ours' best cost is within +0.1 % or better on "
                f"{h['n_ours_cost_equal_or_better']}/{h['n_both_feasible']} instances where both "
                f"found a feasible plan; mean cost difference {h['both_cost_diff_pct_mean']:+.2f} "
                f"% (negative = ours cheaper).")
    return notes


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--days", type=int, default=40)
    p.add_argument("--starts", default="0,32,64")
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="cpu", help="generator device in the workers")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--deadline-min", type=float, default=0.0,
                   help="stop submitting new instances after this many minutes (0 = none); "
                        "only complete days are then tabulated")
    p.add_argument("--aggregate-only", action="store_true")
    p.add_argument("--arm", choices=ARMS, default="mismatch",
                   help="nominal: projected samples, nominal twin; mismatch: projected samples, "
                        "twin with mild plant mismatch; strong: stronger mismatch; actual: "
                        "nominal twin on the realised day context; raw: unprojected samples, "
                        "nominal twin")
    p.add_argument("--no-project", action="store_true",
                   help="raw generator samples: disable the proposer's structural projection "
                        "(for the candidates, inpainting drafts and B5 redraws alike)")
    p.add_argument("--note", action="append", default=[], help="extra README note")
    return p.parse_args(argv)


def aggregate(out: Path, settings: Settings, model_hash: str, dates: list[str],
              starts: list[int], meta: dict[str, Any], notes: list[str]) -> dict[str, Any]:
    from experiments.common import write_json, write_table

    raw = load_raw(out / "raw", settings.key(), model_hash)
    raw = [r for r in raw if r["date"] in dates and r["start"] in starts]
    # only complete days (every start present) so all start steps cover the same days
    by_day: dict[str, set[int]] = {}
    for r in raw:
        by_day.setdefault(r["date"], set()).add(r["start"])
    full = sorted(d for d, ss in by_day.items() if ss >= set(starts))
    raw = sorted([r for r in raw if r["date"] in full], key=lambda r: (r["date"], r["start"]))
    if not raw:
        raise SystemExit("no complete instances to aggregate")
    methods = settings.methods
    write_table(instance_rows(raw), out, "x1_instances")
    summary = summary_rows(raw, methods)
    write_table(summary, out, "x1_summary")
    headline = headline_rows(raw, methods)
    write_table(headline, out, "x1_headline")
    plot_summary(summary, methods, out)
    viol = violation_rows(raw, methods)
    write_table(viol, out, "x1_violations")
    meta = dict(meta)
    meta.update({"dates": full, "n_instances": len(raw), "starts": starts})
    if len(full) < len(dates):
        notes = [(f"Only {len(full)} of the {len(dates)} planned days completed within the time "
                 "budget; the tables use those complete days.")] + notes
    notes = notes + auto_notes(summary, headline)
    write_json(out / "x1_meta.json", meta)
    md = markdown_tables(summary, headline, methods) + "\n" + violation_markdown(viol)
    write_readme(out, meta, md, notes)
    return {"summary": summary, "headline": headline, "markdown": md, "n_instances": len(raw)}


def main(argv: list[str] | None = None) -> int:
    import datetime as dt
    import multiprocessing as mp

    from veritwin.gen.registry import card_path
    from veritwin.gen.registry import model_hash as file_hash

    a = parse_args(argv)
    out = a.out
    (out / "raw").mkdir(parents=True, exist_ok=True)
    card = json.loads(card_path(a.model).read_text()) if card_path(a.model).exists() else None
    mhash = file_hash(a.model)
    settings = Settings(model=str(a.model), n=a.n, seed=a.seed, device=a.device,
                        code_hash=code_hash(), arm=a.arm,
                        project=not (a.no_project or a.arm == "raw"))
    starts = [int(x) for x in a.starts.split(",")]
    dates = evaluation_dates(a.days, a.seed, card=card)
    if a.aggregate_only:
        # tabulate what was run: take the source hash recorded in the raw files (one only)
        hashes = {json.loads(p.read_text()).get("settings", {}).get("code_hash")
                  for p in (out / "raw").glob("*.json")}
        if len(hashes) == 1:
            settings = replace(settings, code_hash=str(next(iter(hashes))))
        elif len(hashes) > 1:
            print(f"[x1] raw files carry {len(hashes)} source hashes; using the current one",
                  flush=True)
    t_begin = time.perf_counter()
    tasks = []
    for di, d in enumerate(dates):
        for s in starts:
            path = out / "raw" / f"{d}_s{s:02d}.json"
            if path.exists():
                try:
                    r = json.loads(path.read_text())
                    if r.get("model_hash") == mhash and r.get("settings") == settings.key():
                        continue
                except json.JSONDecodeError:
                    pass
            tasks.append((d, di, s, str(path)))
    print(f"[x1] model {mhash[:12]} days {len(dates)} starts {starts} todo {len(tasks)}",
          flush=True)
    if not a.aggregate_only and tasks:
        ctxm = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctxm,
                                 initializer=init_worker, initargs=(settings, 1)) as ex:
            pending = {}
            it = iter(tasks)
            for _ in range(a.workers * 2):
                t = next(it, None)
                if t is not None:
                    pending[ex.submit(_task, *t)] = t
            done_n = 0
            while pending:
                fut = next(as_completed(pending))
                t = pending.pop(fut)
                done_n += 1
                try:
                    fut.result()
                    print(f"[x1] done {t[0]} s={t[2]} ({done_n}/{len(tasks)}, "
                          f"{(time.perf_counter() - t_begin) / 60:.1f} min)", flush=True)
                except Exception as e:  # noqa: BLE001 - report and continue
                    print(f"[x1] FAILED {t[0]} s={t[2]}: {e!r}", flush=True)
                late = a.deadline_min > 0 and (time.perf_counter() - t_begin) / 60 > a.deadline_min
                nxt = None if late else next(it, None)
                if nxt is not None:
                    pending[ex.submit(_task, *nxt)] = nxt
    meta = {"settings": settings.key(), "model_hash": mhash, "device": a.device,
            "command": "uv run python experiments/x1_repair.py " + " ".join(
                sys.argv[1:] if argv is None else argv),
            "workers": a.workers, "total_wall_min": (time.perf_counter() - t_begin) / 60,
            "finished_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "planned_dates": dates, "model_card_heldout_dates": (
                (card or {}).get("meta", {}).get("training", {}).get("heldout_dates"))}
    res = aggregate(out, settings, mhash, dates, starts, meta, list(a.note))
    print(res["markdown"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
