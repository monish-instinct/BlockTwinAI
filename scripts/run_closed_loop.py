"""Run a controller in closed loop on the emulated plant with the ledger, gate and monitor.

Usage::

    uv run python scripts/run_closed_loop.py --controller veritwin --days 2 --weather openmeteo
    uv run python scripts/run_closed_loop.py --controller rule --days 1 --weather synthetic
    uv run python scripts/run_closed_loop.py --controller veritwin --model /tmp/tiny.pt --n 4

Controllers: ``rule`` (RuleBasedController, the safe schedule, B1), ``milp`` (MilpPlanner with
perfect information, B2), ``ga`` (GaPlanner on the twin, B3), ``veritwin`` (VeriTwinPlanner with
the generator ``--model``, default ``models/gen_v1.pt``, loaded lazily on the first plan).
``--ledger tester`` (default) uses the in-process chain, ``--ledger http --url ...`` a JSON-RPC
node (e.g. the 4-node Besu network of ``scripts/besu``), ``--ledger off`` dispatches plans
directly. Writes everything under ``runs/<name>/`` (see ``veritwin.runner``) and prints the
daily summary and the timing table.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from veritwin.config_defaults import N_CANDIDATES, REPLAN_EVERY_STEPS
from veritwin.context.scenarios import make_days
from veritwin.runner import DEFAULT_MODEL_PATH, DEFAULT_TWIN_PARAMS, load_twin, run_closed_loop
from veritwin.spec import REPO_ROOT, load_spec

SUMMARY_COLS = ["date", "grid_kwh", "grid_kwh_per_unit", "energy_inr", "demand_inr",
                "total_inr", "peak_kw", "co2_kg", "units_total", "all_quotas_met",
                "unmet_cooling_kwh_th", "plant_violation_steps", "replans_scheduled",
                "replans_drift", "recalibrations", "plans_fallback", "plans_refused",
                "steps_dispatched_plan", "steps_dispatched_safe", "monitor_n_out_of_band",
                "day_wall_s"]


def build_controller(name: str, spec, twin, args: argparse.Namespace):
    """The controller selected on the command line."""
    if name == "rule":
        from veritwin.baselines.rule_based import RuleBasedController
        return RuleBasedController(spec)
    if name == "milp":
        from veritwin.expert.milp import MilpPlanner
        return MilpPlanner(spec, use_actual=True)
    if name == "ga":
        from veritwin.baselines.ga import GaPlanner
        return GaPlanner(spec, twin, seed=args.seed)
    if name == "veritwin":
        from veritwin.planner import VeriTwinPlanner
        model = Path(args.model)
        if not model.exists():
            raise SystemExit(f"generator checkpoint {model} not found (train it with "
                             "scripts/train_generator.py or pass --model)")
        rk = {} if args.repair_rounds is None else {"rounds": args.repair_rounds}
        return VeriTwinPlanner(spec, twin, model_path=model, device=args.device, n=args.n,
                               repair_mode=args.repair_mode, repair_kwargs=rk,
                               max_repairs=args.max_repairs, seed=args.seed,
                               gen_steps=args.gen_steps)
    raise SystemExit(f"unknown controller {name!r}")


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--controller", choices=("rule", "milp", "ga", "veritwin"), default="rule")
    ap.add_argument("--days", type=int, default=1)
    ap.add_argument("--weather", choices=("synthetic", "openmeteo"), default="synthetic")
    ap.add_argument("--start-date", default="2025-04-14")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out-root", default=str(REPO_ROOT / "runs"))
    ap.add_argument("--ledger", choices=("tester", "http", "off"), default="tester")
    ap.add_argument("--url", default=None, help="JSON-RPC url for --ledger http")
    ap.add_argument("--twin-params", default=str(DEFAULT_TWIN_PARAMS))
    ap.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    ap.add_argument("--device", default=None, help="generator device (default: mps if any)")
    ap.add_argument("--n", type=int, default=N_CANDIDATES, help="candidates per plan")
    ap.add_argument("--max-repairs", type=int, default=None)
    ap.add_argument("--repair-mode", choices=("qp", "inpaint"), default="qp")
    ap.add_argument("--repair-rounds", type=int, default=None)
    ap.add_argument("--gen-steps", type=int, default=None)
    ap.add_argument("--replan-every", type=int, default=REPLAN_EVERY_STEPS)
    ap.add_argument("--no-drift-replan", action="store_true")
    ap.add_argument("--no-recalibrate", action="store_true")
    ap.add_argument("--on-pending", choices=("operator", "skip"), default="operator")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    if args.days < 1:
        ap.error("--days must be >= 1")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    spec = load_spec()
    start = pd.Timestamp(args.start_date)
    if args.weather == "openmeteo":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from simulate_day import load_weather
        weather = load_weather(spec, start, args.days)
    else:
        weather = "synthetic"
    days = make_days(spec, start, args.days, seed=args.seed, weather=weather)
    twin = load_twin(spec, args.twin_params)
    ctrl = build_controller(args.controller, spec, twin, args)
    name = args.name or f"closed_{args.controller}_{args.weather}_{start.date()}_{args.days}d"
    out = Path(args.out_root) / name

    def progress(d: int, row: pd.Series) -> None:
        print(f"day {d} {row['date']}: grid {row['grid_kwh']:.0f} kWh, total "
              f"{row['total_inr']:.0f} INR, peak {row['peak_kw']:.0f} kW, quotas "
              f"{'met' if row['all_quotas_met'] else 'MISSED'}, plans {row['plans']}, "
              f"safe steps {row['steps_dispatched_safe']}, {row['day_wall_s']:.0f} s",
              flush=True)

    res = run_closed_loop(
        spec, days, ctrl, ledger=args.ledger != "off",
        ledger_backend="tester" if args.ledger == "off" else args.ledger, ledger_url=args.url,
        twin=twin, replan_every=args.replan_every, drift_replan=not args.no_drift_replan,
        recalibrate=not args.no_recalibrate, seed=args.seed, out_dir=out,
        on_pending=args.on_pending, progress=progress,
        meta={"weather": args.weather, "start_date": str(start.date()),
              "controller_choice": args.controller, "model": args.model
              if args.controller == "veritwin" else None},
    )
    cols = [c for c in SUMMARY_COLS if c in res.summary.columns]
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(res.summary[cols].round(2).T.to_string())
    print("timings (s):")
    for k, v in res.meta["timings"].items():
        print(f"  {k:<14} n={v['count']:<5} mean={v['mean_s']:.4f} max={v['max_s']:.4f} "
              f"total={v['total_s']:.2f}")
    if res.gate_stats is not None:
        print("gate:", json.dumps(res.gate_stats))
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
