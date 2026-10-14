"""Build the expert dataset (M15): MILP plans on scenario days, re-checked in the digital twin.

    uv run python scripts/build_expert_dataset.py --days 400 --out data/expert/dataset_v1.npz

Scenarios mix cached 2025 Open-Meteo days (offline: the parquet cache under data/weather/ must
exist) and synthetic days, with randomised start states, quota scaling 0.8-1.1, objective-weight
jitter and ``--replans`` shrinking-horizon re-plans per day from random start steps. Solves run in
a spawn process pool (at most ``--workers``, default 6). Writes the .npz and
``<stem>.manifest.json`` (sha256, config, feasibility and solve-time statistics, build time);
see `veritwin.expert.dataset` for the array layout.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from veritwin.expert.dataset import (
    DEFAULT_PARAMS_PATH,
    DatasetConfig,
    ScenarioResult,
    build_dataset,
    manifest_path,
    save_dataset,
)
from veritwin.spec import REPO_ROOT

MAX_WORKERS = 6


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    d = DatasetConfig()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--days", type=int, default=400, help="number of scenario days")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "expert" / "dataset_v1.npz")
    p.add_argument("--workers", type=int, default=MAX_WORKERS,
                   help=f"process-pool size (capped at {MAX_WORKERS})")
    p.add_argument("--replans", type=int, default=d.n_replans, help="re-plans per scenario")
    p.add_argument("--openmeteo-frac", type=float, default=d.openmeteo_frac)
    p.add_argument("--time-limit", type=float, default=d.time_limit_s, help="s per MILP solve")
    p.add_argument("--mip-gap", type=float, default=d.mip_gap)
    p.add_argument("--rescue-time", type=float, default=d.rescue_time_s,
                   help="extra s for a time-limited solve that still uses slacks "
                        "(default 2 x --time-limit; 0 disables)")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--twin-params", type=Path, default=DEFAULT_PARAMS_PATH,
                   help="calibrated twin parameters (nominal if the file does not exist)")
    p.add_argument("--spec", type=Path, default=None, help="plant spec YAML (default reference)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = DatasetConfig(
        n_days=args.days, n_replans=args.replans, openmeteo_frac=args.openmeteo_frac,
        time_limit_s=args.time_limit, mip_gap=args.mip_gap, rescue_time_s=args.rescue_time,
        seed=args.seed,
    )
    workers = max(1, min(int(args.workers), MAX_WORKERS))
    t0 = time.perf_counter()
    n_rows = n_feas = 0

    def progress(k: int, n: int, r: ScenarioResult) -> None:
        nonlocal n_rows, n_feas
        n_rows += len(r.rows)
        n_feas += sum(row.feasible for row in r.rows)
        if k == n or k % 10 == 0 or r.errors:
            el = time.perf_counter() - t0
            print(f"[{k:4d}/{n}] rows {n_rows} feasible {n_feas} "
                  f"({n_feas / max(n_rows, 1):.1%}) elapsed {el:7.1f} s"
                  + (f" errors: {r.errors}" if r.errors else ""), flush=True)

    arrays, manifest = build_dataset(cfg, spec_path=args.spec, params_path=args.twin_params,
                                     workers=workers, progress=progress)
    manifest = save_dataset(arrays, args.out, manifest)
    s = manifest["summary"]
    print(json.dumps({
        "out": str(args.out), "manifest": str(manifest_path(args.out)),
        "sha256": manifest["sha256"], "n_rows": s["n_rows"], "n_scenarios": s["n_scenarios"],
        "feasibility_rate": s["feasibility_rate"], "by_kind": s["by_kind"],
        "by_source": s["by_source"], "solve_time_s": s["solve_time_s"],
        "milp_optimal_rate": s["milp_optimal_rate"], "milp_rescued_rate": s["milp_rescued_rate"],
        "n_errors": manifest["n_errors"], "build_time_s": manifest["build_time_s"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
