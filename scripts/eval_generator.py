"""Evaluate a trained generator on held-out days (raw samples, no repair).

    uv run python scripts/eval_generator.py --model models/gen_v1.pt \
        --data data/expert/dataset_v1.npz --out models/gen_v1_eval.json

For --days held-out dates (from the model card's `heldout_dates`; the `kind == "day"` row of
each, i.e. the MILP expert's full-day plan from 00:00) and for each start step in --starts it
draws --samples plans, rolls them out in the twin over the whole day and reports the raw
feasibility rate, the cost of the cheapest feasible sample against the expert's cost (the
expert plan re-simulated in the same twin on the same context), and the sampling time per batch.
For start_step s > 0 the expert's first s actions are the executed prefix (inpainted), and the
sampler is conditioned on the twin state reached at s.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from veritwin.gen.conditioning import day_context_from_arrays
from veritwin.gen.planner import GenerativeProposer
from veritwin.spec import DEFAULT_SPEC_PATH, load_spec


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("models/gen_v1.pt"))
    p.add_argument("--data", type=Path, default=Path("data/expert/dataset_v1.npz"))
    p.add_argument("--out", type=Path, default=Path("models/gen_v1_eval.json"))
    p.add_argument("--twin-params", type=Path, default=Path("params/twin_params_v1.json"))
    p.add_argument("--spec", type=Path, default=DEFAULT_SPEC_PATH)
    p.add_argument("--days", type=int, default=20)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--starts", default="0,32")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--resample", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rounds", type=int, default=3, help="BoundedRepair rounds K (0 = no repair)")
    p.add_argument("--budget", type=int, default=24, help="BoundedRepair budget B")
    p.add_argument("--raw-repair-limit", type=int, default=8,
                   help="infeasible raw (unprojected) samples repaired per day and start")
    args = p.parse_args(argv)

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_generator import load_twin

    spec = load_spec(args.spec)
    twin = load_twin(spec, args.twin_params)
    proposer = GenerativeProposer(spec, args.model, args.device, steps=args.steps,
                                  resample=args.resample, batch_size=args.samples)
    card = proposer.card
    held = card["meta"]["dataset"]["heldout_dates"]
    with np.load(args.data, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    rows = []
    for date in held:
        cand = np.flatnonzero((d["date"] == date) & (d["kind"] == "day") & d["feasible"])
        if len(cand):
            rows.append(int(cand[0]))
    rows = rows[: args.days]
    starts = [int(s) for s in args.starts.split(",")]

    def roll(u, i, day):
        with torch.no_grad():
            return twin.rollout(torch.as_tensor(u, dtype=torch.float64),
                                torch.as_tensor(d["x0"][i], dtype=torch.float64),
                                torch.as_tensor(d["ctx"][i], dtype=torch.float64), day)

    # warm-up (MPS kernel compilation) so timings are steady-state
    i0 = rows[0]
    day0 = day_context_from_arrays(spec, d["ctx"][i0], d["allowed"][i0], d["quota"][i0],
                                   d["deadline"][i0], str(d["date"][i0]))
    proposer.propose(day0, d["x0"][i0], 4, seed=999)

    from veritwin.repair.repair import BoundedRepair

    repairer = BoundedRepair(twin, spec, rounds=args.rounds, budget=args.budget, mode="qp")

    def stats(u, i, day):
        res = roll(u, i, day)
        feas = res.feasible(args.tol).cpu().numpy().astype(bool)
        return res, feas, res.total_cost.detach().cpu().numpy()

    def repair_all(u, res, feas, x_s, s, i, day, limit):
        """Repair infeasible plans (up to `limit`); returns feasibility, costs, timing."""
        feas2, cost2 = feas.copy(), res.total_cost.detach().cpu().numpy().copy()
        times, n_tried = [], 0
        for k in np.flatnonzero(~feas)[:limit]:
            n_tried += 1
            out = repairer.repair(u[k], day, x_start=x_s, ctx=d["ctx"][i], start=s, seed=int(k))
            times.append(out.wall_time_s)
            if out.feasible:
                r2 = roll(out.u, i, day)
                if bool(r2.feasible(args.tol)[0]):
                    feas2[k] = True
                    cost2[k] = float(r2.total_cost[0])
        return feas2, cost2, n_tried, times

    def block(feas, cost, exp_cost):
        best = float(cost[feas].min()) if feas.any() else None
        return {"feasible_rate": float(feas.mean()), "n_feasible": int(feas.sum()),
                "best_feasible_cost_inr": best,
                "best_vs_expert": None if best is None else best / exp_cost - 1.0}

    results: dict[str, list[dict]] = {str(s): [] for s in starts}
    for j, i in enumerate(rows):
        day = day_context_from_arrays(spec, d["ctx"][i], d["allowed"][i], d["quota"][i],
                                      d["deadline"][i], str(d["date"][i]))
        u_exp = d["u"][i]
        r_exp = roll(u_exp, i, day)
        exp_cost = float(r_exp.total_cost[0])
        # sanity: the expert plan through the same scaler round trip must stay feasible
        u_rt = proposer.scaler.clip_physical(
            proposer.scaler.denormalize(proposer.scaler.normalize(u_exp)))
        exp_rt_feas = bool(roll(u_rt, i, day).feasible(args.tol)[0])
        for s in starts:
            x_s = r_exp.states[0, s].detach().cpu().numpy() if s > 0 else d["x0"][i]
            kw = {"start_step": s, "executed": u_exp} if s > 0 else {}
            seed = args.seed + 1000 * s + j
            t0 = time.perf_counter()
            u_raw = proposer.propose(day, x_s, args.samples, seed=seed, project=False, **kw)
            t_raw = time.perf_counter() - t0
            t0 = time.perf_counter()
            u = proposer.propose(day, x_s, args.samples, seed=seed, project=True, **kw)
            t_proj = time.perf_counter() - t0
            res_raw, feas_raw, cost_raw = stats(u_raw, i, day)
            res, feas, cost = stats(u, i, day)
            rec = {"row": i, "date": str(d["date"][i]), "expert_cost_inr_twin": exp_cost,
                   "expert_cost_inr_dataset": float(d["total_cost_inr"][i]),
                   "expert_feasible_twin": bool(r_exp.feasible(args.tol)[0]),
                   "expert_scaler_roundtrip_feasible": exp_rt_feas,
                   "sample_time_s_raw": t_raw, "sample_time_s_projected": t_proj,
                   "raw": block(feas_raw, cost_raw, exp_cost),
                   "projected": block(feas, cost, exp_cost)}
            if args.rounds > 0:
                f2, c2, nt, tm = repair_all(u, res, feas, x_s, s, i, day, args.samples)
                rec["projected_repaired"] = {**block(f2, c2, exp_cost), "n_repaired_tried": nt,
                                             "repair_time_s": float(np.sum(tm))}
                f3, c3, nt3, tm3 = repair_all(u_raw, res_raw, feas_raw, x_s, s, i, day,
                                              args.raw_repair_limit)
                tried = np.zeros(len(f3), bool)
                tried[np.flatnonzero(~feas_raw)[: args.raw_repair_limit]] = True
                considered = feas_raw | tried
                rec["raw_repaired"] = {
                    **block(f3[considered], c3[considered], exp_cost),
                    "n_considered": int(considered.sum()), "n_repaired_tried": nt3,
                    "repair_time_s_mean": float(np.mean(tm3)) if tm3 else 0.0}
            results[str(s)].append(rec)
            print(json.dumps({"start": s, **rec}), flush=True)

    def agg(lst, key):
        blk = [r[key] for r in lst if key in r]
        if not blk:
            return None
        gaps = [b["best_vs_expert"] for b in blk if b["best_vs_expert"] is not None]
        return {"feasibility_rate": float(np.mean([b["feasible_rate"] for b in blk])),
                "days_with_a_feasible_sample": int(sum(b["n_feasible"] > 0 for b in blk)),
                "best_vs_expert_mean": float(np.mean(gaps)) if gaps else None,
                "best_vs_expert_median": float(np.median(gaps)) if gaps else None,
                "best_vs_expert_min": float(np.min(gaps)) if gaps else None,
                "best_vs_expert_max": float(np.max(gaps)) if gaps else None}

    summary = {}
    for s, lst in results.items():
        summary[s] = {
            "n_days": len(lst),
            "raw_diffusion": agg(lst, "raw"),
            "projected": agg(lst, "projected"),
            "projected_then_qp_repair": agg(lst, "projected_repaired"),
            "raw_then_qp_repair": agg(lst, "raw_repaired"),
            "sample_time_s_per_batch_raw_mean": float(np.mean([r["sample_time_s_raw"] for r in lst])),
            "sample_time_s_per_batch_projected_mean": float(
                np.mean([r["sample_time_s_projected"] for r in lst])),
            "expert_feasible_all": all(r["expert_feasible_twin"] for r in lst),
            "expert_roundtrip_feasible_all": all(r["expert_scaler_roundtrip_feasible"] for r in lst),
        }
    out = {
        "model": str(args.model), "model_sha256": proposer.model_hash,
        "data": str(args.data), "twin_params": str(args.twin_params),
        "device": str(proposer.device),
        "settings": {"samples_per_batch": args.samples, "ddim_steps": args.steps,
                     "resample": args.resample, "tol": args.tol, "starts": starts,
                     "repair": {"mode": "qp", "rounds": args.rounds, "budget": args.budget,
                                "raw_repair_limit": args.raw_repair_limit},
                     "projection": "veritwin.gen.projection.project_plans (planner default)",
                     "expert_cost": "MILP expert plan re-simulated in the twin, same context"},
        "summary_by_start_step": summary,
        "per_day": results,
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
