"""Train the VeriTwin trajectory generator (M4) on the expert dataset (M15).

    uv run python scripts/train_generator.py --data data/expert/dataset_v1.npz \
        --out models/gen_v1.pt

The dataset (GEN-b layout) holds u [M, T, D_U] physical expert plans, ctx [M, T, D_C],
x0 [M, D_X], allowed [M, 3, T], quota [M, 3], deadline [M, 3], feasible [M], date [M]
(optionally states [M, T + 1, D_X]). Only twin-feasible plans are used: a dataset whose rows are
all flagged infeasible is refused unless --allow-infeasible is given, and the card records
n_rows_total / n_feasible / n_dropped and how the filter was applied. A random subset of
calendar days (--val-days, default 20) is held out: the split is made on the distinct values of
`date`, and every row of a held-out date (all its x0 / quota / weight-jitter variants) is held
out, so no held-out day shares its weather and context with a training row. A dataset without
`date` is split by row (recorded as `split_by: "row"` in the card).

Training: epsilon-prediction diffusion (`veritwin.gen.diffusion.Diffusion`) with AdamW, linear
warm-up then cosine learning-rate decay, gradient clipping and EMA weights. With probability
--prefix-prob a sample gets a random known prefix (start step s in 1..T-1): its conditioning
carries the known-prefix flag and the state at s (from `states` if the dataset has them, else
`veritwin.gen.conditioning.nominal_states`), and the loss down-weights the prefix entries, so
the model learns to complete executed prefixes (inpainting at replanning time).

At the end the EMA model is saved with `veritwin.gen.registry.save_model` (checkpoint plus
`<out>.card.json`), and the twin-feasibility rate of --eval-samples samples per held-out day on
--eval-days distinct held-out dates (one dataset row per date, before any repair) is measured with
the digital twin when it is available.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from veritwin.gen.conditioning import (
    D_GLOB,
    D_SEQ,
    build_condition_batch,
    day_context_from_arrays,
    nominal_states,
)
from veritwin.gen.denoiser import DenoiserConfig, TrajectoryDenoiser
from veritwin.gen.diffusion import EMA, Diffusion
from veritwin.gen.planner import GenerativeProposer, resolve_device
from veritwin.gen.registry import save_model
from veritwin.gen.scaling import ActionScaler
from veritwin.schema import D_C, D_U, D_X
from veritwin.spec import DEFAULT_SPEC_PATH, PlantSpec, load_spec

REQUIRED_KEYS = ("u", "ctx", "x0", "allowed", "quota", "deadline")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/expert/dataset_v1.npz"))
    p.add_argument("--out", type=Path, default=Path("models/gen_v1.pt"))
    p.add_argument("--spec", type=Path, default=DEFAULT_SPEC_PATH)
    p.add_argument("--device", default="auto", help="auto | cpu | mps | cuda")
    p.add_argument("--seed", type=int, default=0)
    # optimisation
    p.add_argument("--steps", type=int, default=20_000, help="optimiser steps")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--prefix-prob", type=float, default=0.5)
    p.add_argument("--known-weight", type=float, default=0.1)
    p.add_argument("--max-minutes", type=float, default=0.0, help="wall-clock cap, 0 = none")
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument(
        "--patience", type=int, default=0,
        help="stop when the held-out loss has not improved by --min-delta (relative) for this "
             "many consecutive log points; 0 = never stop early",
    )
    p.add_argument(
        "--min-delta", type=float, default=0.01, help="relative improvement for --patience"
    )
    p.add_argument("--val-batches", type=int, default=4, help="fixed batches in the held-out loss")
    # model
    p.add_argument("--n-train-steps", type=int, default=100)
    p.add_argument("--base-channels", type=int, default=64)
    p.add_argument("--channel-mults", default="1,2,4")
    p.add_argument("--res-per-level", type=int, default=2)
    p.add_argument("--emb-dim", type=int, default=128)
    p.add_argument("--attn-heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.0)
    # data split and evaluation
    p.add_argument(
        "--val-days", type=int, default=20,
        help="distinct dates held out (all rows of each); at least one date stays for training",
    )
    p.add_argument(
        "--val-frac", type=float, default=0.0,
        help="if > 0, hold out round(val_frac x distinct dates) dates instead of --val-days",
    )
    p.add_argument(
        "--eval-days", type=int, default=20,
        help="held-out dates evaluated in the twin (one row per date)",
    )
    p.add_argument("--eval-samples", type=int, default=64, help="samples per evaluated date")
    p.add_argument("--sample-steps", type=int, default=20)
    p.add_argument("--twin-params", type=Path, default=Path("params/twin_params_v1.json"))
    p.add_argument("--no-eval", action="store_true", help="skip the twin-feasibility evaluation")
    p.add_argument(
        "--allow-infeasible", action="store_true",
        help="train on all rows when no row is flagged feasible (recorded in the card)",
    )
    return p.parse_args(argv)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(
    path: Path, *, allow_infeasible: bool = False
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load the npz, check shapes, and keep only twin-feasible samples.

    Returns the (filtered) arrays and feasibility-filter statistics for the model card:
    n_rows_total, n_feasible (None when the dataset has no `feasible` flag), n_dropped,
    n_used and `feasibility_filter` ("applied", "absent" or "skipped_all_infeasible").
    A dataset whose `feasible` flags are all False (e.g. the twin rejected every expert plan
    after a twin / parameter mismatch) raises ValueError unless `allow_infeasible` is set, in
    which case every row is used and the card says so.
    """
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        raise ValueError(f"{path} lacks arrays {missing}")
    m, t = data["u"].shape[:2]
    expect = {
        "u": (m, t, D_U), "ctx": (m, t, D_C), "x0": (m, D_X), "allowed": (m, 3, t),
        "quota": (m, 3), "deadline": (m, 3),
    }
    for k, shape in expect.items():
        if data[k].shape != shape:
            raise ValueError(f"{k} has shape {data[k].shape}, expected {shape}")
    if "date" in data and data["date"].shape != (m,):
        raise ValueError(f"date has shape {data['date'].shape}, expected {(m,)}")
    stats: dict[str, Any] = {"n_rows_total": int(m), "n_feasible": None, "n_dropped": 0}
    feas = data.get("feasible")
    if feas is None:
        stats["feasibility_filter"] = "absent"
        print(f"warning: {path} has no `feasible` flags; using all {m} rows unfiltered",
              file=sys.stderr, flush=True)
    else:
        if feas.shape != (m,):
            raise ValueError(f"feasible has shape {feas.shape}, expected {(m,)}")
        keep = feas.astype(bool)
        n_feas = int(keep.sum())
        stats["n_feasible"] = n_feas
        if n_feas == 0:
            if not allow_infeasible:
                raise ValueError(
                    f"{path}: none of the {m} expert plans is flagged twin-feasible; refusing to "
                    "train on infeasible plans (check the twin / parameters, or pass "
                    "--allow-infeasible)"
                )
            stats["feasibility_filter"] = "skipped_all_infeasible"
            print(f"warning: training on {m} rows none of which is twin-feasible "
                  "(--allow-infeasible)", file=sys.stderr, flush=True)
        else:
            stats["feasibility_filter"] = "applied"
            stats["n_dropped"] = int(m - n_feas)
            data = {k: (v[keep] if v.ndim and v.shape[0] == m else v) for k, v in data.items()}
    stats["n_used"] = len(data["u"])
    return data, stats


# Calendar day used to rebuild a DayContext for a dataset without `date` (timestamps only).
PLACEHOLDER_DATE = "2025-01-01"


def calendar_day(value: Any) -> str:
    """ISO calendar day (YYYY-MM-DD, in the value's own offset) of a date-like value.

    Values that do not parse as dates are kept verbatim, so they still group exactly.
    """
    try:
        ts = pd.Timestamp(str(value))
        if pd.isna(ts):
            raise ValueError("NaT")
        return ts.strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        return str(value)


def day_keys(data: dict[str, np.ndarray]) -> tuple[np.ndarray, str]:
    """Split key per row and its kind: the calendar day of `date` ("date"), else the row ("row")."""
    m = len(data["u"])
    if "date" in data:
        return np.array([calendar_day(d) for d in data["date"]], dtype=str), "date"
    return np.array([f"row-{i}" for i in range(m)], dtype=str), "row"


@dataclass(frozen=True)
class DaySplit:
    """Train / held-out split by day. Row index arrays index the (feasible-filtered) dataset."""

    train_idx: np.ndarray       # [n_train] rows of training days, sorted
    val_idx: np.ndarray         # [n_val] every row of the held-out days, sorted
    heldout_days: np.ndarray    # [n_heldout_days] held-out day keys, in random order
    eval_idx: np.ndarray        # [n_heldout_days] one row per held-out day, same order
    n_train_days: int


def split_days(keys: np.ndarray, n_val: int, seed: int) -> DaySplit:
    """Random split on the distinct day keys: `n_val` days (clipped so that at least one day
    stays for training) go to the held-out set with all of their rows; no day is in both sets.

    `eval_idx` holds one randomly chosen row of each held-out day, in the random day order, so
    `eval_idx[:k]` evaluates k distinct held-out days.
    """
    keys = np.asarray(keys)
    days, inverse = np.unique(keys, return_inverse=True)
    inverse = inverse.reshape(-1)
    n_days = len(days)
    n_val = int(min(max(n_val, 0), max(n_days - 1, 0)))
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_days)
    held = order[:n_val]
    is_val = np.isin(inverse, held)
    eval_idx = np.array(
        [int(rng.choice(np.flatnonzero(inverse == d))) for d in held], dtype=np.int64
    )
    return DaySplit(
        train_idx=np.flatnonzero(~is_val),
        val_idx=np.flatnonzero(is_val),
        heldout_days=days[held],
        eval_idx=eval_idx,
        n_train_days=n_days - n_val,
    )


class BatchMaker:
    """Draws training batches (normalised plans, conditioning, known-prefix masks)."""

    def __init__(self, data: dict[str, np.ndarray], spec: PlantSpec, device: torch.device) -> None:
        self.spec = spec
        self.device = device
        self.data = data
        self.t_len = data["u"].shape[1]
        scaler = ActionScaler(spec)
        u_phys = scaler.clip_physical(data["u"])
        self.u_norm = torch.as_tensor(scaler.normalize(u_phys), dtype=torch.float32, device=device)
        states = data.get("states")
        if states is None or states.shape != (len(u_phys), self.t_len + 1, D_X):
            states = nominal_states(u_phys, data["x0"], data["ctx"], spec)
        self.states = states

    def make(
        self, idx: np.ndarray, start: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """u0 [B, T, D_U], seq [B, T, D_SEQ], glob [B, D_GLOB], known mask [B, T, 1] (bool)."""
        d = self.data
        x_start = self.states[idx, start]
        seq, glob = build_condition_batch(
            d["ctx"][idx], d["allowed"][idx], d["quota"][idx], d["deadline"][idx],
            x_start, start, self.spec,
        )
        known = np.arange(self.t_len)[None, :, None] < start[:, None, None]
        dev = self.device
        return (
            self.u_norm[torch.as_tensor(idx, device=dev)],
            torch.as_tensor(seq, device=dev),
            torch.as_tensor(glob, device=dev),
            torch.as_tensor(known, device=dev),
        )

    def sample(
        self, pool: np.ndarray, batch: int, prefix_prob: float, rng: np.random.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = rng.choice(pool, size=batch, replace=len(pool) < batch)
        start = np.where(
            rng.random(batch) < prefix_prob, rng.integers(1, self.t_len, size=batch), 0
        )
        return self.make(idx, start)


def build_model(args: argparse.Namespace) -> Diffusion:
    cfg = DenoiserConfig(
        d_seq=D_SEQ,
        d_glob=D_GLOB,
        base_channels=args.base_channels,
        channel_mults=tuple(int(c) for c in str(args.channel_mults).split(",") if c.strip()),
        res_per_level=args.res_per_level,
        emb_dim=args.emb_dim,
        attn_heads=args.attn_heads,
        dropout=args.dropout,
    )
    return Diffusion(TrajectoryDenoiser(cfg), n_train_steps=args.n_train_steps)


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Linear warm-up to 1, then cosine decay to 0.1."""
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    frac = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, frac)))


@torch.no_grad()
def validation_loss(
    diffusion: Diffusion, maker: BatchMaker, pool: np.ndarray, args: argparse.Namespace,
    n_batches: int = 4,
) -> float:
    """Held-out loss with fixed draws (same days, steps, noise every call); NaN without days."""
    if len(pool) == 0:
        return float("nan")
    rng = np.random.default_rng(12_345)
    gen = torch.Generator().manual_seed(12_345)
    dev = maker.device
    total = 0.0
    for _ in range(n_batches):
        u0, seq, glob, known = maker.sample(pool, args.batch_size, args.prefix_prob, rng)
        t = torch.randint(0, diffusion.n_train_steps, (u0.shape[0],), generator=gen).to(dev)
        noise = torch.randn(u0.shape, generator=gen).to(dev)
        total += float(
            diffusion.loss(u0, seq, glob, known, known_weight=args.known_weight, t=t, noise=noise)
        )
    return total / n_batches


def load_twin(spec: PlantSpec, params_path: Path) -> Any:
    """The digital twin (track E) with calibrated parameters if present, else nominal ones."""
    from veritwin.twin import model as twin_model
    from veritwin.twin import params as twin_params

    if params_path.exists():
        from veritwin.twin import versioning

        params = versioning.load_params(params_path)
    else:
        params = twin_params.TwinParams.from_spec(spec)
    return twin_model.TwinModel(spec, params)


def evaluate_twin_feasibility(
    spec: PlantSpec,
    diffusion: Diffusion,
    data: dict[str, np.ndarray],
    days_idx: np.ndarray,
    n_samples: int,
    *,
    device: torch.device,
    sample_steps: int,
    seed: int,
    twin_params: Path,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Share of raw samples (no repair) whose twin rollout has every active margin <= tol.

    `days_idx` holds one dataset row per evaluated day (see `DaySplit.eval_idx`). Each is planned
    from 00:00 with its dataset x0 on its own context. Returns a JSON-ready dict with `status`
    "ok", "twin_unavailable", "no_heldout_days" or "error".
    """
    if len(days_idx) == 0:
        return {"status": "no_heldout_days"}
    try:
        twin = load_twin(spec, twin_params)
    except ImportError as exc:
        return {"status": "twin_unavailable", "error": repr(exc)}
    proposer = GenerativeProposer(spec, diffusion=diffusion, device=device, steps=sample_steps)
    dates = data.get("date")
    per_day: list[float] = []
    try:
        for j, i in enumerate(days_idx):
            day = day_context_from_arrays(
                spec, data["ctx"][i], data["allowed"][i], data["quota"][i], data["deadline"][i],
                str(dates[i]) if dates is not None else PLACEHOLDER_DATE,
            )
            u = proposer.propose(day, data["x0"][i], n_samples, seed=seed + j)
            with torch.no_grad():
                res = twin.rollout(
                    torch.as_tensor(u, dtype=torch.float64),
                    torch.as_tensor(data["x0"][i], dtype=torch.float64),
                    torch.as_tensor(data["ctx"][i], dtype=torch.float64),
                    day,
                )
            if hasattr(res, "feasible"):    # the twin masks inactive margins itself
                ok = torch.as_tensor(res.feasible(tol))
            else:
                ok = torch.as_tensor(res.margins).detach().reshape(n_samples, -1).amax(1) <= tol
            per_day.append(float(ok.double().mean()))
    except Exception as exc:  # noqa: BLE001 - twin is another track's code; report, keep model
        return {"status": "error", "error": repr(exc), "per_day": per_day}
    rates = np.asarray(per_day)
    return {
        "status": "ok",
        "feasibility_rate": float(rates.mean()),
        "per_day": per_day,
        "days_with_a_feasible_sample": int((rates > 0).sum()),
        "n_days": len(per_day),
        "n_samples_per_day": int(n_samples),
        "tolerance": tol,
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    """Train, evaluate and save; returns the model card."""
    t_start = time.time()
    spec = load_spec(args.spec)
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    data, data_stats = load_dataset(args.data, allow_infeasible=args.allow_infeasible)
    if data["u"].shape[1] != spec.time.horizon_steps:
        raise ValueError(f"dataset T={data['u'].shape[1]} != horizon {spec.time.horizon_steps}")
    keys, split_by = day_keys(data)
    n_val_days = (
        round(args.val_frac * len(np.unique(keys))) if args.val_frac > 0 else args.val_days
    )
    split = split_days(keys, n_val_days, args.seed)
    train_idx, val_idx = split.train_idx, split.val_idx
    if set(keys[train_idx]) & set(keys[val_idx]):    # guaranteed by split_days; never leak a day
        raise RuntimeError("a day is in both the training and the held-out set")
    eval_idx = split.eval_idx[: max(args.eval_days, 0)]
    maker = BatchMaker(data, spec, device)

    diffusion = build_model(args).to(device)
    ema = EMA(diffusion, args.ema_decay)
    opt = torch.optim.AdamW(diffusion.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, args.steps, args.warmup)
    )
    wall_cap = t_start + 60.0 * args.max_minutes if args.max_minutes > 0 else math.inf
    history: list[dict[str, float]] = []
    run_loss = torch.zeros((), device=device)
    n_run = 0
    steps_done = 0
    best_val = math.inf
    bad_logs = 0
    stopped_early = False
    diffusion.train()
    try:
        for step in range(args.steps):
            u0, seq, glob, known = maker.sample(train_idx, args.batch_size, args.prefix_prob, rng)
            loss = diffusion.loss(u0, seq, glob, known, known_weight=args.known_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(diffusion.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            ema.update(diffusion)
            run_loss = run_loss + loss.detach()
            n_run += 1
            steps_done = step + 1
            last = steps_done == args.steps or time.time() > wall_cap
            if steps_done % args.log_every == 0 or last:
                rec = {
                    "step": steps_done,
                    "loss": float(run_loss) / n_run,
                    "val_loss": validation_loss(
                        ema.shadow, maker, val_idx, args, n_batches=args.val_batches
                    ),
                    "lr": float(sched.get_last_lr()[0]),
                    "elapsed_s": round(time.time() - t_start, 1),
                }
                history.append(rec)
                print(json.dumps(rec), flush=True)
                run_loss = torch.zeros((), device=device)
                n_run = 0
                v = rec["val_loss"]
                if args.patience > 0 and math.isfinite(v):
                    if v < best_val * (1.0 - args.min_delta):
                        best_val, bad_logs = v, 0
                    else:
                        bad_logs += 1
                        if bad_logs >= args.patience:
                            print(f"held-out loss plateaued (best {best_val:.5f}); stopping",
                                  file=sys.stderr, flush=True)
                            stopped_early = True
                            last = True
            if last:
                break
    except KeyboardInterrupt:
        print("interrupted; saving the EMA model so far", file=sys.stderr, flush=True)
    train_s = time.time() - t_start

    model = ema.shadow.eval()
    if args.no_eval:
        evaluation: dict[str, Any] = {"status": "skipped"}
    else:
        evaluation = evaluate_twin_feasibility(
            spec, model, data, eval_idx, args.eval_samples,
            device=device, sample_steps=args.sample_steps, seed=args.seed,
            twin_params=args.twin_params,
        )
        evaluation["eval_days"] = [str(k) for k in keys[eval_idx]]
        evaluation["eval_rows"] = [int(i) for i in eval_idx]
    meta = {
        "training_data_sha256": file_sha256(args.data),
        "settings": vars(args),
        "dataset": {
            "path": str(args.data),
            "n_samples_used": len(data["u"]),
            **data_stats,
            "split_by": split_by,
            "n_train": len(train_idx),
            "n_heldout": len(val_idx),
            "n_train_dates": split.n_train_days,
            "n_heldout_dates": len(split.heldout_days),
            "heldout_dates": sorted(str(d) for d in split.heldout_days),
        },
        "training": {
            "steps_done": steps_done,
            "device": str(device),
            "wall_s": round(train_s, 1),
            "stopped_early": stopped_early,
            "best_val_loss": best_val if math.isfinite(best_val) else None,
            "final_loss": history[-1]["loss"] if history else None,
            "final_val_loss": history[-1]["val_loss"] if history else None,
            "history": history,
        },
        "twin_feasibility_before_repair": evaluation,
    }
    return save_model(args.out, model, meta)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    card = train(args)
    summary = {
        "out": str(args.out),
        "sha256": card["sha256"],
        "n_params": card["n_params"],
        "steps_done": card["meta"]["training"]["steps_done"],
        "twin_feasibility_before_repair": {
            k: v for k, v in card["meta"]["twin_feasibility_before_repair"].items()
            if k not in ("per_day", "eval_rows")
        },
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
