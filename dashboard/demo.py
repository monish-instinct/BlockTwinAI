"""Build a self-contained demo run for the dashboard from the real VeriTwin components.

Used when no closed-loop run (``scripts/run_closed_loop.py``) is on disk yet, by the smoke test
and by the "Build demo run" button. Everything is computed, nothing is mocked:

1. twin rollout of a load-following plan on a hot day, then a deliberately *violating* variant
   (chillers under-produce 10:00-15:00, so the cold-storage tank runs empty);
2. attribution (M5) of the earliest violation and bounded QP repair (M6) of that plan;
3. the repaired plan is committed (M10 encoding, EIP-712 approval, DecisionRegistry on the
   in-process eth-tester chain), loaded through the execution gate (M12) and executed on the
   emulated plant with hourly evidence attestation (M13);
4. outputs are written in the runner's layout: ``plans/<plan_id>.json`` (wire PlanPackage),
   ``plan_bundle.json``, ``repair.json``, ``ledger_log.json`` (``Ledger.export_log``),
   ``gate_log.json``, ``evidence.json``, ``telemetry.parquet``, ``daily_summary.json`` and the
   content-addressed ``artifacts/`` store.

Units follow ``veritwin.schema`` (kW, kW_th, degC, fractions, INR).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

DEMO_DATE = "2025-05-01"
DEMO_SEED = 1
OVER_DISCHARGE_STEPS = slice(40, 60)  # 10:00-15:00
OVER_DISCHARGE_KW = 200.0             # kW_th removed from the chiller command


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, bytes):
        return "0x" + obj.hex()
    return obj


def _write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(obj), indent=1, allow_nan=False))
    return path


def load_following_plan(spec: Any, ctx: np.ndarray) -> np.ndarray:
    """Plan [T, D_U] the nominal twin rates feasible: machines run early until their quotas are
    met, chillers follow the predicted cooling load (+5 kW_th standby gain, at least 130 kW_th
    so no unit sits in the min-PLR band), t_chws 7 degC, battery idle."""
    from veritwin.schema import D_U, A, C
    from veritwin.twin.params import TwinParams

    p = TwinParams.from_spec(spec)
    T = ctx.shape[0]
    u = np.zeros((T, D_U))
    u[:, A["t_chws_c"]] = 7.0
    u[0:64, A["run_m1"]] = 1.0
    u[24:76, A["run_m2"]] = 1.0
    u[24:68, A["run_m3"]] = 1.0
    p_run, p_idle, heat = (np.array(p.machine(k)) for k in ("p_run", "p_idle", "heat_frac"))
    run = u[:, [A["run_m1"], A["run_m2"], A["run_m3"]]]
    q_load = ctx[:, C["space_cooling_kw"]] + ((p_idle + (p_run - p_idle) * run) * heat).sum(1)
    u[:, A["q_ch_kw"]] = np.maximum(q_load + 5.0, 130.0)
    return u


def violating_variant(spec: Any, u: np.ndarray, steps: slice = OVER_DISCHARGE_STEPS
                      ) -> np.ndarray:
    """Copy of ``u`` whose chillers under-produce by 200 kW_th over ``steps`` (default
    10:00-15:00; the tank runs empty)."""
    from veritwin.schema import A

    v = u.copy()
    v[steps, A["q_ch_kw"]] -= OVER_DISCHARGE_KW
    v[:, A["q_ch_kw"]] = np.clip(v[:, A["q_ch_kw"]], 0.0, spec.chillers.total_capacity_kw_th)
    return v


def _rollout_dict(twin: Any, u: np.ndarray, x0: np.ndarray, ctx: np.ndarray, day: Any
                  ) -> tuple[Any, dict[str, Any]]:
    """Twin rollout of one plan and a JSON-ready view (states, key outputs, margins)."""
    import torch

    with torch.no_grad():
        res = twin.rollout(torch.tensor(u)[None], x0, ctx, day)
    out = {
        "states": res.states[0].numpy(),
        "outputs": {k: v[0].numpy() for k, v in res.outputs.items()
                    if k in ("p_grid_kw", "p_chiller_kw", "q_load_kw", "q_tes_kw",
                             "q_unmet_kw", "pv_used_kw", "cost_inr")},
        "margins": res.margins[0].numpy(),
        "constraint_names": list(res.constraint_names),
        "report": res.report(0),
    }
    return res, out


def build_demo_run(out_dir: str | Path, *, date: str = DEMO_DATE, seed: int = DEMO_SEED,
                   execute: bool = True, attest_hours: int | None = None) -> Path:
    """Compute the demo run into ``out_dir`` (created) and return it. Takes ~10-30 s on CPU
    (twin rollouts, QP repair, eth-tester chain, 96 emulator steps when ``execute``).
    ``attest_hours`` limits the on-chain hourly attestations to the first N hours (each
    eth-tester transaction costs ~1 s; None = all 24)."""
    import torch

    from veritwin.baselines.rule_based import RuleBasedController
    from veritwin.context.scenarios import make_day
    from veritwin.repair.repair import BoundedRepair
    from veritwin.spec import load_spec
    from veritwin.twin.model import TwinModel, initial_state

    t_start = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    spec = load_spec()
    day = make_day(spec, date, seed=seed, forecast_noise=False)
    ctx = day.context_array()
    x0 = initial_state(spec)
    twin = TwinModel(spec)

    # -- 1. violating plan, attribution, bounded repair --------------------------------------
    good_u = load_following_plan(spec, ctx)
    bad_u = violating_variant(spec, good_u)
    _, bad_view = _rollout_dict(twin, bad_u, x0, ctx, day)
    t0 = time.perf_counter()
    repairer = BoundedRepair(twin, spec, mode="qp")
    outcome = repairer.repair(bad_u, day, x0, ctx, 0)
    repair_wall = time.perf_counter() - t0
    fixed_u = outcome.u if outcome.feasible else good_u
    fixed_res, fixed_view = _rollout_dict(twin, fixed_u, x0, ctx, day)
    atts = []
    for a in outcome.attributions:
        d = a.summary()
        d["scores"] = np.asarray(a.scores)
        atts.append(d)
    _write_json(out / "repair.json", {
        "format": "veritwin.repair_demo/1",
        "date": date,
        "description": "Chillers under-produce by 200 kW_th 10:00-15:00 (tank runs empty); "
                       "attribution-guided bounded QP repair.",
        "u_violating": bad_u,
        "u_repaired": outcome.u,
        "repaired_feasible": bool(outcome.feasible),
        "violating": bad_view,
        "repaired": fixed_view,
        "attributions": atts,
        "outcome": outcome.summary(),
        "full_day_step_evals": int(spec.time.horizon_steps),
        "repair_wall_s": repair_wall,
    })

    # -- 2. commit, gate, execute -------------------------------------------------------------
    from veritwin.gate import ExecutionGate
    from veritwin.governance import (
        ApprovalPolicy,
        Authoriser,
        CommitBundle,
        commit_package,
        day_start_ts,
        step_ts,
        text_digest,
    )
    from veritwin.ledger.artifacts import ArtifactStore
    from veritwin.ledger.chain import Ledger

    safe = RuleBasedController(spec).plan(day, x0, 0)
    model_hash = text_digest("veritwin.dashboard.demo_model")
    bundle = CommitBundle.from_rollout(
        fixed_u, fixed_res, start_step=0, model_hash=model_hash,
        twin_version=twin.version(), date=date,
        inputs={"date": date, "seed": seed, "x0": [float(v) for v in x0], "start_step": 0},
    )
    ledger = Ledger.connect("tester")
    ledger.deploy(approvers=("approver0", "approver1"))
    store = ArtifactStore(out / "artifacts")
    auth = Authoriser.for_ledger(ledger, ledger.accounts["approver0"], spec, store=store,
                                 policy=ApprovalPolicy(require_safe_cost=False))
    day0 = day_start_ts(spec, date)
    # day=: the INPUTS artifact carries the replay section, so the gate can re-run the twin
    pkg = auth.sign(bundle, valid_from=day0, valid_to=day0 + 86_400, revision=0, force=True,
                    day=day)
    commit_package(ledger, pkg)
    gate = ExecutionGate(ledger, store, spec, safe_schedule=safe)
    gate.register_twin(twin)  # the twin version the plan was rated with (report re-run)
    decision = gate.load(pkg, now_ts=step_ts(spec, date, 0) + 1)
    plans_dir = out / "plans"
    plans_dir.mkdir(exist_ok=True)
    (plans_dir / f"{pkg.plan_id}.json").write_text(pkg.to_json())
    _write_json(out / "plan_bundle.json", {
        "format": "veritwin.plan_bundle/1",
        "plan_id": pkg.plan_id,
        "date": date,
        "start_step": 0,
        "u": fixed_u,
        "states": bundle.states,
        "outputs": bundle.outputs,
        "report": bundle.report,
        "margins": fixed_view["margins"],
        "constraint_names": fixed_view["constraint_names"],
        "safe_u": safe,
        "stats": {"repair": outcome.summary()},
        "gate_decision": decision.to_dict(),
    })

    if execute and decision.ok:
        _execute(spec, day, gate, ledger, store, pkg, out, date, attest_hours)
    ledger.export_log(out / "ledger_log.json")
    gate.export_log(out / "gate_log.json")
    _write_json(out / "demo_meta.json", {"built_at": time.time(), "date": date, "seed": seed,
                                        "wall_s": time.perf_counter() - t_start})
    return out


def _execute(spec: Any, day: Any, gate: Any, ledger: Any, store: Any, pkg: Any, out: Path,
             date: str, attest_hours: int | None = None) -> None:
    """Run the day on the emulator through the gate, monitor and attest hourly."""
    from veritwin.context.tariff import TariffModel
    from veritwin.data.telemetry import TelemetryStore
    from veritwin.governance import step_ts
    from veritwin.monitor import ExecutionMonitor
    from veritwin.plant.emulator import PythonPlant

    plant = PythonPlant(spec)
    plant.reset(day, seed=0)
    mon = ExecutionMonitor(spec, store=store)
    mon.set_plan(pkg)
    tel = TelemetryStore()
    T = int(spec.time.horizon_steps)
    sph = max(60 // int(spec.time.step_minutes), 1)
    for t in range(T):
        u = gate.dispatch(t, now_ts=step_ts(spec, date, t) + 1)
        m = plant.step(u)
        tel.append(m)
        mon.record(t, m)
        if (t + 1) % sph == 0 and (attest_hours is None or t // sph < attest_hours):
            mon.attest_hour(ledger, t // sph, wait=False)
    ledger.wait_pending()
    gate.close()
    df = tel.to_frame()
    if "t" not in df.columns:
        df.insert(0, "t", np.arange(len(df)))
    if "day" not in df.columns:
        df.insert(0, "day", 0)
    df.to_parquet(out / "telemetry.parquet")
    hours = sorted({mon.hour_of(e.t) for e in mon.evidence})
    _write_json(out / "evidence.json", {
        "format": "veritwin.evidence/1",
        "hours": [h.to_dict() for hr in hours for h in mon.hour_evidence(hr)],
        "summary": mon.summary(),
    })
    # daily summary in the simulate_day layout (subset of fields)
    dt = float(spec.time.dt_h)
    p_grid = df["p_grid_kw"].to_numpy()
    cost = TariffModel(spec).day_cost(p_grid, df.index)
    units = {f"units_{m}": float(df[f"units_{m}"].iloc[-1]) for m in ("m1", "m2", "m3")}
    total_units = sum(units.values())
    day_rec: dict[str, Any] = {
        "day": 0, "date": date,
        "grid_kwh": float(p_grid.sum() * dt),
        "pv_used_kwh": float(df["p_pv_kw"].sum() * dt),
        "chillers_kwh": float((df["p_chiller1_kw"] + df["p_chiller2_kw"]).sum() * dt),
        "units_total": total_units,
        "grid_kwh_per_unit": float(p_grid.sum() * dt / max(total_units, 1e-9)),
        "energy_inr": float(cost["energy_inr"]), "demand_inr": float(cost["demand_inr"]),
        "total_inr": float(cost["total_inr"]),
        "inr_per_unit": float(cost["total_inr"] / max(total_units, 1e-9)),
        "peak_kw": float(p_grid.max()),
        "co2_kg": float((p_grid * day.actual["co2_kg_per_kwh"].to_numpy()).sum() * dt),
        "unmet_cooling_kwh_th": float(df["q_unmet_kw"].sum() * dt),
        **units,
    }
    for m in ("m1", "m2", "m3"):
        day_rec[f"quota_{m}"] = float(day.quotas[m])
        day_rec[f"quota_met_{m}"] = bool(units[f"units_{m}"] >= day.quotas[m])
    day_rec["out_of_band_steps"] = len(mon.out_of_band_steps())
    _write_json(out / "daily_summary.json", {
        "run": {"name": out.name, "controller": "veritwin (dashboard demo)",
                "weather": "synthetic", "start_date": date, "days": 1, "ledger": True},
        "days": [day_rec],
    })
