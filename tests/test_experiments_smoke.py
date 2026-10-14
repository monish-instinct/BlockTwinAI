"""Fast smoke tests of the experiment scripts (experiments/x*_*.py)."""

from __future__ import annotations

from pathlib import Path


def test_x5_overhead_smoke(tmp_path: Path) -> None:
    """X5 on the in-process chain: one day with one re-plan, then the summary tables/figures."""
    from experiments import x5_overhead as x5

    meta = x5.run("tester", 1, None, 48, "smoke", out_dir=tmp_path)
    assert meta["deploy_gas"] > 0
    rows = x5.summarise(tmp_path)
    by = {r["metric"]: r for r in rows}
    assert by["gas per day"]["mean"] > 0
    assert by["transactions per day"]["mean"] == 2 + 2 + 2 + 24  # commits, markExecuting, closes, attests
    assert by["dispatch per step (incl. on-chain isExecutable)"]["n"] == 96
    for name in ("x5_headline.csv", "x5_headline.json", "x5_latency.png"):
        assert (tmp_path / name).exists()


def test_x2_energy_smoke(tmp_path: Path) -> None:
    """X2: one day of B1 in closed loop (plan once a day), then the tables and figures."""
    from experiments import x2_energy as x2

    x2.main(["--methods", "b1", "--days", "1", "--replan-every", "0", "--out", str(tmp_path)])
    df = __import__("pandas").read_csv(tmp_path / "runs" / "b1" / "daily_summary.csv")
    assert len(df) == 1 and df["units_total"].iloc[0] > 0
    assert {"total_inr_adj", "grid_kwh_per_unit_adj"} <= set(df.columns)
    for name in ("x2_summary.csv", "x2_summary.json", "x2_paired.csv", "x2_kpis.png"):
        assert (tmp_path / name).exists()


def test_x1_repair_smoke(tmp_path: Path) -> None:
    """X1: one (day, start=64) instance with 3 candidates from a tiny untrained generator,
    every method, then the tables, figure and README."""
    import json

    import torch

    from experiments import x1_repair as x1
    from experiments.common import write_json
    from veritwin.gen.denoiser import DenoiserConfig, TrajectoryDenoiser
    from veritwin.gen.diffusion import Diffusion
    from veritwin.gen.registry import model_hash, save_model

    torch.manual_seed(0)
    cfg = DenoiserConfig(base_channels=8, channel_mults=(1, 2), res_per_level=1, emb_dim=16,
                         attn_heads=2)
    model = tmp_path / "tiny.pt"
    save_model(model, Diffusion(TrajectoryDenoiser(cfg), n_train_steps=20), {})
    st = x1.Settings(model=str(model), n=3, n_inpaint=2)
    x1.init_worker(st, threads=1)
    date = x1.evaluation_dates(1, st.seed)[0]
    res = x1.run_instance(date, 0, 64)
    assert set(res["methods"]) == set(x1.METHODS)
    for m, d in res["methods"].items():
        assert len(d["candidates"]) == 3 and 0.0 <= d["yield"] <= 1.0
        assert d["total_step_evals"] >= res["shared_step_evals"] == 3 * 32
        if m == "rejection":
            assert d["method_step_evals"] == 0
    write_json(tmp_path / "raw" / f"{date}_s64.json", res)
    out = x1.aggregate(tmp_path, st, model_hash(model), [date], [64],
                       {"settings": st.key(), "model_hash": model_hash(model), "device": "cpu",
                        "command": "smoke", "workers": 1, "total_wall_min": 0.0,
                        "finished_utc": "smoke"}, [])
    assert out["n_instances"] == 1
    for name in ("x1_summary.csv", "x1_headline.json", "x1_instances.csv", "README.md",
                 "x1_summary_start_all.png"):
        assert (tmp_path / name).exists()
    assert json.loads((tmp_path / "x1_meta.json").read_text())["dates"] == [date]


def test_x4_security_smoke(tmp_path: Path) -> None:
    """X4: one honest rule-based day through the gate, one trial each of three attacks."""
    import json

    from experiments import x4_security as x4

    x4.main(["--days", "1", "--trials", "1", "--planner", "rule", "--post-steps", "2",
             "--attacks", "tampered_setpoint,stale_revision_replay,forged_report_signed",
             "--out", str(tmp_path)])
    s = json.loads((tmp_path / "x4_summary.json").read_text())
    assert s["honest"]["steps"] == 96 and s["honest"]["steps_safe"] == 0
    for row in s["attacks"]:
        assert row["trials"] == 1 and row["detected"] == 1, row
    for name in ("x4_attacks.csv", "x4_trials.csv", "x4_honest_steps.csv", "x4_detection.png"):
        assert (tmp_path / name).exists()


def test_x3_faults_metrics_smoke() -> None:
    """X3: fault schedule and metric code on a hand-made telemetry frame (no simulation)."""
    import numpy as np
    import pandas as pd

    from experiments import x3_faults as x3
    from veritwin.spec import load_spec

    spec = load_spec()
    faults = x3.fault_schedule(spec, 14)
    kinds = {f.kind for f in faults}
    assert kinds == {"chiller_fouling", "machine_breakdown", "pv_derate"}
    assert sum(f.kind == "machine_breakdown" for f in faults) == 2
    assert set(x3.faults_by_day(faults)) == {f.day for f in faults}

    T = spec.time.horizon_steps
    n = 2 * T
    idx = pd.date_range("2025-04-07 00:15", periods=n, freq="15min", tz="Asia/Kolkata")
    frame = pd.DataFrame({
        "day": np.repeat([0, 1], T), "t": np.tile(np.arange(T), 2),
        "q_unmet_kw": 0.0, "t_chws_c": 7.0, "p_grid_kw": 300.0, "tes_soc": 0.5, "bat_soc": 0.5,
    }, index=idx)
    frame.iloc[T + 10: T + 13, frame.columns.get_loc("q_unmet_kw")] = 50.0  # 3 unmet steps
    viol = x3.plant_violations(frame, spec)
    assert int(viol["unmet"].sum()) == 3 and int(viol["any"].sum()) == 3
    assert abs(viol["unmet_kwh_th"].sum() - 3 * 50.0 * spec.time.dt_h) < 1e-9
    hourly = pd.DataFrame({"meas_chiller": 100.0, "pred_chiller": 80.0, "day": 0},
                          index=pd.date_range("2025-04-07", periods=48, freq="h"))
    rn = x3.rolling_nmbe(hourly)
    assert np.isnan(rn.iloc[0]) and abs(rn.iloc[-1] - 100 * 24 * 20 / (23 * 100)) < 1e-9
    one = [x3.FaultSpec("b", "machine_breakdown", "m1", 1, 8, 12, 0.0)]
    rec = x3.recovery_times(viol, one, spec, hourly)
    assert rec[0]["recovery_h"] == 1.25 and not rec[0]["censored"]  # onset 8, nominal from 13
    ci = x3.mean_ci([1.0, 2.0, 3.0])
    assert ci["lo"] < 2.0 < ci["hi"]


def test_x6_ablations_smoke(tmp_path: Path) -> None:
    """X6 (d): an infeasible, committed plan is refused by the gate and loads once the report
    check is off; the (a)/(b) summariser pairs ablations with the full method."""
    import torch

    from experiments import x6_ablations as X6
    from tests.test_gate import make_env
    from veritwin.twin.model import initial_state

    env = make_env(tmp_path)
    u_bad = env.u.copy()
    u_bad[:, 0] = 0.0  # chillers off all day: infeasible
    with torch.no_grad():
        res = env.twin.rollout(torch.tensor(u_bad)[None], initial_state(env.spec),
                               env.day.context_array(), env.day)
    pkg = env.package(bundle=env.bundle(u=u_bad, result=res))
    assert not env.gate().load(pkg, env.ts(0)).ok
    norep = X6.no_report_check_gate_cls()(env.ledger, env.store, env.spec,
                                          safe_schedule=env.safe)
    assert norep.load(pkg, env.ts(0)).ok
    assert X6.forge_report({"feasible": False, "max_margin": 3.0})["feasible"] is True
    recs = [{"method": m, "date": "d", "start": 0, **{k: float(i) for k in X6.AB_METRICS}}
            for i, m in enumerate(X6.REPAIR_METHODS)]
    summ = X6.summarise_ab(recs)
    assert len(summ["table"]) == len(X6.REPAIR_METHODS) and summ["paired"]
