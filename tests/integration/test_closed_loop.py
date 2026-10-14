"""Closed loop (INT-b): one synthetic day with the ledger on (in-process chain), for the
rule-based controller and for VeriTwinPlanner (tiny untrained generator, small N).

Checks, from the files the run exported (not from in-memory state):
- no gate refusals and no alarms on honest plans, every step dispatched from a committed plan;
- every dispatched setpoint equals the committed leaf value and its Merkle proof verifies
  against the root in the exported ``PlanCommitted`` event; the committed report artifact hashes
  to the on-chain report hash and says feasible;
- every executed hour has an ``EvidenceAttested`` event whose root equals the root recomputed
  from the exported evidence leaves (4 steps per hour);
- re-plans closed the previous plan: every committed plan ends CLOSED on chain;
- production quotas met; the daily summary is written.
Offline (eth-tester backend, synthetic weather).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tests.gen.synth import make_tiny_diffusion
from veritwin.baselines.rule_based import RuleBasedController
from veritwin.context.scenarios import make_days
from veritwin.gen.registry import save_model
from veritwin.governance import PlanPackage
from veritwin.ledger.artifacts import ArtifactStore
from veritwin.ledger.encoding import EvidenceLeaf, evidence_root
from veritwin.ledger.merkle import from_hex, to_hex, verify
from veritwin.planner import VeriTwinPlanner, planner_view, quantise
from veritwin.runner import RunResult, load_twin, run_closed_loop
from veritwin.schema import ACTIONS, DayContext
from veritwin.spec import PlantSpec, load_spec

DATE = "2025-05-01"


@pytest.fixture(scope="module")
def spec() -> PlantSpec:
    return load_spec()


@pytest.fixture(scope="module")
def days(spec: PlantSpec) -> list[DayContext]:
    return make_days(spec, DATE, 1, seed=0, weather="synthetic")


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An untrained tiny generator checkpoint (the real one may still be training)."""
    path = tmp_path_factory.mktemp("model") / "tiny.pt"
    save_model(path, make_tiny_diffusion(), {"settings": {"untrained": True}})
    return path


def _events(out: Path) -> list[dict]:
    return json.loads((out / "ledger_log.json").read_text())["events"]


def check_run(res: RunResult, spec: PlantSpec, n_days: int) -> None:
    """Every assertion of the module docstring, from the exported files."""
    out = res.out_dir
    T, sph = spec.time.horizon_steps, 60 // spec.time.step_minutes

    # summary written, quotas met --------------------------------------------------------
    doc = json.loads((out / "daily_summary.json").read_text())
    assert len(doc["days"]) == n_days
    summ = pd.read_csv(out / "daily_summary.csv")
    assert summ["all_quotas_met"].all(), summ.filter(like="units_").to_dict()
    assert {"grid_kwh", "total_inr", "peak_kw", "co2_kg", "replans_scheduled",
            "time_plan_mean_s"} <= set(summ.columns)

    # no gate blocks, no alarms, every step from a committed plan ------------------------------
    gate = json.loads((out / "gate_log.json").read_text())
    assert gate["stats"]["loads"] == gate["stats"]["loads_ok"] >= 1
    assert gate["stats"]["refusals_by_reason"] == {}
    assert gate["alarms"] == []
    disp = pd.read_csv(out / "dispatch.csv")
    assert len(disp) == n_days * T
    assert (disp["source"] == "plan").all()

    # every executed setpoint is provably committed -------------------------------------------
    events = _events(out)
    committed = {e["args"]["planId"]: e["args"] for e in events if e["event"] == "PlanCommitted"}
    store = ArtifactStore(out / "artifacts")
    packages: dict[str, PlanPackage] = {}
    ucols = [f"u_{a}" for a in ACTIONS]
    for row in disp.itertuples(index=False):
        pid = row.plan_id
        assert pid in committed, f"step {row.t} dispatched from uncommitted plan {pid}"
        if pid not in packages:
            pkg = PlanPackage.from_json((out / "plans" / f"{pid}.json").read_text())
            c = pkg.plan_commitment(horizon=T)
            ev = committed[pid]
            assert to_hex(c.root) == ev["root"]
            assert "0x" + c.meta.report_hash.hex() == ev["reportHash"]
            assert "0x" + c.meta.model_hash.hex() == ev["modelHash"]
            assert "0x" + c.meta.twin_version.hex() == ev["twinVersion"]
            report = store.get(ev["reportHash"][2:])
            assert hashlib.sha256(report).hexdigest() == ev["reportHash"][2:]
            assert json.loads(report)["feasible"] is True
            packages[pid] = pkg
        pkg = packages[pid]
        c = pkg.plan_commitment(horizon=T)
        u = np.array([getattr(row, k) for k in ucols])
        np.testing.assert_array_equal(u, c.setpoint(row.t))  # exactly the committed value
        proof = [from_hex(p) for p in pkg.commitment["step_proofs"][str(row.t)]]
        assert verify(proof, from_hex(committed[pid]["root"]), c.step_leaf(row.t).hash())

    # hourly evidence attested on chain, roots re-computable from the exported leaves ---------
    attested = {(e["args"]["planId"], int(e["args"]["hourIndex"])): e["args"]
                for e in events if e["event"] == "EvidenceAttested"}
    evidence = json.loads((out / "evidence.json").read_text())
    assert len(evidence) >= 24 * n_days
    per_hour: dict[tuple[int, int], int] = {}
    for h in evidence:
        leaves = [EvidenceLeaf.from_dict(x) for x in h["leaves"]]
        key = (h["plan_id"], h["hour"])
        assert key in attested, f"hour {h['hour']} of {h['plan_id']} not attested"
        assert attested[key]["evidenceRoot"] == to_hex(evidence_root(leaves))
        assert int(attested[key]["nSteps"]) == len(leaves)
        per_hour[(h["day"], h["hour"])] = per_hour.get((h["day"], h["hour"]), 0) + len(leaves)
    assert len(per_hour) == 24 * n_days and set(per_hour.values()) == {sph}

    # re-plans closed the previous plan; nothing is left open --------------------------------
    plans = json.loads((out / "plans.json").read_text())
    assert len(committed) == sum(p["committed"] for p in plans) >= T // 16
    closed = {e["args"]["planId"] for e in events
              if e["event"] == "PlanStatusChanged" and int(e["args"]["to"]) == 3}
    assert set(committed) == closed
    assert set(res.meta["final_plan_status"].values()) == {"CLOSED"}


def test_rule_based_closed_loop(spec: PlantSpec, days: list[DayContext],
                                tmp_path: Path) -> None:
    res = run_closed_loop(spec, days, RuleBasedController(spec), ledger=True,
                          out_dir=tmp_path / "rule", seed=0)
    check_run(res, spec, len(days))
    assert all(p["source"] == "controller" for p in res.plans)


def test_veritwin_closed_loop(spec: PlantSpec, days: list[DayContext], tiny_model: Path,
                              tmp_path: Path) -> None:
    torch.manual_seed(0)
    twin = load_twin(spec)
    planner = VeriTwinPlanner(spec, twin, model_path=tiny_model, device="cpu", n=2,
                              max_repairs=1, repair_kwargs={"rounds": 1}, gen_steps=4,
                              gen_resample=1, seed=0)
    res = run_closed_loop(spec, days, planner, ledger=True, twin=twin,
                          out_dir=tmp_path / "veritwin", seed=0)
    check_run(res, spec, len(days))
    plans = res.plans
    assert plans and all(p["stats"]["n"] == 2 for p in plans)
    for p in plans:  # honest bookkeeping of the planning pipeline
        st = p["stats"]
        assert st["feasible_after_repair"] <= st["n"]
        assert st["step_evals"] > 0 and st["timings_s"]["total"] > 0
        assert p["fallback"] == (st["feasible_after_repair"] == 0)
    # the planner saw only the forecast: its view's actuals are the forecast frame
    view = planner_view(days[0])
    assert view.actual is view.frame and view.faults == ()


def test_quantise_matches_fixed_point() -> None:
    rng = np.random.default_rng(0)
    u = rng.uniform(-300, 700, size=(96, len(ACTIONS)))
    q = quantise(u)
    from veritwin.ledger.encoding import from_fixed, to_fixed
    back = np.array([[from_fixed(to_fixed(v)) for v in r] for r in q])
    np.testing.assert_array_equal(q, back)


def test_without_ledger_dispatches_the_quantised_plan(spec: PlantSpec, days: list[DayContext],
                                                      tmp_path: Path) -> None:
    """Ledger off: plans go straight to the plant (still quantised, still monitored)."""
    res = run_closed_loop(spec, days, RuleBasedController(spec), ledger=False,
                          out_dir=tmp_path / "noledger", validation_window=0)
    assert res.ledger_log is None and res.gate_stats is None
    disp = res.dispatch
    assert len(disp) == spec.time.horizon_steps and (disp["source"] == "plan").all()
    u = disp[[f"u_{a}" for a in ACTIONS]].to_numpy()
    np.testing.assert_array_equal(u, quantise(u))
    assert res.summary["all_quotas_met"].all()
    assert int(res.summary["monitor_n_evidence"].iloc[0]) == spec.time.horizon_steps
    assert (tmp_path / "noledger" / "daily_summary.json").exists()
