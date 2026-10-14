"""Smoke tests of the dashboard (M16): data loading, offline audit, tamper detection, pages.

A small demo run (real twin, repair, eth-tester chain, gate, emulator; 2 attested hours) is
built once in a temp dir. Offline; takes about a minute.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from dashboard import audit as AU
from dashboard import data as D

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dashboard" / "app.py"
PAGES = ("Overview", "Plan", "Repair", "Ledger audit", "Approvals", "Experiments")


@pytest.fixture(scope="module")
def demo_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from dashboard.demo import build_demo_run

    return build_demo_run(tmp_path_factory.mktemp("dash") / "demo", attest_hours=2)


@pytest.fixture(scope="module")
def rd(demo_run: Path) -> D.RunData:
    return D.load_run(demo_run)


def _store(rd: D.RunData):
    from veritwin.ledger.artifacts import ArtifactStore

    return ArtifactStore(rd.artifacts_dir)


# ---- data loading -------------------------------------------------------------------------------


def test_existing_runs_load_without_errors() -> None:
    runs = D.discover_runs()
    for path in runs.values():
        r = D.load_run(path)
        assert not r.errors, r.errors
        D.run_kpis(r.days)
    D.all_runs_table(runs)
    for ex in D.discover_experiments():
        for obj in ex.tables.values():
            D.json_to_frame(obj)
        for df in ex.csvs.values():
            D.with_ci(df)


def test_missing_files_degrade_gracefully(tmp_path: Path) -> None:
    (tmp_path / "daily_summary.json").write_text("{not json")
    (tmp_path / "plans").mkdir()
    (tmp_path / "plans" / "x.json").write_text("[]")
    r = D.load_run(tmp_path)
    assert r.days is None and r.telemetry is None and not r.packages
    assert D.run_kpis(None) == {}
    assert D.discover_runs(tmp_path / "nope", tmp_path / "nope", tmp_path / "nope") == {}
    assert D.discover_experiments(tmp_path / "nope") == []


def test_demo_run_is_recognised(rd: D.RunData) -> None:
    assert rd.days is not None and len(rd.days) == 1
    assert rd.telemetry is not None and len(rd.telemetry) == 96
    assert len(rd.packages) == 1
    assert rd.ledger_log is not None and rd.gate_log is not None
    assert rd.evidence is not None and rd.repair is not None and rd.bundle is not None
    assert rd.artifacts_dir is not None
    k = D.run_kpis(rd.days)
    assert k["total_inr"] > 0 and k["peak_kw"] > 0
    rep = rd.repair
    assert rep["outcome"]["feasible"] and not rep["outcome"]["initially_feasible"]
    assert rep["attributions"][0]["constraint"] == "tes_soc_min"


def test_runner_style_lists_are_classified() -> None:
    assert D.classify_json([{"day": 0, "hour": 3, "plan_id": "0x", "leaves": []}]) == \
        "evidence_list"
    assert D.classify_json([{"plan_id": "0x", "gate_reason": "ok", "stats": {}}]) == \
        "plan_records"
    assert D.classify_json([{"kind": "load", "reason": "root_mismatch"}]) == "alarms"


# ---- audit --------------------------------------------------------------------------------------


def test_genuine_plan_reverifies(rd: D.RunData) -> None:
    pkg = rd.packages[0]
    res = AU.verify_package(pkg, rd.ledger_log, _store(rd), horizon=96)
    assert res.ok, [c for c in res.failed]
    assert all(res.step_ok.values()) and len(res.step_ok) == 96
    assert res.recomputed["R"] == res.onchain["root"]
    names = {c.name for c in res.checks}
    assert {"recomputed root = on-chain root", "step proofs verify", "meta proofs verify",
            "report sha256 = REPORT leaf", "EIP-712 approver signature"} <= names


def test_tampered_setpoint_is_rejected(rd: D.RunData) -> None:
    pkg = rd.packages[0]
    bad = AU.tamper_package(pkg, 50, 0, 25.0)
    res = AU.verify_package(bad, rd.ledger_log, _store(rd), horizon=96)
    assert not res.ok
    assert res.step_ok[50] is False
    assert all(ok for t, ok in res.step_ok.items() if t != 50)
    failed = {c.name for c in res.failed}
    assert "recomputed root = on-chain root" in failed and "step proofs verify" in failed


def test_consistently_forged_package_still_fails(rd: D.RunData) -> None:
    """The attacker rebuilds roots and proofs for the altered leaves: the stored values are
    self-consistent, but they no longer match the root on chain."""
    from veritwin.ledger.encoding import PlanCommitment

    bad = AU.tamper_package(rd.packages[0], 60, 1, 1.0)
    forged = PlanCommitment.from_dict(bad["commitment"]).to_dict(with_proofs=True)
    bad["commitment"] = forged
    res = AU.verify_package(bad, rd.ledger_log, _store(rd), horizon=96)
    assert not res.ok
    assert any(c.name == "declared root = recomputed root" and c.ok for c in res.checks)
    assert not all(res.step_ok.values())
    assert "recomputed root = on-chain root" in {c.name for c in res.failed}


def test_forged_report_and_corrupted_log_are_detected(rd: D.RunData) -> None:
    pkg = copy.deepcopy(rd.packages[0])
    rep = json.loads(pkg["report"])
    rep["feasible"] = True
    rep["total_cost_inr"] = 1.0
    pkg["report"] = json.dumps(rep, sort_keys=True, separators=(",", ":"))
    res = AU.verify_package(pkg, rd.ledger_log, None, horizon=96)
    assert "report sha256 = REPORT leaf" in {c.name for c in res.failed}
    log = copy.deepcopy(rd.ledger_log)
    for e in log["events"]:
        if e["event"] == "PlanCommitted":
            e["args"]["root"] = "0x" + "11" * 32
    res = AU.verify_package(rd.packages[0], log, None, horizon=96)
    assert not res.ok


def test_evidence_roots_recomputed(rd: D.RunData) -> None:
    pkg = rd.packages[0]
    rows = AU.verify_evidence(rd.evidence, rd.ledger_log, pkg)
    attested = [r for r in rows if r["onchain_root"] != "-"]
    assert len(attested) == 2
    assert all(r["root_matches"] and r["leaves_recheck"] for r in attested)
    ev = copy.deepcopy(rd.evidence)
    ev["hours"][0]["leaves"][0]["y"][0] += 1000  # one measured kW changed after the fact
    rows = AU.verify_evidence(ev, rd.ledger_log, pkg)
    assert not rows[0]["root_matches"]
    n, bad = AU.store_integrity(rd.artifacts_dir)
    assert n >= 1 and not bad


def test_live_gate_blocks_tampered_plan(rd: D.RunData) -> None:
    out = AU.live_gate_demo(rd.packages[0], rd.artifacts_dir, t=50, action=0, delta=25.0,
                            safe_u=rd.bundle["safe_u"])
    assert out["genuine"]["ok"] and not out["tampered"]["ok"]
    assert out["tampered"]["reason"] in {"step_proof_invalid", "root_mismatch"}
    assert abs(out["dispatched_genuine"][0] - out["committed_u"][0]) < 1e-9
    assert abs(out["dispatched_tampered"][0] - out["safe_u"][0]) < 1e-9
    assert abs(out["dispatched_tampered"][0] - out["tampered_u"][0]) > 1.0
    assert out["replay"], "the gates must re-run the twin (replay section + registered twin)"


def test_demo_inputs_carry_replay_section(rd: D.RunData) -> None:
    from veritwin.governance import REPLAY_KEY
    from veritwin.ledger.artifacts import ArtifactStore

    inputs = AU._inputs_of(rd.packages[0], ArtifactStore(rd.artifacts_dir))
    assert inputs is not None and REPLAY_KEY in inputs and "x_start" in inputs
    assert rd.bundle["gate_decision"]["ok"], rd.bundle["gate_decision"]


def test_signed_forged_report_is_blocked(rd: D.RunData) -> None:
    out = AU.forged_report_demo(rd.packages[0], rd.artifacts_dir, safe_u=rd.bundle["safe_u"])
    assert out["honest"]["feasible"] is False and out["claimed"]["feasible"] is True
    assert not out["decision"]["ok"] and out["decision"]["reason"] == "report_mismatch"
    assert out["decision_without_rerun"]["ok"]  # every other check passes: only the re-run
    assert abs(out["dispatched"][0] - out["safe_u"][0]) < 1e-9


# ---- pages --------------------------------------------------------------------------------------


@pytest.fixture
def app_env(demo_run: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(D, "DEMO_DIR", demo_run)
    return "dashboard demo (live-built)"


def _app():
    st_testing = pytest.importorskip("streamlit.testing.v1")
    return st_testing.AppTest.from_file(str(APP), default_timeout=180)


@pytest.mark.parametrize("page", PAGES)
def test_pages_render(page: str, app_env: str) -> None:
    at = _app()
    at.run()
    at.sidebar.selectbox(key="run").set_value(app_env).run()
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert at.title and at.title[0].value


def test_pages_render_on_a_plain_simulation_run(app_env: str) -> None:
    runs = D.discover_runs()
    plain = next((lab for lab, p in runs.items()
                  if (p / "telemetry.parquet").is_file() and not (p / "plans").is_dir()), None)
    if plain is None:
        pytest.skip("no plain simulation run under runs/")
    at = _app()
    at.run()
    at.sidebar.selectbox(key="run").set_value(plain).run()
    for page in PAGES:
        at.sidebar.radio(key="page").set_value(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])
        assert not at.error, (page, [e.value for e in at.error])


def test_tamper_button_rejects(app_env: str) -> None:
    at = _app()
    at.run()
    at.sidebar.selectbox(key="run").set_value(app_env).run()
    at.sidebar.radio(key="page").set_value("Ledger audit").run()
    text = " ".join(m.value for m in at.markdown)
    assert "PLAN VERIFIED" in text
    at.button(key="tp_go").click().run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert "REJECTED" in text
    at.button(key="forge_go").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    text = " ".join(m.value for m in at.markdown)
    assert "BLOCKED" in text and "report_mismatch" in text


def test_stitched_reference_covers_the_day(rd: D.RunData) -> None:
    import numpy as np

    from dashboard.views_ops import stitched_reference

    pkg = rd.packages[0]
    later = copy.deepcopy(pkg)  # a re-plan from step 48 (leaves cut to steps 48..95)
    later["start_step"] = 48
    later["revision"] = 1
    later["plan_id"] = "0x" + "ab" * 32
    later["commitment"]["start_step"] = 48
    later["commitment"]["step_leaves"] = later["commitment"]["step_leaves"][48:]
    x, _b, g, owner = stitched_reference([later, pkg], [], 96)
    assert x.shape[0] == 96 and np.isfinite(x).all() and np.isfinite(g).all()
    assert (owner[:48] == 0).all() and (owner[48:] == 1).all()
