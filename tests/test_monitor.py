"""Execution monitor (M13): evidence leaves, hourly roots, drift and on-chain attestation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.test_gate import Env, make_env
from veritwin.governance import PlanPackage
from veritwin.ledger.encoding import ObservableReference, evidence_root
from veritwin.ledger.merkle import verify
from veritwin.monitor import ExecutionMonitor, max_dev_physical, observed, reference_from
from veritwin.schema import Measurement, X


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Env:
    return make_env(tmp_path_factory.mktemp("monitor"))


@pytest.fixture(scope="module")
def pkg(env: Env) -> PlanPackage:
    return env.package()


def predicted(env: Env, t: int) -> np.ndarray:
    """Twin prediction of (p_grid_kw, tes_soc, bat_soc) at the end of step t."""
    st = env.result.states[0, t + 1].numpy()
    return np.array([float(env.result.outputs["p_grid_kw"][0, t]), st[X["tes_soc"]],
                     st[X["bat_soc"]]])


def meas(env: Env, t: int, y: np.ndarray) -> Measurement:
    """A plant measurement with observables ``y`` and the planned setpoints applied."""
    return Measurement(
        t=t, timestamp=pd.Timestamp("2025-05-01", tz="Asia/Kolkata"),
        applied=env.u[t].copy(), p_grid_kw=float(y[0]), p_chillers_kw=(50.0, 0.0),
        p_aux_kw=25.0, chillers_on=(1, 0), q_ch_kw=float(env.u[t, 0]), t_chws_c=7.0,
        t_chwr_c=12.0, q_load_kw=200.0, q_unmet_kw=0.0, q_tes_kw=0.0, tes_soc=float(y[1]),
        tes_node_temps_c=(8.0,) * env.spec.storage.nodes, p_bat_kw=0.0, bat_soc=float(y[2]),
        p_pv_kw=0.0, p_pv_curtailed_kw=0.0, p_machines_kw=(0.0, 0.0, 0.0),
        units_produced=(0.0, 0.0, 0.0), machine_state=("idle", "idle", "idle"),
        p_base_kw=60.0, t_out_c=30.0, rh_pct=50.0, t_wb_c=24.0, ghi_wm2=0.0,
    )


def test_in_band_day_has_no_drift(env: Env, pkg: PlanPackage) -> None:
    mon = ExecutionMonitor(env.spec, 3)
    mon.set_plan(pkg)
    rng = np.random.default_rng(0)
    for t in range(env.spec.time.horizon_steps):
        y = predicted(env, t) + rng.uniform(-0.5, 0.5, 3) * np.array([20.0, 0.02, 0.01])
        leaf = mon.record(t, meas(env, t, y))
        assert leaf is not None and leaf.passed
    assert not mon.drift()
    s = mon.summary()
    assert s["n_evidence"] == 96 and s["n_out_of_band"] == 0 and s["drift_events"] == []
    assert np.all(max_dev_physical(mon.evidence) <= np.array([20.0, 0.02, 0.01]) / 2 + 1e-3)


def test_drift_after_m_consecutive_out_of_band(env: Env, pkg: PlanPackage) -> None:
    mon = ExecutionMonitor(env.spec, 3)
    mon.set_plan(pkg)
    off = np.array([0.0, 0.2, 0.0])  # tank SOC 20 points off (band 8)
    # two out, one in: counter resets, no drift
    for t, bad in ((0, True), (1, True), (2, False)):
        leaf = mon.record(t, meas(env, t, predicted(env, t) + (off if bad else 0)))
        assert leaf is not None and leaf.passed is not bad
    assert not mon.drift() and mon.consecutive_out_of_band == 0
    for t in (3, 4):
        mon.record(t, meas(env, t, predicted(env, t) + off))
        assert not mon.drift()
    mon.record(5, meas(env, 5, predicted(env, 5) + off))
    assert mon.drift() and mon.drift_events == [5]
    assert mon.out_of_band_steps() == [0, 1, 3, 4, 5]
    mon.reset_drift()
    assert not mon.drift() and mon.consecutive_out_of_band == 0


def test_grid_deviation_and_invalid_measurement(env: Env, pkg: PlanPackage) -> None:
    mon = ExecutionMonitor(env.spec, 2)
    mon.set_plan(pkg)
    y = predicted(env, 10) + np.array([500.0, 0.0, 0.0])
    leaf = mon.record(10, meas(env, 10, y))
    assert leaf is not None and not leaf.passed and leaf.dev[0] == pytest.approx(500_000, abs=2)
    y_nan = predicted(env, 11)
    y_nan[1] = np.nan  # bad tank sensor
    leaf = mon.record(11, meas(env, 11, y_nan))
    assert leaf is not None and mon.invalid_steps == [11]
    assert mon.drift()


def test_uncovered_and_duplicate_steps(env: Env) -> None:
    mon = ExecutionMonitor(env.spec, 3)
    late = env.package(32)
    assert mon.record(0, meas(env, 0, predicted(env, 0))) is None  # no plan: safe schedule
    mon.set_plan(late)
    assert mon.record(5, meas(env, 5, predicted(env, 5))) is None  # before the plan's start
    assert mon.uncovered_steps == [0, 5]
    assert mon.record(32, meas(env, 32, predicted(env, 32))) is not None
    with pytest.raises(ValueError, match="already recorded"):
        mon.record(32, meas(env, 32, predicted(env, 32)))
    mon.new_day()
    assert mon.evidence == [] and mon.record(32, meas(env, 32, predicted(env, 32))) is not None


def test_hour_root_proofs_and_auditor_check(env: Env, pkg: PlanPackage) -> None:
    mon = ExecutionMonitor(env.spec, 3)
    for t in range(8):  # hours 0 and 1
        mon.record(t, meas(env, t, predicted(env, t)), pkg)
    h1 = mon.hour_evidence(1)
    assert len(h1) == 1 and h1[0].n_steps == 4 and h1[0].n_out_of_band == 0
    root = mon.hour_root(1)
    assert root == evidence_root([e for e in mon.evidence if 4 <= e.t < 8])
    for e in h1[0].leaves:
        assert verify(h1[0].proof(e.t), root, e.hash())
    with pytest.raises(KeyError):
        mon.hour_root(5)
    # an auditor with the commitment and the report recomputes every leaf
    ref = ObservableReference(pkg.plan_commitment(), pkg.report)
    assert all(ref.check(e, pkg.plan_id) for e in mon.evidence)
    pid, ref2 = reference_from(pkg)
    assert pid.hex() == pkg.plan_id[2:] and ref2.p_grid_hat == ref.p_grid_hat
    np.testing.assert_allclose(observed(meas(env, 0, predicted(env, 0))), predicted(env, 0))


def test_hour_spanning_two_plans(env: Env, pkg: PlanPackage) -> None:
    mon = ExecutionMonitor(env.spec, 3)
    replan = env.package(6)
    for t in range(6):
        mon.record(t, meas(env, t, predicted(env, t)), pkg)
    for t in range(6, 8):
        mon.record(t, meas(env, t, predicted(env, t)), replan)
    groups = mon.hour_evidence(1)
    assert [g.n_steps for g in groups] == [2, 2]
    with pytest.raises(ValueError, match="spans"):
        mon.hour_root(1)
    assert mon.hour_root(1, replan.plan_id) == groups[1].root


def test_attest_hour_on_chain(env: Env) -> None:
    pkg = env.package()
    mon = ExecutionMonitor(env.spec, 3)
    mon.set_plan(pkg)
    for t in range(4):
        y = predicted(env, t) + (np.array([0, 0.3, 0]) if t == 2 else 0.0)
        mon.record(t, meas(env, t, y))
    recs = mon.attest_hour(env.ledger, 0, report_deviations=True)
    assert len(recs) == 2  # attest + one deviation
    att = env.ledger.get_attestation(pkg.plan_id, 0)
    assert att.evidence_root == mon.hour_root(0)
    assert att.n_steps == 4 and att.n_out_of_band == 1
    assert env.ledger.deviation_count(pkg.plan_id) == 1


def test_gate_loaded_plan_as_reference(env: Env) -> None:
    gate = env.gate()
    pkg = env.package()
    assert gate.load(pkg, env.ts(0)).ok
    mon = ExecutionMonitor(env.spec)
    mon.set_plan(gate.plan)
    assert mon.current_plan_id == pkg.plan_id
    leaf = mon.record(0, meas(env, 0, predicted(env, 0)))
    assert leaf is not None and leaf.passed
    with pytest.raises(ValueError):
        ExecutionMonitor(env.spec, 0)
