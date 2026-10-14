"""Closed-loop runner (INT-b): plan, authorise, commit, gate, execute, monitor, attest, recalibrate.

`run_closed_loop(spec, days, controller, ...)` runs any ``Controller`` (rule-based B1, MILP B2,
GA B3 or `VeriTwinPlanner`) against the emulated plant (`PythonPlant`) day after day (physical
state carried across midnight). Per day:

1. reset the plant (carry state), validate the reset measurement, estimate the twin state x;
2. plan from x at step 0 on the planner's view of the day (forecast only, `planner_view`);
3. with the ledger: ``Authoriser.sign`` (approval policy; a pending plan whose twin report is
   feasible is approved by the simulated operator when ``on_pending="operator"``, recorded as
   such) -> ``commit_package`` -> ``ExecutionGate.load`` (fail closed);
4. per step t: re-plan when due (every ``replan_every`` steps) or on drift (with
   ``drift_replan``; drift also triggers ``Recalibrator.recalibrate`` when ``recalibrate``),
   dispatch through the gate (or straight from the plan without the ledger), step the plant,
   validate the telemetry (M1, trailing window), update the state estimate, record evidence
   (M13) and, at the end of every clock hour, attest the hour's evidence root on chain;
5. at the end of the day close the executing plan on chain (a re-plan closes the previous
   plan when the new one loads; a refused or abandoned plan is closed explicitly).

Outputs under ``out_dir``: ``telemetry.parquet`` (reported), ``telemetry_true.parquet``,
``diagnostics.parquet`` (emulator step info), ``dispatch.csv`` (every dispatched setpoint with
its plan id and source), ``plans.json`` (every plan decision), ``plans/<plan_id>.json`` (plan
packages), ``artifacts/`` (content-addressed reports and input snapshots), ``evidence.json``
(hourly evidence leaves and roots), ``ledger_log.json`` (``Ledger.export_log``),
``gate_log.json``, ``alarms.json``, ``recalibrations.json``, ``daily_summary.csv`` /
``daily_summary.json`` and ``run.json`` (configuration and run timings).

Information discipline: the controller sees only ``planner_view(day)`` (forecast frame, no
actuals, no faults) and the validated, estimated state. The plant alone uses ``day.actual`` and
``day.faults``. Timings are wall-clock seconds measured around each phase with
``time.perf_counter``; phases do not overlap, so they can be summed.
"""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from veritwin.config_defaults import DRIFT_M_STEPS, REPLAN_EVERY_STEPS
from veritwin.context.tariff import TariffModel
from veritwin.data.telemetry import TelemetryStore
from veritwin.data.validation import validate
from veritwin.governance import (
    ApprovalPolicy,
    Authoriser,
    commit_package,
    day_start_ts,
    step_ts,
)
from veritwin.ledger.artifacts import ArtifactStore, normalise_digest
from veritwin.ledger.merkle import to_hex
from veritwin.monitor import ExecutionMonitor
from veritwin.planner import (
    PlanBundle,
    bundle_from_plan,
    controller_digest,
    full_day,
    planner_view,
)
from veritwin.schema import ACTIONS, D_U, MACHINE_IDS, DayContext, Measurement
from veritwin.spec import REPO_ROOT, PlantSpec

log = logging.getLogger(__name__)

DEFAULT_TWIN_PARAMS = REPO_ROOT / "params" / "twin_params_v1.json"
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "gen_v1.pt"
PLAN_STATUS = {0: "NONE", 1: "AUTHORISED", 2: "EXECUTING", 3: "CLOSED", 4: "REVOKED"}


def load_twin(spec: PlantSpec, params_path: str | Path = DEFAULT_TWIN_PARAMS) -> Any:
    """The calibrated twin (``params/twin_params_v1.json``)."""
    from veritwin.twin.model import TwinModel
    from veritwin.twin.versioning import load_params
    return TwinModel(spec, load_params(params_path))


@dataclass
class RunResult:
    """What `run_closed_loop` produced (everything is also written under ``out_dir``)."""

    out_dir: Path
    summary: pd.DataFrame
    dispatch: pd.DataFrame
    plans: list[dict[str, Any]]
    meta: dict[str, Any]
    gate_stats: dict[str, Any] | None = None
    ledger_log: Path | None = None
    alarms: list[dict[str, Any]] = field(default_factory=list)
    recalibrations: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class _Timer:
    """Accumulates wall-clock seconds per phase."""

    acc: dict[str, list[float]] = field(default_factory=dict)

    def add(self, key: str, seconds: float) -> None:
        self.acc.setdefault(key, []).append(float(seconds))

    def summary(self) -> dict[str, dict[str, float]]:
        return {k: {"count": len(v), "total_s": float(np.sum(v)), "mean_s": float(np.mean(v)),
                    "max_s": float(np.max(v))} for k, v in sorted(self.acc.items()) if v}


class _ClosedLoop:
    """State of one closed-loop run (see `run_closed_loop` for the arguments)."""

    def __init__(self, spec: PlantSpec, controller: Any, *, use_ledger: bool,
                 ledger_backend: str, ledger_url: str | None, twin: Any,
                 replan_every: int, drift_replan: bool, recalibrate: bool,
                 drift_cooldown: int, seed: int, out_dir: Path,
                 policy: ApprovalPolicy | None, on_pending: str, safe_controller: Any,
                 recalibrator: Any, monitor_m_steps: int, validation_window: int,
                 plant: Any, report_deviations: bool) -> None:
        from veritwin.baselines.rule_based import RuleBasedController
        from veritwin.plant.emulator import PythonPlant
        from veritwin.recalibrate import Recalibrator
        from veritwin.twin.estimator import StateEstimator

        if on_pending not in ("operator", "skip"):
            raise ValueError("on_pending must be 'operator' or 'skip'")
        self.spec, self.controller = spec, controller
        self.T = int(spec.time.horizon_steps)
        self.sph = max(60 // int(spec.time.step_minutes), 1)
        self.use_ledger = bool(use_ledger)
        self.twin = twin if twin is not None else load_twin(spec)
        if hasattr(controller, "set_twin") and getattr(controller, "twin", None) is not self.twin:
            controller.set_twin(self.twin)
        self.replan_every = int(replan_every)
        self.drift_replan, self.do_recal = bool(drift_replan), bool(recalibrate)
        self.drift_cooldown = int(drift_cooldown)
        self.seed = int(seed)
        self.out = out_dir
        self.on_pending = on_pending
        self.safe_ctrl = RuleBasedController(spec) if safe_controller is None else safe_controller
        self.recal = Recalibrator(spec) if recalibrator is None else recalibrator
        self.plant = PythonPlant(spec) if plant is None else plant
        self.validation_window = int(validation_window)
        self.report_deviations = bool(report_deviations)
        self.estimator = StateEstimator(spec)
        self.store = ArtifactStore(out_dir / "artifacts")
        self.monitor = ExecutionMonitor(spec, monitor_m_steps, store=self.store)
        self.timer = _Timer()
        self.twin_versions = {self.twin.version()}
        self.ledger: Any = None
        self.gate: Any = None
        if self.use_ledger:
            from veritwin.gate import ExecutionGate
            from veritwin.ledger.chain import Ledger
            t0 = time.perf_counter()
            self.ledger = Ledger.connect(ledger_backend, ledger_url)
            self.ledger.deploy(approvers=("approver0",))
            self.timer.add("ledger_setup", time.perf_counter() - t0)
            self.auth = Authoriser.for_ledger(self.ledger, self.ledger.accounts["approver0"],
                                              spec, store=self.store, policy=policy)
            self.gate = ExecutionGate(self.ledger, self.store, spec, expected_model_hashes=[],
                                      expected_twin_versions=list(self.twin_versions))
            self.gate.register_twin(self.twin)  # for the gate's independent report re-run
        else:  # plans are still packaged locally so the monitor has committed references
            self.auth = Authoriser(None, spec, chain_id=1,
                                   verifying_contract="0x" + "00" * 20, store=self.store,
                                   policy=policy)
        # run records
        self.reported, self.truth = TelemetryStore(), TelemetryStore()
        self.day_col: list[int] = []
        self.info_rows: list[dict[str, Any]] = []
        self.dispatch_rows: list[dict[str, Any]] = []
        self.plans: list[dict[str, Any]] = []
        self.evidence: list[dict[str, Any]] = []
        self.recals: list[dict[str, Any]] = []
        self.window: deque[Measurement] = deque(maxlen=max(self.validation_window, 1))
        self.recal_window: deque[Measurement] = deque(
            maxlen=round(self.recal.window_hours * self.sph) + 1)
        self.day_stats: list[dict[str, Any]] = []

    # ---- helpers -------------------------------------------------------------------------
    def legit_model_hashes(self) -> list[str]:
        """MODEL digests the gate accepts: the safe schedule's, the controller's and (for
        VeriTwinPlanner, once loaded) the generator checkpoint's."""
        from veritwin.governance import text_digest
        from veritwin.planner import SAFE_MODEL_LABEL
        hs = [text_digest(SAFE_MODEL_LABEL), controller_digest(self.controller)]
        prop = getattr(self.controller, "_proposer", None)
        if prop is not None:
            hs.append(str(prop.model_hash))
        return hs

    def make_bundle(self, day: DayContext, x: np.ndarray, t: int,
                    executed: np.ndarray | None) -> PlanBundle:
        """Plan from state ``x`` at step ``t`` with the controller (forecast-only view)."""
        view = planner_view(day)
        ctrl = self.controller
        if hasattr(ctrl, "plan_bundle"):
            return ctrl.plan_bundle(view, x, t, executed=executed)
        if getattr(ctrl, "use_actual", False):  # perfect-information baseline (B2 bound)
            view = day
        t0 = time.perf_counter()
        suffix = ctrl.plan(view, x, t)
        plan_s = time.perf_counter() - t0
        u_full = full_day(executed, suffix, t, self.T)
        b = bundle_from_plan(self.spec, self.twin, planner_view(day), x, t, u_full,
                             model_hash=controller_digest(ctrl), executed=executed,
                             source="controller")
        same_as_safe = type(ctrl) is type(self.safe_ctrl)
        if same_as_safe:
            b.safe_u, b.safe_cost_inr = b.u.copy(), float(b.report["total_cost_inr"])
        else:
            sb = bundle_from_plan(self.spec, self.twin, planner_view(day), x, t,
                                  full_day(executed, self.safe_ctrl.plan(planner_view(day),
                                                                         x, t), t, self.T),
                                  model_hash=controller_digest(self.safe_ctrl),
                                  executed=executed)
            b.safe_u, b.safe_cost_inr = sb.u, float(sb.report["total_cost_inr"])
        b.stats["timings_s"]["plan"] = plan_s
        b.stats["timings_s"]["total"] = plan_s + b.stats["timings_s"]["simulate"]
        return b

    def close_if_live(self, plan_id: str, why: str) -> None:
        """Close an on-chain plan that is still AUTHORISED or EXECUTING (bookkeeping)."""
        try:
            st = int(self.ledger.plan_status(plan_id))
            if st in (1, 2):
                t0 = time.perf_counter()
                self.ledger.close(plan_id, sender="gate")
                self.timer.add("close", time.perf_counter() - t0)
                log.info("closed %s (%s)", plan_id, why)
        except Exception as exc:  # noqa: BLE001 - bookkeeping; reported, never fatal
            log.warning("close of %s failed: %s", plan_id, exc)

    # ---- planning + authorisation ----------------------------------------------------------
    def new_plan(self, d: int, day: DayContext, t: int, reason: str,
                 executed: np.ndarray) -> None:
        """Plan from the current estimate at step ``t``, authorise, commit and load it."""
        date = str(day.date.date())
        x = self.estimator.x.copy()
        t0 = time.perf_counter()
        bundle = self.make_bundle(day, x, t, executed if t > 0 else None)
        self.timer.add("plan", time.perf_counter() - t0)
        self.current_bundle = bundle
        self.rev += 1
        rec: dict[str, Any] = {"day": d, "date": date, "t": t, "reason": reason,
                               "revision": self.rev, **bundle.summary()}
        valid_from = step_ts(self.spec, date, t)
        valid_to = day_start_ts(self.spec, date) + self.T * self.spec.time.step_minutes * 60
        # safe schedule for the gate's fallback: rows t..T-1 from the same state
        safe = bundle.safe_u if bundle.safe_u is not None else bundle.u
        t0 = time.perf_counter()
        pkg = (self.auth.sign if self.use_ledger else self.auth.prepare)(
            bundle, valid_from=valid_from, valid_to=valid_to, revision=self.rev, date=date,
            safe_cost_inr=bundle.safe_cost_inr, day=planner_view(day))
        approval = pkg.decision.status if not self.use_ledger else (
            "auto" if pkg.signed else "pending")
        if self.use_ledger and not pkg.signed and self.on_pending == "operator" \
                and bundle.feasible:
            pkg = self.auth.approve(pkg)  # simulated operator signs a feasible pending plan
            approval = "operator"
        self.timer.add("authorise", time.perf_counter() - t0)
        rec.update({"plan_id": pkg.plan_id, "approval": approval,
                    "approval_reasons": list(pkg.decision.reasons), "committed": False,
                    "loaded": False, "gate_reason": None})
        if not self.use_ledger:
            self.local_plan = bundle.u.copy()
            self.monitor.set_plan(pkg)
            self.plans.append(rec)
            return
        if t == 0:
            self.gate.set_safe_schedule(safe)
        else:
            self.gate.set_safe_schedule(safe[t:], start_step=t)
        if not pkg.signed:  # pending and not approved: keep executing the current plan
            rec["gate_reason"] = "pending_not_committed"
            self.plans.append(rec)
            return
        t0 = time.perf_counter()
        commit_package(self.ledger, pkg, sender="committer")
        self.timer.add("commit", time.perf_counter() - t0)
        rec["committed"] = True
        (self.out / "plans").mkdir(parents=True, exist_ok=True)
        (self.out / "plans" / f"{pkg.plan_id}.json").write_text(pkg.to_json())
        self.day_plan_ids.append(pkg.plan_id)
        prev = self.gate.current_plan_id
        self.gate.expected_model_hashes = {normalise_digest(h)
                                           for h in self.legit_model_hashes()}
        self.gate.expected_twin_versions = {normalise_digest(h) for h in self.twin_versions}
        t0 = time.perf_counter()
        dec = self.gate.load(pkg, now_ts=valid_from)
        self.timer.add("gate_load", time.perf_counter() - t0)
        rec.update({"loaded": dec.ok, "gate_reason": dec.reason,
                    "gate_failures": [list(f) for f in dec.failures],
                    "gate_timings_s": dict(dec.timings_s)})
        if dec.ok:
            self.monitor.set_plan(self.gate.plan)
        else:
            self.monitor.set_plan(None)
            self.close_if_live(pkg.plan_id, "refused by the gate")
            if prev is not None:  # the gate dropped the previous plan: close it on chain
                self.close_if_live(prev, "superseded by a refused plan")
        self.plans.append(rec)

    # ---- recalibration -------------------------------------------------------------------
    def recalibrate_now(self, d: int, t: int) -> None:
        """Refit the twin on the recent telemetry (drift); adopt it when accepted."""
        t0 = time.perf_counter()
        store = TelemetryStore()
        store.extend(self.recal_window)
        frame = store.to_frame()
        quality = None
        try:
            _, quality = validate(frame, self.spec, sensor_noise=self.plant.sensor_noise)
            quality = quality.reindex(frame.index)
        except Exception as exc:  # noqa: BLE001 - quality is optional for the fit
            log.warning("validation for recalibration failed: %s", exc)
        res = self.recal.recalibrate(self.twin, frame, quality=quality)
        secs = time.perf_counter() - t0
        self.timer.add("recalibrate", secs)
        entry = {"day": d, "t": t, "wall_s": secs, **res.summary()}
        self.recals.append(entry)
        if res.accepted:
            self.twin = res.twin
            self.twin_versions.add(res.twin_version)
            if self.gate is not None:
                self.gate.register_twin(self.twin)
            if hasattr(self.controller, "set_twin"):
                self.controller.set_twin(self.twin)

    # ---- one step ----------------------------------------------------------------------------
    def observe(self, m: Measurement) -> None:
        """Validate the trailing telemetry window (M1) and fold the step into the estimate."""
        t0 = time.perf_counter()
        quality: dict[str, str] | None = None
        if self.validation_window > 0 and m.t >= 0:
            self.window.append(m)
            store = TelemetryStore()
            store.extend(self.window)
            try:
                _, q = validate(store.to_frame(), self.spec,
                                sensor_noise=self.plant.sensor_noise)
                quality = {k: str(v) for k, v in q.iloc[-1].items()}
            except Exception as exc:  # noqa: BLE001 - fall back to the raw reading
                log.warning("validation failed at t=%s: %s", m.t, exc)
        self.timer.add("validate", time.perf_counter() - t0)
        if quality is not None:
            self.n_bad += sum(v == "bad" for v in quality.values())
            self.n_suspect += sum(v == "suspect" for v in quality.values())
        t0 = time.perf_counter()
        self.estimator.update(m, quality)
        self.timer.add("estimate", time.perf_counter() - t0)

    def run_day(self, d: int, day: DayContext) -> None:
        date = str(day.date.date())
        self.rev = 0
        self.day_plan_ids: list[str] = []
        self.monitor.new_day()
        self.n_bad = self.n_suspect = 0
        timer_before = {k: len(v) for k, v in self.timer.acc.items()}
        t_day = time.perf_counter()
        m0 = self.plant.reset(day, seed=self.seed + d, carry=d > 0)
        self.observe(m0)  # t = -1: restarts counters and peak, takes the measured SOCs
        executed = np.zeros((self.T, D_U))
        n_replans = {"scheduled": 0, "drift": 0}
        recal_count = 0
        last_plan_t, last_drift_t = 0, -10**6
        self.new_plan(d, day, 0, "initial", executed)
        for t in range(self.T):
            if t > 0:
                reason = None
                if self.drift_replan and self.monitor.drift() \
                        and t - last_drift_t >= self.drift_cooldown:
                    reason = "drift"
                elif self.replan_every > 0 and t - last_plan_t >= self.replan_every:
                    reason = "scheduled"
                if reason == "drift":
                    last_drift_t = t
                    if self.do_recal:
                        self.recalibrate_now(d, t)
                        recal_count += 1
                    self.monitor.reset_drift()
                if reason is not None:
                    n_replans[reason] += 1
                    last_plan_t = t
                    self.new_plan(d, day, t, reason, executed)
            # dispatch -------------------------------------------------------------------
            t0 = time.perf_counter()
            if self.use_ledger:
                u = self.gate.dispatch(t, now_ts=step_ts(self.spec, date, t))
                ev = self.gate.log[-1]
                source, pid = ev.source, ev.plan_id if ev.source == "plan" else None
            else:
                u, source, pid = self.local_plan[t].copy(), "plan", self.monitor.current_plan_id
            self.timer.add("dispatch", time.perf_counter() - t0)
            executed[t] = u
            t0 = time.perf_counter()
            m = self.plant.step(u)
            self.timer.add("plant_step", time.perf_counter() - t0)
            self.reported.append(m)
            self.truth.append(self.plant.truth)
            self.day_col.append(d)
            self.recal_window.append(m)
            info = asdict(self.plant.info)
            for key in ("fouling", "run_cmd", "forced_down"):
                for i, v in enumerate(info.pop(key, ()) or ()):
                    info[f"{key}_{i + 1}"] = v
            self.info_rows.append({"day": d, **info})
            row: dict[str, Any] = {"day": d, "date": date, "t": t, "source": source,
                                   "plan_id": pid, "ts": step_ts(self.spec, date, t)}
            row.update({f"u_{a}": float(u[i]) for i, a in enumerate(ACTIONS)})
            row.update({f"applied_{a}": float(m.applied[i]) for i, a in enumerate(ACTIONS)})
            self.dispatch_rows.append(row)
            self.observe(m)
            t0 = time.perf_counter()
            self.monitor.record(t, m)
            self.timer.add("monitor", time.perf_counter() - t0)
            if (t + 1) % self.sph == 0:
                self.attest(d, date, t // self.sph)
        # end of day: close every plan of the day that is still live -------------------------
        if self.use_ledger:
            t0 = time.perf_counter()
            if self.gate.plan is not None:
                self.gate.close()
            for pid in self.day_plan_ids:
                self.close_if_live(pid, "end of day")
            self.timer.add("day_close", time.perf_counter() - t0)
        day_t = {k: v[timer_before.get(k, 0):] for k, v in self.timer.acc.items()}
        timings = {k: {"count": len(v), "total_s": float(np.sum(v)),
                       "mean_s": float(np.mean(v)), "max_s": float(np.max(v))}
                   for k, v in day_t.items() if v}
        self.day_stats.append({
            "replans_scheduled": n_replans["scheduled"], "replans_drift": n_replans["drift"],
            "recalibrations": recal_count,
            "recalibrations_accepted": sum(1 for r in self.recals
                                           if r["day"] == d and r["accepted"]),
            "plans": sum(1 for p in self.plans if p["day"] == d),
            "plans_fallback": sum(1 for p in self.plans if p["day"] == d and p["fallback"]),
            "plans_operator_approved": sum(1 for p in self.plans
                                           if p["day"] == d and p["approval"] == "operator"),
            "plans_refused": sum(1 for p in self.plans
                                 if p["day"] == d and p["committed"] and not p["loaded"]),
            "plans_pending_skipped": sum(1 for p in self.plans if p["day"] == d
                                        and p["gate_reason"] == "pending_not_committed"),
            "steps_dispatched_plan": sum(1 for r in self.dispatch_rows
                                         if r["day"] == d and r["source"] == "plan"),
            "steps_dispatched_safe": sum(1 for r in self.dispatch_rows
                                         if r["day"] == d and r["source"] != "plan"),
            "quality_bad_tags": self.n_bad, "quality_suspect_tags": self.n_suspect,
            **{f"monitor_{k}": v for k, v in self.monitor.summary().items()
               if k in ("n_evidence", "n_out_of_band", "out_of_band_frac")},
            "drift_events": len(self.monitor.drift_events),
            "day_wall_s": time.perf_counter() - t_day,
            "timings": timings,
        })

    def attest(self, d: int, date: str, hour: int) -> None:
        """Record (and, with the ledger, attest on chain) the evidence of one clock hour."""
        groups = self.monitor.hour_evidence(hour)
        for h in groups:
            self.evidence.append({"day": d, "date": date, **h.to_dict()})
        if self.use_ledger and groups:
            t0 = time.perf_counter()
            self.monitor.attest_hour(self.ledger, hour,
                                     report_deviations=self.report_deviations)
            self.timer.add("attest", time.perf_counter() - t0)

    # ---- outputs -------------------------------------------------------------------------
    def daily_summary(self, days: Sequence[DayContext], tr: pd.DataFrame,
                      info: pd.DataFrame) -> pd.DataFrame:
        """Per-day KPIs from the true (noise-free) plant telemetry plus the run counters."""
        spec, dt = self.spec, self.spec.time.dt_h
        tariff = TariffModel(spec)
        st, bat = spec.storage, spec.battery
        rows = []
        for d, day in enumerate(days):
            x, inf = tr[tr["day"] == d], info[info["day"] == d]
            grid = x["p_grid_kw"].to_numpy()
            cost = tariff.day_cost(grid, day.actual.index[: len(grid)])
            units = {mid: float(x[f"units_{mid}"].iloc[-1]) for mid in MACHINE_IDS}
            at_dl = {mid: float(x[f"units_{mid}"].iloc[day.deadline_step[mid] - 1])
                     for mid in MACHINE_IDS}
            total_units = sum(units.values())
            grid_kwh = float(grid.sum() * dt)
            tes, sb = x["tes_soc"], x["bat_soc"]
            row: dict[str, Any] = {
                "day": d, "date": str(day.date.date()),
                "grid_kwh": grid_kwh,
                "grid_kwh_per_unit": grid_kwh / total_units if total_units else float("nan"),
                "energy_inr": cost["energy_inr"], "demand_inr": cost["demand_inr"],
                "total_inr": cost["total_inr"],
                "peak_kw": float(grid.max()),
                "co2_kg": float((grid * dt * day.actual["co2_kg_per_kwh"].to_numpy()).sum()),
                "pv_used_kwh": float(x["p_pv_kw"].sum() * dt),
                "units_total": total_units,
                "unmet_cooling_kwh_th": float(x["q_unmet_kw"].sum() * dt),
                "tes_soc_min": float(tes.min()), "tes_soc_max": float(tes.max()),
                "tes_soc_end": float(tes.iloc[-1]), "bat_soc_end": float(sb.iloc[-1]),
                "tes_soc_excursion_steps": int(((tes < st.soc_min) | (tes > st.soc_max)).sum()),
                "bat_soc_excursion_steps": int(((sb < bat.soc_min - 1e-9)
                                                | (sb > bat.soc_max + 1e-9)).sum()),
                "grid_limit_excursion_steps": int((grid > spec.grid.import_limit_kw).sum()),
                "t_chws_excursion_steps": int((inf["t_chws_excess_kh"] > 0.0).sum())
                if "t_chws_excess_kh" in inf else 0,
            }
            for mid in MACHINE_IDS:
                row[f"units_{mid}"] = units[mid]
                row[f"quota_{mid}"] = float(day.quotas[mid])
                row[f"quota_met_{mid}"] = bool(at_dl[mid] >= day.quotas[mid])
            row["all_quotas_met"] = all(row[f"quota_met_{m}"] for m in MACHINE_IDS)
            row["plant_violation_steps"] = (row["tes_soc_excursion_steps"]
                                            + row["bat_soc_excursion_steps"]
                                            + row["grid_limit_excursion_steps"]
                                            + row["t_chws_excursion_steps"]
                                            + int((x["q_unmet_kw"] > 1e-6).sum()))
            ds = dict(self.day_stats[d])
            timings = ds.pop("timings")
            row.update(ds)
            for k, v in timings.items():
                row[f"time_{k}_mean_s"] = v["mean_s"]
                row[f"time_{k}_total_s"] = v["total_s"]
            row["plan_calls"] = timings.get("plan", {}).get("count", 0)
            rows.append(row)
        return pd.DataFrame(rows)

    def write(self, days: Sequence[DayContext], meta: dict[str, Any]) -> RunResult:
        out = self.out
        out.mkdir(parents=True, exist_ok=True)
        frames = []
        for store in (self.reported, self.truth):
            df = store.to_frame()
            df.insert(0, "day", self.day_col)
            frames.append(df)
        frames[0].to_parquet(out / "telemetry.parquet")
        frames[1].to_parquet(out / "telemetry_true.parquet")
        info = pd.DataFrame(self.info_rows, index=frames[1].index)
        info.to_parquet(out / "diagnostics.parquet")
        dispatch = pd.DataFrame(self.dispatch_rows)
        dispatch.to_csv(out / "dispatch.csv", index=False)
        summary = self.daily_summary(days, frames[1], info)
        _dump(out / "plans.json", self.plans)
        _dump(out / "evidence.json", self.evidence)
        _dump(out / "recalibrations.json", self.recals)
        ledger_log = gate_stats = None
        alarms: list[dict[str, Any]] = []
        if self.use_ledger:
            ledger_log = self.ledger.export_log(out / "ledger_log.json")
            self.gate.export_log(out / "gate_log.json")
            gate_stats = self.gate.stats()
            alarms = [e.to_dict() for e in self.gate.alarms]
            meta["gas_summary"] = self.ledger.gas_summary()
            meta["final_plan_status"] = {
                p["plan_id"]: PLAN_STATUS.get(int(self.ledger.plan_status(p["plan_id"])), "?")
                for p in self.plans if p["committed"]}
        _dump(out / "alarms.json", alarms)
        meta["timings"] = self.timer.summary()
        meta["gate_stats"] = gate_stats
        meta["twin_versions"] = sorted(self.twin_versions)
        summary.to_csv(out / "daily_summary.csv", index=False)
        _dump(out / "daily_summary.json", {"run": meta,
                                           "days": summary.to_dict(orient="records")})
        _dump(out / "run.json", meta)
        return RunResult(out_dir=out, summary=summary, dispatch=dispatch, plans=self.plans,
                         meta=meta, gate_stats=gate_stats, ledger_log=ledger_log,
                         alarms=alarms, recalibrations=self.recals)


def _dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=1, default=_json_default))


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer | np.bool_):
        return o.item()
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, bytes):
        return to_hex(o) if len(o) == 32 else o.hex()
    return str(o)


def run_closed_loop(
    spec: PlantSpec,
    days: Sequence[DayContext],
    controller: Any,
    *,
    ledger: bool = True,
    ledger_backend: str = "tester",
    ledger_url: str | None = None,
    twin: Any = None,
    replan_every: int = REPLAN_EVERY_STEPS,
    drift_replan: bool = True,
    recalibrate: bool = True,
    drift_cooldown: int = 4,
    seed: int = 0,
    out_dir: str | Path = "runs/closed_loop",
    policy: ApprovalPolicy | None = None,
    on_pending: str = "operator",
    safe_controller: Any = None,
    recalibrator: Any = None,
    monitor_m_steps: int = DRIFT_M_STEPS,
    validation_window: int = 24,
    plant: Any = None,
    report_deviations: bool = False,
    meta: dict[str, Any] | None = None,
    progress: Callable[[int, pd.Series], None] | None = None,
) -> RunResult:
    """Run ``controller`` in closed loop over ``days`` (see the module docstring).

    Args:
        spec: plant specification.
        days: consecutive days (``make_days``); the plant carries its state across midnight.
        controller: any ``Controller``; one with ``plan_bundle`` (``VeriTwinPlanner``) supplies
            its own twin rating and statistics, others are rated by the runner's twin.
        ledger: authorise, commit and gate every plan on chain (False: dispatch directly).
        ledger_backend, ledger_url: ``Ledger.connect`` backend ("tester" in-process chain,
            "http" with the JSON-RPC url of e.g. the Besu network).
        twin: the twin used for rating plans and recalibration (default: the calibrated
            ``params/twin_params_v1.json``).
        replan_every: scheduled re-planning period, steps (0 = once a day).
        drift_replan: re-plan when the monitor reports drift; ``drift_cooldown`` is the
            minimum number of steps between two drift re-plans.
        recalibrate: refit the twin (``Recalibrator``) when drift triggers a re-plan.
        seed: plant seed of day d is ``seed + d``.
        out_dir: output directory (created).
        policy: approval policy (default ``ApprovalPolicy()``).
        on_pending: "operator" = a pending plan whose twin report is feasible is signed by the
            simulated operator (counted in the summary); "skip" = it is not committed and the
            current plan (or the safe schedule) continues.
        safe_controller: the safe schedule (default ``RuleBasedController(spec)``).
        recalibrator: ``Recalibrator`` (default with its own defaults).
        monitor_m_steps: consecutive out-of-band steps that count as drift.
        validation_window: trailing reported steps validated each step (0 = no validation).
        plant: plant backend (default ``PythonPlant(spec)``).
        report_deviations: also send ``reportDeviation`` per out-of-band step.
        meta: extra entries for ``run.json``.
        progress: called after every day with (day index, summary row).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_run = time.perf_counter()
    loop = _ClosedLoop(
        spec, controller, use_ledger=ledger, ledger_backend=ledger_backend,
        ledger_url=ledger_url, twin=twin, replan_every=replan_every,
        drift_replan=drift_replan, recalibrate=recalibrate, drift_cooldown=drift_cooldown,
        seed=seed, out_dir=out, policy=policy, on_pending=on_pending,
        safe_controller=safe_controller, recalibrator=recalibrator,
        monitor_m_steps=monitor_m_steps, validation_window=validation_window, plant=plant,
        report_deviations=report_deviations)
    for d, day in enumerate(days):
        loop.run_day(d, day)
        if progress is not None:
            row = loop.daily_summary(days[: d + 1], *_frames(loop))
            progress(d, row.iloc[-1])
    cfg = getattr(controller, "config", None)
    info = {
        "controller": type(controller).__name__,
        "controller_config": dict(cfg()) if callable(cfg) else {},
        "days": [str(day.date.date()) for day in days], "seed": seed,
        "ledger": ledger, "ledger_backend": ledger_backend if ledger else None,
        "ledger_url": ledger_url, "replan_every": replan_every,
        "drift_replan": drift_replan, "recalibrate": recalibrate,
        "drift_cooldown": drift_cooldown, "on_pending": on_pending,
        "monitor_m_steps": monitor_m_steps, "validation_window": validation_window,
        "planner_information": "forecast frame only (planner_view)",
        **(meta or {}),
    }
    res = loop.write(days, info)
    res.meta["run_wall_s"] = time.perf_counter() - t_run
    _dump(out / "run.json", res.meta)
    return res


def _frames(loop: _ClosedLoop) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = loop.truth.to_frame()
    tr.insert(0, "day", loop.day_col)
    return tr, pd.DataFrame(loop.info_rows, index=tr.index)


__all__ = ["DEFAULT_MODEL_PATH", "DEFAULT_TWIN_PARAMS", "RunResult", "load_twin",
           "run_closed_loop"]
