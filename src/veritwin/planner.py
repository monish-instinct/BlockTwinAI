"""VeriTwin planner (INT-b): generate -> simulate -> attribute and repair -> select -> bundle.

`VeriTwinPlanner` implements ``veritwin.interfaces.Controller``. One planning call from the
estimated state ``x0`` at ``start_step``:

1. the generator (`GenerativeProposer`, M4) draws ``n`` candidate day plans conditioned on the
   planner's view of the day (``day.frame``, the forecast) and the executed prefix;
2. all candidates are quantised to the on-chain fixed point (1/1000, so the plan the twin rates
   is exactly the plan that is committed and dispatched) and rated in one batched twin rollout
   from ``x0`` at ``start_step`` (M2);
3. every infeasible candidate goes through attribution-guided bounded repair (M5/M6,
   `BoundedRepair`); repaired plans are quantised again;
4. the final candidates (plus, by default, the rule-based safe schedule as one more candidate)
   are re-rated in one batched rollout and `select_plan` (M8) picks the feasible plan with the
   lowest predicted cost;
5. the result is a `PlanBundle` for the authoriser (``governance.Authoriser``): the full-day
   setpoints (executed prefix included), the twin's predicted states and outputs, the
   constraint report, deviation bands, provenance hashes (model, twin, inputs) and statistics
   (step evaluations, wall-clock timings per phase, feasible counts before / after repair).

When no candidate is feasible the bundle carries the safe schedule (``fallback=True`` with the
reason); the safe schedule is always rated by the same twin, so its report is honest too.

Information: the planner only ever reads ``day.frame`` (the forecast), the quotas, deadlines and
allowed windows, the state estimate ``x0`` and the executed setpoints. It never touches
``day.actual`` or ``day.faults`` (the runner additionally hands it a view whose ``actual`` is
the forecast, `planner_view`).

Units: setpoints and states in the physical units of ``veritwin.schema``; costs in INR;
timings in seconds of wall-clock time (``time.perf_counter``).
"""

from __future__ import annotations

import dataclasses
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from veritwin.config_defaults import FIXED_POINT, N_CANDIDATES
from veritwin.governance import default_bands, text_digest
from veritwin.ledger.artifacts import canonical_json, sha256_hex
from veritwin.schema import CONTEXT, D_U, D_X, DayContext
from veritwin.spec import PlantSpec

REPLAY_DECIMALS = 6
"""Decimals kept by canonical JSON (``ledger.artifacts``); planner inputs are rounded to it."""

SAFE_MODEL_LABEL = "veritwin.baselines.rule_based"
"""Label whose sha256 is the MODEL digest of plans that come from the rule-based safe schedule."""


def quantise(u: np.ndarray) -> np.ndarray:
    """Round setpoints to the on-chain fixed point (``value * FIXED_POINT`` integers), so the
    committed setpoint (``StepLeaf.u_physical``) equals the rated one bit for bit."""
    return np.round(np.asarray(u, dtype=np.float64) * FIXED_POINT) / FIXED_POINT


def planner_view(day: DayContext) -> DayContext:
    """The day as a planner may see it: forecast frame only (``actual`` replaced by the
    forecast) and no fault schedule. Context values are rounded to ``REPLAY_DECIMALS`` (the
    precision of the canonical INPUTS snapshot), so the gate's independent twin re-run from
    the committed replay section reproduces the planner's rating exactly."""
    frame = day.frame.copy()
    cols = list(CONTEXT)
    frame[cols] = frame[cols].astype(np.float64).round(REPLAY_DECIMALS)
    return dataclasses.replace(day, frame=frame, actual=frame, faults=())


def controller_digest(controller: Any) -> str:
    """MODEL digest for a non-learned controller (sha256 of its dotted class path)."""
    cls = type(controller)
    return text_digest(f"{cls.__module__}.{cls.__qualname__}")


def inputs_snapshot(day: DayContext, x0: np.ndarray, start_step: int,
                    executed: np.ndarray | None, **extra: Any) -> dict[str, Any]:
    """Canonical JSON-able snapshot of what a plan was computed from (hashed into INPUTS):
    the date, start step, state estimate, the sha256 of the forecast context and of the
    executed prefix, quotas, deadlines and allowed windows."""
    ctx = day.frame.loc[:, list(CONTEXT)].to_numpy(dtype=np.float64)
    ex = (np.zeros((0, D_U)) if executed is None
          else np.asarray(executed, dtype=np.float64)[:start_step])
    snap: dict[str, Any] = {
        "date": str(pd_date(day)),
        "start_step": int(start_step),
        "x_start": [float(v) for v in np.asarray(x0, dtype=np.float64).reshape(D_X)],
        "forecast_sha256": sha256_hex(np.ascontiguousarray(ctx).tobytes()),
        "executed_sha256": sha256_hex(np.ascontiguousarray(quantise(ex)).tobytes()),
        "quotas": {k: float(v) for k, v in day.quotas.items()},
        "deadline_step": {k: int(v) for k, v in day.deadline_step.items()},
        "allowed_sha256": sha256_hex(b"".join(
            np.asarray(day.allowed_steps[k], dtype=bool).tobytes()
            for k in sorted(day.allowed_steps))),
    }
    snap.update(extra)
    return snap


def pd_date(day: DayContext) -> str:
    """ISO date (YYYY-MM-DD) of a day."""
    return str(day.date.date()) if hasattr(day.date, "date") else str(day.date)[:10]


@dataclass
class PlanBundle:
    """A plan ready for authorisation (fields of ``governance.BundleLike`` plus extras).

    ``u`` [T, D_U] is the full day (rows < ``start_step`` = executed prefix, not committed);
    ``states`` [T+1, D_X] and ``outputs`` (each [T]) the twin prediction from ``x0`` at
    ``start_step``; ``report`` the twin's constraint report of exactly these (quantised)
    setpoints; ``bands`` the allowed deviation of (p_grid_kw kW, tes_soc, bat_soc).
    ``source`` is ``"generator"`` or ``"safe"``; ``fallback`` is True when no generated (or
    repaired) candidate was feasible and the safe schedule was used instead.
    ``safe_cost_inr`` is the twin-predicted cost of the safe schedule from the same state (for
    ``ApprovalPolicy``); ``safe_u`` that schedule, full day.
    """

    u: np.ndarray
    start_step: int
    states: np.ndarray
    outputs: dict[str, np.ndarray]
    report: dict[str, Any]
    bands: np.ndarray | None
    model_hash: str
    twin_version: str
    inputs_hash: str
    date: str
    inputs: dict[str, Any] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    source: str = "generator"
    fallback: bool = False
    fallback_reason: str | None = None
    safe_cost_inr: float | None = None
    safe_u: np.ndarray | None = None

    @property
    def feasible(self) -> bool:
        return bool(self.report.get("feasible", False))

    def summary(self) -> dict[str, Any]:
        """JSON-ready description (no arrays)."""
        return {
            "date": self.date, "start_step": self.start_step, "source": self.source,
            "fallback": self.fallback, "fallback_reason": self.fallback_reason,
            "feasible": self.feasible, "min_slack": self.report.get("min_slack"),
            "max_margin": self.report.get("max_margin"),
            "total_cost_inr": self.report.get("total_cost_inr"),
            "safe_cost_inr": self.safe_cost_inr, "model_hash": self.model_hash,
            "twin_version": self.twin_version, "inputs_hash": self.inputs_hash,
            "stats": self.stats,
        }


def full_day(executed: np.ndarray | None, suffix: np.ndarray, start_step: int,
             horizon: int) -> np.ndarray:
    """Full-day plan [T, D_U]: executed rows < ``start_step`` (zeros if unknown) + ``suffix``."""
    u = np.zeros((horizon, D_U))
    if start_step > 0 and executed is not None:
        u[:start_step] = np.asarray(executed, dtype=np.float64)[:start_step]
    u[start_step:] = np.asarray(suffix, dtype=np.float64).reshape(horizon - start_step, D_U)
    return u


def bundle_from_plan(spec: PlantSpec, twin: Any, day: DayContext, x0: np.ndarray,
                     start_step: int, u_full: np.ndarray, *, model_hash: str,
                     executed: np.ndarray | None = None, source: str = "safe",
                     bands: np.ndarray | None = None, result: Any = None,
                     stats: dict[str, Any] | None = None, **extra: Any) -> PlanBundle:
    """Rate a full-day plan (quantised) with the twin from ``x0`` at ``start_step`` and bundle
    it. Used for the safe schedule and for any non-generative ``Controller``.
    ``result`` (a single-plan rollout of exactly these setpoints) skips the rollout."""
    u = quantise(u_full)
    x0 = np.round(np.asarray(x0, dtype=np.float64), REPLAY_DECIMALS)
    ctx = day.context_array("frame")
    t0 = time.perf_counter()
    if result is None:
        result = twin.predict(u[None], None, ctx, day, start=start_step,
                              x_start=np.asarray(x0, dtype=np.float64))
    sim_s = time.perf_counter() - t0
    states = result.states[0].detach().cpu().numpy()
    outputs = {k: v[0].detach().cpu().numpy() for k, v in result.outputs.items()}
    inputs = inputs_snapshot(day, x0, start_step, executed, model_hash=model_hash)
    st = {"step_evals": int(result.step_evals), "timings_s": {"simulate": sim_s}}
    if stats:
        st.update(stats)
    return PlanBundle(
        u=u, start_step=int(start_step), states=states, outputs=outputs,
        report=result.report(0), bands=default_bands(spec) if bands is None else bands,
        model_hash=model_hash, twin_version=twin.version(),
        inputs_hash=sha256_hex(canonical_json(inputs)), date=pd_date(day), inputs=inputs,
        stats=st, source=source, **extra,
    )


class VeriTwinPlanner:
    """Generate -> simulate -> repair -> select planner (see the module docstring).

    Args:
        spec: plant specification.
        twin: the calibrated `TwinModel` (replace it with `set_twin` after recalibration).
        proposer: a `GenerativeProposer`, or None to load ``model_path`` lazily on first use.
        model_path: generator checkpoint (``models/gen_v1.pt``) used when ``proposer`` is None.
        device: device for the lazily loaded generator ("cpu", "mps", None = auto).
        n: candidates per planning call (``N_CANDIDATES``).
        repair_mode: "qp" | "inpaint" (``BoundedRepair`` mode).
        repair_kwargs: extra ``BoundedRepair`` arguments (rounds, rho, budget, ...).
        max_repairs: repair at most this many infeasible candidates (the ones with the
            smallest maximum margin first); None = all.
        include_safe: also offer the rule-based safe schedule to `select_plan`, so the chosen
            plan is never predicted to cost more than the safe one.
        safe_controller: the safe schedule (default ``RuleBasedController(spec)``).
        objective, co2_weight: `select_plan` objective.
        bands: deviation bands for the commitment (default ``governance.default_bands``).
        seed: base seed; call k of the planner uses ``seed + k`` for the generator.
        gen_steps, gen_resample: DDIM steps / RePaint jumps (None = the proposer's defaults).
    """

    def __init__(
        self,
        spec: PlantSpec,
        twin: Any,
        proposer: Any = None,
        *,
        model_path: str | os.PathLike[str] | None = None,
        device: str | None = None,
        n: int = N_CANDIDATES,
        repair_mode: str = "qp",
        repair_kwargs: dict[str, Any] | None = None,
        max_repairs: int | None = None,
        include_safe: bool = True,
        safe_controller: Any = None,
        objective: str = "cost",
        co2_weight: float = 0.0,
        bands: np.ndarray | None = None,
        seed: int = 0,
        gen_steps: int | None = None,
        gen_resample: int | None = None,
    ) -> None:
        if proposer is None and model_path is None:
            raise ValueError("give a proposer or a model_path")
        if int(n) < 1:
            raise ValueError("n must be >= 1")
        if safe_controller is None:
            from veritwin.baselines.rule_based import RuleBasedController
            safe_controller = RuleBasedController(spec)
        self.spec = spec
        self.horizon = int(spec.time.horizon_steps)
        self._proposer = proposer
        self.model_path = None if model_path is None else os.fspath(model_path)
        self.device = device
        self.n = int(n)
        self.repair_mode = repair_mode
        self.repair_kwargs = dict(repair_kwargs or {})
        self.max_repairs = None if max_repairs is None else int(max_repairs)
        self.include_safe = bool(include_safe)
        self.safe_controller = safe_controller
        self.objective = objective
        self.co2_weight = float(co2_weight)
        self.bands = None if bands is None else np.asarray(bands, dtype=np.float64)
        self.seed = int(seed)
        self.gen_steps, self.gen_resample = gen_steps, gen_resample
        self.calls = 0
        self.load_s = 0.0  # wall time spent loading the generator (once)
        self.last_bundle: PlanBundle | None = None
        self.twin = twin
        self._repair: Any = None
        self.set_twin(twin)

    # ---- components ------------------------------------------------------------------------
    @property
    def proposer(self) -> Any:
        """The generator, loaded from ``model_path`` on first access."""
        if self._proposer is None:
            from veritwin.gen.planner import GenerativeProposer
            t0 = time.perf_counter()
            self._proposer = GenerativeProposer(self.spec, self.model_path, self.device)
            self.load_s = time.perf_counter() - t0
            if self.repair_mode == "inpaint":
                self.set_twin(self.twin)
        return self._proposer

    @property
    def model_hash(self) -> str:
        return str(self.proposer.model_hash)

    @property
    def safe_model_hash(self) -> str:
        return text_digest(SAFE_MODEL_LABEL)

    def set_twin(self, twin: Any) -> None:
        """Use ``twin`` from now on (e.g. after an accepted recalibration)."""
        from veritwin.repair.repair import BoundedRepair
        self.twin = twin
        prop = self._proposer if self.repair_mode == "inpaint" else None
        if self.repair_mode == "inpaint" and prop is None:
            self._repair = None  # built once the generator is loaded
            return
        self._repair = BoundedRepair(twin, self.spec, mode=self.repair_mode, proposer=prop,
                                     seed=self.seed, **self.repair_kwargs)

    def config(self) -> dict[str, Any]:
        return {"class": type(self).__name__, "n": self.n, "repair_mode": self.repair_mode,
                "repair_kwargs": self.repair_kwargs, "max_repairs": self.max_repairs,
                "include_safe": self.include_safe, "objective": self.objective,
                "co2_weight": self.co2_weight, "model_path": self.model_path,
                "safe_controller": type(self.safe_controller).__name__, "seed": self.seed}

    # ---- Controller ------------------------------------------------------------------------
    def plan(self, day: DayContext, x0: np.ndarray, start_step: int = 0) -> np.ndarray:
        """``Controller.plan``: setpoints [T - start_step, D_U]. The executed prefix needed
        by the generator for ``start_step > 0`` is taken from the previous bundle of the same
        day (the runner passes it explicitly through `plan_bundle`)."""
        executed = None
        lb = self.last_bundle
        if start_step > 0 and lb is not None and lb.date == pd_date(day):
            executed = lb.u
        return self.plan_bundle(day, x0, start_step, executed=executed).u[start_step:]

    def safe_plan(self, day: DayContext, x0: np.ndarray, start_step: int,
                  executed: np.ndarray | None) -> np.ndarray:
        """The safe schedule from ``x0`` at ``start_step`` as a full day [T, D_U]."""
        view = planner_view(day)
        return full_day(executed, self.safe_controller.plan(view, x0, start_step), start_step,
                        self.horizon)

    def plan_bundle(self, day: DayContext, x0: np.ndarray, start_step: int = 0, *,
                    executed: np.ndarray | None = None, seed: int | None = None) -> PlanBundle:
        """One planning call (module docstring). ``executed`` [>= start_step, D_U] holds the
        setpoints actually dispatched before ``start_step`` (required for start_step > 0)."""
        from veritwin.select import select_plan

        T, s = self.horizon, int(start_step)
        if not 0 <= s < T:
            raise ValueError(f"start_step must be in [0, {T})")
        if s > 0 and executed is None:
            raise ValueError("start_step > 0 needs the executed prefix")
        view = planner_view(day)  # the planner never sees actuals or the fault schedule
        x = np.round(np.asarray(x0, dtype=np.float64).reshape(D_X), REPLAY_DECIMALS)
        ctx = view.context_array("frame")
        prefix = None if executed is None else quantise(np.asarray(executed)[:s])
        call_seed = self.seed + self.calls if seed is None else int(seed)
        self.calls += 1
        tim: dict[str, float] = {}
        t_all = time.perf_counter()

        # 1. generate --------------------------------------------------------------------
        proposer = self.proposer  # lazy load (timed separately in self.load_s)
        if self._repair is None:
            self.set_twin(self.twin)
        t0 = time.perf_counter()
        kw: dict[str, Any] = {}
        if self.gen_steps is not None:
            kw["steps"] = self.gen_steps
        if self.gen_resample is not None:
            kw["resample"] = self.gen_resample
        cand = np.asarray(proposer.propose(view, x, self.n, start_step=s, executed=prefix,
                                           seed=call_seed, **kw), dtype=np.float64)
        cand = quantise(cand)
        if prefix is not None:
            cand[:, :s] = prefix
        tim["generate"] = time.perf_counter() - t0

        # 2. simulate all candidates in one batched rollout ---------------------------------
        t0 = time.perf_counter()
        res0 = self.twin.predict(cand, None, ctx, view, start=s, x_start=x)
        tim["simulate"] = time.perf_counter() - t0
        evals = {"simulate": int(res0.step_evals), "repair": 0, "rerate": 0}
        feas0 = res0.feasible().cpu().numpy().astype(bool)
        mm0 = res0.max_margin().cpu().numpy()

        # 3. attribute and repair infeasible candidates --------------------------------------
        t0 = time.perf_counter()
        final = cand.copy()
        bad = [int(i) for i in np.argsort(mm0) if not feas0[i]]
        if self.max_repairs is not None:
            bad = bad[: self.max_repairs]
        repaired_ok = 0
        rounds: list[int] = []
        for i in bad:
            out = self._repair.repair(cand[i], view, x_start=x, ctx=ctx, start=s,
                                      prefix_result=res0.select(i), seed=call_seed * 1000 + i)
            evals["repair"] += int(out.step_evals)
            rounds.append(int(out.rounds_used))
            final[i] = quantise(out.u)
            if prefix is not None:
                final[i, :s] = prefix
            repaired_ok += int(out.feasible)
        tim["repair"] = time.perf_counter() - t0

        # 4. safe schedule (for the approval policy, and optionally as a candidate) ---------
        t0 = time.perf_counter()
        safe_u = quantise(self.safe_plan(view, x, s, prefix))
        tim["safe_plan"] = time.perf_counter() - t0

        # 5. re-rate the exact (quantised) final plans, select ------------------------------
        t0 = time.perf_counter()
        pool = np.concatenate([final, safe_u[None]], axis=0)
        res = self.twin.predict(pool, None, ctx, view, start=s, x_start=x)
        evals["rerate"] = int(res.step_evals)
        n = self.n
        sel_res = res if self.include_safe else res.select(list(range(n)))
        sel = select_plan(sel_res, objective=self.objective, co2_weight=self.co2_weight)
        tim["select"] = time.perf_counter() - t0
        feas1 = res.feasible().cpu().numpy().astype(bool)
        safe_feasible = bool(feas1[n])
        safe_cost = float(res.total_cost[n].detach())

        gen_feasible = int(feas1[:n].sum())
        if sel.index is not None and sel.index < n:
            idx, source, fallback, reason = int(sel.index), "generator", False, None
        else:
            idx, source = n, "safe"
            fallback = gen_feasible == 0
            reason = ("no_feasible_candidate" if fallback
                      else "safe_schedule_cheapest")
            if not safe_feasible:
                reason = "nothing_feasible"
        model_hash = self.model_hash if source == "generator" else self.safe_model_hash
        tim["total"] = time.perf_counter() - t_all
        stats = {
            "n": n, "start_step": s, "seed": call_seed,
            "feasible_before_repair": int(feas0.sum()),
            "repaired": len(bad), "repaired_feasible": repaired_ok,
            "feasible_after_repair": gen_feasible,
            "repair_rounds": rounds,
            "safe_feasible": safe_feasible,
            "selected_index": None if source == "safe" else idx,
            "selected_source": source,
            "step_evals": int(sum(evals.values())),
            "step_evals_by_phase": evals,
            "timings_s": tim,
            "generator_load_s": self.load_s,
        }
        bundle = bundle_from_plan(
            self.spec, self.twin, view, x, s, pool[idx], model_hash=model_hash,
            executed=prefix, source=source, bands=self.bands, result=res.select(idx),
            stats=stats, fallback=fallback, fallback_reason=reason,
            safe_cost_inr=safe_cost, safe_u=safe_u,
        )
        # bundle_from_plan adds its own (zero-cost) bookkeeping; keep the planner's numbers
        bundle.stats = stats
        self.last_bundle = bundle
        return bundle


__all__ = [
    "REPLAY_DECIMALS",
    "SAFE_MODEL_LABEL",
    "PlanBundle",
    "VeriTwinPlanner",
    "bundle_from_plan",
    "controller_digest",
    "full_day",
    "inputs_snapshot",
    "planner_view",
    "quantise",
]
