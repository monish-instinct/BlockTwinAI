"""Expert dataset (M15): MILP plans on many scenario days, each re-checked in the digital twin.

A *scenario* is one planning day: weather from the cached 2025 Open-Meteo archive or the offline
synthetic generator, a randomised start-of-day state ``x0`` (tank and battery SOC, the previous
step's chiller output), quotas scaled by 0.8-1.1 per machine and jittered objective weights
(`veritwin.expert.milp.MilpWeights`) for diversity. Per scenario the expert (`MilpPlanner`) makes

1. the day-ahead plan from 00:00 on the forecast frame (a ``"day"`` row), and
2. ``n_replans`` shrinking-horizon re-plans (``"replan"`` rows): the day-ahead plan is executed
   up to a random step ``s`` on the *actual* context (the twin with ``day.actual``: forecast
   error moves the tank, battery and production states away from the plan), and the MILP plans
   steps ``s..T-1`` again from that measured state on the forecast frame. The row's ``u`` is the
   executed prefix followed by the re-plan.

Every row is re-checked in the twin (`veritwin.twin.model.TwinModel`, the authority): a day row by
a full rollout from ``x0``, a re-plan row by a rollout from ``x_start`` at ``start_step``
(``x_start=``, steps before ``s`` are not judged: they are history). ``feasible`` is the twin's
verdict (all active margins <= 0).

Arrays of the saved ``.npz`` (M rows, T steps; the GEN-b layout plus extras):

- ``u [M, T, D_U]`` physical actions; ``ctx [M, T, D_C]`` the planner's (forecast) context;
  ``x0 [M, D_X]`` start-of-day state; ``allowed [M, 3, T]`` bool; ``quota [M, 3]`` units;
  ``deadline [M, 3]`` step index; ``feasible [M]`` bool; ``date [M]`` ISO date string;
- ``states [M, T + 1, D_X]``: the realised trajectory (prefix on the actual context, then the
  plan's twin prediction from ``x_start``); ``start_step [M]``; ``x_start [M, D_X]``;
- ``kind [M]`` (``"day"``/``"replan"``), ``source [M]`` (``"openmeteo"``/``"synthetic"``),
  ``scenario [M]`` scenario index, ``seed [M]`` day seed, ``quota_scale [M, 3]``,
  ``weights [M, len(WEIGHT_FIELDS)]``, ``ctx_actual [M, T, D_C]``;
- twin and solver results: ``max_margin [M]`` (normalised, active steps), ``total_cost_inr [M]``,
  ``energy_cost_inr [M]``, ``demand_cost_inr [M]``, ``milp_tariff_inr [M]``, ``solve_time_s [M]``,
  ``build_time_s [M]``, ``mip_gap [M]``, ``milp_optimal [M]`` bool, ``milp_slack_free [M]`` bool,
  ``milp_rescued [M]`` bool (a rescue solve replaced a time-limited incumbent with slacks),
  ``x_start_ok [M]`` bool (tank and battery SOC at ``start_step`` inside their limits: a re-plan
  from an out-of-limit measured state can be infeasible for any planner).

Units: kW, kW_th, degC, fractions, INR, seconds.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from veritwin.expert.milp import MilpPlanner, MilpWeights
from veritwin.schema import D_C, D_U, D_X, MACHINE_IDS, DayContext, X
from veritwin.spec import REPO_ROOT, PlantSpec, load_spec
from veritwin.twin.params import TwinParams

FloatArray = NDArray[np.float64]

DATASET_FORMAT = "veritwin.expert.dataset/1"
DEFAULT_PARAMS_PATH = REPO_ROOT / "params" / "twin_params_v1.json"
OPENMETEO_YEAR = 2025
# MilpWeights fields stored per row (in this order) in the ``weights`` array.
WEIGHT_FIELDS: tuple[str, ...] = tuple(f.name for f in dataclasses.fields(MilpWeights))


@dataclass(frozen=True)
class DatasetConfig:
    """How scenarios are drawn and solved. All ranges are inclusive-exclusive uniform draws.

    Attributes:
        n_days: number of scenario days.
        openmeteo_frac: share of scenarios on cached Open-Meteo 2025 weather (rest synthetic).
        n_replans: shrinking-horizon re-plans per scenario (random start steps).
        replan_steps: range of re-plan start steps ``[lo, hi)``, step index.
        tes_soc_range / bat_soc_range: start-of-day SOC draws, fractions.
        q_prev_max_frac: previous-step chiller output drawn in ``[0, frac * total capacity]`` with
            probability ``q_prev_on_prob`` (else 0), kW_th.
        quota_scale_range: per-machine quota multiplier, -.
        weight_jitter: log-uniform half-width (natural log) of the demand and switching weights.
        co2_price_max: carbon price drawn in ``[0, co2_price_max]`` INR/kg with prob ``co2_prob``.
        time_limit_s / mip_gap: MILP settings per solve.
        rescue_time_s: extra time for a solve whose time-limited incumbent still uses slacks
            (`MilpPlanner` default ``2 * time_limit_s`` when None), s.
        seed: master seed (scenario i uses ``SeedSequence([seed, i])``).
        start_date / end_date: date range for both weather sources (ISO dates, inclusive).
        weather_cache_dir: where the Open-Meteo parquet cache lives.
    """

    n_days: int = 400
    openmeteo_frac: float = 0.5
    n_replans: int = 2
    replan_steps: tuple[int, int] = (8, 80)
    tes_soc_range: tuple[float, float] = (0.25, 0.85)
    bat_soc_range: tuple[float, float] = (0.15, 0.85)
    q_prev_on_prob: float = 0.4
    q_prev_max_frac: float = 0.6
    quota_scale_range: tuple[float, float] = (0.8, 1.1)
    weight_jitter: float = math.log(3.0)
    co2_prob: float = 0.3
    co2_price_max: float = 2.0
    time_limit_s: float = 30.0
    mip_gap: float = 0.01
    rescue_time_s: float | None = None
    seed: int = 2025
    start_date: str = f"{OPENMETEO_YEAR}-01-01"
    end_date: str = f"{OPENMETEO_YEAR}-12-31"
    weather_cache_dir: str = str(REPO_ROOT / "data" / "weather")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class Scenario:
    """One scenario day: everything a worker needs to rebuild the day and solve it."""

    index: int
    date: str                         # ISO local date
    source: str                       # "openmeteo" | "synthetic"
    day_seed: int                     # seed for make_day (weather, load noise, forecast errors)
    x0: tuple[float, ...]             # [D_X] start-of-day state
    quota_scale: tuple[float, float, float]
    weights: dict[str, float]
    replan_starts: tuple[int, ...]    # re-plan start steps (sorted, unique)


def _jitter(rng: np.random.Generator, base: float, half_width: float) -> float:
    """``base * exp(U(-w, w))`` (log-uniform around the default), -."""
    return float(base * math.exp(rng.uniform(-half_width, half_width)))


def sample_weights(rng: np.random.Generator, cfg: DatasetConfig) -> MilpWeights:
    """Jittered objective weights: the energy charge stays at 1, the rest move log-uniformly."""
    d = MilpWeights()
    w = cfg.weight_jitter
    co2 = float(rng.uniform(0.0, cfg.co2_price_max)) if rng.random() < cfg.co2_prob else 0.0
    return MilpWeights(
        energy=1.0,
        demand=_jitter(rng, d.demand, w / 2.0),
        co2_inr_per_kg=co2,
        switch_q_inr_per_kw=_jitter(rng, d.switch_q_inr_per_kw, w),
        switch_run_inr=_jitter(rng, d.switch_run_inr, w),
        start_inr=_jitter(rng, d.start_inr, w),
        bat_throughput_inr_per_kwh=_jitter(rng, d.bat_throughput_inr_per_kwh, w),
    )


def sample_x0(rng: np.random.Generator, spec: PlantSpec, cfg: DatasetConfig) -> FloatArray:
    """Random start-of-day state: SOCs inside the limits, zero production and peak, kW_th."""
    x0 = np.zeros(D_X)
    x0[X["tes_soc"]] = rng.uniform(*cfg.tes_soc_range)
    x0[X["bat_soc"]] = rng.uniform(*cfg.bat_soc_range)
    if rng.random() < cfg.q_prev_on_prob:
        x0[X["q_ch_prev_kw"]] = rng.uniform(
            spec.chillers.min_plr * spec.chillers.capacity_kw_th,
            cfg.q_prev_max_frac * spec.chillers.total_capacity_kw_th)
    return x0


def make_scenarios(spec: PlantSpec, cfg: DatasetConfig) -> list[Scenario]:
    """Draw ``cfg.n_days`` scenarios reproducibly from ``cfg.seed``.

    Sources alternate deterministically by the target share (the first ``round(frac * n)``
    indices of a seeded permutation are Open-Meteo days); dates are uniform over the range.
    """
    n = int(cfg.n_days)
    dates = pd.date_range(cfg.start_date, cfg.end_date, freq="D")
    perm = np.random.default_rng(np.random.SeedSequence([cfg.seed, 0xA11CE])).permutation(n)
    n_om = round(cfg.openmeteo_frac * n)
    is_om = np.zeros(n, dtype=bool)
    is_om[perm[:n_om]] = True
    lo, hi = cfg.replan_steps
    T = spec.time.horizon_steps
    if not 0 < lo < hi <= T:
        raise ValueError(f"replan_steps must satisfy 0 < lo < hi <= {T}, got {cfg.replan_steps}")
    out = []
    for i in range(n):
        ss = np.random.SeedSequence([cfg.seed, i])
        rng = np.random.default_rng(ss)
        date = dates[int(rng.integers(len(dates)))].strftime("%Y-%m-%d")
        day_seed = int(ss.generate_state(1, dtype=np.uint32)[0])
        x0 = sample_x0(rng, spec, cfg)
        qs = rng.uniform(*cfg.quota_scale_range, size=len(MACHINE_IDS))
        w = sample_weights(rng, cfg)
        k = min(cfg.n_replans, hi - lo)
        starts = tuple(sorted(int(s) for s in rng.choice(np.arange(lo, hi), size=k,
                                                         replace=False)))
        out.append(Scenario(
            index=i, date=date, source="openmeteo" if is_om[i] else "synthetic",
            day_seed=day_seed, x0=tuple(float(v) for v in x0),
            quota_scale=(float(qs[0]), float(qs[1]), float(qs[2])),
            weights=dataclasses.asdict(w), replan_starts=starts,
        ))
    return out


# ---- per-process worker state -------------------------------------------------------------------
@dataclass
class WorkerContext:
    """What one process needs to solve scenarios: spec, twin parameters, twin and weather."""

    spec: PlantSpec
    params: TwinParams
    cfg: DatasetConfig
    twin: Any                              # veritwin.twin.model.TwinModel (torch, CPU, float64)
    weather: pd.DataFrame | None = None    # Open-Meteo step frame for the date range (lazy)
    params_source: str = "nominal"

    def openmeteo_weather(self) -> pd.DataFrame:
        """The cached Open-Meteo year at step resolution (offline: never downloads)."""
        if self.weather is None:
            from veritwin.context.weather import fetch_openmeteo

            site = self.spec.site
            self.weather = fetch_openmeteo(
                site.latitude, site.longitude, f"{OPENMETEO_YEAR}-01-01",
                f"{OPENMETEO_YEAR}-12-31", cache_dir=self.cfg.weather_cache_dir,
                step_minutes=self.spec.time.step_minutes, timezone=site.timezone,
                allow_network=False)
        return self.weather


_WORKER: WorkerContext | None = None


def load_twin_params(spec: PlantSpec, params_path: str | Path | None) -> tuple[TwinParams, str]:
    """Calibrated twin parameters from ``params_path`` (if it exists), else nominal ones.

    Returns the parameters and a label for the manifest (the path, or ``"nominal"``).
    """
    if params_path is not None and Path(params_path).exists():
        from veritwin.twin.versioning import load_params

        return load_params(params_path), str(params_path)
    return TwinParams.from_spec(spec), "nominal"


def make_worker_context(
    spec: PlantSpec, cfg: DatasetConfig, params_path: str | Path | None = DEFAULT_PARAMS_PATH,
    *, torch_threads: int | None = 1,
) -> WorkerContext:
    """Build a `WorkerContext` (twin on CPU in float64; ``torch_threads`` per process)."""
    import torch

    from veritwin.twin.model import TwinModel

    if torch_threads is not None:
        torch.set_num_threads(int(torch_threads))
    params, label = load_twin_params(spec, params_path)
    twin = TwinModel(spec, params, dtype=torch.float64)
    twin.eval()
    return WorkerContext(spec=spec, params=params, cfg=cfg, twin=twin, params_source=label)


def _init_worker(spec_path: str, cfg_dict: dict[str, Any], params_path: str | None) -> None:
    """ProcessPoolExecutor initializer: one `WorkerContext` per process, single-threaded."""
    global _WORKER
    cfg = DatasetConfig(**{k: (tuple(v) if isinstance(v, list) else v)
                           for k, v in cfg_dict.items()})
    _WORKER = make_worker_context(load_spec(spec_path), cfg, params_path, torch_threads=1)


def build_day(wc: WorkerContext, sc: Scenario) -> DayContext:
    """Rebuild the scenario's `DayContext` (forecast + actual frames) with scaled quotas."""
    from veritwin.context.scenarios import make_day

    weather: str | pd.DataFrame = (wc.openmeteo_weather() if sc.source == "openmeteo"
                                   else "synthetic")
    day = make_day(wc.spec, sc.date, weather=weather, seed=sc.day_seed)
    quotas = {m: float(day.quotas[m]) * s for m, s in zip(MACHINE_IDS, sc.quota_scale,
                                                          strict=True)}
    return dataclasses.replace(day, quotas=quotas)


# ---- twin checks --------------------------------------------------------------------------------
@dataclass
class TwinCheck:
    """The twin's verdict on one plan (normalised margins, costs in INR)."""

    feasible: bool
    max_margin: float              # largest active normalised state/output margin (= -slack)
    violated: tuple[str, ...]      # names of violated constraints
    states: FloatArray             # [T + 1, D_X]
    total_cost_inr: float
    energy_cost_inr: float
    demand_cost_inr: float


def twin_check(
    twin: Any, day: DayContext, u: FloatArray, x0: FloatArray, *, start: int = 0,
    which: str = "frame",
) -> TwinCheck:
    """Roll ``u`` [T, D_U] out in the twin on ``day``'s ``which`` context.

    ``start = 0``: full day from ``x0``. ``start > 0``: ``x0`` is the state *at* ``start``
    (``x_start=``) and only steps ``start..T-1`` are simulated and judged.
    """
    import torch

    ctx = torch.as_tensor(np.array(day.context_array(which)), dtype=torch.float64)
    ut = torch.as_tensor(np.asarray(u, dtype=np.float64)[None])
    xt = torch.as_tensor(np.asarray(x0, dtype=np.float64))
    with torch.no_grad():
        if start == 0:
            res = twin.rollout(ut, xt, ctx, day)
        else:
            res = twin.rollout(ut, None, ctx, day, start=start, x_start=xt)
    rep = res.report(0)
    # state/output constraints only (action bounds sit at 0 whenever an action is on its bound)
    mm = rep["max_margin"]
    mm = float(mm) if mm is not None else -math.inf
    names = [k for k, v in rep["constraints"].items() if v["n_violating_steps"] > 0]
    return TwinCheck(
        feasible=bool(rep["feasible"]), max_margin=mm, violated=tuple(names),
        states=res.states[0].numpy().copy(),
        total_cost_inr=float(res.total_cost[0]), energy_cost_inr=float(res.energy_cost[0]),
        demand_cost_inr=float(res.demand_cost[0]),
    )


# ---- solving one scenario -----------------------------------------------------------------------
@dataclass
class Row:
    """One dataset row (a day-ahead plan or a re-plan with its executed prefix)."""

    scenario: int
    kind: str                       # "day" | "replan"
    source: str
    date: str
    seed: int
    start_step: int
    u: FloatArray                   # [T, D_U]
    ctx: FloatArray                 # [T, D_C] forecast frame
    ctx_actual: FloatArray          # [T, D_C]
    x0: FloatArray                  # [D_X] start of day
    x_start: FloatArray             # [D_X] state at start_step
    states: FloatArray              # [T + 1, D_X]
    allowed: NDArray[np.bool_]      # [3, T]
    quota: FloatArray               # [3]
    deadline: NDArray[np.int64]     # [3]
    quota_scale: FloatArray         # [3]
    weights: FloatArray             # [len(WEIGHT_FIELDS)]
    feasible: bool
    max_margin: float
    violated: tuple[str, ...]
    total_cost_inr: float
    energy_cost_inr: float
    demand_cost_inr: float
    milp_tariff_inr: float
    solve_time_s: float
    build_time_s: float
    mip_gap: float
    milp_optimal: bool
    milp_slack_free: bool
    milp_rescued: bool              # a rescue solve replaced a time-limited slack incumbent
    x_start_ok: bool                # tank and battery SOC of x_start inside their limits


def state_in_limits(spec: PlantSpec, x: FloatArray) -> bool:
    """True when the tank and battery SOC of state ``x`` lie inside the spec limits."""
    st, bat = spec.storage, spec.battery
    return bool(st.soc_min <= x[X["tes_soc"]] <= st.soc_max
                and bat.soc_min <= x[X["bat_soc"]] <= bat.soc_max)


@dataclass
class ScenarioResult:
    """All rows of one scenario plus failures (MILP solves without an incumbent)."""

    scenario: int
    rows: list[Row] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    wall_time_s: float = 0.0


def _planner(wc: WorkerContext, sc: Scenario) -> MilpPlanner:
    return MilpPlanner(
        wc.spec, time_limit_s=wc.cfg.time_limit_s, mip_gap=wc.cfg.mip_gap, params=wc.params,
        weights=MilpWeights(**sc.weights), threads=1, rescue_time_s=wc.cfg.rescue_time_s)


def solve_scenario(wc: WorkerContext, sc: Scenario) -> ScenarioResult:
    """Day-ahead plan plus re-plans for one scenario, each checked in the twin."""
    t_wall = time.perf_counter()
    out = ScenarioResult(scenario=sc.index)
    spec = wc.spec
    T = spec.time.horizon_steps
    day = build_day(wc, sc)
    ctx, ctx_act = day.context_array("frame"), day.context_array("actual")
    allowed = np.stack([np.asarray(day.allowed_steps[m], dtype=bool) for m in MACHINE_IDS])
    quota = np.array([day.quotas[m] for m in MACHINE_IDS], dtype=np.float64)
    deadline = np.array([day.deadline_step[m] for m in MACHINE_IDS], dtype=np.int64)
    weights = np.array([sc.weights[k] for k in WEIGHT_FIELDS], dtype=np.float64)
    x0 = np.asarray(sc.x0, dtype=np.float64)
    planner = _planner(wc, sc)

    def make_row(kind: str, s: int, u: FloatArray, x_s: FloatArray, states_prefix: FloatArray,
                 res: Any) -> Row:
        chk = twin_check(wc.twin, day, u, x0 if s == 0 else x_s, start=s)
        states = chk.states.copy()
        if s > 0:   # realised history: the prefix as executed on the actual context
            states[: s + 1] = states_prefix[: s + 1]
        return Row(
            scenario=sc.index, kind=kind, source=sc.source, date=sc.date, seed=sc.day_seed,
            start_step=s, u=u, ctx=ctx, ctx_actual=ctx_act, x0=x0, x_start=x_s,
            states=states, allowed=allowed, quota=quota, deadline=deadline,
            quota_scale=np.asarray(sc.quota_scale, dtype=np.float64), weights=weights,
            feasible=chk.feasible, max_margin=chk.max_margin, violated=chk.violated,
            total_cost_inr=chk.total_cost_inr, energy_cost_inr=chk.energy_cost_inr,
            demand_cost_inr=chk.demand_cost_inr, milp_tariff_inr=float(res.tariff_inr),
            solve_time_s=float(res.solve_time_s), build_time_s=float(res.build_time_s),
            mip_gap=float(res.mip_gap), milp_optimal=res.status == "optimal",
            milp_slack_free=bool(res.slack_free), milp_rescued=bool(res.rescued),
            x_start_ok=state_in_limits(spec, x_s),
        )

    try:
        plan = planner.plan(day, x0, 0)
    except RuntimeError as exc:           # no incumbent within the time limit
        out.errors.append(f"scenario {sc.index} day: {exc}")
        out.wall_time_s = time.perf_counter() - t_wall
        return out
    res0 = planner.last_result
    assert res0 is not None
    u_day = np.asarray(plan, dtype=np.float64).reshape(T, D_U)
    out.rows.append(make_row("day", 0, u_day, x0.copy(), np.empty((0, D_X)), res0))

    if sc.replan_starts:
        # execute the day-ahead plan on the actual context (what the plant would see)
        executed = twin_check(wc.twin, day, u_day, x0, which="actual").states
        for s in sc.replan_starts:
            x_s = executed[s].copy()
            try:
                tail = planner.plan(day, x_s, s)
            except RuntimeError as exc:
                out.errors.append(f"scenario {sc.index} replan@{s}: {exc}")
                continue
            res = planner.last_result
            assert res is not None
            u = u_day.copy()
            u[s:] = np.asarray(tail, dtype=np.float64).reshape(T - s, D_U)
            out.rows.append(make_row("replan", s, u, x_s, executed, res))
    out.wall_time_s = time.perf_counter() - t_wall
    return out


def _solve_in_worker(sc: Scenario) -> ScenarioResult:
    """Pool task: solve with the process's `WorkerContext` (see `_init_worker`)."""
    if _WORKER is None:
        raise RuntimeError("worker not initialised")
    try:
        return solve_scenario(_WORKER, sc)
    except Exception as exc:  # noqa: BLE001 - one bad scenario must not kill the build
        return ScenarioResult(scenario=sc.index, errors=[f"scenario {sc.index}: {exc!r}"])


# ---- building and saving ------------------------------------------------------------------------
STR_KEYS = ("date", "kind", "source")


def rows_to_arrays(rows: Sequence[Row]) -> dict[str, np.ndarray]:
    """Stack rows into the dataset arrays (see the module docstring for the layout)."""
    if not rows:
        raise ValueError("no rows to stack")

    def stack(name: str, dtype: Any = np.float64) -> np.ndarray:
        return np.stack([np.asarray(getattr(r, name)) for r in rows]).astype(dtype)

    def vec(name: str, dtype: Any) -> np.ndarray:
        return np.asarray([getattr(r, name) for r in rows], dtype=dtype)

    arrays: dict[str, np.ndarray] = {
        "u": stack("u"), "ctx": stack("ctx"), "x0": stack("x0"), "allowed": stack("allowed", bool),
        "quota": stack("quota"), "deadline": stack("deadline", np.int64),
        "feasible": vec("feasible", bool), "date": vec("date", str),
        "states": stack("states"), "start_step": vec("start_step", np.int64),
        "x_start": stack("x_start"), "kind": vec("kind", str), "source": vec("source", str),
        "scenario": vec("scenario", np.int64), "seed": vec("seed", np.int64),
        "quota_scale": stack("quota_scale"), "weights": stack("weights"),
        "ctx_actual": stack("ctx_actual"),
    }
    for name in ("max_margin", "total_cost_inr", "energy_cost_inr", "demand_cost_inr",
                 "milp_tariff_inr", "solve_time_s", "build_time_s", "mip_gap"):
        arrays[name] = vec(name, np.float64)
    arrays["milp_optimal"] = vec("milp_optimal", bool)
    arrays["milp_slack_free"] = vec("milp_slack_free", bool)
    arrays["milp_rescued"] = vec("milp_rescued", bool)
    arrays["x_start_ok"] = vec("x_start_ok", bool)
    m, T = arrays["u"].shape[:2]
    assert arrays["ctx"].shape == (m, T, D_C) and arrays["u"].shape[2] == D_U
    assert arrays["states"].shape == (m, T + 1, D_X) and arrays["allowed"].shape == (m, 3, T)
    return arrays


def file_sha256(path: str | Path) -> str:
    """Hex SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stats(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {}
    return {"n": int(x.size), "mean": float(x.mean()), "median": float(np.median(x)),
            "p90": float(np.percentile(x, 90)), "p99": float(np.percentile(x, 99)),
            "min": float(x.min()), "max": float(x.max()), "sum": float(x.sum())}


def summarize(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """Counts, twin-feasibility rates (overall, per kind and source) and solve-time statistics."""
    feas = arrays["feasible"]
    out: dict[str, Any] = {
        "n_rows": len(feas), "n_feasible": int(feas.sum()),
        "feasibility_rate": float(feas.mean()) if len(feas) else math.nan,
        "n_scenarios": len(np.unique(arrays["scenario"])),
        "n_dates": len(np.unique(arrays["date"])),
        "solve_time_s": _stats(arrays["solve_time_s"]),
        "build_time_s": _stats(arrays["build_time_s"]),
        "milp_optimal_rate": float(arrays["milp_optimal"].mean()),
        "milp_slack_free_rate": float(arrays["milp_slack_free"].mean()),
        "milp_rescued_rate": (float(arrays["milp_rescued"].mean()) if "milp_rescued" in arrays
                              else math.nan),
        "mip_gap": _stats(arrays["mip_gap"][np.isfinite(arrays["mip_gap"])]),
    }
    for key in ("kind", "source"):
        groups = {}
        for g in np.unique(arrays[key]):
            sel = arrays[key] == g
            groups[str(g)] = {"n_rows": int(sel.sum()), "n_feasible": int(feas[sel].sum()),
                              "feasibility_rate": float(feas[sel].mean())}
        out[f"by_{key}"] = groups
    ok = arrays["x_start_ok"]
    out["from_in_limit_state"] = {"n_rows": int(ok.sum()), "n_feasible": int(feas[ok].sum()),
                                  "feasibility_rate": float(feas[ok].mean()) if ok.any()
                                  else math.nan}
    return out


def save_dataset(
    arrays: dict[str, np.ndarray], out_path: str | Path, manifest: dict[str, Any]
) -> dict[str, Any]:
    """Write ``out_path`` (.npz, compressed) and ``<stem>.manifest.json`` next to it.

    The manifest gets the dataset's ``sha256`` (of the .npz bytes), its size and the array
    shapes; it is returned.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    manifest = dict(manifest)
    manifest.update({
        "format": DATASET_FORMAT, "path": str(out_path), "sha256": file_sha256(out_path),
        "bytes": out_path.stat().st_size,
        "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()},
    })
    manifest_path(out_path).write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str))
    return manifest


def manifest_path(out_path: str | Path) -> Path:
    """``data/expert/dataset_v1.npz`` -> ``data/expert/dataset_v1.manifest.json``."""
    p = Path(out_path)
    return p.with_name(p.stem + ".manifest.json")


def load_dataset(path: str | Path) -> dict[str, np.ndarray]:
    """Load every array of a saved dataset (no pickles)."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def build_dataset(
    cfg: DatasetConfig,
    *,
    spec_path: str | Path | None = None,
    params_path: str | Path | None = DEFAULT_PARAMS_PATH,
    workers: int = 6,
    progress: Callable[[int, int, ScenarioResult], None] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Solve every scenario of ``cfg`` and return ``(arrays, manifest)`` (not yet saved).

    ``workers <= 1`` solves in this process (tests); otherwise a spawn-context process pool of
    at most ``workers`` processes (each single-threaded HiGHS and torch). Rows are ordered by
    scenario index, then start step, so the result does not depend on completion order.
    """
    import multiprocessing as mp

    from veritwin.twin.versioning import TWIN_CODE_VERSION, twin_version

    t0 = time.perf_counter()
    spec_file = str(spec_path) if spec_path is not None else None
    spec = load_spec(spec_file) if spec_file else load_spec()
    scenarios = make_scenarios(spec, cfg)
    results: list[ScenarioResult] = []
    params_arg = str(params_path) if params_path is not None else None

    def params_sha() -> str | None:
        return (file_sha256(params_arg) if params_arg is not None and Path(params_arg).exists()
                else None)

    params_sha0 = params_sha()      # workers load the file once; it must not change mid-build
    if workers <= 1:
        wc = make_worker_context(spec, cfg, params_arg, torch_threads=None)
        for k, sc in enumerate(scenarios):
            r = solve_scenario(wc, sc)
            results.append(r)
            if progress:
                progress(k + 1, len(scenarios), r)
        params_label = wc.params_source
        params = wc.params
    else:
        params, params_label = load_twin_params(spec, params_arg)
        n_proc = int(min(workers, os.cpu_count() or 1, len(scenarios)))
        spec_for_workers = spec_file or str(REPO_ROOT / "configs" / "reference_plant.yaml")
        with ProcessPoolExecutor(
            max_workers=n_proc, mp_context=mp.get_context("spawn"), initializer=_init_worker,
            initargs=(spec_for_workers, cfg.to_dict(), params_arg),
        ) as pool:
            futures = [pool.submit(_solve_in_worker, sc) for sc in scenarios]
            for k, fut in enumerate(as_completed(futures)):
                r = fut.result()
                results.append(r)
                if progress:
                    progress(k + 1, len(scenarios), r)
    results.sort(key=lambda r: r.scenario)
    rows = [row for r in results for row in sorted(r.rows, key=lambda x: x.start_step)]
    arrays = rows_to_arrays(rows)
    errors = [e for r in results for e in r.errors]
    if params_sha() != params_sha0:
        errors.insert(0, f"twin parameter file {params_arg} changed during the build: labels "
                         "were computed with the version recorded here, not the current file")
    wall = np.array([r.wall_time_s for r in results])
    manifest: dict[str, Any] = {
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "config": cfg.to_dict(),
        "workers": int(workers),
        "twin_params": params_label,
        # spec-bound, like `TwinModel.version` and the ledger's TWIN meta leaf
        "twin_version": twin_version(params, TWIN_CODE_VERSION, spec=spec),
        "twin_params_sha256": params_sha0,
        "weight_fields": list(WEIGHT_FIELDS),
        "n_scenarios_requested": len(scenarios),
        "n_errors": len(errors),
        "errors": errors[:50],
        "scenario_wall_time_s": _stats(wall),
        "build_time_s": time.perf_counter() - t0,
        "summary": summarize(arrays),
    }
    return arrays, manifest
