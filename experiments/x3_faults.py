"""Experiment X3: faults and drift, ours with vs without online recalibration.

Both arms run the *same* consecutive days (cached 2025 Open-Meteo weather at the site, fixed
seeds, multi-day carry of the plant state) with the *same* injected faults:

- chiller fouling ramp on both chillers (0 -> 100 % fouling = 15 % COP loss, linear over
  ``FOULING_RAMP_DAYS`` days from day 1, then held; the fouling never cleans itself);
- two machine breakdowns (``machine_breakdown`` events, machine forced down);
- PV forecast error: ``pv_derate`` events the planner's forecast does not know about (the
  realised PV is cut, the forecast still shows the clear-sky-model value).

Arms: ``recal`` (drift replan + recalibration, `veritwin.recalibrate.Recalibrator`) and
``norecal`` (drift replan only; the twin stays at its offline calibration v1).

Metrics (`analyse_arm`, `compare_arms`):

- plant-side violations per step from telemetry (`plant_violations`): unmet cooling
  (``q_unmet_kw > UNMET_TOL_KW``), chilled-water supply above ``t_chws_max_c`` + tolerance,
  grid import above the import limit (+2 %), tank / battery SOC outside the spec band (with
  sensor tolerance), and per-day production-quota misses at the deadline;
- recovery time after each fault (`recovery_times`): hours from fault onset until the first
  ``RECOVERY_STEPS`` consecutive *nominal* steps (no plant-side violation and, when the arm
  provides it, the monitor's evidence in band); for the fouling ramp: hours from the first
  time the twin's rolling 24-h chiller-power NMBE leaves +/-10 % until it is back inside
  (censored at the end of the run when it never returns);
- twin accuracy over time (`twin_accuracy`): ASHRAE Guideline 14 hourly CV(RMSE) and NMBE
  (``veritwin.twin.calibrate.ashrae_hourly``: ``CV = 100 sqrt(sum e^2/(n-p))/mean(m)``,
  ``NMBE = 100 sum e/((n-p) mean(m))``, ``p = 1``) of grid and chiller electric power per day,
  with the twin version *in force* at every step (recalibrations switch it mid-day), applied
  setpoint echoes, measured weather and the nominal base-load profile, state re-sync every 4 h;
- number of drift events, replans and recalibrations (accepted / rejected).

Means come with 95 % t-intervals over days; arm differences are paired by day.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:  # pragma: no cover - uv run already has it
    sys.path.insert(0, str(REPO / "src"))

import itertools

from veritwin.schema import MACHINE_IDS, FaultEvent
from veritwin.spec import PlantSpec, load_spec

RESULTS = REPO / "results" / "x3"
START_DATE = "2025-04-07"      # hot pre-monsoon weeks at the site (high cooling load)
N_DAYS = 14
SEED = 3
FOULING_RAMP_DAYS = 8          # fouling reaches 100 % at the end of day 8
UNMET_TOL_KW = 1.0             # kW_th; below this the unmet cooling is sensor-level noise
T_SUP_TOL_K = 0.3              # K above t_chws_max_c (3 sigma of the 0.1 K sensor noise)
SOC_TOL = 0.015                # SOC tolerance (3 sigma of the 0.005 sensor noise)
GRID_TOL_FRAC = 0.02           # import above limit x (1 + tol) counts
RECOVERY_STEPS = 4             # consecutive nominal steps (1 h) that end a recovery
NMBE_LIMIT = 10.0              # % (ASHRAE G14 hourly)
CV_LIMIT = 30.0                # % (ASHRAE G14 hourly)
ARMS = ("recal", "norecal")


# ---- fault schedule ------------------------------------------------------------------------
@dataclass(frozen=True)
class FaultSpec:
    """One injected fault in run coordinates (day index, day-local steps)."""

    fid: str
    kind: str
    target: str
    day: int
    start_step: int
    end_step: int | None
    magnitude: float

    def event(self) -> FaultEvent:
        return FaultEvent(self.kind, self.target, self.start_step, self.end_step, self.magnitude)

    def abs_start(self, horizon: int) -> int:
        return self.day * horizon + self.start_step

    def abs_end(self, horizon: int) -> int | None:
        return None if self.end_step is None else self.day * horizon + self.end_step


def fault_schedule(spec: PlantSpec, n_days: int = N_DAYS) -> list[FaultSpec]:
    """The X3 fault list, scaled to ``n_days`` (needs >= 4 days; events past the end dropped).

    Steps are 15-minute, day-local (Amendment 3); a fouling ramp longer than a day is carried
    across midnight by the emulator (``FaultInjector.carry_over``).
    """
    T = spec.time.horizon_steps
    sh = spec.time.step_of_hour
    ramp_days = min(FOULING_RAMP_DAYS, max(n_days - 2, 1))
    d_b1 = max(1, round(n_days * 5 / 14))
    d_b2 = max(2, round(n_days * 10 / 14))
    d_pv1 = max(1, round(n_days * 7 / 14))
    d_pv2 = max(2, round(n_days * 12 / 14))
    out = [
        FaultSpec("fouling_ch1", "chiller_fouling", "chiller1", 1, 0, ramp_days * T, 1.0),
        FaultSpec("fouling_ch2", "chiller_fouling", "chiller2", 1, 0, ramp_days * T, 1.0),
        # m1 (24 h line, largest heat load) down 4 h late morning
        FaultSpec("breakdown_m1", "machine_breakdown", "m1", d_b1, sh(9), sh(13), 0.0),
        # m3 (heat treatment, 6-22 h window) down 5 h around midday
        FaultSpec("breakdown_m3", "machine_breakdown", "m3", d_b2, sh(10), sh(15), 0.0),
        # PV forecast error: realised PV cut, forecast unaware
        FaultSpec("pv_error_1", "pv_derate", "pv", d_pv1, sh(7), sh(18), 0.6),
        FaultSpec("pv_error_2", "pv_derate", "pv", d_pv2, sh(7), sh(18), 0.45),
    ]
    return [f for f in out if f.day < n_days]


def faults_by_day(faults: Sequence[FaultSpec]) -> dict[int, list[FaultEvent]]:
    out: dict[int, list[FaultEvent]] = {}
    for f in faults:
        out.setdefault(f.day, []).append(f.event())
    return out


def build_days(spec: PlantSpec, n_days: int = N_DAYS, start: str = START_DATE,
               seed: int = SEED, weather: str = "openmeteo",
               faults: Sequence[FaultSpec] | None = None) -> list[Any]:
    """Consecutive ``DayContext``s with the fault schedule attached (same for both arms)."""
    from veritwin.context.scenarios import make_days
    from veritwin.twin.calibrate import load_weather_2025

    wx: Any = load_weather_2025(spec) if weather == "openmeteo" else "synthetic"
    fs = fault_schedule(spec, n_days) if faults is None else faults
    return make_days(spec, start, n_days, seed, weather=wx, faults=faults_by_day(fs))


# ---- statistics ----------------------------------------------------------------------------
def mean_ci(values: Sequence[float] | np.ndarray, level: float = 0.95) -> dict[str, float]:
    """Mean and two-sided t-interval of finite values (NaN bounds when n < 2)."""
    from scipy import stats

    v = np.asarray([x for x in np.asarray(values, dtype=float) if np.isfinite(x)])
    n = int(v.size)
    if n == 0:
        return {"mean": math.nan, "lo": math.nan, "hi": math.nan, "n": 0}
    m = float(v.mean())
    if n < 2:
        return {"mean": m, "lo": math.nan, "hi": math.nan, "n": n}
    se = float(v.std(ddof=1)) / math.sqrt(n)
    h = float(stats.t.ppf(0.5 + level / 2, n - 1)) * se
    return {"mean": m, "lo": m - h, "hi": m + h, "n": n}


# ---- plant-side violations -----------------------------------------------------------------
def step_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Step rows (``t >= 0``) of a run telemetry frame with ``day`` and absolute ``k``."""
    f = frame[frame["t"] >= 0].copy()
    if "day" not in f.columns:
        day = np.cumsum(np.r_[0, (np.diff(f["t"].to_numpy()) < 0).astype(int)])
        f["day"] = day
    return f


def plant_violations(frame: pd.DataFrame, spec: PlantSpec) -> pd.DataFrame:
    """Per-step plant-side violation flags from telemetry (see module docstring).

    ``frame``: telemetry (``t`` + tags; optional ``day``) of a multi-day run; reset rows are
    dropped. Returns one row per step with ``day``, ``t``, ``k`` (absolute step) and boolean
    columns ``unmet``, ``warm_supply``, ``grid_over``, ``tes_soc_out``, ``bat_soc_out``,
    ``any`` plus ``unmet_kwh_th``.
    """
    f = step_rows(frame)
    T = spec.time.horizon_steps
    st, bat = spec.storage, spec.battery
    out = pd.DataFrame(index=f.index)
    out["day"] = f["day"].to_numpy(dtype=int)
    out["t"] = f["t"].to_numpy(dtype=int)
    out["k"] = out["day"] * T + out["t"]
    q_unmet = f["q_unmet_kw"].fillna(0.0).to_numpy(dtype=float)
    out["unmet"] = q_unmet > UNMET_TOL_KW
    out["unmet_kwh_th"] = np.where(out["unmet"], q_unmet * spec.time.dt_h, 0.0)
    out["warm_supply"] = f["t_chws_c"].to_numpy(dtype=float) > spec.chillers.t_chws_max_c + T_SUP_TOL_K
    out["grid_over"] = f["p_grid_kw"].to_numpy(dtype=float) > \
        spec.grid.import_limit_kw * (1.0 + GRID_TOL_FRAC)
    tes = f["tes_soc"].to_numpy(dtype=float)
    out["tes_soc_out"] = (tes < st.soc_min - SOC_TOL) | (tes > st.soc_max + SOC_TOL)
    b = f["bat_soc"].to_numpy(dtype=float)
    out["bat_soc_out"] = (b < bat.soc_min - SOC_TOL) | (b > bat.soc_max + SOC_TOL)
    flags = ["unmet", "warm_supply", "grid_over", "tes_soc_out", "bat_soc_out"]
    out["any"] = out[flags].any(axis=1)
    return out


def quota_misses(frame: pd.DataFrame, spec: PlantSpec) -> pd.DataFrame:
    """Per day and machine: units at the deadline vs the quota (``miss`` = shortfall > 0.5)."""
    f = step_rows(frame)
    rows = []
    for d, g in f.groupby("day"):
        for m in spec.machines:
            dl = spec.time.step_of_hour(m.deadline_hour)
            gg = g[g["t"] <= dl - 1]
            units = float(gg[f"units_{m.id}"].iloc[-1]) if len(gg) else 0.0
            short = max(m.daily_quota_units - units, 0.0)
            rows.append({"day": int(d), "machine": m.id, "units": units,
                         "quota": m.daily_quota_units, "shortfall": short, "miss": short > 0.5})
    return pd.DataFrame(rows)


def daily_violation_table(viol: pd.DataFrame, quota: pd.DataFrame) -> pd.DataFrame:
    """Per-day counts: violating steps by kind, unmet kWh_th and quota misses."""
    g = viol.groupby("day")
    d = pd.DataFrame({
        "viol_steps": g["any"].sum(),
        "unmet_steps": g["unmet"].sum(),
        "warm_supply_steps": g["warm_supply"].sum(),
        "grid_over_steps": g["grid_over"].sum(),
        "soc_out_steps": g["tes_soc_out"].sum() + g["bat_soc_out"].sum(),
        "unmet_kwh_th": g["unmet_kwh_th"].sum(),
    })
    d["quota_misses"] = quota.groupby("day")["miss"].sum().reindex(d.index).fillna(0)
    d["quota_shortfall_units"] = quota.groupby("day")["shortfall"].sum().reindex(d.index).fillna(0)
    return d.astype(float)


# ---- twin accuracy over time ---------------------------------------------------------------
def split_days(frame: pd.DataFrame) -> list[pd.DataFrame]:
    """Cut a run telemetry frame into per-day frames (each with its reset row when present)."""
    t = frame["t"].to_numpy()
    starts = [i for i in range(len(t)) if t[i] == -1 or (t[i] == 0 and (i == 0 or t[i - 1] != -1))]
    if not starts or starts[0] != 0:
        starts = [0, *starts]
    bounds = [*starts, len(t)]
    return [frame.iloc[a:b] for a, b in itertools.pairwise(bounds) if b > a]


@dataclass
class TwinTimeline:
    """Twin parameter versions in force: ``(k_from, params)`` with ``k_from`` the absolute
    step (day * T + t) from which a version is used; the first entry has ``k_from = 0``."""

    entries: list[tuple[int, Any]] = field(default_factory=list)

    def version_at(self, k: int) -> int:
        idx = 0
        for i, (k0, _) in enumerate(self.entries):
            if k0 <= k:
                idx = i
        return idx


def twin_accuracy(frame: pd.DataFrame, spec: PlantSpec, timeline: TwinTimeline,
                  window_steps: int = 16) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-day G14 metrics and the hourly measured / predicted series (see module docstring).

    Returns ``(daily, hourly)``: ``daily`` one row per day with ``grid_cv``, ``grid_nmbe``,
    ``chiller_cv``, ``chiller_nmbe`` (percent), ``tes_soc_mae`` and the twin version index in
    force at 00:00; ``hourly`` per clock hour ``meas_/pred_`` grid and chiller kW with ``day``.
    """
    from veritwin.twin.calibrate import ashrae_hourly, predict_frame, window_batch
    from veritwin.twin.model import TwinModel

    T = spec.time.horizon_steps
    sph = max(round(60 / spec.time.step_minutes), 1)
    twins: dict[int, Any] = {}
    daily, hourly = [], []
    for d, df in enumerate(split_days(frame)):
        tt = df["t"].to_numpy()
        k_abs = d * T + np.where(tt >= 0, tt, 0)
        vers = np.array([timeline.version_at(int(k)) for k in k_abs])
        batch = window_batch(df, spec, window_steps, base_load="nominal")
        pred: dict[str, np.ndarray] = {}
        meas: dict[str, np.ndarray] = {}
        for v in np.unique(vers[tt >= 0]):
            if v not in twins:
                twins[v] = TwinModel(spec, timeline.entries[v][1])
            pf = predict_frame(twins[v], batch)
            sel = vers == v
            for s in ("p_grid_kw", "p_chiller_kw", "tes_soc"):
                pred.setdefault(s, np.full(len(df), np.nan))[sel] = pf[f"pred_{s}"].to_numpy()[sel]
                meas[s] = pf[f"meas_{s}"].to_numpy()
            starts = pf.index
        row: dict[str, Any] = {"day": d, "twin_version_idx": int(vers[tt >= 0][0])}
        for key, s in (("grid", "p_grid_kw"), ("chiller", "p_chiller_kw")):
            r = ashrae_hourly(meas[s], pred[s], starts, sph)
            row[f"{key}_cv"] = r["cv_rmse_pct"]
            row[f"{key}_nmbe"] = r["nmbe_pct"]
            row[f"{key}_rmse_kw"] = r["rmse"]
        ok = np.isfinite(meas["tes_soc"]) & np.isfinite(pred["tes_soc"])
        row["tes_soc_mae"] = float(np.abs(meas["tes_soc"][ok] - pred["tes_soc"][ok]).mean())
        row["g14_pass"] = bool(abs(row["grid_cv"]) <= CV_LIMIT and abs(row["grid_nmbe"]) <= NMBE_LIMIT
                               and abs(row["chiller_cv"]) <= CV_LIMIT
                               and abs(row["chiller_nmbe"]) <= NMBE_LIMIT)
        daily.append(row)
        h = pd.DataFrame({"meas_grid": meas["p_grid_kw"], "pred_grid": pred["p_grid_kw"],
                          "meas_chiller": meas["p_chiller_kw"],
                          "pred_chiller": pred["p_chiller_kw"]}, index=starts)
        h = h[tt >= 0].dropna()
        g = h.groupby(h.index.floor("h"))
        hh = g.mean()[g.size() >= sph]
        hh["day"] = d
        hourly.append(hh)
    return pd.DataFrame(daily).set_index("day"), pd.concat(hourly)


def rolling_nmbe(hourly: pd.DataFrame, signal: str = "chiller", window_h: int = 24) -> pd.Series:
    """Trailing ``window_h``-hour G14 NMBE (percent) of an hourly meas/pred series."""
    m = hourly[f"meas_{signal}"].to_numpy()
    p = hourly[f"pred_{signal}"].to_numpy()
    out = np.full(len(m), np.nan)
    for i in range(window_h - 1, len(m)):
        mm, pp = m[i - window_h + 1: i + 1], p[i - window_h + 1: i + 1]
        mean = mm.mean()
        if abs(mean) >= 1.0:
            out[i] = 100.0 * (mm - pp).sum() / ((window_h - 1) * mean)
    return pd.Series(out, index=hourly.index)


# ---- recovery ------------------------------------------------------------------------------
def recovery_times(viol: pd.DataFrame, faults: Sequence[FaultSpec], spec: PlantSpec,
                   hourly: pd.DataFrame, in_band: pd.Series | None = None) -> list[dict[str, Any]]:
    """Recovery time per fault (hours; see module docstring). ``in_band``: optional boolean
    per absolute step ``k`` (monitor evidence passed; missing steps count as in band)."""
    T = spec.time.horizon_steps
    dt = spec.time.dt_h
    nominal = ~viol.set_index("k")["any"].astype(bool)
    if in_band is not None:
        ib = in_band.reindex(nominal.index).fillna(True).astype(bool)
        nominal = nominal & ib
    k_end = int(nominal.index.max()) + 1
    out: list[dict[str, Any]] = []
    rn = rolling_nmbe(hourly, "chiller")
    hours0 = hourly.index[0]
    done_fouling = False
    for f in faults:
        k0 = f.abs_start(T)
        rec: dict[str, Any] = {"fault": f.fid, "kind": f.kind, "target": f.target, "day": f.day,
                               "onset_step_abs": k0}
        if f.kind == "chiller_fouling":
            if done_fouling:
                continue  # both chillers share one ramp: one model-recovery entry
            done_fouling = True
            rec["fault"] = "fouling_ramp"
            t0 = hours0 + pd.Timedelta(hours=k0 * dt)
            s = rn[rn.index >= t0]
            bad = s[s.abs() > NMBE_LIMIT]
            if bad.empty:
                rec.update(exceeded=False, detect_h=None, recovery_h=0.0, censored=False)
            else:
                t_ex = bad.index[0]
                back = s[(s.index > t_ex) & (s.abs() <= NMBE_LIMIT)]
                rec["exceeded"] = True
                rec["detect_h"] = (t_ex - t0).total_seconds() / 3600
                if back.empty:
                    rec["recovery_h"] = (s.index[-1] - t_ex).total_seconds() / 3600
                    rec["censored"] = True
                else:
                    rec["recovery_h"] = (back.index[0] - t_ex).total_seconds() / 3600
                    rec["censored"] = False
            rec["metric"] = "rolling-24h chiller NMBE back within +/-10 %"
            out.append(rec)
            continue
        nom = nominal[nominal.index >= k0]
        arr = nom.to_numpy()
        ks = nom.index.to_numpy()
        found = None
        for i in range(len(arr) - RECOVERY_STEPS + 1):
            if arr[i: i + RECOVERY_STEPS].all():
                found = ks[i]
                break
        n_viol = int((~viol.set_index("k")["any"].eq(False)).loc[k0: k0 + T - 1].sum())
        rec["viol_steps_24h_after"] = n_viol
        if found is None:
            rec.update(recovery_h=(k_end - k0) * dt, censored=True)
        else:
            rec.update(recovery_h=(int(found) - k0) * dt, censored=False)
        rec["metric"] = f"first {RECOVERY_STEPS} consecutive nominal steps after onset"
        out.append(rec)
    return out


# ---- arm records (common format for the fallback loop and the runner adapter) -------------
@dataclass
class ArmRecord:
    """What one arm produced, in the format `analyse_arm` reads.

    ``frame``: run telemetry (``TelemetryStore.to_frame`` layout incl. the daily reset rows)
    plus a ``day`` column; ``timeline``: twin versions in force; ``recalibrations`` /
    ``replans``: event dicts with ``day``, ``t`` (and more); ``drift_k``: absolute steps of
    drift detections; ``in_band``: optional monitor verdict per absolute step.
    """

    arm: str
    frame: pd.DataFrame
    timeline: TwinTimeline
    recalibrations: list[dict[str, Any]] = field(default_factory=list)
    replans: list[dict[str, Any]] = field(default_factory=list)
    drift_k: list[int] = field(default_factory=list)
    in_band: pd.Series | None = None
    daily_summary: pd.DataFrame | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def save(self, out: Path) -> None:
        from veritwin.twin.params import TwinParams  # noqa: F401  (params are TwinParams)

        out.mkdir(parents=True, exist_ok=True)
        self.frame.to_parquet(out / "telemetry.parquet")
        ev = {
            "arm": self.arm,
            "timeline": [{"k_from": int(k), "params": p.to_dict()} for k, p in self.timeline.entries],
            "recalibrations": self.recalibrations,
            "replans": self.replans,
            "drift_k": [int(k) for k in self.drift_k],
            "in_band": None if self.in_band is None else
            {str(int(k)): bool(v) for k, v in self.in_band.items()},
            "meta": self.meta,
        }
        _write_json(out / "events.json", ev)
        if self.daily_summary is not None:
            self.daily_summary.to_csv(out / "runner_daily_summary.csv")

    @classmethod
    def load(cls, out: Path) -> ArmRecord:
        from veritwin.twin.params import TwinParams

        ev = json.loads((out / "events.json").read_text())
        tl = TwinTimeline([(int(e["k_from"]), TwinParams.from_dict(e["params"]))
                           for e in ev["timeline"]])
        ib = None if ev.get("in_band") is None else pd.Series(
            {int(k): bool(v) for k, v in ev["in_band"].items()}).sort_index()
        rs = out / "runner_daily_summary.csv"
        summ = pd.read_csv(rs, index_col=0) if rs.exists() else None
        return cls(ev["arm"], pd.read_parquet(out / "telemetry.parquet"), tl,
                   ev["recalibrations"], ev["replans"], ev["drift_k"], ib, summ,
                   ev.get("meta", {}))


def _write_json(path: Path, obj: Any) -> None:
    sys.path.insert(0, str(REPO))
    try:
        from experiments.common import write_json
        write_json(path, obj)
    except ImportError:  # pragma: no cover
        path.write_text(json.dumps(obj, indent=2, default=float))


def base_twin_params(spec: PlantSpec) -> Any:
    """The offline-calibrated twin (``params/twin_params_v1.json``; nominal when absent)."""
    from veritwin.twin.params import TwinParams
    from veritwin.twin.versioning import load_params

    p = REPO / "params" / "twin_params_v1.json"
    return load_params(p) if p.exists() else TwinParams.from_spec(spec)


# ---- fallback closed loop (rule-based controller; used to debug the metrics) ---------------
def run_fallback_arm(spec: PlantSpec, days: Sequence[Any], recalibrate: bool, *,
                     replan_every: int = 16, m_steps: int = 3, band_frac: float = 0.06,
                     band_kw: float = 12.0, cooldown_steps: int = 16,
                     recal_seconds: float = 20.0, arm: str | None = None) -> ArmRecord:
    """Rule-based controller on ``PythonPlant`` with a twin-based drift monitor.

    The monitor proxy compares, every step, the measured grid and chiller power with the twin
    in force driven by the applied setpoints (out of band when either error exceeds
    ``max(band_kw, band_frac x measured)``); ``m_steps`` consecutive out-of-band steps are
    drift: re-plan and (``recalibrate``) call ``Recalibrator`` on the last 48 h of telemetry.
    The rule-based controller does not use the twin, so this loop only exercises the metric
    code; the X3 results come from ``veritwin.runner.run_closed_loop``.
    """
    from veritwin.baselines.rule_based import RuleBasedController
    from veritwin.data.telemetry import TelemetryStore
    from veritwin.plant.emulator import PythonPlant
    from veritwin.recalibrate import Recalibrator
    from veritwin.twin.calibrate import predict_frame, window_batch
    from veritwin.twin.model import TwinModel

    T = spec.time.horizon_steps
    plant = PythonPlant(spec)
    ctrl = RuleBasedController(spec)
    twin = TwinModel(spec, base_twin_params(spec))
    timeline = TwinTimeline([(0, twin.to_params())])
    recal = Recalibrator(spec, max_seconds=recal_seconds)
    store = TelemetryStore()
    days_col: list[int] = []
    recs, replans, drift_k, in_band = [], [], [], {}
    last_recal_k = -10**9
    for d, day in enumerate(days):
        m = plant.reset(day, seed=day.seed, carry=d > 0)
        store.append(m)
        days_col.append(d)
        plan, p0, consec = None, 0, 0
        for t in range(T):
            k = d * T + t
            reason = None
            if plan is None:
                reason = "day_start"
            elif t - p0 >= replan_every:
                reason = "periodic"
            elif consec >= m_steps:
                reason = "drift"
            if reason is not None:
                if reason == "drift":
                    drift_k.append(k)
                    if recalibrate and k - last_recal_k >= cooldown_steps:
                        fr = store.to_frame()
                        res = recal.recalibrate(twin, fr)
                        last_recal_k = k
                        recs.append({"day": d, "t": t, "k": k, "accepted": res.accepted,
                                     "reason": res.reason, "seconds": res.seconds,
                                     "changes": {a: list(b) for a, b in res.changes.items()}})
                        if res.accepted:
                            twin = res.twin
                            timeline.entries.append((k, twin.to_params()))
                    consec = 0
                plan, p0 = ctrl.plan(day, plant.state_vector(), t), t
                replans.append({"day": d, "t": t, "k": k, "reason": reason})
            m = plant.step(plan[t - p0])
            store.append(m)
            days_col.append(d)
            # monitor proxy: one-step twin prediction from the previous row
            two = store.to_frame().iloc[-2:]
            try:
                pf = predict_frame(twin, window_batch(two, spec, 1, base_load="measured"))
                eg = abs(pf["meas_p_grid_kw"].iloc[-1] - pf["pred_p_grid_kw"].iloc[-1])
                ec = abs(pf["meas_p_chiller_kw"].iloc[-1] - pf["pred_p_chiller_kw"].iloc[-1])
                ok = (eg <= max(band_kw, band_frac * abs(m.p_grid_kw))
                      and ec <= max(band_kw, band_frac * abs(sum(m.p_chillers_kw))))
            except ValueError:
                ok = True
            in_band[k] = bool(ok)
            consec = 0 if ok else consec + 1
    frame = store.to_frame()
    frame["day"] = days_col
    return ArmRecord(arm or ("recal" if recalibrate else "norecal"), frame, timeline, recs,
                     replans, drift_k, pd.Series(in_band).sort_index(),
                     meta={"loop": "fallback_rule_based", "replan_every": replan_every,
                           "m_steps": m_steps})


# ---- analysis ------------------------------------------------------------------------------
def analyse_arm(rec: ArmRecord, spec: PlantSpec, faults: Sequence[FaultSpec]) -> dict[str, Any]:
    """All X3 metrics of one arm: per-day tables, recovery list and totals."""
    viol = plant_violations(rec.frame, spec)
    quota = quota_misses(rec.frame, spec)
    daily = daily_violation_table(viol, quota)
    twin_daily, hourly = twin_accuracy(rec.frame, spec, rec.timeline)
    daily = daily.join(twin_daily)
    n_rec = pd.Series([r["day"] for r in rec.recalibrations], dtype=int).value_counts()
    n_acc = pd.Series([r["day"] for r in rec.recalibrations if r.get("accepted")],
                      dtype=int).value_counts()
    n_rep = pd.Series([r["day"] for r in rec.replans if r.get("reason") != "day_start"],
                      dtype=int).value_counts()
    n_rep_drift = pd.Series([r["day"] for r in rec.replans if r.get("reason") == "drift"],
                            dtype=int).value_counts()
    T = spec.time.horizon_steps
    n_drift = pd.Series([int(k) // T for k in rec.drift_k], dtype=int).value_counts()
    for col, s in (("recalibrations", n_rec), ("recal_accepted", n_acc), ("replans", n_rep),
                   ("replans_drift", n_rep_drift), ("drift_events", n_drift)):
        daily[col] = s.reindex(daily.index).fillna(0).astype(float)
    if rec.in_band is not None:
        ib = rec.in_band
        day_of = pd.Series(ib.index // T, index=ib.index)
        daily["out_of_band_frac"] = (~ib.astype(bool)).groupby(day_of).mean().reindex(daily.index)
    recov = recovery_times(viol, faults, spec, hourly, rec.in_band)
    if rec.daily_summary is not None:  # runner's own KPIs (noise-free plant truth)
        rs = rec.daily_summary.set_index("day")
        for c in ("plant_violation_steps", "unmet_cooling_kwh_th", "t_chws_excursion_steps",
                  "grid_kwh", "total_inr", "peak_kw", "all_quotas_met", "plans_fallback",
                  "steps_dispatched_safe", "monitor_out_of_band_frac"):
            if c in rs.columns:
                daily[f"runner_{c}"] = rs[c].reindex(daily.index).astype(float)
    totals = {
        "viol_steps": float(daily["viol_steps"].sum()),
        "unmet_kwh_th": float(daily["unmet_kwh_th"].sum()),
        "quota_misses": float(daily["quota_misses"].sum()),
        "recalibrations": float(daily["recalibrations"].sum()),
        "recal_accepted": float(daily["recal_accepted"].sum()),
        "replans": float(daily["replans"].sum()),
        "replans_drift": float(daily["replans_drift"].sum()),
        "drift_events": float(daily["drift_events"].sum()),
        "g14_pass_days": int(daily["g14_pass"].sum()),
        "n_days": len(daily),
    }
    for c in ("runner_plant_violation_steps", "runner_unmet_cooling_kwh_th", "runner_total_inr",
              "runner_grid_kwh", "runner_plans_fallback", "runner_steps_dispatched_safe"):
        if c in daily.columns:
            totals[c] = float(daily[c].sum())
    per_day_ci = {c: mean_ci(daily[c].to_numpy()) for c in
                  ("viol_steps", "unmet_kwh_th", "grid_cv", "grid_nmbe", "chiller_cv",
                   "chiller_nmbe", "tes_soc_mae")}
    abs_nmbe = {f"abs_{c}": mean_ci(daily[c].abs().to_numpy()) for c in ("grid_nmbe", "chiller_nmbe")}
    per_day_ci.update(abs_nmbe)
    return {"daily": daily, "hourly": hourly, "recovery": recov, "totals": totals,
            "per_day_ci": per_day_ci, "violations": viol}


def compare_arms(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Paired (by day) differences ``a - b`` with 95 % t-intervals."""
    da, db = a["daily"], b["daily"]
    idx = da.index.intersection(db.index)
    out: dict[str, Any] = {}
    for c in ("viol_steps", "unmet_kwh_th", "grid_cv", "chiller_cv"):
        out[c] = mean_ci((da.loc[idx, c] - db.loc[idx, c]).to_numpy())
    for c in ("grid_nmbe", "chiller_nmbe"):
        out[f"abs_{c}"] = mean_ci((da.loc[idx, c].abs() - db.loc[idx, c].abs()).to_numpy())
    return out


def plot_results(res: Mapping[str, dict[str, Any]], faults: Sequence[FaultSpec],
                 spec: PlantSpec, out: Path) -> list[Path]:
    """PNG figures: twin NMBE/CV over time, rolling chiller NMBE, violations per day."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"recal": "#1f77b4", "norecal": "#d62728"}
    paths = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for arm, r in res.items():
        d = r["daily"]
        for ax, c in zip(axes.ravel(), ("chiller_nmbe", "chiller_cv", "grid_nmbe", "grid_cv"),
                         strict=True):
            ax.plot(d.index, d[c], "o-", color=colors.get(arm), label=arm)
            ax.set_title(c.replace("_", " ") + " (%)")
    for ax, lim in zip(axes.ravel(), (NMBE_LIMIT, CV_LIMIT, NMBE_LIMIT, CV_LIMIT), strict=True):
        ax.axhline(lim, color="grey", ls="--", lw=0.8)
        if lim == NMBE_LIMIT:
            ax.axhline(-lim, color="grey", ls="--", lw=0.8)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("day")
    axes[0, 0].legend()
    fig.suptitle("X3: twin hourly G14 metrics per day (twin in force)")
    fig.tight_layout()
    p = out / "x3_twin_g14_daily.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(11, 4))
    for arm, r in res.items():
        h = r["hourly"]
        rn = rolling_nmbe(h, "chiller")
        x = np.arange(len(rn)) / 24.0
        ax.plot(x, rn.to_numpy(), color=colors.get(arm), label=arm)
        for rc in r.get("recal_k", []):
            ax.axvline(rc / spec.time.horizon_steps, color=colors.get(arm), alpha=0.25, lw=0.8)
    ax.axhline(NMBE_LIMIT, color="grey", ls="--", lw=0.8)
    ax.axhline(-NMBE_LIMIT, color="grey", ls="--", lw=0.8)
    for f in faults:
        if f.kind != "chiller_fouling":
            ax.axvspan(f.day + f.start_step / spec.time.horizon_steps,
                       f.day + (f.end_step or f.start_step + 1) / spec.time.horizon_steps,
                       color="orange", alpha=0.2)
    ax.set_xlabel("day of run")
    ax.set_ylabel("rolling 24 h chiller NMBE (%)")
    ax.set_title(f"Chiller-power bias of the twin in force (fouling ramp days 1-{FOULING_RAMP_DAYS}; "
                 "shaded: breakdowns / PV error; thin lines: recalibrations)",
                 fontsize=9)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = out / "x3_rolling_chiller_nmbe.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(9, 3.5))
    w = 0.4
    for i, (arm, r) in enumerate(res.items()):
        d = r["daily"]
        ax.bar(d.index + (i - 0.5) * w, d["viol_steps"], width=w, color=colors.get(arm), label=arm)
    ax.set_xlabel("day")
    ax.set_ylabel("plant-side violating steps")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = out / "x3_violations_daily.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)
    return paths


def write_outputs(recs: Mapping[str, ArmRecord], spec: PlantSpec, faults: Sequence[FaultSpec],
                  out: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    """Analyse every arm and write JSON + CSV + PNG under ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    res = {arm: analyse_arm(r, spec, faults) for arm, r in recs.items()}
    for arm, r in res.items():
        r["recal_k"] = [int(x["k"]) if "k" in x else int(x["day"]) * spec.time.horizon_steps
                        + int(x["t"]) for x in recs[arm].recalibrations if x.get("accepted")]
        r["daily"].to_csv(out / f"x3_daily_{arm}.csv")
        r["hourly"].to_csv(out / f"x3_hourly_twin_{arm}.csv")
        pd.DataFrame(r["recovery"]).to_csv(out / f"x3_recovery_{arm}.csv", index=False)
    headline = []
    for arm, r in res.items():
        t, ci = r["totals"], r["per_day_ci"]
        row = {"arm": arm, **t}
        for c in ("viol_steps", "grid_cv", "abs_grid_nmbe", "chiller_cv", "abs_chiller_nmbe",
                  "tes_soc_mae"):
            row[f"{c}_mean"] = ci[c]["mean"]
            row[f"{c}_ci95"] = [ci[c]["lo"], ci[c]["hi"]]
        for rv in r["recovery"]:
            row[f"recovery_h_{rv['fault']}"] = rv["recovery_h"]
            row[f"recovery_censored_{rv['fault']}"] = bool(rv["censored"])
        headline.append(row)
    pd.DataFrame(headline).to_csv(out / "x3_headline.csv", index=False)
    cmp_ = compare_arms(res["recal"], res["norecal"]) if {"recal", "norecal"} <= set(res) else {}
    fault_rows = [{"fid": f.fid, "kind": f.kind, "target": f.target, "day": f.day,
                   "start_step": f.start_step, "end_step": f.end_step,
                   "magnitude": f.magnitude} for f in faults]
    pd.DataFrame(fault_rows).to_csv(out / "x3_fault_schedule.csv", index=False)
    summary = {
        "config": dict(config),
        "faults": fault_rows,
        "headline": headline,
        "paired_recal_minus_norecal": cmp_,
        "arms": {arm: {"totals": r["totals"], "per_day_ci": r["per_day_ci"],
                       "recovery": [{k: (bool(v) if isinstance(v, np.bool_) else v)
                                     for k, v in x.items()} for x in r["recovery"]],
                       "recalibrations": recs[arm].recalibrations,
                       "daily": json.loads(r["daily"].to_json(orient="index"))}
                 for arm, r in res.items()},
    }
    _write_json(out / "x3_results.json", summary)
    plot_results(res, faults, spec, out)
    return summary


# ---- driver --------------------------------------------------------------------------------
def run_arm(arm: str, loop: str, n_days: int, start: str, seed: int, weather: str,
            out: str) -> str:
    """Run one arm and save its `ArmRecord` under ``out/runs/<arm>`` (process-pool safe)."""
    import torch

    torch.set_num_threads(2)
    spec = load_spec()
    faults = fault_schedule(spec, n_days)
    days = build_days(spec, n_days, start, seed, weather, faults)
    t0 = time.perf_counter()
    if loop == "fallback":
        rec = run_fallback_arm(spec, days, recalibrate=(arm == "recal"), arm=arm)
    elif loop == "runner":
        rec = run_runner_arm(spec, days, recalibrate=(arm == "recal"), arm=arm, seed=seed,
                             out_dir=Path(out) / "runs" / arm / "runner")
    else:
        raise ValueError(loop)
    rec.meta.update({"wall_s": time.perf_counter() - t0, "n_days": n_days, "start": start,
                     "seed": seed, "weather": weather})
    rec.save(Path(out) / "runs" / arm)
    return arm


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--loop", choices=("fallback", "runner"), default="runner")
    ap.add_argument("--days", type=int, default=N_DAYS)
    ap.add_argument("--start", default=START_DATE)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--weather", choices=("openmeteo", "synthetic"), default="openmeteo")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=str(RESULTS))
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args(argv)
    arms = [x for x in a.arms.split(",") if x]
    out = Path(a.out)
    if not a.analyse_only:
        args = [(arm, a.loop, a.days, a.start, a.seed, a.weather, str(out)) for arm in arms]
        if a.workers > 1 and len(arms) > 1:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=min(a.workers, 2)) as ex:
                for done in ex.map(run_arm, *zip(*args, strict=True)):
                    print(f"arm {done} finished", flush=True)
        else:
            for x in args:
                print(f"arm {run_arm(*x)} finished", flush=True)
    spec = load_spec()
    faults = fault_schedule(spec, a.days)
    recs = {arm: ArmRecord.load(out / "runs" / arm) for arm in arms}
    cfg = {"loop": a.loop, "days": a.days, "start": a.start, "seed": a.seed,
           "weather": a.weather, "arms": arms,
           "arm_meta": {arm: r.meta for arm, r in recs.items()}}
    summary = write_outputs(recs, spec, faults, out, cfg)
    print(json.dumps(summary["headline"], indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



USE_LEDGER = False  # gate/ledger off for X3 (not what X3 measures; saves ~20 s per day)
PLANNER_N = 8      # candidates per planning call (N_CANDIDATES=32 took ~230 s per call on the
PLANNER_MAX_REPAIRS = 4  # loaded 8-core CPU vs ~4-11 s for n=8; see results/x3/README.md)


def run_runner_arm(spec: PlantSpec, days: Sequence[Any], recalibrate: bool, *, arm: str,
                   seed: int, out_dir: Path, ledger: bool | None = None,
                   controller: Any = None) -> ArmRecord:
    """Run ``veritwin.runner.run_closed_loop`` with `VeriTwinPlanner` (drift replan on; the
    ``recalibrate`` flag is the only difference between the arms) and convert its outputs."""
    from veritwin.planner import VeriTwinPlanner
    from veritwin.runner import DEFAULT_MODEL_PATH, load_twin, run_closed_loop

    use_ledger = USE_LEDGER if ledger is None else ledger
    twin = load_twin(spec)
    base = twin.to_params()
    ctrl = controller if controller is not None else VeriTwinPlanner(
        spec, twin, model_path=DEFAULT_MODEL_PATH, device="cpu", seed=seed, n=PLANNER_N,
        max_repairs=PLANNER_MAX_REPAIRS)
    res = run_closed_loop(spec, days, ctrl, ledger=use_ledger, twin=twin,
                          drift_replan=True, recalibrate=recalibrate, seed=seed,
                          out_dir=out_dir, meta={"experiment": "x3", "arm": arm})
    return arm_from_runner_dir(Path(out_dir), spec, base, arm, res.meta)


def arm_from_runner_dir(out_dir: Path, spec: PlantSpec, base_params: Any, arm: str,
                        meta: Mapping[str, Any] | None = None) -> ArmRecord:
    """`ArmRecord` from the files ``run_closed_loop`` wrote under ``out_dir``."""
    from veritwin.twin.params import TwinParams

    T = spec.time.horizon_steps
    frame = pd.read_parquet(out_dir / "telemetry.parquet")
    # the runner logs step rows only: rebuild a reset row per day (the previous step's
    # end, same instant) so each day frame starts from the measured state
    rows = []
    for d, g in frame.groupby("day", sort=True):
        if (g["t"] == -1).any():
            rows.append(g)
            continue
        if d > 0:
            prev = frame[frame["day"] == d - 1].iloc[[-1]].copy()
            prev["t"] = -1
            prev["day"] = d
            for m in MACHINE_IDS:
                prev[f"units_{m}"] = 0.0
            rows.append(pd.concat([prev, g]))
        else:
            rows.append(g)
    frame = pd.concat(rows)
    recals = json.loads((out_dir / "recalibrations.json").read_text())
    entries = [(0, base_params)]
    cur = base_params.to_dict()
    for r in recals:
        r["k"] = int(r["day"]) * T + int(r["t"])
        if r.get("accepted"):
            for name, (_old, new) in r.get("changes", {}).items():
                cur[name] = float(new)
            entries.append((r["k"], TwinParams.from_dict(dict(cur))))
    plans = json.loads((out_dir / "plans.json").read_text())
    replans = [{"day": int(p["day"]), "t": int(p["t"]), "k": int(p["day"]) * T + int(p["t"]),
                "reason": "day_start" if p["reason"] == "initial" else p["reason"],
                "fallback": bool(p.get("fallback", False))} for p in plans]
    drift_k = [r["k"] for r in replans if r["reason"] == "drift"]
    ib: dict[int, bool] = {}
    ev_path = out_dir / "evidence.json"
    if ev_path.exists():
        for h in json.loads(ev_path.read_text()):
            for leaf in h["leaves"]:
                ib[int(h["day"]) * T + int(leaf["t"])] = bool(leaf["pass"])
    summ = pd.read_csv(out_dir / "daily_summary.csv")
    return ArmRecord(arm, frame, TwinTimeline(entries), recals, replans, drift_k,
                     pd.Series(ib).sort_index() if ib else None, summ,
                     meta={"loop": "runner", **{k: v for k, v in (meta or {}).items()
                                                if k in ("ledger", "run_wall_s", "seed",
                                                         "replan_every", "drift_cooldown",
                                                         "monitor_m_steps", "twin_versions",
                                                         "controller")}})
