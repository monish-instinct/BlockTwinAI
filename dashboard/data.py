"""Discovery and tolerant loading of run outputs, artifacts and experiment results.

The closed-loop runner (``veritwin.runner``) and the experiments are developed in parallel, so
nothing here assumes a fixed file name beyond the documented ones; JSON files are classified by
their content. Every loader returns ``None`` / empty containers instead of raising when a file
is missing or unreadable, so every dashboard page degrades gracefully.

Recognised in a run directory (any depth <= 3, ``artifacts/`` excluded):

- ``daily_summary.json`` (``{"run": {...}, "days": [...]}``) or ``daily_summary.csv``;
- ``telemetry.parquet`` (tag columns, tz-aware timestamp index, optional ``day``/``t``);
- plan packages: JSON with ``plan_id`` and ``commitment`` (``PlanPackage.to_dict``);
- chain log: JSON with ``events`` and ``deployment``/``receipts`` (``Ledger.export_log``);
- gate log: JSON with ``events``, ``alarms`` and ``stats`` (``ExecutionGate.export_log``);
- evidence: JSON with ``hours`` (list of ``HourEvidence.to_dict``);
- repair record: JSON with ``u_violating`` and ``u_repaired``;
- plan bundle: JSON with ``u``, ``states`` and ``report``;
- ``*.png`` figures; an ``artifacts/`` content-addressed store.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
RESULTS_DIR = ROOT / "results"
ARTIFACTS_DIR = ROOT / "artifacts"
DEMO_DIR = Path(__file__).resolve().parent / "_demo_run"

EXTRA_RUNS_ENV = "VERITWIN_RUNS"
"""Optional extra run folders (or parents of run folders), separated by os.pathsep."""
MAX_JSON_BYTES = 40_000_000
RUN_MARKERS = ("daily_summary.json", "daily_summary.csv", "telemetry.parquet")


def read_json(path: str | Path) -> Any | None:
    """Parsed JSON, or None when missing / unreadable / too large."""
    try:
        p = Path(path)
        if not p.is_file() or p.stat().st_size > MAX_JSON_BYTES:
            return None
        return json.loads(p.read_text())
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _files(run_dir: Path, pattern: str, max_depth: int = 3) -> list[Path]:
    out = []
    for p in run_dir.rglob(pattern):
        rel = p.relative_to(run_dir)
        if "artifacts" in rel.parts[:-1] or len(rel.parts) > max_depth + 1:
            continue
        if p.is_file():
            out.append(p)
    return sorted(out)


def is_run_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if any((path / m).is_file() for m in RUN_MARKERS):
        return True
    return (path / "plans").is_dir() or any(path.glob("ledger*.json"))


def _result_runs(results_dir: Path, max_depth: int = 4) -> list[Path]:
    """Run directories inside experiment outputs (e.g. results/x2/runs/b1), sorted."""
    out: list[Path] = []
    if not results_dir.is_dir():
        return out

    def walk(d: Path, depth: int) -> None:
        if depth > max_depth or d.name == "artifacts":
            return
        if depth > 1 and is_run_dir(d):
            out.append(d)
        try:
            subs = sorted(p for p in d.iterdir() if p.is_dir())
        except OSError:
            return
        for sub in subs:
            walk(sub, depth + 1)

    walk(results_dir, 0)
    return out


def discover_runs(runs_dir: Path | None = None, demo_dir: Path | None = None,
                  results_dir: Path | None = None) -> dict[str, Path]:
    """``{label: path}`` of run directories: runs/ (newest first), runs inside results/, and
    the dashboard's demo run (if built). Defaults are read from the module globals at call
    time (so tests can point them elsewhere)."""
    runs_dir = RUNS_DIR if runs_dir is None else runs_dir
    demo_dir = DEMO_DIR if demo_dir is None else demo_dir
    results_dir = RESULTS_DIR if results_dir is None else results_dir
    found: list[tuple[float, str, Path]] = []
    if runs_dir.is_dir():
        for d in runs_dir.iterdir():
            if is_run_dir(d):
                found.append((d.stat().st_mtime, d.name, d))
            elif d.is_dir():  # one level of nesting (runs/<group>/<run>)
                for sub in d.iterdir():
                    if is_run_dir(sub):
                        found.append((sub.stat().st_mtime, f"{d.name}/{sub.name}", sub))
    found.sort(key=lambda x: -x[0])
    out = {label: p for _, label, p in found}
    for p in _result_runs(results_dir):
        out.setdefault("results/" + str(p.relative_to(results_dir)), p)
    for extra in filter(None, os.environ.get(EXTRA_RUNS_ENV, "").split(os.pathsep)):
        e = Path(extra).expanduser()
        cands = [e] if is_run_dir(e) else (sorted(q for q in e.iterdir() if is_run_dir(q))
                                           if e.is_dir() else [])
        for q in cands:
            out.setdefault(f"{q.name} ({q.parent})", q)
    if is_run_dir(demo_dir):
        out["dashboard demo (live-built)"] = demo_dir
    return out


@dataclass
class RunData:
    """Everything the dashboard found for one run (all fields optional)."""

    path: Path
    run_meta: dict[str, Any] = field(default_factory=dict)
    days: pd.DataFrame | None = None
    telemetry: pd.DataFrame | None = None
    packages: list[dict[str, Any]] = field(default_factory=list)
    package_files: list[Path] = field(default_factory=list)
    ledger_log: dict[str, Any] | None = None
    gate_log: dict[str, Any] | None = None
    evidence: dict[str, Any] | None = None
    repair: dict[str, Any] | None = None
    bundle: dict[str, Any] | None = None
    plan_records: list[dict[str, Any]] = field(default_factory=list)
    alarms: list[dict[str, Any]] = field(default_factory=list)
    recalibrations: list[dict[str, Any]] = field(default_factory=list)
    figures: list[Path] = field(default_factory=list)
    artifacts_dir: Path | None = None
    other_json: list[Path] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.path.name


def classify_json(obj: Any) -> str | None:
    """Kind of a run JSON document by its keys (see the module docstring)."""
    if isinstance(obj, dict):
        if "plan_id" in obj and "commitment" in obj:
            return "package"
        if "u_violating" in obj and "u_repaired" in obj:
            return "repair"
        if "events" in obj and ("deployment" in obj or "receipts" in obj):
            return "ledger"
        if "events" in obj and "stats" in obj and "alarms" in obj:
            return "gate"
        if "hours" in obj and isinstance(obj["hours"], list):
            return "evidence"
        if "days" in obj and "run" in obj:
            return "summary"
        if "u" in obj and "states" in obj and "report" in obj:
            return "bundle"
    if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj[:5]):
        head = obj[:5]
        if all("plan_id" in x and "commitment" in x for x in head):
            return "package_list"
        if all("leaves" in x and "hour" in x for x in head):
            return "evidence_list"
        if all("plan_id" in x and ("gate_reason" in x or "stats" in x) for x in head):
            return "plan_records"
        if all("kind" in x and "reason" in x for x in head):
            return "alarms"
        if all("accepted" in x for x in head):
            return "recalibrations"
    return None


def load_summary(run_dir: Path) -> tuple[dict[str, Any], pd.DataFrame | None]:
    doc = read_json(run_dir / "daily_summary.json")
    if isinstance(doc, dict) and isinstance(doc.get("days"), list):
        days = pd.DataFrame(doc["days"]) if doc["days"] else None
        return dict(doc.get("run") or {}), days
    csv = run_dir / "daily_summary.csv"
    if csv.is_file():
        try:
            return {}, pd.read_csv(csv)
        except (OSError, ValueError):
            pass
    return {}, None


def load_telemetry(run_dir: Path) -> pd.DataFrame | None:
    for p in [run_dir / "telemetry.parquet", *_files(run_dir, "telemetry*.parquet", 2)]:
        if p.is_file():
            try:
                df = pd.read_parquet(p)
            except Exception:  # noqa: BLE001, S112 - unreadable file: try the next one
                continue
            if not isinstance(df.index, pd.DatetimeIndex) and "timestamp" in df.columns:
                df = df.set_index(pd.to_datetime(df["timestamp"]))
            return df
    return None


def load_run(run_dir: str | Path) -> RunData:
    """Load every recognised output of ``run_dir`` (never raises)."""
    path = Path(run_dir)
    rd = RunData(path=path)
    try:
        rd.run_meta, rd.days = load_summary(path)
    except Exception as exc:  # noqa: BLE001
        rd.errors.append(f"daily summary: {exc}")
    try:
        rd.telemetry = load_telemetry(path)
    except Exception as exc:  # noqa: BLE001
        rd.errors.append(f"telemetry: {exc}")
    for p in _files(path, "*.json"):
        if p.name == "daily_summary.json":
            continue
        obj = read_json(p)
        kind = classify_json(obj)
        if kind == "package":
            rd.packages.append(obj)
            rd.package_files.append(p)
        elif kind == "package_list":
            for x in obj:
                rd.packages.append(x)
                rd.package_files.append(p)
        elif kind == "ledger" and rd.ledger_log is None:
            rd.ledger_log = obj
        elif kind == "gate" and rd.gate_log is None:
            rd.gate_log = obj
        elif kind == "evidence" and rd.evidence is None:
            rd.evidence = obj
        elif kind == "evidence_list" and rd.evidence is None:
            rd.evidence = {"hours": obj}
        elif kind == "plan_records" and not rd.plan_records:
            rd.plan_records = obj
        elif kind == "alarms" and not rd.alarms:
            rd.alarms = obj
        elif kind == "recalibrations" and not rd.recalibrations:
            rd.recalibrations = obj
        elif kind == "repair" and rd.repair is None:
            rd.repair = obj
        elif kind == "bundle" and rd.bundle is None:
            rd.bundle = obj
        elif kind is None:
            rd.other_json.append(p)
    rd.figures = _files(path, "*.png", 2)
    for cand in (path / "artifacts", ARTIFACTS_DIR):
        if cand.is_dir() and any(cand.iterdir()):
            rd.artifacts_dir = cand
            break
    return rd


# ---- KPIs ---------------------------------------------------------------------------------------

KPI_FIELDS = {
    "total_inr": ("Total cost", "INR"),
    "energy_inr": ("Energy cost", "INR"),
    "demand_inr": ("Demand charge", "INR"),
    "grid_kwh": ("Grid energy", "kWh"),
    "grid_kwh_per_unit": ("Grid kWh / unit", "kWh"),
    "inr_per_unit": ("Cost / unit", "INR"),
    "peak_kw": ("Peak demand", "kW"),
    "co2_kg": ("CO2", "kg"),
    "units_total": ("Units produced", "units"),
}


def run_kpis(days: pd.DataFrame | None) -> dict[str, float]:
    """Totals / means over the run's days: sums for energy, cost, CO2, units; mean of
    per-unit ratios; max of peak kW."""
    if days is None or days.empty:
        return {}
    out: dict[str, float] = {}
    for col in ("total_inr", "energy_inr", "demand_inr", "grid_kwh", "co2_kg", "units_total",
                "pv_used_kwh", "chillers_kwh", "unmet_cooling_kwh_th"):
        if col in days:
            out[col] = float(pd.to_numeric(days[col], errors="coerce").sum())
    if "peak_kw" in days:
        out["peak_kw"] = float(pd.to_numeric(days["peak_kw"], errors="coerce").max())
    if "grid_kwh" in out and out.get("units_total"):
        out["grid_kwh_per_unit"] = out["grid_kwh"] / out["units_total"]
    if "total_inr" in out and out.get("units_total"):
        out["inr_per_unit"] = out["total_inr"] / out["units_total"]
    quota_cols = [c for c in days.columns if c.startswith("quota_met_")]
    if "all_quotas_met" in days:
        out["quota_days_met"] = float(days["all_quotas_met"].astype(bool).sum())
    elif quota_cols:
        out["quota_days_met"] = float(days[quota_cols].astype(bool).all(axis=1).sum())
    out["n_days"] = float(len(days))
    for col in ("violations", "plant_violations", "n_violations", "plant_violation_steps",
                "out_of_band_steps", "replans", "recalibrations", "quota_shortfall_units"):
        if col in days:
            out[col] = float(pd.to_numeric(days[col], errors="coerce").sum())
    return out


def all_runs_table(runs: dict[str, Path]) -> pd.DataFrame:
    """One row of KPIs per run that has a daily summary (for the cross-run comparison)."""
    rows = []
    for label, p in runs.items():
        meta, days = load_summary(p)
        k = run_kpis(days)
        if not k:
            continue
        rows.append({
            "run": label,
            "controller": meta.get("controller_choice") or meta.get("controller", "?"),
            "weather": meta.get("weather", "?"),
            "days": int(k.get("n_days", 0)),
            "cost INR/day": k.get("total_inr", float("nan")) / max(k.get("n_days", 1), 1),
            "kWh/unit": k.get("grid_kwh_per_unit"),
            "INR/unit": k.get("inr_per_unit"),
            "peak kW": k.get("peak_kw"),
            "CO2 kg/day": k.get("co2_kg", float("nan")) / max(k.get("n_days", 1), 1),
            "quota days met": int(k.get("quota_days_met", 0)),
        })
    return pd.DataFrame(rows)


# ---- experiments --------------------------------------------------------------------------------


@dataclass
class ExperimentData:
    name: str
    path: Path
    readme: str | None = None
    tables: dict[str, Any] = field(default_factory=dict)  # top-level JSON, parsed
    csvs: dict[str, pd.DataFrame] = field(default_factory=dict)  # top-level CSV
    figures: list[Path] = field(default_factory=list)  # top-level PNG
    nested: dict[str, int] = field(default_factory=dict)  # sub-folder -> number of files
    logs: list[Path] = field(default_factory=list)


def discover_experiments(results_dir: Path | None = None) -> list[ExperimentData]:
    """Every ``results/<x>/`` directory: its top-level JSON, CSV, PNG and README (the
    experiment's tables and figures); sub-folders (raw runs, artifacts) are only counted."""
    results_dir = RESULTS_DIR if results_dir is None else results_dir
    out: list[ExperimentData] = []
    if not results_dir.is_dir():
        return out
    for d in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        ex = ExperimentData(name=d.name, path=d)
        readme = d / "README.md"
        if readme.is_file():
            try:
                ex.readme = readme.read_text()
            except OSError:
                pass
        for p in sorted(d.iterdir()):
            if p.is_dir():
                try:
                    ex.nested[p.name] = sum(1 for q in p.rglob("*") if q.is_file())
                except OSError:
                    ex.nested[p.name] = -1
            elif p.suffix == ".json":
                obj = read_json(p)
                if obj is not None:
                    ex.tables[p.name] = obj
            elif p.suffix == ".csv":
                try:
                    ex.csvs[p.name] = pd.read_csv(p)
                except (OSError, ValueError):
                    pass
            elif p.suffix.lower() == ".png":
                ex.figures.append(p)
            elif p.suffix == ".log":
                ex.logs.append(p)
        out.append(ex)
    return out


def with_ci(df: pd.DataFrame, suffixes: tuple[str, ...] = ("_ci95", "_half_width")
            ) -> pd.DataFrame:
    """Merge ``X`` and ``X_ci95`` columns into one ``"mean +/- ci"`` text column (tables of
    experiment summaries); frames without such pairs are returned unchanged."""
    cols = list(df.columns)
    pairs = {c: c + sfx for c in cols for sfx in suffixes if c + sfx in cols}
    if not pairs:
        return df
    out = pd.DataFrame(index=df.index)
    skip = set(pairs.values())
    for c in cols:
        if c in skip:
            continue
        if c in pairs:
            m = pd.to_numeric(df[c], errors="coerce")
            h = pd.to_numeric(df[pairs[c]], errors="coerce")
            mag = np.nanmax(np.abs(m.to_numpy(dtype=float))) if m.notna().any() else 1.0
            nd = 0 if mag >= 1000 else (1 if mag >= 100 else (2 if mag >= 1 else 4))
            out[c] = [("-" if pd.isna(a) else f"{a:,.{nd}f}") +
                      ("" if pd.isna(b) else f" +/- {b:,.{nd}f}") for a, b in zip(m, h)]
        else:
            out[c] = df[c]
    return out


def results_summary(results_dir: Path | None = None) -> str | None:
    p = (RESULTS_DIR if results_dir is None else results_dir) / "SUMMARY.md"
    try:
        return p.read_text() if p.is_file() else None
    except OSError:
        return None


def json_to_frame(obj: Any) -> pd.DataFrame | None:
    """Best-effort table view of an experiment JSON (list of records, dict of records, or a
    dict of scalars); None when it does not look tabular."""
    try:
        if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj):
            return pd.json_normalize(obj)
        if isinstance(obj, dict):
            for key in ("rows", "table", "records", "results", "methods"):
                v = obj.get(key)
                if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                    return pd.json_normalize(v)
                if isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values()):
                    return pd.DataFrame(v).T.reset_index(names="name")
            if obj and all(isinstance(x, dict) for x in obj.values()):
                return pd.json_normalize(list(obj.values())).assign(
                    name=list(obj.keys())).set_index("name").reset_index()
            if obj and all(not isinstance(x, dict | list) for x in obj.values()):
                return pd.DataFrame({"key": list(obj.keys()),
                                     "value": [str(v) for v in obj.values()]})
    except Exception:  # noqa: BLE001
        return None
    return None
