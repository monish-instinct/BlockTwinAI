"""Run a rule-based controller on the Python plant emulator for N consecutive days.

Usage::

    uv run python scripts/simulate_day.py --days 3 --weather synthetic --name demo
    uv run python scripts/simulate_day.py --days 3 --weather openmeteo --start-date 2025-04-14
    uv run python scripts/simulate_day.py --days 3 --controller tod   # plain TOD practice

``--controller rule`` (default) or ``enhanced`` is ``RuleBasedController`` (enhanced rule-based,
the safe schedule, ``veritwin.baselines.SAFE_SCHEDULE``); ``--controller tod`` or ``practice`` is
``TimeOfDayController`` (plain fixed time-of-day schedule, ``PRACTICE_BASELINE``). Which of the
two is experiment B1 is an open contract question (the Phase 1 text names
``RuleBasedController`` "today's practice"); every run records the choice and
``controller.config()`` (class, label, role, battery rule) in ``daily_summary.json``.

Days are chained with ``PythonPlant.reset(day, seed, carry=True)`` (tank, battery, chiller
timers, faults and repairs continue across midnight). The controller re-plans every
``--replan-every`` steps from the measured state (reported SOCs, unit counters, last chiller
output, running grid peak), the way the closed-loop runner uses it.

Writes under ``runs/<name>/``:

- ``telemetry.parquet``: reported (noisy) measurements, one row per step (``day`` column added,
  layout of ``veritwin.data.telemetry``), ``telemetry_true.parquet``: the same without sensor
  noise or sensor faults, ``diagnostics.parquet``: emulator ``StepInfo`` rows;
- ``daily_summary.csv`` / ``daily_summary.json``: per day kWh, kWh per unit, energy / demand /
  total cost (INR, ``context.tariff``), peak kW, CO2, production vs quota, unmet cooling,
  SOC / grid-limit excursions and chilled-water supply-temperature excursions
  (``t_chws_excursion_steps``, ``t_chws_excess_kh`` = K*h above ``t_chws_max_c``,
  ``t_chws_supply_max_c``, ``warm_cooling_kwh_th`` = load served with too-warm water; a
  plant-side violation that ``unmet_cooling_kwh_th`` does not include), computed from the true
  (noise-free) plant values. Storage
  inventory is accounted for: ``tes_soc_start`` / ``bat_soc_start`` (true SOC at 00:00),
  ``tes_delta_kwh_th`` / ``bat_delta_kwh`` (end minus start stored energy) and their grid-side
  equivalent ``inventory_grid_kwh`` = tank delta / ``inventory_cop`` + battery delta /
  ``eff_charge`` (kWh electric, positive when the day ends with more stored energy than it
  started with, negative when storage was drawn down), valued at the night-rebate energy price
  as ``inventory_inr``. Energy put into storage was bought today for use on a later day, so it
  is taken off today's account and a drawn-down store is charged its refill:
  ``grid_kwh_adj = grid_kwh - inventory_grid_kwh``, ``total_inr_adj = total_inr -
  inventory_inr`` (the convention of ``expert.milp.PlanSimulation.storage_adjusted_inr``).
  The ``*_adj`` columns (also grid_kwh_per_unit_adj, inr_per_unit_adj) are the ones to compare
  between days and controllers with different start / end SOCs;
- ``power.png``, ``cooling.png``, ``soc.png``, ``production.png``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from veritwin.baselines import (
    PRACTICE_BASELINE,
    SAFE_SCHEDULE,
    RuleBasedController,
)
from veritwin.context.scenarios import make_days
from veritwin.context.tariff import TariffModel
from veritwin.context.weather import fetch_openmeteo, openmeteo_cache_path
from veritwin.data.telemetry import TelemetryStore
from veritwin.interfaces import Controller
from veritwin.plant.emulator import PythonPlant
from veritwin.schema import MACHINE_IDS, DayContext, X
from veritwin.spec import REPO_ROOT, PlantSpec, load_spec

# categorical slots of the reference palette, fixed order (dataviz skill)
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

# explicit roles; "rule" / "tod" are the original names of the same two choices
CONTROLLERS: dict[str, type] = {"rule": SAFE_SCHEDULE, "enhanced": SAFE_SCHEDULE,
                                "tod": PRACTICE_BASELINE, "practice": PRACTICE_BASELINE}


def inventory_cop(spec: PlantSpec) -> float:
    """Electric COP used to value a change of tank inventory, kW_th per kW: one chiller at
    full load and reference conditions including its pumps and tower fan,
    ``1 / (1 / ref_cop + aux_kw_per_chiller_on / capacity_kw_th)``."""
    ch = spec.chillers
    return 1.0 / (1.0 / ch.ref_cop + ch.aux_kw_per_chiller_on / ch.capacity_kw_th)


def load_weather(spec: PlantSpec, start: pd.Timestamp, n_days: int) -> pd.DataFrame:
    """Open-Meteo weather for the run: the cached full-year file if it covers the dates,
    otherwise a (cached) download of exactly the requested range."""
    end = start + pd.Timedelta(days=n_days - 1)
    lat, lon = spec.site.latitude, spec.site.longitude
    if start.year == end.year:
        y0, y1 = f"{start.year}-01-01", f"{start.year}-12-31"
        if openmeteo_cache_path(lat, lon, y0, y1, REPO_ROOT / "data" / "weather").exists():
            return fetch_openmeteo(lat, lon, y0, y1, allow_network=False)
    return fetch_openmeteo(lat, lon, start.date(), end.date())


def run(
    spec: PlantSpec, days: list[DayContext], seed: int, replan_every: int,
    ctrl: Controller | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[tuple[float, float]]]:
    """Closed loop over the days (default controller ``RuleBasedController``); returns the
    (reported, true, diagnostics) frames and the true (tank, battery) SOC at each day's 00:00."""
    plant = PythonPlant(spec)
    ctrl = RuleBasedController(spec) if ctrl is None else ctrl
    starts: list[tuple[float, float]] = []
    meas, truth = TelemetryStore(), TelemetryStore()
    info_rows: list[dict] = []
    day_col: list[int] = []
    for d, day in enumerate(days):
        plant.reset(day, seed=seed + d, carry=d > 0)
        x_true = plant.state_vector(measured=False)
        starts.append((float(x_true[X["tes_soc"]]), float(x_true[X["bat_soc"]])))
        plan, p0 = None, 0
        for t in range(len(day.frame)):
            if plan is None or (replan_every > 0 and t % replan_every == 0):
                plan, p0 = ctrl.plan(day, plant.state_vector(measured=True), t), t
            m = plant.step(plan[t - p0])
            meas.append(m)
            assert plant.truth is not None and plant.info is not None
            truth.append(plant.truth)
            row = dataclasses.asdict(plant.info)
            for key in ("fouling", "run_cmd", "forced_down"):
                for i, v in enumerate(row.pop(key)):
                    row[f"{key}_{i + 1}"] = v
            info_rows.append({"day": d, **row})
            day_col.append(d)
    frames = []
    for store in (meas, truth):
        df = store.to_frame()
        df.insert(0, "day", day_col)
        frames.append(df)
    info = pd.DataFrame(info_rows, index=frames[1].index)
    return frames[0], frames[1], info, starts


def daily_summary(spec: PlantSpec, days: list[DayContext], tr: pd.DataFrame,
                  info: pd.DataFrame,
                  starts: list[tuple[float, float]] | None = None) -> pd.DataFrame:
    """Per-day KPIs from the true telemetry (see the module docstring). ``starts`` holds the
    true (tank, battery) SOC at each day's 00:00; when missing, day 0 starts at the spec's
    initial SOCs and later days at the previous day's end."""
    dt = spec.time.dt_h
    tariff = TariffModel(spec)
    st, bat = spec.storage, spec.battery
    cop_inv = inventory_cop(spec)
    night_price = spec.tariff.energy_inr_per_kwh * min(
        [1.0] + [float(p[2]) for p in spec.tariff.periods])  # INR/kWh
    rows = []
    for d, day in enumerate(days):
        x = tr[tr["day"] == d]
        if starts is not None:
            tes0, bat0 = starts[d]
        elif d == 0:
            tes0, bat0 = st.soc_initial, bat.soc_initial
        else:
            prev = tr[tr["day"] == d - 1]
            tes0, bat0 = float(prev["tes_soc"].iloc[-1]), float(prev["bat_soc"].iloc[-1])
        inf = info[info["day"] == d]
        grid = x["p_grid_kw"].to_numpy()
        cost = tariff.day_cost(grid, day.actual.index[: len(grid)])
        p_ch = sum(x[f"p_chiller{i + 1}_kw"] for i in range(spec.chillers.count))
        units = {mid: float(x[f"units_{mid}"].iloc[-1]) for mid in MACHINE_IDS}
        at_deadline = {mid: float(x[f"units_{mid}"].iloc[day.deadline_step[mid] - 1])
                       for mid in MACHINE_IDS}
        total_units = sum(units.values())
        grid_kwh = float(grid.sum() * dt)
        site_kwh = grid_kwh + float(x["p_pv_kw"].sum() * dt) \
            - float(x["p_bat_kw"].sum() * dt)
        q_ch_kwh = float(x["q_ch_kw"].sum() * dt)
        ch_kwh = float(p_ch.sum() * dt)
        tes, soc_b = x["tes_soc"], x["bat_soc"]
        row = {
            "day": d,
            "date": str(day.date.date()),
            "grid_kwh": grid_kwh,
            "site_kwh": site_kwh,
            "pv_used_kwh": float(x["p_pv_kw"].sum() * dt),
            "pv_curtailed_kwh": float(x["p_pv_curtailed_kw"].sum() * dt),
            "base_kwh": float(x["p_base_kw"].sum() * dt),
            "machines_kwh": float(sum(x[f"p_{m}_kw"] for m in MACHINE_IDS).sum() * dt),
            "chillers_kwh": ch_kwh,
            "aux_kwh": float(x["p_aux_kw"].sum() * dt),
            "bat_charge_kwh": float(x["p_bat_kw"].clip(lower=0).sum() * dt),
            "bat_discharge_kwh": float(-x["p_bat_kw"].clip(upper=0).sum() * dt),
            "cooling_kwh_th": q_ch_kwh,
            "chiller_cop": q_ch_kwh / ch_kwh if ch_kwh > 0 else float("nan"),
            "units_total": total_units,
            "grid_kwh_per_unit": grid_kwh / total_units if total_units else float("nan"),
            "site_kwh_per_unit": site_kwh / total_units if total_units else float("nan"),
            "energy_inr": cost["energy_inr"],
            "demand_inr": cost["demand_inr"],
            "total_inr": cost["total_inr"],
            "inr_per_unit": cost["total_inr"] / total_units if total_units else float("nan"),
            "peak_kw": float(grid.max()),
            "co2_kg": float((grid * dt * day.actual["co2_kg_per_kwh"].to_numpy()).sum()),
            "unmet_cooling_kwh_th": float(x["q_unmet_kw"].sum() * dt),
            "spilled_cooling_kwh_th": float(inf["q_spill_kw"].sum() * dt),
            "tes_soc_min": float(tes.min()),
            "tes_soc_max": float(tes.max()),
            "tes_soc_end": float(tes.iloc[-1]),
            "bat_soc_min": float(soc_b.min()),
            "bat_soc_max": float(soc_b.max()),
            "bat_soc_end": float(soc_b.iloc[-1]),
            "tes_soc_excursion_steps": int(((tes < st.soc_min) | (tes > st.soc_max)).sum()),
            "bat_soc_excursion_steps": int(((soc_b < bat.soc_min - 1e-9)
                                            | (soc_b > bat.soc_max + 1e-9)).sum()),
            "grid_limit_excursion_steps": int((grid > spec.grid.import_limit_kw).sum()),
            # supply water warmer than t_chws_max_c (draining tank): served but out of spec
            "t_chws_excursion_steps": int((inf["t_chws_excess_kh"] > 0.0).sum()),
            "t_chws_excess_kh": float(inf["t_chws_excess_kh"].sum()),
            "t_chws_supply_max_c": float(inf["t_sup_max_c"].max()),
            "warm_cooling_kwh_th": float(inf["q_warm_kw"].sum() * dt),
            "chiller_starts": int(sum(
                (x[f"chiller{i + 1}_on"].diff() > 0).sum() for i in range(spec.chillers.count))),
        }
        # storage inventory: energy left in (or taken from) the tank and battery over the day
        tes_delta = (float(tes.iloc[-1]) - tes0) * st.capacity_kwh_th  # kWh_th
        bat_delta = (float(soc_b.iloc[-1]) - bat0) * bat.capacity_kwh  # kWh stored (DC)
        # kWh electric that bought the stored surplus (> 0) or that the drawn energy would cost
        # to put back (< 0); it belongs to another day, so it comes off today's account
        inv_kwh = tes_delta / cop_inv + bat_delta / bat.eff_charge
        grid_adj = grid_kwh - inv_kwh
        total_adj = cost["total_inr"] - inv_kwh * night_price
        row.update({
            "tes_soc_start": tes0,
            "bat_soc_start": bat0,
            "tes_delta_kwh_th": tes_delta,
            "bat_delta_kwh": bat_delta,
            "inventory_grid_kwh": inv_kwh,
            "inventory_inr": inv_kwh * night_price,
            "grid_kwh_adj": grid_adj,
            "total_inr_adj": total_adj,
            "grid_kwh_per_unit_adj": grid_adj / total_units if total_units else float("nan"),
            "inr_per_unit_adj": total_adj / total_units if total_units else float("nan"),
        })
        for mid in MACHINE_IDS:
            row[f"units_{mid}"] = units[mid]
            row[f"quota_{mid}"] = float(day.quotas[mid])
            row[f"units_at_deadline_{mid}"] = at_deadline[mid]
            row[f"quota_met_{mid}"] = bool(at_deadline[mid] >= day.quotas[mid])
        row["all_quotas_met"] = all(row[f"quota_met_{mid}"] for mid in MACHINE_IDS)
        rows.append(row)
    return pd.DataFrame(rows)


def _style(ax: plt.Axes, ylabel: str) -> None:
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False, ncol=5)


def plots(spec: PlantSpec, tr: pd.DataFrame, out: Path) -> None:
    """Power, cooling, SOC and production figures (one y-scale per panel)."""
    ts = tr.index.tz_convert(spec.site.timezone).tz_localize(None)
    kw = {"linewidth": 1.5, "drawstyle": "steps-pre"}

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax = axes[0]
    p_ch = sum(tr[f"p_chiller{i + 1}_kw"] for i in range(spec.chillers.count))
    ax.plot(ts, tr["p_grid_kw"], color=SERIES[0], label="grid import", **kw)
    ax.plot(ts, tr["p_pv_kw"], color=SERIES[3], label="PV used", **kw)
    ax.plot(ts, sum(tr[f"p_{m}_kw"] for m in MACHINE_IDS), color=SERIES[1], label="machines", **kw)
    ax.plot(ts, p_ch + tr["p_aux_kw"], color=SERIES[2], label="chillers + aux", **kw)
    ax.axhline(spec.grid.import_limit_kw, color=MUTED, linewidth=1, linestyle="--",
               label="import limit")
    ax.set_title("Site electric power (15-min means)", loc="left", color=INK, fontsize=10)
    _style(ax, "kW")
    ax = axes[1]
    ax.plot(ts, tr["p_bat_kw"], color=SERIES[6], label="battery (+ charge)", **kw)
    ax.plot(ts, tr["p_base_kw"], color=SERIES[4], label="base load", **kw)
    ax.axhline(0.0, color=MUTED, linewidth=0.8)
    _style(ax, "kW")
    fig.tight_layout()
    fig.savefig(out / "power.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(ts, tr["q_load_kw"], color=SERIES[1], label="cooling load", **kw)
    ax.plot(ts, tr["q_ch_kw"], color=SERIES[0], label="chillers", **kw)
    ax.plot(ts, tr["q_tes_kw"], color=SERIES[2], label="tank (+ charging)", **kw)
    ax.plot(ts, tr["q_unmet_kw"], color=SERIES[7], label="unmet", **kw)
    ax.axhline(0.0, color=MUTED, linewidth=0.8)
    ax.set_title("Chilled-water balance", loc="left", color=INK, fontsize=10)
    _style(ax, "kW_th")
    fig.tight_layout()
    fig.savefig(out / "cooling.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for ax, tag, lim, title, c in (
        (axes[0], "tes_soc", spec.storage, "Tank state of charge", SERIES[2]),
        (axes[1], "bat_soc", spec.battery, "Battery state of charge", SERIES[6]),
    ):
        ax.plot(ts, tr[tag], color=c, label=tag, linewidth=2)
        ax.axhline(lim.soc_min, color=MUTED, linewidth=1, linestyle="--", label="limits")
        ax.axhline(lim.soc_max, color=MUTED, linewidth=1, linestyle="--")
        ax.set_ylim(0, 1)
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        _style(ax, "fraction")
    fig.tight_layout()
    fig.savefig(out / "soc.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    for i, m in enumerate(spec.machines):
        for d in tr["day"].unique():  # counters restart at midnight: one line per day
            sel = (tr["day"] == d).to_numpy()
            ax.plot(ts[sel], tr.loc[sel, f"units_{m.id}"], color=SERIES[i], linewidth=2,
                    label=f"{m.id} units" if d == tr["day"].iloc[0] else None)
        ax.axhline(m.daily_quota_units, color=SERIES[i], linewidth=1, linestyle=":")
    ax.set_title("Cumulative production since 00:00 (dotted: quota)", loc="left", color=INK,
                 fontsize=10)
    _style(ax, "units")
    fig.tight_layout()
    fig.savefig(out / "production.png", dpi=120)
    plt.close(fig)


def controller_config(ctrl: object) -> dict[str, object]:
    """The controller's class, label and flags (``ctrl.config()`` when it has one), so every
    result names exactly which baseline variant produced it."""
    cfg = getattr(ctrl, "config", None)
    return dict(cfg()) if callable(cfg) else {"class": type(ctrl).__name__}


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", type=int, default=1)
    ap.add_argument("--weather", choices=("synthetic", "openmeteo"), default="synthetic")
    ap.add_argument("--start-date", default="2025-04-14")
    ap.add_argument("--name", default=None, help="run name (default: <weather>_<date>_<days>d)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replan-every", type=int, default=4,
                    help="re-plan every k steps from the measured state (0 = plan once a day)")
    ap.add_argument("--controller", choices=tuple(CONTROLLERS), default="rule",
                    help="rule|enhanced = RuleBasedController (enhanced rule-based, safe "
                         "schedule), tod|practice = TimeOfDayController (plain time-of-day "
                         "practice)")
    ap.add_argument("--no-grid-charge", action="store_true",
                    help="battery charges from PV surplus only (the contract's literal rule; "
                         "idle at the reference plant, whose PV never exceeds site load)")
    ap.add_argument("--out-root", default=str(REPO_ROOT / "runs"))
    args = ap.parse_args(argv)
    if args.days < 1:
        ap.error("--days must be >= 1")

    spec = load_spec()
    start = pd.Timestamp(args.start_date)
    weather = "synthetic" if args.weather == "synthetic" else load_weather(spec, start, args.days)
    days = make_days(spec, start, args.days, seed=args.seed, weather=weather)
    name = args.name or f"{args.weather}_{start.date()}_{args.days}d"
    out = Path(args.out_root) / name
    out.mkdir(parents=True, exist_ok=True)

    ctrl = CONTROLLERS[args.controller](spec, grid_charge=not args.no_grid_charge)
    meas, tr, info, starts = run(spec, days, args.seed, args.replan_every, ctrl)
    meas.to_parquet(out / "telemetry.parquet")
    tr.to_parquet(out / "telemetry_true.parquet")
    info.to_parquet(out / "diagnostics.parquet")
    summary = daily_summary(spec, days, tr, info, starts)
    summary.to_csv(out / "daily_summary.csv", index=False)
    meta = {"name": name, "weather": args.weather, "start_date": str(start.date()),
            "days": args.days, "seed": args.seed, "replan_every": args.replan_every,
            "controller": type(ctrl).__name__, "controller_choice": args.controller,
            "controller_config": controller_config(ctrl),
            "plant": "PythonPlant",
            "inventory_cop": inventory_cop(spec)}
    with open(out / "daily_summary.json", "w") as f:
        json.dump({"run": meta, "days": summary.to_dict(orient="records")}, f, indent=1)
    plots(spec, tr, out)

    cols = ["date", "grid_kwh", "grid_kwh_adj", "grid_kwh_per_unit_adj", "total_inr",
            "total_inr_adj", "peak_kw", "co2_kg", "unmet_cooling_kwh_th", "tes_soc_min", "tes_soc_max",
            "bat_soc_start", "bat_soc_min", "bat_soc_end", "all_quotas_met"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary[cols].round(3).to_string(index=False))
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
