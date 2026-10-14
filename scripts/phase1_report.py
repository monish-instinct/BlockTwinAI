"""Plant-vs-twin figures for Phase 1, from the outputs of ``scripts/calibrate_twin.py``.

Usage::

    uv run python scripts/calibrate_twin.py      # first (writes params and telemetry)
    uv run python scripts/phase1_report.py

Reads ``params/twin_params_v1.json``, ``runs/calibration_v1/{test,test_degraded}.parquet``
(unperturbed held-out plans; the ``*_perturbed.parquet`` stress-test sets go to the CSV only) and
``runs/calibration_v1/params_degraded.json`` and writes to ``runs/phase1_report/``:

- ``power_heldout.png``: grid and chiller electric power on the first held-out day, plant
  telemetry vs nominal and calibrated twin fed the applied action echoes (an upper bound);
- ``power_heldout_commanded.png``: the same day with the twin fed the commanded plan and the
  planner's forecast context, open loop over the whole day (how Phase 2+ uses the twin);
- ``soc_heldout.png``: tank and battery SOC, plant vs calibrated twin re-synchronised every
  16 steps and open loop over the whole day;
- ``degraded_chiller.png``: chiller power of the degraded plant (fouled chillers), plant vs
  nominal and calibrated twin;
- ``parity_hourly.png``: hourly measured vs predicted chiller power on the degraded plant;
- ``metrics.png`` and ``metrics.csv``: ASHRAE Guideline 14 hourly CV(RMSE) and NMBE of grid and
  chiller power for every (plant, twin) pair and evaluation mode (``cal.EVAL_MODES``), with the
  30 % / 10 % limits;
- ``evaluation_notes.txt``: how to read the modes.

The nominal twin shares the emulator's chiller, PV and space-cooling equations, and its power
outputs depend only on (actions, context): in mode ``applied_resync`` (realised action echoes,
measured base load) it scores near the sensor-noise floor before any calibration. Those numbers
are an upper bound. On unperturbed plans the commanded modes are near the noise floor too,
apart from the forecast-context error. Cite the degraded plants in the commanded modes, as the
bias reduction and per-signal margins to the G14 limits (not the pass / fail flip alone), as
the evidence that calibration matters; see ``REPORT_NOTES``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from veritwin.spec import REPO_ROOT, PlantSpec, load_spec
from veritwin.twin import calibrate as cal
from veritwin.twin.model import TwinModel
from veritwin.twin.versioning import load_params

# reference palette, fixed categorical order (same as scripts/simulate_day.py)
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C_MEAS, C_NOM, C_CAL, C_OPEN = INK, SERIES[1], SERIES[0], SERIES[2]


def _style(ax: plt.Axes, ylabel: str) -> None:
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def _first_day(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows of the first day of the first block (reset row included)."""
    return frame[(frame["block"] == frame["block"].iloc[0]) & (frame["day"] == 0)]


MODE_LABELS = {
    "applied_resync": "applied echoes, 4 h re-sync (upper bound)",
    "commanded_measured_open_loop_day": "commanded plan, measured context, 24 h open loop",
    "commanded_forecast_open_loop_day": "commanded plan, forecast context, 24 h open loop",
}
MODE_SHORT = {"applied_resync": "applied", "commanded_measured_open_loop_day": "cmd+meas",
              "commanded_forecast_open_loop_day": "cmd+fcst"}


REPORT_NOTES = """\
Apart from forecast-context error and plant degradation, the twin and the emulator are
structurally identical: the nominal twin shares the emulator's chiller, PV, space-cooling,
tank and battery equations, and its power outputs depend only on (actions, context).

Rows with plans = unperturbed (the cited held-out set, also plotted in metrics.png) use the
rule-based controller's plans as is: constraint-respecting, the closest stand-in for Phase 2+
plans, with no command overrides by the plant. 'applied_resync' (realised action echoes,
measured base load) is an upper bound. On the fault-free plant the nominal twin is near the
noise floor in every mode, apart from the forecast-context error of
'commanded_forecast_open_loop_day'; these rows are not evidence that calibration matters.
The evidence is the degraded plant (fouled chillers, derated PV) in
'commanded_forecast_open_loop_day' (how the optimiser uses the twin). Cite it as a margin,
not a pass / fail flip: the bias reduction (|NMBE| nominal minus calibrated) and the
per-signal CV(RMSE) / NMBE of both twins. On the moderate level ('degraded', 12 % / 9 % COP
loss) the nominal chiller NMBE is under one point above the 10 % limit and grid passes, so
the flip there depends on the fault size; the severe level ('degraded severe', 15 % COP loss
on both chillers, 20 % PV derate) breaches the limit clearly. metrics.json
(degradation_sweep, degraded_plant.g14_margins) has the margins.

Rows with plans = perturbed (CSV only) use randomly perturbed plans, the training
distribution, as a stress test. The plant's BMS refuses perturbed battery commands at the
SOC bounds (the twin treats SOC limits as constraints, not clamps) and the chiller staging
re-stages perturbed levels (cmd_overrides_* columns), so commanded-mode errors there measure
those overrides, not the twin. Do not cite them as G14 evidence.
"""


def _predict(twin: TwinModel, frame: pd.DataFrame, spec: PlantSpec, k: int,
             mode: str = "applied_resync") -> pd.DataFrame:
    """Plant vs twin per row in an evaluation mode; ``k`` only applies to re-sync modes."""
    acts, ctx_src, win = cal.EVAL_MODES[mode]
    u = cal.commanded_from_dataset(frame, spec) if acts == "commanded" else None
    ctx = cal.forecast_context_from_dataset(frame) if ctx_src == "forecast" else None
    kk = k if win == "resync" else spec.time.horizon_steps
    return cal.predict_frame(twin, cal.window_batch(frame, spec, kk, u=u, ctx=ctx))


def _hours(idx: pd.DatetimeIndex) -> np.ndarray:
    return (idx - idx[0].normalize()).total_seconds().to_numpy() / 3600.0


def fig_power(spec: PlantSpec, day: pd.DataFrame, nom: TwinModel, calib: TwinModel,
              path: Path, title: str, signals: tuple[str, ...],
              mode: str = "applied_resync") -> None:
    pn = _predict(nom, day, spec, cal.WINDOW_STEPS, mode)
    pc = _predict(calib, day, spec, cal.WINDOW_STEPS, mode)
    labels = {"p_grid_kw": "Grid import, kW", "p_chiller_kw": "Chiller compressors, kW"}
    fig, axes = plt.subplots(len(signals), 1, figsize=(10, 3.2 * len(signals)), sharex=True,
                             squeeze=False)
    h = _hours(pc.index)
    for ax, s in zip(axes[:, 0], signals, strict=True):
        ax.plot(h, pc[f"meas_{s}"], color=C_MEAS, lw=2, label="plant (telemetry)")
        ax.plot(h, pn[f"pred_{s}"], color=C_NOM, lw=2, ls="--", label="twin, nominal")
        ax.plot(h, pc[f"pred_{s}"], color=C_CAL, lw=2, label="twin, calibrated")
        _style(ax, labels[s])
    axes[0, 0].legend(frameon=False, ncol=3, loc="upper left")
    axes[-1, 0].set_xlabel("hour of day (step start)", color=MUTED)
    axes[-1, 0].set_xlim(0, 24)
    fig.suptitle(title, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_soc(spec: PlantSpec, day: pd.DataFrame, calib: TwinModel, path: Path, title: str) -> None:
    rs = _predict(calib, day, spec, cal.WINDOW_STEPS)
    ol = _predict(calib, day, spec, spec.time.horizon_steps)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    h = _hours(rs.index)
    for ax, s, lab in zip(axes, ("tes_soc", "bat_soc"), ("Tank SOC, -", "Battery SOC, -"),
                          strict=True):
        ax.plot(h, rs[f"meas_{s}"], color=C_MEAS, lw=2, label="plant (telemetry)")
        ax.plot(h, rs[f"pred_{s}"], color=C_CAL, lw=2, label="twin, re-sync every 4 h")
        ax.plot(h, ol[f"pred_{s}"], color=C_OPEN, lw=2, ls="--", label="twin, open loop 24 h")
        for x in range(0, 24, 4):
            ax.axvline(x, color=GRID, lw=1, zorder=0)
        ax.set_ylim(0, 1)
        _style(ax, lab)
    axes[0].legend(frameon=False, ncol=3, loc="lower left")
    axes[-1].set_xlabel("hour of day (step start)", color=MUTED)
    axes[-1].set_xlim(0, 24)
    fig.suptitle(title, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _hourly(pf: pd.DataFrame, s: str) -> pd.DataFrame:
    df = pf[[f"meas_{s}", f"pred_{s}"]].dropna()
    g = df.groupby(df.index.floor("h"))
    return g.mean()[g.size() >= 4]


def fig_parity(spec: PlantSpec, frame: pd.DataFrame, nom: TwinModel, calib: TwinModel,
               path: Path, title: str) -> None:
    s = "p_chiller_kw"
    hn = _hourly(_predict(nom, frame, spec, cal.WINDOW_STEPS), s)
    hc = _hourly(_predict(calib, frame, spec, cal.WINDOW_STEPS), s)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    hi = float(max(hn.max().max(), hc.max().max())) * 1.05
    for ax, h, col, name in ((axes[0], hn, C_NOM, "twin, nominal"),
                             (axes[1], hc, C_CAL, "twin, calibrated")):
        ax.plot([0, hi], [0, hi], color=MUTED, lw=1)
        ax.scatter(h[f"meas_{s}"], h[f"pred_{s}"], s=18, color=col, edgecolor="white",
                   linewidth=0.8)
        ax.set_title(name, color=INK, loc="left")
        ax.set_xlabel("plant hourly chiller power, kW", color=MUTED)
        _style(ax, "twin hourly chiller power, kW" if ax is axes[0] else "")
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
    fig.suptitle(title, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def metrics_table(spec: PlantSpec,
                  cases: dict[str, tuple[pd.DataFrame, TwinModel] | tuple[pd.DataFrame,
                                                                          TwinModel, str]]
                  ) -> pd.DataFrame:
    """G14 metrics per (case, mode, signal). A case is ``(frame, twin)`` or
    ``(frame, twin, plans)`` with ``plans`` = ``"unperturbed"`` (default) or ``"perturbed"``;
    ``cmd_overrides_*`` count steps where the plant overrode the command (`command_overrides`)."""
    rows = []
    for name, case in cases.items():
        frame, twin = case[0], case[1]
        plans = case[2] if len(case) > 2 else "unperturbed"
        ov = cal.command_overrides(frame, spec)
        for mode, m in cal.evaluate_modes(twin, frame).items():
            for sig in ("grid", "chiller"):
                rows.append({"case": name, "plans": plans, "mode": mode, "signal": sig,
                             "cv_rmse_pct": m[sig]["cv_rmse_pct"],
                             "nmbe_pct": m[sig]["nmbe_pct"], "n_hours": m[sig]["n_hours"],
                             "ashrae_pass": m["ashrae_pass"],
                             "tes_soc_mae": m["tes_soc_mae_resync"],
                             "bat_soc_mae": m["bat_soc_mae_resync"],
                             "tes_soc_mae_open_loop_day": m["tes_soc_mae_open_loop_day"],
                             "bat_soc_mae_open_loop_day": m["bat_soc_mae_open_loop_day"],
                             "cmd_overrides_p_bat": ov["p_bat_kw"],
                             "cmd_overrides_q_ch": ov["q_ch_kw"], "n_steps": ov["n_steps"]})
    return pd.DataFrame(rows)


def fig_metrics(tab: pd.DataFrame, path: Path) -> None:
    """Bar chart of the unperturbed-plan rows of ``tab`` (perturbed plans: CSV only)."""
    if "plans" in tab.columns:
        tab = tab[tab["plans"] == "unperturbed"]
    groups = list(dict.fromkeys(zip(tab["case"], tab["mode"], strict=True)))
    fig, axes = plt.subplots(2, 1, figsize=(max(12.0, 0.6 * len(groups)), 8.4))
    width = 0.38
    x = np.arange(len(groups))
    labels = [f"{c}\n{MODE_SHORT.get(m, m)}" for c, m in groups]
    for ax, col, limit, lab in ((axes[0], "cv_rmse_pct", cal.ASHRAE_CVRMSE_MAX_PCT,
                                 "hourly CV(RMSE), %"),
                                (axes[1], "nmbe_pct", cal.ASHRAE_NMBE_MAX_PCT,
                                 "hourly |NMBE|, %")):
        for j, (sig, color) in enumerate((("grid", SERIES[0]), ("chiller", SERIES[1]))):
            v = [abs(float(tab[(tab.case == c) & (tab["mode"] == m)
                               & (tab.signal == sig)][col].iloc[0])) for c, m in groups]
            ax.bar(x + (j - 0.5) * width, v, width - 0.04, color=color, label=sig)
        ax.axhline(limit, color=SERIES[7], lw=1.5, ls="--")
        ax.text(len(groups) - 0.5, limit, f" ASHRAE 14 limit {limit:.0f} %", va="bottom",
                ha="right", color=MUTED, fontsize=8)
        ax.set_xticks(x, labels, rotation=30, ha="right", fontsize=7)
        _style(ax, lab)
    axes[0].legend(frameon=False, loc="center left")
    fig.suptitle("Held-out twin accuracy, unperturbed plans (Open-Meteo 2025). 'applied' = "
                 "action echoes, an upper bound; 'cmd+fcst' = commanded plan under forecast "
                 "context, the Phase 2+ use",
                 color=INK, x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cal-dir", default=str(REPO_ROOT / "runs" / "calibration_v1"))
    ap.add_argument("--params", default=str(REPO_ROOT / "params" / "twin_params_v1.json"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "runs" / "phase1_report"))
    args = ap.parse_args()
    spec = load_spec()
    cal_dir, out = Path(args.cal_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not (cal_dir / "test.parquet").exists() or not Path(args.params).exists():
        raise SystemExit("run scripts/calibrate_twin.py first")
    test = pd.read_parquet(cal_dir / "test.parquet")
    nom = TwinModel(spec)
    calib = TwinModel(spec, load_params(args.params))
    day = _first_day(test)
    d0 = str(cal.dataset_days(day)[0])
    fig_power(spec, day, nom, calib, out / "power_heldout.png",
              f"Held-out day {d0}: plant vs twin (4 h re-sync)", ("p_grid_kw", "p_chiller_kw"))
    fig_power(spec, day, nom, calib, out / "power_heldout_commanded.png",
              f"Held-out day {d0}: commanded plan, forecast context, 24 h open loop",
              ("p_grid_kw", "p_chiller_kw"), mode="commanded_forecast_open_loop_day")
    fig_soc(spec, day, calib, out / "soc_heldout.png",
            f"Held-out day {d0}: storage states, plant vs calibrated twin")
    cases: dict[str, tuple[pd.DataFrame, TwinModel]] = {
        "plant / nominal": (test, nom), "plant / calibrated v1": (test, calib)}
    if (cal_dir / "test_perturbed.parquet").exists():
        test_p = pd.read_parquet(cal_dir / "test_perturbed.parquet")
        cases["plant / nominal [perturbed]"] = (test_p, nom, "perturbed")
        cases["plant / calibrated v1 [perturbed]"] = (test_p, calib, "perturbed")
    deg_path = cal_dir / "test_degraded.parquet"
    if deg_path.exists() and (cal_dir / "params_degraded.json").exists():
        test_d = pd.read_parquet(deg_path)
        calib_d = TwinModel(spec, load_params(cal_dir / "params_degraded.json"))
        day_d = _first_day(test_d)
        fig_power(spec, day_d, nom, calib_d, out / "degraded_chiller.png",
                  f"Degraded plant (fouled chillers), held-out day {d0}", ("p_chiller_kw",))
        fig_parity(spec, test_d, nom, calib_d, out / "parity_hourly.png",
                   "Degraded plant, held-out days: hourly chiller power")
        cases["degraded / nominal"] = (test_d, nom)
        cases["degraded / calibrated"] = (test_d, calib_d)
        dp_path = cal_dir / "test_degraded_perturbed.parquet"
        if dp_path.exists():
            test_dp = pd.read_parquet(dp_path)
            cases["degraded / nominal [perturbed]"] = (test_dp, nom, "perturbed")
            cases["degraded / calibrated [perturbed]"] = (test_dp, calib_d, "perturbed")
    # further degradation levels of the sweep (scripts/calibrate_twin.py DEGRADATION_LEVELS)
    for sev_path in sorted(cal_dir.glob("test_degraded_*.parquet")):
        level = sev_path.stem.removeprefix("test_degraded_")
        p_path = cal_dir / f"params_degraded_{level}.json"
        if level.endswith("perturbed") or not p_path.exists():
            continue
        test_s = pd.read_parquet(sev_path)
        calib_s = TwinModel(spec, load_params(p_path))
        cases[f"degraded {level} / nominal"] = (test_s, nom)
        cases[f"degraded {level} / calibrated"] = (test_s, calib_s)
    tab = metrics_table(spec, cases)
    tab.to_csv(out / "metrics.csv", index=False)
    notes = [f"{k}: {v}" for k, v in MODE_LABELS.items()]
    (out / "evaluation_notes.txt").write_text(
        "Evaluation modes (scripts/phase1_report.py, veritwin.twin.calibrate.EVAL_MODES)\n"
        + "\n".join(notes) + "\n\n" + REPORT_NOTES)
    fig_metrics(tab, out / "metrics.png")
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
