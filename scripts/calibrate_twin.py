"""Calibrate the digital twin on emulator telemetry and write ``params/twin_params_v1.json``.

Usage::

    uv run python scripts/calibrate_twin.py                 # Open-Meteo 2025 (cached), full run
    uv run python scripts/calibrate_twin.py --weather synthetic --quick

Steps (``veritwin.twin.calibrate``):

1. Training data: the emulator under the enhanced rule-based controller with random plan
   perturbations on ``TRAIN_BLOCKS`` (12 days of 2025, four seasons); held-out data on
   ``TEST_BLOCKS`` (4 other days), once with unperturbed plans (the cited held-out set) and
   once perturbed (a stress test; perturbed commands are often overridden by the plant's BMS
   and chiller staging). Seeds differ between training and held-out sets.
2. Fit ``DEFAULT_SUBSET`` of ``TwinParams`` (Adam then L-BFGS) on 16-step (4 h) open-loop
   prediction windows with state re-synchronisation; start from the nominal spec values.
3. Evaluate nominal and calibrated twins on the held-out days: ASHRAE Guideline 14 hourly
   CV(RMSE) / NMBE for grid and chiller power, tank / battery SOC MAE, in every mode of
   ``cal.EVAL_MODES``. ``heldout_*`` (= mode ``applied_resync``) feeds the realised action
   echoes and measured base load, and the nominal twin shares the emulator's chiller, PV and
   space-cooling equations, so it is an upper bound on accuracy; ``heldout_modes`` adds the
   commanded plan, open loop over each day, under measured and forecast context (the latter
   is how Phase 2+ uses the twin), on the unperturbed held-out plans; ``heldout_modes_perturbed``
   repeats them on the perturbed plans. See ``EVALUATION_NOTES``.
4. Degraded-plant sweep (``DEGRADATION_LEVELS``): the same procedure on plants with fouled
   chillers and derated PV, to show that calibration recovers a plant that drifted from its
   ratings. "moderate" (0.8 / 0.6 fouling, i.e. 12 % / 9 % COP loss, 10 % PV derate) is
   ``degraded_plant``; its nominal chiller NMBE is under one point above the 10 % G14 limit,
   so cite its margins (``g14_margins``: per-signal CV / NMBE, headroom, bias reduction), not
   the pass / fail flip. "severe" (15 % COP loss on both chillers, 20 % PV derate) breaches
   the limit clearly. ``degradation_sweep`` summarises every level. These parameters are *not*
   the v1 twin (the experiments run the fault-free plant); they go to
   ``runs/calibration_v1/params_degraded{,_severe}.json``.

Writes ``params/twin_params_v1.json`` (with its twin-version hash), and under
``runs/calibration_v1/``: ``metrics.json``, ``params_degraded.json`` and the telemetry
(``train.parquet``, ``test.parquet``, ``test_degraded.parquet`` and their ``*_perturbed``
counterparts) that
``scripts/phase1_report.py`` plots.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from veritwin.schema import FaultEvent
from veritwin.spec import REPO_ROOT, PlantSpec, load_spec
from veritwin.twin import calibrate as cal
from veritwin.twin.model import TwinModel
from veritwin.twin.params import TwinParams
from veritwin.twin.versioning import TWIN_CODE_VERSION, save_params

DEGRADED_FOULING = (0.8, 0.6)   # fouling fraction per chiller (COP loss = 0.15 x fouling)
DEGRADED_PV_DERATE = 0.10       # fraction of PV lost (soiling)

# Degradation sweep: (fouling per chiller, PV derate fraction). "moderate" is the historical
# ``degraded_plant`` case (12 % / 9 % COP loss): its nominal chiller NMBE sits within about one
# percentage point of the 10 % G14 limit, so it shows a bias reduction, not a robust pass / fail
# flip. "severe" (15 % COP loss on both chillers, 20 % PV derate) breaches the limit clearly.
DEGRADATION_LEVELS: dict[str, tuple[tuple[float, ...], float]] = {
    "moderate": (DEGRADED_FOULING, DEGRADED_PV_DERATE),
    "severe": ((1.0, 1.0), 0.20),
}
CITED_MODE = "commanded_forecast_open_loop_day"   # how Phase 2+ uses the twin


EVALUATION_NOTES = (
    "Apart from forecast-context error (commanded_forecast_*) and plant degradation (the "
    "degraded plant), the twin and the emulator are structurally identical: the nominal twin "
    "shares the emulator's chiller, PV, space-cooling, tank and battery equations. "
    "heldout_nominal / heldout_calibrated (mode applied_resync) feed the realised action "
    "echoes and the measured base load; the twin's power outputs do not depend on its state, "
    "so these are an UPPER BOUND, not evidence of predictive skill. heldout_modes evaluates "
    "every mode on UNPERTURBED held-out plans (the rule-based controller as is, constraint-"
    "respecting, the closest stand-in for Phase 2+ plans): the commanded plan simulated open "
    "loop over each whole day under measured (commanded_measured_open_loop_day) and forecast "
    "(commanded_forecast_open_loop_day, the Phase 2+ use) context. On the fault-free plant "
    "these are near the noise floor except for the forecast-context error, so they are not "
    "evidence that calibration matters either. The degraded plant (fouled chillers, derated "
    "PV), where the nominal twin is structurally wrong, is that evidence. Cite it "
    "as a MARGIN, not a pass / fail flip: degraded_plant.g14_margins and degradation_sweep "
    "give, per level, the per-signal CV(RMSE) / NMBE of both twins, their headroom to the "
    "30 % / 10 % limits and the bias reduction. At the moderate level (degraded_plant, 12 % / "
    "9 % COP loss) the nominal chiller NMBE is under one point above the 10 % limit and grid "
    "passes, so the flip there depends on the fault size; the severe level (15 % COP loss on "
    "both chillers, 20 % PV derate) breaches the limit clearly. The fitted parameters name "
    "the degraded components: cop_scale and pv_scale move, the rest stay near nominal "
    "(tower_approach_k is not fitted, see calibrate.NON_IDENTIFIABLE). "
    "heldout_modes_perturbed repeats the modes on randomly perturbed held-out plans (the "
    "training distribution) as a stress test only: perturbed battery commands are refused by "
    "the plant's BMS at the SOC bounds (the twin treats SOC limits as constraints, not "
    "clamps) and perturbed chiller levels are re-staged, so commanded-mode errors there "
    "measure those overrides (counted in heldout_overrides), not the twin; do not cite them."
)


def degraded_faults(
    spec: PlantSpec,
    blocks: tuple[tuple[str, int], ...],
    fouling: tuple[float, ...] = DEGRADED_FOULING,
    pv_derate: float = DEGRADED_PV_DERATE,
) -> dict[tuple[int, int], tuple[FaultEvent, ...]]:
    """Fault events of the degraded plant per (block, day): ``fouling`` (fraction per chiller)
    from the first step of each block (carried over midnight by the emulator) and a PV derate
    (fraction of PV lost) on every day."""
    T = spec.time.horizon_steps
    out: dict[tuple[int, int], tuple[FaultEvent, ...]] = {}
    for b, (_, n_days) in enumerate(blocks):
        for d in range(n_days):
            evs = [FaultEvent("pv_derate", "pv", 0, T, pv_derate)]
            if d == 0:
                evs += [FaultEvent("chiller_fouling", f"chiller{i + 1}", 0, 1, f)
                        for i, f in enumerate(fouling[: spec.chillers.count])]
            out[(b, d)] = tuple(evs)
    return out


def _fitted(params: TwinParams, subset: tuple[str, ...]) -> dict[str, float]:
    return {k: params.to_dict()[k] for k in subset}


def _suffix(level: str) -> str:
    """File-name suffix of a degradation level ("moderate" keeps the historical names)."""
    return "" if level == "moderate" else f"_{level}"


def run_degraded(
    spec: PlantSpec,
    args: argparse.Namespace,
    weather: str | pd.DataFrame,
    train_blocks: tuple[tuple[str, int], ...],
    test_blocks: tuple[tuple[str, int], ...],
    out_dir: Path,
    level: str,
    fouling: tuple[float, ...],
    pv_derate: float,
) -> dict[str, Any]:
    """Calibrate and evaluate on a plant with fouled chillers and derated PV (one level).

    Writes ``test_degraded{suffix}.parquet``, ``test_degraded{suffix}_perturbed.parquet`` and
    ``params_degraded{suffix}.json`` to ``out_dir`` and returns the metrics block.
    """
    sfx = _suffix(level)
    tr_faults = degraded_faults(spec, train_blocks, fouling, pv_derate)
    te_faults = degraded_faults(spec, test_blocks, fouling, pv_derate)
    tr_d = cal.generate_dataset(spec, train_blocks, weather=weather, seed=args.seed + 1,
                                faults=tr_faults)
    te_d = cal.generate_dataset(spec, test_blocks, weather=weather, seed=args.seed + 1001,
                                faults=te_faults, perturb=None)
    te_dp = cal.generate_dataset(spec, test_blocks, weather=weather, seed=args.seed + 1001,
                                 faults=te_faults)
    te_d.to_parquet(out_dir / f"test_degraded{sfx}.parquet")
    te_dp.to_parquet(out_dir / f"test_degraded{sfx}_perturbed.parquet")
    twin_d, res_d = cal.calibrate(spec, tr_d, max_seconds=args.max_seconds,
                                  adam_iters=args.adam_iters, lbfgs_iters=args.lbfgs_iters)
    save_params(res_d.params, out_dir / f"params_degraded{sfx}.json",
                meta={"level": level, "fouling": list(fouling), "pv_derate": pv_derate},
                spec=spec)
    nominal = TwinModel(spec)
    modes = {"nominal": cal.evaluate_modes(nominal, te_d),
             "calibrated": cal.evaluate_modes(twin_d, te_d)}
    loss = spec.faults.chiller_fouling_cop_loss
    return {
        "level": level,
        "fouling": list(fouling),
        "pv_derate": pv_derate,
        "expected_cop_scale_range": [1.0 - loss * f for f in fouling],
        "expected_pv_scale": 1.0 - pv_derate,
        "fit": res_d.summary(),
        "fitted_params": _fitted(res_d.params, res_d.subset),
        "heldout_nominal": cal.evaluate(nominal, te_d),
        "heldout_calibrated": cal.evaluate(twin_d, te_d),
        "heldout_modes": modes,
        "g14_margins": {mode: cal.g14_margins(modes["nominal"][mode], modes["calibrated"][mode])
                        for mode in cal.EVAL_MODES},
        "heldout_modes_perturbed": {
            "nominal": cal.evaluate_modes(nominal, te_dp),
            "calibrated": cal.evaluate_modes(twin_d, te_dp)},
        "heldout_overrides": {"unperturbed": cal.command_overrides(te_d, spec),
                              "perturbed": cal.command_overrides(te_dp, spec)},
    }


def sweep_summary(deg: dict[str, Any]) -> dict[str, Any]:
    """Compact per-level summary: fault, fitted degradation parameters, cited-mode margins."""
    fp = deg["fitted_params"]
    return {
        "fouling": deg["fouling"],
        "pv_derate": deg["pv_derate"],
        "expected_cop_scale_range": deg["expected_cop_scale_range"],
        "expected_pv_scale": deg["expected_pv_scale"],
        "fitted": {k: fp[k] for k in ("cop_scale", "pv_scale") if k in fp},
        "mode": CITED_MODE,
        "g14_margins": deg["g14_margins"][CITED_MODE],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    spec = load_spec()
    weather: str | pd.DataFrame = (cal.load_weather_2025(spec) if args.weather == "openmeteo"
                                   else "synthetic")
    train_blocks = cal.TRAIN_BLOCKS
    test_blocks = cal.TEST_BLOCKS
    if args.quick:
        train_blocks = tuple((d, 1) for d, _ in train_blocks[:2])
        test_blocks = ((test_blocks[0][0], 1),)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    train = cal.generate_dataset(spec, train_blocks, weather=weather, seed=args.seed)
    # held-out: unperturbed plans (cited) and perturbed plans (stress test, see the notes)
    test = cal.generate_dataset(spec, test_blocks, weather=weather, seed=args.seed + 1000,
                                perturb=None)
    test_p = cal.generate_dataset(spec, test_blocks, weather=weather, seed=args.seed + 1000)
    t_data = time.perf_counter() - t0
    overlap = set(cal.dataset_days(train)) & set(cal.dataset_days(test))
    if overlap:
        raise RuntimeError(f"train and test share dates {sorted(overlap)}")
    train.to_parquet(out_dir / "train.parquet")
    test.to_parquet(out_dir / "test.parquet")
    test_p.to_parquet(out_dir / "test_perturbed.parquet")

    nominal = TwinModel(spec)
    m_nom = cal.evaluate(nominal, test)
    twin, res = cal.calibrate(spec, train, max_seconds=args.max_seconds,
                              adam_iters=args.adam_iters, lbfgs_iters=args.lbfgs_iters)
    m_cal = cal.evaluate(twin, test)
    m_cal_train = cal.evaluate(twin, train)
    modes_nom = cal.evaluate_modes(nominal, test)
    modes_cal = cal.evaluate_modes(twin, test)
    modes_nom_p = cal.evaluate_modes(nominal, test_p)
    modes_cal_p = cal.evaluate_modes(twin, test_p)

    meta = {
        "created_by": "scripts/calibrate_twin.py",
        "weather": args.weather,
        "seed": args.seed,
        "train_dates": cal.dataset_days(train),
        "test_dates": cal.dataset_days(test),
        "subset": list(res.subset),
        "window_steps": cal.WINDOW_STEPS,
        "heldout_grid_cv_rmse_pct": m_cal["grid"]["cv_rmse_pct"],
        "heldout_chiller_cv_rmse_pct": m_cal["chiller"]["cv_rmse_pct"],
        "heldout_plans": "unperturbed",
    }
    params_path = Path(args.params_out)
    version = save_params(res.params, params_path, meta=meta, spec=spec)
    assert version == twin.version(), "saved version must equal the twin's version"

    # degraded plant: a sweep over degradation levels; "moderate" is ``degraded_plant``
    degraded: dict[str, Any] = {}
    sweep: dict[str, Any] = {}
    if not args.skip_degraded:
        for level, (fouling, pv_derate) in DEGRADATION_LEVELS.items():
            full = run_degraded(spec, args, weather, train_blocks, test_blocks, out_dir,
                                level, fouling, pv_derate)
            sweep[level] = sweep_summary(full)
            if level == "moderate":
                degraded = full

    metrics = {
        "twin_version": version,
        "code_version": TWIN_CODE_VERSION,
        "params_file": str(params_path),
        "weather": args.weather,
        "train_dates": meta["train_dates"],
        "test_dates": meta["test_dates"],
        "n_train_steps": res.n_steps,
        "data_seconds": t_data,
        "fit": res.summary(),
        "fitted_params": _fitted(res.params, res.subset),
        "nominal_params": _fitted(TwinParams.from_spec(spec), res.subset),
        "ashrae_targets": {"cv_rmse_pct_max": cal.ASHRAE_CVRMSE_MAX_PCT,
                           "nmbe_pct_abs_max": cal.ASHRAE_NMBE_MAX_PCT},
        "evaluation_notes": EVALUATION_NOTES,
        "heldout_nominal": m_nom,
        "heldout_calibrated": m_cal,
        "heldout_plans": "unperturbed (generate_dataset(..., perturb=None))",
        "heldout_modes": {"nominal": modes_nom, "calibrated": modes_cal},
        "heldout_modes_perturbed": {"nominal": modes_nom_p, "calibrated": modes_cal_p},
        "heldout_overrides": {"unperturbed": cal.command_overrides(test, spec),
                              "perturbed": cal.command_overrides(test_p, spec)},
        "train_calibrated": m_cal_train,
        "degraded_plant": degraded,
        "degradation_sweep": sweep,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=True) + "\n")
    return metrics


def _line(name: str, m: dict[str, Any]) -> str:
    return (f"{name:<44} grid CV {m['grid']['cv_rmse_pct']:6.2f} % NMBE "
            f"{m['grid']['nmbe_pct']:6.2f} % | chiller CV {m['chiller']['cv_rmse_pct']:6.2f} % "
            f"NMBE {m['chiller']['nmbe_pct']:6.2f} % | SOC MAE tank "
            f"{m['tes_soc_mae_resync']:.4f} bat {m['bat_soc_mae_resync']:.4f} | open loop "
            f"tank {m['tes_soc_mae_open_loop_day']:.4f} bat {m['bat_soc_mae_open_loop_day']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weather", choices=("openmeteo", "synthetic"), default="openmeteo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="3 short blocks, for smoke tests")
    ap.add_argument("--skip-degraded", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=600.0)
    ap.add_argument("--adam-iters", type=int, default=300)
    ap.add_argument("--lbfgs-iters", type=int, default=100)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "runs" / "calibration_v1"))
    ap.add_argument("--params-out", default=str(REPO_ROOT / "params" / "twin_params_v1.json"))
    args = ap.parse_args()
    m = run(args)
    print(f"twin_version {m['twin_version']}")
    print(_line("held-out nominal", m["heldout_nominal"]))
    print(_line("held-out calibrated", m["heldout_calibrated"]))
    print("(applied-echo metrics above are an upper bound; see evaluation_notes)")
    print(f"command overrides (steps): {m['heldout_overrides']}")
    for twin_name, modes in m["heldout_modes"].items():
        for mode, mm in modes.items():
            print(_line(f"{twin_name}/{mode}", mm))
    for twin_name, modes in m["heldout_modes_perturbed"].items():
        for mode, mm in modes.items():
            print(_line(f"perturbed {twin_name}/{mode}", mm))
    if m["degraded_plant"]:
        print(_line("degraded nominal", m["degraded_plant"]["heldout_nominal"]))
        print(_line("degraded calibrated", m["degraded_plant"]["heldout_calibrated"]))
        for twin_name, modes in m["degraded_plant"]["heldout_modes"].items():
            for mode, mm in modes.items():
                print(_line(f"degraded {twin_name}/{mode}", mm))
        for twin_name, modes in m["degraded_plant"]["heldout_modes_perturbed"].items():
            for mode, mm in modes.items():
                print(_line(f"degraded perturbed {twin_name}/{mode}", mm))
    for level, sw in m["degradation_sweep"].items():
        g = sw["g14_margins"]
        print(f"sweep {level:<9} fitted {sw['fitted']} | " + " | ".join(
            f"{sig} NMBE {g[sig]['nmbe_pct']['nominal']:6.2f} -> "
            f"{g[sig]['nmbe_pct']['calibrated']:5.2f} % CV {g[sig]['cv_rmse_pct']['nominal']:6.2f}"
            f" -> {g[sig]['cv_rmse_pct']['calibrated']:5.2f} %" for sig in cal.G14_SIGNALS))


if __name__ == "__main__":
    main()
