# X3: faults and drift, VeriTwin with and without online recalibration

Script: `experiments/x3_faults.py`. Command that produced these files (13 Oct 2026, 11:25 to 11:51 IST,
wall time about 24 min per arm, both arms run in parallel in 2 worker processes with 2 torch threads each):

```
uv run python experiments/x3_faults.py --loop runner --days 14 --workers 2 --out results/x3
```

## What ran

- **Days**: 14 consecutive days, 2025-04-07 to 2025-04-20. Weather is the cached Open-Meteo 2025 hourly
  archive at the site (`data/weather/...parquet`, offline). Days come from `make_days(seed=3)`, so both
  arms see identical forecasts, base load and weather. The plant seed of day d is `3 + d`. Physical state
  carries across midnight (tank, battery, chiller timers, fouling, unfinished repairs).
- **Closed loop**: `veritwin.runner.run_closed_loop` with `VeriTwinPlanner` (generator `models/gen_v1.pt`
  on CPU, **n = 8 candidates, max_repairs = 4**, qp repair, safe schedule offered to selection). Re-planning
  is scheduled every 16 steps (4 h). Drift re-planning is on in both arms (monitor m = 3, cooldown 4 steps).
  **Ledger/gate is off** (`ledger=False`), but plans are still packaged so the monitor has committed
  references and bands.
- **Arms** (the only difference is the `recalibrate` flag):
  - `recal`: on drift, re-plan and `Recalibrator` (48 h window, 30 s budget; it refits cop_scale,
    tes_gain, heat fractions and base-load bias).
  - `norecal`: on drift, re-plan only. The twin stays at `params/twin_params_v1.json`.
- **Faults** (`x3_fault_schedule.csv`, day-local 15-min steps):

  | fault | what | when |
  |---|---|---|
  | fouling ramp | chiller1 and chiller2 fouling 0 -> 1.0 (15 % COP loss), linear, then held | day 1 00:00 to end of day 8 |
  | breakdown_m1 | m1 forced down | day 5, 09:00-13:00 |
  | breakdown_m3 | m3 forced down | day 10, 10:00-15:00 |
  | pv_error_1 | realised PV x 0.4 (forecast unaware) | day 7, 07:00-18:00 |
  | pv_error_2 | realised PV x 0.55 (forecast unaware) | day 12, 07:00-18:00 |

  Random MTBF breakdowns from the production model are also active. They are identical across arms only
  as long as the run fractions are identical.

## Metric definitions

- **Plant-side violations (ours)** come from reported telemetry, which includes sensor noise. A step
  counts if unmet cooling is above 1 kW_th, chilled-water supply is above t_chws_max + 0.3 K, grid import
  is above the limit x 1.02, or tank/battery SOC is outside the spec band +/- 0.015. Quota misses are
  units at the deadline below quota.
- **Plant-side violations (runner)** come from the runner's `daily_summary`, built on noise-free truth.
  It counts any SOC outside the band with no tolerance, any t_chws excursion, any grid-limit breach and any
  q_unmet > 0.
- **Twin accuracy**: ASHRAE Guideline 14 hourly CV(RMSE) and NMBE, using
  `veritwin.twin.calibrate.ashrae_hourly` with p = 1:
  - CV(RMSE) = 100 sqrt(sum e^2 / (n-1)) / mean(m)
  - NMBE = 100 sum(m-p) / ((n-1) mean(m))
  - They are computed per day (24 h) for grid and chiller electric power.
  - The twin version **in force at each step** is used, so a mid-day recalibration switches the twin.
  - Inputs are the applied setpoint echoes and measured weather, with the nominal base-load profile.
  - The state is re-synced every 4 h.
  - Positive NMBE means the twin under-predicts power.
- **Recovery time**:
  - Breakdowns and PV errors: hours from fault onset until the first 4 consecutive steps (1 h) with no
    plant-side violation and the monitor's evidence in band.
  - Fouling ramp: hours from the first time the trailing 24-h chiller-power NMBE exceeds +10 % until it
    is back within +/-10 %. The result is censored at the end of the run if it never returns.
- **95 % CI**: t-intervals over the 14 days. Arm differences are paired by day. No CI is given for
  recovery times, because each fault has a single realisation per arm.

## Headline (14 days, `x3_headline.csv`, `x3_results.json`)

| metric | recal | norecal | paired recal - norecal (95 % CI) |
|---|---|---|---|
| plant-side violating steps, ours (noisy telemetry) | 0 | 0 | 0 |
| plant-side violating steps, runner (truth, no tolerance) | 0 | 5 (tank SOC min 0.190 vs floor 0.20, days 7 and 9) | -0.36 /day [-0.89, 0.18] |
| unmet cooling kWh_th | 0 | 0 | 0 |
| quota misses (machine-days) | 1 (day 10, m3, 75 units short) | 1 (day 10, m3, 55 units short) | n/a |
| days passing G14 (grid and chiller) | 12 / 14 | 6 / 14 | n/a |
| chiller CV(RMSE) %, mean/day | 4.4 [2.3, 6.5] | 10.8 [7.2, 14.5] | -6.4 [-10.6, -2.2] |
| abs(chiller NMBE) %, mean/day | 3.8 [1.8, 5.8] | 10.0 [6.6, 13.5] | -6.2 [-10.3, -2.2] |
| grid CV(RMSE) %, mean/day | 3.3 [0.6, 6.0] | 4.2 [1.1, 7.2] | -0.87 [-1.46, -0.27] |
| abs(grid NMBE) %, mean/day | 2.1 [0.4, 3.8] | 3.1 [1.0, 5.2] | -1.03 [-1.77, -0.30] |
| chiller NMBE on days 11-13 | 0.2 / -0.1 / 0.1 % | 15.8 / 15.5 / 15.5 % | n/a |
| recalibrations (accepted) | 11 (11), on days 7 and 10 only | 0 | n/a |
| replans after the day's first plan (of which drift) | 78 (11) | 78 (11) | n/a |
| drift events acted on | 11 | 11 | n/a |
| plans falling back to the safe schedule | 3 | 1 | n/a |
| recovery, fouling ramp (model) | 24 h | not recovered (censored at 179 h) | n/a |
| recovery, breakdown_m1 / breakdown_m3 | 0 h / 5.0 h | 0 h / 0 h | n/a |
| recovery, pv_error_1 / pv_error_2 | 0 h / 0 h | 0 h / 0 h | n/a |
| total cost INR (14 d) | 995,647 | 995,693 | -3 /day [-770, 764] |
| grid kWh (14 d) | 107,714 | 107,608 | +7.6 /day [-97, 112] |

## Findings

1. **Recalibration fixes the twin's bias, but only once something else triggers it.**
   - The fouling ramp alone never caused drift. The monitor's committed bands on grid power, tank SOC
     and battery SOC are wider than the slowly growing chiller-power error.
   - Both arms' chiller NMBE rose identically from 0 to about 11 % over days 1-6.
   - The first drift happened on day 7, caused by the PV forecast error. Recalibration then set
     cop_scale from 1.00 to 0.90, and the breakdown on day 10 set it to 0.85. The true value at full
     fouling is 1 - 0.15 = 0.85 on COP (`plant/chiller.py`: COP x (1 - loss x f)). The NMBE then fell to about 0 %.
   - Without recalibration the bias settles at about 15.5 % (G14 NMBE limit 10 %) and never recovers.
   - The rolling 24-h chiller NMBE first exceeded +10 % about 131 h after ramp onset (`detect_h` in
     `x3_recovery_*.csv` is this exceedance time, not a monitor detection). The monitor never flagged
     the fouling itself; the first drift (day 7) came from the PV fault. The 24 h "recovery" in the
     headline is measured from that NMBE exceedance and was triggered by the unrelated PV fault, so
     it is not evidence that the system detects fouling on its own.
2. **Plant-side outcomes barely differ.** There was no unmet cooling and no warm supply in either arm. The
   no-recal arm had 5 truth-level tank-SOC excursions (minimum 0.190 against a 0.20 floor); the recal
   arm had none. The paired difference is not significant over 14 days. Cost and energy are the same
   within noise. The plan constraints and safe-schedule fallback hold the plant inside its limits even
   with a 15 % biased chiller model.
3. **Recalibration is sometimes misused.**
   - On day 7 the PV deficit was partly absorbed into base_load_bias_kw (0.03 -> 9.4 kW). Day 7 grid NMBE
     was still 10.1 % (recal) vs 12.5 % (norecal). Day 10's refit set the bias back to 0.5 kW.
   - On day 10 the m3 breakdown triggered 7 back-to-back recalibrations (one per 4-step cooldown), and
     6 of them changed the loss by less than 1 %.
   - The `Recalibrator` accepts any fit whose loss is not higher (min_improvement = 0). As a result
     11 of 11 recalibrations were "accepted" and each created a new twin version.
   - The recal arm also had a longer out-of-band period after the m3 breakdown (5 h vs 0 h recovery)
     and 3 safe-schedule fallbacks that day (vs 1). Its m3 quota shortfall on day 10 was larger
     (75 vs 55 units).
   - Recalibration cannot repair a machine-availability fault. Gating recalibration on fault type, or
     requiring a minimum improvement, would avoid this.
4. **The machine breakdowns were not visible to the monitor except through the drift on day 10.** m1
   down for 4 h on day 5 gave 1 % out-of-band steps.

## Deviations from the design and caveats

- **Candidates n = 8 instead of N_CANDIDATES = 32, max_repairs = 4.** On this machine (load average about
  45-60 on 8 cores while other agents ran), one planning call with n = 32 took about 229 s at step 0
  (856 s at step 40, inpainting). With n = 8 it took 3.7 s and 11 s. At n = 32, 14 days x 2 arms would
  not have fitted the time budget.
- **Ledger off.** The gate and chain are not what X3 measures. The X5 and X4 experiments cover them.
- 14 days is the full planned length; no days were cut.
- Twin G14 uses applied echoes and measured weather, so it isolates the model-parameter error (what
  recalibration targets). It is not the planner's forecast-context accuracy.
- One run per arm, one seed. CIs are across days, which are not independent (carried state, ramp), so
  treat them as descriptive.

## Files

- `x3_headline.csv`: one row per arm, totals and per-day means with CIs.
- `x3_results.json`: config, fault list, headline, paired differences, per-arm recovery and
  recalibration details, and daily tables.
- `x3_daily_{recal,norecal}.csv`: per day violations, quota, G14 metrics, recalibrations, replans,
  out-of-band fraction and runner KPIs (`runner_*`).
- `x3_hourly_twin_{arm}.csv`: hourly measured vs predicted grid and chiller power.
- `x3_recovery_{arm}.csv`: recovery per fault.
- `x3_fault_schedule.csv`: the injected faults.
- `x3_twin_g14_daily.png`, `x3_rolling_chiller_nmbe.png`, `x3_violations_daily.png`: figures.
- `runs/<arm>/`: converted arm record (`telemetry.parquet`, `events.json`, `runner_daily_summary.csv`).
- `runs/<arm>/runner/`: the raw `run_closed_loop` output (telemetry, diagnostics, plans, evidence,
  recalibrations, daily summary, run.json).
- `run.log`: console log.
