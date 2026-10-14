# X2: energy and cost in closed loop (status: COMPLETE)

Script: `experiments/x2_energy.py`. Re-aggregate at any time: `uv run python experiments/x2_energy.py --aggregate`.

What ran (identical for every method): 30 consecutive days from 2025-04-01 to 2025-04-30, using
cached 2025 Open-Meteo weather for the site. Scenario seed 0, plant noise seed 0 + day index.
`PythonPlant` carries its state across midnight. Every method re-plans every 16 steps (4 h)
from the measured state. KPIs come from the true (noise-free) telemetry and are computed with
`scripts/simulate_day.daily_summary`, using the sign-fixed storage-inventory `*_adj` columns.
Means are reported with a 95 % t-CI over days. Savings against B1 and gaps to B2 are paired by date.

- b1: RuleBasedController (enhanced rule-based, grid night charging), direct loop.
- b1_runner: the same controller through `veritwin.runner.run_closed_loop` (ledger off,
  drift replan and recalibration on). It matches b1 to within 0.01 %, so the two loop paths agree.
- b1_tod: TimeOfDayController (plain time-of-day practice), for context.
- b2: MilpPlanner with use_actual=True. It has perfect information and is re-solved every 4 h,
  with HiGHS limited to 20 s plus a rescue solve. **It is an upper bound, not a deployable method.**
- b3: GaPlanner (pop 64 x 60 generations, seeded with the rule-based plan, twin params v1). The
  per-day GA cap is 180 s and was never hit (25-35 s per day).
- ours: VeriTwinPlanner with the ledger on (in-process chain), replan every 16 steps and on
  drift, and recalibration. It runs only 15 days (2025-04-01..15) because it takes about
  150 s per day (98-206 s per day in `runs/ours/daily_summary.csv`, `day_wall_s`). Code and model hashes at the start are in `logs/ours_code_hashes.txt`.

Outputs: `x2_summary*.{csv,json}`, `x2_paired*.{csv,json}`, `x2_per_day.{csv,json}`,
`x2_kpis*.png`, `x2_daily_cost*.png`. Files with the `_common` suffix use only dates that every
method ran. Per-method runs are in `runs/<method>/`, and logs are in `logs/`.

Caveats:
- B1 over-produces (1681 units against a quota of 1600). Comparing kWh/unit across methods
  therefore mixes volume effects; cost/day is the primary KPI.
- B3 meets the quotas exactly at planning time, so production noise leaves it short on 73 % of
  days, by about 0.3 units/day. It also has tank-SOC excursions below 0.20 (2.5 steps/day).
- B2 ends days with drained storage. The inventory adjustment prices this at the night tariff.
  B2 also has 0.6 tank-SOC excursion steps/day.
- The first ours attempt (10:54) fell back to the safe schedule on all 6 plans of day 0 and ran
  at 399 s/day. At that point gen_v1's own eval showed 0 % raw feasibility. `gen/projection.py`
  (a deterministic post-denoising projection) was then added (11:00-11:02); the reported ours run
  started at 11:05 with the hashes in `logs/ours_code_hashes.txt` and used that code unchanged.
- The ours run imported `gate.py` before the gate security fixes of about 11:20 (bounds check,
  superseded-plan and wrong-day checks). Those fixes only add refusals; the run had 0 gate blocks,
  and the rule-based run through the final runner reproduces B1 exactly.
- (Audit addition) Code drift since the run: `src/veritwin/gen/planner.py` and
  `src/veritwin/gen/projection.py` no longer match the sha1 hashes in `logs/ours_code_hashes.txt`
  (the other logged files and `models/gen_v1.pt` still match). Re-running ours with the current code
  is not guaranteed to reproduce these numbers; the hashes identify the code that did.
- (Audit addition) B2 is not a proven optimum: 57 of its 180 MILP solves ended at the 20 s limit with
  status `feasible` rather than `optimal` (`runs/b2/plan_calls.csv`), and the MILP plans on a
  linearised model. "Upper bound" means a perfect-information reference, not a mathematical bound.
- (Audit addition) Demand charge model: `demand_inr` is each day's own peak kVA x ₹608/kVA-month / 30,
  applied identically to every method. A real HT bill charges the month's single highest demand, and
  Indian HT tariffs (TNERC included; to be verified against the order) usually bill at least 90 % of
  contracted demand (here 630 kVA, about 598 kW, above every method's peak). About half of ours' saving
  vs B1 is demand charge (₹2,625 of ₹5,183/day). Re-priced on the 15 common days with the month's
  maximum peak, the saving vs B1 is about 6.6 %; with a 90 %-of-contract billing floor, demand charges
  are equal for all methods and the saving is about 3.4 % (energy and inventory only).
- (Audit addition) X2 dates are not held out from the generator's training data. The expert dataset
  (`data/expert/dataset_v1.npz`) contains Open-Meteo-weather scenarios for 6 of the 15 common dates
  (04-03, 04-06, 04-07, 04-09, 04-11, 04-14; 04-09 is in the generator's held-out list), with different
  scenario seeds, quotas and forecasts, and plans from the forecast-based MILP. There is no sign that
  this helps: ours' gap to B2 is 3.14 % on the 5 trained-on dates vs 2.76 % on the other 10.

## Results on the 15 common days (2025-04-01..15), mean ± 95 % t-CI

| method | adjusted cost INR/day | peak kW | kWh/unit (adj) | all quotas met | plant violation steps/day | unmet cooling |
|---|---|---|---|---|---|---|
| B1 rule-based | 73,351 ± 627 | 531.7 ± 3.9 | 4.650 | 100 % | 0 | 0 |
| B1' time-of-day | 74,152 ± 599 | 525.5 ± 4.7 | 4.714 | 100 % | 0 | 0 |
| B3 GA | 70,873 ± 739 | 484.2 ± 8.5 | 4.704 | 13 % | 2.07 | 0 |
| **Ours (VeriTwin, ledger on)** | **68,169 ± 817** | **408.7 ± 10.6** | **4.541** | **100 %** | 0.67 | 0 |
| B2 MILP, perfect information (upper bound) | 66,255 ± 717 | 392.5 ± 8.5 | 4.486 | 100 % | 0.67 | 0 |

Paired by date (positive = cheaper than the reference):
- Ours vs B1: **7.07 % ± 0.55 %** lower adjusted cost/day (about ₹5,180/day), peak **23.1 % ± 2.3 %** lower.
- Ours vs B3 GA: 3.8 % cheaper and meets every quota (GA misses quotas on 13 of 15 days).
- Ours vs B2: **2.89 % ± 0.45 %** more expensive than the perfect-information MILP upper bound.
  Ours costs more than B2 on every one of the 15 days (+₹1,138 to +₹3,058), so there is no sign of
  an accounting artefact or information leak. Ours closes about 73 % of the B1→B2 gap while using
  only forecasts.

Planner statistics for ours (90 plans, `runs/ours/runner/plans.json`): 90/90 generated by the
generator, 0 safe-schedule fallbacks, 90/90 committed and loaded by the gate with 0 blocks, 85 auto-
approved and 5 by the simulated operator. All 32 projected candidates were feasible in the twin for
every plan, so **bounded repair was never invoked in this nominal closed loop** (repair step_evals = 0);
the repair mechanism is evaluated under plant/twin mismatch in X1 and X6. Planning wall time 7.6 ±
3.1 s per plan (heavily loaded machine). One day (04-12) had 10 tank-SOC excursion steps on the plant.
