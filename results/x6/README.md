# X6 ablations

Script: `experiments/x6_ablations.py` (shared helpers `experiments/common.py`; the (a)/(b)/(e)
instances reuse `experiments/x1_repair.py`: `init_worker`, `evaluation_dates`,
`build_instance` with arm "mismatch", `_seed`). Generator `models/gen_v1.pt`
(sha256 d2cd0d963c86950b...), calibrated twin `params/twin_params_v1.json`. Mean and 95 %
t-interval over instances; paired tables compare each ablation with the full method on the
same instance. Fixed seeds: X1 seed 2026 (days, x0, candidates, mismatch, repair streams), X6
seed 6 (gate days, closed loop). Run on 2026-10-13 on a shared, heavily loaded machine (load
average 30-50), so wall and CPU times are noisy. Step evaluations are deterministic.

Commands:

    uv run python experiments/x6_ablations.py --parts d --gate-days 8
    uv run python experiments/x6_ablations.py --parts ab --days 20 --starts 64,32,0 --workers 2 --deadline-min 22 --device mps
    uv run python experiments/x6_ablations.py --parts ab --days 20 --starts 0,64 --workers 2 --deadline-min 17 --device mps --perturb 0.3 --out results/x6/stress
    uv run python experiments/x6_ablations.py --parts c --cl-days 5 --cl-n 16 --cl-variants recal_off   # in parallel with:
    uv run python experiments/x6_ablations.py --parts c --cl-days 5 --cl-n 16 --cl-variants full

Neither deadline cut anything: all 60 and all 40 instances finished.

## (a) attribution randomised, (b) suffix reuse off, (e) projection off

Setup: the X1 mismatch arm. There are 20 days, every other one of X1's 40 evaluation dates
(seed 2026; 2025 Open-Meteo dates absent from the generator's data). Start steps are 0, 32 and
64, giving 60 instances. Each instance has N = 32 projected generator candidates (DDIM on MPS).
X1's rule-based plan is the executed history. Candidates are rated and repaired in a twin with
plant mismatch: COP x U(0.85, 0.90), tank standby gain x U(1.10, 1.30), base load
x U(1.05, 1.10) and realised PV, drawn per (day, start). Methods:

- full: `BoundedRepair(mode="qp")` with the design defaults, the same as X1's "qp";
- attr_random: the same, with `method="random"`, a random mask of the same rho/B rule;
- suffix_off: the same, with `suffix_reuse=False`;
- proj_off: the same draw (same seed) with `project=False`, then the full repair.

Yield is the share of the N candidates feasible after repair. Step evals per feasible plan
include the shared batch rating. The best cost is `select_plan` objective "cost".

**Main result (X1 mismatch arm, 20 days x 3 starts):**

| method | instances | feasible yield | repair success | step evals / feasible | wall s / feasible | repair CPU s / repaired | best cost INR |
|---|---|---|---|---|---|---|---|
| full | 60 | 1 [1, 1] | n/a | 64 [57.19, 70.81] | 0.122 [0.0992, 0.145] | n/a | 48661.2 [44081, 53241.4] |
| attr_random | 60 | 1 [1, 1] | n/a | 64 [57.19, 70.81] | 0.122 [0.0992, 0.145] | n/a | 48661.2 [44081, 53241.4] |
| suffix_off | 60 | 1 [1, 1] | n/a | 64 [57.19, 70.81] | 0.122 [0.0992, 0.145] | n/a | 48661.2 [44081, 53241.4] |
| proj_off | 60 | 0 [0, 0] | 0 [0, 0] | n/a | n/a | n/a | n/a |

| ablation | metric | pairs | mean diff (abl - full) [95% CI] | mean ratio abl/full [95% CI] |
|---|---|---|---|---|
| attr_random | feasible_yield | 60 | 0 [0, 0] | 1 [1, 1] |
| attr_random | step_evals_per_feasible | 60 | 0 [0, 0] | 1 [1, 1] |
| attr_random | repair_cpu_s | 60 | 0 [0, 0] | nan [nan, nan] |
| attr_random | best_cost_inr | 60 | 0 [0, 0] | 1 [1, 1] |
| suffix_off | feasible_yield | 60 | 0 [0, 0] | 1 [1, 1] |
| suffix_off | step_evals_per_feasible | 60 | 0 [0, 0] | 1 [1, 1] |
| suffix_off | repair_cpu_s | 60 | 0 [0, 0] | nan [nan, nan] |
| suffix_off | best_cost_inr | 60 | 0 [0, 0] | 1 [1, 1] |
| proj_off | feasible_yield | 60 | -1 [-1, -1] | 0 [0, 0] |
| proj_off | repair_cpu_s | 60 | 9.165 [8.902, 9.428] | nan [nan, nan] |

In this arm, every projected candidate (1920 of 1920) is already feasible in the mismatched
twin. Repair never runs, so ablations (a) and (b) cannot change anything here. The rows are
identical by construction. This is a finding about the setting, not evidence that attribution
or suffix reuse are useless. Projection off (e) has a large effect: 0 of 1920 raw samples are
feasible. Bounded repair (K = 3, B = 24) recovers none of them, because their violations are
large (machine windows, min part load, ramps, normalised margins of about 2-9). It also spends
about 9 CPU-s per instance on failed repairs.

**Supplementary stressed setting (`results/x6/stress/`, not part of X1).** This setting gives
(a) and (b) something to act on. The X1 mismatch instances are reused, but each projected
candidate gets one local defect: q_ch is shifted by +-30 % of its range over 4 consecutive
random steps after the start. The defects are seeded per (day, start). There are 20 days and
starts 0 and 64, giving 40 instances, and 796 of 1280 candidates become infeasible. proj_off
is not run here.

| method | instances | feasible yield | repair success | step evals / feasible | wall s / feasible | repair CPU s / repaired | best cost INR |
|---|---|---|---|---|---|---|---|
| full | 40 | 0.623 [0.592, 0.655] | 0.38 [0.333, 0.427] | 978.8 [759.5, 1198] | 0.822 [0.685, 0.959] | 0.697 [0.508, 0.886] | 48120.7 [41155.7, 55085.6] |
| attr_random | 40 | 0.574 [0.532, 0.616] | 0.311 [0.263, 0.359] | 1948 [1346, 2550] | 0.551 [0.432, 0.67] | 0.46 [0.266, 0.655] | 48105.3 [41105, 55105.7] |
| suffix_off | 40 | 0.623 [0.592, 0.655] | 0.38 [0.333, 0.427] | 1320 [991.9, 1648] | 0.876 [0.715, 1.04] | 0.741 [0.555, 0.927] | 48120.7 [41155.7, 55085.6] |

| ablation | metric | pairs | mean diff (abl - full) [95% CI] | mean ratio abl/full [95% CI] |
|---|---|---|---|---|
| attr_random | feasible_yield | 40 | -0.04922 [-0.07906, -0.01937] | 0.9207 [0.8693, 0.9721] |
| attr_random | step_evals_per_feasible | 40 | 969 [554.4, 1384] | 1.637 [1.395, 1.878] |
| attr_random | repair_step_evals_per_repaired | 39 | 3645 [883.1, 6407] | 2.478 [1.552, 3.403] |
| attr_random | repair_cpu_s | 40 | -2.062 [-2.284, -1.84] | 0.4644 [0.4225, 0.5064] |
| attr_random | best_cost_inr | 40 | -15.31 [-135.1, 104.5] | 0.9983 [0.9952, 1.001] |
| suffix_off | feasible_yield | 40 | 0 [0, 0] | 1 [1, 1] |
| suffix_off | step_evals_per_feasible | 40 | 340.9 [226.2, 455.6] | 1.255 [1.198, 1.312] |
| suffix_off | repair_step_evals_per_repaired | 40 | 715.1 [510.7, 919.4] | 1.291 [1.226, 1.355] |
| suffix_off | repair_cpu_s | 40 | 0.4182 [0.2467, 0.5898] | 1.081 [1.048, 1.114] |
| suffix_off | best_cost_inr | 40 | 0 [0, 0] | 1 [1, 1] |

Reading of the stressed setting:

- Randomised attribution repairs fewer candidates. Yield drops by 4.9 points [2.0, 7.9]
  (success 31 % vs 38 %). It needs 2.5x the repair step evals per repaired plan and 1.6x the
  step evals per feasible plan.
- Randomised attribution uses less CPU and wall time. The random mask skips the gradient
  attribution, which costs a backward pass and is not counted as step evals.
- Suffix reuse off returns exactly the same plans (same yield and cost) but costs 1.29x the
  repair step evals [1.23, 1.36] and about 8 % more CPU time.
- Costs are the same within noise in both.

## (c) recalibration off (closed loop)

`run_closed_loop` ran 5 consecutive synthetic days from 2025-04-07 (seed 6, forecast noise
on). `VeriTwinPlanner` used N = 16, qp repair and a replan every 16 steps. The ledger was off
(`ledger=False`) to fit the time budget. The fault was chiller 1 fouling from day 0 06:00,
ramping to full fouling (the spec's 15 % COP loss) over 2 days and then held. The only
difference between the two runs is `recalibrate=True` vs `False`.

| variant | days | total cost INR/day | grid kWh/day | plant violation steps | unmet cooling | drift events | recalibrations | out-of-band share |
|---|---|---|---|---|---|---|---|---|
| full | 5 | 67105 [65875, 68336] | 7336 | 0 | 0 | 0 | 0 | 0.21 % |
| recal_off | 5 | 67105 [65875, 68336] | 7336 | 0 | 0 | 0 | 0 | 0.21 % |

The runs are identical. Fouling reached 1.0 on chiller 1 (checked in `diagnostics.parquet`).
However, the monitored quantities (grid kW, tank SOC, battery SOC) left their bands on only 1
of 480 steps. Drift (3 consecutive out-of-band steps) never fired, so recalibration was never
triggered. With this fault size and the default bands and M = 3, recalibration has no effect
over 5 days. A larger COP loss, tighter bands or periodic recalibration would be needed to
measure its contribution. That was not run.

Files: `x6_recal_daily*.csv/json`, `x6_recal_summary.*`, `x6_recal_daily.png`, and
`closed_loop/{full,recal_off}/` (runner outputs).

## (d) gate report check off

Re-run on 2026-10-13 12:38 IST after the gate gained check 12 (`verify_report`: the gate
re-runs the registered twin on the committed setpoints from the proven INPUTS replay section).
Command: `uv run python experiments/x6_ablations.py --parts d --gate-days 8` (log
`stdout_d_check12.log`). The earlier run, made before check 12 existed, is kept in
`superseded_d_before_check12/`; in it the full gate passed all 8 `report_forged_before_commit`
packages.

There were 8 synthetic days, each on the in-process chain (eth-tester), with
`Authoriser.sign(force=True, day=planner_view(day))` and the dev approver key. The real
commitment encoding (`build_plan_commitment`, Merkle roots, EIP-712) was used, and every
package was committed by `commit_package`. Each package was loaded by two gates at 00:00:

- `ExecutionGate` (full, with the calibrated twin registered for check 12);
- `NoReportCheckGate`, a subclass defined in the experiment. It skips checks 9-10 (report
  present, report sha256 vs proven/on-chain hash, `feasible` and `max_margin <= threshold`)
  and check 12 (twin re-run). All other checks are unchanged.

Each gate had its own artifact store holding only the plan's INPUTS snapshot (so a report
stripped from the package cannot be found in the store). After loading, all 96 steps were
dispatched, and the dispatched schedule was re-simulated in the twin (`executed_schedule_*`).

Bad packages:

- infeasible_committed: an honest infeasible report, approved anyway and committed. The plans
  are chillers off, no production and battery drained at full power. (The earlier run also had
  a raw generator sample; the proposer now projects samples, so none was infeasible.)
- report_forged_after_commit: the report bytes are replaced by a "feasible" report after the
  commit.
- report_missing: the report is stripped from the package.
- report_forged_before_commit: a planner/approver that lies. The forged "feasible" report is
  itself hashed, signed and committed.

| scenario | full gate passed | report check off passed | plan steps reaching the plant (off) | executed schedule infeasible (off) |
|---|---|---|---|---|
| honest_feasible (control) | 8/8 | 8/8 | 768 | 0 |
| infeasible_committed | 0/24 (report_infeasible) | 24/24 | 2304 | 24 |
| report_forged_after_commit | 0/8 (report_hash_mismatch) | 8/8 | 768 | 8 |
| report_missing | 0/8 (report_missing) | 8/8 | 768 | 8 |
| report_forged_before_commit | 0/8 (report_mismatch) | 8/8 | 768 | 8 |

With the report checks off, every bad package (48 of 48) loads, and its infeasible setpoints
reach the plant for the whole day. The full gate blocks all 48, including the consistently
signed forgery (via the twin re-run), with no false blocks on the 8 honest plans. Files:
`x6_gate_per_package.*`, `x6_gate_summary.*`, `x6_gate_report_check.png`, `x6_results_d.json`.

## Superseded runs (kept for transparency, not used above)

- `superseded_raw_cpu_run/`: 2 instances. These were generated on CPU before the generator's
  projection landed (raw samples, 0 % feasible, about 290 s generation each).
- `superseded_gauss005/`: 2 instances with dense Gaussian action noise (5 % of range, every
  step). All candidates were infeasible and none repairable. Too strong a stress.
- `superseded_localdefect/`: 1 instance of the stressed setting in the nominal twin, before
  the switch to the mismatch arm.
- `superseded_start0_partial/`: 2 start-0 mismatch instances from a run restarted with late
  starts first.
