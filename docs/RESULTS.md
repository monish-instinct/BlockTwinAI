# VeriTwin: results (X1–X6)

> **CONFIDENTIAL — patent pending. Do not distribute or publish before the provisional filing.**

All numbers below are read from the per-experiment folders `results/x1` … `results/x6`. Each folder's
`README.md` states exactly what ran, with seeds, days, commands and every caveat. Means are given
with 95 % t-confidence intervals unless stated otherwise. All six experiments were independently
audited for leakage, unfair comparisons and statistical errors; the corrections are already in the
READMEs.

**Generator used throughout:** `models/gen_v1.pt`, a 4.5 M-parameter diffusion model trained on
1,058 MILP-expert rows from 222 dates, with 25 dates held out. Raw samples are 0 % twin-feasible. With the deterministic
projection layer (`src/veritwin/gen/projection.py`), samples are 100 % feasible on all 20 held-out
days. The best projected sample costs +3.0 % (start 0) and +2.8 % (start 32) more than the MILP
expert's plan.

## Key findings

1. **Closed-loop cost (X2).**
   - **Against the rule-based controller (B1):** over 15 April 2025 days, VeriTwin (generator + projection + twin + ledger + gate) cut the inventory-adjusted cost/day by **7.07 % ± 0.55 %** and the peak by 23.1 % ± 2.3 %, and met every quota.
   - **Against a perfect-information MILP (B2):** it stayed **2.89 % ± 0.45 %** more expensive on every one of the 15 days.
   - **Against a GA (B3):** it was 3.8 % cheaper; the GA missed quotas on 13 of 15 days.
   - **Demand-charge caveat:** about half the saving is demand charge. The headline uses a daily pro-rated demand charge. With monthly-peak billing the saving is about **6.6 %**; with a 90 %-of-contract billing floor it is about **3.4 %**. The applicable tariff rule still has to be confirmed.
   - **Other caveats:** 5 of the 15 test dates are generator training dates (different scenario seeds; no measurable benefit). The generator code changed after the run.
2. **Repair (X1, X6) is not where the gain comes from.**
   - **Projection makes repair unnecessary in nominal conditions:** with projection on and the forecast as the twin's context, (almost) every candidate is already feasible. Infeasible candidates were 0/1,920 nominal, 0/3,840 under mild mismatch and 5/1,920 under strong mismatch. Repair also never ran in the X2 closed loop.
   - **Realised-context arm:** repair only matters when the twin is given the realised day context (49 % infeasible).
     - Our QP and inpaint repair reach a feasible yield of **0.64 / 0.72**, against **0.81** for B5 full regeneration (same step-eval budget) and **0.84** for B6 global projection.
     - Step evals per feasible plan are about the same, and best-plan cost is equal within ±0.3 %.
     - The QP's main failure is the chiller minimum part-load band, a non-convex constraint a linearised QP cannot represent.
   - **Raw samples:** with projection off, 0 % of raw samples are feasible and bounded repair recovers none.
3. **Inside repair, the design choices help where repair has work to do.** This holds only in the stressed X6 setting, with one injected local defect per candidate.
   - Gradient attribution needs **2.5× fewer** repair step evals per repaired plan than a random mask of the same size (ratio 2.48 [1.55, 3.40]), and gives +4.9 points of yield.
   - Suffix-only re-simulation returns identical plans. Turning it off costs **1.29×** the repair step evals [1.23, 1.36].
4. **The execution gate blocked every attack (X4).**
   - **Attacks:** 14 attack types × 30 trials, 420/420 blocked, and the plant got the safe schedule. This includes a properly signed and committed plan carrying a fabricated "feasible" report: the gate re-simulates the committed setpoints in the registered twin (about 10 ms).
   - **False blocks:** **0 / 960** honest steps with the rule-based planner (95 % CI upper bound 0.40 %). With the MILP planner, 1.7 % of honest steps went to the safe schedule, all correct refusals of one MILP plan the twin rated infeasible.
   - **Ablation:** with the report check removed (X6), **48 / 48** unsafe packages loaded and ran.
5. **Ledger overhead is small (X5).**
   - **Time:** on a 4-node Hyperledger Besu QBFT network, the largest observed ledger time in any 15-minute step was **8.3 s**, under 1 % of 900 s. The sum of per-operation maxima is 15.1 s (1.7 %).
   - **Data:** about **3.9 M gas/day**, about 6.7 kB/day of on-chain calldata, and about 318 KiB/day of off-chain artifacts.
6. **Recalibration improves the twin but not the plant (X3, X6).**
   - **Twin accuracy:** under a chiller fouling ramp, online recalibration cut the twin's chiller CV(RMSE) from **10.8 % to 4.4 %** (|NMBE| 10.0 % → 3.8 %; days passing ASHRAE G14 went from 6 to 12 of 14).
   - **Plant outcomes:** cost, energy and violations did not differ measurably.
   - **Slow trigger:** the monitor never flagged the fouling itself. Recalibration first ran on day 7, triggered by an unrelated PV fault, and in the 5-day X6 run it never triggered.

## X1 — Repair efficiency (`results/x1/`)

The same days, start steps {0, 32, 64}, seeds and N = 32 candidates were used for every method. Evaluation days never appear in the generator's dataset.

| Arm | Days × starts | Candidates infeasible before repair |
|---|---|---|
| Nominal | 20 × 3 | 0 / 1,920 |
| Mild mismatch (COP −10..−15 %, tank UA +10..+30 %, base load +5..+10 %) | 40 × 3 | 0 / 3,840 |
| Strong mismatch (COP −25..−30 %, UA +40 %, base load +15 %, PV −30 %) | 20 × 3 | 5 / 1,920 |
| Realised context (forecast-made plans checked on the realised day) | 13 × 3 | 609 / 1,248 |
| Raw samples (projection off, N = 8) | small | 100 % |

Realised-context arm (39 instances):

| Method | Feasible yield | Step evals / feasible plan | Wall s / feasible plan | Instances with no feasible plan |
|---|---|---|---|---|
| Ours, QP repair | 0.64 [0.50, 0.79] | 3,386 [399, 6,373] | 0.81 | 6 |
| Ours, inpaint repair | 0.72 [0.61, 0.83] | 2,686 [740, 4,631] | 5.28 | 1 |
| B4 rejection only | 0.51 [0.38, 0.65] | 372 | 0.18 | 7 |
| B5 full regeneration (same budget) | 0.81 [0.70, 0.92] | 2,995 | 6.23 | 3 |
| B6 global projection | 0.84 [0.76, 0.92] | 2,397 [947, 3,846] | 0.25 | 0 |

**Honest reading:**
- **Yield:** our bounded repair does not beat the baselines on yield.
- **Cost:** paired best-plan cost differences are within ±0.3 % (CIs include 0).
- **Failures:** 75–95 % of plans still infeasible after QP or B6 repair violate `chiller_min_plr`.
- **Next fix:** a mixed-integer repair step.

## X2 — Energy and cost in closed loop (`results/x2/`)

The 15 common days are 2025-04-01..15, using cached Open-Meteo weather. Every method re-plans every 4 h from measured state. Costs are inventory-adjusted.

| Method | Cost INR/day | Peak kW | kWh/unit | All quotas met | Plant violation steps/day |
|---|---|---|---|---|---|
| B1 rule-based | 73,351 ± 627 | 531.7 ± 3.9 | 4.650 | 100 % | 0 |
| B1′ time-of-day | 74,152 ± 599 | 525.5 ± 4.7 | 4.714 | 100 % | 0 |
| B3 genetic algorithm | 70,873 ± 739 | 484.2 ± 8.5 | 4.704 | 13 % | 2.07 |
| **VeriTwin (ledger on)** | **68,169 ± 817** | **408.7 ± 10.6** | **4.541** | **100 %** | 0.67 |
| B2 MILP, perfect information (reference) | 66,255 ± 717 | 392.5 ± 8.5 | 4.486 | 100 % | 0.67 |

Paired by date:
- **Vs B1:** **−7.07 % ± 0.55 %** (6.6 % with monthly-peak billing, 3.4 % with a 90 %-of-contract floor).
- **Vs B2:** **+2.89 % ± 0.45 %**; it closes about 73 % of the B1→B2 gap.

All 90 plans came from the generator. All 90 were committed and loaded by the gate, with 0 fallbacks and 0 refusals. B2 is a perfect-information reference: 57 of its 180 solves stopped at the 20 s time limit, so it is not a proven optimum.

## X3 — Faults and drift (`results/x3/`)

The run covers 14 days (2025-04-07..20) with a chiller fouling ramp, two machine breakdowns and PV forecast errors. VeriTwin ran with and without recalibration (n = 8 candidates, ledger off, single seed).

| Metric | With recalibration | Without | Paired difference |
|---|---|---|---|
| Chiller CV(RMSE) %/day | 4.4 [2.3, 6.5] | 10.8 [7.2, 14.5] | −6.4 [−10.6, −2.2] |
| \|Chiller NMBE\| %/day | 3.8 [1.8, 5.8] | 10.0 [6.6, 13.5] | −6.2 [−10.3, −2.2] |
| Days passing ASHRAE G14 | 12 / 14 | 6 / 14 | — |
| Plant violation steps (truth) | 0 | 5 | −0.36/day [−0.89, 0.18] |
| Cost over 14 days | ₹995,647 | ₹995,693 | −3/day [−770, 764] |
| Recalibrations (accepted) | 11 (days 7 and 10) | 0 | — |

**Reading:**
- **Twin:** recalibration recovers the fouled COP (0.85, matching the true value) and keeps the twin within G14.
- **Plant:** cost and violations do not change measurably.
- **Weaknesses:** the drift trigger is slow, and a machine breakdown caused 7 back-to-back recalibrations.

## X4 — Security of the execution gate (`results/x4/`)

The test covered 10 honest days, rule-based planner, in-process chain, final gate with twin re-simulation on. Each attack had 30 trials at random steps.

| Attack | Blocked | Reason code |
|---|---|---|
| Tampered setpoint | 30/30 | step_proof_invalid |
| Wrong root | 30/30 | root_mismatch |
| Replayed closed plan | 30/30 | replayed_closed_plan |
| Revoked plan | 30/30 | revoked |
| Revoked mid-execution | 30/30 | revoked (at dispatch) |
| Expired window | 30/30 | expired_window |
| Swapped model hash | 30/30 | model_hash_mismatch |
| Forged report (hash mismatch) | 30/30 | report_hash_mismatch |
| Infeasible report | 30/30 | report_infeasible |
| Wrong signer | 30/30 | wrong_signer |
| Out-of-bounds setpoint with lying report | 30/30 | setpoint_out_of_bounds |
| Stale revision replay | 30/30 | superseded_plan |
| Other-day replay | 30/30 | wrong_day / superseded_plan |
| **Signed, committed forged "feasible" report** | **30/30** | **report_mismatch** |

Every row has a Wilson 95 % CI of [0.886, 1]. Honest false blocks:
- **Rule planner:** 0 / 960 steps.
- **MILP planner:** 16 / 960 steps, all correct refusals of one plan the twin rated infeasible.

The mean gate load including the twin re-run is about 0.1 s.

**Limitations:**
- A freshly restarted gate has no memory of earlier loads; fixing this needs on-chain supersession.
- The twin re-run trusts the committed INPUTS (forecast and start state).
- A compromised approver signing a genuinely feasible plan passes by design.

## X5 — Ledger overhead (`results/x5/`)

The test ran 10 days on eth-tester and 4 days on a 4-node Besu QBFT network, with 6 plans/day and hourly attestation.

| Metric (Besu) | Mean [95 % CI] | % of the 900 s step |
|---|---|---|
| Authorise (commitment + sign) | 0.146 s [0.114, 0.179] | 0.016 % |
| Commit latency | 1.78 s [1.48, 2.08] | 0.20 % |
| Gate checks only | 0.516 s [0.410, 0.622] | 0.057 % |
| Dispatch per step (with on-chain check) | 0.082 s [0.072, 0.091] | 0.009 % |
| Hourly attestation | 1.69 s [1.61, 1.77] | 0.19 % |
| Largest observed ledger time in one step | 8.3 s | 0.92 % |
| Gas per day | 3.94 M | — |
| On-chain calldata / off-chain storage per day | 6.7 kB / ~318 KiB | — |

## X6 — Ablations (`results/x6/`)

| Ablation | Result |
|---|---|
| (d) Gate report check off | 48/48 unsafe packages loaded and ran; the full final gate blocks 48/48, including signed forged reports committed before signing (`report_mismatch`), with 0/8 false blocks |
| (e) Projection off | 0 / 1,920 raw samples feasible; bounded repair recovers none |
| (a) Random attribution (stressed setting) | yield −4.9 points [−7.9, −2.0]; 2.5× the repair step evals |
| (b) Suffix reuse off (stressed setting) | same plans; 1.29× the repair step evals [1.23, 1.36] |
| (a)/(b) in the X1 mismatch arm | no effect: repair never runs there |
| (c) Recalibration off (5 days, fouling) | identical results; drift never fired |

## Limitations

- **Simulated plant:** the plant emulator and the twin share the same physics specification, so twin calibration accuracy (about 0.5–0.7 % CV(RMSE)) is optimistic. No real plant or hardware PLC was used.
- **Forecast error:** forecasts carry error only for PV, base load and space cooling; temperature and humidity forecasts are perfect.
- **Single seeds:** closed-loop experiments used single seeds, and consecutive days are correlated, so CIs are descriptive.
- **Loaded machine:** experiments ran concurrently on one heavily loaded laptop, so wall-clock times are pessimistic. Step-eval counts, gas and bytes are deterministic.
- **Besu coverage:** only X5 used the Besu network; the others used the in-process chain.
- **Repair:** repair was exercised only off-nominal, and the linear QP cannot handle the chiller's on/off band.

## Figures

- [`results/x1/actual/x1_summary_start_0.png`](../results/x1/actual/x1_summary_start_0.png)
- [`results/x1/actual/x1_summary_start_32.png`](../results/x1/actual/x1_summary_start_32.png)
- [`results/x1/actual/x1_summary_start_64.png`](../results/x1/actual/x1_summary_start_64.png)
- [`results/x1/actual/x1_summary_start_all.png`](../results/x1/actual/x1_summary_start_all.png)
- [`results/x1/mismatch/x1_summary_start_0.png`](../results/x1/mismatch/x1_summary_start_0.png)
- [`results/x1/mismatch/x1_summary_start_32.png`](../results/x1/mismatch/x1_summary_start_32.png)
- [`results/x1/mismatch/x1_summary_start_64.png`](../results/x1/mismatch/x1_summary_start_64.png)
- [`results/x1/mismatch/x1_summary_start_all.png`](../results/x1/mismatch/x1_summary_start_all.png)
- [`results/x1/nominal/x1_summary_start_0.png`](../results/x1/nominal/x1_summary_start_0.png)
- [`results/x1/nominal/x1_summary_start_32.png`](../results/x1/nominal/x1_summary_start_32.png)
- [`results/x1/nominal/x1_summary_start_64.png`](../results/x1/nominal/x1_summary_start_64.png)
- [`results/x1/nominal/x1_summary_start_all.png`](../results/x1/nominal/x1_summary_start_all.png)
- [`results/x1/raw_arm/x1_summary_start_0.png`](../results/x1/raw_arm/x1_summary_start_0.png)
- [`results/x1/raw_arm/x1_summary_start_32.png`](../results/x1/raw_arm/x1_summary_start_32.png)
- [`results/x1/raw_arm/x1_summary_start_64.png`](../results/x1/raw_arm/x1_summary_start_64.png)
- [`results/x1/raw_arm/x1_summary_start_all.png`](../results/x1/raw_arm/x1_summary_start_all.png)
- [`results/x1/raw_arm_s64/x1_summary_start_64.png`](../results/x1/raw_arm_s64/x1_summary_start_64.png)
- [`results/x1/raw_arm_s64/x1_summary_start_all.png`](../results/x1/raw_arm_s64/x1_summary_start_all.png)
- [`results/x1/strong/x1_summary_start_0.png`](../results/x1/strong/x1_summary_start_0.png)
- [`results/x1/strong/x1_summary_start_32.png`](../results/x1/strong/x1_summary_start_32.png)
- [`results/x1/strong/x1_summary_start_64.png`](../results/x1/strong/x1_summary_start_64.png)
- [`results/x1/strong/x1_summary_start_all.png`](../results/x1/strong/x1_summary_start_all.png)
- [`results/x2/x2_daily_cost.png`](../results/x2/x2_daily_cost.png)
- [`results/x2/x2_daily_cost_common.png`](../results/x2/x2_daily_cost_common.png)
- [`results/x2/x2_kpis.png`](../results/x2/x2_kpis.png)
- [`results/x2/x2_kpis_common.png`](../results/x2/x2_kpis_common.png)
- [`results/x3/x3_rolling_chiller_nmbe.png`](../results/x3/x3_rolling_chiller_nmbe.png)
- [`results/x3/x3_twin_g14_daily.png`](../results/x3/x3_twin_g14_daily.png)
- [`results/x3/x3_violations_daily.png`](../results/x3/x3_violations_daily.png)
- [`results/x4/milp_honest/x4_detection.png`](../results/x4/milp_honest/x4_detection.png)
- [`results/x4/partC/x4_detection.png`](../results/x4/partC/x4_detection.png)
- [`results/x4/partD/x4_detection.png`](../results/x4/partD/x4_detection.png)
- [`results/x4/prev_gate_no_verify_report/partA/x4_detection.png`](../results/x4/prev_gate_no_verify_report/partA/x4_detection.png)
- [`results/x4/prev_gate_no_verify_report/partB/x4_detection.png`](../results/x4/prev_gate_no_verify_report/partB/x4_detection.png)
- [`results/x4/prev_gate_no_verify_report/x4_detection.png`](../results/x4/prev_gate_no_verify_report/x4_detection.png)
- [`results/x4/run1_pre_final_gate/x4_detection.png`](../results/x4/run1_pre_final_gate/x4_detection.png)
- [`results/x4/x4_detection.png`](../results/x4/x4_detection.png)
- [`results/x5/x5_bytes_per_day.png`](../results/x5/x5_bytes_per_day.png)
- [`results/x5/x5_gas_per_day.png`](../results/x5/x5_gas_per_day.png)
- [`results/x5/x5_latency.png`](../results/x5/x5_latency.png)
- [`results/x5/x5_latency_box.png`](../results/x5/x5_latency_box.png)
- [`results/x6/stress/x6_repair_ablations.png`](../results/x6/stress/x6_repair_ablations.png)
- [`results/x6/superseded_d_before_check12/x6_gate_report_check.png`](../results/x6/superseded_d_before_check12/x6_gate_report_check.png)
- [`results/x6/x6_gate_report_check.png`](../results/x6/x6_gate_report_check.png)
- [`results/x6/x6_recal_daily.png`](../results/x6/x6_recal_daily.png)
- [`results/x6/x6_repair_ablations.png`](../results/x6/x6_repair_ablations.png)
- [`runs/phase1_report/degraded_chiller.png`](../runs/phase1_report/degraded_chiller.png)
- [`runs/phase1_report/metrics.png`](../runs/phase1_report/metrics.png)
- [`runs/phase1_report/parity_hourly.png`](../runs/phase1_report/parity_hourly.png)
- [`runs/phase1_report/power_heldout.png`](../runs/phase1_report/power_heldout.png)
- [`runs/phase1_report/power_heldout_commanded.png`](../runs/phase1_report/power_heldout_commanded.png)
- [`runs/phase1_report/soc_heldout.png`](../runs/phase1_report/soc_heldout.png)
