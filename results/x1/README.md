# X1 - repair efficiency: index and summary

All arms were produced by `experiments/x1_repair.py` (generator `models/gen_v1.pt`, sha256
`d2cd0d963c86...`, with the GEN track's structural projection `veritwin.gen.projection` unless
noted; calibrated twin `params/twin_params_v1.json`). Evaluation days are 2025 dates with cached
Open-Meteo weather that never occur in the generator's training dataset; start steps 0, 32, 64;
fixed seeds; the same candidates go through every method. Each sub-directory has its own
README (exact settings, tables with mean and 95 % t-CI), JSON + CSV tables, PNG figures, raw
per-candidate records (including the constraints each infeasible plan violates) and logs.

| Arm (directory) | What differs | Days x starts (N) | Candidates infeasible before repair |
| --- | --- | --- | --- |
| nominal (`nominal/`) | projected samples, rated in the nominal twin on the forecast | 20 x 3 (32) | 0 of 1920 |
| mild mismatch (`mismatch/`) | twin COP -10..-15 %, tank UA +10..+30 %, base load +5..+10 %, realised PV | 40 x 3 (32) | 0 of 3840 |
| strong mismatch (`strong/`) | COP -25..-30 %, UA +40 %, base load +15 %, realised PV -30 % | 20 x 3 (32) | 5 of 1920 (0.26 %), all tes_soc_min |
| realised context (`actual/`) | nominal twin on the realised day (`day.actual`) instead of the forecast | 13 x 3 (32) of 20 planned (time budget) | 609 of 1248 (49 %): tes_soc_min 75 %, tes_charge_temp 25 % |
| raw samples (`raw_arm/`, `raw_arm_s64/`) | projection off | 2 x 3 and 7 x {64} (8, reduced) | 100 % |

## Main findings (honest)

- With the projection on and the forecast as the twin's context, repair never runs: all
  candidates are feasible (nominal, mild mismatch), and under the strong mismatch only 5 of
  1920 are infeasible; on those 5, QP repair fixed 4 (mean 194 step evals per success),
  inpaint 5, B5 5, B6 5. Too few cases for statistics.
- The realised-context arm is the only one where repair matters (49 % infeasible). There our
  method does NOT win on yield: feasible yield QP 0.64, inpaint 0.72, B4 0.51, B5 0.81,
  B6 0.84. Ours spends far fewer total twin step evals than B6 (about 14 000-16 000 fewer per
  instance where our best cost is equal or better), but per feasible plan the step evals are
  about the same (ratio B6/ours 1.0-1.1, CI includes 1) because B6 repairs more candidates. B5
  (same step-eval budget as ours) has a higher yield than ours. Best-plan cost differences are
  within +-0.3 % with CIs including 0. Inpaint wall time per feasible plan (5.3 s) is about 20x
  B6's (0.25 s) because of generator sampling; QP is 0.8 s.
- Failure mode: after QP / B6 repair, most remaining infeasible plans violate chiller_min_plr
  (75-95 %): the linearised step pushes chiller output into the forbidden (0, min-PLR) band,
  a non-convex constraint the QP cannot represent. B5 failures stay tes_soc_min.
- On raw samples (projection off) every candidate violates chiller_min_plr and machine_window
  (plus tes_soc_min in about 90 %); ours (QP, inpaint) and B5 repair 0 %, B6 reaches 17-29 %
  yield. The bounded budget (24 entries x 3 rounds) is too small for these many-violation plans.
