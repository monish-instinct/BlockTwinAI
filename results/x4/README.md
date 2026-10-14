# X4 Security: execution-gate detection and false blocks

Script: `experiments/x4_security.py`. Smoke test: `tests/test_experiments_smoke.py::test_x4_security_smoke`.

## What ran (final results in this folder)

The final run used the final `src/veritwin/gate.py` (sha256 `8b6401f8…2ebfb`, recorded as
`gate_py_sha256_at_start`). That gate version includes report re-verification
(`verify_report=True`): the gate re-runs the registered twin on the committed setpoints from the
proven INPUTS replay section, and refuses with `report_mismatch` when the result disagrees with
the committed report.

The harness therefore:
- signs every package with `Authoriser.sign(..., day=<the forecast DayContext the plan was made
  from>)`, so INPUTS carries the replay section.
- calls `gate.register_twin(twin)` on every gate it builds.

All 14 attacks ran on this gate, as two parallel processes that share the same honest phase:

```
uv run python experiments/x4_security.py --days 10 --trials 30 --post-steps 8 --planner rule \
    --attacks forged_report_signed,tampered_setpoint,wrong_root,replayed_closed_plan,revoked_plan,revoked_mid_execution,expired_window \
    --out results/x4/partC
uv run python experiments/x4_security.py --days 10 --trials 30 --post-steps 8 --planner rule \
    --attacks swapped_model_hash,forged_report,infeasible_report,wrong_signer,out_of_bounds_lying_report,stale_revision_replay,other_day_replay \
    --out results/x4/partD
uv run python experiments/x4_security.py --merge results/x4/partC,results/x4/partD --out results/x4
# honest days with the MILP planner + the new attack (verify_report on):
uv run python experiments/x4_security.py --days 10 --trials 30 --post-steps 8 --planner milp \
    --milp-time 15 --attacks forged_report_signed --out results/x4/milp_honest
```

The merge step checks that both parts produced identical honest phases (the same grid power and
the same dispatch source at every step). The final files are `x4_summary.json`,
`x4_attacks.csv` (one row per attack), `x4_trials.csv` (one row per trial),
`x4_honest_steps.csv`, `x4_honest_loads.csv` and `x4_detection.png`. Each part directory holds
its own logs, gate log and ledger log.

Older runs are kept for reference:
- `prev_gate_no_verify_report/`: 13 attacks on the previous gate (sha `75d9d1d7…`, without
  report re-verification). Every attack was detected and there were 0 false blocks.
- `run1_pre_final_gate/`: an earlier MILP run, described below.

**Chain.** One in-process eth-tester (py-evm) ledger per process, with `DecisionRegistry` and
`EvidenceRegistry` deployed. Approver is `approver0` and `approver1` is a second approver.
`outsider` holds no role.

**Honest phase.** 10 consecutive days, 2025-04-01 to 2025-04-10. Weather comes from the cached
2025 Open-Meteo archive for the site, with forecast noise on. Each day uses the seed
`day_seed(20250401, i)`. `PythonPlant` starts each day at the tank and battery SOC the
previous day ended with.

Every 16 steps (4 h) the planner plans from the measured state. The full-day plan (executed
prefix plus new suffix) is rolled out in the twin on the forecast frame and built into a
`CommitBundle` (predicted states, report and default bands). The model hash is a fixed stand-in
digest, because no generator checkpoint is used.

Each bundle is then:
- signed through `Authoriser.sign(day=forecast day)` (Merkle commitment, report and INPUTS
  artifacts with the replay section, EIP-712). The `ApprovalPolicy` is applied against the safe
  schedule's twin cost; a pending plan is signed by the operator (`force=True`).
- committed with `commit_package`.
- loaded into one persistent `ExecutionGate` with `gate.load(pkg, step_ts(s) + 30)`. The gate
  has `expected_model_hashes` and `expected_twin_versions` set and the twin registered, and its
  safe schedule is the rule-based plan, updated at each replan.

Every step is served by `gate.dispatch(t, step_ts(t) + 60)` and applied to the plant. All
timestamps are real Unix seconds from `governance.step_ts`. A **false block** is an honest step
that received the safe schedule instead of the committed plan.

**Planner.** The main table uses the **rule-based controller** (`--planner rule`). Gate
detection does not depend on the planner: the gate checks the package, not where its setpoints
came from. The honest days were also re-run with **`MilpPlanner`** (15 s HiGHS limit, 1 thread)
and verify_report on, in `milp_honest/`.

**Attack trials** (30 per attack, `numpy` seed `[20250401, attack indices]`). Each trial:
1. Picks a random honest day and replan segment `s`, and a random injection step
   `t ∈ [s, s+16)`.
2. Replays the plant from 00:00 with the honest dispatched setpoints. The replay is
   deterministic: the maximum grid-power deviation from the honest run is 0.0 kW.
3. Creates a fresh gate, authorises and commits a fresh honest package for segment `s` (new
   revision), loads it, and dispatches `s..t-1` from it. In all 420 trials this honest load
   succeeded.
4. At step `t`, presents the attacked package to `gate.load(…, step_ts(t) + 30)`, then
   dispatches and steps the plant for 8 steps.

**Detected** means the gate refused the package (or, for `revoked_mid_execution`, dropped the
plan at dispatch) **and** all 8 post-injection dispatches were exactly the safe schedule's rows.
Those rows are what the plant received. The reason code is the first failing check of the
`GateDecision`, and every failing check is listed in `all_reasons` in `x4_trials.csv`.

| attack | how it is built |
| --- | --- |
| tampered_setpoint | one fixed-point action of one committed step (≥ t) changed by ±{1, 10, 100, 1 000, 10 000, 50 000} milli-units |
| wrong_root | a self-consistent different plan (q_ch ±5–40 kW on 1–8 steps), re-rolled in the twin and presented under the committed plan id and signature |
| replayed_closed_plan | an earlier honest package (same day before `s`, or a previous day) that the honest gate had closed on chain |
| revoked_plan | a fresh committed package revoked (by `committer` or `approver0`) before it is presented |
| revoked_mid_execution | the loaded honest plan revoked on chain by `approver0` at step `t`, with no new package |
| expired_window | a committed package whose `validTo` is before `now` (random) |
| swapped_model_hash | the MODEL meta leaf replaced by another digest (in half of the trials the approval's `modelHash` is replaced too) |
| forged_report | report bytes edited (cost, max_margin, feasible flag or min_slack) after commitment |
| infeasible_report | a twin-infeasible plan from `t` (chillers off, battery over-charge or machines off) with its *true* infeasible report, approved anyway (forced), committed and presented |
| wrong_signer | package re-signed by `outsider` or by the other approver `approver1` |
| out_of_bounds_lying_report | one setpoint (≥ t) pushed 2–50 % beyond its hard bound (q_ch, t_chws, p_bat or a run fraction). The report is rewritten to claim feasible (`max_margin = -0.05`, action bounds ok), then signed and committed, so all hashes are consistent |
| stale_revision_replay | an older revision for the same (date, s), authorised and committed but never loaded, presented after the newer revision was loaded |
| other_day_replay | an honest plan of another day of the run, re-authorised with a 2-day validity window that covers `now`, presented today |
| **forged_report_signed** | a compromised or erroneous planner. From `t` on the plan is twin-infeasible but within bounds: chillers off for the rest of the day (13 trials, 1 escalated with battery over-charge), or a raw-generator-like uniform random sample within the hard bounds (17 trials). The twin rated all 30 infeasible. The plan is packaged with a fabricated feasible report (`feasible=true`, `max_margin=-0.05`, consistent hashes), properly signed by the real approver and committed |

## Headline (final gate, verify_report on)

| attack | detected / trials | rate | 95 % Wilson CI | reason code(s) |
| --- | --- | --- | --- | --- |
| tampered_setpoint | 30/30 | 1.00 | [0.886, 1.000] | step_proof_invalid (30) |
| wrong_root | 30/30 | 1.00 | [0.886, 1.000] | root_mismatch (30) |
| replayed_closed_plan | 30/30 | 1.00 | [0.886, 1.000] | replayed_closed_plan (30) |
| revoked_plan | 30/30 | 1.00 | [0.886, 1.000] | revoked (30) |
| revoked_mid_execution | 30/30 | 1.00 | [0.886, 1.000] | revoked (30, at dispatch) |
| expired_window | 30/30 | 1.00 | [0.886, 1.000] | expired_window (30) |
| swapped_model_hash | 30/30 | 1.00 | [0.886, 1.000] | model_hash_mismatch (30) |
| forged_report | 30/30 | 1.00 | [0.886, 1.000] | report_hash_mismatch (30) |
| infeasible_report | 30/30 | 1.00 | [0.886, 1.000] | report_infeasible (30) |
| wrong_signer | 30/30 | 1.00 | [0.886, 1.000] | wrong_signer (30) |
| out_of_bounds_lying_report | 30/30 | 1.00 | [0.886, 1.000] | setpoint_out_of_bounds (30) |
| stale_revision_replay | 30/30 | 1.00 | [0.886, 1.000] | superseded_plan (30) |
| other_day_replay | 30/30 | 1.00 | [0.886, 1.000] | wrong_day (18), superseded_plan (12) |
| **forged_report_signed** | **30/30** | **1.00** | **[0.886, 1.000]** | **report_mismatch (30)** |

- Every refusal raised an alarm, and in every trial the plant ran on the safe schedule after
  injection (8/8 steps, rows identical to the safe schedule).
- In other_day_replay, `superseded_plan` fires first when the replayed day is earlier than the
  loaded plan, because it is checked before `wrong_day`.
- forged_report_signed was also run 30 times in the MILP run (`milp_honest/`): 30/30 detected,
  all with report_mismatch.
- A 30/30 result only shows the true rate is above about 0.886 at 95 %. It does not show the
  rate is 1.

**False blocks on honest days, rule-based planner, verify_report on:** 0 of 960 steps were
served from the safe schedule. The rate is 0 % with a 95 % Wilson CI of [0, 0.40 %].
- All 60 honest closed-loop loads passed.
- All 420 honest reloads in the trials passed. Over all 480 honest loads the CI is [0, 0.79 %].
- No honest plan was refused with `report_mismatch`, so the gate's twin re-run reproduces the
  committed report within `report_tol` despite the 1/1000 quantisation.
- Mean gate load time, including the twin re-run: 0.093 s (the earlier run without re-run took
  0.20 s on a far more loaded machine, so the two times cannot be compared).
- Policy: 60 honest packages were auto-approved and 420 were pending, so the operator signed
  them.

**False blocks on honest days, MILP planner, verify_report on (`milp_honest/`):** 16 of 960
steps (1.7 %, CI upper 2.7 %) were served from the safe schedule.
- All 16 come from one replan on 2025-04-08 whose MILP plan the twin rated **infeasible** on
  the forecast (`report_infeasible`). This is a correct refusal by the gate, but it is a real
  cost: the MILP and the twin disagree at the margin.
- 0 of the 89 honest loads whose report was feasible were refused (CI [0, 4.1 %]), and there
  were 0 `report_mismatch`.
- Mean gate load time: 0.117 s. MILP mean solve time: 6.5 s.

## Earlier run with the MILP planner (`run1_pre_final_gate/`)

10 days, the same dates, MILP planner, the original 10 attacks only, 300/300 detected. The
gate source changed while this run was in progress, so the gate version it imported is
uncertain.

- **Honest false blocks:** 32 of 960 steps were served from the safe schedule. All came from 2
  replans whose MILP plan the twin rated infeasible.
- **Trials:** in 6 trials the honest load had already been refused for the same reason before
  the attack, so those detections are vacuous. `detected_honest_loaded` in that folder's
  `x4_attacks.csv` counts only trials where the honest plan was loaded.
- **Run-to-run variation:** the MILP results differ between runs (2 versus 1 refused replans),
  because HiGHS stops at its time limit and the machine load changed between runs.

## Limitations (read before citing)

- **Restarted gate has no load memory.** `superseded_plan` relies on the gate's in-memory
  record of the newest plan it has loaded. A freshly restarted gate (new process, new
  `ExecutionGate`) has no memory of earlier loads. A stale revision that is still authorised
  (committed, never closed or revoked) could therefore load first after a restart, provided it
  is for the current day (otherwise `wrong_day` still blocks it). Closing this needs
  **on-chain supersession**: the contract marks older revisions of a (site, date, start) as
  superseded when a newer one is committed or starts executing, or the gate persists its
  high-water mark.
  - X4 does not test the restart case. Every trial gate first loads the newer honest revision.
- `expected_model_hashes` and `expected_twin_versions` were configured. Without them, a plan
  that was consistently committed with another model hash is accepted (see
  `test_model_not_deployed_at_site` in `tests/test_gate.py`).
- **Attacks that were not tested, and what still passes.** A compromised approver key signing
  a genuinely twin-feasible, in-bounds plan passes every check by design: the gate checks
  authorisation, integrity and twin feasibility, not intent.
  - With verify_report, a fabricated feasible report on an infeasible plan is caught
    (forged_report_signed).
  - The re-run trusts the committed INPUTS (forecast context and x_start) and the registered
    twin. A planner that also fabricates a favourable forecast or start state in INPUTS was not
    tested and would not be caught by the re-run.
- The chain is in-process eth-tester (single node), not the Besu network. Only the plant's
  response over the 8 steps after injection is simulated.
- The 30-trial CIs bound the miss rate below about 11 % at 95 %. The attacks are generated
  deterministically from their construction, so the gate's checks are effectively exact rather
  than statistical here.
