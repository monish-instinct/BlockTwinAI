# X5: Overhead of the ledger path

Script: `experiments/x5_overhead.py` (helpers in `experiments/common.py`).
Smoke test: `tests/test_experiments_smoke.py::test_x5_overhead_smoke` (1 tester day, passes).

## What ran

```
uv run python experiments/x5_overhead.py --backend tester --days 10      # raw/tester/
bash scripts/besu/start.sh                                               # besu_start.log
uv run python experiments/x5_overhead.py --backend besu --days 4         # raw/besu/
bash scripts/besu/stop.sh                                                # besu_stop.log (4 nodes stopped, no purge)
uv run python experiments/x5_overhead.py --summarise                     # tables + figures
```

- Backends: eth-tester (in-process py-evm) and the 4-validator Hyperledger Besu 26.9.0 QBFT
  network of `scripts/besu/` (chain id 2026, block period 2 s, local node/account allow-lists,
  JSON-RPC over HTTP to node1, transactions signed locally and sent raw, receipt awaited).
  Contracts were freshly deployed at the start of each run.
- Days: consecutive synthetic days from 2025-05-01 (`make_day(spec, date, seed=20250501 + i)`),
  10 days on eth-tester, 4 days on Besu (the same first 4 dates). Plant: `PythonPlant` with
  sensor noise, seeded the same way.
- Plans: real 96-step plan packages. The rule-based controller (B1) plans the day at step 0
  and re-plans every 16 steps (4 h: steps 0, 16, 32, 48, 64, 80 -> 6 plans/day) from the
  plant's measured state; each plan is rolled out through the calibrated twin
  (`params/twin_params_v1.json`) and committed with the real L-a encoding (step leaves for
  steps s..95 + 4 meta leaves, report artifact with the grid prediction, EIP-712 approval by
  `approver0`). All plans were twin-feasible; the gate accepted all 60 + 24 loads.
- Per day: authorise (`Authoriser.sign`), commit (`commit_package`, wait for receipt), gate
  load (`ExecutionGate.load`, default settings: on-chain `verifyStep` of 1 step, markExecuting,
  close of the superseded plan), per step `gate.dispatch(t, now_ts)` (with the on-chain
  `isExecutable` re-check) and `ExecutionMonitor.record`, per hour `attest_hour` (evidence root
  + `EvidenceRegistry.attest`, wait for receipt), end of day `gate.close()`. The plant step and
  plan generation are NOT counted as overhead (plan build time is in `raw/*/events.csv`,
  `plan_build_s`).
- Statistics: mean and 95 % CI (two-sided t-distribution) over all events of a kind
  (n = plans, steps or hours) or over days for per-day quantities. "% of 15-min step" =
  mean / 900 s (per-day totals: / 86 400 s).

## Headline (mean [95 % CI]; full table: `x5_headline.csv/.json`)

| Metric | eth-tester (10 days) | Besu QBFT 4 nodes (4 days) | % of 15-min step (Besu) |
|---|---|---|---|
| Authorise (commitment + EIP-712 sign), s/plan | 0.151 [0.131, 0.172] | 0.146 [0.114, 0.179] | 0.016 % |
| Commit latency (tx -> receipt), s | 1.41 [1.31, 1.51] | 1.78 [1.48, 2.08] (max 4.76) | 0.20 % |
| Gate load total (checks + markExecuting + close), s | 1.39 [1.25, 1.52] | 3.80 [3.40, 4.19] (max 6.12) | 0.42 % |
| Gate check only (all fail-closed checks), s | 0.417 [0.369, 0.465] | 0.516 [0.410, 0.622] | 0.057 % |
| Dispatch per step (incl. on-chain re-check), s | 0.057 [0.053, 0.061] | 0.082 [0.072, 0.091] | 0.009 % |
| Monitor record per step, s | 0.0017 [0.0013, 0.0020] | 0.0014 [0.0010, 0.0018] | 0.0002 % |
| Hourly attestation (root + tx -> receipt), s | 0.689 [0.648, 0.730] | 1.69 [1.61, 1.77] (max 3.01) | 0.19 % |
| Busiest step (sum of the mean of each operation above; not a worst case), s | 3.69 | 7.50 | 0.83 % |
| Ledger-path time per day, s | 39.8 [34.7, 45.0] | 82.9 [76.7, 89.2] | 0.096 % of the day |
| Commit gas | 224 962 [224 392, 225 532] | 225 390 [223 915, 226 864] | |
| Attest gas | 89 419 [88 475, 90 362] | 89 418 [87 910, 90 926] | |
| Gas per day | 3 943 400 [3 939 536, 3 947 265] | 3 936 604 [3 920 423, 3 952 785] | |
| Transactions per day | 42 | 41.75 [40.95, 42.55] | |
| On-chain calldata per day, bytes | 6 696 | 6 687 | |
| Off-chain artifact bytes per day | 325 384 (~318 KiB) | 325 463 | |
| - plan package JSON (6 packages, proofs included) | 253 397 | 253 431 | |
| - artifact store (reports + inputs) | 20 054 | 20 055 | |
| - evidence leaves JSON (96 leaves) | 17 233 | 17 239 | |
| - gate log JSON | 34 701 | 34 737 | |

Gas per day by function (tester, mean): attest ~2.15 M (24 x ~89 k), commit ~1.35 M
(6 x ~225 k), markExecuting ~0.22 M, close ~0.22 M. Per-function gas and latency for every
call: `x5_gas_by_function.csv/.json`. Contract deployment (once): `x5_meta.json` (`deploy_gas`,
`deploy_s`).

Conclusion: the sum of the MEAN latencies of all ledger operations at one step boundary (re-plan
authorise + commit + gate load + dispatch + record + attestation) is ~7.5 s on the 4-node Besu
network, under 1 % of the 15-minute control step. (Audit note: this is not a worst case. Re-plans
(steps 0, 16, ...) and attestations (steps 3, 7, ...) never fall on the same step in this schedule;
the largest observed per-step ledger time is 8.3 s (Besu day 0, step 0), and the sum of the
per-operation maxima is ~15.1 s, 1.7 % of the step.) routine steps add ~0.08 s (dispatch) and hours ~1.7 s
(attestation). Gas is ~3.94 M per day (~0.13 of one 30 M block per day); on-chain calldata is
~6.7 kB/day; off-chain artifacts ~318 KiB/day (~113 MiB/year), dominated by the plan packages
with their Merkle proofs.

## Figures

- `x5_latency.png`: per-operation latency, both backends, log scale, 95 % CI, with the 900 s
  control step marked.
- `x5_latency_box.png`: commit and attestation latency distributions.
- `x5_gas_per_day.png`: gas per day by contract function.
- `x5_bytes_per_day.png`: on-chain calldata vs off-chain storage per day.

## Raw data

`raw/<backend>/events.csv|json` (one row per operation), `days.csv|json` (per-day totals),
`meta.json`, `ledger_log.json` (all receipts/events/records), `gate_log_day*.json`,
`artifacts/` (the content-addressed store used). Logs: `run_tester.log`, `run_besu.log`.

## Caveats (read before quoting numbers)

- **Gate check 12 not included.** These runs predate the gate's independent twin re-run of the
  report (`ExecutionGate(verify_report=True)`, added later on 13 Oct). The gate-load times above
  therefore exclude one 96-step twin rollout per load. `experiments/x5_overhead.py` has since
  been updated (twin registered with the gate, replay section in INPUTS); re-run it to get
  numbers that include the check.

- The machine was heavily loaded by other jobs (load average 15-26 on 8 cores), and the
  tester and Besu runs overlapped in time (both ran as the only 2 worker processes of this
  experiment, plus the 4 Besu JVMs). Absolute wall times, in particular the eth-tester ones
  (py-evm is CPU-bound; ~1.4 s per commit is far slower than on an idle machine), are
  therefore pessimistic. Gas and bytes are deterministic and unaffected.
- Besu latency is dominated by the 2 s block period (a tx waits for the next block); the gate
  load on Besu includes two transactions (markExecuting and close of the superseded plan), so
  it is ~2 block waits. The check-only time (0.52 s) is the actual verification cost.
- One fail-closed event on Besu (day 1, step 30): the per-step on-chain `isExecutable`
  re-check in `gate.dispatch` failed (`ledger_error`, most likely a transient JSON-RPC
  timeout under load; the gate does not keep the exception text), so the gate dropped the plan
  and served the safe schedule for steps 30-31 until the next re-plan at step 32 (hence 41
  transactions that day: no close of a superseded plan). This is the designed fail-closed
  behaviour, but it shows a transient RPC error costs a plan until the next re-plan; a retry
  before dropping the plan may be worth considering.
- Off-chain byte counts are the JSON sizes as written (not compressed). On-chain bytes are
  transaction calldata only (event logs and contract storage are not counted separately).
- Plans come from the rule-based controller (not the generative planner); the overhead per
  plan depends only on the number of committed steps and the package size, not on how the
  plan was made.
