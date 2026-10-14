# Phases 2-6 design contract: generator, repair, ledger, gate, closed loop, experiments, dashboard

Read `docs/PHASE1_DESIGN.md` (including its Amendments) first; all Phase 1 rules apply here too:
only edit files you own, never edit `pyproject.toml`/`uv.lock`/the YAML/`spec.py`/`schema.py`/
`interfaces.py`/these design docs, tests must run offline (`@pytest.mark.network` otherwise), and
write large code in several moderate edits. Module numbers (M1-M16) and experiment ids (X1-X6)
match the research report.

Defaults used everywhere (put them in `src/veritwin/config_defaults.py`, owned by track R):
`N_CANDIDATES = 32`, `REPAIR_ROUNDS_K = 3`, `ATTRIB_RHO = 0.8`, `REPAIR_BUDGET_B = 24`
((step, action) pairs), `REPAIR_DELTA_FRAC = 0.3` (max change per action as a fraction of its
range), `REPAIR_EPS = 0.02` (normalised margin slack), `REPLAN_EVERY_STEPS = 16` (4 h),
`DRIFT_M_STEPS = 3`, `GATE_MARGIN_THRESHOLD = 0.0`, `FIXED_POINT = 1000`.

## Ownership

| Track | Owner files | Tests |
| --- | --- | --- |
| GEN-a (M4) | `src/veritwin/gen/{__init__,scaling,conditioning,denoiser,diffusion,registry,planner}.py`, `scripts/train_generator.py` | `tests/gen/` |
| GEN-b (B2, M15) | `src/veritwin/expert/{__init__,milp,dataset}.py`, `scripts/build_expert_dataset.py` | `tests/expert/` |
| R (M5-M8, B3-B6) | `src/veritwin/config_defaults.py`, `src/veritwin/repair/{__init__,attribution,repair,variants}.py`, `src/veritwin/select.py`, `src/veritwin/baselines/ga.py` | `tests/repair/`, `tests/test_select.py`, `tests/baselines/test_ga.py` |
| L-a (M10) | `src/veritwin/ledger/{__init__,merkle,encoding,artifacts,signing}.py` | `tests/ledger/test_merkle.py`, `test_encoding.py`, `test_artifacts.py`, `test_signing.py` |
| L-b (M11) | `contracts/*.sol`, `contracts/package.json`, `src/veritwin/ledger/{chain,compile}.py`, `scripts/besu/*` | `tests/ledger/test_contracts.py`, `tests/ledger/test_besu.py` (marked slow) |
| INT-a (M9, M12-M14) | `src/veritwin/{governance,gate,monitor,recalibrate}.py` | `tests/test_gate.py`, `tests/test_monitor.py`, `tests/test_governance.py`, `tests/test_recalibrate.py` |
| INT-b (planner, runner) | `src/veritwin/{planner,runner}.py`, `scripts/run_closed_loop.py` | `tests/integration/test_closed_loop.py` |
| EXP | `experiments/{common,x1_repair,x2_energy,x3_faults,x4_security,x5_overhead,x6_ablation}.py`, `results/` | `tests/test_experiments_smoke.py` |
| UI (M16) | `dashboard/app.py`, `dashboard/*.py` | `tests/test_dashboard_smoke.py` |

## GEN-a. Generative engine (M4)

- `scaling.py`: `ActionScaler(spec)` maps physical actions to [-1, 1] per dim and back, using
  bounds q_ch [0, count x capacity], t_chws [t_chws_min, t_chws_max], p_bat [-p_max, p_max],
  run [0, 1]; `clip_physical(u)`.
- `conditioning.py`: `build_condition(day, x0, start_step, spec) -> (seq [T, D_seq], glob [D_glob])`:
  normalised context columns, allowed masks (3 rows), deadline indicators, a "known prefix" flag
  row, and a global vector with normalised x0 and remaining quota per machine.
- `denoiser.py`: `TrajectoryDenoiser`: 1-D temporal U-Net over T = 96 with D_U action channels,
  sequence conditioning concatenated as channels, global conditioning + diffusion-time embedding
  via FiLM. Small (1-5 M parameters).
- `diffusion.py`: `Diffusion(denoiser, n_train_steps=100)`: cosine schedule, epsilon prediction,
  `loss(u0, seq, glob, known_mask=None)`, `sample(seq, glob, n, *, known=None, mask=None,
  steps=20, resample=2, generator=None) -> u_norm [n, T, D_U]`, DDIM sampling with RePaint-style
  inpainting: at every reverse step the entries where `mask` is True are replaced by the forward-
  noised `known` values (plus `resample` jumps). `mask` [T, D_U] bool: True = keep known value.
- `registry.py`: `save_model(path, diffusion, meta)` writes the checkpoint and
  `<path>.card.json` with `sha256` of the checkpoint bytes, training data hash and settings;
  `load_model(path) -> (diffusion, card)`; `model_hash(path) -> str` (hex sha256).
- `planner.py`: `GenerativeProposer(spec, model_path, device="mps" if available else "cpu")`
  with `propose(day, x0, n, *, start_step=0, executed=None, seed) -> np.ndarray [n, T, D_U]`
  in physical units, clipped to bounds; for `start_step > 0` the executed prefix is the known part.
- `scripts/train_generator.py --data data/expert/dataset_v1.npz --out models/gen_v1.pt` trains with
  random known-prefix masks (so inpainting is learned), EMA weights, on MPS when available, and
  reports the twin-feasibility rate of 64 samples on 20 held-out days before any repair.

## GEN-b. Expert planner (B2) and dataset (M15)

- `milp.py`: `MilpPlanner(spec, *, time_limit_s=30, mip_gap=0.01, use_actual=False)` implementing
  `Controller` with Pyomo + HiGHS over steps start..T-1: integer running-chiller count with min
  part load, chiller power from a piecewise-linear or per-step linearised COP consistent with the
  twin's COP model at the step's wet bulb, tank SOC balance with limits, battery charge/discharge
  split with efficiencies and SOC limits, machine run fractions with allowed windows and quotas
  by deadline, grid import limit, peak-demand variable, ramp limits, `t_chws` chosen per step
  from a small grid or fixed at its efficient bound, objective energy cost + demand charge + small
  switching penalty. `use_actual=True` plans on `day.actual` (perfect information, the X2 upper
  bound); otherwise on the forecast frame. Must return a plan the twin rates feasible on >= 95 %
  of synthetic days.
- `dataset.py` + `scripts/build_expert_dataset.py --days 400 --out data/expert/dataset_v1.npz`:
  scenario days from cached 2025 Open-Meteo weather and synthetic weather, randomised x0 (tank and
  battery SOC), quota scaling 0.8-1.1, objective weight jitter for diversity, MILP solves in a
  process pool, each plan re-checked in the twin; arrays `u [M,T,D_U]`, `ctx [M,T,D_C]`,
  `x0 [M,D_X]`, `allowed [M,3,T]`, `quota [M,3]`, `deadline [M,3]`, `feasible [M]`, `date [M]`,
  plus a JSON manifest with the dataset sha256.

## R. Attribution, repair and selection (M5-M8) and baselines B3-B6

- `attribution.py`: `earliest_violation(result, i) -> (t_star, k) | None` (smallest step with any
  margin > 0; terminal constraints count at their step). `attribute(twin, u, x_start, ctx, day,
  i, *, start=0, method="grad"|"ig"|"counterfactual", rho, budget) -> Attribution` with
  `t_star`, `constraint`, `scores [T, D_U]` (>= 0, zero for t > t_star and t < start),
  `mask [T, D_U]` (the smallest top-score set holding share rho of the total score, at most
  `budget` entries) and `steps` (sorted unique steps in the mask). `grad` = |d g_k(t*) / d u|
  through the twin; `ig` = integrated gradients from the start-state-hold baseline (32 steps);
  `counterfactual` = per-step substitution with the previous step's action.
- `repair.py`: `BoundedRepair(twin, spec, *, rounds=K, rho, budget, delta_frac, eps, mode="qp" |
  "inpaint", proposer=None)` with `repair(u [T,D_U], day, x_start, ctx, start, prefix_result) ->
  RepairOutcome(u, feasible, rounds_used, step_evals, attributions, history)`. QP mode linearises
  every margin within eps of violation around u, restricted to the masked entries, and solves
  `min ||du||^2 s.t. g + J du <= -eps, bounds, |du| <= delta_frac x range` with CVXPY/OSQP. Inpaint
  mode calls `proposer` with the unmasked entries known, then optionally polishes with QP.
  Each round re-simulates only from `min(steps)` using `rollout(start=min(steps), prefix=...)`.
- `variants.py` (baselines B4-B6 on the same candidates): `rejection_only`,
  `full_regeneration(proposer, max_draws)`, `global_projection` (same QP over all entries and all
  steps with full re-simulation); all return the same `RepairOutcome` with honest `step_evals`.
- `select.py`: `select_plan(results, *, objective="cost", co2_weight=0.0, scenario_results=None)
  -> Selection(index, feasible_count, scores, report)`: feasible first, then lowest total cost,
  ties broken by the largest minimum slack; returns `None` index when nothing is feasible.
- `baselines/ga.py`: `GaPlanner(spec, twin, *, pop=64, generations=60, seed)` (pymoo GA over a
  coarse hourly parameterisation expanded to 96 steps, penalising constraint margins) implementing
  `Controller` — the method of paper P8.

## L-a. Commitment encoding (M10)

All hashing is keccak-256 (`eth_hash`/`eth_utils`), matching OpenZeppelin 5.x `MerkleProof` with
commutative (sorted-pair) internal hashing. Leaves are double-hashed like OpenZeppelin's
`StandardMerkleTree`: `leaf = keccak256(keccak256(abi.encode(...)))`. Fixed point: every physical
float is encoded as `int64(round(value * 1000))`.

- Step leaf: `abi.encode(uint16 t, int64[6] u, int64[7] xhat, int64[3] band)` where `xhat` is the
  predicted state after step t and `band` the allowed deviation for (p_grid_kw, tes_soc, bat_soc).
- Meta leaf: `abi.encode(bytes32 tag, bytes32 value)` with tags `keccak256("MODEL")`,
  `keccak256("TWIN")`, `keccak256("REPORT")`, `keccak256("INPUTS")`; values are the sha256 digests
  (model checkpoint, twin version hash, canonical report JSON, canonical inputs snapshot JSON).
- `S` = root over the step leaves of steps start..T-1; `V` = root over the 4 meta leaves;
  plan root `R = commutativeKeccak256(S, V)`. Tree building: pair neighbours level by level; an
  odd last node is promoted unchanged. A step proof is its proof in S followed by V; a meta proof
  is its proof in V followed by S. `verify(proof, root, leaf)` must agree with OpenZeppelin.
- `planId = keccak256(abi.encode(string site, string date, uint16 start_step, uint32 revision))`.
- Evidence leaf: `abi.encode(bytes32 planId, uint16 t, int64[6] u_applied, int64[3] y, int64[3]
  dev, bool pass)` for y = measured (p_grid_kw, tes_soc, bat_soc) and dev = |y - xhat|; hourly
  evidence root over that hour's leaves (same tree rules).
- `artifacts.py`: `ArtifactStore(root="artifacts/")` content-addressed by sha256 (`put_json`,
  `put_bytes`, `get`, `verify`), canonical JSON = sorted keys, no spaces, floats rounded to 6 dp.
- `signing.py`: EIP-712 domain `{name: "VeriTwin", version: "1", chainId, verifyingContract}`,
  type `PlanApproval(bytes32 planId, bytes32 root, uint64 validFrom, uint64 validTo,
  bytes32 twinVersion, bytes32 modelHash, bytes32 reportHash)`; `sign_approval(key, ...)`,
  `recover_approver(...)`; dev keys in `keys/dev_approvers.json` (generated, clearly test-only).

## L-b. Contracts and chain (M11)

- `contracts/DecisionRegistry.sol` (Solidity 0.8.28, OpenZeppelin Contracts 5.6.1 pinned via
  `contracts/package.json` and `npm install` into `contracts/node_modules`): roles
  `APPROVER_ROLE`, `COMMITTER_ROLE`, `GATE_ROLE`; `commit(planId, root, validFrom, validTo,
  twinVersion, modelHash, reportHash, approverSig)` recovers the EIP-712 signer and requires
  `APPROVER_ROLE`; statuses `AUTHORISED -> EXECUTING -> CLOSED`, `REVOKED`; `revoke`,
  `markExecuting`, `close`; `getPlan`; `isExecutable(planId, nowTs)`;
  `verifyStep(planId, leaf, proof)` using `MerkleProof.verify`; events for every change.
- `contracts/EvidenceRegistry.sol`: `attest(planId, hourIndex, evidenceRoot, nSteps, nOutOfBand)`
  (requires the plan to exist in DecisionRegistry and `GATE_ROLE`), `reportDeviation(planId,
  step, magnitudeMilli)`, events `EvidenceAttested`, `DeviationDetected`.
- `compile.py`: compile with `py-solc-x` (install solc 0.8.28 from binaries.soliditylang.org on
  first use) and cache ABIs/bytecode in `contracts/build/`.
- `chain.py`: `Ledger.connect(backend="tester" | "http", url=None)`, `deploy()`, typed wrappers
  for every contract function, gas and latency recording per call, `export_log(path)` of all
  events and receipts (JSON) for offline audit.
- `scripts/besu/`: download Besu 26.9.0 from the official besu-eth GitHub release into
  `tools/besu/` (Java 21 is installed), generate a 4-validator QBFT network
  (`besu operator generate-blockchain-config`, block period 2 s, local allow-list permissioning),
  `start.sh`/`stop.sh`, and a smoke test that deploys both contracts over HTTP JSON-RPC.

## INT-a. Governance, gate, monitor, recalibration (M9, M12-M14)

- `governance.py`: `ApprovalPolicy(auto_min_slack, max_cost_ratio_vs_safe)`: auto-approve when
  the report is feasible, minimum slack >= auto_min_slack and predicted cost <= ratio x the safe
  schedule's cost; otherwise `pending` (the dashboard approves). `Authoriser.sign(bundle)`.
- `gate.py`: `ExecutionGate(ledger, store, spec, *, threshold)`: `load(package, now_ts)` fails
  closed unless ALL hold: plan on chain and `isExecutable`; recomputed S, V, R from the package
  leaves equal the on-chain root; every setpoint's proof verifies against R; the report artifact's
  sha256 equals the proven REPORT meta value and the report is feasible with max margin <=
  threshold; model and twin hashes in the package equal the on-chain values; plan not closed or
  revoked (replay). `dispatch(t) -> np.ndarray` returns the committed setpoint for step t, or the
  safe schedule's setpoint after a failed load (and records an alarm). Every decision is logged.
- `monitor.py`: `ExecutionMonitor(spec, m_steps)`: `record(t, measurement, bundle) -> EvidenceLeaf`,
  `hour_root(hour)`, `drift()` true after `m_steps` consecutive out-of-band steps.
- `recalibrate.py`: `Recalibrator(spec)`: refit a small subset of twin parameters (COP scale,
  tank gain, machine heat fractions, base-load bias) on the last 24-48 h of evidence with a warm
  start, return the new twin and its version hash; bounded runtime (< 60 s).

## INT-b. Planner and closed-loop runner

- `planner.py`: `VeriTwinPlanner(spec, twin, proposer, *, n, repair_mode, ...)` implementing
  `Controller`: generate N -> simulate (one batched rollout from `x_start`) -> attribute and
  repair infeasible ones -> select -> `PlanBundle(u [T, D_U] full day incl. executed prefix,
  start_step, predicted states/outputs, report, bands, stats{step_evals, timings, feasible counts
  before/after repair}, model_hash, twin_version, inputs_hash)`. Falls back to the rule-based
  plan (safe schedule) when nothing is feasible, and says so in the bundle.
- `runner.py`: `run_closed_loop(spec, days, controller, *, ledger=True|False, replan_every,
  drift_replan=True, recalibrate=True, seed, out_dir) -> RunResult`, per day: reset the plant
  (carry state), estimate x, plan, (ledger: authorise -> commit -> gate.load), then per step:
  replan when due or on drift, dispatch through the gate (or directly without ledger), step the
  plant, validate (M1), monitor and attest hourly, recalibrate on drift. Saves telemetry, plans,
  ledger export, alarms and a daily summary (kWh, kWh/unit, cost energy/demand/total, peak kW,
  CO2, production vs quota, plant-side violations, unmet cooling, replans, recalibrations,
  timings). Works for any `Controller` (B1, B2, B3, ours).
- `scripts/run_closed_loop.py --controller rule|milp|ga|veritwin --days N --weather openmeteo|synthetic`.

## EXP. Experiments X1-X6 (results under `results/xN/` + `results/SUMMARY.md`)

Shared: fixed seeds, the same days for every method, mean and 95 % CI (t-distribution), JSON + CSV
+ PNG for every table and figure, a `README.md` per experiment saying exactly what was run.
- X1 repair efficiency: on >= 40 scenario days x several start steps, the same N candidates go
  through ours (qp and inpaint), B4 rejection, B5 full regeneration, B6 global projection; report
  feasible yield, step_evals and wall time per feasible plan, plan cost, setpoint smoothness.
- X2 energy and cost: closed loop over >= 30 days (60 if runtime allows) for B1, B2 (perfect
  information, day-ahead), B3 GA and ours; kWh/unit, cost, peak, CO2, plant-side violations.
- X3 faults and drift: chiller fouling ramp, machine breakdown and PV forecast error injected;
  ours with vs without recalibration; violations, recovery time, twin CV(RMSE)/NMBE over time.
- X4 security: tampered setpoint, replayed old plan, revoked plan, swapped model hash, forged
  report, wrong signer; detection rate and false-block rate on normal runs.
- X5 overhead: commit latency, gate check time, attestation time, gas and bytes per day on the
  in-process chain and on the 4-node Besu QBFT network.
- X6 ablations: attribution randomised, suffix reuse off, recalibration off, report check off.

## UI. Dashboard (M16)

`streamlit run dashboard/app.py` with pages: Overview (latest run KPIs), Plan vs actual (predicted
band vs measured), Approvals (pending bundles; approve signs with a dev key), Ledger audit (pick
any committed plan, re-verify root, proofs and artifact hashes offline from the exported log and
artifact store), Experiments (tables and figures from `results/`).
