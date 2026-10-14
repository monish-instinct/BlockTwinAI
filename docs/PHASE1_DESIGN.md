# Phase 1 design contract: plant emulator, data acquisition (M1), digital twin (M2), context (M3)

## Amendments (12 Oct 2026, after the first build round) — these override the text below

1. **Fouling** multiplies COP by `1 - chiller_fouling_cop_loss * fouling` (compressor power is divided
   by it). A fully fouled chiller loses 15 % of its COP.
2. **Tank orientation**: array index 0 is the *cold end* (physically the bottom of a real tank).
   Read every "top (cold)" in this file and in `schema.py` as "cold end".
3. **FaultEvent steps** are day-local to the `DayContext` they are attached to and the window is
   `start_step <= k < end_step` (`end_step=None` = open-ended).
4. **Multi-day continuity**: `PythonPlant.reset(day, seed, carry=True)` keeps physical state (tank
   layers, battery SOC, chiller on/off timers, fault memory via `FaultInjector.carry_over()`,
   unfinished machine repairs) from the previous day; `carry=False` (or the first call) starts fresh
   from spec initial values.
5. **Sensor pipeline order** in the emulator, every step: build the record ->
   `FaultInjector.add_sensor_noise` -> `FaultInjector.apply_to_measurement` (once per step, in step order).
   Setpoint echo tags start with `applied_` and never get noise.
6. **Chiller curves** are extended linearly above 29.44 degC condenser water up to a 35 degC clamp;
   the twin's COP model must cover the same range (t_wb + approach up to 35 degC).
7. **Twin start from a measured state**: `TwinModel.rollout(u, x0, ctx, day, start=s, x_start=x)`
   simulates steps s..T-1 from state `x` ([D_X] or [N, D_X]) without a prefix result; outputs for
   steps < s are zero and states for steps < s repeat `x`. `prefix=` and `x_start=` are mutually
   exclusive. `x` carries production counts and `peak_grid_kw` so far, so quotas and the demand
   charge stay correct mid-day.
8. Large files: write code in several moderate edits (no single tool call writing more than about
   400 lines), so progress is saved incrementally.

This file is the contract every Phase 1 module is built against. If a module needs something
the contract does not give, say so in your final report instead of inventing a parallel
convention.

## Ground rules

- Python 3.12, managed by `uv`. Run tests with `uv run pytest <path>`; the environment is
  already synced. **Do not edit** `pyproject.toml`, `uv.lock`, `configs/reference_plant.yaml`,
  `src/veritwin/spec.py`, `src/veritwin/schema.py`, `src/veritwin/interfaces.py` or this file.
  If you need a new dependency or a contract change, report it; do not work around it.
- Edit only the files your module owns (table below). Create tests under the test path listed.
- All sizes come from `PlantSpec` (`veritwin.spec.load_spec()`); never hard-code plant numbers.
- Vector layouts (actions, states, context) come only from `veritwin.schema`.
- Units: kW electric, kW_th thermal, kWh, degC, fractions 0-1, INR, kg CO2. Time step 15 min
  (`spec.time.dt_h = 0.25`), horizon 96 steps, timestamps tz-aware `Asia/Kolkata`.
- Sign conventions are in the `veritwin.schema` docstring. Constraint margins: `g <= 0` is OK.
- Randomness only through `numpy.random.Generator` seeded from the caller; same seed, same output.
- Tests must not need the internet. Mark anything that does `@pytest.mark.network`.
- Code style: type hints, docstrings that state units, no prints in library code, ruff-clean.

## Module ownership

| Module | Owner files | Tests |
| --- | --- | --- |
| A. Plant physics | `src/veritwin/plant/chiller.py`, `storage.py`, `battery.py` | `tests/plant/test_chiller.py`, `test_storage.py`, `test_battery.py` |
| B. Production and faults | `src/veritwin/plant/production.py`, `faults.py` | `tests/plant/test_production.py`, `test_faults.py` |
| C. Context (M3) | `src/veritwin/context/tariff.py`, `weather.py`, `solar.py`, `psychro.py`, `forecasts.py`, `scenarios.py` | `tests/context/` |
| D. Data acquisition (M1) | `src/veritwin/data/telemetry.py`, `validation.py`, `opcua_bridge.py` | `tests/data/` |
| E. Digital twin (M2) | `src/veritwin/twin/params.py`, `model.py`, `constraints.py`, `versioning.py` | `tests/twin/` |
| F. Emulator and baseline (integration) | `src/veritwin/plant/emulator.py`, `src/veritwin/baselines/rule_based.py`, `scripts/simulate_day.py` | `tests/integration/` |
| G. Estimation and calibration | `src/veritwin/twin/estimator.py`, `calibrate.py`, `scripts/calibrate_twin.py`, `scripts/phase1_report.py` | `tests/twin/test_calibrate.py` |

A to E are built in parallel and must not import each other, except: E may import C's
`context.tariff` only through the arrays already in the context vector (it should not need to).
F and G come after A to E and may import everything.

## A. Plant physics

`chiller.py`
- DOE-2 / EnergyPlus `Chiller:Electric:EIR` form: `cap_ft(t_chws, t_cws)` and `eir_ft(t_chws, t_cws)`
  biquadratic, `eir_fplr(plr)` quadratic. Use a published generic water-cooled centrifugal curve
  set, cite where the coefficients come from in a comment, and renormalise so `cap_ft` and `eir_ft`
  equal 1.0 at `ref_t_chws_c`, `ref_t_cws_c` and `eir_fplr(1.0) == 1.0`.
- `ChillerUnit` computes, for one chiller: available capacity, compressor power and COP for a
  load, chilled-water supply temperature, condenser-water temperature and a fouling fraction
  (fouling divides COP by `1 - loss * fouling`). Below `min_plr` the unit cycles: it delivers the
  load but at a cycling power penalty (document the penalty you choose).
- `ChillerPlant` is the local plant controller (the PLC logic of the real plant): given a total
  cooling command it stages chillers (honouring `min_on_minutes`, `min_off_minutes` with timers
  in seconds), splits load equally among running units, limits command changes to
  `ramp_kw_th_per_step` per 15 minutes, and returns delivered cooling, per-unit power, aux power
  (`aux_kw_per_chiller_on` per running unit) and on/off flags. Condenser water in =
  wet bulb + `tower_approach_k`.
- Sanity: COP at reference conditions and full load equals `ref_cop` (within 1 %); COP rises when
  `t_chws` rises or wet bulb falls; power is monotonic in load above `min_plr`.

`storage.py`
- `StratifiedTank`: `nodes` fully-mixed layers, top = coldest. Water mass from
  `capacity_kwh_th = m * cp * (t_discharged - t_charged) / 3600`. Charging: chiller supply water
  enters the top, warm water leaves the bottom. Discharging: return water enters the bottom,
  cold water leaves the top. Upwind advection between layers, inversion mixing (a colder layer
  below a warmer one mixes), standby gain `ua_w_per_k * (t_ambient - t_layer)` split across layers.
- API: `step(q_tes_kw, t_supply_c, t_return_c, t_ambient_c, dt_s)` returns the realised flow
  heat rate (it may be limited when the tank is full or empty) and leaving temperatures;
  `soc()` = mean over layers of `clip((t_discharged - T) / (t_discharged - t_charged), 0, 1)`;
  `max_discharge_kw()` and `max_charge_kw()` given the current state and spec limits;
  `set_soc(soc)` initialises a stratified profile with a thermocline.
- Energy balance test: change in stored energy equals net charging heat plus standby gain within
  0.5 % over a day of random operation.

`battery.py`
- `BatteryModel`: power command clipped by `p_max_kw` and by SOC limits (with a linear taper over
  the last 5 % of SOC range), charge and discharge efficiencies, small self-discharge. `step(p_cmd,
  dt_h)` returns applied power; `soc` property.

## B. Production and faults

`production.py`
- SimPy model of the three machines in `spec.machines`. `ProductionLine(spec, day, seed)` with
  `advance(run_fracs: np.ndarray[3]) -> StepResult` that simulates one 15-minute step at
  1-minute resolution. A run fraction r means the machine runs for round(15 * r) minutes of the
  step, starting at the beginning of the step; otherwise it idles.
- Local interlocks: outside `allowed_hours` the run fraction is forced to 0; a machine that is
  down (broken) cannot run.
- Breakdowns: while running, time to failure is exponential with mean `mtbf_hours`; repair time
  exponential with mean `mttr_hours`. Power while running = `p_run_kw` with +/-3 % noise; idle =
  `p_idle_kw`; down = `p_idle_kw`. Units per running minute = `units_per_hour / 60` with +/-2 %
  noise. Heat to chilled water = `heat_to_chw_frac` x electric power.
- `StepResult`: mean power kW per machine, units made per machine in the step, cumulative units,
  state at step end ("run" | "idle" | "down"), mean heat to chilled water kW_th per machine.
- Reproducible for a given seed; `forced_down` hooks so faults can break a machine on demand.

`faults.py`
- `FaultInjector(events, spec, rng)` over `veritwin.schema.FaultEvent` kinds:
  `chiller_fouling` (target "chiller1"/"chiller2", magnitude = final fouling fraction reached
  linearly over the event), `machine_breakdown` (forces a machine down for the event steps),
  `sensor_bias` (adds magnitude to a measurement tag), `sensor_stuck` (holds the last value),
  `pv_derate` (multiplies PV by 1 - magnitude).
- Methods: `fouling(chiller_index, step)`, `machine_forced_down(machine_id, step)`,
  `pv_factor(step)`, `apply_to_measurement(record: dict, step) -> dict`, and
  `add_sensor_noise(record: dict, rng) -> dict` using `spec.faults.sensor_noise`.

## C. Context (M3)

`psychro.py`: wet-bulb temperature from dry bulb and RH (Stull 2011), vectorised.

`solar.py`: `pv_ac_kw(ghi_wm2, t_out_c, spec.pv)`: plane-of-array = GHI (flat array assumption,
state it), cell temperature from NOCT, temperature derate, system derate, inverter efficiency,
clipped to `capacity_kwp`.

`tariff.py`: `TariffModel(spec)`: `energy_price(timestamps) -> np.ndarray` (INR/kWh with period
multipliers, optional solar-hours multiplier), `demand_charge_per_day(peak_kw)` =
`peak_kw / power_factor * demand_inr_per_kva_month / days_per_month`, and
`day_cost(p_grid_kw: np.ndarray[T], timestamps) -> dict(energy_inr, demand_inr, total_inr)`.

`weather.py`: `fetch_openmeteo(lat, lon, start, end, cache_dir)` hourly temperature_2m,
relative_humidity_2m and shortwave_radiation from the Open-Meteo archive API, cached as parquet
under `data/weather/`, returned at 15-minute resolution in `Asia/Kolkata`.
`synthetic_weather(date, seed)` makes a Vellore-like day offline (diurnal temperature
about 24-36 degC, RH inverse to temperature, clear-sky GHI with random cloud dips).

`forecasts.py`: `make_forecast(actual: DataFrame, spec, rng)` returns the planner's view: PV with
AR(1) multiplicative error (`pv_forecast_error_std_frac`), base load and space cooling with
`load_forecast_error_std_frac`; prices, CO2 and hour are known exactly.

`scenarios.py`: `make_day(spec, date, *, weather="synthetic" | DataFrame, seed, faults=(),
forecast_noise=True) -> DayContext` filling every CONTEXT column (space cooling from
`spec.space_cooling` and outdoor temperature; base load from `spec.base_load` with noise in the
actual frame only), quotas, `deadline_step = spec.time.step_of_hour(deadline_hour)` (the quota
must be met in the state after step deadline_step - 1), and `allowed_steps` masks.
`make_days(spec, start_date, n_days, seed, weather=...)` for multi-day runs.

## D. Data acquisition (M1)

`telemetry.py`: a flat tag list derived from `Measurement` (tuples expanded as `p_chiller1_kw`,
`p_chiller2_kw`, `units_m1`, ..., `tes_node01_c`, ...), `measurement_to_record`,
`record_to_measurement` (inverse), `TelemetryStore` (append, `to_frame()`, parquet save/load).

`validation.py`: `align_to_grid(df, step_minutes)` (snap timestamps, flag gaps and duplicates);
`validate(df, spec) -> (clean_df, quality_df)` with per-tag physical range checks derived from
the spec, rate-of-change checks, stuck-sensor detection (same value for 4 or more steps where the
signal normally moves), and gap filling by interpolation flagged "suspect". Quality values:
"good", "suspect", "bad".

`opcua_bridge.py` (asyncua): `PlantOpcUaServer(plant: PlantBackend, endpoint)` exposing
`Plant/Measurements/<tag>` (read-only), `Plant/Setpoints/<action>` (writable) and a `Step` method
that applies the current setpoints for one step and refreshes measurements; and
`OpcUaPlantClient(endpoint)` with async `read_measurement()`, `write_setpoints(u)`, `step()`.
Tests use a fake in-memory `PlantBackend` (do not import the emulator) on a free localhost port.

## E. Digital twin (M2)

`params.py`: `TwinParams` dataclass of named floats with `from_spec(spec)` nominal values:
`tes_capacity_kwh`, `tes_gain_kw` (standby gain), COP model coefficients, `aux_kw_per_on`,
`bat_eff_ch`, `bat_eff_dis`, per-machine `p_run`, `p_idle`, `heat_frac`, `rate`, `pv_scale`,
`base_load_bias_kw`, `space_cooling_scale`. JSON round trip.

`model.py`: `TwinModel(spec, params, dtype=torch.float64)`, a `torch.nn.Module` whose calibratable
parameters are `nn.Parameter`s (positive ones in log space).
`rollout(u, x0, ctx, day, *, start=0, prefix=None) -> RolloutResult`:
- `u`: [N, T, D_U]; `x0`: [D_X] or [N, D_X]; `ctx`: [T, D_C]; `day`: `DayContext` for quotas,
  deadlines and allowed masks.
- One step (dt = 0.25 h): machine power `p_idle + (p_run - p_idle) * run`, units
  `rate * run * dt`, heat `heat_frac * power`; cooling load = space cooling x scale + machine heat;
  `q_tes = q_ch - load`; tank SOC update with standby gain; if the tank would go below empty the
  shortfall is unmet cooling, above full it is spilled cooling; chiller electric power from a
  differentiable COP model of `t_chws`, wet bulb (condenser) and part-load ratio, plus aux power
  per running chiller (running count may use a straight-through ceil); battery with efficiencies;
  PV used = min(available x scale, site load); grid import = site load - PV used (no export);
  energy cost = grid kWh x price; CO2 = grid kWh x factor; `peak_grid_kw` = running max.
- `RolloutResult`: `states` [N, T+1, D_X], `outputs` dict of [N, T] tensors (at least
  `p_grid_kw`, `p_chiller_kw`, `p_aux_kw`, `q_load_kw`, `q_tes_kw`, `q_unmet_kw`, `q_spill_kw`,
  `pv_used_kw`, `cost_inr`, `co2_kg`), `margins` [N, T, K], `constraint_names`, `energy_cost` [N],
  `demand_cost` [N], `total_cost` [N], and `step_evals` (N x number of steps simulated).
- Suffix re-simulation: with `start=s` and `prefix=<earlier RolloutResult>`, only steps s..T-1
  are simulated from `prefix.states[:, s]`, and prefix outputs are reused for steps < s. Must
  match a full rollout exactly when `u[:, :s]` is unchanged. `step_evals` counts only simulated
  steps. This is feature F2 of the invention; it has to be exact and tested.
- Everything differentiable with respect to `u` (and parameters) except at clamps; no in-place
  ops that break autograd.

`constraints.py`: `ConstraintSet.from_spec(spec, day)`; each constraint has `name`, `kind`
("step" | "terminal"), `scale` (normalises margins so 1.0 is one meaningful unit of violation)
and a function of (states, outputs, u, ctx) returning margins [N, T]. Required constraints:
`tes_soc_min`, `tes_soc_max`, `bat_soc_min`, `bat_soc_max`, `cooling_unmet`, `chiller_capacity`,
`chiller_min_plr` (positive only inside the forbidden band 0 < q < min_plr x one unit's capacity),
`chiller_ramp`, `t_chws_bounds`, `bat_power_limit`, `grid_import_limit`
(`p_grid_kw <= spec.grid.import_limit_kw`), `run_bounds`, `machine_window`, `production_quota`
(terminal; margin placed at step `deadline_step - 1`, zero elsewhere).
`constraint_report(margins, names) -> dict` (JSON-serialisable): per constraint the max margin,
first violating step, number of violating steps; plus overall `feasible`.

`versioning.py`: `twin_version(params, code_version) -> str` (SHA-256 of canonical JSON, rounded
floats), `save_params(params, path)`, `load_params(path)`.

Acceptance tests for E:
1. A plan that over-discharges the tank produces `tes_soc_min > 0` at some t*, and the gradient
   of that margin with respect to `q_ch_kw` is non-zero for some steps before t* and exactly zero
   for steps after t* (causality; this is what attribution in Phase 3 relies on).
2. Suffix rollout equals full rollout to 1e-10 (float64) when the prefix actions are unchanged,
   and `step_evals` drops accordingly.
3. N = 64, T = 96 rollout plus backward runs in under 1 s on CPU.
4. `total_cost` equals the sum of `cost_inr` plus the demand charge.
5. Each required constraint fires on a hand-made violating plan and stays <= 0 on a feasible one.

## F. Emulator and baseline (after A to E)

`plant/emulator.py`: `PythonPlant(spec)` implementing `PlantBackend` with 60-second substeps:
production line (B), chiller plant (A) with wet bulb from the actual context, tank (A), battery
(A), actual PV with faults and curtailment, base load and space cooling from `day.actual`, fault
injection and sensor noise (B), and the cooling balance (load served by chillers first, then the
tank; any shortfall is unmet cooling and raises the delivered supply temperature). Returns
`Measurement` with `applied` showing what the local controllers actually did.

`baselines/rule_based.py`: `RuleBasedController(spec)` implementing `Controller`: today's
practice. Charge the tank during the night-rebate hours, discharge during peak hours, follow the
load otherwise; battery charges from surplus PV and discharges in evening peak; machines run as
early as allowed until each quota is met with a 5 % margin.

`scripts/simulate_day.py`: run the rule-based controller on the emulator for N days (synthetic
or Open-Meteo weather), save telemetry parquet, a daily summary (kWh, cost, peak kW, CO2,
production, constraint violations) and plots under `runs/<name>/`.

## G. Estimation and calibration (after F)

`twin/estimator.py`: state estimate x_t for the twin from a validated measurement (tank SOC,
battery SOC, production counters, previous chiller output, running peak).

`twin/calibrate.py`: build a dataset by running the emulator with the rule-based controller plus
random perturbations for several days; fit `TwinParams` by minimising multi-step prediction
error (re-synchronising the state every k steps) of grid power, chiller power, tank SOC and
battery SOC; evaluate on held-out days with ASHRAE Guideline 14 hourly metrics (CV(RMSE) <= 30 %,
NMBE within +/-10 %) for grid and chiller power, plus SOC mean absolute error.

`scripts/calibrate_twin.py` writes `params/twin_params_v1.json` with its twin-version hash and a
metrics report; `scripts/phase1_report.py` writes plant-vs-twin figures to `runs/phase1_report/`.
