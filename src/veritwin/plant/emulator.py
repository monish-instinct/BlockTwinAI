"""Python plant emulator: the 'real' plant behind ``veritwin.interfaces.PlantBackend`` (contract F).

``PythonPlant(spec)`` couples the module-A physics (chiller plant, stratified tank, battery), the
module-B production line and fault injector, and the realised day context (``day.actual``). One
call to :meth:`PythonPlant.step` applies one 15-minute setpoint row and integrates the plant in
``spec.time.emulator_substep_seconds`` (60 s) substeps.

Per step (setpoint ``u`` in ``veritwin.schema.ACTIONS`` order):

1. Setpoints are clipped to their hardware ranges (``q_ch_kw`` to ``[0, count * capacity]``,
   ``t_chws_c`` to ``[t_chws_min, t_chws_max]``, ``p_bat_kw`` to ``+/- p_max``, run fractions to
   ``[0, 1]``). A non-finite or wrongly shaped setpoint raises ``ValueError``.
2. Faults active at the step (``FaultInjector`` over ``day.faults``, day-local steps): chiller
   fouling per chiller, ``machine_breakdown`` (machine forced down), ``pv_derate``.
3. Production line (module B, SimPy, 1-minute resolution): allowed-hours interlock, breakdowns,
   run minutes ``round(15 r)``. Its per-minute power and heat profiles are mapped onto substeps.
4. Every substep (dt = 60 s), with weather, PV, base load and space cooling of row ``t`` of
   ``day.actual`` held over the step:

   - cooling load ``q_load = space_cooling + sum(machine heat to chilled water)`` [kW_th];
   - local chiller command: the step's ``q_ch`` command, *unloaded* to ``q_load + what the tank
     can still absorb`` (dry run ``StratifiedTank.max_charge_kw``) so the chillers never make
     cooling that has nowhere to go; the ``ChillerPlant`` (module A) then applies its ramp band,
     staging with min-on / min-off timers and capacity, with wet bulb from ``day.actual``;
   - cooling balance: chillers serve the load first; their surplus charges the tank (supply water
     at the chiller setpoint enters the cold end), a deficit discharges it (loop return water
     enters the warm end). What the tank cannot deliver is *unmet cooling*; chiller output that
     neither the load nor the tank can take (only when the chiller ramp band forbids unloading
     further) is *spilled* through the decoupler bypass and reported in :class:`StepInfo`;
   - chilled-water temperatures: the load sees the flow-weighted mix of chiller supply (at the
     applied setpoint, flow from the design return ``t_discharged_c``) and tank outlet water.
     The load-side pumps hold the design return ``t_discharged_c`` while the load is served.
     Unmet cooling ``q_unmet`` raises supply and return alike by
     ``q_unmet / q_load * (t_discharged_c - t_mix)`` (no cooling at all gives supply =
     ``t_discharged_c``). ``q_unmet`` follows the tank's energy (SOC) accounting, as the twin
     does: a nearly empty tank still serves the load with outlet water from its thermocline,
     so the supply can exceed ``t_chws_max_c`` while ``q_unmet == 0``. Such supply-temperature
     excursions are reported in :class:`StepInfo` (``t_sup_max_c``, ``t_chws_excess_kh`` =
     K*h above ``t_chws_max_c``, ``q_warm_kw`` = load served with too-warm water) and must be
     counted as plant-side violations next to ``q_unmet``;
   - electric balance (kW): ``load = base + machines + chiller compressors + aux``. A battery
     discharge is limited to ``max(load - pv_avail, 0)`` (zero-export interlock, PV first),
     PV used ``= min(pv_avail, load + p_bat)`` (surplus curtailed, no export) and
     ``p_grid = load + p_bat - pv_used >= 0``. ``pv_avail`` is ``day.actual.pv_avail_kw`` times
     the ``pv_derate`` factor. The grid import limit is not enforced by the plant (it is a plan
     constraint); breaching it shows up in the telemetry.
5. Step means (powers, heat rates, temperatures) and end-of-step states (SOCs, tank layers,
   chiller on flags, machine states, cumulative units) form the true :class:`Measurement`;
   ``applied`` holds what the local controllers actually did: mean delivered chiller output,
   the clipped supply setpoint, mean applied battery power and the realised run fractions.
6. Sensor pipeline (Amendment 5): true record (``veritwin.data.telemetry`` tags) ->
   ``FaultInjector.add_sensor_noise`` -> ``FaultInjector.apply_to_measurement`` (once per step,
   in step order). ``applied_*`` tags never get noise. The noise-free measurement stays
   available as :attr:`PythonPlant.truth`, diagnostics as :attr:`PythonPlant.info`.

Timestamps: the measurement of step ``t`` is stamped at the *end* of the step,
``day.actual.index[t] + step``; the reset measurement (``t = -1``) at the day's 00:00.

Multi-day runs (Amendment 4): ``reset(day, seed, carry=True)`` keeps the tank layers, battery
SOC, chiller on/off timers and ramp reference, fault memory (``FaultInjector.carry_over``) and the
production line's machine condition (unfinished repairs, failure clocks); only the daily unit
counters restart. Its ``t = -1`` measurement is the previous step's reported measurement (the
same instant, 00:00) with the unit counters at zero. ``carry=False`` (or the first reset) starts
fresh from the spec initial values (tank and battery at ``soc_initial``, chillers off).

Randomness: ``seed`` feeds a ``SeedSequence`` split into the production-line seed and the
sensor-noise generator; same seed and setpoints give identical telemetry. On a carried reset the
production line keeps its own random streams (its history continues) and only the sensor noise
is re-seeded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from veritwin.data.telemetry import measurement_to_record, record_to_measurement
from veritwin.plant.battery import BatteryModel
from veritwin.plant.chiller import ChillerPlant
from veritwin.plant.faults import FaultCarry, FaultInjector
from veritwin.plant.production import ProductionLine
from veritwin.plant.storage import CP_WATER_KJ_PER_KG_K, StratifiedTank
from veritwin.schema import (
    CONTEXT,
    D_U,
    MACHINE_IDS,
    RUN_ACTIONS,
    A,
    C,
    DayContext,
    Measurement,
    X,
)
from veritwin.spec import PlantSpec

_MIN_DT_LOOP_K = 1.0  # K; floor on the loop temperature difference used for flow estimates
_T_SUP_TOL_K = 1e-6   # K; supply above t_chws_max_c by more than this counts as an excursion


@dataclass(frozen=True)
class StepInfo:
    """Noise-free diagnostics of one step that :class:`Measurement` has no field for."""

    t: int
    q_ch_cmd_kw: float             # chiller command after range clipping, kW_th
    q_ch_target_kw: float          # mean chiller-plant target after unloading and ramp, kW_th
    q_ch_shortfall_kw: float       # mean target not delivered (staging timers, capacity), kW_th
    q_spill_kw: float              # mean chiller output bypassed (neither load nor tank), kW_th
    q_standby_kw: float            # mean tank standby heat gain, kW_th
    pv_avail_kw: float             # available PV after pv_derate faults, kW
    pv_factor: float               # pv_derate multiplier, -
    fouling: tuple[float, ...]     # fouling fraction per chiller, -
    p_bat_cmd_kw: float            # battery command after range clipping, kW
    p_bat_export_limited: bool     # the zero-export interlock cut the battery discharge
    run_cmd: tuple[float, ...]     # run-fraction commands after range clipping
    forced_down: tuple[bool, ...]  # machine_breakdown faults active
    cop: float                     # q_ch / compressor power over the step (nan when off)
    t_cws_in_c: float              # condenser water in = wet bulb + approach, degC
    t_sup_max_c: float = math.nan  # highest substep supply temperature at the load, degC
    t_chws_excess_kh: float = 0.0  # time integral of max(t_sup - t_chws_max_c, 0), K*h
    q_warm_kw: float = 0.0         # mean load served with supply above t_chws_max_c, kW_th

    @property
    def t_chws_excursion(self) -> bool:
        """The load received supply water warmer than ``spec.chillers.t_chws_max_c``."""
        return self.t_chws_excess_kh > 0.0


def _to_substeps(profile: np.ndarray, n_sub: int) -> np.ndarray:
    """Re-bin a piecewise-constant per-minute profile [k, M] into ``n_sub`` equal bins (means)."""
    m = profile.shape[1]
    if m == n_sub:
        return profile
    cum = np.concatenate([np.zeros((profile.shape[0], 1)), np.cumsum(profile, axis=1)], axis=1)
    src = np.linspace(0.0, 1.0, m + 1)
    dst = np.linspace(0.0, 1.0, n_sub + 1)
    cum_dst = np.stack([np.interp(dst, src, c) for c in cum]) / m
    return np.diff(cum_dst, axis=1) * n_sub


class PythonPlant:
    """Emulated reference plant implementing ``PlantBackend`` (see the module docstring).

    Args:
        spec: plant specification.
        sensor_noise: add ``spec.faults.sensor_noise`` to the reported measurements (sensor
            faults from ``day.faults`` are applied either way).
    """

    def __init__(self, spec: PlantSpec, *, sensor_noise: bool = True) -> None:
        self.spec = spec
        self.sensor_noise = bool(sensor_noise)
        self.step_s = spec.time.step_minutes * 60.0
        self.sub_s = float(spec.time.emulator_substep_seconds)
        self.n_sub = spec.time.substeps
        if self.n_sub < 1 or abs(self.n_sub * self.sub_s - self.step_s) > 1e-9:
            raise ValueError("emulator_substep_seconds must divide the step length")
        self._day: DayContext | None = None
        self._ctx = np.zeros((0, len(CONTEXT)))
        self._t = 0
        self._peak = 0.0
        self._peak_meas = 0.0
        self._t_return = spec.storage.t_discharged_c
        self._tank: StratifiedTank | None = None
        self._battery: BatteryModel | None = None
        self._chillers: ChillerPlant | None = None
        self._line: ProductionLine | None = None
        self._faults: FaultInjector | None = None
        self._fault_carry: FaultCarry | None = None
        self._rng = np.random.default_rng(0)
        self._truth: Measurement | None = None
        self._last: Measurement | None = None
        self._info: StepInfo | None = None

    # ---- read-only views ----------------------------------------------------------------------
    @property
    def t(self) -> int:
        """Index of the next step to execute (0 after reset)."""
        return self._t

    @property
    def day(self) -> DayContext | None:
        return self._day

    @property
    def truth(self) -> Measurement | None:
        """Noise- and sensor-fault-free measurement of the last step (or of the reset)."""
        return self._truth

    @property
    def last(self) -> Measurement | None:
        """Last reported (noisy, possibly faulty) measurement."""
        return self._last

    @property
    def info(self) -> StepInfo | None:
        """Diagnostics of the last step (None right after a reset)."""
        return self._info

    @property
    def peak_grid_kw(self) -> float:
        """Highest true 15-minute mean grid import since 00:00 of the current day, kW."""
        return self._peak

    @property
    def tank(self) -> StratifiedTank:
        assert self._tank is not None, "call reset() first"
        return self._tank

    @property
    def battery(self) -> BatteryModel:
        assert self._battery is not None, "call reset() first"
        return self._battery

    @property
    def chillers(self) -> ChillerPlant:
        assert self._chillers is not None, "call reset() first"
        return self._chillers

    @property
    def line(self) -> ProductionLine:
        assert self._line is not None, "call reset() first"
        return self._line

    @property
    def faults(self) -> FaultInjector:
        assert self._faults is not None, "call reset() first"
        return self._faults

    def state_vector(self, measured: bool = True) -> np.ndarray:
        """Twin state x [D_X] from the last measurement, with the day's running grid peak.

        ``measured=True`` uses the reported measurement and the peak of the reported grid
        power (what a controller can know); ``False`` the true values.
        """
        m = self._last if measured else self._truth
        if m is None:
            raise RuntimeError("call reset() first")
        x = m.state_vector()
        x[X["peak_grid_kw"]] = self._peak_meas if measured else self._peak
        return x

    # ---- reset ---------------------------------------------------------------------------------
    def reset(
        self,
        day: DayContext,
        seed: int = 0,
        *,
        carry: bool = False,
        tes_soc: float | None = None,
        bat_soc: float | None = None,
    ) -> Measurement:
        """Start ``day`` at 00:00 and return the measurement of the initial state (t = -1).

        Args:
            day: the day to run; the plant uses ``day.actual``, ``day.allowed_steps`` and
                ``day.faults`` (day-local steps).
            seed: seed for the production line (fresh start) and the sensor noise.
            carry: keep the physical state of the previous day (Amendment 4); ignored on the
                first reset.
            tes_soc, bat_soc: optional overrides of the tank / battery SOC after the reset
                (the tank gets a fresh stratified profile, see ``StratifiedTank.set_soc``).
        """
        spec = self.spec
        missing = [c for c in CONTEXT if c not in day.actual.columns]
        if missing:
            raise ValueError(f"day.actual lacks context columns {missing}")
        ctx = day.context_array("actual")
        if ctx.shape[0] < 1 or not np.all(np.isfinite(ctx)):
            raise ValueError("day.actual must have at least one row and no NaNs")
        line_ss, noise_ss = np.random.SeedSequence(int(seed)).spawn(2)
        self._rng = np.random.default_rng(noise_ss)
        keep = carry and self._day is not None and self._tank is not None
        prev = self._last
        if keep:
            if self._t > 0:
                self._fault_carry = self.faults.carry_over(self._t)
            self.line.start_day(day)
        else:
            self._fault_carry = None
            self._tank = StratifiedTank(spec.storage, gain_substep_s=self.sub_s)
            self._battery = BatteryModel(spec.battery)
            self._chillers = ChillerPlant(spec)
            line_seed = int(line_ss.generate_state(1, dtype=np.uint32)[0])
            self._line = ProductionLine(spec, day, seed=line_seed)
            self._t_return = spec.storage.t_discharged_c
        self._faults = FaultInjector(day.faults, spec, self._rng, carry=self._fault_carry)
        if tes_soc is not None:
            self.tank.set_soc(float(tes_soc))
        if bat_soc is not None:
            self.battery.set_soc(float(bat_soc))
        self._day = day
        self._ctx = ctx
        self._t = 0
        self._peak = 0.0
        self._peak_meas = 0.0
        self._info = None

        stamp = pd.Timestamp(day.actual.index[0])
        zeros = (0.0,) * len(MACHINE_IDS)
        if keep and prev is not None and self._truth is not None and tes_soc is None \
                and bat_soc is None:
            # same instant as the previous step's end: re-label it, daily counters restart
            state = tuple(self.line.state)
            self._truth = replace(self._truth, t=-1, timestamp=stamp, units_produced=zeros,
                                  machine_state=state)
            self._last = replace(prev, t=-1, timestamp=stamp, units_produced=zeros,
                                 machine_state=state, quality=dict(prev.quality))
            return self._last
        truth = self._snapshot(stamp)
        self._truth = truth
        self._last = self._report(truth, -1)
        return self._last

    def _snapshot(self, stamp: pd.Timestamp) -> Measurement:
        """True measurement of the current state with all flows zero (used at reset)."""
        spec = self.spec
        row = self._ctx[0]
        temps = self.tank.temps_c
        n_ch = spec.chillers.count
        applied = np.zeros(D_U)
        applied[A["t_chws_c"]] = float(np.clip(spec.chillers.ref_t_chws_c,
                                               spec.chillers.t_chws_min_c,
                                               spec.chillers.t_chws_max_c))
        return Measurement(
            t=-1,
            timestamp=stamp,
            applied=applied,
            p_grid_kw=0.0,
            p_chillers_kw=(0.0,) * n_ch,
            p_aux_kw=0.0,
            chillers_on=tuple(int(v) for v in self.chillers.on),
            q_ch_kw=0.0,
            t_chws_c=float(temps[0]),
            t_chwr_c=float(temps[-1]),
            q_load_kw=0.0,
            q_unmet_kw=0.0,
            q_tes_kw=0.0,
            tes_soc=self.tank.soc(),
            tes_node_temps_c=tuple(float(v) for v in temps),
            p_bat_kw=0.0,
            bat_soc=self.battery.soc,
            p_pv_kw=0.0,
            p_pv_curtailed_kw=0.0,
            p_machines_kw=(0.0, 0.0, 0.0),
            units_produced=(0.0, 0.0, 0.0),
            machine_state=tuple(self.line.state),  # type: ignore[arg-type]
            p_base_kw=0.0,
            t_out_c=float(row[C["t_out_c"]]),
            rh_pct=float(row[C["rh_pct"]]),
            t_wb_c=float(row[C["t_wb_c"]]),
            ghi_wm2=float(row[C["ghi_wm2"]]),
        )

    def _report(self, truth: Measurement, step: int) -> Measurement:
        """Sensor pipeline (Amendment 5): record -> noise -> sensor faults -> Measurement."""
        record: dict[str, Any] = measurement_to_record(truth)
        if self.sensor_noise:
            record = self.faults.add_sensor_noise(record, self._rng)
        record = self.faults.apply_to_measurement(record, step)
        return record_to_measurement(record)

    # ---- step ----------------------------------------------------------------------------------
    def _clip_setpoint(self, setpoint: np.ndarray) -> np.ndarray:
        u = np.asarray(setpoint, dtype=np.float64).reshape(-1)
        if u.shape != (D_U,):
            raise ValueError(f"setpoint must have shape ({D_U},), got {u.shape}")
        if not np.all(np.isfinite(u)):
            raise ValueError(f"setpoint must be finite, got {u}")
        ch, bat = self.spec.chillers, self.spec.battery
        u = u.copy()
        u[A["q_ch_kw"]] = min(max(u[A["q_ch_kw"]], 0.0), ch.total_capacity_kw_th)
        u[A["t_chws_c"]] = min(max(u[A["t_chws_c"]], ch.t_chws_min_c), ch.t_chws_max_c)
        u[A["p_bat_kw"]] = min(max(u[A["p_bat_kw"]], -bat.p_max_kw), bat.p_max_kw)
        for name in RUN_ACTIONS:
            u[A[name]] = min(max(u[A[name]], 0.0), 1.0)
        return u

    def step(self, setpoint: np.ndarray) -> Measurement:
        """Apply one setpoint row [D_U] for one step and return the end-of-step measurement."""
        if self._day is None:
            raise RuntimeError("call reset() first")
        t = self._t
        if t >= self._ctx.shape[0]:
            raise RuntimeError("the day is over; call reset(next_day, carry=True)")
        spec = self.spec
        st = spec.storage
        u = self._clip_setpoint(setpoint)
        row = self._ctx[t]
        t_out, t_wb = float(row[C["t_out_c"]]), float(row[C["t_wb_c"]])
        base = float(row[C["base_load_kw"]])
        space = float(row[C["space_cooling_kw"]])

        inj = self.faults
        fouling = tuple(float(f) for f in inj.foulings(t))
        pv_factor = inj.pv_factor(t)
        pv_av = max(float(row[C["pv_avail_kw"]]), 0.0) * pv_factor
        forced = tuple(bool(inj.machine_forced_down(mid, t)) for mid in MACHINE_IDS)

        run_cmd = np.array([u[A[n]] for n in RUN_ACTIONS])
        res = self.line.advance(run_cmd, forced_down=list(forced))
        p_mach = _to_substeps(res.p_kw_minute, self.n_sub)
        heat = _to_substeps(res.heat_kw_th_minute, self.n_sub)

        q_cmd, t_set, p_bat_cmd = u[A["q_ch_kw"]], u[A["t_chws_c"]], u[A["p_bat_kw"]]
        tank, bat, plant = self.tank, self.battery, self.chillers
        n_ch = spec.chillers.count
        cp = CP_WATER_KJ_PER_KG_K
        dt_h = self.sub_s / 3600.0
        acc = dict.fromkeys(
            ("q_load", "q_ch", "q_tes", "q_unmet", "q_spill", "q_standby", "q_target",
             "q_short", "aux", "p_bat", "pv_used", "pv_curt", "grid", "t_sup", "t_ret",
             "excess_kh", "q_warm"), 0.0)
        t_max = spec.chillers.t_chws_max_c
        t_sup_max = -math.inf
        p_ch_acc = np.zeros(n_ch)
        export_limited = False
        cs = None
        for k in range(self.n_sub):
            q_load = space + float(heat[:, k].sum())
            q_local = q_cmd
            if q_cmd > q_load:  # unload: never make cooling that has nowhere to go
                room = tank.max_charge_kw(t_set, dt_s=self.sub_s)
                q_local = min(q_cmd, q_load + room)
            cs = plant.step(q_local, t_set, t_wb, dt_s=self.sub_s, fouling=fouling)
            q_ch = cs.q_delivered_kw
            q_net = q_ch - q_load
            r = tank.step(q_net, cs.t_chws_c, self._t_return, t_out, self.sub_s)
            q_tes = r.q_tes_kw
            if q_net >= 0.0:
                spill, unmet = max(q_net - q_tes, 0.0), 0.0
            else:
                spill, unmet = 0.0, max(q_tes - q_net, 0.0)
            # chilled-water temperatures seen by the load
            t_mix = cs.t_chws_c
            if q_tes < 0.0 and r.m_flow_kg_s > 0.0:
                m_ch = q_ch / (cp * max(st.t_discharged_c - cs.t_chws_c, _MIN_DT_LOOP_K))
                t_mix = (m_ch * cs.t_chws_c + r.m_flow_kg_s * r.t_leave_c) / (m_ch + r.m_flow_kg_s)
            shift = unmet / max(q_load, 1e-6) * max(st.t_discharged_c - t_mix, _MIN_DT_LOOP_K)
            t_sup = t_mix + shift
            self._t_return = st.t_discharged_c + shift
            # supply-temperature excursion: load "served" by water warmer than t_chws_max_c
            # (tank outlet in or behind the thermocline); q_unmet counts only port shortfall
            t_sup_max = max(t_sup_max, t_sup)
            excess = t_sup - t_max if t_sup > t_max + _T_SUP_TOL_K else 0.0
            excess_kh = excess * dt_h
            q_warm = max(q_load - unmet, 0.0) if excess > 0.0 else 0.0
            # site electric balance
            p_ch = np.asarray(cs.p_chillers_kw, dtype=np.float64)
            load_e = base + float(p_mach[:, k].sum()) + float(p_ch.sum()) + cs.p_aux_kw
            p_b_cmd = p_bat_cmd
            if p_b_cmd < 0.0:
                room_e = max(load_e - pv_av, 0.0)
                if -p_b_cmd > room_e:
                    p_b_cmd, export_limited = -room_e, True
            p_b = bat.step(p_b_cmd, dt_h)
            pv_used = min(pv_av, max(load_e + p_b, 0.0))
            grid = load_e + p_b - pv_used
            for key, v in (("q_load", q_load), ("q_ch", q_ch), ("q_tes", q_tes),
                           ("q_unmet", unmet), ("q_spill", spill), ("q_standby", r.q_standby_kw),
                           ("q_target", cs.q_target_kw), ("q_short", cs.q_shortfall_kw),
                           ("aux", cs.p_aux_kw), ("p_bat", p_b), ("pv_used", pv_used),
                           ("pv_curt", pv_av - pv_used), ("grid", grid), ("t_sup", t_sup),
                           ("t_ret", self._t_return), ("excess_kh", excess_kh * self.n_sub),
                           ("q_warm", q_warm)):
                acc[key] += v
            p_ch_acc += p_ch
        assert cs is not None
        mean = {key: v / self.n_sub for key, v in acc.items()}
        p_ch_mean = p_ch_acc / self.n_sub
        p_comp = float(p_ch_mean.sum())

        applied = u.copy()
        applied[A["q_ch_kw"]] = mean["q_ch"]
        applied[A["t_chws_c"]] = cs.t_chws_c
        applied[A["p_bat_kw"]] = mean["p_bat"]
        for i, n in enumerate(RUN_ACTIONS):
            applied[A[n]] = float(res.run_frac_applied[i])

        stamp = pd.Timestamp(self._day.actual.index[t]) + pd.Timedelta(seconds=self.step_s)
        temps = tank.temps_c
        truth = Measurement(
            t=t,
            timestamp=stamp,
            applied=applied,
            p_grid_kw=mean["grid"],
            p_chillers_kw=tuple(float(p) for p in p_ch_mean),
            p_aux_kw=mean["aux"],
            chillers_on=tuple(int(v) for v in cs.on),
            q_ch_kw=mean["q_ch"],
            t_chws_c=mean["t_sup"],
            t_chwr_c=mean["t_ret"],
            q_load_kw=mean["q_load"],
            q_unmet_kw=mean["q_unmet"],
            q_tes_kw=mean["q_tes"],
            tes_soc=tank.soc(),
            tes_node_temps_c=tuple(float(v) for v in temps),
            p_bat_kw=mean["p_bat"],
            bat_soc=bat.soc,
            p_pv_kw=mean["pv_used"],
            p_pv_curtailed_kw=mean["pv_curt"],
            p_machines_kw=tuple(float(p) for p in res.p_kw),  # type: ignore[arg-type]
            units_produced=tuple(float(n) for n in res.units_cum),  # type: ignore[arg-type]
            machine_state=tuple(res.state),  # type: ignore[arg-type]
            p_base_kw=base,
            t_out_c=t_out,
            rh_pct=float(row[C["rh_pct"]]),
            t_wb_c=t_wb,
            ghi_wm2=float(row[C["ghi_wm2"]]),
        )
        self._info = StepInfo(
            t=t,
            q_ch_cmd_kw=float(q_cmd),
            q_ch_target_kw=mean["q_target"],
            q_ch_shortfall_kw=mean["q_short"],
            q_spill_kw=mean["q_spill"],
            q_standby_kw=mean["q_standby"],
            pv_avail_kw=pv_av,
            pv_factor=pv_factor,
            fouling=fouling,
            p_bat_cmd_kw=float(p_bat_cmd),
            p_bat_export_limited=export_limited,
            run_cmd=tuple(float(r) for r in run_cmd),
            forced_down=forced,
            cop=mean["q_ch"] / p_comp if p_comp > 0.0 else math.nan,
            t_cws_in_c=cs.t_cws_in_c,
            t_sup_max_c=float(t_sup_max),
            t_chws_excess_kh=mean["excess_kh"],
            q_warm_kw=mean["q_warm"],
        )
        self._truth = truth
        self._peak = max(self._peak, truth.p_grid_kw)
        self._last = self._report(truth, t)
        if math.isfinite(self._last.p_grid_kw):
            self._peak_meas = max(self._peak_meas, self._last.p_grid_kw)
        self._t = t + 1
        return self._last

