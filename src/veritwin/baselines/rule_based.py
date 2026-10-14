"""Rule-based controllers: the enhanced rule-based safe schedule and a plain time-of-day one.

Two ``veritwin.interfaces.Controller`` implementations live here:

- ``TimeOfDayController``: plain "today's practice" (fixed time-of-day schedule). It knows
  only the tariff hours, the spec limits, the day-ahead load profile in ``day.frame`` and the
  measured SOCs; it has no chiller-curve model, no forecast-error model, no SOC band and no
  peak shaving. This is the honest status-quo baseline.
- ``RuleBasedController``: an *enhanced* rule-based controller (forecast-driven heuristic). Its
  chiller model is, by default, the manufacturer-style *nameplate* model: the published ASHRAE
  90.1 App. G centrifugal curves at the spec's rated capacity and COP, with no fouling and no
  calibration (``ChillerUnit(spec.chillers)``; the twin's uncalibrated prior uses the same
  curves). It does not see the emulator's faults (fouling, PV derate, breakdowns). Pass
  ``chiller_model=`` (anything with ``available_capacity_kw`` / ``compressor_power_kw``) to use
  a calibrated model instead, e.g. one built from the twin's ``TwinParams``. It also uses the
  declared forecast-error statistic ``spec.faults.load_forecast_error_std_frac`` for a
  chance-constrained SOC band, predictive SOC guards and grid-cap peak shaving. It is the
  system's fallback safe schedule. The Phase 1 contract text calls ``RuleBasedController``
  "today's practice" (B1); this implementation is more than that, so experiments must label it
  "enhanced rule-based" (``config()["role"]``) and report ``TimeOfDayController`` as plain
  practice (``PRACTICE_BASELINE`` in ``veritwin.baselines``).

Both use ``machine_schedule`` for production.

``RuleBasedController(spec).plan(day, x0, start_step)`` returns setpoints [T - start_step, D_U]
for the rest of the day from the planner's view ``day.frame`` and the measured state ``x0``
(``veritwin.schema.STATES``). The rules:

- Machines run as early as allowed (``day.allowed_steps``, before ``day.deadline_step``) at full
  rate until ``quota * (1 + quota_margin) - x0[prod]`` units are planned (default margin 5 %).
  The last run fraction is rounded up to whole minutes, which is how the line applies it.
- Chilled-water tank, by tariff period (``TariffModel`` multipliers on the step hour):

  * night rebate (multiplier < 1): charge. Chillers run at ``load + rate`` with the rate that
    reaches ``tes_target`` (``soc_max - tes_margin``) by the end of the rebate window, supply
    setpoint ``t_charged_c`` so the tank fills completely;
  * peak (multiplier > 1): discharge. The tank energy above ``tes_floor`` (``soc_min +
    tes_margin``) is shared over all peak steps left before the next rebate window (morning and
    evening peak) in proportion to their cooling load; the chillers make the rest;
  * otherwise follow the load (plus the standby gain, so the tank holds its charge).

  Outside charging the supply setpoint is ``ref_t_chws_c``.
- Battery: charges from forecast PV surplus (up to ``bat_ceiling``) and, as sites on a TOD
  tariff do, from the grid in the night-rebate hours: the energy missing to ``bat_ceiling`` is
  spread over the steps left in the current rebate window, within ``p_max_kw`` and below
  ``charge_grid_use`` x ``spec.grid.import_limit_kw`` of forecast grid import (so night charging
  does not set the day's demand peak). It discharges in the evening peak (peak steps after
  noon), spreading the energy above ``bat_floor`` evenly and never beyond the forecast net site
  load (no export). The battery so cycles once a day (charge 22-05 h, discharge 18-22 h).
  ``grid_charge=False`` restores PV-surplus-only charging.

Safety layer (this plan is also the fallback "safe schedule", so it must stay feasible from any
reasonable mid-day state, also when executed open loop against forecast errors): the plan
tracks the nominal tank SOC and a band of +/- ``band_k`` standard deviations of the SOC error
that the space-cooling forecast error causes when the chiller commands are fixed. The error is
modelled like ``context.forecasts``: AR(1) with coefficient ``load_error_phi`` and stationary
std ``spec.faults.load_forecast_error_std_frac`` x forecast, so the variance of the summed error
after n steps is ``V_n = V_{n-1} + 2 s_n c_n - s_n^2`` with ``c_n = phi c_{n-1} + s_n``. The
band depends only on the forecast. Rules that empty the tank (discharge budget, lower guard) use
the lower edge of the band, rules that fill it (charge target, upper guard) the upper edge. Every
step the chiller command is kept inside the ramp band
(``ramp_use`` x ``ramp_kw_th_per_step`` from the previous command), below ``cap_use`` x the
available capacity at the forecast wet bulb, outside the minimum-part-load band (0 or at least
``plr_margin`` x ``min_plr`` x one unit's available capacity), inside the tank's port rate limits
(``rate_use`` x the spec limits) and inside SOC guards ``soc_min + tes_guard`` ..
``soc_max - tes_guard`` predicted with a linear energy model of the tank (capacity, standby gain
``ua * (t_out - T_mean)``). If the forecast grid import exceeds ``grid_use`` x
``spec.grid.import_limit_kw``, the battery discharges first, then the chillers unload onto the
tank (within the same limits).

Units: kW, kW_th, kWh, degC, fractions. ``last_prediction`` holds the controller's own forecast
of the plan (tank and battery SOC after each step, cooling load, grid import, mode).
"""

from __future__ import annotations

import math
from typing import Protocol

import numpy as np

from veritwin.context.scenarios import allowed_steps_mask
from veritwin.context.tariff import TariffModel
from veritwin.plant.chiller import ChillerUnit
from veritwin.schema import (
    D_U,
    D_X,
    MACHINE_IDS,
    PROD_STATES,
    RUN_ACTIONS,
    A,
    C,
    DayContext,
    X,
)
from veritwin.spec import PlantSpec

MODE_FOLLOW, MODE_CHARGE, MODE_PEAK = 0, 1, 2


class ChillerModel(Protocol):
    """Per-unit chiller performance the enhanced controller plans with (kW_th, kW, degC)."""

    def available_capacity_kw(self, t_chws_c: float, t_cws_c: float) -> float: ...

    def compressor_power_kw(self, q_kw_th: float, t_chws_c: float, t_cws_c: float) -> float: ...


def machine_schedule(spec: PlantSpec, day: DayContext, x0: np.ndarray, start_step: int = 0,
                     quota_margin: float = 0.05) -> np.ndarray:
    """Run fractions [T, 3] (zero before ``start_step``): each machine runs at full rate as
    early as allowed (``day.allowed_steps``, before ``day.deadline_step``) until
    ``quota * (1 + quota_margin) - x0[prod]`` units are planned; the last run fraction is
    rounded up to whole minutes."""
    n = len(day.frame)
    hours = day.frame["hour"].to_numpy(dtype=np.float64)
    run = np.zeros((n, len(MACHINE_IDS)))
    sm = spec.time.step_minutes
    dt_h = spec.time.dt_h
    for i, m in enumerate(spec.machines):
        quota = float(day.quotas.get(m.id, m.daily_quota_units))
        left = quota * (1.0 + quota_margin) - float(x0[X[PROD_STATES[i]]])
        allowed = day.allowed_steps.get(m.id)
        if allowed is None:
            allowed = allowed_steps_mask(hours, m.allowed_hours)
        deadline = int(day.deadline_step.get(m.id, spec.time.step_of_hour(m.deadline_hour)))
        per_step = m.units_per_hour * dt_h  # units per step at full rate
        for t in range(start_step, min(deadline, n)):
            if left <= 1e-9:
                break
            if not allowed[t]:
                continue
            r = min(1.0, math.ceil(min(1.0, left / per_step) * sm - 1e-9) / sm)
            run[t, i] = r
            left -= r * per_step
    return run


class RuleBasedController:
    """Enhanced rule-based controller and safe schedule (see the module docstring).

    Args:
        spec: plant specification.
        quota_margin: production planned above the quota, fraction of the quota.
        tes_margin: SOC margin of the charge target and the discharge floor.
        tes_guard: SOC margin of the hard guards (must be < tes_margin).
        bat_margin: battery SOC margin above soc_min / below soc_max.
        ramp_use, cap_use, rate_use: fractions of the chiller ramp limit, the available chiller
            capacity and the tank port rate limits the plan may use.
        grid_use: fraction of the grid import limit above which peak shaving starts.
        plr_margin: factor on min_plr x unit capacity for the smallest non-zero command.
        band_k: width of the SOC uncertainty band in standard deviations.
        load_error_phi: AR(1) coefficient per step of the space-cooling forecast error (the
            ``context.forecasts.make_forecast`` default).
        grid_charge: charge the battery from the grid in the night-rebate hours.
        charge_grid_use: fraction of the grid import limit that forecast grid import may reach
            while the battery charges from the grid.
        chiller_model: per-unit chiller performance model; default the nameplate model
            ``ChillerUnit(spec.chillers)`` (published curves, rated values, no fouling).
    """

    def __init__(
        self,
        spec: PlantSpec,
        *,
        quota_margin: float = 0.05,
        tes_margin: float = 0.06,
        tes_guard: float = 0.03,
        bat_margin: float = 0.05,
        ramp_use: float = 0.95,
        cap_use: float = 0.95,
        rate_use: float = 0.95,
        grid_use: float = 0.92,
        plr_margin: float = 1.10,
        band_k: float = 2.5,
        load_error_phi: float = 0.95,
        grid_charge: bool = True,
        charge_grid_use: float = 0.70,
        chiller_model: ChillerModel | None = None,
    ) -> None:
        if not 0.0 <= tes_guard <= tes_margin:
            raise ValueError("need 0 <= tes_guard <= tes_margin")
        self.spec = spec
        st, bat, ch = spec.storage, spec.battery, spec.chillers
        self.quota_margin = float(quota_margin)
        self.tes_floor = st.soc_min + tes_margin
        self.tes_target = st.soc_max - tes_margin
        self.tes_guard_lo = st.soc_min + tes_guard
        self.tes_guard_hi = st.soc_max - tes_guard
        self.bat_floor = bat.soc_min + bat_margin
        self.bat_ceiling = bat.soc_max - bat_margin
        self.ramp = ramp_use * ch.ramp_kw_th_per_step
        self.cap_use = float(cap_use)
        self.max_charge = rate_use * st.max_charge_kw_th
        self.max_discharge = rate_use * st.max_discharge_kw_th
        self.grid_cap = grid_use * spec.grid.import_limit_kw
        self.grid_charge = bool(grid_charge)
        self.charge_grid_cap = min(charge_grid_use, grid_use) * spec.grid.import_limit_kw
        self.plr_margin = float(plr_margin)
        self.band_k = float(band_k)
        self.load_error_phi = float(load_error_phi)
        self.export_margin_kw = 0.1 * spec.base_load.night_kw
        self.dt_h = spec.time.dt_h
        self.t_charge_set = float(np.clip(st.t_charged_c, ch.t_chws_min_c, ch.t_chws_max_c))
        self.t_normal_set = float(np.clip(ch.ref_t_chws_c, ch.t_chws_min_c, ch.t_chws_max_c))
        self.unit: ChillerModel = ChillerUnit(ch) if chiller_model is None else chiller_model
        self._chiller_model_name = "nameplate (spec curves, no fouling)" if chiller_model is None \
            else type(chiller_model).__name__
        self.tariff = TariffModel(spec)
        ms = spec.machines
        self._p_run = np.array([m.p_run_kw for m in ms])
        self._p_idle = np.array([m.p_idle_kw for m in ms])
        self._heat_frac = np.array([m.heat_to_chw_frac for m in ms])
        self.last_prediction: dict[str, np.ndarray] = {}
        self._params: dict[str, float | bool] = {
            "quota_margin": quota_margin, "tes_margin": tes_margin, "tes_guard": tes_guard,
            "bat_margin": bat_margin, "ramp_use": ramp_use, "cap_use": cap_use,
            "rate_use": rate_use, "grid_use": grid_use, "plr_margin": plr_margin,
            "band_k": band_k, "load_error_phi": load_error_phi, "grid_charge": self.grid_charge,
            "charge_grid_use": charge_grid_use}

    def config(self) -> dict[str, object]:
        """Identity and flags of this controller, to be stored with every result.

        ``label`` names the variant: the contract's literal battery rule (PV-surplus charging
        only) is ``grid_charge=False``; the default also charges from the grid in the rebate
        window. ``battery_rule`` states which."""
        return {
            "class": type(self).__name__,
            "label": "enhanced rule-based" + ("" if self.grid_charge else " (PV-surplus battery)"),
            "role": "safe schedule (enhanced rule-based; not plain practice)",
            "battery_rule": "pv_surplus+grid_rebate" if self.grid_charge else "pv_surplus_only",
            "chiller_model": self._chiller_model_name,
            "params": dict(self._params),
        }

    # ---- machines ------------------------------------------------------------------------------
    def machine_schedule(self, day: DayContext, x0: np.ndarray, start_step: int = 0) -> np.ndarray:
        """Run fractions [T, 3] (zero before ``start_step``), see ``machine_schedule``."""
        return machine_schedule(self.spec, day, x0, start_step, self.quota_margin)

    # ---- helpers -------------------------------------------------------------------------------
    def soc_band(self, space_kw: np.ndarray, start_step: int) -> np.ndarray:
        """Half-width [T] of the tank SOC band after each step (0 before ``start_step``):
        ``band_k`` std of the summed space-cooling forecast error since ``start_step``."""
        sig = self.spec.faults.load_forecast_error_std_frac * np.asarray(space_kw, dtype=float)
        out = np.zeros(sig.shape[0])
        c = v = 0.0
        for t in range(start_step, sig.shape[0]):
            c = self.load_error_phi * c + sig[t]
            v += 2.0 * sig[t] * c - sig[t] ** 2
            out[t] = self.band_k * math.sqrt(max(v, 0.0)) * self.dt_h \
                / self.spec.storage.capacity_kwh_th
        return out

    def _standby_kw(self, soc: float, t_out_c: float) -> float:
        """Tank standby heat gain, kW_th, for a linear profile at ``soc``."""
        st = self.spec.storage
        t_mean = st.t_discharged_c - soc * (st.t_discharged_c - st.t_charged_c)
        return st.ua_w_per_k * (t_out_c - t_mean) / 1000.0

    def _chiller_power(self, q: float, t_set: float, t_cws: float) -> tuple[float, int]:
        """(compressor power kW, units on) for a total output ``q`` with equal load sharing."""
        if q <= 1e-9:
            return 0.0, 0
        cap = float(self.unit.available_capacity_kw(t_set, t_cws))
        n = min(self.spec.chillers.count, max(1, math.ceil(q / cap - 1e-9)))
        return n * float(self.unit.compressor_power_kw(q / n, t_set, t_cws)), n

    @staticmethod
    def _choose_q(q_des: float, q_lo: float, q_hi: float, r_lo: float, r_hi: float,
                  q_on: float, q_prev: float) -> float:
        """Chiller command closest to ``q_des`` inside the tank band [q_lo, q_hi] and the ramp /
        capacity band [r_lo, r_hi], outside the min-PLR band (0, q_on). The ramp band is hard;
        when it conflicts with the tank band the nearer edge wins (more cooling if unsure).
        Between 0 and ``q_on`` the plant keeps its previous on/off state unless the other
        choice is closer to ``q_des`` by more than ``q_on / 2`` (hysteresis against cycling)."""
        lo, hi = max(q_lo, r_lo), min(q_hi, r_hi)
        if lo <= hi:
            q = min(max(q_des, lo), hi)
        elif q_lo > r_hi:
            q = r_hi
        elif q_hi < r_lo:
            q = r_lo
        else:
            q = min(max(q_lo, r_lo), r_hi)
        if 1e-9 < q < q_on:
            best, best_key = q, (math.inf, math.inf)
            for c in (0.0, q_on):
                if r_lo - 1e-9 <= c <= r_hi + 1e-9:
                    stay = 0.5 * q_on if (c > 0.0) == (q_prev > 1e-9) else 0.0
                    key = (max(q_lo - c, 0.0) + max(c - q_hi, 0.0), abs(c - q_des) - stay)
                    if key < best_key:
                        best, best_key = c, key
            q = best
        return q

    # ---- plan ----------------------------------------------------------------------------------
    def plan(self, day: DayContext, x0: np.ndarray, start_step: int = 0) -> np.ndarray:
        """Return setpoints [T - start_step, D_U] from ``start_step`` to the end of the day."""
        spec = self.spec
        st, bat, ch = spec.storage, spec.battery, spec.chillers
        ctx = day.context_array("frame")
        n = ctx.shape[0]
        s = int(start_step)
        if not 0 <= s < n:
            raise ValueError(f"start_step must be in [0, {n}), got {start_step}")
        x = np.asarray(x0, dtype=np.float64).reshape(-1)
        if x.shape != (D_X,) or not np.all(np.isfinite(x)):
            raise ValueError(f"x0 must be a finite vector of shape ({D_X},)")
        if not np.all(np.isfinite(ctx[s:])):
            raise ValueError("day.frame has non-finite values")
        dt = self.dt_h

        run = self.machine_schedule(day, x, s)
        p_mach = self._p_idle + (self._p_run - self._p_idle) * run
        space = np.maximum(ctx[:, C["space_cooling_kw"]], 0.0)
        load = space + (self._heat_frac * p_mach).sum(1)  # cooling load forecast, kW_th
        band = self.soc_band(space, s)
        hours = ctx[:, C["hour"]]
        mult = self.tariff.multiplier_at_hours(hours)
        mode = np.where(mult < 1.0 - 1e-9, MODE_CHARGE,
                        np.where(mult > 1.0 + 1e-9, MODE_PEAK, MODE_FOLLOW))
        evening = (mode == MODE_PEAK) & (hours >= 12.0)
        # steps left in the current charge / evening window, next charge step after a peak step
        win_left = np.zeros(n, dtype=int)
        ev_left = np.zeros(n, dtype=int)
        next_charge = np.full(n, n, dtype=int)
        for t in range(n - 1, -1, -1):
            nxt = t + 1 < n
            win_left[t] = (win_left[t + 1] if nxt else 0) + 1 if mode[t] == MODE_CHARGE else 0
            ev_left[t] = (ev_left[t + 1] if nxt else 0) + 1 if evening[t] else 0
            if mode[t] == MODE_CHARGE:
                next_charge[t] = t
            elif nxt:
                next_charge[t] = next_charge[t + 1]
        peak_load = np.where(mode == MODE_PEAK, load, 0.0)

        soc, soc_b = float(x[X["tes_soc"]]), float(x[X["bat_soc"]])
        q_prev = max(float(x[X["q_ch_prev_kw"]]), 0.0)
        cap_tes, cap_b = st.capacity_kwh_th, bat.capacity_kwh
        u = np.zeros((n - s, D_U))
        pred = {k: np.zeros(n - s) for k in
                ("tes_soc", "tes_band", "bat_soc", "q_load_kw", "q_ch_kw", "p_grid_kw", "mode")}
        for t in range(s, n):
            t_set = self.t_charge_set if mode[t] == MODE_CHARGE else self.t_normal_set
            t_out = float(ctx[t, C["t_out_c"]])
            t_cws = float(ctx[t, C["t_wb_c"]]) + ch.tower_approach_k
            cap_unit = float(self.unit.available_capacity_kw(t_set, t_cws))
            q_on = ch.min_plr * cap_unit * self.plr_margin
            gain = self._standby_kw(soc, t_out)
            ld = float(load[t])
            if mode[t] == MODE_CHARGE:
                end = t + int(win_left[t]) - 1
                rate = (self.tes_target - band[end] - soc) * cap_tes / (win_left[t] * dt) + gain
                q_des = ld + min(max(rate, 0.0), self.max_charge)
            elif mode[t] == MODE_PEAK:
                j = int(next_charge[t])
                n_pk = int(np.count_nonzero(mode[t:j] == MODE_PEAK))
                end = max(j - 1, t)
                budget = (soc - band[end] - self.tes_floor) * cap_tes - gain * n_pk * dt
                l_rem = float(peak_load[t:j].sum()) * dt
                f = min(max(budget / l_rem, 0.0), 1.0) if l_rem > 0.0 else 0.0
                q_des = ld - min(f * ld, self.max_discharge)
            else:
                q_des = ld + gain
            lo_soc, hi_soc = self.tes_guard_lo + band[t], self.tes_guard_hi - band[t]
            q_lo = max(ld + gain + (lo_soc - soc) * cap_tes / dt, ld - self.max_discharge)
            q_hi = min(ld + gain + (hi_soc - soc) * cap_tes / dt, ld + self.max_charge)
            r_lo = max(q_prev - self.ramp, 0.0)
            r_hi = min(q_prev + self.ramp, self.cap_use * ch.count * cap_unit)
            q = self._choose_q(q_des, q_lo, q_hi, r_lo, r_hi, q_on, q_prev)

            # electric side: battery rules, then peak shaving if the grid would exceed its cap
            base = float(ctx[t, C["base_load_kw"]])
            pv = max(float(ctx[t, C["pv_avail_kw"]]), 0.0)
            p_site = base + float(p_mach[t].sum())
            p_comp, n_on = self._chiller_power(q, t_set, t_cws)
            net = p_site + p_comp + ch.aux_kw_per_chiller_on * n_on - pv
            e_dis = max(soc_b - self.bat_floor, 0.0) * cap_b * bat.eff_discharge / dt  # kW
            p_b = 0.0
            if net < 0.0:
                room = max(self.bat_ceiling - soc_b, 0.0) * cap_b / (bat.eff_charge * dt)
                p_b = min(-net, bat.p_max_kw, room)
            elif mode[t] == MODE_CHARGE and self.grid_charge:
                # grid charging in the rebate window: reach bat_ceiling by its end (AC kW)
                room_kwh = max(self.bat_ceiling - soc_b, 0.0) * cap_b / bat.eff_charge
                head = max(self.charge_grid_cap - net, 0.0)
                p_b = min(room_kwh / (win_left[t] * dt), bat.p_max_kw, head)
            elif evening[t]:
                p_b = -min(e_dis / ev_left[t], bat.p_max_kw, max(net - self.export_margin_kw, 0.0))
            excess = net + p_b - self.grid_cap
            if excess > 0.0:
                extra = min(excess, bat.p_max_kw + p_b, max(e_dis + p_b, 0.0))
                p_b -= max(extra, 0.0)
                excess = net + p_b - self.grid_cap
            if excess > 0.0 and q > 0.0:  # unload chillers onto the tank
                cop = q / max(p_comp + ch.aux_kw_per_chiller_on * n_on, 1e-6)
                q = self._choose_q(q - excess * cop, q_lo, q_hi, r_lo, r_hi, q_on, q_prev)
                p_comp, n_on = self._chiller_power(q, t_set, t_cws)
                net = p_site + p_comp + ch.aux_kw_per_chiller_on * n_on - pv

            q_tes = min(max(q - ld, -st.max_discharge_kw_th), st.max_charge_kw_th)
            soc = min(max(soc + (q_tes - gain) * dt / cap_tes, 0.0), 1.0)
            d_b = bat.eff_charge * p_b if p_b > 0.0 else p_b / bat.eff_discharge
            soc_b = min(max(soc_b + d_b * dt / cap_b, 0.0), 1.0)
            q_prev = q

            k = t - s
            u[k, A["q_ch_kw"]] = q
            u[k, A["t_chws_c"]] = t_set
            u[k, A["p_bat_kw"]] = p_b
            for i, name in enumerate(RUN_ACTIONS):
                u[k, A[name]] = run[t, i]
            pred["tes_soc"][k], pred["bat_soc"][k] = soc, soc_b
            pred["tes_band"][k] = band[t]
            pred["q_load_kw"][k], pred["q_ch_kw"][k] = ld, q
            pred["p_grid_kw"][k] = max(net + p_b, 0.0)
            pred["mode"][k] = mode[t]
        self.last_prediction = pred
        return u


class TimeOfDayController:
    """Plain "today's practice": a fixed time-of-day schedule (``Controller``).

    Knowledge used: the tariff hours (``TariffModel`` multipliers), the spec's nameplate limits,
    the day-ahead load profile in ``day.frame`` (space cooling plus machine heat at nameplate
    power, what a site's BMS schedule encodes) and the measured SOCs in ``x0``. No chiller
    curves, no forecast-error model, no grid-cap peak shaving; the plant's local chiller
    controller handles staging, ramps and minimum part load. The rules, per step:

    - machines: ``machine_schedule`` (as early as allowed until quota + margin);
    - tank, night rebate: chillers make ``load + charge_frac x max_charge_kw_th`` at the
      charged supply temperature until the bookkept SOC reaches ``soc_max - tes_margin``;
    - tank, peak: chillers make ``(1 - discharge_frac) x load``, the tank the rest (within
      ``max_discharge_kw_th``) until the bookkept SOC reaches ``soc_min + tes_margin``;
    - tank, otherwise: chillers follow the load;
    - battery: charges from forecast PV surplus (any hour; PV above base load, machines and
      the chillers' electric power estimated at nameplate COP plus aux), the contract rule;
      with ``grid_charge`` (default) it also charges from the grid at
      ``bat_charge_frac x p_max_kw`` in the night-rebate hours, both up to
      ``soc_max - bat_margin`` (PV never exceeds site load at the reference plant, so the
      PV-only rule leaves the battery idle there); it discharges at ``bat_discharge_frac x p_max_kw`` in the evening
      peak (peak hours after noon) down to ``soc_min + bat_margin``, never beyond the forecast
      non-chiller site load minus PV (no export); idle otherwise.

    SOCs are bookkept with a lossless linear energy balance (tank) and the charge / discharge
    efficiencies (battery); re-planning from the measured state corrects the drift.
    Units: kW, kW_th, kWh, degC, fractions.
    """

    def __init__(
        self,
        spec: PlantSpec,
        *,
        quota_margin: float = 0.05,
        charge_frac: float = 0.8,
        discharge_frac: float = 0.5,
        tes_margin: float = 0.06,
        bat_charge_frac: float = 0.4,
        bat_discharge_frac: float = 0.35,
        bat_margin: float = 0.05,
        grid_charge: bool = True,
    ) -> None:
        for name, v in (("charge_frac", charge_frac), ("discharge_frac", discharge_frac),
                        ("bat_charge_frac", bat_charge_frac),
                        ("bat_discharge_frac", bat_discharge_frac)):
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {v}")
        self.spec = spec
        st, bat, ch = spec.storage, spec.battery, spec.chillers
        self.quota_margin = float(quota_margin)
        self.charge_kw_th = charge_frac * st.max_charge_kw_th
        self.discharge_frac = float(discharge_frac)
        self.tes_floor = st.soc_min + tes_margin
        self.tes_target = st.soc_max - tes_margin
        self.bat_charge_kw = bat_charge_frac * bat.p_max_kw
        self.bat_discharge_kw = bat_discharge_frac * bat.p_max_kw
        self.bat_floor = bat.soc_min + bat_margin
        self.bat_ceiling = bat.soc_max - bat_margin
        self.q_max = ch.count * ch.capacity_kw_th  # nameplate, kW_th
        self.grid_charge = bool(grid_charge)
        self._params: dict[str, float | bool] = {
            "quota_margin": quota_margin, "charge_frac": charge_frac,
            "discharge_frac": discharge_frac, "tes_margin": tes_margin,
            "bat_charge_frac": bat_charge_frac, "bat_discharge_frac": bat_discharge_frac,
            "bat_margin": bat_margin, "grid_charge": self.grid_charge}
        self.t_charge_set = float(np.clip(st.t_charged_c, ch.t_chws_min_c, ch.t_chws_max_c))
        self.t_normal_set = float(np.clip(ch.ref_t_chws_c, ch.t_chws_min_c, ch.t_chws_max_c))
        self.tariff = TariffModel(spec)
        ms = spec.machines
        self._p_run = np.array([m.p_run_kw for m in ms])
        self._p_idle = np.array([m.p_idle_kw for m in ms])
        self._heat_frac = np.array([m.heat_to_chw_frac for m in ms])
        self.last_prediction: dict[str, np.ndarray] = {}

    def config(self) -> dict[str, object]:
        """Identity and flags of this controller, to be stored with every result."""
        return {
            "class": type(self).__name__,
            "label": "plain time-of-day" + ("" if self.grid_charge else " (PV-surplus battery)"),
            "role": "today's practice",
            "battery_rule": "pv_surplus+grid_rebate" if self.grid_charge else "pv_surplus_only",
            "params": dict(self._params),
        }

    def plan(self, day: DayContext, x0: np.ndarray, start_step: int = 0) -> np.ndarray:
        """Return setpoints [T - start_step, D_U] from ``start_step`` to the end of the day."""
        spec = self.spec
        st, bat, ch = spec.storage, spec.battery, spec.chillers
        ctx = day.context_array("frame")
        n = ctx.shape[0]
        s = int(start_step)
        if not 0 <= s < n:
            raise ValueError(f"start_step must be in [0, {n}), got {start_step}")
        x = np.asarray(x0, dtype=np.float64).reshape(-1)
        if x.shape != (D_X,) or not np.all(np.isfinite(x)):
            raise ValueError(f"x0 must be a finite vector of shape ({D_X},)")
        dt = spec.time.dt_h
        run = machine_schedule(spec, day, x, s, self.quota_margin)
        p_mach = self._p_idle + (self._p_run - self._p_idle) * run  # kW
        load = np.maximum(ctx[:, C["space_cooling_kw"]], 0.0) + (self._heat_frac * p_mach).sum(1)
        hours = ctx[:, C["hour"]]
        mult = self.tariff.multiplier_at_hours(hours)
        mode = np.where(mult < 1.0 - 1e-9, MODE_CHARGE,
                        np.where(mult > 1.0 + 1e-9, MODE_PEAK, MODE_FOLLOW))
        soc, soc_b = float(x[X["tes_soc"]]), float(x[X["bat_soc"]])
        cap_tes, cap_b = st.capacity_kwh_th, bat.capacity_kwh
        u = np.zeros((n - s, D_U))
        pred = {k: np.zeros(n - s) for k in ("tes_soc", "bat_soc", "q_load_kw", "mode")}
        for t in range(s, n):
            ld = float(load[t])
            if mode[t] == MODE_CHARGE:
                q_tes = min(self.charge_kw_th, max(self.tes_target - soc, 0.0) * cap_tes / dt)
            elif mode[t] == MODE_PEAK:
                q_tes = -min(self.discharge_frac * ld, st.max_discharge_kw_th,
                             max(soc - self.tes_floor, 0.0) * cap_tes / dt)
            else:
                q_tes = 0.0
            q = min(max(ld + q_tes, 0.0), self.q_max)
            soc += (q - ld) * dt / cap_tes

            p_b = 0.0
            site = float(ctx[t, C["base_load_kw"]]) + float(p_mach[t].sum()) \
                - max(float(ctx[t, C["pv_avail_kw"]]), 0.0)  # non-chiller net load, kW
            n_on = math.ceil(q / ch.capacity_kw_th - 1e-9) if q > 1e-9 else 0
            p_chill = q / ch.ref_cop + ch.aux_kw_per_chiller_on * n_on  # nameplate estimate, kW
            room = max(self.bat_ceiling - soc_b, 0.0) * cap_b / (bat.eff_charge * dt)
            if site + p_chill < 0.0:  # PV surplus
                p_b = min(-(site + p_chill), bat.p_max_kw, room)
            elif mode[t] == MODE_CHARGE and self.grid_charge:
                p_b = min(self.bat_charge_kw, room)
            elif mode[t] == MODE_PEAK and hours[t] >= 12.0:
                avail = max(soc_b - self.bat_floor, 0.0) * cap_b * bat.eff_discharge / dt
                p_b = -min(self.bat_discharge_kw, avail, max(site, 0.0))
            soc_b += (bat.eff_charge * p_b if p_b > 0.0 else p_b / bat.eff_discharge) * dt / cap_b

            k = t - s
            u[k, A["q_ch_kw"]] = q
            u[k, A["t_chws_c"]] = self.t_charge_set if mode[t] == MODE_CHARGE \
                else self.t_normal_set
            u[k, A["p_bat_kw"]] = p_b
            for i, name in enumerate(RUN_ACTIONS):
                u[k, A[name]] = run[t, i]
            pred["tes_soc"][k], pred["bat_soc"][k] = soc, soc_b
            pred["q_load_kw"][k], pred["mode"][k] = ld, mode[t]
        self.last_prediction = pred
        return u
