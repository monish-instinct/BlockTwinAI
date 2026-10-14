"""Battery energy storage system (BESS): power limits, SOC limits with taper, efficiencies.

Model (per call, constant power command over the interval)
---------------------------------------------------------
- Sign: ``p > 0`` charges (AC power drawn from the site bus), ``p < 0`` discharges (AC power
  delivered to the bus), kW.
- The command is clipped to ``+/- p_max_kw``.
- The battery management system (BMS) tapers the allowed power linearly to zero over the last
  ``taper_frac`` (default 5 %) of the usable SOC window ``soc_max - soc_min``:
  ``p_allowed_charge(soc) = p_max * clip((soc_max - soc) / w, 0, 1)`` and
  ``p_allowed_discharge(soc) = p_max * clip((soc - soc_min) / w, 0, 1)`` with
  ``w = taper_frac * (soc_max - soc_min)``. The applied power is ``min(|command|, allowed(soc))``
  and the SOC trajectory inside the taper band is integrated analytically (it approaches the
  limit exponentially), so SOC never crosses ``soc_min`` / ``soc_max`` through the power path and
  the result does not depend on how the interval is subdivided.
- Charging stores ``eff_charge * p * dt`` kWh; discharging removes ``|p| * dt / eff_discharge``
  kWh (AC-side efficiencies, round trip = ``eff_charge * eff_discharge``).
- Self-discharge: SOC decays as ``exp(-k t)`` with ``k`` set from ``self_discharge_per_day``
  (default 0.1 %/day, i.e. ~3 %/month, typical of Li-ion including BMS and converter standby
  draw). It is floored at ``soc_min``: at the reserve floor the BMS opens the contactors and
  sleeps, and the remaining cell self-discharge (~0.005 %/day for Li-ion) is negligible over
  the planning horizon. The reported SOC therefore never falls below ``soc_min`` by itself, so
  an idle battery parked at the floor does not trip the twin's ``bat_soc_min`` constraint. A
  battery set below ``soc_min`` (only via :meth:`BatteryModel.set_soc`) does not self-discharge
  further. The floor is idempotent under splitting, so results still do not depend on how an
  interval is subdivided.

``step`` returns the mean applied AC power over the interval in kW.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from veritwin.spec import Battery


def _check_finite(**values: float) -> None:
    for name, v in values.items():
        if not math.isfinite(v):
            raise ValueError(f"{name} must be finite, got {v!r}")


@dataclass(frozen=True)
class BatteryStepResult:
    """Details of the last ``BatteryModel.step`` call."""

    p_cmd_kw: float         # command as received, kW (+ charge)
    p_applied_kw: float     # mean applied AC power, kW (+ charge)
    soc_start: float        # -
    soc_end: float          # -
    energy_ac_kwh: float    # AC energy exchanged, kWh (+ into the battery)
    loss_kwh: float         # conversion losses plus self-discharge, kWh (>= 0)
    limited: bool           # True when the applied power is below the command by > 1e-6 kW
    dt_h: float             # interval length, h


class BatteryModel:
    """Battery with power, SOC and taper limits.

    Args:
        battery: the ``spec.battery`` block.
        soc: initial state of charge (default ``battery.soc_initial``).
        taper_frac: share of the usable SOC window over which power tapers to zero.
        self_discharge_per_day: fractional SOC loss per day while idle.
    """

    def __init__(
        self,
        battery: Battery,
        soc: float | None = None,
        *,
        taper_frac: float = 0.05,
        self_discharge_per_day: float = 0.001,
    ) -> None:
        if not 0.0 <= battery.soc_min < battery.soc_max <= 1.0:
            raise ValueError("need 0 <= soc_min < soc_max <= 1")
        if not (0.0 < battery.eff_charge <= 1.0 and 0.0 < battery.eff_discharge <= 1.0):
            raise ValueError("efficiencies must be in (0, 1]")
        if not 0.0 <= taper_frac <= 1.0:
            raise ValueError("taper_frac must be in [0, 1]")
        if not 0.0 <= self_discharge_per_day < 1.0:
            raise ValueError("self_discharge_per_day must be in [0, 1)")
        self.spec = battery
        self.taper_width = taper_frac * (battery.soc_max - battery.soc_min)
        self.self_discharge_per_h = -math.log1p(-self_discharge_per_day) / 24.0
        self._soc = 0.0
        self.set_soc(battery.soc_initial if soc is None else soc)
        self.last: BatteryStepResult | None = None

    @property
    def soc(self) -> float:
        """State of charge, fraction of ``capacity_kwh``."""
        return self._soc

    def set_soc(self, soc: float) -> None:
        _check_finite(soc=soc)
        if not 0.0 <= soc <= 1.0:
            raise ValueError("soc must be in [0, 1]")
        self._soc = float(soc)

    # ---- power-path integration --------------------------------------------------------------
    def _charge_end_soc(self, s0: float, p_kw: float, dt_h: float) -> float:
        """SOC after charging at command ``p_kw`` (>0) for ``dt_h`` hours, with BMS taper."""
        b = self.spec
        smax, w = b.soc_max, self.taper_width
        p = min(p_kw, b.p_max_kw)
        if p <= 0.0 or s0 >= smax:
            return s0
        a = b.eff_charge / b.capacity_kwh            # SOC per kWh of AC charge
        if w <= 0.0:
            return min(s0 + a * p * dt_h, smax)
        s_star = smax - w * p / b.p_max_kw           # taper limit equals the command here
        t = dt_h
        if s0 < s_star:
            t1 = (s_star - s0) / (a * p)
            if t1 >= t:
                return s0 + a * p * t
            s0, t = s_star, t - t1
        k = a * b.p_max_kw / w                       # 1/h, exponential approach to soc_max
        return smax - (smax - s0) * math.exp(-k * t)

    def _discharge_end_soc(self, s0: float, p_kw: float, dt_h: float) -> float:
        """SOC after discharging ``p_kw`` (>0, AC delivered) for ``dt_h`` hours, with taper."""
        b = self.spec
        smin, w = b.soc_min, self.taper_width
        p = min(p_kw, b.p_max_kw)
        if p <= 0.0 or s0 <= smin:
            return s0
        r = 1.0 / (b.eff_discharge * b.capacity_kwh)  # SOC per kWh of AC delivered
        if w <= 0.0:
            return max(s0 - r * p * dt_h, smin)
        s_star = smin + w * p / b.p_max_kw
        t = dt_h
        if s0 > s_star:
            t1 = (s0 - s_star) / (r * p)
            if t1 >= t:
                return s0 - r * p * t
            s0, t = s_star, t - t1
        k = r * b.p_max_kw / w
        return smin + (s0 - smin) * math.exp(-k * t)

    def _power_path(self, s0: float, p_cmd_kw: float, dt_h: float) -> tuple[float, float]:
        """Return (SOC after the power path, mean applied AC power kW) without self-discharge."""
        b = self.spec
        if p_cmd_kw > 0.0:
            s1 = self._charge_end_soc(s0, p_cmd_kw, dt_h)
            return s1, (s1 - s0) * b.capacity_kwh / b.eff_charge / dt_h
        if p_cmd_kw < 0.0:
            s1 = self._discharge_end_soc(s0, -p_cmd_kw, dt_h)
            return s1, -(s0 - s1) * b.capacity_kwh * b.eff_discharge / dt_h
        return s0, 0.0

    # ---- public API ----------------------------------------------------------------------------
    def max_charge_kw(self, dt_h: float) -> float:
        """Mean AC charging power (kW, >= 0) achievable over the next ``dt_h`` hours."""
        return max(self._power_path(self._soc, self.spec.p_max_kw, dt_h)[1], 0.0)

    def max_discharge_kw(self, dt_h: float) -> float:
        """Mean AC discharging power magnitude (kW, >= 0) achievable over ``dt_h`` hours."""
        return max(-self._power_path(self._soc, -self.spec.p_max_kw, dt_h)[1], 0.0)

    def step(self, p_cmd: float, dt_h: float) -> float:
        """Apply a power command for ``dt_h`` hours and return the mean applied AC power, kW.

        Args:
            p_cmd: power command, kW (+ charge, - discharge).
            dt_h: interval length, h.
        """
        _check_finite(p_cmd=p_cmd, dt_h=dt_h)
        if dt_h <= 0.0:
            raise ValueError("dt_h must be positive")
        b = self.spec
        s0 = self._soc
        s1, p_applied = self._power_path(s0, float(p_cmd), float(dt_h))
        # self-discharge, floored at the BMS reserve soc_min (never raises the SOC)
        s2 = max(s1 * math.exp(-self.self_discharge_per_h * dt_h), min(s1, b.soc_min))
        self._soc = s2
        e_ac = p_applied * dt_h
        loss = e_ac - (s2 - s0) * b.capacity_kwh
        self.last = BatteryStepResult(
            p_cmd_kw=float(p_cmd),
            p_applied_kw=p_applied,
            soc_start=s0,
            soc_end=s2,
            energy_ac_kwh=e_ac,
            loss_kwh=max(loss, 0.0),
            limited=abs(p_applied) < abs(p_cmd) - 1e-6,
            dt_h=float(dt_h),
        )
        return p_applied
