"""Stratified chilled-water thermal energy storage tank (multi-node, plug flow).

Geometry and orientation
------------------------
The tank holds water of mass ``m``, reported as ``nodes`` equal-mass, fully-mixed layers. Index 0
is the *cold end* and index ``nodes - 1`` the *warm end*; the schema and the design contract call
the cold end the "top" (``Measurement.tes_node_temps_c`` is ordered top (cold) to bottom (warm)),
and this module keeps that array order and wording. Note that in a real chilled-water tank between
~4 and 14 degC the cold, denser water sits physically at the bottom; the array order, the flow
directions and the stability criterion below are identical either way, only the label "top"
differs.

Water mass ``m`` follows from ``capacity_kwh_th = m * cp * (t_discharged - t_charged) / 3600``.

State: plug flow on Lagrangian layers
-------------------------------------
Internally the column is ``nodes + 1`` Lagrangian layers that move with the water (plug flow):
``nodes - 1`` full layers of mass ``m_node = m / nodes`` and one partial layer at each port, of
masses ``a`` (cold end) and ``m_node - a`` (warm end), ``0 <= a <= m_node``. Advection only moves
the layer boundaries. Water entering through a port joins (and is fully mixed with) the partial
layer at that port. Water leaving through the other port is drawn from the partial layer there,
at that layer's temperature. When that layer is used up, the layers shift by one place and a new,
empty partial layer opens at the inlet.

Nothing is interpolated between fixed grid cells, so the scheme has **no numerical diffusion**.
Splitting an interval into shorter calls gives the same tank state, realised rate and SOC (mixing
of mass-weighted averages is associative). Standby gain is operator-split from advection on a
fixed internal clock: every internal sub-step ends at the next multiple of ``gain_substep_s``
(default 60 s, the emulator sub-step) counted from construction, as well as wherever an outlet
layer is used up. A 900 s call therefore runs exactly the same sequence of operations as fifteen
60 s calls, and results agree to round-off for any call length that is a multiple of
``gain_substep_s``. Other call lengths differ only by the O(k * dt) splitting error of the gain,
with k = UA / (m * cp) ~ 1.7e-7 1/s. Realised rates do not depend on the caller's ``dt_s`` (the
emulator calls every 60 s, the twin plans in 15-min steps).
The thermocline is the one :meth:`set_soc` or :meth:`set_temperatures` creates. It then changes
only through inlet mixing in the port layers, inversion mixing and standby gain.

``temps_c`` (the ``nodes`` reported layer temperatures, what tank sensors in ``nodes`` equal-mass
slots read) is the mass average of the Lagrangian layers over each fixed slot. With slot ``k``
covering the cold-end partial layer's share ``a`` of layer ``k`` and ``m_node - a`` of layer
``k + 1``: ``T_slot[k] = (a * T[k] + (m_node - a) * T[k + 1]) / m_node``. Slot sums equal layer sums,
so stored energy is the same whichever view is used.

Physics per interval (explicit, conservative)
---------------------------------------------
- Charging (``q_tes_kw > 0``): chiller supply water enters the cold end and warm water leaves the
  warm end. Discharging (``q_tes_kw < 0``): return water enters the warm end and cold water leaves
  the cold end.
- Design temperature band. The tank's stored cooling, ``soc()`` and the twin's linear SOC model
  all count energy only between ``t_charged_c`` and ``t_discharged_c``. The tank therefore takes
  its inlet water at the port temperature *clipped to that band*: return water warmer than
  ``t_discharged_c``, or supply water colder than ``t_charged_c``, is exchanged at the band edge.
  Their excess heat (``m_dot * cp * (t_return - t_discharged)`` or ``m_dot * cp * (t_charged -
  t_supply)``) is not stored. It stays in the loop, where the emulator's cooling balance sees it
  as load the tank did not serve. As a result ``soc() * capacity_kwh_th == stored_energy_kwh()``
  whenever no layer has been warmed above ``t_discharged_c`` by standby gain. A tank at
  ``soc() == 0`` cannot discharge and a tank at ``soc() == 1`` cannot charge, whatever the loop
  temperatures.
- The mass flow is set so the heat rate matches the request, ``m_dot = |q| / (cp * dT_port)``,
  where ``dT_port`` is the outlet-to-inlet temperature difference. It is capped by the port flow
  limit ``m_dot_max = port_flow_margin * max_rate_kw_th / (cp * (t_discharged - t_charged))``:
  diffusers and pump sized for the rated rate at the design temperature difference plus a margin,
  default 20 %. The rated rate therefore holds until the thermocline reaches the outlet port.
  Then the outlet temperature approaches the inlet and the realised rate tapers to zero.
- Standby gain ``ua_w_per_k * (t_ambient - T_layer)``, split across layers in proportion to their
  mass (equal per full layer). It is integrated exactly per layer:
  ``T -> t_amb + (T - t_amb) * exp(-k h)``.
- Inversion mixing: a layer warmer than the next layer towards the warm end (i.e. a colder layer
  "below" a warmer one in the contract's top-cold orientation) is gravitationally unstable for
  water above 4 degC. Unstable adjacent layers are fully mixed (mass-weighted
  pool-adjacent-violators average) until the profile is monotone.

The scheme conserves energy to round-off: the change in stored cooling energy equals the
realised charging heat minus the standby gain.

Units: temperatures degC, heat rates kW_th (+ = charging, i.e. cooling added to the tank), energy
kWh_th (kJ internally), mass kg, time s.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from veritwin.spec import Storage

CP_WATER_KJ_PER_KG_K = 4.186
DEFAULT_PORT_FLOW_MARGIN = 1.2  # port flow limit / design flow at the rated rate, -
DEFAULT_GAIN_SUBSTEP_S = 60.0   # internal clock for operator-splitting the standby gain, s
_DT_PORT_MIN_K = 1e-6           # below this outlet-inlet difference no heat can be exchanged
_MIX_TOL_K = 1e-12
_CLOCK_TOL = 1e-9               # relative tolerance for landing on a gain-clock tick, -


def _check_finite(**values: float) -> None:
    for name, v in values.items():
        if not math.isfinite(v):
            raise ValueError(f"{name} must be finite, got {v!r}")


def mix_inversions(
    temps_c: Sequence[float] | np.ndarray, masses_kg: Sequence[float] | np.ndarray | None = None
) -> np.ndarray:
    """Fully mix unstable groups of layers so temperature is non-decreasing (cold end first).

    Args:
        temps_c: layer temperatures, degC, index 0 = cold end.
        masses_kg: layer masses, kg (default: equal masses). Zero-mass layers do not take part in
            mixing and take the temperature of their nearest non-empty neighbour.

    Uses the mass-weighted pool-adjacent-violators algorithm. It gives the same result as
    repeatedly mixing adjacent inverted layers and conserves ``sum(m * T)``.
    """
    t = np.asarray(temps_c, dtype=np.float64)
    w = np.ones_like(t) if masses_kg is None else np.asarray(masses_kg, dtype=np.float64)
    if w.shape != t.shape:
        raise ValueError("masses_kg must match temps_c")
    if np.any(w < 0.0):
        raise ValueError("masses_kg must be >= 0")
    pos = w > 0.0
    if not np.any(pos):
        return t.copy()
    out = t.copy()
    tp, wp = t[pos], w[pos]
    if not np.all(np.diff(tp) >= -_MIX_TOL_K):
        sums: list[float] = []
        wts: list[float] = []
        counts: list[int] = []
        for v, m in zip(tp, wp, strict=True):
            sums.append(float(v) * float(m))
            wts.append(float(m))
            counts.append(1)
            while len(sums) > 1 and sums[-2] / wts[-2] > sums[-1] / wts[-1] + _MIX_TOL_K:
                s, ww, c = sums.pop(), wts.pop(), counts.pop()
                sums[-1] += s
                wts[-1] += ww
                counts[-1] += c
        tp = np.concatenate([np.full(c, s / ww)
                             for s, ww, c in zip(sums, wts, counts, strict=True)])
    out[pos] = tp
    if not np.all(pos):  # fill empty layers from the nearest non-empty neighbour
        idx = np.flatnonzero(pos)
        nearest = idx[np.clip(np.searchsorted(idx, np.arange(t.size)), 0, idx.size - 1)]
        out[~pos] = out[nearest[~pos]]
    return out


@dataclass(frozen=True)
class TankStepResult:
    """Outcome of one ``StratifiedTank.step`` (means over the interval unless noted)."""

    q_tes_kw: float        # realised port heat rate, kW_th (+ charging); may be below the request
    q_request_kw: float    # request after clipping to the spec rate limits, kW_th
    t_inlet_c: float       # inlet temperature the tank took (port temperature clipped to band), degC
    t_leave_c: float       # flow-weighted temperature of water leaving the tank, degC
    t_top_c: float         # water at the cold-end port at the end of the interval, degC
    t_bottom_c: float      # water at the warm-end port at the end of the interval, degC
    m_flow_kg_s: float     # mean mass flow through the tank, kg/s
    q_standby_kw: float    # mean standby heat gain from ambient, kW_th (+ = heat into the tank)
    soc: float             # state of charge at the end of the interval, -
    limited: bool          # True when the realised rate fell short of the request by > 0.5 %


@dataclass(frozen=True)
class _Run:
    """Internal result of integrating the Lagrangian state over one interval."""

    t_seg: np.ndarray      # Lagrangian layer temperatures, degC
    a_kg: float            # mass of the cold-end partial layer, kg
    e_port_kj: float       # cooling added through the ports, kJ (+ charging)
    e_gain_kj: float       # heat gained from ambient, kJ
    m_moved_kg: float      # mass through the tank, kg
    m_t_out: float         # sum of moved mass x outlet temperature, kg degC
    phase_s: float         # gain-clock phase at the end of the interval, s, in [0, gain_substep)


class StratifiedTank:
    """Multi-node stratified chilled-water tank (plug flow on Lagrangian layers).

    Args:
        storage: the ``spec.storage`` block.
        soc: initial state of charge (default ``storage.soc_initial``).
        thermocline_nodes: width of the linear thermocline used by :meth:`set_soc`, in layers.
        port_flow_margin: port flow limit as a multiple of the design flow at the rated rate
            (``>= 1``); see the module docstring.
        gain_substep_s: internal clock period, s, on which standby gain is operator-split from
            advection (see the module docstring). Use the emulator sub-step.
    """

    def __init__(
        self,
        storage: Storage,
        soc: float | None = None,
        *,
        thermocline_nodes: float = 2.0,
        port_flow_margin: float = DEFAULT_PORT_FLOW_MARGIN,
        gain_substep_s: float = DEFAULT_GAIN_SUBSTEP_S,
    ) -> None:
        if storage.nodes < 1:
            raise ValueError("storage.nodes must be >= 1")
        if storage.t_discharged_c <= storage.t_charged_c:
            raise ValueError("t_discharged_c must exceed t_charged_c")
        _check_finite(port_flow_margin=port_flow_margin, gain_substep_s=gain_substep_s)
        if port_flow_margin < 1.0:
            raise ValueError("port_flow_margin must be >= 1")
        if gain_substep_s <= 0.0:
            raise ValueError("gain_substep_s must be positive")
        self.gain_substep_s = float(gain_substep_s)
        self._phase_s = 0.0  # time since the last gain-clock tick, s
        cp = CP_WATER_KJ_PER_KG_K
        self.spec = storage
        self.n = storage.nodes
        self.dT_design_k = storage.t_discharged_c - storage.t_charged_c
        self.mass_kg = storage.capacity_kwh_th * 3600.0 / (cp * self.dT_design_k)
        self.node_mass_kg = self.mass_kg / self.n
        self.port_flow_margin = float(port_flow_margin)
        self.m_dot_max_charge_kg_s = (
            self.port_flow_margin * storage.max_charge_kw_th / (cp * self.dT_design_k))
        self.m_dot_max_discharge_kg_s = (
            self.port_flow_margin * storage.max_discharge_kw_th / (cp * self.dT_design_k))
        # standby: dT/dt = k (t_amb - T) for every layer, k = UA / (m cp), 1/s
        self.k_standby_per_s = storage.ua_w_per_k / 1000.0 / (self.mass_kg * cp)
        self.thermocline_nodes = float(thermocline_nodes)
        self._seg_t = np.full(self.n + 1, storage.t_discharged_c, dtype=np.float64)
        self._a_kg = 0.0
        self.set_soc(storage.soc_initial if soc is None else soc)

    # ---- state ---------------------------------------------------------------------------------
    def _masses(self, a_kg: float) -> np.ndarray:
        """Masses of the ``nodes + 1`` Lagrangian layers for a cold-end partial mass ``a_kg``."""
        m = np.full(self.n + 1, self.node_mass_kg)
        m[0] = a_kg
        m[-1] = self.node_mass_kg - a_kg
        return m

    def _set_layers(self, temps_c: np.ndarray) -> None:
        """Align the Lagrangian layers with the reporting slots (``a = 0``)."""
        self._a_kg = 0.0
        self._seg_t = np.concatenate(([temps_c[0]], temps_c))

    @property
    def temps_c(self) -> np.ndarray:
        """Layer (slot) temperatures, degC, cold end ("top") first (a copy)."""
        a, m = self._a_kg, self.node_mass_kg
        t = self._seg_t
        return (a * t[:-1] + (m - a) * t[1:]) / m

    def set_temperatures(self, temps_c: Sequence[float] | np.ndarray) -> None:
        """Set layer temperatures directly (degC, cold end first). Inversions are mixed."""
        t = np.asarray(temps_c, dtype=np.float64)
        if t.shape != (self.n,):
            raise ValueError(f"expected {self.n} layer temperatures")
        if not np.all(np.isfinite(t)):
            raise ValueError("temperatures must be finite")
        self._set_layers(mix_inversions(t))

    def soc(self) -> float:
        """State of charge: mean of ``clip((t_dis - T) / (t_dis - t_ch), 0, 1)`` over layers.

        Evaluated on the Lagrangian layers, mass-weighted. It equals the mean over ``temps_c``
        whenever all temperatures lie within [t_charged, t_discharged], which inlet clipping
        guarantees except for standby gain warming an empty tank above ``t_discharged_c``.
        """
        frac = np.clip((self.spec.t_discharged_c - self._seg_t) / self.dT_design_k, 0.0, 1.0)
        return float(np.sum(self._masses(self._a_kg) * frac) / self.mass_kg)

    def stored_energy_kwh(self) -> float:
        """Stored cooling relative to a tank fully at ``t_discharged_c``, kWh_th (unclipped)."""
        return float(np.sum(self._masses(self._a_kg) * CP_WATER_KJ_PER_KG_K
                            * (self.spec.t_discharged_c - self._seg_t)) / 3600.0)

    def set_soc(self, soc: float) -> None:
        """Initialise a stratified profile with a linear thermocline whose SOC equals ``soc``.

        The charged (cold) region sits at the cold end at ``t_charged_c``, the rest at
        ``t_discharged_c``, joined by a linear thermocline ``thermocline_nodes`` layers wide; its
        position is solved by bisection so :meth:`soc` returns ``soc`` exactly.
        """
        _check_finite(soc=soc)
        if not 0.0 <= soc <= 1.0:
            raise ValueError("soc must be in [0, 1]")
        centres = np.arange(self.n) + 0.5
        w = self.thermocline_nodes
        if w <= 0.0:
            phi = np.clip(soc * self.n - np.arange(self.n), 0.0, 1.0)
        else:
            def profile(z0: float) -> np.ndarray:
                return np.clip((z0 - centres) / w + 0.5, 0.0, 1.0)

            lo, hi = -w, self.n + w
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if float(np.mean(profile(mid))) < soc:
                    lo = mid
                else:
                    hi = mid
            phi = profile(0.5 * (lo + hi))
        self._set_layers(self.spec.t_discharged_c - phi * self.dT_design_k)

    def inlet_temperature_c(self, t_port_c: float) -> float:
        """Inlet temperature the tank takes for a port water temperature, degC.

        The port temperature clipped to [t_charged_c, t_discharged_c] (see the module docstring).
        """
        return min(max(float(t_port_c), self.spec.t_charged_c), self.spec.t_discharged_c)

    def _outlet_temperature_c(self, charging: bool) -> float:
        """Temperature of the water that would leave next (non-empty outlet-port layer), degC."""
        if charging:
            return float(self._seg_t[-1] if self._a_kg < self.node_mass_kg else self._seg_t[-2])
        return float(self._seg_t[0] if self._a_kg > 0.0 else self._seg_t[1])

    # ---- limits --------------------------------------------------------------------------------
    def max_charge_kw(self, t_supply_c: float | None = None, dt_s: float | None = None) -> float:
        """Largest charging rate the tank can accept, kW_th (>= 0).

        Without ``dt_s``: the instantaneous limit now, i.e. the minimum of the spec rate limit
        and the port-flow limit with the current warm-end outlet temperature. With ``dt_s``: the
        mean realised rate over the next ``dt_s`` seconds of charging at the spec limit, from a
        dry run of :meth:`step` that leaves the state unchanged and ignores standby gain.
        ``t_supply_c`` defaults to ``t_charged_c``.
        """
        t_sup = self.spec.t_charged_c if t_supply_c is None else float(t_supply_c)
        _check_finite(t_supply_c=t_sup)
        q_max = self.spec.max_charge_kw_th
        if q_max <= 0.0:
            return 0.0
        if dt_s is None:
            d = self._outlet_temperature_c(True) - self.inlet_temperature_c(t_sup)
            if d <= _DT_PORT_MIN_K:
                return 0.0
            return float(min(q_max, self.m_dot_max_charge_kg_s * CP_WATER_KJ_PER_KG_K * d))
        run = self._run(q_max, self.inlet_temperature_c(t_sup), 0.0, self._dt(dt_s), 0.0,
                        clocked=False)
        return max(run.e_port_kj / float(dt_s), 0.0)

    def max_discharge_kw(self, t_return_c: float | None = None, dt_s: float | None = None) -> float:
        """Largest discharging rate (magnitude) the tank can deliver, kW_th (>= 0).

        Without ``dt_s``: the instantaneous limit now, i.e. the minimum of the spec rate limit
        and the port-flow limit with the current cold-end outlet temperature. With ``dt_s``: the
        mean realised rate over the next ``dt_s`` seconds of discharging at the spec limit, from
        a dry run of :meth:`step` that leaves the state unchanged and ignores standby gain.
        ``t_return_c`` defaults to ``t_discharged_c``.
        """
        t_ret = self.spec.t_discharged_c if t_return_c is None else float(t_return_c)
        _check_finite(t_return_c=t_ret)
        q_max = self.spec.max_discharge_kw_th
        if q_max <= 0.0:
            return 0.0
        if dt_s is None:
            d = self.inlet_temperature_c(t_ret) - self._outlet_temperature_c(False)
            if d <= _DT_PORT_MIN_K:
                return 0.0
            return float(min(q_max, self.m_dot_max_discharge_kg_s * CP_WATER_KJ_PER_KG_K * d))
        run = self._run(-q_max, self.inlet_temperature_c(t_ret), 0.0, self._dt(dt_s), 0.0,
                        clocked=False)
        return max(-run.e_port_kj / float(dt_s), 0.0)

    @staticmethod
    def _dt(dt_s: float) -> float:
        _check_finite(dt_s=dt_s)
        if dt_s <= 0.0:
            raise ValueError("dt_s must be positive")
        return float(dt_s)

    # ---- dynamics ------------------------------------------------------------------------------
    def _run(
        self, q_req: float, t_in: float, t_amb: float, dt_s: float, k_gain: float,
        *, clocked: bool = True,
    ) -> _Run:
        """Integrate the Lagrangian state for ``dt_s`` s without committing it.

        Sub-steps end when the interval ends, when the outlet-port layer is used up (so within a
        sub-step the outlet temperature, and with it the mass flow, is constant) and, if
        ``clocked``, at every tick of the gain clock (multiples of ``gain_substep_s`` since
        construction). The ticks make the result independent of how callers split time.
        """
        cp = CP_WATER_KJ_PER_KG_K
        m_node = self.node_mass_kg
        charging = q_req > 0.0
        m_max = self.m_dot_max_charge_kg_s if charging else self.m_dot_max_discharge_kg_s
        g = self.gain_substep_s
        t = self._seg_t.copy()
        a = self._a_kg
        phase = self._phase_s
        remaining = dt_s
        e_port = e_gain = m_moved = m_t_out = 0.0
        while remaining > 0.0:
            # length of this sub-step before the outlet-layer check: up to the next clock tick
            span = min(remaining, g - phase) if clocked else remaining
            # make sure the outlet-port layer holds water; shifting does not change temps_c
            if charging and a >= m_node:
                t = np.concatenate(([t[0]], t[:-1]))   # new empty layer opens at the cold end
                a = 0.0
            elif not charging and a <= 0.0:
                t = np.concatenate((t[1:], [t[-1]]))   # new empty layer opens at the warm end
                a = m_node
            if charging:
                t_out, avail = float(t[-1]), m_node - a
                d_port = t_out - t_in
            else:
                t_out, avail = float(t[0]), a
                d_port = t_in - t_out
            if q_req == 0.0 or d_port <= _DT_PORT_MIN_K:
                m_dot = 0.0
            else:
                m_dot = min(abs(q_req) / (cp * d_port), m_max)

            if m_dot > 0.0 and avail <= m_dot * span:
                h, dm = avail / m_dot, avail          # outlet layer used up within the span
            else:
                h, dm = span, m_dot * span
            if dm > 0.0:
                if charging:                          # inflow joins the cold-end partial layer
                    t[0] = (a * t[0] + dm * t_in) / (a + dm)
                    a = m_node if dm == avail else a + dm
                else:                                 # inflow joins the warm-end partial layer
                    m_warm = m_node - a
                    t[-1] = (m_warm * t[-1] + dm * t_in) / (m_warm + dm)
                    a = 0.0 if dm == avail else a - dm
                e_port += dm * cp * d_port * (1.0 if charging else -1.0)
                m_moved += dm
                m_t_out += dm * t_out
            masses = self._masses(a)
            if k_gain > 0.0 and h > 0.0:
                t_new = t_amb + (t - t_amb) * math.exp(-k_gain * h)
                e_gain += float(np.sum(masses * cp * (t_new - t)))
                t = t_new
            t = mix_inversions(t, masses)
            remaining = 0.0 if h >= remaining * (1.0 - _CLOCK_TOL) else remaining - h
            if clocked:
                phase += h
                if phase >= g * (1.0 - _CLOCK_TOL):
                    phase = 0.0                       # clock tick reached
        return _Run(t_seg=t, a_kg=a, e_port_kj=e_port, e_gain_kj=e_gain, m_moved_kg=m_moved,
                    m_t_out=m_t_out, phase_s=phase)

    def step(
        self,
        q_tes_kw: float,
        t_supply_c: float,
        t_return_c: float,
        t_ambient_c: float,
        dt_s: float,
    ) -> TankStepResult:
        """Advance the tank by ``dt_s`` seconds.

        Args:
            q_tes_kw: requested port heat rate, kW_th (+ charging, - discharging).
            t_supply_c: chiller supply temperature entering the cold end when charging, degC.
            t_return_c: loop return temperature entering the warm end when discharging, degC.
            t_ambient_c: ambient temperature around the tank, degC.
            dt_s: interval length, s. Results do not depend on how an interval is split.
        """
        _check_finite(q_tes_kw=q_tes_kw, t_supply_c=t_supply_c, t_return_c=t_return_c,
                      t_ambient_c=t_ambient_c, dt_s=dt_s)
        if dt_s <= 0.0:
            raise ValueError("dt_s must be positive")
        s = self.spec
        q_req = min(max(float(q_tes_kw), -s.max_discharge_kw_th), s.max_charge_kw_th)
        charging = q_req > 0.0
        t_in = self.inlet_temperature_c(t_supply_c if charging else t_return_c)
        run = self._run(q_req, t_in, float(t_ambient_c), float(dt_s), self.k_standby_per_s)
        self._seg_t, self._a_kg, self._phase_s = run.t_seg, run.a_kg, run.phase_s

        q_real = run.e_port_kj / dt_s
        if run.m_moved_kg > 0.0:
            t_leave = run.m_t_out / run.m_moved_kg
        else:
            t_leave = self._outlet_temperature_c(charging)
        return TankStepResult(
            q_tes_kw=q_real,
            q_request_kw=q_req,
            t_inlet_c=t_in,
            t_leave_c=t_leave,
            t_top_c=self._outlet_temperature_c(False),
            t_bottom_c=self._outlet_temperature_c(True),
            m_flow_kg_s=run.m_moved_kg / dt_s,
            q_standby_kw=run.e_gain_kj / dt_s,
            soc=self.soc(),
            limited=abs(q_real) < abs(q_req) * 0.995 - 1e-9,
        )
