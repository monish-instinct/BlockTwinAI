"""Water-cooled centrifugal chillers and the local chiller-plant controller (PLC logic).

Performance model (DOE-2 / EnergyPlus ``Chiller:Electric:EIR`` form)
--------------------------------------------------------------------
For one chiller with rated capacity ``Q_ref`` [kW_th] and rated COP ``ref_cop`` [-]::

    cap_avail = Q_ref * cap_ft(t_chws, t_cws)                               [kW_th]
    plr       = q / cap_avail                                               [-]
    p_comp    = cap_avail / ref_cop * eir_ft(t_chws, t_cws) * eir_fplr(plr)  [kW]
    cop       = q / p_comp                                                  [-]

``t_chws`` is the leaving chilled-water (supply) temperature and ``t_cws`` the entering
condenser-water temperature, both in degC. ``cap_ft`` and ``eir_ft`` are biquadratics,
``eir_fplr`` is a quadratic. All three are renormalised so that ``cap_ft = eir_ft = 1`` at the
spec reference point (``ref_t_chws_c``, ``ref_t_cws_c``) and ``eir_fplr(1) = 1``; hence the COP at
reference conditions and full load is exactly ``ref_cop``.

Below ``min_plr`` a running chiller cannot unload further and cycles between off and ``min_plr``.
It still delivers the requested (time-averaged) load, at a cycling power penalty taken from the
AHRI Standard 550/590 degradation coefficient::

    LF  = plr / min_plr                         (fraction of time on, 0..1)
    C_D = 1.13 - 0.13 * LF                      (1.13 at LF -> 0, 1.0 at LF = 1)
    p_comp = C_D * LF * p_comp(min_plr)

so power is continuous at ``min_plr`` and monotonic in load, and the cycling COP falls from
``COP(min_plr)`` to ``COP(min_plr) / 1.13`` as the load goes to zero.

Trends (checked in tests/plant/test_chiller.py): at any fixed part-load ratio, and at any fixed
load that keeps the unit at or above ``min_plr``, COP rises with ``t_chws`` and falls with the
condenser-water (wet-bulb) temperature; COP falls with wet bulb at every fixed load. In the
cycling regime at condenser water above ~30 degC a warmer ``t_chws`` can lower COP by < 0.2 %
(the larger capacity cycles more), an artefact of the EIR form, not a modelling choice.

Condenser fouling (a fraction ``f`` in 0..1, set by the fault injector) multiplies the COP by
``1 - loss * f`` (equivalently divides compressor power by ``1 - loss * f``), with ``loss =
spec.faults.chiller_fouling_cop_loss``: a fully fouled chiller loses ``loss`` of its COP.
Capacity is not derated by fouling.

Sign conventions: all cooling rates are positive kW_th delivered to the chilled-water loop; all
electric powers are positive kW drawn from the site bus.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from veritwin.spec import Chillers, PlantSpec

FloatOrArray = float | np.ndarray

# ---- published curve set ------------------------------------------------------------------------
# Generic water-cooled centrifugal chiller curves: ASHRAE Standard 90.1 Appendix G (Performance
# Rating Method) "Path A, all sizes" centrifugal set in SI units, as tabulated in the CBECC-Com
# S901G performance-curve appendix (Appendix_3.7_PerformanceCurves-S901G.xlsx) and distributed by
# NREL openstudio-standards in
#   lib/openstudio-standards/standards/ashrae_90_1/data/ashrae_90_1.curves.json
# under the names
#   ChlrWtrCentPathAAllQRatio_fTchwsTcwsSI    (cap_ft)
#   ChlrWtrCentPathAAllEIRRatio_fTchwsTcwsSI  (eir_ft)
#   ChlrWtrCentPathAAllEIRRatio_fQRatio       (eir_fplr)
# Biquadratic form: c0 + c1*x + c2*x^2 + c3*y + c4*y^2 + c5*x*y with x = t_chws, y = t_cws (degC).
# Published fit range: t_chws 4.44..12.22 degC, t_cws 15.56..29.44 degC, PLR 0.1..1.0.
# The raw curves evaluate to ~1.00 at AHRI 550/590 rating conditions (6.67 / 29.44 degC); we
# renormalise them at the spec reference point.
CAP_FT_COEFFS: tuple[float, ...] = (0.364691, -0.030521, -0.00193, 0.066374, -0.001892, 0.003111)
EIR_FT_COEFFS: tuple[float, ...] = (0.658643, -0.025339, 0.000991, 0.012801, 0.000171, -0.000301)
EIR_FPLR_COEFFS: tuple[float, ...] = (0.222149, 0.503156, 0.256905)

# Input ranges. t_chws and PLR are clamped to the published fit range (as EnergyPlus does with
# curve limits). Condenser water in = wet bulb + approach reaches ~31-32 degC in Vellore, above the
# published 29.44 degC limit, so for t_cws above T_CWS_FIT_MAX_C both biquadratics are extended
# along their tangent in t_cws (linear extrapolation, bounded slope, no quadratic run-away) up to
# a hard clamp of T_CWS_CURVE_RANGE_C[1]. In that band EIR keeps rising and capacity keeps falling.
T_CHWS_CURVE_RANGE_C: tuple[float, float] = (4.44, 12.22)
T_CWS_CURVE_RANGE_C: tuple[float, float] = (15.56, 35.0)
T_CWS_FIT_MAX_C = 29.44
PLR_CURVE_RANGE: tuple[float, float] = (0.1, 1.0)

# AHRI 550/590 cycling degradation coefficient C_D = CD_INTERCEPT + CD_SLOPE * LF.
CD_INTERCEPT = 1.13
CD_SLOPE = -0.13

# Condenser-water flow: AHRI 550/590 standard rating flow of 3.0 gpm per ton of refrigeration
# (0.0538 kg/s per kW_th of rated capacity, water at ~1 kg/L). Used only to report the leaving
# condenser-water temperature; constant-flow condenser pump while the chiller is on.
CONDENSER_FLOW_KG_S_PER_KW = 3.0 * 0.0630902 / 3.51685
CP_WATER_KJ_PER_KG_K = 4.186


def _biquadratic(c: Sequence[float], x: FloatOrArray, y: FloatOrArray) -> FloatOrArray:
    return c[0] + c[1] * x + c[2] * x * x + c[3] * y + c[4] * y * y + c[5] * x * y


def _biquadratic_ext(c: Sequence[float], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Biquadratic in (x, y) with tangent (linear) extrapolation in y above T_CWS_FIT_MAX_C."""
    y_hi = T_CWS_FIT_MAX_C
    inside = _biquadratic(c, x, np.minimum(y, y_hi))
    slope = c[3] + 2.0 * c[4] * y_hi + c[5] * x
    return np.asarray(inside + slope * np.maximum(y - y_hi, 0.0))


def _quadratic(c: Sequence[float], x: FloatOrArray) -> FloatOrArray:
    return c[0] + c[1] * x + c[2] * x * x


def _out(v: np.ndarray) -> FloatOrArray:
    """Return a Python float for 0-d results, the array otherwise."""
    return float(v) if np.ndim(v) == 0 else v


def _check_finite(**values: float) -> None:
    for name, v in values.items():
        if not math.isfinite(v):
            raise ValueError(f"{name} must be finite, got {v!r}")


class ChillerCurves:
    """The EIR curve set, renormalised at a reference point.

    Args:
        ref_t_chws_c: reference leaving chilled-water temperature, degC.
        ref_t_cws_c: reference entering condenser-water temperature, degC.
    """

    def __init__(
        self,
        ref_t_chws_c: float,
        ref_t_cws_c: float,
        cap_ft_coeffs: Sequence[float] = CAP_FT_COEFFS,
        eir_ft_coeffs: Sequence[float] = EIR_FT_COEFFS,
        eir_fplr_coeffs: Sequence[float] = EIR_FPLR_COEFFS,
    ) -> None:
        self.ref_t_chws_c = float(ref_t_chws_c)
        self.ref_t_cws_c = float(ref_t_cws_c)
        self.cap_ft_coeffs = tuple(float(c) for c in cap_ft_coeffs)
        self.eir_ft_coeffs = tuple(float(c) for c in eir_ft_coeffs)
        self.eir_fplr_coeffs = tuple(float(c) for c in eir_fplr_coeffs)
        x, y = self._clamp_t(np.asarray(self.ref_t_chws_c), np.asarray(self.ref_t_cws_c))
        self._cap_norm = float(_biquadratic_ext(self.cap_ft_coeffs, x, y))
        self._eir_norm = float(_biquadratic_ext(self.eir_ft_coeffs, x, y))
        self._plr_norm = float(_quadratic(self.eir_fplr_coeffs, 1.0))

    @classmethod
    def from_spec(cls, chillers: Chillers) -> ChillerCurves:
        return cls(chillers.ref_t_chws_c, chillers.ref_t_cws_c)

    @staticmethod
    def _clamp_t(t_chws_c: FloatOrArray, t_cws_c: FloatOrArray) -> tuple[np.ndarray, np.ndarray]:
        x = np.clip(np.asarray(t_chws_c, dtype=np.float64), *T_CHWS_CURVE_RANGE_C)
        y = np.clip(np.asarray(t_cws_c, dtype=np.float64), *T_CWS_CURVE_RANGE_C)
        return x, y

    def cap_ft(self, t_chws_c: FloatOrArray, t_cws_c: FloatOrArray) -> FloatOrArray:
        """Available-capacity ratio (-) vs leaving CHW and entering condenser water (degC)."""
        x, y = self._clamp_t(t_chws_c, t_cws_c)
        return _out(_biquadratic_ext(self.cap_ft_coeffs, x, y) / self._cap_norm)

    def eir_ft(self, t_chws_c: FloatOrArray, t_cws_c: FloatOrArray) -> FloatOrArray:
        """Full-load EIR ratio (-) vs leaving CHW and entering condenser water (degC)."""
        x, y = self._clamp_t(t_chws_c, t_cws_c)
        return _out(_biquadratic_ext(self.eir_ft_coeffs, x, y) / self._eir_norm)

    def eir_fplr(self, plr: FloatOrArray) -> FloatOrArray:
        """Part-load EIR ratio (-) vs part-load ratio (-); input clipped to the fit range."""
        p = np.clip(np.asarray(plr, dtype=np.float64), *PLR_CURVE_RANGE)
        return _out(_quadratic(self.eir_fplr_coeffs, p) / self._plr_norm)


@dataclass(frozen=True)
class ChillerOperatingPoint:
    """Result of running one chiller for a requested load at given water temperatures."""

    q_kw_th: float            # cooling delivered, kW_th
    q_shortfall_kw_th: float  # requested minus delivered (capacity limit), kW_th
    p_kw: float               # compressor electric power, kW
    cop: float                # q / p (nan when nothing is delivered)
    plr: float                # q / cap_avail, -
    cap_avail_kw_th: float    # available capacity at these temperatures, kW_th
    cycling: bool             # True when 0 < plr < min_plr (on/off cycling)
    t_chws_c: float           # leaving chilled-water temperature (applied setpoint), degC
    t_cws_in_c: float         # entering condenser-water temperature, degC
    t_cws_out_c: float        # leaving condenser-water temperature, degC


class ChillerUnit:
    """One water-cooled centrifugal chiller (performance only; on/off timers live in the plant).

    Args:
        chillers: the ``spec.chillers`` block.
        fouling_cop_loss: fractional COP loss at full fouling
            (``spec.faults.chiller_fouling_cop_loss``).
        fouling: initial fouling fraction, 0..1.
        name: label, e.g. ``"chiller1"``.
    """

    def __init__(
        self,
        chillers: Chillers,
        *,
        fouling_cop_loss: float = 0.0,
        fouling: float = 0.0,
        name: str = "chiller",
    ) -> None:
        if not 0.0 <= fouling_cop_loss < 1.0:
            raise ValueError("fouling_cop_loss must be in [0, 1)")
        self.spec = chillers
        self.name = name
        self.curves = ChillerCurves.from_spec(chillers)
        self.fouling_cop_loss = float(fouling_cop_loss)
        self._fouling = 0.0
        self.fouling = fouling
        self._m_cw_kg_s = CONDENSER_FLOW_KG_S_PER_KW * chillers.capacity_kw_th

    # ---- fouling -------------------------------------------------------------------------------
    @property
    def fouling(self) -> float:
        """Condenser fouling fraction, 0 (clean) .. 1 (fully fouled)."""
        return self._fouling

    @fouling.setter
    def fouling(self, value: float) -> None:
        _check_finite(fouling=value)
        self._fouling = min(max(float(value), 0.0), 1.0)

    @property
    def cop_multiplier(self) -> float:
        """COP multiplier from fouling, ``1 - loss * fouling`` (-)."""
        return 1.0 - self.fouling_cop_loss * self._fouling

    # ---- steady-state performance ------------------------------------------------------------
    def applied_t_chws_c(self, t_chws_set_c: FloatOrArray) -> FloatOrArray:
        """Leaving chilled-water temperature the unit holds: setpoint clipped to spec bounds."""
        return _out(np.clip(np.asarray(t_chws_set_c, dtype=np.float64),
                            self.spec.t_chws_min_c, self.spec.t_chws_max_c))

    def available_capacity_kw(self, t_chws_c: FloatOrArray, t_cws_c: FloatOrArray) -> FloatOrArray:
        """Available cooling capacity, kW_th, at leaving CHW / entering condenser water (degC)."""
        return _out(self.spec.capacity_kw_th * np.asarray(self.curves.cap_ft(t_chws_c, t_cws_c)))

    def compressor_power_kw(
        self, q_kw_th: FloatOrArray, t_chws_c: FloatOrArray, t_cws_c: FloatOrArray
    ) -> FloatOrArray:
        """Compressor electric power, kW, to deliver ``q_kw_th`` (clipped to [0, capacity]).

        Uses the EIR model above ``min_plr`` and the AHRI 550/590 cycling penalty below it.
        """
        cap = np.asarray(self.available_capacity_kw(t_chws_c, t_cws_c))
        q = np.clip(np.asarray(q_kw_th, dtype=np.float64), 0.0, cap)
        plr = q / cap
        p_full = cap / self.spec.ref_cop * np.asarray(self.curves.eir_ft(t_chws_c, t_cws_c))
        min_plr = self.spec.min_plr
        p_loaded = p_full * np.asarray(self.curves.eir_fplr(plr))
        if min_plr > 0.0:
            lf = np.clip(plr / min_plr, 0.0, 1.0)
            p_min = p_full * float(self.curves.eir_fplr(min_plr))
            p_cycling = (CD_INTERCEPT + CD_SLOPE * lf) * lf * p_min
            p = np.where(plr < min_plr, p_cycling, p_loaded)
        else:
            p = np.where(plr > 0.0, p_loaded, 0.0)
        return _out(p / self.cop_multiplier)

    def cop(
        self, q_kw_th: FloatOrArray, t_chws_c: FloatOrArray, t_cws_c: FloatOrArray
    ) -> FloatOrArray:
        """COP (-) delivering ``q_kw_th``; nan where nothing is delivered."""
        cap = np.asarray(self.available_capacity_kw(t_chws_c, t_cws_c))
        q = np.clip(np.asarray(q_kw_th, dtype=np.float64), 0.0, cap)
        p = np.asarray(self.compressor_power_kw(q, t_chws_c, t_cws_c))
        with np.errstate(divide="ignore", invalid="ignore"):
            c = np.where(p > 0.0, q / np.where(p > 0.0, p, 1.0), np.nan)
        return _out(c)

    def condenser_leaving_c(self, q_kw_th: float, p_kw: float, t_cws_in_c: float) -> float:
        """Leaving condenser-water temperature, degC: heat rejected = q + p at rating flow."""
        return t_cws_in_c + (q_kw_th + p_kw) / (self._m_cw_kg_s * CP_WATER_KJ_PER_KG_K)

    def operate(
        self, q_request_kw_th: float, t_chws_set_c: float, t_cws_in_c: float
    ) -> ChillerOperatingPoint:
        """Run the (already on) unit for one interval at a requested load.

        Args:
            q_request_kw_th: requested cooling, kW_th (>= 0).
            t_chws_set_c: chilled-water supply setpoint, degC (clipped to spec bounds).
            t_cws_in_c: entering condenser-water temperature, degC.
        """
        _check_finite(q_request_kw_th=q_request_kw_th, t_chws_set_c=t_chws_set_c,
                      t_cws_in_c=t_cws_in_c)
        t_chws = float(self.applied_t_chws_c(t_chws_set_c))
        cap = float(self.available_capacity_kw(t_chws, t_cws_in_c))
        q_req = max(float(q_request_kw_th), 0.0)
        q = min(q_req, cap)
        p = float(self.compressor_power_kw(q, t_chws, t_cws_in_c))
        plr = q / cap
        return ChillerOperatingPoint(
            q_kw_th=q,
            q_shortfall_kw_th=q_req - q,
            p_kw=p,
            cop=q / p if p > 0.0 else math.nan,
            plr=plr,
            cap_avail_kw_th=cap,
            cycling=0.0 < plr < self.spec.min_plr,
            t_chws_c=t_chws,
            t_cws_in_c=float(t_cws_in_c),
            t_cws_out_c=self.condenser_leaving_c(q, p, float(t_cws_in_c)),
        )


@dataclass(frozen=True)
class ChillerPlantStep:
    """What the chiller plant did over one call of ``ChillerPlant.step`` (means over dt)."""

    q_cmd_kw: float                    # command received, clipped to [0, count * capacity], kW_th
    q_ref_kw: float                    # ramp reference: previous planning step's mean output
    q_target_kw: float                 # command after the ramp limit, kW_th
    q_delivered_kw: float              # cooling delivered by all chillers, kW_th
    q_shortfall_kw: float              # q_target - q_delivered (staging timers / capacity), kW_th
    p_chillers_kw: tuple[float, ...]   # compressor power per chiller, kW
    p_aux_kw: float                    # pumps and tower fans, kW
    on: tuple[int, ...]                # 0/1 per chiller (enabled) during the interval
    q_units_kw: tuple[float, ...]      # cooling delivered per chiller, kW_th
    plr: tuple[float, ...]             # part-load ratio per chiller (0 when off)
    cop: tuple[float, ...]             # COP per chiller (nan when off or unloaded)
    cycling: tuple[bool, ...]          # True where a running unit cycles below min_plr
    cap_avail_kw: tuple[float, ...]    # available capacity per chiller at current temperatures
    t_chws_c: float                    # applied chilled-water supply setpoint, degC
    t_cws_in_c: float                  # condenser water in = wet bulb + approach, degC
    t_cws_out_c: tuple[float, ...]     # leaving condenser water per chiller (= in when off), degC
    dt_s: float                        # interval length, s

    @property
    def p_compressors_kw(self) -> float:
        return float(sum(self.p_chillers_kw))

    @property
    def p_total_kw(self) -> float:
        """Compressors plus auxiliaries, kW."""
        return self.p_compressors_kw + self.p_aux_kw

    @property
    def n_on(self) -> int:
        return int(sum(self.on))


class ChillerPlant:
    """Local chiller-plant controller: staging, timers, ramp limit and equal load sharing.

    Each call to :meth:`step` represents an interval ``dt_s`` during which the staging decision
    made at the start of the interval holds. Logic:

    1. Clip the command to ``[0, count * capacity_kw_th]``.
    2. Ramp limit, applied per planning step (``step_minutes``) whatever the call length: the
       plant keeps a clock from :meth:`reset`. A call that starts a new planning step fixes the
       band ``q_ref +/- ramp_kw_th_per_step``, where ``q_ref`` is the time-mean *delivered*
       output over the previous planning step (``q_prev_kw`` at reset). Every call within the
       step clips its command to that band. Fifteen 60 s calls with one command therefore give
       the same target, and the same step-mean output, as one 900 s call. This is the definition
       the twin's ``chiller_ramp`` constraint uses, ``|q_ch[t] - q_ch_prev| <= ramp``, with
       ``q_ch`` the step mean that ``Measurement.q_ch_kw`` reports. Exact when ``dt_s`` divides
       the planning step. A call that straddles a step boundary counts towards the step in
       which it starts. A call of several steps' length is one group and is bounded by one ramp.
    3. Staging: the number of units needed is ``ceil(target / available capacity per unit)``.
       Units start in order of fewest run hours and stop in order of most run hours, but a unit
       can only start after ``min_off_minutes`` off and only stop after ``min_on_minutes`` on
       (timers in seconds). A unit held on by its minimum-on timer stays enabled (aux power
       drawn) and shares the load; at zero load its compressor is cycled off.
    4. The target is split equally among running units; each delivers up to its capacity.
       Anything not delivered is reported as ``q_shortfall_kw``.
    5. Aux power = ``aux_kw_per_chiller_on`` per enabled unit. Condenser water in = wet bulb +
       ``tower_approach_k``.

    Args:
        spec: plant specification.
        q_prev_kw: mean chiller output in the planning step before the first call, kW_th (the
            ramp reference of the first step; the twin state ``q_ch_prev_kw``).
        on: initial on/off flags; by default enough units to carry ``q_prev_kw``.
    """

    def __init__(
        self, spec: PlantSpec, *, q_prev_kw: float = 0.0, on: Sequence[bool] | None = None
    ) -> None:
        self.spec = spec
        self.cfg = spec.chillers
        self.step_s = spec.time.step_minutes * 60.0
        self.units = [
            ChillerUnit(self.cfg, fouling_cop_loss=spec.faults.chiller_fouling_cop_loss,
                        name=f"chiller{i + 1}")
            for i in range(self.cfg.count)
        ]
        self._min_on_s = self.cfg.min_on_minutes * 60.0
        self._min_off_s = self.cfg.min_off_minutes * 60.0
        self.reset(q_prev_kw=q_prev_kw, on=on)

    # ---- state ---------------------------------------------------------------------------------
    def reset(self, q_prev_kw: float = 0.0, on: Sequence[bool] | None = None) -> None:
        """Reset timers, the step clock and the ramp reference.

        Timers start satisfied (free to switch). The step clock restarts at 0, so the first
        call starts a planning step whose ramp reference is ``q_prev_kw`` (kW_th).
        """
        _check_finite(q_prev_kw=q_prev_kw)
        n = self.cfg.count
        q_prev = min(max(float(q_prev_kw), 0.0), self.cfg.total_capacity_kw_th)
        if on is None:
            n_on = min(n, math.ceil(q_prev / self.cfg.capacity_kw_th - 1e-9)) if q_prev > 0 else 0
            on = [i < n_on for i in range(n)]
        if len(on) != n:
            raise ValueError(f"on must have {n} entries")
        self._on = [bool(v) for v in on]
        self._t_state_s = [self._min_on_s if v else self._min_off_s for v in self._on]
        self._run_s = [0.0] * n
        self._starts = [0] * n
        # ramp bookkeeping: clock since reset, active planning step, its reference and the
        # delivered energy / time accumulated by the calls made in it
        self._clock_s = 0.0
        self._group_step: int | None = None
        self._q_ref = q_prev
        self._acc_q_s = 0.0   # kW_th * s
        self._acc_s = 0.0     # s
        self._q_last = q_prev

    def _step_index(self, clock_s: float) -> int:
        """Planning-step index containing ``clock_s`` (s since reset), tolerant to round-off."""
        return math.floor(clock_s / self.step_s + 1e-9)

    @property
    def on(self) -> tuple[int, ...]:
        return tuple(int(v) for v in self._on)

    @property
    def q_prev_kw(self) -> float:
        """Ramp reference of the planning step the next call belongs to, kW_th.

        On a step boundary (e.g. after the 15th 60 s call, or after any 900 s call) this is the
        mean delivered output over the step just completed: the twin's ``q_ch_prev_kw``.
        """
        if (self._group_step is not None and self._acc_s > 0.0
                and self._step_index(self._clock_s) != self._group_step):
            return self._acc_q_s / self._acc_s
        return self._q_ref

    @property
    def q_last_kw(self) -> float:
        """Cooling delivered in the last call, kW_th."""
        return self._q_last

    @property
    def ramp_band_kw(self) -> tuple[float, float]:
        """Band (low, high), kW_th, the next call's target is clipped to (before capacity)."""
        r = self.cfg.ramp_kw_th_per_step
        q = self.q_prev_kw
        return max(q - r, 0.0), min(q + r, self.cfg.total_capacity_kw_th)

    @property
    def time_in_state_s(self) -> tuple[float, ...]:
        """Seconds each unit has been in its current on/off state."""
        return tuple(self._t_state_s)

    @property
    def run_hours(self) -> tuple[float, ...]:
        return tuple(s / 3600.0 for s in self._run_s)

    @property
    def starts(self) -> tuple[int, ...]:
        return tuple(self._starts)

    def set_fouling(self, index: int, fouling: float) -> None:
        """Set the fouling fraction (0..1) of chiller ``index`` (0-based)."""
        self.units[index].fouling = fouling

    def condenser_water_in_c(self, t_wb_c: float) -> float:
        """Entering condenser-water temperature, degC: wet bulb + tower approach."""
        return float(t_wb_c) + self.cfg.tower_approach_k

    # ---- control ------------------------------------------------------------------------------
    def _stage(self, n_des: int) -> list[bool]:
        on = list(self._on)
        n_on = sum(on)
        if n_des > n_on:
            cands = [i for i in range(len(on))
                     if not on[i] and self._t_state_s[i] >= self._min_off_s - 1e-9]
            cands.sort(key=lambda i: (self._run_s[i], i))
            for i in cands[: n_des - n_on]:
                on[i] = True
        elif n_des < n_on:
            cands = [i for i in range(len(on))
                     if on[i] and self._t_state_s[i] >= self._min_on_s - 1e-9]
            cands.sort(key=lambda i: (-self._run_s[i], i))
            for i in cands[: n_on - n_des]:
                on[i] = False
        return on

    def step(
        self,
        q_cmd_kw: float,
        t_chws_set_c: float,
        t_wb_c: float,
        dt_s: float | None = None,
        fouling: Sequence[float] | None = None,
    ) -> ChillerPlantStep:
        """Apply a total cooling command for one interval.

        Args:
            q_cmd_kw: total chiller cooling command, kW_th.
            t_chws_set_c: chilled-water supply setpoint, degC (clipped to spec bounds).
            t_wb_c: outdoor wet-bulb temperature, degC.
            dt_s: interval length, s (default one planning step).
            fouling: optional fouling fraction per chiller (0..1) to apply before running.
        """
        dt = self.step_s if dt_s is None else float(dt_s)
        _check_finite(q_cmd_kw=q_cmd_kw, t_chws_set_c=t_chws_set_c, t_wb_c=t_wb_c, dt_s=dt)
        if dt <= 0.0:
            raise ValueError("dt_s must be positive")
        if fouling is not None:
            if len(fouling) != len(self.units):
                raise ValueError(f"fouling must have {len(self.units)} entries")
            for unit, f in zip(self.units, fouling, strict=True):
                unit.fouling = f

        cfg = self.cfg
        q_cmd = min(max(float(q_cmd_kw), 0.0), cfg.total_capacity_kw_th)
        # ramp band: fixed once per planning step from the previous step's mean output
        j = self._step_index(self._clock_s)
        if self._group_step is None or j != self._group_step:
            self._q_ref = self.q_prev_kw
            self._group_step = j
            self._acc_q_s = self._acc_s = 0.0
        q_lo, q_hi = self.ramp_band_kw
        q_target = min(max(q_cmd, q_lo), q_hi)

        t_cws_in = self.condenser_water_in_c(t_wb_c)
        t_chws = float(self.units[0].applied_t_chws_c(t_chws_set_c))
        cap_unit = [float(u.available_capacity_kw(t_chws, t_cws_in)) for u in self.units]

        n_des = 0
        if q_target > 1e-9:
            n_des = min(cfg.count, math.ceil(q_target / min(cap_unit) - 1e-9))
        new_on = self._stage(n_des)
        running = [i for i, v in enumerate(new_on) if v]

        q_units = [0.0] * cfg.count
        p_units = [0.0] * cfg.count
        plr = [0.0] * cfg.count
        cop = [math.nan] * cfg.count
        cyc = [False] * cfg.count
        t_out = [t_cws_in] * cfg.count
        if running:
            q_each = q_target / len(running)
            for i in running:
                op = self.units[i].operate(q_each, t_chws, t_cws_in)
                q_units[i], p_units[i], plr[i] = op.q_kw_th, op.p_kw, op.plr
                cop[i], cyc[i], t_out[i] = op.cop, op.cycling, op.t_cws_out_c
        q_delivered = float(sum(q_units))

        # timers: a unit that changed state has been in its new state for dt seconds
        for i, v in enumerate(new_on):
            if v != self._on[i]:
                self._t_state_s[i] = dt
                if v:
                    self._starts[i] += 1
            else:
                self._t_state_s[i] += dt
            if v:
                self._run_s[i] += dt
        self._on = new_on
        self._q_last = q_delivered
        self._acc_q_s += q_delivered * dt
        self._acc_s += dt
        self._clock_s += dt

        return ChillerPlantStep(
            q_cmd_kw=q_cmd,
            q_ref_kw=self._q_ref,
            q_target_kw=q_target,
            q_delivered_kw=q_delivered,
            q_shortfall_kw=max(q_target - q_delivered, 0.0),
            p_chillers_kw=tuple(p_units),
            p_aux_kw=cfg.aux_kw_per_chiller_on * len(running),
            on=tuple(int(v) for v in new_on),
            q_units_kw=tuple(q_units),
            plr=tuple(plr),
            cop=tuple(cop),
            cycling=tuple(cyc),
            cap_avail_kw=tuple(cap_unit),
            t_chws_c=t_chws,
            t_cws_in_c=t_cws_in,
            t_cws_out_c=tuple(t_out),
            dt_s=dt,
        )
