"""Fault injection and sensor noise for the emulator (contract section B).

Time base
- Event windows use Python slice convention: a ``FaultEvent`` is active at step ``k`` when
  ``start_step <= k < end_step`` (``end_step=None`` means active to the end of the run).
- Steps are indices of the period one injector covers. For a ``DayContext`` that is the day:
  ``0 .. spec.time.horizon_steps - 1`` from 00:00, which is how ``context.scenarios.make_days``
  attaches events (``faults[i]`` belongs to day ``i``, in day-local steps). An event may run past
  the end of its day (``end_step > horizon_steps`` or ``None``).
- Multi-day runs chain one injector per day: ``carry = injector.carry_over()`` at the end of a
  day, then ``FaultInjector(next_day.faults, spec, rng, carry=carry)``. The carry holds the
  fouling already reached, the unfinished part of every fouling ramp, every other event that runs
  past midnight (re-indexed to the new day) and the last reported record (for stuck sensors). A
  chain of day injectors then gives the same answers (fouling to float rounding) as one injector
  queried with absolute steps ``day * horizon_steps + t``.

Fault kinds
- ``chiller_fouling`` (target ``"chiller1"`` .. ``"chiller<count>"``): the fouling fraction rises
  linearly from 0 to ``magnitude`` (0-1) over the event. ``fouling(i, k)`` is the value reached
  at the end of step ``k``: ``magnitude * (k - start + 1) / n`` with ``n = end - start`` steps.
  With ``end_step=None`` the ramp lasts ``spec.faults.chiller_fouling_days`` (1344 steps in the
  reference plant: 14 days of 15 min), so it spans many days and needs the carry above.
  Fouling does not clean itself: after the event it holds ``magnitude``, also across days
  through the carry. Several events on one chiller and the carried level add up (capped at 1).
  The chiller model turns the fraction into a COP loss.
- ``machine_breakdown`` (target a machine id): the machine is held down for the event steps.
- ``sensor_bias`` (target a telemetry tag): ``magnitude`` (in the tag's units) is added.
- ``sensor_stuck`` (target a telemetry tag): the tag repeats the last value it reported before
  the event started (the value of the first faulty step if nothing was reported before, neither
  in this period nor in the carried record).
- ``pv_derate`` (target e.g. ``"pv"``): available PV is multiplied by ``1 - magnitude``;
  overlapping events multiply.

Measurement records are flat ``{tag: value}`` dicts (telemetry tags such as ``p_grid_kw``,
``tes_soc``, ``tes_node01_c``). Recommended order per step in the emulator:
``record = injector.add_sensor_noise(record, rng)`` then
``record = injector.apply_to_measurement(record, t)``, so that a stuck sensor repeats exactly the
same reading and biases ride on top of the noisy value.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from numbers import Real
from typing import Any

import numpy as np

from veritwin.schema import FaultEvent
from veritwin.spec import PlantSpec

CHILLER_FOULING = "chiller_fouling"
MACHINE_BREAKDOWN = "machine_breakdown"
SENSOR_BIAS = "sensor_bias"
SENSOR_STUCK = "sensor_stuck"
PV_DERATE = "pv_derate"
FAULT_KINDS: tuple[str, ...] = (
    CHILLER_FOULING,
    MACHINE_BREAKDOWN,
    SENSOR_BIAS,
    SENSOR_STUCK,
    PV_DERATE,
)

_CHILLER_RE = re.compile(r"^chiller(\d+)$")
# Tags that echo setpoints or commands are digital values, not sensors: never add noise.
_NO_NOISE_PREFIXES: tuple[str, ...] = ("applied", "u_", "sp_", "cmd_")


def sensor_noise_kind(tag: str) -> str | None:
    """Noise class of a telemetry tag: "temperature", "power", "soc" or None (no noise).

    Rules: tags ending in ``_c`` are temperatures (degC, additive); tags ending in ``_kw`` or
    ``_kw_th`` are powers or heat rates (multiplicative); tags ending in ``soc`` are states of
    charge (fraction, additive). Setpoint echoes (prefixes ``applied``, ``u_``, ``sp_``,
    ``cmd_``) and everything else (counters, flags, RH, irradiance) get no noise.
    """
    if tag.startswith(_NO_NOISE_PREFIXES):
        return None
    if tag.endswith("_c"):
        return "temperature"
    if tag.endswith(("_kw", "_kw_th")):
        return "power"
    if tag.endswith("soc"):
        return "soc"
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool | np.bool_)


def is_active(event: FaultEvent, step: int) -> bool:
    """True when ``event`` is active at ``step`` (``start_step <= step < end_step``)."""
    return step >= event.start_step and (event.end_step is None or step < event.end_step)


@dataclass(frozen=True)
class FaultCarry:
    """Fault memory handed from one injector to the next (normally from one day to the next).

    Made by :meth:`FaultInjector.carry_over`; pass it as ``carry=`` to the next injector. It can
    also be built by hand, e.g. ``FaultCarry(fouling=(0.3, 0.0))`` starts a run with chiller 1
    already 30 % fouled.

    fouling: fouling fraction (0-1) per chiller already present at the start of the new period
        (the level reached at the end of the previous one). Empty means all chillers are clean.
    events: events still running (or not yet started) when the previous period ended,
        re-indexed so that step 0 is the first step of the new period. An unfinished fouling ramp
        is carried as its remaining rise only (the part already reached is in ``fouling``).
    last_reported: the last record ``apply_to_measurement`` returned in the previous period, so
        that a stuck sensor keeps repeating the same value across the boundary.
    """

    fouling: tuple[float, ...] = ()
    events: tuple[FaultEvent, ...] = ()
    last_reported: Mapping[str, Any] = field(default_factory=dict)


class FaultInjector:
    """Answers "what is broken at step k" for the emulator and corrupts measurement records.

    Parameters
    ----------
    events: fault events (``veritwin.schema.FaultEvent``) of this period, in this period's step
        indices (day-local for a ``DayContext``); validated against ``spec``.
    spec: plant specification (chiller count, machine ids, fouling ramp, sensor noise).
    rng: default generator for :meth:`add_sensor_noise` when none is passed there.
    carry: optional :class:`FaultCarry` from the previous period's :meth:`carry_over`, so that
        fouling and faults that run past midnight continue instead of resetting each day.

    :meth:`apply_to_measurement` keeps state (the last reported values, for stuck sensors), so
    call it once per step, in step order, with the full telemetry record.
    """

    def __init__(
        self,
        events: Iterable[FaultEvent],
        spec: PlantSpec,
        rng: np.random.Generator | None = None,
        *,
        carry: FaultCarry | None = None,
    ) -> None:
        self.spec = spec
        self.rng = rng
        carry = FaultCarry() if carry is None else carry
        self.events: tuple[FaultEvent, ...] = tuple(carry.events) + tuple(events)
        self._machine_ids = tuple(m.id for m in spec.machines)
        steps_per_day = 24 * 60 / spec.time.step_minutes
        self._default_fouling_steps = max(
            1, round(spec.faults.chiller_fouling_days * steps_per_day)
        )
        for ev in self.events:
            self._validate(ev)
        self._base_fouling = self._validate_base_fouling(carry.fouling)
        self._last_reported: dict[str, Any] = dict(carry.last_reported)
        self._held: dict[int, Any] = {}  # event index -> value a stuck sensor repeats

    # ---- validation ---------------------------------------------------------------------------
    def _validate(self, ev: FaultEvent) -> None:
        if ev.kind not in FAULT_KINDS:
            raise ValueError(f"unknown fault kind {ev.kind!r}; expected one of {FAULT_KINDS}")
        if ev.start_step < 0:
            raise ValueError(f"{ev}: start_step must be >= 0")
        if ev.end_step is not None and ev.end_step <= ev.start_step:
            raise ValueError(f"{ev}: end_step must be > start_step")
        if not math.isfinite(ev.magnitude):
            raise ValueError(f"{ev}: magnitude must be finite")
        if ev.kind == CHILLER_FOULING:
            self._chiller_index(ev.target)
            if not 0.0 <= ev.magnitude <= 1.0:
                raise ValueError(f"{ev}: fouling magnitude must be in [0, 1]")
        elif ev.kind == MACHINE_BREAKDOWN:
            if ev.target not in self._machine_ids:
                raise ValueError(f"{ev}: target must be one of {self._machine_ids}")
        elif ev.kind == PV_DERATE:
            if not 0.0 <= ev.magnitude <= 1.0:
                raise ValueError(f"{ev}: pv_derate magnitude must be in [0, 1]")
        elif not ev.target:
            raise ValueError(f"{ev}: sensor fault needs a telemetry tag as target")

    def _validate_base_fouling(self, fouling: Iterable[float]) -> tuple[float, ...]:
        n = self.spec.chillers.count
        values = tuple(float(f) for f in fouling)
        if not values:
            return (0.0,) * n
        if len(values) != n:
            raise ValueError(f"carried fouling needs {n} entries (one per chiller), got {values}")
        if not all(math.isfinite(f) and 0.0 <= f <= 1.0 for f in values):
            raise ValueError(f"carried fouling must be in [0, 1], got {values}")
        return values

    def _ramp_steps(self, ev: FaultEvent) -> int:
        """Length in steps of a fouling ramp (spec default when the event is open-ended)."""
        return ev.end_step - ev.start_step if ev.end_step is not None else self._default_fouling_steps

    def _chiller_index(self, target: str) -> int:
        """0-based chiller index of a target such as "chiller1" (-> 0)."""
        match = _CHILLER_RE.match(target)
        n = self.spec.chillers.count
        if match is None or not 1 <= int(match.group(1)) <= n:
            names = [f"chiller{i + 1}" for i in range(n)]
            raise ValueError(f"chiller fault target {target!r} must be one of {names}")
        return int(match.group(1)) - 1

    # ---- queries ------------------------------------------------------------------------------
    def active_events(self, step: int) -> tuple[FaultEvent, ...]:
        """Events active at ``step``."""
        return tuple(ev for ev in self.events if is_active(ev, step))

    def fouling(self, chiller_index: int, step: int) -> float:
        """Fouling fraction (0-1) of chiller ``chiller_index`` (0-based) at the end of ``step``."""
        if not 0 <= chiller_index < self.spec.chillers.count:
            raise IndexError(f"chiller_index {chiller_index} out of range")
        total = self._base_fouling[chiller_index]
        for ev in self.events:
            if ev.kind != CHILLER_FOULING or step < ev.start_step:
                continue
            if self._chiller_index(ev.target) != chiller_index:
                continue
            n = self._ramp_steps(ev)
            total += ev.magnitude * min(1.0, (step - ev.start_step + 1) / n)
        return min(total, 1.0)

    def foulings(self, step: int) -> np.ndarray:
        """Fouling fraction of every chiller at ``step``, shape [chillers.count]."""
        return np.array([self.fouling(i, step) for i in range(self.spec.chillers.count)])

    # ---- multi-day runs -----------------------------------------------------------------------
    def carry_over(self, n_steps: int | None = None) -> FaultCarry:
        """Fault memory at the end of this period, for the next period's injector.

        ``n_steps`` is the length of this period in steps (default ``spec.time.horizon_steps``,
        one day); the new period's step 0 is this period's step ``n_steps``. Returns:

        - ``fouling``: :meth:`fouling` per chiller at the end of step ``n_steps - 1``;
        - ``events``: for each fouling ramp still rising, an event from step 0 over its remaining
          steps with its remaining rise (``magnitude * remaining / ramp_steps``), so the ramp
          keeps its slope across midnight; every other event that ends after ``n_steps`` (or is
          open-ended), shifted by ``-n_steps`` and clipped to start at 0;
        - ``last_reported``: the last record :meth:`apply_to_measurement` returned.

        Call it after the period's last record went through :meth:`apply_to_measurement`.
        Chaining ``FaultInjector(next_events, spec, rng, carry=inj.carry_over())`` reproduces a
        single injector queried with absolute steps (fouling to float rounding).
        """
        n = self.spec.time.horizon_steps if n_steps is None else int(n_steps)
        if n < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")
        fouling = tuple(self.fouling(i, n - 1) for i in range(self.spec.chillers.count))
        carried: list[FaultEvent] = []
        for ev in self.events:
            if ev.end_step is not None and ev.end_step <= n:
                continue  # over within this period (a finished fouling ramp is in `fouling`)
            if ev.start_step >= n:  # not started yet: just re-index
                end = None if ev.end_step is None else ev.end_step - n
                carried.append(replace(ev, start_step=ev.start_step - n, end_step=end))
            elif ev.kind == CHILLER_FOULING:
                ramp = self._ramp_steps(ev)
                remaining = ramp - (n - ev.start_step)  # ramp steps still to come, >= 0
                if remaining > 0:
                    carried.append(
                        FaultEvent(
                            CHILLER_FOULING,
                            ev.target,
                            start_step=0,
                            end_step=remaining,
                            magnitude=ev.magnitude * remaining / ramp,
                        )
                    )
            else:  # active across the boundary
                end = None if ev.end_step is None else ev.end_step - n
                carried.append(replace(ev, start_step=0, end_step=end))
        return FaultCarry(
            fouling=fouling, events=tuple(carried), last_reported=dict(self._last_reported)
        )

    def machine_forced_down(self, machine_id: str, step: int) -> bool:
        """True when a ``machine_breakdown`` event holds ``machine_id`` down at ``step``.

        Matches ``veritwin.plant.production.ForcedDownHook``.
        """
        return any(
            ev.kind == MACHINE_BREAKDOWN and ev.target == machine_id and is_active(ev, step)
            for ev in self.events
        )

    def pv_factor(self, step: int) -> float:
        """Multiplier (0-1) on available PV power at ``step``."""
        factor = 1.0
        for ev in self.events:
            if ev.kind == PV_DERATE and is_active(ev, step):
                factor *= 1.0 - ev.magnitude
        return float(min(max(factor, 0.0), 1.0))

    # ---- measurement corruption ---------------------------------------------------------------
    def apply_to_measurement(self, record: Mapping[str, Any], step: int) -> dict[str, Any]:
        """Return a copy of ``record`` with the sensor faults active at ``step`` applied.

        Bias is applied first, then stuck sensors replace the value with the held one.
        Raises ``KeyError`` if an active sensor fault names a tag missing from ``record``.
        """
        out = dict(record)
        for idx, ev in enumerate(self.events):
            if ev.kind not in (SENSOR_BIAS, SENSOR_STUCK):
                continue
            if not is_active(ev, step):
                self._held.pop(idx, None)
                continue
            if ev.target not in out:
                raise KeyError(f"sensor fault target {ev.target!r} is not a tag in the record")
            if ev.kind == SENSOR_BIAS:
                out[ev.target] = out[ev.target] + ev.magnitude
        for idx, ev in enumerate(self.events):
            if ev.kind == SENSOR_STUCK and is_active(ev, step):
                if idx not in self._held:
                    self._held[idx] = self._last_reported.get(ev.target, out[ev.target])
                out[ev.target] = self._held[idx]
        self._last_reported = dict(out)
        return out

    def add_sensor_noise(
        self, record: Mapping[str, Any], rng: np.random.Generator | None = None
    ) -> dict[str, Any]:
        """Return a copy of ``record`` with Gaussian sensor noise from ``spec.faults.sensor_noise``.

        Temperatures (degC): ``+ N(0, temperature_c)``. Powers and heat rates (kW, kW_th):
        ``* (1 + N(0, power_frac))``, so zero stays zero and the sign is kept. SOC (fraction):
        ``+ N(0, soc_abs)``, clipped to [0, 1]. Tags are classified by :func:`sensor_noise_kind`;
        non-numeric and NaN values pass through unchanged.
        """
        gen = rng if rng is not None else self.rng
        if gen is None:
            raise ValueError("add_sensor_noise needs a numpy Generator (none given to __init__)")
        noise = self.spec.faults.sensor_noise
        out = dict(record)
        for tag, value in record.items():
            kind = sensor_noise_kind(tag)
            if kind is None or not _is_number(value) or not math.isfinite(float(value)):
                continue
            v = float(value)
            if kind == "temperature":
                out[tag] = v + float(gen.normal(0.0, noise.temperature_c))
            elif kind == "power":
                out[tag] = v * (1.0 + float(gen.normal(0.0, noise.power_frac)))
            else:
                out[tag] = min(max(v + float(gen.normal(0.0, noise.soc_abs)), 0.0), 1.0)
        return out
