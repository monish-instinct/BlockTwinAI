"""Production line: SimPy model of the three machines in ``spec.machines`` (contract section B).

One call to :meth:`ProductionLine.advance` simulates one planning step
(``spec.time.step_minutes``, 15 min) with SimPy, time unit = 1 minute. Results are reported at
1-minute resolution (per-minute power and heat profiles) and as step means.

Behaviour per machine and step
- Command: a run fraction ``r`` in [0, 1]. The local controller runs the machine for
  ``round(step_minutes * r)`` minutes from the start of the step, then idles it
  (Python ``round``, i.e. half to even, exactly as the contract writes it).
- Interlocks: outside the day's allowed window (``day.allowed_steps[machine_id][t]``, built from
  ``allowed_hours``) the run fraction is forced to 0. A machine that is down (random breakdown
  under repair, or forced down by a fault hook) cannot run.
- Breakdowns: the failure clock only advances while the machine runs. Running time to failure is
  exponential with mean ``mtbf_hours``; repair time is exponential with mean ``mttr_hours`` and
  elapses in wall-clock time (also while the machine is commanded idle or the window is closed).
  After a repair the machine follows its schedule again for the rest of the run window; minutes
  lost to the repair are not made up. Event times are continuous (not rounded to the minute), so
  a minute can be partly run and partly down.
- Power: running ``p_run_kw * (1 + e)`` with ``e ~ U(-3 %, +3 %)`` drawn per minute; idle and
  down ``p_idle_kw`` (controls stay powered).
- Output: ``units_per_hour / 60 * (1 + n)`` units per running minute with ``n ~ U(-2 %, +2 %)``
  drawn per minute.
- Heat rejected to chilled water: ``heat_to_chw_frac * electric power`` (all states), kW_th.

Randomness: every machine has three independent ``numpy.random.Generator`` streams (minute noise,
time to failure, repair time) spawned from the caller's seed. Noise is drawn for every minute
whatever the machine does, so commands to one machine never change another machine's random
realisation, and the same seed with the same commands gives the same results.

Fault hook: ``forced_down`` (constructor) is called as ``forced_down(machine_id, t)`` before every
step, e.g. ``FaultInjector.machine_forced_down``; ``advance(..., forced_down=[...])`` forces
machines down for one step. A forced-down machine is down for the whole step; it does not count
as a random breakdown and does not advance the failure clock.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass

import numpy as np
import simpy

from veritwin.schema import MACHINE_IDS, DayContext
from veritwin.spec import Machine, PlantSpec

RUN = "run"
IDLE = "idle"
DOWN = "down"
MACHINE_STATES: tuple[str, ...] = (RUN, IDLE, DOWN)

POWER_NOISE_FRAC = 0.03  # +/- relative noise on running power, per minute (uniform)
RATE_NOISE_FRAC = 0.02  # +/- relative noise on output rate, per running minute (uniform)

_EPS = 1e-9  # minutes; tolerance for comparing SimPy event times

ForcedDownHook = Callable[[str, int], bool]


@dataclass(frozen=True)
class StepResult:
    """Outcome of one planning step for the three machines (order = ``MACHINE_IDS``).

    The first six fields are the contract; the rest are extras for the emulator and logging.
    """

    t: int                         # step index within the day
    p_kw: np.ndarray               # [3] mean electric power over the step, kW
    units: np.ndarray              # [3] units made in the step
    units_cum: np.ndarray          # [3] cumulative units since 00:00 (end of step)
    state: tuple[str, ...]         # "run" | "idle" | "down" at step end, per machine
    heat_kw_th: np.ndarray         # [3] mean heat rejected to chilled water, kW_th
    run_minutes: np.ndarray        # [3] minutes actually run (fractional if a breakdown hits)
    down_minutes: np.ndarray       # [3] minutes spent down (repair or forced)
    run_minutes_cmd: np.ndarray    # [3] minutes commanded after the allowed-hours interlock
    p_kw_minute: np.ndarray        # [3, step_minutes] per-minute mean electric power, kW
    heat_kw_th_minute: np.ndarray  # [3, step_minutes] per-minute heat to chilled water, kW_th

    @property
    def step_minutes(self) -> int:
        return int(self.p_kw_minute.shape[1])

    @property
    def run_frac_applied(self) -> np.ndarray:
        """[3] realised run fraction of the step (what the local controllers actually did)."""
        return self.run_minutes / self.step_minutes


@dataclass(frozen=True)
class BreakdownEvent:
    """A random breakdown. Times are SimPy minutes since the line was created."""

    machine_id: str
    day_step: int           # step (of the day running at the time) in which the machine failed
    t_fail_min: float
    repair_minutes: float   # sampled repair duration

    @property
    def t_repaired_min(self) -> float:
        return self.t_fail_min + self.repair_minutes


class _MachineRuntime:
    """Mutable per-machine simulation state (internal)."""

    def __init__(self, machine: Machine, seq: np.random.SeedSequence) -> None:
        noise_seq, fail_seq, repair_seq = seq.spawn(3)
        self.machine = machine
        self.rng_noise = np.random.default_rng(noise_seq)
        self.rng_fail = np.random.default_rng(fail_seq)
        self.rng_repair = np.random.default_rng(repair_seq)
        self.mtbf_min = machine.mtbf_hours * 60.0
        self.mttr_min = machine.mttr_hours * 60.0
        self.ttf_remaining_min = self._sample_ttf()  # running minutes left until next failure
        self.repair_until = -np.inf  # SimPy time at which the current repair ends
        self.segments: list[tuple[float, float, str]] = []  # (start, end, state), step-relative

    def _sample_ttf(self) -> float:
        return float(self.rng_fail.exponential(self.mtbf_min))

    def fail(self, now: float) -> float:
        """Start a repair at ``now``; return its duration in minutes and re-arm the clock."""
        repair = float(self.rng_repair.exponential(self.mttr_min))
        self.repair_until = now + repair
        self.ttf_remaining_min = self._sample_ttf()
        return repair


def _hours_mask(allowed_hours: tuple[float, float], step_minutes: int, n_steps: int) -> np.ndarray:
    """Fallback allowed mask from ``allowed_hours`` (step start hour in [start, end), wraps)."""
    start, end = allowed_hours
    hour = np.arange(n_steps) * step_minutes / 60.0 % 24.0
    if start <= end:
        return (hour >= start) & (hour < end)
    return (hour >= start) | (hour < end)


class ProductionLine:
    """SimPy model of the three production machines.

    Parameters
    ----------
    spec: plant specification; machine order must equal ``veritwin.schema.MACHINE_IDS``.
    day: the day being simulated; ``day.allowed_steps`` gives the allowed-hours interlock
        (``allowed_hours`` from the spec is used for a machine missing from it) and
        ``len(day.frame)`` the number of steps.
    seed: seed for all randomness of the line.
    forced_down: optional hook ``(machine_id, step) -> bool`` asked before each step; True
        holds the machine down for that step (fault injection).
    """

    def __init__(
        self,
        spec: PlantSpec,
        day: DayContext,
        seed: int = 0,
        *,
        forced_down: ForcedDownHook | None = None,
    ) -> None:
        ids = tuple(m.id for m in spec.machines)
        if ids != MACHINE_IDS:
            raise ValueError(f"spec machine ids {ids} must equal schema MACHINE_IDS {MACHINE_IDS}")
        self.spec = spec
        self.machines: tuple[Machine, ...] = tuple(spec.machines)
        self.step_minutes: int = spec.time.step_minutes
        self.forced_down_hook = forced_down
        self._env = simpy.Environment()
        seqs = np.random.SeedSequence(seed).spawn(len(self.machines))
        self._rt = [_MachineRuntime(m, s) for m, s in zip(self.machines, seqs, strict=True)]
        self.breakdowns: list[BreakdownEvent] = []
        self._p_run = np.array([m.p_run_kw for m in self.machines])
        self._p_idle = np.array([m.p_idle_kw for m in self.machines])
        self._rate_per_min = np.array([m.units_per_hour / 60.0 for m in self.machines])
        self._heat_frac = np.array([m.heat_to_chw_frac for m in self.machines])
        self._edges = np.arange(self.step_minutes + 1, dtype=np.float64)
        self.start_day(day)

    # ---- day handling -------------------------------------------------------------------------
    def start_day(self, day: DayContext) -> None:
        """Begin a new day at step 0: reset the step index and the daily unit counters.

        Machine condition (a repair in progress, the running time left to the next failure)
        carries over, so consecutive days on one line form one continuous history.
        """
        n_steps = len(day.frame)
        masks = []
        for m in self.machines:
            if m.id in day.allowed_steps:
                mask = np.asarray(day.allowed_steps[m.id], dtype=bool)
                if mask.shape != (n_steps,):
                    raise ValueError(
                        f"allowed_steps[{m.id!r}] has shape {mask.shape}, expected ({n_steps},)"
                    )
            else:
                mask = _hours_mask(m.allowed_hours, self.step_minutes, n_steps)
            masks.append(mask)
        self.day = day
        self.n_steps = n_steps
        self._allowed = np.stack(masks)  # [3, T]
        self._t = 0
        self._units_cum = np.zeros(len(self.machines))
        self._state: tuple[str, ...] = tuple(
            DOWN if rt.repair_until > self._env.now + _EPS else IDLE for rt in self._rt
        )

    # ---- read-only views ----------------------------------------------------------------------
    @property
    def t(self) -> int:
        """Index of the next step to simulate."""
        return self._t

    @property
    def now_min(self) -> float:
        """SimPy clock, minutes since the line was created."""
        return float(self._env.now)

    @property
    def units_cum(self) -> np.ndarray:
        """[3] units made since 00:00."""
        return self._units_cum.copy()

    @property
    def state(self) -> tuple[str, ...]:
        """Machine states at the end of the last simulated step."""
        return self._state

    def is_down(self, machine_id: str) -> bool:
        """True while ``machine_id`` is under repair after a random breakdown."""
        rt = self._rt[MACHINE_IDS.index(machine_id)]
        return bool(rt.repair_until > self._env.now + _EPS)

    # ---- simulation ---------------------------------------------------------------------------
    def advance(
        self, run_fracs: Sequence[float] | np.ndarray, forced_down: Sequence[bool] | None = None
    ) -> StepResult:
        """Simulate one step with run-fraction commands ``run_fracs`` [3] (order MACHINE_IDS).

        ``forced_down`` [3] optionally holds machines down for this step, in addition to the
        constructor hook.
        """
        t = self._t
        if t >= self.n_steps:
            raise RuntimeError(f"day has {self.n_steps} steps; call start_day() for the next day")
        n = len(self.machines)
        r = np.asarray(run_fracs, dtype=np.float64)
        if r.shape != (n,):
            raise ValueError(f"run_fracs must have shape ({n},), got {r.shape}")
        if not np.all(np.isfinite(r)):
            raise ValueError(f"run_fracs must be finite, got {r}")
        r = np.clip(r, 0.0, 1.0)

        forced = np.zeros(n, dtype=bool)
        if forced_down is not None:
            fd = np.asarray(forced_down, dtype=bool)
            if fd.shape != (n,):
                raise ValueError(f"forced_down must have shape ({n},), got {fd.shape}")
            forced |= fd
        if self.forced_down_hook is not None:
            forced |= np.array([bool(self.forced_down_hook(m.id, t)) for m in self.machines])

        # Allowed-hours interlock, then quantise to whole minutes from the step start.
        r_eff = np.where(self._allowed[:, t], r, 0.0)
        run_cmd = np.array([round(self.step_minutes * x) for x in r_eff], dtype=np.float64)

        env = self._env
        t0 = float(env.now)
        for rt in self._rt:
            rt.segments = []
        procs = [
            env.process(self._machine_step(i, t, t0, float(run_cmd[i]), bool(forced[i])))
            for i in range(n)
        ]
        env.run(until=env.all_of(procs))
        t_end = t0 + self.step_minutes
        if env.now < t_end:
            env.run(until=t_end)

        # Per-minute occupancy from the recorded segments.
        lo, hi = self._edges[:-1], self._edges[1:]
        run_occ = np.zeros((n, self.step_minutes))
        down_occ = np.zeros((n, self.step_minutes))
        for i, rt in enumerate(self._rt):
            for a, b, s in rt.segments:
                if s == IDLE:
                    continue
                ov = np.clip(np.minimum(b, hi) - np.maximum(a, lo), 0.0, 1.0)
                if s == RUN:
                    run_occ[i] += ov
                else:
                    down_occ[i] += ov
        run_occ = np.clip(run_occ, 0.0, 1.0)
        down_occ = np.clip(down_occ, 0.0, 1.0 - run_occ)

        # Minute noise: always drawn (fixed stream consumption per step).
        p_noise = np.empty((n, self.step_minutes))
        u_noise = np.empty((n, self.step_minutes))
        for i, rt in enumerate(self._rt):
            draws = rt.rng_noise.uniform(-1.0, 1.0, size=(2, self.step_minutes))
            p_noise[i] = POWER_NOISE_FRAC * draws[0]
            u_noise[i] = RATE_NOISE_FRAC * draws[1]

        p_min = (
            run_occ * self._p_run[:, None] * (1.0 + p_noise)
            + (1.0 - run_occ) * self._p_idle[:, None]
        )
        heat_min = self._heat_frac[:, None] * p_min
        units = (run_occ * self._rate_per_min[:, None] * (1.0 + u_noise)).sum(axis=1)
        self._units_cum = self._units_cum + units

        state = []
        for i, rt in enumerate(self._rt):
            if forced[i] or rt.repair_until > env.now + _EPS:
                state.append(DOWN)
            elif rt.segments and rt.segments[-1][2] == RUN:
                state.append(RUN)
            else:
                state.append(IDLE)
        self._state = tuple(state)
        self._t = t + 1

        return StepResult(
            t=t,
            p_kw=p_min.mean(axis=1),
            units=units,
            units_cum=self._units_cum.copy(),
            state=self._state,
            heat_kw_th=heat_min.mean(axis=1),
            run_minutes=run_occ.sum(axis=1),
            down_minutes=down_occ.sum(axis=1),
            run_minutes_cmd=run_cmd,
            p_kw_minute=p_min,
            heat_kw_th_minute=heat_min,
        )

    def _machine_step(
        self, i: int, day_step: int, t0: float, run_min: float, forced: bool
    ) -> Generator[simpy.Event, None, None]:
        """SimPy process for machine ``i`` over one step starting at ``t0`` (minutes)."""
        env = self._env
        rt = self._rt[i]
        t_end = t0 + self.step_minutes
        run_end = t0 + run_min
        while env.now < t_end - _EPS:
            now = float(env.now)
            if forced:
                state, seg_end = DOWN, t_end
            elif rt.repair_until > now + _EPS:
                state, seg_end = DOWN, min(rt.repair_until, t_end)
            elif now < run_end - _EPS:
                state, seg_end = RUN, min(run_end, now + rt.ttf_remaining_min)
            else:
                state, seg_end = IDLE, t_end
            yield env.timeout(max(seg_end - now, 0.0))
            rt.segments.append((now - t0, seg_end - t0, state))
            if state == RUN:
                rt.ttf_remaining_min -= seg_end - now
                if rt.ttf_remaining_min <= _EPS:
                    repair = rt.fail(seg_end)
                    self.breakdowns.append(
                        BreakdownEvent(rt.machine.id, day_step, seg_end, repair)
                    )
