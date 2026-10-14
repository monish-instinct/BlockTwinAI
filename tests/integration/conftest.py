"""Shared fixtures and helpers for the integration tests (emulator + rule-based controller)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from veritwin.interfaces import Controller
from veritwin.plant.emulator import PythonPlant, StepInfo
from veritwin.schema import DayContext, Measurement
from veritwin.spec import PlantSpec, load_spec


@pytest.fixture(scope="session")
def spec() -> PlantSpec:
    return load_spec()


@dataclass
class DayRun:
    """Everything one simulated day produced."""

    reset: Measurement
    measured: list[Measurement] = field(default_factory=list)
    truth: list[Measurement] = field(default_factory=list)
    info: list[StepInfo] = field(default_factory=list)
    setpoints: list[np.ndarray] = field(default_factory=list)

    def series(self, name: str, which: str = "truth") -> np.ndarray:
        ms = self.truth if which == "truth" else self.measured
        return np.array([getattr(m, name) for m in ms], dtype=np.float64)


def run_day(
    plant: PythonPlant,
    day: DayContext,
    ctrl: Controller,
    *,
    seed: int = 0,
    carry: bool = False,
    replan_every: int = 4,
    start: int = 0,
    reset: bool = True,
) -> DayRun:
    """Closed loop from step ``start``: re-plan every ``replan_every`` steps (0 = once)."""
    m0 = plant.reset(day, seed=seed, carry=carry) if reset else plant.last
    assert m0 is not None
    out = DayRun(reset=m0)
    plan, p0 = None, start
    for t in range(start, len(day.frame)):
        if plan is None or (replan_every > 0 and (t - start) % replan_every == 0):
            plan, p0 = ctrl.plan(day, plant.state_vector(), t), t
        u = plan[t - p0]
        out.setpoints.append(u)
        out.measured.append(plant.step(u))
        assert plant.truth is not None and plant.info is not None
        out.truth.append(plant.truth)
        out.info.append(plant.info)
    return out
