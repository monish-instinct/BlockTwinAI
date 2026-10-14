"""Interfaces between modules. Implementations live in their own packages."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from veritwin.schema import DayContext, Measurement


@runtime_checkable
class PlantBackend(Protocol):
    """The 'real' plant. PythonPlant (plant/emulator.py) now; an FMU-backed plant later."""

    def reset(self, day: DayContext, seed: int = 0) -> Measurement:
        """Start a day at 00:00 and return the measurement for the initial state (t = -1)."""
        ...

    def step(self, setpoint: np.ndarray) -> Measurement:
        """Apply one setpoint row [D_U] for one step and return the end-of-step measurement."""
        ...

    @property
    def t(self) -> int:
        """Index of the next step to execute (0 after reset)."""
        ...


@runtime_checkable
class Controller(Protocol):
    """Anything that turns the current situation into setpoints."""

    def plan(self, day: DayContext, x0: np.ndarray, start_step: int = 0) -> np.ndarray:
        """Return a plan [T - start_step, D_U] from start_step to the end of the horizon."""
        ...
