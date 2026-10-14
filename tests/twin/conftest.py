"""Shared fixtures for the digital-twin (M2) tests. All offline (synthetic weather)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.twin.plans import feasible_plan
from veritwin.context.scenarios import make_day
from veritwin.schema import DayContext
from veritwin.spec import PlantSpec, load_spec
from veritwin.twin.model import TwinModel, initial_state


@pytest.fixture(scope="session")
def spec() -> PlantSpec:
    return load_spec()


@pytest.fixture(scope="session")
def day(spec: PlantSpec) -> DayContext:
    """A hot pre-monsoon day with perfect information (frame is actual)."""
    return make_day(spec, "2025-05-01", seed=1, forecast_noise=False)


@pytest.fixture(scope="session")
def ctx(day: DayContext) -> np.ndarray:
    return day.context_array()


@pytest.fixture
def twin(spec: PlantSpec) -> TwinModel:
    return TwinModel(spec)


@pytest.fixture(scope="session")
def x0(spec: PlantSpec) -> np.ndarray:
    return initial_state(spec)


@pytest.fixture(scope="session")
def feasible_u(spec: PlantSpec, ctx: np.ndarray) -> np.ndarray:
    return feasible_plan(spec, ctx)


@pytest.fixture(autouse=True)
def _deterministic_torch() -> None:
    torch.manual_seed(0)
