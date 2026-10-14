"""Shared fixtures for the attribution / repair / variant tests (offline, synthetic weather)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.repair.helpers import base_plan, over_discharge
from veritwin.context.scenarios import make_day
from veritwin.schema import DayContext
from veritwin.spec import PlantSpec, load_spec
from veritwin.twin.model import TwinModel, initial_state


@pytest.fixture(scope="session")
def spec() -> PlantSpec:
    return load_spec()


@pytest.fixture(scope="session")
def day(spec: PlantSpec) -> DayContext:
    """A hot pre-monsoon day with perfect information."""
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
def good_u(spec: PlantSpec, ctx: np.ndarray) -> np.ndarray:
    return base_plan(spec, ctx)


@pytest.fixture(scope="session")
def bad_u(spec: PlantSpec, good_u: np.ndarray) -> np.ndarray:
    return over_discharge(spec, good_u)


@pytest.fixture(autouse=True)
def _deterministic_torch() -> None:
    torch.manual_seed(0)


@pytest.fixture(scope="session")
def late_u(spec: PlantSpec, ctx: np.ndarray) -> np.ndarray:
    from tests.repair.helpers import late_quota_plan

    return late_quota_plan(spec, ctx)
