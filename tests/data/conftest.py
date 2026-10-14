"""Fixtures for the data-acquisition tests."""

from __future__ import annotations

import pytest

from veritwin.spec import PlantSpec, load_spec


@pytest.fixture(scope="session")
def spec() -> PlantSpec:
    return load_spec()
