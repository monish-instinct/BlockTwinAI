"""Fixtures for the generator (M4) tests. Offline; tiny models run single-threaded, which is
faster than the multi-thread default at this size."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest
import torch

from tests.gen.synth import T, make_tiny_diffusion
from veritwin.gen.conditioning import D_GLOB, D_SEQ
from veritwin.gen.diffusion import Diffusion
from veritwin.spec import PlantSpec, load_spec


@pytest.fixture(autouse=True)
def _single_thread() -> Iterator[None]:
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture(scope="session")
def spec() -> PlantSpec:
    return load_spec()


@pytest.fixture
def tiny_diffusion() -> Diffusion:
    return make_tiny_diffusion()


@pytest.fixture
def cond_batch() -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """Random conditioning (seq [n, T, D_SEQ], glob [n, D_GLOB])."""

    def make(n: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        return torch.randn(n, T, D_SEQ, generator=g), torch.randn(n, D_GLOB, generator=g)

    return make
