"""TrajectoryDenoiser: shapes, size, zero-initialised output, config round trip."""

from __future__ import annotations

import pytest
import torch

from tests.gen.synth import TINY, T
from veritwin.gen.conditioning import D_GLOB, D_SEQ
from veritwin.gen.denoiser import DenoiserConfig, TrajectoryDenoiser, sinusoidal_embedding
from veritwin.schema import D_U


def test_default_size_is_small() -> None:
    n = TrajectoryDenoiser().n_params()
    assert 1_000_000 <= n <= 5_000_000


@pytest.mark.parametrize("config", [TINY, DenoiserConfig()], ids=["tiny", "default"])
def test_output_shape(config: DenoiserConfig, cond_batch) -> None:
    torch.manual_seed(0)
    net = TrajectoryDenoiser(config)
    seq, glob = cond_batch(3)
    out = net(torch.randn(3, T, D_U), torch.tensor([0, 17, 99]), seq, glob)
    assert out.shape == (3, T, D_U)
    assert torch.isfinite(out).all()


def test_scalar_time_and_odd_length(cond_batch) -> None:
    net = TrajectoryDenoiser(TINY)
    with torch.no_grad():
        for p in net.out_conv.parameters():   # make the output non-trivial
            p.normal_(0.0, 0.1)
    out = net(torch.randn(2, 37, D_U), torch.tensor(5), torch.randn(2, 37, D_SEQ),
              torch.randn(2, D_GLOB))
    assert out.shape == (2, 37, D_U)


def test_zero_init_output_and_gradients(cond_batch) -> None:
    net = TrajectoryDenoiser(TINY)
    seq, glob = cond_batch(2)
    x = torch.randn(2, T, D_U, requires_grad=True)
    out = net(x, torch.tensor([1, 2]), seq, glob)
    assert torch.equal(out, torch.zeros_like(out))      # last conv is zero-initialised
    out.sum().backward()
    assert net.out_conv.weight.grad is not None and net.out_conv.weight.grad.abs().sum() > 0


def test_conditioning_changes_output(cond_batch) -> None:
    torch.manual_seed(1)
    net = TrajectoryDenoiser(TINY)
    with torch.no_grad():
        for p in net.parameters():
            if p.dim() > 1 and p.abs().sum() == 0:
                p.normal_(0.0, 0.1)
    x = torch.randn(1, T, D_U)
    seq, glob = cond_batch(2)
    a = net(x, torch.tensor([3]), seq[:1], glob[:1])
    b = net(x, torch.tensor([3]), seq[:1], glob[1:])
    c = net(x, torch.tensor([40]), seq[:1], glob[:1])
    assert not torch.allclose(a, b) and not torch.allclose(a, c)


def test_bad_shapes_raise(cond_batch) -> None:
    net = TrajectoryDenoiser(TINY)
    seq, glob = cond_batch(2)
    with pytest.raises(ValueError):
        net(torch.randn(2, T, D_U + 1), torch.tensor([0, 0]), seq, glob)
    with pytest.raises(ValueError):
        net(torch.randn(2, T, D_U), torch.tensor([0, 0]), seq[:, :-1], glob)


def test_config_round_trip_and_overrides() -> None:
    cfg = DenoiserConfig(base_channels=16, channel_mults=(1, 3))
    assert DenoiserConfig.from_dict(cfg.to_dict()) == cfg
    net = TrajectoryDenoiser(cfg, emb_dim=8, attn_heads=0)
    assert net.config.emb_dim == 8 and net.config.channel_mults == (1, 3)
    with pytest.raises(ValueError):
        TrajectoryDenoiser(base_channels=6, channel_mults=(1,), attn_heads=4)


def test_sinusoidal_embedding_shape() -> None:
    e = sinusoidal_embedding(torch.tensor([0.0, 1.0, 50.0]), 15)
    assert e.shape == (3, 15) and torch.isfinite(e).all()
