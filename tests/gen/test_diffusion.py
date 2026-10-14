"""Diffusion: schedule, loss (and learning on toy data), DDIM sampling, RePaint inpainting, EMA."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from tests.gen.synth import T, make_tiny_diffusion, smooth_trajectories
from veritwin.gen.conditioning import D_GLOB, D_SEQ
from veritwin.gen.diffusion import EMA, Diffusion, cosine_alphas_cumprod, ddim_timesteps
from veritwin.schema import D_U


def test_cosine_schedule() -> None:
    abar = cosine_alphas_cumprod(100)
    assert abar.shape == (100,)
    assert (abar > 0).all() and (abar <= 1).all()
    assert (abar[1:] < abar[:-1]).all()                   # strictly more noise each step
    assert abar[0] > 0.99 and abar[-1] < 1e-3


def test_ddim_timesteps() -> None:
    ts = ddim_timesteps(100, 20)
    assert ts[0] == 99 and ts[-1] == 0 and len(ts) == 20
    assert all(a > b for a, b in itertools.pairwise(ts))
    assert ddim_timesteps(5, 20) == [4, 3, 2, 1, 0]
    assert ddim_timesteps(10, 1) == [9]


def test_loss_is_scalar_and_mask_weighting(tiny_diffusion: Diffusion, cond_batch) -> None:
    d = tiny_diffusion
    with torch.no_grad():
        for p in d.denoiser.out_conv.parameters():
            p.normal_(0.0, 0.1)
    u0 = torch.as_tensor(smooth_trajectories(4))
    seq, glob = cond_batch(4)
    t = torch.tensor([3, 10, 20, 40])
    noise = torch.randn(u0.shape, generator=torch.Generator().manual_seed(0))
    full = d.loss(u0, seq, glob, t=t, noise=noise)
    assert full.dim() == 0 and torch.isfinite(full)
    eps_hat = d.denoiser(d.q_sample(u0, t, noise), t, seq, glob)
    err = (eps_hat - noise).square()
    known = torch.zeros(4, T, 1, dtype=torch.bool)
    known[:, :30] = True
    masked = d.loss(u0, seq, glob, known, known_weight=0.0, t=t, noise=noise)
    torch.testing.assert_close(masked, err[:, 30:].mean())
    half = d.loss(u0, seq, glob, known, known_weight=0.5, t=t, noise=noise)
    w = torch.where(known.expand_as(err), 0.5, 1.0)
    torch.testing.assert_close(half, (err * w).sum() / w.sum())


def test_loss_decreases_on_toy_data(cond_batch) -> None:
    torch.manual_seed(0)
    d = make_tiny_diffusion(n_train_steps=100)
    data = torch.as_tensor(smooth_trajectories(64, seed=1))
    seq = torch.zeros(64, T, D_SEQ)
    glob = torch.zeros(64, D_GLOB)
    opt = torch.optim.Adam(d.parameters(), lr=3e-3)
    losses = []
    for _ in range(250):
        idx = torch.randint(0, 64, (16,))
        loss = d.loss(data[idx], seq[idx], glob[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    first, last = np.mean(losses[:25]), np.mean(losses[-25:])
    assert last < 0.5 * first, (first, last)


def test_sample_shape_finite_bounded_and_repeatable(tiny_diffusion: Diffusion, cond_batch) -> None:
    seq, glob = cond_batch(1)
    g = torch.Generator().manual_seed(7)
    x = tiny_diffusion.sample(seq[0], glob[0], 5, steps=8, generator=g)
    assert x.shape == (5, T, D_U) and x.dtype == torch.float32
    assert torch.isfinite(x).all() and x.abs().max() <= 1.0
    y = tiny_diffusion.sample(seq[0], glob[0], 5, steps=8,
                              generator=torch.Generator().manual_seed(7))
    assert torch.equal(x, y)
    # per-sample conditioning batches are accepted too
    seq4, glob4 = cond_batch(4)
    assert tiny_diffusion.sample(seq4, glob4, 4, steps=3).shape == (4, T, D_U)
    with pytest.raises(ValueError):
        tiny_diffusion.sample(seq4, glob4, 3, steps=3)


@pytest.mark.parametrize("resample", [0, 2])
def test_inpainting_keeps_known_entries_exactly(
    tiny_diffusion: Diffusion, cond_batch, resample: int
) -> None:
    d = tiny_diffusion
    with torch.no_grad():                                   # non-trivial noise predictions
        for p in d.denoiser.out_conv.parameters():
            p.normal_(0.0, 0.2)
    seq, glob = cond_batch(1)
    known = torch.as_tensor(smooth_trajectories(1, seed=5)[0])
    mask = torch.zeros(T, D_U, dtype=torch.bool)
    mask[:40] = True                                        # executed prefix
    mask[60:64, 2] = True                                   # and a few scattered entries
    x = d.sample(seq[0], glob[0], 6, known=known, mask=mask, steps=10, resample=resample,
                 generator=torch.Generator().manual_seed(0))
    assert x.shape == (6, T, D_U) and torch.isfinite(x).all()
    assert torch.equal(x[:, mask], known[mask].expand(6, -1))
    assert not torch.equal(x[:, ~mask], known[~mask].expand(6, -1))
    # numpy inputs work as well
    xn = d.sample(seq[0].numpy(), glob[0].numpy(), 2, known=known.numpy(), mask=mask.numpy(),
                  steps=4, resample=resample)
    assert torch.equal(xn[:, mask], known[mask].expand(2, -1))


def test_known_and_mask_must_come_together(tiny_diffusion: Diffusion, cond_batch) -> None:
    seq, glob = cond_batch(1)
    with pytest.raises(ValueError):
        tiny_diffusion.sample(seq[0], glob[0], 2, known=torch.zeros(T, D_U))


def test_stochastic_ddim(tiny_diffusion: Diffusion, cond_batch) -> None:
    seq, glob = cond_batch(1)
    x = tiny_diffusion.sample(seq[0], glob[0], 3, steps=5, eta=1.0,
                              generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(x).all() and x.abs().max() <= 1.0


def test_config_round_trip(tiny_diffusion: Diffusion) -> None:
    clone = Diffusion.from_config(tiny_diffusion.config())
    clone.load_state_dict(tiny_diffusion.state_dict())
    assert clone.n_train_steps == tiny_diffusion.n_train_steps
    torch.testing.assert_close(clone.alphas_cumprod, tiny_diffusion.alphas_cumprod)


def test_ema_tracks_parameters() -> None:
    model = torch.nn.Linear(3, 2)
    ema = EMA(model, decay=0.9)
    before = ema.shadow.weight.clone()
    with torch.no_grad():
        model.weight.add_(1.0)
    for _ in range(200):
        ema.update(model)
    assert not torch.equal(ema.shadow.weight, before)
    torch.testing.assert_close(ema.shadow.weight, model.weight, atol=1e-6, rtol=0)
    assert not ema.shadow.weight.requires_grad
    state = ema.state_dict()
    other = EMA(torch.nn.Linear(3, 2))
    other.load_state_dict(state)
    assert other.n_updates == 200 and torch.equal(other.shadow.weight, ema.shadow.weight)
