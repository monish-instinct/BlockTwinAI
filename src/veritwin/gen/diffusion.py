"""Denoising diffusion over normalised setpoint trajectories, with inpainting.

- Forward process: x_t = sqrt(abar_t) u0 + sqrt(1 - abar_t) eps, t = 0..N-1, with the cosine
  schedule of Nichol & Dhariwal (2021) (betas clipped at 0.999).
- Training: epsilon prediction, MSE; an optional `known_mask` down-weights entries that are
  known at sampling time (the executed prefix), so capacity goes to the unknown part, while the
  prefix flag in the sequence conditioning tells the network what is known.
- Sampling: DDIM (Song et al., 2021; `eta = 0` deterministic) on a `steps`-long sub-sequence of
  the training steps, with RePaint-style inpainting (Lugmayr et al., 2022): before every reverse
  step the entries where `mask` is True are replaced by the known values forward-noised to the
  current level, and each step is repeated with `resample` extra jumps back (x_{t-1} -> x_t by
  the forward kernel) so the unknown part harmonises with the known part. After the last step the
  known entries are set to the known values exactly and everything is clipped to [-1, 1].

All tensors are float32 (MPS has no float64). Actions use the normalised layout of
`veritwin.gen.scaling.ActionScaler`.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
from torch import nn

from veritwin.gen.denoiser import DenoiserConfig, TrajectoryDenoiser


def cosine_alphas_cumprod(n_steps: int, s: float = 0.008, max_beta: float = 0.999) -> torch.Tensor:
    """Cumulative signal fraction abar_t [n_steps] (float64) of the cosine noise schedule."""
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    x = torch.arange(n_steps + 1, dtype=torch.float64) / n_steps
    f = torch.cos((x + s) / (1.0 + s) * math.pi / 2.0) ** 2
    abar = f / f[0]
    betas = (1.0 - abar[1:] / abar[:-1]).clamp(0.0, max_beta)
    return torch.cumprod(1.0 - betas, dim=0)


def ddim_timesteps(n_train_steps: int, steps: int) -> list[int]:
    """Descending, unique sub-sequence of `steps` training steps from N-1 down to 0."""
    steps = max(1, min(int(steps), n_train_steps))
    ts = np.linspace(n_train_steps - 1, 0, steps).round().astype(int)
    out: list[int] = []
    for t in ts.tolist():
        if not out or t < out[-1]:
            out.append(t)
    return out


class Diffusion(nn.Module):
    """Wraps a `TrajectoryDenoiser` with the noise schedule, the loss and the sampler."""

    def __init__(
        self, denoiser: TrajectoryDenoiser, n_train_steps: int = 100, *, cosine_s: float = 0.008
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.n_train_steps = int(n_train_steps)
        self.cosine_s = float(cosine_s)
        abar = cosine_alphas_cumprod(self.n_train_steps, cosine_s)
        self.register_buffer("alphas_cumprod", abar.to(torch.float32))

    # ---- configuration -------------------------------------------------------------------------
    def config(self) -> dict[str, Any]:
        """JSON-serialisable settings needed to rebuild this object (`from_config`)."""
        return {
            "denoiser": self.denoiser.config.to_dict(),
            "n_train_steps": self.n_train_steps,
            "cosine_s": self.cosine_s,
        }

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> Diffusion:
        den = TrajectoryDenoiser(DenoiserConfig.from_dict(cfg["denoiser"]))
        return cls(den, cfg["n_train_steps"], cosine_s=cfg.get("cosine_s", 0.008))

    @property
    def device(self) -> torch.device:
        return self.alphas_cumprod.device

    # ---- training ------------------------------------------------------------------------------
    def q_sample(self, u0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Forward-noise clean actions u0 [B, T, D] to steps t [B]."""
        ab = self.alphas_cumprod[t].view(-1, 1, 1)
        return ab.sqrt() * u0 + (1.0 - ab).sqrt() * noise

    def loss(
        self,
        u0: torch.Tensor,
        seq: torch.Tensor,
        glob: torch.Tensor,
        known_mask: torch.Tensor | None = None,
        *,
        known_weight: float = 0.0,
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Epsilon-prediction MSE on clean normalised actions u0 [B, T, D_U].

        `known_mask` ([B, T, D_U] or [T, D_U], True = known at sampling time) weights known
        entries by `known_weight` and unknown ones by 1; the mean is over the weights.
        """
        b = u0.shape[0]
        if t is None:
            t = torch.randint(0, self.n_train_steps, (b,), device=u0.device)
        if noise is None:
            noise = torch.randn_like(u0)
        eps_hat = self.denoiser(self.q_sample(u0, t, noise), t, seq, glob)
        err = (eps_hat - noise).square()
        if known_mask is None:
            return err.mean()
        km = known_mask.to(device=u0.device, dtype=torch.bool).expand_as(err)
        w = torch.where(km, torch.full_like(err, known_weight), torch.ones_like(err))
        return (err * w).sum() / w.sum().clamp_min(1e-8)

    # ---- sampling ------------------------------------------------------------------------------
    def _batch(self, a: Any, n: int, ndim: int, name: str) -> torch.Tensor:
        """`a` as a tensor on the model device (bool kept, else float32) with a batch of n."""
        x = torch.as_tensor(np.asarray(a) if not isinstance(a, torch.Tensor) else a)
        x = x.to(device=self.device, dtype=torch.float32 if x.dtype != torch.bool else torch.bool)
        if x.dim() == ndim - 1:
            x = x.unsqueeze(0)
        if x.dim() != ndim or x.shape[0] not in (1, n):
            raise ValueError(f"{name} has shape {tuple(x.shape)}; expected batch 1 or {n}")
        return x.expand(n, *x.shape[1:])

    def _randn(self, shape: tuple[int, ...], generator: torch.Generator | None) -> torch.Tensor:
        """Standard normal noise drawn on the generator's device, moved to the model device."""
        dev = generator.device if generator is not None else torch.device("cpu")
        z = torch.randn(shape, generator=generator, dtype=torch.float32, device=dev)
        return z.to(self.device)

    @torch.no_grad()
    def sample(
        self,
        seq: Any,
        glob: Any,
        n: int,
        *,
        known: Any = None,
        mask: Any = None,
        steps: int = 20,
        resample: int = 2,
        generator: torch.Generator | None = None,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """Draw n normalised plans u_norm [n, T, D_U] (float32, on the model device).

        seq [T, D_SEQ] or [n, T, D_SEQ]; glob [D_GLOB] or [n, D_GLOB]. For inpainting pass
        `known` (normalised actions, [T, D_U] or [n, T, D_U]) and `mask` (bool, same shapes,
        True = keep the known value); `resample` is the number of extra RePaint jumps per
        reverse step (0 = plain replacement) and is ignored without a mask. `steps` DDIM steps;
        `eta` > 0 adds DDIM stochasticity. `generator` (CPU or device) makes sampling repeatable.
        """
        if n < 1:
            raise ValueError("n must be >= 1")
        self.denoiser.eval()
        seq_b = self._batch(seq, n, 3, "seq")
        glob_b = self._batch(glob, n, 2, "glob")
        t_len, d_u = seq_b.shape[1], self.denoiser.config.d_u
        if (known is None) != (mask is None):
            raise ValueError("known and mask must be given together")
        if mask is not None:
            mask_b = self._batch(mask, n, 3, "mask").bool()
            known_b = self._batch(known, n, 3, "known")
            if mask_b.shape[1:] != (t_len, d_u) or known_b.shape[1:] != (t_len, d_u):
                raise ValueError(f"known/mask must be [T={t_len}, D_U={d_u}] per sample")
            n_pass = 1 + max(0, int(resample))
        else:
            mask_b = known_b = None
            n_pass = 1

        abar = self.alphas_cumprod
        ts = ddim_timesteps(self.n_train_steps, steps)
        shape = (n, t_len, d_u)
        x = self._randn(shape, generator)
        for i, t in enumerate(ts):
            t_prev = ts[i + 1] if i + 1 < len(ts) else -1
            ab = abar[t]
            ab_prev = abar[t_prev] if t_prev >= 0 else torch.ones((), device=self.device)
            t_vec = torch.full((n,), t, device=self.device, dtype=torch.long)
            sigma = eta * ((1 - ab_prev) / (1 - ab) * (1 - ab / ab_prev)).clamp_min(0).sqrt()
            for r in range(n_pass):
                if mask_b is not None:
                    z = self._randn(shape, generator)
                    noisy_known = ab.sqrt() * known_b + (1 - ab).sqrt() * z
                    x = torch.where(mask_b, noisy_known, x)
                eps = self.denoiser(x, t_vec, seq_b, glob_b)
                x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1.0, 1.0)
                eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
                x_prev = ab_prev.sqrt() * x0 + (1 - ab_prev - sigma**2).clamp_min(0).sqrt() * eps
                if eta > 0 and t_prev >= 0:
                    x_prev = x_prev + sigma * self._randn(shape, generator)
                if r < n_pass - 1:   # RePaint jump: forward kernel from t_prev back to t
                    a = ab / ab_prev
                    x = a.sqrt() * x_prev + (1 - a).sqrt() * self._randn(shape, generator)
                else:
                    x = x_prev
        x = x.clamp(-1.0, 1.0)
        if mask_b is not None:
            x = torch.where(mask_b, known_b, x)
        return x


class EMA:
    """Exponential moving average of a module's parameters (buffers are copied).

    decay_k = min(decay, (1 + k) / (10 + k)) at update k, so early averages are not dominated by
    the random initialisation.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.n_updates = 0
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.n_updates += 1
        k = self.n_updates
        d = min(self.decay, (1.0 + k) / (10.0 + k))
        for s, p in zip(self.shadow.parameters(), model.parameters(), strict=True):
            s.lerp_(p.detach(), 1.0 - d)
        for s, b in zip(self.shadow.buffers(), model.buffers(), strict=True):
            s.copy_(b)

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "n_updates": self.n_updates,
            "shadow": self.shadow.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.n_updates = int(state["n_updates"])
        self.shadow.load_state_dict(state["shadow"])
