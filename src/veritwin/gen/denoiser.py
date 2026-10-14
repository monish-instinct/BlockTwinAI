"""`TrajectoryDenoiser`: a 1-D temporal U-Net that predicts diffusion noise on setpoint plans.

Input  x_t [B, T, D_U] noisy normalised actions, t [B] diffusion step (0..N-1),
       seq [B, T, D_SEQ] per-step conditioning, glob [B, D_GLOB] global conditioning.
Output eps_hat [B, T, D_U].

Architecture: the noisy actions and the sequence conditioning are concatenated as channels and
projected to `base_channels`; an encoder of residual blocks with stride-2 downsampling
(T = 96 -> 48 -> 24 with the default three levels), a bottleneck with multi-head self-attention
over time (so early and late steps can coordinate, e.g. for a daily quota), and a decoder with
skip connections. Every residual block is modulated by FiLM (per-channel scale and shift) from an
embedding of the diffusion step (sinusoidal + MLP) plus an MLP of the global conditioning.
The default configuration has about 4.5 M parameters.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from veritwin.gen.conditioning import D_GLOB, D_SEQ
from veritwin.schema import D_U


@dataclass(frozen=True)
class DenoiserConfig:
    """Hyper-parameters of `TrajectoryDenoiser` (JSON-serialisable via `to_dict`)."""

    d_u: int = D_U
    d_seq: int = D_SEQ
    d_glob: int = D_GLOB
    base_channels: int = 64
    channel_mults: tuple[int, ...] = field(default=(1, 2, 4))
    res_per_level: int = 2
    emb_dim: int = 128
    attn_heads: int = 4          # 0 disables bottleneck self-attention
    dropout: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["channel_mults"] = list(self.channel_mults)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DenoiserConfig:
        d = dict(d)
        if "channel_mults" in d:
            d["channel_mults"] = tuple(int(m) for m in d["channel_mults"])
        return cls(**d)


def _groups(ch: int) -> int:
    """Largest group count <= 8 that divides `ch` (GroupNorm)."""
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


def sinusoidal_embedding(t: torch.Tensor, dim: int, max_period: float = 10_000.0) -> torch.Tensor:
    """Transformer-style embedding [B, dim] of (possibly fractional) diffusion steps t [B]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock1d(nn.Module):
    """GroupNorm-SiLU-Conv residual block with FiLM conditioning from an embedding."""

    def __init__(self, c_in: int, c_out: int, emb_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(c_in), c_in)
        self.conv1 = nn.Conv1d(c_in, c_out, kernel_size=3, padding=1)
        self.film = nn.Sequential(nn.SiLU(), nn.Linear(emb_dim, 2 * c_out))
        self.norm2 = nn.GroupNorm(_groups(c_out), c_out)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv1d(c_in, c_out, kernel_size=1) if c_in != c_out else nn.Identity()

    def forward(self, h: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        y = self.conv1(F.silu(self.norm1(h)))
        scale, shift = self.film(emb)[:, :, None].chunk(2, dim=1)
        y = self.norm2(y) * (1.0 + scale) + shift
        y = self.conv2(self.drop(F.silu(y)))
        return self.skip(h) + y


class AttnBlock1d(nn.Module):
    """Pre-norm multi-head self-attention over the time axis with a residual connection."""

    def __init__(self, ch: int, heads: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(_groups(ch), ch)
        self.attn = nn.MultiheadAttention(ch, heads, batch_first=True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        y = self.norm(h).transpose(1, 2)                  # [B, L, C]
        y, _ = self.attn(y, y, y, need_weights=False)
        return h + y.transpose(1, 2)


class TrajectoryDenoiser(nn.Module):
    """1-D temporal U-Net epsilon-predictor; see the module docstring for shapes."""

    def __init__(self, config: DenoiserConfig | None = None, **overrides: Any) -> None:
        super().__init__()
        cfg = config or DenoiserConfig()
        if overrides:
            cfg = DenoiserConfig.from_dict({**cfg.to_dict(), **overrides})
        if cfg.attn_heads and (cfg.base_channels * cfg.channel_mults[-1]) % cfg.attn_heads:
            raise ValueError("bottleneck channels must be divisible by attn_heads")
        self.config = cfg
        e = cfg.emb_dim
        chs = [cfg.base_channels * m for m in cfg.channel_mults]
        n_lv = len(chs)

        self.time_mlp = nn.Sequential(nn.Linear(e, e), nn.SiLU(), nn.Linear(e, e))
        self.glob_mlp = nn.Sequential(nn.Linear(cfg.d_glob, e), nn.SiLU(), nn.Linear(e, e))
        self.in_proj = nn.Conv1d(cfg.d_u + cfg.d_seq, cfg.base_channels, kernel_size=3, padding=1)

        self.down = nn.ModuleList()
        self.downsample = nn.ModuleList()
        c_prev = cfg.base_channels
        for i, c in enumerate(chs):
            blocks = nn.ModuleList()
            for _ in range(cfg.res_per_level):
                blocks.append(ResBlock1d(c_prev, c, e, cfg.dropout))
                c_prev = c
            self.down.append(blocks)
            self.downsample.append(
                nn.Conv1d(c, c, kernel_size=3, stride=2, padding=1) if i < n_lv - 1
                else nn.Identity()
            )

        self.mid1 = ResBlock1d(chs[-1], chs[-1], e, cfg.dropout)
        self.mid_attn = AttnBlock1d(chs[-1], cfg.attn_heads) if cfg.attn_heads else nn.Identity()
        self.mid2 = ResBlock1d(chs[-1], chs[-1], e, cfg.dropout)

        self.up = nn.ModuleList()
        self.upconv = nn.ModuleList()
        c_prev = chs[-1]
        for i in reversed(range(n_lv)):
            self.upconv.append(
                nn.Conv1d(c_prev, c_prev, kernel_size=3, padding=1) if i < n_lv - 1
                else nn.Identity()
            )
            blocks = nn.ModuleList()
            c_in = c_prev + chs[i]
            for _ in range(cfg.res_per_level):
                blocks.append(ResBlock1d(c_in, chs[i], e, cfg.dropout))
                c_in = chs[i]
            self.up.append(blocks)
            c_prev = chs[i]

        self.out_norm = nn.GroupNorm(_groups(chs[0]), chs[0])
        self.out_conv = nn.Conv1d(chs[0], cfg.d_u, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def n_params(self) -> int:
        """Number of parameters (frozen EMA copies included)."""
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, seq: torch.Tensor, glob: torch.Tensor
    ) -> torch.Tensor:
        cfg = self.config
        if x.dim() != 3 or x.shape[-1] != cfg.d_u:
            raise ValueError(f"x must be [B, T, {cfg.d_u}], got {tuple(x.shape)}")
        b, t_len, _ = x.shape
        if seq.shape != (b, t_len, cfg.d_seq) or glob.shape != (b, cfg.d_glob):
            raise ValueError(
                f"seq must be [B, T, {cfg.d_seq}] and glob [B, {cfg.d_glob}], got "
                f"{tuple(seq.shape)} and {tuple(glob.shape)}"
            )
        t = t.reshape(-1).expand(b) if t.numel() == 1 else t.reshape(b)
        emb = self.time_mlp(sinusoidal_embedding(t, cfg.emb_dim)) + self.glob_mlp(glob)

        h = self.in_proj(torch.cat([x, seq], dim=-1).transpose(1, 2))   # [B, C0, T]
        skips: list[torch.Tensor] = []
        for blocks, down in zip(self.down, self.downsample, strict=True):
            for blk in blocks:
                h = blk(h, emb)
            skips.append(h)
            h = down(h)

        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)

        for blocks, upconv in zip(self.up, self.upconv, strict=True):
            skip = skips.pop()
            if h.shape[-1] != skip.shape[-1]:
                h = F.interpolate(h, size=skip.shape[-1], mode="nearest")
            h = upconv(h)
            h = torch.cat([h, skip], dim=1)
            for blk in blocks:
                h = blk(h, emb)

        out = self.out_conv(F.silu(self.out_norm(h)))                   # [B, D_U, T]
        return out.transpose(1, 2)
