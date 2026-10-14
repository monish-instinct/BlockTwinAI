"""Synthetic data and tiny models for the generator (M4) tests (offline, seconds on CPU)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from veritwin.gen.denoiser import DenoiserConfig, TrajectoryDenoiser
from veritwin.gen.diffusion import Diffusion
from veritwin.gen.scaling import ActionScaler
from veritwin.schema import CONTEXT, D_C, D_U, D_X, C, X
from veritwin.spec import PlantSpec

T = 96

TINY = DenoiserConfig(
    base_channels=8, channel_mults=(1, 2), res_per_level=1, emb_dim=16, attn_heads=2
)


def smooth_trajectories(m: int, seed: int = 0, t_len: int = T) -> np.ndarray:
    """m smooth random normalised trajectories [m, t_len, D_U] in [-1, 1] (two Fourier modes)."""
    rng = np.random.default_rng(seed)
    t = np.arange(t_len) / t_len
    u = np.zeros((m, t_len, D_U))
    for d in range(D_U):
        for k in (1, 2):
            amp = rng.normal(0.0, 0.4, (m, 1))
            phase = rng.uniform(0.0, 2.0 * np.pi, (m, 1))
            u[:, :, d] += amp * np.sin(2.0 * np.pi * k * t[None] + phase)
    return np.clip(u, -1.0, 1.0).astype(np.float32)


def make_tiny_diffusion(seed: int = 0, n_train_steps: int = 50) -> Diffusion:
    torch.manual_seed(seed)
    return Diffusion(TrajectoryDenoiser(TINY), n_train_steps=n_train_steps)


def synthetic_context(m: int, seed: int = 0) -> np.ndarray:
    """Plausible physical context [m, T, D_C] (diurnal weather, PV, loads, tariff, hour)."""
    rng = np.random.default_rng(seed)
    hour = np.arange(T) * 0.25
    ctx = np.zeros((m, T, D_C))
    t_out = 29.0 + 5.0 * np.sin(2 * np.pi * (hour - 9.0) / 24.0) + rng.normal(0, 1, (m, 1))
    ctx[..., C["t_out_c"]] = t_out
    ctx[..., C["rh_pct"]] = np.clip(95.0 - 1.8 * (t_out - 20.0), 20, 100)
    ctx[..., C["t_wb_c"]] = t_out - 6.0
    ghi = np.clip(950.0 * np.sin(np.pi * (hour - 6.25) / 12.0), 0.0, None)
    ctx[..., C["ghi_wm2"]] = ghi * rng.uniform(0.6, 1.0, (m, 1))
    ctx[..., C["pv_avail_kw"]] = 0.25 * ctx[..., C["ghi_wm2"]]
    day = (hour >= 6) & (hour < 22)
    ctx[..., C["base_load_kw"]] = np.where(day, 110.0, 60.0)
    ctx[..., C["space_cooling_kw"]] = 60.0 + 80.0 * day + 8.0 * np.clip(t_out - 24.0, 0, None)
    ctx[..., C["price_inr_per_kwh"]] = 7.5
    ctx[..., C["co2_kg_per_kwh"]] = 0.71
    ctx[..., C["hour"]] = hour
    assert len(CONTEXT) == D_C
    return ctx


def write_synthetic_dataset(
    path: Path, spec: PlantSpec, m: int = 10, seed: int = 0, dates: list[str] | None = None
) -> Path:
    """A tiny GEN-b-layout npz with smooth physical plans (not real expert plans).

    `dates` [m] per-row calendar days (may repeat, like scenario variants of one day); default
    one distinct day per row.
    """
    if dates is None:
        dates = [f"2025-03-{d + 1:02d}" for d in range(m)]
    if len(dates) != m:
        raise ValueError(f"{len(dates)} dates for {m} rows")
    scaler = ActionScaler(spec)
    u = scaler.denormalize(smooth_trajectories(m, seed).astype(np.float64))
    hour = np.arange(T) * 0.25
    allowed = np.stack(
        [np.ones(T, bool), (hour >= 6) & (hour < 22), (hour >= 6) & (hour < 22)]
    )
    x0 = np.zeros((m, D_X))
    x0[:, X["tes_soc"]] = 0.5
    x0[:, X["bat_soc"]] = 0.5
    np.savez(
        path,
        u=u,
        ctx=synthetic_context(m, seed),
        x0=x0,
        allowed=np.broadcast_to(allowed, (m, 3, T)).copy(),
        quota=np.tile([900.0, 300.0, 400.0], (m, 1)),
        deadline=np.tile([88, 88, 88], (m, 1)),
        feasible=np.ones(m, bool),
        date=np.array(dates),
    )
    return path
