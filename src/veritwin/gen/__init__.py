"""Generative engine (M4): a conditional diffusion model over 24 h setpoint trajectories.

Modules
- `scaling`: physical action units <-> [-1, 1] per action dimension (`ActionScaler`).
- `conditioning`: per-step and global conditioning tensors from a `DayContext` and a state.
- `denoiser`: `TrajectoryDenoiser`, a small 1-D temporal U-Net with FiLM conditioning.
- `diffusion`: `Diffusion` (cosine schedule, epsilon prediction, DDIM + RePaint inpainting), `EMA`.
- `registry`: checkpoint save/load with a model card and sha256 content hash.
- `planner`: `GenerativeProposer`, which draws candidate plans in physical units.

Heavy submodules (torch) are imported lazily by attribute access, so `import veritwin.gen` is
cheap.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "EMA",
    "ActionScaler",
    "Diffusion",
    "GenerativeProposer",
    "TrajectoryDenoiser",
    "build_condition",
    "load_model",
    "model_hash",
    "save_model",
]

_LAZY = {
    "ActionScaler": "veritwin.gen.scaling",
    "Diffusion": "veritwin.gen.diffusion",
    "EMA": "veritwin.gen.diffusion",
    "GenerativeProposer": "veritwin.gen.planner",
    "TrajectoryDenoiser": "veritwin.gen.denoiser",
    "build_condition": "veritwin.gen.conditioning",
    "load_model": "veritwin.gen.registry",
    "model_hash": "veritwin.gen.registry",
    "save_model": "veritwin.gen.registry",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'veritwin.gen' has no attribute {name!r}")
