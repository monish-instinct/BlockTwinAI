"""Action scaling between physical units and the generator's normalised space [-1, 1].

Per action dimension (layout `veritwin.schema.ACTIONS`), the physical bounds are
- `q_ch_kw`  [0, chillers.count * capacity_kw_th]  kW_th
- `t_chws_c` [t_chws_min_c, t_chws_max_c]          degC
- `p_bat_kw` [-battery.p_max_kw, +battery.p_max_kw] kW (+ = charge)
- `run_mX`   [0, 1]                                 fraction of the step

and the map is affine: z = 2 (u - lo) / (hi - lo) - 1, so lo -> -1 and hi -> +1.
Works on numpy arrays and torch tensors of shape [..., D_U] (the last axis is the action axis).
"""

from __future__ import annotations

from typing import TypeVar

import numpy as np
import torch
from numpy.typing import NDArray

from veritwin.schema import ACTIONS, D_U, RUN_ACTIONS, A
from veritwin.spec import PlantSpec

ArrayT = TypeVar("ArrayT", np.ndarray, torch.Tensor)


def action_bounds(spec: PlantSpec) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Lower and upper physical bounds [D_U] of every action, in the units of `ACTIONS`."""
    lo = np.zeros(D_U, dtype=np.float64)
    hi = np.zeros(D_U, dtype=np.float64)
    lo[A["q_ch_kw"]], hi[A["q_ch_kw"]] = 0.0, spec.chillers.total_capacity_kw_th
    lo[A["t_chws_c"]], hi[A["t_chws_c"]] = spec.chillers.t_chws_min_c, spec.chillers.t_chws_max_c
    lo[A["p_bat_kw"]], hi[A["p_bat_kw"]] = -spec.battery.p_max_kw, spec.battery.p_max_kw
    for name in RUN_ACTIONS:
        lo[A[name]], hi[A[name]] = 0.0, 1.0
    if np.any(hi <= lo):
        bad = [ACTIONS[i] for i in np.flatnonzero(hi <= lo)]
        raise ValueError(f"degenerate action bounds for {bad}")
    return lo, hi


class ActionScaler:
    """Affine per-dimension map between physical actions and [-1, 1].

    Attributes `lo`, `hi`, `range` are float64 numpy arrays [D_U] in physical units.
    """

    def __init__(self, spec: PlantSpec) -> None:
        self.lo, self.hi = action_bounds(spec)
        self.range: NDArray[np.float64] = self.hi - self.lo

    # ---- helpers -------------------------------------------------------------------------------
    def _consts(self, like: ArrayT) -> tuple[ArrayT, ArrayT]:
        if isinstance(like, torch.Tensor):
            dtype = like.dtype if like.is_floating_point() else torch.get_default_dtype()
            lo = torch.as_tensor(self.lo, dtype=dtype, device=like.device)
            rng = torch.as_tensor(self.range, dtype=dtype, device=like.device)
            return lo, rng  # type: ignore[return-value]
        return self.lo, self.range  # type: ignore[return-value]

    @staticmethod
    def _check(u: ArrayT) -> None:
        if u.shape[-1] != D_U:
            raise ValueError(f"last axis must be D_U={D_U}, got shape {tuple(u.shape)}")

    # ---- maps ----------------------------------------------------------------------------------
    def normalize(self, u: ArrayT) -> ArrayT:
        """Physical actions [..., D_U] -> normalised [..., D_U] (bounds map to -1 and +1)."""
        self._check(u)
        if not isinstance(u, torch.Tensor):
            u = np.asarray(u, dtype=np.float64)
        lo, rng = self._consts(u)
        return 2.0 * (u - lo) / rng - 1.0

    def denormalize(self, z: ArrayT) -> ArrayT:
        """Normalised actions [..., D_U] -> physical units [..., D_U] (no clipping)."""
        self._check(z)
        if not isinstance(z, torch.Tensor):
            z = np.asarray(z, dtype=np.float64)
        lo, rng = self._consts(z)
        return lo + 0.5 * (z + 1.0) * rng

    # Aliases used by other modules.
    to_norm = normalize
    to_phys = denormalize

    def clip_physical(self, u: ArrayT) -> ArrayT:
        """Clip physical actions [..., D_U] to their bounds."""
        self._check(u)
        if isinstance(u, torch.Tensor):
            lo, rng = self._consts(u)
            return torch.minimum(torch.maximum(u, lo), lo + rng)
        return np.clip(np.asarray(u, dtype=np.float64), self.lo, self.hi)

    @staticmethod
    def clip_norm(z: ArrayT) -> ArrayT:
        """Clip normalised actions to [-1, 1]."""
        if isinstance(z, torch.Tensor):
            return z.clamp(-1.0, 1.0)
        return np.clip(z, -1.0, 1.0)
