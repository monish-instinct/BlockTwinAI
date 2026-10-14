"""`GenerativeProposer`: draws candidate day plans from the trained diffusion model.

`propose(day, x0, n, *, start_step=0, executed=None, seed=0)` returns n plans [n, T, D_U] in
physical units (`veritwin.schema.ACTIONS`), clipped to the action bounds. `x0` is the plant
state at `start_step` (`STATES` layout). For `start_step > 0` the executed prefix
(`executed[:start_step]`, physical units) is the known part of the trajectory: it is inpainted
(RePaint) during sampling and returned exactly (after clipping) in rows 0..start_step-1.

Optional `known` / `mask` ([T, D_U] physical values and bool, True = keep) fix further entries;
the bounded-repair "inpaint" mode (track R) uses this to regenerate only the attributed entries.
"""

from __future__ import annotations

import os
import warnings
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray

from veritwin.gen.conditioning import build_condition, day_arrays
from veritwin.gen.diffusion import Diffusion
from veritwin.gen.projection import project_plans
from veritwin.gen.registry import checkpoint_bytes, load_model, sha256_bytes
from veritwin.gen.scaling import ActionScaler
from veritwin.schema import D_U, D_X, DayContext
from veritwin.spec import PlantSpec


def default_device() -> str:
    """"mps" when Apple's Metal backend is available, else "cpu"."""
    return "mps" if torch.backends.mps.is_available() else "cpu"


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Turn a device request into a usable `torch.device`.

    None or "auto" selects `default_device()`. A request for "mps" or "cuda" that this machine
    cannot serve falls back to CPU with a `RuntimeWarning`.
    """
    if device is None or (isinstance(device, str) and device == "auto"):
        device = default_device()
    dev = torch.device(device)
    if dev.type == "mps" and not torch.backends.mps.is_available():
        warnings.warn("MPS requested but not available; using CPU", RuntimeWarning, stacklevel=2)
        return torch.device("cpu")
    if dev.type == "cuda" and not torch.cuda.is_available():
        warnings.warn("CUDA requested but not available; using CPU", RuntimeWarning, stacklevel=2)
        return torch.device("cpu")
    return dev


class GenerativeProposer:
    """Candidate-plan generator backed by a `Diffusion` checkpoint.

    Pass `model_path` (a checkpoint written by `veritwin.gen.registry.save_model`) or an
    in-memory `diffusion`. `steps`, `resample` and `eta` are the default DDIM/RePaint settings;
    `which` picks the context frame the plans are conditioned on ("frame" = forecast).
    Attributes: `model_hash` (hex sha256 of the checkpoint bytes), `card` (model card dict).
    """

    def __init__(
        self,
        spec: PlantSpec,
        model_path: str | os.PathLike[str] | None = None,
        device: str | torch.device | None = None,
        *,
        diffusion: Diffusion | None = None,
        steps: int = 20,
        resample: int = 2,
        eta: float = 0.0,
        which: str = "frame",
        batch_size: int = 64,
        project: bool = True,
    ) -> None:
        if (model_path is None) == (diffusion is None):
            raise ValueError("give exactly one of model_path or diffusion")
        self.spec = spec
        self.device = resolve_device(device)
        if model_path is not None:
            diffusion, card = load_model(model_path, map_location=self.device)
        else:
            assert diffusion is not None
            card = {"sha256": sha256_bytes(checkpoint_bytes(diffusion)), "in_memory": True}
        self.diffusion = diffusion.to(self.device).eval()
        self.card: dict[str, Any] = card
        self.model_hash: str = str(card["sha256"])
        self.scaler = ActionScaler(spec)
        self.horizon = spec.time.horizon_steps
        self.steps, self.resample, self.eta = int(steps), int(resample), float(eta)
        self.which = which
        self.batch_size = int(batch_size)
        self.project = bool(project)

    def _known_entries(
        self,
        start_step: int,
        executed: ArrayLike | None,
        known: ArrayLike | None,
        mask: ArrayLike | None,
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Physical known values [T, D_U] and keep-mask [T, D_U] (prefix wins on overlap)."""
        t_len = self.horizon
        known_phys = np.zeros((t_len, D_U))
        keep = np.zeros((t_len, D_U), dtype=bool)
        if (known is None) != (mask is None):
            raise ValueError("known and mask must be given together")
        if mask is not None:
            m = np.asarray(mask, dtype=bool)
            k = np.asarray(known, dtype=np.float64)
            if m.shape != (t_len, D_U) or k.shape != (t_len, D_U):
                raise ValueError(f"known and mask must be [{t_len}, {D_U}]")
            keep |= m
            known_phys[m] = self.scaler.clip_physical(k)[m]
        if start_step > 0:
            if executed is None:
                raise ValueError("start_step > 0 needs the executed prefix")
            ex = np.asarray(executed, dtype=np.float64)
            if ex.ndim != 2 or ex.shape[1] != D_U or ex.shape[0] < start_step:
                raise ValueError(f"executed must be [>= {start_step}, {D_U}], got {ex.shape}")
            known_phys[:start_step] = self.scaler.clip_physical(ex[:start_step])
            keep[:start_step] = True
        return known_phys, keep

    def propose(
        self,
        day: DayContext,
        x0: ArrayLike,
        n: int,
        *,
        start_step: int = 0,
        executed: ArrayLike | None = None,
        seed: int = 0,
        known: ArrayLike | None = None,
        mask: ArrayLike | None = None,
        steps: int | None = None,
        resample: int | None = None,
        project: bool | None = None,
    ) -> NDArray[np.float64]:
        """Draw n plans [n, T, D_U] (float64, physical units, clipped to the action bounds).

        With `project` (default: the constructor's setting, True) the free entries are passed
        through `veritwin.gen.projection.project_plans` (allowed windows, quotas, min-PLR band,
        ramp, tank / battery SOC windows, charging supply temperature); known entries are kept.
        """
        t_len = self.horizon
        if n < 1:
            raise ValueError("n must be >= 1")
        if len(day.frame) != t_len:
            raise ValueError(f"day has {len(day.frame)} steps, the model plans {t_len}")
        if not 0 <= start_step < t_len:
            raise ValueError(f"start_step must be in [0, {t_len - 1}]")
        x0 = np.asarray(x0, dtype=np.float64).reshape(D_X)
        seq, glob = build_condition(day, x0, start_step, self.spec, which=self.which)
        known_phys, keep = self._known_entries(start_step, executed, known, mask)
        has_known = bool(keep.any())
        known_norm = self.scaler.normalize(known_phys) if has_known else None

        gen = torch.Generator().manual_seed(int(seed))
        chunks = []
        for lo in range(0, n, self.batch_size):
            k = min(self.batch_size, n - lo)
            z = self.diffusion.sample(
                seq,
                glob,
                k,
                known=known_norm if has_known else None,
                mask=keep if has_known else None,
                steps=self.steps if steps is None else steps,
                resample=self.resample if resample is None else resample,
                generator=gen,
                eta=self.eta,
            )
            # Move to CPU first, then cast: a combined .to("cpu", float64) on an MPS tensor
            # returns garbage in torch 2.14 (MPS has no float64).
            chunks.append(z.detach().cpu().to(torch.float64).numpy())
        u = self.scaler.clip_physical(self.scaler.denormalize(np.concatenate(chunks, axis=0)))
        if has_known:
            u[:, keep] = known_phys[keep]
        if self.project if project is None else project:
            allowed, quota, deadline = day_arrays(day)
            u = project_plans(u, keep, x0, day.context_array(self.which), allowed, quota,
                              deadline, start_step, self.spec)
            u = self.scaler.clip_physical(u)
            if has_known:
                u[:, keep] = known_phys[keep]
        return u

    def inpaint(
        self,
        day: DayContext,
        x0: ArrayLike,
        u: ArrayLike,
        mask: ArrayLike,
        n: int,
        *,
        start_step: int = 0,
        seed: int = 0,
    ) -> NDArray[np.float64]:
        """Regenerate the entries of plan `u` [T, D_U] where `mask` is False.

        Entries with `mask` True and the executed prefix (rows < start_step of `u`) are kept.
        Returns n plans [n, T, D_U] in physical units.
        """
        u = np.asarray(u, dtype=np.float64)
        return self.propose(
            day, x0, n, start_step=start_step, executed=u if start_step > 0 else None,
            seed=seed, known=u, mask=mask,
        )
