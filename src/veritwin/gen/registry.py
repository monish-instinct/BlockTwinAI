"""Model registry: checkpoint files with a content hash and a JSON model card.

`save_model(path, diffusion, meta)` writes
- `<path>`: a torch checkpoint holding only `{"format", "config", "state_dict"}` (CPU tensors).
  It is byte-for-byte reproducible for the same architecture and weights, so its sha256 is the
  model's identity (the MODEL meta leaf committed on the ledger);
- `<path>.card.json`: `{"format", "file", "sha256", "size_bytes", "n_params", "model_config",
  "training_data_sha256", "settings", "meta", "torch_version", "created_utc"}`.

`load_model(path)` re-hashes the checkpoint bytes and refuses a file whose hash does not match
its card (tampering or a stale card). `model_hash(path)` is the hex sha256 of the file bytes.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from veritwin.gen.diffusion import Diffusion

CHECKPOINT_FORMAT = "veritwin-gen/1"


def card_path(path: str | os.PathLike[str]) -> Path:
    """Path of the model card next to a checkpoint: `<path>.card.json`."""
    return Path(str(path) + ".card.json")


def sha256_bytes(data: bytes) -> str:
    """Hex sha256 of a byte string."""
    return hashlib.sha256(data).hexdigest()


def model_hash(path: str | os.PathLike[str]) -> str:
    """Hex sha256 of the checkpoint file bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(obj: Any) -> Any:
    """Recursively convert numpy / torch / path values into JSON-serialisable Python values."""
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray | torch.Tensor):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def checkpoint_bytes(diffusion: Diffusion) -> bytes:
    """Serialise architecture config and weights (CPU, contiguous) to deterministic bytes."""
    state = {k: v.detach().to("cpu").contiguous() for k, v in diffusion.state_dict().items()}
    payload = {"format": CHECKPOINT_FORMAT, "config": diffusion.config(), "state_dict": state}
    buf = io.BytesIO()
    torch.save(payload, buf)
    return buf.getvalue()


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def save_model(
    path: str | os.PathLike[str], diffusion: Diffusion, meta: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Write the checkpoint and its card; return the card.

    `meta` may hold `training_data_sha256` (or `data_sha256`), `settings` (training settings)
    and any other JSON-serialisable entries, which go under the card's `meta`.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = checkpoint_bytes(diffusion)
    _atomic_write(path, data)

    rest = dict(meta or {})
    data_hash = rest.pop("training_data_sha256", None) or rest.pop("data_sha256", None)
    settings = rest.pop("settings", {})
    card = {
        "format": CHECKPOINT_FORMAT,
        "file": path.name,
        "sha256": sha256_bytes(data),
        "size_bytes": len(data),
        "n_params": diffusion.denoiser.n_params(),
        "model_config": diffusion.config(),
        "training_data_sha256": data_hash,
        "settings": settings,
        "meta": rest,
        "torch_version": torch.__version__,
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    card = _jsonable(card)
    _atomic_write(card_path(path), (json.dumps(card, indent=2, sort_keys=True) + "\n").encode())
    return card


def load_model(
    path: str | os.PathLike[str],
    *,
    map_location: str | torch.device = "cpu",
    verify: bool = True,
) -> tuple[Diffusion, dict[str, Any]]:
    """Load `(diffusion, card)` from a checkpoint written by `save_model`.

    With `verify` (default) the checkpoint's sha256 must equal the card's, else `ValueError`.
    A checkpoint without a card loads with a minimal card `{"file", "sha256", "card_missing"}`.
    The returned model is in eval mode on `map_location`.
    """
    path = Path(path)
    data = path.read_bytes()
    digest = sha256_bytes(data)
    cpath = card_path(path)
    if cpath.exists():
        card = json.loads(cpath.read_text())
        if verify and card.get("sha256") != digest:
            raise ValueError(
                f"checkpoint {path} sha256 {digest} does not match its card ({card.get('sha256')})"
            )
    else:
        card = {"file": path.name, "sha256": digest, "card_missing": True}

    payload = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint")
    diffusion = Diffusion.from_config(payload["config"])
    diffusion.load_state_dict(payload["state_dict"])
    return diffusion.to(map_location).eval(), card
