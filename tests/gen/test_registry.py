"""Model registry: checkpoint + card, stable content hash, tamper detection, round trip."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tests.gen.synth import make_tiny_diffusion
from veritwin.gen.diffusion import Diffusion
from veritwin.gen.registry import card_path, load_model, model_hash, save_model


def test_save_writes_checkpoint_and_card(tmp_path: Path, tiny_diffusion: Diffusion) -> None:
    path = tmp_path / "models" / "gen.pt"
    card = save_model(
        path, tiny_diffusion,
        {"training_data_sha256": "ab" * 32, "settings": {"lr": 1e-3, "path": tmp_path},
         "note": "unit test"},
    )
    assert path.exists() and card_path(path).exists()
    assert card_path(path).name == "gen.pt.card.json"
    on_disk = json.loads(card_path(path).read_text())
    assert on_disk == card
    assert card["sha256"] == model_hash(path)
    assert len(card["sha256"]) == 64 and int(card["sha256"], 16) >= 0
    assert card["training_data_sha256"] == "ab" * 32
    assert card["settings"]["lr"] == 1e-3 and card["settings"]["path"] == str(tmp_path)
    assert card["meta"] == {"note": "unit test"}
    assert card["n_params"] == tiny_diffusion.denoiser.n_params()
    assert card["model_config"] == json.loads(json.dumps(tiny_diffusion.config()))


def test_hash_stable_and_sensitive_to_weights(tmp_path: Path) -> None:
    a = make_tiny_diffusion(seed=0)
    save_model(tmp_path / "a1.pt", a, {"settings": {"run": 1}})
    save_model(tmp_path / "a2.pt", a, {"settings": {"run": 2}})   # metadata does not matter
    b = make_tiny_diffusion(seed=0)                                   # same weights, new object
    save_model(tmp_path / "b.pt", b)
    h = model_hash(tmp_path / "a1.pt")
    assert h == model_hash(tmp_path / "a1.pt")
    assert h == model_hash(tmp_path / "a2.pt") == model_hash(tmp_path / "b.pt")

    loaded, _ = load_model(tmp_path / "a1.pt")
    save_model(tmp_path / "reloaded.pt", loaded)
    assert model_hash(tmp_path / "reloaded.pt") == h

    with torch.no_grad():
        next(b.denoiser.parameters()).view(-1)[0] += 1e-3
    save_model(tmp_path / "b_changed.pt", b)
    assert model_hash(tmp_path / "b_changed.pt") != h


def test_load_round_trip_gives_identical_samples(
    tmp_path: Path, tiny_diffusion, cond_batch
) -> None:
    with torch.no_grad():
        for p in tiny_diffusion.denoiser.out_conv.parameters():
            p.normal_(0.0, 0.1)
    path = tmp_path / "gen.pt"
    save_model(path, tiny_diffusion)
    loaded, card = load_model(path)
    assert card["sha256"] == model_hash(path)
    assert not loaded.training
    seq, glob = cond_batch(1)
    x = tiny_diffusion.sample(seq[0], glob[0], 3, steps=4,
                              generator=torch.Generator().manual_seed(1))
    y = loaded.sample(seq[0], glob[0], 3, steps=4, generator=torch.Generator().manual_seed(1))
    assert torch.equal(x, y)


def test_tampered_checkpoint_is_rejected(tmp_path: Path, tiny_diffusion: Diffusion) -> None:
    path = tmp_path / "gen.pt"
    save_model(path, tiny_diffusion)
    other = make_tiny_diffusion(seed=1)
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF                              # flip one byte
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="does not match"):
        load_model(path)
    # a different valid checkpoint under the old card is rejected as well
    save_model(tmp_path / "other.pt", other)
    path.write_bytes((tmp_path / "other.pt").read_bytes())
    with pytest.raises(ValueError, match="does not match"):
        load_model(path)
    loaded, card = load_model(path, verify=False)
    assert isinstance(loaded, Diffusion) and card["sha256"] != model_hash(path)


def test_missing_card_and_wrong_format(tmp_path: Path, tiny_diffusion: Diffusion) -> None:
    path = tmp_path / "gen.pt"
    save_model(path, tiny_diffusion)
    card_path(path).unlink()
    _, card = load_model(path)
    assert card["card_missing"] is True and card["sha256"] == model_hash(path)

    bad = tmp_path / "bad.pt"
    torch.save({"format": "something-else", "state_dict": {}}, bad)
    with pytest.raises(ValueError, match="not a"):
        load_model(bad)
