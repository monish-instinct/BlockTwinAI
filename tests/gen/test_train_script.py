"""Smoke test of scripts/train_generator.py on a tiny synthetic dataset (seconds, CPU)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from tests.gen.synth import T, write_synthetic_dataset
from veritwin.gen.conditioning import D_GLOB, D_SEQ
from veritwin.gen.planner import GenerativeProposer
from veritwin.gen.registry import card_path, load_model, model_hash
from veritwin.schema import D_U, D_X
from veritwin.spec import REPO_ROOT, PlantSpec

SCRIPT = REPO_ROOT / "scripts" / "train_generator.py"

TINY_ARGS = [
    "--steps", "12", "--batch-size", "4", "--base-channels", "8", "--channel-mults", "1,2",
    "--res-per-level", "1", "--emb-dim", "16", "--attn-heads", "0", "--n-train-steps", "20",
    "--log-every", "5", "--warmup", "2", "--device", "cpu", "--sample-steps", "2",
]


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("train_generator", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_generator"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_helpers(script: ModuleType) -> None:
    keys = np.array([f"2025-03-{d:02d}" for d in range(1, 11)])
    s = script.split_days(keys, 3, seed=0)
    assert len(s.train_idx) == 7 and len(s.val_idx) == 3 and not set(s.train_idx) & set(s.val_idx)
    assert s.n_train_days == 7 and len(s.heldout_days) == 3
    s = script.split_days(keys[:2], 20, seed=0)            # at least one day stays for training
    assert len(s.train_idx) == 1 and len(s.val_idx) == 1
    s = script.split_days(keys[:1], 5, seed=0)
    assert len(s.train_idx) == 1 and len(s.val_idx) == 0 and len(s.eval_idx) == 0
    assert script.lr_factor(0, 100, 10) == pytest.approx(0.1)
    assert script.lr_factor(10, 100, 10) == pytest.approx(1.0)
    assert script.lr_factor(100, 100, 10) == pytest.approx(0.1)


def test_split_days_holds_out_whole_dates(script: ModuleType) -> None:
    """Several rows per date (scenario variants): a date is never in both sets."""
    rng = np.random.default_rng(1)
    dates = np.array([f"2025-07-{d:02d}" for d in range(1, 11)])
    keys = rng.permutation(np.repeat(dates, 3))            # 30 rows, 10 dates x 3 variants
    for seed in range(20):
        s = script.split_days(keys, 4, seed=seed)
        train_days, val_days = set(keys[s.train_idx]), set(keys[s.val_idx])
        assert not train_days & val_days
        assert len(val_days) == 4 and len(train_days) == 6 and s.n_train_days == 6
        assert len(s.val_idx) == 12 and len(s.train_idx) == 18    # every row of a held-out day
        assert sorted(s.train_idx.tolist() + s.val_idx.tolist()) == list(range(30))
        assert set(s.heldout_days) == val_days
        # one row per held-out date, in the held-out day order, all distinct dates
        assert len(s.eval_idx) == 4 and keys[s.eval_idx].tolist() == s.heldout_days.tolist()
        assert set(s.eval_idx) <= set(s.val_idx)
    a, b = script.split_days(keys, 4, seed=3), script.split_days(keys, 4, seed=3)
    assert np.array_equal(a.val_idx, b.val_idx) and np.array_equal(a.eval_idx, b.eval_idx)


def test_day_keys(script: ModuleType) -> None:
    data = {
        "u": np.zeros((4, 2, 1)),
        "date": np.array(
            ["2025-06-01", "2025-06-01T00:00:00+05:30", "2025-06-02 00:00:00", "synthetic-007"]
        ),
    }
    keys, split_by = script.day_keys(data)
    assert split_by == "date"
    assert keys.tolist() == ["2025-06-01", "2025-06-01", "2025-06-02", "synthetic-007"]
    s = script.split_days(keys, 1, seed=0)
    assert not set(keys[s.train_idx]) & set(keys[s.val_idx])
    keys, split_by = script.day_keys({"u": np.zeros((3, 2, 1))})
    assert split_by == "row" and len(set(keys)) == 3


def test_dataset_checks(script: ModuleType, spec: PlantSpec, tmp_path: Path) -> None:
    path = write_synthetic_dataset(tmp_path / "ds.npz", spec, m=6)
    data, stats = script.load_dataset(path)
    assert data["u"].shape == (6, T, D_U)
    assert stats == {"n_rows_total": 6, "n_feasible": 6, "n_dropped": 0,
                     "feasibility_filter": "applied", "n_used": 6}
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["feasible"] = np.array([True, False, True, True, False, True])
    np.savez(tmp_path / "ds2.npz", **arrays)
    filtered, stats = script.load_dataset(tmp_path / "ds2.npz")
    assert stats["n_rows_total"] == 6 and stats["n_feasible"] == 4 and stats["n_dropped"] == 2
    assert len(filtered["u"]) == 4 and filtered["date"].tolist() == [
        "2025-03-01", "2025-03-03", "2025-03-04", "2025-03-06"
    ]
    no_date = {k: v for k, v in arrays.items() if k != "date"}
    np.savez(tmp_path / "nodate.npz", **no_date)
    assert "date" not in script.load_dataset(tmp_path / "nodate.npz")[0]   # nothing fabricated
    np.savez(tmp_path / "baddate.npz", **{**arrays, "date": np.array(["2025-03-01"] * 5)})
    with pytest.raises(ValueError, match="date"):
        script.load_dataset(tmp_path / "baddate.npz")
    arrays["x0"] = np.zeros((6, D_X + 1))
    np.savez(tmp_path / "bad.npz", **arrays)
    with pytest.raises(ValueError, match="x0"):
        script.load_dataset(tmp_path / "bad.npz")


def test_dataset_all_infeasible_is_refused(
    script: ModuleType, spec: PlantSpec, tmp_path: Path
) -> None:
    """All rows flagged infeasible: refuse, unless explicitly allowed (then recorded)."""
    path = write_synthetic_dataset(tmp_path / "ds.npz", spec, m=4)
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["feasible"] = np.zeros(4, bool)
    np.savez(tmp_path / "infeas.npz", **arrays)
    with pytest.raises(ValueError, match="twin-feasible"):
        script.load_dataset(tmp_path / "infeas.npz")
    data, stats = script.load_dataset(tmp_path / "infeas.npz", allow_infeasible=True)
    assert len(data["u"]) == 4
    assert stats["feasibility_filter"] == "skipped_all_infeasible"
    assert stats["n_feasible"] == 0 and stats["n_rows_total"] == 4 and stats["n_used"] == 4
    with pytest.raises(ValueError, match="twin-feasible"):    # train() refuses too
        script.main(["--data", str(tmp_path / "infeas.npz"), "--out",
                     str(tmp_path / "m.pt"), "--no-eval", *TINY_ARGS])
    assert not (tmp_path / "m.pt").exists()
    no_flag = {k: v for k, v in arrays.items() if k != "feasible"}
    np.savez(tmp_path / "noflag.npz", **no_flag)
    _, stats = script.load_dataset(tmp_path / "noflag.npz")
    assert stats["feasibility_filter"] == "absent" and stats["n_feasible"] is None
    np.savez(tmp_path / "badflag.npz", **{**arrays, "feasible": np.ones(3, bool)})
    with pytest.raises(ValueError, match="feasible"):
        script.load_dataset(tmp_path / "badflag.npz")


def test_batch_maker_prefix_masks(script: ModuleType, spec: PlantSpec, tmp_path: Path) -> None:
    import torch

    data, _ = script.load_dataset(write_synthetic_dataset(tmp_path / "ds.npz", spec, m=5))
    maker = script.BatchMaker(data, spec, torch.device("cpu"))
    assert maker.states.shape == (5, T + 1, D_X)
    u0, seq, glob, known = maker.make(np.array([0, 1, 2]), np.array([0, 10, 95]))
    assert u0.shape == (3, T, D_U) and u0.abs().max() <= 1.0
    assert glob.shape == (3, D_GLOB) and seq.shape == (3, T, D_SEQ)
    assert known.shape == (3, T, 1)
    assert known[:, :, 0].sum(dim=1).tolist() == [0, 10, 95]
    assert torch.equal(seq[:, :, -1].bool(), known[:, :, 0])


def test_train_end_to_end(script: ModuleType, spec: PlantSpec, tmp_path: Path) -> None:
    data = write_synthetic_dataset(tmp_path / "ds.npz", spec, m=8)
    out = tmp_path / "models" / "gen_test.pt"
    rc = script.main(
        ["--data", str(data), "--out", str(out), "--val-days", "2", "--eval-days", "2",
         "--eval-samples", "3", "--twin-params", str(tmp_path / "none.json"), *TINY_ARGS]
    )
    assert rc == 0
    assert out.exists() and card_path(out).exists()
    card = json.loads(card_path(out).read_text())
    assert card["sha256"] == model_hash(out) and card["n_params"] > 0
    assert card["training_data_sha256"] == script.file_sha256(data)
    meta = card["meta"]
    assert meta["training"]["steps_done"] == 12
    assert [h["step"] for h in meta["training"]["history"]] == [5, 10, 12]
    assert all(np.isfinite(h["loss"]) for h in meta["training"]["history"])
    assert meta["dataset"]["n_train"] == 6 and meta["dataset"]["n_heldout"] == 2
    assert meta["dataset"]["split_by"] == "date"
    assert meta["dataset"]["n_heldout_dates"] == 2 and meta["dataset"]["n_train_dates"] == 6
    assert meta["dataset"]["n_rows_total"] == 8 and meta["dataset"]["n_feasible"] == 8
    assert meta["dataset"]["n_dropped"] == 0
    assert meta["dataset"]["feasibility_filter"] == "applied"
    evaluation = meta["twin_feasibility_before_repair"]
    assert evaluation["status"] in {"ok", "twin_unavailable", "error"}
    if evaluation["status"] == "ok":
        assert 0.0 <= evaluation["feasibility_rate"] <= 1.0 and evaluation["n_days"] == 2

    diffusion, _ = load_model(out)
    assert diffusion.denoiser.config.base_channels == 8
    prop = GenerativeProposer(spec, out, device="cpu", steps=2)
    from veritwin.context.scenarios import make_day

    x0 = np.zeros(D_X)
    u = prop.propose(make_day(spec, "2025-06-01", seed=0), x0, 2)
    assert u.shape == (2, T, D_U) and np.isfinite(u).all()


def test_train_no_eval_and_wall_cap(script: ModuleType, spec: PlantSpec, tmp_path: Path) -> None:
    data = write_synthetic_dataset(tmp_path / "ds.npz", spec, m=4)
    out = tmp_path / "gen.pt"
    args = script.parse_args(
        ["--data", str(data), "--out", str(out), "--no-eval", "--max-minutes", "1e-9",
         *TINY_ARGS]
    )
    card = script.train(args)
    assert card["meta"]["twin_feasibility_before_repair"] == {"status": "skipped"}
    assert card["meta"]["training"]["steps_done"] == 1


class _FakeResult:
    def __init__(self, margins) -> None:
        self.margins = margins


class _FakeTwin:
    """Rates a plan feasible when its first chiller command is in the lower half of the range."""

    def __init__(self, spec: PlantSpec) -> None:
        self.half = 0.5 * spec.chillers.total_capacity_kw_th

    def rollout(self, u, x0, ctx, day):
        import torch

        worst = u[:, 0, 0] - self.half                     # > 0 = "violation"
        return _FakeResult(worst.reshape(-1, 1, 1).expand(-1, T, 2).clone().to(torch.float64))


def test_train_holds_out_whole_dates(
    script: ModuleType, spec: PlantSpec, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """12 rows over 4 dates (3 variants each): 2 held-out dates take all 6 of their rows, and
    the twin evaluates one row per held-out date even when more evaluation days are asked."""
    days = [f"2025-06-0{d}" for d in range(1, 5)]
    dates = [days[i % 4] for i in range(12)]
    data = write_synthetic_dataset(tmp_path / "ds.npz", spec, m=12, dates=dates)
    monkeypatch.setattr(script, "load_twin", lambda spec, path: _FakeTwin(spec))
    args = script.parse_args(
        ["--data", str(data), "--out", str(tmp_path / "gen.pt"), "--val-days", "2",
         "--eval-days", "5", "--eval-samples", "2", *TINY_ARGS]
    )
    meta = script.train(args)["meta"]
    dataset, evaluation = meta["dataset"], meta["twin_feasibility_before_repair"]
    assert dataset["split_by"] == "date"
    assert dataset["n_heldout_dates"] == 2 and dataset["n_train_dates"] == 2
    assert dataset["n_heldout"] == 6 and dataset["n_train"] == 6
    held = set(dataset["heldout_dates"])
    assert len(held) == 2 and held <= set(days)
    assert evaluation["status"] == "ok" and evaluation["n_days"] == 2
    assert set(evaluation["eval_days"]) == held and len(evaluation["eval_days"]) == 2
    assert all(dates[i] in held for i in evaluation["eval_rows"])


def test_evaluate_twin_feasibility_with_fake_twin(
    script: ModuleType, spec: PlantSpec, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    from tests.gen.synth import make_tiny_diffusion

    data, _ = script.load_dataset(write_synthetic_dataset(tmp_path / "ds.npz", spec, m=3))
    diffusion = make_tiny_diffusion()
    with torch.no_grad():
        for p in diffusion.denoiser.out_conv.parameters():
            p.normal_(0.0, 0.3)
    monkeypatch.setattr(script, "load_twin", lambda spec, path: _FakeTwin(spec))
    res = script.evaluate_twin_feasibility(
        spec, diffusion, data, np.array([0, 2]), 16, device=torch.device("cpu"),
        sample_steps=3, seed=0, twin_params=tmp_path / "none.json",
    )
    assert res["status"] == "ok" and res["n_days"] == 2 and len(res["per_day"]) == 2
    assert 0.0 <= res["feasibility_rate"] <= 1.0
    assert all(r in {k / 16 for k in range(17)} for r in res["per_day"])
    no_date = {k: v for k, v in data.items() if k != "date"}        # placeholder calendar day
    res = script.evaluate_twin_feasibility(
        spec, diffusion, no_date, np.array([1]), 2, device=torch.device("cpu"),
        sample_steps=2, seed=0, twin_params=tmp_path / "none.json",
    )
    assert res["status"] == "ok" and res["n_days"] == 1

    def broken(spec, path):
        raise ImportError("no twin")

    monkeypatch.setattr(script, "load_twin", broken)
    res = script.evaluate_twin_feasibility(
        spec, diffusion, data, np.array([0]), 2, device=torch.device("cpu"),
        sample_steps=2, seed=0, twin_params=tmp_path / "none.json",
    )
    assert res["status"] == "twin_unavailable"
    assert script.evaluate_twin_feasibility(
        spec, diffusion, data, np.array([], dtype=int), 2, device=torch.device("cpu"),
        sample_steps=2, seed=0, twin_params=tmp_path / "none.json",
    ) == {"status": "no_heldout_days"}
