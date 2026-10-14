"""Canonical JSON and content-addressed artifact store tests."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from veritwin.ledger.artifacts import (
    ArtifactStore,
    canonical_json,
    canonicalize,
    json_sha256,
    normalise_digest,
    sha256_hex,
)
from veritwin.ledger.encoding import MetaLeaf


def test_canonical_json_known_answer() -> None:
    obj = {"b": [1, 2.5, None, True], "a": {"z": "x", "y": 0.1 + 0.2}, "c": -0.0}
    out = canonical_json(obj)
    assert out == b'{"a":{"y":0.3,"z":"x"},"b":[1,2.5,null,true],"c":0.0}'
    assert json_sha256(obj) == hashlib.sha256(out).hexdigest()


def test_float_rounding_to_6dp() -> None:
    assert canonical_json([1.23456749, 1.2345675, 1e-7, -1e-7, 123456.0000004]) == (
        b"[1.234567,1.234568,0.0,0.0,123456.0]"
    )
    # values equal after rounding hash equal; different ones do not
    assert json_sha256({"x": 0.1234561}) == json_sha256({"x": 0.12345609})
    assert json_sha256({"x": 0.123456}) != json_sha256({"x": 0.123457})


def test_key_order_and_whitespace_do_not_matter() -> None:
    a = {"report": {"feasible": True, "max_margin": -0.25}, "n": 3}
    b = json.loads('{ "n" : 3, "report" : { "max_margin" : -0.25, "feasible" : true } }')
    assert canonical_json(a) == canonical_json(b)


def test_numpy_pandas_and_bytes() -> None:
    obj = {
        "arr": np.array([[1.0, 2.0000004], [np.nan_to_num(3.5), 4.0]]),
        "i": np.int64(7),
        "f": np.float32(0.25),
        "b": np.bool_(True),
        "ts": pd.Timestamp("2026-10-12 06:00", tz="Asia/Kolkata"),
        "h": b"\x01\xff",
        "p": Path("artifacts/x"),
        3: "int key",
    }
    out = json.loads(canonical_json(obj))
    assert out["arr"] == [[1.0, 2.0], [3.5, 4.0]]
    assert out["i"] == 7 and out["f"] == 0.25 and out["b"] is True
    assert out["ts"] == "2026-10-12T06:00:00+05:30"
    assert out["h"] == "0x01ff" and out["p"] == "artifacts/x" and out["3"] == "int key"


def test_dataclass_and_to_dict_objects() -> None:
    @dataclasses.dataclass
    class Point:
        x: float
        y: tuple[int, ...]

    assert canonicalize(Point(1.0000001, (1, 2))) == {"x": 1.0, "y": [1, 2]}
    leaf = MetaLeaf("MODEL", b"\x11" * 32)
    assert canonicalize(leaf) == leaf.to_dict()


@pytest.mark.parametrize(
    "bad, exc",
    [
        ({"x": float("nan")}, ValueError),
        ([float("inf")], ValueError),
        (np.array([np.nan]), ValueError),
        ({1, 2}, TypeError),
        ({(1, 2): 3}, TypeError),
        ({True: 1}, TypeError),
        ({1: "a", "1": "b"}, ValueError),
        (object(), TypeError),
    ],
)
def test_rejected_values(bad: object, exc: type[Exception]) -> None:
    with pytest.raises(exc):
        canonical_json(bad)


def test_normalise_digest() -> None:
    d = sha256_hex(b"x")
    assert normalise_digest(d) == d
    assert normalise_digest("0x" + d.upper()) == d
    assert normalise_digest(bytes.fromhex(d)) == d
    for bad in ("0x1234", "g" * 64, b"\x00" * 31):
        with pytest.raises(ValueError):
            normalise_digest(bad)


def test_store_round_trip(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    report = {"feasible": True, "max_margin": -0.0123456789, "constraints": {"tes_soc_min": -0.1}}
    d = store.put_json(report)
    assert d == json_sha256(report) == hashlib.sha256(canonical_json(report)).hexdigest()
    assert store.path(d) == tmp_path / "artifacts" / d[:2] / d
    assert d in store and store.has("0x" + d)
    assert store.get(d) == canonical_json(report)
    assert store.get_json(d)["max_margin"] == pytest.approx(-0.012346)
    assert store.verify(d)
    # idempotent
    assert store.put_json(json.loads(canonical_json(report))) == d
    blob = b"\x00checkpoint bytes\xff"
    d2 = store.put_bytes(blob)
    assert d2 == hashlib.sha256(blob).hexdigest()
    assert store.get(bytes.fromhex(d2)) == blob
    assert sorted(store) == sorted([d, d2])
    assert not list((tmp_path / "artifacts").glob("**/.tmp-*"))


def test_store_detects_corruption_and_missing(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    d = store.put_bytes(b"original")
    store.path(d).write_bytes(b"tampered")
    assert not store.verify(d)
    with pytest.raises(ValueError):
        store.get(d)
    assert store.get(d, check=False) == b"tampered"
    # re-putting the original repairs the blob
    assert store.put_bytes(b"original") == d
    assert store.verify(d)
    missing = sha256_hex(b"never stored")
    assert missing not in store
    assert not store.verify(missing)
    with pytest.raises(KeyError):
        store.get(missing)
    assert "not a digest" not in store
    assert list(ArtifactStore(tmp_path / "empty")) == []


def test_default_root_is_relative_artifacts_dir() -> None:
    assert ArtifactStore().root == Path("artifacts")
