"""Twin version hash and parameter files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from veritwin.spec import PlantSpec
from veritwin.twin.model import TwinModel
from veritwin.twin.params import TwinParams
from veritwin.twin.versioning import (
    TWIN_CODE_VERSION,
    canonical_params_json,
    load_params,
    load_params_file,
    save_params,
    spec_hash,
    twin_version,
)


def test_hash_is_deterministic_sha256(spec: PlantSpec) -> None:
    p = TwinParams.from_spec(spec)
    h = twin_version(p, "v1")
    assert len(h) == 64 and int(h, 16) >= 0
    assert h == twin_version(TwinParams.from_spec(spec), "v1")
    text = canonical_params_json(p, "v1")
    assert " " not in text and json.loads(text)["code_version"] == "v1"


def test_hash_changes_with_params_and_code_version(spec: PlantSpec) -> None:
    p = TwinParams.from_spec(spec)
    base = twin_version(p, "v1")
    assert twin_version(p, "v2") != base
    assert twin_version(p.replace(cop_scale=0.99), "v1") != base
    assert twin_version(p.replace(base_load_bias_kw=0.5), "v1") != base
    assert twin_version(p.replace(rate_m3=40.001), "v1") != base


def test_hash_ignores_float_noise(spec: PlantSpec) -> None:
    p = TwinParams.from_spec(spec)
    noisy = p.replace(tes_capacity_kwh=p.tes_capacity_kwh * (1 + 1e-14),
                      eir_ft_c4=p.eir_ft_c4 * (1 - 1e-14))
    assert noisy != p
    assert twin_version(noisy) == twin_version(p)


def test_save_load_round_trip(spec: PlantSpec, tmp_path: Path) -> None:
    p = TwinParams.from_spec(spec).replace(cop_scale=0.9321, base_load_bias_kw=-2.5)
    path = tmp_path / "params" / "twin_params_v1.json"
    version = save_params(p, path, meta={"cv_rmse_grid": 0.12})
    assert version == twin_version(p, TWIN_CODE_VERSION)
    assert load_params(path) == p
    q, header = load_params_file(path)
    assert q == p
    assert header["twin_version"] == version
    assert header["code_version"] == TWIN_CODE_VERSION
    assert header["meta"] == {"cv_rmse_grid": 0.12}


def test_load_rejects_edited_file(spec: PlantSpec, tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    save_params(TwinParams.from_spec(spec), path)
    doc = json.loads(path.read_text())
    doc["params"]["pv_scale"] = 0.5
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="does not match"):
        load_params(path)


def test_load_bare_object(spec: PlantSpec, tmp_path: Path) -> None:
    p = TwinParams.from_spec(spec)
    path = tmp_path / "bare.json"
    path.write_text(p.to_json())
    assert load_params(path) == p


def test_model_version_matches_params(spec: PlantSpec) -> None:
    p = TwinParams.from_spec(spec).replace(cop_scale=0.95)
    tw = TwinModel(spec, p)
    assert tw.version() == twin_version(p, spec=spec)
    assert tw.version("other") == twin_version(p, "other", spec=spec)
    assert tw.version() == twin_version(p, spec_sha256=spec_hash(spec))
    assert tw.version() != twin_version(p)               # the spec is part of the identity


def test_version_binds_plant_spec(spec: PlantSpec, tmp_path: Path) -> None:
    """Regression: twins with different constraint limits shared one version hash."""
    grid2 = spec.grid.model_copy(update={"contracted_demand_kva": 2000.0})
    spec2 = spec.model_copy(update={"grid": grid2})
    st2 = spec.model_copy(update={"storage": spec.storage.model_copy(update={"soc_max": 0.9})})
    v = TwinModel(spec).version()
    assert TwinModel(spec2).version() != v and TwinModel(st2).version() != v
    assert TwinModel(spec.model_copy()).version() == v    # same content, same hash
    assert len(spec_hash(spec)) == 64 and spec_hash(spec2) != spec_hash(spec)
    with pytest.raises(ValueError, match="does not match"):
        twin_version(TwinParams.from_spec(spec), spec=spec, spec_sha256=spec_hash(spec2))
    # parameter files written with the spec carry its hash and match TwinModel.version()
    p = TwinParams.from_spec(spec).replace(cop_scale=0.97)
    path = tmp_path / "p.json"
    version = save_params(p, path, spec=spec)
    assert version == TwinModel(spec, p).version()
    q, header = load_params_file(path)
    assert q == p and header["spec_sha256"] == spec_hash(spec)
    assert header["twin_version"] == version
    doc = json.loads(path.read_text())
    doc["spec_sha256"] = spec_hash(spec2)                 # swapping the spec is detected
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="does not match"):
        load_params_file(path)
