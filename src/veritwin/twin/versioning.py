"""Twin versioning: a content hash of (parameters, code version, plant spec) and parameter files.

``twin_version`` is the SHA-256 (hex, 64 characters) of the canonical JSON
``{"code_version": ..., "params": {...}, "spec_sha256": ...}`` with sorted keys, no whitespace
and every float rounded to ``SIG_DIGITS`` significant digits, so float noise far below
calibration precision (e.g. a save/load round trip) does not change the version, while any real
parameter change does.

The twin's verdicts also depend on the `PlantSpec` it is built with (constraint limits such as
the grid import limit and the SOC bands, ratings, tariff, time step). ``spec_sha256`` (see
`spec_hash`) binds those limits into the version, so two twins that certify plans against
different limits never share a hash. `TwinModel.version` always includes it. Without a spec the
key is omitted (a parameters-only hash, as in format 1 files).

Parameter files are JSON::

    {"format": "veritwin.twin_params/1", "twin_version": "<hex>", "code_version": "...",
     "spec_sha256": "<hex>" (optional), "params": {name: value, ...}, "meta": {...}}

``load_params`` also accepts a bare ``{name: value}`` object.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from veritwin.spec import PlantSpec
from veritwin.twin.params import TwinParams

# Bump when model.py or constraints.py change the physics, so stored plans name the right twin.
# 1.1: straight-through tank SOC for the SOC margins, tes_charge_temp constraint, spec in hash.
TWIN_CODE_VERSION = "veritwin.twin/1.1"
FILE_FORMAT = "veritwin.twin_params/1"
SIG_DIGITS = 10


def _round_sig(v: float, digits: int = SIG_DIGITS) -> float:
    """Round to ``digits`` significant digits; -0.0 becomes 0.0."""
    if not math.isfinite(v):
        raise ValueError(f"cannot hash non-finite value {v!r}")
    r = float(f"{v:.{digits}g}")
    return 0.0 if r == 0.0 else r


def _canonical(obj: Any) -> Any:
    """JSON-able copy with floats rounded (`_round_sig`) and tuples as lists."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return _round_sig(obj)
    if isinstance(obj, dict):
        return {str(k): _canonical(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    raise TypeError(f"cannot canonicalise {type(obj).__name__}")


def canonical_spec_json(spec: PlantSpec) -> str:
    """Canonical JSON of the whole plant specification (sorted keys, rounded floats)."""
    doc = _canonical(spec.model_dump(mode="json"))
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)


def spec_hash(spec: PlantSpec) -> str:
    """SHA-256 hex digest of `canonical_spec_json`."""
    return hashlib.sha256(canonical_spec_json(spec).encode("utf-8")).hexdigest()


def _resolve_spec_hash(spec: PlantSpec | None, spec_sha256: str | None) -> str | None:
    if spec is None:
        return spec_sha256
    h = spec_hash(spec)
    if spec_sha256 is not None and spec_sha256 != h:
        raise ValueError(f"spec_sha256 {spec_sha256} does not match the given spec ({h})")
    return h


def canonical_params_json(
    params: TwinParams,
    code_version: str = TWIN_CODE_VERSION,
    *,
    spec: PlantSpec | None = None,
    spec_sha256: str | None = None,
) -> str:
    """Canonical JSON text hashed by `twin_version` (``spec_sha256`` included when known)."""
    doc: dict[str, Any] = {
        "code_version": str(code_version),
        "params": {k: _round_sig(v) for k, v in params.to_dict().items()},
    }
    h = _resolve_spec_hash(spec, spec_sha256)
    if h is not None:
        doc["spec_sha256"] = str(h)
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)


def twin_version(
    params: TwinParams,
    code_version: str = TWIN_CODE_VERSION,
    *,
    spec: PlantSpec | None = None,
    spec_sha256: str | None = None,
) -> str:
    """SHA-256 hex digest identifying a twin: parameters + code version (+ plant spec).

    Pass ``spec`` (or its precomputed ``spec_sha256``) to bind the constraint limits and ratings
    the twin certifies against; `TwinModel.version` always does.
    """
    text = canonical_params_json(params, code_version, spec=spec, spec_sha256=spec_sha256)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save_params(
    params: TwinParams,
    path: str | Path,
    *,
    code_version: str = TWIN_CODE_VERSION,
    meta: dict[str, Any] | None = None,
    spec: PlantSpec | None = None,
) -> str:
    """Write ``params`` (with its twin version and optional JSON-able ``meta``) to ``path``.

    With ``spec`` the version binds the plant spec (equal to ``TwinModel(spec, params).version()``)
    and the header stores ``spec_sha256``. Creates parent directories. Returns the version hash.
    """
    h = None if spec is None else spec_hash(spec)
    version = twin_version(params, code_version, spec_sha256=h)
    doc: dict[str, Any] = {
        "format": FILE_FORMAT,
        "twin_version": version,
        "code_version": str(code_version),
    }
    if h is not None:
        doc["spec_sha256"] = h
    doc["params"] = params.to_dict()
    doc["meta"] = dict(meta or {})
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    return version


def load_params_file(path: str | Path) -> tuple[TwinParams, dict[str, Any]]:
    """Read a parameter file; returns ``(params, header)``.

    ``header`` holds ``twin_version``, ``code_version``, ``spec_sha256`` and ``meta`` when
    present. If the file states a ``twin_version`` it is checked against the hash recomputed from
    the params, code version and stated ``spec_sha256`` (``ValueError`` on mismatch, i.e. the file
    was edited without re-hashing).
    """
    doc = json.loads(Path(path).read_text())
    if not isinstance(doc, dict):
        raise TypeError(f"{path}: expected a JSON object")
    if "params" not in doc:
        return TwinParams.from_dict(doc), {}
    params = TwinParams.from_dict(doc["params"])
    header = {k: v for k, v in doc.items() if k != "params"}
    stated = header.get("twin_version")
    if stated is not None:
        actual = twin_version(params, header.get("code_version", TWIN_CODE_VERSION),
                              spec_sha256=header.get("spec_sha256"))
        if stated != actual:
            raise ValueError(f"{path}: twin_version {stated} does not match contents ({actual})")
    return params, header


def load_params(path: str | Path) -> TwinParams:
    """Read `TwinParams` from a file written by `save_params` (or a bare JSON object)."""
    return load_params_file(path)[0]
