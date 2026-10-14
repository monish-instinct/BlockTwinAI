"""Commitment encoding (M10): fixed point, ABI leaves, plan ids and the plan Merkle commitment.

Everything here follows docs/PHASE2_6_DESIGN.md, section L-a, byte for byte, because the gate
recomputes it from a plan package and the contracts verify proofs against it:

- Fixed point: every physical float is committed as ``int64(round(value * 1000))`` (Python
  ``round``, i.e. round-half-to-even on the binary float; units stay the physical ones, so
  ``t_chws_c = 6.7 degC`` becomes ``6700`` milli-degC and ``tes_soc = 0.5`` becomes ``500``).
- Step leaf: ``abi.encode(uint16 t, int64[6] u, int64[7] xhat, int64[3] band)``; ``u`` is the
  setpoint row of step ``t`` (``schema.ACTIONS`` order), ``xhat`` the predicted twin state after
  step ``t`` (``schema.STATES`` order) and ``band`` the allowed deviation of the observables
  ``BAND_VARS = (p_grid_kw, tes_soc, bat_soc)``.
- Meta leaf: ``abi.encode(bytes32 tag, bytes32 value)`` with ``tag = keccak256("MODEL" | "TWIN" |
  "REPORT" | "INPUTS")`` and ``value`` the sha256 digest of the model checkpoint, the twin
  version, the canonical report JSON and the canonical inputs snapshot JSON.
- Every leaf hash is ``keccak256(keccak256(abi.encode(...)))`` (see :mod:`.merkle`).
- ``S`` = root over the step leaves of steps ``start..T-1`` (in step order), ``V`` = root over
  the four meta leaves (in ``META_KEYS`` order), plan root ``R = commutativeKeccak256(S, V)``.
  A step proof is its proof in ``S`` followed by ``V``; a meta proof is its proof in ``V``
  followed by ``S``.
- ``planId = keccak256(abi.encode(string site, string date, uint16 start_step, uint32 revision))``
  with ``date`` as ``YYYY-MM-DD``.
- Evidence leaf: ``abi.encode(bytes32 planId, uint16 t, int64[6] u_applied, int64[3] y,
  int64[3] dev, bool pass)``; ``dev = |y - yhat|`` and ``pass = all(dev <= band)`` are computed
  on the fixed-point integers so they are exact and reproducible. The hourly evidence root is
  the Merkle root over that hour's evidence leaves (same tree rules).

Where ``yhat`` comes from (the committed references of the evidence check):

- ``tes_soc`` and ``bat_soc`` are taken from the step leaf's ``xhat`` (bound to ``S``).
- ``p_grid_kw`` is not a twin state (``peak_grid_kw`` is a running max), so the step leaf as
  specified carries no grid prediction. Until the step leaf ABI is extended (reported as a
  contract change), the grid prediction is bound to the plan root through the REPORT artifact:
  the planner stores the per-step twin prediction under ``report["p_grid_hat_kw"]``
  (:data:`REPORT_GRID_KEY`, full-day list of kW, see :func:`with_grid_prediction`) before the
  report is hashed, and :class:`ObservableReference` only accepts a report whose sha256 equals
  the committed REPORT meta value. Evidence is built through :class:`ObservableReference` (or
  :meth:`EvidenceLeaf.from_step_leaf`, which requires one), so a monitor cannot pick its own
  grid reference, and an auditor holding the commitment and the report artifact can recompute
  every ``dev`` and ``pass`` (:meth:`ObservableReference.check`). The grid half of the check is
  therefore bound to ``R`` via ``V`` (REPORT), not via the step leaf itself.

Plan layout: :func:`build_plan_commitment` takes full-day arrays (``horizon`` rows, executed
prefix included, as in ``PlanBundle``) by default; Controller-style suffix arrays
(``[horizon - start_step, ...]``) must be declared with ``layout="suffix"``. Row counts are
checked against the horizon so a suffix can never be committed under the wrong step labels.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from eth_abi import encode as abi_encode

from veritwin.ledger.artifacts import canonical_json
from veritwin.ledger.merkle import (
    MerkleTree,
    from_hex,
    hash_pair,
    keccak256,
    leaf_hash,
    to_hex,
    verify,
)
from veritwin.schema import D_U, D_X, X
from veritwin.spec import load_spec

# ---- fixed point -----------------------------------------------------------------------------

FIXED_POINT = 1000
"""Scale of the committed integers: 1 unit = 1/1000 of the physical unit (must equal
``config_defaults.FIXED_POINT``; it is part of the on-chain format, so it lives here)."""

INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1
UINT16_MAX = 2**16 - 1
UINT32_MAX = 2**32 - 1

BAND_VARS: tuple[str, ...] = ("p_grid_kw", "tes_soc", "bat_soc")
"""Observables with an allowed deviation band: grid import kW, tank SOC and battery SOC
(fractions)."""
D_BAND = len(BAND_VARS)

_DEFAULT_TIME = load_spec().time

STEPS_PER_HOUR = 60 // _DEFAULT_TIME.step_minutes
"""Control steps per hour from the default plant spec (4 for 15-minute steps); used only to
group evidence leaves into hours, it is not part of any hashed encoding."""

HORIZON_STEPS = _DEFAULT_TIME.horizon_steps
"""Planning horizon T of the default plant spec (96 steps of 15 minutes); the default row count
:func:`build_plan_commitment` expects for a full-day plan. Pass ``horizon=spec.time.horizon_steps``
for another spec."""

REPORT_GRID_KEY = "p_grid_hat_kw"
"""Top-level key of the plan report (REPORT artifact) holding the twin's predicted grid import
per step, kW, as a full-day list (index = absolute step ``0..T-1``; entries before the plan's
``start_step`` are ignored). It is the committed grid reference of the evidence check."""


def to_fixed(value: float) -> int:
    """``int64(round(value * FIXED_POINT))``. Raises ``ValueError`` for NaN, inf or overflow."""
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"cannot commit a non-finite value: {value!r}")
    i = round(v * FIXED_POINT)
    if not INT64_MIN <= i <= INT64_MAX:
        raise ValueError(f"value {value!r} overflows int64 at fixed point {FIXED_POINT}")
    return i


def to_fixed_array(
    values: Iterable[float] | np.ndarray, length: int | None = None
) -> tuple[int, ...]:
    """Fixed-point encode a 1-D sequence; checks ``length`` when given."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if length is not None and arr.shape[0] != length:
        raise ValueError(f"expected {length} values, got {arr.shape[0]}")
    return tuple(to_fixed(v) for v in arr)


def from_fixed(value: int | Sequence[int] | np.ndarray) -> float | np.ndarray:
    """Inverse of :func:`to_fixed` (exact up to the 1/1000 quantisation)."""
    if np.ndim(value) == 0:
        return int(value) / FIXED_POINT
    return np.asarray(value, dtype=np.int64).astype(np.float64) / FIXED_POINT


def _check_ints(
    values: Sequence[int], length: int, what: str, *, nonneg: bool = False
) -> tuple[int, ...]:
    """Validate a fixed-point integer vector (exact ints, int64 range, optional >= 0)."""
    out: list[int] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, int | np.integer):
            raise TypeError(f"{what} must hold integers (fixed point), got {type(v).__name__}")
        iv = int(v)
        if not INT64_MIN <= iv <= INT64_MAX:
            raise ValueError(f"{what} entry {iv} outside int64")
        if nonneg and iv < 0:
            raise ValueError(f"{what} entries must be >= 0, got {iv}")
        out.append(iv)
    if len(out) != length:
        raise ValueError(f"{what} must have {length} entries, got {len(out)}")
    return tuple(out)


def _check_step(t: int, what: str = "t") -> int:
    if isinstance(t, bool) or not isinstance(t, int | np.integer):
        raise TypeError(f"{what} must be an integer step index")
    ti = int(t)
    if not 0 <= ti <= UINT16_MAX:
        raise ValueError(f"{what}={ti} outside uint16")
    return ti


def to_bytes32(value: bytes | str) -> bytes:
    """Coerce a 32-byte digest given as raw bytes or (``0x``-optional) 64-char hex to bytes."""
    return from_hex(value)


def sha256_bytes32(data: bytes) -> bytes:
    """sha256 digest of ``data`` as 32 raw bytes (the form meta leaves commit)."""
    return hashlib.sha256(bytes(data)).digest()


# ---- meta tags -------------------------------------------------------------------------------

META_KEYS: tuple[str, ...] = ("MODEL", "TWIN", "REPORT", "INPUTS")
"""Meta leaves in tree order."""
META_TAGS: dict[str, bytes] = {k: keccak256(k.encode("ascii")) for k in META_KEYS}
"""``keccak256("MODEL")`` etc., the ``bytes32 tag`` of each meta leaf."""
_TAG_TO_KEY = {v: k for k, v in META_TAGS.items()}

# ---- ABI layouts -----------------------------------------------------------------------------

STEP_LEAF_TYPES: tuple[str, ...] = ("uint16", f"int64[{D_U}]", f"int64[{D_X}]", f"int64[{D_BAND}]")
META_LEAF_TYPES: tuple[str, ...] = ("bytes32", "bytes32")
EVIDENCE_LEAF_TYPES: tuple[str, ...] = (
    "bytes32",
    "uint16",
    f"int64[{D_U}]",
    f"int64[{D_BAND}]",
    f"int64[{D_BAND}]",
    "bool",
)
PLAN_ID_TYPES: tuple[str, ...] = ("string", "string", "uint16", "uint32")


def normalise_date(date: str | _dt.date | pd.Timestamp) -> str:
    """Calendar date as ``YYYY-MM-DD`` (the string hashed into the plan id)."""
    if not isinstance(date, str | pd.Timestamp | _dt.datetime | _dt.date):
        raise TypeError(f"unsupported date type {type(date).__name__}")
    return pd.Timestamp(date).strftime("%Y-%m-%d")


def encode_plan_id(
    site: str, date: str | _dt.date | pd.Timestamp, start_step: int, revision: int
) -> bytes:
    """``abi.encode(string site, string date, uint16 start_step, uint32 revision)``."""
    if not isinstance(site, str) or not site:
        raise ValueError("site must be a non-empty string")
    s = _check_step(start_step, "start_step")
    if isinstance(revision, bool) or not isinstance(revision, int | np.integer):
        raise TypeError("revision must be an integer")
    if not 0 <= int(revision) <= UINT32_MAX:
        raise ValueError(f"revision={revision} outside uint32")
    return abi_encode(list(PLAN_ID_TYPES), [site, normalise_date(date), s, int(revision)])


def plan_id(
    site: str, date: str | _dt.date | pd.Timestamp, start_step: int, revision: int = 0
) -> bytes:
    """``planId = keccak256(abi.encode(site, date, start_step, revision))`` (32 bytes).

    ``site`` is ``spec.site.name``; ``revision`` counts re-plans of the same (date, start_step).
    """
    return keccak256(encode_plan_id(site, date, start_step, revision))


# ---- step leaf -------------------------------------------------------------------------------


@dataclass(frozen=True)
class StepLeaf:
    """One committed setpoint row with its predicted state and deviation band (fixed point)."""

    t: int
    u: tuple[int, ...]  # [D_U] setpoints x 1000, schema.ACTIONS order
    xhat: tuple[int, ...]  # [D_X] predicted state after step t x 1000, schema.STATES order
    band: tuple[int, ...]  # [3] allowed |deviation| x 1000 for BAND_VARS (>= 0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "t", _check_step(self.t))
        object.__setattr__(self, "u", _check_ints(self.u, D_U, "u"))
        object.__setattr__(self, "xhat", _check_ints(self.xhat, D_X, "xhat"))
        object.__setattr__(self, "band", _check_ints(self.band, D_BAND, "band", nonneg=True))

    @classmethod
    def from_physical(
        cls,
        t: int,
        u: Sequence[float] | np.ndarray,
        xhat: Sequence[float] | np.ndarray,
        band: Sequence[float] | np.ndarray,
    ) -> StepLeaf:
        """Build from physical floats (kW, degC, fractions, units, ...)."""
        b = to_fixed_array(band, D_BAND)
        if any(v < 0 for v in b):
            raise ValueError(f"band must be >= 0, got {list(band)}")
        return cls(t=t, u=to_fixed_array(u, D_U), xhat=to_fixed_array(xhat, D_X), band=b)

    def encode(self) -> bytes:
        """``abi.encode(uint16 t, int64[6] u, int64[7] xhat, int64[3] band)``."""
        return abi_encode(
            list(STEP_LEAF_TYPES), [self.t, list(self.u), list(self.xhat), list(self.band)]
        )

    def hash(self) -> bytes:
        """Double-keccak leaf hash committed in ``S``."""
        return leaf_hash(self.encode())

    @property
    def u_physical(self) -> np.ndarray:
        """Setpoint row [D_U] in physical units (what the gate dispatches)."""
        return np.asarray(from_fixed(self.u), dtype=np.float64)

    @property
    def xhat_physical(self) -> np.ndarray:
        """Predicted state after step t [D_X], physical units."""
        return np.asarray(from_fixed(self.xhat), dtype=np.float64)

    @property
    def band_physical(self) -> np.ndarray:
        """Allowed deviation [3] for (p_grid_kw kW, tes_soc, bat_soc), physical units."""
        return np.asarray(from_fixed(self.band), dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {"t": self.t, "u": list(self.u), "xhat": list(self.xhat), "band": list(self.band)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> StepLeaf:
        return cls(t=int(d["t"]), u=tuple(d["u"]), xhat=tuple(d["xhat"]), band=tuple(d["band"]))


# ---- meta leaf -------------------------------------------------------------------------------


@dataclass(frozen=True)
class MetaLeaf:
    """``(tag, value)`` binding one provenance digest into the plan root."""

    key: str  # one of META_KEYS
    value: bytes  # 32-byte sha256 digest

    def __post_init__(self) -> None:
        if self.key not in META_TAGS:
            raise ValueError(f"unknown meta key {self.key!r}; expected one of {META_KEYS}")
        object.__setattr__(self, "value", to_bytes32(self.value))

    @property
    def tag(self) -> bytes:
        """``keccak256(key)``."""
        return META_TAGS[self.key]

    def encode(self) -> bytes:
        """``abi.encode(bytes32 tag, bytes32 value)``."""
        return abi_encode(list(META_LEAF_TYPES), [self.tag, self.value])

    def hash(self) -> bytes:
        """Double-keccak leaf hash committed in ``V``."""
        return leaf_hash(self.encode())

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "tag": to_hex(self.tag), "value": to_hex(self.value)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> MetaLeaf:
        key = d.get("key")
        if key is None:
            key = _TAG_TO_KEY.get(to_bytes32(d["tag"]))
            if key is None:
                raise ValueError(f"unknown meta tag {d['tag']!r}")
        leaf = cls(key=str(key), value=to_bytes32(d["value"]))
        if "tag" in d and to_bytes32(d["tag"]) != leaf.tag:
            raise ValueError(f"meta leaf tag does not match key {key!r}")
        return leaf


@dataclass(frozen=True)
class MetaValues:
    """The four provenance digests (32 bytes each; hex strings are accepted and converted)."""

    model_hash: bytes  # sha256 of the generator checkpoint bytes (registry.model_hash)
    twin_version: bytes  # twin version hash (twin.versioning.twin_version, SHA-256 hex)
    report_hash: bytes  # sha256 of the canonical report JSON (ArtifactStore.put_json)
    inputs_hash: bytes  # sha256 of the canonical inputs snapshot JSON

    def __post_init__(self) -> None:
        for name in ("model_hash", "twin_version", "report_hash", "inputs_hash"):
            object.__setattr__(self, name, to_bytes32(getattr(self, name)))

    def leaves(self) -> tuple[MetaLeaf, ...]:
        """Meta leaves in ``META_KEYS`` order."""
        return (
            MetaLeaf("MODEL", self.model_hash),
            MetaLeaf("TWIN", self.twin_version),
            MetaLeaf("REPORT", self.report_hash),
            MetaLeaf("INPUTS", self.inputs_hash),
        )

    @classmethod
    def from_leaves(cls, leaves: Iterable[MetaLeaf]) -> MetaValues:
        by_key = {leaf.key: leaf.value for leaf in leaves}
        return cls(
            model_hash=by_key["MODEL"],
            twin_version=by_key["TWIN"],
            report_hash=by_key["REPORT"],
            inputs_hash=by_key["INPUTS"],
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "model_hash": to_hex(self.model_hash),
            "twin_version": to_hex(self.twin_version),
            "report_hash": to_hex(self.report_hash),
            "inputs_hash": to_hex(self.inputs_hash),
        }


# ---- plan commitment -------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanCommitment:
    """The Merkle commitment of one plan: step tree ``S``, meta tree ``V`` and root ``R``.

    ``step_leaves`` cover steps ``start_step .. start_step + len - 1`` (normally ``T - 1``) in
    order; ``meta_leaves`` are the four meta leaves in ``META_KEYS`` order. Trees are built once
    on construction. ``to_dict``/``from_dict`` give the JSON form carried in a plan package; the
    gate rebuilds the commitment from that form and compares :attr:`root` with the chain.
    """

    start_step: int
    step_leaves: tuple[StepLeaf, ...]
    meta_leaves: tuple[MetaLeaf, ...]
    step_tree: MerkleTree = field(init=False, repr=False, compare=False)
    meta_tree: MerkleTree = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        start = _check_step(self.start_step, "start_step")
        steps = tuple(self.step_leaves)
        metas = tuple(self.meta_leaves)
        if not steps:
            raise ValueError("a plan commitment needs at least one step leaf")
        for k, leaf in enumerate(steps):
            if leaf.t != start + k:
                raise ValueError(f"step leaf {k} has t={leaf.t}, expected {start + k}")
        if tuple(m.key for m in metas) != META_KEYS:
            raise ValueError(f"meta leaves must be {META_KEYS} in order")
        object.__setattr__(self, "start_step", start)
        object.__setattr__(self, "step_leaves", steps)
        object.__setattr__(self, "meta_leaves", metas)
        object.__setattr__(self, "step_tree", MerkleTree([leaf.hash() for leaf in steps]))
        object.__setattr__(self, "meta_tree", MerkleTree([m.hash() for m in metas]))

    # -- roots --
    @property
    def end_step(self) -> int:
        """One past the last committed step (the horizon T for a full plan)."""
        return self.start_step + len(self.step_leaves)

    @property
    def step_root(self) -> bytes:
        """``S``: root over the step leaves."""
        return self.step_tree.root

    @property
    def meta_root(self) -> bytes:
        """``V``: root over the four meta leaves."""
        return self.meta_tree.root

    @property
    def root(self) -> bytes:
        """Plan root ``R = commutativeKeccak256(S, V)``, stored by ``DecisionRegistry.commit``."""
        return hash_pair(self.step_root, self.meta_root)

    @property
    def meta(self) -> MetaValues:
        return MetaValues.from_leaves(self.meta_leaves)

    # -- access --
    def _index(self, t: int) -> int:
        if not self.start_step <= t < self.end_step:
            raise KeyError(
                f"step {t} is not committed (plan covers {self.start_step}..{self.end_step - 1})"
            )
        return t - self.start_step

    def step_leaf(self, t: int) -> StepLeaf:
        """Committed leaf for step ``t`` (absolute step index of the day)."""
        return self.step_leaves[self._index(t)]

    def setpoint(self, t: int) -> np.ndarray:
        """Committed setpoint row [D_U] of step ``t``, physical units (1/1000 quantised)."""
        return self.step_leaf(t).u_physical

    def meta_leaf(self, key: str) -> MetaLeaf:
        return self.meta_leaves[META_KEYS.index(key)]

    # -- proofs --
    def step_proof(self, t: int) -> list[bytes]:
        """Proof of step ``t``'s leaf against :attr:`root`: proof in ``S``, then ``V``."""
        return [*self.step_tree.proof(self._index(t)), self.meta_root]

    def meta_proof(self, key: str) -> list[bytes]:
        """Proof of meta leaf ``key`` against :attr:`root`: proof in ``V``, then ``S``."""
        if key not in META_TAGS:
            raise KeyError(f"unknown meta key {key!r}")
        return [*self.meta_tree.proof(META_KEYS.index(key)), self.step_root]

    def verify_step(
        self, t: int, proof: Sequence[bytes] | None = None, root: bytes | None = None
    ) -> bool:
        """Check step ``t``'s leaf against ``root`` (default own root) with ``proof``."""
        p = self.step_proof(t) if proof is None else proof
        return verify(p, self.root if root is None else root, self.step_leaf(t).hash())

    def verify_meta(
        self, key: str, proof: Sequence[bytes] | None = None, root: bytes | None = None
    ) -> bool:
        """Check meta leaf ``key`` against ``root`` (default own root) with ``proof``."""
        p = self.meta_proof(key) if proof is None else proof
        return verify(p, self.root if root is None else root, self.meta_leaf(key).hash())

    # -- serialisation --
    def to_dict(self, *, with_proofs: bool = False) -> dict[str, Any]:
        """JSON-ready form (hex strings, fixed-point ints). Roots and proofs are informative:
        :meth:`from_dict` always rebuilds them from the leaves and never trusts them."""
        d: dict[str, Any] = {
            "fixed_point": FIXED_POINT,
            "start_step": self.start_step,
            "step_leaves": [leaf.to_dict() for leaf in self.step_leaves],
            "meta_leaves": [m.to_dict() for m in self.meta_leaves],
            "step_root": to_hex(self.step_root),
            "meta_root": to_hex(self.meta_root),
            "root": to_hex(self.root),
        }
        if with_proofs:
            d["step_proofs"] = {
                str(leaf.t): [to_hex(p) for p in self.step_proof(leaf.t)]
                for leaf in self.step_leaves
            }
            d["meta_proofs"] = {k: [to_hex(p) for p in self.meta_proof(k)] for k in META_KEYS}
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], *, horizon: int | None = None) -> PlanCommitment:
        """Rebuild from :meth:`to_dict` output (stored roots/proofs are ignored).

        With ``horizon`` (e.g. ``spec.time.horizon_steps``) the commitment must also run to the
        end of the day (``end_step == horizon``), as the design requires (steps start..T-1)."""
        if int(d.get("fixed_point", FIXED_POINT)) != FIXED_POINT:
            raise ValueError(f"package fixed point {d['fixed_point']} != {FIXED_POINT}")
        c = cls(
            start_step=int(d["start_step"]),
            step_leaves=tuple(StepLeaf.from_dict(s) for s in d["step_leaves"]),
            meta_leaves=tuple(MetaLeaf.from_dict(m) for m in d["meta_leaves"]),
        )
        if horizon is not None and c.end_step != int(horizon):
            raise ValueError(
                f"commitment covers steps {c.start_step}..{c.end_step - 1}, "
                f"expected it to end at step {int(horizon) - 1} (horizon {int(horizon)})"
            )
        return c


PlanLayout = Literal["full", "suffix"]
"""Row layout of the arrays given to :func:`build_plan_commitment`: ``"full"`` = one row per
step of the day (``horizon`` rows, executed prefix included, as in ``PlanBundle``);
``"suffix"`` = rows for steps ``start_step..horizon-1`` only (as returned by
``Controller.plan``)."""


def _check_horizon(horizon: int | None) -> int:
    """Validate the planning horizon (steps per day), default :data:`HORIZON_STEPS`."""
    if horizon is None:
        return HORIZON_STEPS
    if isinstance(horizon, bool) or not isinstance(horizon, int | np.integer):
        raise TypeError("horizon must be an integer number of steps")
    h = int(horizon)
    if not 1 <= h <= UINT16_MAX + 1:
        raise ValueError(f"horizon={h} outside 1..{UINT16_MAX + 1}")
    return h


def build_plan_commitment(
    u: np.ndarray,
    xhat: np.ndarray,
    band: np.ndarray | Sequence[float],
    *,
    start_step: int,
    meta: MetaValues | Mapping[str, bytes | str],
    horizon: int | None = None,
    layout: PlanLayout = "full",
) -> PlanCommitment:
    """Commit steps ``start_step..horizon-1`` of a plan.

    Row counts are checked against ``horizon`` and ``layout`` (a mismatch raises
    ``ValueError``), so a suffix plan can never be committed under the wrong step labels.
    With ``H = horizon``, ``s = start_step`` and ``n = H`` (``layout="full"``) or ``n = H - s``
    (``layout="suffix"``):

    Args:
        u: setpoints [n, D_U], physical units (``schema.ACTIONS`` order). In the full layout,
            rows before ``s`` are the executed prefix and are not committed.
        xhat: predicted states [n, D_X] with row ``k`` = state after the row's step, or
            [n + 1, D_X] in ``RolloutResult.states`` layout (row 0 = state before the first row's
            step), in which case row ``k + 1`` is used.
        band: allowed deviation of (p_grid_kw kW, tes_soc, bat_soc), shape [3] (same for every
            step) or [n, 3]; must be >= 0.
        start_step: first committed step, ``0 <= s < H``.
        meta: :class:`MetaValues` or a mapping with its four field names.
        horizon: steps per day ``T`` (``spec.time.horizon_steps``); default
            :data:`HORIZON_STEPS` of the reference plant.
        layout: ``"full"`` (default) or ``"suffix"``, see :data:`PlanLayout`.
    """
    H = _check_horizon(horizon)
    start = _check_step(start_step, "start_step")
    if start >= H:
        raise ValueError(f"start_step={start} leaves nothing to commit (horizon={H})")
    if layout == "full":
        n, offset = H, 0
        hint = (
            f"; this looks like a suffix plan [horizon - start_step = {H - start}, ...]: "
            "pass layout='suffix' or prepend the executed prefix"
        )
    elif layout == "suffix":
        n, offset = H - start, start
        hint = "; this looks like a full-day plan: pass layout='full'"
    else:
        raise ValueError(f"layout must be 'full' or 'suffix', got {layout!r}")

    u_arr = np.asarray(u, dtype=np.float64)
    if u_arr.ndim != 2 or u_arr.shape[1] != D_U:
        raise ValueError(f"u must be [rows, {D_U}], got {u_arr.shape}")
    if u_arr.shape[0] != n:
        other = H - start if layout == "full" else H
        raise ValueError(
            f"u has {u_arr.shape[0]} rows; layout={layout!r} with horizon={H} and "
            f"start_step={start} needs {n}" + (hint if u_arr.shape[0] == other else "")
        )
    x_arr = np.asarray(xhat, dtype=np.float64)
    if x_arr.ndim != 2 or x_arr.shape[1] != D_X or x_arr.shape[0] not in (n, n + 1):
        raise ValueError(
            f"xhat must be [{n}, {D_X}] or [{n + 1}, {D_X}] for layout={layout!r}, "
            f"horizon={H}, start_step={start}; got {x_arr.shape}"
        )
    if x_arr.shape[0] == n + 1:
        x_arr = x_arr[1:]
    b_arr = np.asarray(band, dtype=np.float64)
    if b_arr.shape == (D_BAND,):
        b_arr = np.broadcast_to(b_arr, (n, D_BAND))
    if b_arr.shape != (n, D_BAND):
        raise ValueError(f"band must be [{D_BAND}] or [{n}, {D_BAND}], got {b_arr.shape}")
    mv = meta if isinstance(meta, MetaValues) else MetaValues(**dict(meta))
    leaves = tuple(
        StepLeaf.from_physical(t, u_arr[t - offset], x_arr[t - offset], b_arr[t - offset])
        for t in range(start, H)
    )
    return PlanCommitment(start_step=start, step_leaves=leaves, meta_leaves=mv.leaves())


# ---- evidence --------------------------------------------------------------------------------


@dataclass(frozen=True)
class EvidenceLeaf:
    """What the plant did at step ``t`` of plan ``plan_id`` and whether it stayed in band."""

    plan_id: bytes
    t: int
    u_applied: tuple[int, ...]  # [D_U] applied setpoints x 1000
    y: tuple[int, ...]  # [3] measured (p_grid_kw, tes_soc, bat_soc) x 1000
    dev: tuple[int, ...]  # [3] |y - yhat| x 1000
    passed: bool  # all(dev <= band)

    def __post_init__(self) -> None:
        object.__setattr__(self, "plan_id", to_bytes32(self.plan_id))
        object.__setattr__(self, "t", _check_step(self.t))
        object.__setattr__(self, "u_applied", _check_ints(self.u_applied, D_U, "u_applied"))
        object.__setattr__(self, "y", _check_ints(self.y, D_BAND, "y"))
        object.__setattr__(self, "dev", _check_ints(self.dev, D_BAND, "dev", nonneg=True))
        object.__setattr__(self, "passed", bool(self.passed))

    @classmethod
    def build(
        cls,
        plan_id: bytes | str,
        t: int,
        u_applied: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        yhat: Sequence[float] | np.ndarray,
        band: Sequence[int],
    ) -> EvidenceLeaf:
        """Low-level evidence from physical ``u_applied`` [D_U], measured ``y`` [3], predicted
        ``yhat`` [3] and the fixed-point ``band`` [3] (``StepLeaf.band``). ``dev`` and ``passed``
        are computed exactly on the fixed-point integers.

        ``yhat`` and ``band`` are taken as given, so this is not bound to any plan commitment;
        the monitor builds evidence through :class:`ObservableReference` (or
        :meth:`from_step_leaf`), whose references are all bound to the plan root."""
        return cls._from_ints(
            plan_id,
            t,
            to_fixed_array(u_applied, D_U),
            to_fixed_array(y, D_BAND),
            to_fixed_array(yhat, D_BAND),
            band,
        )

    @classmethod
    def _from_ints(
        cls,
        plan_id: bytes | str,
        t: int,
        u_applied: Sequence[int],
        y: Sequence[int],
        yhat: Sequence[int],
        band: Sequence[int],
    ) -> EvidenceLeaf:
        """Evidence from fixed-point integers: ``dev = |y - yhat|``, ``pass = all(dev <= band)``."""
        y_i = _check_ints(y, D_BAND, "y")
        yhat_i = _check_ints(yhat, D_BAND, "yhat")
        band_i = _check_ints(band, D_BAND, "band", nonneg=True)
        dev = tuple(abs(a - b) for a, b in zip(y_i, yhat_i, strict=True))
        passed = all(d <= b for d, b in zip(dev, band_i, strict=True))
        return cls(
            plan_id=to_bytes32(plan_id),
            t=t,
            u_applied=_check_ints(u_applied, D_U, "u_applied"),
            y=y_i,
            dev=dev,
            passed=passed,
        )

    @classmethod
    def from_step_leaf(
        cls,
        plan_id: bytes | str,
        leaf: StepLeaf,
        u_applied: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        reference: ObservableReference,
    ) -> EvidenceLeaf:
        """Evidence for a committed step leaf with every reference bound to the plan root.

        The tank and battery SOC references come from the leaf's committed ``xhat``; the grid
        reference comes from ``reference`` (the report-bound grid prediction, see
        :class:`ObservableReference`). ``leaf`` must be the leaf ``reference`` commits for step
        ``leaf.t``. A bare number is refused: a caller-chosen grid reference is not bound to
        ``R`` and would let a faulty monitor mark any grid deviation as in band.
        """
        if not isinstance(reference, ObservableReference):
            raise TypeError(
                "the grid reference must come from a committed source: pass an "
                "ObservableReference built from the plan commitment and its REPORT artifact, "
                f"not {type(reference).__name__}"
            )
        if reference.commitment.step_leaf(leaf.t) != leaf:
            raise ValueError(f"step leaf for t={leaf.t} is not the one committed in the plan root")
        return reference.evidence(plan_id, leaf.t, u_applied, y)

    def encode(self) -> bytes:
        """``abi.encode(bytes32 planId, uint16 t, int64[6] u_applied, int64[3] y, int64[3] dev,
        bool pass)``."""
        return abi_encode(
            list(EVIDENCE_LEAF_TYPES),
            [self.plan_id, self.t, list(self.u_applied), list(self.y), list(self.dev), self.passed],
        )

    def hash(self) -> bytes:
        """Double-keccak leaf hash committed in the hourly evidence root."""
        return leaf_hash(self.encode())

    @property
    def hour(self) -> int:
        """Hour index of the step (``t // STEPS_PER_HOUR``)."""
        return self.t // STEPS_PER_HOUR

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": to_hex(self.plan_id),
            "t": self.t,
            "u_applied": list(self.u_applied),
            "y": list(self.y),
            "dev": list(self.dev),
            "pass": self.passed,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> EvidenceLeaf:
        return cls(
            plan_id=to_bytes32(d["plan_id"]),
            t=int(d["t"]),
            u_applied=tuple(d["u_applied"]),
            y=tuple(d["y"]),
            dev=tuple(d["dev"]),
            passed=bool(d["pass"]),
        )


def evidence_tree(leaves: Sequence[EvidenceLeaf]) -> MerkleTree:
    """Merkle tree over evidence leaves in step order (same rules as the plan trees)."""
    ordered = sorted(leaves, key=lambda e: e.t)
    ts = [e.t for e in ordered]
    if len(set(ts)) != len(ts):
        raise ValueError("duplicate evidence steps")
    return MerkleTree([e.hash() for e in ordered])


def evidence_root(leaves: Sequence[EvidenceLeaf]) -> bytes:
    """Hourly evidence root over that hour's evidence leaves."""
    return evidence_tree(leaves).root


def steps_of_hour(hour: int, steps_per_hour: int = STEPS_PER_HOUR) -> range:
    """Step indices of ``hour`` (steps ``4 h .. 4 h + 3`` for the 15-minute reference plant)."""
    return range(hour * steps_per_hour, (hour + 1) * steps_per_hour)


# ---- committed observable references (grid prediction bound through the REPORT artifact) ------


def with_grid_prediction(
    report: Mapping[str, Any],
    p_grid_hat_kw: Sequence[float] | np.ndarray,
    *,
    horizon: int | None = None,
) -> dict[str, Any]:
    """Copy of ``report`` with :data:`REPORT_GRID_KEY` set to the predicted grid import.

    The planner calls this before storing the report (``ArtifactStore.put_json``) and hashing
    it into the REPORT meta leaf, which binds the grid prediction to the plan root.

    Args:
        report: the plan report (JSON-serialisable mapping, e.g. ``constraint_report`` plus
            extras).
        p_grid_hat_kw: twin-predicted mean grid import per step, kW, full day [horizon]
            (index = absolute step; the executed prefix may hold anything finite, e.g. the
            zeros a suffix rollout reports for steps before ``start``).
        horizon: steps per day; default :data:`HORIZON_STEPS`.
    """
    if not isinstance(report, Mapping):
        raise TypeError(f"report must be a mapping, got {type(report).__name__}")
    H = _check_horizon(horizon)
    arr = np.asarray(p_grid_hat_kw, dtype=np.float64)
    if arr.shape != (H,):
        raise ValueError(f"{REPORT_GRID_KEY} must be a full-day array [{H}], got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{REPORT_GRID_KEY} must be finite")
    out = dict(report)
    out[REPORT_GRID_KEY] = [float(v) for v in arr]
    return out


def _reject_json_constant(name: str) -> float:
    raise ValueError(f"report JSON holds the non-finite number {name}")


def committed_report(
    report: Mapping[str, Any] | bytes | bytearray | memoryview, report_hash: bytes | str
) -> dict[str, Any]:
    """Parse a report after checking it is the committed one.

    ``report`` is either the stored artifact bytes (checked as is) or a mapping (checked via
    its canonical JSON, as ``ArtifactStore.put_json`` stores it). Raises ``ValueError`` unless
    ``sha256(bytes) == report_hash``. Returns the parsed canonical form, so every number read
    from it is exactly the committed one (floats rounded to 6 dp).
    """
    if isinstance(report, bytes | bytearray | memoryview):
        raw = bytes(report)
    elif isinstance(report, Mapping):
        raw = canonical_json(report)
    else:
        raise TypeError(f"report must be bytes or a mapping, got {type(report).__name__}")
    if sha256_bytes32(raw) != to_bytes32(report_hash):
        raise ValueError("report does not match the committed REPORT digest")
    parsed = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
    if not isinstance(parsed, dict):
        # malformed committed data: one exception type (ValueError) for every bad report
        raise ValueError("the committed report must be a JSON object")  # noqa: TRY004
    return parsed


def _grid_prediction_fixed(
    report: Mapping[str, Any], commitment: PlanCommitment
) -> tuple[int, ...]:
    """Fixed-point grid predictions for the committed steps ``start..end-1`` of ``commitment``."""
    if REPORT_GRID_KEY not in report:
        raise ValueError(
            f"committed report has no {REPORT_GRID_KEY!r}: the planner must add the per-step "
            "grid prediction (with_grid_prediction) before hashing the report"
        )
    seq = report[REPORT_GRID_KEY]
    if not isinstance(seq, list) or len(seq) != commitment.end_step:
        n = len(seq) if isinstance(seq, list) else type(seq).__name__
        raise ValueError(
            f"{REPORT_GRID_KEY} must be a full-day list of {commitment.end_step} kW values, got {n}"
        )
    out: list[int] = []
    for t in range(commitment.start_step, commitment.end_step):
        v = seq[t]
        if isinstance(v, bool) or not isinstance(v, int | float):
            raise ValueError(  # noqa: TRY004 (malformed committed data, see above)
                f"{REPORT_GRID_KEY}[{t}] must be a number (kW), got {v!r}"
            )
        out.append(to_fixed(v))
    return tuple(out)


@dataclass(frozen=True)
class ObservableReference:
    """Committed predictions ``yhat`` of the banded observables of every committed step.

    For step ``t`` of ``commitment``: ``yhat = (p_grid_kw, tes_soc, bat_soc)`` with the SOCs
    from the step leaf's ``xhat`` (bound to ``S``) and the grid import from the report's
    :data:`REPORT_GRID_KEY` list (bound to ``V`` through the REPORT digest); the band is the step
    leaf's. Construction refuses a report whose sha256 differs from the committed REPORT value,
    so every instance only holds references bound to the plan root ``R``.

    The monitor builds evidence with :meth:`evidence`; an auditor holding the commitment (from
    the plan package, checked against the on-chain root) and the report artifact recomputes any
    evidence leaf with :meth:`check`.
    """

    commitment: PlanCommitment
    report: Mapping[str, Any] | bytes = field(repr=False)  # parsed canonical dict after init
    p_grid_hat: tuple[int, ...] = field(init=False, repr=False)  # x 1000, steps start..end-1

    def __post_init__(self) -> None:
        if not isinstance(self.commitment, PlanCommitment):
            raise TypeError("commitment must be a PlanCommitment")
        parsed = committed_report(self.report, self.commitment.meta.report_hash)
        object.__setattr__(self, "report", parsed)
        object.__setattr__(self, "p_grid_hat", _grid_prediction_fixed(parsed, self.commitment))

    @classmethod
    def from_store(cls, commitment: PlanCommitment, store: Any) -> ObservableReference:
        """Load the committed report from an :class:`~veritwin.ledger.artifacts.ArtifactStore`
        by its REPORT digest (``KeyError`` if absent, ``ValueError`` if corrupted)."""
        return cls(commitment, store.get(commitment.meta.report_hash))

    def yhat_fixed(self, t: int) -> tuple[int, int, int]:
        """Committed ``(p_grid_kw, tes_soc, bat_soc) x 1000`` predicted for the end of step
        ``t`` (``KeyError`` if ``t`` is not committed)."""
        leaf = self.commitment.step_leaf(t)
        return (
            self.p_grid_hat[t - self.commitment.start_step],
            leaf.xhat[X["tes_soc"]],
            leaf.xhat[X["bat_soc"]],
        )

    def yhat(self, t: int) -> np.ndarray:
        """Committed ``(p_grid_kw kW, tes_soc, bat_soc)`` for step ``t``, physical units."""
        return np.asarray(from_fixed(self.yhat_fixed(t)), dtype=np.float64)

    def band(self, t: int) -> np.ndarray:
        """Committed allowed deviation for step ``t``, physical units (kW, fraction, fraction)."""
        return self.commitment.step_leaf(t).band_physical

    def evidence(
        self,
        plan_id: bytes | str,
        t: int,
        u_applied: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
    ) -> EvidenceLeaf:
        """Evidence for step ``t`` from the applied setpoints [D_U] and measured
        ``y = (p_grid_kw kW, tes_soc, bat_soc)``, against the committed ``yhat`` and band."""
        return EvidenceLeaf._from_ints(
            plan_id,
            t,
            to_fixed_array(u_applied, D_U),
            to_fixed_array(y, D_BAND),
            self.yhat_fixed(t),
            self.commitment.step_leaf(t).band,
        )

    def check(self, ev: EvidenceLeaf, plan_id: bytes | str | None = None) -> bool:
        """Auditor check: ``ev`` is for a committed step and its ``dev`` and ``pass`` equal the
        values recomputed from its own ``y`` and the committed references (and its plan id
        equals ``plan_id`` when given). ``u_applied`` and ``y`` are measurements and are taken
        as reported."""
        if plan_id is not None and ev.plan_id != to_bytes32(plan_id):
            return False
        if not self.commitment.start_step <= ev.t < self.commitment.end_step:
            return False
        expected = EvidenceLeaf._from_ints(
            ev.plan_id,
            ev.t,
            ev.u_applied,
            ev.y,
            self.yhat_fixed(ev.t),
            self.commitment.step_leaf(ev.t).band,
        )
        return expected == ev
