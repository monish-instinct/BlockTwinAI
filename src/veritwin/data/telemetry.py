"""Flat telemetry tags for plant measurements (contract section D, M1).

A :class:`veritwin.schema.Measurement` holds scalars, tuples and an action array. Historians,
OPC UA servers, fault injectors and validators work better with a flat ``{tag: value}`` record,
so this module defines that flat view and its exact inverse.

Tag naming (tuples are expanded, 1-based where the asset is numbered):

=========================  ======================================  =========
tag                        Measurement field                       unit
=========================  ======================================  =========
``applied_<action>``       ``applied[A[action]]`` (schema.ACTIONS)  per action
``p_grid_kw``              ``p_grid_kw``                           kW
``p_chiller<i>_kw``        ``p_chillers_kw[i-1]``                  kW
``p_aux_kw``               ``p_aux_kw``                            kW
``chiller<i>_on``          ``chillers_on[i-1]`` (int 0/1)          -
``q_ch_kw`` ...            scalar fields of the same name          kW_th, degC, fraction
``tes_node<kk>_c``         ``tes_node_temps_c[k-1]``, 01 = cold    degC
``p_<mid>_kw``             ``p_machines_kw`` (mid in MACHINE_IDS)  kW
``units_<mid>``            ``units_produced`` (cumulative)         units
``state_<mid>``            ``machine_state`` (str)                 run | idle | down
=========================  ======================================  =========

Naming rules other modules rely on (PHASE1_DESIGN Amendment 5): setpoint echoes, and only
they, start with :data:`SETPOINT_PREFIX` (``"applied_"``) and never receive sensor noise; sensor
temperatures end in ``_c`` (degC), electric powers and heat rates in ``_kw`` (kW, kW_th), states
of charge in ``soc`` (fraction). Flags, counters, machine states, RH and irradiance match none of
these suffixes. Tank layer 01 is the cold end (Amendment 2; physically the bottom of a real tank).

A *record* is ``{"t": int, "timestamp": pd.Timestamp, <tag>: value, ...}``. Per-tag quality
(``Measurement.quality``) is metadata about the values, not a value, so it is kept out of the
record and passed separately to :func:`record_to_measurement`. :class:`TelemetryStore` keeps both
and persists them to one parquet file (quality columns are prefixed ``quality/``).

A tag of quality ``"bad"`` carries no trustworthy value. Float tags then hold NaN; integer and
string tags, which have no NaN, hold the null values of :data:`NULL_VALUES` (-1 and ``""``), the
same convention the OPC UA bridge uses for values with a Bad status code.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from veritwin.schema import ACTIONS, D_U, MACHINE_IDS, RUN_ACTIONS, Measurement
from veritwin.spec import PlantSpec

TagKind = Literal["float", "int", "str"]

T_KEY = "t"
TIMESTAMP_KEY = "timestamp"
META_KEYS: tuple[str, ...] = (T_KEY, TIMESTAMP_KEY)
"""Record keys that identify a sample but are not sensor tags."""

QUALITY_PREFIX = "quality/"
"""Column prefix used for per-tag quality in a persisted telemetry frame."""

QUALITY_VALUES: tuple[str, ...] = ("good", "suspect", "bad")
MACHINE_STATES: tuple[str, ...] = ("run", "idle", "down")

SETPOINT_PREFIX = "applied_"
"""Prefix of the setpoint-echo tags (``Measurement.applied``); no other tag starts with it."""

NULL_VALUES: dict[TagKind, Any] = {"float": float("nan"), "int": -1, "str": ""}
"""Value a tag of each kind holds when its quality is "bad" and no value is available."""


@dataclass(frozen=True)
class TagSpec:
    """One flat telemetry tag.

    Attributes:
        name: tag name, e.g. ``"p_chiller2_kw"``.
        field: name of the :class:`Measurement` attribute it comes from.
        index: position inside a tuple or array field, ``None`` for scalar fields.
        unit: engineering unit (``"kW"``, ``"kW_th"``, ``"degC"``, ``"fraction"``, ...).
        kind: Python value type in a record: ``"float"``, ``"int"`` or ``"str"``.
        description: one-line human description.
    """

    name: str
    field: str
    index: int | None
    unit: str
    kind: TagKind
    description: str


def action_unit(action: str) -> str:
    """Engineering unit of an action (schema.ACTIONS entry)."""
    if action.endswith("_kw"):
        return "kW_th" if action.startswith("q_") else "kW"
    if action.endswith("_c"):
        return "degC"
    return "fraction"


def action_bounds(spec: PlantSpec) -> dict[str, tuple[float, float]]:
    """Hard ``(low, high)`` bounds of every schema.ACTIONS entry, in the action's units.

    ``q_ch_kw`` in [0, count x capacity] kW_th, ``t_chws_c`` in [t_chws_min, t_chws_max] degC,
    ``p_bat_kw`` in [-p_max, p_max] kW and every machine run fraction in [0, 1].
    """
    ch, bat = spec.chillers, spec.battery
    bounds = dict.fromkeys(RUN_ACTIONS, (0.0, 1.0))
    bounds["q_ch_kw"] = (0.0, float(ch.total_capacity_kw_th))
    bounds["t_chws_c"] = (float(ch.t_chws_min_c), float(ch.t_chws_max_c))
    bounds["p_bat_kw"] = (-float(bat.p_max_kw), float(bat.p_max_kw))
    missing = [a for a in ACTIONS if a not in bounds]
    if missing:  # pragma: no cover - guards a schema change
        raise KeyError(f"no bounds defined for actions {missing}")
    return {a: bounds[a] for a in ACTIONS}


def _node_width(n_nodes: int) -> int:
    return max(2, len(str(n_nodes)))


def tes_node_tag(k: int, n_nodes: int) -> str:
    """Tag of tank layer ``k`` (1-based, 1 = cold end), zero padded: ``tes_node01_c``."""
    return f"tes_node{k:0{_node_width(n_nodes)}d}_c"


def setpoint_tag(action: str) -> str:
    """Echo tag of a schema.ACTIONS entry: ``"q_ch_kw"`` -> ``"applied_q_ch_kw"``."""
    if action not in ACTIONS:
        raise KeyError(f"unknown action {action!r}; expected one of {ACTIONS}")
    return SETPOINT_PREFIX + action


def is_setpoint_tag(tag: str) -> bool:
    """True for setpoint-echo tags (they report commands, not sensors, and get no noise)."""
    return tag.startswith(SETPOINT_PREFIX)


def build_tag_specs(n_chillers: int, n_tes_nodes: int) -> tuple[TagSpec, ...]:
    """Tag layout for a plant with ``n_chillers`` chillers and ``n_tes_nodes`` tank layers.

    The order follows the field order of :class:`Measurement`; it is the column order of
    :meth:`TelemetryStore.to_frame` and the node order of the OPC UA server.
    """
    if n_chillers < 1 or n_tes_nodes < 1:
        raise ValueError("need at least one chiller and one tank layer")
    s: list[TagSpec] = []

    def add(name: str, field: str, index: int | None, unit: str, kind: TagKind, desc: str) -> None:
        s.append(TagSpec(name, field, index, unit, kind, desc))

    for i, a in enumerate(ACTIONS):
        add(setpoint_tag(a), "applied", i, action_unit(a), "float", f"applied setpoint {a}")
    add("p_grid_kw", "p_grid_kw", None, "kW", "float", "grid import, + = import")
    for i in range(n_chillers):
        add(f"p_chiller{i + 1}_kw", "p_chillers_kw", i, "kW", "float",
            f"compressor power, chiller {i + 1}")
    add("p_aux_kw", "p_aux_kw", None, "kW", "float", "pumps and tower fans")
    for i in range(n_chillers):
        add(f"chiller{i + 1}_on", "chillers_on", i, "-", "int",
            f"chiller {i + 1} running at end of step (0/1)")
    add("q_ch_kw", "q_ch_kw", None, "kW_th", "float", "cooling delivered by chillers")
    add("t_chws_c", "t_chws_c", None, "degC", "float", "chilled-water supply temperature")
    add("t_chwr_c", "t_chwr_c", None, "degC", "float", "chilled-water return temperature")
    add("q_load_kw", "q_load_kw", None, "kW_th", "float", "total cooling load")
    add("q_unmet_kw", "q_unmet_kw", None, "kW_th", "float", "cooling load not served")
    add("q_tes_kw", "q_tes_kw", None, "kW_th", "float", "tank heat rate, + = charging")
    add("tes_soc", "tes_soc", None, "fraction", "float", "tank state of charge")
    for k in range(n_tes_nodes):
        add(tes_node_tag(k + 1, n_tes_nodes), "tes_node_temps_c", k, "degC", "float",
            f"tank layer {k + 1} temperature (1 = cold end)")
    add("p_bat_kw", "p_bat_kw", None, "kW", "float", "battery power, + = charging")
    add("bat_soc", "bat_soc", None, "fraction", "float", "battery state of charge")
    add("p_pv_kw", "p_pv_kw", None, "kW", "float", "PV power used on site")
    add("p_pv_curtailed_kw", "p_pv_curtailed_kw", None, "kW", "float", "PV power curtailed")
    for i, mid in enumerate(MACHINE_IDS):
        add(f"p_{mid}_kw", "p_machines_kw", i, "kW", "float", f"electric power, machine {mid}")
    for i, mid in enumerate(MACHINE_IDS):
        add(f"units_{mid}", "units_produced", i, "units", "float",
            f"units produced since 00:00, machine {mid}")
    for i, mid in enumerate(MACHINE_IDS):
        add(f"state_{mid}", "machine_state", i, "-", "str",
            f"machine {mid} state at end of step (run | idle | down)")
    add("p_base_kw", "p_base_kw", None, "kW", "float", "non-controllable base load")
    add("t_out_c", "t_out_c", None, "degC", "float", "outdoor dry-bulb temperature")
    add("rh_pct", "rh_pct", None, "%", "float", "outdoor relative humidity")
    add("t_wb_c", "t_wb_c", None, "degC", "float", "outdoor wet-bulb temperature")
    add("ghi_wm2", "ghi_wm2", None, "W/m2", "float", "global horizontal irradiance")
    return tuple(s)


def tag_specs(spec: PlantSpec) -> tuple[TagSpec, ...]:
    """Tag layout of the plant described by ``spec``."""
    return build_tag_specs(spec.chillers.count, spec.storage.nodes)


def tag_names(spec: PlantSpec) -> tuple[str, ...]:
    """Flat tag list of the plant described by ``spec`` (sensor tags only, no META_KEYS)."""
    return tuple(t.name for t in tag_specs(spec))


def measurement_tag_specs(m: Measurement) -> tuple[TagSpec, ...]:
    """Tag layout implied by the tuple lengths of one measurement."""
    if len(m.p_chillers_kw) != len(m.chillers_on):
        raise ValueError("p_chillers_kw and chillers_on must have the same length")
    return build_tag_specs(len(m.p_chillers_kw), len(m.tes_node_temps_c))


_CHILLER_TAG = re.compile(r"^p_chiller(\d+)_kw$")
_NODE_TAG = re.compile(r"^tes_node(\d+)_c$")


def record_tag_specs(record: Mapping[str, Any] | Iterable[str]) -> tuple[TagSpec, ...]:
    """Infer the tag layout from the keys of a record (or a list of column names)."""
    keys = list(record.keys()) if isinstance(record, Mapping) else list(record)
    n_ch = sum(1 for k in keys if _CHILLER_TAG.match(str(k)))
    n_nodes = sum(1 for k in keys if _NODE_TAG.match(str(k)))
    return build_tag_specs(n_ch, n_nodes)


def _is_null(value: Any) -> bool:
    """True for None, pd.NA, pd.NaT and float NaN (scalars only)."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    return isinstance(value, float | np.floating) and bool(np.isnan(value))


def _py(value: Any, kind: TagKind, tag: str, *, null_ok: bool = False) -> float | int | str:
    """Convert a value to the plain Python type of its tag kind.

    A missing value (None, NA, NaN) is NaN for float tags. For integer and string tags it is
    an error unless ``null_ok`` (the tag is known to be "bad"), which gives ``NULL_VALUES``.
    """
    if kind == "float":
        return float("nan") if _is_null(value) else float(value)
    if kind == "int":
        f = float("nan") if _is_null(value) else float(value)
        if not np.isfinite(f):
            if null_ok:
                return int(NULL_VALUES["int"])
            raise ValueError(f"tag {tag!r}: integer tag has no finite value ({value!r})")
        return round(f)
    if _is_null(value):
        if null_ok:
            return str(NULL_VALUES["str"])
        raise ValueError(f"tag {tag!r}: string tag has no value")
    return str(value)


def measurement_to_record(m: Measurement) -> dict[str, Any]:
    """Flatten a measurement into ``{"t", "timestamp", <tag>: value}`` with plain Python types.

    ``m.quality`` is not part of the record; pass it to :func:`record_to_measurement` to
    restore it.
    """
    applied = np.asarray(m.applied, dtype=np.float64).reshape(-1)
    if applied.shape != (D_U,):
        raise ValueError(f"applied must have shape ({D_U},), got {applied.shape}")
    rec: dict[str, Any] = {T_KEY: int(m.t), TIMESTAMP_KEY: pd.Timestamp(m.timestamp)}
    for ts in measurement_tag_specs(m):
        raw = getattr(m, ts.field)
        value = raw if ts.index is None else raw[ts.index]
        rec[ts.name] = _py(value, ts.kind, ts.name)
    return rec


def record_to_measurement(
    record: Mapping[str, Any], quality: Mapping[str, str] | None = None
) -> Measurement:
    """Rebuild a :class:`Measurement` from a flat record (exact inverse of
    :func:`measurement_to_record`).

    Args:
        record: mapping with ``"t"``, ``"timestamp"`` and every tag of the layout implied by
            its keys (a ``pd.Series`` row works too). Extra keys are ignored.
        quality: optional per-tag quality (``"good" | "suspect" | "bad"``) for
            ``Measurement.quality``. Entries with missing (NaN/None) quality are skipped.
            Integer and string tags whose quality is "bad" may lack a value; they get
            ``NULL_VALUES`` (-1, ``""``). Float tags without a value are NaN.

    Raises:
        KeyError: a tag of the inferred layout is missing.
        ValueError: an integer or string tag that is not "bad" has no value (NaN/None).
    """
    keys = list(record.keys())
    specs = record_tag_specs(keys)
    missing = [k for k in (*META_KEYS, *(s.name for s in specs)) if k not in keys]
    if missing:
        raise KeyError(f"record is missing tags: {missing}")

    q: dict[str, str] = {}
    if quality is not None:
        for tag, val in quality.items():
            if _is_null(val):
                continue
            if val not in QUALITY_VALUES:
                raise ValueError(f"quality of {tag!r} must be one of {QUALITY_VALUES}, got {val!r}")
            q[str(tag)] = str(val)

    def conv(s: TagSpec) -> float | int | str:
        return _py(record[s.name], s.kind, s.name, null_ok=q.get(s.name) == "bad")

    def collect(field: str) -> list[Any]:
        # build_tag_specs lists the elements of each tuple field in index order
        return [conv(s) for s in specs if s.field == field]

    scalars = {s.field: conv(s) for s in specs if s.index is None}
    return Measurement(
        t=int(record[T_KEY]),
        timestamp=pd.Timestamp(record[TIMESTAMP_KEY]),
        applied=np.asarray(collect("applied"), dtype=np.float64),
        p_grid_kw=scalars["p_grid_kw"],
        p_chillers_kw=tuple(collect("p_chillers_kw")),
        p_aux_kw=scalars["p_aux_kw"],
        chillers_on=tuple(collect("chillers_on")),
        q_ch_kw=scalars["q_ch_kw"],
        t_chws_c=scalars["t_chws_c"],
        t_chwr_c=scalars["t_chwr_c"],
        q_load_kw=scalars["q_load_kw"],
        q_unmet_kw=scalars["q_unmet_kw"],
        q_tes_kw=scalars["q_tes_kw"],
        tes_soc=scalars["tes_soc"],
        tes_node_temps_c=tuple(collect("tes_node_temps_c")),
        p_bat_kw=scalars["p_bat_kw"],
        bat_soc=scalars["bat_soc"],
        p_pv_kw=scalars["p_pv_kw"],
        p_pv_curtailed_kw=scalars["p_pv_curtailed_kw"],
        p_machines_kw=tuple(collect("p_machines_kw")),  # type: ignore[arg-type]
        units_produced=tuple(collect("units_produced")),  # type: ignore[arg-type]
        machine_state=tuple(collect("machine_state")),  # type: ignore[arg-type]
        p_base_kw=scalars["p_base_kw"],
        t_out_c=scalars["t_out_c"],
        rh_pct=scalars["rh_pct"],
        t_wb_c=scalars["t_wb_c"],
        ghi_wm2=scalars["ghi_wm2"],
        quality=q,
    )


def frame_dtypes(specs: Iterable[TagSpec]) -> dict[str, str]:
    """pandas dtypes of the telemetry frame columns for a tag layout."""
    out: dict[str, str] = {T_KEY: "int64"}
    for s in specs:
        out[s.name] = {"float": "float64", "int": "int64", "str": "str"}[s.kind]
    return out


class TelemetryStore:
    """Append-only in-memory log of measurements with a DataFrame and parquet view.

    All measurements in one store must share one tag layout (same chiller and tank-layer
    counts). The frame index is the measurement timestamp (named ``"timestamp"``); the columns
    are ``"t"`` followed by the tags in layout order.
    """

    def __init__(self) -> None:
        self._records: list[dict[str, Any]] = []
        self._quality: list[dict[str, str]] = []
        self._specs: tuple[TagSpec, ...] | None = None

    def __len__(self) -> int:
        return len(self._records)

    @property
    def tags(self) -> tuple[str, ...]:
        """Tag names in column order (empty before the first append)."""
        return tuple(s.name for s in self._specs) if self._specs else ()

    def append(self, m: Measurement) -> None:
        """Add one measurement (values and quality)."""
        specs = measurement_tag_specs(m)
        if self._specs is None:
            self._specs = specs
        elif specs != self._specs:
            raise ValueError("measurement tag layout differs from the store's layout")
        self._records.append(measurement_to_record(m))
        self._quality.append(dict(m.quality))

    def extend(self, ms: Iterable[Measurement]) -> None:
        """Append several measurements in order."""
        for m in ms:
            self.append(m)

    def records(self) -> list[dict[str, Any]]:
        """Copies of the stored flat records."""
        return [dict(r) for r in self._records]

    def measurements(self) -> list[Measurement]:
        """Rebuild the stored measurements, quality included."""
        pairs = zip(self._records, self._quality, strict=True)
        return [record_to_measurement(r, q) for r, q in pairs]

    def to_frame(self) -> pd.DataFrame:
        """Values as a DataFrame: index ``timestamp``, columns ``t`` + tags."""
        if self._specs is None:
            return pd.DataFrame(index=pd.DatetimeIndex([], name=TIMESTAMP_KEY))
        cols = [T_KEY, *self.tags]
        df = pd.DataFrame.from_records(self._records, columns=[TIMESTAMP_KEY, *cols])
        df = df.set_index(TIMESTAMP_KEY)
        return df.astype(frame_dtypes(self._specs))

    def quality_frame(self) -> pd.DataFrame:
        """Per-tag quality as strings (``None`` where the measurement gave no quality).

        Columns are the tags that have a quality entry in at least one measurement.
        """
        idx = pd.DatetimeIndex([r[TIMESTAMP_KEY] for r in self._records], name=TIMESTAMP_KEY)
        tags = [t for t in self.tags if any(t in q for q in self._quality)]
        data = {t: pd.Series([q.get(t) for q in self._quality], index=idx, dtype=object)
                for t in tags}
        return pd.DataFrame(data, index=idx)

    def save(self, path: str | Path) -> Path:
        """Write values and quality to one parquet file; returns the path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df = self.to_frame()
        qf = self.quality_frame()
        for t in qf.columns:
            df[QUALITY_PREFIX + t] = qf[t].astype(object)
        df.to_parquet(path)
        return path

    @classmethod
    def from_frame(
        cls, df: pd.DataFrame, quality: pd.DataFrame | None = None
    ) -> TelemetryStore:
        """Build a store from a telemetry frame (index timestamps, columns ``t`` + tags).

        ``quality`` (same index, tag columns) may be given, or embedded in ``df`` as
        ``quality/<tag>`` columns as written by :meth:`save`.
        """
        qcols = [c for c in df.columns if str(c).startswith(QUALITY_PREFIX)]
        if quality is None and qcols:
            quality = df[qcols].rename(columns=lambda c: str(c)[len(QUALITY_PREFIX):])
        values = df.drop(columns=qcols)
        if quality is not None and len(quality) != len(values):
            raise ValueError("quality frame must have one row per telemetry row")
        store = cls()
        for i, (ts, row) in enumerate(values.iterrows()):
            rec: dict[str, Any] = {TIMESTAMP_KEY: ts, **row.to_dict()}
            q: dict[str, str] = {}
            if quality is not None:
                for tag, val in quality.iloc[i].items():
                    if isinstance(val, str):
                        q[str(tag)] = val
            store.append(record_to_measurement(rec, q))
        return store

    @classmethod
    def load(cls, path: str | Path) -> TelemetryStore:
        """Read a parquet file written by :meth:`save`."""
        return cls.from_frame(pd.read_parquet(path))
