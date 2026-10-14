"""OPC UA bridge between a plant backend and remote clients (contract section D, M1).

:class:`PlantOpcUaServer` wraps any :class:`veritwin.interfaces.PlantBackend` (the Python
emulator now, an FMU or a real PLC gateway later) in an OPC UA server, and
:class:`OpcUaPlantClient` is the matching client used by the twin and the controllers.

Address space (namespace :data:`NAMESPACE_URI`, string node ids shown in brackets)::

    Objects/
      Plant                               [Plant]
        TimeZone   (property, String)     [Plant.TimeZone]   IANA zone of the timestamps
        Measurements (folder, read-only)  [Plant.Measurements]
          t          Int32                step index of the measurement (-1 after reset)
          timestamp  DateTime (UTC)       measurement time
          <tag>      Double | Int32 | String, one per flat telemetry tag (telemetry.py)
        Setpoints (folder, writable)      [Plant.Setpoints]
          <action>   Double scalar, one per schema.ACTIONS entry, in the action's units
            EURange  (property, Range)    hard action bounds (telemetry.action_bounds)
        Step()     method -> next_t Int32 [Plant.Step]

``Step`` reads the current setpoints, calls ``plant.step(u)`` once (one 15-minute step), publishes
the returned measurement and answers the index of the next step.

Setpoints are checked twice, so the bridge never relies on the backend's own clipping (it may
front an FMU or a PLC gateway). On write: a Write request that gives a setpoint node anything
but a Good, finite, scalar Double inside its EURange is refused as a whole (service result
``BadOutOfRange``, ``BadTypeMismatch``, ``BadWriteNotSupported`` or ``BadIndexRangeInvalid``) and
writes nothing, so a refused request never leaves a half-updated setpoint row. On Step: the row
is checked again (non-finite or non-scalar -> ``BadInvalidArgument``, outside the bounds ->
``BadOutOfRange``) and the plant is not stepped. Values within ``SETPOINT_TOL_REL`` of the span
beyond a bound (float round-off) are accepted and clipped onto the bound before ``plant.step``.

Per-tag quality travels as the OPC UA status code of each value: ``"good"`` -> Good,
``"suspect"`` -> Uncertain, ``"bad"`` -> Bad. OPC UA Part 4 (7.7.1) says a value with a Bad
status is null, so a "bad" tag arrives at the client without a value: floats come back as NaN,
integer tags as -1 and string tags as ``""``. The client lists only non-good tags in
``Measurement.quality`` (a missing entry means good).

The server runs without transport security (``NoSecurity``), which is fine for an in-process or
localhost prototype; a deployment on a plant network needs certificates and
``Basic256Sha256_SignAndEncrypt``.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from numbers import Real
from typing import Any, Self
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import pandas as pd
from asyncua import Client, Node, Server, ua
from asyncua.common.callback import CallbackType, ServerItemCallback

from veritwin.data.telemetry import (
    NULL_VALUES,
    T_KEY,
    TIMESTAMP_KEY,
    TagKind,
    TagSpec,
    action_bounds,
    action_unit,
    measurement_tag_specs,
    measurement_to_record,
    record_to_measurement,
    tag_specs,
)
from veritwin.interfaces import PlantBackend
from veritwin.schema import ACTIONS, D_U, Measurement
from veritwin.spec import PlantSpec, load_spec

_log = logging.getLogger(__name__)

NAMESPACE_URI = "urn:veritwin:plant"
DEFAULT_ENDPOINT = "opc.tcp://127.0.0.1:4840/veritwin/"

PLANT = "Plant"
MEASUREMENTS = "Measurements"
SETPOINTS = "Setpoints"
STEP = "Step"
TIMEZONE = "TimeZone"
EURANGE = "EURange"  # standard property name (namespace 0, OPC UA Part 8 AnalogItemType)

SETPOINT_TOL_REL = 1e-9
"""Setpoints may lie this fraction of the action span (at least 1 unit) beyond a bound; such
round-off excursions are accepted and clipped onto the bound before the plant is stepped."""

_VARIANT: dict[TagKind, ua.VariantType] = {
    "float": ua.VariantType.Double,
    "int": ua.VariantType.Int32,
    "str": ua.VariantType.String,
}
_NULL_VALUE: dict[TagKind, Any] = NULL_VALUES  # values of Bad-status (null) tags
_STATUS = {
    "good": ua.StatusCodes.Good,
    "suspect": ua.StatusCodes.Uncertain,
    "bad": ua.StatusCodes.Bad,
}
_OPC_EPOCH = datetime(1601, 1, 1, tzinfo=UTC)


def _quality_of(status: ua.StatusCode | None) -> str:
    if status is None or status.is_good():
        return "good"
    return "bad" if status.is_bad() else "suspect"


def _to_utc(ts: pd.Timestamp, tz: str) -> datetime:
    """Measurement timestamp -> aware UTC datetime (naive timestamps are in ``tz``)."""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize(tz)
    return t.tz_convert("UTC").to_pydatetime()


def _tz_name(ts: pd.Timestamp, default: str) -> str:
    tz = pd.Timestamp(ts).tz
    return default if tz is None else str(tz)


class SetpointError(ValueError):
    """The setpoints cannot be applied (wrong shape, not finite, not a scalar)."""


class SetpointRangeError(SetpointError):
    """A setpoint lies outside its action bounds (the node's EURange)."""


def _tol(lo: float, hi: float) -> float:
    """Accepted excursion beyond a bound, in the action's units."""
    return SETPOINT_TOL_REL * max(hi - lo, 1.0)


def _scalar(value: Any) -> float:
    """A real scalar as float; NaN for anything else (arrays, strings, bools, None)."""
    if isinstance(value, Real) and not isinstance(value, bool):
        return float(value)
    return math.nan


def check_setpoints(u: np.ndarray, bounds: Mapping[str, tuple[float, float]]) -> np.ndarray:
    """Check one setpoint row against the action bounds and return it clipped into them.

    Args:
        u: [D_U] setpoints in schema.ACTIONS order and units.
        bounds: ``{action: (low, high)}`` (:func:`veritwin.data.telemetry.action_bounds`).

    Returns:
        A float64 copy of ``u`` clipped onto ``bounds`` (only round-off excursions within
        :data:`SETPOINT_TOL_REL` of the span can be clipped; anything larger raises).

    Raises:
        SetpointError: wrong shape or a non-finite value.
        SetpointRangeError: a value lies outside its bounds by more than the tolerance.
    """
    arr = np.array(u, dtype=np.float64).reshape(-1)
    if arr.shape != (D_U,):
        raise SetpointError(f"setpoint row must have shape ({D_U},), got {arr.shape}")
    values = dict(zip(ACTIONS, arr.tolist(), strict=True))
    bad = {a: v for a, v in values.items() if not math.isfinite(v)}
    if bad:
        raise SetpointError(f"non-finite setpoint(s): {bad}")
    out = []
    for a, v in values.items():
        lo, hi = bounds[a]
        if not lo - _tol(lo, hi) <= v <= hi + _tol(lo, hi):
            out.append(f"{a}={v:g} not in [{lo:g}, {hi:g}] {action_unit(a)}")
    if out:
        raise SetpointRangeError("setpoint(s) outside their bounds: " + "; ".join(out))
    lo_arr = np.array([bounds[a][0] for a in ACTIONS], dtype=np.float64)
    hi_arr = np.array([bounds[a][1] for a in ACTIONS], dtype=np.float64)
    return np.clip(arr, lo_arr, hi_arr)


def _initial_setpoints(spec: PlantSpec, applied: np.ndarray | None) -> dict[str, float]:
    """Setpoints the server starts with: the plant's last applied row clipped to the spec's
    action bounds (a PLC keeps its last setpoints), or "everything off" (no cooling, battery
    idle, machines stopped, t_chws at its reference value) when that row is unknown."""
    bounds = action_bounds(spec)
    if applied is None or len(applied) != D_U or not np.all(np.isfinite(applied)):
        off = dict.fromkeys(ACTIONS, 0.0)
        off["t_chws_c"] = float(spec.chillers.ref_t_chws_c)
        return off
    return {a: float(np.clip(v, *bounds[a])) for a, v in zip(ACTIONS, applied, strict=True)}


class PlantOpcUaServer:
    """OPC UA server exposing one plant backend (see module docstring for the address space).

    Args:
        plant: the plant to drive; it should already be reset for the day.
        endpoint: ``opc.tcp://host:port/path``. Port 0 binds a free port; :attr:`endpoint`
            then reports the real one after :meth:`start`.
        spec: plant spec giving the tag layout and time zone (default: the reference plant).
        initial: measurement to publish at start, usually the one ``plant.reset`` returned.
            Without it the measurement nodes start null with ``BadWaitingForInitialData``.
        namespace_uri: OPC UA namespace of the plant nodes.
        server_name: OPC UA application name.

    Use as ``async with PlantOpcUaServer(plant, endpoint) as server: ...`` or call
    :meth:`start` / :meth:`stop`.
    """

    def __init__(
        self,
        plant: PlantBackend,
        endpoint: str = DEFAULT_ENDPOINT,
        *,
        spec: PlantSpec | None = None,
        initial: Measurement | None = None,
        namespace_uri: str = NAMESPACE_URI,
        server_name: str = "VeriTwin plant",
    ) -> None:
        self._plant = plant
        self._endpoint = endpoint
        self._spec = spec if spec is not None else load_spec()
        self._initial = initial
        self._namespace_uri = namespace_uri
        self._server_name = server_name
        self._specs: tuple[TagSpec, ...] = (
            measurement_tag_specs(initial) if initial is not None else tag_specs(self._spec)
        )
        self._tz = (
            _tz_name(initial.timestamp, self._spec.site.timezone)
            if initial is not None
            else self._spec.site.timezone
        )
        self._server: Server | None = None
        self._ns = 0
        self._meas: dict[str, ua.NodeId] = {}
        self._kinds: dict[str, TagKind] = {}
        self._setpoints: dict[str, ua.NodeId] = {}
        self._setpoint_of: dict[ua.NodeId, str] = {}  # node id -> action
        self._bounds: dict[str, tuple[float, float]] = action_bounds(self._spec)
        self._tz_node: ua.NodeId | None = None
        self._last: Measurement | None = None
        self._lock = asyncio.Lock()

    # ---- lifecycle --------------------------------------------------------------------------
    @property
    def endpoint(self) -> str:
        """Endpoint URL; after :meth:`start` it carries the port actually bound."""
        if self._server is None or self._server.bserver is None:
            return self._endpoint
        parts = urlsplit(self._endpoint)
        host = parts.hostname or "127.0.0.1"
        netloc = f"{host}:{self._server.bserver.port}"
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))

    @property
    def last_measurement(self) -> Measurement | None:
        """The measurement currently published (None before the first one)."""
        return self._last

    @property
    def namespace_index(self) -> int:
        """Index of :data:`NAMESPACE_URI` in the server's namespace array."""
        return self._ns

    async def start(self) -> None:
        """Build the address space, start listening and publish ``initial`` if given."""
        if self._server is not None:
            raise RuntimeError("server already started")
        server = Server()
        await server.init()
        server.set_endpoint(self._endpoint)
        server.set_server_name(self._server_name)
        server.set_security_policy([ua.SecurityPolicyType.NoSecurity])
        self._ns = await server.register_namespace(self._namespace_uri)
        await self._build(server)
        server.subscribe_server_callback(CallbackType.PreWrite, self._check_write)
        await server.start()
        self._server = server
        if self._initial is not None:
            await self.publish(self._initial)
        _log.info("plant OPC UA server listening on %s", self.endpoint)

    async def stop(self) -> None:
        """Stop the server (idempotent)."""
        if self._server is not None:
            await self._server.stop()
            self._server = None

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    # ---- address space ----------------------------------------------------------------------
    def _nid(self, *parts: str) -> ua.NodeId:
        return ua.NodeId(".".join(parts), self._ns)

    async def _build(self, server: Server) -> None:
        ns = self._ns
        plant = await server.nodes.objects.add_object(self._nid(PLANT), f"{ns}:{PLANT}")
        tz_node = await plant.add_property(
            self._nid(PLANT, TIMEZONE), f"{ns}:{TIMEZONE}",
            ua.Variant(self._tz, ua.VariantType.String),
        )
        self._tz_node = tz_node.nodeid
        meas = await plant.add_folder(self._nid(PLANT, MEASUREMENTS), f"{ns}:{MEASUREMENTS}")
        sps = await plant.add_folder(self._nid(PLANT, SETPOINTS), f"{ns}:{SETPOINTS}")

        async def add_meas(name: str, var: ua.Variant, desc: str) -> None:
            node = await meas.add_variable(self._nid(PLANT, MEASUREMENTS, name), f"{ns}:{name}",
                                           var)
            await node.write_attribute(ua.AttributeIds.Description,
                                       ua.DataValue(ua.Variant(ua.LocalizedText(desc))))
            # read-only for clients (the default access level, made explicit here)
            await node.set_read_only()
            self._meas[name] = node.nodeid

        await add_meas(T_KEY, ua.Variant(-1, ua.VariantType.Int32),
                       "step index of the measurement (-1 = state after reset)")
        await add_meas(TIMESTAMP_KEY, ua.Variant(_OPC_EPOCH, ua.VariantType.DateTime),
                       "measurement timestamp (UTC; see Plant.TimeZone)")
        for ts in self._specs:
            await add_meas(ts.name, ua.Variant(_NULL_VALUE[ts.kind], _VARIANT[ts.kind]),
                           f"{ts.description} [{ts.unit}]")
            self._kinds[ts.name] = ts.kind

        defaults = _initial_setpoints(
            self._spec, None if self._initial is None else np.asarray(self._initial.applied)
        )
        for a in ACTIONS:
            lo, hi = self._bounds[a]
            node = await sps.add_variable(self._nid(PLANT, SETPOINTS, a), f"{ns}:{a}",
                                          ua.Variant(defaults[a], ua.VariantType.Double))
            desc = f"setpoint {a} [{action_unit(a)}], range [{lo:g}, {hi:g}]"
            await node.write_attribute(ua.AttributeIds.Description,
                                       ua.DataValue(ua.Variant(ua.LocalizedText(desc))))
            await node.write_attribute(
                ua.AttributeIds.ValueRank,
                ua.DataValue(ua.Variant(int(ua.ValueRank.Scalar), ua.VariantType.Int32)),
            )
            await node.add_property(
                self._nid(PLANT, SETPOINTS, a, EURANGE), ua.QualifiedName(EURANGE, 0),
                ua.Range(Low=lo, High=hi), ua.VariantType.ExtensionObject, ua.ObjectIds.Range,
            )
            await node.set_writable()
            self._setpoints[a] = node.nodeid
            self._setpoint_of[node.nodeid] = a

        await plant.add_method(
            self._nid(PLANT, STEP), f"{ns}:{STEP}", self._on_step, [], [ua.VariantType.Int32]
        )
        # until the first publish the measurement values are not usable
        waiting = ua.DataValue(StatusCode=ua.StatusCode(ua.StatusCodes.BadWaitingForInitialData))
        for name, nid in self._meas.items():
            if name not in (T_KEY, TIMESTAMP_KEY):
                await server.write_attribute_value(nid, waiting)

    # ---- data flow --------------------------------------------------------------------------
    async def publish(self, m: Measurement) -> None:
        """Write one measurement (values, quality as status codes, source timestamp) to the
        measurement nodes."""
        if self._server is None:
            raise RuntimeError("server not started")
        if measurement_tag_specs(m) != self._specs:
            raise ValueError("measurement tag layout differs from the server's layout")
        rec = measurement_to_record(m)
        src_time = _to_utc(m.timestamp, self._tz)
        now = datetime.now(UTC)
        tz = _tz_name(m.timestamp, self._tz)
        if tz != self._tz and self._tz_node is not None:
            self._tz = tz
            await self._server.write_attribute_value(
                self._tz_node, ua.DataValue(ua.Variant(tz, ua.VariantType.String))
            )
        for name, nid in self._meas.items():
            if name == T_KEY:
                var = ua.Variant(int(rec[T_KEY]), ua.VariantType.Int32)
                status = ua.StatusCodes.Good
            elif name == TIMESTAMP_KEY:
                var = ua.Variant(src_time, ua.VariantType.DateTime)
                status = ua.StatusCodes.Good
            else:
                var = ua.Variant(rec[name], _VARIANT[self._kinds[name]])
                status = _STATUS[m.quality.get(name, "good")]
            dv = ua.DataValue(var, StatusCode=ua.StatusCode(status), SourceTimestamp=src_time,
                              ServerTimestamp=now)
            await self._server.write_attribute_value(nid, dv)
        self._last = m

    @property
    def setpoint_bounds(self) -> dict[str, tuple[float, float]]:
        """``{action: (low, high)}`` enforced on every setpoint write and Step (the EURange)."""
        return dict(self._bounds)

    def _write_problem(self, action: str, wv: ua.WriteValue) -> tuple[int, str] | None:
        """Status code and reason if ``wv`` is not an acceptable write to setpoint ``action``."""
        if wv.IndexRange:
            return ua.StatusCodes.BadIndexRangeInvalid, f"{action}: index range on a scalar"
        dv = wv.Value
        if dv.StatusCode is not None and not dv.StatusCode.is_good():
            return ua.StatusCodes.BadWriteNotSupported, f"{action}: status must be Good"
        var = dv.Value
        if (var is None or var.VariantType != ua.VariantType.Double or var.is_array
                or var.Dimensions or isinstance(var.Value, list | tuple | np.ndarray)):
            return ua.StatusCodes.BadTypeMismatch, f"{action}: needs a scalar Double, got {var}"
        v = _scalar(var.Value)
        lo, hi = self._bounds[action]
        if not lo - _tol(lo, hi) <= v <= hi + _tol(lo, hi):  # also refuses NaN
            return (ua.StatusCodes.BadOutOfRange,
                    f"{action}={v:g} not in [{lo:g}, {hi:g}] {action_unit(action)}")
        return None

    def _check_write(self, event: ServerItemCallback, _dispatcher: Any) -> None:
        """PreWrite hook: refuse the whole Write request if any setpoint value is invalid.

        Raising here makes asyncua answer the request with a ServiceFault carrying the status
        code before any node of the request is written.
        """
        for wv in event.request_params.NodesToWrite:
            action = self._setpoint_of.get(wv.NodeId)
            if action is None or wv.AttributeId != ua.AttributeIds.Value:
                continue
            problem = self._write_problem(action, wv)
            if problem is not None:
                _log.warning("setpoint write refused (%s): %s",
                             ua.StatusCode(problem[0]).name, problem[1])
                raise ua.UaStatusCodeError(problem[0])

    def read_setpoints(self) -> np.ndarray:
        """Current setpoint node values as a [D_U] array in schema.ACTIONS order (NaN for a
        null or non-scalar value)."""
        if self._server is None:
            raise RuntimeError("server not started")
        u = np.empty(D_U, dtype=np.float64)
        for i, a in enumerate(ACTIONS):
            dv = self._server.read_attribute_value(self._setpoints[a])
            u[i] = _scalar(None if dv.Value is None else dv.Value.Value)
        return u

    async def step_once(self) -> Measurement:
        """Apply the current setpoints for one step and publish the result (server side).

        Raises:
            SetpointError: a setpoint is not a finite scalar; the plant is not stepped.
            SetpointRangeError: a setpoint is outside its bounds; the plant is not stepped.
        """
        async with self._lock:
            u = check_setpoints(self.read_setpoints(), self._bounds)
            m = await asyncio.to_thread(self._plant.step, u)
            await self.publish(m)
            return m

    async def _on_step(self, parent: ua.NodeId) -> list[ua.Variant] | ua.StatusCode:
        """OPC UA ``Step`` method callback."""
        try:
            await self.step_once()
        except SetpointRangeError as err:
            _log.warning("Step refused: %s", err)
            return ua.StatusCode(ua.StatusCodes.BadOutOfRange)
        except SetpointError as err:
            _log.warning("Step refused: %s", err)
            return ua.StatusCode(ua.StatusCodes.BadInvalidArgument)
        except Exception:  # noqa: BLE001 - report any plant failure as an OPC UA status
            _log.exception("plant step failed")
            return ua.StatusCode(ua.StatusCodes.BadInternalError)
        return [ua.Variant(int(self._plant.t), ua.VariantType.Int32)]


class OpcUaPlantClient:
    """Client for :class:`PlantOpcUaServer` (or any server with the same address space).

    The tag layout is discovered by browsing ``Plant/Measurements`` at :meth:`connect`.

    Args:
        endpoint: server URL, e.g. ``opc.tcp://127.0.0.1:4840/veritwin/``.
        namespace_uri: namespace of the plant nodes.
        timeout_s: request timeout, s.
    """

    def __init__(
        self, endpoint: str, *, namespace_uri: str = NAMESPACE_URI, timeout_s: float = 10.0
    ) -> None:
        self._endpoint = endpoint
        self._namespace_uri = namespace_uri
        self._timeout_s = timeout_s
        self._client: Client | None = None
        self._plant: Node | None = None
        self._step_node: Node | None = None
        self._tz_node: Node | None = None
        self._meas: dict[str, Node] = {}
        self._setpoints: list[Node] = []
        self._kinds: dict[str, TagKind] = {}
        self._bounds: dict[str, tuple[float, float]] | None = None

    @property
    def tags(self) -> tuple[str, ...]:
        """Measurement node names discovered at connect (``t``, ``timestamp`` and the tags)."""
        return tuple(self._meas)

    @property
    def setpoint_bounds(self) -> dict[str, tuple[float, float]] | None:
        """``{action: (low, high)}`` read from the setpoint nodes' EURange properties at
        connect (None if the server does not publish them)."""
        return None if self._bounds is None else dict(self._bounds)

    async def connect(self) -> None:
        """Open the session and discover the plant nodes."""
        client = Client(url=self._endpoint, timeout=self._timeout_s)
        await client.connect()
        try:
            ns = await client.get_namespace_index(self._namespace_uri)
            plant = await client.nodes.objects.get_child(f"{ns}:{PLANT}")
            meas_folder = await plant.get_child(f"{ns}:{MEASUREMENTS}")
            sp_folder = await plant.get_child(f"{ns}:{SETPOINTS}")
            self._step_node = await plant.get_child(f"{ns}:{STEP}")
            self._tz_node = await plant.get_child(f"{ns}:{TIMEZONE}")

            meas_nodes = await meas_folder.get_children()
            names = await client.read_attributes(meas_nodes, ua.AttributeIds.BrowseName)
            types = await client.read_attributes(meas_nodes, ua.AttributeIds.DataType)
            kind_of: dict[ua.NodeId, TagKind] = {
                ua.NodeId(ua.ObjectIds.Double): "float",
                ua.NodeId(ua.ObjectIds.Int32): "int",
                ua.NodeId(ua.ObjectIds.String): "str",
            }
            self._meas = {}
            for node, bn, dt in zip(meas_nodes, names, types, strict=True):
                name = bn.Value.Value.Name
                self._meas[name] = node
                self._kinds[name] = kind_of.get(dt.Value.Value, "float")

            sp_nodes = await sp_folder.get_children()
            sp_names = await client.read_attributes(sp_nodes, ua.AttributeIds.BrowseName)
            by_name = {bn.Value.Value.Name: n for n, bn in zip(sp_nodes, sp_names, strict=True)}
            missing = [a for a in ACTIONS if a not in by_name]
            if missing:
                raise RuntimeError(f"server has no setpoint nodes for {missing}")
            self._setpoints = [by_name[a] for a in ACTIONS]
            self._bounds = await self._read_bounds(client)
        except BaseException:
            await client.disconnect()
            raise
        self._client = client
        self._plant = plant

    async def _read_bounds(self, client: Client) -> dict[str, tuple[float, float]] | None:
        """EURange of every setpoint node, or None if any of them has none."""
        props: list[Node] = []
        for node in self._setpoints:
            try:
                props.append(await node.get_child(f"0:{EURANGE}"))
            except ua.UaStatusCodeError:
                return None
        dvs = await client.read_attributes(props)
        bounds: dict[str, tuple[float, float]] = {}
        for a, dv in zip(ACTIONS, dvs, strict=True):
            rng = None if dv.Value is None else dv.Value.Value
            if not isinstance(rng, ua.Range):
                return None
            bounds[a] = (float(rng.Low), float(rng.High))
        return bounds

    async def disconnect(self) -> None:
        """Close the session (idempotent)."""
        if self._client is not None:
            await self._client.disconnect()
            self._client = None

    async def __aenter__(self) -> Self:
        await self.connect()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.disconnect()

    def _require(self) -> Client:
        if self._client is None:
            raise RuntimeError("client not connected")
        return self._client

    async def read_measurement(self) -> Measurement:
        """Read every measurement node in one request and rebuild the :class:`Measurement`.

        Quality comes from the status codes (only non-good tags are listed); "bad" tags carry
        no value (NaN, -1 or ``""``, see the module docstring).
        """
        client = self._require()
        assert self._tz_node is not None
        names = list(self._meas)
        dvs = await client.read_attributes([*(self._meas[n] for n in names), self._tz_node])
        tz_dv = dvs.pop()
        tz = "UTC" if tz_dv.Value is None or not tz_dv.Value.Value else str(tz_dv.Value.Value)
        record: dict[str, Any] = {}
        quality: dict[str, str] = {}
        for name, dv in zip(names, dvs, strict=True):
            value = None if dv.Value is None else dv.Value.Value
            if name == TIMESTAMP_KEY:
                stamp = pd.Timestamp(value if value is not None else _OPC_EPOCH)
                if stamp.tzinfo is None:
                    stamp = stamp.tz_localize("UTC")
                record[name] = stamp.tz_convert(tz)
                continue
            if name == T_KEY:
                record[name] = -1 if value is None else int(value)
                continue
            kind = self._kinds.get(name, "float")
            record[name] = _NULL_VALUE[kind] if value is None else value
            q = _quality_of(dv.StatusCode)
            if q != "good":
                quality[name] = q
        return record_to_measurement(record, quality)

    async def write_setpoints(self, u: np.ndarray) -> None:
        """Write one setpoint row ``u`` [D_U] (schema.ACTIONS order and units) in one request.

        The row is checked against the server's EURange bounds first; an invalid row raises
        :class:`SetpointError` (a ``ValueError``; :class:`SetpointRangeError` for a value out of
        range) and nothing is written. The server applies the same check and refuses the whole
        request with ``asyncua.ua.UaStatusCodeError`` (e.g. ``BadOutOfRange``) otherwise.
        """
        client = self._require()
        arr = np.asarray(u, dtype=np.float64).reshape(-1)
        if arr.shape != (D_U,):
            raise SetpointError(f"setpoint row must have shape ({D_U},), got {arr.shape}")
        if self._bounds is not None:
            check_setpoints(arr, self._bounds)
        elif not np.all(np.isfinite(arr)):
            values = dict(zip(ACTIONS, arr.tolist(), strict=True))
            raise SetpointError(f"non-finite setpoint(s): {values}")
        values = [ua.DataValue(ua.Variant(float(v), ua.VariantType.Double)) for v in arr]
        await client.write_values(self._setpoints, values)

    async def read_setpoints(self) -> np.ndarray:
        """Current setpoint node values [D_U]."""
        client = self._require()
        vals = await client.read_values(self._setpoints)
        return np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float64)

    async def step(self) -> Measurement:
        """Call ``Plant.Step`` (apply the current setpoints for one step) and return the new
        measurement. Raises ``asyncua.ua.UaStatusCodeError`` if the server refuses the step."""
        self._require()
        assert self._plant is not None and self._step_node is not None
        await self._plant.call_method(self._step_node.nodeid)
        return await self.read_measurement()
