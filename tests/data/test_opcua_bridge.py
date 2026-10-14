"""Tests for veritwin.data.opcua_bridge: an in-process asyncua server on a free localhost port,
driving a small fake plant (the emulator is not imported)."""

from __future__ import annotations

import socket
from collections.abc import AsyncIterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from asyncua import Client, ua

from tests.data.synth import assert_measurements_equal, synth_measurement
from veritwin.data.opcua_bridge import (
    NAMESPACE_URI,
    OpcUaPlantClient,
    PlantOpcUaServer,
    SetpointError,
    SetpointRangeError,
    check_setpoints,
)
from veritwin.data.telemetry import TelemetryStore, action_bounds, tag_names
from veritwin.data.validation import validate
from veritwin.interfaces import PlantBackend
from veritwin.schema import ACTIONS, A, DayContext, Measurement
from veritwin.spec import PlantSpec


class FakePlant:
    """Minimal in-memory PlantBackend: clips the setpoints like a local controller would,
    integrates tank and battery SOC and reports a measurement built from the synthetic day."""

    def __init__(self, spec: PlantSpec) -> None:
        self.spec = spec
        self._t = 0
        self.calls: list[np.ndarray] = []
        self.tes_soc = spec.storage.soc_initial
        self.bat_soc = spec.battery.soc_initial
        self.fail_next = False

    @property
    def t(self) -> int:
        return self._t

    def reset(self, day: DayContext | None = None, seed: int = 0) -> Measurement:
        self._t = 0
        self.calls.clear()
        m = synth_measurement(self.spec, -1)
        m.applied = np.array([0.0, self.spec.chillers.ref_t_chws_c, 0.0, 0.0, 0.0, 0.0])
        m.tes_soc, m.bat_soc = self.tes_soc, self.bat_soc
        return m

    def step(self, setpoint: np.ndarray) -> Measurement:
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("simulated plant fault")
        u = np.asarray(setpoint, dtype=np.float64).copy()
        self.calls.append(u.copy())
        ch, st, bat, dt_h = self.spec.chillers, self.spec.storage, self.spec.battery, 0.25
        applied = u.copy()
        applied[A["q_ch_kw"]] = np.clip(u[A["q_ch_kw"]], 0.0, ch.total_capacity_kw_th)
        applied[A["t_chws_c"]] = np.clip(u[A["t_chws_c"]], ch.t_chws_min_c, ch.t_chws_max_c)
        applied[A["p_bat_kw"]] = np.clip(u[A["p_bat_kw"]], -bat.p_max_kw, bat.p_max_kw)
        applied[A["run_m1"]:] = np.clip(u[A["run_m1"]:], 0.0, 1.0)

        m = synth_measurement(self.spec, self._t)
        q_tes = applied[A["q_ch_kw"]] - m.q_load_kw  # + charging, kW_th
        self.tes_soc = float(np.clip(self.tes_soc + q_tes * dt_h / st.capacity_kwh_th, 0, 1))
        p_bat = applied[A["p_bat_kw"]]
        eff = bat.eff_charge if p_bat > 0 else 1.0 / bat.eff_discharge
        self.bat_soc = float(np.clip(self.bat_soc + p_bat * eff * dt_h / bat.capacity_kwh, 0, 1))
        m.applied = applied
        m.q_ch_kw = float(applied[A["q_ch_kw"]])
        m.t_chws_c = float(applied[A["t_chws_c"]])
        m.q_tes_kw = float(q_tes)
        m.tes_soc = self.tes_soc
        m.p_bat_kw = float(p_bat)
        m.bat_soc = self.bat_soc
        self._t += 1
        return m


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class Rig:
    plant: FakePlant
    server: PlantOpcUaServer
    client: OpcUaPlantClient
    m0: Measurement


@pytest.fixture
async def rig(spec: PlantSpec) -> AsyncIterator[Rig]:
    plant = FakePlant(spec)
    m0 = plant.reset()
    m0.quality = {"tes_soc": "suspect", "p_grid_kw": "bad", "t_out_c": "good"}
    endpoint = f"opc.tcp://127.0.0.1:{free_port()}/veritwin/"
    server = PlantOpcUaServer(plant, endpoint, spec=spec, initial=m0)
    await server.start()
    client = OpcUaPlantClient(server.endpoint)
    try:
        await client.connect()
        yield Rig(plant, server, client, m0)
    finally:
        await client.disconnect()
        await server.stop()


def test_fake_plant_satisfies_protocol(spec: PlantSpec) -> None:
    assert isinstance(FakePlant(spec), PlantBackend)


async def test_initial_measurement_and_quality(rig: Rig, spec: PlantSpec) -> None:
    assert set(rig.client.tags) == {"t", "timestamp", *tag_names(spec)}
    m = await rig.client.read_measurement()
    assert m.t == -1
    assert m.timestamp == rig.m0.timestamp and str(m.timestamp.tz) == spec.site.timezone
    # quality travels as status codes: Uncertain -> suspect; Bad carries no value (OPC UA rule)
    assert m.quality == {"tes_soc": "suspect", "p_grid_kw": "bad"}
    assert np.isnan(m.p_grid_kw)
    expected = rig.m0
    expected.p_grid_kw = float("nan")
    expected.quality = m.quality
    assert_measurements_equal(m, expected)


async def test_write_setpoints_step_and_read(rig: Rig) -> None:
    u = np.array([420.0, 7.5, -80.0, 1.0, 0.5, 0.0])
    await rig.client.write_setpoints(u)
    np.testing.assert_array_equal(await rig.client.read_setpoints(), u)
    np.testing.assert_array_equal(rig.server.read_setpoints(), u)
    assert rig.plant.calls == []  # writing alone does not step the plant

    m1 = await rig.client.step()
    assert len(rig.plant.calls) == 1
    np.testing.assert_array_equal(rig.plant.calls[0], u)  # exact doubles over the wire
    assert rig.plant.t == 1 and m1.t == 0
    assert m1.quality == {}
    assert rig.server.last_measurement is not None
    assert_measurements_equal(m1, rig.server.last_measurement)
    np.testing.assert_array_equal(m1.applied, u)
    assert m1.q_ch_kw == 420.0 and m1.p_bat_kw == -80.0

    # setpoints persist: a second Step re-applies them
    m2 = await rig.client.step()
    assert m2.t == 1 and rig.plant.t == 2
    np.testing.assert_array_equal(rig.plant.calls[1], u)
    assert m2.timestamp - m1.timestamp == pd.Timedelta(minutes=15)

    # an out-of-range command never reaches the plant: the client refuses to send it
    u2 = u.copy()
    u2[ACTIONS.index("q_ch_kw")] = 5_000.0
    with pytest.raises(SetpointRangeError, match="q_ch_kw"):
        await rig.client.write_setpoints(u2)
    np.testing.assert_array_equal(await rig.client.read_setpoints(), u)  # nothing written


async def test_measurement_nodes_are_read_only(rig: Rig) -> None:
    async with Client(url=rig.server.endpoint) as raw:
        ns = await raw.get_namespace_index(NAMESPACE_URI)
        meas = await raw.nodes.objects.get_child([f"{ns}:Plant", f"{ns}:Measurements"])
        sps = await raw.nodes.objects.get_child([f"{ns}:Plant", f"{ns}:Setpoints"])
        node = await meas.get_child(f"{ns}:bat_soc")
        before = await node.read_value()

        access = await node.read_attribute(ua.AttributeIds.UserAccessLevel)
        assert not access.Value.Value & (1 << ua.AccessLevel.CurrentWrite)
        with pytest.raises(ua.UaStatusCodeError):
            await node.write_value(ua.DataValue(ua.Variant(0.123, ua.VariantType.Double)))
        assert await node.read_value() == before

        for tag in ("t", "timestamp", "p_grid_kw", "state_m1", "chiller1_on"):
            n = await meas.get_child(f"{ns}:{tag}")
            lvl = await n.read_attribute(ua.AttributeIds.AccessLevel)
            assert not lvl.Value.Value & (1 << ua.AccessLevel.CurrentWrite), tag

        sp = await sps.get_child(f"{ns}:t_chws_c")
        lvl = await sp.read_attribute(ua.AttributeIds.AccessLevel)
        assert lvl.Value.Value & (1 << ua.AccessLevel.CurrentWrite)
        await sp.write_value(ua.DataValue(ua.Variant(8.0, ua.VariantType.Double)))
        assert await sp.read_value() == 8.0


async def test_bad_setpoints_and_plant_errors_are_reported(rig: Rig) -> None:
    u = np.array([300.0, np.nan, 0.0, 1.0, 1.0, 1.0])
    with pytest.raises(SetpointError, match="non-finite"):  # refused before sending
        await rig.client.write_setpoints(u)
    with pytest.raises(ValueError, match="shape"):
        await rig.client.write_setpoints(np.zeros(3))

    # a value that bypasses the write checks (written server-side) is caught at Step
    assert rig.server._server is not None
    nid = ua.NodeId("Plant.Setpoints.t_chws_c", rig.server.namespace_index)
    await rig.server._server.write_attribute_value(
        nid, ua.DataValue(ua.Variant(float("nan"), ua.VariantType.Double)))
    with pytest.raises(ua.UaStatusCodeError) as exc:
        await rig.client.step()
    assert exc.value.code == ua.StatusCodes.BadInvalidArgument
    await rig.server._server.write_attribute_value(
        nid, ua.DataValue(ua.Variant(-50.0, ua.VariantType.Double)))
    with pytest.raises(ua.UaStatusCodeError) as exc:
        await rig.client.step()
    assert exc.value.code == ua.StatusCodes.BadOutOfRange
    with pytest.raises(SetpointRangeError, match="t_chws_c"):
        await rig.server.step_once()
    assert rig.plant.calls == [] and rig.plant.t == 0

    await rig.client.write_setpoints(np.array([300.0, 7.0, 0.0, 1.0, 1.0, 1.0]))
    rig.plant.fail_next = True
    with pytest.raises(ua.UaStatusCodeError) as exc:
        await rig.client.step()
    assert exc.value.code == ua.StatusCodes.BadInternalError
    m = await rig.client.step()  # the server keeps serving after a plant error
    assert m.t == 0 and rig.plant.t == 1


async def test_raw_client_cannot_write_unsafe_setpoints(rig: Rig, spec: PlantSpec) -> None:
    """Any OPC UA client (anonymous, NoSecurity) is held to the action bounds: invalid writes
    are refused as a whole, and Step then applies only the last valid row."""
    good = np.array([300.0, 7.0, 50.0, 1.0, 0.0, 0.0])
    await rig.client.write_setpoints(good)
    bounds = action_bounds(spec)
    async with Client(url=rig.server.endpoint) as raw:
        ns = await raw.get_namespace_index(NAMESPACE_URI)
        sps = await raw.nodes.objects.get_child([f"{ns}:Plant", f"{ns}:Setpoints"])
        nodes = [await sps.get_child(f"{ns}:{a}") for a in ACTIONS]

        # the setpoint nodes advertise scalar values and their bounds (EURange)
        for a, node in zip(ACTIONS, nodes, strict=True):
            rank = await node.read_attribute(ua.AttributeIds.ValueRank)
            assert rank.Value.Value == ua.ValueRank.Scalar, a
            rng = await (await node.get_child("0:EURange")).read_value()
            assert (rng.Low, rng.High) == bounds[a], a

        def dv(v: object, vt: ua.VariantType = ua.VariantType.Double) -> ua.DataValue:
            return ua.DataValue(ua.Variant(v, vt))

        # the finding's attack row: every value far outside its bounds, in one request
        attack = [dv(-1e6), dv(-50.0), dv(1e9), dv(7.0), dv(0.0), dv(0.0)]
        with pytest.raises(ua.UaStatusCodeError) as exc:
            await raw.write_values(nodes, attack)
        assert exc.value.code == ua.StatusCodes.BadOutOfRange
        # one bad value refuses the whole request: the valid first value is not written either
        mixed = [dv(400.0), dv(7.0), dv(50.0), dv(1.0), dv(0.0), dv(2.0)]
        with pytest.raises(ua.UaStatusCodeError) as exc:
            await raw.write_values(nodes, mixed)
        assert exc.value.code == ua.StatusCodes.BadOutOfRange
        cases = [
            (dv(float("nan")), ua.StatusCodes.BadOutOfRange),
            (dv(float("inf")), ua.StatusCodes.BadOutOfRange),
            (dv([1.0, 2.0]), ua.StatusCodes.BadTypeMismatch),  # array on a scalar node
            (dv(100, ua.VariantType.Int32), ua.StatusCodes.BadTypeMismatch),
            (ua.DataValue(ua.Variant(100.0, ua.VariantType.Double),
                          StatusCode=ua.StatusCode(ua.StatusCodes.Bad)),
             ua.StatusCodes.BadWriteNotSupported),
        ]
        for value, code in cases:
            with pytest.raises(ua.UaStatusCodeError) as exc:
                await nodes[0].write_value(value)
            assert exc.value.code == code, value
        np.testing.assert_array_equal(await rig.client.read_setpoints(), good)

        # writes within the bounds are accepted; a round-off excursion is clipped at Step
        await nodes[0].write_value(dv(bounds["q_ch_kw"][1] * (1 + 1e-13)))
        m = await rig.client.step()
    assert rig.plant.t == 1 and m.t == 0
    expected = good.copy()
    expected[0] = bounds["q_ch_kw"][1]
    np.testing.assert_array_equal(rig.plant.calls[-1], expected)
    assert rig.client.setpoint_bounds == bounds == rig.server.setpoint_bounds


def test_check_setpoints(spec: PlantSpec) -> None:
    bounds = action_bounds(spec)
    lo = np.array([b[0] for b in bounds.values()])
    hi = np.array([b[1] for b in bounds.values()])
    np.testing.assert_array_equal(check_setpoints(lo, bounds), lo)
    np.testing.assert_array_equal(check_setpoints(hi, bounds), hi)
    np.testing.assert_array_equal(check_setpoints(hi + 1e-12, bounds), hi)  # round-off
    for i, a in enumerate(ACTIONS):
        for v in (lo[i] - 1e-3, hi[i] + 1e-3):
            u = 0.5 * (lo + hi)
            u[i] = v
            with pytest.raises(SetpointRangeError, match=a):
                check_setpoints(u, bounds)
    with pytest.raises(SetpointError, match="non-finite"):
        check_setpoints(np.full(len(ACTIONS), np.nan), bounds)
    with pytest.raises(SetpointError, match="shape"):
        check_setpoints(np.zeros(2), bounds)


async def test_server_without_initial_measurement(spec: PlantSpec) -> None:
    plant = FakePlant(spec)
    plant.reset()
    server = PlantOpcUaServer(plant, "opc.tcp://127.0.0.1:0/veritwin/", spec=spec)
    async with server:
        port = int(server.endpoint.rsplit(":", 1)[1].split("/")[0])
        assert port > 0  # port 0 binds a free port and the endpoint reports it
        async with OpcUaPlantClient(server.endpoint) as client:
            m = await client.read_measurement()
            assert m.t == -1 and np.isnan(m.p_grid_kw)
            assert set(m.quality.values()) == {"bad"} and len(m.quality) == len(tag_names(spec))
            # default setpoints are safe: no cooling, battery idle, machines off
            u0 = await client.read_setpoints()
            assert u0[ACTIONS.index("t_chws_c")] == spec.chillers.ref_t_chws_c
            assert np.count_nonzero(np.delete(u0, ACTIONS.index("t_chws_c"))) == 0
            m1 = await client.step()
            assert m1.t == 0 and m1.quality == {}


async def test_bad_flags_and_states_travel_as_nulls(rig: Rig, spec: PlantSpec) -> None:
    m = synth_measurement(spec, 3)
    m.chillers_on = (-1, *m.chillers_on[1:])  # NULL_VALUES of a bad int / str tag
    m.machine_state = (m.machine_state[0], "", m.machine_state[2])
    m.quality = {"chiller1_on": "bad", "state_m2": "bad", "units_m3": "suspect"}
    await rig.server.publish(m)
    back = await rig.client.read_measurement()
    assert back.quality == m.quality
    assert back.chillers_on[0] == -1 and back.machine_state[1] == ""
    assert_measurements_equal(back, m)


async def test_acquisition_chain_client_store_validate(rig: Rig, spec: PlantSpec) -> None:
    """M1 end to end: drive the plant through the client, log what it reports, validate it."""
    store = TelemetryStore()
    rng = np.random.default_rng(5)
    sent = []
    for k in range(16):
        u = np.array([250.0 + 10.0 * k, 7.0, float(rng.uniform(-100, 100)), 1.0, 0.0, 0.0])
        sent.append(u)
        await rig.client.write_setpoints(u)
        store.append(await rig.client.step())
    df = store.to_frame()
    assert df["t"].tolist() == list(range(16)) and rig.plant.t == 16
    np.testing.assert_array_equal(np.array(rig.plant.calls), np.array(sent))
    np.testing.assert_array_equal(df["applied_q_ch_kw"].to_numpy(), np.array(sent)[:, 0])
    assert (df.index[1:] - df.index[:-1] == pd.Timedelta(minutes=15)).all()
    clean, quality = validate(df, spec)
    assert (quality == "good").all(axis=None)
    pd.testing.assert_frame_equal(clean, df, check_freq=False)
