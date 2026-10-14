"""Tests for veritwin.data.telemetry: tag layout, record <-> Measurement, TelemetryStore."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.data.synth import assert_measurements_equal, synth_day, synth_measurement
from veritwin.data.telemetry import (
    META_KEYS,
    NULL_VALUES,
    SETPOINT_PREFIX,
    TelemetryStore,
    is_setpoint_tag,
    measurement_to_record,
    record_tag_specs,
    record_to_measurement,
    setpoint_tag,
    tag_names,
    tag_specs,
)
from veritwin.schema import ACTIONS, D_U, MACHINE_IDS
from veritwin.spec import PlantSpec


def test_tag_layout_follows_spec_and_schema(spec: PlantSpec) -> None:
    names = tag_names(spec)
    assert len(names) == len(set(names))
    n_ch, n_nodes = spec.chillers.count, spec.storage.nodes
    # applied setpoints + 18 scalar fields + 2 per chiller + tank layers + 3 per machine
    assert len(names) == D_U + 18 + 2 * n_ch + n_nodes + 3 * len(MACHINE_IDS)
    for a in ACTIONS:
        assert f"applied_{a}" in names
    for i in range(1, n_ch + 1):
        assert f"p_chiller{i}_kw" in names and f"chiller{i}_on" in names
    assert "tes_node01_c" in names and f"tes_node{n_nodes:02d}_c" in names
    assert names.index("tes_node01_c") < names.index("tes_node02_c")
    for mid in MACHINE_IDS:
        assert {f"p_{mid}_kw", f"units_{mid}", f"state_{mid}"} <= set(names)
    assert not set(META_KEYS) & set(names)
    units = {s.name: s.unit for s in tag_specs(spec)}
    assert units["p_grid_kw"] == "kW" and units["q_tes_kw"] == "kW_th"
    assert units["tes_node03_c"] == "degC" and units["tes_soc"] == "fraction"
    assert units["applied_q_ch_kw"] == "kW_th" and units["applied_run_m2"] == "fraction"


def test_record_round_trip_is_exact(spec: PlantSpec) -> None:
    m = synth_measurement(spec, 37, np.random.default_rng(1))
    m.quality = {"tes_soc": "suspect", "p_grid_kw": "bad"}
    rec = measurement_to_record(m)

    assert set(rec) == {*META_KEYS, *tag_names(spec)}
    assert rec["t"] == 37 and rec["timestamp"] == m.timestamp
    assert rec["p_chiller1_kw"] == m.p_chillers_kw[0]
    assert rec["tes_node01_c"] == m.tes_node_temps_c[0]  # top layer first
    assert rec["applied_t_chws_c"] == m.applied[ACTIONS.index("t_chws_c")]
    assert rec["units_m2"] == m.units_produced[1] and rec["state_m3"] == m.machine_state[2]
    # plain Python scalars, so records serialise and fault injectors can do arithmetic
    for tag in tag_names(spec):
        assert type(rec[tag]) in (float, int, str), tag
    assert type(rec["chiller1_on"]) is int and type(rec["state_m1"]) is str

    back = record_to_measurement(rec, m.quality)
    assert_measurements_equal(back, m)
    assert back.quality == m.quality
    # the record is a copy: editing it does not touch the measurement
    rec["p_grid_kw"] = -1.0
    assert m.p_grid_kw != -1.0


def test_record_round_trip_with_other_plant_sizes(spec: PlantSpec) -> None:
    m = synth_measurement(spec, 5)
    m.p_chillers_kw = (10.0, 20.0, 30.0)
    m.chillers_on = (1, 1, 0)
    m.tes_node_temps_c = tuple(float(x) for x in np.linspace(6, 14, 12))
    rec = measurement_to_record(m)
    assert "p_chiller3_kw" in rec and "tes_node12_c" in rec
    layout = record_tag_specs(rec)
    assert sum(s.field == "chillers_on" for s in layout) == 3
    assert_measurements_equal(record_to_measurement(rec), m)


def test_record_to_measurement_accepts_series_and_rejects_incomplete(spec: PlantSpec) -> None:
    m = synth_measurement(spec, 0)
    rec = measurement_to_record(m)
    assert_measurements_equal(record_to_measurement(pd.Series(rec, dtype=object)), m)

    with pytest.raises(KeyError, match="p_aux_kw"):
        record_to_measurement({k: v for k, v in rec.items() if k != "p_aux_kw"})
    with pytest.raises(ValueError, match="chiller1_on"):
        record_to_measurement({**rec, "chiller1_on": float("nan")})
    with pytest.raises(ValueError, match="quality"):
        record_to_measurement(rec, {"p_grid_kw": "excellent"})


def test_store_frame_layout(spec: PlantSpec) -> None:
    ms = synth_day(spec, seed=3, n=8)
    store = TelemetryStore()
    assert len(store) == 0 and store.to_frame().empty
    store.extend(ms)
    df = store.to_frame()
    assert len(store) == 8
    assert list(df.columns) == ["t", *tag_names(spec)]
    assert isinstance(df.index, pd.DatetimeIndex) and df.index.name == "timestamp"
    assert str(df.index.tz) == spec.site.timezone
    assert df["t"].tolist() == list(range(8))
    assert df["chiller1_on"].dtype == np.int64 and df["p_grid_kw"].dtype == np.float64
    assert df["p_grid_kw"].iloc[3] == ms[3].p_grid_kw
    assert df["state_m2"].iloc[0] == ms[0].machine_state[1]


def test_store_parquet_round_trip(spec: PlantSpec, tmp_path: Path) -> None:
    ms = synth_day(spec, seed=4, n=12)
    ms[2].quality = {"tes_soc": "suspect"}
    ms[5].quality = {"p_grid_kw": "bad", "t_out_c": "good"}
    store = TelemetryStore()
    store.extend(ms)
    path = store.save(tmp_path / "telemetry" / "day.parquet")
    assert path.exists()

    loaded = TelemetryStore.load(path)
    pd.testing.assert_frame_equal(loaded.to_frame(), store.to_frame(), check_dtype=False)
    for a, b in zip(loaded.measurements(), ms, strict=True):
        assert_measurements_equal(a, b)
        assert a.quality == b.quality
    q = loaded.quality_frame()
    assert set(q.columns) == {"tes_soc", "p_grid_kw", "t_out_c"}
    assert q["p_grid_kw"].iloc[5] == "bad" and q["tes_soc"].iloc[0] is None


def test_store_rejects_layout_change(spec: PlantSpec) -> None:
    store = TelemetryStore()
    store.append(synth_measurement(spec, 0))
    other = synth_measurement(spec, 1)
    other.tes_node_temps_c = other.tes_node_temps_c[:-1]
    with pytest.raises(ValueError, match="layout"):
        store.append(other)


def test_setpoint_echo_and_sensor_suffix_conventions(spec: PlantSpec) -> None:
    """Amendment 5: setpoint echoes (and only they) start with ``applied_``; the sensor-noise
    classes of the fault injector are chosen by the suffixes ``_c``, ``_kw`` and ``soc``."""
    specs = tag_specs(spec)
    echoes = {s.name for s in specs if is_setpoint_tag(s.name)}
    assert SETPOINT_PREFIX == "applied_"
    assert echoes == {setpoint_tag(a) for a in ACTIONS} == {f"applied_{a}" for a in ACTIONS}
    assert all(s.field == "applied" for s in specs if s.name in echoes)
    assert all(s.field != "applied" for s in specs if s.name not in echoes)
    assert [s.index for s in specs if s.name in echoes] == list(range(D_U))
    with pytest.raises(KeyError):
        setpoint_tag("p_grid_kw")

    sensors = [s for s in specs if s.name not in echoes]
    for s in sensors:
        is_temp = s.unit == "degC"
        is_power = s.unit in ("kW", "kW_th")
        is_soc = s.field in ("tes_soc", "bat_soc")
        assert s.name.endswith("_c") == is_temp, s.name
        assert s.name.endswith("_kw") == is_power, s.name
        assert s.name.endswith("soc") == is_soc, s.name
    no_noise = {s.name for s in sensors if not s.name.endswith(("_c", "_kw", "soc"))}
    assert {"rh_pct", "ghi_wm2", "chiller1_on", "units_m1", "state_m3"} <= no_noise


def test_bad_integer_and_string_tags_may_be_null(spec: PlantSpec) -> None:
    rec = measurement_to_record(synth_measurement(spec, 12))
    rec.update(chiller2_on=float("nan"), state_m2=None, state_m3=pd.NA, tes_soc=float("nan"))
    quality = {"chiller2_on": "bad", "state_m2": "bad", "state_m3": "bad", "tes_soc": "bad"}
    m = record_to_measurement(rec, quality)
    assert m.chillers_on[1] == NULL_VALUES["int"] == -1 and type(m.chillers_on[1]) is int
    assert m.machine_state[1:] == ("", "") and NULL_VALUES["str"] == ""
    assert np.isnan(m.tes_soc) and m.quality == quality
    # without a "bad" quality a missing flag or state is still an error
    with pytest.raises(ValueError, match="state_m2"):
        record_to_measurement(rec, {**quality, "state_m2": "suspect"})
    # null values survive the store and its parquet round trip
    store = TelemetryStore()
    store.append(m)
    back = TelemetryStore.from_frame(store.to_frame(), store.quality_frame()).measurements()[0]
    assert_measurements_equal(back, m)
