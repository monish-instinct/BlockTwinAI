"""Tests for veritwin.data.validation: grid alignment, range / rate / stuck checks, gap filling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.data.synth import synth_day, synth_measurement
from veritwin.data.telemetry import TelemetryStore, tag_names
from veritwin.data.validation import (
    BAD,
    GOOD,
    MAX_FILL_STEPS,
    SUSPECT,
    ValidationResult,
    align_to_grid,
    quality_counts,
    tag_rules,
    validate,
    validate_detailed,
)
from veritwin.spec import PlantSpec


def day_frame(spec: PlantSpec, seed: int | None = 0, n: int | None = None) -> pd.DataFrame:
    store = TelemetryStore()
    store.extend(synth_day(spec, seed, n))
    return store.to_frame()


def reasons_at(res: ValidationResult, tag: str, i: int) -> set[str]:
    return set(filter(None, res.reasons[tag].iloc[i].split(",")))


# ---- grid alignment -----------------------------------------------------------------------------
def test_align_snaps_jitter_and_flags_gaps_and_duplicates(spec: PlantSpec) -> None:
    step = spec.time.step_minutes
    df = day_frame(spec, n=12)
    grid = df.index
    rng = np.random.default_rng(0)
    jitter = pd.to_timedelta(rng.uniform(-100, 100, len(df)), unit="s")
    raw = df.copy()
    raw.index = grid + jitter
    raw = raw.drop(raw.index[[4, 5]])  # two missing samples
    extra = raw.iloc[[6]].copy()  # a re-sent sample 3 min after row 6's grid point
    extra.index = pd.DatetimeIndex([grid[8] + pd.Timedelta(minutes=3)])
    extra["p_grid_kw"] = -123.0
    raw = pd.concat([raw, extra]).sample(frac=1.0, random_state=1)  # shuffled order

    aligned, flags = align_to_grid(raw, step)
    assert aligned.index.equals(grid) and aligned.index.name == "timestamp"
    assert flags["gap"].tolist() == [i in (4, 5) for i in range(12)]
    assert aligned.iloc[[4, 5]].isna().all(axis=None)
    assert flags["duplicate"].tolist() == [i == 8 for i in range(12)]
    assert flags["n_samples"].iloc[8] == 2
    # the sample closest to the grid point is kept
    assert aligned["p_grid_kw"].iloc[8] == df["p_grid_kw"].iloc[8]
    assert np.abs(flags["offset_s"].dropna()).max() <= 100.0
    assert flags["offset_s"].iloc[[4, 5]].isna().all()
    keep = [i for i in range(12) if i not in (4, 5)]
    np.testing.assert_array_equal(aligned["t_out_c"].to_numpy()[keep],
                                  df["t_out_c"].to_numpy()[keep])


def test_align_with_explicit_window_rounds_in_local_time(spec: PlantSpec) -> None:
    df = day_frame(spec, n=4)
    start = df.index[0] - pd.Timedelta(minutes=30)
    end = df.index[-1] + pd.Timedelta(minutes=17)  # rounds to +15 min
    aligned, flags = align_to_grid(df, 15, start=start, end=end)
    assert len(aligned) == 4 + 2 + 1
    assert flags["gap"].tolist() == [True, True, False, False, False, False, True]
    hourly, _ = align_to_grid(df, 60)
    # Asia/Kolkata is UTC+05:30: hourly grid points are full local hours, not full UTC hours
    assert all(ts.minute == 0 for ts in hourly.index)


# ---- clean data ---------------------------------------------------------------------------------
def test_clean_day_is_all_good(spec: PlantSpec) -> None:
    df = day_frame(spec)
    clean, quality = validate(df, spec)
    assert (quality == GOOD).all(axis=None)
    assert list(quality.columns) == list(tag_names(spec))
    pd.testing.assert_frame_equal(clean, df, check_freq=False)


def test_noise_free_constant_signals_are_not_stuck(spec: PlantSpec) -> None:
    df = day_frame(spec, seed=None)  # no sensor noise: t_chws_c is exactly constant all day
    assert df["t_chws_c"].nunique() == 1
    _, quality = validate(df, spec)
    assert (quality == GOOD).all(axis=None)


def test_rules_are_physically_ordered(spec: PlantSpec) -> None:
    rules = tag_rules(spec)
    assert set(rules) == set(tag_names(spec))
    for tag, r in rules.items():
        if r.lo is not None and r.hi is not None:
            assert r.lo < r.hi, tag
    assert -0.1 < rules["tes_soc"].lo < 0.0
    assert 1.0 < rules["tes_soc"].hi < 1.1
    assert rules["p_grid_kw"].lo <= 0.0  # no export: only a small meter tolerance below zero
    assert rules["p_grid_kw"].lo > -10.0
    assert rules["q_tes_kw"].lo < 0.0 < rules["q_tes_kw"].hi
    # a full-power tank step changes the SOC by much less than the rate limit allows
    assert rules["tes_soc"].max_rise > spec.storage.max_discharge_kw_th * spec.time.dt_h / (
        spec.storage.capacity_kwh_th)
    assert rules["units_m1"].counter and rules["units_m1"].max_fall is None


# ---- range checks -------------------------------------------------------------------------------
def test_range_violations_are_rejected_and_filled(spec: PlantSpec) -> None:
    df = day_frame(spec)
    raw = df.copy()
    raw.loc[raw.index[10], "p_grid_kw"] = -400.0  # sign flip: export is not allowed
    raw.loc[raw.index[20], "t_chws_c"] = -999.0  # sentinel
    raw.loc[raw.index[30], "tes_soc"] = 1.5  # impossible state of charge
    raw.loc[raw.index[40], "tes_node05_c"] = np.inf
    raw.loc[raw.index[50], "chiller2_on"] = 2  # not a 0/1 flag
    raw["state_m3"] = raw["state_m3"].astype(object)
    raw.loc[raw.index[60], "state_m3"] = "exploded"
    raw.loc[raw.index[70], "rh_pct"] = 140.0

    res = validate_detailed(raw, spec)
    for tag, i in [("p_grid_kw", 10), ("t_chws_c", 20), ("tes_soc", 30),
                   ("tes_node05_c", 40), ("chiller2_on", 50), ("state_m3", 60),
                   ("rh_pct", 70)]:
        assert {"range", "filled"} <= reasons_at(res, tag, i), tag
        assert res.quality[tag].iloc[i] == SUSPECT, tag  # rejected, then reconstructed
        assert res.quality[tag].iloc[i - 1] == GOOD and res.quality[tag].iloc[i + 1] == GOOD
    # single bad samples are replaced by interpolation from the neighbours
    exp = 0.5 * (df["tes_soc"].iloc[29] + df["tes_soc"].iloc[31])
    assert res.clean["tes_soc"].iloc[30] == pytest.approx(exp)
    assert np.isfinite(res.clean["tes_node05_c"]).all()
    assert res.clean["chiller2_on"].iloc[50] == df["chiller2_on"].iloc[49]  # zero-order hold
    assert res.clean["state_m3"].iloc[60] == df["state_m3"].iloc[59]
    # nothing else was touched
    others = res.quality.drop(columns=["p_grid_kw", "t_chws_c", "tes_soc", "tes_node05_c",
                                       "chiller2_on", "state_m3", "rh_pct"])
    assert (others == GOOD).all(axis=None)


def test_unrecoverable_values_are_bad(spec: PlantSpec) -> None:
    df = day_frame(spec)
    raw = df.copy()
    raw.loc[raw.index[0], "p_bat_kw"] = 10 * spec.battery.p_max_kw  # first sample: no left side
    raw.loc[raw.index[30:30 + MAX_FILL_STEPS + 1], "t_out_c"] = 99.0  # too long to fill
    clean, quality = validate(raw, spec)
    assert quality["p_bat_kw"].iloc[0] == BAD and np.isnan(clean["p_bat_kw"].iloc[0])
    run = slice(30, 30 + MAX_FILL_STEPS + 1)
    assert (quality["t_out_c"].iloc[run] == BAD).all()
    assert clean["t_out_c"].iloc[run].isna().all()
    assert quality["t_out_c"].iloc[29] == GOOD


# ---- rate of change -----------------------------------------------------------------------------
def test_rate_of_change_spike_and_step(spec: PlantSpec) -> None:
    df = day_frame(spec)
    raw = df.copy()
    raw.loc[raw.index[70], "tes_soc"] += 0.4  # in range, but the tank cannot move that fast
    raw.loc[raw.index[60]:, "t_out_c"] += 10.0  # sustained 10 K jump (sensor swap / recal)
    res = validate_detailed(raw, spec)

    assert raw["tes_soc"].iloc[70] < 0.8
    assert reasons_at(res, "tes_soc", 70) == {"rate"}
    assert res.quality["tes_soc"].iloc[70] == SUSPECT
    assert res.clean["tes_soc"].iloc[70] == raw["tes_soc"].iloc[70]  # kept, only flagged
    assert (res.quality["tes_soc"].drop(res.quality.index[70]) == GOOD).all()

    # a level change is flagged once, then accepted as the new level
    assert res.quality["t_out_c"].iloc[60] == SUSPECT and "rate" in reasons_at(res, "t_out_c", 60)
    assert (res.quality["t_out_c"].iloc[61:] == GOOD).all()
    assert (res.quality["t_out_c"].iloc[:60] == GOOD).all()


def test_power_steps_are_not_rate_violations(spec: PlantSpec) -> None:
    df = day_frame(spec)
    raw = df.copy()
    raw.loc[raw.index[50], "p_m3_kw"] = spec.machines[2].p_idle_kw  # machine trips for a step
    _, quality = validate(raw, spec)
    assert quality["p_m3_kw"].iloc[50] == GOOD


def test_counter_reset_at_midnight_is_accepted_but_decrease_is_not(spec: PlantSpec) -> None:
    two_days = pd.concat([day_frame(spec, seed=1), day_frame(spec, seed=2)])
    two_days.index = two_days.index[:96].append(two_days.index[:96] + pd.Timedelta(days=1))
    res = validate_detailed(two_days, spec)
    assert (res.quality["units_m1"] == GOOD).all()  # reset 00:00 -> new day accepted

    raw = two_days.copy()
    raw.loc[raw.index[50], "units_m1"] -= 100.0  # counter goes backwards mid-day
    res = validate_detailed(raw, spec)
    assert "rate" in reasons_at(res, "units_m1", 50)
    assert res.quality["units_m1"].iloc[50] == SUSPECT


# ---- stuck sensors ------------------------------------------------------------------------------
def test_stuck_sensor_detection(spec: PlantSpec) -> None:
    df = day_frame(spec)
    raw = df.copy()
    raw.loc[raw.index[20:28], "tes_node03_c"] = raw["tes_node03_c"].iloc[20]  # 8 equal samples
    raw.loc[raw.index[50:54], "t_chwr_c"] = raw["t_chwr_c"].iloc[50]  # 4 equal samples
    raw.loc[raw.index[70:73], "p_grid_kw"] = raw["p_grid_kw"].iloc[70]  # 3: below threshold
    res = validate_detailed(raw, spec)

    q = res.quality["tes_node03_c"]
    assert q.iloc[20] == GOOD  # last genuine reading before the sensor froze
    assert (q.iloc[21:28] == BAD).all()  # 7 repeats: too long to reconstruct
    assert res.clean["tes_node03_c"].iloc[21:28].isna().all()
    assert all("stuck" in reasons_at(res, "tes_node03_c", i) for i in range(21, 28))
    assert q.iloc[28] == GOOD

    q = res.quality["t_chwr_c"]
    assert (q.iloc[51:54] == SUSPECT).all()  # 3 repeats: interpolated
    assert all({"stuck", "filled"} <= reasons_at(res, "t_chwr_c", i) for i in range(51, 54))
    assert res.clean["t_chwr_c"].iloc[52] != raw["t_chwr_c"].iloc[52]

    assert (res.quality["p_grid_kw"] == GOOD).all()


STUCK_TAGS = ("tes_soc", "p_grid_kw", "t_chwr_c", "tes_node05_c", "bat_soc")


@pytest.mark.parametrize("start", [20, 40, 48, 60])
@pytest.mark.parametrize("tag", STUCK_TAGS)
def test_open_ended_stuck_fault_is_flagged_however_long(
    spec: PlantSpec, tag: str, start: int
) -> None:
    """A sensor_stuck fault with end_step=None holds one value to the end of the day; the run
    covers up to 79 % of the frame and must not switch its own detection off."""
    df = day_frame(spec)
    raw = df.copy()
    raw.loc[raw.index[start:], tag] = raw[tag].iloc[start]
    res = validate_detailed(raw, spec)
    q = res.quality[tag]
    assert (q.iloc[: start + 1] == GOOD).all()  # up to and including the last genuine reading
    assert (q.iloc[start + 1 :] == BAD).all()
    assert res.clean[tag].iloc[start + 1 :].isna().all()
    assert all("stuck" in reasons_at(res, tag, i) for i in range(start + 1, len(df)))
    others = res.quality.drop(columns=[tag])
    assert (others == GOOD).all(axis=None)


def test_pv_meter_stuck_through_the_night_is_flagged(spec: PlantSpec) -> None:
    df = day_frame(spec)
    start = 51  # 13:00, PV near its daily peak
    assert df["p_pv_kw"].iloc[start] > 100.0
    raw = df.copy()
    raw.loc[raw.index[start:], "p_pv_kw"] = raw["p_pv_kw"].iloc[start]
    res = validate_detailed(raw, spec)
    assert (res.quality["p_pv_kw"].iloc[start + 1 :] == BAD).all()  # also "PV at midnight"
    assert (res.quality["p_pv_kw"].iloc[: start + 1] == GOOD).all()


def test_stuck_sensor_stays_bad_as_the_online_window_grows(spec: PlantSpec) -> None:
    """Online use: validate the day so far after every step; once the stuck run is long enough
    to be flagged, the newest sample must stay bad however long the run becomes."""
    df = day_frame(spec)
    stuck_from = 10
    for k in range(stuck_from + 1, len(df)):
        raw = df.iloc[: k + 1].copy()
        raw.loc[raw.index[stuck_from:], "tes_soc"] = raw["tes_soc"].iloc[stuck_from]
        res = validate_detailed(raw, spec, hold_last=True)
        newest = res.quality["tes_soc"].iloc[-1]
        run = k - stuck_from + 1  # samples with the stuck value
        if run < 4:  # shorter than STUCK_MIN_STEPS: indistinguishable from a pause
            assert newest == GOOD, k
        elif run - 1 <= MAX_FILL_STEPS:  # held at the last genuine reading, flagged suspect
            assert newest == SUSPECT and {"stuck", "held"} <= reasons_at(res, "tes_soc", -1), k
            assert res.clean["tes_soc"].iloc[-1] == df["tes_soc"].iloc[stuck_from]
        else:
            assert newest == BAD and "stuck" in reasons_at(res, "tes_soc", -1), k
            assert np.isnan(res.clean["tes_soc"].iloc[-1]), k


def test_stuck_from_window_start_needs_sensor_noise_or_history(spec: PlantSpec) -> None:
    """A sensor frozen from the second sample leaves no moving evidence in the window: without
    more information nothing is flagged. Declaring the source noisy (the emulator adds noise
    to every temperature, power and SOC tag), or validating with earlier data, catches it."""
    df = day_frame(spec)
    raw = df.copy()
    raw.loc[raw.index[1:], "t_chwr_c"] = raw["t_chwr_c"].iloc[1]
    assert (validate(raw, spec)[1]["t_chwr_c"] == GOOD).all()  # no evidence, no flag
    _, q = validate(raw, spec, sensor_noise=True)
    assert q["t_chwr_c"].iloc[1] == GOOD and (q["t_chwr_c"].iloc[2:] == BAD).all()
    assert (q.drop(columns=["t_chwr_c"]) == GOOD).all(axis=None)
    # with the previous day in the window the frozen day is caught without the flag
    prev = day_frame(spec, seed=3)
    prev.index = prev.index - pd.Timedelta(days=1)
    _, q2 = validate(pd.concat([prev, raw]), spec)
    assert (q2["t_chwr_c"].iloc[96 + 2 :] == BAD).all()


def test_sensor_noise_mode_checks_command_tracking_tags(spec: PlantSpec) -> None:
    rules = tag_rules(spec, sensor_noise=True)
    for tag in ("t_chws_c", "q_ch_kw", "p_bat_kw", "p_aux_kw", "p_m1_kw", "tes_soc", "t_out_c"):
        assert rules[tag].stuck_check and rules[tag].always_moves, tag
    for tag in ("applied_q_ch_kw", "units_m1", "chiller1_on", "state_m1", "rh_pct", "ghi_wm2"):
        assert not rules[tag].always_moves, tag
    assert not tag_rules(spec)["t_chws_c"].stuck_check
    # noisy clean days raise no false alarm in this mode
    for seed in range(4):
        _, q = validate(day_frame(spec, seed=seed), spec, sensor_noise=True)
        assert (q == GOOD).all(axis=None), seed
    # a frozen supply-temperature sensor is caught; in the default mode it is not checked
    raw = day_frame(spec)
    raw.loc[raw.index[30:50], "t_chws_c"] = raw["t_chws_c"].iloc[30]
    _, q = validate(raw, spec, sensor_noise=True)
    assert (q["t_chws_c"].iloc[31:50] == BAD).all() and q["t_chws_c"].iloc[50] == GOOD
    assert (validate(raw, spec)[1]["t_chws_c"] == GOOD).all()


def test_rest_values_are_not_stuck(spec: PlantSpec) -> None:
    df = day_frame(spec)
    assert (df["ghi_wm2"] == 0.0).sum() > 40  # night
    assert (df["p_chiller2_kw"] == 0.0).sum() > 10  # second chiller off
    raw = df.copy()
    raw.loc[raw.index[30:40], "tes_soc"] = 1.0  # tank full: SOC pinned at its limit
    _, quality = validate(raw, spec)
    for tag in ("ghi_wm2", "p_chiller2_kw", "q_unmet_kw", "p_pv_curtailed_kw"):
        assert (quality[tag] == GOOD).all(), tag
    assert (quality["tes_soc"].iloc[31:40] == GOOD).all()


def test_held_commands_and_hourly_weather_are_not_stuck(spec: PlantSpec) -> None:
    df = day_frame(spec)
    raw = df.copy()
    # signals that follow a held command or a discrete state may be flat for hours
    raw.loc[raw.index[0:32], "q_ch_kw"] = 500.0  # night charging at a fixed command
    raw.loc[raw.index[0:32], "p_bat_kw"] = spec.battery.p_max_kw
    raw.loc[raw.index[0:32], "p_aux_kw"] = 2 * spec.chillers.aux_kw_per_chiller_on
    full = spec.battery.soc_max  # battery charged to its limit, held, then discharged
    soc = raw["bat_soc"].to_numpy().copy()
    soc[32:40] = np.linspace(soc[31], full, 9)[1:]
    soc[40:60] = full
    soc[60:68] = np.linspace(full, soc[68], 9)[:-1]
    raw["bat_soc"] = soc
    # hourly, integer RH interpolated to 15 min: two equal hours give a flat run of 9 samples
    raw.loc[raw.index[10:19], "rh_pct"] = 81.0
    res = validate_detailed(raw, spec)
    for tag in ("q_ch_kw", "p_bat_kw", "p_aux_kw", "bat_soc", "rh_pct"):
        assert (res.quality[tag] == GOOD).all(), tag

    # ... but a weather sensor frozen for more than three hours is stuck
    raw.loc[raw.index[10:30], "rh_pct"] = 81.0
    res = validate_detailed(raw, spec)
    assert (res.quality["rh_pct"].iloc[11:30] == BAD).all()
    assert "stuck" in reasons_at(res, "rh_pct", 20)


# ---- gaps, duplicates, consistency, source quality ----------------------------------------------
def test_gaps_are_interpolated_and_flagged_suspect(spec: PlantSpec) -> None:
    df = day_frame(spec)
    raw = df.drop(df.index[[10, 11, 12]])  # 45 min gap
    raw = raw.drop(df.index[60:60 + MAX_FILL_STEPS + 2])  # 1.5 h gap: not filled
    res = validate_detailed(raw, spec)
    clean, quality = res.clean, res.quality

    pd.testing.assert_index_equal(clean.index, df.index, check_names=False)
    assert res.flags["gap"].sum() == 3 + MAX_FILL_STEPS + 2
    assert (quality.iloc[10:13] == SUSPECT).all(axis=None)
    assert all({"gap", "filled"} <= reasons_at(res, "p_grid_kw", i) for i in (10, 11, 12))
    # time-linear interpolation between the neighbouring samples
    a, b = df["tes_soc"].iloc[9], df["tes_soc"].iloc[13]
    np.testing.assert_allclose(clean["tes_soc"].iloc[10:13], a + (b - a) * np.array([1, 2, 3]) / 4)
    # discrete tags are held, the step counter continues
    assert (clean["state_m1"].iloc[10:13] == df["state_m1"].iloc[9]).all()
    assert clean["t"].tolist() == list(range(96)) and clean["t"].dtype == np.int64

    long_gap = slice(60, 60 + MAX_FILL_STEPS + 2)
    assert (quality.iloc[long_gap] == BAD).all(axis=None)
    assert clean["p_grid_kw"].iloc[long_gap].isna().all()
    counts = quality_counts(quality)
    assert counts.loc["p_grid_kw", BAD] == MAX_FILL_STEPS + 2
    assert counts.loc["p_grid_kw", SUSPECT] == 3


def test_duplicate_rows_are_suspect(spec: PlantSpec) -> None:
    df = day_frame(spec, n=20)
    dup = df.iloc[[7]].copy()
    dup.index = dup.index + pd.Timedelta(seconds=40)
    res = validate_detailed(pd.concat([df, dup]), spec)
    assert res.flags["duplicate"].sum() == 1
    assert (res.quality.iloc[7] == SUSPECT).all()
    assert "duplicate" in reasons_at(res, "p_grid_kw", 7)
    assert (res.quality.drop(res.quality.index[7]) == GOOD).all(axis=None)


def test_wet_bulb_above_dry_bulb_is_suspect(spec: PlantSpec) -> None:
    df = day_frame(spec)
    raw = df.copy()
    raw.loc[raw.index[33], "t_wb_c"] = raw["t_out_c"].iloc[33] + 3.0
    res = validate_detailed(raw, spec)
    assert "consistency" in reasons_at(res, "t_wb_c", 33)
    assert res.quality["t_wb_c"].iloc[33] == SUSPECT
    assert res.quality["t_out_c"].iloc[33] == SUSPECT


def test_source_quality_columns_are_honoured(spec: PlantSpec) -> None:
    df = day_frame(spec, n=60)
    raw = df.copy()
    raw["quality/p_pv_kw"] = pd.Series([None] * 60, index=raw.index, dtype=object)
    raw.loc[raw.index[44], "quality/p_pv_kw"] = "bad"  # late morning, PV well above zero
    raw.loc[raw.index[46], "quality/p_pv_kw"] = "suspect"
    clean, quality = validate(raw, spec)
    assert "quality/p_pv_kw" not in clean.columns
    assert quality["p_pv_kw"].iloc[44] == SUSPECT  # rejected and reconstructed
    assert clean["p_pv_kw"].iloc[44] != raw["p_pv_kw"].iloc[44]
    assert quality["p_pv_kw"].iloc[46] == SUSPECT
    assert clean["p_pv_kw"].iloc[46] == raw["p_pv_kw"].iloc[46]


def test_validated_frame_round_trips_to_measurements(spec: PlantSpec) -> None:
    df = day_frame(spec, n=24)
    raw = df.drop(df.index[5])
    clean, quality = validate(raw, spec)
    store = TelemetryStore.from_frame(clean, quality)
    ms = store.measurements()
    assert len(ms) == 24
    assert ms[5].t == 5 and ms[5].quality["tes_soc"] == SUSPECT
    assert ms[4].quality["tes_soc"] == GOOD


# ---- online use and multi-day logs --------------------------------------------------------------
def test_newest_sample_is_bad_unless_held(spec: PlantSpec) -> None:
    df = day_frame(spec, n=40)
    raw = df.copy()
    raw.loc[raw.index[-1], "tes_soc"] = 7.0  # impossible
    raw.loc[raw.index[-1], "chiller1_on"] = 3  # not a flag
    raw["state_m2"] = raw["state_m2"].astype(object)
    raw.loc[raw.index[-2:], "state_m2"] = "??"  # two invalid states at the end
    raw.loc[raw.index[-1], "p_grid_kw"] = np.nan  # value missing in the newest row

    # batch mode: no right neighbour to interpolate from, so the values are bad
    clean, quality = validate(raw, spec)
    for tag in ("tes_soc", "chiller1_on", "state_m2", "p_grid_kw"):
        assert quality[tag].iloc[-1] == BAD, tag
    assert np.isnan(clean["tes_soc"].iloc[-1])
    # ... and still convert to a Measurement (null values for the bad flag and state)
    m = TelemetryStore.from_frame(clean, quality).measurements()[-1]
    assert m.chillers_on[0] == -1 and m.machine_state[1] == "" and np.isnan(m.tes_soc)
    assert m.quality["chiller1_on"] == BAD and m.quality["p_aux_kw"] == GOOD

    # online mode: the last valid value is held (suspect) for up to max_fill_steps
    res = validate_detailed(raw, spec, hold_last=True)
    for tag in ("tes_soc", "chiller1_on", "p_grid_kw"):
        assert res.quality[tag].iloc[-1] == SUSPECT and "held" in reasons_at(res, tag, -1)
        assert res.clean[tag].iloc[-1] == df[tag].iloc[-2], tag
    assert (res.quality["state_m2"].iloc[-2:] == SUSPECT).all()
    assert (res.clean["state_m2"].iloc[-2:] == df["state_m2"].iloc[-3]).all()
    assert res.clean["chiller1_on"].dtype == np.int64
    assert (res.quality.iloc[:-2] == GOOD).all(axis=None)
    # a trailing run longer than max_fill_steps is not held
    raw2 = df.copy()
    raw2.loc[raw2.index[-(MAX_FILL_STEPS + 1):], "tes_soc"] = 7.0
    _, q2 = validate(raw2, spec, hold_last=True)
    assert (q2["tes_soc"].iloc[-(MAX_FILL_STEPS + 1):] == BAD).all()


def test_step_index_of_gap_rows_wraps_at_midnight(spec: PlantSpec) -> None:
    a = day_frame(spec, seed=1)
    b = day_frame(spec, seed=2)
    b.index = b.index + pd.Timedelta(days=1)
    two = pd.concat([a, b]).drop(a.index[[94, 95]]).drop(b.index[[0, 1]])
    clean, _ = validate(two, spec)
    assert clean["t"].tolist() == [*range(96), *range(96)]
    # a frame that starts with a gap counts back from the first sample, across midnight too
    clean, quality = validate(b.iloc[5:], spec, start=b.index[0] - pd.Timedelta(minutes=30))
    assert clean["t"].iloc[:8].tolist() == [94, -1, 0, 1, 2, 3, 4, 5]
    assert (quality.iloc[:7] == BAD).all(axis=None)


def test_reset_echo_at_midnight_is_not_a_duplicate(spec: PlantSpec) -> None:
    day0 = synth_day(spec, seed=1)
    day1_start = day0[-1].timestamp  # 24:00 = next day's 00:00
    reset = synth_measurement(spec, -1, np.random.default_rng(9), day=day1_start)
    day1 = [synth_measurement(spec, t, np.random.default_rng(10 + t), day=day1_start)
            for t in range(8)]
    assert reset.timestamp == day0[-1].timestamp
    store = TelemetryStore()
    store.extend([*day0, reset, *day1])
    res = validate_detailed(store.to_frame(), spec)
    assert not res.flags["duplicate"].any()
    assert len(res.clean) == 96 + 8
    assert res.clean["t"].tolist() == [*range(96), *range(8)]  # the step sample is kept
    assert (res.quality == GOOD).all(axis=None)
    # a genuine duplicate of a step sample is still flagged
    raw = pd.concat([store.to_frame(), store.to_frame().iloc[[100]]])
    assert validate_detailed(raw, spec).flags["duplicate"].sum() == 1


# ---- noise-free sources and readings stuck at a rest value -------------------------------------
def test_rest_values_follow_the_noise_model(spec: PlantSpec) -> None:
    st = spec.storage
    free, noisy = tag_rules(spec), tag_rules(spec, sensor_noise=True)
    for tag in ("t_chwr_c", "tes_node01_c"):
        assert {st.t_discharged_c, st.t_charged_c} <= set(free[tag].rest_values), tag
        assert noisy[tag].rest_values == (), tag  # additive noise: no temperature repeats
    assert spec.battery.soc_max in free["bat_soc"].rest_values
    assert set(noisy["bat_soc"].rest_values) == {0.0, 1.0}  # clipped SOC noise keeps the ends
    assert noisy["q_tes_kw"].rest_values == (0.0,)  # multiplicative noise keeps only zero
    assert free["q_load_kw"].flat_with and not noisy["q_load_kw"].flat_with


def test_frozen_bat_soc_at_its_limit_is_caught_with_sensor_noise(spec: PlantSpec) -> None:
    raw = day_frame(spec)
    raw.loc[raw.index[40:60], "bat_soc"] = spec.battery.soc_max
    res = validate_detailed(raw, spec)  # noise-free: a plausible rest (the jumps are "rate")
    assert not res.reasons["bat_soc"].str.contains("stuck").any()
    res = validate_detailed(raw, spec, sensor_noise=True)
    assert (res.quality["bat_soc"].iloc[41:60] == BAD).all()
    assert all("stuck" in reasons_at(res, "bat_soc", i) for i in range(41, 60))
    assert "stuck" not in reasons_at(res, "bat_soc", 40)


def test_dead_grid_meter_reading_zero_is_stuck(spec: PlantSpec) -> None:
    df = day_frame(spec)
    assert df["p_grid_kw"].min() > 100.0  # the site always imports in this day
    raw = df.copy()
    raw.loc[raw.index[10:], "p_grid_kw"] = 0.0
    for noise in (False, True):
        res = validate_detailed(raw, spec, sensor_noise=noise)
        q = res.quality["p_grid_kw"]
        assert (q.iloc[:11] == GOOD).all() and (q.iloc[11:] == BAD).all(), noise
        assert all("stuck" in reasons_at(res, "p_grid_kw", i) for i in range(11, len(df)))
        assert (res.quality.drop(columns=["p_grid_kw"]) == GOOD).all(axis=None), noise


def test_pv_meter_stuck_at_zero_from_the_night_is_caught_at_sunrise(spec: PlantSpec) -> None:
    df = day_frame(spec)
    raw = df.copy()
    raw.loc[raw.index[10:], "p_pv_kw"] = 0.0  # frozen at 02:30, PV produces from 06:15
    sun = np.flatnonzero(df["ghi_wm2"].to_numpy() >= 150.0)
    for noise in (False, True):
        res = validate_detailed(raw, spec, sensor_noise=noise)
        q = res.quality["p_pv_kw"]
        bad = np.flatnonzero((q == BAD).to_numpy())
        assert bad.size and bad[0] <= sun[0] + 4, noise  # caught within an hour of sunrise
        assert (q.iloc[bad[0]:] == BAD).all(), noise  # ... and to the end of the frozen run
        assert (q.iloc[: sun[0]] == GOOD).all(), noise  # night zeros are the true value
        assert (res.quality.drop(columns=["p_pv_kw"]) == GOOD).all(axis=None), noise


def test_pv_outage_under_full_sun_is_not_stuck(spec: PlantSpec) -> None:
    """A full PV outage (pv_derate magnitude 1) gives zero PV in sunshine; the grid takes over
    and the electric balance closes, so the zero reading is genuine."""
    df = day_frame(spec)
    raw = df.copy()
    rows = raw.index[40:60]
    raw.loc[rows, "p_grid_kw"] += raw.loc[rows, "p_pv_kw"]
    raw.loc[rows, "p_pv_kw"] = 0.0
    assert raw.loc[rows, "ghi_wm2"].min() > 600.0
    _, q = validate(raw, spec)
    assert (q == GOOD).all(axis=None)


def test_chiller_meter_reading_zero_while_running_is_stuck(spec: PlantSpec) -> None:
    df = day_frame(spec)
    assert (df["chiller1_on"].iloc[0:12] == 1).all() and df["p_chiller1_kw"].iloc[0:9].min() > 40
    raw = df.copy()
    raw.loc[raw.index[1:9], "p_chiller1_kw"] = 0.0
    res = validate_detailed(raw, spec)
    q = res.quality["p_chiller1_kw"]
    assert (q.iloc[2:9] == BAD).all() and q.iloc[1] == GOOD and (q.iloc[9:] == GOOD).all()
    assert (res.quality.drop(columns=["p_chiller1_kw"]) == GOOD).all(axis=None)
    # a chiller that is off really draws nothing: its zeros stay good
    assert (validate(df, spec)[1]["p_chiller2_kw"] == GOOD).all()
