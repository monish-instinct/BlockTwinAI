from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from veritwin.context.tariff import TariffModel, in_hour_window
from veritwin.spec import PlantSpec

BASE = 7.50  # INR/kWh in the reference config


def _day(spec: PlantSpec) -> pd.DatetimeIndex:
    return pd.date_range("2025-04-01", periods=96, freq="15min", tz=spec.site.timezone)


def _with_tariff(spec: PlantSpec, **update: object) -> PlantSpec:
    return spec.model_copy(update={"tariff": spec.tariff.model_copy(update=update)})


@pytest.mark.parametrize(
    ("clock", "mult"),
    [
        ("00:00", 0.95),
        ("02:30", 0.95),
        ("04:45", 0.95),  # night rebate 22:00-05:00
        ("05:00", 1.00),
        ("05:45", 1.00),  # normal
        ("06:00", 1.25),
        ("08:00", 1.25),
        ("09:45", 1.25),  # morning peak 06:00-10:00
        ("10:00", 1.00),
        ("13:00", 1.00),
        ("17:45", 1.00),  # normal
        ("18:00", 1.25),
        ("20:15", 1.25),
        ("21:45", 1.25),  # evening peak 18:00-22:00
        ("22:00", 0.95),
        ("23:45", 0.95),  # night rebate
    ],
)
def test_tnerc_periods(spec: PlantSpec, clock: str, mult: float) -> None:
    tm = TariffModel(spec)
    ts = pd.DatetimeIndex([pd.Timestamp(f"2025-04-01 {clock}", tz="Asia/Kolkata")])
    assert spec.tariff.energy_inr_per_kwh == BASE
    assert tm.energy_price(ts)[0] == pytest.approx(BASE * mult)


def test_period_step_counts_over_a_day(spec: PlantSpec) -> None:
    mult = TariffModel(spec).energy_price(_day(spec)) / BASE
    assert np.sum(np.isclose(mult, 1.25)) == 32  # 8 h of peak
    assert np.sum(np.isclose(mult, 0.95)) == 28  # 7 h of night rebate
    assert np.sum(np.isclose(mult, 1.00)) == 36  # 9 h normal


def test_utc_and_naive_timestamps(spec: PlantSpec) -> None:
    tm = TariffModel(spec)
    utc = pd.DatetimeIndex([pd.Timestamp("2025-04-01 00:30", tz="UTC")])  # 06:00 IST
    assert tm.energy_price(utc)[0] == pytest.approx(BASE * 1.25)
    naive = pd.DatetimeIndex([pd.Timestamp("2025-04-01 18:00")])  # read as local
    assert tm.energy_price(naive)[0] == pytest.approx(BASE * 1.25)


def test_solar_hours_multiplier(spec: PlantSpec) -> None:
    assert TariffModel(spec).solar_hours is None
    tm = TariffModel(_with_tariff(spec, solar_hours=(9.0, 17.0, 0.80)))
    clocks = ["08:45", "09:00", "09:45", "12:00", "16:45", "17:00", "18:00", "23:00"]
    ts = pd.DatetimeIndex([pd.Timestamp(f"2025-04-01 {c}", tz="Asia/Kolkata") for c in clocks])
    # Solar hours take precedence over the overlapping 09:00-10:00 peak slot.
    expected = BASE * np.array([1.25, 0.80, 0.80, 0.80, 0.80, 1.00, 1.25, 0.95])
    np.testing.assert_allclose(tm.energy_price(ts), expected)


def test_demand_charge_per_day(spec: PlantSpec) -> None:
    tm = TariffModel(spec)
    expected = 500.0 / 0.95 * 608.0 / 30.0
    assert tm.demand_charge_per_day(500.0) == pytest.approx(expected)
    assert tm.demand_charge_per_day(500.0) == pytest.approx(10666.666666, rel=1e-9)
    np.testing.assert_allclose(
        tm.demand_charge_per_day(np.array([0.0, 250.0])), [0.0, expected / 2]
    )


def test_day_cost_constant_load(spec: PlantSpec) -> None:
    tm = TariffModel(spec)
    cost = tm.day_cost(np.full(96, 100.0), _day(spec))
    # 25 kWh per step; sum of multipliers = 32*1.25 + 28*0.95 + 36*1.0 = 102.6
    energy = 25.0 * BASE * 102.6
    demand = 100.0 / 0.95 * 608.0 / 30.0
    assert cost["energy_inr"] == pytest.approx(energy)  # 19 237.50 INR
    assert cost["demand_inr"] == pytest.approx(demand)  # 2 133.33 INR
    assert cost["total_inr"] == pytest.approx(energy + demand)


def test_day_cost_matches_loop(spec: PlantSpec) -> None:
    tm = TariffModel(spec)
    idx = _day(spec)
    p = np.random.default_rng(7).uniform(50.0, 600.0, size=96)
    price = tm.energy_price(idx)
    energy = sum(p[i] * 0.25 * price[i] for i in range(96))
    cost = tm.day_cost(p, idx)
    assert cost["energy_inr"] == pytest.approx(energy, rel=1e-12)
    assert cost["demand_inr"] == pytest.approx(p.max() / 0.95 * 608.0 / 30.0, rel=1e-12)
    assert cost["total_inr"] == pytest.approx(cost["energy_inr"] + cost["demand_inr"])


def test_day_cost_peak_sets_demand_and_export_earns_nothing(spec: PlantSpec) -> None:
    tm = TariffModel(spec)
    idx = _day(spec)
    p = np.full(96, 100.0)
    p[50] = 400.0
    p[10] = -80.0  # would-be export: clipped to 0
    cost = tm.day_cost(p, idx)
    price = tm.energy_price(idx)
    expected = 0.25 * (np.sum(100.0 * price) - 100.0 * price[10] + 300.0 * price[50])
    assert cost["energy_inr"] == pytest.approx(expected)
    assert cost["demand_inr"] == pytest.approx(400.0 / 0.95 * 608.0 / 30.0)


def test_day_cost_shape_mismatch(spec: PlantSpec) -> None:
    with pytest.raises(ValueError):
        TariffModel(spec).day_cost(np.ones(95), _day(spec))


def test_invalid_periods_rejected(spec: PlantSpec) -> None:
    with pytest.raises(ValueError, match="overlap"):
        TariffModel(_with_tariff(spec, periods=((6.0, 10.0, 1.25), (9.0, 12.0, 1.1))))
    with pytest.raises(ValueError):
        TariffModel(_with_tariff(spec, periods=((6.0, 26.0, 1.25),)))


def test_wrapping_period(spec: PlantSpec) -> None:
    tm = TariffModel(_with_tariff(spec, periods=((22.0, 5.0, 0.9),)))
    mult = tm.energy_price(_day(spec)) / BASE
    assert np.sum(np.isclose(mult, 0.9)) == 28
    assert in_hour_window(np.array([23.0, 4.75, 5.0, 12.0]), 22.0, 5.0).tolist() == [
        True,
        True,
        False,
        False,
    ]
