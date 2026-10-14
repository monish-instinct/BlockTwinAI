"""Tests for veritwin.plant.battery: power and SOC limits, taper, efficiencies, self-discharge."""

from __future__ import annotations

import math

import numpy as np
import pytest

from veritwin.plant.battery import BatteryModel
from veritwin.spec import PlantSpec, load_spec


@pytest.fixture(scope="module")
def spec() -> PlantSpec:
    return load_spec()


def _ideal(spec: PlantSpec, soc: float = 0.5) -> BatteryModel:
    """Battery without self-discharge, so power-path effects can be checked exactly."""
    return BatteryModel(spec.battery, soc=soc, self_discharge_per_day=0.0)


def test_initial_soc_and_signs(spec: PlantSpec) -> None:
    b = BatteryModel(spec.battery)
    assert b.soc == spec.battery.soc_initial
    assert b.step(100.0, 0.25) > 0
    assert b.step(-100.0, 0.25) < 0
    assert b.step(0.0, 0.25) == 0.0


def test_power_clipped_to_p_max(spec: PlantSpec) -> None:
    bat = spec.battery
    b = _ideal(spec)
    assert b.step(4 * bat.p_max_kw, 0.25) == pytest.approx(bat.p_max_kw)
    assert b.last is not None and b.last.limited
    b.set_soc(0.5)
    assert b.step(-4 * bat.p_max_kw, 0.25) == pytest.approx(-bat.p_max_kw)


def test_charge_and_discharge_efficiencies(spec: PlantSpec) -> None:
    bat = spec.battery
    b = _ideal(spec, soc=0.4)
    p = 100.0
    assert b.step(p, 1.0) == pytest.approx(p)
    assert b.soc == pytest.approx(0.4 + p * bat.eff_charge / bat.capacity_kwh)
    assert b.last is not None
    assert b.last.loss_kwh == pytest.approx(p * (1 - bat.eff_charge))
    s1 = b.soc
    assert b.step(-p, 1.0) == pytest.approx(-p)
    assert b.soc == pytest.approx(s1 - p / bat.eff_discharge / bat.capacity_kwh)
    # round trip: energy back out per unit in
    b2 = _ideal(spec, soc=0.3)
    e_in = b2.step(200.0, 1.0) * 1.0
    stored = (b2.soc - 0.3) * bat.capacity_kwh
    e_out = stored * bat.eff_discharge
    assert e_out / e_in == pytest.approx(bat.eff_charge * bat.eff_discharge)


def test_soc_limits_never_crossed_random(spec: PlantSpec) -> None:
    bat = spec.battery
    rng = np.random.default_rng(7)
    b = _ideal(spec)
    for _ in range(2000):
        p = float(rng.uniform(-1.5 * bat.p_max_kw, 1.5 * bat.p_max_kw))
        dt = float(rng.choice([1 / 60, 0.25, 1.0]))
        applied = b.step(p, dt)
        assert abs(applied) <= bat.p_max_kw + 1e-9
        assert applied * p >= 0  # never reverses the command
        assert abs(applied) <= abs(p) + 1e-9
        assert bat.soc_min - 1e-12 <= b.soc <= bat.soc_max + 1e-12


def test_full_and_empty(spec: PlantSpec) -> None:
    bat = spec.battery
    b = _ideal(spec, soc=bat.soc_max)
    assert b.step(bat.p_max_kw, 0.25) == 0.0
    assert b.max_charge_kw(0.25) == 0.0
    assert b.step(-bat.p_max_kw, 1 / 60) < 0
    b.set_soc(bat.soc_min)
    assert b.step(-bat.p_max_kw, 0.25) == 0.0
    assert b.max_discharge_kw(0.25) == 0.0
    assert b.soc == bat.soc_min


def test_taper_over_last_five_percent(spec: PlantSpec) -> None:
    bat = spec.battery
    w = 0.05 * (bat.soc_max - bat.soc_min)
    tiny = 1e-6  # h, so the SOC barely moves and the instantaneous limit is visible
    for frac, expected in ((2.0, 1.0), (1.0, 1.0), (0.5, 0.5), (0.25, 0.25)):
        b = _ideal(spec, soc=bat.soc_max - frac * w)
        assert b.step(bat.p_max_kw, tiny) == pytest.approx(expected * bat.p_max_kw, rel=1e-4)
        b = _ideal(spec, soc=bat.soc_min + frac * w)
        assert b.step(-bat.p_max_kw, tiny) == pytest.approx(-expected * bat.p_max_kw, rel=1e-4)
    # a small command is not tapered until the limit falls below it
    b = _ideal(spec, soc=bat.soc_max - 0.5 * w)
    assert b.step(0.25 * bat.p_max_kw, tiny) == pytest.approx(0.25 * bat.p_max_kw, rel=1e-4)


def test_taper_approach_is_independent_of_substeps(spec: PlantSpec) -> None:
    bat = spec.battery
    start = bat.soc_max - 0.1
    one = _ideal(spec, soc=start)
    e_one = one.step(bat.p_max_kw, 0.25) * 0.25
    many = _ideal(spec, soc=start)
    e_many = sum(many.step(bat.p_max_kw, 0.25 / 15) * 0.25 / 15 for _ in range(15))
    assert one.soc == pytest.approx(many.soc, abs=1e-12)
    assert e_one == pytest.approx(e_many, rel=1e-9)
    assert one.soc < bat.soc_max
    assert one.last is not None and one.last.limited


def test_max_power_queries_match_step(spec: PlantSpec) -> None:
    bat = spec.battery
    for soc in (bat.soc_min, 0.3, bat.soc_max - 0.02, bat.soc_max):
        b = _ideal(spec, soc=soc)
        pc = b.max_charge_kw(0.25)
        assert _ideal(spec, soc=soc).step(bat.p_max_kw, 0.25) == pytest.approx(pc)
        pd = b.max_discharge_kw(0.25)
        assert _ideal(spec, soc=soc).step(-bat.p_max_kw, 0.25) == pytest.approx(-pd)
        assert b.soc == soc  # queries do not change state


def test_self_discharge(spec: PlantSpec) -> None:
    b = BatteryModel(spec.battery, soc=0.8, self_discharge_per_day=0.001)
    for _ in range(96):
        assert b.step(0.0, 0.25) == 0.0
    assert b.soc == pytest.approx(0.8 * (1 - 0.001), rel=1e-12)
    assert b.last is not None and b.last.loss_kwh > 0


def test_self_discharge_floored_at_soc_min(spec: PlantSpec) -> None:
    """Review finding: the default model, discharged to the floor and left idle for a day, must
    not report SOC below soc_min (the twin's bat_soc_min margin soc_min - soc stays <= 0)."""
    bat = spec.battery
    b = BatteryModel(spec.battery, soc=0.5)  # default self-discharge
    for _ in range(16):
        b.step(-bat.p_max_kw, 0.25)
        assert bat.soc_min - b.soc <= 0.0
    for _ in range(96):
        assert b.step(0.0, 0.25) == 0.0
        assert bat.soc_min - b.soc <= 0.0
    assert b.soc == pytest.approx(bat.soc_min, abs=2e-4)  # parked at the floor
    # a battery just above the floor decays onto it and stops there
    eps = 2e-5
    b.set_soc(bat.soc_min + eps)
    for _ in range(4 * 96):
        b.step(0.0, 0.25)
    assert b.soc == bat.soc_min
    # well above the floor self-discharge is unchanged (proportional to SOC)
    b.set_soc(0.5)
    b.step(0.0, 24.0)
    assert b.soc == pytest.approx(0.5 * (1 - 0.001), rel=1e-12)


def test_self_discharge_floor_independent_of_substeps(spec: PlantSpec) -> None:
    bat = spec.battery
    start = bat.soc_min + 5e-6
    one = BatteryModel(spec.battery, soc=start)
    one.step(0.0, 6.0)
    many = BatteryModel(spec.battery, soc=start)
    for _ in range(360):
        many.step(0.0, 1 / 60)
    assert one.soc == many.soc == bat.soc_min


def test_soc_limits_never_crossed_random_default_model(spec: PlantSpec) -> None:
    """Same as the ideal random test but with the default self-discharge switched on."""
    bat = spec.battery
    rng = np.random.default_rng(11)
    b = BatteryModel(spec.battery)
    for _ in range(2000):
        p = float(rng.uniform(-1.5 * bat.p_max_kw, 1.5 * bat.p_max_kw))
        if rng.random() < 0.2:
            p = 0.0  # idle spells, where self-discharge acts alone
        b.step(p, float(rng.choice([1 / 60, 0.25, 1.0])))
        assert bat.soc_min <= b.soc <= bat.soc_max + 1e-12
        assert b.last is not None and b.last.loss_kwh >= 0.0


def test_rejects_bad_inputs(spec: PlantSpec) -> None:
    b = BatteryModel(spec.battery)
    with pytest.raises(ValueError):
        b.step(math.inf, 0.25)
    with pytest.raises(ValueError):
        b.step(10.0, 0.0)
    with pytest.raises(ValueError):
        b.set_soc(-0.1)
