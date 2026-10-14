"""TwinParams: nominal values from the spec, metadata, validation and JSON round trip."""

from __future__ import annotations

import json
import math

import pytest

from veritwin.plant import chiller as plant_chiller
from veritwin.spec import PlantSpec
from veritwin.twin import params as tp
from veritwin.twin.params import TwinParams


def test_from_spec_nominal_values(spec: PlantSpec) -> None:
    p = TwinParams.from_spec(spec)
    st, ch, bat = spec.storage, spec.chillers, spec.battery
    assert p.tes_capacity_kwh == st.capacity_kwh_th
    assert p.tes_max_charge_kw == st.max_charge_kw_th
    assert p.tes_max_discharge_kw == st.max_discharge_kw_th
    # standby gain: UA (kW/K) x (30 degC ambient - mean tank temperature)
    t_mean = 0.5 * (st.t_charged_c + st.t_discharged_c)
    assert p.tes_gain_kw == pytest.approx(st.ua_w_per_k / 1000.0 * (30.0 - t_mean))
    assert p.cop_ref == ch.ref_cop and p.cop_scale == 1.0
    assert p.chiller_capacity_kw == ch.capacity_kw_th
    assert p.aux_kw_per_on == ch.aux_kw_per_chiller_on
    assert p.tower_approach_k == ch.tower_approach_k
    assert (p.t_chws_ref_c, p.t_cws_ref_c) == (ch.ref_t_chws_c, ch.ref_t_cws_c)
    assert (p.bat_eff_ch, p.bat_eff_dis) == (bat.eff_charge, bat.eff_discharge)
    assert p.bat_capacity_kwh == bat.capacity_kwh
    assert p.pv_scale == 1.0 and p.space_cooling_scale == 1.0 and p.base_load_bias_kw == 0.0
    for m in spec.machines:
        assert getattr(p, f"p_run_{m.id}") == m.p_run_kw
        assert getattr(p, f"p_idle_{m.id}") == m.p_idle_kw
        assert getattr(p, f"heat_frac_{m.id}") == m.heat_to_chw_frac
        assert getattr(p, f"rate_{m.id}") == m.units_per_hour
    assert p.machine("p_run") == tuple(m.p_run_kw for m in spec.machines)


def test_curve_set_matches_plant_chiller() -> None:
    """The twin repeats module A's published curve set (it may not import module A)."""
    assert tp.CAP_FT_COEFFS == plant_chiller.CAP_FT_COEFFS
    assert tp.EIR_FT_COEFFS == plant_chiller.EIR_FT_COEFFS
    assert tp.EIR_FPLR_COEFFS == plant_chiller.EIR_FPLR_COEFFS
    assert tp.T_CHWS_CURVE_RANGE_C == plant_chiller.T_CHWS_CURVE_RANGE_C
    assert tp.T_CWS_CURVE_RANGE_C == plant_chiller.T_CWS_CURVE_RANGE_C
    assert tp.T_CWS_FIT_MAX_C == plant_chiller.T_CWS_FIT_MAX_C
    assert tp.PLR_CURVE_RANGE == plant_chiller.PLR_CURVE_RANGE
    assert (tp.CD_INTERCEPT, tp.CD_SLOPE) == (plant_chiller.CD_INTERCEPT, plant_chiller.CD_SLOPE)
    # Amendment 6: the COP model covers condenser water up to 35 degC
    assert tp.T_CWS_CURVE_RANGE_C[1] == 35.0


def test_contract_fields_present_and_kinds() -> None:
    names = set(TwinParams.names())
    required = {"tes_capacity_kwh", "tes_gain_kw", "aux_kw_per_on", "bat_eff_ch", "bat_eff_dis",
                "pv_scale", "base_load_bias_kw", "space_cooling_scale", "cop_scale"}
    for m in ("m1", "m2", "m3"):
        required |= {f"p_run_{m}", f"p_idle_{m}", f"heat_frac_{m}", f"rate_{m}"}
    assert required <= names
    cal = set(TwinParams.calibratable_names())
    assert required <= cal
    assert TwinParams.kind("base_load_bias_kw") == "lin"
    assert TwinParams.kind("tes_capacity_kwh") == "log"
    assert TwinParams.kind("cap_ft_c0") == "fixed" and "cap_ft_c0" not in cal
    assert TwinParams.unit("tes_capacity_kwh") == "kWh_th"
    assert all(TwinParams.unit(n) for n in TwinParams.names())


def test_json_round_trip_is_exact(spec: PlantSpec) -> None:
    p = TwinParams.from_spec(spec).replace(cop_scale=0.912345678901234, base_load_bias_kw=-3.25)
    q = TwinParams.from_json(p.to_json())
    assert q == p
    d = json.loads(p.to_json(indent=None))
    assert list(d) == list(TwinParams.names())
    assert TwinParams.from_dict(p.to_dict()) == p


def test_from_dict_rejects_unknown_and_missing(spec: PlantSpec) -> None:
    d = TwinParams.from_spec(spec).to_dict()
    with pytest.raises(ValueError, match="unknown"):
        TwinParams.from_dict({**d, "bogus": 1.0})
    del d["pv_scale"]
    with pytest.raises(ValueError, match="missing"):
        TwinParams.from_dict(d)


@pytest.mark.parametrize(
    ("name", "value"),
    [("tes_capacity_kwh", -1.0), ("pv_scale", 0.0), ("bat_eff_ch", 1.2),
     ("heat_frac_m2", 1.5), ("cop_ref", math.nan), ("base_load_bias_kw", math.inf),
     ("p_idle_m1", 500.0)],
)
def test_validation_rejects_bad_values(spec: PlantSpec, name: str, value: float) -> None:
    with pytest.raises(ValueError):
        TwinParams.from_spec(spec).replace(**{name: value})


def test_signed_and_super_unity_values_allowed(spec: PlantSpec) -> None:
    p = TwinParams.from_spec(spec).replace(base_load_bias_kw=-12.0, cop_scale=1.05)
    assert p.base_load_bias_kw == -12.0 and p.cop_scale == 1.05
