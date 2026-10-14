"""Digital-twin parameters (M2): a flat dataclass of named floats with units.

Every field has a *kind* that tells `TwinModel` how to hold it:

- ``"log"``: calibratable and positive; stored as ``nn.Parameter(log(value))``.
- ``"lin"``: calibratable and signed; stored as ``nn.Parameter(value)``.
- ``"fixed"``: a plant rating or published curve coefficient; stored as a buffer.

Nominal values come from `PlantSpec` (`TwinParams.from_spec`). The chiller performance model
uses the same DOE-2 / EnergyPlus ``Chiller:Electric:EIR`` form and the same published curve set
as the plant emulator (module A, ``veritwin.plant.chiller``), which the twin may not import, so
the coefficients are repeated here:

    ASHRAE Standard 90.1 Appendix G (Performance Rating Method), "Path A, all sizes" generic
    water-cooled centrifugal chiller, SI units, as tabulated in the CBECC-Com S901G
    performance-curve appendix and distributed by NREL openstudio-standards in
    ``ashrae_90_1/data/ashrae_90_1.curves.json`` as
    ``ChlrWtrCentPathAAllQRatio_fTchwsTcwsSI`` (cap_ft),
    ``ChlrWtrCentPathAAllEIRRatio_fTchwsTcwsSI`` (eir_ft) and
    ``ChlrWtrCentPathAAllEIRRatio_fQRatio`` (eir_fplr).

Biquadratic form ``c0 + c1*x + c2*x^2 + c3*y + c4*y^2 + c5*x*y`` with ``x = t_chws`` (leaving
chilled water, degC) and ``y = t_cws`` (entering condenser water = wet bulb + tower approach,
degC); quadratic ``c0 + c1*p + c2*p^2`` in the part-load ratio ``p``. Published fit range:
t_chws 4.44..12.22 degC, t_cws 15.56..29.44 degC, PLR 0.1..1.0. As in module A (Amendment 6),
both biquadratics are extended along their tangent in ``t_cws`` above 29.44 degC up to a hard
clamp at 35 degC.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

from veritwin.schema import MACHINE_IDS
from veritwin.spec import PlantSpec

# ---- published curve set and validity ranges (same as veritwin.plant.chiller) -----------------
CAP_FT_COEFFS: tuple[float, ...] = (0.364691, -0.030521, -0.00193, 0.066374, -0.001892, 0.003111)
EIR_FT_COEFFS: tuple[float, ...] = (0.658643, -0.025339, 0.000991, 0.012801, 0.000171, -0.000301)
EIR_FPLR_COEFFS: tuple[float, ...] = (0.222149, 0.503156, 0.256905)
T_CHWS_CURVE_RANGE_C: tuple[float, float] = (4.44, 12.22)   # clamp on leaving CHW, degC
T_CWS_CURVE_RANGE_C: tuple[float, float] = (15.56, 35.0)    # clamp on condenser water in, degC
T_CWS_FIT_MAX_C = 29.44                                      # tangent extension above this, degC
PLR_CURVE_RANGE: tuple[float, float] = (0.1, 1.0)            # clamp on part-load ratio, -

# AHRI 550/590 cycling degradation coefficient C_D = intercept + slope * LF (as module A).
CD_INTERCEPT = 1.13
CD_SLOPE = -0.13

# Standby gain reference: the tank sits outdoors; Vellore's annual mean dry bulb is ~29-30 degC.
T_AMBIENT_REF_C = 30.0

# Smallest value a "log" field may take (log(0) is undefined), in the field's own unit.
POSITIVE_FLOOR = 1e-12

KINDS = ("log", "lin", "fixed")

# Fields that are physical fractions (must stay <= 1; the model clamps them in the forward pass).
FRACTION_FIELDS: tuple[str, ...] = (
    "bat_eff_ch", "bat_eff_dis", "min_plr", *(f"heat_frac_{m}" for m in MACHINE_IDS)
)


def _f(unit: str, kind: str, doc: str) -> Any:
    if kind not in KINDS:
        raise ValueError(kind)
    return field(metadata={"unit": unit, "kind": kind, "doc": doc})


@dataclass(frozen=True)
class TwinParams:
    """Named twin parameters (floats). Units are in each field's metadata and comment."""

    # ---- chilled-water tank (lumped SOC model) ----
    tes_capacity_kwh: float = _f("kWh_th", "log", "usable tank capacity")
    tes_gain_kw: float = _f("kW_th", "log", "standby heat gain from ambient (discharges the tank)")
    tes_max_charge_kw: float = _f("kW_th", "fixed", "max charging rate")
    tes_max_discharge_kw: float = _f("kW_th", "fixed", "max discharging rate")
    # ---- chillers (EIR model, per unit) ----
    chiller_capacity_kw: float = _f("kW_th", "fixed", "rated capacity per chiller at ref point")
    cop_ref: float = _f("-", "fixed", "rated COP at ref point and full load")
    cop_scale: float = _f("-", "log", "COP multiplier (fouling / degradation, 1 = as rated)")
    t_chws_ref_c: float = _f("degC", "fixed", "reference leaving chilled-water temperature")
    t_cws_ref_c: float = _f("degC", "fixed", "reference entering condenser-water temperature")
    tower_approach_k: float = _f("K", "log", "condenser water in = wet bulb + approach")
    min_plr: float = _f("-", "fixed", "part-load ratio below which a unit cycles")
    cd_intercept: float = _f("-", "fixed", "cycling degradation C_D at LF = 0")
    cd_slope: float = _f("-", "fixed", "cycling degradation slope dC_D/dLF")
    cap_ft_c0: float = _f("-", "fixed", "cap_ft biquadratic coefficient")
    cap_ft_c1: float = _f("1/K", "fixed", "cap_ft biquadratic coefficient")
    cap_ft_c2: float = _f("1/K2", "fixed", "cap_ft biquadratic coefficient")
    cap_ft_c3: float = _f("1/K", "fixed", "cap_ft biquadratic coefficient")
    cap_ft_c4: float = _f("1/K2", "fixed", "cap_ft biquadratic coefficient")
    cap_ft_c5: float = _f("1/K2", "fixed", "cap_ft biquadratic coefficient")
    eir_ft_c0: float = _f("-", "fixed", "eir_ft biquadratic coefficient")
    eir_ft_c1: float = _f("1/K", "fixed", "eir_ft biquadratic coefficient")
    eir_ft_c2: float = _f("1/K2", "fixed", "eir_ft biquadratic coefficient")
    eir_ft_c3: float = _f("1/K", "fixed", "eir_ft biquadratic coefficient")
    eir_ft_c4: float = _f("1/K2", "fixed", "eir_ft biquadratic coefficient")
    eir_ft_c5: float = _f("1/K2", "fixed", "eir_ft biquadratic coefficient")
    eir_fplr_c0: float = _f("-", "fixed", "eir_fplr quadratic coefficient")
    eir_fplr_c1: float = _f("-", "fixed", "eir_fplr quadratic coefficient")
    eir_fplr_c2: float = _f("-", "fixed", "eir_fplr quadratic coefficient")
    aux_kw_per_on: float = _f("kW", "log", "pumps and tower fan per running chiller")
    # ---- battery ----
    bat_capacity_kwh: float = _f("kWh", "fixed", "battery capacity")
    bat_eff_ch: float = _f("-", "log", "charging efficiency (AC side), <= 1")
    bat_eff_dis: float = _f("-", "log", "discharging efficiency (AC side), <= 1")
    # ---- machines (m1, m2, m3) ----
    p_run_m1: float = _f("kW", "log", "electric power while running")
    p_run_m2: float = _f("kW", "log", "electric power while running")
    p_run_m3: float = _f("kW", "log", "electric power while running")
    p_idle_m1: float = _f("kW", "log", "electric power while idle")
    p_idle_m2: float = _f("kW", "log", "electric power while idle")
    p_idle_m3: float = _f("kW", "log", "electric power while idle")
    heat_frac_m1: float = _f("-", "log", "share of electric power rejected to chilled water, <= 1")
    heat_frac_m2: float = _f("-", "log", "share of electric power rejected to chilled water, <= 1")
    heat_frac_m3: float = _f("-", "log", "share of electric power rejected to chilled water, <= 1")
    rate_m1: float = _f("units/h", "log", "production rate while running")
    rate_m2: float = _f("units/h", "log", "production rate while running")
    rate_m3: float = _f("units/h", "log", "production rate while running")
    # ---- context corrections ----
    pv_scale: float = _f("-", "log", "multiplier on available PV")
    base_load_bias_kw: float = _f("kW", "lin", "additive bias on the base load")
    space_cooling_scale: float = _f("-", "log", "multiplier on space-cooling demand")

    def __post_init__(self) -> None:
        self.validate()

    # ---- construction ---------------------------------------------------------------------------
    @classmethod
    def from_spec(cls, spec: PlantSpec) -> TwinParams:
        """Nominal parameters from the plant specification."""
        ch, st, bat = spec.chillers, spec.storage, spec.battery
        t_tank_mean = 0.5 * (st.t_charged_c + st.t_discharged_c)
        values: dict[str, float] = {
            "tes_capacity_kwh": st.capacity_kwh_th,
            "tes_gain_kw": max(st.ua_w_per_k / 1000.0 * (T_AMBIENT_REF_C - t_tank_mean),
                               POSITIVE_FLOOR),
            "tes_max_charge_kw": st.max_charge_kw_th,
            "tes_max_discharge_kw": st.max_discharge_kw_th,
            "chiller_capacity_kw": ch.capacity_kw_th,
            "cop_ref": ch.ref_cop,
            "cop_scale": 1.0,
            "t_chws_ref_c": ch.ref_t_chws_c,
            "t_cws_ref_c": ch.ref_t_cws_c,
            "tower_approach_k": ch.tower_approach_k,
            "min_plr": ch.min_plr,
            "cd_intercept": CD_INTERCEPT,
            "cd_slope": CD_SLOPE,
            "aux_kw_per_on": ch.aux_kw_per_chiller_on,
            "bat_capacity_kwh": bat.capacity_kwh,
            "bat_eff_ch": bat.eff_charge,
            "bat_eff_dis": bat.eff_discharge,
            "pv_scale": 1.0,
            "base_load_bias_kw": 0.0,
            "space_cooling_scale": 1.0,
        }
        for i, c in enumerate(CAP_FT_COEFFS):
            values[f"cap_ft_c{i}"] = c
        for i, c in enumerate(EIR_FT_COEFFS):
            values[f"eir_ft_c{i}"] = c
        for i, c in enumerate(EIR_FPLR_COEFFS):
            values[f"eir_fplr_c{i}"] = c
        by_id = {m.id: m for m in spec.machines}
        for mid in MACHINE_IDS:
            m = by_id[mid]
            values[f"p_run_{mid}"] = m.p_run_kw
            values[f"p_idle_{mid}"] = max(m.p_idle_kw, POSITIVE_FLOOR)
            values[f"heat_frac_{mid}"] = max(m.heat_to_chw_frac, POSITIVE_FLOOR)
            values[f"rate_{mid}"] = m.units_per_hour
        return cls(**{k: float(v) for k, v in values.items()})

    # ---- field metadata -------------------------------------------------------------------------
    @classmethod
    def names(cls) -> tuple[str, ...]:
        """All field names, in declaration order."""
        return tuple(f.name for f in fields(cls))

    @classmethod
    def kind(cls, name: str) -> str:
        """``"log"``, ``"lin"`` or ``"fixed"`` for field ``name``."""
        return _FIELD_META[name]["kind"]

    @classmethod
    def unit(cls, name: str) -> str:
        """Unit string of field ``name``."""
        return _FIELD_META[name]["unit"]

    @classmethod
    def calibratable_names(cls) -> tuple[str, ...]:
        """Fields `TwinModel` holds as ``nn.Parameter`` (kinds ``"log"`` and ``"lin"``)."""
        return tuple(n for n in cls.names() if cls.kind(n) != "fixed")

    # ---- checks and conversions -----------------------------------------------------------------
    def validate(self) -> None:
        """Raise ``ValueError`` on non-finite values, non-positive log fields or fractions > 1."""
        for name in self.names():
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
                raise ValueError(f"{name} must be a finite float, got {v!r}")
            if self.kind(name) == "log" and v <= 0.0:
                raise ValueError(f"{name} must be > 0 (held in log space), got {v!r}")
        for name in FRACTION_FIELDS:
            if getattr(self, name) > 1.0 + 1e-12:
                raise ValueError(f"{name} must be <= 1, got {getattr(self, name)!r}")
        for mid in MACHINE_IDS:
            if getattr(self, f"p_idle_{mid}") > getattr(self, f"p_run_{mid}"):
                raise ValueError(f"p_idle_{mid} exceeds p_run_{mid}")

    def machine(self, prefix: str) -> tuple[float, float, float]:
        """Per-machine values in MACHINE_IDS order, e.g. ``machine("p_run")`` (kW)."""
        a, b, c = (float(getattr(self, f"{prefix}_{m}")) for m in MACHINE_IDS)
        return a, b, c

    def replace(self, **changes: float) -> TwinParams:
        """Copy with some fields changed (validated)."""
        return replace(self, **{k: float(v) for k, v in changes.items()})

    def to_dict(self) -> dict[str, float]:
        """Plain ``{name: float}`` in declaration order."""
        return {k: float(v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> TwinParams:
        """Inverse of `to_dict`; unknown or missing names raise ``ValueError``."""
        names = set(cls.names())
        unknown = sorted(set(values) - names)
        missing = sorted(names - set(values))
        if unknown or missing:
            raise ValueError(f"TwinParams: unknown fields {unknown}, missing fields {missing}")
        return cls(**{k: float(values[k]) for k in cls.names()})

    def to_json(self, indent: int | None = 2) -> str:
        """JSON object of all fields (floats written with full precision)."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, text: str) -> TwinParams:
        """Inverse of `to_json`."""
        return cls.from_dict(json.loads(text))


_FIELD_META: dict[str, dict[str, str]] = {
    f.name: {"unit": f.metadata["unit"], "kind": f.metadata["kind"], "doc": f.metadata["doc"]}
    for f in fields(TwinParams)
}
