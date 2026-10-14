"""Plant specification: typed view of configs/reference_plant.yaml.

Every module reads plant numbers from a PlantSpec; nothing hard-codes sizes.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPEC_PATH = REPO_ROOT / "configs" / "reference_plant.yaml"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Site(_Frozen):
    name: str
    latitude: float
    longitude: float
    timezone: str


class TimeSpec(_Frozen):
    step_minutes: int
    horizon_steps: int
    emulator_substep_seconds: int

    @property
    def dt_h(self) -> float:
        return self.step_minutes / 60.0

    @property
    def substeps(self) -> int:
        return self.step_minutes * 60 // self.emulator_substep_seconds

    def step_of_hour(self, hour: float) -> int:
        return int(round(hour * 60 / self.step_minutes))


class Chillers(_Frozen):
    count: int
    capacity_kw_th: float
    ref_cop: float
    ref_t_chws_c: float
    ref_t_cws_c: float
    min_plr: float
    min_on_minutes: int
    min_off_minutes: int
    ramp_kw_th_per_step: float
    t_chws_min_c: float
    t_chws_max_c: float
    tower_approach_k: float
    aux_kw_per_chiller_on: float

    @property
    def total_capacity_kw_th(self) -> float:
        return self.count * self.capacity_kw_th


class Storage(_Frozen):
    capacity_kwh_th: float
    t_charged_c: float
    t_discharged_c: float
    nodes: int
    ua_w_per_k: float
    max_charge_kw_th: float
    max_discharge_kw_th: float
    soc_min: float
    soc_max: float
    soc_initial: float


class Battery(_Frozen):
    capacity_kwh: float
    p_max_kw: float
    eff_charge: float
    eff_discharge: float
    soc_min: float
    soc_max: float
    soc_initial: float


class PV(_Frozen):
    capacity_kwp: float
    temp_coeff_per_k: float
    noct_c: float
    inverter_eff: float
    system_derate: float


class Machine(_Frozen):
    id: str
    name: str
    p_run_kw: float
    p_idle_kw: float
    units_per_hour: float
    heat_to_chw_frac: float
    daily_quota_units: float
    deadline_hour: float
    allowed_hours: tuple[float, float]
    mtbf_hours: float
    mttr_hours: float


class SpaceCooling(_Frozen):
    base_kw_th: float
    occupied_extra_kw_th: float
    occupied_hours: tuple[float, float]
    temp_sensitivity_kw_th_per_k: float
    balance_point_c: float


class BaseLoad(_Frozen):
    night_kw: float
    day_kw: float
    day_hours: tuple[float, float]
    noise_std_kw: float


class Grid(_Frozen):
    contracted_demand_kva: float
    power_factor: float
    export_allowed: bool

    @property
    def import_limit_kw(self) -> float:
        return self.contracted_demand_kva * self.power_factor


class Tariff(_Frozen):
    name: str
    energy_inr_per_kwh: float
    demand_inr_per_kva_month: float
    days_per_month: int
    periods: tuple[tuple[float, float, float], ...]
    solar_hours: tuple[float, float, float] | None = None


class Emissions(_Frozen):
    grid_kg_co2_per_kwh: float


class SensorNoise(_Frozen):
    temperature_c: float
    power_frac: float
    soc_abs: float


class Faults(_Frozen):
    chiller_fouling_cop_loss: float
    chiller_fouling_days: float
    sensor_noise: SensorNoise
    pv_forecast_error_std_frac: float
    load_forecast_error_std_frac: float


class PlantSpec(_Frozen):
    site: Site
    time: TimeSpec
    chillers: Chillers
    storage: Storage
    battery: Battery
    pv: PV
    machines: tuple[Machine, ...] = Field(min_length=3, max_length=3)
    space_cooling: SpaceCooling
    base_load: BaseLoad
    grid: Grid
    tariff: Tariff
    emissions: Emissions
    faults: Faults


def load_spec(path: str | Path = DEFAULT_SPEC_PATH) -> PlantSpec:
    """Load and validate the plant specification YAML."""
    with open(path) as f:
        return PlantSpec.model_validate(yaml.safe_load(f))
