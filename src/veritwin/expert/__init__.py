"""Expert planners (baseline B2) and the expert dataset (M15).

`MilpPlanner` is the day-ahead MILP (Pyomo + HiGHS) implementing `veritwin.interfaces.Controller`;
`simulate_plan` re-simulates any plan with the twin's exact equations (numpy);
day costs of different controllers are compared storage-neutrally with
`PlanSimulation.storage_adjusted_inr(storage_values(spec, day))`.
`veritwin.expert.dataset` builds the expert dataset (M15): `build_dataset`, `save_dataset`.
"""

from veritwin.expert.dataset import (
    DatasetConfig,
    build_dataset,
    load_dataset,
    save_dataset,
)
from veritwin.expert.milp import (
    MilpPlanner,
    MilpResult,
    MilpWeights,
    PlanSimulation,
    chargeable_levels,
    chiller_plant_power,
    default_t_chws_levels,
    refill_values,
    simulate_plan,
    storage_values,
    unit_capacity_and_full_power,
)

__all__ = [
    "DatasetConfig",
    "MilpPlanner",
    "MilpResult",
    "MilpWeights",
    "PlanSimulation",
    "build_dataset",
    "chargeable_levels",
    "chiller_plant_power",
    "default_t_chws_levels",
    "load_dataset",
    "refill_values",
    "save_dataset",
    "simulate_plan",
    "storage_values",
    "unit_capacity_and_full_power",
]
