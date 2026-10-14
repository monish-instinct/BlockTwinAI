"""baselines package: reference controllers.

``TimeOfDayController`` is plain today's practice (fixed time-of-day schedule);
``RuleBasedController`` is the enhanced rule-based controller and safe schedule (the Phase 1
contract's B1, to be labelled "enhanced rule-based" in experiments).

Both charge the battery from forecast PV surplus (the contract rule) and, by default
(``grid_charge=True``), from the grid in the night-rebate hours; at the reference plant PV never
exceeds site load, so the contract-literal ``grid_charge=False`` leaves the battery idle. Every
result must record ``controller.config()`` (class, label, battery rule, parameters).
"""

from veritwin.baselines.rule_based import RuleBasedController, TimeOfDayController, machine_schedule

# Explicit roles, so callers need not infer them from class names (the Phase 1 contract text
# calls RuleBasedController "today's practice"; the implementation is enhanced, see rule_based):
PRACTICE_BASELINE = TimeOfDayController  # plain today's practice, report as B1 "practice"
SAFE_SCHEDULE = RuleBasedController      # fallback safe schedule, label "enhanced rule-based"

__all__ = ["PRACTICE_BASELINE", "SAFE_SCHEDULE", "RuleBasedController", "TimeOfDayController",
           "machine_schedule"]
