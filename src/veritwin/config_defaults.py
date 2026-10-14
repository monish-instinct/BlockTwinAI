"""System-wide defaults (PHASE2_6_DESIGN.md, "Defaults used everywhere").

Every module that needs one of these numbers imports it from here, so an experiment can change
a default in one place. Units are given per constant.
"""

from __future__ import annotations

N_CANDIDATES: int = 32
"""Candidate plans drawn by the generator per planning call (M4)."""

REPAIR_ROUNDS_K: int = 3
"""Attribution-guided repair rounds per candidate (M6)."""

ATTRIB_RHO: float = 0.8
"""Share of the total attribution score the repair mask must hold (M5), fraction 0-1."""

REPAIR_BUDGET_B: int = 24
"""Maximum number of (step, action) entries a repair round may change (M5/M6)."""

REPAIR_DELTA_FRAC: float = 0.3
"""Largest change of one action entry per round, as a fraction of the action's range (M6)."""

REPAIR_EPS: float = 0.02
"""Slack the repair demands below zero on linearised margins, normalised margin units (M6)."""

REPLAN_EVERY_STEPS: int = 16
"""Replanning period of the closed loop, steps (16 x 15 min = 4 h)."""

DRIFT_M_STEPS: int = 3
"""Consecutive out-of-band steps that count as drift (M13)."""

GATE_MARGIN_THRESHOLD: float = 0.0
"""Largest normalised constraint margin the execution gate accepts in a plan report (M12)."""

FIXED_POINT: int = 1000
"""Fixed-point scale of the on-chain encoding: int64(round(value * FIXED_POINT)) (M10)."""

__all__ = [
    "ATTRIB_RHO",
    "DRIFT_M_STEPS",
    "FIXED_POINT",
    "GATE_MARGIN_THRESHOLD",
    "N_CANDIDATES",
    "REPAIR_BUDGET_B",
    "REPAIR_DELTA_FRAC",
    "REPAIR_EPS",
    "REPAIR_ROUNDS_K",
    "REPLAN_EVERY_STEPS",
]
