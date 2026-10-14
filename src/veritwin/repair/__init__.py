"""Attribution, bounded repair and repair baselines (M5, M6; B4-B6)."""

from veritwin.repair.attribution import Attribution, attribute, earliest_violation
from veritwin.repair.repair import BoundedRepair, RepairOutcome
from veritwin.repair.variants import (
    FullRegeneration,
    GlobalProjection,
    RejectionOnly,
    full_regeneration,
    global_projection,
    make_repairer,
    rejection_only,
)

__all__ = [
    "Attribution",
    "BoundedRepair",
    "FullRegeneration",
    "GlobalProjection",
    "RejectionOnly",
    "RepairOutcome",
    "attribute",
    "earliest_violation",
    "full_regeneration",
    "global_projection",
    "make_repairer",
    "rejection_only",
]
