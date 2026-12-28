"""Simulation-only phase-request guard; preserves legacy grid timing semantics."""
from numbers import Integral

DECISION_SECONDS = 10
MIN_GREEN = 7
FORCE_SWITCH_AGE = 37
AMBER_SECONDS = 3

def validate_mask(mask, junctions):
    if isinstance(mask, bool) or not isinstance(mask, Integral) or not 0 <= mask < (1 << junctions):
        raise ValueError("Invalid joint phase request")
    return int(mask)

def safe_target(request, current, age):
    """At a decision boundary, hold during amber/min green, force an aged green to rotate.
    Maximum switch threshold is checked every 10 s, not continuously.
    """
    if request not in (0, 1) or current not in (0, 1):
        raise ValueError("Phase must be 0 or 1")
    if age < MIN_GREEN:
        return current
    if age >= FORCE_SWITCH_AGE:
        return 1-current
    return request
