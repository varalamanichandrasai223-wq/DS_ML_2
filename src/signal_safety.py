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

def validate_program(phases):
    """Require two disjoint green sets, each followed by its own yellow.
    This checks generated two-phase simulation programs, not field safety.
    """
    if len(phases) != 4 or len({len(p) for p in phases}) != 1:
        raise ValueError("Expected four equal-length signal phases")
    greens = []
    for green, amber in zip(phases[::2], phases[1::2]):
        active = {i for i, state in enumerate(green) if state in "Gg"}
        yellow = {i for i, state in enumerate(amber) if state in "yY"}
        if (not active or active != yellow or set(green) - set("Ggr")
                or set(amber) - set("yYr")):
            raise ValueError("Unsupported green/yellow transition")
        greens.append(active)
    if greens[0] & greens[1]:
        raise ValueError("Signal green sets overlap")


class SafetyAudit:
    def __init__(self):
        self.requests = self.overrides = self.forced = self.switches = 0
        self.min_green = None
        self.max_green = 0
        self.amber_ticks = 0

    def decide(self, request, current, age):
        target = safe_target(request, current, age)
        self.requests += 1
        self.overrides += int(target != request)
        self.forced += int(age >= FORCE_SWITCH_AGE and target != current)
        if target != current:
            if age < MIN_GREEN:
                raise RuntimeError("Minimum green violated")
            self.switches += 1
            self.min_green = age if self.min_green is None else min(self.min_green, age)
            self.max_green = max(self.max_green, age)
        return target
