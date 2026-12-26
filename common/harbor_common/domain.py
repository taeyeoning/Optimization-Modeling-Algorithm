"""Immutable input records, exact rectangle constraints and schedule costs.

Units: hours, metres, and integer cranes. Occupancy intervals are half-open;
touching edges do not overlap. Safety allowance is added to vessel length.
"""
from dataclasses import dataclass, field
from itertools import combinations
import math

EPS = 1e-8


@dataclass(frozen=True)
class Terminal:
    id: str
    length: float
    depth: float
    qc_capacity: int


@dataclass(frozen=True)
class Ship:
    id: str
    eta: float
    length: float
    draft: float
    duration: float
    etd: float
    qc: int = 1
    priority: float = 1.0
    preferred_terminal: str | None = None


@dataclass(frozen=True)
class Assignment:
    ship_id: str
    terminal_id: str
    x: float
    start: float
    end: float
    qc_end: float | None = None  # Actual QC release can precede berth departure.


@dataclass(frozen=True)
class Config:
    horizon: float = 168.0
    max_wait: float = 48.0
    freeze_hours: float = 0.0
    safety_ratio: float = 0.0
    under_keel: float = 0.0
    hard_etd: bool = False
    wait_weight: float = 1.0
    delay_weight: float = 2.0
    time_change_weight: float = 0.5
    position_change_weight: float = 0.1  # per 100 m
    terminal_change_weight: float = 2.0
    transfer_weight: float = 0.0
    max_candidates: int = 32
    max_ships: int = 128
    max_chain: int = 32
    max_repair_iterations: int = 512
    max_candidate_trials: int = 4096
    failure_penalty: float = 1000.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if isinstance(value, (float, int)) and (not math.isfinite(value) or value < 0):
                raise ValueError(f"Invalid configuration {name}={value}")
        for name in ("max_candidates", "max_ships", "max_chain", "max_repair_iterations", "max_candidate_trials"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_candidates < 2 or self.horizon <= 0:
            raise ValueError("Need at least two candidate slots and a positive horizon")


@dataclass
class Scenario:
    terminals: list[Terminal]
    ships: list[Ship]
    baseline: dict[str, Assignment]
    now: float = 0.0
    frozen: set[str] = field(default_factory=set)

    def check(self, cfg: Config, require_complete: bool = True):
        if not math.isfinite(self.now) or self.now < 0 or self.now > cfg.horizon:
            raise ValueError("now must lie within the planning horizon")
        if not self.terminals or not self.ships or len(self.ships) > cfg.max_ships:
            raise ValueError("Empty inputs or max_ships exceeded")
        for records in (self.terminals, self.ships):
            if len({r.id for r in records}) != len(records):
                raise ValueError("Duplicate IDs")
        for t in self.terminals:
            if not t.id or any(not math.isfinite(v) or v <= 0 for v in (t.length, t.depth, t.qc_capacity)):
                raise ValueError(f"Invalid terminal {t.id}")
            if not isinstance(t.qc_capacity, int) or isinstance(t.qc_capacity, bool):
                raise ValueError("QC capacity must be integer")
        for s in self.ships:
            values = (s.eta, s.length, s.draft, s.duration, s.etd, s.qc, s.priority)
            if not s.id or any(not math.isfinite(v) or v < 0 for v in values):
                raise ValueError(f"Invalid ship {s.id}")
            if min(s.length, s.duration, s.qc, s.priority) <= 0 or not isinstance(s.qc, int) or isinstance(s.qc, bool):
                raise ValueError(f"Invalid ship length/duration/QC/priority: {s.id}")
            if s.preferred_terminal is not None and s.preferred_terminal not in {t.id for t in self.terminals}:
                raise ValueError(f"Unknown preferred terminal: {s.id}")
        known_ships = {s.id for s in self.ships}
        if require_complete and set(self.baseline) != known_ships:
            raise ValueError("Baseline must contain exactly one assignment per ship")
        if not set(self.baseline) <= known_ships:
            raise ValueError("Unknown ship in baseline assignments")
        if not self.frozen <= set(self.baseline):
            raise ValueError("Unknown explicitly frozen ship")
        errors = violations(self.baseline, {s.id: s for s in self.ships},
                            {t.id: t for t in self.terminals}, cfg)
        if errors:
            raise ValueError("Invalid baseline: " + "; ".join(errors[:8]))


def spatial_length(s: Ship, cfg: Config) -> float:
    return s.length * (1.0 + cfg.safety_ratio)


def time_overlap(a: Assignment, b: Assignment) -> bool:
    return a.start < b.end - EPS and b.start < a.end - EPS


def qc_finish(a: Assignment) -> float:
    return a.end if a.qc_end is None else a.qc_end


def overlaps(a: Assignment, b: Assignment, ships: dict[str, Ship], cfg: Config) -> bool:
    return (a.terminal_id == b.terminal_id and time_overlap(a, b)
            and a.x < b.x + spatial_length(ships[b.ship_id], cfg) - EPS
            and b.x < a.x + spatial_length(ships[a.ship_id], cfg) - EPS)


def assignment_errors(a: Assignment, s: Ship, t: Terminal, cfg: Config) -> list[str]:
    errors = []
    if any(not math.isfinite(v) for v in (a.x, a.start, a.end)):
        return [f"nonfinite:{s.id}"]
    if a.x < -EPS or a.x + spatial_length(s, cfg) > t.length + EPS:
        errors.append(f"length:{s.id}")
    if s.draft + cfg.under_keel > t.depth + EPS:
        errors.append(f"depth:{s.id}")
    if a.start < s.eta - EPS:
        errors.append(f"eta:{s.id}")
    if abs(a.end - a.start - s.duration) > EPS:
        errors.append(f"duration:{s.id}")
    if a.end > cfg.horizon + EPS or a.start - s.eta > cfg.max_wait + EPS:
        errors.append(f"window:{s.id}")
    if cfg.hard_etd and a.end > s.etd + EPS:
        errors.append(f"etd:{s.id}")
    if s.qc > t.qc_capacity:
        errors.append(f"qc:{s.id}")
    if a.qc_end is not None and (not math.isfinite(a.qc_end) or a.qc_end < a.start - EPS or a.qc_end > a.end + EPS):
        errors.append(f"qc_release:{s.id}")
    return errors


def qc_overloads(plan: dict[str, Assignment], ships: dict[str, Ship], terminals: dict[str, Terminal]):
    """Return overloaded open intervals using an exact event sweep (no time grid)."""
    for tid, t in terminals.items():
        entries = [a for a in plan.values() if a.terminal_id == tid]
        times = sorted({v for a in entries for v in (a.start, qc_finish(a))})
        for lo, hi in zip(times, times[1:]):
            if hi - lo <= EPS:
                continue
            mid = (lo + hi) / 2
            active = [a for a in entries if a.start <= mid < qc_finish(a)]
            if sum(ships[a.ship_id].qc for a in active) > t.qc_capacity:
                yield tid, lo, hi, active


def fits(a, plan, ships, terminals, cfg):
    """Check insertion into an already feasible plan in O(N log N).

    Existing pairwise constraints need not be rechecked for every candidate.
    Releases precede acquisitions at equal timestamps (half-open intervals).
    """
    s, t = ships[a.ship_id], terminals[a.terminal_id]
    if assignment_errors(a, s, t, cfg):
        return False
    events = [(a.start, s.qc), (qc_finish(a), -s.qc)] if qc_finish(a) > a.start + EPS else []
    for other in plan.values():
        if overlaps(a, other, ships, cfg):
            return False
        if other.terminal_id == a.terminal_id and a.start < qc_finish(other) - EPS and other.start < qc_finish(a) - EPS:
            qc = ships[other.ship_id].qc
            events.extend(((max(a.start, other.start), qc), (min(qc_finish(a), qc_finish(other)), -qc)))
    total = 0
    for _, delta in sorted(events):
        total += delta
        if total > t.qc_capacity:
            return False
    return True


def violations(plan, ships, terminals, cfg, reference=None, frozen=frozenset()) -> list[str]:
    errors = []
    for sid, a in plan.items():
        if sid not in ships or a.ship_id != sid or a.terminal_id not in terminals:
            errors.append(f"unknown-assignment:{sid}")
            continue
        errors.extend(assignment_errors(a, ships[sid], terminals[a.terminal_id], cfg))
    # Do not dereference malformed records below.
    if any(e.startswith("unknown-assignment") for e in errors):
        return errors
    for a, b in combinations(plan.values(), 2):
        if overlaps(a, b, ships, cfg):
            errors.append(f"overlap:{a.ship_id}:{b.ship_id}")
    for tid, lo, hi, _ in qc_overloads(plan, ships, terminals):
        errors.append(f"qc:{tid}:{lo:g}-{hi:g}")
    if reference is not None:
        for sid in frozen:
            if plan.get(sid) != reference.get(sid):
                errors.append(f"frozen:{sid}")
    return errors


def cost_breakdown(plan, ships, baseline, cfg) -> dict[str, float]:
    values = dict(wait=0.0, delay=0.0, time_change=0.0, position_change=0.0,
                  terminal_change=0.0, transfer=0.0)
    for sid, a in plan.items():
        s, old = ships[sid], baseline.get(sid)
        values["wait"] += s.priority * max(0.0, a.start - s.eta)
        values["delay"] += s.priority * max(0.0, a.end - s.etd)
        if old:
            values["time_change"] += abs(a.start - old.start)
            values["position_change"] += abs(a.x - old.x) / 100
            values["terminal_change"] += float(a.terminal_id != old.terminal_id)
        values["transfer"] += float(s.preferred_terminal is not None and a.terminal_id != s.preferred_terminal)
    values["total"] = sum(v * getattr(cfg, k + "_weight") for k, v in values.items())
    return values
