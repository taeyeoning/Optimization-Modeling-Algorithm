"""Operational snapshot and stable padded ship slots."""
from dataclasses import asdict, dataclass, fields, replace
import math

from harbor_common.domain import EPS, Assignment, Config, Scenario, Ship, Terminal, qc_finish, violations


@dataclass(frozen=True)
class Work:
    crane_hours: float
    min_qc: int
    max_qc: int
    productivity: float = 72.0
    setup_hours: float = 0.0

    def duration(self, qc):
        return self.setup_hours + self.crane_hours / qc


def vessel(record):
    raw = dict(record)
    known = {f.name for f in fields(Ship)} | {"crane_hours", "cargo_teu", "productivity", "setup_hours", "min_qc", "max_qc"}
    if set(raw) - known:
        raise ValueError("Unknown ship fields: " + ",".join(sorted(set(raw) - known)))
    qc = raw.get("qc", 1)
    productivity = raw.get("productivity", 72.0)
    setup = raw.get("setup_hours", 0.0)
    if not math.isfinite(productivity) or productivity <= 0 or not math.isfinite(setup) or setup < 0:
        raise ValueError("Invalid productivity or setup_hours")
    if isinstance(qc, bool) or not isinstance(qc, int) or qc < 1:
        raise ValueError("QC count must be a positive integer")
    if "crane_hours" in raw:
        work = raw["crane_hours"]
        if "cargo_teu" in raw and not math.isclose(work * productivity, raw["cargo_teu"], rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError("cargo_teu and crane_hours disagree")
    elif "cargo_teu" in raw:
        work = raw["cargo_teu"] / productivity
    elif "duration" in raw:
        work = (raw["duration"] - setup) * qc
    else:
        raise ValueError("Need duration, crane_hours, or cargo_teu")
    if not math.isfinite(work) or work <= 0:
        raise ValueError("Workload must be positive")
    lo, hi = raw.get("min_qc", 1), raw.get("max_qc", qc)
    if any(isinstance(n, bool) or not isinstance(n, int) for n in (lo, hi)) or not 1 <= lo <= hi:
        raise ValueError("Invalid min_qc / max_qc")
    spec = Work(float(work), lo, hi, productivity, setup)
    raw.setdefault("duration", spec.duration(qc))
    ship = Ship(**{f.name: raw[f.name] for f in fields(Ship) if f.name in raw})
    return ship, spec


class Snapshot:
    def __init__(self, data, experiment, settings):
        self.experiment, self.settings = experiment, settings
        self.terminals = {t.id: t for t in (Terminal(**r) for r in data["terminals"])}
        if len(self.terminals) != len(data["terminals"]):
            raise ValueError("Duplicate terminals")
        self.ships, self.work, self.slots = {}, {}, []
        for row in data["ships"]:
            self.add_ship(row)
        if "slots" in data:
            if len(data["slots"]) != len(self.slots) or set(data["slots"]) != set(self.slots):
                raise ValueError("Saved slots must identify every registered ship exactly once")
            self.slots = list(data["slots"])
        entries = [Assignment(**a) for a in data.get("assignments", [])]
        if len({a.ship_id for a in entries}) != len(entries):
            raise ValueError("Duplicate assignments")
        self.plan = {a.ship_id: a for a in entries}
        if any(not self.work[sid].min_qc <= self.ships[sid].qc <= self.work[sid].max_qc
               for sid in self.plan if sid in self.ships):
            raise ValueError("A reserved/active ship's QC count violates its min_qc/max_qc")
        self.now = float(data.get("now", 0))
        self.explicit_frozen = set(data.get("frozen", []))
        source = Config(**data.get("config", {}))
        self.config = replace(source, horizon=settings.horizon, max_wait=settings.horizon,
                              hard_etd=True, freeze_hours=experiment.freeze_hours,
                              max_ships=experiment.max_vessels)
        Scenario(list(self.terminals.values()), list(self.ships.values()), self.plan, self.now,
                 self.explicit_frozen).check(self.config, require_complete=False)
        self.transfers = data.get("transfer_times", {})
        coefficients = []
        for source, destinations in self.transfers.items():
            if source not in self.terminals or not isinstance(destinations, dict):
                raise ValueError("Invalid transfer matrix")
            for dest, value in destinations.items():
                if dest not in self.terminals or not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid transfer coefficient")
                coefficients.append(value)
        self.G = settings.reward_constant if settings.reward_constant is not None else settings.horizon + max(coefficients, default=0)
        if self.G < settings.horizon + max(coefficients, default=0):
            raise ValueError("G must cover horizon waiting plus maximum transfer")
        self.previous_eta = {sid: s.eta for sid, s in self.ships.items()}
        self.arrived = {sid for sid, s in self.ships.items() if s.eta <= self.now + EPS}
        self.completed = {sid for sid, a in self.plan.items() if a.end <= self.now + EPS}
        self.qc_released = {sid for sid, a in self.plan.items() if qc_finish(a) <= self.now + EPS}
        self.observations = list(data.get("observations", []))
        if any(not isinstance(row, dict) or not math.isfinite(row.get("time", float("nan")))
               or row["time"] > self.now + EPS for row in self.observations):
            raise ValueError("History must contain actual observations at or before now")
        if any(b["time"] < a["time"] - EPS for a, b in zip(self.observations, self.observations[1:])):
            raise ValueError("Operational history must be chronological")

    def add_ship(self, record):
        ship, work = vessel(record)
        if ship.id in self.ships:
            raise ValueError(f"Duplicate/new arrival ID already exists: {ship.id}")
        if len(self.slots) >= self.experiment.max_vessels:
            raise ValueError("max_vessels exceeded; increase padding capacity before training")
        self.ships[ship.id], self.work[ship.id] = ship, work
        self.slots.append(ship.id)  # Never reorder existing slots when new IDs arrive.

    def frozen(self):
        return self.explicit_frozen | {sid for sid, a in self.plan.items()
                                      if a.start <= self.now + self.experiment.freeze_hours + EPS}

    def transfer(self, sid, tid):
        preferred = self.ships[sid].preferred_terminal
        return 0.0 if preferred is None or preferred == tid else self.transfers.get(preferred, {}).get(tid, 0.0)

    def validate(self):
        return violations(self.plan, self.ships, self.terminals, self.config)

    def export(self):
        ships = []
        for sid in self.slots:
            row = asdict(self.ships[sid])
            row.update(asdict(self.work[sid]))
            ships.append(row)
        return dict(now=self.now, ships=ships, terminals=[asdict(t) for t in self.terminals.values()],
                    assignments=[asdict(a) for _, a in sorted(self.plan.items())],
                    frozen=sorted(self.explicit_frozen), config=asdict(self.config),
                    transfer_times=self.transfers, experiment=self.experiment.record(),
                    slots=list(self.slots), observations=self.observations)
