"""Input preparation for an empty-plan baseline or an ETA-event replan."""
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path

from harbor_common.domain import (EPS, Assignment, Config, Scenario, Ship,
                                  Terminal, cost_breakdown, spatial_length, violations)


@dataclass
class Problem:
    scenario: Scenario
    config: Config
    mode: str
    objective: str
    ships: dict[str, Ship]
    frozen: set[str]
    event: dict | None
    transfer_times: dict[str, dict[str, float]]
    pre_storage: dict[str, float]

    @property
    def terminals(self):
        return {t.id: t for t in self.scenario.terminals}

    def transfer(self, sid, tid):
        preferred = self.ships[sid].preferred_terminal
        if preferred is None or preferred == tid:
            return 0.0
        return self.transfer_times.get(preferred, {}).get(tid, 0.0)

    def allowed_terminals(self, sid):
        s, cfg = self.ships[sid], self.config
        return [tid for tid, t in self.terminals.items()
                if spatial_length(s, cfg) <= t.length + EPS
                and s.draft + cfg.under_keel <= t.depth + EPS and s.qc <= t.qc_capacity]

    def cost(self, plan):
        project = cost_breakdown(plan, self.ships, self.scenario.baseline, self.config)
        paper = sum(self.ships[sid].priority * (
            a.end - self.ships[sid].eta + self.pre_storage.get(sid, 0.0)
            + self.transfer(sid, a.terminal_id)) for sid, a in plan.items())
        return dict(project=project, paper_core=paper,
                    objective=paper if self.objective == "paper" else project["total"])

    def validate(self, plan):
        errors = violations(plan, self.ships, self.terminals, self.config,
                            self.scenario.baseline, self.frozen)
        if set(plan) != set(self.ships):
            errors.append("incomplete-schedule")
        for sid, a in plan.items():
            if sid not in self.frozen and a.start < self.scenario.now - EPS:
                errors.append(f"past-start:{sid}")
        return errors


def read_problem(path, mode="replan", objective="project"):
    return prepare_problem(json.loads(Path(path).read_text(encoding="utf-8-sig")), mode, objective)


def prepare_problem(data, mode="replan", objective="project"):
    if mode not in ("baseline", "replan") or objective not in ("project", "paper"):
        raise ValueError("Unknown planning mode or objective")
    cfg = Config(**data.get("config", {}))
    if objective == "paper":
        # The paper uses latest departure as a hard constraint.
        cfg = replace(cfg, hard_etd=True)
    if mode == "baseline":
        # No old-plan deviation cost in initial planning.
        cfg = replace(cfg, time_change_weight=0.0, position_change_weight=0.0,
                      terminal_change_weight=0.0)
    records = [Assignment(**a) for a in data.get("assignments", [])]
    if len({a.ship_id for a in records}) != len(records):
        raise ValueError("Duplicate baseline assignments")
    qc_metadata = {"crane_hours", "cargo_teu", "productivity", "setup_hours", "min_qc", "max_qc"}
    scenario = Scenario([Terminal(**t) for t in data["terminals"]],
                        [Ship(**{k: v for k, v in s.items() if k not in qc_metadata}) for s in data["ships"]],
                        {a.ship_id: a for a in records}, data.get("now", 0.0), set(data.get("frozen", [])))
    scenario.check(cfg, require_complete=(mode == "replan"))
    frozen = set(scenario.frozen) | {
        sid for sid, a in scenario.baseline.items()
        if a.start <= scenario.now + EPS
        or (cfg.freeze_hours > 0 and a.start < scenario.now + cfg.freeze_hours - EPS)
    }
    ships = {s.id: s for s in scenario.ships}
    event = data.get("event") if mode == "replan" else None
    if mode == "replan":
        if not isinstance(event, dict) or event.get("ship_id") not in ships:
            raise ValueError("Replan requires event.ship_id and event.new_eta")
        sid, eta = event["ship_id"], float(event["new_eta"])
        if not math.isfinite(eta) or not 0 <= eta <= cfg.horizon:
            raise ValueError("ETA outside planning horizon")
        if sid in frozen and abs(ships[sid].eta - eta) > EPS:
            raise ValueError(f"ETA event targets frozen/completed ship: {sid}")
        ships[sid] = replace(ships[sid], eta=eta)
        event = dict(ship_id=sid, new_eta=eta)
    transfers = data.get("transfer_times", {})
    tids = {t.id for t in scenario.terminals}
    for source, destinations in transfers.items():
        if source not in tids or not isinstance(destinations, dict):
            raise ValueError("Invalid transfer-time matrix")
        for target, value in destinations.items():
            if target not in tids or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid transfer-time coefficient")
    pre_storage = data.get("pre_storage", {})
    if any(sid not in ships or not math.isfinite(v) or v < 0 for sid, v in pre_storage.items()):
        raise ValueError("Invalid pre_storage coefficient")
    return Problem(scenario, cfg, mode, objective, ships, frozen, event, transfers, pre_storage)
