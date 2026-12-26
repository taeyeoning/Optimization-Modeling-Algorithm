"""Clock-driven baseline with priority ordering, 10-step history and grid+wait.

An action decides the current arrived ship's berth at the current clock time.
Invalid berth actions become wait (Section 3.4). Each waiting ship is attempted
once per 15-minute tick. Completion releases both berth and QC resources.
"""
from collections import deque
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path

import numpy as np

from harbor_common.domain import (EPS, Assignment, Config, Scenario, Ship, Terminal,
                                  fits, spatial_length, violations)
from .settings import PaperSettings


@dataclass
class PaperObservation:
    berth: np.ndarray       # [history, sum(Nq)]
    dynamic: np.ndarray     # [history, ships*3]: P0 / Tw / R0
    static: np.ndarray      # [ships*3]: length / draft / duration
    target: np.ndarray      # [ships]: current decision vessel, explicit conditioning


def read_data(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


class PaperBaselineEnv:
    def __init__(self, data, settings=None):
        self.settings = settings or PaperSettings()
        s = self.settings
        if data.get("assignments") or data.get("frozen") or data.get("now", 0) != 0:
            raise ValueError("Paper baseline starts empty at time 0; use the replanning environment for a snapshot")
        self.terminals = {t.id: t for t in sorted((Terminal(**r) for r in data["terminals"]), key=lambda t: t.id)}
        self.ships = {v.id: v for v in sorted((Ship(**r) for r in data["ships"]), key=lambda v: v.id)}
        if len(self.terminals) != len(data["terminals"]) or len(self.ships) != len(data["ships"]):
            raise ValueError("Duplicate input IDs")
        source_config = Config(**data.get("config", {}))
        if "horizon" in data.get("config", {}) and abs(source_config.horizon - s.horizon) > EPS:
            raise ValueError("config.horizon must match paper_settings.horizon")
        self.config = replace(source_config, horizon=s.horizon, max_wait=s.horizon, hard_etd=True,
                              max_ships=max(source_config.max_ships, len(self.ships)), freeze_hours=0,
                              time_change_weight=0, position_change_weight=0, terminal_change_weight=0)
        Scenario(list(self.terminals.values()), list(self.ships.values()), {}).check(self.config, require_complete=False)
        self.ids = list(self.ships)
        self.transfer_times = data.get("transfer_times", {})
        coefficients = []
        for source, destinations in self.transfer_times.items():
            if source not in self.terminals or not isinstance(destinations, dict):
                raise ValueError("Invalid transfer matrix")
            for target, value in destinations.items():
                if target not in self.terminals or not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid transfer coefficient")
                coefficients.append(value)
        self.pre_storage = data.get("pre_storage", {})
        if any(sid not in self.ships or not math.isfinite(v) or v < 0 for sid, v in self.pre_storage.items()):
            raise ValueError("Invalid pre_storage data")
        self.G = s.reward_constant if s.reward_constant is not None else s.horizon + max(coefficients, default=0)
        if self.G < s.horizon + max(coefficients, default=0):
            raise ValueError("G must cover maximum horizon waiting + transfer to guarantee nonnegative allocation reward")
        self.actions = [(tid, j * s.berth_grid) for tid, t in self.terminals.items()
                        for j in range(math.ceil(t.length / s.berth_grid))]
        self.wait_action = len(self.actions)
        self.action_size = self.wait_action + 1
        self.max_length = max(t.length for t in self.terminals.values())
        self.max_depth = max(t.depth for t in self.terminals.values())
        self.static = np.asarray([value for v in self.ships.values() for value in (
            v.length / self.max_length, v.draft / self.max_depth, v.duration / s.horizon)], dtype=np.float32)
        self.berth_history = deque(maxlen=s.history_length)
        self.dynamic_history = deque(maxlen=s.history_length)

    def contract(self):
        return dict(format="paper_baseline_v1", ship_count=len(self.ships),
                    terminals=[vars(t) for t in self.terminals.values()],
                    action_map=[[tid, x] for tid, x in self.actions] + [["wait", None]],
                    G=self.G, settings=vars(self.settings), physical_config=asdict(self.config),
                    transfer_times=self.transfer_times, pre_storage=self.pre_storage)

    def reset(self):
        self.tick = 0
        self.now = 0.0
        self.plan = {}
        self.status = {sid: 0 for sid in self.ids}
        self.pending = []
        self.done = False
        self.failed = False
        self.reason = None
        self.decisions = 0
        self.invalid_actions = 0
        self.history = []
        self.berth_history.clear()
        self.dynamic_history.clear()
        for _ in range(self.settings.history_length - 1):
            self.berth_history.append(np.zeros(len(self.actions), dtype=np.float32))
            self.dynamic_history.append(np.zeros(3 * len(self.ids), dtype=np.float32))
        self._record_tick()
        self._set_round()
        if not self.pending and not self.done:
            self._advance_to_decision()
        return self.observe()

    def transfer(self, sid, tid):
        source = self.ships[sid].preferred_terminal
        if source is None or source == tid:
            return 0.0
        return float(self.transfer_times.get(source, {}).get(tid, 0))

    def _frames(self):
        berth = np.zeros(len(self.actions), dtype=np.float32)
        active = [a for a in self.plan.values() if a.start <= self.now + EPS and a.end > self.now + EPS]
        for k, (tid, x) in enumerate(self.actions):
            berth[k] = float(any(a.terminal_id == tid and a.x <= x + EPS
                                 and x < a.x + spatial_length(self.ships[a.ship_id], self.config) - EPS for a in active))
        dynamic = []
        for sid, ship in self.ships.items():
            a = self.plan.get(sid)
            wait = max(0, (a.start if a else self.now) - ship.eta) if ship.eta <= self.now + EPS else 0
            remaining = max(0, a.end - self.now) if a else 0
            dynamic.extend([self.status[sid] / 3, wait / self.settings.horizon, remaining / self.settings.horizon])
        return berth, np.asarray(dynamic, dtype=np.float32)

    def _record_tick(self, replace_current=False):
        berth, dynamic = self._frames()
        if replace_current:
            self.berth_history[-1] = berth
            self.dynamic_history[-1] = dynamic
        else:
            self.berth_history.append(berth)
            self.dynamic_history.append(dynamic)

    def _set_round(self):
        for sid, a in self.plan.items():
            self.status[sid] = 3 if a.end <= self.now + EPS else 2
        if len(self.plan) == len(self.ships) and all(a.end <= self.now + EPS for a in self.plan.values()):
            self.done = True
            self.pending = []
            return
        waiting = [v for sid, v in self.ships.items() if sid not in self.plan and v.eta <= self.now + EPS]
        missed = [v.id for v in waiting if self.now + v.duration > min(v.etd, self.settings.horizon) + EPS]
        if missed or self.now >= self.settings.horizon - EPS:
            self.done = self.failed = True
            self.reason = "Missed hard departure/horizon window: " + ",".join(missed)
            self.pending = []
            return
        self.pending = [v.id for v in sorted(waiting, key=lambda v: (-v.priority, v.eta, v.id))]

    def _advance_to_decision(self):
        while not self.pending and not self.done:
            self.tick += 1
            self.now = min(self.settings.horizon, self.tick * self.settings.time_step)
            self._set_round()  # Releases completed vessels before the new decision.
            self._record_tick()

    def observe(self):
        target = np.zeros(len(self.ids), dtype=np.float32)
        if self.pending and not self.done:
            target[self.ids.index(self.pending[0])] = 1
        return PaperObservation(np.stack(self.berth_history).copy(), np.stack(self.dynamic_history).copy(),
                                self.static.copy(), target)

    def proposal(self, action):
        if self.done or not self.pending or not 0 <= action < self.wait_action:
            return None
        sid = self.pending[0]
        tid, x = self.actions[action]
        v = self.ships[sid]
        a = Assignment(sid, tid, x, self.now, self.now + v.duration)
        return a if fits(a, self.plan, self.ships, self.terminals, self.config) else None

    def feasible_actions(self):
        return [action for action in range(self.wait_action) if self.proposal(action) is not None]

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode is terminal")
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)) or not 0 <= action < self.action_size:
            raise ValueError("Action outside fixed berth+wait action space")
        sid = self.pending[0]
        proposal = self.proposal(int(action))
        self.pending.pop(0)
        self.decisions += 1
        if proposal:
            self.plan[sid] = proposal
            self.status[sid] = 2
            reward = self.G - (self.now - self.ships[sid].eta + self.transfer(sid, proposal.terminal_id))
            kind = "berth"
        else:
            self.status[sid] = 1
            reward = self.settings.wait_reward
            kind = "wait" if action == self.wait_action else "invalid_as_wait"
            self.invalid_actions += int(kind == "invalid_as_wait")
        self.history.append(dict(time=self.now, ship_id=sid, action=int(action), kind=kind, reward=reward))
        self._record_tick(replace_current=True)
        if not self.pending:
            self._advance_to_decision()
        if self.failed:
            reward += self.settings.failure_reward
        return self.observe(), reward, self.done, self.info()

    def info(self):
        errors = violations(self.plan, self.ships, self.terminals, self.config)
        complete = len(self.plan) == len(self.ships)
        success = self.done and not self.failed and complete and not errors
        paper_cost = sum(self.ships[sid].priority * (a.end - self.ships[sid].eta
                         + self.transfer(sid, a.terminal_id) + self.pre_storage.get(sid, 0))
                         for sid, a in self.plan.items()) if complete and not errors else None
        return dict(success=success, failed=self.failed, reason=self.reason, now=self.now,
                    decisions=self.decisions, invalid_actions=self.invalid_actions, G=self.G,
                    cost_paper_core=paper_cost, validation_errors=errors,
                    assignments=[vars(a) for _, a in sorted(self.plan.items())] if success else None)
