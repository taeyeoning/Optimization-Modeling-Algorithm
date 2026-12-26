"""Paper grid+wait policy, reset from a snapshot with frozen reservations.

Planning time is a forecast clock. The controller's operational time does not
advance to the end of this forecast. No chain or empty-box action is used.
"""
from bisect import bisect_left
from collections import deque
from dataclasses import asdict, dataclass
import math

import numpy as np

from harbor_common.domain import EPS, cost_breakdown, qc_finish, spatial_length, violations
from .qc import allocate

SHIP_EXTRA = 24
TRIGGERS = ("berth_freed", "arrival", "qc_released", "eta_updated")


def action_map(terminals, grid):
    return [(tid, j * grid) for tid, t in sorted(terminals.items()) for j in range(math.ceil(t.length / grid))]


def frame(ships, plan, slots, max_vessels, terminals, actions, config, now):
    berth = np.zeros(len(actions), dtype=np.float32)
    # action_map is sorted by terminal and then by position.
    for sid, a in plan.items():
        if a.start <= now + EPS < a.end:
            left = bisect_left(actions, (a.terminal_id, a.x), key=lambda point: (point[0], point[1] + EPS))
            right = bisect_left(actions, (a.terminal_id, a.x + spatial_length(ships[sid], config) - EPS))
            berth[left:right] = 1
    dynamic = np.zeros((max_vessels, 3), dtype=np.float32)
    for k, sid in enumerate(slots):
        ship, a = ships[sid], plan.get(sid)
        if a and a.end <= now + EPS:
            status = 3
        elif a and a.start <= now + EPS:
            status = 2
        else:
            status = int(ship.eta < now - EPS)
        wait = max(0, (a.start if a and a.start <= now + EPS else now) - ship.eta) if ship.eta <= now + EPS else 0
        remain = max(0, a.end - now) if a and a.start <= now + EPS else 0
        dynamic[k] = status / 3, wait / config.horizon, remain / config.horizon
    return berth, dynamic.reshape(-1)


@dataclass
class Observation:
    berth: np.ndarray
    dynamic: np.ndarray
    static: np.ndarray
    target: np.ndarray
    extra: np.ndarray
    action_mask: np.ndarray | None


class ReplanEnvironment:
    def __init__(self, snapshot, trigger_types=(), conflict_ids=(), *, mask_actions=True):
        self.source = snapshot
        self.settings, self.experiment, self.config = snapshot.settings, snapshot.experiment, snapshot.config
        self.terminals = dict(sorted(snapshot.terminals.items()))
        self.ships, self.work, self.slots = dict(snapshot.ships), snapshot.work, list(snapshot.slots)
        self.origin = self.now = snapshot.now
        self.baseline = dict(snapshot.plan)
        self.frozen = snapshot.frozen()  # Fixed once at actual event time, not a sliding forecast lock.
        self.plan = {sid: a for sid, a in snapshot.plan.items() if sid in self.frozen}
        self.triggers, self.conflicts = set(trigger_types), set(conflict_ids)
        self.actions = action_map(self.terminals, self.settings.berth_grid)
        self.wait_action, self.action_size = len(self.actions), len(self.actions) + 1
        self.mask_actions = mask_actions
        self.max_len = max(t.length for t in self.terminals.values())
        self.max_depth = max(t.depth for t in self.terminals.values())
        self.max_qc = max(t.qc_capacity for t in self.terminals.values())
        self.extra_size = SHIP_EXTRA * self.experiment.max_vessels + 13 + len(self.terminals)
        self.berth_history, self.dynamic_history = deque(maxlen=self.settings.history_length), deque(maxlen=self.settings.history_length)
        # Only actual past observations are loaded. Future forecast frames are generated below.
        actual = [h for h in snapshot.observations if h["time"] < self.origin - EPS][-self.settings.history_length + 1:]
        for _ in range(self.settings.history_length - 1 - len(actual)):
            self.berth_history.append(np.zeros(len(self.actions), dtype=np.float32))
            self.dynamic_history.append(np.zeros(3 * self.experiment.max_vessels, dtype=np.float32))
        for h in actual:
            b, e = np.asarray(h["berth"], dtype=np.float32), np.asarray(h["dynamic"], dtype=np.float32)
            if b.shape != (len(self.actions),) or e.shape != (3 * self.experiment.max_vessels,) or not np.isfinite(b).all() or not np.isfinite(e).all():
                raise ValueError("Operational history/padding dimensions do not match this experiment")
            self.berth_history.append(b)
            self.dynamic_history.append(e)
        self.done = self.failed = False
        self.reason = None
        self.pending, self.history = [], []
        self.decisions = self.invalid_actions = 0
        self._record()
        self._round()
        if not self.pending and not self.done:
            self._advance()

    def contract(self):
        return self.contract_for(self.source)

    @staticmethod
    def contract_for(snapshot):
        terminals = dict(sorted(snapshot.terminals.items()))
        return dict(format="event_replan_v1", experiment=snapshot.experiment.record(),
                    settings=asdict(snapshot.settings), terminals=[asdict(t) for t in terminals.values()],
                    physical_config=asdict(snapshot.config),
                    action_count=len(action_map(terminals, snapshot.settings.berth_grid)) + 1,
                    extra_size=SHIP_EXTRA * snapshot.experiment.max_vessels + 13 + len(terminals),
                    transfer_times=snapshot.transfers, G=snapshot.G,
                    action_method="paper_grid_wait", qc_decision="rule_only")

    def _record(self, replace_current=False):
        b, e = frame(self.ships, self.plan, self.slots, self.experiment.max_vessels,
                     self.terminals, self.actions, self.config, self.now)
        if replace_current:
            self.berth_history[-1], self.dynamic_history[-1] = b, e
        else:
            self.berth_history.append(b)
            self.dynamic_history.append(e)

    def _round(self):
        if len(self.plan) == len(self.ships) and all(a.end <= self.now + EPS for a in self.plan.values()):
            self.done = True
            self.pending = []
            return
        waiting = [s for sid, s in self.ships.items() if sid not in self.plan and s.eta <= self.now + EPS]
        missed = [s.id for s in waiting if self.now + self.work[s.id].duration(self.work[s.id].max_qc)
                  > min(s.etd, self.config.horizon) + EPS]
        if missed or self.now >= self.config.horizon - EPS:
            self.done = self.failed = True
            self.reason = "Hard departure/horizon window missed: " + ",".join(missed)
            self.pending = []
            return
        self.pending = [s.id for s in sorted(waiting, key=lambda s: (-s.priority, s.eta, s.id))]

    def _advance(self):
        while not self.pending and not self.done:
            next_tick = (math.floor((self.now + EPS) / self.settings.time_step) + 1) * self.settings.time_step
            self.now = min(next_tick, self.config.horizon)
            self._round()
            self._record()

    def proposal(self, action):
        if self.done or not self.pending or not 0 <= action < self.wait_action:
            return None
        tid, x = self.actions[action]
        return allocate(self, self.pending[0], tid, x)

    def feasible_actions(self):
        return [a for a in range(self.wait_action) if self.proposal(a) is not None]

    def observe(self):
        n, h = self.experiment.max_vessels, self.config.horizon
        static, target, rows = np.zeros((n, 3), dtype=np.float32), np.zeros(n, dtype=np.float32), np.zeros((n, SHIP_EXTRA), dtype=np.float32)
        tids = list(self.terminals)
        tid_norm = lambda tid: tids.index(tid) / max(1, len(tids) - 1)
        selected = self.pending[0] if self.pending and not self.done else None
        for slot, sid in enumerate(self.slots):
            s, w, old, current = self.ships[sid], self.work[sid], self.baseline.get(sid), self.plan.get(sid)
            static[slot] = s.length / self.max_len, s.draft / self.max_depth, s.duration / h
            target[slot] = float(sid == selected)
            previous_eta = self.source.previous_eta.get(sid, s.eta)
            current_qc = s.qc if current and current.start <= self.now + EPS < qc_finish(current) else 0
            rows[slot] = [1, s.eta / h, s.etd / h, s.priority / 10,
                          w.min_qc / self.max_qc, w.max_qc / self.max_qc, current_qc / self.max_qc,
                          w.crane_hours / (h * self.max_qc), w.setup_hours / h,
                          previous_eta / h, (s.eta - previous_eta) / h,
                          float(old is not None), tid_norm(old.terminal_id) if old else 0,
                          old.x / self.max_len if old else 0, old.start / h if old else 0, old.end / h if old else 0,
                          float(current is not None), tid_norm(current.terminal_id) if current else 0,
                          current.x / self.max_len if current else 0, current.start / h if current else 0, current.end / h if current else 0,
                          float(sid in self.frozen), float(s.eta <= self.now + EPS), float(sid in self.conflicts)]
        global_features = [self.now / h, self.origin / h, self.experiment.freeze_hours / h,
                           len(self.slots) / n, len(self.pending) / n]
        global_features += [float(self.experiment.qc_policy == p) for p in ("max_available", "fixed", "proportional")]
        global_features += [self.experiment.fixed_qc / self.max_qc]
        global_features += [float(t in self.triggers) for t in TRIGGERS]
        for tid, t in self.terminals.items():
            used = sum(self.ships[sid].qc for sid, a in self.plan.items()
                       if a.terminal_id == tid and a.start <= self.now + EPS < qc_finish(a))
            global_features.append((t.qc_capacity - used) / t.qc_capacity)
        extra = np.concatenate((rows.reshape(-1), np.asarray(global_features, dtype=np.float32)))
        action_mask = None
        if self.mask_actions:
            action_mask = np.zeros(self.action_size, dtype=np.bool_)
            if selected is not None:
                action_mask[self.feasible_actions()] = True
            action_mask[self.wait_action] = True
        return Observation(np.stack(self.berth_history).copy(), np.stack(self.dynamic_history).copy(),
                           static.reshape(-1), target, extra, action_mask)

    def step(self, action, *, with_info=True):
        if self.done:
            raise RuntimeError("Terminal replanning forecast")
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)) or not 0 <= action < self.action_size:
            raise ValueError("Invalid action index")
        sid = self.pending[0]
        result = self.proposal(int(action))
        self.pending.pop(0)
        self.decisions += 1
        if result:
            assignment, ship = result
            self.plan[sid], self.ships[sid] = assignment, ship
            reward = self.source.G - (self.now - ship.eta + self.source.transfer(sid, assignment.terminal_id))
            kind, qc = "berth", ship.qc
        else:
            reward = self.settings.wait_reward
            kind = "wait" if action == self.wait_action else "invalid_as_wait"
            self.invalid_actions += int(kind == "invalid_as_wait")
            qc = None
        self.history.append(dict(time=self.now, ship_id=sid, action=int(action), kind=kind,
                                 qc=qc, reward=reward))
        self._record(replace_current=True)
        if not self.pending:
            self._advance()
        if self.failed:
            reward += self.settings.failure_reward
        return self.observe(), reward, self.done, self.info() if with_info else None

    def info(self):
        errors = violations(self.plan, self.ships, self.terminals, self.config, self.baseline, self.frozen)
        complete = set(self.plan) == set(self.ships)
        success = self.done and not self.failed and complete and not errors
        return dict(success=success, failed=self.failed, reason=self.reason, frozen=sorted(self.frozen),
                    decisions=self.decisions, invalid_actions=self.invalid_actions,
                    operational_time=self.origin, forecast_time=self.now,
                    action_method="paper_grid_wait", qc_policy=self.experiment.qc_policy,
                    G=self.source.G, validation_errors=errors, history=self.history,
                    metrics=cost_breakdown(self.plan, self.ships, self.baseline, self.config) if success else None,
                    assignments=[asdict(a) for _, a in sorted(self.plan.items())] if success else None)
