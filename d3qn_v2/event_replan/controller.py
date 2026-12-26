"""Event triggers, transactional forecast publication, and operational clock.

In the offline runner, a forecast is assumed executed until an explicit event
changes it. Live integration must supply actual arrivals/releases/snapshots.
"""
from bisect import bisect_left
from copy import deepcopy
from dataclasses import asdict, replace
import math

from harbor_common.domain import EPS, overlaps, qc_finish, qc_overloads, spatial_length, violations
from .environment import ReplanEnvironment, action_map, frame


class FrozenConflict(ValueError):
    pass


def heuristic(env, state):
    if not env.pending:
        return env.wait_action
    sid = env.pending[0]
    transfers = {tid: env.source.transfer(sid, tid) for tid in env.terminals}
    # For a fixed QC allocation the leftmost feasible grid point is the quay
    # origin or the first point past a spatial blocker. QC feasibility is
    # independent of position at that terminal and time.
    positions = [(tid, 0) for tid in env.terminals]
    positions.extend((a.terminal_id, a.x + spatial_length(env.ships[k], env.config) - EPS)
                     for k, a in env.plan.items() if a.end > env.now + EPS)
    indices = set()
    for tid, x in positions:
        index = bisect_left(env.actions, (tid, x))
        if index < env.wait_action and env.actions[index][0] == tid:
            indices.add(index)
    ordered = sorted(indices, key=lambda action: (transfers[env.actions[action][0]], action))
    return next((action for action in ordered if env.proposal(action) is not None), env.wait_action)


class Controller:
    def __init__(self, snapshot, choose=None, on_transition=None, *, mask_actions=True, on_episode=None):
        self.snapshot = snapshot
        self.choose = choose or heuristic
        self.on_transition = on_transition
        self.on_episode = on_episode
        self.mask_actions = choose is not None and mask_actions
        self.results = []
        self.episodes = 0
        self.failed = False
        self.automatic_events = True
        self.last_environment = None
        self.capture(snapshot.now)

    def capture(self, time):
        s = self.snapshot
        actions = action_map(s.terminals, s.settings.berth_grid)
        b, e = frame(s.ships, s.plan, s.slots, s.experiment.max_vessels,
                     s.terminals, actions, s.config, time)
        row = dict(time=time, berth=b.tolist(), dynamic=e.tolist())
        if s.observations and abs(s.observations[-1]["time"] - time) <= EPS:
            s.observations[-1] = row
        else:
            s.observations.append(row)
        s.observations[:] = s.observations[-s.settings.history_length:]

    def _move_time(self, time):
        s = self.snapshot
        if not math.isfinite(time) or time < s.now - EPS or time > s.settings.horizon + EPS:
            raise ValueError("Events must be chronological and inside the horizon")
        step = s.settings.time_step
        tick = (math.floor((s.now + EPS) / step) + 1) * step
        while tick < time - EPS:
            self.capture(tick)
            tick += step
        s.now = float(time)
        self.capture(time)

    def _next_auto(self):
        s = self.snapshot
        candidates = [v.eta for sid, v in s.ships.items() if sid not in s.arrived and v.eta >= s.now - EPS]
        candidates += [a.end for sid, a in s.plan.items() if sid not in s.completed and a.end >= s.now - EPS]
        candidates += [qc_finish(a) for sid, a in s.plan.items() if sid not in s.qc_released and qc_finish(a) >= s.now - EPS]
        return min(candidates, default=None)

    def advance_before(self, time, *, episode_limit=None):
        """Process strict earlier automatic arrivals and resource completions."""
        while not self.failed and self.episodes != episode_limit:
            nxt = self._next_auto()
            if nxt is None or nxt >= time - EPS:
                break
            self.handle_many([dict(type="automatic", time=nxt)])

    def _due(self):
        s = self.snapshot
        triggers, arrived, departed, freed_qc = set(), [], [], []
        for sid, ship in s.ships.items():
            if sid not in s.arrived and ship.eta <= s.now + EPS:
                s.arrived.add(sid)
                arrived.append(sid)
                triggers.add("arrival")
        for sid, a in s.plan.items():
            if sid not in s.completed and a.end <= s.now + EPS:
                s.completed.add(sid)
                departed.append(sid)
                triggers.add("berth_freed")
            if sid not in s.qc_released and qc_finish(a) <= s.now + EPS:
                s.qc_released.add(sid)
                freed_qc.append(sid)
                triggers.add("qc_released")
        return triggers, dict(arrivals=arrived, departures=departed, qc_releases=freed_qc)

    def _arrival(self, event):
        s = self.snapshot
        record = event.get("ship")
        sid = event.get("ship_id", record.get("id") if record else None)
        if record and record.get("id") != sid:
            raise ValueError("Arrival ship_id does not match ship.id")
        if sid not in s.ships:
            if record is None:
                raise ValueError("New arrival requires a ship record")
            record = dict(record, eta=s.now)
            s.add_ship(record)
            # Reuse entity validation without requiring an old assignment.
            from harbor_common.domain import Scenario
            Scenario(list(s.terminals.values()), list(s.ships.values()), s.plan, s.now,
                     s.explicit_frozen).check(s.config, require_complete=False)
            s.previous_eta[sid] = s.ships[sid].eta
        if sid in s.arrived:
            return False
        ship = s.ships[sid]
        s.previous_eta[sid] = ship.eta
        s.ships[sid] = replace(ship, eta=s.now)
        s.arrived.add(sid)
        return True

    def _release(self, event, berth):
        s = self.snapshot
        sid = event.get("ship_id")
        if sid not in s.plan:
            raise ValueError("Release event requires a known assigned ship_id")
        a = s.plan[sid]
        released_count = event.get("released_qc", event.get("count", s.ships[sid].qc))
        if not berth and released_count != s.ships[sid].qc:
            raise ValueError("qc_released releases that ship's full QC allocation; partial releases need a corrected snapshot")
        if s.now <= a.start + EPS:
            raise ValueError("Cannot release a ship before it has worked")
        if berth:
            if sid in s.completed:
                return set()
            s.plan[sid] = replace(a, end=s.now, qc_end=min(qc_finish(a), s.now))
            s.ships[sid] = replace(s.ships[sid], duration=s.now - a.start)
            s.completed.add(sid)
            s.qc_released.add(sid)
            return {"berth_freed", "qc_released"}
        if sid in s.qc_released:
            return set()
        if s.now > a.end + EPS:
            raise ValueError("QC release after berth departure requires a corrected operational snapshot")
        # A cargo-operation completion can free cranes before berth cleanup ends.
        s.plan[sid] = replace(a, qc_end=s.now)
        s.qc_released.add(sid)
        return {"qc_released"}

    def _eta(self, event):
        s = self.snapshot
        sid, eta = event.get("ship_id"), float(event["new_eta"])
        if sid not in s.ships or not math.isfinite(eta) or not 0 <= eta <= s.settings.horizon:
            raise ValueError("Unknown ETA vessel or invalid ETA")
        ship = s.ships[sid]
        if sid in s.arrived or abs(ship.eta - eta) <= EPS:
            return None  # Actual arrival takes precedence over subsequent predictions.
        old = s.plan.get(sid)
        if old and sid in s.frozen() and eta > old.start + EPS:
            raise FrozenConflict(f"Updated ETA misses frozen reservation for {sid}; reservation is not moved")
        s.previous_eta[sid] = ship.eta
        s.ships[sid] = replace(ship, eta=eta)
        if old:
            start = max(old.start, eta)
            delta = start - old.start
            s.plan[sid] = replace(old, start=start, end=old.end + delta,
                                  qc_end=None if old.qc_end is None else old.qc_end + delta)
        return sid

    def _conflicts(self, changed):
        s = self.snapshot
        conflicts = set()
        for sid in changed:
            a = s.plan.get(sid)
            if a is not None:
                for other, b in s.plan.items():
                    if other != sid and overlaps(a, b, s.ships, s.config):
                        conflicts.update((sid, other))
        for _, _, _, active in qc_overloads(s.plan, s.ships, s.terminals):
            ids = {a.ship_id for a in active}
            if ids & set(changed):
                conflicts.update(ids)
        return conflicts

    def _forecast(self, triggers, conflicts):
        s = self.snapshot
        env = self.last_environment = ReplanEnvironment(s, triggers, conflicts, mask_actions=self.mask_actions)
        state = env.observe()
        total_reward = 0.0
        while not env.done:
            action = self.choose(env, state)
            nxt, reward, done, _ = env.step(action, with_info=False)
            total_reward += reward
            if self.on_transition is not None:
                self.on_transition(env, state, action, reward, nxt, done)
            state = nxt
        result = env.info()
        result["episode_reward"] = total_reward
        if result["success"]:
            s.plan, s.ships = dict(env.plan), dict(env.ships)
        return result

    def handle_many(self, events):
        if self.failed:
            raise RuntimeError("Controller stopped after an unresolved planning failure")
        if not events:
            raise ValueError("Empty event batch")
        times = [float(e.get("time", self.snapshot.now)) for e in events]
        if any(abs(t - times[0]) > EPS for t in times):
            raise ValueError("handle_many requires equal-time events")
        # Reject malformed/unknown events before touching any operational state.
        allowed = {"arrival", "eta_updated", "berth_freed", "qc_released", "automatic", "replan"}
        if any(e.get("type") not in allowed for e in events):
            raise ValueError("Unsupported event type")
        self._move_time(times[0])
        triggers, changed = set(), set()
        row = dict(time=self.snapshot.now, events=deepcopy(events), triggered=False,
                   trigger_types=[], conflicts=[], success=True)
        try:
            order = {"berth_freed": 0, "qc_released": 1, "arrival": 2, "eta_updated": 3, "automatic": 4, "replan": 5}
            for event in sorted(events, key=lambda e: order[e["type"]]):
                kind = event["type"]
                if kind == "arrival":
                    if self._arrival(event):
                        triggers.add("arrival")
                elif kind in ("berth_freed", "qc_released"):
                    triggers |= self._release(event, kind == "berth_freed")
                elif kind == "eta_updated":
                    sid = self._eta(event)
                    if sid:
                        changed.add(sid)
                elif kind == "replan":
                    triggers.add("manual")
            due, detail = self._due() if self.automatic_events else (set(), dict(arrivals=[], departures=[], qc_releases=[]))
            triggers |= due
            conflicts = self._conflicts(changed)
            if conflicts:
                triggers.add("eta_updated")
            row.update(trigger_types=sorted(triggers), conflicts=sorted(conflicts), automatic=detail,
                       eta_updates=sorted(changed), triggered=bool(triggers))
            if triggers:
                result = self._forecast(triggers, conflicts)
                self.episodes += 1
                row["planning"] = result
                row["success"] = result["success"]
                if not result["success"]:
                    self.failed = True
            else:
                # Nonconflicting ETA changes receive only a local time shift.
                errors = self.snapshot.validate()
                if errors:
                    row.update(success=False, reason="ETA shift is infeasible without a triggered repair", validation_errors=errors)
                    self.failed = True
            self.capture(self.snapshot.now)
        except FrozenConflict as error:
            row.update(success=False, reason=str(error), status="frozen_eta_conflict")
            self.failed = True
        self.results.append(row)
        if self.on_episode is not None and "planning" in row:
            self.on_episode(row["planning"])
        return row

    def run(self, events, until=None, automatic=True, *, max_episodes=None):
        if max_episodes is not None and max_episodes < 0:
            raise ValueError("max_episodes must be nonnegative")
        self.automatic_events = automatic
        episode_limit = self.episodes + max_episodes if max_episodes is not None else None
        events = [dict(e) for e in events]
        if any(float(b.get("time", self.snapshot.now)) < float(a.get("time", self.snapshot.now)) - EPS
               for a, b in zip(events, events[1:])):
            raise ValueError("Input events must be in chronological order")
        index = 0
        while index < len(events) and not self.failed and self.episodes != episode_limit:
            time = float(events[index].get("time", self.snapshot.now))
            if automatic:
                self.advance_before(time, episode_limit=episode_limit)
                if self.failed or self.episodes == episode_limit:
                    break
            group = []
            while index < len(events) and abs(float(events[index].get("time", self.snapshot.now)) - time) <= EPS:
                group.append(events[index])
                index += 1
            self.handle_many(group)
        if until is not None and not self.failed and self.episodes != episode_limit:
            if automatic:
                self.advance_before(float(until) + EPS * 2, episode_limit=episode_limit)
            if not self.failed and self.episodes != episode_limit:
                self._move_time(float(until))
        report = self.report()
        if self.episodes == episode_limit:
            report["truncated_by_episode_budget"] = index < len(events) or (
                until is not None and self.snapshot.now < float(until) - EPS
            )
        return report

    def report(self):
        s = self.snapshot
        errors = s.validate()
        complete = set(s.plan) == set(s.ships)
        success = not self.failed and not errors and complete
        return dict(success=success, failed=self.failed,
                    validation_errors=errors, operational_time=s.now,
                    experiment=s.experiment.record(), paper_settings=asdict(s.settings),
                    slots={sid: k for k, sid in enumerate(s.slots)},
                    qc_allocations={sid: dict(qc=ship.qc, duration=ship.duration,
                                              crane_hours=s.work[sid].crane_hours,
                                              min_qc=s.work[sid].min_qc, max_qc=s.work[sid].max_qc)
                                    for sid, ship in s.ships.items()},
                    events=self.results, assignments=[asdict(a) for _, a in sorted(s.plan.items())] if success else None,
                    snapshot=s.export() if success else None)
