"""One ETA event per episode, one affected vessel per policy decision.

A chain action includes deterministic repair of displaced reservations. Those
vessels are then queued for their own policy decisions. Previously decided
vessels are locked, so the episode terminates in at most N decisions.
"""
from dataclasses import dataclass, replace
import math
import numpy as np

from .candidates import generate_candidates
from .domain import EPS, Config, Scenario, cost_breakdown, violations

CANDIDATE_FEATURES = 15
SHIP_FEATURES = 20


@dataclass
class Observation:
    context: np.ndarray
    candidates: np.ndarray
    mask: np.ndarray


class ReplanEnv:
    def __init__(self, config: Config | None = None):
        self.cfg = config or Config()

    def reset(self, scenario: Scenario, ship_id: str, new_eta: float) -> Observation:
        scenario.check(self.cfg)
        if ship_id not in scenario.baseline or not math.isfinite(new_eta) or not 0 <= new_eta <= self.cfg.horizon:
            raise ValueError("Unknown event ship or ETA outside horizon")
        self.ships = {s.id: s for s in scenario.ships}
        self.terminals = {t.id: t for t in sorted(scenario.terminals, key=lambda t: t.id)}
        self.ship_order = sorted(self.ships)
        self.baseline = dict(scenario.baseline)
        self.plan = dict(self.baseline)
        self.now = scenario.now
        self.frozen = set(scenario.frozen) | {
            sid for sid, a in self.plan.items()
            if a.start <= self.now + EPS or (self.cfg.freeze_hours > 0 and a.start < self.now + self.cfg.freeze_hours - EPS)
        }
        changed = abs(new_eta - self.ships[ship_id].eta) > EPS
        if changed and ship_id in self.frozen:
            raise ValueError(f"ETA event targets frozen/completed ship: {ship_id}; supply a corrected operational snapshot")
        self.ships[ship_id] = replace(self.ships[ship_id], eta=new_eta)
        self.pending = [ship_id] if changed else []
        self.decided = set()
        self.steps = 0
        self.failed = False
        self.reason = None
        self.history = []
        self.initial_cost = self.cost()["total"]
        self._refresh()
        return self.observe()

    def cost(self):
        return cost_breakdown(self.plan, self.ships, self.baseline, self.cfg)

    @property
    def done(self):
        return self.failed or not self.pending

    def _refresh(self):
        self.candidates = []
        if self.done:
            return
        self.candidates = generate_candidates(
            self.pending[0], self.plan, self.ships, self.terminals, self.baseline,
            self.cfg, self.frozen | self.decided, self.now)
        if not self.candidates:
            self.failed = True
            self.reason = "No feasible candidate within search/window/chain limits"

    def observe(self):
        cfg = self.cfg
        h = cfg.horizon
        max_len = max(t.length for t in self.terminals.values())
        max_depth = max(t.depth for t in self.terminals.values())
        max_qc = max(t.qc_capacity for t in self.terminals.values())
        ids = list(self.terminals)
        norm_tid = lambda tid: ids.index(tid) / max(1, len(ids) - 1)
        target = self.pending[0] if self.pending and not self.failed else None
        context = [self.now / h, self.cost()["total"] / 1000,
                   len(self.pending) / cfg.max_ships, self.steps / cfg.max_ships]
        for t in self.terminals.values():
            active_qc = sum(self.ships[sid].qc for sid, a in self.plan.items()
                            if a.terminal_id == t.id and a.start <= self.now < a.end)
            context.extend([t.length / max_len, t.depth / max_depth, t.qc_capacity / max_qc,
                            (t.qc_capacity - active_qc) / t.qc_capacity])
        for sid in self.ship_order:
            s, a, old = self.ships[sid], self.plan[sid], self.baseline[sid]
            context.extend([1, float(sid == target), float(sid in self.pending), float(sid in self.frozen),
                            float(sid in self.decided), s.eta / h, s.length / max_len,
                            s.draft / max_depth, s.duration / h, s.etd / h, s.qc / max_qc,
                            s.priority / 10, norm_tid(old.terminal_id), old.x / max_len,
                            old.start / h, old.end / h, norm_tid(a.terminal_id),
                            a.x / max_len, a.start / h, a.end / h])
        context.extend([0.0] * (SHIP_FEATURES * (cfg.max_ships - len(self.ship_order))))
        features = np.zeros((cfg.max_candidates, CANDIDATE_FEATURES), dtype=np.float32)
        mask = np.zeros(cfg.max_candidates, dtype=bool)
        if target:
            s, old = self.ships[target], self.baseline[target]
            for i, c in enumerate(self.candidates):
                a = c.assignment
                features[i] = [1, float(c.kind == "chain"), norm_tid(a.terminal_id), a.x / max_len,
                               a.start / h, a.end / h, max(0, a.start - s.eta) / h,
                               max(0, a.end - s.etd) / h, c.cost / 1000,
                               (self.cost()["total"] - c.cost) / 1000,
                               len(c.moved) / cfg.max_ships, abs(a.start - old.start) / h,
                               abs(a.x - old.x) / max_len, float(a.terminal_id != old.terminal_id),
                               s.qc / self.terminals[a.terminal_id].qc_capacity]
                mask[i] = True
        return Observation(np.asarray(context, dtype=np.float32), features, mask)

    def step(self, action: int):
        if self.done:
            raise RuntimeError("Episode is terminal")
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)) or not 0 <= action < len(self.candidates):
            raise ValueError("Action is padded, masked, or out of range")
        c = self.candidates[int(action)]
        before = self.cost()["total"]
        target = self.pending.pop(0)
        self.plan = dict(c.plan)
        self.decided.add(target)
        for sid in c.moved:
            if sid not in self.decided and sid not in self.pending:
                self.pending.append(sid)
        self.steps += 1
        errors = violations(self.plan, self.ships, self.terminals, self.cfg, self.baseline, self.frozen)
        if errors:
            raise AssertionError("Candidate validation failed: " + "; ".join(errors))
        after = self.cost()["total"]
        # At gamma=1, sum(rewards) == -final_cost, independent of chain length.
        reward = -after if self.steps == 1 else before - after
        self.history.append(dict(ship_id=target, kind=c.kind, terminal_id=c.assignment.terminal_id,
                                 x=c.assignment.x, start=c.assignment.start,
                                 displaced=list(c.moved), cost=after))
        self._refresh()
        if self.failed:
            reward -= self.cfg.failure_penalty
        return self.observe(), reward, self.done, self.info()

    def info(self):
        return dict(success=self.done and not self.failed, failed=self.failed, reason=self.reason,
                    steps=self.steps, cost=self.cost(), frozen=sorted(self.frozen), history=self.history.copy())
