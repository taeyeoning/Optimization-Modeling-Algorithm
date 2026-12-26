"""Deterministic QC rules. The Q-network never chooses a crane count."""
from dataclasses import replace
import math

from harbor_common.domain import EPS, Assignment, fits, qc_finish


def allocate(env, sid, tid, x):
    ship, work = env.ships[sid], env.work[sid]
    terminal = env.terminals[tid]
    upper = min(work.max_qc, terminal.qc_capacity)
    lower = work.min_qc
    if upper < lower:
        return None
    current_used = sum(env.ships[k].qc for k, a in env.plan.items()
                       if a.terminal_id == tid and a.start <= env.now + EPS and qc_finish(a) > env.now + EPS)
    free = max(0, terminal.qc_capacity - current_used)
    if env.experiment.qc_policy == "fixed":
        desired = min(upper, max(lower, env.experiment.fixed_qc))
        choices = [desired]
    elif env.experiment.qc_policy == "proportional":
        pool = [k for k, s in env.ships.items() if k not in env.plan and s.eta <= env.now + EPS
                and s.draft + env.config.under_keel <= terminal.depth + EPS
                and s.length * (1 + env.config.safety_ratio) <= terminal.length + EPS]
        total = sum(env.work[k].crane_hours * env.work[k].productivity for k in pool)
        desired = min(upper, max(lower, math.ceil(free * work.crane_hours * work.productivity / total))) if total else lower
        choices = range(desired, lower - 1, -1)
    else:
        choices = range(upper, lower - 1, -1)
    for qc in choices:
        if qc > free:
            continue
        duration = work.duration(qc)
        proposed_ship = replace(ship, qc=qc, duration=duration)
        a = Assignment(sid, tid, x, env.now, env.now + duration)
        ships = dict(env.ships, **{sid: proposed_ship})
        # Check the entire interval, including future frozen QC reservations.
        if fits(a, env.plan, ships, env.terminals, env.config):
            return a, proposed_ship
    return None
