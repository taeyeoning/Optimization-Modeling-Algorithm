"""Distinct-point empty rectangles and bounded deterministic chain recovery."""
from dataclasses import dataclass, replace
from itertools import combinations

from .domain import (EPS, Assignment, assignment_errors, cost_breakdown, fits, overlaps,
                     qc_overloads, spatial_length, violations)


@dataclass
class Candidate:
    kind: str
    assignment: Assignment
    plan: dict[str, Assignment]
    moved: tuple[str, ...]
    cost: float


def chain_recovery(proposal, plan, ships, terminals, cfg, locked, now):
    """Anchor proposal; only delay movable ships until all constraints hold.

    Frozen/previously decided vessels and the proposal itself are immovable.
    A failed attempt never mutates the caller's schedule. Limits are explicit:
    max_chain distinct displaced ships, max_repair_iterations, max_wait/horizon.
    """
    work = dict(plan)
    work[proposal.ship_id] = proposal
    fixed = set(locked) | {proposal.ship_id}
    moved = set()
    order = {sid: (a.start, sid) for sid, a in work.items()}
    for _ in range(cfg.max_repair_iterations):
        if any(assignment_errors(a, ships[sid], terminals[a.terminal_id], cfg) for sid, a in work.items()):
            return None
        move, new_start = None, None
        for a, b in combinations(sorted(work.values(), key=lambda x: order[x.ship_id]), 2):
            if not overlaps(a, b, ships, cfg):
                continue
            eligible = [x for x in (a, b) if x.ship_id not in fixed]
            if not eligible:
                return None
            move = max(eligible, key=lambda x: order[x.ship_id])
            blocker = b if move.ship_id == a.ship_id else a
            new_start = max(blocker.end, now, ships[move.ship_id].eta)
            break
        if move is None:
            overload = next(qc_overloads(work, ships, terminals), None)
            if overload is not None:
                active = overload[3]
                eligible = [a for a in active if a.ship_id not in fixed]
                if not eligible:
                    return None
                move = max(eligible, key=lambda a: order[a.ship_id])
                new_start = max(now, ships[move.ship_id].eta,
                                min(a.end for a in active if a.ship_id != move.ship_id))
        if move is None:
            return work, tuple(sorted(moved, key=lambda sid: order[sid]))
        if new_start <= move.start + EPS:
            return None
        moved.add(move.ship_id)
        if len(moved) > cfg.max_chain:
            return None
        work[move.ship_id] = replace(move, start=new_start, end=new_start + ships[move.ship_id].duration)
    return None


def generate_candidates(target, plan, ships, terminals, baseline, cfg, locked, now):
    ship = ships[target]
    old = plan[target]
    others = {sid: a for sid, a in plan.items() if sid != target}
    earliest = max(now, ship.eta)
    latest = min(cfg.horizon - ship.duration, ship.eta + cfg.max_wait,
                 ship.etd - ship.duration if cfg.hard_etd else cfg.horizon)
    pools = {"empty": [], "chain": []}
    trials = 0
    # Each type receives a separate budget: empty search cannot starve chains.
    for kind in ("empty", "chain"):
        trials = 0
        for tid, terminal in sorted(terminals.items()):
            width = spatial_length(ship, cfg)
            if width > terminal.length + EPS or ship.draft + cfg.under_keel > terminal.depth + EPS or ship.qc > terminal.qc_capacity:
                continue
            entries = [a for a in others.values() if a.terminal_id == tid]
            xs = {0.0, terminal.length - width, old.x}
            for a in entries:
                xs.update((a.x + spatial_length(ships[a.ship_id], cfg), a.x - width))
            xs = sorted(x for x in xs if -EPS <= x <= terminal.length - width + EPS)
            # Original berth first for chain proposals; all distinct points for empty.
            if kind == "chain":
                xs.sort(key=lambda x: (tid != old.terminal_id, abs(x - old.x), x))
            times = sorted({earliest, max(earliest, old.start)} | {a.end for a in entries}) if kind == "empty" else [earliest]
            for start in times:
                if start < earliest - EPS or start > latest + EPS:
                    continue
                for x in xs:
                    if trials >= cfg.max_candidate_trials:
                        break
                    trials += 1
                    proposal = Assignment(target, tid, x, start, start + ship.duration)
                    if kind == "empty":
                        if not fits(proposal, others, ships, terminals, cfg):
                            continue
                        work = dict(others)
                        work[target] = proposal
                        moved = ()
                    else:
                        recovery = chain_recovery(proposal, others, ships, terminals, cfg, locked, now)
                        if recovery is None:
                            continue
                        work, moved = recovery
                        if not moved:
                            continue  # Already represented by an empty-box candidate.
                    if kind == "chain" and violations(work, ships, terminals, cfg, plan, locked):
                        continue
                    pools[kind].append(Candidate(kind, proposal, work, moved,
                                                cost_breakdown(work, ships, baseline, cfg)["total"]))
                if trials >= cfg.max_candidate_trials:
                    break
            if trials >= cfg.max_candidate_trials:
                break
    # Reserve slots for both groups, deduplicate complete plans and sort stably.
    def rank(c):
        return (c.cost, c.assignment.start, c.assignment.terminal_id, c.assignment.x, c.moved)
    for values in pools.values():
        values.sort(key=rank)
    selected, seen = [], set()
    quota = cfg.max_candidates // 2
    ordered = pools["empty"][:quota] + pools["chain"][:quota]
    ordered += sorted(pools["empty"][quota:] + pools["chain"][quota:], key=rank)
    for c in ordered:
        signature = tuple((sid, a.terminal_id, a.x, a.start, a.end) for sid, a in sorted(c.plan.items()))
        if signature not in seen:
            selected.append(c)
            seen.add(signature)
            if len(selected) == cfg.max_candidates:
                break
    return selected
