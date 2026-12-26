"""Continuous-time/space MILP with exact pooled fixed-QC capacity.

Virtual identical crane slots linearize the cumulative resource constraint.
They have no physical locations or movement restrictions. For fixed intervals,
a slot coloring exists iff concurrent total crane demand <= terminal capacity.
This avoids rounding time into slots and enforces QC in the MILP itself.
"""
from dataclasses import dataclass
from itertools import combinations

from docplex.mp.model import Model

from harbor_common.domain import spatial_length


@dataclass
class BuiltModel:
    model: Model
    problem: object
    start: dict
    position: dict
    terminal: dict
    before: dict
    crane: dict
    qc_end: dict


def build_model(problem):
    p, cfg = problem, problem.config
    mdl = Model(name=f"berth_{p.mode}_{p.objective}")
    sids, tids = sorted(p.ships), sorted(p.terminals)
    # Numeric names keep LP exports independent of arbitrary Unicode input IDs.
    labels = {sid: i for i, sid in enumerate(sids)}
    qlabels = {tid: q for q, tid in enumerate(tids)}
    start = {sid: mdl.continuous_var(lb=0, ub=cfg.horizon, name=f"s_{i}") for sid, i in labels.items()}
    position = {sid: mdl.continuous_var(lb=0, ub=max(t.length for t in p.terminals.values()),
                                      name=f"x_{i}") for sid, i in labels.items()}
    terminal = {(sid, tid): mdl.binary_var(name=f"y_{labels[sid]}_{qlabels[tid]}") for sid in sids for tid in tids}
    end = {sid: start[sid] + p.ships[sid].duration for sid in sids}
    qc_end = {}
    for sid in sids:
        old = p.scenario.baseline.get(sid)
        qc_end[sid] = (old.qc_end if sid in p.frozen else start[sid] + old.qc_end - old.start) if old and old.qc_end is not None else end[sid]
    allowed = {sid: set(p.allowed_terminals(sid)) for sid in sids}
    pairs = [(i, j) for i, j in combinations(sids, 2) if allowed[i] & allowed[j]]
    before, crane = {}, {}
    cost_terms = []
    for sid in sids:
        s, i = p.ships[sid], labels[sid]
        mdl.add_constraint(mdl.sum(terminal[sid, tid] for tid in tids) == 1, f"one_terminal_{i}")
        lower = s.eta if sid in p.frozen else max(s.eta, p.scenario.now)
        mdl.add_constraint(start[sid] >= lower, f"arrival_{i}")
        mdl.add_constraint(start[sid] <= s.eta + cfg.max_wait, f"max_wait_{i}")
        mdl.add_constraint(end[sid] <= cfg.horizon, f"horizon_{i}")
        if cfg.hard_etd:
            mdl.add_constraint(end[sid] <= s.etd, f"deadline_{i}")
        for tid in tids:
            q, t = qlabels[tid], p.terminals[tid]
            if tid not in allowed[sid]:
                mdl.add_constraint(terminal[sid, tid] == 0, f"incompatible_{i}_{q}")
                continue
            mdl.add_indicator(terminal[sid, tid], position[sid] + spatial_length(s, cfg) <= t.length,
                              name=f"quay_length_{i}_{q}")
            slots = []
            for k in range(t.qc_capacity):
                c = mdl.binary_var(name=f"qc_{i}_{q}_{k}")
                crane[sid, tid, k] = c
                slots.append(c)
            mdl.add_constraint(mdl.sum(slots) == s.qc * terminal[sid, tid], f"qc_count_{i}_{q}")
        if sid in p.frozen:
            old = p.scenario.baseline[sid]
            mdl.add_constraint(start[sid] == old.start, f"frozen_time_{i}")
            mdl.add_constraint(position[sid] == old.x, f"frozen_position_{i}")
            mdl.add_constraint(terminal[sid, old.terminal_id] == 1, f"frozen_terminal_{i}")
        if p.objective == "paper":
            cost_terms.append(s.priority * (end[sid] - s.eta + p.pre_storage.get(sid, 0)
                              + mdl.sum(p.transfer(sid, tid) * terminal[sid, tid] for tid in tids)))
        else:
            late = mdl.continuous_var(lb=0, name=f"late_{i}")
            mdl.add_constraint(late >= end[sid] - s.etd, f"late_lb_{i}")
            cost_terms.extend((cfg.wait_weight * s.priority * (start[sid] - s.eta),
                               cfg.delay_weight * s.priority * late))
            if sid in p.scenario.baseline:
                old = p.scenario.baseline[sid]
                if cfg.time_change_weight:
                    dt = mdl.continuous_var(lb=0, name=f"time_change_{i}")
                    mdl.add_constraints((dt >= start[sid] - old.start, dt >= old.start - start[sid]))
                    cost_terms.append(cfg.time_change_weight * dt)
                if cfg.position_change_weight:
                    dx = mdl.continuous_var(lb=0, name=f"position_change_{i}")
                    mdl.add_constraints((dx >= position[sid] - old.x, dx >= old.x - position[sid]))
                    cost_terms.append(cfg.position_change_weight * dx / 100)
                cost_terms.append(cfg.terminal_change_weight * (1 - terminal[sid, old.terminal_id]))
            if s.preferred_terminal is not None:
                cost_terms.append(cfg.transfer_weight * (1 - terminal[sid, s.preferred_terminal]))
    for i, j in pairs:
        ni, nj = labels[i], labels[j]
        ij = mdl.binary_var(name=f"before_{ni}_{nj}")
        ji = mdl.binary_var(name=f"before_{nj}_{ni}")
        before[i, j], before[j, i] = ij, ji
        mdl.add_constraint(ij + ji <= 1)
        mdl.add_indicator(ij, start[j] >= end[i], name=f"time_order_{ni}_{nj}")
        mdl.add_indicator(ji, start[i] >= end[j], name=f"time_order_{nj}_{ni}")
        if any(p.scenario.baseline.get(k) and p.scenario.baseline[k].qc_end is not None for k in (i, j)):
            qij = mdl.binary_var(name=f"qc_before_{ni}_{nj}")
            qji = mdl.binary_var(name=f"qc_before_{nj}_{ni}")
            mdl.add_constraint(qij + qji <= 1)
            mdl.add_indicator(qij, start[j] >= qc_end[i])
            mdl.add_indicator(qji, start[i] >= qc_end[j])
        else:
            qij, qji = ij, ji
        for tid in sorted(allowed[i] & allowed[j]):
            q, t = qlabels[tid], p.terminals[tid]
            left = mdl.binary_var(name=f"left_{ni}_{nj}_{q}")
            right = mdl.binary_var(name=f"left_{nj}_{ni}_{q}")
            mdl.add_indicator(left, position[j] >= position[i] + spatial_length(p.ships[i], cfg))
            mdl.add_indicator(right, position[i] >= position[j] + spatial_length(p.ships[j], cfg))
            mdl.add_constraint(ij + ji + left + right >= terminal[i, tid] + terminal[j, tid] - 1,
                               f"rectangle_separation_{ni}_{nj}_{q}")
            # If both use virtual crane k, their time intervals must be disjoint.
            for k in range(t.qc_capacity):
                mdl.add_constraint(crane[i, tid, k] + crane[j, tid, k] <= 1 + qij + qji,
                                   f"qc_nonoverlap_{ni}_{nj}_{q}_{k}")
    mdl.minimize(mdl.sum(cost_terms))
    return BuiltModel(mdl, p, start, position, terminal, before, crane, qc_end)
