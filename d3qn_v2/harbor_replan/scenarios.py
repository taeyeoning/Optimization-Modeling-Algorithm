"""Synthetic training cases; replace ETA error sampling with calibrated data."""
import random

from .domain import Assignment, Config, Scenario, Ship, Terminal, fits, spatial_length


def synthetic_case(seed, config=None, n_ships=12, eta_sigma=4.0):
    cfg = config or Config()
    if not 0 < n_ships <= cfg.max_ships or eta_sigma < 0:
        raise ValueError("Invalid synthetic case size/noise")
    rng = random.Random(seed)
    terminals = [Terminal("A", 600, 14, 6), Terminal("B", 800, 17, 8)]
    td = {t.id: t for t in terminals}
    ships = []
    for i in range(n_ships):
        # Spread larger fleets over the weekly horizon instead of forcing
        # 85-100 ships into the 36-hour window used at the default fleet size.
        eta = rng.uniform(2, min(cfg.horizon * 0.75, max(36, n_ships * 1.2)))
        duration = rng.uniform(3, 8)
        ships.append(Ship(f"V{i:03}", eta, rng.choice([160, 220, 280]), rng.uniform(10, 16),
                          duration, eta + duration + rng.uniform(2, 8), rng.choice([2, 3]),
                          rng.choice([1.0, 1.5, 2.0]), rng.choice(["A", "B"])))
    # This is a data generator / heuristic baseline, not a trained baseline DQN.
    plan, sd = {}, {s.id: s for s in ships}
    for s in sorted(ships, key=lambda s: (s.eta, -s.priority, s.id)):
        choices = []
        for t in terminals:
            xs = {0.0, t.length - spatial_length(s, cfg)}
            entries = [a for a in plan.values() if a.terminal_id == t.id]
            xs.update(a.x + spatial_length(sd[a.ship_id], cfg) for a in entries)
            times = sorted({s.eta} | {a.end for a in entries if a.end >= s.eta})
            for start in times:
                for x in sorted(xs):
                    a = Assignment(s.id, t.id, x, start, start + s.duration)
                    if fits(a, plan, sd, td, cfg):
                        choices.append(a)
        if not choices:
            raise ValueError("Synthetic baseline infeasible under supplied config; use a larger horizon/window")
        plan[s.id] = min(choices, key=lambda a: (a.start, a.terminal_id != s.preferred_terminal, a.terminal_id, a.x))
    now = rng.uniform(0, 10)
    eligible = [s for s in ships if plan[s.id].start > now + cfg.freeze_hours + 1e-6]
    if not eligible:
        now = 0
        eligible = [s for s in ships if plan[s.id].start > cfg.freeze_hours + 1e-6]
    if not eligible:
        raise ValueError("No movable event ship under freeze window")
    target = rng.choice(eligible)
    eta = min(cfg.horizon, max(0.0, now, target.eta + rng.gauss(0, eta_sigma)))
    scenario = Scenario(terminals, ships, plan, now)
    scenario.check(cfg)
    return scenario, target.id, eta


def perturb_case(scenario, config, seed, eta_sigma=4.0):
    rng = random.Random(seed)
    eligible = [s for s in scenario.ships if s.id not in scenario.frozen
                and scenario.baseline[s.id].start > scenario.now + config.freeze_hours + 1e-6]
    if not eligible:
        raise ValueError("No movable ship to perturb")
    s = rng.choice(eligible)
    eta = min(config.horizon, max(0.0, scenario.now, s.eta + rng.gauss(0, eta_sigma)))
    return scenario, s.id, eta
