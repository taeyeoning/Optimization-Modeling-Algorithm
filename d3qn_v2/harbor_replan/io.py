"""JSON interface and explicit success/failure outputs."""
from dataclasses import asdict
import json
from pathlib import Path

from .domain import Assignment, Config, Scenario, Ship, Terminal, violations


def read_case(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    config = Config(**data.get("config", {}))
    assignments = [Assignment(**a) for a in data["assignments"]]
    if len({a.ship_id for a in assignments}) != len(assignments):
        raise ValueError("Duplicate baseline assignments")
    scenario = Scenario([Terminal(**t) for t in data["terminals"]],
                        [Ship(**s) for s in data["ships"]],
                        {a.ship_id: a for a in assignments}, data.get("now", 0.0), set(data.get("frozen", [])))
    scenario.check(config)
    event = data["event"]
    return scenario, event["ship_id"], float(event["new_eta"]), config


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checkpoint_contract(scenario, config):
    # Geometry, cost weights, feature limits and terminal ordering affect policy semantics.
    return dict(config=asdict(config), terminals=[asdict(t) for t in sorted(scenario.terminals, key=lambda t: t.id)])


def solve(env, scenario, ship_id, new_eta, policy="greedy", agent=None, rng=None):
    import random
    rng = rng or random.Random(0)
    state = env.reset(scenario, ship_id, new_eta)
    while not env.done:
        if policy == "dqn":
            if agent is None:
                raise ValueError("DQN policy requires a trained checkpoint")
            action = agent.act(state)
        elif policy == "greedy":
            action = min(range(len(env.candidates)), key=lambda i: env.candidates[i].cost)
        elif policy == "fcfs":
            empty = [i for i, c in enumerate(env.candidates) if c.kind == "empty"]
            action = min(empty or range(len(env.candidates)), key=lambda i: (env.candidates[i].assignment.start, env.candidates[i].cost))
        elif policy == "random":
            action = rng.randrange(len(env.candidates))
        else:
            raise ValueError(f"Unknown policy: {policy}")
        state, _, _, _ = env.step(action)
    result = env.info()
    result.update(policy=policy, event=dict(ship_id=ship_id, new_eta=new_eta))
    # A failed search never publishes a partial or invalid schedule.
    if result["success"]:
        errors = violations(env.plan, env.ships, env.terminals, env.cfg, env.baseline, env.frozen)
        if errors or set(env.plan) != set(env.ships):
            raise AssertionError(f"Invalid final schedule: {errors}")
        result["assignments"] = [asdict(a) for _, a in sorted(env.plan.items())]
    else:
        result["assignments"] = None
    return result


def plot_schedule(path, baseline, updated, terminals, ships, frozen=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, axes = plt.subplots(2, len(terminals), squeeze=False, figsize=(7 * len(terminals), 7))
    colors = plt.get_cmap("tab20")
    ship_ids = sorted(ships)
    for row, (name, plan) in enumerate((("Before ETA update", baseline), ("After replanning", updated))):
        for col, t in enumerate(terminals):
            ax = axes[row, col]
            for sid, a in plan.items():
                if a.terminal_id != t.id:
                    continue
                ax.add_patch(Rectangle((a.start, a.x), a.end - a.start, ships[sid].length,
                                       facecolor=colors(ship_ids.index(sid) % 20), edgecolor="black",
                                       hatch="///" if sid in frozen else None, alpha=0.75))
                ax.text((a.start + a.end) / 2, a.x + ships[sid].length / 2, sid,
                        ha="center", va="center", fontsize=9)
            ax.set(xlim=(0, max(a.end for a in list(baseline.values()) + list(updated.values())) + 2),
                   ylim=(0, t.length), title=f"{name} - Terminal {t.id}", xlabel="Time (hours)", ylabel="Berth position (m)")
            ax.grid(alpha=0.2)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
