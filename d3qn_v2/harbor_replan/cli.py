import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .agent import DDDQNAgent
from .domain import Config
from .environment import ReplanEnv, CANDIDATE_FEATURES
from .io import checkpoint_contract, plot_schedule, read_case, solve, write_json
from .scenarios import perturb_case, synthetic_case

PROJECT = Path(__file__).resolve().parents[1]


def make_agent(env, state, seed):
    return DDDQNAgent(len(state.context), CANDIDATE_FEATURES, seed=seed)


def train(args):
    cfg = Config(max_ships=args.max_ships)
    source = None
    if args.input:
        source, _, _, cfg = read_case(args.input)
    def case(i):
        return (perturb_case(source, cfg, args.seed + i, args.eta_sigma) if source else
                synthetic_case(args.seed + i, cfg, args.ships, args.eta_sigma))
    first = case(0)
    env = ReplanEnv(cfg)
    state = env.reset(*first)
    agent = make_agent(env, state, args.seed)
    contract = checkpoint_contract(first[0], cfg)
    rows = []
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for episode in range(args.episodes):
        scenario, sid, eta = case(episode)
        state = env.reset(scenario, sid, eta)
        score, losses = 0.0, []
        eps = max(0.05, 1.0 - episode / max(1, args.episodes * 0.8))
        while not env.done:
            before = env.cost()["total"]
            action = agent.act(state, eps)
            next_state, reward, done, _ = env.step(action)
            loss = agent.step(state, action, reward, next_state, done, before - env.cost()["total"])
            if loss is not None:
                losses.append(loss)
            score += reward
            state = next_state
        if env.failed and not env.steps:
            score = -cfg.failure_penalty
        rows.append(dict(episode=episode + 1, success=not env.failed, cost=env.cost()["total"] if not env.failed else None,
                         score=score, steps=env.steps, epsilon=eps, loss=float(np.mean(losses)) if losses else None))
        if episode == 0 or (episode + 1) % 25 == 0 or episode + 1 == args.episodes:
            recent = rows[-25:]
            costs = [r["cost"] for r in recent if r["success"]]
            print(json.dumps(dict(episode=episode + 1, success_rate=sum(r["success"] for r in recent) / len(recent),
                                  mean_cost=float(np.mean(costs)) if costs else None, updates=agent.updates)), flush=True)
    if not agent.updates:
        raise ValueError("Too few transitions to train; increase --episodes")
    agent.save_weights(out / "checkpoint.pt", contract)
    write_csv(out / "training.csv", rows)
    write_json(out / "config.json", dict(contract=contract, seed=args.seed, episodes=args.episodes,
                                         eta_sigma=args.eta_sigma, updates=agent.updates,
                                         training_source=str(args.input) if args.input else "synthetic",
                                         training_seed_range=[args.seed, args.seed + args.episodes - 1]))
    print(f"Checkpoint: {(out / 'checkpoint.pt').resolve()}")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args):
    cfg = Config(max_ships=args.max_ships)
    source = None
    if args.input:
        source, _, _, cfg = read_case(args.input)
    cases = [(perturb_case(source, cfg, args.seed + i, args.eta_sigma) if source else
              synthetic_case(args.seed + i, cfg, args.ships, args.eta_sigma)) for i in range(args.episodes)]
    policies = ["fcfs", "greedy", "random"] + (["dqn"] if args.checkpoint else [])
    agent = None
    if args.checkpoint:
        env = ReplanEnv(cfg)
        state = env.reset(*cases[0])
        agent = make_agent(env, state, args.seed)
        agent.load_weights(args.checkpoint, checkpoint_contract(cases[0][0], cfg))
    rows = []
    for i, (scenario, sid, eta) in enumerate(cases):
        for policy in policies:
            started = time.perf_counter()
            result = solve(ReplanEnv(cfg), scenario, sid, eta, policy, agent, random.Random(args.seed + i))
            rows.append(dict(case=i, seed=args.seed + i, policy=policy, success=result["success"],
                             cost=result["cost"]["total"] if result["success"] else None,
                             steps=result["steps"], elapsed_seconds=time.perf_counter() - started))
    summary = {}
    for policy in policies:
        items = [r for r in rows if r["policy"] == policy]
        costs = [r["cost"] for r in items if r["success"]]
        summary[policy] = dict(cases=len(items), success_rate=sum(r["success"] for r in items) / len(items),
                               mean_cost_successful=float(np.mean(costs)) if costs else None,
                               mean_seconds=float(np.mean([r["elapsed_seconds"] for r in items])))
    summary["evaluation"] = dict(seed=args.seed, episodes=args.episodes, eta_sigma=args.eta_sigma,
                                 note="Synthetic held-out events by default; costs are conditional on success")
    write_csv(Path(args.output) / "evaluation.csv", rows)
    write_json(Path(args.output) / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def run_case(args):
    scenario, sid, eta, cfg = read_case(args.input)
    agent = None
    if args.policy == "dqn":
        if not args.checkpoint:
            raise ValueError("--policy dqn requires --checkpoint; train a model first")
        env = ReplanEnv(cfg)
        state = env.reset(scenario, sid, eta)
        agent = make_agent(env, state, args.seed)
        agent.load_weights(args.checkpoint, checkpoint_contract(scenario, cfg))
    env = ReplanEnv(cfg)
    result = solve(env, scenario, sid, eta, args.policy, agent, random.Random(args.seed))
    out = Path(args.output)
    write_json(out / "result.json", result)
    if result["success"]:
        plot_schedule(out / "schedule.png", scenario.baseline, env.plan, scenario.terminals, env.ships, env.frozen)
    print(json.dumps({k: v for k, v in result.items() if k not in ("assignments", "history")}, indent=2))
    print(f"Output: {out.resolve()}")
    return 0 if result["success"] else 2


def main():
    parser = argparse.ArgumentParser(description="Berth ETA-event replanning using candidate-based Dueling Double DQN")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "evaluate"):
        p = sub.add_parser(command)
        p.add_argument("--episodes", type=int, default=300 if command == "train" else 100)
        p.add_argument("--seed", type=int, default=0 if command == "train" else 10000)
        p.add_argument("--ships", type=int, default=12)
        p.add_argument("--max-ships", type=int, default=128)
        p.add_argument("--eta-sigma", type=float, default=4.0)
        p.add_argument("--input", help="Train/evaluate ETA perturbations of this operational snapshot")
        p.add_argument("--output", default=str(PROJECT / "runs" / command))
        if command == "evaluate":
            p.add_argument("--checkpoint")
    p = sub.add_parser("solve")
    p.add_argument("--input", required=True, help="Operational snapshot with one ETA event")
    p.add_argument("--policy", choices=["dqn", "greedy", "fcfs", "random"], default="greedy")
    p.add_argument("--checkpoint")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=str(PROJECT / "runs" / "solve"))
    args = parser.parse_args()
    if getattr(args, "episodes", 1) <= 0 or getattr(args, "eta_sigma", 0) < 0:
        parser.error("episodes must be positive; eta-sigma must be nonnegative")
    torch.set_num_threads(1)
    try:
        code = train(args) if args.command == "train" else evaluate(args) if args.command == "evaluate" else run_case(args)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")
    raise SystemExit(code or 0)
