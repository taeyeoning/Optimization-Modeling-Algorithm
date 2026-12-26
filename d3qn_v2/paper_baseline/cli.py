"""Explicit CLI for the paper-reference baseline (legacy replan is separate)."""
import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from .agent import PaperD3QNAgent
from .environment import PaperBaselineEnv, read_data
from .settings import PaperSettings

PROJECT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def get_settings(args, data=None):
    if args.settings:
        values = read_data(args.settings)
        return PaperSettings(**values.get("settings", values))
    if getattr(args, "policy", None) == "dqn" and getattr(args, "checkpoint", None):
        saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        if saved.get("format") != "paper_baseline_v1":
            raise ValueError("Expected paper baseline checkpoint, not the legacy candidate model")
        return PaperSettings(**saved["settings"])
    return PaperSettings(**(data or {}).get("paper_settings", {}))


def make_agent(env, seed, device):
    return PaperD3QNAgent(len(env.actions), len(env.ships), env.action_size,
                          env.settings, seed=seed, device=device)


def train(args):
    data = read_data(args.input)
    settings = get_settings(args, data)
    if args.rounds is not None:
        settings = replace(settings, rounds=args.rounds)
    env = PaperBaselineEnv(data, settings)
    agent = make_agent(env, args.seed, args.device)
    out = Path(args.output)
    rows = []
    started = perf_counter()
    for k in range(settings.rounds):
        state = env.reset()
        score, losses = 0.0, []
        while not env.done:
            action = agent.act(state, train=True)
            next_state, reward, done, _ = env.step(action)
            loss = agent.step(state, action, reward, next_state, done)
            if loss is not None:
                losses.append(loss)
            state = next_state
            score += reward
        info = env.info()
        rows.append(dict(round=k + 1, completed=env.done, success=info["success"],
                         reward=score, cost_paper_core=info["cost_paper_core"],
                         decisions=env.decisions, invalid_actions=env.invalid_actions,
                         total_steps=agent.total_steps, updates=agent.updates,
                         mean_mse=float(np.mean(losses)) if losses else None))
        if k == 0 or (k + 1) % 25 == 0 or k + 1 == settings.rounds:
            print(json.dumps(rows[-1]), flush=True)
    completed_rounds = sum(row["completed"] for row in rows)
    training_complete = completed_rounds == settings.rounds
    agent.save(out / "checkpoint.pt", env.contract(), training_complete)
    audit = settings.audit()
    audit.update(input=str(Path(args.input).resolve()), seed=args.seed,
                 requested_rounds=settings.rounds, completed_rounds=completed_rounds,
                 total_steps=agent.total_steps, updates=agent.updates, target_copies=agent.target_copies,
                 training_complete=training_complete,
                 elapsed_seconds=perf_counter() - started, contract=env.contract())
    write_json(out / "experiment.json", audit)
    write_csv(out / "training.csv", rows)
    print(json.dumps(dict(output=str(out.resolve()), training_complete=training_complete,
                          completed_rounds=completed_rounds, total_steps=agent.total_steps,
                          updates=agent.updates, all_table3_match=audit["all_table3_match"])), flush=True)
    return 0


def solve(args):
    data = read_data(args.input)
    settings = get_settings(args, data)
    env = PaperBaselineEnv(data, settings)
    state = env.reset()
    agent, checkpoint_info = None, None
    if args.policy == "dqn":
        if not args.checkpoint:
            raise ValueError("--policy dqn requires --checkpoint; no automatic heuristic fallback")
        agent = make_agent(env, args.seed, args.device)
        checkpoint_info = agent.load(args.checkpoint, env.contract())
    rng = random.Random(args.seed)
    started = perf_counter()
    while not env.done:
        if args.policy == "dqn":
            action = agent.act(state)
        elif args.policy == "heuristic":
            feasible = env.feasible_actions()
            sid = env.pending[0]
            action = min(feasible, key=lambda a: (env.transfer(sid, env.actions[a][0]), a)) if feasible else env.wait_action
        else:
            action = rng.randrange(env.action_size)
        state, _, _, _ = env.step(action)
    result = env.info()
    result.update(policy=args.policy, baseline_kind="paper_reference", checkpoint=checkpoint_info,
                  settings_audit=settings.audit(), elapsed_seconds=perf_counter() - started,
                  action_count=env.action_size, history=env.history)
    out = Path(args.output)
    write_json(out / "result.json", result)
    if result["success"]:
        write_csv(out / "schedule.csv", result["assignments"])
        # A successful baseline can initialize both replanners after adding event.
        snapshot = dict(data)
        snapshot.pop("paper_settings", None)
        snapshot.pop("event", None)
        snapshot["now"] = 0
        snapshot["assignments"] = result["assignments"]
        snapshot["config"] = dict(data.get("config", {}), horizon=settings.horizon,
                                   max_wait=settings.horizon, hard_etd=True)
        write_json(out / "snapshot.json", snapshot)
    print(json.dumps({key: result[key] for key in ("success", "failed", "reason", "policy", "decisions",
                                                   "invalid_actions", "cost_paper_core", "action_count")}, indent=2))
    print(f"Output: {out.resolve()}")
    return 0 if result["success"] else 2


def main():
    parser = argparse.ArgumentParser(description="Paper-reference D3QN baseline: Table 3 and clock-driven grid+wait")
    sub = parser.add_subparsers(dest="command", required=True)
    params = sub.add_parser("parameters")
    params.add_argument("--settings")
    params.add_argument("--output", default=str(PROJECT / "runs" / "paper_parameters.json"))
    for command in ("train", "solve"):
        p = sub.add_parser(command)
        p.add_argument("--input", required=True, help="Initial berth allocation scenario JSON")
        p.add_argument("--settings")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="cpu")
        p.add_argument("--threads", type=int, default=1)
        p.add_argument("--output", default=str(PROJECT / "runs" / f"paper_{command}"))
        if command == "train":
            p.add_argument("--rounds", type=int, help="Override published K=300; recorded as a changed setting")
        else:
            p.add_argument("--policy", choices=["dqn", "heuristic", "random"], default="dqn")
            p.add_argument("--checkpoint")
    args = parser.parse_args()
    if getattr(args, "threads", 1) <= 0:
        parser.error("threads must be positive")
    torch.set_num_threads(getattr(args, "threads", 1))
    try:
        if args.command == "parameters":
            audit = get_settings(args).audit()
            write_json(args.output, audit)
            print(json.dumps(audit, indent=2))
            code = 0
        else:
            code = train(args) if args.command == "train" else solve(args)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")
    raise SystemExit(code)
