import argparse
import csv
from dataclasses import asdict, replace
from itertools import count
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm

from paper_baseline.cli import write_csv, write_json
from paper_baseline.settings import PaperSettings
from .agent import ReplanAgent
from .comparison import case_plan_metrics, compare_test_plans, plot_test_comparison
from .config import Experiment, paper_audit
from .controller import Controller, heuristic
from .data import Snapshot
from .dataset import Dataset, load, load_input
from .environment import ReplanEnvironment

PROJECT = Path(__file__).resolve().parents[1]
ETA_DATASET = PROJECT / "datasets" / "eta_v1"


def read_checkpoint(args):
    if getattr(args, "policy", None) != "dqn":
        return None
    if not args.checkpoint:
        raise ValueError("--policy dqn requires an event_replan_v1 checkpoint")
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if saved.get("format") != "event_replan_v1":
        raise ValueError("Use an event_replan_v1 checkpoint, not the old candidate or baseline weights")
    return saved


def options(args, data, saved=None):
    if saved is None:
        saved = read_checkpoint(args)
    raw = dict(saved["contract"]["experiment"] if saved else data.get("experiment", {}))
    if args.freeze_hours is None and "freeze_hours" not in raw and "freeze_hours" in data.get("config", {}):
        raw["freeze_hours"] = data["config"]["freeze_hours"]
    for name in ("freeze_hours", "max_vessels", "qc_policy", "fixed_qc"):
        value = getattr(args, name, None)
        if value is not None:
            raw[name] = value
    experiment = Experiment(**raw)
    paper = load(args.settings) if args.settings else saved["settings"] if saved else data.get("paper_settings", {})
    settings = PaperSettings(**paper.get("settings", paper))
    if getattr(args, "rounds", None) is not None:
        settings = replace(settings, rounds=args.rounds)
    return experiment, settings


def event_list(data):
    if "events" in data:
        return data["events"]
    if "event" in data:
        event = dict(data["event"])
        event.setdefault("type", "eta_updated")
        event.setdefault("time", data.get("now", 0))
        return [event]
    return []


def inference_policy(args, initial, saved):
    if saved is not None:
        agent = ReplanAgent(initial, args.seed, args.device)
        metadata = agent.load_state(saved, initial.contract())
        return lambda env, state: agent.act(state), metadata
    if args.policy == "random":
        rng = random.Random(args.seed)
        return lambda env, state: rng.randrange(env.action_size), None
    return heuristic, None


def execute(args):
    data = load(args.input)
    saved = read_checkpoint(args)
    experiment, settings = options(args, data, saved)
    snapshot = Snapshot(data, experiment, settings)
    initial = ReplanEnvironment(snapshot)
    choose, metadata = inference_policy(args, initial, saved)
    controller = Controller(snapshot, choose, mask_actions=saved is not None)
    report = controller.run(event_list(data), until=args.until if args.until is not None else data.get("until"),
                            automatic=not args.no_auto_events)
    report.update(policy=args.policy, checkpoint=metadata, paper_audit=paper_audit(settings),
                  action_method="paper_grid_wait", chain_recovery=False, empty_box_candidates=False,
                  reward="G - (waiting_time + transfer_time)", qc_decision="rule_only")
    out = Path(args.output)
    write_json(out / "result.json", report)
    write_json(out / "experiment.json", dict(experiment=experiment.record(), paper=paper_audit(settings),
                                               contract=initial.contract(), seed=args.seed, input=str(Path(args.input).resolve())))
    if report["success"]:
        write_json(out / "snapshot.json", report["snapshot"])
        write_csv(out / "schedule.csv", [dict(a, **report["qc_allocations"][a["ship_id"]]) for a in report["assignments"]])
    print(json.dumps(dict(success=report["success"], policy=args.policy,
                          events=len(report["events"]), replans=sum(r["triggered"] for r in report["events"]),
                          freeze_hours=experiment.freeze_hours, qc_policy=experiment.qc_policy,
                          registered_ships=len(snapshot.slots), padded_capacity=experiment.max_vessels,
                          output=str(out.resolve())), indent=2))
    return 0 if report["success"] else 2


def train(args):
    started = perf_counter()
    episode_budget = getattr(args, "episodes", None)
    validate_every = getattr(args, "validate_every", None)
    reward_window = getattr(args, "reward_window", 500)
    if episode_budget is not None and episode_budget < 1:
        raise ValueError("episodes must be positive")
    if validate_every is not None and validate_every < 1:
        raise ValueError("validate-every must be positive")
    if reward_window < 1:
        raise ValueError("reward-window must be positive")
    source = load_input(args.input)
    dataset = source if isinstance(source, Dataset) else None
    if validate_every is not None and (dataset is None or not dataset.splits["validation"]):
        raise ValueError("Periodic validation requires a manifest with a nonempty validation split")
    cases = list(dataset.splits["train"]) if dataset else [None]
    rng = random.Random(args.seed)
    if dataset:
        rng.shuffle(cases)
    data = dataset.scenario(cases[0]) if dataset else source
    experiment, settings = options(args, data)
    initial = ReplanEnvironment(Snapshot(data, experiment, settings))
    contract = initial.contract()
    agent = ReplanAgent(initial, args.seed, args.device)
    initialization = agent.initialize_encoder(args.init_from_baseline) if args.init_from_baseline else None
    rows = []
    validation_rows = []
    best_validation = None
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    total_episodes = pass_start_episodes = 0
    case_options = experiment, settings
    rounds = count() if episode_budget is not None else range(settings.rounds)
    budget = episode_budget if episode_budget is not None else settings.rounds
    unit = "episode" if episode_budget is not None else "round"

    def greedy(env, state):
        return agent.act(state)

    def validate(*, training_complete=False):
        nonlocal best_validation
        tqdm.write(f"Validating at training episode {total_episodes:,}")
        _, metrics = evaluate_cases(dataset, "validation", lambda data: Snapshot(data, experiment, settings),
                                    lambda snapshot: greedy,
                                    mask_actions=True, expected_contract=contract)
        result = dict(episode=total_episodes, total_steps=agent.total_steps, updates=agent.updates, **metrics)
        if result["success_rate"] is not None and (
            best_validation is None or result["success_rate"] >= best_validation["success_rate"]
        ):
            agent.save(out / "best_validation.pt", contract, training_complete)
            best_validation = result
        validation_rows.append(result)
        write_csv(out / "validation_curve.csv", validation_rows)
        tqdm.write(json.dumps(result))

    with (
        (out / "training_episodes.csv").open("w", newline="", encoding="utf-8-sig") as stream,
        tqdm(total=budget, desc="D3QN training", unit=unit) as progress,
    ):
        episode_log = csv.DictWriter(stream, fieldnames=("episode", "scenario_id", "reward", "success",
                                                         "decisions", "total_steps", "updates"))
        episode_log.writeheader()
        if validate_every is not None:
            validate()
        for k in rounds:
            if dataset and k:
                if k % len(cases) == 0:
                    rng.shuffle(cases)
                data = dataset.scenario(cases[k % len(cases)])
                case_options = options(args, data)
            snapshot = Snapshot(data, *case_options)
            if ReplanEnvironment.contract_for(snapshot) != contract:
                raise ValueError(f"Incompatible training scenario: {data.get('scenario_id', args.input)}")
            losses = []
            start_steps = agent.total_steps
            scenario_id = data.get("scenario_id", Path(args.input).stem)

            def choose(env, state):
                return agent.act(state, train=True)
            def learn(env, state, action, reward, nxt, done):
                loss = agent.step(state, action, reward, nxt, done)
                if loss is not None:
                    losses.append(loss)

            def record_episode(forecast):
                nonlocal total_episodes
                total_episodes += 1
                episode_log.writerow(dict(episode=total_episodes, scenario_id=scenario_id,
                                          reward=forecast["episode_reward"], success=forecast["success"],
                                          decisions=forecast["decisions"], total_steps=agent.total_steps,
                                          updates=agent.updates))
                if episode_budget is not None:
                    progress.update()
                if validate_every is not None and total_episodes % validate_every == 0:
                    stream.flush()
                    validate(training_complete=total_episodes == episode_budget)

            controller = Controller(snapshot, choose, learn, on_episode=record_episode)
            remaining = episode_budget - total_episodes if episode_budget is not None else None
            report = controller.run(event_list(data), until=data.get("until"), max_episodes=remaining)
            budget_reached = (total_episodes if episode_budget is not None else k + 1) == budget
            truncated = report.get("truncated_by_episode_budget", False)
            scenario_success = None if truncated and not report["failed"] else report["success"]
            rows.append(dict(round=k + 1, scenario_id=scenario_id,
                             success=scenario_success, truncated_by_episode_budget=truncated,
                             episodes=controller.episodes, total_episodes=total_episodes,
                             transitions=agent.total_steps - start_steps,
                             replans=sum(r["triggered"] for r in report["events"]), total_steps=agent.total_steps,
                             updates=agent.updates, mean_mse=float(np.mean(losses)) if losses else None))
            if k == 0 or (k + 1) % 25 == 0 or budget_reached:
                tqdm.write(json.dumps(rows[-1]))
            if episode_budget is None:
                progress.update()
            if budget_reached:
                break
            if episode_budget is not None and (k + 1) % len(cases) == 0:
                if total_episodes == pass_start_episodes:
                    raise ValueError("The training input produced no replanning episodes in a full pass")
                pass_start_episodes = total_episodes
    complete = (total_episodes if episode_budget is not None else len(rows)) == budget
    agent.save(out / "checkpoint.pt", contract, complete)
    if validate_every is not None and validation_rows[-1]["episode"] != total_episodes:
        validate(training_complete=complete)
    elif episode_budget is None and best_validation and best_validation["episode"] == total_episodes:
        agent.save(out / "best_validation.pt", contract, complete)
    write_csv(out / "training.csv", rows)
    write_json(out / "experiment.json", dict(experiment=experiment.record(), paper=paper_audit(settings),
                                             contract=contract, seed=args.seed,
                                             dataset=str(dataset.path) if dataset else None,
                                             train_cases=len(cases),
                                             distinct_scenarios=len({row["scenario_id"] for row in rows}),
                                             budget_unit=unit, budget=budget,
                                             scenario_runs=len(rows), total_episodes=total_episodes,
                                             total_steps=agent.total_steps, updates=agent.updates,
                                             target_copies=agent.target_copies, training_complete=complete,
                                             reward_window=reward_window, validation_interval=validate_every,
                                             best_validation=best_validation,
                                             initialization=initialization))
    if total_episodes:
        from .learning_curves import plot_training
        plot_training([out], out / "learning_curves.png", reward_window)
    print(json.dumps(dict(training_complete=complete, total_episodes=total_episodes,
                           total_steps=agent.total_steps, updates=agent.updates,
                          elapsed_seconds=round(perf_counter() - started, 2),
                          output=str(out.resolve())), indent=2))
    return 0


def evaluate_cases(dataset, split, snapshot_for, policy_for, *, mask_actions, expected_contract=None):
    cases = dataset.splits[split]
    if not cases:
        raise ValueError(f"Empty evaluation split: {split}")
    choose = None
    rows = []
    for case in cases:
        data = dataset.scenario(case)
        snapshot = snapshot_for(data)
        current_contract = ReplanEnvironment.contract_for(snapshot)
        if expected_contract is None:
            expected_contract = current_contract
        if current_contract != expected_contract:
            raise ValueError(f"Incompatible evaluation scenario: {case['id']}")
        if choose is None:
            choose = policy_for(snapshot)
        input_events = event_list(data)
        report = Controller(snapshot, choose, mask_actions=mask_actions).run(input_events, until=data.get("until"))
        events = report["events"]
        last = events[-1] if events else {}
        status = "success" if report["success"] else last.get("status", "planning_failure")
        forecasts = [row["planning"] for row in events if "planning" in row]
        row = dict(scenario_id=case["id"], kind=case["kind"], expected_status=case["expected_status"],
                   status=status, eta_replans=sum("eta_updated" in event["trigger_types"] for event in events),
                   replans=len(forecasts), decisions=sum(p["decisions"] for p in forecasts),
                   invalid_actions=sum(p["invalid_actions"] for p in forecasts),
                   failure_reason=last.get("reason") or last.get("planning", {}).get("reason"))
        if split == "test":
            row.update(case_plan_metrics(snapshot, input_events, forecasts, report["success"]))
        rows.append(row)
    eligible = [row for row in rows if row["expected_status"] == "success"]
    successes = sum(row["status"] == "success" for row in eligible)
    summary = dict(cases=len(rows), feasible_reference_cases=len(eligible), successes=successes,
                   success_rate=successes / len(eligible) if eligible else None,
                   expected_outcomes=sum(row["status"] == row["expected_status"] for row in rows),
                   eta_replans=sum(row["eta_replans"] for row in rows),
                   decisions=sum(row["decisions"] for row in rows),
                   invalid_actions=sum(row["invalid_actions"] for row in rows))
    return rows, summary


def evaluate(args):
    dataset = load_input(args.input)
    if not isinstance(dataset, Dataset):
        raise ValueError("evaluate needs an ETA dataset directory or manifest")
    saved = read_checkpoint(args)
    metadata = None

    def policy_for(snapshot):
        nonlocal metadata
        choose, metadata = inference_policy(args, ReplanEnvironment(snapshot), saved)
        return choose

    def snapshot_for(data):
        return Snapshot(data, *options(args, data, saved))

    rows, metrics = evaluate_cases(dataset, args.split, snapshot_for, policy_for, mask_actions=saved is not None)
    summary = dict(dataset=str(dataset.path), split=args.split, policy=args.policy, checkpoint=metadata, **metrics)
    out = Path(args.output)
    write_csv(out / "evaluation.csv", rows)
    if args.split == "test" and saved is not None:
        greedy_rows, _ = evaluate_cases(dataset, "test", snapshot_for, lambda snapshot: heuristic,
                                        mask_actions=False, expected_contract=saved["contract"])
        paired, comparison = compare_test_plans(rows, greedy_rows, saved.get("training_seed"))
        write_csv(out / "comparison.csv", paired)
        write_json(out / "comparison.json", comparison)
        plot_test_comparison(comparison, out / "test_comparison.png")
        summary["greedy_comparison"] = comparison
    write_json(out / "evaluation.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description="Paper-based event D3QN replanning with rule-based QC")
    sub = parser.add_subparsers(dest="command", required=True)
    plot = sub.add_parser("plot-training", help="Overlay training and validation curves from completed runs")
    plot.add_argument("--runs", nargs="+", required=True, type=Path)
    plot.add_argument("--output", required=True, type=Path, help="Output image, for example learning_curves.png")
    plot.add_argument("--reward-window", type=int, default=500)
    has_default_dataset = (ETA_DATASET / "manifest.json").is_file()
    for command in ("run", "solve", "train", "evaluate", "parameters"):
        p = sub.add_parser(command)
        if command in ("train", "evaluate"):
            help_text = "ETA dataset directory or manifest"
            if command == "train":
                help_text += ", or a single scenario JSON"
            p.add_argument("--input", default=str(ETA_DATASET) if has_default_dataset else None,
                           required=not has_default_dataset, help=help_text)
        else:
            p.add_argument("--input", required=command != "parameters", help="Operational scenario JSON")
        p.add_argument("--settings")
        p.add_argument("--freeze-hours", type=float)
        p.add_argument("--max-vessels", type=int)
        p.add_argument("--qc-policy", choices=["max_available", "fixed", "proportional"])
        p.add_argument("--fixed-qc", type=int)
        p.add_argument("--output", default=str(PROJECT / "runs" / f"event_{command}"))
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="cpu")
        p.add_argument("--threads", type=int, default=1)
        if command == "train":
            budget = p.add_mutually_exclusive_group()
            budget.add_argument("--episodes", type=int, help="Stop after this many completed replanning forecasts")
            budget.add_argument("--rounds", type=int, help="Run this many scenarios (default: paper setting)")
            p.add_argument("--init-from-baseline")
            p.add_argument("--validate-every", type=int, help="Validate at episode 0, every N training episodes and at the end")
            p.add_argument("--reward-window", type=int, default=500, help="Training reward rolling window in episodes")
        elif command != "parameters":
            p.add_argument("--policy", choices=["dqn", "heuristic", "random"], default="heuristic")
            p.add_argument("--checkpoint")
            if command == "evaluate":
                p.add_argument("--split", choices=["validation", "test", "stress"], default="validation")
            else:
                p.add_argument("--until", type=float)
                p.add_argument("--no-auto-events", action="store_true", help="Explicit events only, for controlled ablations")
    args = parser.parse_args()
    if args.command == "plot-training":
        from .learning_curves import plot_training
        try:
            plot_training(args.runs, args.output, args.reward_window)
        except (ValueError, KeyError, OSError) as error:
            parser.exit(1, f"Error: {error}\n")
        return
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    try:
        if args.command == "parameters":
            experiment, settings = options(args, load(args.input) if args.input else {})
            value = dict(experiment=experiment.record(), paper=paper_audit(settings),
                         action_method="paper_grid_wait", chain_recovery=False, qc_decision="rule_only")
            write_json(Path(args.output) / "experiment.json", value)
            print(json.dumps(value, indent=2))
            code = 0
        elif args.command == "train":
            code = train(args)
        elif args.command == "evaluate":
            code = evaluate(args)
        else:
            code = execute(args)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")
    raise SystemExit(code)
