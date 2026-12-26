import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter

from .model import build_model
from .problem import read_problem
from .solver import solve_problem

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def optimize(args):
    problem = read_problem(args.input, args.mode, args.objective)
    out = Path(args.output)
    if args.command == "export":
        built = build_model(problem)
        try:
            out.mkdir(parents=True, exist_ok=True)
            built.model.export_as_lp(str(out / "model.lp"))
            stats = dict(mode=problem.mode, objective=problem.objective,
                         variables=built.model.number_of_variables, constraints=built.model.number_of_constraints,
                         ship_order=sorted(problem.ships), terminal_order=sorted(problem.terminals),
                         config=asdict(problem.config))
            write_json(out / "model_stats.json", stats)
        finally:
            built.model.end()
        print(f"Model exported: {(out / 'model.lp').resolve()}")
        return 0
    result = solve_problem(problem, args.time_limit, args.mip_gap, args.threads, args.seed,
                           args.log, out / "model.lp")
    result["input"] = str(Path(args.input).resolve())
    write_json(out / "result.json", result)
    if result["success"]:
        write_csv(out / "schedule.csv", result["assignments"])
        snapshot = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
        snapshot["ships"] = [asdict(s) for _, s in sorted(problem.ships.items())]
        snapshot["assignments"] = result["assignments"]
        snapshot.pop("event", None)
        # Preserve the user's config, not baseline-mode zero deviation weights.
        write_json(out / "snapshot.json", snapshot)
    print(json.dumps({k: result.get(k) for k in (
        "success", "status", "proven_optimal", "objective", "best_bound", "relative_gap",
        "variables", "constraints", "total_seconds", "reason")}, ensure_ascii=False, indent=2))
    print(f"Output: {out.resolve()}")
    if result["success"]:
        return 0
    return 1 if result["status"] in ("runtime_unavailable", "license_size_limit", "solver_error") else 2


def compare(args):
    # Both algorithms use the same input, common validator and project objective.
    d3qn_path = ROOT / "d3qn_v2"
    if str(d3qn_path) not in sys.path:
        sys.path.insert(0, str(d3qn_path))
    from harbor_replan.environment import ReplanEnv, CANDIDATE_FEATURES
    from harbor_replan.io import read_case, solve, checkpoint_contract
    scenario, sid, eta, cfg = read_case(args.input)
    problem = read_problem(args.input, "replan", "project")
    out = Path(args.output)
    results = {}
    cplex_result = solve_problem(problem, args.time_limit, args.mip_gap, args.threads,
                                  args.seed, args.log, out / "model.lp")
    results["cplex"] = cplex_result
    policies = ["greedy"] + ([] if args.skip_dqn else ["dqn"])
    agent = None
    if not args.skip_dqn:
        import torch
        from harbor_replan.agent import DDDQNAgent
        torch.set_num_threads(1)
        initial = ReplanEnv(cfg).reset(scenario, sid, eta)
        agent = DDDQNAgent(len(initial.context), CANDIDATE_FEATURES, seed=args.seed)
        agent.load_weights(args.checkpoint, checkpoint_contract(scenario, cfg))
    for policy in policies:
        started = perf_counter()
        env = ReplanEnv(cfg)
        result = solve(env, scenario, sid, eta, policy, agent)
        result["total_seconds"] = perf_counter() - started
        if result["success"]:
            errors = problem.validate(env.plan)
            if errors:
                raise AssertionError(f"D3QN/shared MILP validation mismatch: {errors}")
        results[policy] = result
    rows = []
    reference = cplex_result["objective"]
    for algorithm, result in results.items():
        value = (result["objective"] if algorithm == "cplex" else result["cost"]["total"]) if result["success"] else None
        difference = ((value - reference) / abs(reference) if reference else 0.0 if value == 0 else None) if value is not None and reference is not None else None
        rows.append(dict(algorithm=algorithm, success=result["success"], objective=value,
                         proven_optimal=result.get("proven_optimal", False),
                         elapsed_seconds=result["total_seconds"],
                         relative_difference_to_cplex_incumbent=difference))
    report = dict(input=str(Path(args.input).resolve()), objective="project", d3qn_backend="historical_candidate_v1",
                  rows=rows, cplex_best_bound=cplex_result["best_bound"],
                  cplex_relative_gap=cplex_result["relative_gap"],
                  notes=["This comparison uses the historical candidate D3QN, not the new event_replan rule-QC policy.",
                         "CPLEX optimizes all unfrozen ships over continuous positions/times; legacy D3QN uses bounded candidates.",
                         "Relative difference is to the CPLEX incumbent; it is not an optimality gap unless optimality is proven.",
                         "D3QN elapsed time excludes training and checkpoint loading. CPLEX elapsed time includes model construction."])
    for name, result in results.items():
        write_json(out / f"{name}_result.json", result)
    write_json(out / "comparison.json", report)
    write_csv(out / "comparison.csv", rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Output: {out.resolve()}")
    return 0 if cplex_result["success"] and all(r["success"] for r in results.values()) else 2


def doctor():
    import docplex
    import cplex
    from docplex.mp.model import Model
    with Model("runtime_probe") as mdl:
        x = mdl.binary_var(name="x")
        mdl.add_constraint(x >= 1)
        mdl.minimize(x)
        solution = mdl.solve()
        report = dict(docplex_version=docplex.__version__, cplex_module=cplex.__file__,
                      cplex_version=mdl.get_cplex().get_version(),
                      test_success=solution is not None and abs(solution.objective_value - 1) < 1e-8,
                      solver_status=mdl.solve_details.status)
    print(json.dumps(report, indent=2))
    return 0 if report["test_success"] else 1


def main():
    parser = argparse.ArgumentParser(description="IBM CPLEX baseline/replan berth allocation MILP")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Check the CPLEX runtime and license")
    for command in ("solve", "export", "compare"):
        p = sub.add_parser(command)
        p.add_argument("--input", required=True, help="Baseline or ETA replanning scenario JSON")
        p.add_argument("--output", default=str(PROJECT / "runs" / command))
        if command != "compare":
            p.add_argument("--mode", choices=["baseline", "replan"], default="replan")
            p.add_argument("--objective", choices=["project", "paper"], default="project")
        if command != "export":
            p.add_argument("--time-limit", type=float, default=60)
            p.add_argument("--mip-gap", type=float, default=0.0)
            p.add_argument("--threads", type=int, default=1)
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--log", action="store_true")
        if command == "compare":
            p.add_argument("--checkpoint", default=str(ROOT / "d3qn_v2" / "runs" / "train" / "checkpoint.pt"))
            p.add_argument("--skip-dqn", action="store_true", help="Explicitly compare only CPLEX and greedy")
    args = parser.parse_args()
    try:
        code = doctor() if args.command == "doctor" else compare(args) if args.command == "compare" else optimize(args)
    except (ValueError, KeyError, TypeError, OSError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")
    raise SystemExit(code)
