"""Run CPLEX and publish only a complete, independently validated incumbent."""
from dataclasses import asdict, replace
import math
from pathlib import Path
from time import perf_counter

from harbor_common.domain import Assignment

from .model import build_model


def finite(value):
    return float(value) if value is not None and math.isfinite(value) and abs(value) < 1e19 else None


def solve_problem(problem, time_limit=60.0, mip_gap=0.0, threads=1, seed=0, log=False, lp_path=None):
    if not math.isfinite(time_limit) or time_limit <= 0 or not math.isfinite(mip_gap) or not 0 <= mip_gap <= 1:
        raise ValueError("Invalid time limit or MIP gap")
    if not isinstance(threads, int) or threads < 1 or not isinstance(seed, int) or seed < 0:
        raise ValueError("threads must be positive; seed must be nonnegative")
    t0 = perf_counter()
    built = build_model(problem)
    mdl = built.model
    result = dict(algorithm="cplex_milp", mode=problem.mode, objective_name=problem.objective,
                  success=False, proven_optimal=False, status=None, objective=None,
                  best_bound=None, relative_gap=None, assignments=None, cost=None,
                  frozen=sorted(problem.frozen), event=problem.event,
                  variables=mdl.number_of_variables, constraints=mdl.number_of_constraints,
                  ship_order=sorted(problem.ships), terminal_order=sorted(problem.terminals),
                  time_limit_seconds=time_limit, requested_mip_gap=mip_gap,
                  config=asdict(problem.config))
    try:
        if lp_path:
            path = Path(lp_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            mdl.export_as_lp(str(path))
            result["lp_path"] = str(path.resolve())
        result["build_seconds"] = perf_counter() - t0
        mdl.parameters.timelimit = time_limit
        mdl.parameters.mip.tolerances.mipgap = mip_gap
        mdl.parameters.mip.tolerances.absmipgap = 0
        mdl.parameters.threads = threads
        mdl.parameters.randomseed = seed
        mdl.parameters.simplex.tolerances.feasibility = 1e-9
        mdl.parameters.mip.tolerances.integrality = 1e-9
        solution = mdl.solve(log_output=log)
        details = mdl.solve_details
        result.update(status=details.status, status_code=details.status_code,
                      solver_seconds=details.time, best_bound=finite(details.best_bound),
                      relative_gap=finite(details.mip_relative_gap), limit_reached=details.has_hit_limit(),
                      cplex_version=mdl.get_cplex().get_version())
        if solution is None:
            result["reason"] = "No feasible incumbent returned; inspect solver status (not necessarily infeasible)"
            return result
        plan = {}
        for sid, s in problem.ships.items():
            tid = max(problem.terminals, key=lambda q: solution.get_value(built.terminal[sid, q]))
            start = float(solution.get_value(built.start[sid]))
            x = float(solution.get_value(built.position[sid]))
            plan[sid] = Assignment(sid, tid, x, start, start + s.duration)
            old = problem.scenario.baseline.get(sid)
            if old and old.qc_end is not None:
                expression = built.qc_end[sid]
                value = float(expression) if isinstance(expression, (int, float)) else float(solution.get_value(expression))
                plan[sid] = replace(plan[sid], qc_end=value)
            if sid in problem.frozen:
                plan[sid] = problem.scenario.baseline[sid]
        errors = problem.validate(plan)
        if errors:
            result.update(status="numerical_validation_failure", validation_errors=errors,
                          reason="CPLEX incumbent did not pass the shared feasibility validator")
            return result
        cost = problem.cost(plan)
        objective = float(solution.objective_value)
        if abs(objective - cost["objective"]) > 1e-5 * max(1, abs(objective)):
            result.update(status="objective_validation_failure", reason="Model and recomputed costs disagree",
                          solver_objective=objective, recomputed_objective=cost["objective"])
            return result
        result.update(success=True, objective=cost["objective"], cost=cost,
                      solver_objective=objective, assignments=[asdict(a) for _, a in sorted(plan.items())])
        result["proven_optimal"] = bool(details.status_code == 101
                                        and result["relative_gap"] is not None and result["relative_gap"] <= 1e-8)
        return result
    except Exception as error:
        # Keep runtime/license failures distinct from a mathematical infeasibility.
        text = str(error)
        if "1016" in text or "size limit" in text.lower() or "limits exceeded" in text.lower():
            status = "license_size_limit"
        elif "runtime" in text.lower() or "no module" in text.lower():
            status = "runtime_unavailable"
        else:
            status = "solver_error"
        result.update(status=status, reason=text)
        return result
    finally:
        result["total_seconds"] = perf_counter() - t0
        mdl.end()
