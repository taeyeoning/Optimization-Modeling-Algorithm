from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from berth_milp.model import build_model
from berth_milp.problem import prepare_problem, read_problem
from berth_milp.solver import solve_problem
from harbor_common.domain import Assignment

def case(qc_capacity=4, length=300):
    return dict(now=0, terminals=[dict(id="T", length=length, depth=15, qc_capacity=qc_capacity)],
                ships=[dict(id=sid, eta=1, length=100, draft=10, duration=4, etd=20, qc=2)
                       for sid in ("a", "b")])


def frozen_replan_case():
    terminals = [dict(id="A", length=600, depth=14, qc_capacity=6),
                 dict(id="B", length=800, depth=17, qc_capacity=8)]
    ships, assignments = [], []
    for sid, eta, etd, priority in (("F", 0, 4, 1), ("V1", 4, 9, 2), ("V2", 8, 13, 1),
                                    ("V3", 12, 17, 1), ("B1", 3, 12, 1), ("B2", 11, 20, 1)):
        on_a = not sid.startswith("B")
        duration = 4 if on_a else 8
        ships.append(dict(id=sid, eta=eta, etd=etd, priority=priority, duration=duration,
                          length=350 if on_a else 500, draft=12 if on_a else 15, qc=3 if on_a else 4))
        assignments.append(dict(ship_id=sid, terminal_id="A" if on_a else "B", x=0,
                                start=eta, end=eta + duration))
    return dict(now=2, terminals=terminals, ships=ships, assignments=assignments,
                event=dict(ship_id="V1", new_eta=6))


class MilpTests(unittest.TestCase):
    def test_early_qc_release_does_not_force_berth_departure(self):
        data = dict(now=1.5, terminals=[dict(id="T", length=400, depth=15, qc_capacity=2)],
                    ships=[dict(id="F", eta=0, length=100, draft=10, duration=4, etd=10, qc=2),
                           dict(id="N", eta=1.5, length=100, draft=10, duration=1, etd=10, qc=2)],
                    assignments=[dict(ship_id="F", terminal_id="T", x=0, start=0, end=4, qc_end=1)])
        _, result, plan = self.solve(data)
        self.assertAlmostEqual(result["objective"], 0)
        self.assertAlmostEqual(plan["N"].start, 1.5)
        self.assertEqual(plan["F"].end, 4)
        self.assertEqual(plan["F"].qc_end, 1)

    def solve(self, data, mode="baseline", objective="project"):
        problem = prepare_problem(data, mode, objective)
        result = solve_problem(problem, time_limit=10)
        self.assertTrue(result["success"], result)
        self.assertTrue(result["proven_optimal"], result)
        plan = {a["ship_id"]: Assignment(**a) for a in result["assignments"]}
        self.assertEqual(problem.validate(plan), [])
        self.assertAlmostEqual(result["objective"], problem.cost(plan)["objective"], places=5)
        return problem, result, plan

    def test_baseline_empty_plan_simultaneous_feasible(self):
        _, result, plan = self.solve(case())
        self.assertAlmostEqual(result["objective"], 0)
        self.assertAlmostEqual(plan["a"].start, 1)
        self.assertAlmostEqual(plan["b"].start, 1)

    def test_qc_capacity_forces_sequential_service_in_distinct_space(self):
        _, result, plan = self.solve(case(qc_capacity=3))
        self.assertAlmostEqual(result["objective"], 4)
        self.assertAlmostEqual(abs(plan["a"].start - plan["b"].start), 4)

    def test_space_forces_sequential_service_with_sufficient_qc(self):
        _, result, _ = self.solve(case(length=100))
        self.assertAlmostEqual(result["objective"], 4)

    def test_three_way_qc_capacity_not_just_pairwise_demand(self):
        data = case(qc_capacity=5)
        data["ships"].append(dict(data["ships"][0], id="c"))
        _, result, _ = self.solve(data)
        # Each pair uses only 4 QC, but three simultaneous ships would use 6.
        self.assertAlmostEqual(result["objective"], 4)

    def test_half_open_release_allows_exact_reuse(self):
        data = case(length=100)
        data["ships"][1]["eta"] = 5
        _, result, plan = self.solve(data)
        self.assertAlmostEqual(result["objective"], 0)
        self.assertAlmostEqual(plan["a"].end, plan["b"].start)

    def test_depth_restricts_terminal_selection(self):
        data = case()
        data["terminals"].append(dict(id="deep", length=300, depth=20, qc_capacity=4))
        data["ships"][0]["draft"] = 16
        _, _, plan = self.solve(data)
        self.assertEqual(plan["a"].terminal_id, "deep")

    def test_safety_ratio_reduces_available_space(self):
        data = case(length=200)
        _, plain, _ = self.solve(data)
        data["config"] = dict(safety_ratio=0.15)
        _, safer, _ = self.solve(data)
        self.assertAlmostEqual(plain["objective"], 0)
        self.assertAlmostEqual(safer["objective"], 4)

    def test_soft_departure_penalty_and_hard_infeasibility(self):
        data = case(length=100)
        for s in data["ships"]:
            s["etd"] = 5
        _, result, _ = self.solve(data)
        self.assertAlmostEqual(result["objective"], 12)  # wait 4 + delay 4*2
        data["config"] = dict(hard_etd=True)
        failed = solve_problem(prepare_problem(data, "baseline"))
        self.assertFalse(failed["success"])
        self.assertIn("infeasible", failed["status"].lower())
        self.assertIsNone(failed["assignments"])

    def test_no_compatible_terminal_returns_infeasible(self):
        data = case()
        data["ships"][0]["draft"] = 25
        result = solve_problem(prepare_problem(data, "baseline"))
        self.assertFalse(result["success"])
        self.assertIn("infeasible", result["status"].lower())
        self.assertNotEqual(result["status"], "solver_error")

    def test_known_replan_optimum_and_frozen_invariance(self):
        data = frozen_replan_case()
        problem, result, plan = self.solve(data, "replan")
        self.assertAlmostEqual(result["objective"], 15)
        self.assertEqual(problem.frozen, {"F"})
        self.assertEqual(plan["F"], problem.scenario.baseline["F"])
        self.assertEqual(data["ships"][1]["eta"], 4)  # Source never mutated.
        self.assertEqual(problem.ships["V1"].eta, 6)

    def test_frozen_event_rejected(self):
        data = frozen_replan_case()
        data["event"] = dict(ship_id="F", new_eta=3)
        with self.assertRaisesRegex(ValueError, "frozen"):
            prepare_problem(data, "replan")

    def test_additional_freeze_window(self):
        data = frozen_replan_case()
        data["config"] = dict(freeze_hours=3)
        with self.assertRaisesRegex(ValueError, "frozen"):
            prepare_problem(data, "replan")

    def test_baseline_objective_has_no_old_plan_change_penalty(self):
        data = case()
        data["assignments"] = [dict(ship_id=sid, terminal_id="T", x=0, start=start, end=start + 4)
                               for sid, start in (("a", 10), ("b", 14))]
        problem, result, _ = self.solve(data)
        self.assertAlmostEqual(result["objective"], 0)
        self.assertEqual(problem.config.time_change_weight, 0)

    def test_paper_weighted_port_stay_transfer_and_pre_storage(self):
        data = dict(now=0, terminals=[dict(id="A", length=300, depth=10, qc_capacity=2),
                                     dict(id="B", length=300, depth=20, qc_capacity=2)],
                    ships=[dict(id="a", eta=1, length=100, draft=15, duration=4, etd=20,
                                qc=1, priority=2, preferred_terminal="A")],
                    transfer_times={"A": {"B": 3}}, pre_storage={"a": 2})
        problem, result, plan = self.solve(data, objective="paper")
        self.assertTrue(problem.config.hard_etd)
        self.assertEqual(plan["a"].terminal_id, "B")
        self.assertAlmostEqual(result["objective"], 2 * (4 + 3 + 2))

    def test_export_complete_linear_model(self):
        built = build_model(prepare_problem(case(), "baseline"))
        try:
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "model.lp"
                built.model.export_as_lp(str(path))
                text = path.read_text(encoding="utf-8")
                for constraint in ("rectangle_separation", "qc_nonoverlap", "qc_count", "arrival"):
                    self.assertIn(constraint, text)
        finally:
            built.model.end()

    def test_license_failure_is_not_reported_as_infeasibility(self):
        from docplex.mp.model import Model
        with patch.object(Model, "solve", side_effect=RuntimeError("CPLEX Error 1016: size limits exceeded")):
            result = solve_problem(prepare_problem(case(), "baseline"))
        self.assertEqual(result["status"], "license_size_limit")
        self.assertFalse(result["success"])
        self.assertIsNone(result["assignments"])

    def test_runtime_failure_is_explicit(self):
        from docplex.mp.model import Model
        with patch.object(Model, "solve", side_effect=RuntimeError("No CPLEX runtime found")):
            result = solve_problem(prepare_problem(case(), "baseline"))
        self.assertEqual(result["status"], "runtime_unavailable")
        self.assertFalse(result["proven_optimal"])

    def test_invalid_solver_options_and_duplicate_assignments(self):
        p = prepare_problem(case(), "baseline")
        for kwargs in (dict(time_limit=0), dict(mip_gap=-1), dict(threads=0)):
            with self.assertRaises(ValueError):
                solve_problem(p, **kwargs)
        data = case()
        a = dict(ship_id="a", terminal_id="T", x=0, start=1, end=5)
        data["assignments"] = [a, deepcopy(a)]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            prepare_problem(data, "baseline")

    def test_time_limit_never_labels_missing_incumbent_optimal(self):
        result = solve_problem(prepare_problem(case(qc_capacity=3), "baseline"), time_limit=1e-6)
        if not result["success"]:
            self.assertFalse(result["proven_optimal"])
            self.assertIsNone(result["assignments"])
        else:
            self.assertIsNotNone(result["objective"])


if __name__ == "__main__":
    unittest.main()
