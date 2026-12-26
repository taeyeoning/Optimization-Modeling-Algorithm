from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from event_replan.agent import ReplanAgent, ReplanNetwork
from event_replan.config import Experiment, paper_audit
from event_replan.controller import Controller, heuristic
from event_replan.data import Snapshot, vessel
from event_replan.environment import ReplanEnvironment, SHIP_EXTRA
from harbor_common.domain import Assignment, qc_finish, qc_overloads, violations
from paper_baseline.agent import target_values, tensors
from paper_baseline.settings import PaperSettings


def ship(sid="A", eta=0, duration=4, qc=2, **kwargs):
    value = dict(id=sid, eta=eta, length=100, draft=10, duration=duration, etd=30,
                 qc=qc, min_qc=1, max_qc=4, priority=1)
    value.update(kwargs)
    return value


def data(ships=None, assignments=None, now=0, capacity=8, length=400):
    return dict(now=now, terminals=[dict(id="T", length=length, depth=15, qc_capacity=capacity)],
                ships=ships or [ship()], assignments=assignments or [])


def assignment(sid, start, end, x=0, **kwargs):
    return dict(ship_id=sid, terminal_id="T", x=x, start=start, end=end, **kwargs)


def snapshot(raw, freeze=0, policy="max_available", slots=8, fixed=2):
    return Snapshot(raw, Experiment(freeze, slots, policy, fixed), PaperSettings())


class EventFreezeTests(unittest.TestCase):
    def test_heuristic_matches_exhaustive_grid_with_future_blocker(self):
        raw = data([ship("A", duration=4), ship("B", eta=1.25, duration=2), ship("C", duration=4)],
                   [assignment("A", 0, 4), assignment("B", 1.25, 3.25, x=190)])
        env = ReplanEnvironment(snapshot(raw, freeze=2))
        feasible = env.feasible_actions()
        self.assertTrue(feasible)
        self.assertEqual(heuristic(env, env.observe()), min(feasible))
        self.assertEqual(env.actions[min(feasible)], ("T", 290))

    def test_inclusive_preberthing_freeze_boundary(self):
        raw = data([ship(eta=2)], [assignment("A", 2, 6)])
        snap = snapshot(raw, freeze=2)
        self.assertEqual(snap.frozen(), {"A"})
        self.assertEqual(snapshot(raw, freeze=1.99).frozen(), set())
        env = ReplanEnvironment(snap)
        self.assertEqual(env.plan["A"], snap.plan["A"])
        self.assertEqual(env.ships["A"].qc, 2)

    def test_started_and_completed_always_frozen_even_at_zero_window(self):
        raw = data([ship("A", duration=1), ship("B", duration=4)],
                   [assignment("A", 0, 1), assignment("B", 1, 5)], now=2)
        self.assertEqual(snapshot(raw).frozen(), {"A", "B"})

    def test_eta_missing_frozen_booking_returns_explicit_failure(self):
        raw = data([ship(eta=2)], [assignment("A", 2, 6)])
        s = snapshot(raw, freeze=2)
        original = dict(s.plan)
        c = Controller(s)
        row = c.handle_many([dict(type="eta_updated", time=0, ship_id="A", new_eta=3)])
        self.assertEqual(row["status"], "frozen_eta_conflict")
        self.assertFalse(c.report()["success"])
        self.assertIsNone(c.report()["assignments"])
        self.assertEqual(s.plan, original)

    def test_forecast_clock_does_not_slide_frozen_window(self):
        raw = data([ship(eta=3)], [assignment("A", 3, 7)])
        env = ReplanEnvironment(snapshot(raw, freeze=1))
        self.assertEqual(env.now, 3)
        self.assertNotIn("A", env.frozen)

    def test_frozen_qc_and_timing_not_changed_by_max_rule(self):
        raw = data([ship(eta=1)], [assignment("A", 1, 5)])
        s = snapshot(raw, freeze=2)
        c = Controller(s)
        row = c.handle_many([dict(type="replan", time=0)])
        self.assertTrue(row["success"])
        self.assertEqual(s.ships["A"].qc, 2)
        self.assertEqual(s.plan["A"], Assignment("A", "T", 0, 1, 5))


class QcRuleTests(unittest.TestCase):
    def test_max_available_changes_qc_and_recalculates_duration(self):
        env = ReplanEnvironment(snapshot(data()))
        proposal, adjusted = env.proposal(0)
        self.assertEqual(adjusted.qc, 4)
        self.assertEqual(adjusted.duration, 2)  # reference duration4 * QC2 / QC4
        self.assertEqual(proposal.end, 2)
        self.assertEqual(env.action_size, 41)  # QC is not another action dimension.

    def test_fixed_rule_and_constant_setup_time(self):
        raw = data([ship(duration=5, setup_hours=1)])
        env = ReplanEnvironment(snapshot(raw, policy="fixed", fixed=4))
        _, adjusted = env.proposal(0)
        self.assertEqual(adjusted.qc, 4)
        self.assertEqual(adjusted.duration, 3)  # setup1 + (5-1)*2/4

    def test_proportional_rule_uses_cargo_share(self):
        raw = data([ship("A", duration=1, qc=2, max_qc=8, priority=2),
                    ship("B", duration=3, qc=2, max_qc=8)])
        env = ReplanEnvironment(snapshot(raw, policy="proportional"))
        self.assertEqual(env.proposal(0)[1].qc, 2)
        env.step(0)
        self.assertEqual(env.pending[0], "B")
        self.assertEqual(env.proposal(10)[1].qc, 6)

    def test_fixed_rule_waits_when_its_count_is_not_available(self):
        raw = data([ship("F", duration=4, qc=3, max_qc=3), ship("A", eta=1)],
                   [assignment("F", 0, 4)], now=1, capacity=4)
        env = ReplanEnvironment(snapshot(raw, policy="fixed", fixed=2))
        self.assertIsNone(env.proposal(10))
        env2 = ReplanEnvironment(snapshot(raw, policy="max_available"))
        self.assertEqual(env2.proposal(10)[1].qc, 1)

    def test_available_qc_checked_over_full_interval_with_frozen_future(self):
        raw = data([ship("A", duration=6), ship("F", eta=2, duration=2, qc=3, min_qc=3, max_qc=3)],
                   [assignment("F", 2, 4)], capacity=4)
        env = ReplanEnvironment(snapshot(raw, freeze=2))
        _, adjusted = env.proposal(10)
        self.assertEqual(adjusted.qc, 1)  # QC2/3/4 would overbook the frozen F interval.
        self.assertEqual(adjusted.duration, 12)

    def test_resource_release_boundary_has_no_artificial_gap(self):
        raw = data([ship("A", duration=4), ship("F", eta=2, duration=2, qc=4, max_qc=4)],
                   [assignment("F", 2, 4)], capacity=4)
        env = ReplanEnvironment(snapshot(raw, freeze=2))
        self.assertEqual(env.proposal(10)[0].end, 2)
        self.assertEqual(env.proposal(10)[1].qc, 4)

    def test_actual_qc_release_can_precede_berth_departure(self):
        raw = data([ship("F", duration=4), ship("A", eta=2)], [assignment("F", 0, 4)], now=1, capacity=4)
        s = snapshot(raw)
        c = Controller(s)
        row = c.handle_many([dict(type="qc_released", time=2, ship_id="F")])
        self.assertTrue(row["success"])
        self.assertIn("qc_released", row["trigger_types"])
        self.assertNotIn("berth_freed", row["trigger_types"])
        self.assertEqual(s.plan["F"].end, 4)
        self.assertEqual(qc_finish(s.plan["F"]), 2)
        self.assertEqual(s.ships["A"].qc, 4)
        self.assertEqual(s.plan["A"].start, 2)
        self.assertEqual(s.validate(), [])

    def test_active_qc_not_rebalanced_without_actual_release(self):
        raw = data([ship("F", duration=4), ship("A", eta=1)], [assignment("F", 0, 4)], now=1, capacity=6)
        s = snapshot(raw)
        Controller(s).handle_many([dict(type="replan", time=1)])
        self.assertEqual(s.ships["F"].qc, 2)
        self.assertEqual(s.plan["F"].end, 4)
        self.assertEqual(s.ships["A"].qc, 4)

    def test_cargo_input_and_metadata_validation(self):
        v, w = vessel(ship(cargo_teu=576))
        self.assertEqual(w.crane_hours, 8)
        self.assertEqual(w.duration(4), 2)
        for row in (ship(min_qc=5, max_qc=2), ship(crane_hours=8, cargo_teu=100), ship(max_qcs=6)):
            with self.assertRaises(ValueError):
                vessel(row)

    def test_partial_qc_release_not_silently_treated_as_full(self):
        raw = data([ship("F")], [assignment("F", 0, 4)], now=1)
        c = Controller(snapshot(raw))
        with self.assertRaisesRegex(ValueError, "partial"):
            c.handle_many([dict(type="qc_released", time=2, ship_id="F", released_qc=1)])


class TriggerAndPaddingTests(unittest.TestCase):
    def test_eta_collision_triggers_but_noncollision_does_not(self):
        records = [ship("A", eta=2, duration=2, qc=1, max_qc=1), ship("B", eta=4, duration=2, qc=1, max_qc=1)]
        old = [assignment("A", 2, 4), assignment("B", 4, 6)]
        c = Controller(snapshot(data(records, old, capacity=1, length=100)))
        row = c.handle_many([dict(type="eta_updated", time=0, ship_id="A", new_eta=3)])
        self.assertTrue(row["success"])
        self.assertTrue(row["triggered"])
        self.assertEqual(row["conflicts"], ["A", "B"])
        self.assertEqual(c.snapshot.validate(), [])
        no_collision = [assignment("A", 2, 4), assignment("B", 6, 8)]
        c = Controller(snapshot(data(records, no_collision, capacity=1, length=100)))
        row = c.handle_many([dict(type="eta_updated", time=0, ship_id="A", new_eta=3)])
        self.assertFalse(row["triggered"])
        self.assertTrue(row["success"])
        self.assertEqual(c.snapshot.plan["A"].start, 3)

    def test_eta_qc_collision_detected_even_in_distinct_spatial_lanes(self):
        records = [ship("A", eta=2, duration=2), ship("B", eta=4, duration=2)]
        old = [assignment("A", 2, 4), assignment("B", 4, 6, x=100)]
        c = Controller(snapshot(data(records, old, capacity=3)))
        row = c.handle_many([dict(type="eta_updated", time=0, ship_id="A", new_eta=3)])
        self.assertIn("eta_updated", row["trigger_types"])
        self.assertEqual(row["conflicts"], ["A", "B"])
        self.assertTrue(row["success"])

    def test_new_arrival_uses_stable_slot_and_constant_dimensions(self):
        s = snapshot(data([ship("Z", eta=5)]), slots=4)
        first = ReplanEnvironment(s).observe()
        c = Controller(s)
        row = c.handle_many([dict(type="arrival", time=1, ship=ship("A"))])
        self.assertTrue(row["triggered"])
        self.assertEqual(s.slots, ["Z", "A"])
        second = c.last_environment.observe()
        self.assertEqual(first.static.shape, second.static.shape)
        self.assertEqual(first.dynamic.shape, second.dynamic.shape)
        self.assertEqual(second.extra[:4 * SHIP_EXTRA].reshape(4, SHIP_EXTRA)[:, 0].tolist(), [1, 1, 0, 0])
        self.assertEqual(second.static.reshape(4, 3)[2:].sum(), 0)
        self.assertTrue(all(h["time"] <= s.now for h in s.observations))
        for h in s.observations:
            if h["time"] < 1:
                self.assertTrue(np.all(np.asarray(h["dynamic"]).reshape(4, 3)[1] == 0))

    def test_padding_capacity_overflow_is_explicit(self):
        c = Controller(snapshot(data(), slots=1))
        with self.assertRaisesRegex(ValueError, "max_vessels"):
            c.handle_many([dict(type="arrival", time=0, ship=ship("NEW"))])
        self.assertEqual(c.snapshot.slots, ["A"])

    def test_automatic_completion_coalesces_berth_and_qc_triggers(self):
        raw = data([ship("F", duration=1, qc=1, max_qc=1), ship("A", eta=2, duration=2, qc=1, max_qc=1)],
                   [assignment("F", 0, 1), assignment("A", 2, 4)], now=.5, capacity=1, length=100)
        c = Controller(snapshot(raw))
        report = c.run([], until=3)
        self.assertTrue(report["success"])
        release = [r for r in report["events"] if abs(r["time"] - 1) < 1e-8]
        self.assertEqual(len(release), 1)
        self.assertIn("berth_freed", release[0]["trigger_types"])
        self.assertIn("qc_released", release[0]["trigger_types"])
        self.assertTrue(any("arrival" in r["trigger_types"] for r in report["events"]))
        self.assertEqual(report["operational_time"], 3)
        explicit_only = Controller(snapshot(raw)).run([], until=3, automatic=False)
        self.assertEqual(explicit_only["events"], [])

    def test_automatic_replans_respect_episode_budget_with_and_without_explicit_events(self):
        raw = data([ship("F", duration=1, qc=1, max_qc=1), ship("A", eta=2, duration=2, qc=1, max_qc=1)],
                   [assignment("F", 0, 1), assignment("A", 2, 4)], now=.5, capacity=1, length=100)
        for events in ([], [dict(type="replan", time=3)]):
            with self.subTest(events=events):
                controller = Controller(snapshot(raw))
                report = controller.run(events, until=3, max_episodes=1)
                self.assertEqual(controller.episodes, 1)
                self.assertEqual([event["time"] for event in report["events"]], [1])
                self.assertTrue(report["truncated_by_episode_budget"])

    def test_explicit_berth_freed_triggers_and_preserves_actual_end(self):
        raw = data([ship("F")], [assignment("F", 0, 4)], now=1)
        s = snapshot(raw)
        row = Controller(s).handle_many([dict(type="berth_freed", time=2, ship_id="F")])
        self.assertTrue(row["triggered"])
        self.assertTrue(row["success"])
        self.assertEqual(s.plan["F"].end, 2)
        self.assertEqual(s.ships["F"].duration, 2)

    def test_equal_time_events_are_applied_before_one_replan(self):
        raw = data([ship("F")], [assignment("F", 0, 4)], now=1)
        c = Controller(snapshot(raw))
        row = c.handle_many([dict(type="arrival", time=2, ship=ship("NEW")),
                             dict(type="berth_freed", time=2, ship_id="F")])
        self.assertTrue(row["success"])
        self.assertEqual(len(c.results), 1)
        self.assertEqual(set(row["trigger_types"]), {"arrival", "berth_freed", "qc_released"})

    def test_forecast_does_not_advance_operational_time(self):
        s = snapshot(data())
        c = Controller(s)
        row = c.handle_many([dict(type="replan", time=0)])
        self.assertTrue(row["success"])
        self.assertEqual(s.now, 0)
        self.assertGreater(row["planning"]["forecast_time"], 0)

    def test_reward_is_paper_equation_not_plan_change_cost(self):
        raw = data([ship(preferred_terminal="T")], [assignment("A", 5, 9)])
        raw["terminals"].append(dict(id="U", length=100, depth=15, qc_capacity=8))
        raw["transfer_times"] = {"T": {"U": 2}}
        env = ReplanEnvironment(snapshot(raw))
        _, reward, _, _ = env.step(40)
        self.assertEqual(reward, 170 - 2)
        self.assertEqual(env.settings.gamma, .9)
        self.assertEqual(env.history[0]["kind"], "berth")

    def test_snapshot_roundtrip_keeps_work_and_slots(self):
        original = snapshot(data([ship("Z"), ship("A", eta=2)]))
        exported = original.export()
        exported["ships"].reverse()  # Explicit slots survive an external JSON row reorder.
        copied = Snapshot(exported, original.experiment, original.settings)
        self.assertEqual(copied.slots, ["Z", "A"])
        self.assertEqual(copied.work, original.work)

    def test_unsupported_events_rejected_before_clock_changes(self):
        c = Controller(snapshot(data()))
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            c.handle_many([dict(type="unknown", time=4)])
        self.assertEqual(c.snapshot.now, 0)


class EventNetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def tiny_environment(self):
        s = snapshot(data(), slots=4)
        s.settings = PaperSettings(lstm_hidden=8, static_hidden=8, merged_hidden=16,
                                   transformer_dim=32, transformer_heads=4, transformer_ffn=64)
        return ReplanEnvironment(s)

    def test_dqn_masks_berths_during_selection_and_waits_when_blocked(self):
        env = self.tiny_environment()
        agent = ReplanAgent(env)
        state = env.observe()
        invalid = env.wait_action - 1  # Too close to the end of the quay.
        self.assertFalse(state.action_mask[invalid])
        self.assertTrue(state.action_mask[env.wait_action])
        scores = torch.zeros(1, env.action_size)
        scores[0, invalid] = 100
        scores[0, 0] = 10
        with patch.object(agent.online, "forward", return_value=scores):
            self.assertEqual(agent.act(state), 0)
        with patch.object(agent.rng, "random", return_value=0):
            self.assertTrue(all(state.action_mask[agent.act(state, train=True)] for _ in range(100)))

        raw = data([ship("A", qc=1), ship("B", qc=1)], [assignment("A", 0, 4)],
                   capacity=1, length=100)
        blocked = ReplanEnvironment(snapshot(raw, slots=4))
        blocked_state = blocked.observe()
        self.assertEqual(np.flatnonzero(blocked_state.action_mask).tolist(), [blocked.wait_action])
        agent = ReplanAgent(blocked)
        action = agent.act(blocked_state)
        self.assertEqual(action, blocked.wait_action)
        blocked.step(action)
        self.assertEqual(blocked.history[-1]["kind"], "wait")
        self.assertEqual(blocked.invalid_actions, 0)

    def test_double_dqn_next_action_uses_mask(self):
        online = torch.tensor([[10., 5., 1.], [10., 5., 1.]])
        target = torch.tensor([[100., 2., 3.], [100., 2., 3.]])
        mask = torch.tensor([[False, True, True], [False, False, True]])
        result = target_values(online, target, torch.ones(2), torch.tensor([False, True]), .9, mask)
        torch.testing.assert_close(result, torch.tensor([2.8, 1.]))

    def test_absent_ship_padding_cannot_affect_q_values(self):
        env = self.tiny_environment()
        agent = ReplanAgent(env)
        state = env.observe()
        dirty = deepcopy(state)
        dirty.static.reshape(4, 3)[1:] = 100
        dirty.dynamic.reshape(10, 4, 3)[:, 1:] = 100
        dirty.extra[:4 * SHIP_EXTRA].reshape(4, SHIP_EXTRA)[1:, 1:] = 100
        agent.online.eval()
        with torch.no_grad():
            clean_q = agent.online(*tensors([state], agent.device))
            dirty_q = agent.online(*tensors([dirty], agent.device))
        torch.testing.assert_close(clean_q, dirty_q)

    def test_event_checkpoint_and_configuration_guard(self):
        env = self.tiny_environment()
        agent = ReplanAgent(env)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "event.pt"
            agent.save(path, env.contract(), False)
            other = ReplanAgent(env)
            info = other.load(path, env.contract())
            self.assertFalse(info["training_complete"])
            self.assertEqual(other.act(env.observe()), agent.act(env.observe()))
            from argparse import Namespace
            from event_replan.cli import options
            args = Namespace(policy="dqn", checkpoint=str(path), settings=None, freeze_hours=None,
                             max_vessels=None, qc_policy=None, fixed_qc=None)
            restored_experiment, restored_settings = options(args, {"experiment": {"freeze_hours": 99, "max_vessels": 128}})
            self.assertEqual(restored_experiment, env.experiment)
            self.assertEqual(restored_settings, env.settings)
            wrong = dict(env.contract(), experiment=dict(env.experiment.record(), freeze_hours=99))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                other.load(path, wrong)

    def test_paper_learning_parameters_are_reused(self):
        env = self.tiny_environment()
        agent = ReplanAgent(env)
        self.assertEqual(agent.settings.gamma, .9)
        self.assertEqual(agent.settings.batch_size, 128)
        self.assertEqual(agent.settings.target_update_interval, 100)
        self.assertEqual(agent.settings.epsilon, .01)
        audit = paper_audit(agent.settings)
        self.assertFalse(any(line.startswith("QC count and occupied duration are fixed") for line in audit["implementation_assumptions"]))
        self.assertTrue(any("QC count is assigned" in line for line in audit["operational_extensions"]))


if __name__ == "__main__":
    unittest.main()
