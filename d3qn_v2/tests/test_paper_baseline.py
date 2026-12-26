from dataclasses import replace
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paper_baseline.agent import PaperD3QNAgent, target_values, tensors
from paper_baseline.environment import PaperBaselineEnv, read_data
from paper_baseline.model import PaperDuelingNetwork
from paper_baseline.settings import PaperSettings


def small_data(count=1, capacity=1, length=100):
    return dict(now=0, terminals=[dict(id="T", length=length, depth=15, qc_capacity=capacity)],
                ships=[dict(id=f"V{i}", eta=0, length=100, draft=10, duration=0.5,
                            etd=2, qc=1, priority=i + 1) for i in range(count)])


def paper_terminal_data():
    terminals = [dict(id="A", length=1500, depth=14, qc_capacity=16),
                 dict(id="B", length=2800, depth=17, qc_capacity=29)]
    ships = [dict(id=sid, eta=eta, length=length, draft=draft, duration=duration,
                  etd=etd, qc=qc, priority=priority, preferred_terminal=terminal)
             for sid, eta, length, draft, duration, etd, qc, priority, terminal in (
                 ("V1", 1, 350, 12, 4, 25, 3, 2, "A"),
                 ("V2", 1, 300, 11, 4, 25, 3, 3, "A"),
                 ("V3", 2, 500, 15, 6, 28, 4, 1, "B"),
                 ("V4", 4, 250, 12, 3, 27, 2, 1, "A"))]
    return dict(now=0, terminals=terminals, ships=ships, transfer_times={"A": {"B": 2}, "B": {"A": 2}})


class TinyQ(nn.Module):
    """Isolate training math/cadence; the published network has its own test."""
    def __init__(self, berth_size, vessel_count, action_size, settings):
        super().__init__()
        self.q = nn.Parameter(torch.zeros(action_size))

    def forward(self, berth, dynamic, static, target):
        return self.q.unsqueeze(0).expand(len(berth), -1)


class PaperParameterTests(unittest.TestCase):
    def test_all_published_parameters(self):
        s = PaperSettings()
        self.assertTrue(s.audit()["all_table3_match"])
        self.assertTrue(s.audit()["all_published_settings_match"])
        expected = dict(gamma=.9, learning_rate=.0001, target_update_interval=100,
                        epsilon=.01, replay_capacity=10000, batch_size=128, rounds=300)
        table_file = Path(__file__).resolve().parents[1] / "paper_baseline/table3.json"
        recorded = read_data(table_file)
        for name, value in expected.items():
            self.assertEqual(getattr(s, name), value)
            self.assertEqual(recorded[name], value)
        self.assertEqual(s.warmup_steps, 200)
        self.assertEqual((s.history_length, s.time_step, s.berth_grid, s.horizon), (10, .25, 10, 168))
        self.assertFalse(replace(s, gamma=1).audit()["all_table3_match"])
        self.assertFalse(replace(s, history_length=9).audit()["all_published_settings_match"])

    def test_undocumented_choices_are_declared(self):
        assumptions = " ".join(PaperSettings().audit()["implementation_assumptions"])
        for word in ("Adam", "QC", "Target-ship", "G", "1024", "Wait"):
            self.assertIn(word, assumptions)

    def test_invalid_parameters(self):
        for kwargs in (dict(epsilon=2), dict(gamma=-1), dict(target_update_interval=0),
                       dict(transformer_dim=1001), dict(batch_size=10001), dict(rounds=0)):
            with self.assertRaises(ValueError):
                PaperSettings(**kwargs)


class PaperEnvironmentTests(unittest.TestCase):
    def test_arrived_vessels_sorted_by_descending_priority(self):
        env = PaperBaselineEnv(small_data(count=2))
        state = env.reset()
        self.assertEqual(env.pending, ["V1", "V0"])
        self.assertEqual(state.target.tolist(), [0, 1])

    def test_grid_action_count_and_wait_index(self):
        env = PaperBaselineEnv(paper_terminal_data())
        self.assertEqual(env.action_size, 150 + 280 + 1)
        self.assertEqual(env.actions[0], ("A", 0))
        self.assertEqual(env.actions[149], ("A", 1490))
        self.assertEqual(env.actions[150], ("B", 0))
        self.assertEqual(env.wait_action, 430)

    def test_wait_advances_one_tick_after_round(self):
        env = PaperBaselineEnv(small_data())
        env.reset()
        state, reward, done, _ = env.step(env.wait_action)
        self.assertEqual(env.now, .25)
        self.assertEqual(reward, 0)
        self.assertFalse(done)
        self.assertEqual(env.status["V0"], 1)
        self.assertAlmostEqual(float(state.dynamic[-1, 0]), 1 / 3)

    def test_invalid_berth_becomes_wait(self):
        env = PaperBaselineEnv(small_data())
        env.reset()
        _, reward, done, _ = env.step(1)  # x=10 cannot fit a 100 m ship in 100 m.
        self.assertEqual(env.plan, {})
        self.assertEqual(env.invalid_actions, 1)
        self.assertEqual(env.history[-1]["kind"], "invalid_as_wait")
        self.assertEqual(reward, 0)
        self.assertFalse(done)

    def test_departure_releases_berth_and_qc_before_next_decision(self):
        env = PaperBaselineEnv(small_data(count=2))
        env.reset()
        env.step(0)   # Higher priority V1 occupies [0,.5).
        env.step(0)   # V0 cannot share either the berth or the only QC.
        self.assertEqual(env.now, .25)
        env.step(env.wait_action)
        self.assertEqual(env.now, .5)
        self.assertEqual(env.status["V1"], 3)
        self.assertIsNotNone(env.proposal(0))
        _, _, done, info = env.step(0)
        self.assertTrue(done)
        self.assertTrue(info["success"])
        self.assertEqual(env.plan["V0"].start, env.plan["V1"].end)
        self.assertEqual(info["validation_errors"], [])

    def test_three_way_qc_overload_is_detected(self):
        env = PaperBaselineEnv(small_data(count=3, capacity=2, length=300))
        env.reset()
        env.step(0)    # First vessel at x=0, QC1.
        env.step(10)   # Second vessel at x=100, QC1.
        self.assertIsNone(env.proposal(20))  # x=200 fits spatially, QC exceeds 2.

    def test_hard_departure_failure_has_no_published_schedule(self):
        data = small_data()
        data["ships"][0]["etd"] = .5
        env = PaperBaselineEnv(data)
        env.reset()
        _, _, done, info = env.step(env.wait_action)
        self.assertTrue(done)
        self.assertTrue(info["failed"])
        self.assertFalse(info["success"])
        self.assertIsNone(info["assignments"])

    def test_allocation_reward_is_G_minus_wait_and_transfer(self):
        data = small_data()
        data["terminals"].append(dict(id="U", length=100, depth=15, qc_capacity=1))
        data["ships"][0]["preferred_terminal"] = "T"
        data["transfer_times"] = {"T": {"U": 2}}
        env = PaperBaselineEnv(data)
        env.reset()
        env.step(env.wait_action)
        _, reward, _, _ = env.step(10)  # First grid point of U.
        self.assertEqual(env.G, 170)
        self.assertAlmostEqual(reward, 170 - .25 - 2)

    def test_history_is_ten_clock_frames_not_ten_actions(self):
        env = PaperBaselineEnv(small_data(count=2, capacity=2, length=200))
        state = env.reset()
        self.assertEqual(state.berth.shape, (10, 20))
        self.assertEqual(state.dynamic.shape, (10, 6))
        self.assertTrue(np.all(state.berth[:-1] == 0))
        before = state.dynamic.copy()
        state, _, _, _ = env.step(0)
        self.assertEqual(env.now, 0)
        np.testing.assert_array_equal(state.dynamic[:-1], before[:-1])
        self.assertTrue(np.any(state.berth[-1] != 0))

    def test_unarrived_vessel_is_not_a_decision_target(self):
        data = small_data(count=2)
        data["ships"][1]["eta"] = 1.1
        data["ships"][1]["etd"] = 3
        env = PaperBaselineEnv(data)
        env.reset()
        self.assertEqual(env.pending, ["V0"])
        state, _, _, _ = env.step(0)
        self.assertEqual(env.now, 1.25)
        self.assertEqual(env.pending, ["V1"])
        self.assertEqual(env.status["V0"], 3)
        self.assertEqual(state.target.tolist(), [0, 1])

    def test_existing_plan_requires_replanning_environment(self):
        data = small_data()
        data["assignments"] = [dict(ship_id="V0", terminal_id="T", x=0, start=0, end=.5)]
        with self.assertRaisesRegex(ValueError, "starts empty"):
            PaperBaselineEnv(data)

    def test_explicit_common_safety_is_honored_and_horizon_mismatch_rejected(self):
        data = small_data()
        data["config"] = dict(safety_ratio=.1)
        env = PaperBaselineEnv(data)
        env.reset()
        self.assertEqual(env.feasible_actions(), [])
        data["config"] = dict(horizon=48)
        with self.assertRaisesRegex(ValueError, "horizon"):
            PaperBaselineEnv(data)

    def test_depth_and_crane_incompatible_actions_become_wait(self):
        data = small_data()
        data["ships"][0]["draft"] = 16
        env = PaperBaselineEnv(data)
        env.reset()
        self.assertEqual(env.feasible_actions(), [])
        env.step(0)
        self.assertEqual(env.invalid_actions, 1)

    def test_generated_baseline_can_initialize_legacy_replanner(self):
        from harbor_replan.environment import ReplanEnv
        from harbor_replan.domain import Config, Scenario
        from harbor_replan.io import solve
        env = PaperBaselineEnv(paper_terminal_data())
        env.reset()
        while not env.done:
            feasible = env.feasible_actions()
            env.step(feasible[0] if feasible else env.wait_action)
        self.assertTrue(env.info()["success"])
        snapshot = Scenario(list(env.terminals.values()), list(env.ships.values()), env.plan, now=0)
        result = solve(ReplanEnv(Config()), snapshot, "V2", 1.5)
        self.assertTrue(result["success"])


class PaperLearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_equation_39_and_terminal_bootstrap(self):
        online = torch.tensor([[5., 1.], [5., 1.]])
        target = torch.tensor([[2., 99.], [2., 99.]])
        result = target_values(online, target, torch.tensor([1., 1.]), torch.tensor([False, True]), .9)
        torch.testing.assert_close(result, torch.tensor([2.8, 1.]))

    def test_strict_200_step_warmup_mse_and_hard_target_at_100(self):
        env = PaperBaselineEnv(small_data())
        state = env.reset()
        agent = PaperD3QNAgent(10, 1, 11, network_factory=TinyQ)
        for _ in range(200):
            self.assertIsNone(agent.step(state, 0, 1., state, True))
        self.assertEqual(agent.updates, 0)
        self.assertEqual(agent.target_copies, 2)
        loss = agent.step(state, 0, 1., state, True)
        self.assertAlmostEqual(loss, 1.)  # MSE(0,1), not Huber's .5.
        self.assertEqual(agent.updates, 1)
        self.assertGreater(agent.online.q[0].item(), 0)
        self.assertEqual(agent.target.q[0].item(), 0)
        for _ in range(98):
            agent.step(state, 0, 1., state, True)
        self.assertEqual(agent.total_steps, 299)
        self.assertEqual(agent.target.q[0].item(), 0)
        agent.step(state, 0, 1., state, True)
        torch.testing.assert_close(agent.online.q, agent.target.q)
        self.assertEqual(agent.target_copies, 3)
        self.assertTrue(all(p.grad is None for p in agent.target.parameters()))

    def test_epsilon_is_fixed_and_exploration_uses_full_action_space(self):
        state = PaperBaselineEnv(small_data()).reset()
        agent = PaperD3QNAgent(10, 1, 11, network_factory=TinyQ)
        with patch.object(agent.rng, "random", return_value=.005), patch.object(agent.rng, "randrange", return_value=10):
            self.assertEqual(agent.act(state, train=True), 10)
            self.assertEqual(agent.act(state, train=False), 0)
        self.assertEqual(agent.settings.epsilon, .01)

    def test_published_network_dimensions_and_dueling_batch_independence(self):
        settings = PaperSettings()
        model = PaperDuelingNetwork(10, 2, 11, settings).eval()
        self.assertEqual(model.berth_lstm.hidden_size, 256)
        self.assertEqual(model.dynamic_lstm.hidden_size, 256)
        self.assertEqual(model.static_fc[0].out_features, 256)
        self.assertEqual(model.merge_fc[0].out_features, 512)
        self.assertEqual(model.project.out_features, 1024)
        captured = []
        hook = model.value.register_forward_hook(lambda module, inputs, output: captured.append(output))
        inputs = (torch.randn(2, 10, 10), torch.randn(2, 10, 6), torch.randn(2, 6), torch.tensor([[1., 0.], [0., 1.]]))
        with torch.no_grad():
            batch = model(*inputs)
            alone = model(*(x[:1] for x in inputs))
        hook.remove()
        self.assertEqual(batch.shape, (2, 11))
        self.assertTrue(torch.isfinite(batch).all())
        torch.testing.assert_close(batch.mean(dim=1, keepdim=True), captured[0])
        torch.testing.assert_close(batch[:1], alone, atol=2e-6, rtol=2e-5)

    def test_checkpoint_roundtrip_and_legacy_rejection(self):
        env = PaperBaselineEnv(small_data())
        state = env.reset()
        agent = PaperD3QNAgent(10, 1, 11, network_factory=TinyQ)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "paper.pt"
            agent.save(path, env.contract(), training_complete=False)
            restored = PaperD3QNAgent(10, 1, 11, network_factory=TinyQ)
            info = restored.load(path, env.contract())
            self.assertFalse(info["training_complete"])
            self.assertEqual(restored.act(state), agent.act(state))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                restored.load(path, {"wrong": 1})
            torch.save(dict(format="legacy_candidate"), path)
            with self.assertRaisesRegex(ValueError, "legacy"):
                restored.load(path, env.contract())


if __name__ == "__main__":
    unittest.main()
