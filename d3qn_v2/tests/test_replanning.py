import math
from dataclasses import replace
from pathlib import Path
import random
import tempfile
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from harbor_replan.agent import DDDQNAgent, double_dqn_targets
from harbor_replan.candidates import chain_recovery
from harbor_replan.domain import (Assignment, Config, Scenario, Ship, Terminal,
                                  fits, overlaps, violations)
from harbor_replan.environment import CANDIDATE_FEATURES, ReplanEnv
from harbor_replan.io import checkpoint_contract, solve
from harbor_replan.model import DuelQNetwork
from harbor_replan.replay import DualReplayBuffer, Transition
from harbor_replan.scenarios import synthetic_case

ROOT = Path(__file__).resolve().parents[1]


def sample():
    terminals = [Terminal("A", 600, 14, 6), Terminal("B", 800, 17, 8)]
    ships = [
        Ship("F", 0, 350, 12, 4, 4, 3),
        Ship("V1", 4, 350, 12, 4, 9, 3, priority=2),
        Ship("V2", 8, 350, 12, 4, 13, 3),
        Ship("V3", 12, 350, 12, 4, 17, 3),
        Ship("B1", 3, 500, 15, 8, 12, 4),
        Ship("B2", 11, 500, 15, 8, 20, 4),
    ]
    plan = {s.id: Assignment(s.id, "B" if s.id.startswith("B") else "A", 0, s.eta, s.eta + s.duration)
            for s in ships}
    scenario, config = Scenario(terminals, ships, plan, now=2), Config()
    scenario.check(config)
    return scenario, "V1", 6.0, config


class GeometryTests(unittest.TestCase):
    def test_half_open_space_and_time(self):
        cfg = Config()
        ships = {"a": Ship("a", 0, 100, 10, 2, 8), "b": Ship("b", 0, 100, 10, 2, 8)}
        a = Assignment("a", "T", 0, 0, 2)
        self.assertFalse(overlaps(a, Assignment("b", "T", 100, 0, 2), ships, cfg))
        self.assertFalse(overlaps(a, Assignment("b", "T", 0, 2, 4), ships, cfg))
        self.assertTrue(overlaps(a, Assignment("b", "T", 99, 1, 3), ships, cfg))

    def test_qc_shared_even_without_spatial_overlap_and_release_boundary(self):
        ships = {"a": Ship("a", 0, 100, 10, 2, 8, 2), "b": Ship("b", 0, 100, 10, 2, 8, 2)}
        terminals = {"T": Terminal("T", 300, 15, 3)}
        plan = {"a": Assignment("a", "T", 0, 0, 2), "b": Assignment("b", "T", 100, 0, 2)}
        self.assertTrue(any(e.startswith("qc:") for e in violations(plan, ships, terminals, Config())))
        plan["b"] = Assignment("b", "T", 100, 2, 4)
        self.assertEqual(violations(plan, ships, terminals, Config()), [])

    def test_fast_insertion_matches_full_validation(self):
        scenario, _, _, cfg = sample()
        ships = {s.id: s for s in scenario.ships}
        terminals = {t.id: t for t in scenario.terminals}
        others = {sid: a for sid, a in scenario.baseline.items() if sid != "V1"}
        for tid in terminals:
            for x in (0, 250, 450):
                for start in (4, 6, 8, 12, 16, 20):
                    a = Assignment("V1", tid, x, start, start + 4)
                    full = dict(others, V1=a)
                    self.assertEqual(fits(a, others, ships, terminals, cfg),
                                     not violations(full, ships, terminals, cfg))

    def test_safety_depth_and_hard_etd(self):
        s = Ship("a", 0, 100, 14, 2, 1)
        a = Assignment("a", "T", 0, 0, 2)
        errors = violations({"a": a}, {"a": s}, {"T": Terminal("T", 110, 14, 3)},
                            Config(safety_ratio=0.15, under_keel=0.1, hard_etd=True))
        self.assertEqual({e.split(":")[0] for e in errors}, {"length", "depth", "etd"})

    def test_invalid_baseline_and_config_rejected(self):
        scenario, _, _, cfg = sample()
        broken = dict(scenario.baseline)
        broken["V1"] = replace(broken["V1"], start=float("nan"))
        with self.assertRaises(ValueError):
            replace(scenario, baseline=broken).check(cfg)
        for kwargs in (dict(max_chain=0), dict(max_candidates=1), dict(wait_weight=-1), dict(max_ships=2.5)):
            with self.assertRaises(ValueError):
                Config(**kwargs)


class ReplanningTests(unittest.TestCase):
    def test_chain_then_affected_ship_decisions(self):
        scenario, sid, eta, cfg = sample()
        env = ReplanEnv(cfg)
        env.reset(scenario, sid, eta)
        matches = [i for i, c in enumerate(env.candidates) if c.kind == "chain"
                   and c.assignment.terminal_id == "A" and c.assignment.x == 0]
        self.assertTrue(matches)
        c = env.candidates[matches[0]]
        self.assertEqual(c.moved, ("V2", "V3"))
        self.assertEqual(c.plan["V2"].start, 10)
        self.assertEqual(c.plan["V3"].start, 14)
        self.assertEqual(c.plan["F"], scenario.baseline["F"])
        _, reward, done, _ = env.step(matches[0])
        total_reward = reward
        self.assertFalse(done)
        self.assertEqual(env.pending, ["V2", "V3"])
        while not env.done:
            idx = min(range(len(env.candidates)), key=lambda i: env.candidates[i].cost)
            _, reward, _, _ = env.step(idx)
            total_reward += reward
        self.assertEqual(env.steps, 3)
        self.assertAlmostEqual(total_reward, -env.cost()["total"])
        self.assertLessEqual(env.steps, len(scenario.ships))
        self.assertEqual(violations(env.plan, env.ships, env.terminals, cfg, scenario.baseline, env.frozen), [])
        self.assertEqual(scenario.baseline["V2"].start, 8)  # Input is unchanged.

    def test_frozen_window_and_started_ship(self):
        scenario, _, _, cfg = sample()
        for target, conf in (("F", cfg), ("V1", replace(cfg, freeze_hours=3))):
            with self.assertRaisesRegex(ValueError, "frozen"):
                ReplanEnv(conf).reset(scenario, target, 9)

    def test_noop_event(self):
        scenario, sid, _, cfg = sample()
        env = ReplanEnv(cfg)
        result = solve(env, scenario, sid, 4)
        self.assertTrue(result["success"])
        self.assertEqual(result["steps"], 0)
        self.assertEqual(env.plan, scenario.baseline)

    def test_early_eta_and_time_lower_bound(self):
        scenario, sid, _, cfg = sample()
        env = ReplanEnv(cfg)
        result = solve(env, scenario, sid, 1)
        self.assertTrue(result["success"])
        self.assertGreaterEqual(env.plan[sid].start, scenario.now)
        self.assertEqual(env.plan["F"], scenario.baseline["F"])

    def test_search_failure_does_not_publish_schedule(self):
        scenario, sid, _, cfg = sample()
        result = solve(ReplanEnv(cfg), scenario, sid, 167)
        self.assertFalse(result["success"])
        self.assertTrue(result["failed"])
        self.assertIsNone(result["assignments"])
        self.assertIn("limits", result["reason"])

    def test_bad_action_is_not_treated_as_a_valid_candidate(self):
        scenario, sid, eta, cfg = sample()
        env = ReplanEnv(cfg)
        env.reset(scenario, sid, eta)
        for action in (-1, cfg.max_candidates, True, 0.5):
            with self.assertRaises(ValueError):
                env.step(action)

    def test_chain_bound_and_rollback(self):
        scenario, sid, eta, cfg = sample()
        ships = {s.id: s for s in scenario.ships}
        ships[sid] = replace(ships[sid], eta=eta)
        proposal = replace(scenario.baseline[sid], start=6, end=10)
        others = {k: v for k, v in scenario.baseline.items() if k != sid}
        saved = dict(others)
        result = chain_recovery(proposal, others, ships, {t.id: t for t in scenario.terminals},
                                replace(cfg, max_chain=1), {"F"}, scenario.now)
        self.assertIsNone(result)
        self.assertEqual(others, saved)

    def test_qc_chain_recovery_in_separate_spatial_lanes(self):
        cfg = Config()
        ships = {sid: Ship(sid, eta, 100, 10, 4, 30, 2) for sid, eta in (("a", 4), ("b", 8))}
        plan = {"b": Assignment("b", "T", 100, 8, 12)}
        result = chain_recovery(Assignment("a", "T", 0, 6, 10), plan, ships,
                                {"T": Terminal("T", 300, 15, 3)}, cfg, set(), 0)
        self.assertIsNotNone(result)
        self.assertEqual(result[0]["b"].start, 10)

    def test_successive_events_from_operational_snapshot(self):
        scenario, sid, eta, cfg = sample()
        env = ReplanEnv(cfg)
        self.assertTrue(solve(env, scenario, sid, eta)["success"])
        updated = Scenario(scenario.terminals, list(env.ships.values()), dict(env.plan), scenario.now)
        second = solve(ReplanEnv(cfg), updated, "V2", 11)
        self.assertTrue(second["success"])

    def test_randomized_constraints_and_termination(self):
        for seed in range(30):
            cfg = Config(max_ships=16)
            scenario, sid, eta = synthetic_case(seed, cfg)
            for policy in ("greedy", "random"):
                with self.subTest(seed=seed, policy=policy):
                    env = ReplanEnv(cfg)
                    result = solve(env, scenario, sid, eta, policy, rng=random.Random(seed))
                    self.assertLessEqual(env.steps, len(scenario.ships))
                    if result["success"]:
                        self.assertEqual(set(env.plan), {s.id for s in scenario.ships})
                        self.assertEqual(violations(env.plan, env.ships, env.terminals, cfg, scenario.baseline, env.frozen), [])


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_double_target_uses_online_argmax_target_evaluation_and_done(self):
        online = torch.tensor([[2., 999., 4.], [2., 3., 4.], [9., 1., 0.]])
        target = torch.tensor([[20., 999., 7.], [20., 30., 40.], [90., 10., 0.]])
        mask = torch.tensor([[True, False, True], [False, False, False], [True, True, True]])
        result = double_dqn_targets(online, target, mask, torch.tensor([1., 2., 3.]),
                                    torch.tensor([False, True, True]), 0.5)
        torch.testing.assert_close(result, torch.tensor([4.5, 2., 3.]))
        self.assertTrue(torch.isfinite(result).all())

    def test_dueling_batch_independence_and_candidate_permutation(self):
        torch.manual_seed(0)
        model = DuelQNetwork(5, 3)
        contexts = torch.randn(2, 5)
        candidates = torch.randn(2, 4, 3)
        mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
        batch = model(contexts, candidates, mask)
        alone = model(contexts[:1], candidates[:1], mask[:1])
        torch.testing.assert_close(batch[:1], alone)
        perm = [1, 3, 0, 2]
        permuted = model(contexts, candidates[:, perm], mask[:, perm])
        torch.testing.assert_close(permuted, batch[:, perm])

    def test_masks_replay_training_and_checkpoint_roundtrip(self):
        scenario, sid, eta, cfg = sample()
        env = ReplanEnv(cfg)
        state = env.reset(scenario, sid, eta)
        agent = DDDQNAgent(len(state.context), CANDIDATE_FEATURES, batch_size=1, seed=7)
        for _ in range(20):
            action = agent.act(state, eps=1)
            self.assertTrue(state.mask[action])
        action = agent.act(state)
        nxt, reward, done, _ = env.step(action)
        original = [p.detach().clone() for p in agent.qnetwork_local.parameters()]
        loss = agent.step(state, action, reward, nxt, done)
        self.assertTrue(math.isfinite(loss))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(original, agent.qnetwork_local.parameters())))
        contract = checkpoint_contract(scenario, cfg)
        (ROOT / "tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as temp:
            path = Path(temp) / "model.pt"
            agent.save_weights(path, contract)
            restored = DDDQNAgent(len(state.context), CANDIDATE_FEATURES)
            restored.load_weights(path, contract)
            self.assertEqual(agent.act(state), restored.act(state))
            with self.assertRaises(ValueError):
                restored.load_weights(path, {"different": True})

    def test_dual_replay_ring_mixture_and_priorities(self):
        replay = DualReplayBuffer(capacity=4, recent_capacity=2, recent_ratio=0.5)
        for i in range(6):
            replay.add(Transition(None, i, 0, None, True, feasible_count=i + 1))
        self.assertEqual(sorted(e.action for e in replay.items), [2, 3, 4, 5])
        p = replay.probabilities()
        self.assertAlmostEqual(float(p.sum()), 1)
        self.assertTrue(np.all(p > 0))
        self.assertGreater(p[0], p[2])  # Slots 0/1 contain the two newest insertions.
        replay.update([2, 2], [3, 8])
        self.assertAlmostEqual(replay.td[2], 8.0001)
        _, indices, weights = replay.sample(16)
        self.assertEqual(len(indices), 16)
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue(np.all(weights <= 1))


if __name__ == "__main__":
    unittest.main()
