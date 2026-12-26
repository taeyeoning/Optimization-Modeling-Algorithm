from argparse import Namespace
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from event_replan.cli import ETA_DATASET, execute, train
from event_replan.comparison import compare_test_plans
from event_replan.config import Experiment
from event_replan.dataset import Dataset, FORMAT, SPLITS, load, load_input
from event_replan.generate_eta import generate, generate_case


TRAIN_CASE = ETA_DATASET / "train" / "train-0001.json"


class EtaDatasetTests(unittest.TestCase):
    def test_single_file_execution_writes_checkpoint_contract(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            args = Namespace(input=str(TRAIN_CASE), output=tmp, settings=None, policy="heuristic",
                             freeze_hours=None, max_vessels=None, qc_policy=None, fixed_qc=None,
                             seed=0, until=None, no_auto_events=False)
            self.assertEqual(execute(args), 0)
            report = load(Path(tmp) / "experiment.json")
            self.assertEqual(report["contract"]["format"], "event_replan_v1")

    def test_generated_eta_chain_and_reference_outcomes(self):
        counts = dict(train=2, validation=5, test=1, stress=0)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp) / "dataset"
            manifest = generate(root, counts, 20261112, 2)
            dataset = load_input(root)
            audit = [json.loads(line) for line in (root / "eta_updates.jsonl").read_text().splitlines()]
            self.assertEqual({k: len(v) for k, v in dataset.splits.items()}, counts)
            self.assertEqual(manifest["statistics"]["validation"]["kind"]["eta_no_conflict"], 1)
            for split, entries in dataset.splits.items():
                for entry in entries:
                    case = dataset.scenario(entry)
                    expected = {ship["id"]: ship["eta"] for ship in case["ships"]}
                    model_events = [e for e in case["events"] if e["type"] == "eta_updated"]
                    updates = [u for u in audit if u["scenario_id"] == case["scenario_id"]]
                    self.assertEqual(len(updates), entry["eta_updates"])
                    self.assertEqual(len(updates), len(model_events))
                    for event, update in zip(model_events, updates):
                        self.assertEqual(set(event), {"type", "time", "ship_id", "new_eta"})
                        self.assertEqual({k: event[k] for k in ("time", "ship_id", "new_eta")},
                                         {k: update[k] for k in ("time", "ship_id", "new_eta")})
                        sid = update["ship_id"]
                        self.assertEqual(update["old_eta"], expected[sid])
                        self.assertLess(case["until"], min(expected[sid], update["new_eta"], update["ata"]))
                        expected[sid] = update["new_eta"]
                    if split == "train":
                        self.assertGreater(entry["reference_eta_replans"], 0)
                        self.assertGreater(entry["reference_decisions"], 0)
            _, _, frozen, _ = generate_case(("stress", 3, 20261112, Experiment()))
            self.assertEqual(frozen["expected_status"], "frozen_eta_conflict")

    def test_manifest_training_uses_train_once_per_pass(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            splits = {split: [] for split in SPLITS}
            case = load(TRAIN_CASE)
            for split, count in (("train", 2), ("validation", 1), ("test", 1)):
                for i in range(count):
                    sid = f"{split}-{i}"
                    path = sid + ".json"
                    splits[split].append(dict(id=sid, path=path))
                    (root / path).write_text(json.dumps(dict(case, scenario_id=sid)), encoding="utf-8")
            (root / "manifest.json").write_text(json.dumps(dict(format=FORMAT, splits=splits)), encoding="utf-8")
            agent = Mock(total_steps=0, updates=0, target_copies=0)
            agent.act.return_value = 0

            def step(*args):
                agent.total_steps += 1

            agent.step.side_effect = step
            args = Namespace(input=str(root), output=str(root / "run"), settings=None,
                             freeze_hours=None, max_vessels=None, qc_policy=None, fixed_qc=None,
                             rounds=4, seed=23, device="cpu", init_from_baseline=None)
            with patch("event_replan.cli.ReplanAgent", return_value=agent):
                self.assertEqual(train(args), 0)
            with (root / "run" / "training.csv").open(encoding="utf-8-sig", newline="") as stream:
                cases = [row["scenario_id"] for row in csv.DictReader(stream)]
            self.assertEqual(set(cases[:2]), {"train-0", "train-1"})
            self.assertEqual(set(cases[2:]), {"train-0", "train-1"})

    def test_episode_budget_stops_inside_second_scenario_run(self):
        case = dict(now=0, until=0.5,
                    terminals=[dict(id="T", length=400, depth=15, qc_capacity=4)],
                    ships=[dict(id="A", eta=1, etd=30, length=100, draft=10, duration=2, qc=1)],
                    assignments=[dict(ship_id="A", terminal_id="T", x=0, start=1, end=3)],
                    events=[dict(type="replan", time=time) for time in (0, 0.25, 0.5)])
        agent = Mock(total_steps=0, updates=0, target_copies=0)
        agent.act.return_value = 0
        terminal_flags = []

        def step(state, action, reward, nxt, done):
            agent.total_steps += 1
            terminal_flags.append(done)

        agent.step.side_effect = step
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            splits = {split: [] for split in SPLITS}
            for split in ("train", "validation", "test"):
                filename = f"{split}.json"
                splits[split].append(dict(id=split, path=filename, kind="eta_conflict", expected_status="success"))
                (root / filename).write_text(json.dumps(dict(case, scenario_id=split)), encoding="utf-8")
            (root / "manifest.json").write_text(json.dumps(dict(format=FORMAT, splits=splits)), encoding="utf-8")
            args = Namespace(input=str(root), output=str(root / "run"), settings=None,
                             freeze_hours=0, max_vessels=None, qc_policy=None, fixed_qc=None,
                             episodes=5, seed=23, device="cpu", init_from_baseline=None,
                             validate_every=2, reward_window=3)
            with (patch("event_replan.cli.ReplanAgent", return_value=agent),
                  patch.object(Dataset, "scenario", autospec=True, side_effect=Dataset.scenario) as read_scenario):
                self.assertEqual(train(args), 0)
            self.assertEqual({call.args[1]["id"] for call in read_scenario.call_args_list}, {"train", "validation"})
            with (root / "run" / "training.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["episodes"] for row in rows], ["3", "2"])
            self.assertEqual([row["total_episodes"] for row in rows], ["3", "5"])
            self.assertEqual([row["success"] for row in rows], ["True", ""])
            self.assertEqual(terminal_flags, [True] * 5)
            with (root / "run" / "training_episodes.csv").open(encoding="utf-8-sig", newline="") as stream:
                episodes = list(csv.DictReader(stream))
            self.assertEqual([int(row["episode"]) for row in episodes], [1, 2, 3, 4, 5])
            self.assertTrue(all(float(row["reward"]) > 0 for row in episodes))
            with (root / "run" / "validation_curve.csv").open(encoding="utf-8-sig", newline="") as stream:
                validation = list(csv.DictReader(stream))
            self.assertEqual([int(row["episode"]) for row in validation], [0, 2, 4, 5])
            self.assertEqual([int(row["total_steps"]) for row in validation], [0, 2, 4, 5])
            self.assertTrue(all(float(row["success_rate"]) == 1 for row in validation))
            self.assertTrue((root / "run" / "learning_curves.png").is_file())
            experiment = load(root / "run" / "experiment.json")
            self.assertEqual(experiment["budget_unit"], "episode")
            self.assertEqual(experiment["total_episodes"], 5)
            self.assertEqual(experiment["best_validation"]["episode"], 5)
            self.assertTrue(experiment["training_complete"])

    def test_test_comparison_pairs_costs_and_uses_fixed_eta_denominator(self):
        def row(sid, eta_updates, reward, wait=None, transfer=None):
            return dict(scenario_id=sid, kind="eta_conflict", expected_status="success", eta_updates=eta_updates,
                        total_reward=reward, status="success" if wait is not None else "planning_failure",
                        wait_hours=wait, transfer_hours=transfer,
                        combined_hours=wait + transfer if wait is not None else None)

        dqn = [row("a", 3, 12, 4, 2), row("b", 2, 3), row("c", 5, 5, 8, 0), row("d", 1, 0)]
        greedy = [row("a", 3, 10, 7, 1), row("b", 2, 5, 9, 0), row("c", 5, 0), row("d", 1, 3)]
        paired, summary = compare_test_plans(dqn, greedy, training_seed=42)
        self.assertEqual([row["outcome"] for row in paired], ["better", "worse", "better", "both_failed"])
        self.assertEqual(summary["training_seed"], 42)
        self.assertEqual(summary["eta_updates"], 11)
        self.assertEqual(summary["d3qn"]["reward_per_eta_change"], 20 / 11)
        self.assertEqual(summary["greedy"]["reward_per_eta_change"], 18 / 11)
        self.assertEqual(summary["paired_successes"], 1)
        self.assertEqual(summary["delta_d3qn_minus_greedy"]["paired_mean_combined_hours"], -2)
        self.assertIsNone(paired[1]["delta_combined_hours"])


if __name__ == "__main__":
    unittest.main()
