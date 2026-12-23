import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import torch

from hrc.benchmark import audit_validation, evaluate_matrix, paired
from hrc.evaluate import classification, evaluate
from hrc.preprocess.fixture import generate
from hrc.train import train


class Scores(unittest.TestCase):
    def test_denominators(self):
        self.assertIsNone(classification(np.array([[0, 0], [1, 1]]))["balanced_accuracy"])
        scores = classification(np.array([[3, 1], [0, 2]]))
        self.assertEqual(scores["precision"], [1, 2 / 3])
        self.assertEqual(scores["recall"], [0.75, 1])
        self.assertEqual(scores["balanced_accuracy"], 0.875)
        self.assertEqual(paired([1.0, 1.0, 1.0])["p"], 0.25)
        self.assertIsNone(paired([1])["ci95"])
        self.assertEqual(paired([0, 0])["ci95"], [0.0, 0.0])

    def test_exact_arguments_and_unknown_labels(self):
        phase = torch.tensor([0, 1, 1, 1, 2, 2])
        hand = torch.tensor([-1, -1, -1, -1, 0, -1])
        target = torch.tensor([-1, 0, 1, -1, 0, 0])
        candidates = torch.zeros(6, 1, 2, 3)
        candidates[:, :, 0, 2] = 1

        class Oracle:
            def eval(self):
                return self

            def __call__(self, rgb, valid, sensor, candidates):
                return dict(
                    log_phase=torch.eye(3)[phase].log(),
                    hand=torch.tensor([[1.0, 0.0]] * 6),
                    object=torch.tensor([[1.0, -1.0]] * 6),
                    visible=candidates[:, -1, :, 2].bool(),
                )

        batch = (
            torch.ones(6),
            torch.ones(6),
            torch.zeros(6, 1, 36),
            candidates,
            phase,
            hand,
            target,
        )
        for scope in ("fetch", "fetch-handover"):
            result = evaluate(Oracle(), [batch], "cpu", scope)
            self.assertEqual(result["joint_windows"], 4)
            self.assertEqual(result["joint_accuracy"], 0.75)
            self.assertEqual(result["hand_windows"], 1)

    def test_recipe_replay_and_refuse_missing_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "inputs"
            generate(data)
            cfg = json.loads(Path("configs/smoke.json").read_text())
            cfg.update(variants=["mlp", "gru"], seeds=[42, 43])
            recipe = root / "recipe.json"
            recipe.write_text(json.dumps(cfg))
            args = SimpleNamespace(
                config=recipe,
                seed=None,
                data=data,
                device="cpu",
                validation_people=None,
                output=root / "runs",
            )
            train(args)
            args.runs = args.output
            args.output = root / "scores"
            args.split = "validation"
            evaluate_matrix(args)
            ET.parse(args.output / "joint.svg")
            report = json.loads((args.output / "report.json").read_text())
            self.assertEqual(len(report["efficiency"]), 4)
            for row in report["summary"]:
                if row["metric"] == "joint_accuracy":
                    self.assertEqual(row["seeds"], 2)
                    self.assertEqual(row["participants"], 2)
            checked = audit_validation(args.runs, report)
            self.assertEqual(checked["mlp_pose0"]["verified_seeds"], [42, 43])
            self.assertEqual(checked["mlp_pose0"]["participant_delta_vs_gaze"]["n"], 2)
            with self.assertRaisesRegex(ValueError, "only accepts validation"):
                audit_validation(args.runs, dict(report, split="test"))
            current = report["runs"]["mlp_pose0"][0]["overall"]
            current["joint_correct"] += 1
            with self.assertRaisesRegex(ValueError, "joint_correct"):
                audit_validation(args.runs, report)
            current["joint_correct"] -= 1
            counts = report["runs"]["mlp_pose0"][0]["by_participant"][0]["object_counts"]
            counts["correct"] += 1
            with self.assertRaisesRegex(ValueError, "Participant total"):
                audit_validation(args.runs, report)
            counts["correct"] -= 1
            report["runs"]["mlp_pose0"].pop()
            with self.assertRaisesRegex(ValueError, "Incomplete validation replay"):
                audit_validation(args.runs, report)
            next(args.runs.rglob("best.pt")).unlink()
            with self.assertRaisesRegex(ValueError, "Missing or unexpected"):
                evaluate_matrix(args)
