"""No trial fits or study archives are required for these checks."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from hrc.data import digest
from hrc.evaluate import event_scores
from hrc.final import authorize, freeze
from hrc.paper import holm, partition, by_wearer


class FinalChecks(unittest.TestCase):
    def test_digest_required_before_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "lock"
            p.write_text(json.dumps({"frozen": True}))
            with patch("hrc.final.freeze", return_value={"frozen": True}) as check:
                for key in (None, "changed"):
                    with self.assertRaisesRegex(ValueError, "approval"):
                        authorize(Path(tmp), p, key)
                check.assert_not_called()
                authorize(Path(tmp), p, digest(p))
                check.return_value = {"frozen": False}
                with self.assertRaisesRegex(ValueError, "changed"):
                    authorize(Path(tmp), p, digest(p))
            with self.assertRaises(FileNotFoundError):
                freeze(Path(tmp))

    def test_phase_event_denominators(self):
        ds = SimpleNamespace(indices=[(0, 20), (0, 21), (0, 22), (0, 23), (1, 20)])
        rows = event_scores(ds, [(1, 0, 1), (1, 1, 0), (1, 1, 1), (2, 1, 1), (1, 1, 1)])
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0], dict(record=0, phase=1, windows=2, first=0, correct=1))
        with self.assertRaises(ValueError):
            event_scores(ds, [])

    def test_holm_and_paired_means(self):
        self.assertEqual(holm([0.05, 0.001, 0.04, 0.5]), [0.12, 0.004, 0.12, 0.5])
        self.assertEqual(holm([0.1, None]), [0.2, None])
        rows = [
            {"by_participant": [{"joint_accuracy": v}, {"joint_accuracy": None}]}
            for v in (0.0, 0.5, 1.0)
        ]
        self.assertEqual(by_wearer(rows, "joint_accuracy"), [0.5, None])

    def test_error_partition(self):
        row = {
            "object_counts": {"annotated": 6, "visible": 5, "correct": 3},
            "windows": 10,
            "joint_windows": 10,
            "joint_correct": 6,
            "intention_confusion": [[2, 0, 0], [1, 4, 1], [0, 0, 2]],
        }
        self.assertEqual(
            partition(row),
            dict(
                fetch=6,
                absent=1,
                wrong_visible=2,
                correct_object=3,
                total=10,
                wrong_phase=2,
                wrong_argument_given_phase=2,
                joint_correct=6,
            ),
        )
        with self.assertRaises(ValueError):
            partition(dict(row, joint_windows=8))
