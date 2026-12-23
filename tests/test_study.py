"""Optional regression tests on the restricted frozen pilot inputs."""

import os
from pathlib import Path
import unittest

import numpy as np
import torch

from hrc.data import Windows, digest, history, manifest, observations
from hrc.model import INSTANCE_VARIANTS, VARIANTS, JointPredictor, load_model
from hrc.protocol import FEATURES


@unittest.skipUnless(os.environ.get("HRC_STUDY_INPUTS"), "Restricted pilot inputs not configured")
class FrozenStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["HRC_STUDY_INPUTS"])
        cls.rows = manifest(cls.root)["records"]
        _, cfg = load_model(Path("weights/joint-pilot/best.pt"))
        if digest(cls.root / "manifest.json") != cfg["manifest_sha256"]:
            raise ValueError("This test requires the original pilot manifest")

    def test_historical_counts(self):
        for split, expected in {
            "train": (19, 170, 50534, 9758, 7456),
            "validation": (3, 21, 6576, 998, 977),
            "test": (3, 23, 7320, 1150, 700),
        }.items():
            data = Windows(self.root, split)
            annotated = visible = 0
            for i, j in data.indices:
                rec = data.records[i]
                if rec["intention"][j] == 1 and rec["target"] >= 0:
                    annotated += 1
                    visible += int(rec["candidates"][j, rec["target"], 2])
            self.assertEqual(
                (len(set(data.participants)), len(data.records), len(data), annotated, visible),
                expected,
            )
            if split == "validation":
                self.assertEqual({r["hand"] for r in data.records}, {1})

    @torch.no_grad()
    def test_endpoint_inputs_and_order(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        models = [JointPredictor(name).eval() for name in VARIANTS + INSTANCE_VARIANTS]
        for row in self.rows:
            if row["split"] == "test":
                continue
            rec = observations(self.root, row, labels=True)
            index = len(rec["clock"]) // 2
            original = [v.copy() for v in history(rec, index)]
            rec.update(hand=-1, target=-1)
            rec["intention"][:] = -1
            for key in FEATURES:
                rec[key][index + 1 :] = 0
            for old, new in zip(original, history(rec, index)):
                np.testing.assert_array_equal(old, new)
            xs = [torch.as_tensor(v)[None] for v in original]
            for model in models:
                a = model(*xs)
                b = model(*xs[:3], xs[-1].flip(2))
                for k in ("log_phase", "hand"):
                    torch.testing.assert_close(a[k], b[k], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(a["object"].flip(1), b["object"], atol=1e-5, rtol=1e-5)
