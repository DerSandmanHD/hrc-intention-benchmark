import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from hrc.data import Windows, digest, history, manifest, observations
from hrc.deployment.inference import (
    Predictor,
    archive_frames,
    candidates_from_detections,
)
from hrc.deployment.replay import dashboard
from hrc.evaluate import evaluate, f1
from hrc.model import (
    INSTANCE_VARIANTS,
    SIGNAL_VARIANTS,
    VARIANTS,
    JointPredictor,
    decisions,
    decode,
    objective,
)
from hrc.preprocess.cache import causal_align
from hrc.preprocess.fixture import generate
from hrc.protocol import RGB_DIM, SENSORS, STEP_NS, WINDOW
from hrc.train import summarize

torch.set_num_threads(1)


class JointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.rgb = torch.randn(3, WINDOW, RGB_DIM)
        self.mask = torch.ones(3, WINDOW)
        self.sensor = torch.rand(3, WINDOW, len(SENSORS))
        self.objects = torch.rand(3, WINDOW, 4, 3)
        self.objects[..., 2] = 1
        self.objects[0] = 0
        self.objects[1, :, -1, 2] = 0
        self.inputs = self.rgb, self.mask, self.sensor, self.objects
        self.labels = torch.tensor([1, 1, 2]), torch.tensor([0, 1, 1]), torch.tensor([0, 1, 1])

    def test_all_variants_forward_backward_and_permutation(self):
        for v in VARIANTS + INSTANCE_VARIANTS + SIGNAL_VARIANTS:
            with self.subTest(v=v):
                model = JointPredictor(v).eval()
                out = model(*self.inputs)
                self.assertEqual(set(out), {"log_phase", "visible", "object", "hand", "hidden"})
                pred = decode(out, self.objects)
                torch.testing.assert_close(pred["phase"].sum(-1), torch.ones(3))
                self.assertEqual(pred["object_index"][0].item(), -1)
                self.assertEqual(pred["object_probability"][0].item(), 0.0)
                self.assertTrue(pred["object_xy"][0].isnan().all())
                loss = objective(out, *self.labels, "fetch")
                loss.backward()
                for p in (model.help.weight, model.hand.weight, model.object_query.weight):
                    self.assertGreater(float(p.grad.abs().sum()), 0)
                order = [1, 3, 2, 0]
                changed = self.objects[:, :, order].clone()
                changed[changed[..., 2] == 0] = torch.tensor([0.9, 0.9, 0.0])
                other = model(self.rgb, self.mask, self.sensor, changed)
                torch.testing.assert_close(out["log_phase"], other["log_phase"])
                torch.testing.assert_close(out["object"][:, order], other["object"])

    def test_interventions_match_manual_input_removal(self):
        for name, removed in {
            "clip_no_gaze": [i for i, k in enumerate(SENSORS) if k.startswith("gaze_")],
            "clip_no_vio": [i for i, k in enumerate(SENSORS) if k.startswith("device_")],
            "clip_no_position": [
                i
                for i, k in enumerate(SENSORS)
                if k.startswith(("left_", "right_"))
                and k.partition("_")[2] in ("u", "v", "uv_valid", "x", "y", "z")
            ],
            "clip_no_orientation": [
                i
                for i, k in enumerate(SENSORS)
                if k.startswith(("left_", "right_"))
                and k.partition("_")[2] in ("qx", "qy", "qz", "qw")
            ],
        }.items():
            torch.manual_seed(42)
            control = JointPredictor("clip_transformer").eval()
            sensor = self.sensor.clone()
            sensor[..., removed] = 0
            expected = control(self.rgb, self.mask, sensor, self.objects)
            torch.manual_seed(42)
            model = JointPredictor(name).eval()
            original = self.sensor.clone()
            out = model(*self.inputs)
            torch.testing.assert_close(original, self.sensor)
            for key in expected:
                torch.testing.assert_close(out[key], expected[key])
        model = JointPredictor("clip_no_context").eval()
        out = model(*self.inputs)
        changed = self.objects.clone()
        changed[:, :, :, :2] = 1 - changed[:, :, :, :2]
        other = model(self.rgb, self.mask, self.sensor, changed)
        for key in ("hand", "log_phase", "hidden"):
            torch.testing.assert_close(other[key], out[key])
        self.assertFalse(torch.allclose(other["object"], out["object"]))

    def test_additional_fits(self):
        from hrc.train import recipe
        from itertools import product

        pairs = set()
        for path in ("pose_additional", "instance_additional", "signal_ablation"):
            cfg = recipe(Path(f"configs/{path}.json"))
            for k, v in recipe(Path("configs/benchmark.json")).items():
                if k not in ("variants", "pose_weights"):
                    self.assertEqual(cfg[k], v)
            pairs.update(product(cfg["variants"], cfg["pose_weights"], cfg["seeds"]))
        self.assertEqual(len(pairs), 27)
        self.assertNotIn(("clip_transformer", 0.0, 42), pairs)

    def test_instance_heads_share_encoder_and_gate_missing_gaze(self):
        sensor = self.sensor.clone()
        sensor[:, -1, 2] = 0
        args = self.rgb, self.mask, sensor, self.objects
        torch.manual_seed(42)
        control = JointPredictor("clip_transformer").eval()(*args)
        for name in INSTANCE_VARIANTS:
            torch.manual_seed(42)
            model = JointPredictor(name).eval()
            out = model(*args)
            for key in ("hand", "log_phase", "hidden"):
                torch.testing.assert_close(out[key], control[key])
            if name == "clip_relative":
                torch.testing.assert_close(out["object"], control["object"])
            active = model(*self.inputs)
            objective(active, *self.labels, "fetch").backward()
            head = model.relative if name == "clip_relative" else model.instance
            self.assertTrue(any(p.grad.abs().sum() > 0 for p in head.parameters()))

    def test_exact_rgb_contrast_and_empty_streams(self):
        for v in VARIANTS + INSTANCE_VARIANTS + SIGNAL_VARIANTS:
            model = JointPredictor(v).eval()
            baseline = model(*self.inputs)["log_phase"]
            changed = model(self.rgb + 3, *self.inputs[1:])["log_phase"]
            self.assertEqual(torch.allclose(baseline, changed), not v.startswith("clip_"))
            args = (self.mask * 0, self.sensor * 0, self.objects * 0)
            missing = model(self.rgb, *args)["log_phase"]
            torch.testing.assert_close(missing, model(self.rgb + 3, *args)["log_phase"])
            self.assertTrue(torch.isfinite(missing).all())

    def test_true_phase_denominators_and_conditional_decisions(self):
        model = JointPredictor("mlp").eval()
        stats = evaluate(
            model, DataLoader(list(zip(*self.inputs, *self.labels)), batch_size=3), "cpu", "fetch"
        )
        self.assertEqual(stats["candidate_recall"], 0.5)
        self.assertLessEqual(stats["object_top1"], 0.5)
        self.assertEqual(stats["hand_support"], [0, 1])
        self.assertEqual(f1(np.array([[0, 0], [0, 20]])), 0.5)
        out = model(*self.inputs)
        out["log_phase"] = torch.eye(3)[[1, 1, 2]].log()
        rows = decisions(out, self.objects, "fetch")
        self.assertIsNone(rows[0]["selected_object"])
        self.assertIsNone(rows[1]["receiving_hand"])
        self.assertIsNone(rows[2]["selected_object"])
        self.assertIsNotNone(rows[2]["receiving_hand"])
        self.assertIsNotNone(decisions(out, self.objects, "fetch-handover")[2]["selected_object"])
        json.dumps(rows, allow_nan=False)

    def test_duplicate_detections_remain_different_instances(self):
        boxes = [
            SimpleNamespace(label="cup", box=b) for b in [(0, 0, 0.4, 0.4), (0.4, 0, 0.8, 0.4)]
        ]
        cand, items = candidates_from_detections(boxes)
        np.testing.assert_allclose(cand[:2], [[0.2, 0.2, 1], [0.6, 0.2, 1]])
        self.assertEqual([o["index"] for o in items], [0, 1])
        self.assertFalse(candidates_from_detections([])[0].any())

    def test_asof_never_backfills_or_uses_stale_rgb(self):
        source = np.array([2, 4]) * STEP_NS
        aligned, stats = causal_align(
            source, np.array([[1], [2]]), np.arange(8) * STEP_NS, max_age_seconds=0.25
        )
        np.testing.assert_equal(aligned[:, 0], [np.nan, np.nan, 1, 1, 2, 2, 2, np.nan])
        self.assertEqual(stats["future_matches"], 0)

    def test_paired_statistics(self):
        rows = [
            {
                "variant": "x",
                "seed": i,
                "pose_weight": w,
                "intention_macro_f1": i + w,
                "receiving_hand_macro_f1": None,
                "object_top1": 0.5,
                "hand_accuracy": None,
                "phase_and_object_accuracy": 0.2,
                "phase_and_hand_accuracy": None,
            }
            for i in [1, 2]
            for w in [0, 1]
        ]
        self.assertEqual(
            summarize(rows)[1]["paired_delta_vs_zero_pose"]["intention_macro_f1"]["mean"], 1
        )


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "data"
        generate(self.root)
        self.m = manifest(self.root)
        self.record = self.m["records"][0]
        self.file = self.root / "manifest.json"

    def test_invalid_assignments_and_digest(self):
        self.m["records"][2]["participant"] = self.record["participant"].upper()
        self.file.write_text(json.dumps(self.m))
        with self.assertRaisesRegex(ValueError, "participant leakage"):
            Windows(self.root, "train")
        self.m["records"][2]["participant"] = "separate"
        self.record["sha256"] = "bad"
        self.file.write_text(json.dumps(self.m))
        with self.assertRaisesRegex(ValueError, "integrity"):
            Windows(self.root, "train")

    def test_frozen_real_cohort_and_time_grid(self):
        self.m["synthetic"] = False
        self.file.write_text(json.dumps(self.m))
        with self.assertRaisesRegex(ValueError, "assignments"):
            manifest(self.root)
        p = self.root / self.record["archive"]
        with np.load(p) as data:
            arrays = dict(data)
        arrays["frame_times"][0] += 1
        np.savez(p, **arrays)
        self.record["sha256"] = digest(p)
        with self.assertRaisesRegex(ValueError, "Noncausal"):
            observations(self.root, self.record)

    def test_decision_is_invariant_to_future_and_supervision(self):
        rec = observations(self.root, self.record, labels=True)
        x = [v.copy() for v in history(rec, 30)]
        np.testing.assert_equal(x[2][-1], rec["sensor"][30])
        rec.update(target=8, hand=1, intention=np.zeros_like(rec["intention"]))
        for key in ("rgb", "sensor", "candidates", "rgb_valid"):
            rec[key][31:] = 0
        for a, b in zip(x, history(rec, 30)):
            np.testing.assert_equal(a, b)
        self.assertNotIn("target", observations(self.root, self.record))

    def test_auxiliary_values_are_separate_and_train_only(self):
        a, b = Windows(self.root, "train"), Windows(self.root, "train", auxiliary=True)
        self.assertEqual(a.indices, b.indices)
        idx = b.indices.index((0, 43))
        for x, y in zip(a[idx], b[idx][:7]):
            np.testing.assert_equal(x, y)
        self.assertTrue(b[idx][-1])
        np.testing.assert_allclose(b[idx][-2], b.records[0]["sensor"][53, 16:19])
        self.assertFalse(b[-1][-1])
        with self.assertRaises(ValueError):
            Windows(self.root, "validation", auxiliary=True)

    def test_training_does_not_read_test(self):
        (self.root / self.m["records"][-1]["archive"]).unlink()
        for split in ("train", "validation"):
            self.assertGreater(len(Windows(self.root, split)), 0)

    def test_gui_and_stream_reset(self):
        ckpt = self.root / "checkpoint.pt"
        cfg = {
            "protocol": "hrc-v1",
            "variant": "mlp",
            "object_scope": "fetch",
            "manifest_sha256": digest(self.file),
            "synthetic": True,
        }
        torch.save({"model": JointPredictor("mlp").state_dict(), "config": cfg}, ckpt)
        engine = Predictor(ckpt)
        frames = list(archive_frames(engine, self.root, "demo0"))
        self.assertEqual(len(frames), 64 - WINDOW + 1)
        event = frames[0][0]
        self.assertEqual(event["mode"], "perception_only")
        self.assertEqual(set(event["wrists"]), {"left", "right"})
        page = dashboard(frames)
        self.assertIn(b"Measured hands", page)
        self.assertNotIn(b"forecast", page)
        row = engine.buffer[-1]
        with self.assertRaises(ValueError):
            engine.step(70 * STEP_NS, 71 * STEP_NS, *row, [], source="test")
        self.assertIsNone(engine.step(70 * STEP_NS, 70 * STEP_NS, *row, [], source="test"))


class ObservationQuality(unittest.TestCase):
    def test_quality_hold_never_authorizes_motion(self):
        from hrc.deployment.inference import observation_status

        event = dict(
            synthetic=False,
            rgb_capture_ns=100,
            tracking_valid=True,
            appearance_valid=True,
            gaze=[0.1, 0.2],
            intention="fetch",
            action_probability=0.9,
            selected_object={"selection_probability": 0.9},
        )
        self.assertEqual(observation_status(event)["state"], "observe")
        self.assertFalse(observation_status(event)["motion_allowed"])
        self.assertEqual(observation_status(event, age_ms=501)["state"], "hold")
        event.update(selected_object=None)
        self.assertIn("missing candidate", observation_status(event)["reasons"])
        event.update(
            intention="handover", receiving_hand=dict(side="left", probability=0.52), wrists={}
        )
        self.assertEqual(observation_status(event)["reasons"], ["missing wrist", "uncertain side"])
