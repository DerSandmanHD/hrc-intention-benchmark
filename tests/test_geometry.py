"""Regression cases for the research model and the independently timed paper-demo gaze."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    from hrc.preprocess.geometry import gaze_on_rgb, normalized_rgb
    from hrc.preprocess.prepare import marker_coordinates, sensor_row
except ImportError as error:
    raise unittest.SkipTest("Optional Aria packages required") from error


class Camera:
    def get_image_size(self):
        return 200, 100

    def project(self, p):
        return [100 + 50 * p[0] / p[2], 50 + 50 * p[1] / p[2]]


class Geometry(unittest.TestCase):
    def setUp(self):
        self.camera, self.eye = (
            Camera(),
            SimpleNamespace(combined_gaze_valid=True, depth=0.8, yaw=0.0, pitch=0.0),
        )
        self.ident = np.eye(4)

    def test_native_axes_and_no_future(self):
        uv, source = gaze_on_rgb(self.eye, 40, 50, self.camera, self.ident)
        np.testing.assert_allclose(uv, [0.5, 0.5])
        self.assertEqual(source, "depth")
        for t in (51, -50_000_000):
            self.assertIsNone(gaze_on_rgb(self.eye, t, 50, self.camera, self.ident))
        self.assertIsNone(normalized_rgb(self.camera, [0, 0, -1]))
        self.assertIsNone(normalized_rgb(self.camera, [100, 0, 1]))

    def test_no_depth_only_for_forward_intersection(self):
        self.eye.depth = 0.0
        self.assertIsNone(gaze_on_rgb(self.eye, 42, 42, self.camera, self.ident))
        down = np.diag([1.0, -1.0, -1.0, 1.0])
        down[2, 3] = 1.0
        _, kind = gaze_on_rgb(self.eye, 42, 42, self.camera, self.ident, robot_from_camera=down)
        self.assertEqual(kind, "table")
        down[2, 3] = -1.0
        self.assertIsNone(
            gaze_on_rgb(self.eye, 42, 42, self.camera, self.ident, robot_from_camera=down)
        )

    def test_marker_exposure_and_first_causal_robot_anchor(self):
        import csv

        track = SimpleNamespace(
            times={"camera-rgb": np.arange(10, dtype=np.int64) * 100},
            camera=self.camera,
            device_camera=self.ident,
            vio=lambda t: (self.ident, "world"),
            packet=lambda *args: (None, None),
            provider=SimpleNamespace(
                get_eye_gaze_data_by_index=None, get_hand_pose_data_by_index=None
            ),
        )

        def row(index, marker, family, role, x=0.0, cost=0.5):
            return {
                "frame_index": index,
                "timestamp_ns": index * 100,
                "marker_family": family,
                "marker_role": role,
                "marker_id": marker,
                "tx_camera_m": x,
                "ty_camera_m": 0,
                "tz_camera_m": 1,
                "qx_camera_marker": 0,
                "qy_camera_marker": 0,
                "qz_camera_marker": 0,
                "qw_camera_marker": 1,
                "reprojection_error_px": cost,
            }

        rows = [row(i, 0, "apriltag_36h11", "robot") for i in range(8)]
        rows.extend(
            [row(4, 6, "aruco_4x4_50", "object", 0.4), row(4, 6, "aruco_4x4_50", "object", 0.8, 2)]
        )
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "markers.csv"
            with path.open("w", newline="") as out:
                w = csv.DictWriter(out, fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)
            objects, anchors = marker_coordinates(path, track)
        np.testing.assert_allclose(objects[4, 0], [0.6, 0.5, 1.0])
        self.assertEqual(objects[:, :, 2].sum(), 1)
        self.assertEqual(anchors["world"][0], 700)
        self.assertEqual(sensor_row(track, 600, anchors)[11], 0)
        self.assertEqual(sensor_row(track, 700, anchors)[11], 1)

    def test_live_packets_are_selected_at_or_before_exposure(self):
        from datetime import timedelta

        from hrc.deployment.live import Packets

        packets = Packets()
        a, b = [SimpleNamespace(tracking_timestamp=timedelta(milliseconds=m)) for m in (50, 100)]
        packets.accept("eyegaze", [a, b])
        self.assertIs(packets.packet("eyegaze", 90_000_000)[0], a)
        self.assertIsNone(packets.packet("eyegaze", 49_000_000)[0])
        self.assertIsNone(packets.packet("eyegaze", 151_000_000)[0])
        packets.camera = self.camera
        image = SimpleNamespace(to_numpy_array=lambda: np.zeros((2, 2, 3), np.uint8))
        for t in (0, 33, 66, 99, 132):
            packets.image(image, SimpleNamespace(capture_timestamp_ns=t * 1_000_000))
        self.assertEqual(
            [(t, r) for t, r, *_ in packets.pending], [(0, 0), (100_000_000, 99_000_000)]
        )

    def test_preprocessing_label_changes_never_modify_features(self):
        import json
        from unittest.mock import Mock, patch

        from hrc.data import digest, observations
        from hrc.preprocess import cache
        from hrc.preprocess.prepare import audit, prepare_recording
        from hrc.protocol import CACHE, FEATURES, RGB_DIM, STEP_NS, TAG, WINDOW

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            data = root / "Data_collection"
            masters = data / "master_datasets"
            clip = data / "visual_embeddings" / TAG / CACHE
            vrs = data / "Data_vrs" / "test.vrs"
            for d in (masters, clip, vrs.parent):
                d.mkdir(parents=True)
            vrs.write_bytes(b"synthetic")
            marker = data / "markers.csv"
            times = np.arange(WINDOW + 2) * STEP_NS
            marker.write_text(
                "frame_index,timestamp_ns,marker_family,marker_id,tx_camera_m,ty_camera_m,tz_camera_m,reprojection_error_px\n"
                + f"19,{times[19]},aruco_4x4_50,6,0,0,1,0.2\n"
            )
            tracking = SimpleNamespace(
                times={"camera-rgb": times}, camera=self.camera, vio=Mock(return_value=(None, None))
            )
            master = masters / "test_master.csv"
            rows = []
            for hand, target in (("left", 6), ("right", 7)):
                master.write_text(
                    "timestamp_ns,intent_label,target_object_id,receiving_hand,future_x\n"
                    + "".join(f"{t},fetch,{target},{hand},{target + 1}\n" for t in times)
                )
                meta = {
                    "schema_version": 2,
                    "alignment_version": cache.VISUAL_ALIGNMENT_VERSION,
                    "time_basis": cache.VISUAL_TIME_BASIS,
                    "alignment": {},
                    "alignment_fingerprint": cache.canonical_json_hash({}),
                    "encoder_fingerprint": "fixture",
                    "sequence_id": "test",
                    "source_files": {
                        "master": {"sha256": digest(master)},
                        "vrs": {"sha256": digest(vrs)},
                    },
                }
                np.savez(
                    clip / "test.npz",
                    timestamps_ns=times[::2],
                    rgb_frame_indices=np.arange(0, len(times), 2),
                    embeddings=np.zeros((len(times[::2]), RGB_DIM)),
                    metadata_json=json.dumps(meta),
                )
                report = {
                    "target_object_id": target,
                    "receiving_hand": hand,
                    "annotation_confidence": "certain",
                    "observation_alignment": {"version": "causal_backward_device_time_v1"},
                    "source_artifacts": {
                        "calibrated_markers": {"path": str(marker), "sha256": digest(marker)}
                    },
                }
                (masters / "test_master_report.json").write_text(json.dumps(report))
                with patch("hrc.preprocess.prepare.Tracking", return_value=tracking):
                    r = prepare_recording(root, "test", "P0", "train", root / f"{hand}.npz")
                rec = observations(root, r, labels=True)
                self.assertEqual(rec["target"], target - 6)
                counts = audit(root, [r])["train"]
                self.assertEqual(counts["fetch_visible_at_endpoint"], int(target == 6))
                rows.append(rec)
            for k in FEATURES:
                np.testing.assert_array_equal(rows[0][k], rows[1][k])
