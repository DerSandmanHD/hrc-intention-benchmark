"""Build timestamp-aligned research inputs and count visible targets on true task windows."""

import argparse
import json
from importlib.metadata import version
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from projectaria_tools.core import data_provider, sensor_data
from scipy.spatial.transform import Rotation

from ..data import check_cohort, digest
from ..protocol import (
    CACHE,
    OBJECT_IDS,
    PHASES,
    RGB_DIM,
    SCHEMA,
    SENSORS,
    STEP_NS,
    TAG,
    WINDOW,
)
from .cache import causal_align, load_cache, sequence_fingerprint
from .geometry import gaze_on_rgb, normalized_rgb

TIME = sensor_data.TimeDomain.DEVICE_TIME


def last_before(times, timestamp, max_age):
    index = int(np.searchsorted(times, timestamp, side="right")) - 1
    return index if index >= 0 and timestamp - times[index] <= max_age else None


def vio_pose(track, time_ns):
    item, _ = track.packet("vio_high_frequency", time_ns)
    if item is None or not np.isfinite(item.quality_score) or item.quality_score <= 0:
        return None, None
    pose = matrix(item.transform_odometry_device)
    return (pose, str(item.session_uid)) if np.isfinite(pose).all() else (None, None)


def matrix(sample):
    sample = sample() if callable(sample) else sample
    return np.asarray(sample.to_matrix(), dtype=float)


def pose_values(transform):
    q = Rotation.from_matrix(transform[:3, :3]).as_quat()
    # Resolve quaternion sign consistently without consulting future samples.
    return np.r_[transform[:3, 3], q if q[3] >= 0 else -q]


class Tracking:
    def __init__(self, path):
        self.provider = data_provider.create_vrs_data_provider(str(path))
        if self.provider is None:
            raise ValueError(f"Unable to read {path.name}")
        calibration = self.provider.get_device_calibration()
        self.camera = calibration.get_camera_calib("camera-rgb")
        self.device_camera = matrix(self.camera.get_transform_device_camera())
        self.device_cpf = matrix(calibration.get_transform_device_cpf())
        self.ids = {}
        self.times = {}
        for label in ("camera-rgb", "handtracking", "eyegaze", "vio_high_frequency"):
            sid = self.provider.get_stream_id_from_label(label)
            self.ids[label] = sid
            times = self.provider.get_timestamps_ns(sid, TIME) if sid is not None else []
            self.times[label] = np.asarray(times, dtype=np.int64)
            if np.any(np.diff(self.times[label]) < 0):
                raise ValueError(f"Unordered timestamps for {label}")

        # Lifetime is one recording. pybind tracking packets are decoded only as needed.
        self.vio = lru_cache(maxsize=256)(lambda stamp: vio_pose(self, stamp))

    def packet(self, label, time_ns):
        reader = {
            "eyegaze": self.provider.get_eye_gaze_data_by_index,
            "handtracking": self.provider.get_hand_pose_data_by_index,
            "vio_high_frequency": self.provider.get_vio_high_freq_data_by_index,
        }[label]
        times = self.times[label]
        index = last_before(times, time_ns, 50_000_000)
        if index is None:
            return None, None
        return reader(self.ids[label], index), int(times[index])


def marker_coordinates(file, track):
    markers = pd.read_csv(file).sort_values("reprojection_error_px", kind="stable")
    markers = markers.drop_duplicates(["frame_index", "marker_family", "marker_id"])
    rgb_times = track.times["camera-rgb"]
    objects = np.zeros((len(rgb_times), len(OBJECT_IDS), 3), np.float32)
    anchors = defaultdict(list)
    for row in markers.itertuples(index=False):
        frame = int(row.frame_index)
        if frame < 0 or frame >= len(rgb_times) or int(row.timestamp_ns) != rgb_times[frame]:
            raise ValueError("Marker frame index and native RGB capture time disagree")
        point = np.array([row.tx_camera_m, row.ty_camera_m, row.tz_camera_m])
        if row.marker_family == "aruco_4x4_50" and row.marker_id in OBJECT_IDS:
            # The detector's linear camera shares the native camera's optical frame.
            uv = normalized_rgb(track.camera, point)
            if uv is not None:
                objects[frame, OBJECT_IDS.index(row.marker_id)] = [*uv, 1]
        elif (
            row.marker_id == 0
            and row.marker_role == "robot"
            and row.marker_family.startswith("april")
        ):
            odometry_device, uid = track.vio(int(rgb_times[frame]))
            if uid is None:
                continue
            camera_tag = np.eye(4)
            camera_tag[:3, :3] = Rotation.from_quat(
                [
                    row.qx_camera_marker,
                    row.qy_camera_marker,
                    row.qz_camera_marker,
                    row.qw_camera_marker,
                ]
            ).as_matrix()
            camera_tag[:3, 3] = point
            anchors[uid].append(
                (rgb_times[frame], odometry_device @ track.device_camera @ camera_tag)
            )
    return objects, resolve_anchors(anchors)


def resolve_anchors(anchors):
    result = {}
    for uid, values in anchors.items():
        first = sorted(values, key=lambda x: x[0])[:8]
        if len(first) == 8:
            poses = np.stack([m for _, m in first])
            offsets = poses[:, :3, 3]
            distances = np.linalg.norm(offsets - np.median(offsets, axis=0), axis=1)
            median = np.median(distances)
            inliers = distances <= max(
                0.02, median + 3 * 1.4826 * np.median(np.abs(distances - median))
            )
            anchor = np.eye(4)
            anchor[:3, 3] = np.median(offsets[inliers], axis=0)
            anchor[:3, :3] = Rotation.from_matrix(poses[inliers, :3, :3]).mean().as_matrix()
            result[uid] = (first[-1][0], np.linalg.inv(anchor))
    return result


def sensor_row(track, stamp, anchors, joints=None):
    out = np.zeros(len(SENSORS), np.float32)
    odometry_device, uid = track.vio(stamp)
    if uid is None:
        return out
    camera_from_odometry = np.linalg.inv(odometry_device @ track.device_camera)
    anchor = anchors.get(uid)
    robot_from_odometry = anchor[1] if anchor is not None and anchor[0] <= stamp else None
    if robot_from_odometry is not None:
        out[4:11] = pose_values(robot_from_odometry @ odometry_device)
        out[11] = 1

    gaze, gaze_stamp = track.packet("eyegaze", stamp)
    if gaze is not None:
        at_gaze, gaze_uid = track.vio(gaze_stamp)
        if gaze_uid == uid:
            robot_camera = (
                None
                if robot_from_odometry is None
                else robot_from_odometry @ odometry_device @ track.device_camera
            )
            projection = gaze_on_rgb(
                gaze,
                gaze_stamp,
                stamp,
                track.camera,
                camera_from_odometry @ at_gaze @ track.device_cpf,
                robot_from_camera=robot_camera,
            )
            if projection is not None:
                uv, source = projection
                out[:4] = [*uv, 1, source == "table"]

    hands, hand_stamp = track.packet("handtracking", stamp)
    if hands is not None:
        at_hand, hand_uid = track.vio(hand_stamp)
        for side, start in (("left_hand", 12), ("right_hand", 24)):
            hand = getattr(hands, side)
            if hand is None or not np.isfinite(hand.confidence) or hand.confidence <= 0:
                continue
            out[start] = hand.confidence
            if hand_uid != uid:
                continue
            odometry_wrist = at_hand @ matrix(hand.transform_device_wrist)
            if not np.isfinite(odometry_wrist).all():
                continue
            uv = normalized_rgb(track.camera, (camera_from_odometry @ odometry_wrist)[:3, 3])
            if uv is not None:
                out[start + 1 : start + 4] = [*uv, 1]
            if robot_from_odometry is not None:
                out[start + 4 : start + 11] = pose_values(robot_from_odometry @ odometry_wrist)
                out[start + 11] = 1
                if joints is not None:
                    points = np.asarray(
                        getattr(hand, "landmark_positions_device", None), dtype=float
                    )
                    if (
                        points.shape == (21, 3)
                        and np.isfinite(points).all()
                        and np.ptp(points, axis=0).max() > 0
                    ):
                        transform = robot_from_odometry @ at_hand
                        joints[side.split("_")[0]] = (
                            points @ transform[:3, :3].T + transform[:3, 3]
                        ).tolist()
    return out


def cohort(root):
    descriptor = json.loads((root / "Training/datasets" / f"{TAG}.json").read_text())
    path = root / "Training/reports" / TAG / "sampling_window_audit_v1/sampling_by_sequence.csv"
    records = pd.read_csv(path, dtype=str).to_dict("records")
    if (
        len(records) != 214
        or sequence_fingerprint([r["sequence_id"] for r in records])
        != descriptor["sequence_fingerprint"]
    ):
        raise ValueError("Selected recordings differ from frozen descriptor")
    groups = {
        name.casefold(): split
        for split, names in descriptor["split_participants"].items()
        for name in names
    }
    if len(groups) != 25 or sum(map(len, descriptor["split_participants"].values())) != 25:
        raise ValueError("Invalid or overlapping participant groups")
    out = [
        (r["sequence_id"], r["participant"], groups[r["participant"].casefold()]) for r in records
    ]
    if Counter(s for _, _, s in out) != descriptor["split_sequences"]:
        raise ValueError("Mismatch in fixed participant split")

    check_cohort(out)
    return sorted(out)


def marker_source(root, record):
    path = Path(record["path"])
    parts = path.parts
    candidate = root.joinpath(*parts[parts.index("Data_collection") :])
    if not candidate.is_file() or digest(candidate) != record["sha256"]:
        raise ValueError(f"Cannot match the frozen marker export {path.name}")
    return candidate


def prepare_recording(root, record, participant, split, destination):
    data = root / "Data_collection"
    master_path = data / "master_datasets" / f"{record}_master.csv"
    report = json.loads(master_path.with_name(f"{record}_master_report.json").read_text())
    if report["observation_alignment"]["version"] != "causal_backward_device_time_v1":
        raise ValueError("Unexpected master alignment")
    master = pd.read_csv(master_path, usecols=["timestamp_ns", "intent_label"])
    label_times = master.timestamp_ns.to_numpy(np.int64)
    if np.any(np.diff(label_times) <= 0):
        raise ValueError("Unordered label clock")
    clock = np.arange(label_times[0], label_times[-1] + 1, STEP_NS, dtype=np.int64)
    cache_file = data / "visual_embeddings" / TAG / CACHE / f"{record}.npz"
    clip_times, clip, meta = load_cache(cache_file)
    vrs = data / "Data_vrs" / f"{record}.vrs"
    if (
        meta["sequence_id"] != record
        or clip.shape[1] != RGB_DIM
        or digest(master_path) != meta["source_files"]["master"]["sha256"]
        or digest(vrs) != meta["source_files"]["vrs"]["sha256"]
    ):
        raise ValueError("Incompatible VRS, master, or RGB embeddings")
    rgb, _ = causal_align(clip_times, clip, clock, max_age_seconds=0.25)
    rgb_valid = np.isfinite(rgb).all(axis=1)
    rgb[~rgb_valid] = 0

    track = Tracking(vrs)
    rgb_times = track.times["camera-rgb"]
    with np.load(cache_file, allow_pickle=False) as archive:
        if not np.array_equal(rgb_times[archive["rgb_frame_indices"]], clip_times):
            raise ValueError("CLIP timestamp differs from native RGB exposure")
    objects, anchors = marker_coordinates(
        marker_source(root, report["source_artifacts"]["calibrated_markers"]), track
    )
    features = np.zeros((len(clock), len(SENSORS)), np.float32)
    candidates = np.zeros((len(clock), len(OBJECT_IDS), 3), np.float32)
    frame_times = np.full(len(clock), -1, np.int64)
    for i, t in enumerate(clock):
        idx = last_before(rgb_times, t, 50_000_000)
        if idx is not None:
            frame_times[i] = rgb_times[idx]
            features[i] = sensor_row(track, int(rgb_times[idx]), anchors)
            candidates[i] = objects[idx]
    track.vio.cache_clear()
    labels = np.full(len(clock), -1, np.int8)
    annotated = (
        master.intent_label.map({v: i for i, v in enumerate(PHASES)}).fillna(-1).to_numpy(np.int8)
    )
    for i, t in enumerate(clock):
        idx = last_before(label_times, t, 50_000_000)
        if idx is not None:
            labels[i] = annotated[idx]
    target_id = report["target_object_id"]
    target = OBJECT_IDS.index(target_id) if target_id in OBJECT_IDS else -1
    hand = {"left": 0, "right": 1}.get(report["receiving_hand"], -1)
    if report.get("annotation_confidence") != "certain":
        labels.fill(-1)
    np.savez_compressed(
        destination,
        sensor=features,
        rgb=rgb.astype(np.float16),
        rgb_valid=rgb_valid,
        candidates=candidates,
        clock=clock,
        frame_times=frame_times,
        intention=labels,
        object_index=target,
        hand=hand,
        schema=SCHEMA,
    )
    return {
        "recording": record,
        "participant": participant,
        "split": split,
        "ticks": len(clock),
        "archive": destination.name,
        "sha256": digest(destination),
        "encoder": meta["encoder_fingerprint"],
        "annotation_confidence": report.get("annotation_confidence"),
    }


def audit(output, entries):
    by_split = defaultdict(Counter)
    for record in entries:
        with np.load(output / record["archive"], allow_pickle=False) as a:
            stats = by_split[record["split"]]
            stats["recordings"] += 1
            if int(a["hand"]) in (0, 1):
                stats[("left", "right")[int(a["hand"])] + "_recordings"] += 1
            stats["certain_recordings"] += int(record["annotation_confidence"] == "certain")
            sensor = a["sensor"]
            for name, mask in (
                ("gaze", sensor[:, 2]),
                ("table_gaze", sensor[:, 3]),
                ("rgb", a["rgb_valid"]),
                ("vio_robot", sensor[:, 11]),
                ("left_wrist_robot", sensor[:, 23]),
                ("right_wrist_robot", sensor[:, 35]),
            ):
                stats[name + "_valid_ticks"] += int(np.count_nonzero(mask))
            stats["ticks"] += len(sensor)
            valid = a["candidates"][:, :, 2] > 0
            target = int(a["object_index"])
            labels = a["intention"]
            for i in range(WINDOW - 1, len(labels)):
                if labels[i] < 0:
                    continue
                prefix = PHASES[labels[i]] + "_"
                stats[prefix + "windows"] += 1
                if target >= 0:
                    stats[prefix + "known"] += 1
                    stats[prefix + "visible_at_endpoint"] += int(valid[i, target])
                    stats[prefix + "visible_in_history"] += int(
                        valid[i - WINDOW + 1 : i + 1, target].any()
                    )
                stats[prefix + "empty_candidate_sets"] += int(not valid[i].any())
    return dict(by_split)


def _extract(args):
    return prepare_recording(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Frozen TCML code and data root")
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory for derived paper inputs"
    )
    parser.add_argument(
        "--limit", type=int, help="Prepare the first N recordings as an extraction smoke test"
    )
    parser.add_argument("--workers", type=int, default=1, help="Independent recording workers")
    parser.add_argument(
        "--require-pilot", action="store_true", help="Require the exact December pilot manifest"
    )
    args = parser.parse_args()
    if args.require_pilot and (args.limit is not None or version("projectaria-tools") != "2.1.2"):
        parser.error("Exact pilot replay requires projectaria-tools 2.1.2 and the full cohort")
    if args.workers < 1:
        parser.error("--workers must be positive")
    from .reviews import review_summary

    reviews = review_summary(args.root)
    for count in reviews.values():
        if (
            count["review_report_mismatch"]
            or count["missing_review"]
            or count["reports_present"] != count["recordings"]
        ):
            parser.error(
                "Incomplete or inconsistent master reports. Use the frozen sources or hrc.preprocess.native"
            )
    records = cohort(args.root)
    if args.limit is not None:
        if args.limit <= 0:
            parser.error("--limit must be positive")
        records = records[: args.limit]
    args.output.mkdir(parents=True, exist_ok=False)
    tasks = [
        (args.root, key, participant, split, args.output / f"{key}.npz")
        for key, participant, split in records
    ]
    entries = []

    def collect(results):
        for result in results:
            entries.append(result)
            if len(entries) % 10 == 0 or len(entries) == len(records):
                print(f"Prepared {len(entries)}/{len(records)} recordings", flush=True)

    if args.workers == 1:
        collect(map(_extract, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
            collect(pool.map(_extract, tasks))
    stats = audit(args.output, entries)
    if len({r["encoder"] for r in entries}) != 1:
        raise ValueError("Mixed RGB encoders")
    (args.output / "coverage.json").write_text(json.dumps(stats, indent=2))
    (args.output / "manifest.json").write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "tag": TAG,
                "records": entries,
                "sensors": SENSORS,
                "sampling_hz": 10,
                "window": WINDOW,
                "marker_ids": OBJECT_IDS,
            },
            indent=2,
        )
    )

    fingerprint = digest(args.output / "manifest.json")
    pilot = fingerprint == "8cdd9ad7677915d92e29e3e8269906c019201e28d20f293ae720a41888d077da"
    provenance = {
        "packages": {k: version(k) for k in ("projectaria-tools", "numpy", "pandas", "scipy")},
        "manifest_sha256": fingerprint,
        "matches_joint_pilot": pilot,
    }
    (args.output / "extraction.json").write_text(json.dumps(provenance, indent=2))
    if args.require_pilot and not pilot:
        raise ValueError(
            "Rebuilt manifest differs from the pilot. Inspect extraction.json and the original source hashes."
        )


if __name__ == "__main__":
    main()
