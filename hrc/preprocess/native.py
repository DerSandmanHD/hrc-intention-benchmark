"""Build a new, independently timed Aria dataset directly from VRS and reviewed labels."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from ..data import digest, manifest
from ..deployment.aria import TagAnchor, clip_encoder, vrs_ticks
from ..protocol import OBJECT_IDS, SCHEMA, SENSORS, STEP_NS, TAG, WINDOW
from .prepare import TIME, Tracking, audit, cohort, sensor_row

REVIEWS_SHA = "9ae3af65dc0d2d6a1077e94017a26dcb382274ab015f909fa1afff53f99b09d6"
COMMANDS = ("start", "second", "done", "third")


def reviews(root):
    path = root / "Data_collection/manual_timestamp_review.csv"
    if digest(path) != REVIEWS_SHA:
        raise ValueError("Expected the frozen manual reviews")
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    lookup = {r["sequence_id"]: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate review")
    return lookup


def supervision(row, origin, clock):
    offsets = [float(row["manual_" + k + "_s"] or row["auto_" + k + "_s"]) for k in COMMANDS]
    start, second, done, third = [origin + round(v * 1e9) for v in offsets]
    if not start < second < done < third or second < clock[0] or third > clock[-1]:
        raise ValueError("Command times do not match the RGB timeline")
    labels = np.select(
        [clock < start, clock < second, clock <= done, clock < third], [-1, 0, 1, -1], default=2
    ).astype(np.int8)
    if row["annotation_confidence"] != "certain":
        labels.fill(-1)
    target = OBJECT_IDS.index(int(row["target_object_id"]))
    hand = ("left", "right").index(row["receiving_hand"])
    return labels, target, hand


def centres(detector, frame):
    """Intersect the two image diagonals. Suppress ambiguous duplicate marker IDs."""
    result = np.zeros((len(OBJECT_IDS), 3), np.float32)
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY))
    if ids is None:
        return result
    h, w = frame.shape[:2]
    for marker, quad in zip(ids.ravel(), corners):
        if marker not in OBJECT_IDS or np.count_nonzero(ids == marker) != 1:
            continue
        a, b, c, d = np.c_[quad.reshape(4, 2), np.ones(4)]
        x, y, z = np.cross(np.cross(a, c), np.cross(b, d))
        if z and 0 <= x / z < w and 0 <= y / z < h:
            result[OBJECT_IDS.index(marker)] = [x / z / w, y / z / h, 1]
    return result


def extract(path, row, encode, output):
    track = Tracking(path)
    mic = track.provider.get_stream_id_from_label("mic")
    origin = track.provider.get_first_time_ns(mic, TIME)
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    anchor = TagAnchor(track.camera)
    ticks, stamps, sensors, candidates, embeddings, captures = [], [], [], [], [], []
    last = -1
    for t, stamp, image, _ in vrs_ticks(track, 0):
        ticks.append(t)
        stamps.append(stamp)
        if image is not None:
            anchor.update(track, stamp, image)
            sensors.append(sensor_row(track, stamp, anchor.anchors))
            candidates.append(centres(detector, image))
            if last < 0 or t - last >= 2 * STEP_NS:
                embedding, last = encode(image), stamp
        else:
            sensors.append(np.zeros(len(SENSORS), np.float32))
            candidates.append(np.zeros((len(OBJECT_IDS), 3), np.float32))
        if last < 0:
            raise ValueError("First RGB exposure missing")
        captures.append(last if t - last <= 250_000_000 else -1)
        embeddings.append(embedding if captures[-1] >= 0 else np.zeros_like(embedding))
    track.vio.cache_clear()
    clock = np.array(ticks)
    labels, target, hand = supervision(row, origin, clock)
    np.savez_compressed(
        output,
        clock=clock,
        frame_times=stamps,
        sensor=sensors,
        candidates=candidates,
        rgb=np.asarray(embeddings, np.float16),
        rgb_times=captures,
        rgb_valid=np.asarray(captures) >= 0,
        intention=labels,
        object_index=target,
        hand=hand,
        schema=SCHEMA,
    )
    return len(ticks)


def sources(records, folders, smoke):
    selected = []
    for split in ("train", "validation") if smoke else ("train", "validation", "test"):
        for key, person, group in records:
            if group != split:
                continue
            paths = [d / (key + ".vrs") for d in folders if (d / (key + ".vrs")).is_file()]
            if not paths and smoke:
                continue
            if len(paths) != 1:
                raise ValueError("Expected exactly one VRS per recording across the given folders")
            selected.append((key, person, split, paths[0]))
            if smoke:
                break
        else:
            if smoke:
                raise ValueError("Need one available train and validation recording")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--vrs-dir", type=Path, action="append", required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="One train and one validation VRS")
    a = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    full = cohort(a.root)
    lookup = reviews(a.root)
    selection = sources(full, a.vrs_dir, a.smoke)
    encode = clip_encoder(a.clip)
    a.output.mkdir(parents=True, exist_ok=False)
    entries = []
    for k, person, group, path in selection:
        file = a.output / (k + ".npz")
        ticks = extract(path, lookup[k], encode, file)
        entries.append(
            dict(
                recording=k,
                participant=person,
                split=group,
                ticks=ticks,
                archive=file.name,
                sha256=digest(file),
                vrs_sha256=digest(path),
                encoder="native-vit-b32-openclip-2.26.1",
                annotation_confidence=lookup[k]["annotation_confidence"],
            )
        )
        print(f"Extracted {len(entries)}/{len(selection)}", flush=True)
    result = dict(
        schema=SCHEMA,
        tag=TAG,
        records=entries,
        sensors=SENSORS,
        sampling_hz=10,
        window=WINDOW,
        marker_ids=OBJECT_IDS,
        source="native-v1",
        smoke=a.smoke,
        review_sha256=REVIEWS_SHA,
        clip_sha256=digest(a.clip),
    )
    if a.smoke:
        result["original_assignments"] = full
    (a.output / "coverage.json").write_text(json.dumps(audit(a.output, entries), indent=2))
    (a.output / "manifest.json").write_text(json.dumps(result, indent=2))
    manifest(a.output)


if __name__ == "__main__":
    main()
