"""Integrity checks, split selection and observation-only history windows."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .protocol import (
    COHORT_SHA,
    FEATURES,
    OBJECT_IDS,
    RGB_DIM,
    SCHEMA,
    SENSORS,
    SPLITS,
    STEP_NS,
    TAG,
    WINDOW,
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_cohort(rows):
    keys = sorted((key, participant.casefold(), split) for key, participant, split in rows)
    fingerprint = hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()
    if fingerprint != COHORT_SHA:
        raise ValueError("Frozen recording or participant assignments changed")


def manifest(root):
    data = json.loads((root / "manifest.json").read_text())
    if (
        data["schema"] != SCHEMA
        or data["tag"] != TAG
        or data["window"] != WINDOW
        or data["sensors"] != list(SENSORS)
        or data["marker_ids"] != list(OBJECT_IDS)
        or data["sampling_hz"] != 10
    ):
        raise ValueError("Incompatible input manifest")
    records = data["records"]
    groups, keys, files, hashes = {}, set(), set(), set()
    for r in records:
        pid, split = r["participant"].strip().casefold(), r["split"]
        if not pid or split not in SPLITS or groups.setdefault(pid, split) != split:
            raise ValueError("Invalid split or participant leakage")
        if (
            r["recording"] in keys
            or r["archive"] in files
            or r["sha256"] in hashes
            or Path(r["archive"]).name != r["archive"]
        ):
            raise ValueError("Duplicate recording or invalid path")
        keys.add(r["recording"])
        files.add(r["archive"])
        hashes.add(r["sha256"])
    if len({r["encoder"] for r in records}) != 1:
        raise ValueError("Mixed or missing encoders")
    if not data.get("synthetic", False):
        assignments = [(r["recording"], r["participant"], r["split"]) for r in records]
        if data.get("smoke"):
            original = list(map(tuple, data["original_assignments"]))
            check_cohort(original)
            if (
                data.get("source") != "native-v1"
                or not set(assignments) <= set(original)
                or sorted(r["split"] for r in records) != ["train", "validation"]
            ):
                raise ValueError("Invalid native smoke sample")
        else:
            check_cohort(assignments)
    return data


def observations(root, r, *, labels=False):
    path = root / r["archive"]
    if path.is_symlink() or digest(path) != r["sha256"]:
        raise ValueError("Recording integrity check failed")
    with np.load(path, allow_pickle=False) as a:
        if str(a["schema"]) != SCHEMA:
            raise ValueError("Incompatible recording")
        clock, frame = a["clock"], a["frame_times"]
        n = len(clock)
        if (
            n != r["ticks"]
            or clock.shape != (n,)
            or frame.shape != (n,)
            or np.any(np.diff(clock) != STEP_NS)
            or np.any(frame > clock)
            or np.any((frame != -1) & (clock - frame > 50_000_000))
        ):
            raise ValueError("Noncausal or invalid time grid")
        rec = {k: a[k] for k in FEATURES}
        for v, shape in zip(
            rec.values(), [(n, RGB_DIM), (n,), (n, len(SENSORS)), (n, len(OBJECT_IDS), 3)]
        ):
            if v.shape != shape or not np.isfinite(v).all():
                raise ValueError("Invalid feature array")
        if (
            not np.isin(rec["rgb_valid"], [0, 1]).all()
            or not np.isin(rec["candidates"][..., 2], [0, 1]).all()
        ):
            raise ValueError("Invalid feature mask")
        if (
            np.any(rec["sensor"][frame == -1])
            or np.any(rec["candidates"][frame == -1])
            or np.any((rec["candidates"][..., :2] < 0) | (rec["candidates"][..., :2] > 1))
        ):
            raise ValueError("Invalid tracking or candidate coordinates")
        if "rgb_times" in a or "vrs_sha256" in r:
            captures = a["rgb_times"]
            if (
                captures.shape != (n,)
                or not np.array_equal(captures >= 0, rec["rgb_valid"])
                or np.any(captures > clock)
                or np.any((captures >= 0) & (clock - captures > 250_000_000))
            ):
                raise ValueError("Invalid CLIP capture times")
        if labels:
            rec.update(intention=a["intention"], hand=int(a["hand"]), target=int(a["object_index"]))
            if (
                rec["hand"] not in (-1, 0, 1)
                or rec["target"] not in range(-1, len(OBJECT_IDS))
                or rec["intention"].shape != (n,)
                or not np.isin(rec["intention"], [-1, 0, 1, 2]).all()
            ):
                raise ValueError("Invalid task label")
    return dict(rec, clock=clock, frame_times=frame)


def history(rec, end):
    if not WINDOW - 1 <= end < len(rec["sensor"]):
        raise ValueError("Need a complete history ending inside this recording")
    return tuple(np.asarray(rec[k][end - WINDOW + 1 : end + 1], dtype=np.float32) for k in FEATURES)


class Windows:
    def __init__(
        self, root, split, limit=None, sample_seed=42, auxiliary=False, validation_people=None
    ):
        if auxiliary and split != "train":
            raise ValueError("Auxiliary supervision is train-only")
        self.auxiliary = auxiliary
        self.records, self.indices, self.participants = [], [], []
        info = manifest(root)
        if validation_people is not None:
            fingerprint = hashlib.sha256(json.dumps(validation_people).encode()).hexdigest()
            if (
                info.get("synthetic")
                or info.get("smoke")
                or fingerprint != "bd27b53195cee6eab18c0b45623047a91ef964fe2b6215d34d428c5bdf4921b0"
            ):
                raise ValueError("Expected the frozen sensitivity split on the full cohort")
            people = sorted(
                {r["participant"].casefold() for r in info["records"] if r["split"] != "test"}
            )
            validation_people = {people[i] for i in validation_people}
        for r in info["records"]:
            group = r["split"]
            if group != "test" and validation_people is not None:
                group = (
                    "validation" if r["participant"].casefold() in validation_people else "train"
                )
            if group != split:
                continue
            rec = observations(root, r, labels=True)
            i = len(self.records)
            self.records.append(rec)
            self.participants.append(r["participant"].casefold())
            self.indices.extend(
                (i, int(j)) for j in np.flatnonzero(rec["intention"] >= 0) if j >= WINDOW - 1
            )
        if limit and limit < len(self.indices):
            take = np.random.default_rng(sample_seed).choice(
                len(self.indices), limit, replace=False
            )
            self.indices = [self.indices[i] for i in sorted(take)]
        if not self.indices:
            raise ValueError(f"No valid windows for {split}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i, end = self.indices[index]
        rec = self.records[i]
        phase, hand = int(rec["intention"][end]), rec["hand"]
        item = (*history(rec, end), phase, hand, rec["target"])
        if not self.auxiliary:
            return item
        # The auxiliary target never enters history or any prediction head.
        future = end + 10
        valid = False
        xyz = np.zeros(3, np.float32)
        if (
            phase == 2
            and hand >= 0
            and future < len(rec["sensor"])
            and rec["intention"][future] == 2
        ):
            wrist = rec["sensor"][future, 12 + 12 * hand : 24 + 12 * hand]
            if wrist[11] > 0:
                xyz = wrist[4:7].copy()
                valid = True
        return (*item, xyz, valid)
