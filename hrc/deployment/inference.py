"""Perception-only outputs from a causal window. No label loader or actuator."""

from collections import deque

import numpy as np
import torch

from ..data import digest, manifest, observations
from ..model import decisions, load_model
from ..protocol import FEATURES, OBJECT_IDS, RGB_DIM, SENSORS, STEP_NS, WINDOW


def candidates_from_detections(detections):
    candidates = np.zeros((len(OBJECT_IDS), 3), np.float32)
    objects = []
    for det in detections:
        x, y, u, v = det.box
        if not (0 <= x < u <= 1 and 0 <= y < v <= 1):
            continue
        i = len(objects)
        candidates[i] = [(x + u) / 2, (y + v) / 2, 1]
        objects.append(
            {"index": i, "label": det.label, "uv": candidates[i, :2].tolist(), "box": list(det.box)}
        )
        if len(objects) == len(candidates):
            break
    return candidates, objects


class Predictor:
    """Pass one synchronized observation every 100 ms. Start a new instance per session."""

    def __init__(self, checkpoint):
        self.model, self.config = load_model(checkpoint)
        self.buffer = deque(maxlen=WINDOW)
        self.latest = None

    @torch.inference_mode()
    def step(
        self, clock, exposure, rgb, rgb_valid, sensor, candidates, objects, *, source, joints=None
    ):
        clock, exposure = int(clock), int(exposure)
        if self.latest is not None and clock <= self.latest:
            raise ValueError("Non-increasing time")
        if exposure != -1 and not 0 <= clock - exposure <= 50_000_000:
            raise ValueError("Stale or future exposure")
        row = [np.array(x, np.float32, copy=True) for x in (rgb, rgb_valid, sensor, candidates)]
        for x, shape in zip(row, [(RGB_DIM,), (), (len(SENSORS),), (len(OBJECT_IDS), 3)]):
            if x.shape != shape or not np.isfinite(x).all():
                raise ValueError("Bad sensor packet")
        if exposure == -1 and (np.any(sensor) or np.any(candidates)):
            raise ValueError("Tracking requires a synchronized exposure")
        if self.latest is not None and clock - self.latest != STEP_NS:
            self.buffer.clear()
        self.latest = clock
        self.buffer.append(row)
        if len(self.buffer) < WINDOW:
            return None
        inputs = [torch.from_numpy(np.stack(x))[None] for x in zip(*self.buffer)]
        out = self.model(*inputs)
        event = decisions(out, inputs[-1], self.config["object_scope"])[0]
        if event["selected_object"] is not None:
            idx = event["selected_object"]["candidate_index"]
            match = next(o for o in objects if o["index"] == idx)
            event["selected_object"]["label"] = match["label"]
        wrists = {}
        poses = {}
        uv = {}
        for side, j in (("left", 12), ("right", 24)):
            if sensor[j + 11]:
                wrists[side] = sensor[j + 4 : j + 7].tolist()
                poses[side] = {
                    "xyz_m": wrists[side],
                    "xyzw": sensor[j + 7 : j + 11].tolist(),
                    "confidence": float(sensor[j]),
                    "joints": (joints or {}).get(side),
                }
            if sensor[j + 3]:
                uv[side] = sensor[j + 1 : j + 3].tolist()
        return dict(
            version=1,
            mode="perception_only",
            candidate_source=source,
            synthetic=self.config.get("synthetic", False),
            model=self.config["variant"],
            timestamp_ns=clock,
            rgb_capture_ns=exposure if exposure >= 0 else None,
            frame="AprilTag 0",
            wrists=wrists,
            hand_scene={"measured": poses},
            wrist_uv=uv,
            gaze=sensor[:2].tolist() if sensor[2] else None,
            objects=objects,
            **event,
        )


def archive_frames(engine, root, key):
    if digest(root / "manifest.json") != engine.config["manifest_sha256"]:
        raise ValueError("Checkpoint is bound to another manifest")
    data = manifest(root)
    rec = next((r for r in data["records"] if r["recording"] == key), None)
    if rec is None:
        raise ValueError("Recording absent from manifest")
    source = "synthetic" if data.get("synthetic") else "marker"
    stream = observations(root, rec)
    for i, clock in enumerate(stream["clock"]):
        objects = [
            {"index": j, "label": f"{source} {OBJECT_IDS[j]}", "uv": c[:2].tolist()}
            for j, c in enumerate(stream["candidates"][i])
            if c[2] > 0
        ]
        event = engine.step(
            clock,
            stream["frame_times"][i],
            *(stream[k][i] for k in FEATURES),
            objects,
            source=source,
        )
        if event:
            yield event, None
