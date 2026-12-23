"""VRS replay using actual RGB, on-device tracking, a tag anchor and YOLO box centres."""

from collections import defaultdict
from time import monotonic

import cv2
import numpy as np
from projectaria_tools.core import calibration

from ..preprocess.prepare import Tracking, last_before, resolve_anchors, sensor_row
from ..protocol import RGB_DIM, SENSORS, STEP_NS
from .detector import YoloDetector
from .inference import candidates_from_detections, observation_status


class TagAnchor:
    def __init__(self, camera):
        self.samples = defaultdict(list)
        self.anchors = {}
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        )
        w, h = camera.get_image_size()
        self.linear = calibration.get_linear_camera_calibration(
            int(w),
            int(h),
            float(np.mean(camera.get_focal_lengths())),
            "camera-rgb-linear",
            camera.get_transform_device_camera(),
        )
        fx, fy = self.linear.get_focal_lengths()
        cx, cy = self.linear.get_principal_point()
        self.k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]], float)

    def update(self, track, stamp, rgb):
        pose, uid = track.vio(stamp)
        if uid is None or uid in self.anchors:
            return
        image = calibration.distort_by_calibration(rgb, self.linear, track.camera)
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
        if ids is None or 0 not in ids:
            return
        square = 0.05 * np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float)
        pixels = corners[ids.flatten().tolist().index(0)].reshape(4, 2).astype(float)
        ok, r, t = cv2.solvePnP(square, pixels, self.k, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok or not np.isfinite([r, t]).all() or t[2, 0] <= 0:
            return
        tag = np.eye(4)
        tag[:3, :3] = cv2.Rodrigues(r)[0]
        tag[:3, 3] = t.ravel()
        self.samples[uid].append((stamp, pose @ track.device_camera @ tag))
        if len(self.samples[uid]) == 8:
            self.anchors.update(resolve_anchors(self.samples))


def clip_encoder(path):
    import open_clip
    import torch
    from PIL import Image

    from ..data import digest

    if digest(path) != "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af":
        raise ValueError("Expected the frozen OpenAI ViT-B/32 checkpoint")
    # Preserve the frozen cache's ViT-B-32 configuration and activation.
    # Loading the archive via JIT also works with PyTorch's weights-only default.
    encoder, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained=None)
    state = torch.jit.load(str(path), map_location="cpu").state_dict()
    for key in ("input_resolution", "context_length", "vocab_size"):
        state.pop(key, None)
    encoder.load_state_dict(state, strict=True)
    encoder.eval()

    @torch.inference_mode()
    def encode(frame):
        features = encoder.encode_image(preprocess(Image.fromarray(frame))[None])
        return torch.nn.functional.normalize(features.float(), dim=-1)[0].numpy()

    return encode


def vrs_frames(engine, path, yolo, clip, start=0):
    track = Tracking(path)
    yield from vision_frames(engine, track, vrs_ticks(track, start), yolo, clip)


def vrs_ticks(track, start):
    times = track.times["camera-rgb"]
    for clock in range(int(times[0]) + round(start * 1e9), int(times[-1]) + 1, STEP_NS):
        idx = last_before(times, clock, 50_000_000)
        stamp = -1
        frame = None
        if idx is not None:
            frame_data, meta = track.provider.get_image_data_by_index(track.ids["camera-rgb"], idx)
            stamp = int(times[idx])
            if meta.capture_timestamp_ns != stamp:
                raise ValueError("Mismatched VRS frame timestamp")
            frame = np.ascontiguousarray(frame_data.to_numpy_array()[..., :3])
        yield clock, stamp, frame, None


def vision_frames(engine, track, ticks, yolo, clip):
    anchor = None
    detect = YoloDetector(yolo)
    encode = clip_encoder(clip) if engine.model.uses_rgb else None
    embedding = np.zeros(RGB_DIM, np.float32)
    encoded_at = None
    for clock, stamp, frame, arrival in ticks:
        objects = ()
        joints = {}
        features = np.zeros(len(SENSORS), np.float32)
        if frame is not None:
            if anchor is None:
                anchor = TagAnchor(track.camera)
            anchor.update(track, stamp, frame)
            features = sensor_row(track, stamp, anchor.anchors, joints)
            objects = detect(frame)
            if encode and (encoded_at is None or clock - encoded_at >= 2 * STEP_NS):
                embedding = encode(frame)
                encoded_at = stamp
        valid = encoded_at is not None and clock - encoded_at <= 250_000_000
        candidates, info = candidates_from_detections(objects)
        event = engine.step(
            clock, stamp, embedding, valid, features, candidates, info, source="YOLO", joints=joints
        )
        if event:
            if arrival is not None:
                event["callback_age_ms"] = round((monotonic() - arrival) * 1000, 1)
                event["quality"] = observation_status(event, age_ms=event["callback_age_ms"])
            yield event, frame
