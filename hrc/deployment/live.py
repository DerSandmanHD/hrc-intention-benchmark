"""Receive an externally started Aria Gen2 stream and show the latest observation."""

import argparse
from collections import deque
from pathlib import Path
from threading import Condition, Thread
from time import monotonic

import torch

from ..preprocess.prepare import matrix, vio_pose
from ..protocol import STEP_NS
from .aria import vision_frames
from .inference import Predictor, observation_status
from .replay import dashboard, presentation, serve


class Packets:
    vio = vio_pose
    camera = None

    def __init__(self):
        self.condition = Condition()
        self.pending = deque(maxlen=8)
        self.samples = {
            k: deque(maxlen=1024) for k in ("eyegaze", "handtracking", "vio_high_frequency")
        }
        self.clock = None
        self.previous = None

    def calibration(self, calib):
        with self.condition:
            self.camera = calib.get_camera_calib("camera-rgb")
            self.device_camera = matrix(self.camera.get_transform_device_camera())
            self.device_cpf = matrix(calib.get_transform_device_cpf())

    def accept(self, key, packets):
        with self.condition:
            for packet in packets if isinstance(packets, (list, tuple)) else [packets]:
                stamp = round(packet.tracking_timestamp.total_seconds() * 1e9)
                self.samples[key].append((stamp, packet))

    def packet(self, key, stamp):
        with self.condition:
            best = max(
                ((t, p) for t, p in self.samples[key] if 0 <= stamp - t <= 50_000_000),
                key=lambda item: item[0],
                default=(None, None),
            )
        return best[1], best[0]

    def image(self, image, record):
        stamp = int(record.capture_timestamp_ns)
        with self.condition:
            if self.camera is None or (self.previous is not None and stamp <= self.previous[0]):
                return
            current = (stamp, image.to_numpy_array()[..., :3].copy(), monotonic())
            if self.clock is None or stamp - self.clock > STEP_NS:
                self.clock = stamp
            if stamp >= self.clock:
                item = current if stamp == self.clock else self.previous
                if item and 0 <= self.clock - item[0] <= 50_000_000:
                    self.pending.append((self.clock, *item))
                    self.condition.notify()
                self.clock += STEP_NS
            self.previous = current

    def ticks(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: bool(self.pending))
                value = self.pending.popleft()
            if monotonic() - value[-1] < 0.5:
                yield value


def receiver_for(track, address, port):
    import aria.sdk_gen2 as sdk
    import aria.stream_receiver as receiver

    rx = receiver.StreamReceiver(enable_image_decoding=True)
    rx.set_rgb_queue_size(2)
    rx.set_vio_high_freq_queue_size(200)
    rx.set_vio_high_freq_batch_queue_size(1)
    rx.set_eye_gaze_queue_size(20)
    rx.set_hand_pose_queue_size(20)
    rx.register_device_calib_callback(track.calibration)
    rx.register_rgb_callback(track.image)
    rx.register_eye_gaze_callback(lambda p: track.accept("eyegaze", p))
    rx.register_hand_pose_callback(lambda p: track.accept("handtracking", p))
    rx.register_vio_high_frequency_callback(lambda p: track.accept("vio_high_frequency", p))
    config = sdk.HttpServerConfig()
    config.address = address
    config.port = port
    rx.set_server_config(config)
    return rx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--yolo", type=Path, required=True)
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--address", required=True, help="Local interface for the Aria receiver")
    parser.add_argument("--receiver-port", type=int, default=6768)
    parser.add_argument("--port", type=int, default=0, help="Loopback dashboard port")
    a = parser.parse_args()
    torch.set_num_threads(2)
    engine = Predictor(a.checkpoint)
    if engine.model.uses_rgb and not a.clip:
        parser.error("CLIP variants need --clip")
    track = Packets()
    rx = receiver_for(track, a.address, a.receiver_port)
    last = deque(maxlen=1)

    def worker():
        for event, frame in vision_frames(engine, track, track.ticks(), a.yolo, a.clip):
            at = monotonic() - event["callback_age_ms"] / 1000
            last.append((at, presentation(event, frame)))

    def latest():
        if last:
            at, state = last[0]
            age = (monotonic() - at) * 1000
            if age < 1000:
                return dict(state, quality=observation_status(state, age_ms=age))
        return None

    rx.start_server()
    try:
        Thread(target=worker, daemon=True).start()
        serve(dashboard(None), a.port, latest)
    finally:
        rx.stop_server()


if __name__ == "__main__":
    main()
