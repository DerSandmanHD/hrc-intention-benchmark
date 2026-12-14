"""Write observation-only JSONL or inspect a short replay on localhost."""

import argparse
import json
from base64 import b64encode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
from pathlib import Path

import torch

from .inference import Predictor, archive_frames


def presentation(event, rgb):
    if rgb is not None:
        import cv2

        image = cv2.resize(
            rgb, (720, round(rgb.shape[0] * 720 / rgb.shape[1])), interpolation=cv2.INTER_AREA
        )
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("RGB encode failed")
        event = dict(event, image="data:image/jpeg;base64," + b64encode(buf).decode())
    return event


def dashboard(events):
    folder = Path(__file__).parent
    template = (folder / "index.html").read_text()
    frames = [presentation(*pair) for pair in events] if events is not None else []
    if events is not None and not frames:
        raise ValueError("Not enough time for a complete window")
    payload = json.dumps(frames, allow_nan=False).replace("<", "\\u003c")
    return (
        template.replace("/*HAND_VIEW*/", (folder / "hand_view.js").read_text())
        .replace("/*DATA*/", payload)
        .encode()
    )


def serve(page, port, latest=None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if (
                self.path not in (("/", "/latest") if latest else ("/",))
                or self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}"
            ):
                self.send_error(404)
                return
            live = self.path == "/latest"
            body = json.dumps(latest(), allow_nan=False).encode() if live else page
            self.send_response(200)
            self.send_header(
                "Content-Type", "application/json" if live else "text/html; charset=utf-8"
            )
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'self'; frame-ancestors 'none'",
            )
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(
            f"Dashboard at http://127.0.0.1:{server.server_port}/  ·  Ctrl+C stops the server",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path)
    source.add_argument("--vrs", type=Path)
    parser.add_argument("--recording")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--yolo", type=Path)
    parser.add_argument("--clip", type=Path)
    parser.add_argument(
        "--start", type=float, default=0, help="Seconds from first VRS RGB frame to begin warmup"
    )
    parser.add_argument("--frames", type=int, default=45)
    parser.add_argument(
        "--jsonl", type=Path, help="Write perception records instead of starting the GUI"
    )
    parser.add_argument("--port", type=int, default=0)
    a = parser.parse_args()
    if a.frames < 1 or a.start < 0:
        parser.error("Use positive frame count and nonnegative start time")
    torch.set_num_threads(2)
    engine = Predictor(a.checkpoint)
    if a.vrs:
        from .aria import vrs_frames

        if not a.yolo or (engine.model.uses_rgb and not a.clip):
            parser.error("VRS replay needs --yolo and CLIP variants also need --clip")
        frames = vrs_frames(engine, a.vrs, a.yolo, a.clip, a.start)
    else:
        if not a.recording or a.start or a.yolo or a.clip:
            parser.error("Archive replay expects --recording. Vision options belong to --vrs")
        frames = archive_frames(engine, a.data, a.recording)
    events = islice(frames, a.frames)
    if a.jsonl:
        first = next(events, None)
        if first is None:
            parser.error("No complete windows available")
        with a.jsonl.open("x") as f:
            f.write(json.dumps(first[0], allow_nan=False) + "\n")
            for event, _ in events:
                f.write(json.dumps(event, allow_nan=False) + "\n")
    else:
        serve(dashboard(events), a.port)


if __name__ == "__main__":
    main()
