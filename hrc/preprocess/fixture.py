"""Generate tiny synthetic archives without recordings or downloaded models."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..data import digest
from ..protocol import (
    OBJECT_IDS,
    RGB_DIM,
    SCHEMA,
    SENSORS,
    SPLITS,
    STEP_NS,
    TAG,
    WINDOW,
)


def generate(root):
    root.mkdir(exist_ok=False, parents=True)
    rng = np.random.default_rng(413)
    records = []
    n = 64
    for i in range(6):
        name = f"demo{i}"
        clock = np.arange(n, dtype=np.int64) * STEP_NS
        sensor = np.zeros((n, len(SENSORS)), np.float32)
        sensor[:, [2, 10, 11, 12, 15, 22, 23, 24, 27, 34, 35]] = 1
        sensor[:, :2] = rng.uniform(0.2, 0.8, (n, 2))
        sensor[:, 4:7] = [0, 0, 1.5]
        for j, u in ((12, 0.25), (24, 0.75)):
            sensor[:, j + 1 : j + 3] = [u, 0.72]
            sensor[:, j + 4 : j + 7] = [u - 0.5, 0.2, 0.08]
            sensor[:, j + 5] += np.linspace(0, 0.15, n)
        candidates = np.zeros((n, len(OBJECT_IDS), 3), np.float32)
        candidates[:, :3] = [[0.22, 0.45, 1], [0.5, 0.4, 1], [0.78, 0.44, 1]]
        candidates[31:33] = 0
        rgb = rng.standard_normal((n, RGB_DIM)).astype(np.float32)
        rgb /= np.linalg.norm(rgb, axis=1, keepdims=True)
        rgb = np.repeat(rgb[::2], 2, axis=0)
        labels = np.repeat([0, 1, -1, 2], [27, 14, 2, 21])
        archive = root / f"{name}.npz"
        np.savez_compressed(
            archive,
            clock=clock,
            frame_times=clock,
            schema=SCHEMA,
            sensor=sensor,
            candidates=candidates,
            rgb=rgb,
            rgb_valid=np.ones(n, bool),
            intention=labels,
            object_index=i % 3,
            hand=i % 2,
        )
        records.append(
            {
                "recording": name,
                "participant": name,
                "split": SPLITS[i // 2],
                "encoder": "synthetic",
                "ticks": n,
                "archive": archive.name,
                "sha256": digest(archive),
            }
        )
    data = {
        "schema": SCHEMA,
        "tag": TAG,
        "synthetic": True,
        "window": WINDOW,
        "sampling_hz": 10,
        "marker_ids": OBJECT_IDS,
        "sensors": SENSORS,
        "records": records,
    }
    (root / "manifest.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    generate(parser.parse_args().output)
