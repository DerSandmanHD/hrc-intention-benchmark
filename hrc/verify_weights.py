"""Verify and run a synthetic forward pass with each included checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from .data import digest
from .model import load_model
from .protocol import OBJECT_IDS, RGB_DIM, SENSORS, WINDOW


def load_thesis_model(path):
    from legacy.Training.model import (
        HierarchicalDualHorizonResidualPoseTransformer,
        HierarchicalResidualPoseTransformer,
    )

    classes = {
        "hierarchical_dual_horizon_residual_pose_transformer_v3": (
            HierarchicalDualHorizonResidualPoseTransformer
        ),
        "hierarchical_residual_pose_transformer_v2": HierarchicalResidualPoseTransformer,
    }
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = classes[checkpoint["model_type"]](
        input_dim=checkpoint["input_dim"],
        window_size=checkpoint["window_size"],
        **checkpoint["model_config"],
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval(), checkpoint


@torch.inference_mode()
def verify_checkpoint(root, item):
    path = root / item["path"]
    if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
        raise ValueError(f"Checkpoint differs from its manifest entry: {path}")
    if item["family"] == "joint-pilot":
        model, _ = load_model(path)
        outputs = model(
            torch.zeros(1, WINDOW, RGB_DIM),
            torch.zeros(1, WINDOW),
            torch.zeros(1, WINDOW, len(SENSORS)),
            torch.zeros(1, WINDOW, len(OBJECT_IDS), 3),
        )
    else:
        normalizer_path = root / item["normalizer"]
        if digest(normalizer_path) != item["normalizer_sha256"]:
            raise ValueError(f"Normalizer differs from its manifest entry: {normalizer_path}")
        normalization = json.loads(normalizer_path.read_text())
        model, checkpoint = load_thesis_model(path)
        dim = checkpoint["input_dim"]
        norm = normalization["normalizer"]
        if (
            len(normalization["model_feature_columns"]) != dim
            or normalization["model_feature_columns"] != norm["output_feature_names"]
            or normalization["feature_columns"] != norm["feature_names"]
            or any(len(norm[k]) != len(norm["feature_names"]) for k in ("mean", "std"))
            or not torch.isfinite(torch.tensor([norm["mean"], norm["std"]])).all()
            or min(norm["std"]) <= 0
        ):
            raise ValueError(f"Invalid normalizer or model schema: {path}")
        reference = torch.zeros(1, 2, 7)
        reference[..., 6] = 1
        outputs = model(torch.zeros(1, checkpoint["window_size"], dim), reference)
    for name, value in outputs.items():
        if torch.is_tensor(value) and not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite {name} in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    inventory = json.loads((args.weights / "manifest.json").read_text())
    paths = [item["path"] for item in inventory["checkpoints"]]
    if not paths or sorted(paths) != sorted(
        f.relative_to(args.weights).as_posix() for f in args.weights.rglob("*.pt")
    ):
        raise ValueError("Checkpoints and manifest inventory differ")
    for item in inventory["checkpoints"]:
        verify_checkpoint(args.weights, item)
        print(f"OK {item['path']}")


if __name__ == "__main__":
    main()
