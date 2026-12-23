"""Replay a primary thesis checkpoint against the frozen data without fitting."""

import argparse
import json
from pathlib import Path
import sys

import torch

from configure import resolve_config

sys.path.insert(0, str(Path(__file__).resolve().parent / "Training"))
import train_residual as trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("fixed-1s", "terminal"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    for key in ("descriptor", "master-dir", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    template = folder / "configs" / (args.model + ".json")
    cfg = resolve_config(template, args.descriptor, args.master_dir, args.seed)
    digest = trainer.sha256_file(args.checkpoint)
    inventory = json.loads((folder.parent / "weights/manifest.json").read_text())
    experiment = {"fixed-1s": "residual_current_gate", "terminal": "terminal_endpose_learned"}[
        args.model
    ]
    expected = {
        (x["experiment"], x["seed"]): x["sha256"]
        for x in inventory["missing_primary_thesis_checkpoints"]
    }
    expected.update(
        {
            ("terminal_endpose_learned", x["seed"]): x["sha256"]
            for x in inventory["checkpoints"]
            if x["family"] == "thesis-terminal"
        }
    )
    if digest != expected[experiment, args.seed]:
        parser.error("Expected the selected final checkpoint for this model and seed")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    device = torch.device(args.device)
    bundle = trainer.prepare_data(cfg["data"], args.seed)
    training = cfg["training"]
    if args.model == "terminal":
        bundle = trainer.wrap_endpose_v2_bundle(bundle, cfg["data"])
        for prefix in ("", "auxiliary_"):
            training[f"resolved_{prefix}position_scale_m"] = trainer.residual_position_scale_m(
                bundle.train,
                target_key=prefix + "pose_target",
                valid_key=prefix + "residual_pose_valid",
                minimum_scale_m=training["position_loss"]["minimum_scale_m"],
            )
    if (
        ckpt["dataset_provenance"]["dataset_content_fingerprint"]
        != bundle.provenance["dataset_content_fingerprint"]
        or ckpt["feature_schema_fingerprint"] != bundle.provenance["schema"]["fingerprint"]
    ):
        parser.error("Checkpoint and dataset fingerprints differ")
    model = trainer.build_residual_model(
        cfg["model_type"],
        input_dim=len(bundle.normalizer.output_feature_names),
        window_size=cfg["data"]["window_size"],
        model_config=cfg["model"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    counts = bundle.train.intention_counts()
    criteria = [
        torch.nn.CrossEntropyLoss(weight=trainer.class_weights(values, device))
        for values in (
            [counts[0], sum(counts[1:])],
            counts[1:3],
            bundle.train.receiving_hand_counts(),
        )
    ]
    loader = trainer.make_loader(
        getattr(bundle, args.split), training, shuffle=False, device=device
    )
    with torch.no_grad():
        metrics = trainer.run_epoch(model, loader, device, *criteria, training)
    with args.output.open("x") as f:
        json.dump(
            dict(checkpoint_sha256=digest, split=args.split, seed=args.seed, metrics=metrics),
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
