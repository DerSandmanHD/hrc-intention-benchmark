"""Fit comparable models with validation-only checkpoint selection."""

import argparse
import json
import math
import subprocess
import platform

import numpy as np
from time import perf_counter
from pathlib import Path
from statistics import mean, stdev

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import Windows, digest, manifest
from .evaluate import evaluate
from .model import INSTANCE_VARIANTS, SIGNAL_VARIANTS, VARIANTS, JointPredictor, objective


def recipe(path):
    cfg = json.loads(path.read_text())
    for key in ("variants", "seeds", "pose_weights"):
        if not cfg[key] or len(set(cfg[key])) != len(cfg[key]):
            raise ValueError(f"Empty or duplicate {key}")
    if (
        set(cfg["variants"]) - set(VARIANTS + INSTANCE_VARIANTS + SIGNAL_VARIANTS)
        or cfg["object_scope"] not in ("fetch", "fetch-handover")
        or cfg["width"] % 4
        or min(cfg[k] for k in ("epochs", "width", "batch_size", "lr")) <= 0
        or any(not math.isfinite(w) or w < 0 for w in cfg["pose_weights"])
        or (cfg["max_training_windows"] is not None and cfg["max_training_windows"] < 1)
    ):
        raise ValueError("Invalid benchmark recipe")
    return cfg


def fit(train, val, config, dest, device):
    dest.mkdir()
    seed, weight = config["seed"], config["pose_weight"]
    train.auxiliary = bool(weight)
    torch.manual_seed(seed)
    model = JointPredictor(config["variant"], config["width"]).to(device)
    params = list(model.parameters())
    config["parameters"] = sum(p.numel() for p in params)
    # A separate readout shares gradients only during the auxiliary training run.
    if weight:
        aux = nn.Linear(config["width"], 3).to(device)
        params.extend(aux.parameters())
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(params, lr=config["lr"], weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(train, batch_size=config["batch_size"], shuffle=True, generator=gen)
    validation = DataLoader(val, batch_size=config["batch_size"])
    best = -1
    history = []
    gpu = torch.device(device).type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total = used = 0
        for batch in loader:
            rgb, valid, sensor, candidates, phase, hand, target, *extra = [
                v.to(device) for v in batch
            ]
            optimizer.zero_grad(set_to_none=True)
            out = model(rgb, valid, sensor, candidates)
            loss = objective(out, phase, hand, target, config["object_scope"])
            if weight:
                xyz, mask = extra
                if mask.any():
                    used += int(mask.sum())
                    loss = loss + weight * nn.functional.smooth_l1_loss(
                        aux(out["hidden"][mask]), xyz[mask], beta=0.1
                    )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(phase)
        if weight and not used:
            raise ValueError("No valid pose supervision in this sample")
        row = evaluate(model, validation, device, config["object_scope"])
        row.update(epoch=epoch, train_loss=total / len(train), auxiliary_windows=used)
        history.append(row)
        if row["intention_macro_f1"] > best:
            best = row["intention_macro_f1"]
            chosen = row
            torch.save(
                {"model": model.state_dict(), "config": config, "epoch": epoch}, dest / "best.pt"
            )
        print(
            dest.name,
            epoch,
            "validation intention macro-F1",
            round(row["intention_macro_f1"], 4),
            flush=True,
        )
    run = {
        "checkpoint_sha256": digest(dest / "best.pt"),
        "config": config,
        "selected": chosen,
        "history": history,
        "fit_seconds": perf_counter() - start,
        "gpu_peak_bytes": torch.cuda.max_memory_allocated(device) if gpu else None,
    }
    (dest / "metrics.json").write_text(json.dumps(run, indent=2, allow_nan=False))
    return dict(variant=config["variant"], seed=seed, pose_weight=weight, **chosen)


def summarize(rows):
    fields = (
        "intention_macro_f1",
        "receiving_hand_macro_f1",
        "object_top1",
        "phase_and_object_accuracy",
        "phase_and_hand_accuracy",
        "hand_accuracy",
    )

    def stats(items):
        return {
            key: {"mean": mean(vals), "sd": stdev(vals) if len(vals) > 1 else None, "n": len(vals)}
            for key in fields
            if (vals := [r[key] for r in items if r[key] is not None])
        }

    controls = {(r["variant"], r["seed"]): r for r in rows if r["pose_weight"] == 0}
    groups = []
    for name, weight in sorted({(r["variant"], r["pose_weight"]) for r in rows}):
        matches = [r for r in rows if (r["variant"], r["pose_weight"]) == (name, weight)]
        result = {"variant": name, "pose_weight": weight, "scores": stats(matches)}
        if weight and controls:
            diffs = []
            for row in matches:
                ref = controls[(name, row["seed"])]
                diffs.append({k: row[k] - ref[k] if ref[k] is not None else None for k in fields})
            result["paired_delta_vs_zero_pose"] = stats(diffs)
        groups.append(result)
    return groups


def arguments(p):
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--validation-people", type=Path, help="Frozen sensitivity split")
    p.add_argument("--seed", type=int, help="Run only this configured seed")


def train(args):
    people = json.loads(args.validation_people.read_text()) if args.validation_people else None
    cfg = recipe(args.config)
    if args.seed is not None:
        if args.seed not in cfg["seeds"]:
            raise ValueError("Seed absent from configuration")
        cfg["seeds"] = [args.seed]
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    info = manifest(args.data)
    synthetic = info.get("synthetic", False)
    if info.get("smoke") and (
        cfg["epochs"] != 1
        or not cfg["max_training_windows"]
        or cfg["max_training_windows"] > 32
        or len(cfg["seeds"]) != 1
    ):
        raise ValueError(
            "Partial real inputs are restricted to one epoch, one seed and <=32 windows"
        )
    training = Windows(
        args.data,
        "train",
        cfg["max_training_windows"],
        cfg["sample_seed"],
        any(cfg["pose_weights"]),
        validation_people=people,
    )
    validation = Windows(args.data, "validation", validation_people=people)
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    base = dict(
        git_revision=revision,
        python_version=platform.python_version(),
        numpy_version=np.__version__,
        protocol="hrc-v1",
        validation_people=people,
        synthetic=synthetic,
        smoke=info.get("smoke", False),
        source=info.get("source", "synthetic" if synthetic else "frozen"),
        manifest_sha256=digest(args.data / "manifest.json"),
        train_windows=len(training),
        validation_windows=len(validation),
        torch_version=str(torch.__version__),
        device=args.device,
        optimizer="AdamW",
        weight_decay=1e-4,
        gradient_clip=1.0,
        selection="First maximum validation intention macro-F1",
        **cfg,
    )
    rows = []
    for seed in cfg["seeds"]:
        for name in cfg["variants"]:
            for weight in cfg["pose_weights"]:
                config = dict(base, variant=name, seed=seed, pose_weight=weight)
                dest = args.output / f"{name}_seed{seed}_pose{weight:g}"
                rows.append(fit(training, validation, config, dest, args.device))
    summary = {"protocol": base, "validation_runs": rows, "aggregate": summarize(rows)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    train(parser.parse_args())
