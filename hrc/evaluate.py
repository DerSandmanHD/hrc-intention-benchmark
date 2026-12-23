"""Score a fixed checkpoint on an explicitly selected split."""

import argparse
import json
from time import perf_counter
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .data import Windows, digest, manifest
from .model import decode, load_model, supervision


def f1(matrix):
    diag = np.diag(matrix)
    denom = matrix.sum(0) + matrix.sum(1)
    return float(np.divide(2 * diag, denom, out=np.zeros(len(diag)), where=denom != 0).mean())


def ratio(n, d):
    return float(n / d) if d else None


def classification(matrix):
    support = matrix.sum(1)
    diagonal = matrix.diagonal()
    recall = [ratio(a, b) for a, b in zip(diagonal, support)]
    return dict(
        accuracy=ratio(matrix.trace(), matrix.sum()),
        support=support.tolist(),
        precision=[ratio(a, b) for a, b in zip(diagonal, matrix.sum(0))],
        recall=recall,
        balanced_accuracy=float(np.mean(recall)) if None not in recall else None,
    )


@torch.inference_mode()
def profile(model, ds, device, repeats=100):
    """Time one warm forward pass per sample, excluding loading and image encoders."""
    model.eval()
    gpu = torch.device(device).type == "cuda"
    xs = [torch.as_tensor(x, device=device)[None] for x in ds[0][:4]]
    for _ in range(10):
        model(*xs)
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        model(*xs)
        if gpu:
            torch.cuda.synchronize(device)
        times.append(perf_counter() - start)
    return dict(
        device=str(device),
        repeats=repeats,
        parameters=sum(p.numel() for p in model.parameters()),
        latency_p50_ms=float(np.percentile(times, 50) * 1000),
        latency_p95_ms=float(np.percentile(times, 95) * 1000),
        fps=float(1 / np.mean(times)),
        gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if gpu else None,
    )


@torch.inference_mode()
def evaluate(model, loader, device, scope, *, endpoints=None):
    model.eval()
    phases, hands = np.zeros((3, 3), int), np.zeros((2, 2), int)
    counts = Counter()
    joint_object = joint_hand = exact = eligible = 0
    random_correct = uv_error = 0.0
    for batch in loader:
        rgb, valid, sensor, candidates, phase, hand, target = (item.to(device) for item in batch)
        out = model(rgb, valid, sensor, candidates)
        pred = decode(out, candidates)
        annotated, visible, receiving = supervision(out, phase, hand, target, scope)
        phase_hat = pred["phase"].argmax(-1)
        hand_hat = pred["hand"].argmax(-1)
        np.add.at(phases, (phase.cpu().numpy(), phase_hat.cpu().numpy()), 1)
        np.add.at(hands, (hand[receiving].cpu().numpy(), hand_hat[receiving].cpu().numpy()), 1)
        correct = visible & (pred["object_index"] == target)
        counts.update(
            annotated=int(annotated.sum()), visible=int(visible.sum()), correct=int(correct.sum())
        )
        n = out["visible"].sum(-1)
        multi = visible & (n > 1)
        counts.update(
            target_visible_multiple_candidates=int(multi.sum()),
            correct_multiple=int((correct & multi).sum()),
        )
        random_correct += (1.0 / n[visible]).sum().item()
        gaze = sensor[:, -1, :2]
        gaze_valid = sensor[:, -1, 2] > 0
        distances = torch.linalg.vector_norm(candidates[:, -1, :, :2] - gaze.unsqueeze(1), dim=-1)
        nearest = distances.masked_fill(~out["visible"], float("inf")).argmin(-1)
        counts.update(
            nearest_gaze_correct=int((visible & gaze_valid & (nearest == target)).sum()),
            annotated_with_gaze=int((annotated & gaze_valid).sum()),
        )
        if visible.any():
            target_xy = candidates[visible, -1, target[visible], :2]
            uv_error += (
                torch.linalg.vector_norm(pred["object_xy"][visible] - target_xy, dim=-1)
                .sum()
                .item()
            )
        # Score only endpoints with all applicable ground-truth arguments.
        needs_object = (phase == 1) | ((scope == "fetch-handover") & (phase == 2))
        needs_hand = phase == 2
        complete = (~needs_object | annotated) & (~needs_hand | receiving)
        hit = (phase_hat == phase) & (~needs_object | correct) & (~needs_hand | (hand_hat == hand))
        if endpoints is not None:
            # Append only after inference. Order follows the sequential dataset.
            endpoints.extend(
                torch.stack([phase, complete.long(), hit.long()], dim=1).cpu().tolist()
            )
        exact += int((complete & hit).sum())
        eligible += int(complete.sum())
        joint_object += int((correct & (phase_hat == phase)).sum())
        joint_hand += int((receiving & (phase_hat == phase) & (hand_hat == hand)).sum())
    return {
        "windows": int(phases.sum()),
        "intention": classification(phases),
        "hand": classification(hands),
        "intention_accuracy": ratio(phases.trace(), phases.sum()),
        "hand_balanced_accuracy": classification(hands)["balanced_accuracy"],
        "joint_accuracy": ratio(exact, eligible),
        "joint_correct": exact,
        "joint_windows": eligible,
        "intention_macro_f1": f1(phases),
        "intention_confusion": phases.tolist(),
        "receiving_hand_macro_f1": f1(hands) if hands.sum() else None,
        "hand_confusion": hands.tolist(),
        "hand_windows": int(hands.sum()),
        "object_counts": dict(counts),
        "object_top1": ratio(counts["correct"], counts["annotated"]),
        "candidate_recall": ratio(counts["visible"], counts["annotated"]),
        "object_top1_visible": ratio(counts["correct"], counts["visible"]),
        "object_top1_multiple_visible": ratio(
            counts["correct_multiple"], counts["target_visible_multiple_candidates"]
        ),
        "object_uv_l2_on_visible": ratio(uv_error, counts["visible"]),
        "uniform_visible_choice_expected_top1": ratio(random_correct, counts["annotated"]),
        "nearest_gaze_top1": ratio(counts["nearest_gaze_correct"], counts["annotated"]),
        "hand_support": hands.sum(1).tolist(),
        "hand_accuracy": ratio(hands.trace(), hands.sum()),
        "phase_and_object_accuracy": ratio(joint_object, counts["annotated"]),
        "phase_and_hand_accuracy": ratio(joint_hand, hands.sum()),
    }


def event_scores(ds, endpoints):
    """One summary per recording and true phase, without source identifiers."""
    groups = {}
    for (record, _), (phase, eligible, correct) in zip(ds.indices, endpoints, strict=True):
        if eligible:
            groups.setdefault((record, phase), []).append(correct)
    return [
        dict(record=rec, phase=phase, windows=len(hits), first=hits[0], correct=sum(hits))
        for (rec, phase), hits in groups.items()
    ]


def score(model, ds, device, scope, batch_size, *, events=False):
    def compute(dataset):
        return evaluate(model, DataLoader(dataset, batch_size=batch_size), device, scope)

    endpoints = [] if events else None
    overall = evaluate(
        model, DataLoader(ds, batch_size=batch_size), device, scope, endpoints=endpoints
    )
    groups = {}
    for i, (rec, _) in enumerate(ds.indices):
        groups.setdefault(ds.participants[rec], []).append(i)
    people = [compute(Subset(ds, indices)) for indices in groups.values()]
    macro = {}
    for name in (
        "intention_accuracy",
        "joint_accuracy",
        "hand_balanced_accuracy",
        "intention_macro_f1",
        "object_top1",
        "nearest_gaze_top1",
        "hand_accuracy",
        "phase_and_object_accuracy",
        "phase_and_hand_accuracy",
    ):
        vals = [row[name] for row in people if row[name] is not None]
        macro[name] = {"mean": float(np.mean(vals)) if vals else None, "participants": len(vals)}
    result = {"overall": overall, "by_participant": people, "equal_participant_weight": macro}
    if events:
        result["events"] = event_scores(ds, endpoints)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, cfg = load_model(args.checkpoint, args.device)
    if cfg["manifest_sha256"] != digest(args.data / "manifest.json"):
        parser.error("Input manifest differs from training")
    ds = Windows(args.data, args.split, validation_people=cfg.get("validation_people"))
    result = score(model, ds, args.device, cfg["object_scope"], cfg["batch_size"])
    result.update(
        efficiency=profile(model, ds, args.device),
        split=args.split,
        checkpoint_sha256=digest(args.checkpoint),
        config=cfg,
        synthetic=manifest(args.data).get("synthetic", False),
    )
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
