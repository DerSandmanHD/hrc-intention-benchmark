"""One command for fitting a recipe or evaluating its complete saved matrix."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from . import train
from .data import Windows, digest
from .evaluate import profile, score
from .model import load_model

METRICS = (
    "intention_accuracy",
    "intention_macro_f1",
    "hand_accuracy",
    "receiving_hand_macro_f1",
    "hand_balanced_accuracy",
    "candidate_recall",
    "object_top1",
    "object_top1_visible",
    "phase_and_object_accuracy",
    "phase_and_hand_accuracy",
    "joint_accuracy",
    "object_uv_l2_on_visible",
    "nearest_gaze_top1",
)


def paired(values):
    """Participant bootstrap and two-sided paired sign flips, exact for small groups."""
    x = np.asarray(values, float)
    n = len(x)
    result = dict(n=n, mean=float(x.mean()) if n else None, ci95=None, p=None)
    if n < 2:
        return result
    rng = np.random.default_rng(42)
    boot = rng.choice(x, size=(10000, n)).mean(axis=1)
    result["ci95"] = np.percentile(boot, [2.5, 97.5]).tolist()
    exact = n <= 12
    signs = np.array(list(product((-1, 1), repeat=n))) if exact else rng.choice([-1, 1], (10000, n))
    extreme = int((abs(signs @ x) >= abs(x.sum()) - 1e-12).sum())
    result["p"] = (extreme + int(not exact)) / (len(signs) + int(not exact))
    return result


def summarize(rows, reference):
    results = []
    for name in sorted(rows):
        for metric in METRICS:
            vals = [r["overall"][metric] for r in rows[name] if r["overall"][metric] is not None]
            people, differences = [], []
            for i in range(len(rows[name][0]["by_participant"])):
                current = [r["by_participant"][i][metric] for r in rows[name]]
                control = [r["by_participant"][i][metric] for r in rows[reference]]
                if None not in current:
                    people.append(mean(current))
                    if None not in control:
                        differences.append(mean(current) - mean(control))
            summary = paired(people)
            delta = paired(differences) if name != reference else None
            results.append(
                dict(
                    model=name,
                    metric=metric,
                    seeds=len(vals),
                    mean=mean(vals) if vals else None,
                    sd=stdev(vals) if len(vals) > 1 else None,
                    participants=summary["n"],
                    participant_mean=summary["mean"],
                    ci95=summary["ci95"],
                    reference=reference,
                    delta=delta,
                )
            )
    return results


def write_report(folder, table, resources):
    for name, rows in (("summary", table), ("efficiency", resources)):
        with (folder / (name + ".csv")).open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    latex = [
        r"\begingroup\small\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrrr}",
        r"Model & Intent F1 & Hand F1 & Object & Joint \\ \hline",
    ]
    columns = ("intention_macro_f1", "receiving_hand_macro_f1", "object_top1", "joint_accuracy")

    def fmt(row):
        if row["mean"] is None:
            return "--"
        value = f"{row['mean']:.3f}"
        if row["sd"] is not None:
            value += rf"\pm {row['sd']:.3f}"
        return "$" + value + "$"

    plot = [r for r in table if r["metric"] == "joint_accuracy"]
    height = len(plot) * 40 + 95
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="730" height="{height}" viewBox="0 0 730 {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" fill="#153543" font-size="15">',
        '<text x="15" y="24">Joint accuracy by participant · mean and 95% bootstrap interval</text>',
    ]
    for row in plot:
        model = row["model"]
        name = model.removesuffix("_pose0").replace("_", " ")
        scores = {r["metric"]: r for r in table if r["model"] == model}
        latex.append(" & ".join([name, *(fmt(scores[k]) for k in columns)]) + r" \\")
    for i, row in enumerate(plot):
        y = 55 + i * 40
        svg.append(f'<text x="15" y="{y+5}">{row["model"]}</text>')
        svg.append(f'<path d="M265 {y}h400" stroke="#cad6db"/>')
        if row["ci95"]:
            left, right = [265 + 400 * v for v in row["ci95"]]
            svg.append(f'<path d="M{left} {y}H{right}" stroke="#08636c" stroke-width="3"/>')
        if row["participant_mean"] is not None:
            x = 265 + 400 * row["participant_mean"]
            svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="#08636c"/>')
    for i in range(5):
        svg.append(f'<text x="{265+i*100}" y="{height-18}" text-anchor="middle">{i*25}%</text>')
    (folder / "joint.svg").write_text("\n".join(svg + ["</g></svg>"]), encoding="utf-8")
    (folder / "scores.tex").write_text("\n".join(latex + [r"\end{tabular}\endgroup"]))


def evaluate_matrix(a):
    config = train.recipe(a.config)
    found = {}
    manifest_sha = digest(a.data / "manifest.json")
    for checkpoint in a.runs.rglob("best.pt"):
        _, cfg = load_model(checkpoint, "cpu")
        key = cfg["variant"], cfg["pose_weight"], cfg["seed"]
        if key in found or cfg["manifest_sha256"] != manifest_sha:
            raise ValueError("Duplicate run or input manifest mismatch")
        if any(cfg[k] != v for k, v in config.items() if k != "seeds"):
            raise ValueError("Checkpoint does not match the requested recipe")
        found[key] = (checkpoint, cfg)
    expected = list(product(config["variants"], config["pose_weights"], config["seeds"]))
    if set(expected) != set(found):
        raise ValueError("Missing or unexpected runs")
    people = found[expected[0]][1].get("validation_people")
    if any(cfg.get("validation_people") != people for _, cfg in found.values()):
        raise ValueError("Inconsistent validation split")
    shared = (
        "git_revision",
        "torch_version",
        "python_version",
        "numpy_version",
        "device",
        "train_windows",
        "validation_windows",
        "optimizer",
        "gradient_clip",
        "weight_decay",
        "selection",
    )
    if any(len({cfg[k] for _, cfg in found.values()}) != 1 for k in shared):
        raise ValueError("Inconsistent training conditions")
    ds = Windows(a.data, a.split, validation_people=people)
    a.output.mkdir(parents=True, exist_ok=False)
    rows, resources = {}, []
    for variant, weight, seed in expected:
        name = f"{variant}_pose{weight:g}"
        checkpoint, cfg = found[variant, weight, seed]
        model, _ = load_model(checkpoint, a.device)
        result = score(
            model,
            ds,
            a.device,
            cfg["object_scope"],
            cfg["batch_size"],
            events=getattr(a, "events", False),
        )
        metrics = json.loads(checkpoint.with_name("metrics.json").read_text())
        if cfg != metrics["config"] or digest(checkpoint) != metrics["checkpoint_sha256"]:
            raise ValueError("Inconsistent training metadata")
        timing = profile(model, ds, a.device)
        resources.append(
            dict(
                model=name,
                seed=seed,
                fit_seconds=metrics["fit_seconds"],
                fit_gpu_peak_bytes=metrics["gpu_peak_bytes"],
                **timing,
            )
        )
        rows.setdefault(name, []).append(dict(seed=seed, sha256=digest(checkpoint), **result))
        del model
    reference = "clip_transformer_pose0" if "clip_transformer_pose0" in rows else next(iter(rows))
    table = summarize(rows, reference)
    report = dict(
        training={k: cfg[k] for k in shared},
        split=a.split,
        manifest_sha256=manifest_sha,
        config=config,
        synthetic=cfg["synthetic"],
        smoke=cfg.get("smoke", False),
        sensitivity=people is not None,
        runs=rows,
        summary=table,
        efficiency=resources,
    )
    (a.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    write_report(a.output, table, resources)


def audit_validation(runs, report):
    """Compare a separate validation replay with the first best epoch of each fit."""
    if report["split"] != "validation":
        raise ValueError("This audit only accepts validation reports")
    cfg = report["config"]
    expected = {
        (f"{v}_pose{w:g}", s)
        for v, w, s in product(cfg["variants"], cfg["pose_weights"], cfg["seeds"])
    }
    selected = {}
    for path in runs.rglob("metrics.json"):
        fit = json.loads(path.read_text())
        c = fit["config"]
        key = f"{c['variant']}_pose{c['pose_weight']:g}", c["seed"]
        if (
            key in selected
            or key not in expected
            or c["manifest_sha256"] != report["manifest_sha256"]
            or any(c[k] != v for k, v in cfg.items() if k != "seeds")
            or bool(c["validation_people"]) != report["sensitivity"]
        ):
            raise ValueError(f"Unexpected, duplicate or mismatched run {key}")
        epochs = fit["history"]
        if [r["epoch"] for r in epochs] != list(range(1, cfg["epochs"] + 1)):
            raise ValueError(f"Incomplete training history for {key}")
        best = max(epochs, key=lambda r: r["intention_macro_f1"])
        sha = digest(path.with_name("best.pt"))
        if best != fit["selected"] or sha != fit["checkpoint_sha256"]:
            raise ValueError(f"Selection or checkpoint mismatch for {key}")
        selected[key] = (
            sha,
            {
                k: v
                for k, v in best.items()
                if k not in ("epoch", "train_loss", "auxiliary_windows")
            },
        )
    if set(selected) != expected:
        raise ValueError("Missing validation runs")

    results = {}
    for model, records in report["runs"].items():
        if not records:
            raise ValueError("Empty validation group")
        for r in records:
            key = model, r["seed"]
            if key not in selected:
                raise ValueError(f"Unexpected validation replay {key}")
            sha, prior = selected.pop(key)
            if r["sha256"] != sha:
                raise ValueError(f"Replayed checkpoint mismatch for {key}")
            now = r["overall"]
            changed = sorted(
                k
                for k in prior.keys() | now.keys()
                if k not in prior or k not in now or prior[k] != now[k]
            )
            if changed:
                raise ValueError(f"Replay differs for {key}: {changed}")
            people = r["by_participant"]
            for field in ("annotated", "visible", "correct", "nearest_gaze_correct"):
                if (
                    not people
                    or sum(p["object_counts"][field] for p in people) != now["object_counts"][field]
                ):
                    raise ValueError(f"Participant total differs for {key}: {field}")
        # Subtract within wearer and average seeds before resampling people.
        differences = []
        for group in zip(*(r["by_participant"] for r in records), strict=True):
            support = {
                (p["object_counts"]["annotated"], p["object_counts"]["nearest_gaze_correct"])
                for p in group
            }
            if len(support) != 1:
                raise ValueError("Gaze baseline or target support changed across seeds")
            annotated, gaze_correct = support.pop()
            if annotated:
                differences.append(
                    (mean(p["object_counts"]["correct"] for p in group) - gaze_correct) / annotated
                )
        overall = [r["overall"] for r in records]
        results[model] = dict(
            verified_seeds=sorted(r["seed"] for r in records),
            object_top1=mean(p["object_top1"] for p in overall) if differences else None,
            nearest_gaze_top1=overall[0]["nearest_gaze_top1"],
            candidate_recall=overall[0]["candidate_recall"],
            participant_delta_vs_gaze=paired(differences),
        )
    if selected:
        raise ValueError("Incomplete validation replay")
    return results


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, usage="%(prog)s {train,evaluate,audit} ..."
    )
    commands = parser.add_subparsers(required=True, dest="command")
    train.arguments(commands.add_parser("train", help="Fit all variants or one configured seed"))
    p = commands.add_parser("evaluate", help="Score all saved runs")
    for flag in ("data", "runs", "config", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--split", choices=("validation", "test"), required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--events", action="store_true", help="Include private recording-phase summaries"
    )
    audit = commands.add_parser(
        "audit", help="Check validation replay and compare object accuracy with gaze"
    )
    audit.add_argument("--runs", type=Path, required=True)
    audit.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "audit":
        result = audit_validation(args.runs, json.loads(args.report.read_text()))
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.command == "train":
        return train.train(args)
    torch.set_num_threads(2)
    evaluate_matrix(args)


if __name__ == "__main__":
    main()
