"""Freeze development evidence without accessing recording archives. Score an approved lock once."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from .benchmark import audit_validation, evaluate_matrix
from .data import digest
from .model import VARIANTS
from .train import recipe

ROOT = Path(__file__).resolve().parents[1]
PILOT = "8cdd9ad7677915d92e29e3e8269906c019201e28d20f293ae720a41888d077da"
SPLIT = "bd27b53195cee6eab18c0b45623047a91ef964fe2b6215d34d428c5bdf4921b0"
RECIPES = ("benchmark", "pose_additional", "instance_additional", "signal_ablation")


def read(path):
    return json.loads(path.read_text())


def verify_group(work, group):
    primary = group == "benchmark"
    base = work if primary else work / "ablations"
    runs = base / ("runs" if primary else group)
    replay = base / ("validation-report" if primary else group + "-validation") / "report.json"
    report = read(replay)
    config = recipe(ROOT / "configs" / (group + ".json"))
    if (
        report["config"] != config
        or report["manifest_sha256"] != PILOT
        or report["synthetic"]
        or report["smoke"]
        or not report["sensitivity"]
        or report["training"]["train_windows"] != 48049
        or report["training"]["validation_windows"] != 9061
    ):
        raise ValueError(f"Unexpected protocol for {group}")
    audit_validation(runs, report)
    entries = []
    for path in sorted(runs.rglob("best.pt")):
        fit = read(path.with_name("metrics.json"))
        c = fit["config"]
        selected = fit["selected"]
        ck = torch.load(path, weights_only=True, map_location="cpu")
        if (
            c != ck["config"]
            or selected["epoch"] != ck["epoch"]
            or c["validation_people"] != read(work / "validation.json")
            or selected["hand_support"] != [471, 898]
            or selected["windows"] != 9061
            or c["synthetic"]
            or c["smoke"]
            or c["source"] != "frozen"
            or any(c[key] != value for key, value in report["training"].items())
        ):
            raise ValueError(f"Checkpoint protocol mismatch: {path.name}")
        if c["pose_weight"] and not all(item["auxiliary_windows"] > 0 for item in fit["history"]):
            raise ValueError("Missing supervision in a pose control")
        entries.append(
            dict(
                model=c["variant"],
                weight=c["pose_weight"],
                seed=c["seed"],
                epoch=ck["epoch"],
                file=str(path.relative_to(work)),
                sha256=digest(path),
                metrics_sha256=digest(path.with_name("metrics.json")),
            )
        )
    if len(entries) != sum(map(len, report["runs"].values())):
        raise ValueError("Checkpoint inventory differs from report")
    return dict(
        validation_sha256=digest(replay),
        config=config,
        training=report["training"],
        checkpoints=entries,
    )


def freeze(work):
    if digest(work / "validation.json") != SPLIT:
        raise ValueError("Expected the two-sided development assignment")
    groups = {name: verify_group(work, name) for name in RECIPES}
    primary = groups["benchmark"]
    config = primary["config"]
    if (
        config["variants"] != list(VARIANTS)
        or config["seeds"] != [42, 43, 44]
        or config["pose_weights"] != [0]
        or config["epochs"] != 20
        or config["object_scope"] != "fetch"
        or config["max_training_windows"] is not None
        or len(primary["checkpoints"]) != 21
    ):
        raise ValueError("Invalid primary matrix")
    keys = set()
    for item in groups.values():
        if item["training"] != primary["training"] or any(
            item["config"][k] != v
            for k, v in config.items()
            if k not in ("variants", "pose_weights")
        ):
            raise ValueError("Development matrices use different conditions")
        keys.update((c["model"], c["weight"], c["seed"]) for c in item["checkpoints"])
    if len(keys) != 48:
        raise ValueError("Require 21 primary fits and 27 distinct development fits")
    sources = {}
    for directory in (work, work / "ablations"):
        for line in (directory / "sources.sha256").read_text().splitlines():
            sha, name = line.split(maxsplit=1)
            if digest(directory / "code" / name) != sha:
                raise ValueError(f"Changed training source: {name}")
        sources[str(directory.relative_to(work))] = dict(
            revision=(directory / "revision.txt").read_text().strip(),
            files_sha256=digest(directory / "sources.sha256"),
        )
    files = [
        *sorted((ROOT / "hrc").glob("*.py")),
        ROOT / "FINAL_PROTOCOL.md",
        ROOT / "requirements-paper.txt",
    ]
    return dict(
        schema=1,
        split=[165, 26, 23],
        assignment_sha256=SPLIT,
        manifest_sha256=PILOT,
        sources=sources,
        protocol={str(p.relative_to(ROOT)): digest(p) for p in files},
        groups=groups,
    )


def authorize(work, lock, expected):
    if not expected or digest(lock) != expected:
        raise ValueError("Lock digest does not match approval")
    if read(lock) != freeze(work):
        raise ValueError("Frozen plan, inputs or checkpoint inventory changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "verify", "test"])
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--approved-sha256")
    parser.add_argument("--data", type=Path)
    a = parser.parse_args()
    if a.command == "freeze":
        plan = freeze(a.work)
        with a.lock.open("x") as f:
            json.dump(plan, f, sort_keys=True, indent=2, allow_nan=False)
        print(digest(a.lock))
        return
    if a.command == "verify":
        authorize(a.work, a.lock, digest(a.lock))
        print("Verified development evidence", digest(a.lock))
        return
    authorize(a.work, a.lock, a.approved_sha256)
    if a.data is None:
        parser.error("Provide the approved input directory")
    if (
        str(torch.__version__) != "2.4.1+cu124"
        or not torch.cuda.is_available()
        or "L40S" not in torch.cuda.get_device_name(0)
    ):
        raise ValueError("Use the locked CUDA environment on L40S")
    if digest(a.data / "manifest.json") != PILOT:
        raise ValueError("Unexpected pilot inputs")
    torch.set_num_threads(2)
    output = a.work / "held-out"
    output.mkdir(exist_ok=False)
    (output / "lock.sha256").write_text(a.approved_sha256 + "\n")
    evaluate_matrix(
        SimpleNamespace(
            config=ROOT / "configs/benchmark.json",
            data=a.data,
            runs=a.work / "runs",
            output=output / "scores",
            split="test",
            device="cuda",
            events=True,
        )
    )


if __name__ == "__main__":
    main()
