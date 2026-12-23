"""Verify the processed inputs against the thesis artifact lock before using a new extraction."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from ..data import digest
from ..protocol import CACHE, TAG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lock-dir", type=Path, required=True)
    parser.add_argument(
        "--descriptor-sha256",
        default="e51f1e17e4585b10beb1a37e58a10dee4e860929879dcb10fd1a26ff15549084",
        help="Digest of the frozen dataset descriptor from the checkout",
    )
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    lock = a.lock_dir / "processed_artifacts.lock.json"
    lock_sha = digest(lock)
    if (
        lock_sha != "30cc0323d3cf2465ad508792a4636245a8fd2a6e3b727c4d11cfc87d651c1a00"
        or lock_sha != (a.lock_dir / "processed_artifacts.lock.sha256").read_text().split()[0]
    ):
        raise ValueError("Artifact lock digest mismatch")
    data = json.loads(lock.read_text())
    if data["dataset_tag"] != TAG:
        raise ValueError("Wrong dataset")
    refs = {r["path"]: r["sha256"] for r in data["files"]}
    counts = Counter()

    def check(file, group):
        key = str(file.relative_to(a.root))
        if digest(file) != refs[key]:
            raise ValueError(f"{group} differs from the frozen source: {file.name}")
        counts[group] += 1

    check(a.root / "Data_collection/manual_timestamp_review.csv", "manual_reviews")
    check(a.root / "Data_collection/dataset_manifest.csv", "legacy_manifest")
    descriptor = a.root / "Training/datasets" / f"{TAG}.json"
    if digest(descriptor) != a.descriptor_sha256:
        raise ValueError("Split descriptor digest mismatch")
    cohort = a.root / "Training/reports" / TAG / "sampling_window_audit_v1/sampling_by_sequence.csv"
    check(cohort, "sampling_audit")
    with cohort.open(newline="") as stream:
        ids = [r["sequence_id"] for r in csv.DictReader(stream)]
    if len(set(ids)) != 214 or len(ids) != 214:
        raise ValueError("Unexpected original cohort")
    for recording in ids:
        base = a.root / "Data_collection"
        check(base / "master_datasets" / f"{recording}_master.csv", "masters")
        report = base / "master_datasets" / f"{recording}_master_report.json"
        check(report, "master_reports")
        check(base / "visual_embeddings" / TAG / CACHE / f"{recording}.npz", "clip_caches")
        marker = json.loads(report.read_text())["source_artifacts"]["calibrated_markers"]
        path = Path(marker["path"]).parts
        rel = Path(*path[path.index("Data_collection") :])
        actual = digest(a.root / rel)
        if actual != marker["sha256"] or (str(rel) in refs and actual != refs[str(rel)]):
            raise ValueError(f"Marker source mismatch: {rel.name}")
        counts["markers_verified_by_report"] += 1
        counts["markers_also_in_lock"] += int(str(rel) in refs)
    with a.output.open("x") as f:
        json.dump(
            {
                "lock_sha256": lock_sha,
                "descriptor_sha256": a.descriptor_sha256,
                "recordings": len(ids),
                "verified": dict(counts),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
