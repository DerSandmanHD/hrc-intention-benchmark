"""Recount recording supervision independently from the review CSV, without disclosing keys."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from ..protocol import OBJECT_IDS, SPLITS


def review_summary(root):
    from .prepare import cohort

    base = root / "Data_collection"
    with (base / "manual_timestamp_review.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    lookup = {r["sequence_id"]: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate review keys")
    counts = {split: Counter() for split in SPLITS}
    for key, _, split in cohort(root):
        stats = counts[split]
        stats["recordings"] += 1
        if key not in lookup:
            stats["missing_review"] += 1
            continue
        row = lookup[key]
        hand = row["receiving_hand"].strip().lower()
        marker = row["target_object_id"].strip()
        certain = row["annotation_confidence"].strip().lower() == "certain"
        stats["certain"] += int(certain)
        stats[hand if hand in ("left", "right") else "unknown_hand"] += 1
        if marker in {str(n) for n in OBJECT_IDS}:
            stats["known_object"] += 1
            stats["target_" + marker] += 1
        else:
            stats["unknown_object"] += 1
        report = base / "master_datasets" / f"{key}_master_report.json"
        if report.exists():
            meta = json.loads(report.read_text())
            stats["reports_present"] += 1
            if (
                str(meta.get("target_object_id")) != marker
                or meta.get("receiving_hand") != hand
                or (meta.get("annotation_confidence") == "certain") != certain
            ):
                stats["review_report_mismatch"] += 1
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    stats = review_summary(p.parse_args().root)
    print(json.dumps(stats, indent=2))
    if any(c["review_report_mismatch"] or c["missing_review"] for c in stats.values()):
        raise SystemExit("Check review sources before extracting this cohort")
