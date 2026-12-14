"""Check which supervision the separate 50-recording adaptation set actually provides."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("Data_collection/object_marker_free_v1"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    def rows(name):
        with (args.root / name).open(newline="") as stream:
            records = list(csv.DictReader(stream))
        indexed = {r["sequence_id"]: r for r in records}
        if len(records) != len(indexed):
            raise ValueError(f"Duplicate recording in {name}")
        return indexed

    paths = [
        "adaptation_protocol.json",
        "manual_timestamp_review.csv",
        "dataset_manifest.csv",
        "ondevice_cluster_v1/batch_summary.csv",
    ]
    split = json.loads((args.root / paths[0]).read_text())["sequence_split"]
    review, raw, tracking = (rows(name) for name in paths[1:])
    ids = [name for names in split.values() for name in names]
    if (
        len(set(ids)) != len(ids)
        or set(ids) != set(raw)
        or set(ids) != set(review)
        or set(ids) != set(tracking)
    ):
        raise ValueError("Recording inventories disagree")
    counts = {}
    for key, names in split.items():
        stats = Counter()
        for name in names:
            r = review[name]
            stats.update(
                recordings=1,
                declared_no_object_markers=int(r["object_markers_present"].lower() == "false"),
                target_id=int(bool(r["target_object_id"].strip())),
                target_label=int(bool(r["target_object_label"].strip())),
                annotated_hand=int(r["receiving_hand"] in ("left", "right")),
                complete_tracking=int(tracking[name]["complete"].lower() == "true"),
            )
        counts[key] = dict(stats)
    result = {
        "recordings": len(ids),
        "participants": len({raw[k]["participant"] for k in ids}),
        "splits": counts,
        "source_sha256": {
            k: hashlib.sha256((args.root / k).read_bytes()).hexdigest() for k in paths
        },
    }
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
