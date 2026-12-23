"""Plan a separate development split from reviewed hand counts, keeping test untouched."""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from .prepare import cohort
from .reviews import reviews


def validation_people(records, labels):
    people = sorted({p.casefold() for _, p, s in records if s != "test"})
    counts = {p: Counter() for p in people}
    for key, person, group in records:
        if group != "test":
            counts[person.casefold()][labels[key]["receiving_hand"]] += 1
    total = sum(counts.values(), Counter())
    options = []
    for group in combinations(people, 3):
        val = sum((counts[p] for p in group), Counter())
        if not all(0 < val[h] < total[h] for h in ("left", "right")):
            continue
        if sum(counts[p]["left"] > 0 for p in group) < 2:
            continue
        # Approximate the development side distribution while holding out three wearers.
        error = sum(abs(22 * val[h] - 3 * total[h]) for h in ("left", "right"))
        options.append((error, group))
    if not options:
        raise ValueError("No development partition with adequate hand support")
    return min(options)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Private list of validation indices")
    args = parser.parse_args()
    records = cohort(args.root)
    lookup = reviews(args.root)
    group = validation_people(records, lookup)
    counts = {"train": Counter(), "validation": Counter()}
    for key, person, split in records:
        if split != "test":
            part = "validation" if person.casefold() in group else "train"
            counts[part][lookup[key]["receiving_hand"]] += 1
    print(json.dumps(counts))
    people = sorted({p.casefold() for _, p, s in records if s != "test"})
    payload = json.dumps([people.index(p) for p in group])
    if args.output:
        with args.output.open("x") as stream:
            stream.write(payload)


if __name__ == "__main__":
    main()
