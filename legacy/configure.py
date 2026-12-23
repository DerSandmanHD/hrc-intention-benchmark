"""Resolve a historical recipe against the frozen participant descriptor."""

import argparse
import hashlib
import json
from pathlib import Path

DESCRIPTOR_SHA256 = "e51f1e17e4585b10beb1a37e58a10dee4e860929879dcb10fd1a26ff15549084"


def resolve_config(template, descriptor_path, master_dir, seed):
    data = descriptor_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DESCRIPTOR_SHA256:
        raise ValueError("The participant descriptor differs from the frozen thesis split")
    descriptor = json.loads(data)
    config = json.loads(template.read_text())
    master_dir = master_dir.resolve(strict=True)
    manifest_path = master_dir.parent / "dataset_manifest.csv"
    if not master_dir.is_dir() or not manifest_path.is_file():
        raise ValueError("Expected the archived masters and adjacent dataset_manifest.csv")
    expected = "9426c0f15847fc3950d6b491ea363d842cb588072c2ee71e6683df054e6cca60"
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != expected:
        raise ValueError(
            "Expected the locked causal dataset_manifest.csv. A review inventory cannot drive legacy training."
        )
    config["data"]["dataset_contract"]["expected_source_content_fingerprint"] = descriptor[
        "source_content_fingerprint"
    ]
    config["data"]["master_dir"] = str(master_dir)
    config["data"]["manifest_filter"]["path"] = str(manifest_path)
    for split in ("validation", "test"):
        config["data"][f"{split}_participants"] = descriptor["split_participants"][split]
    config["training"]["seed"] = seed
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("fixed-1s", "terminal"), required=True)
    parser.add_argument("--descriptor", type=Path, required=True)
    parser.add_argument("--master-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    template = Path(__file__).parent / "configs" / f"{args.model}.json"
    try:
        config = resolve_config(template, args.descriptor, args.master_dir, args.seed)
        with args.output.open("x") as stream:
            json.dump(config, stream, indent=2)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
