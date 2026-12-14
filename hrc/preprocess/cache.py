"""Load, validate, project, and causally align frozen visual embeddings."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

VISUAL_ALIGNMENT_VERSION = "vrs_rgb_device_time_v2"
VISUAL_TIME_BASIS = "project_aria_device_time_capture_timestamp_ns"


def canonical_json_hash(value: dict) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


VISUAL_CACHE_SCHEMA_VERSION = 2


def sequence_fingerprint(sequence_ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(sequence_ids)).encode("utf-8")).hexdigest()


def load_cache(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "timestamps_ns",
            "rgb_frame_indices",
            "embeddings",
            "metadata_json",
        }
        missing = sorted(required - set(archive.files))
        if missing:
            raise ValueError(f"Visual cache {path} is missing arrays: {', '.join(missing)}")
        timestamps_ns = archive["timestamps_ns"].astype(np.int64, copy=False)
        frame_indices = archive["rgb_frame_indices"].astype(np.int64, copy=False)
        embeddings = archive["embeddings"].astype(np.float32, copy=False)
        metadata_value = archive["metadata_json"]
        metadata = json.loads(str(metadata_value.item()))
    if timestamps_ns.ndim != 1:
        raise ValueError(f"Visual cache timestamps must be one-dimensional: {path}")
    if embeddings.ndim != 2 or len(embeddings) != len(timestamps_ns):
        raise ValueError(f"Visual cache embeddings/timestamps do not align: {path}")
    if frame_indices.ndim != 1 or len(frame_indices) != len(timestamps_ns):
        raise ValueError(f"Visual cache frame indices do not align: {path}")
    if not len(timestamps_ns):
        raise ValueError(f"Visual cache is empty: {path}")
    if np.any(np.diff(timestamps_ns) <= 0):
        raise ValueError(f"Visual cache timestamps are not strictly increasing: {path}")
    if np.any(np.diff(frame_indices) <= 0) or np.any(frame_indices < 0):
        raise ValueError(f"Visual cache frame indices are invalid: {path}")
    if not np.isfinite(embeddings).all():
        raise ValueError(f"Visual cache contains non-finite embeddings: {path}")
    if int(metadata.get("schema_version", -1)) != VISUAL_CACHE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported visual cache schema in {path}")
    if metadata.get("alignment_version") != VISUAL_ALIGNMENT_VERSION:
        raise ValueError(f"Unsupported visual alignment version in {path}")
    if metadata.get("time_basis") != VISUAL_TIME_BASIS:
        raise ValueError(f"Unsupported visual timestamp basis in {path}")
    alignment = metadata.get("alignment")
    if not isinstance(alignment, dict):
        raise TypeError(f"Visual cache alignment metadata is missing in {path}")
    if metadata.get("alignment_fingerprint") != canonical_json_hash(alignment):
        raise ValueError(f"Visual cache alignment fingerprint mismatch in {path}")
    source_files = metadata.get("source_files")
    if not isinstance(source_files, dict) or not {"master", "vrs"}.issubset(source_files):
        raise ValueError(f"Visual cache source identities are incomplete in {path}")
    return timestamps_ns, embeddings, metadata


def causal_align(
    source_timestamps_ns: np.ndarray,
    source_values: np.ndarray,
    target_timestamps_ns: np.ndarray,
    *,
    max_age_seconds: float,
) -> tuple[np.ndarray, dict]:
    """Align the most recent source sample without ever looking into the future."""
    if max_age_seconds <= 0:
        raise ValueError("max_age_seconds must be greater than zero")
    indices = (
        np.searchsorted(
            source_timestamps_ns,
            target_timestamps_ns,
            side="right",
        )
        - 1
    )
    safe_indices = np.maximum(indices, 0)
    ages_ns = target_timestamps_ns - source_timestamps_ns[safe_indices]
    valid = (indices >= 0) & (ages_ns >= 0) & (ages_ns <= int(max_age_seconds * 1e9))
    aligned = np.full(
        (len(target_timestamps_ns), source_values.shape[1]),
        np.nan,
        dtype=np.float32,
    )
    aligned[valid] = source_values[safe_indices[valid]]
    valid_ages_ms = ages_ns[valid].astype(np.float64) / 1e6
    return aligned, {
        "target_rows": len(target_timestamps_ns),
        "valid_rows": int(valid.sum()),
        "missing_rows": int((~valid).sum()),
        "coverage": float(valid.mean()) if len(valid) else 0.0,
        "mean_age_ms": (float(valid_ages_ms.mean()) if len(valid_ages_ms) else None),
        "max_age_ms": (float(valid_ages_ms.max()) if len(valid_ages_ms) else None),
        "future_matches": int((ages_ns[indices >= 0] < 0).sum()),
    }
