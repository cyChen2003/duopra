"""Packed session records and frozen-capture bookkeeping.

A session row carries everything the native runtime needs to replay one
conversation: the gold unit-level trace (`record_json`) and the user audio
(`assets`, a list of FLAC blobs keyed by role). Captures are stored one file per
session so that a repository can ship a handful of them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

SESSION_FIELDS = (
    "id",
    "split",
    "language",
    "source_role",
    "difficulty",
    "decision",
    "scenario",
    "units",
    "raw_tokens",
    "length_cost",
    "record_sha256",
    "record_json",
    "assets",
)


def read_sessions(path: str | Path) -> list[dict]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    rows = table.to_pylist()
    for row in rows:
        missing = [
            field
            for field in ("id", "split", "language", "record_json", "assets")
            if field not in row
        ]
        if missing:
            raise ValueError(f"session row is missing {missing}")
        row.setdefault("length_cost", None)
    return rows


def record_of(row: dict) -> dict:
    return json.loads(row["record_json"])


def user_stream(row: dict) -> dict:
    for asset in row["assets"]:
        if asset.get("id") == "user_stream":
            return asset
    raise KeyError(f"session {row['id']} has no user_stream asset")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: str | Path, value: dict) -> Path:
    """Write a JSON document atomically with fsync."""
    import os
    import tempfile

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    ).encode("utf-8")
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, suffix=".partial", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination


def write_capture_index(root: str | Path, entries: dict) -> Path:
    return write_json_atomic(Path(root) / "index.json", entries)


def read_capture_index(root: str | Path) -> dict:
    path = Path(root) / "index.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"no capture index at {path}; run scripts/prepare_captures.py"
        )
    return json.loads(path.read_text())


def load_capture(root: str | Path, entry: dict):
    """Load one compacted capture and verify its checksum."""
    import torch

    path = Path(root) / entry["file"]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(f"capture checksum mismatch: {path}")
    import io

    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
