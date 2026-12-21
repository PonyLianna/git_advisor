"""Deterministic JSON artifact writer shared by CLI/MCP/API (no predictor coupling)."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path


def record_bytes(record: dict) -> bytes:
    return (json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def write_record(destination: Path, record: dict) -> dict:
    data = record_bytes(record)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as output:
        output.write(data)
    return {"file": str(destination.resolve()), "sha256": sha256(data).hexdigest()}
