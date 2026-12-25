"""Persistent cross-repository L1 memory hub with provenance quarantine and CRC abstention."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import uuid
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np

from git_advisor.application.trace_memory import (
    ConformalAbstainCalibrator,
    extract_patch_strategy,
    retrieve_l1_memory,
)
from git_advisor.application.witness import (
    QUARANTINED,
    TAG_PASS,
)
from git_advisor.core.index_cache import cache_dir


@runtime_checkable
class EmbedRouter(Protocol):
    """Optional dense embedder protocol; importing this module never imports torch/transformers."""

    def encode(self, text: str) -> np.ndarray:  # pragma: no cover - protocol only
        ...


class MemoryHub:
    """Atomic JSON-backed cross-repo store of certified strategies and anti-precedents."""

    def __init__(self, path: Path | str | None = None, *, alpha: float = 0.15,
                 max_entries: int = 2000):
        if path is None:
            self.path = cache_dir() / "memory_hub.json"
        else:
            candidate = Path(path).expanduser()
            if candidate.suffix.lower() == ".json" or (candidate.exists() and candidate.is_file()):
                self.path = candidate
            else:
                self.path = candidate / "memory_hub.json"
        self.max_entries = max(1, int(max_entries))
        self.calibrator = ConformalAbstainCalibrator(alpha=alpha)
        self._entries: list[dict[str, Any]] = self._load()
        self.embed_router: EmbedRouter | None = None

    @property
    def entries(self) -> list[dict[str, Any]]:
        return list(self._entries)

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        rows = raw.get("entries") if isinstance(raw, dict) else raw
        if not isinstance(rows, list):
            return []
        cleaned: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in rows:
            if not isinstance(row, dict):
                continue
            provenance = str(row.get("provenance") or "")
            if provenance in QUARANTINED:
                continue
            key = str(row.get("key") or row.get("verification_id") or "")
            if key and key in seen:
                continue
            if key:
                seen.add(key)
            cleaned.append(dict(row))
        return cleaned[-self.max_entries:]

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema": "memory-hub-v1", "entries": self._entries}
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    @staticmethod
    def _record_key(record: Mapping[str, Any]) -> str:
        existing = record.get("key") or record.get("verification_id") or record.get("id")
        if existing:
            return str(existing)
        body = "|".join(str(record.get(field) or "") for field in ("repo", "kind", "intent", "fail_sig", "strategy_abs"))
        return sha256(body.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def _normalise(cls, record: Mapping[str, Any]) -> dict[str, Any] | None:
        provenance = str(record.get("provenance") or TAG_PASS)
        if provenance in QUARANTINED:
            return None
        item = dict(record)
        item["key"] = cls._record_key(item)
        item["provenance"] = provenance
        item["verdict"] = str(item.get("verdict") or "CERTIFIED_SAFE")
        item["kind"] = str(item.get("kind") or "")
        item["intent"] = str(item.get("intent") or "")
        item["fail_sig"] = str(item.get("fail_sig") or "")
        item.setdefault("recorded_at", datetime.now(timezone.utc).isoformat())
        strategy = str(item.get("strategy_abs") or "")
        if not strategy and item.get("applied_edits"):
            strategy = extract_patch_strategy(item.get("applied_edits") or (), kind=item["kind"], intent=item["intent"])
        item["strategy_abs"] = strategy
        if item.get("repair_converged"):
            return None
        return item

    def add(self, record: Mapping[str, Any], *, save: bool = True) -> bool:
        """Store a verified strategy/anti-precedent; quarantined repair records are rejected."""
        if not isinstance(record, Mapping):
            return False
        item = self._normalise(record)
        if item is None:
            return False
        self._entries = [row for row in self._entries if row.get("key") != item["key"]]
        self._entries.append(item)
        if len(self._entries) > self.max_entries:
            self._entries = self._entries[-self.max_entries:]
        if save:
            self._save()
        return True

    def add_verified(self, record: Mapping[str, Any], *, save: bool = True) -> bool:
        return self.add(record, save=save)

    def ingest(self, record: Mapping[str, Any], *, save: bool = True) -> bool:
        return self.add(record, save=save)

    def ingest_verification(self, verification: Mapping[str, Any], *, repo: str = "",
                            save: bool = True) -> bool:
        """Convert a verification report into a hub entry and persist it when provenance is clean."""
        if not isinstance(verification, Mapping):
            return False
        memory = verification.get("l1_memory_entry") if isinstance(verification.get("l1_memory_entry"), Mapping) else {}
        cand_tests = verification.get("candidate_tests") if isinstance(verification.get("candidate_tests"), Mapping) else {}
        record = {
            "key": verification.get("verification_id") or verification.get("packet_sha256"),
            "repo": repo,
            "verdict": verification.get("verdict"),
            "provenance": verification.get("provenance") or TAG_PASS,
            "kind": verification.get("kind") or "",
            "intent": verification.get("intent") or "",
            "fail_sig": memory.get("fail_sig") or cand_tests.get("fail_sig") or verification.get("fail_sig") or "",
            "strategy_abs": memory.get("strategy_abs") or "",
            "applied_edits": verification.get("applied_edits") or [],
        }
        return self.add(record, save=save)

    def retrieve(self, *, fail_sig: str = "", query_text: str = "", intent: str = "",
                 query: str = "", kind: str = "", limit: int = 3,
                 calibrator: ConformalAbstainCalibrator | None = None,
                 include_quarantined: bool = False) -> dict[str, Any]:
        """Retrieve CRC-gated cross-repo strategies for a failure/intent via shared L1 logic."""
        if include_quarantined and self.path.is_file():
            # Load quarantined rows only when explicitly requested; stored hub files normally omit them.
            records = list(self._entries)
        else:
            records = [row for row in self._entries if str(row.get("provenance") or "") not in QUARANTINED]
        text = query_text or intent or query
        result = retrieve_l1_memory(
            records,
            fail_sig=fail_sig,
            query_text=text,
            kind=kind,
            calibrator=calibrator or self.calibrator,
            limit=limit,
            include_quarantined=include_quarantined,
        )
        result["source"] = "memory_hub"
        result["path"] = str(self.path)
        return result

    def clear(self, *, save: bool = True) -> None:
        self._entries = []
        if save:
            self._save()
