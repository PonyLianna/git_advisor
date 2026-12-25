"""Boundary normalization: paths, text tokens, and credential redaction."""

from __future__ import annotations

import re
import unicodedata
from pathlib import PurePosixPath


_SECRET_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----", re.DOTALL),
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{10,}"),
)
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
_STOPWORDS = frozenset(
    "a an and are as at be been but by can for from has have how in is it of on or our "
    "so that the their then they this to use was we were what when where which will with "
    "you your add adding change changes implement include introduce make new update updated".split()
)
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD_RE_32 = re.compile(r"[^\W_]{2,32}")


class PathNormalizer:
    """Canonical repository-relative POSIX paths without leading ./ or backslashes."""

    @staticmethod
    def normalize(value: str, *, allow_dot: bool = True) -> str:
        if not isinstance(value, str):
            raise ValueError("Path must be a string.")
        cleaned = value.strip().replace("\\", "/")
        if "\x00" in cleaned:
            raise ValueError("Path must not contain NUL bytes.")
        cleaned = re.sub(r"/{2,}", "/", cleaned).strip("/")
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        cleaned = cleaned.rstrip("/")
        if cleaned in {"", "."}:
            if not allow_dot:
                raise ValueError("A concrete path is required.")
            return "."
        normalized = str(PurePosixPath(cleaned))
        if normalized == ".." or normalized.startswith("../") or "/../" in normalized:
            raise ValueError("Use repository-relative paths without '..' components.")
        return normalized

    @classmethod
    def under(cls, path: str, parent: str) -> bool:
        candidate, root = cls.normalize(path), cls.normalize(parent)
        return root == "." or candidate == root or candidate.startswith(root + "/")

    @classmethod
    def relative(cls, value: str) -> str:
        return cls.normalize(value, allow_dot=False)


class TextNormalizer:
    """Deterministic tokenization shared by grounding, ranking, and audit rules."""

    @staticmethod
    def strip_latin_diacritics(text: str) -> str:
        if text.isascii():
            return text
        out: list[str] = []
        for char in text:
            code = ord(char)
            if 0x7F < code < 0x250:
                decomposed = unicodedata.normalize("NFKD", char)
                out.append("".join(item for item in decomposed if unicodedata.category(item) != "Mn"))
            else:
                out.append(char)
        return "".join(out)

    @classmethod
    def split_identifiers(cls, text: str) -> str:
        return _CAMEL_RE.sub(" ", cls.strip_latin_diacritics(text)).lower()

    @classmethod
    def words(cls, text: str, *, limit: int = 32) -> list[str]:
        split = cls.split_identifiers(text)
        tokens = _WORD_RE_32.findall(split) if limit == 32 else re.findall(rf"[^\W_]{{2,{limit}}}", split)
        return [word for word in tokens if word not in _STOPWORDS]


class SecretRedactor:
    """Single redaction boundary for all outbound snippets, reports, and errors."""

    PLACEHOLDER = "[REDACTED]"
    PRIVATE_KEY_PLACEHOLDER = "[REDACTED PRIVATE KEY]"

    @classmethod
    def redact(cls, text: str) -> str:
        if not text:
            return text
        cleaned = _SECRET_PATTERNS[0].sub(cls.PRIVATE_KEY_PLACEHOLDER, text)
        for pattern in _SECRET_PATTERNS[1:]:
            cleaned = pattern.sub(cls.PLACEHOLDER, cleaned)
        return _BEARER_RE.sub(f"Bearer {cls.PLACEHOLDER}", cleaned)


def required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Enter {label}.")
    return value.strip()


def text_list(value: object, description: str) -> list[str]:
    if not isinstance(value, list) or not 1 <= len(value) <= 12:
        raise ValueError(f"Enter 1 to 12 {description}.")
    return [required_text(item, description) for item in value]

def repo_path(path: str) -> str:
    return path.replace("\\", "/").strip("/") or "."


words = TextNormalizer.words
