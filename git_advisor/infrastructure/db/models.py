"""SQLAlchemy 2.0 ORM models mirroring the on-disk SQLite schema."""

from __future__ import annotations

from sqlalchemy import Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class IndexStateORM(Base):
    __tablename__ = "git_advisor_index"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    settings: Mapped[str] = mapped_column(Text, nullable=False)


class SnapshotORM(Base):
    __tablename__ = "git_advisor_snapshots"
    position: Mapped[int] = mapped_column(Integer, primary_key=True)
    sha: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    commit_record: Mapped[str] = mapped_column(Text, nullable=False)
    changes: Mapped[str] = mapped_column(Text, nullable=False)
    graph: Mapped[str] = mapped_column(Text, nullable=False)
    lineages: Mapped[str] = mapped_column(Text, nullable=False)
    vector: Mapped[str] = mapped_column(Text, nullable=False)


class CompactGraphORM(Base):
    __tablename__ = "compact_graphs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    data: Mapped[bytes] = mapped_column(nullable=False)


class VerificationORM(Base):
    __tablename__ = "git_advisor_verifications"
    verification_id: Mapped[str] = mapped_column(String, primary_key=True)
    base_sha: Mapped[str] = mapped_column(String, nullable=False)
    scope: Mapped[str] = mapped_column(String, nullable=False)
    candidate_id: Mapped[str | None] = mapped_column(String, nullable=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    verdict: Mapped[str] = mapped_column(String, nullable=False)
    recorded_at: Mapped[str] = mapped_column(String, nullable=False)
    record: Mapped[str] = mapped_column(Text, nullable=False)


class OutcomeORM(Base):
    __tablename__ = "git_advisor_outcomes"
    scope: Mapped[str] = mapped_column(String, primary_key=True)
    horizon: Mapped[int] = mapped_column(Integer, primary_key=True)
    position: Mapped[int] = mapped_column(Integer, primary_key=True)
    sha: Mapped[str] = mapped_column(String, nullable=False)
    record: Mapped[str] = mapped_column(Text, nullable=False)


class RankerCacheORM(Base):
    __tablename__ = "git_advisor_ranker_cache"
    cache_key: Mapped[str] = mapped_column(String, primary_key=True)
    payload: Mapped[str] = mapped_column(Text, nullable=False)


class DocumentBlobORM(Base):
    __tablename__ = "git_advisor_document_blobs"
    oid: Mapped[str] = mapped_column(String, primary_key=True)
    body: Mapped[str | None] = mapped_column(Text, nullable=True)


class DocumentPathORM(Base):
    __tablename__ = "git_advisor_document_paths"
    sha: Mapped[str] = mapped_column(String, primary_key=True)
    path: Mapped[str] = mapped_column(String, primary_key=True)
    oid: Mapped[str] = mapped_column(String, nullable=False)


class DocumentScanORM(Base):
    __tablename__ = "git_advisor_document_scans"
    sha: Mapped[str] = mapped_column(String, primary_key=True)

class IssueRecordORM(Base):
    __tablename__ = "git_advisor_issues"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    source: Mapped[str] = mapped_column(String, nullable=False, default="")
    repo: Mapped[str] = mapped_column(String, nullable=False, default="")
    number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    kind: Mapped[str] = mapped_column(String, nullable=False, default="issue")
    title: Mapped[str] = mapped_column(Text, nullable=False, default="")
    body: Mapped[str] = mapped_column(Text, nullable=False, default="")
    state: Mapped[str] = mapped_column(String, nullable=False, default="")
    author: Mapped[str] = mapped_column(String, nullable=False, default="")
    labels: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    created_at: Mapped[str | None] = mapped_column(String, nullable=True)
    updated_at: Mapped[str | None] = mapped_column(String, nullable=True)
    closed_at: Mapped[str | None] = mapped_column(String, nullable=True)
    merged_at: Mapped[str | None] = mapped_column(String, nullable=True)
    url: Mapped[str] = mapped_column(Text, nullable=False, default="")
    files: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    symbols: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    payload: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    imported_at: Mapped[str] = mapped_column(String, nullable=False)

