"""Shared CLI helpers: argument types, embedding output, and LLM review plumbing."""

import argparse
from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

from git_advisor.core.graph import embed
from git_advisor.core.index import Index


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number

def vector(index: Index, row: sqlite3.Row, scope: str | None, hops: int) -> list[int]:
    return embed(index.graph(row, scope, hops)) if scope else json.loads(row["vector"])

def save_embedding_result(args: argparse.Namespace, result: dict) -> dict:
    if args.output is None:
        return result
    if args.output.resolve() == args.db.resolve():
        raise ValueError("Save the embedding to a path separate from the SQLite index.")
    save_space(args.output, result)
    return {"file": str(args.output.resolve()), "encoder": result["encoder"],
            "structure_encoder": result.get("structure", {}).get("encoder")}


def save_space(destination: Path, space: dict) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        temporary.write_text(json.dumps(space, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def review_index(database: Path):
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("BEGIN")
        yield Index(connection)

