"""Integration tests: SQLAlchemy UnitOfWork transactions, rollback, and read-only mode."""

from pathlib import Path
import tempfile
import unittest

from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from git_advisor.infrastructure.db.models import SnapshotORM
from git_advisor.infrastructure.db.uow import SqlAlchemyUoW
from git_advisor.infrastructure.extractors.registry import ExtractorRegistry


class StorageIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "index.sqlite"

    def tearDown(self):
        self.tmp.cleanup()

    def _snapshot(self, position: int, sha: str) -> SnapshotORM:
        return SnapshotORM(position=position, sha=sha, commit_record="{}", changes="[]",
                           graph='{"nodes":[],"edges":[],"diagnostics":[]}', lineages="{}", vector="[0]")

    def test_commit_and_rollback(self):
        with SqlAlchemyUoW(self.db) as uow:
            uow.session.add(self._snapshot(0, "a" * 40))
            uow.commit()
        with SqlAlchemyUoW(self.db) as uow:
            uow.session.add(self._snapshot(1, "b" * 40))
            uow.rollback()
        with SqlAlchemyUoW(self.db, read_only=True) as uow:
            self.assertEqual([row["sha"] for row in uow.snapshots.rows()], ["a" * 40])
            self.assertEqual(uow.snapshots.find(None)["sha"], "a" * 40)

    def test_read_only_connection_rejects_writes(self):
        with SqlAlchemyUoW(self.db) as uow:
            uow.session.add(self._snapshot(0, "a" * 40))
            uow.commit()
        with SqlAlchemyUoW(self.db, read_only=True) as uow:
            raw = uow.connection
            with self.assertRaises(Exception):
                raw.execute("INSERT INTO git_advisor_snapshots VALUES (9, 'zzz', '{}', '[]', '{}', '{}', '[]')")


class ExtractorRegistryTests(unittest.TestCase):
    def test_registering_mock_extractor_needs_no_indexing_service_change(self):
        class MockExtractor:
            language = "mock"

            def supports(self, path):
                return path.endswith(".mock")

            def extract(self, source):
                return {"language": "mock", "symbols": [source["path"]]}

        registry = ExtractorRegistry()
        registry.register(MockExtractor())
        self.assertIn("mock", registry.languages())
        found = registry.for_path("src/widget.mock")
        self.assertIsNotNone(found)
        self.assertEqual(found.extract({"path": "src/widget.mock"}), {"language": "mock", "symbols": ["src/widget.mock"]})
        self.assertEqual(registry.extract("src/a.py", {"path": "src/a.py"})["language"], "python")


if __name__ == "__main__":
    unittest.main()
