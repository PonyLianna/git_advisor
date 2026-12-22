from contextlib import closing
import email.message
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock
import urllib.error

from git_advisor.application.advise import advise
from git_advisor.core.git import Repository
from git_advisor.core.index import Index, write_index
from git_advisor.core.issues import (
    all_issues,
    fetch_github_issues,
    import_github_issues,
    import_issues_jsonl,
    issue_count,
    link_issues,
    normalize_issue,
    search_issues,
)


def _git(repo: Path, *args: str, env: dict | None = None) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                   env=env)


class IssueImportAndSearchTests(unittest.TestCase):
    def test_import_jsonl_redacts_truncates_and_skips_invalid(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            database = root / "issues.sqlite"
            jsonl = root / "issues.jsonl"
            records = [
                {"id": "issue-1", "title": "Billing crash", "body": "Token ghp_abcdefghijklmnopqrstuvwxyz123456 and password=hunter2\nSee `src/app/billing.py` `compute_tax`",
                 "labels": [{"name": "bug"}], "state": "open", "created_at": "2024-01-01T00:00:00Z",
                 "files": ["src/app/tax.py"]},
                {"id": 42, "title": "PR adds retry", "body": "PR body " + "x" * 9000,
                 "pull_request": {"url": "https://api.github.com/repos/o/r/pulls/42"},
                 "number": 42, "repo": "o/r", "created_at": "2024-01-02T00:00:00Z"},
                {"id": "empty", "title": "", "body": ""},
            ]
            jsonl.write_text("\n".join(json.dumps(item) for item in records) + "\nnot json\n", encoding="utf-8")
            result = import_issues_jsonl(database, jsonl)
            self.assertEqual(result["imported"], 2)
            self.assertEqual(result["skipped"], 2)
            self.assertEqual(result["issues_count"], 2)
            self.assertEqual(issue_count(database), 2)
            stored = {item["id"]: item for item in all_issues(database)}
            first = stored["issue-1"]
            self.assertNotIn("ghp_abcdefghijklmnopqrstuvwxyz123456", first["body"])
            self.assertNotIn("hunter2", first["body"])
            self.assertIn("[REDACTED]", first["body"])
            self.assertIn("src/app/billing.py", first["files"])
            self.assertIn("src/app/tax.py", first["files"])
            self.assertIn("compute_tax", first["symbols"])
            self.assertEqual(first["labels"], ["bug"])
            second = stored["42"]
            self.assertEqual(second["kind"], "pull_request")
            self.assertLessEqual(len(second["body"]), 8000)

    def test_search_and_causal_filtering(self):
        with TemporaryDirectory() as tmp:
            database = Path(tmp) / "issues.sqlite"
            jsonl = Path(tmp) / "issues.jsonl"
            records = [
                {"id": "old", "title": "Billing crash", "body": "`src/app/billing.py` `compute_tax` broke",
                 "created_at": "2024-01-01T00:00:00Z", "files": ["src/app/billing.py"]},
                {"id": "future", "title": "Billing future crash", "body": "`src/app/billing.py` broke later",
                 "created_at": "2024-03-01T00:00:00Z", "files": ["src/app/billing.py"]},
                {"id": "undated", "title": "Billing undated", "body": "`src/app/billing.py`"},
            ]
            jsonl.write_text("\n".join(json.dumps(item) for item in records), encoding="utf-8")
            import_issues_jsonl(database, jsonl)
            matches = search_issues(database, "billing", files=["src/app/billing.py"], limit=5)
            self.assertEqual({item["id"] for item in matches}, {"old", "future", "undated"})
            self.assertEqual(matches[0]["linked_files"], ["src/app/billing.py"])
            causal = search_issues(database, "billing", files=["src/app/billing.py"],
                                   before="2024-02-01T00:00:00Z", limit=5)
            self.assertEqual({item["id"] for item in causal}, {"old"})
            linked = link_issues(database, symbols=["compute_tax"], limit=5)
            self.assertEqual([item["id"] for item in linked], ["old"])
            self.assertEqual(linked[0]["linked_symbols"], ["compute_tax"])

    def test_fetch_github_issues_retries_and_handles_prs(self):
        issue_payload = [
            {"id": 1, "number": 1, "title": "Bug", "body": "body", "state": "open",
             "created_at": "2024-01-01T00:00:00Z", "user": {"login": "alice"}, "labels": ["bug"]},
            {"id": 2, "number": 2, "title": "PR", "body": "pr body", "state": "closed",
             "pull_request": {"url": "https://api.github.com/repos/o/r/pulls/2"},
             "created_at": "2024-01-02T00:00:00Z"},
        ]

        class FakeResponse:
            def __init__(self, payload):
                self.payload = payload

            def read(self):
                return json.dumps(self.payload).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        url = "https://api.github.com/repos/o/r/issues?state=all&per_page=100&page=1"
        requests = []

        def fake_urlopen(request, timeout=0):
            requests.append(request)
            if len(requests) == 1:
                headers = email.message.Message()
                headers["Retry-After"] = "0"
                raise urllib.error.HTTPError(url, 429, "rate limited", headers, None)
            return FakeResponse(issue_payload)

        sleep_calls = []
        with mock.patch("git_advisor.core.issues.urllib.request.urlopen", side_effect=fake_urlopen), \
                mock.patch.dict(os.environ, {"GITHUB_TOKEN": "test-token"}):
            issues = fetch_github_issues("o/r", sleep=sleep_calls.append)
        self.assertEqual(len(requests), 2)
        self.assertEqual(sleep_calls, [0.0])
        self.assertEqual(len(issues), 2)
        self.assertEqual({item["kind"] for item in issues}, {"issue", "pull_request"})
        self.assertEqual(requests[0].get_header("Authorization"), "Bearer test-token")
        self.assertEqual(requests[0].get_header("User-agent"), "git-advisor/1.0")

        requests.clear()
        with mock.patch("git_advisor.core.issues.urllib.request.urlopen",
                        return_value=FakeResponse(issue_payload)):
            only_issues = fetch_github_issues("o/r", include_prs=False)
        self.assertEqual([item["id"] for item in only_issues], ["1"])

    def test_import_github_issues_writes_database(self):
        with TemporaryDirectory() as tmp:
            database = Path(tmp) / "issues.sqlite"
            record = {"id": "99", "title": "Fetched issue", "body": "`src/main.py`",
                      "created_at": "2024-01-01T00:00:00Z"}
            with mock.patch("git_advisor.core.issues.fetch_github_issues", return_value=[
                normalize_issue(record, source="github", repo="o/r")]):
                result = import_github_issues(database, "o/r")
            self.assertEqual(result["imported"], 1)
            self.assertEqual(result["issues_count"], 1)


class IssueAdviceIntegrationTests(unittest.TestCase):
    def test_advise_includes_causally_eligible_linked_issues(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo_path = root / "repo"
            repo_path.mkdir()
            _git(repo_path, "init", "-b", "main")
            _git(repo_path, "config", "user.name", "Test")
            _git(repo_path, "config", "user.email", "test@example.com")
            (repo_path / "app").mkdir()
            (repo_path / "app" / "__init__.py").write_text("", encoding="utf-8")
            (repo_path / "app" / "billing.py").write_text(
                "def compute_tax(amount):\n    return amount * 0.2\n", encoding="utf-8")
            _git(repo_path, "add", ".")
            env = os.environ.copy()
            env["GIT_AUTHOR_DATE"] = "2024-01-01T00:00:00Z"
            env["GIT_COMMITTER_DATE"] = "2024-01-01T00:00:00Z"
            _git(repo_path, "commit", "-m", "initial billing", env=env)
            database = root / "index.sqlite"
            write_index(database, Repository(repo_path), "main", None, None, ())
            jsonl = root / "issues.jsonl"
            jsonl.write_text("\n".join(json.dumps(item) for item in [
                {"id": "before", "title": "Billing crash", "body": "Fixes `app/billing.py` in `compute_tax`",
                 "created_at": "2023-12-31T00:00:00Z", "files": ["app/billing.py"]},
                {"id": "after", "title": "Billing future crash", "body": "`app/billing.py` future",
                 "created_at": "2024-02-01T00:00:00Z", "files": ["app/billing.py"]},
            ]), encoding="utf-8")
            import_issues_jsonl(database, jsonl)
            with closing(sqlite3.connect(database)) as connection:
                connection.row_factory = sqlite3.Row
                index = Index(connection)
                result = advise(index, "billing crash", train_ranker=False, top_k=3,
                                include_llm_context=True)
            self.assertEqual(result["issues"]["count"], 1)
            self.assertEqual(result["issues"]["items"][0]["id"], "before")
            self.assertEqual(result["issues"]["items"][0]["linked_files"], ["app/billing.py"])
            self.assertEqual(result["grounding"]["issues"][0]["id"], "before")
            self.assertIn("issues", result["llm_context"])
            self.assertEqual(result["llm_context"]["issues"][0]["id"], "before")

    def test_cli_issues_import_and_api_index_count(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            database = root / "issues.sqlite"
            jsonl = root / "issues.jsonl"
            jsonl.write_text(json.dumps({"id": "1", "title": "CLI issue", "body": "body"}) + "\n",
                             encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-m", "git_advisor", "--db", str(database), "issues-import", str(jsonl)],
                capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1],
                timeout=30, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            output = json.loads(proc.stdout)
            self.assertEqual(output["imported"], 1)
            self.assertEqual(issue_count(database), 1)


if __name__ == "__main__":
    unittest.main()
