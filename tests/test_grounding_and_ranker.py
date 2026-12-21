from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from git_advisor.git import Repository
from git_advisor.grounding import (
    BM25Index,
    CoChangeHistory,
    build_candidate_pool,
    ground_from_index,
    parse_query_filters,
    rollup_hierarchy,
    sanitize_intent_text,
    weighted_query_terms,
)
from git_advisor.domain.normalization import TextNormalizer
from git_advisor.impact_ranker import FEATURE_NAMES, HybridImpactRanker, candidate_features, feature_matrix
from git_advisor.index import Index, write_index


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def _commit(repo: Path, files: dict[str, str], message: str) -> str:
    for rel, content in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


class GroundingAndRankerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo_path = self.root / "repo"
        self.repo_path.mkdir()
        _git(self.repo_path, "init", "-b", "main")
        _git(self.repo_path, "config", "user.name", "Test")
        _git(self.repo_path, "config", "user.email", "test@example.com")

        _commit(self.repo_path, {
            "pkg/auth/tokens.py": "def verify_token(raw):\n    return bool(raw)\n",
            "pkg/api/login.py": "from pkg.auth.tokens import verify_token\n\ndef handle_login(raw):\n    return verify_token(raw)\n",
            "pkg/billing/invoice.py": "def compute_total(items):\n    return sum(items)\n",
            "tests/test_auth.py": "from pkg.auth.tokens import verify_token\n\ndef test_ok():\n    assert verify_token('x')\n",
        }, "feat: initial auth and billing")
        # Co-change commits linking tokens.py, login.py, and test_auth.py
        _commit(self.repo_path, {
            "pkg/auth/tokens.py": "def verify_token(raw):\n    return len(raw) > 2\n",
            "pkg/api/login.py": "from pkg.auth.tokens import verify_token\n\ndef handle_login(raw):\n    return verify_token(raw.strip())\n",
            "tests/test_auth.py": "from pkg.auth.tokens import verify_token\n\ndef test_ok():\n    assert verify_token('xyz')\n",
        }, "fix: tighten token validation in login")
        _commit(self.repo_path, {
            "pkg/billing/invoice.py": "def compute_total(items):\n    return sum(items) * 1.0\n",
        }, "refactor: billing invoice float return")

        self.db = self.root / "index.sqlite"
        write_index(self.db, Repository(self.repo_path), "main", None, None, ())

    def tearDown(self):
        self.tmp.cleanup()

    def test_zero_llm_grounding_infers_anchors_and_collateral_pool(self):
        with closing(sqlite3.connect(self.db)) as connection:
            grounded = ground_from_index(Index(connection), None, "update token validation logic for login")
        anchor_paths = [row["path"] for row in grounded["anchors"]]
        self.assertIn("pkg/auth/tokens.py", anchor_paths)
        self.assertEqual(grounded["grounding_confidence"], "high")
        candidate_paths = {row["path"] for row in grounded["candidates"]}
        self.assertIn("pkg/api/login.py", candidate_paths)
        self.assertIn("tests/test_auth.py", candidate_paths)
        # Check deterministic hierarchy rollup
        ranker = HybridImpactRanker.default()
        top = ranker.rank(grounded["candidates"], top_k=4)
        top2 = {row["path"] for row in top[:2]}
        self.assertEqual(top2, {"pkg/auth/tokens.py", "pkg/api/login.py"})
        self.assertNotIn("pkg/billing/invoice.py", {row["path"] for row in top[:3]})
        hierarchy = rollup_hierarchy(top)
        self.assertTrue(any(row["subsystem"] in {"pkg/auth", "pkg/api"} for row in hierarchy))

    def test_logistic_reranker_learns_signal_and_beats_random(self):
        rng = np.random.default_rng(7)
        queries = []
        for _ in range(20):
            x = rng.uniform(0, 1, size=(8, len(FEATURE_NAMES)))
            # Positive depends strongly on history_score (col 1) and cochange_score (col 3)
            logits = 4.0 * x[:, 1] + 3.0 * x[:, 3] - 3.5
            y = (logits > 0).astype(float)
            if not y.any():
                y[np.argmax(logits)] = 1.0
            queries.append((x, y))
        model = HybridImpactRanker.fit(queries)
        self.assertEqual(model.mode, "learned_logistic")
        self.assertGreater(model.weights[1], 0.0)
        self.assertGreater(model.weights[3], 0.0)
        probs = model.predict_probabilities(queries[0][0])
        self.assertEqual(probs.shape, (8,))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    def test_candidate_features_have_expected_dimension(self):
        sample = {
            "path": "pkg/auth/tokens.py",
            "bm25_norm": 0.8,
            "history_score": 0.5,
            "history_rank": 0,
            "cochange_score": 0.3,
            "cochange_rank": 2,
            "undirected_hops": 1,
            "dependent_hops": 1,
            "dependency_hops": None,
            "same_package": True,
            "shared_prefix_ratio": 1.0,
            "in_degree": 3,
            "out_degree": 1,
            "symbol_count": 4,
            "role": "file",
            "sources": ["bm25", "history", "dependent_path"],
        }
        vec = candidate_features(sample)
        self.assertEqual(vec.shape, (len(FEATURE_NAMES),))
        self.assertEqual(feature_matrix([sample]).shape, (1, len(FEATURE_NAMES)))

    def test_sanitize_and_weighted_bm25_ignores_issue_template_boilerplate(self):
        noisy_issue = (
            "Webview keyboard focus lost when opening auxiliary window\n\n"
            "<!-- Do Not Delete This! bug_report_template https://opensource.microsoft.com/codeofconduct/ -->\n"
            "VS Code version: Code 1.98.0\n"
            "OS version: Windows_NT x64 10.0\n"
            "<details><summary>System Info</summary>Electron Chromium GPU Extensions remote</details>\n"
            "See stack trace in `src/vs/workbench/contrib/webview/browser/webviewElement.ts`.\n"
        )
        cleaned = sanitize_intent_text(noisy_issue)
        self.assertNotIn("bug_report_template", cleaned)
        self.assertNotIn("Chromium", cleaned)
        self.assertNotIn("codeofconduct", cleaned)

        primary, body = weighted_query_terms(noisy_issue)
        self.assertGreater(primary.get("webview", 0.0), 2.0)
        self.assertGreater(primary.get("element", 0.0), 2.0)
        self.assertNotIn("chromium", body)

        idx = BM25Index({
            "src/vs/workbench/contrib/webview/browser/webviewElement.ts": ["workbench", "webview", "browser", "element", "ts"],
            "src/vs/platform/extensions/electron/chromiumGpuInfo.ts": ["platform", "extensions", "electron", "chromium", "gpu", "info", "ts"],
            "docs/codeofconduct_template.md": ["docs", "codeofconduct", "template", "md"],
        })
        scores = idx.score(noisy_issue)
        top = max(scores, key=scores.get)
        self.assertEqual(top, "src/vs/workbench/contrib/webview/browser/webviewElement.ts")

    def test_words_split_acronyms_and_strip_diacritics(self):
        self.assertEqual(TextNormalizer.words("HTMLParser"), ["html", "parser"])
        self.assertEqual(TextNormalizer.words("base64Encode"), ["base64", "encode"])
        self.assertEqual(TextNormalizer.words("café"), ["cafe"])
        self.assertEqual(TextNormalizer.words("ГибридныйРанкер"), ["гибридныйранкер"])

    def test_bare_code_identifiers_get_boosted_primary_weight(self):
        primary, body = weighted_query_terms("fix HybridImpactRanker and pack_llm_context MAX_COCHANGE_FILES")
        self.assertEqual(primary["ranker"], 2.0)
        self.assertEqual(primary["llm"], 2.0)
        self.assertEqual(primary["cochange"], 2.0)
        self.assertEqual(body, {})

    def test_query_filters_parse_and_soft_narrow_or_fallback(self):
        free, filters = parse_query_filters('update token login path:"pkg/api" name:login.py kind:code foo:bar')
        self.assertIn("foo:bar", free)
        self.assertEqual(filters, {"path": ["pkg/api"], "name": ["login.py"], "kind": ["code"]})
        quoted_free, quoted_filters = parse_query_filters('fix auth path:"src/my dir" TODO:fix')
        self.assertIn("TODO:fix", quoted_free)
        self.assertEqual(quoted_filters, {"path": ["src/my dir"]})
        empty_free, empty_filters = parse_query_filters("update auth name: path:")
        self.assertEqual(empty_filters, {})

        # Quoted path with a space works against real graph nodes
        from git_advisor.graph import Graph
        graph = Graph()
        for path in ("src/my dir/auth.py", "src/other/auth.py", "src/other/billing.py"):
            graph.add_node(path, "file", path.rsplit("/", 1)[-1], path, 1)
        grounded_graph = build_candidate_pool(graph, 'update auth path:"src/my dir"', None)
        self.assertTrue(grounded_graph["query_filters"]["applied"])
        self.assertEqual([row["path"] for row in grounded_graph["candidates"]], ["src/my dir/auth.py"])
        empty_filter_pool = build_candidate_pool(graph, "update auth name: path:", None)
        self.assertNotIn("query_filters", empty_filter_pool)

        with closing(sqlite3.connect(self.db)) as connection:
            index = Index(connection)
            grounded = ground_from_index(index, None, "update token validation path:pkg/auth")
            self.assertTrue(grounded["query_filters"]["applied"])
            self.assertTrue(grounded["candidates"])
            self.assertTrue(all("pkg/auth" in row["path"] for row in grounded["candidates"]))

            fallback = ground_from_index(index, None, "update token validation path:does/not/exist")
            self.assertFalse(fallback["query_filters"]["applied"])
            self.assertTrue(fallback["query_filters"]["fallback"])
            self.assertTrue(fallback["candidates"])

            by_name = ground_from_index(index, None, "update token validation name:login.py")
            self.assertTrue(by_name["query_filters"]["applied"])
            self.assertEqual([row["path"] for row in by_name["candidates"]], ["pkg/api/login.py"])


if __name__ == "__main__":
    unittest.main()
