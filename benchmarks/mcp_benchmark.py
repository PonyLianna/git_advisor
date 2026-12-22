"""Reproducible Live Stdio MCP End-to-End Benchmark for git-advisor.

Spawns the real `python -m git_advisor mcp-serve` server over stdio JSON-RPC 2.0 and exercises
all 8 MCP tools (`git_advisor_list_indexes`, `git_advisor_advise`, `git_advisor_explore`,
`git_advisor_select_tests`, `git_advisor_optimize_structure`, `git_advisor_gate`,
`git_advisor_verify_refactor`, `git_advisor_agent_loop`) plus JSONL and
Content-Length framing and `--read-only` isolation.

Works completely offline by default (building a deterministic multi-commit Python Git repo
with realistic co-change history, dead code, clones, and unit tests), and optionally runs
additional live causal queries on public OSS repositories with `--oss`.

Usage:
    python benchmarks/mcp_benchmark.py
    python benchmarks/mcp_benchmark.py --oss --output mcp_results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from git_advisor.git import Repository
from git_advisor.index import write_index


class StdioMcpClient:
    """Minimal JSON-RPC 2.0 client talking to `python -m git_advisor mcp-serve`."""

    def __init__(self, args: list[str], *, framing: str = "jsonl"):
        self.framing = framing
        self._next_id = 1
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "git_advisor", "mcp-serve", *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(REPO_ROOT),
        )
        init = self.request("initialize", {"protocolVersion": "2024-11-05", "clientInfo": {"name": "bench"}})
        if "result" not in init:
            raise RuntimeError(f"MCP initialize failed: {init}")

    def _send(self, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        assert self.proc.stdin is not None
        if self.framing == "content-length":
            header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
            self.proc.stdin.write(header + raw)
        else:
            self.proc.stdin.write(raw + b"\n")
        self.proc.stdin.flush()

    def _recv(self) -> dict:
        assert self.proc.stdout is not None
        if self.framing == "content-length":
            headers: dict[str, str] = {}
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise EOFError("MCP server closed stdout unexpectedly")
                if line in (b"\r\n", b"\n"):
                    break
                k, _, v = line.decode("ascii").partition(":")
                headers[k.strip().lower()] = v.strip()
            length = int(headers["content-length"])
            body = self.proc.stdout.read(length)
            return json.loads(body.decode("utf-8"))
        line = self.proc.stdout.readline()
        if not line:
            raise EOFError("MCP server closed stdout unexpectedly")
        return json.loads(line.decode("utf-8"))

    def request(self, method: str, params: dict | None = None) -> dict:
        req_id = self._next_id
        self._next_id += 1
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self._send(msg)
        return self._recv()

    def call_tool(self, name: str, arguments: dict) -> tuple[dict, float]:
        t0 = time.perf_counter()
        resp = self.request("tools/call", {"name": name, "arguments": arguments})
        ms = (time.perf_counter() - t0) * 1000.0
        if "error" in resp:
            return {"_rpc_error": resp["error"]}, ms
        result = resp["result"]
        if result.get("isError"):
            return {"_tool_error": result["content"][0]["text"]}, ms
        return json.loads(result["content"][0]["text"]), ms

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def _commit(repo: Path, files: dict[str, str], msg: str) -> str:
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


def build_offline_benchmark_repo(root: Path) -> tuple[Path, Path]:
    """Create a realistic 12-commit Python repo with imports, co-change, clones, dead code, and tests."""
    repo = root / "demo_service"
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Benchmark")
    _git(repo, "config", "user.email", "bench@example.com")

    _commit(repo, {
        "src/auth/__init__.py": "",
        "src/auth/tokens.py": (
            "def parse_token(raw: str) -> str:\n"
            "    return raw.strip()\n\n"
            "def is_valid_token(raw: str) -> bool:\n"
            "    cleaned = parse_token(raw)\n"
            "    return len(cleaned) >= 4 and cleaned.startswith('tok_')\n"
        ),
        "src/auth/session.py": (
            "from src.auth.tokens import is_valid_token\n\n"
            "def open_session(raw: str) -> dict:\n"
            "    if not is_valid_token(raw):\n"
            "        raise ValueError('invalid token')\n"
            "    return {'ok': True, 'token': raw.strip()}\n"
        ),
        "src/billing/__init__.py": "",
        "src/billing/invoice.py": (
            "def invoice_total(items: list[float], tax: float = 0.0) -> float:\n"
            "    subtotal = sum(items)\n"
            "    return round(subtotal * (1.0 + tax), 2)\n"
        ),
        "src/billing/receipt.py": (
            "from src.billing.invoice import invoice_total\n\n"
            "def format_receipt(items: list[float], tax: float = 0.0) -> str:\n"
            "    total = invoice_total(items, tax=tax)\n"
            "    return f'TOTAL={total:.2f}'\n"
        ),
        "tests/test_auth.py": (
            "import unittest\n"
            "from src.auth.session import open_session\n\n"
            "class AuthTests(unittest.TestCase):\n"
            "    def test_valid_session(self):\n"
            "        self.assertTrue(open_session('tok_1234')['ok'])\n"
        ),
        "tests/test_billing.py": (
            "import unittest\n"
            "from src.billing.receipt import format_receipt\n\n"
            "class BillingTests(unittest.TestCase):\n"
            "    def test_receipt(self):\n"
            "        self.assertEqual(format_receipt([10.0, 5.0], tax=0.1), 'TOTAL=16.50')\n"
        ),
    }, "feat: initial auth and billing services")

    # Build realistic co-change history across auth, billing, and tests
    for i in range(1, 5):
        _commit(repo, {
            "src/auth/tokens.py": (
                "def parse_token(raw: str) -> str:\n"
                "    return raw.strip()\n\n"
                "def is_valid_token(raw: str) -> bool:\n"
                "    cleaned = parse_token(raw)\n"
                f"    return len(cleaned) >= {3 + i} and cleaned.startswith('tok_')\n"
            ),
            "src/auth/session.py": (
                "from src.auth.tokens import is_valid_token\n\n"
                "def open_session(raw: str) -> dict:\n"
                "    if not is_valid_token(raw):\n"
                f"        raise ValueError('invalid token v{i}')\n"
                "    return {'ok': True, 'token': raw.strip()}\n"
            ),
            "tests/test_auth.py": (
                "import unittest\n"
                "from src.auth.session import open_session\n\n"
                "class AuthTests(unittest.TestCase):\n"
                "    def test_valid_session(self):\n"
                "        self.assertTrue(open_session('tok_12345678')['ok'])\n"
            ),
        }, f"fix(auth): tighten token validation rule {i}")

    for i in range(1, 4):
        _commit(repo, {
            "src/billing/invoice.py": (
                "def invoice_total(items: list[float], tax: float = 0.0) -> float:\n"
                "    subtotal = sum(max(0.0, x) for x in items)\n"
                f"    # rounding revision {i}\n"
                "    return round(subtotal * (1.0 + tax), 2)\n"
            ),
            "src/billing/receipt.py": (
                "from src.billing.invoice import invoice_total\n\n"
                "def format_receipt(items: list[float], tax: float = 0.0) -> str:\n"
                "    total = invoice_total(items, tax=tax)\n"
                "    return f'TOTAL={total:.2f}'\n"
            ),
            "tests/test_billing.py": (
                "import unittest\n"
                "from src.billing.receipt import format_receipt\n\n"
                "class BillingTests(unittest.TestCase):\n"
                "    def test_receipt(self):\n"
                "        self.assertEqual(format_receipt([10.0, 5.0], tax=0.1), 'TOTAL=16.50')\n"
            ),
        }, f"fix(billing): handle negative line items rev {i}")

    # Add an unused legacy helper (dead code) so optimize-structure, verify-refactor & agent-loop have a real target
    _commit(repo, {
        "src/auth/tokens.py": (
            "def parse_token(raw: str) -> str:\n"
            "    return raw.strip()\n\n"
            "def is_valid_token(raw: str) -> bool:\n"
            "    cleaned = parse_token(raw)\n"
            "    return len(cleaned) >= 7 and cleaned.startswith('tok_')\n\n"
            "def unused_legacy_token_migrator(items: list[str]) -> list[str]:\n"
            "    out = []\n"
            "    for item in items:\n"
            "        cleaned = item.strip().lower()\n"
            "        if cleaned and cleaned.startswith('old_'):\n"
            "            out.append('tok_' + cleaned[4:])\n"
            "    return out\n"
        ),
    }, "chore(auth): keep legacy migrator helper temporarily")

    db = root / "demo_service.sqlite"
    write_index(db, Repository(repo), "main", None, None, ())
    return repo, db


def run_benchmark(include_oss: bool = False) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="git_advisor_mcp_bench_"))
    records: list[dict] = []

    def record(tool: str, case_id: str, passed: bool, ms: float, detail: str = "") -> None:
        records.append({"tool": tool, "case": case_id, "passed": passed, "ms": round(ms, 1), "detail": detail})

    try:
        repo, db = build_offline_benchmark_repo(tmp)
        db_str = str(db)

        # 1. JSONL framing + full read-write client
        client = StdioMcpClient([], framing="jsonl")
        try:
            # git_advisor_list_indexes
            res, ms = client.call_tool("git_advisor_list_indexes", {"root_dir": str(tmp)})
            found = any(Path(item["database"]).name == "demo_service.sqlite" for item in res.get("indexes", []))
            record("git_advisor_list_indexes", "discover_temp_dir", found, ms, f"count={len(res.get('indexes', []))}")

            # git_advisor_advise (auth + billing intents, compact LLM context)
            for cid, intent, expected in (
                ("advise_auth", "fix token validation rule in login session", {"src/auth/tokens.py", "src/auth/session.py"}),
                ("advise_billing", "fix negative line items in invoice receipt total", {"src/billing/invoice.py", "src/billing/receipt.py"}),
            ):
                res, ms = client.call_tool("git_advisor_advise", {"database": db_str, "intent": intent, "llm_context": True})
                files = res.get("files", [])
                top5 = [f["path"] for f in files[:5]]
                hit = bool(set(top5) & expected)
                budget = res.get("token_budget", {})
                tok = budget.get("compact_tokens_est", 0)
                full_tok = budget.get("full_packet_tokens_est", tok)
                red = round(100.0 * (1.0 - tok / max(1, full_tok)), 1)
                record("git_advisor_advise", cid, hit and tok > 0, ms, f"top3={top5[:3]}, tokens={tok} (-{red}%)")

            # git_advisor_explore — composite single-call code navigation (code-nav task)
            nav_cases = (
                ("code_nav_explore_symbol", {"symbol": "is_valid_token", "max_tokens": 2200},
                 "src/auth/tokens.py"),
                ("code_nav_explore_natural", {"query": "validate auth token session", "max_tokens": 2200},
                 "src/auth/tokens.py"),
            )
            for cid, nav_args, expected_path in nav_cases:
                res, ms = client.call_tool("git_advisor_explore", {"database": db_str, **nav_args})
                targets = [item.get("path") for item in res.get("targets", [])]
                snippets = res.get("snippets", [])
                budget = res.get("token_budget", {})
                ok = (expected_path in targets and bool(snippets)
                      and budget.get("tokens_est", 999999) <= nav_args["max_tokens"]
                      and "blast_radius" in res and "minimal_tests" in res)
                record("git_advisor_explore", cid, ok, ms,
                       f"targets={targets[:2]}, tokens={budget.get('tokens_est')}, "
                       f"callers={len(res.get('callers', []))}")

            # git_advisor_select_tests
            for cid, changed, expected_test in (
                ("select_auth", ["src/auth/tokens.py"], "tests/test_auth.py"),
                ("select_billing", ["src/billing/invoice.py"], "tests/test_billing.py"),
            ):
                res, ms = client.call_tool("git_advisor_select_tests", {"database": db_str, "touched_files": changed})
                selected = [t["path"] for t in res.get("selected_tests", [])]
                ok = bool(selected) and selected[0] == expected_test
                record("git_advisor_select_tests", cid, ok, ms, f"selected={selected}")

            # git_advisor_gate (fast structural gate over an indexed file set)
            res, ms = client.call_tool("git_advisor_gate", {
                "database": db_str, "files": ["src/auth/tokens.py"],
            })
            gate_ok = res.get("schema") == "gate-v1" and res.get("verdict") in {"PASS", "WARN"}
            record("git_advisor_gate", "safe_analysis", gate_ok, ms,
                   f"verdict={res.get('verdict')}, elapsed={res.get('elapsed_ms')}ms")

            # git_advisor_optimize_structure (full report + compact plan check)
            res, ms = client.call_tool("git_advisor_optimize_structure", {"database": db_str, "llm_context": False})
            cands = res.get("candidates", [])
            dead = [c for c in cands if c.get("kind") == "dead_symbol" and "unused_legacy_token_migrator" in str(c)]
            record("git_advisor_optimize_structure", "detect_dead_helper", bool(dead), ms, f"candidates={len(cands)}")

            res_ctx, ms_ctx = client.call_tool("git_advisor_optimize_structure", {"database": db_str, "llm_context": True})
            record("git_advisor_optimize_structure", "compact_llm_plan", "schema" in res_ctx, ms_ctx, f"schema={res_ctx.get('schema')}")

            # git_advisor_verify_refactor: certified dead-code removal
            cand_id = dead[0]["id"] if dead else "dead-1"
            test_argv = [sys.executable, "-m", "unittest", "discover", "-s", "tests"]
            res, ms = client.call_tool("git_advisor_verify_refactor", {
                "database": db_str, "candidate_id": cand_id, "test_cmd": test_argv,
            })
            record("git_advisor_verify_refactor", "certify_dead_delete", res.get("verdict") == "CERTIFIED_SAFE", ms, f"verdict={res.get('verdict')}")

            # git_advisor_verify_refactor: reject broken edit
            res, ms = client.call_tool("git_advisor_verify_refactor", {
                "database": db_str,
                "edits": [{"path": "src/auth/tokens.py", "op": "replace", "old": "return len(cleaned) >= 7", "new": "return False # broken"}],
                "test_cmd": test_argv,
            })
            record("git_advisor_verify_refactor", "reject_broken_edit", res.get("verdict") == "REJECTED_TESTS_FAILED", ms, f"verdict={res.get('verdict')}")

            # git_advisor_verify_refactor: reject syntax error
            res, ms = client.call_tool("git_advisor_verify_refactor", {
                "database": db_str,
                "edits": [{"path": "src/auth/tokens.py", "op": "write", "content": "def broken(:\n    pass\n"}],
            })
            record("git_advisor_verify_refactor", "reject_syntax_error", res.get("verdict") == "REJECTED_SYNTAX_ERROR", ms, f"verdict={res.get('verdict')}")

            # git_advisor_agent_loop: deterministic certified cleanup
            res, ms = client.call_tool("git_advisor_agent_loop", {
                "database": db_str, "candidate_id": cand_id, "test_cmd": test_argv, "record": False,
            })
            ok = res.get("final_verdict") == "CERTIFIED_SAFE" and bool(res.get("certified_edits"))
            record("git_advisor_agent_loop", "deterministic_dead_cleanup", ok, ms, f"verdict={res.get('final_verdict')}")
        finally:
            client.close()

        # 2. Content-Length framing + --read-only isolation check
        ro_client = StdioMcpClient(["--read-only"], framing="content-length")
        try:
            t0 = time.perf_counter()
            tools_resp = ro_client.request("tools/list", {})
            ms = (time.perf_counter() - t0) * 1000.0
            names = {t["name"] for t in tools_resp.get("result", {}).get("tools", [])}
            ro_ok = ("git_advisor_advise" in names and "git_advisor_explore" in names
                     and "git_advisor_verify_refactor" not in names and "git_advisor_agent_loop" not in names)
            record("protocol", "content_length_and_readonly", ro_ok, ms, f"tools={sorted(names)}")
        finally:
            ro_client.close()

        # 3. Optional public OSS live check (clones pallets/click shallowly and indexes 35 commits)
        if include_oss:
            oss_repo = tmp / "click_repo"
            subprocess.run(
                ["git", "clone", "--depth=40", "--single-branch", "https://github.com/pallets/click.git", str(oss_repo)],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180,
            )
            oss_db = tmp / "click.sqlite"
            write_index(oss_db, Repository(oss_repo), "HEAD", 35, None, ())
            oss_client = StdioMcpClient(["--read-only"], framing="jsonl")
            try:
                res, ms = oss_client.call_tool("git_advisor_advise", {
                    "database": str(oss_db), "intent": "fix option prompt handling in core", "llm_context": True,
                })
                files = res.get("files", [])
                top5 = [f["path"] for f in files[:5]]
                record("git_advisor_advise", "oss_click_advise", bool(top5), ms, f"top3={top5[:3]}")

                res, ms = oss_client.call_tool("git_advisor_optimize_structure", {"database": str(oss_db), "llm_context": True})
                record("git_advisor_optimize_structure", "oss_click_audit", "schema" in res, ms, f"schema={res.get('schema')}")
            finally:
                oss_client.close()

        passed = sum(1 for r in records if r["passed"])
        total = len(records)
        p50 = round(statistics.median(r["ms"] for r in records), 1) if records else 0.0
        print(f"\n=== Live Stdio MCP Benchmark: {passed}/{total} passed (p50={p50} ms) ===")
        for r in records:
            status = "PASS" if r["passed"] else "FAIL"
            print(f"  [{status}] {r['tool']:24s} | {r['case']:28s} | {r['ms']:7.1f} ms | {r['detail']}")
        return {"passed": passed, "total": total, "p50_ms": p50, "cases": records}
    finally:
        def _onerror(func, p, _exc):
            Path(p).chmod(0o700)
            func(p)
        if tmp.exists():
            shutil.rmtree(tmp, onerror=_onerror)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproducible live stdio MCP benchmark for git-advisor.")
    parser.add_argument("--oss", action="store_true", help="Also clone & benchmark public OSS repo (pallets/click).")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--seal", action="store_true", help="Write an immutable sealed single-run record")
    args = parser.parse_args(argv)
    summary = run_benchmark(include_oss=args.oss)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved results to {args.output}")
    if args.seal:
        from benchmarks.sealed_runner import seal_single_run

        sealed = seal_single_run(
            "mcp_benchmark", summary, question="Live stdio MCP end-to-end benchmark",
            inputs={"oss": bool(args.oss)},
        )
        print(f"Sealed record: {sealed}")
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
