import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from git_advisor.interfaces.cli.install import HOOK_MARKER, install, install_hook


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return result.stdout.strip()


class InstallerTests(unittest.TestCase):
    def test_install_claude_json_with_dry_run_and_idempotence(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            dry = install("claude", home=home, dry_run=True)
            self.assertTrue(dry["config"]["changed"])
            self.assertFalse((home / ".claude.json").exists())

            installed = install("claude", home=home)
            self.assertTrue(installed["config"]["changed"])
            config = json.loads((home / ".claude.json").read_text(encoding="utf-8"))
            entry = config["mcpServers"]["git_advisor"]
            self.assertEqual(entry["args"], ["-m", "git_advisor", "mcp-serve", "--preset", "review"])

            again = install("claude", home=home)
            self.assertFalse(again["config"]["changed"])

    def test_install_codex_cursor_antigravity_and_hermes(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            install("codex", home=home)
            codex = (home / ".codex" / "config.toml").read_text(encoding="utf-8")
            self.assertIn("[mcp_servers.git_advisor]", codex)
            self.assertIn('args = ["-m", "git_advisor", "mcp-serve", "--preset", "review"]', codex)
            self.assertFalse(install("codex", home=home)["config"]["changed"])

            install("cursor", home=home)
            cursor = json.loads((home / ".cursor" / "mcp.json").read_text(encoding="utf-8"))
            self.assertIn("git_advisor", cursor["mcpServers"])

            install("antigravity", home=home)
            antigravity = json.loads((home / ".gemini" / "config" / "mcp_config.json").read_text(encoding="utf-8"))
            self.assertIn("git_advisor", antigravity["mcpServers"])

            install("hermes", home=home)
            hermes = (home / ".hermes" / "config.yaml").read_text(encoding="utf-8")
            self.assertIn("mcp_servers:", hermes)
            self.assertIn("git_advisor:", hermes)
            self.assertFalse(install("hermes", home=home)["config"]["changed"])

    def test_hermes_handles_empty_mapping_and_comments_without_crashing(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            cfg = home / ".hermes" / "config.yaml"
            cfg.parent.mkdir(parents=True, exist_ok=True)
            cfg.write_text("# mcp_servers: commented\nmcp_servers: {} # empty\n", encoding="utf-8")
            first = install("hermes", home=home)
            self.assertTrue(first["config"]["changed"])
            text = cfg.read_text(encoding="utf-8")
            self.assertIn("mcp_servers:\n  git_advisor:\n", text)
            self.assertNotIn("mcp_servers: {}", text)
            self.assertFalse(install("hermes", home=home)["config"]["changed"])

            # Only a comment containing mcp_servers: should append a real top-level block
            cfg.write_text("# mcp_servers:\nmodel: qwen\n", encoding="utf-8")
            second = install("hermes", home=home)
            self.assertTrue(second["config"]["changed"])
            self.assertIn("\nmcp_servers:\n  git_advisor:\n", cfg.read_text(encoding="utf-8"))

            # Non-empty inline mapping must fail loudly instead of writing broken YAML
            cfg.write_text("mcp_servers: {foo: bar}\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                install("hermes", home=home)
            self.assertIn("inline mcp_servers", str(ctx.exception))
            self.assertEqual(cfg.read_text(encoding="utf-8"), "mcp_servers: {foo: bar}\n")

    def test_post_commit_hook_is_non_blocking_and_idempotent(self):
        with TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            dry = install_hook(repo, dry_run=True)
            self.assertTrue(dry["changed"])
            self.assertFalse(Path(dry["path"]).exists())

            first = install_hook(repo)
            self.assertTrue(first["changed"])
            hook = Path(first["path"])
            text = hook.read_text(encoding="utf-8")
            self.assertIn(HOOK_MARKER, text)
            self.assertIn("[ -f .git-advisor.sqlite ] || exit 0", text)
            self.assertIn(" &\n", text)
            self.assertIn("git-advisor.index.lock", text)
            self.assertIn("git-advisor.fail", text)
            again = install_hook(repo)
            self.assertFalse(again["changed"])
    def test_install_preset_and_pre_commit_gate_hook(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            installed = install("claude", home=home, preset="review")
            self.assertTrue(installed["config"]["changed"])
            entry = json.loads((home / ".claude.json").read_text(encoding="utf-8"))["mcpServers"]["git_advisor"]
            self.assertEqual(entry["args"], ["-m", "git_advisor", "mcp-serve", "--preset", "review"])

            repo = Path(tmp) / "repo"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            dry = install("cursor", home=home, with_gate=True, repo_dir=repo, dry_run=True)
            self.assertTrue(dry["pre_commit_gate"]["changed"])
            self.assertFalse(Path(dry["pre_commit_gate"]["path"]).exists())
            first = install("cursor", home=home, with_gate=True, repo_dir=repo)
            self.assertTrue(first["pre_commit_gate"]["changed"])
            hook = Path(first["pre_commit_gate"]["path"])
            self.assertIn("git-advisor:pre-commit-gate", hook.read_text(encoding="utf-8"))
            again = install("cursor", home=home, with_gate=True, repo_dir=repo)
            self.assertFalse(again["pre_commit_gate"]["changed"])

    def test_invalid_target_raises(self):
        with self.assertRaises(ValueError):
            install("unknown-agent", home=Path("."))


if __name__ == "__main__":
    unittest.main()
