from contextlib import redirect_stdout
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep
import unittest

from git_advisor.__main__ import main
from git_advisor.llm_review import read, save
from git_advisor.review_workflow import replay, seal


class ModelHandler(BaseHTTPRequestHandler):
    def respond(self, value):
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.respond({"models": [{"name": "fixture:latest", "size": 100, "digest": "fixture-digest"}]})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        data = json.loads(request["messages"][-1]["content"])
        if "anchor_paths" in data:
            answer = {"alternatives": [
                {"id": "local", "intent": "Add reload to the API", "anchor": "api.py", "planned_paths": ["api.py"], "focus": "both"},
                {"id": "shared", "intent": "Add reload to storage", "anchor": "store.py", "planned_paths": ["store.py"], "focus": "both"},
            ]}
        else:
            answer = {"choice": "local", "claims": [{"kind": "impact", "alternative_id": "local",
                       "text": "The API calls storage.", "evidence_ids": ["local:path-1"]}],
                      "next_checks": ["Run the acceptance check"], "assumptions": []}
        self.respond({"done": True, "done_reason": "stop", "message": {"content": json.dumps(answer)},
                      "prompt_eval_count": 50, "eval_count": 20})

    def log_message(self, *args):
        pass


class ReviewWorkflowTests(unittest.TestCase):
    def test_packaged_workflow_replays_and_records_failed_acceptance(self):
        with TemporaryDirectory() as directory:
            server = ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler)
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(server.server_close)
            self.addCleanup(thread.join)
            self.addCleanup(server.shutdown)
            root = Path(directory)
            repo = root / "repository"
            repo.mkdir()
            db = root / "source.sqlite"

            def git(*args):
                return subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                                       "-c", "commit.gpgsign=false", *args], cwd=repo, check=True,
                                      capture_output=True, text=True, env=os.environ | {"TZ": "UTC"}).stdout.strip()

            def invoke(*args, database=db):
                with redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(main(["--db", str(database), *map(str, args)]), 0)
                return json.loads(output.getvalue())

            git("init", "--quiet", "--initial-branch=main")
            (repo / "api.py").write_text("from store import load\n\ndef read():\n    return load()\n", encoding="utf-8")
            (repo / "store.py").write_text("def load():\n    return 3\n", encoding="utf-8")
            git("add", ".")
            git("commit", "--quiet", "-m", "Base")
            base = git("rev-parse", "HEAD")
            invoke("index", repo, "--start", base)
            task, request, context, review = (root / f"{name}.json" for name in ("task", "request", "context", "review"))
            checks, decision, result = (root / f"{name}.json" for name in ("checks", "decision", "result"))
            save(task, {"base_sha": base, "task": {"id": "reload", "intent": "Add an API reload helper",
                        "acceptance_checks": ["Reload returns three"]}, "anchor_paths": ["api.py", "store.py"]})
            model = ("--ollama-model", "fixture", "--ollama-port", server.server_port)
            invoke("llm-review", "draft", task, *model, "--output", request)
            invoke("llm-review", "export", "--request", request, "--profile", "graph", "--output", context)
            invoke("llm-review", "run", *model, "--output", review, context)
            self.assertEqual(read(review)["model_run"]["output_tokens"], 20)
            save(checks, {"checks": [{"name": "Reload returns three", "command":
                                      ["{python}", "-B", "-c", "import api; assert api.reload() == 3"]}],
                          "forbid_new_call_cycles": True})
            invoke("llm-review", "record", context, review, "--checks", checks, "--choice", "local", "--rationale",
                   "Keep public behavior in the API", "--output", decision)

            frozen = datetime.fromisoformat(read(decision)["decision"]["recorded_at"])
            sleep(max(0, int(frozen.timestamp()) + 1.05 - datetime.now(timezone.utc).timestamp()))
            (repo / "api.py").write_text("from store import load\n\ndef reload():\n    return 0\n", encoding="utf-8")
            git("add", "api.py")
            git("commit", "--quiet", "-m", "Implement a broken reload")
            head = git("rev-parse", "HEAD")
            invoke("index", repo, "--start", base, "--ref", head)
            receipt = invoke("llm-review", "outcome", decision, "--revision", head, "--checkout", repo, "--output", result)
            self.assertFalse(receipt["accepted"])
            self.assertGreater(receipt["changed_facts"], 0)
            self.assertFalse(read(result)["checks"][0]["passed"])
            portable = invoke("llm-review", "replay", result, database=root / "absent.sqlite")
            self.assertEqual(portable, {key: value for key, value in receipt.items() if key != "file"})
            self.assertEqual(invoke("llm-review", "replay", result, "--check-index")["sha256"], receipt["sha256"])

            artifact = read(decision)
            artifact["review"]["cited_evidence"][0]["data"] = {"path": "altered.py"}
            del artifact["sha256"]
            with self.assertRaisesRegex(ValueError, "differs from its verified evidence"):
                replay(seal(artifact))
