"""Contract tests for FastAPI OpenAPI and typed MCP BaseTool schemas."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient

from git_advisor.interfaces.api.app import create_app
from git_advisor.interfaces.mcp.server import McpServer
from git_advisor.interfaces.mcp.tools import AdviseTool, ToolRegistry


class InterfaceContractTests(unittest.TestCase):
    def test_fastapi_openapi_exposes_typed_routes(self):
        with TemporaryDirectory() as directory:
            app = create_app(Path(directory) / "missing.sqlite")
            client = TestClient(app)
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")
            schema = client.get("/openapi.json")
            self.assertEqual(schema.status_code, 200)
            paths = schema.json()["paths"]
            for route in ("/api/advise", "/api/explore", "/api/verifications", "/api/gate",
                          "/api/select-tests", "/api/optimize-structure",
                          "/api/verify-refactor", "/api/report", "/api/freshness", "/api/graph",
                          "/api/embedding-map"):
                self.assertIn(route, paths)
            graph_params = {p["name"] for p in paths["/api/graph"]["get"].get("parameters", [])}
            self.assertIn("compare_from", graph_params)
            self.assertEqual(client.post("/api/advise", json={}).status_code, 422)

    def test_pydantic_validation_rejects_bad_gate_payload(self):
        with TemporaryDirectory() as directory:
            app = create_app(Path(directory) / "missing.sqlite")
            client = TestClient(app)
            response = client.post("/api/gate", json={"threshold": -1})
            self.assertEqual(response.status_code, 422)

    def test_mcp_tool_registry_generates_json_schema_from_pydantic(self):
        registry = ToolRegistry()
        schema = registry.schema("git_advisor_advise")
        self.assertEqual(schema["name"], "git_advisor_advise")
        props = schema["inputSchema"]["properties"]
        self.assertIn("intent", props)
        self.assertIn("include_snippets", props)
        self.assertTrue(schema["annotations"]["readOnlyHint"])
        parsed = AdviseTool().parse({"intent": "fix auth"})
        self.assertEqual(parsed.intent, "fix auth")
        with self.assertRaises(Exception):
            AdviseTool().parse({"database": 123, "intent": "x"})
        explore_schema = registry.schema("git_advisor_explore")
        explore_props = explore_schema["inputSchema"]["properties"]
        self.assertIn("symbol", explore_props)
        self.assertIn("max_tokens", explore_props)
        self.assertTrue(explore_schema["annotations"]["readOnlyHint"])

    def test_mcp_server_presets_and_readonly_filter_schemas(self):
        server = McpServer(None, preset="review", read_only=True)
        names = [tool["name"] for tool in server.tools()]
        self.assertEqual(names, ["git_advisor_list_indexes", "git_advisor_advise",
                                 "git_advisor_explore", "git_advisor_optimize_structure",
                                 "git_advisor_select_tests", "git_advisor_gate"])
        full = McpServer(None, preset="full", read_only=False)
        self.assertEqual(len(full.tools()), 9)
        # Writable presets expose git_advisor_sync; read-only strips it.
        review_writable = McpServer(None, preset="review", read_only=False)
        review_names = [tool["name"] for tool in review_writable.tools()]
        self.assertIn("git_advisor_sync", review_names)
        self.assertEqual(len(review_names), 7)
        minimal = McpServer(None, preset="minimal", read_only=False)
        minimal_names = [tool["name"] for tool in minimal.tools()]
        self.assertIn("git_advisor_explore", minimal_names)
        self.assertEqual(len(minimal_names), 4)
        ro_map = {tool["name"]: tool["annotations"]["readOnlyHint"] for tool in full.tools()}
        self.assertFalse(ro_map["git_advisor_verify_refactor"])
        self.assertFalse(ro_map["git_advisor_sync"])


if __name__ == "__main__":
    unittest.main()
