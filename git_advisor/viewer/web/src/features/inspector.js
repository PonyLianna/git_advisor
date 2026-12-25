/** Inspector panel: node connections, Explore snippets, minimal tests, and cross-repo blast radius. */
import { api } from "../api/client.js";
import { badge, emptyState } from "../components/feedback.js";
import { codeViewer } from "../components/codeViewer.js";
import { clear, el, middleTruncate, setStatus } from "../components/dom.js";

export function createInspector({ store, graphView, onSelectTests, onRunGate, updateCountLine } = {}) {
  const $ = (id) => document.getElementById(id);
  let currentNode = null;
  let lastExplore = null;

  function nodeById(id) {
    return (store.state.graph?.nodes || []).find((n) => n.id === id) || null;
  }

  function edgeButton(edge, targetId) {
    const target = nodeById(targetId);
    const label = target ? (target.name || target.path) : targetId;
    return el("button", {
      class: "inspector-edge", type: "button",
      title: `${edge.relation} via ${edge.method || "ast"} (${edge.path}:${edge.line})`,
      onClick: () => {
        if (!target) return;
        graphView.select(target.id);
        store.update({ selectedNode: target });
        showInspector(target);
        updateCountLine?.();
      },
    },
      el("span", { class: "mono muted", text: edge.relation }),
      el("span", { class: "path", text: middleTruncate(label, 28) }),
    );
  }

  function renderExploreResult(target, result) {
    clear(target);
    const snippets = result.snippets || [];
    const callers = result.callers || [];
    const callees = result.callees || [];
    const blast = result.blast_radius || {};
    const tests = result.tests || result.suggested_tests || [];
    target.append(el("div", { class: "row" },
      badge(`explore: ${result.schema || "explore-v1"}`, "info"),
      badge(`${snippets.length} snippet(s)`, "muted"),
      el("span", { class: "grow" }),
      el("button", {
        class: "button small", type: "button", text: "Select minimal tests",
        onClick: async () => {
          const status = $("inspector-explore-status");
          setStatus(status, "Selecting minimal tests…");
          try {
            const selected = await api.post("/api/select-tests", {
              touched_files: currentNode?.path ? [currentNode.path] : [],
              touched_symbols: currentNode?.name ? [currentNode.name] : [],
              limit: 5,
            });
            clear(target);
            target.append(el("div", { class: "card" },
              el("strong", { text: `${selected.selected_count ?? 0} minimal test file(s) · -${selected.suite_reduction_pct ?? 0}%` }),
              ...(selected.selected_tests || []).map((item) => el("div", { class: "row" },
                el("span", { class: "path grow", text: item.path }),
                el("button", {
                  class: "button small", type: "button", text: "Open Gate",
                  onClick: () => { onSelectTests?.(item.path); },
                }),
              )),
            ));
            setStatus(status, `Selected ${selected.selected_count ?? 0} test file(s).`);
          } catch (error) {
            setStatus(status, error.message, true);
          }
        },
      }),
    ));
    if (callers.length) target.append(el("div", { class: "card" }, el("h3", { text: `1–2 hop callers (${callers.length})` }),
      ...callers.slice(0, 8).map((item) => el("div", { class: "muted mono", text: item.name || item.path || String(item) }))));
    if (callees.length) target.append(el("div", { class: "card" }, el("h3", { text: `1–2 hop callees (${callees.length})` }),
      ...callees.slice(0, 8).map((item) => el("div", { class: "muted mono", text: item.name || item.path || String(item) }))));
    if (blast && Object.keys(blast).length) {
      target.append(el("div", { class: "card" }, el("h3", { text: "Blast radius" }),
        el("div", { class: "muted", text: `size=${blast.size_point_estimate ?? "—"} · movement=${blast.movement_probability ?? "—"} · files=${(blast.files || []).length}` })));
    }
    if (tests.length) target.append(el("div", { class: "card" }, el("h3", { text: "Suggested tests" }),
      ...tests.slice(0, 6).map((item) => el("div", { class: "path", text: typeof item === "string" ? item : (item.path || item.name || JSON.stringify(item)) }))));
    for (const snippet of snippets.slice(0, 4)) {
      target.append(el("div", { class: "card" },
        el("span", { class: "path", title: snippet.path || "", text: middleTruncate(snippet.path || "", 48) }),
        codeViewer(snippet.text || "", { startLine: snippet.start_line || snippet.line || 1, language: snippet.language || "", title: snippet.path || "" })));
    }
  }

  async function exploreNode(node) {
    const target = $("inspector-explore");
    const status = $("inspector-explore-status");
    if (!target || !node || String(node.id || "").startsWith("cluster:")) return;
    clear(target);
    setStatus(status, "Exploring symbol…");
    const cleanPath = String(node.path || node.fullName || "").replaceAll("\\", "/");
    const isFileNode = ["file", "module", "symlink", "submodule"].includes(node.kind);
    const body = {
      query: isFileNode ? "" : (node.name || node.fullName || ""),
      symbol: isFileNode ? null : (node.name || node.fullName || null),
      file: cleanPath || null,
      scope: ".",
      max_tokens: 2200,
    };
    if (store.state.workspace) body.workspace = store.state.workspace;
    try {
      const result = await api.post("/api/explore", body);
      lastExplore = result;
      renderExploreResult(target, result);
      setStatus(status, `Explored ${result.targets?.[0]?.name || node.name || node.path}.`);
    } catch (error) {
      clear(target);
      target.append(el("div", { class: "banner", text: error.message }));
      setStatus(status, error.message, true);
    }
  }

  async function crossRepoBlast() {
    const target = $("inspector-cross-repo");
    if (!target) return;
    clear(target);
    if (!store.state.workspace) {
      target.append(el("p", { class: "muted", text: "Cross-repo blast radius requires a connected workspace. Set workspace in index settings." }));
      return;
    }
    target.append(el("p", { class: "muted", text: "Querying federated workspace…" }));
    try {
      const cleanPath = String(currentNode?.path || currentNode?.fullName || "").replaceAll("\\", "/");
      const isFileNode = ["file", "module", "symlink", "submodule"].includes(currentNode?.kind);
      const result = await api.post("/api/explore", {
        query: isFileNode ? "" : (currentNode?.name || currentNode?.fullName || ""),
        symbol: isFileNode ? null : (currentNode?.name || currentNode?.fullName || null),
        file: cleanPath || null,
        workspace: store.state.workspace,
        max_tokens: 2000,
      });
      clear(target);
      const federation = result.federation || result.cross_repo || {};
      const databases = federation.databases || federation.imports || result.databases || [];
      target.append(el("div", { class: "card" },
        el("strong", { text: "Cross-Repo Blast Radius" }),
        el("div", { class: "muted", text: `workspace: ${store.state.workspace}` }),
        ...(databases.length ? databases.slice(0, 12).map((item) => el("div", { class: "mono muted", text: typeof item === "string" ? item : JSON.stringify(item) }))
          : [el("div", { class: "muted", text: "No cross-repo import edges reported." })]),
      ));
    } catch (error) {
      clear(target);
      target.append(el("div", { class: "banner", text: error.message }));
    }
  }

  function showInspector(node) {
    const body = $("inspector-body");
    if (!body) return;
    currentNode = node;
    clear(body);
    const graph = store.state.graph || { edges: [], nodes: [] };
    const incoming = (graph.edges || []).filter((edge) => edge.target === node.id && edge.relation !== "CONTAINS");
    const outgoing = (graph.edges || []).filter((edge) => edge.source === node.id && edge.relation !== "CONTAINS");
    const path = node.path || "";
    const isNotebook = String(path).endsWith(".ipynb");

    const actions = el("div", { class: "row", style: "margin-top:8px" });
    if (!String(node.id).startsWith("cluster:")) {
      actions.append(
        el("button", { class: "button small", type: "button", text: "Focus 1-hop", onClick: () => { graphView.setFocus(node.id, 1); updateCountLine?.(); } }),
        el("button", { class: "button small", type: "button", text: "Focus 2-hop", onClick: () => { graphView.setFocus(node.id, 2); updateCountLine?.(); } }),
        el("button", { class: "button small primary", type: "button", text: "Explore symbol", onClick: () => exploreNode(node) }),
      );
    }
    if (path && onSelectTests) {
      actions.append(el("button", { class: "button small", type: "button", text: "Select tests", onClick: () => onSelectTests(path) }));
    }
    if (path && onRunGate) {
      actions.append(el("button", { class: "button small", type: "button", text: "Run Gate", onClick: () => onRunGate(path) }));
    }
    if (path) {
      actions.append(el("button", { class: "button small", type: "button", text: "Copy path", onClick: () => navigator.clipboard.writeText(`${path}:${node.line || 1}`) }));
    }

    body.append(
      el("div", { class: "card" },
        el("strong", { text: node.fullName || node.label || node.name || node.id }),
        el("div", { class: "muted", text: `${isNotebook ? "notebook · " : ""}${node.kind || "node"}${node.degree != null ? ` · degree ${node.degree}` : ""}` }),
        el("span", { class: "path", title: `${path}:${node.line || 1}`, text: middleTruncate(`${path}:${node.line || 1}`, 42) }),
        actions,
      ),
      el("div", { class: "card", id: "inspector-explore-card" },
        el("div", { class: "row" }, el("h3", { class: "grow", text: "Explore" }),
          el("button", { class: "button small", type: "button", text: "Refresh explore", onClick: () => exploreNode(node) })),
        el("p", { id: "inspector-explore-status", class: "status" }),
        el("div", { id: "inspector-explore" },
          String(node.id).startsWith("cluster:") ? el("p", { class: "muted", text: "Expand the cluster to explore symbols." }) : el("p", { class: "muted", text: "Loading explore…" })),
      ),
      el("div", { class: "card", id: "inspector-cross-repo-card" },
        el("div", { class: "row" }, el("h3", { class: "grow", text: "Cross-Repo Blast Radius" }),
          el("button", { class: "button small", type: "button", text: "Check cross-repo", onClick: crossRepoBlast })),
        el("div", { id: "inspector-cross-repo" }, el("p", { class: "muted", text: store.state.workspace ? `Workspace: ${store.state.workspace}` : "Connect a workspace to inspect federated impact." })),
      ),
      el("div", { class: "card" },
        el("h3", { text: `Outgoing (${outgoing.length})` }),
        ...(outgoing.length ? outgoing.slice(0, 20).map((edge) => edgeButton(edge, edge.target)) : [el("p", { class: "muted", text: "None" })]),
      ),
      el("div", { class: "card" },
        el("h3", { text: `Incoming (${incoming.length})` }),
        ...(incoming.length ? incoming.slice(0, 20).map((edge) => edgeButton(edge, edge.source)) : [el("p", { class: "muted", text: "None" })]),
      ),
    );
    if (!String(node.id).startsWith("cluster:")) exploreNode(node);
  }

  return { showInspector, exploreNode, crossRepoBlast, get lastExplore() { return lastExplore; } };
}
