/** Shared code viewer: line numbers, optional language label, copy button. */
import { el } from "./dom.js";

export function codeViewer(text, { startLine = 1, language = "", title = "", cell = null } = {}) {
  const raw = String(text ?? "");
  const lines = raw.replace(/\n$/, "").split("\n");
  const copy = el("button", {
    class: "button small", type: "button", text: "Copy",
    onClick: async () => {
      try { await navigator.clipboard.writeText(raw); copy.textContent = "Copied"; }
      catch { copy.textContent = "Copy failed"; }
      setTimeout(() => { copy.textContent = "Copy"; }, 1200);
    },
  });
  const label = title || language || `${lines.length} line(s)`;
  const notebookBadge = String(label).endsWith(".ipynb")
    ? el("span", { class: "badge badge-info", text: `# cell ${cell ?? 1}` }) : null;
  const header = el("div", { class: "row", style: "justify-content:space-between;margin-bottom:4px" },
    el("span", { class: "row" }, el("span", { class: "muted mono", text: label }), notebookBadge), copy);
  const gutter = el("pre", { class: "code code-gutter mono", "aria-hidden": "true",
    text: lines.map((_, idx) => String(startLine + idx)).join("\n") });
  const code = el("pre", { class: "code code-source", text: raw });
  return el("div", { class: "code-viewer" }, header,
    el("div", { class: "code-scroll", style: "display:flex;gap:10px;overflow:auto;max-height:420px" }, gutter, code));
}

export default codeViewer;
