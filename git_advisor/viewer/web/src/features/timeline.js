/** Commit timeline sidebar rendering and revision selector helpers. */
import { clear, el } from "../components/dom.js";

export function createTimeline({ store, onSelectRevision } = {}) {
  const $ = (id) => document.getElementById(id);

  function render() {
    const list = $("timeline");
    if (!list) return;
    clear(list);
    const { revisions = [], revision } = store.state;
    const count = $("revision-count");
    if (count) count.textContent = String(revisions.length);
    const empty = $("history-empty");
    if (empty) empty.hidden = revisions.length > 0;
    for (const item of revisions) {
      const row = el("li");
      row.append(el("button", {
        type: "button", class: item.sha === revision ? "active" : "",
        title: item.subject || "Untitled commit",
        onClick: () => onSelectRevision?.(item.sha),
      },
        el("div", { style: "overflow:hidden;text-overflow:ellipsis;white-space:nowrap", text: item.subject || "Untitled commit" }),
        el("small", { text: `${String(item.sha).slice(0, 7)} · ${new Date((item.timestamp || 0) * 1000).toLocaleDateString()}` }),
      ));
      list.append(row);
    }
    const compare = $("compare-select");
    if (compare) {
      const currentVal = compare.value;
      clear(compare);
      compare.append(el("option", { value: "", text: "Diff vs parent" }));
      for (const item of revisions) {
        compare.append(el("option", {
          value: item.sha, selected: item.sha === currentVal,
          text: `${item.sha.slice(0, 7)} — ${(item.subject || "commit").slice(0, 32)}`,
        }));
      }
    }
  }

  return { render };
}
