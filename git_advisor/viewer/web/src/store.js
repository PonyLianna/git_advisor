/** Single reactive state store (EventTarget), no globals. */
export const initialState = {
  theme: "dark",
  database: "",
  source: null,
  revisions: [],
  revision: null,
  graph: null,
  selectedNode: null,
  freshness: null,
  scip: { covered_files: 0, enabled: false },
  report: null,
  overlay: { gods: false, bridges: false, cycles: false, blast: false },
  readOnly: false,
  job: { status: "idle" },
};

export class Store extends EventTarget {
  constructor(seed = {}) {
    super();
    this.state = { ...initialState, ...seed };
  }

  get() {
    return this.state;
  }

  update(patch) {
    this.state = { ...this.state, ...patch };
    this.dispatchEvent(new CustomEvent("change", { detail: patch }));
  }

  on(listener) {
    this.addEventListener("change", (event) => listener(this.state, event.detail));
    return () => this.removeEventListener("change", listener);
  }
}

export const store = new Store();
