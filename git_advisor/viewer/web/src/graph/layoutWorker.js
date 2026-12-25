/** Offscreen force-layout worker with transferable TypedArray fallback and synchronous helper. */
export function forceLayout(nodesInput, edgesInput, { iterations = 120, width = 1200, height = 800, seed = 17 } = {}) {
  const n = nodesInput.length;
  const pos = new Float32Array(n * 3);
  const vel = new Float32Array(n * 3);
  const index = new Map();
  let state = seed >>> 0;
  const rand = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
  for (let i = 0; i < n; i += 1) {
    index.set(nodesInput[i].id ?? nodesInput[i], i);
    const angle = rand() * Math.PI * 2;
    const radius = 50 + rand() * Math.min(width, height) * 0.35;
    pos[i * 3] = Math.cos(angle) * radius;
    pos[i * 3 + 1] = Math.sin(angle) * radius;
    pos[i * 3 + 2] = (rand() - 0.5) * 180;
  }
  const edges = [];
  for (const edge of edgesInput || []) {
    const a = index.get(edge.source);
    const b = index.get(edge.target);
    if (a != null && b != null && a !== b) edges.push([a, b]);
  }
  const repulsion = 900;
  const spring = 0.035;
  const ideal = 90;
  const damping = 0.82;
  const steps = Math.max(1, Math.min(600, Number(iterations) || 120));
  for (let step = 0; step < steps; step += 1) {
    const cooling = 1 - step / steps * 0.75;
    for (let i = 0; i < n; i += 1) {
      let fx = 0; let fy = 0; let fz = 0;
      for (let j = 0; j < n; j += 1) {
        if (i === j) continue;
        const dx = pos[i * 3] - pos[j * 3];
        const dy = pos[i * 3 + 1] - pos[j * 3 + 1];
        const dz = pos[i * 3 + 2] - pos[j * 3 + 2];
        const d2 = dx * dx + dy * dy + dz * dz + 1;
        const f = repulsion / d2;
        fx += dx * f; fy += dy * f; fz += dz * f;
      }
      const base = i * 3;
      vel[base] = (vel[base] + fx * 0.001) * damping;
      vel[base + 1] = (vel[base + 1] + fy * 0.001) * damping;
      vel[base + 2] = (vel[base + 2] + fz * 0.001) * damping;
    }
    for (const [a, b] of edges) {
      const dx = pos[b * 3] - pos[a * 3];
      const dy = pos[b * 3 + 1] - pos[a * 3 + 1];
      const dz = pos[b * 3 + 2] - pos[a * 3 + 2];
      const dist = Math.hypot(dx, dy, dz) || 1;
      const f = (dist - ideal) * spring;
      const ax = dx / dist * f; const ay = dy / dist * f; const az = dz / dist * f;
      vel[a * 3] += ax; vel[a * 3 + 1] += ay; vel[a * 3 + 2] += az;
      vel[b * 3] -= ax; vel[b * 3 + 1] -= ay; vel[b * 3 + 2] -= az;
    }
    for (let i = 0; i < n; i += 1) {
      const base = i * 3;
      pos[base] += vel[base] * cooling;
      pos[base + 1] += vel[base + 1] * cooling;
      pos[base + 2] += vel[base + 2] * cooling;
    }
  }
  return { positions: pos, count: n };
}

export function requestWorkerLayout(nodes, edges, options = {}) {
  if (typeof Worker === "undefined") return Promise.resolve(forceLayout(nodes, edges, options));
  const worker = new Worker(new URL("./layoutWorker.js", import.meta.url), { type: "module" });
  return new Promise((resolve) => {
    let done = false;
    const finish = (value) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      worker.terminate();
      resolve(value || forceLayout(nodes, edges, options));
    };
    const timer = setTimeout(() => finish(null), 2500);
    worker.onmessage = (event) => finish(event.data);
    worker.onerror = () => finish(null);
    try {
      worker.postMessage({ nodes, edges, options });
    } catch {
      // SharedArrayBuffer/transferable unavailable: fall back to synchronous layout.
      finish(null);
    }
  });
}

if (typeof WorkerGlobalScope !== "undefined" && typeof self !== "undefined" && self instanceof WorkerGlobalScope) {
  self.onmessage = (event) => {
    const { nodes = [], edges = [], options = {} } = event.data || {};
    const { positions, count } = forceLayout(nodes, edges, options);
    self.postMessage({ positions, count }, [positions.buffer]);
  };
}
