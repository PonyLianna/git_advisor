/** Typed-JSDoc fetch client with AbortController and uniform errors. */
export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

const pending = new Map();

async function request(path, options = {}) {
  const key = `${options.method || "GET"} ${path}`;
  if (pending.has(key)) pending.get(key).abort();
  const controller = new AbortController();
  pending.set(key, controller);
  const timeout = setTimeout(() => controller.abort(), options.timeoutMs || 120000);
  try {
    const response = await fetch(path, {
      method: options.method || "GET",
      headers: options.body ? { "Content-Type": "application/json" } : undefined,
      body: options.body ? JSON.stringify(options.body) : undefined,
      signal: controller.signal,
    });
    const contentType = response.headers.get("Content-Type") || "";
    const payload = contentType.includes("application/json") ? await response.json() : await response.text();
    if (!response.ok) {
      const message = (payload && (payload.error || payload.detail)) || `Request failed (${response.status})`;
      throw new ApiError(typeof message === "string" ? message : JSON.stringify(message), response.status);
    }
    return payload;
  } finally {
    clearTimeout(timeout);
    if (pending.get(key) === controller) pending.delete(key);
  }
}

export const api = {
  get(path, params = {}) {
    const query = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== "")).toString();
    return request(query ? `${path}?${query}` : path);
  },
  post(path, body = {}) {
    return request(path, { method: "POST", body });
  },
};
