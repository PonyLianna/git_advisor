/** Typed fetch client with GET coalescing, optional cancelKey aborting, and uniform errors. */

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function isAbortError(error: unknown): boolean {
  return Boolean(error && typeof error === "object" && (error as { name?: string }).name === "AbortError");
}

interface RequestOptions {
  method?: string;
  body?: unknown;
  timeoutMs?: number;
  cancelKey?: string;
}

const pending = new Map<string, AbortController>();
const inFlightGets = new Map<string, Promise<unknown>>();

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const method = (options.method || "GET").toUpperCase();
  const key = `${method} ${path}`;
  const cancelKey = options.cancelKey ?? (method !== "GET" ? key : undefined);

  if (method === "GET" && !options.cancelKey && inFlightGets.has(key)) {
    return inFlightGets.get(key) as Promise<T>;
  }
  if (cancelKey && pending.has(cancelKey)) {
    pending.get(cancelKey)?.abort();
  }
  const controller = new AbortController();
  if (cancelKey) pending.set(cancelKey, controller);
  const timeout = window.setTimeout(() => controller.abort(), options.timeoutMs ?? 120_000);

  let promise: Promise<T> | undefined;
  promise = (async (): Promise<T> => {
    try {
      const response = await fetch(path, {
        method,
        headers: options.body !== undefined ? { "Content-Type": "application/json" } : undefined,
        body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
        signal: controller.signal,
      });
      const contentType = response.headers.get("Content-Type") || "";
      const payload = contentType.includes("application/json")
        ? await response.json()
        : await response.text();
      if (!response.ok) {
        const record = payload && typeof payload === "object" ? (payload as Record<string, unknown>) : null;
        const message = record?.error ?? record?.detail ?? `Request failed (${response.status})`;
        throw new ApiError(typeof message === "string" ? message : JSON.stringify(message), response.status);
      }
      return payload as T;
    } finally {
      window.clearTimeout(timeout);
      if (cancelKey && pending.get(cancelKey) === controller) pending.delete(cancelKey);
      if (promise && inFlightGets.get(key) === promise) inFlightGets.delete(key);
    }
  })();

  if (method === "GET" && !options.cancelKey) inFlightGets.set(key, promise);
  return promise;
}

export const api = {
  get<T>(
    path: string,
    params: Record<string, string | number | boolean | null | undefined> = {},
    opts: { cancelKey?: string; timeoutMs?: number } = {},
  ): Promise<T> {
    const entries = Object.entries(params)
      .filter(([, v]) => v !== undefined && v !== null && v !== "")
      .map(([k, v]) => [k, String(v)] as [string, string]);
    const query = new URLSearchParams(entries).toString();
    return request<T>(query ? `${path}?${query}` : path, opts);
  },
  post<T>(path: string, body: unknown = {}, opts: { cancelKey?: string; timeoutMs?: number } = {}): Promise<T> {
    return request<T>(path, { method: "POST", body, ...opts });
  },
};
