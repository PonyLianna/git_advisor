/** Small pure formatting and download helpers shared across Vue components. */

export function middleTruncate(text: string | null | undefined, max = 46): string {
  const value = String(text ?? "");
  if (value.length <= max) return value;
  const keep = Math.max(6, Math.floor((max - 1) / 2));
  return `${value.slice(0, keep)}…${value.slice(-keep)}`;
}

export function pct(value: unknown): string {
  return value == null || Number.isNaN(Number(value)) ? "—" : `${Math.round(Number(value) * 100)}%`;
}

export function downloadText(filename: string, content: string, mime = "text/plain"): void {
  const blob = new Blob([content], { type: mime });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = filename;
  link.click();
  URL.revokeObjectURL(link.href);
}
