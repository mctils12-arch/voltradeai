// What a Python engine says when it cannot answer: it prints {"error": "..."}
// and exits 1, so the sentence sits on the failed command's stdout.

/** That sentence, or null when the output is anything else (a crash, a timeout). */
export function engineSentence(err: unknown): string | null {
  const out = err && typeof err === "object" ? (err as { stdout?: unknown }).stdout : null;
  if (typeof out !== "string" || !out.trim()) return null;
  try {
    const said = (JSON.parse(out) as { error?: unknown } | null)?.error;
    return typeof said === "string" && said.trim() ? said : null;
  } catch {
    return null; // cut off or not JSON: the route has its own words for that
  }
}
