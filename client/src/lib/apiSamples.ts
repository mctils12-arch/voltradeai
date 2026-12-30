// What the developers page shows and copies: the curl line, the address of the
// open preview, one full answer as an example, and a sample that says where it
// was cut (2026-12-28). Pure, so the page and its tests read the same words.
import type { MetaEndpoint } from "./apiMetaGuard";

/** The stand-in for a key in every line a visitor can copy. */
export const KEY_PLACEHOLDER = "YOUR_KEY";

/** A line that runs as pasted: the address is in quotes, or a shell stops at its first "&". */
export function curlLine(url: string, needsKey = true): string {
  return needsKey ? `curl -H "x-api-key: ${KEY_PLACEHOLDER}" \\\n  "${url}"` : `curl "${url}"`;
}

/** The open copy's address, with the values of the same example the curl line uses. */
export function previewUrl(e: Pick<MetaEndpoint, "preview" | "example">): string {
  const preview = e.preview ?? "";
  const query = e.example?.split("?")[1];
  return query ? `${preview.split("?")[0]}?${query}` : preview;
}

export const SAMPLE_MAX = 900;

/** JSON as text, cut after `max` characters with a line that says so. */
export function sampleText(data: unknown, max = SAMPLE_MAX): string {
  const text = JSON.stringify(data, null, 2) ?? "";
  if (text.length <= max) return text;
  return `${text.slice(0, max)}\n\nCut here. ${(text.length - max).toLocaleString("en-US")} more characters follow in the full answer.`;
}

/** The server answered, but it has nothing to show yet. */
export const isNotReady = (data: unknown): boolean =>
  !!data && typeof data === "object" && (data as { warming_up?: unknown }).warming_up === true;

/** One whole /api/v1 answer: the same wrapper on every address, the data inside it. */
// written as the JSON it documents: an answer's text, not a source shown on the map
export const WRAPPER_SAMPLE = {
  "api_version": "v1",
  "license": "the source's terms, in words",
  "attribution": "who to name when you use it",
  "resell": "ok",
  "generated_at": "2026-12-28T14:00:00.000Z",
  "disclaimer": "data as-is; not for safety-of-life use",
  "data": { count: 1, failures: [{ name: "Example Bank" }] },
};

export const ERROR_SAMPLE = { error: "days must be a number", docs: "/developers" };
