// tileCacheControl.ts — how long a browser may keep a range read of a bucket
// archive served through /tiles-r2/:name (server/routes.ts), by NAME CLASS.
//
// A content-named archive (tileset contract v1: `<id>_<YYYYMMDD>t<HHMMSS>z_<8 hex>.pmtiles`,
// the name built by scripts/dataset_manifest.py archive_file_name) can never
// change under its name: a rebuild is a new name. It is cached for a year and
// marked immutable, so a repeat visit reads it from the browser for 0 ms.
//
// A fixed legacy name (power_tx.pmtiles, places.pmtiles, …) CAN be re-uploaded
// under the same name. Until 2026-12-08 the proxy sent `immutable` with a day's
// max-age for every name, so a re-upload stayed invisible for up to a day with
// no revalidation. A fixed name now gets an hour, and the browser revalidates
// with the ETag the proxy passes through (If-None-Match is forwarded upstream;
// a 304 comes back as a 304, a few hundred bytes instead of the range).
export const CONTENT_NAMED_ARCHIVE_RE = /^[a-z0-9_]+_\d{8}t\d{6}z_[0-9a-f]{8}\.pmtiles$/;
export const CC_CONTENT_NAMED = "public, max-age=31536000, immutable";
export const CC_FIXED_NAME = "public, max-age=3600";

export function isContentNamedArchive(name: string): boolean {
  return CONTENT_NAMED_ARCHIVE_RE.test(name);
}

export function tileCacheControl(name: string): string {
  return isContentNamedArchive(name) ? CC_CONTENT_NAMED : CC_FIXED_NAME;
}

/** The request headers the proxy forwards to the bucket: the byte range, and the browser's ETag check. */
export function upstreamTileHeaders(req: { range?: string | string[]; "if-none-match"?: string | string[] }): Record<string, string> {
  const h: Record<string, string> = {};
  if (req.range) h.range = String(req.range);
  if (req["if-none-match"]) h["if-none-match"] = String(req["if-none-match"]);
  return h;
}

/** Upstream statuses passed through as they are: a whole object, a range, or "not modified". */
export function passThroughTileStatus(status: number): boolean {
  return status === 200 || status === 206 || status === 304;
}
