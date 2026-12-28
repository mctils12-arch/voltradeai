// fileVersions.ts — the version of each map file, so its address changes when
// and only when its bytes do.
//
// THE PROBLEM (measured 2026-12-27): the site's own map files were sent with
// "max-age=0" and a tag made from the file's DATE. Every release rebuilds the
// image, which gives every file a new date. So each visit asked again about
// files it held, and after each release every one was downloaded again though
// not a byte had changed.
//
// THE FIX: the build writes a short hash of each file into index.html (never
// cached, shipped with the files it describes; same idea as clientVersion.ts,
// so a data refresh does not rename the script bundle). The address carries it
// as ?v=, and the server lets such an address be kept for a year.
//
// With no table in the page (tests, the dev server) the plain address is used.

interface VersionTable { files?: Record<string, string>; bucket?: Record<string, string> }
type Doc = { getElementById(id: string): { textContent: string | null } | null };

export function readFileVersions(doc?: Doc | null): VersionTable {
  const d = doc ?? (typeof document !== "undefined" ? (document as unknown as Doc) : null);
  try {
    const t = d?.getElementById("vt-file-versions")?.textContent;
    const o = t ? JSON.parse(t) as VersionTable : null;
    return o && typeof o === "object" ? o : {};
  } catch { return {}; }
}

const TABLE: VersionTable = readFileVersions();

/** `/cables/submarine_cables.json` -> `/cables/submarine_cables.json?v=1a2b3c4d` */
export function versioned(path: string, table: VersionTable = TABLE): string {
  const bucket = /^\/tiles-r2\/([a-z0-9_]+)\.pmtiles$/.exec(path);
  const v = bucket ? table.bucket?.[bucket[1]] : table.files?.[path.replace(/^\//, "")] ?? table.files?.[path.replace(/^\/([^/]+\/)[^/]+$/, "$1")]; // a set's files share its version
  return v && /^[0-9a-f]{8}$/.test(v) ? `${path}?v=${v}` : path;
}
