// fileVersions.ts — the version of every map file a page may ask for by a fixed
// name: the first 8 hex digits of its sha256. Written into index.html
// (vite.config.ts, read by client/src/lib/fileVersions.ts) and into
// dist/file-versions.json (script/build.ts, read by server/fileVersions.ts), from
// this one function, so page and server can never disagree.
//
//   files   client/public files, hashed here
//   bucket  archives in the tiles bucket under a fixed name: the hash and the
//           bucket's own tag as recorded in datacore/dataset_manifests.json.
//           The server compares that tag with what the bucket answers, so an
//           archive replaced without its manifest is simply not kept long.
import { createHash } from "node:crypto";
import { readFileSync, readdirSync, statSync, existsSync } from "node:fs";
import path from "node:path";

/** client/public folders whose files are fetched by a fixed name. The rules in
 *  client/src/lib/deviceStore/rules.ts name the same folders (test). */
export const VERSIONED_FOLDERS = ["tiles", "cables", "airspace", "datacenters", "platforms", "ocean", "tz", "space", "space/moon", "space/moon/relief", "models"] as const;

/** Folders of many small files that ship as one set (the 3D craft): every file
 *  carries the set's one version, and the page lists the folder once, because a
 *  line per file would put kilobytes into every page load. */
export const SET_FOLDERS: readonly string[] = ["models"];

export interface FileVersions {
  files: Record<string, string>;
  bucket: Record<string, { v: string; etag: string }>;
}

export function computeFileVersions(root: string): FileVersions {
  const files: Record<string, string> = {};
  const pub = path.join(root, "client", "public");
  for (const folder of VERSIONED_FOLDERS) {
    const dir = path.join(pub, folder);
    if (!existsSync(dir)) continue;
    const names = readdirSync(dir).sort().filter((name) => statSync(path.join(dir, name)).isFile());
    const hashes = names.map((name) => createHash("sha256").update(readFileSync(path.join(dir, name))).digest("hex"));
    const set = SET_FOLDERS.includes(folder) ? createHash("sha256").update(names.map((n, i) => `${n} ${hashes[i]}\n`).join("")).digest("hex") : null;
    names.forEach((name, i) => { files[`${folder}/${name}`] = (set ?? hashes[i]).slice(0, 8); });
  }
  const bucket: FileVersions["bucket"] = {};
  const doc = JSON.parse(readFileSync(path.join(root, "datacore", "dataset_manifests.json"), "utf-8")) as {
    datasets: Record<string, { artifacts?: { path: string; sha256?: string; etag?: string }[] }>;
  };
  for (const d of Object.values(doc.datasets)) for (const a of d.artifacts ?? []) {
    const m = /^r2:voltrade-tiles\/tiles\/([a-z0-9_]+)\.pmtiles$/.exec(a.path);
    if (!m || /_\d{8}t\d{6}z_[0-9a-f]{8}$/.test(m[1])) continue; // a content-named archive is its own version
    if (/^[0-9a-f]{64}$/.test(a.sha256 ?? "") && a.etag) bucket[m[1]] = { v: a.sha256!.slice(0, 8), etag: a.etag };
  }
  return { files, bucket };
}

/** the page's copy: hashes only, one "folder/" line for a set */
export function pageTable(v: FileVersions): string {
  const files: Record<string, string> = {};
  for (const [name, hash] of Object.entries(v.files)) {
    const folder = name.slice(0, name.indexOf("/"));
    files[SET_FOLDERS.includes(folder) ? `${folder}/` : name] = hash;
  }
  return JSON.stringify({ files, bucket: Object.fromEntries(Object.entries(v.bucket).map(([k, b]) => [k, b.v])) });
}
