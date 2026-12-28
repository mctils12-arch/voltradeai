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
    for (const name of readdirSync(dir).sort()) {
      const f = path.join(dir, name);
      if (!statSync(f).isFile()) continue;
      files[`${folder}/${name}`] = createHash("sha256").update(readFileSync(f)).digest("hex").slice(0, 8);
    }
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

/** the page's copy: hashes only */
export function pageTable(v: FileVersions): string {
  return JSON.stringify({ files: v.files, bucket: Object.fromEntries(Object.entries(v.bucket).map(([k, b]) => [k, b.v])) });
}
