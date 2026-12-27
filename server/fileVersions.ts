// fileVersions.ts — the server's copy of the map-file versions the page carries
// (built by script/fileVersions.ts, staged as dist/file-versions.json).
//
// A `?v=` in an address is only a promise until it is checked: the answer is
// marked "keep for a year" only when the version asked for IS the file being
// sent. A tab opened before a release asks for the old version and gets the new
// file, so that answer must not be kept under the old name.
import fs from "fs";
import path from "path";

export interface FileVersions {
  files: Record<string, string>;
  bucket: Record<string, { v: string; etag: string }>;
}
const EMPTY: FileVersions = { files: {}, bucket: {} };
export const CC_KEEP = "public, max-age=31536000, immutable";

export function loadFileVersions(file: string): FileVersions {
  try {
    const d = JSON.parse(fs.readFileSync(file, "utf-8")) as Partial<FileVersions>;
    return { files: d.files ?? {}, bucket: d.bucket ?? {} };
  } catch { return EMPTY; } // no build beside us (tests, dev): nothing is versioned, nothing is kept long
}

let cached: FileVersions | null = null;
export function fileVersions(): FileVersions {
  return (cached ??= typeof __dirname === "string" ? loadFileVersions(path.resolve(__dirname, "file-versions.json")) : EMPTY);
}

/** May the answer for this bucket archive be kept for a year? Only when the page asked for the
 *  recorded version AND the bucket's own tag says that is what it sent. */
export function bucketAnswerIsVersion(name: string, asked: unknown, upstreamEtag: string | null, t: FileVersions = fileVersions()): boolean {
  const e = t.bucket[name.replace(/\.pmtiles$/, "")];
  return !!e && asked === e.v && (upstreamEtag ?? "").replace(/^W\//, "").replace(/"/g, "") === e.etag;
}
