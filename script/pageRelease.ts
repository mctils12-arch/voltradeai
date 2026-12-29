// pageRelease.ts — what a build of the page is made of (2026-12-29).
//
// dist/page-release.json: the page's version, every file of dist/public with its
// hash, and `server_key`, a hash of every file that would redeploy the main
// server (ops/railway_watch_patterns.txt). Two builds with the same key were made
// beside the same server code, so the page of one is safe on the server of the
// other. Written by both builds: the main server's own copy (what it starts with)
// and the page server's (what it hands over). Read by server/pageRelease.ts.
import { createHash } from "node:crypto";
import { readFileSync, readdirSync, statSync } from "node:fs";
import path from "node:path";
import { computeFileVersions } from "./fileVersions";
import type { PageRelease } from "../server/pageRelease";

/** gitignore order: the last pattern that matches a file decides. "!" skips. */
export function watchRules(text: string): (file: string) => boolean {
  const rules = text.split("\n").map((l) => l.trim()).filter((l) => l && !l.startsWith("#")).map((p) => {
    const body = p.replace(/^!/, "").replace(/^\//, "").split(/(\*\*\/|\*\*|\*)/).map((part) =>
      part === "**/" ? "(?:.*/)?" : part === "**" ? ".*" : part === "*" ? "[^/]*" : part.replace(/[.+?^${}()|[\]\\]/g, "\\$&")).join("");
    return { skip: p.startsWith("!"), re: new RegExp(`^${body}$`) };
  });
  return (file) => {
    let on = false;
    for (const r of rules) if (r.re.test(file)) on = !r.skip;
    return on;
  };
}

/** made by the build itself or by the machine, never part of a release */
const NOT_SOURCE = new Set(["node_modules", "dist", ".git", "__pycache__", ".visual", ".bt_cache"]);

export function listFiles(root: string, dir = ""): string[] {
  const out: string[] = [];
  for (const e of readdirSync(path.join(root, dir), { withFileTypes: true })) {
    if (!dir ? NOT_SOURCE.has(e.name) : e.name === "__pycache__") continue;
    const rel = dir ? `${dir}/${e.name}` : e.name;
    if (e.isDirectory()) out.push(...listFiles(root, rel)); else if (e.isFile()) out.push(rel);
  }
  return out.sort();
}

const hash = (b: Buffer | string) => createHash("sha256").update(b).digest("hex");

export function serverKey(root: string): string {
  const deploys = watchRules(readFileSync(path.join(root, "ops/railway_watch_patterns.txt"), "utf8"));
  return hash(listFiles(root).filter(deploys).map((f) => `${f} ${hash(readFileSync(path.join(root, f)))}\n`).join(""));
}

export function computePageRelease(root: string, builtAt: number): PageRelease {
  const pub = path.join(root, "dist/public"), files: PageRelease["files"] = {};
  for (const f of listFiles(pub)) files[f] = [hash(readFileSync(path.join(pub, f))), statSync(path.join(pub, f)).size];
  const { version } = JSON.parse(readFileSync(path.join(root, "package.json"), "utf8")) as { version: string };
  const server_key = serverKey(root), versions = computeFileVersions(root);
  return { v: 1, id: hash(JSON.stringify([version, server_key, files, versions])).slice(0, 16), version, built_at: builtAt, server_key, files, versions };
}
