/**
 * pageRelease.ts — new page files without a restart (2026-12-29, owner: "Set up
 * the server"; map updates during the day must not touch the bot).
 *
 * WHY. Every release restarts the server, and every restart cancels the bot's
 * open orders. A third of the releases change only the page.
 *
 * HOW. A second, small Railway service (Dockerfile.page, server/pageServer.ts)
 * builds the page from main and hands its files over on the private network. This
 * server looks there every PAGE_CHECK_MS. A new release is taken when
 *   - it was built beside the same server code (`server_key`, script/pageRelease.ts).
 *     A release that changes both waits for this server's own deploy, which
 *     brings its page along, so page and server never run apart;
 *   - it is not older than the page this server was built with;
 *   - it opens no new top-level address: which of those need an account is
 *     decided by the server's own lists.
 * Then the files that differ are downloaded beside the site, each is checked
 * against its hash, and the page is switched in one step (server/static.ts).
 * Everything still goes through this server: addresses, sign-in, the account
 * check and the headers are the same as before.
 *
 * WHEN SOMETHING FAILS nothing changes: the page that is up stays up, and the
 * next look tries again. After a restart the server starts with its own page and
 * takes the newer one at its first look.
 *
 * OFF: VOLTRADE_PAGE_SERVER=0 (the page this server was built with).
 */
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import type { FileVersions } from "./fileVersions";
import { version as pkgVersion } from "../package.json";

export interface PageRelease {
  v: 1;
  id: string;
  version: string;
  /** when its build began, ms */
  built_at: number;
  server_key: string;
  /** path under dist/public -> [sha256, bytes] */
  files: Record<string, [string, number]>;
  versions: FileVersions;
}

export const PAGE_CHECK_MS = 30_000;
export const PAGE_SERVER_DEFAULT = "http://voltradeai-pages.railway.internal:8080";
/** a release bigger than this waits for a deploy: it would fill the container's disk */
export const MAX_NEW_BYTES = 1_500_000_000;
/** earlier releases whose /assets/ stay up for tabs that are still open on them */
export const KEEP_EARLIER = 5;
const FILE_NAME = /^(?!\.)[A-Za-z0-9._@+-]+(\/(?!\.)[A-Za-z0-9._@+-]+)*$/;
const HASH = /^[0-9a-f]{64}$/;

export function pageServerUrl(env: Record<string, string | undefined> = process.env): string | null {
  if (/^(0|false|off|no)$/i.test((env.VOLTRADE_PAGE_SERVER ?? "").trim())) return null;
  return env.PAGE_SERVER_URL || (env.RAILWAY_ENVIRONMENT_NAME === "production" ? PAGE_SERVER_DEFAULT : null);
}

/** Tolerant of nothing: anything that is not exactly a release is refused. */
export function parseRelease(j: unknown): PageRelease | null {
  if (!j || typeof j !== "object") return null;
  const r = j as Partial<PageRelease>;
  if (r.v !== 1 || !/^[0-9a-f]{16}$/.test(r.id ?? "") || !/^[0-9A-Za-z.+-]{1,40}$/.test(r.version ?? "") || !HASH.test(r.server_key ?? "") || !Number.isFinite(r.built_at)) return null;
  if (!r.files || typeof r.files !== "object" || !r.versions?.files || !r.versions.bucket) return null;
  for (const [f, h] of Object.entries(r.files)) if (!FILE_NAME.test(f) || !Array.isArray(h) || !HASH.test(h[0]) || !Number.isSafeInteger(h[1]) || h[1] < 0) return null;
  return r.files["index.html"] ? (r as PageRelease) : null;
}

const top = (r: PageRelease) => new Set(Object.keys(r.files).map((f) => f.split("/")[0]));

/** Pure: may `next` be shown by a server built with `own`? null = yes, else why not. */
export function notForThisServer(next: PageRelease, own: PageRelease): string | null {
  if (next.server_key !== own.server_key) return "it was built beside other server code; this server's own deploy brings its page";
  if (next.built_at < own.built_at) return "it is older than the page this server was built with";
  const known = top(own), added = [...top(next)].filter((t) => !known.has(t));
  if (added.length) return `it has a new top-level address (${added.join(", ")}), which needs a deploy of this server`;
  return null;
}

/** What static.ts serves from: the files that differ from the built-in page. */
export interface PageLayer { release: PageRelease; dir: string; gone: ReadonlySet<string> }

export interface PageSource {
  /** the release in front of the built-in page; null = the built-in page alone */
  current(): PageLayer | null;
  /** releases shown before it, newest first */
  earlier(): readonly PageLayer[];
}

export interface FollowerOpts {
  base: string;
  /** the page this server was built with (dist/page-release.json) */
  own: PageRelease;
  /** where new files go; not the volume */
  workDir?: string;
  fetchFn?: typeof fetch;
  log?: (line: string) => void;
}

export interface PageFollower extends PageSource { check(): Promise<"same" | "waiting" | "switched" | "failed"> }

export function createPageFollower(o: FollowerOpts): PageFollower {
  const get = o.fetchFn ?? fetch, log = o.log ?? ((l) => console.log(`[page] ${l}`));
  const work = o.workDir ?? path.join(os.tmpdir(), "voltrade-page");
  fs.rmSync(work, { recursive: true, force: true }); // what a process before this one left
  let current: PageLayer | null = null, seen = o.own.id, said = "", busy = false;
  let earlier: PageLayer[] = [];
  const say = (line: string) => { if (line !== said) { said = line; log(line); } };

  async function fetchFile(r: PageRelease, file: string, to: string): Promise<void> {
    const [sha, size] = r.files[file];
    await fs.promises.mkdir(path.dirname(to), { recursive: true });
    const have = [current, ...earlier].find((l) => l && l.release.files[file]?.[0] === sha && fs.existsSync(path.join(l.dir, file)));
    if (have) return fs.promises.copyFile(path.join(have.dir, file), to);
    const res = await get(`${o.base}/file/${r.id}/${file}`, { signal: AbortSignal.timeout(120_000) });
    if (!res.ok || !res.body) throw new Error(`${file}: HTTP ${res.status}`);
    const h = createHash("sha256");
    let n = 0;
    await pipeline(Readable.fromWeb(res.body as Parameters<typeof Readable.fromWeb>[0]), async function* (src: AsyncIterable<Buffer>) {
      for await (const b of src) {
        n += b.length;
        if (n > size) throw new Error(`${file}: longer than the release says`);
        h.update(b);
        yield b;
      }
    }, fs.createWriteStream(to));
    if (n !== size || h.digest("hex") !== sha) throw new Error(`${file}: not the file the release names`);
  }

  async function take(r: PageRelease): Promise<void> {
    const changed = Object.keys(r.files).filter((f) => o.own.files[f]?.[0] !== r.files[f][0]);
    const bytes = changed.reduce((s, f) => s + r.files[f][1], 0);
    if (bytes > MAX_NEW_BYTES) throw new Error(`${Math.round(bytes / 1e6)} MB of new files is over the limit; it needs a deploy of this server`);
    const part = path.join(work, `${r.id}.part`), dir = path.join(work, r.id);
    await fs.promises.rm(part, { recursive: true, force: true });
    await fs.promises.rm(dir, { recursive: true, force: true });
    await fs.promises.mkdir(part, { recursive: true });
    const queue = [...changed];
    // two at a time: this process also runs the bot. After a failure wait for the other one to end:
    // it still writes into this folder, which the next look clears and fills again
    const ended = await Promise.allSettled([0, 1].map(async () => { for (let f = queue.pop(); f; f = queue.pop()) { try { await fetchFile(r, f, path.join(part, f)); } catch (e) { queue.length = 0; throw e; } } }));
    const bad = ended.find((e) => e.status === "rejected");
    if (bad) throw bad.reason;
    await fs.promises.rename(part, dir);
    const gone = new Set(Object.keys(o.own.files).filter((f) => !r.files[f] && !f.startsWith("assets/")).map((f) => `/${f}`));
    if (current) earlier = [current, ...earlier];
    current = { release: r, dir, gone };
    const old = earlier.splice(KEEP_EARLIER);
    for (const l of old) if (l.dir !== dir) await fs.promises.rm(l.dir, { recursive: true, force: true });
    say(`now showing v${r.version}: ${changed.length} files, ${(bytes / 1e6).toFixed(1)} MB, taken without a restart (this server is v${pkgVersion})`);
  }

  return {
    current: () => current,
    earlier: () => earlier,
    async check() {
      if (busy) return "same";
      busy = true;
      try {
        const res = await get(`${o.base}/release?have=${seen}`, { signal: AbortSignal.timeout(20_000) });
        if (res.status === 204) return "same";
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const r = parseRelease(await res.json());
        if (!r) throw new Error("the page server's answer is not a release");
        if (r.id === (current?.release.id ?? o.own.id)) { seen = r.id; return "same"; }
        const why = notForThisServer(r, o.own);
        if (why) { seen = r.id; say(`v${r.version} is not shown: ${why}`); return "waiting"; }
        await take(r);
        seen = r.id;
        return "switched";
      } catch (e) {
        say(`the page stays as it is: ${e instanceof Error ? e.message : String(e)}`);
        return "failed";
      } finally { busy = false; }
    },
  };
}

export function readRelease(file: string): PageRelease | null {
  try { return parseRelease(JSON.parse(fs.readFileSync(file, "utf8"))); } catch { return null; } // no build beside us (tests, dev)
}

let active: PageFollower | null = null;
/** The version of the page visitors get now. A tab compares its own with it (client/src/lib/clientVersion.ts). */
export const pageVersion = (): string => active?.current()?.release.version ?? pkgVersion;

/** Start looking. Returns what static.ts serves from, or null when there is nothing to follow. */
export function startPageFollower(distDir: string, env: Record<string, string | undefined> = process.env): PageSource | null {
  const base = pageServerUrl(env), own = readRelease(path.join(distDir, "page-release.json"));
  if (!base || !own) return null;
  const f = (active = createPageFollower({ base, own }));
  void f.check();
  setInterval(() => { void f.check(); }, PAGE_CHECK_MS).unref?.();
  return f;
}
