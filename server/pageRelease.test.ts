// pageRelease — new page files without a restart (2026-12-29).
// Run: npx tsx --test server/pageRelease.test.ts
import { afterEach, test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import type { AddressInfo } from "node:net";
import os from "node:os";
import path from "node:path";
import express from "express";
import { createPageFollower, KEEP_EARLIER, notForThisServer, pageServerUrl, pageVersion, parseRelease, PAGE_SERVER_DEFAULT, type PageRelease } from "./pageRelease";
import { createPageServer } from "./pageServer";
import { serveStatic } from "./static";
import { listFiles, watchRules } from "../script/pageRelease";

const sha = (s: string | Buffer) => createHash("sha256").update(s).digest("hex");
const KEY = sha("the server's code"), MIN = 60_000;
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "vt-page-"));
process.on("exit", () => fs.rmSync(tmp, { recursive: true, force: true }));
let n = 0;
/** what a test opened is closed when it ends, also when it fails: one server left open keeps the whole run waiting */
const open: http.Server[] = [];
afterEach(async () => { for (const srv of open.splice(0)) { srv.closeAllConnections(); await new Promise((ok) => srv.close(ok)); } });

/** a dist folder as a build leaves it */
function dist(version: string, files: Record<string, string>, over: Partial<PageRelease> = {}): { dir: string; release: PageRelease } {
  const dir = path.join(tmp, `dist${n++}`);
  const all = { "index.html": `<!doctype html><title>${version}</title>`, ...files };
  for (const [f, text] of Object.entries(all)) { fs.mkdirSync(path.dirname(path.join(dir, "public", f)), { recursive: true }); fs.writeFileSync(path.join(dir, "public", f), text); }
  const table = Object.fromEntries(Object.entries(all).map(([f, t]) => [f, [sha(t), Buffer.byteLength(t)] as [string, number]]));
  const versions = { files: Object.fromEntries(Object.entries(all).filter(([f]) => f.startsWith("tiles/")).map(([f, t]) => [f, sha(t).slice(0, 8)])), bucket: {} };
  const release: PageRelease = { v: 1, id: sha(version + JSON.stringify(table)).slice(0, 16), version, built_at: 1000 + n, server_key: KEY, files: table, versions, ...over };
  fs.writeFileSync(path.join(dir, "page-release.json"), JSON.stringify(release));
  fs.writeFileSync(path.join(dir, "file-versions.json"), JSON.stringify(versions));
  return { dir, release };
}
async function listen(h: http.Server | express.Express): Promise<{ base: string }> {
  const srv = h instanceof http.Server ? h : http.createServer(h);
  await new Promise<void>((ok) => srv.listen(0, "127.0.0.1", ok));
  open.push(srv);
  return { base: `http://127.0.0.1:${(srv.address() as AddressInfo).port}` };
}
/** a main server on `own` and a page server whose build can be replaced */
async function site(own: ReturnType<typeof dist>, gate?: express.RequestHandler) {
  let page: http.Server | null = null;
  const pages = await listen(http.createServer((q, r) => { if (page) page.emit("request", q, r); else { r.statusCode = 502; r.end(); } }));
  const lines: string[] = [], workDir = path.join(tmp, `work${n++}`);
  fs.mkdirSync(path.join(workDir, "left-behind"), { recursive: true });
  const follower = createPageFollower({ base: pages.base, own: own.release, workDir, log: (l) => lines.push(l) });
  assert.equal(fs.existsSync(path.join(workDir, "left-behind")), false, "files of a process before this one are cleared");
  const app = express();
  if (gate) app.use(gate);
  serveStatic(app, path.join(own.dir, "public"), follower);
  const main = await listen(app);
  const text = async (p: string) => { const r = await fetch(main.base + p); return `${r.status} ${await r.text()}`; };
  return { follower, lines, main, text, build: (d: ReturnType<typeof dist> | null) => { page = d && createPageServer(d.dir); } };
}

test("a new page is shown without a restart: changed files new, the others as they were, old scripts still there for open tabs", async () => {
  const own = dist("1.0.1", { "assets/app-aaa.js": "one", "tiles/roads.pmtiles": "ROADS-0123456789", "tiles/places.pmtiles": "PLACES", "models/a.glb": "A", "old.png": "old" });
  const s = await site(own);
  assert.equal(await s.text("/data"), "200 <!doctype html><title>1.0.1</title>");
  const next = dist("1.0.2", { "assets/app-bbb.js": "two", "tiles/roads.pmtiles": "ROADS-0123456789", "tiles/places.pmtiles": "PLACES, NEW", "models/a.glb": "A" });
  s.build(next);
  assert.equal(await s.follower.check(), "switched");
  assert.equal(await s.text("/"), "200 <!doctype html><title>1.0.2</title>");
  assert.equal(await s.text("/data/deep/link"), "200 <!doctype html><title>1.0.2</title>");
  assert.equal(await s.text("/assets/app-bbb.js"), "200 two");
  assert.equal(await s.text("/assets/app-aaa.js"), "200 one", "a tab still open on the old page finds its script");
  assert.equal(await s.text("/tiles/places.pmtiles"), "200 PLACES, NEW");
  assert.equal(await s.text("/old.png"), "404 Not found", "a file that left the page is gone");
  // only what differs was fetched, and headers and ranges are the built-in page's
  assert.deepEqual(listFiles(s.follower.current()!.dir), ["assets/app-bbb.js", "index.html", "tiles/places.pmtiles"]);
  const v = next.release.versions.files["tiles/places.pmtiles"];
  const r = await fetch(`${s.main.base}/tiles/places.pmtiles?v=${v}`, { headers: { range: "bytes=0-5" } });
  assert.deepEqual([r.status, await r.text(), r.headers.get("etag")], [206, "PLACES", `"${v}"`]);
  assert.match(r.headers.get("cache-control") ?? "", /immutable, no-transform/);
  const kept = await fetch(`${s.main.base}/tiles/roads.pmtiles?v=${own.release.versions.files["tiles/roads.pmtiles"]}`, { headers: { range: "bytes=0-4" } });
  assert.deepEqual([kept.status, await kept.text()], [206, "ROADS"]);
  assert.match(kept.headers.get("cache-control") ?? "", /immutable/);
  assert.equal((await fetch(`${s.main.base}/`)).headers.get("cache-control"), "no-cache, no-store, must-revalidate");
  assert.equal(await s.follower.check(), "same");
  assert.match(s.lines.join("\n"), /now showing v1\.0\.2: 3 files/);
});

test("compressed files: the new one in front, never the old one beside a new original", async () => {
  const own = dist("1.0.1", { "cables/a.json": "old", "cables/a.json.br": "OLD-BR", "cables/b.json": "b", "cables/b.json.br": "B-BR" });
  const s = await site(own);
  const raw = (p: string) => new Promise<string>((ok, no) => http.get(s.main.base + p, { headers: { "accept-encoding": "br" } }, (r) => { let t = ""; r.on("data", (d) => { t += d; }).on("end", () => ok(`${r.headers["content-encoding"] ?? "plain"} ${t}`)); }).on("error", no));
  assert.equal(await raw("/cables/a.json"), "br OLD-BR");
  s.build(dist("1.0.2", { "cables/a.json": "new, too short to compress", "cables/b.json": "b", "cables/b.json.br": "B-BR" }));
  assert.equal(await s.follower.check(), "switched");
  assert.equal(await raw("/cables/a.json"), "plain new, too short to compress");
  assert.equal(await raw("/cables/b.json"), "br B-BR");
});

test("a page built beside other server code, an older one, or one with a new top-level address waits for a deploy", async () => {
  const own = dist("1.0.5", { "tiles/a.json": "a" });
  const s = await site(own);
  for (const [d, why] of [
    [dist("1.0.6", { "tiles/a.json": "b" }, { server_key: sha("other code") }), /other server code/],
    [dist("1.0.4", { "tiles/a.json": "b" }, { built_at: 1 }), /older than the page/],
    [dist("1.0.7", { "tiles/a.json": "b", "secret/x.json": "x" }), /new top-level address \(secret\)/],
  ] as const) {
    s.build(d);
    assert.equal(await s.follower.check(), "waiting");
    assert.match(s.lines.at(-1) ?? "", why);
    assert.equal(await s.text("/tiles/a.json"), "200 a");
    assert.equal(await s.follower.check(), "same", "it is not fetched again while it waits");
  }
  assert.equal(notForThisServer(own.release, own.release), null);
});

test("when anything goes wrong the page that is up stays up, and the next look tries again", async () => {
  const own = dist("1.0.1", { "tiles/a.json": "a" });
  const s = await site(own);
  assert.equal(await s.follower.check(), "failed", "the page server is down");
  const next = dist("1.0.2", { "tiles/a.json": "the new file" });
  s.build(next);
  // the file on the page server is not the one its list names: same length, other bytes
  fs.writeFileSync(path.join(next.dir, "public/tiles/a.json"), "the bad file");
  assert.equal(await s.follower.check(), "failed");
  assert.match(s.lines.at(-1) ?? "", /not the file the release names/);
  assert.equal(await s.text("/tiles/a.json"), "200 a");
  assert.equal(await s.text("/"), "200 <!doctype html><title>1.0.1</title>");
  fs.rmSync(path.join(next.dir, "public/tiles/a.json"));
  assert.equal(await s.follower.check(), "failed");
  assert.equal(s.follower.current(), null);
  fs.writeFileSync(path.join(next.dir, "public/tiles/a.json"), "the new file");
  assert.equal(await s.follower.check(), "switched");
  assert.equal(await s.text("/tiles/a.json"), "200 the new file");
  s.build(null);
  assert.equal(await s.follower.check(), "failed");
  assert.equal(await s.text("/tiles/a.json"), "200 the new file", "the page server going away changes nothing");
});

test("a failed look ends only when its other download has: the next one, at once, finds nobody else in its folder", async () => {
  const own = dist("1.0.1", { "tiles/a.json": "a" }), next = dist("1.0.2", { "tiles/a.json": "new" });
  const p = await listen(createPageServer(next.dir));
  let broken = true, slow = 0;
  const fetchFn = (async (url: string, init?: RequestInit) => {
    if (broken && url.endsWith("/tiles/a.json")) return new Response("", { status: 500 });
    if (broken && url.endsWith("/index.html")) { slow++; await new Promise((ok) => setTimeout(ok, 100)); slow--; }
    return fetch(url, init);
  }) as typeof fetch;
  const f = createPageFollower({ base: p.base, own: own.release, workDir: path.join(tmp, `work${n++}`), fetchFn, log: () => {} });
  assert.equal(await f.check(), "failed");
  assert.equal(slow, 0, "a download of the failed look is still running");
  broken = false;
  assert.equal(await f.check(), "switched");
});

test("page after page: going back works, and the scripts of the last few stay", async () => {
  const own = dist("1.0.0", { "assets/s-0.js": "0" });
  const s = await site(own);
  const built = Array.from({ length: KEEP_EARLIER + 3 }, (_, i) => dist(`1.0.${i + 1}`, { [`assets/s-${i + 1}.js`]: String(i + 1) }));
  for (const b of built) { s.build(b); assert.equal(await s.follower.check(), "switched"); }
  const last = built.length;
  assert.equal(await s.text(`/assets/s-${last}.js`), `200 ${last}`);
  assert.equal(await s.text(`/assets/s-${last - KEEP_EARLIER}.js`), `200 ${last - KEEP_EARLIER}`);
  assert.equal(await s.text("/assets/s-1.js"), "404 Not found");
  assert.equal(await s.text("/assets/s-0.js"), "200 0", "the built-in page's own");
  s.build(built[last - 2]);
  assert.equal(await s.follower.check(), "switched", "the page server put back to an earlier build");
  assert.equal(await s.text("/"), `200 <!doctype html><title>1.0.${last - 1}</title>`);
  s.build(own);
  assert.equal(await s.follower.check(), "switched", "back to the built-in page");
  assert.equal(await s.text("/"), "200 <!doctype html><title>1.0.0</title>");
});

test("the account check stands in front of new files as it does of old ones", async () => {
  // the shape of the site's gate: map folders need an account, by address, before any file is looked up
  const gate: express.RequestHandler = (q, r, next) => (/^\/tiles(\/|$)/i.test(decodeURIComponent(q.path)) && q.headers.cookie !== "in=1" ? void r.status(401).end("sign in") : next());
  const s = await site(dist("1.0.1", { "tiles/a.json": "a" }), gate);
  s.build(dist("1.0.2", { "tiles/a.json": "new", "tiles/b.json": "b" }));
  assert.equal(await s.follower.check(), "switched");
  for (const p of ["/tiles/a.json", "/tiles/b.json", "/%74iles/b.json"]) assert.equal(await s.text(p), "401 sign in", p);
  assert.equal(await (await fetch(`${s.main.base}/tiles/b.json`, { headers: { cookie: "in=1" } })).text(), "b");
});

test("the page server gives out its list and the files on it, and nothing else", async () => {
  const d = dist("1.0.1", { "tiles/a.json": "a" });
  fs.writeFileSync(path.join(d.dir, "public/not-listed.txt"), "no");
  const p = await listen(createPageServer(d.dir)), id = d.release.id;
  const at = async (url: string, method = "GET") => (await fetch(p.base + url, { method })).status;
  assert.equal(await at("/api/page_health"), 200);
  assert.equal(await at("/release"), 200);
  assert.equal(await at(`/release?have=${id}`), 204);
  assert.equal(await at(`/file/${id}/tiles/a.json`), 200);
  for (const u of ["/", "/health", "/file/", `/file/${id}/`, `/file/${id}/not-listed.txt`, `/file/${id}/..%2fpage-release.json`, `/file/${id}/constructor`, `/file/0000000000000000/tiles/a.json`, "/page-release.json"]) assert.equal(await at(u), 404, u);
  assert.equal(await at("/release", "POST"), 405);
});

test("a release is taken exactly or not at all", () => {
  const { release: ok } = dist("1.0.1", { "tiles/a.json": "a" });
  assert.ok(parseRelease(ok));
  const file = (f: string) => ({ ...ok, files: { ...ok.files, [f]: [sha("x"), 1] } });
  for (const bad of [null, [], {}, { ...ok, v: 2 }, { ...ok, id: "../../x" }, { ...ok, server_key: "" }, { ...ok, built_at: "now" }, { ...ok, versions: undefined }, { ...ok, files: {} },
    file("../x"), file("a/../../x"), file("/etc/x"), file("a\\..\\x"), file("%2e%2e/x"), file(".env"), file("a//b"), { ...ok, files: { ...ok.files, "a.js": ["short", 1] } }, { ...ok, files: { ...ok.files, "a.js": [sha("x"), -1] } }]) assert.equal(parseRelease(bad), null, JSON.stringify(bad)?.slice(-80));
});

test("where it looks: Railway's private address in production, nowhere elsewhere, off with one switch", () => {
  assert.equal(pageServerUrl({}), null);
  assert.equal(pageServerUrl({ RAILWAY_ENVIRONMENT_NAME: "production" }), PAGE_SERVER_DEFAULT);
  assert.match(PAGE_SERVER_DEFAULT, /^http:\/\/[a-z-]+\.railway\.internal:\d+$/);
  assert.equal(pageServerUrl({ RAILWAY_ENVIRONMENT_NAME: "production", VOLTRADE_PAGE_SERVER: "0" }), null);
  assert.equal(pageServerUrl({ PAGE_SERVER_URL: "http://127.0.0.1:1" }), "http://127.0.0.1:1");
  assert.match(pageVersion(), /^\d+\.\d+\.\d+$/, "with nothing to follow it is this server's own version");
});

test("watch rules: gitignore order, the last match decides", () => {
  const on = watchRules("# note\n**\n!/a/**\n!/*.md\n!/**/*.test.ts\n/a/keep.ts\n");
  for (const [f, want] of [["x.ts", true], ["a/b/c.ts", false], ["a/keep.ts", true], ["n.md", false], ["b/n.md", true], ["b/c/d.test.ts", false], ["d.test.ts", false]] as const) assert.equal(on(f), want, f);
});
