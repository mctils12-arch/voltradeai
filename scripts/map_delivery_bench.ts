// map_delivery_bench.ts — what a visitor downloads on a first visit, a repeat
// visit, and the visit after a release: before and after the 2026-12-27 change.
//
//   git show <old commit>:server/static.ts > server/_static_before.ts
//   npx tsx scripts/map_delivery_bench.ts [server/_static_before.ts]
//
// It runs the real static server (compression included) on the built dist/ and,
// for the last column, the built worker. The browser's own cache is a small
// model of the standard's rules: keep an answer for max-age, then ask again with
// its tag; "no-store" (the map library on Chrome for Windows) keeps nothing.
// The terrain bucket is a stand-in that answers like the real one (a tag, no
// Cache-Control). Byte and request counts are exact; it does not time a network.
import { cpSync, existsSync, mkdtempSync, readFileSync, readdirSync, statSync, utimesSync } from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import compression from "compression";
import express from "express";
import { MemoryCaches } from "../client/src/lib/deviceStore/memoryCaches";
import { serveStatic } from "../server/static";
import { loadFileVersions } from "../server/fileVersions";

const DIST = path.resolve("dist");
const before = process.argv[2] ? (await import(path.resolve(process.argv[2]))) as { serveStatic: typeof serveStatic } : null;
const table = loadFileVersions(path.join(DIST, "file-versions.json")).files;

/** one map session: the app, five layers, 40 tiles of each archive, 3D terrain, the Moon picture */
const asset = (re: RegExp) => "/assets/" + readdirSync(path.join(DIST, "public/assets")).filter((n) => re.test(n)).sort((a, b) => statSync(path.join(DIST, "public/assets", b)).size - statSync(path.join(DIST, "public/assets", a)).size)[0];
interface Item { url: string; range?: string; lib?: boolean; terrain?: boolean }
const session: Item[] = [
  { url: asset(/^index-.*\.js$/) }, { url: asset(/^maplibre.*\.js$/) }, { url: asset(/^index-.*\.css$/) },
  ...["cables/submarine_cables.json", "cables/submarine_cables_extra.json", "airspace/class_airspace.json", "datacenters/data_centers.json", "platforms/offshore_platforms.json", "space/moon_8k.jpg", "space/8k_stars_milky_way.jpg"].map((f) => ({ url: "/" + f })),
  ...["places", "roads_us", "pipelines", "dams"].flatMap((n) => {
    const size = statSync(path.join(DIST, "public/tiles", n + ".pmtiles")).size, step = Math.floor((size - 60_000) / 40);
    return [{ url: `/tiles/${n}.pmtiles`, range: "bytes=0-16383", lib: true }, ...Array.from({ length: 40 }, (_, i) => ({ url: `/tiles/${n}.pmtiles`, range: `bytes=${20_000 + i * step}-${20_000 + i * step + 24_999}`, lib: true }))];
  }),
  ...Array.from({ length: 80 }, (_, i) => ({ url: `/elevation-tiles-prod/terrarium/12/${1100 + i % 10}/${1600 + Math.floor(i / 10)}.png`, terrain: true })),
];
const TERRAIN = Buffer.alloc(95_000, 3); // median size of a real z12 terrain tile

async function listen(app: http.RequestListener) {
  const s = http.createServer(app); await new Promise<void>((r) => s.listen(0, "127.0.0.1", () => r()));
  return { base: `http://127.0.0.1:${(s.address() as { port: number }).port}`, close: () => { s.closeAllConnections(); s.close(); } };
}
const agent = new http.Agent({ keepAlive: true, maxSockets: 1 });
function wire(url: string, headers: Record<string, string>): Promise<{ status: number; headers: http.IncomingHttpHeaders; body: Buffer }> {
  return new Promise((ok, no) => http.get(url, { headers, agent }, (r) => { const c: Buffer[] = []; r.on("data", (d) => c.push(d)); r.on("end", () => ok({ status: r.statusCode!, headers: r.headers, body: Buffer.concat(c) })); r.on("error", no); }).on("error", no));
}

interface Tally { requests: number; bytes: number; ms: number }
async function run(name: string, serve: typeof serveStatic, versioned: boolean, windows: boolean, useStore: boolean) {
  const root = mkdtempSync(path.join(os.tmpdir(), "vt-bench-"));
  cpSync(DIST, root, { recursive: true, filter: (f) => !f.includes("city3d") && !f.includes("datacore") && (versioned || !f.endsWith(".br")) });
  const app = express(); app.use(compression()); serve(app, path.join(root, "public"));
  const site = await listen(app);
  const bucket = await listen((q, r) => { if (q.headers["if-none-match"] === '"t"') { r.writeHead(304); r.end(); return; } r.writeHead(200, { etag: '"t"', "content-type": "image/png", "content-length": TERRAIN.length }); r.end(TERRAIN); });
  const http1 = new Map<string, { until: number; etag?: string; res: { status: number; headers: http.IncomingHttpHeaders; body: Buffer } }>();
  let day = 0, t: Tally = { requests: 0, bytes: 0, ms: 0 };
  /** the browser's own cache */
  const browser = async (url: string, range: string | undefined, noStore: boolean) => {
    const k = `${url}|${range ?? ""}`, held = noStore ? undefined : http1.get(k);
    if (held && held.until > day) return held.res;
    const h: Record<string, string> = { "accept-encoding": range ? "identity" : "gzip, deflate, br" };
    if (range) h.range = range;
    if (held?.etag) h["if-none-match"] = held.etag;
    const t0 = performance.now(), res = await wire(url, h);
    t.requests++; t.bytes += res.body.length; t.ms += performance.now() - t0;
    if (res.status === 304 && held) return held.res;
    const age = Number(/max-age=(\d+)/.exec(res.headers["cache-control"] ?? "")?.[1] ?? 0) / 86400;
    if (!noStore) http1.set(k, { until: day + age, etag: res.headers.etag, res });
    return res;
  };
  let onFetch: ((e: Record<string, unknown>) => void) | null = null;
  const caches = new MemoryCaches();
  if (useStore) {
    const scope = { location: new URL(site.base), caches, navigator: { storage: { estimate: async () => ({ quota: 2e10 }) } }, clients: { claim: async () => {} }, skipWaiting: async () => {}, addEventListener: (n: string, f: typeof onFetch) => { if (n === "fetch") onFetch = f; } };
    const net = async (r: Request) => {
      const a = await browser(r.url.replace("https://s3.amazonaws.com", bucket.base), r.headers.get("range") ?? undefined, r.cache === "no-store");
      const h = new Headers();
      for (const [k, v] of Object.entries(a.headers)) if (v && k !== "content-encoding" && k !== "content-length") h.set(k, String(v));
      return new Response(new Uint8Array(a.body), { status: a.status, headers: h });
    };
    new Function("self", "fetch", readFileSync(path.join(DIST, "public/sw.js"), "utf-8"))(scope, net); // the built worker itself
  }
  const out: Record<string, Tally> = {};
  for (const visit of ["first", "next day", "after a release"]) {
    day++; t = { requests: 0, bytes: 0, ms: 0 };
    if (visit === "after a release") { // a release re-dates every file
      const walk = (d: string) => { for (const e of readdirSync(d, { withFileTypes: true })) { const f = path.join(d, e.name); if (e.isDirectory()) walk(f); else utimesSync(f, new Date(), new Date(Date.now() + 9e7)); } };
      walk(path.join(root, "public"));
    }
    for (const it of session) {
      const v = versioned ? table[it.url.slice(1)] : undefined;
      const noStore = !!it.lib && windows;
      const url = it.terrain ? `https://s3.amazonaws.com${it.url}` : `${site.base}${it.url}${v ? `?v=${v}` : ""}`;
      if (onFetch) {
        let ans: Promise<Response> | null = null; const waits: Promise<unknown>[] = [];
        (onFetch as (e: Record<string, unknown>) => void)({ request: new Request(url, { headers: it.range ? { range: it.range } : {}, cache: noStore ? "no-store" : "default" }), respondWith: (p: Promise<Response>) => { ans = p; }, waitUntil: (p: Promise<unknown>) => waits.push(p) });
        if (ans) { await (await (ans as Promise<Response>)).arrayBuffer(); await Promise.all(waits); continue; }
      }
      await browser(url.replace("https://s3.amazonaws.com", bucket.base), it.range, noStore);
    }
    out[visit] = t;
  }
  site.close(); bucket.close();
  console.log(name.padEnd(34) + Object.entries(out).map(([, x]) => `${String(x.requests).padStart(4)} req ${(x.bytes / 1e6).toFixed(1).padStart(5)} MB ${x.ms.toFixed(0).padStart(5)} ms`).join("  | "));
}
if (!existsSync(path.join(DIST, "public"))) throw new Error("build first");
console.log(`${session.length} files per visit`.padEnd(34) + "first visit                 | next day                    | after a release");
for (const windows of [false, true]) {
  const d = windows ? "Windows Chrome" : "phone / other";
  if (before) await run(`${d}: before`, before.serveStatic, false, windows, false);
  await run(`${d}: after`, serveStatic, true, windows, false);
  await run(`${d}: after + saved maps`, serveStatic, true, windows, true);
}
process.exit(0);
