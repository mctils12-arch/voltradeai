#!/usr/bin/env node
// ALL-LAYERS BENCHMARK (SCALE program, human directive 2026-12-14: "every
// layer on, plus 3D terrain, still pans and zooms smoothly").
//
// Opens /data with EVERY registry layer on (seeded through the map's own
// saved-view record, lib/mapViewMemory.ts — the same path a returning user
// takes) plus terrain, waits for the layers to load, then runs one scripted
// pan → zoom-in → tilt → rotate → zoom-out sequence and records:
//   frame gap p50/p95/max (rAF deltas — what a slow map FEELS like),
//   WebGL draw calls per frame, live texture count, style layers/sources,
//   main-thread long tasks, JS heap, network bytes/requests by route.
// The same run ranks layers by cost: MapLibre's painter.renderLayer is
// wrapped for the sequence, so every style layer gets its draws, vertices and
// script ms per frame (one run, no toggling — at software-GL speeds a
// toggle-by-toggle ranking took longer than a session).
// `--budget` is the regression guard (2026-12-14): it measures an
// imagery+terrain baseline in the same browser first, then all-on, and exits 1
// when all-on breaks a budget — sources loading tiles, layers drawing at the
// opening view, or frame p50 as a multiple of the baseline's (a ratio, so the
// gate does not depend on how fast this machine's software GL is).
//
// Two data modes, same measurement:
//   --origin https://voltradeai.com            the deployed site, real data
//   --origin https://voltradeai.com --local    THIS build's client (dist/public)
//                                              served in place of the deployed
//                                              bundle, against the same real API
//                                              — a before/after on identical data.
// Tiers: --tier full (no throttle) | weak (4x CPU throttle — the work-PC class).
// Renderer is SwiftShader (CPU): absolute numbers are far worse than any real
// GPU; compare runs with each other, never with the 16.7 ms on-device budget.
//
// Output: JSON to --out (default .visual/all_layers_bench.json) + a summary.

import { chromium } from "playwright";
import { readFileSync, existsSync, mkdirSync, writeFileSync } from "fs";
import path from "path";
import { fileURLToPath } from "url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
// --dist <dir>: serve a different build's client (e.g. a saved "before" build) with --local
const DIST = path.resolve(arg("--dist", path.join(ROOT, "dist", "public")));
const has = (k) => process.argv.includes(k);

const ORIGIN = arg("--origin", "https://voltradeai.com");
const LOCAL = has("--local");
const TIER = arg("--tier", "full");
const BUDGET = has("--budget");
// budgets: set 2026-12-14 from the first post-hand-off runs with headroom
// (research/scale_program.md); tighten as later slices land, never loosen silently
const MAX_USED_SOURCES = Number(arg("--max-sources", "90"));
const MAX_DRAWING_LAYERS = Number(arg("--max-drawing", "130"));
const MAX_P50_RATIO = Number(arg("--max-p50-ratio", "9"));
// terrain re-bakes per frame with the camera STILL, after the settle (2026-12-15,
// Part 17 terrain batching): a still camera must not keep re-drawing every draped
// layer into the terrain textures. Before the batching (v1.0.1702): 4.3-10 per
// frame (median 7.0 full, 5.3 weak); after: 0.3-0.8 full, 0.35-1.3 weak
// (SwiftShader frames are 300-900 ms, so time-paced re-bakes read high per frame).
const MAX_STILL_BAKES = Number(arg("--max-still-bakes", "1.5"));
const STILL_MS = Number(arg("--still", "8000"));
const OUTF = arg("--out", path.join(ROOT, ".visual", "all_layers_bench.json"));
const ONLY = arg("--layers", null); // comma list; default = every registry layer
const EXCLUDE_GROUP = arg("--exclude-group", null); // panel group to leave OFF (rank-by-group runs)
let NO_TERRAIN_RUN = false;
const LOCAL_TILE_BUFS = new Map(); // tile archives read once per run
let LOCAL_REG = null; // the registry with --local-layers appended (served to the page in place of the origin's)
const SETTLE_MS = Number(arg("--settle", "25000"));
const W = Number(arg("--w", "1440")), H = Number(arg("--h", "900"));
// --camera lng,lat,zoom (2026-12-16, line-hierarchy bench: the all-line-layers-on
// Texas view): opens there, and the sequence pans/zooms RELATIVE to it instead of
// the default US-wide path, so a regional before/after measures that region.
const CAMERA = arg("--camera", null) ? arg("--camera", null).split(",").map(Number) : null;
// --local-layers id,id (2026-12-16, rail network bench): with --local, layers this branch ADDS are not in the deployed
// registry and their baked tiles are not on the deployed origin yet. Their datacore/layers.json entries are appended
// to the registry the page reads, and /tiles/<file> requests the origin cannot answer are served from
// client/public/tiles with HTTP Range (PMTiles reads byte ranges), so a before/after can include a new tiled layer.
const LOCAL_LAYERS = arg("--local-layers", null) ? arg("--local-layers", null).split(",") : [];

const MIME = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json",
  ".woff2": "font/woff2", ".svg": "image/svg+xml", ".png": "image/png", ".wasm": "application/wasm" };

// Injected before any page script: counts WebGL draws and live textures.
function instrument() {
  const st = (window.__bench = { draws: 0, verts: 0, tex: 0, texCreated: 0, longTasks: 0, longTaskMs: 0 });
  for (const C of [window.WebGLRenderingContext, window.WebGL2RenderingContext]) {
    if (!C) continue;
    const p = C.prototype;
    for (const fn of ["drawElements", "drawArrays", "drawElementsInstanced", "drawArraysInstanced", "drawRangeElements"]) {
      const orig = p[fn];
      if (typeof orig !== "function") continue;
      // vertices submitted: drawArrays(mode, first, count[, inst]) / drawElements(mode, count, type, off[, inst]) / drawRangeElements(mode, s, e, count, …)
      const ci = fn.startsWith("drawArrays") ? 2 : fn === "drawRangeElements" ? 3 : 1;
      const ii = fn === "drawArraysInstanced" ? 3 : fn === "drawElementsInstanced" ? 4 : -1;
      p[fn] = function (...a) { st.draws++; st.verts += (a[ci] | 0) * (ii > 0 ? (a[ii] | 0) || 1 : 1); return orig.apply(this, a); };
    }
    const ct = p.createTexture, dt = p.deleteTexture;
    p.createTexture = function () { st.tex++; st.texCreated++; return ct.call(this); };
    p.deleteTexture = function (t) { if (t) st.tex--; return dt.call(this, t); };
  }
  try {
    new PerformanceObserver((l) => {
      for (const e of l.getEntries()) { st.longTasks++; st.longTaskMs += e.duration; }
    }).observe({ entryTypes: ["longtask"] });
  } catch {}
}

async function main() {
  // the site's data needs an account (2026-12-28): the bench reads it with the operator's DIAG_TOKEN
  const AUTH = process.env.DIAG_TOKEN ? { "x-diag-token": process.env.DIAG_TOKEN } : {};
  const reg = await (await fetch(`${ORIGIN}/api/data/layers`, { headers: AUTH })).json();
  if (LOCAL_LAYERS.length) {
    const localReg = JSON.parse(readFileSync(path.join(ROOT, "datacore", "layers.json"), "utf8")).layers;
    for (const id of LOCAL_LAYERS) if (!reg.layers.some((l) => l.id === id)) { const e = localReg.find((l) => l.id === id); if (e) reg.layers.push(e); }
    LOCAL_REG = reg;
  }
  const all = reg.layers.filter((l) => l.status === "live").map((l) => l.id);
  let ids = ONLY ? ONLY.split(",") : all;
  if (EXCLUDE_GROUP) {
    const grp = new Map(reg.layers.map((l) => [l.id, l.group]));
    ids = ids.filter((id) => grp.get(id) !== EXCLUDE_GROUP && !(EXCLUDE_GROUP === "grid_all" && /^grid/.test(grp.get(id) || "")));
  }
  const NO_TERRAIN = has("--no-terrain");
  NO_TERRAIN_RUN = NO_TERRAIN;
  // seafloor meshes the ocean with terrain too, so "no terrain" leaves both off
  if (NO_TERRAIN) ids = ids.filter((i) => i !== "terrain" && i !== "seafloor");
  else if (!ids.includes("terrain")) ids.push("terrain");
  console.log(`[bench] origin=${ORIGIN} local=${LOCAL} tier=${TIER} server=${reg.server_version} layers=${ids.length}`);

  const exe = process.env.PW_CHROMIUM || "/opt/pw-browsers/chromium";
  const browser = await chromium.launch({
    headless: true,
    executablePath: existsSync(exe) ? exe : undefined,
    args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist",
      "--enable-precise-memory-info"],
    proxy: process.env.HTTPS_PROXY ? { server: process.env.HTTPS_PROXY, bypass: "localhost,127.0.0.1" } : undefined,
  });
  let baseline = null;
  if (BUDGET) {
    baseline = await measure(browser, NO_TERRAIN ? ["imagery"] : ["imagery", "terrain"], "BASELINE");
  }
  const { mapMs, loadInfo, seq, still, netRows } = await measure(browser, ids, "ALL-ON");
  const out = { when: new Date().toISOString(), origin: ORIGIN, local: LOCAL, tier: TIER, viewport: [W, H],
    server_version: reg.server_version, layers: ids.length, mapVisibleMs: mapMs, load: loadInfo, still, sequence: seq, dist: LOCAL ? DIST : null,
    baseline: baseline && { load: baseline.loadInfo, sequence: { ...baseline.seq, perLayer: undefined } },
    network: netRows.slice(0, 40), renderer: "SwiftShader (headless, CPU) — relative numbers only" };
  mkdirSync(path.dirname(OUTF), { recursive: true });
  writeFileSync(OUTF, JSON.stringify(out, null, 1));
  console.log(`[bench] network top: ${netRows.slice(0, 12).map((r) => `${r.route} ${r.kb}KB/${r.n}`).join(" | ")}`);
  console.log(`[bench] wrote ${OUTF}`);
  await browser.close();
  if (BUDGET) {
    const ratio = seq.p50 / Math.max(1, baseline.seq.p50);
    const fails = [];
    if (loadInfo.usedSources > MAX_USED_SOURCES) fails.push(`${loadInfo.usedSources} sources loading tiles at the opening view (budget ${MAX_USED_SOURCES})`);
    if (loadInfo.drawingLayers > MAX_DRAWING_LAYERS) fails.push(`${loadInfo.drawingLayers} style layers drawing at the opening view (budget ${MAX_DRAWING_LAYERS})`);
    if (NO_TERRAIN_RUN) { /* no terrain: no bakes to bound */ }
    else if (!(still.terrainFrames > 0)) fails.push("the still-camera window drew no terrain frame, so terrain bakes could not be counted");
    else if (still.bakesPerFrame > MAX_STILL_BAKES) fails.push(`${still.bakesPerFrame} terrain re-bakes per frame with the camera still (budget ${MAX_STILL_BAKES}) — draped tile arrivals are re-baking terrain every frame again`);
    if (ratio > MAX_P50_RATIO) fails.push(`frame p50 ${seq.p50}ms is ${ratio.toFixed(1)}x the imagery+terrain baseline's ${baseline.seq.p50}ms (budget ${MAX_P50_RATIO}x)`);
    console.log(`[budget] sources ${loadInfo.usedSources}/${MAX_USED_SOURCES} · drawing layers ${loadInfo.drawingLayers}/${MAX_DRAWING_LAYERS} · p50 ratio ${ratio.toFixed(1)}/${MAX_P50_RATIO} · still bakes/frame ${still.bakesPerFrame}/${MAX_STILL_BAKES}`);
    if (fails.length) { console.error(`[budget] FAIL — every layer on is over budget:\n  ${fails.join("\n  ")}`); process.exit(1); }
    console.log("[budget] PASS");
  }
}

// one page: boot /data with exactly `ids` on, settle, run the camera sequence
async function measure(browser, ids, label) {
  const ctx = await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
  const camera = CAMERA ? { lng: CAMERA[0], lat: CAMERA[1], zoom: CAMERA[2], bearing: 0, pitch: 0 } : { lng: -96, lat: 38.5, zoom: 3.6, bearing: 0, pitch: 0 };
  await ctx.addInitScript(({ ids, camera }) => {
    try {
      localStorage.setItem("vt-map-view", JSON.stringify({ v: 1, layers: [...new Set(ids)].sort(), camera }));
      localStorage.setItem("vt:perf", "1");
      // the opening tour / panels: keep the map uncovered
      localStorage.setItem("vt-layers-panel-open", "0");
    } catch {}
  }, { ids, camera });
  await ctx.addInitScript(instrument);
  const page = await ctx.newPage();
  const net = new Map(); // route key -> {bytes, n}
  page.on("response", async (r) => {
    try {
      const u = new URL(r.url());
      let key = u.host === new URL(ORIGIN).host ? u.pathname.replace(/\/\d+\/\d+\/\d+.*$/, "/{z}/{x}/{y}") : u.host;
      if (key.startsWith("/assets/")) key = "/assets/*";
      const len = Number(r.headers()["content-length"] || 0) || (await r.body().catch(() => Buffer.alloc(0))).length;
      const e = net.get(key) || { bytes: 0, n: 0 };
      e.bytes += len; e.n++; net.set(key, e);
    } catch {}
  });
  if (LOCAL) {
    const host = new URL(ORIGIN).host;
    // only the app shell and this build's bundle are local; tiles, data and API stay upstream (Range intact)
    const shell = (p) => p === "/" || p === "/app" || p === "/index.html";
    await page.route((u) => u.host === host && (shell(u.pathname) || u.pathname.startsWith("/assets/")), async (route) => {
      const u = new URL(route.request().url());
      const fp = shell(u.pathname) ? path.join(DIST, "index.html") : path.join(DIST, u.pathname);
      if (!existsSync(fp)) return route.continue();
      return route.fulfill({ status: 200, body: readFileSync(fp), contentType: MIME[path.extname(fp)] || "application/octet-stream" });
    });
  }
  if (LOCAL_REG) {
    const host = new URL(ORIGIN).host;
    await page.route((u) => u.host === host && u.pathname === "/api/data/layers", (route) =>
      route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(LOCAL_REG) }));
    await page.route((u) => u.host === host && u.pathname.startsWith("/tiles/") && existsSync(path.join(ROOT, "client", "public", u.pathname)), (route) => {
      const fp = path.join(ROOT, "client", "public", new URL(route.request().url()).pathname);
      const buf = LOCAL_TILE_BUFS.get(fp) || LOCAL_TILE_BUFS.set(fp, readFileSync(fp)).get(fp);
      const type = MIME[path.extname(route.request().url())] || "application/octet-stream";
      const m = /bytes=(\d+)-(\d*)/.exec(route.request().headers()["range"] || "");
      if (!m) return route.fulfill({ status: 200, body: buf, contentType: type });
      const a = Number(m[1]), b = m[2] ? Math.min(Number(m[2]), buf.length - 1) : buf.length - 1;
      return route.fulfill({ status: 206, body: buf.subarray(a, b + 1), contentType: type,
        headers: { "content-range": `bytes ${a}-${b}/${buf.length}`, "accept-ranges": "bytes" } });
    });
  }
  const cdp = await ctx.newCDPSession(page);
  if (TIER === "weak") await cdp.send("Emulation.setCPUThrottlingRate", { rate: 4 });

  const t0 = Date.now();
  if (process.env.DIAG_TOKEN) {
    // the token goes to this site alone, and the page is told it is signed in
    const site = new URL(ORIGIN).host;
    await page.route((u) => u.host === site, (route) => {
      const r = route.request();
      if (new URL(r.url()).pathname === "/api/auth/me") return route.fulfill({ contentType: "application/json", body: '{"authenticated":true}' });
      return route.fallback({ headers: { ...r.headers(), "x-diag-token": process.env.DIAG_TOKEN } });
    });
  }
  await page.goto(`${ORIGIN}/app?perf=1#/data`, { waitUntil: "load", timeout: 90000 });
  for (let i = 0; i < 240; i++) {
    if (await page.evaluate(() => !!window.__vtMap && !document.querySelector(".vt-map-skeleton")).catch(() => false)) break;
    await page.waitForTimeout(250);
  }
  const mapMs = Date.now() - t0;
  await page.waitForTimeout(SETTLE_MS);
  const loadInfo = await page.evaluate(() => {
    const m = window.__vtMap; const s = m?.getStyle?.();
    const st = m?.style; const z = m.getZoom();
    const tms = st?.tileManagers || st?.sourceCaches || {};
    const usedSources = Object.values(tms).filter((t) => t.used || t.usedForTerrain).length;
    const drawingLayers = st ? Object.values(st._layers).filter((l) => !l.isHidden(z)).length : null;
    return { zoom: +z.toFixed(2), styleLayers: s?.layers?.length ?? null, sources: s ? Object.keys(s.sources).length : null, usedSources, drawingLayers,
      terrain: !!m?.getTerrain?.(), longTasks: window.__bench.longTasks, longTaskMs: Math.round(window.__bench.longTaskMs),
      heapMB: performance.memory ? Math.round(performance.memory.usedJSHeapSize / 1048576) : null,
      tier: window.__vtDeviceTier?.tier ?? null, govRatio: window.__vtGovRatio ?? null };
  });
  console.log(`[bench] ${label}: map visible ${mapMs}ms; after ${SETTLE_MS}ms settle: ${JSON.stringify(loadInfo)}`);
  const bakeHook = await page.evaluate(installBakeCounters);
  const still = await page.evaluate(stillWindow, STILL_MS);
  console.log(`[bench] ${label} still camera ${STILL_MS}ms (bake counters ${bakeHook}): ${fmtStill(still)}`);

  const PROFILE = has("--profile");
  if (PROFILE) { await cdp.send("Profiler.enable"); await cdp.send("Profiler.setSamplingInterval", { interval: 500 }); await cdp.send("Profiler.start"); }
  const seq = await sequence(page);
  if (PROFILE) {
    const { profile } = await cdp.send("Profiler.stop");
    writeFileSync(OUTF.replace(/\.json$/, ".cpuprofile"), JSON.stringify(profile));
    console.log(`[bench] profile: ${summarizeProfile(profile).map((r) => `${r.fn} ${r.ms}ms`).join(" | ")}`);
  }
  console.log(`[bench] ${label} sequence: ${fmt(seq)}`);
  console.log(`[bench] top layers by vertices/frame: ${seq.perLayer.slice(0, 15).map((l) => `${l.id} ${l.kVertsPerFrame}k/${l.drawsPerFrame}d/${l.msPerFrame}ms`).join(" | ")}`);

  const netRows = [...net.entries()].map(([k, v]) => ({ route: k, kb: Math.round(v.bytes / 1024), n: v.n })).sort((a, b) => b.kb - a.kb);
  await ctx.close();
  return { mapMs, loadInfo, seq, still, netRows };
}

// TERRAIN BAKE COUNTERS (2026-12-15). Prototype-level wraps on MapLibre's
// RenderPool.stampObject (called exactly once per terrain-tile bake, per
// stack), TerrainTileManager.freeRtt (tile frees from source data events)
// and RenderToTexture.prepareForRender (frames with terrain). Prototype
// wraps survive setTerrain rebuilding the pool, and are injected by the
// bench itself, so a BEFORE build without any bake instrumentation is
// measured by exactly the same counter as an AFTER build.
function installBakeCounters() {
  const m = window.__vtMap; const b = window.__bench;
  b.bakes = b.bakes || 0; b.frees = b.frees || 0; b.freesAll = b.freesAll || 0; b.rttFrames = b.rttFrames || 0;
  const rtt = m?.painter?.renderToTexture;
  const tm = m?.terrain?.tileManager;
  if (!rtt || !tm) return "no-terrain";
  const pp = Object.getPrototypeOf(rtt.pool);
  if (!pp.__benchWrapped) {
    const o = pp.stampObject; pp.stampObject = function (obj) { b.bakes++; return o.call(this, obj); }; pp.__benchWrapped = true;
  }
  const tp = Object.getPrototypeOf(tm);
  if (!tp.__benchWrapped) {
    const o = tp.freeRtt; tp.freeRtt = function (id) { if (id) b.frees++; else b.freesAll++; return o.call(this, id); }; tp.__benchWrapped = true;
  }
  const rp = Object.getPrototypeOf(rtt);
  if (!rp.__benchWrapped) {
    const o = rp.prepareForRender; rp.prepareForRender = function (st, z) { b.rttFrames++; return o.call(this, st, z); }; rp.__benchWrapped = true;
  }
  return "on";
}
// camera untouched for `ms`: frame gaps and bakes per frame — what an idle
// map costs while data keeps streaming in
function stillWindow(ms) {
  return new Promise((res) => {
    const b = window.__bench; const m = window.__vtMap;
    const k0 = { bakes: b.bakes || 0, frees: b.frees || 0, freesAll: b.freesAll || 0, rttFrames: b.rttFrames || 0 };
    const bs0 = window.__vtBakeBatcher?.stats?.() ?? null;
    const deltas = []; let last = performance.now(); let run = true;
    const tick = (t) => { deltas.push(t - last); last = t; if (run) requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
    setTimeout(() => {
      run = false;
      const frames = deltas.length; deltas.sort((a, z) => a - z);
      const q = (p) => Math.round(deltas[Math.min(frames - 1, Math.floor(frames * p))] * 10) / 10;
      const rf = (b.rttFrames || 0) - k0.rttFrames;
      const tiles = m?.terrain?.tileManager?.getRenderableTiles?.().length ?? null;
      res({ p50: q(0.5), p95: q(0.95), frames, terrainTiles: tiles, terrainFrames: rf,
        bakes: (b.bakes || 0) - k0.bakes, bakesPerFrame: +(((b.bakes || 0) - k0.bakes) / Math.max(1, rf)).toFixed(2),
        tileFrees: (b.frees || 0) - k0.frees, fullFrees: (b.freesAll || 0) - k0.freesAll,
        // the batcher's own counters over this window (after builds only)
        batcher: (() => { const s1 = window.__vtBakeBatcher?.stats?.(); if (!s1 || !bs0) return null;
          const o = {}; for (const k of Object.keys(s1)) o[k] = typeof s1[k] === "number" && k !== "queued" ? s1[k] - bs0[k] : s1[k]; return o; })() });
    }, ms);
  });
}
function fmtStill(s) { return `p50=${s.p50}ms p95=${s.p95}ms frames=${s.frames} terrainTiles=${s.terrainTiles} bakes/frame=${s.bakesPerFrame} (${s.bakes} bakes over ${s.terrainFrames} terrain frames) tileFrees=${s.tileFrees} fullFrees=${s.fullFrees}${s.batcher ? ` batcher=${JSON.stringify(s.batcher)}` : ""}`; }
// self time by function (and by script) from a CDP CPU profile
function summarizeProfile(p, top = 25) {
  const byId = new Map(p.nodes.map((n) => [n.id, n]));
  const self = new Map();
  const dt = p.timeDeltas; const sm = p.samples;
  for (let i = 0; i < sm.length; i++) {
    const n = byId.get(sm[i]); const cf = n.callFrame;
    const file = (cf.url || "").split("/").pop().replace(/-[A-Za-z0-9_]{8}\.js$/, ".js");
    const k = `${cf.functionName || "(anon)"}@${file}:${cf.lineNumber}:${cf.columnNumber}`;
    self.set(k, (self.get(k) || 0) + (dt[i] || 0) / 1000);
  }
  return [...self.entries()].sort((a, b) => b[1] - a[1]).slice(0, top).map(([fn, ms]) => ({ fn, ms: Math.round(ms) }));
}

function fmt(s) { return `p50=${s.p50}ms p95=${s.p95}ms max=${s.max}ms frames=${s.frames} bakes/frame=${s.bakesPerFrame}${s.batcher ? ` (batcher ${JSON.stringify(s.batcher)})` : ""} draws/frame=${s.drawsPerFrame} kverts/frame=${s.kVertsPerFrame} textures=${s.textures} longTasks=${s.longTasks}(${s.longTaskMs}ms) heap=${s.heapMB}MB styleLayers=${s.styleLayers}`; }

// pan → zoom in → tilt → rotate → zoom out; the camera ends where it began.
// `short` halves the durations (ranking passes).
async function sequence(page, short = false) {
  return page.evaluate(async ([k, rel]) => {
    const m = window.__vtMap; const b = window.__bench;
    // per style layer: draws, vertices, script ms inside painter.renderLayer
    const per = {}; const P = m.painter; const origRL = P.renderLayer;
    P.renderLayer = function (painter, tm, layer, coords, ro) {
      const dd = b.draws, vv = b.verts, t = performance.now();
      const r = origRL.call(this, painter, tm, layer, coords, ro);
      const k = layer.id.replace(/^powergrid_(?:(?:ca|sa|eu|as)_)?[a-z]{2}-/, "powergrid_<region>-");
      const e = per[k] || (per[k] = { draws: 0, verts: 0, ms: 0 });
      e.draws += b.draws - dd; e.verts += b.verts - vv; e.ms += performance.now() - t;
      return r;
    };
    const d0 = b.draws, v0 = b.verts, lt0 = b.longTasks, ltm0 = b.longTaskMs, bk0 = b.bakes || 0, rf0 = b.rttFrames || 0;
    const bs0 = window.__vtBakeBatcher?.stats?.() ?? null;
    const start = { center: m.getCenter(), zoom: m.getZoom(), pitch: m.getPitch(), bearing: m.getBearing() };
    const deltas = []; let last = performance.now(); let run = true;
    const tick = (t) => { deltas.push(t - last); last = t; if (run) requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
    const go = (o) => new Promise((res) => { m.once("moveend", () => res()); m.easeTo({ ...o, duration: o.duration * k, essential: true }); });
    const c0 = [start.center.lng, start.center.lat];
    await go({ center: rel ? [c0[0] + 2, c0[1] + 1] : [-88, 40], duration: 2500 });
    await go({ zoom: rel ? start.zoom + 3 : 7.5, center: rel ? [c0[0] + 0.8, c0[1] + 0.3] : [-90.2, 38.6], duration: 3000 });
    await go({ pitch: 60, duration: 2000 });
    await go({ bearing: 40, duration: 2000 });
    await go({ zoom: start.zoom, center: start.center, pitch: start.pitch, bearing: start.bearing, duration: 3000 });
    run = false;
    P.renderLayer = origRL;
    const frames = deltas.length;
    deltas.sort((a, z) => a - z);
    const q = (p) => Math.round(deltas[Math.min(frames - 1, Math.floor(frames * p))] * 10) / 10;
    const s = m.getStyle();
    return { p50: q(0.5), p95: q(0.95), max: Math.round(deltas[frames - 1]), frames,
      drawsPerFrame: Math.round((b.draws - d0) / Math.max(1, frames)),
      kVertsPerFrame: Math.round((b.verts - v0) / Math.max(1, frames) / 1000), textures: b.tex,
      longTasks: b.longTasks - lt0, longTaskMs: Math.round(b.longTaskMs - ltm0),
      bakesPerFrame: +(((b.bakes || 0) - bk0) / Math.max(1, (b.rttFrames || 0) - rf0)).toFixed(2),
      batcher: (() => { const s1 = window.__vtBakeBatcher?.stats?.(); if (!s1 || !bs0) return null;
        const o = {}; for (const k of Object.keys(s1)) o[k] = typeof s1[k] === "number" && k !== "queued" ? s1[k] - bs0[k] : s1[k]; return o; })(),
      heapMB: performance.memory ? Math.round(performance.memory.usedJSHeapSize / 1048576) : null,
      styleLayers: s?.layers?.length ?? null,
      perLayer: Object.entries(per).map(([id, e]) => ({ id, drawsPerFrame: +(e.draws / frames).toFixed(1), kVertsPerFrame: +(e.verts / frames / 1000).toFixed(1), msPerFrame: +(e.ms / frames).toFixed(2) }))
        .sort((a, z) => z.kVertsPerFrame - a.kVertsPerFrame) };
  }, [short ? 0.5 : 1, !!CAMERA]);
}

main().catch((e) => { console.error(e); process.exit(1); });
