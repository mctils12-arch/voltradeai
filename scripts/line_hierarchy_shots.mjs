#!/usr/bin/env node
// LINE HIERARCHY SHOTS (2026-12-16, Mike's item 5): the all-line-layers-on
// Texas view at 390/768/1440, before (the deployed bundle) and after (THIS
// build's client served in its place, --local, same real tiles and API —
// the all_layers_bench.mjs pattern), plus a TRACED line (a tap on a
// transmission line near the view's centre). For the PR's before/after.
//
//   node scripts/line_hierarchy_shots.mjs [--local] [--tag after] [--trace]
//        [--camera -96.8,31.2,6.4] [--layers a,b,c]
// Output: .visual/lines/<tag>-<width>[-traced].png

import { chromium } from "playwright";
import { readFileSync, existsSync, mkdirSync } from "fs";
import path from "path";
import { fileURLToPath } from "url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const has = (k) => process.argv.includes(k);
const ORIGIN = arg("--origin", "https://voltradeai.com");
const LOCAL = has("--local");
const TRACE = has("--trace");
const TAG = arg("--tag", LOCAL ? "after" : "before");
const DIST = path.join(ROOT, "dist", "public");
const [LNG, LAT, ZOOM] = arg("--camera", "-96.8,31.2,6.4").split(",").map(Number);
const LAYERS = arg("--layers", "powergrid,powergrid_tx,powergrid_hifld,powergrid_hifld_sub,pipelines,submarine_cables,timezones").split(",");
const WIDTHS = arg("--widths", "390,768,1440").split(",").map(Number);
const SETTLE = Number(arg("--settle", "20000"));
const OUT = path.join(ROOT, ".visual", "lines");
mkdirSync(OUT, { recursive: true });
const MIME = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".woff2": "font/woff2", ".svg": "image/svg+xml", ".png": "image/png", ".wasm": "application/wasm" };

const exe = process.env.PW_CHROMIUM || "/opt/pw-browsers/chromium";
const browser = await chromium.launch({
  headless: true, executablePath: existsSync(exe) ? exe : undefined,
  args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
  proxy: process.env.HTTPS_PROXY ? { server: process.env.HTTPS_PROXY, bypass: "localhost,127.0.0.1" } : undefined,
});
for (const w of WIDTHS) {
  const h = w <= 400 ? 844 : w <= 800 ? 1024 : 900;
  const ctx = await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 1, isMobile: w <= 400, hasTouch: w <= 800 });
  await ctx.addInitScript(({ ids, camera }) => {
    try {
      localStorage.setItem("vt-map-view", JSON.stringify({ v: 1, layers: [...new Set(ids)].sort(), camera }));
      localStorage.setItem("vt-layers-panel-open", "0");
    } catch {}
  }, { ids: LAYERS, camera: { lng: LNG, lat: LAT, zoom: ZOOM, bearing: 0, pitch: 0 } });
  const page = await ctx.newPage();
  page.on("console", (m) => { if (/\[VT\] (line trace|trace)/.test(m.text())) console.log(`[shots] console: ${m.text()}`); });
  if (LOCAL) {
    const host = new URL(ORIGIN).host;
    const shell = (p) => p === "/" || p === "/app" || p === "/index.html";
    await page.route((u) => u.host === host && (shell(u.pathname) || u.pathname.startsWith("/assets/")), async (route) => {
      const u = new URL(route.request().url());
      const fp = shell(u.pathname) ? path.join(DIST, "index.html") : path.join(DIST, u.pathname);
      if (!existsSync(fp)) return route.continue();
      return route.fulfill({ status: 200, body: readFileSync(fp), contentType: MIME[path.extname(fp)] || "application/octet-stream" });
    });
  }
  await page.goto(`${ORIGIN}/app#/data`, { waitUntil: "load", timeout: 90000 });
  for (let i = 0; i < 240; i++) {
    if (await page.evaluate(() => !!window.__vtMap && !document.querySelector(".vt-map-skeleton")).catch(() => false)) break;
    await page.waitForTimeout(250);
  }
  await page.waitForTimeout(SETTLE);
  const file = path.join(OUT, `${TAG}-${w}.png`);
  await page.screenshot({ path: file });
  console.log(`[shots] ${file}`);
  if (TRACE) {
    // a transmission line near the centre: the longest named HV piece on screen
    const pt = await page.evaluate(() => {
      const m = window.__vtMap; const c = m.getCanvas();
      const W = c.clientWidth, H = c.clientHeight;
      const ids = (m.getStyle().layers || []).filter((l) => /^powergrid_.*-hv$/.test(l.id)).map((l) => l.id);
      const fs = m.queryRenderedFeatures([[W * 0.2, H * 0.25], [W * 0.8, H * 0.75]], { layers: ids });
      // a vertex of a (preferably named) HV line, inside the centre box, with no symbol within 10 px (a substation would win the tap)
      const cand = [];
      for (const f of fs) {
        const g = f.geometry; const cs = g.type === "LineString" ? g.coordinates : g.type === "MultiLineString" ? g.coordinates.flat() : null;
        if (!cs || cs.length < 2) continue;
        for (let i = 1; i < cs.length; i++) {
          const a = cs[i - 1], b = cs[i];
          const q = m.project([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]);
          if (q.x < W * 0.2 || q.x > W * 0.8 || q.y < H * 0.25 || q.y > H * 0.75) continue;
          cand.push({ q, score: (f.properties?.name ? 2 : 1) * cs.length });
        }
      }
      cand.sort((a, b) => b.score - a.score);
      let p = null;
      for (const c of cand.slice(0, 400)) {
        const near = m.queryRenderedFeatures([[c.q.x - 10, c.q.y - 10], [c.q.x + 10, c.q.y + 10]]);
        if (near.some((f) => f.layer.type === "symbol" || f.layer.type === "circle")) continue;
        const top = m.queryRenderedFeatures([[c.q.x - 2, c.q.y - 2], [c.q.x + 2, c.q.y + 2]]).find((f) => f.layer.type === "line");
        if (top && /^powergrid_.*-hv$/.test(top.layer.id)) { p = c.q; break; }
      }
      if (!p) return null;
      return { x: p.x, y: p.y, n: fs.length };
    });
    if (!pt) { console.log("[shots] no HV line on screen to trace"); }
    else {
      const box = await page.locator("canvas.maplibregl-canvas").first().boundingBox();
      await page.mouse.click(box.x + pt.x, box.y + pt.y);
      await page.waitForTimeout(6000);
      const tf = path.join(OUT, `${TAG}-${w}-traced.png`);
      await page.screenshot({ path: tf });
      const card = await page.evaluate(() => document.body.innerText.match(/Traced[^\n]*\n?[^\n]*/)?.[0] ?? null);
      console.log(`[shots] ${tf} (tapped ${Math.round(pt.x)},${Math.round(pt.y)} of ${pt.n} HV pieces) card: ${card}`);
    }
  }
  await ctx.close();
}
await browser.close();
