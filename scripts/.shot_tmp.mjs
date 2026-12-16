// shot.mjs <dist> <outprefix> <layers,comma> [lng,lat,zoom] [extra-js]: this build's client against production API, screenshots at 390/768/1440
import { chromium } from "playwright";
import { readFileSync, existsSync } from "fs";
import path from "path";
const [DIST, OUT, LAYERS, CAM = "-96,38.5,3.6", EXTRA = ""] = process.argv.slice(2);
const [lng, lat, zoom] = CAM.split(",").map(Number);
const ORIGIN = "https://voltradeai.com";
const MIME = { ".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".svg": "image/svg+xml", ".png": "image/png", ".woff2": "font/woff2", ".json": "application/json" };
const exe = process.env.PW_CHROMIUM || "/opt/pw-browsers/chromium"; const browser = await chromium.launch({ headless: true, executablePath: existsSync(exe) ? exe : undefined, args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"], proxy: process.env.HTTPS_PROXY ? { server: process.env.HTTPS_PROXY, bypass: "localhost,127.0.0.1" } : undefined });
for (const [w, h] of [[390, 844], [768, 1024], [1440, 900]]) {
  const ctx = await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 1 });
  await ctx.addInitScript(({ ids, camera }) => { try { localStorage.setItem("vt-map-view", JSON.stringify({ v: 1, layers: ids, camera })); localStorage.setItem("vt-layers-panel-open", "0"); } catch {} }, { ids: LAYERS.split(","), camera: { lng, lat, zoom, bearing: 0, pitch: 0 } });
  const page = await ctx.newPage();
  const host = new URL(ORIGIN).host;
  const shell = (p) => p === "/" || p === "/app" || p === "/index.html";
  await page.route((u) => u.host === host && (shell(u.pathname) || u.pathname.startsWith("/assets/") || /^\/(tiles|datacenters|ocean|cables)\//.test(u.pathname)), async (route) => {
    const u = new URL(route.request().url());
    const fp = shell(u.pathname) ? path.join(DIST, "index.html") : path.join(DIST, u.pathname);
    if (!existsSync(fp)) return route.continue();
    const buf = readFileSync(fp); const rg = route.request().headers()["range"];
    if (rg) { const m = /bytes=(\d+)-(\d*)/.exec(rg); const s = +m[1], e = m[2] ? +m[2] : buf.length - 1; return route.fulfill({ status: 206, body: buf.subarray(s, e + 1), headers: { "content-range": `bytes ${s}-${e}/${buf.length}`, "accept-ranges": "bytes", "content-type": "application/octet-stream" } }); }
    return route.fulfill({ status: 200, body: buf, contentType: MIME[path.extname(fp)] || "application/octet-stream" });
  });
  page.on("pageerror", (e) => console.log(`[${w}] pageerror`, e.message.slice(0, 200)));
  await page.goto(`${ORIGIN}/app#/data`, { waitUntil: "load", timeout: 90000 });
  for (let i = 0; i < 160; i++) { if (await page.evaluate(() => !!window.__vtMap && !document.querySelector(".vt-map-skeleton")).catch(() => false)) break; await page.waitForTimeout(250); }
  await page.waitForTimeout(9000);
  if (EXTRA) { try { const r = await page.evaluate(EXTRA); if (r !== undefined) console.log(`[${w}] extra:`, JSON.stringify(r).slice(0, 600)); } catch (e) { console.log(`[${w}] extra failed`, String(e).slice(0, 200)); } await page.mouse.move(200, 300); await page.mouse.move(210, 320); await page.waitForTimeout(600); }
  await page.screenshot({ path: `${OUT}-${w}.png` });
  console.log("shot", `${OUT}-${w}.png`);
  await ctx.close();
}
await browser.close();
