// Draws the four raw pictures (each view with all its lit windows, and with some dark) into the folder given.
//   node scripts/city3d/night/render.mjs /tmp/night && python3 scripts/city3d/night/finish.py /tmp/night
// CHROMIUM names the browser to use, if Playwright's own isn't installed.
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";
import { chromium } from "playwright";

const here = path.dirname(fileURLToPath(import.meta.url)), root = path.resolve(here, "../../.."), out = path.resolve(process.argv[2] ?? "/tmp/night");
const near = { az: 205, dist: 2300, z: 280, tz: 330, haze: 7500, near: 640 };
const VIEWS = { wide: { ...near, fov: 17, w: 5120, h: 3200, sx: -0.3, sy: -0.07, glow: 0.72 }, narrow: { ...near, fov: 16.5, w: 2340, h: 1800, sx: -0.05, sy: 0.05 } };

fs.mkdirSync(out, { recursive: true });
const js = (await build({ entryPoints: [path.join(here, "scene.ts")], bundle: true, write: false, alias: { "@": path.join(root, "client/src") } })).outputFiles[0].text;
const server = http.createServer((q, r) => {
  const p = new URL(q.url, "http://x").pathname;
  if (p === "/") { r.setHeader("content-type", "text/html"); return r.end('<body><script src="/scene.js"></script>'); }
  if (p === "/scene.js") return r.end(js);
  const f = path.join(root, "client/public/city3d", path.basename(p));
  if (!fs.existsSync(f)) { r.statusCode = 404; return r.end(); }
  r.end(fs.readFileSync(f));
}).listen(0);
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM || undefined, args: ["--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] });
const page = await browser.newPage();
page.on("pageerror", (e) => { console.error(e.message); process.exitCode = 1; });
await page.goto(`http://localhost:${server.address().port}/`);
console.log(await page.evaluate(() => window.load(5000, 3000)));
for (const [name, view] of Object.entries(VIEWS)) for (const B of [0, 1]) {
  await page.evaluate((o) => window.shot(o), { ...view, B });
  const png = await page.evaluate(() => document.querySelector("canvas").toDataURL("image/png"));
  fs.writeFileSync(path.join(out, `${name}-${B ? "dark" : "lit"}.png`), Buffer.from(png.split(",")[1], "base64"));
}
await browser.close();
server.close();
