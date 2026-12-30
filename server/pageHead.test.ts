/** Each address says what its own page is, and an address that does not exist is a 404. */
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import express from "express";
import { PAGES } from "../shared/pages";
import { headFor, publishedIssues, registerSitemap, sitemapXml, withHead } from "./pageHead";
import { serveStatic } from "./static";

const INDEX = fs.readFileSync(new URL("../client/index.html", import.meta.url), "utf8");
const issues = [{ slug: "first", title: 'Costs $1 & "more"', excerpt: "What it is.", date: "2026-11-17" }];
const head = (p: string) => headFor(p, () => issues);
const ORIGIN = "https://example.test";

test("every page route of the app has a head, and nothing else does", () => {
  const app = fs.readFileSync(new URL("../client/src/App.tsx", import.meta.url), "utf8");
  const routes = [...app.matchAll(/<Route path="([^"]+)"/g)].map((m) => m[1]);
  assert.ok(routes.length > 12);
  for (const r of routes) assert.equal(head(r.replace(":slug", "first").replace("/:rest*", "/x").replace("/data/:id", "/data/drought").replace("/trade/:id", "/trade/news").replace(":sym", "AAPL")).status, 200, r);
  for (const p of Object.keys(PAGES)) assert.ok(p === "/terms" || routes.includes(p), `${p} is not a page of the app`);
  for (const p of ["/nope", "/about/x", "/newsletter/none", "/newsletter/first/x", "/constructor", "/apps"]) assert.equal(head(p).status, 404, p);
  assert.equal(head("/about/").status, 200);
});

test("the head goes into the real index.html, escaped, and the front page keeps its own words", () => {
  const issue = withHead(INDEX, head("/newsletter/first"), ORIGIN);
  assert.match(issue, /<title>Costs \$1 &amp; &quot;more&quot; \| VolTradeAI<\/title>/);
  assert.match(issue, /<meta name="description" content="What it is\.">/);
  assert.match(issue, /<meta property="og:description" content="What it is\.">/);
  assert.match(issue, /<link rel="canonical" href="https:\/\/example\.test\/newsletter\/first">/);
  const front = withHead(INDEX, head("/"), ORIGIN);
  assert.equal(/<title>[^<]*/.exec(front)?.[0], /<title>[^<]*/.exec(INDEX)?.[0]);
  assert.match(front, /og:image" content="https:\/\/example\.test\/share\.jpg"/);
  assert.ok(fs.existsSync(new URL("../client/public/share.jpg", import.meta.url)));
  for (const p of ["/login", "/admin", "/nope"]) assert.match(withHead(INDEX, head(p), ORIGIN), /<meta name="robots" content="noindex">/, p);
  assert.doesNotMatch(front, /noindex/);
});

test("the site map lists the open pages and the issues, nothing behind the sign-in", () => {
  const xml = sitemapXml(ORIGIN, issues);
  for (const p of ["/</loc>", "/pricing</loc>", "/developers</loc>", "/newsletter/first</loc><lastmod>2026-11-17</lastmod>"]) assert.ok(xml.includes(`${ORIGIN}${p}`), p);
  assert.doesNotMatch(xml, /login|admin|apikeys|reset|\/app<|\/map<|cameras|\/data\/|\/trade\//);
  // what the site map offers is what a visitor without an account can open
  for (const p of ["/app", "/map", "/cameras", "/data/drought", "/trade/taxes", "/trade/options/AAPL"]) assert.equal(head(p).noindex, true, p);
  for (const p of ["/", "/pricing", "/developers", "/newsletter/first"]) assert.equal(head(p).noindex, undefined, p);
  for (const i of publishedIssues()) assert.match(i.date ?? "", /^\d{4}-\d{2}-\d{2}$/, i.slug);
});

test("served: the page, its status and the site map", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vt-head-"));
  fs.writeFileSync(path.join(dir, "index.html"), INDEX);
  const app = express();
  registerSitemap(app, () => issues);
  serveStatic(app, dir);
  const srv = http.createServer(app);
  await new Promise<void>((r) => srv.listen(0, "127.0.0.1", () => r()));
  const { port } = srv.address() as { port: number };
  const get = async (p: string) => { const r = await fetch(`http://127.0.0.1:${port}${p}`); return { status: r.status, cache: r.headers.get("cache-control"), text: await r.text() }; };
  try {
    const dev = await get("/developers?x=1");
    assert.equal(dev.status, 200);
    assert.match(dev.text, /<title>Developers \| VolTradeAI<\/title>/);
    const front = await get("/");
    assert.equal(front.status, 200);
    assert.match(front.cache ?? "", /no-store/);
    assert.match(front.text, /rel="canonical"/);
    const wrong = await get("/nope");
    assert.equal(wrong.status, 404);
    assert.match(wrong.text, /id="root"/); // the app still loads and says so
    assert.match((await get("/sitemap.xml")).text, /<urlset/);
  } finally { await new Promise((r) => srv.close(r)); }
});

test("a short address says its own page's words; a symbol's page points at the page", () => {
  const h = head("/data/treasury-auctions");
  assert.deepEqual([h.status, h.title, h.canonical], [200, "US Treasury auctions | VolTradeAI", "/data/treasury-auctions"]);
  assert.match(withHead(INDEX, h, ORIGIN), /og:description" content="How much demand each sale/);
  const t = head("/trade/options/aapl");
  assert.deepEqual([t.status, t.title, t.canonical], [200, "AAPL · Options | VolTradeAI", "/trade/options"]);
  for (const p of ["/data", "/data/nope", "/data/drought/x", "/trade", "/trade/options/not%20one", "/trade/options/%E0", "/trade/options/A/B", "/map/x", "/data/constructor"]) assert.equal(head(p).status, 404, p);
});
