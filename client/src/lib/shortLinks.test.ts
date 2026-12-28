// Every page of the app that can be sent to someone has a short address, and it opens that page.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { DATA_PAGES, TRADE_PAGES, listedShortLinks, openShortLink, shortLinkFor } from "../../../shared/shortLinks";
import { SECTIONS, routeForSection } from "../trade/tradeSections";
import { pageName } from "./pageTitle";

const read = (f: string) => fs.readFileSync(new URL(`../${f}`, import.meta.url), "utf8");

test("the list holds every data page the map can open, under the page's own heading", () => {
  const map = read("pages/datamap.tsx");
  const ids = new Map([...map.matchAll(/const \[(\w+Open), \w+\] = useState\(\(\) => window\.location\.hash === "#\/data\/([a-z0-9-]+)"\)/g)].map((m) => [m[1], m[2]]));
  const shown = new Map([...map.matchAll(/\{(\w+Open) && \(\s*<(\w+)/g)].map((m) => [m[1], m[2]]));
  const file = new Map([...map.matchAll(/(?:const (\w+) = \w+\(\(\) => import\(|import (\w+) from )"([^"]+)"/g)].map((m) => [m[1] ?? m[2], m[3].split("/").pop()!]));
  assert.deepEqual([...ids.values()].sort(), Object.keys(DATA_PAGES).sort());
  for (const [open, id] of ids) {
    const src = read(`pages/${file.get(shown.get(open)!)}.tsx`);
    assert.equal(/<h1 className="vt-filings-title">(.*?)<\/h1>/.exec(src)?.[1], DATA_PAGES[id].name, id);
    assert.equal(src.match(/<CopyLink \/>/g)?.length, 1, id);
  }
});

test("the list holds every section of the Trade page", () => {
  assert.deepEqual(SECTIONS.map((s) => routeForSection(s.id, null).slice(2)).sort(), Object.values(TRADE_PAGES).map((p) => p.at).sort());
  for (const s of SECTIONS) {
    const hash = routeForSection(s.id, "BRK.B");
    assert.equal(openShortLink(shortLinkFor(hash)!)?.to, `/app${hash}`, s.id);
  }
});

test("a page's short address opens that page, whatever the case of the symbol", () => {
  for (const p of listedShortLinks()) {
    const o = openShortLink(p)!;
    assert.equal(shortLinkFor(o.to.slice("/app".length)), p);
    assert.equal(openShortLink(`${p}/`)?.to, o.to);
    assert.ok(o.about.endsWith(".") && o.about.length <= 160, p);
  }
  assert.equal(openShortLink("/trade/research/aapl")?.to, "/app#/research/AAPL");
  assert.equal(pageName("/trade/research/aapl", ""), "AAPL · Research");
});

test("what has no short address is not given one", () => {
  for (const h of ["", "#/bot", "#/data/pane", "#/dossier/AAPL", "#/analyze/options/not one", "#/data/constructor"]) assert.equal(shortLinkFor(h), null, h);
});

test("the app turns a short address into its own without adding a step for Back", () => {
  const app = read("App.tsx");
  for (const p of ["/map", "/data/:id", "/trade/:id", "/trade/:id/:sym"]) assert.ok(app.includes(`<Route path="${p}" component={ShortLinkRoute} />`), p);
  assert.match(app, /navigate\(to, \{ replace: true \}\)/);
});
