// The landing page says only what the product does today (2026-12-27).
// Before: it sold automated trading on a visitor's own brokerage account
// (owner-only in code, and /about says it is not offered), showed an invented
// NVDA quote and tape, printed "figures shown on this page are placeholders",
// and linked Privacy, Disclosures and Security to "#".
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const read = (f: string) => fs.readFileSync(path.join(here, f), "utf8");
const body = read("_landing_body.html.txt");
const landing = read("landing.tsx");
const app = read("../App.tsx");
const visible = body.replace(/<!--[\s\S]*?-->/g, "").replace(/<[^>]+>/g, " ");

test("no sale of automated trading, no price and no checkout on the page", () => {
  for (const re of [/connect your brokerage/i, /automated trading/i, /strateg(y|ies)/i, /\bbot\b/i, /\$\s?\d/, /\/ ?month/i, /most popular/i]) {
    assert.ok(!re.test(visible), `landing copy must not match ${re}`);
  }
  assert.ok(!body.includes("/pricing"), "paying does not work yet, so the page sends nobody to it");
});

test("no placeholder text, invented quotes or invented customers", () => {
  for (const re of [/placeholder/i, /lorem/i, /NVDA/, /trusted by/i, /testimonial/i, /customers? (say|love)/i]) {
    assert.ok(!re.test(visible), `landing copy must not match ${re}`);
  }
});

test("every link leads somewhere: a section on the page, a route in App.tsx or a server page", () => {
  const hrefs = [...body.matchAll(/href="([^"]*)"/g)].map((m) => m[1]);
  assert.ok(hrefs.length > 10);
  const serverPages = new Set(["/terms", "/api/_internal/export"]);
  for (const h of hrefs) {
    if (h.startsWith("mailto:")) continue;
    assert.notEqual(h, "#", "a bare # link goes nowhere");
    if (h.startsWith("#")) { assert.ok(body.includes(`id="${h.slice(1)}"`), `${h} has no section`); continue; }
    const route = h.split(/[#?]/)[0];
    assert.ok(route === "/" || serverPages.has(route) || app.includes(`path="${route}"`), `${h} has no route`);
  }
});

test("every picture on the page is a file we ship, with a description", () => {
  const imgs = [...body.matchAll(/<img\b[\s\S]*?>/g)].map((m) => m[0]);
  assert.ok(imgs.length >= 4);
  for (const img of imgs) {
    const src = /src="\/([^"]+)"/.exec(img)?.[1];
    assert.ok(src && fs.existsSync(path.join(here, "../../public", src)), `missing picture: ${src}`);
    assert.ok(/alt="[^"]{12,}"/.test(img), `no description: ${src}`);
  }
});

test("the paid tools are worded as planned, and the footer states the limits", () => {
  assert.match(visible, /planning paid tools[\s\S]*They aren&rsquo;t ready yet/);
  assert.match(visible, /Not for navigation/);
  assert.match(visible, /can drop out far from land/);
});

test("the page is about the whole site, not one product (owner, 2026-12-27)", () => {
  for (const re of [/In the air/, /At sea/, /Power and industry/, /Weather and hazards/, /Markets/, /Data access/]) assert.match(visible, re);
});

test("it says an account is needed, everywhere it used to say it was not (owner, 2026-12-28)", () => {
  const index = read("../../index.html");
  for (const text of [visible, index]) {
    assert.ok(!/open to everyone|no account needed|don&rsquo;t need an account/i.test(text));
    assert.match(text, /You need an account, and some features are free\./);
  }
  assert.ok(body.includes('data-route="/login?new=1"'), "a way to make an account");
});

test("no page promises that everything is free (owner, 2026-12-28: \"an account it just free for some features\")", () => {
  const pages = [visible, read("../../index.html"), read("../App.tsx"), ...["profile", "pricing", "developers", "about", "login", "watchlist"].map((p) => read(`${p}.tsx`))];
  for (const text of pages) assert.ok(!/opens (all|the whole)|everything on the site is free|free forever|look up any stock for free|at no cost|a free account/i.test(text), text.match(/.{40}(opens (all|the whole)|site is free|any stock for free|at no cost|a free account).{20}/i)?.[0]);
});

test("signed-out buttons and signed-in buttons are both there, and landing.tsx switches them", () => {
  assert.ok((body.match(/data-when="out"/g) ?? []).length >= 3 && (body.match(/data-when="in"/g) ?? []).length >= 3);
  for (const m of body.matchAll(/<a href="([^"]+)"[^>]*data-when="out"/g)) assert.match(m[1], /^\/login/);
  assert.match(landing, /dataset\.account = "in"/);
});

test("log in is there for a visitor, top and middle; signed in, the page names the account and offers a way out (owner, 2026-12-29)", () => {
  const css = read("_landing_styles.css.txt");
  assert.equal((body.match(/<a href="\/login" data-route="\/login"[^>]*data-when="out">Log in<\/a>/g) ?? []).length, 2);
  assert.match(css, /\.vt-landing-root nav \{ position: fixed/, "the bar with Log in stays while the page scrolls");
  // hidden only once the server has said who is signed in: the out buttons are never hidden by default or by width
  assert.ok(![...css.matchAll(/([^{}]*)\{([^{}]*)\}/g)].some(([, sel, rule]) => /data-when="out"/.test(sel) && /display: none/.test(rule) && !/data-account="in"/.test(sel)));
  assert.ok(body.includes('id="me-email"') && body.includes('id="me-out"') && body.includes('id="me-letter"'));
  assert.match(landing, /textContent = text/, "the address is put in as text, never as markup");
  assert.match(landing, /"\/api\/auth\/logout", \{ method: "POST"/);
});

test("the page reads only what the server leaves open (server/accountGate.ts)", async () => {
  const { needsAccount } = await import("../../../server/accountGate");
  const urls = [...landing.matchAll(/["'`](\/api\/[^"'`?]*)/g)].map((m) => m[1]);
  assert.ok(urls.length >= 4);
  for (const u of urls) assert.equal(needsAccount(u), false, `${u} needs an account, so the front page can't show it`);
});

test("contact address and API section (owner, 2026-12-28)", () => {
  assert.ok(body.includes('href="mailto:hello@voltradeai.com"'));
  assert.ok(body.includes('id="api"') && body.includes('href="#api"') && body.includes('href="#contact"'));
});

test("the page asks for nothing it does not use: no location prompt, no third-party script", () => {
  assert.ok(!/geolocation/.test(landing + body), "the old map script asked every visitor for their location and never used it");
  assert.ok(!/cdnjs|jsdelivr|new Function/.test(landing + body));
});

test("the live globe hooks the visual harness drives stay in place", () => {
  for (const s of ['id="data-intel"', 'id="di-globe"']) assert.ok(body.includes(s));
  for (const s of ["__vtGlobe", '"di-air-p"', '"di-sites-p"']) assert.ok(landing.includes(s));
});

test("the feeds number is the count of feeds with saved data, never layers added to archives (owner asked, 2026-12-27)", () => {
  // It read 331 "data streams recording": 279 map layers plus 52 archive folders.
  assert.match(visible, /feeds with saved data/);
  assert.ok(!/streams recording/.test(visible));
  assert.ok(!/streams_recording/.test(read("landingStats.ts")));
});

test("the app's shared heading rule (spaced capitals) does not reach this page", () => {
  const shared = read("../index.css");
  assert.match(shared, /h1, h2, h3, \.section-heading \{[^}]*text-transform: uppercase/, "the rule this guards against");
  const css = read("_landing_styles.css.txt");
  assert.match(css, /\.vt-landing-root h1, \.vt-landing-root h2, \.vt-landing-root h3 \{ font-family: var\(--sans\); text-transform: none;/);
});

test("space junk: a real screen, light, and honest about what is missing (owner, 2026-12-27)", () => {
  const at = body.indexOf('id="space-junk"');
  assert.ok(at > 0 && at < body.indexOf('id="markets"'), "it comes after the map sections and before the stocks");
  const part = body.slice(at, body.indexOf("</section>", at));
  assert.match(part, /real screen from the live map/);
  assert.match(part, /too small to track aren&rsquo;t shown/);
  assert.match(part, /loading="lazy"/);
  assert.ok(fs.statSync(path.join(here, "../../public/landing/space-junk.webp")).size <= 180_000, "a phone downloads this");
});
