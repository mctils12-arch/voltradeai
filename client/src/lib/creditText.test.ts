import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { plainLicence, plainSourceName, plainWhere } from "./creditText";
import { CREDIT_SOURCES, SITE_PAGE_CREDITS } from "./credits";

const INTERNAL = /wishlist|AWAITING|this session|re-read|licenseInfo|\bread \d{4}-|key signup|registered account|[0-9a-f]{20,}|\/app\b|owner only|tripwire/i;

test("no working note is left in any name, licence or place on the Credits page", () => {
  for (const s of CREDIT_SOURCES) {
    assert.doesNotMatch(plainSourceName(s.name).name, INTERNAL, s.id);
    assert.doesNotMatch(plainLicence(s.license), INTERNAL, s.id);
    assert.ok(plainLicence(s.license).length > 2, `${s.id} still states a licence`);
    assert.doesNotMatch(s.credit, INTERNAL, `${s.id}: the credit line is printed as written`);
  }
  for (const s of SITE_PAGE_CREDITS) {
    assert.doesNotMatch(plainWhere(s.where), INTERNAL, s.id);
    assert.doesNotMatch(plainLicence(s.license), INTERNAL, s.id);
  }
});

test("a named licence is never lost", () => {
  const LICENCE = /CC BY(?:-[A-Z]+)* \d\.\d|CC0(?: 1\.0)?|ODbL(?: 1\.0)?|NLOD 2\.0|dl-de\/by-2-0|Open Government Licence[^,;(]*|public domain|OGL-Canada 2\.0/g;
  for (const s of [...CREDIT_SOURCES, ...SITE_PAGE_CREDITS]) {
    assert.deepEqual(plainLicence(s.license).match(LICENCE), s.license.match(LICENCE), s.id);
  }
});

test("lines with nothing to remove are unchanged, brackets included", () => {
  for (const t of [
    "ODbL 1.0", "CC BY 4.0 (SEANOE DOI 10.17882/42182)", "US public domain (USGS data release; metadata use constraint: None)",
    "CC BY-NC-SA 3.0 (non-commercial, share-alike)", "Mixed: public domain plus attribution-required sources (see the Terrain Tiles attribution page)",
  ]) assert.equal(plainLicence(t), t);
});

test("the notes go and the terms stay", () => {
  assert.equal(plainLicence("CC BY 4.0 (with a non-commercial promise at download, see wishlist 2026-12-07)"),
    "CC BY 4.0 (with a non-commercial promise at download)");
  assert.equal(plainLicence("OHGO Public API terms (publicapi.ohgo.com/docs/terms-of-use, read 2026-12-16): free service"),
    "OHGO Public API terms (publicapi.ohgo.com/docs/terms-of-use): free service");
  assert.equal(plainLicence("NCDOT ArcGIS item eace738dc8d44ff99b2793459572d86e licenseInfo (read 2026-12-16): liability disclaimer only, no use restriction stated"),
    "NCDOT: liability disclaimer only, no use restriction stated");
  assert.equal(plainLicence("Nevada 511 developer API (shared 511-platform API; key per registered account; access agreement accepted at key signup, not readable without an account). nvroads.com shows a privacy page only; no site terms page found."),
    "Nevada 511 developer API.");
  assert.equal(plainLicence("Not verified this session"), "Terms not confirmed");
  assert.deepEqual(plainSourceName("511GA traffic cameras (Cameras group) — AWAITING KEY"), { name: "511GA traffic cameras (Cameras group)", off: true });
  assert.deepEqual(plainSourceName("OpenStreetMap"), { name: "OpenStreetMap", off: false });
  assert.equal(plainWhere("/app macro pages"), "Macro pages");
});

test("the page prints every credit line as the licence words it", () => {
  const src = readFileSync(new URL("../pages/credits.tsx", import.meta.url), "utf8");
  assert.match(src, /\{s\.credit\}/);
  assert.doesNotMatch(src, /\{s\.(?:license|name|where|reason)\}/, "names, licences and places go through creditText");
});
