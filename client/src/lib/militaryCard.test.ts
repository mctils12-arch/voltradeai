import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { isInstallation, militaryCard, militaryTitle } from "./militaryCard.ts";
import { pickLabel } from "./pickLabels.ts";

const all = JSON.parse(readFileSync("datacore/military_installations.json", "utf8")).installations as Array<Record<string, unknown>>;

test("every title can be read: a name with no Latin letters becomes the site and its country, the local name below", () => {
  const shown = all.filter(isInstallation);
  assert.equal(all.length - shown.length, all.filter((p) => p.name === "мишень").length, "only the firing-range targets are left out");
  for (const p of shown) {
    const c = militaryCard(p);
    assert.match(c.title, /[A-Za-z\u00C0-\u024F]/);
    assert.equal(pickLabel("mil-inst-pt", p), c.title, "the list says what the card says");
    if (c.title !== p.name) assert.ok(c.facts.some((f) => f.label === "Local name" && f.value === p.name) && c.subtitle.includes(String(p.name)));
  }
  assert.equal(militaryTitle({ name: "войсковая часть №27964", operator_nation: "Russia" }), "Military site, Russia");
  assert.equal(militaryTitle({ name: "စစ်တပ်", operator_nation: null }), "Military site");
});

test("no empty chip: 'other' and a missing branch are left out", () => {
  const c = militaryCard({ name: "Fort Lewis", operator_nation: "United States of America", branch: null, type: "other", status: "active", source: "OpenStreetMap" });
  assert.deepEqual(c.stats, [{ label: "Status", value: "active" }]);
  assert.doesNotMatch(JSON.stringify(c), /n\/s|other|null|—/);
  for (const p of all) for (const s of militaryCard(p).stats) assert.ok(s.value.length <= 12, s.value);
});
