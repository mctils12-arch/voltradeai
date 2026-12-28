// Two facts about the methane hotspots page and one about the ticker look-up of
// the short-sale volume page, read from the source: the link, and the order in
// which their routes answer.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";

const read = (p: string) => fs.readFileSync(new URL(p, import.meta.url), "utf8");
const routes = read("../../../server/routes.ts");
const routeBody = (path: string): string => {
  const from = routes.indexOf(`app.get("${path}"`);
  assert.ok(from > 0, `${path} is registered`);
  return routes.slice(from, routes.indexOf("\n  });", from));
};

test("the source link does not lead to the oil and gas plant tracker", () => {
  const page = read("./methaneHotspots.tsx");
  assert.doesNotMatch(page, /oil-gas-plant-tracker/);
  assert.match(page, /href="https:\/\/globalenergymonitor\.org\/"/);
});

test("a warming answer is never cached for a day", () => {
  const body = routeBody("/api/data/methane-plumes/asset-stats");
  assert.ok(body.indexOf("warming_up: true") > 0);
  assert.ok(body.indexOf('res.set("Cache-Control"') > body.indexOf("warming_up: true"), "the cache header comes after the warming answer");
});

test("the short-volume ticker search says how many days it went through", () => {
  assert.match(routeBody("/api/data/short-volume/history"), /days_on_file: daysOnFile/);
});
