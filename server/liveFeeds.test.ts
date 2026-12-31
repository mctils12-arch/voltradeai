// Every live map layer no archive covers has a check, and a feed that stops raises a warning (2026-12-30).
import { test, afterEach } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import datacoreLayers from "../datacore/layers.json";
import { ALARM_STATUSES, buildFreshnessTable, cadenceStatus } from "./freshnessTable";
import { FEEDS, feedAgeStatus, feedRow, liveFeedRows, mergeFacts, setFeedCheckStore, setFeedSource, wiredFeeds, type FeedFact } from "./liveFeeds";
import { CHECKS, GIBS_FEEDS, CLOUD_PARTS } from "./feedChecks";
import { radiationParts, wireLiveFeeds } from "./liveFeedSources";
import { layerHealthList } from "./layerContract";

const H = 3_600_000, T0 = Date.parse("2026-12-30T00:00:00Z"), BOOT = T0 - 48 * H;
const LAYERS = (datacoreLayers as unknown as { layers: { id: string; name: string }[] }).layers;
/** the answer a healthy feed would give at `t` */
const healthy = (id: string, t: number): FeedFact => ({ okMs: t, triedMs: t, error: null, dataMs: FEEDS[id].dataEveryH ? t : null });
afterEach(() => { for (const id of wiredFeeds()) setFeedSource(id, null); setFeedCheckStore(() => null); });

const tableAt = (nowMs: number) => {
  const t = buildFreshnessTable({ streams: [], faa: { cifp: null, dtpp: null, nasr: null, aero: null }, jobs: [], feeds: liveFeedRows(nowMs, BOOT) }, nowMs);
  return { t, layers: layerHealthList(LAYERS, t.rows) };
};

test("the feed rule is the table's own rule", () => {
  for (const every of [0.25, 1, 24, 168]) for (const age of [0, 1, 1.9, 2, 2.1, 4.9, 5, 5.1, 9]) assert.equal(feedAgeStatus(age * every, every), cadenceStatus(age * every, every), `${age} x ${every}`);
});

test("EVERY feed: while it runs nothing is flagged; when it stops its layer is flagged late, then stale, in the table, in the list and at the top", () => {
  for (const id of Object.keys(FEEDS)) {
    if (FEEDS[id].how === "page") continue; // judged only while someone looks: its own test below
    setFeedSource(id, () => healthy(id, T0));
    const calm = tableAt(T0 + 60_000).layers.find((l) => l.id === id);
    assert.ok(calm, `${id} is a layer`);
    assert.equal(calm.status, "fresh", id);
    assert.equal(calm.alarm, false, id);
    const every = FEEDS[id].readEveryH;
    for (const [after, want] of [[3, "late"], [6, "stale"]] as const) {
      const { t, layers } = tableAt(T0 + after * every * H);
      const row = layers.find((l) => l.id === id)!;
      const worst = FEEDS[id].dataEveryH && FEEDS[id].dataEveryH! < every ? "stale" : want;
      assert.ok(row.status === want || row.status === worst, `${id} after ${after} intervals: ${row.status}`);
      assert.equal(row.alarm, true, id);
      assert.ok(t.not_fresh.includes(`feed:${id}`), `${id} is in the table's own warning list`);
      assert.equal(t.status, "degraded");
      assert.match(row.note, /no good answer since|has sent nothing new/, id);
    }
    setFeedSource(id, null);
  }
});

test("a source that answers but sends the same old record is flagged too (the flood picture that ended on Dec 16)", () => {
  for (const [id, spec] of Object.entries(FEEDS)) {
    if (!spec.dataEveryH || spec.how === "page") continue;
    const now = T0 + 6 * spec.dataEveryH * H;
    const r = feedRow(id, spec, { okMs: now, dataMs: T0, error: null }, now, BOOT);
    assert.equal(r.status, "stale", id);
    assert.match(r.note!, /has sent nothing new since 2026-12-30 00:00 UTC/, id);
    assert.equal(r.age_h, 6 * spec.dataEveryH, `${id}: the age shown is the record's, not the answer's`);
  }
  const floods = feedRow("floods", FEEDS.floods, { okMs: T0, dataMs: Date.parse("2026-12-16"), error: null }, T0, BOOT);
  assert.deepEqual([floods.status, floods.age_h], ["stale", 336]);
});

test("one dead source of a feed with several flags the feed and names it", () => {
  const parts = [{ name: "GOES-East", dataMs: T0, everyH: 1 }, { name: "GOES-West", dataMs: T0 - 7 * H, everyH: 1 }];
  const r = feedRow("lightning", FEEDS.lightning, { okMs: T0, parts }, T0, BOOT);
  assert.equal(r.status, "stale");
  assert.match(r.note!, /^GOES-West has sent nothing new since 2026-12-29 17:00 UTC/);
  const gone = feedRow("lightning", FEEDS.lightning, { okMs: T0, parts: [{ ...parts[0] }, { ...parts[1], dataMs: null }] }, T0, BOOT);
  assert.equal(gone.status, "dead");
  assert.match(gone.note!, /^GOES-West has sent nothing new;/);
});

test("nothing is called fresh without an answer to point to", () => {
  const w = FEEDS.weather;
  assert.equal(feedRow("weather", w, null, T0, BOOT).status, "dead", "nobody wired it");
  assert.equal(feedRow("weather", w, { okMs: null }, T0, T0 - 0.5 * H).status, "idle", "the server has just started");
  const never = feedRow("weather", w, { okMs: null, error: "HTTP 503 from nowcoast.noaa.gov" }, T0, BOOT);
  assert.equal(never.status, "dead");
  assert.match(never.note!, /no answer since the server started.*HTTP 503/);
  setFeedSource("graph", () => { throw new Error("boom"); });
  assert.equal(liveFeedRows(T0, BOOT).find((r) => r.id === "feed:graph")!.status, "dead", "a broken source is a warning, not a gap in the table");
});

test("a finished set is judged on whether it can be reached, and says what it covers", () => {
  const r = feedRow("surfacewater", FEEDS.surfacewater, { okMs: T0 }, T0, BOOT);
  assert.deepEqual([r.status, r.age_h], ["fresh", null]);
  assert.match(r.note!, /a finished set \(1984 to 2021\)/);
  assert.equal(feedRow("surfacewater", FEEDS.surfacewater, { okMs: T0 - 6 * 24 * H }, T0, BOOT).status, "stale");
});

test("space junk (only the page can read it): flagged on what a page got; not judged when nobody looks", () => {
  const s = FEEDS.space_junk;
  assert.equal(feedRow("space_junk", s, { okMs: null }, T0, BOOT).status, "idle");
  assert.equal(feedRow("space_junk", s, { okMs: T0, triedMs: T0, dataMs: T0 - 20 * H }, T0 + 24 * H, BOOT).status, "fresh");
  assert.equal(feedRow("space_junk", s, { okMs: T0 - 6 * 24 * H, triedMs: T0, error: "HTTP 403", dataMs: T0 - 6 * 24 * H }, T0, BOOT).status, "stale", "pages keep failing");
  assert.equal(feedRow("space_junk", s, { okMs: T0, triedMs: T0, dataMs: T0 - 11 * 24 * H }, T0, BOOT).status, "stale", "it answers with old orbits");
  assert.equal(feedRow("space_junk", s, { okMs: T0, triedMs: T0, dataMs: T0 }, T0 + 72 * H, BOOT).status, "idle", "nobody has looked for three days");
});

test("two witnesses: the newer good answer counts, with the later try's error", () => {
  const m = mergeFacts({ okMs: 10, triedMs: 10, dataMs: 5 }, { okMs: 4, triedMs: 20, error: "x", dataMs: 6 })!;
  assert.deepEqual([m.okMs, m.dataMs, m.error, m.triedMs], [10, 6, "x", 20]);
  assert.equal(mergeFacts(null, null), null);
});

test("ratchet: every feed is a real layer and has a wired source or a timed check", () => {
  const ids = new Set(LAYERS.map((l) => l.id));
  wireLiveFeeds();
  const routes = fs.readFileSync(new URL("./routes.ts", import.meta.url), "utf8");
  for (const [id, spec] of Object.entries(FEEDS)) {
    assert.ok(ids.has(id), `${id} is not a layer`);
    const inRoutes = routes.includes(`setFeedSource("${id}"`) || routes.includes(`addFeedCheck("${id}"`) || (id.startsWith("cameras_") && routes.includes("addFeedCheck(`cameras_${id}`"));
    assert.ok(spec.how === "page" || wiredFeeds().includes(id) || CHECKS.has(id) || inRoutes, `${id}: nothing says how it is doing`);
    // what the server reads only while someone looks needs a check of its own in between
    if (spec.how === "asked" || spec.how === "checked") assert.ok(CHECKS.has(id) || inRoutes, `${id}: no timed check`);
    if (CHECKS.has(id)) assert.ok(CHECKS.get(id)!.everyMs <= spec.readEveryH * H, `${id}: asked less often than its row expects`);
  }
});

test("ratchet: the checks ask about the very pictures the map draws", () => {
  const read = (p: string): string => fs.readFileSync(new URL(`../client/src/${p}`, import.meta.url), "utf8");
  const page = ["pages/datamap.tsx", "lib/gibs.ts", "lib/seaSurfaceTemp.ts", "lib/floodExtent.ts"].map(read).join("\n");
  for (const [id, g] of Object.entries(GIBS_FEEDS)) assert.match(page, new RegExp(`${g.layer.replace(/[.]/g, "\\.")}"[\\s\\S]{0,60}${g.set}`), `${id}: the map no longer draws ${g.layer}`);
  for (const s of ["nowcoast.noaa.gov/geoserver/observations/weather_radar/ows", "layers=base_reflectivity_mosaic", "global-surface-water/tiles2021/occurrence/", "jrc_global_forest_cover/latest/dynamic/", "hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer"]) assert.ok(page.includes(s), s);
  const clouds = ["satellites", "radar", "air"].map((f) => read(`lib/clouds3d/${f}.ts`)).join("\n");
  for (const p of CLOUD_PARTS) assert.ok(clouds.includes(p.bucket), p.bucket);
  for (const s of ["ABI-L2-ACHA2KMF", "GMGSI_LW", "MergedReflectivityQC_", "pgrb2.1p00"]) assert.ok(clouds.includes(s), s);
});

test("radiation: the newest reading of each network, and a network that sent none is missing, not fresh", () => {
  const p = radiationParts([{ network: "bfs-de", time: "2026-12-30T00:00:00Z" }, { network: "bfs-de", time: "2026-12-29T00:00:00Z" }, { network: "hc-ca", time: null }] as never);
  assert.deepEqual(p.map((x) => [x.name, x.dataMs]), [["Germany", T0], ["Finland", null], ["Canada", null], ["United States", null]]);
});

test("alarm words are the table's", () => assert.deepEqual([...ALARM_STATUSES], ["late", "stale", "dead"]));
