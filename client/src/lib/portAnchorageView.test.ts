// Hermetic tests for the port anchorage card section (PORT CONGESTION
// upgrade of the portdwell layer, 2026-12-16).
import { test } from "node:test";
import assert from "node:assert/strict";
import { fmtWait, sparkline, anchorageCardPart, anchorageLabelSuffix, anchorageByPort, disposeAnchorageLayers, maxFeatures, vramBudget, ANCHORAGE_LAYER_IDS, type AnchoragePortRow } from "./portAnchorageView.ts";
import { formatPortDetail } from "./portDetail.ts";

const ROW: AnchoragePortRow = {
  id: "port_lb", name: "Port of Long Beach", method: "documented", areas: 8,
  waiting_now: 2, avg_wait_h: 30.4, longest_wait_h: 50.2,
  longest: { mmsi: "3", name: "ALPHA", wait_h: 50.2, since: "2026-12-14T10:00:00Z", area: "Commercial Anchorage F", destination: "LONG BEACH", window_edge: false },
  window_edge_count: 0,
  vessels: [
    { mmsi: "3", name: "ALPHA", wait_h: 50.2, since: "2026-12-14T10:00:00Z", area: "Commercial Anchorage F", destination: "LONG BEACH", window_edge: false },
    { mmsi: "4", name: null, wait_h: 10.6, since: "2026-12-16T02:00:00Z", area: null, destination: "destination not reported", window_edge: false },
  ],
  completed_waits: 4, completed_median_h: 12,
  series: [
    { day: "2026-12-14", waiting_avg: null, waiting_max: null, avg_wait_h: null, completed: null, completed_median_h: null },
    { day: "2026-12-15", waiting_avg: 1, waiting_max: 2, avg_wait_h: 20, completed: 2, completed_median_h: 9 },
    { day: "2026-12-16", waiting_avg: 3, waiting_max: 3, avg_wait_h: 30, completed: null, completed_median_h: null },
  ],
};

test("fmtWait: hours under two days, days + hours above; missing is a dash", () => {
  assert.equal(fmtWait(0.4), "under 1 h");
  assert.equal(fmtWait(14.25), "14.3 h");
  assert.equal(fmtWait(50.2), "2 d 2 h");
  assert.equal(fmtWait(72), "3 d");
  assert.equal(fmtWait(null), "—");
});

test("sparkline: unrecorded days are dots, never zero bars", () => {
  assert.equal(sparkline([null, 1, 3]), "·▁█");
  assert.equal(sparkline([null, null]), "");
  assert.equal(sparkline([0, 0]), "▁▁");
});

test("card part: chips, waiting list with verbatim destination or 'destination not reported', trend, rule", () => {
  const c = anchorageCardPart(ROW, "RULE TEXT", "CAVEAT TEXT", "2026-12-16T12:30:00.000Z");
  assert.deepEqual(c.stats.map((s) => s.value), ["2", "30.4 h", "2 d 2 h"]);
  const body = c.lines.join("\n");
  assert.match(body, /8 NOAA-charted anchorage areas/);
  assert.match(body, /ALPHA: 2 d 2 h → LONG BEACH/);
  assert.match(body, /MMSI 4: 10\.6 h → destination not reported/);
  assert.match(body, /·▁█/);
  assert.match(body, /Rule: RULE TEXT/);
  assert.match(body, /CAVEAT TEXT/);
  const radius = anchorageCardPart({ ...ROW, method: "radius", waiting_now: 0, vessels: [], series: [] });
  assert.match(radius.lines.join("\n"), /ships stopped near the port: no commercial anchorage is charted/);
  assert.match(radius.lines.join("\n"), /No ships waiting at anchor now/);
  assert.equal(anchorageLabelSuffix(ROW), " · 2 at anchor");
  assert.equal(anchorageLabelSuffix(null), "");
  assert.equal(anchorageByPort({ kind: "raw", ports: [ROW] }).get("port_lb")?.waiting_now, 2);
  assert.equal(anchorageByPort(null).size, 0);
});

test("formatPortDetail: anchorage section + chips appear only when the feature carries them", () => {
  const base = { name: "Port of Long Beach", in_port_now: 5, visits_completed: 10, window_hours: 168, caveat: "DWELL CAVEAT" };
  const plain = formatPortDetail(base);
  assert.equal(plain.stats, undefined);
  assert.doesNotMatch(plain.body, /anchor/);
  const card = formatPortDetail({ ...base, anchorage: JSON.stringify(ROW), anchorage_rule: "R", anchorage_caveat: "C" });
  assert.equal(card.subtitle, "5 ships in port now · 2 waiting at anchor · past 7 days");
  assert.deepEqual(card.stats!.map((s) => s.label), ["WAITING", "AVG WAIT", "LONGEST", "IN PORT"]);
  assert.match(card.body, /Waiting at anchor \(8 NOAA-charted/);
  assert.ok(card.body.indexOf("Waiting at anchor") < card.body.indexOf("DWELL CAVEAT"));
  assert.doesNotThrow(() => formatPortDetail({ ...base, anchorage: "{not json" }));
});

test("Law IV: declared caps and a teardown that removes every layer and the source", () => {
  assert.ok(maxFeatures > 0 && vramBudget > 0);
  const live = new Set<string>([...ANCHORAGE_LAYER_IDS, "src:portdwell-anchorages"]);
  const map = {
    getLayer: (id: string) => live.has(id) || undefined, removeLayer: (id: string) => { live.delete(id); },
    getSource: (id: string) => live.has(`src:${id}`) || undefined, removeSource: (id: string) => { live.delete(`src:${id}`); },
  };
  disposeAnchorageLayers(map);
  assert.equal(live.size, 0);
  assert.doesNotThrow(() => disposeAnchorageLayers(null));
});

test("the anchorage note opens in plain words and keeps the rest of the server's note", async () => {
  const { ANCHORAGE_CAVEAT } = await import("../../../server/portAnchorage");
  const lines = anchorageCardPart({ id: "x", name: "P", waiting_now: 0, areas: 1, method: "documented", vessels: [], completed_waits: 0, series: [] } as unknown as Parameters<typeof anchorageCardPart>[0], undefined, ANCHORAGE_CAVEAT).lines.join("\n");
  assert.doesNotMatch(lines, /RAW|predictive claim|archive/);
  assert.match(lines, /not a forecast\. Waits are lower bounds/);
  assert.match(lines, /does not separate anchor from berth/);
});
