import { test } from "node:test";
import assert from "node:assert/strict";
import { FrameLoop, type FrameHost } from "../../render/frameCore.ts";
import {
  GridReplayFollower, asGridAnswer, gridUrl, fmtMw, fmtChange, gridRegionLine, gridStatusLine,
  type GridAtAnswer, type GridRegionReading,
} from "./gridReplay.ts";

const T0 = Date.UTC(2026, 11, 4, 14) / 1000;
const region = (over: Partial<GridRegionReading> = {}): GridRegionReading => ({
  respondent: "ERCO", label: "Texas (ERCOT)", status: "ok", hour: "2026-12-04T14", demand_mwh: 55000, demand_24h_earlier_mwh: 50000, change_24h_pct: 10, age_sec: 1200, ...over,
});
const answer = (over: Partial<GridAtAnswer> = {}): GridAtAnswer => ({
  kind: "raw", layer: "grid", predictive: false, at: T0, hour: "2026-12-04T14", status: "ok",
  regions: [region(), region({ respondent: "CISO", label: "California (CAISO)", demand_mwh: 30000, demand_24h_earlier_mwh: null, change_24h_pct: null })],
  note: "", basis: "RAW", ...over,
});

test("guard, URL bucketed to the hour, number words", () => {
  assert.equal(asGridAnswer({}), null);
  assert.equal(asGridAnswer({ layer: "grid", regions: [], at: 1 }), null);
  assert.ok(asGridAnswer(answer()));
  assert.equal(gridUrl(T0 + 3599), `/api/data/replay/grid?at=${T0}`);
  assert.equal(fmtMw(452_310), "452k MW");
  assert.equal(fmtMw(9_400), "9,400 MW");
  assert.equal(fmtMw(null), "–");
  assert.equal(fmtChange(-3.25), "-3.3% vs 24 h earlier");
  assert.equal(fmtChange(10), "+10.0% vs 24 h earlier");
  assert.equal(fmtChange(null), "no reading 24 h earlier");
});

test("lines: each region's hour and its age against the playhead; plain words for no reading", () => {
  assert.equal(gridRegionLine(region(), T0 + 1200, T0), "Texas (ERCOT): 55k MW, +10.0% vs 24 h earlier · hour 14 UTC, 20 min before the playhead");
  assert.match(gridRegionLine(region({ status: "stale", hour: "2026-12-04T11" }), T0 + 1200, T0), /hour 11 UTC, 3\.3 h before the playhead/);
  assert.equal(gridRegionLine(region({ status: "none", hour: null, demand_mwh: null }), T0, T0), "Texas (ERCOT): no reading in the 6 hours before this time");
  assert.match(gridStatusLine(answer(), false), /hour 14 UTC: 2 of 2 regions report this hour\. Descriptive, not a stress signal\./);
  assert.match(gridStatusLine(answer({ status: "partial" }), false), /the rest show an earlier hour or nothing/);
  assert.match(gridStatusLine(answer({ status: "not_recorded" }), false), /holds no reading for this time/);
  assert.match(gridStatusLine(null, true), /reading the archive/);
});

function manualLoop() {
  let clock = 1000;
  const host: FrameHost = { now: () => clock, scheduler: { request: () => 0, cancel: () => {} }, visibility: { isHidden: () => false, subscribe: () => () => {} } };
  const loop = new FrameLoop(() => host);
  return { loop, step: (ms: number, n = 1) => { for (let i = 0; i < n; i++) { clock += ms; loop.tick(clock); } } };
}
type Pending = { url: string; resolve: (v: unknown) => void };
function fakeFetch() {
  const pending: Pending[] = [];
  const impl = (url: string, init?: { signal?: AbortSignal }) => new Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>((resolve, reject) => {
    init?.signal?.addEventListener("abort", () => reject(Object.assign(new Error("aborted"), { name: "AbortError" })));
    pending.push({ url, resolve: resolve as (v: unknown) => void });
  });
  const respond = (p: Pending, body: unknown, ok = true) => p.resolve({ ok, status: ok ? 200 : 500, json: async () => body });
  return { impl, pending, respond };
}
const flush = () => new Promise((r) => setTimeout(r, 0));

test("follower: one read per playhead hour, cleared by a failed read, a scrub back served from memory, torn down", async () => {
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  let playhead = T0 + 600;
  const fol = new GridReplayFollower({ clock: () => ({ value: playhead, target: playhead }), onState: () => {}, fetchImpl: f.impl, loop });
  step(16);
  assert.equal(f.pending.length, 1);
  assert.equal(f.pending[0].url, `/api/data/replay/grid?at=${T0}`);
  f.respond(f.pending[0], answer());
  await flush();
  assert.equal(fol.getState().data?.regions.length, 2);
  playhead = T0 + 1800;
  step(16, 40);
  assert.equal(f.pending.length, 1, "same hour: no second read");
  playhead = T0 + 3 * 3600;
  step(16, 40);
  f.respond(f.pending[1], { error: "boom" }, false);
  await flush();
  assert.equal(fol.getState().data, null, "another hour's numbers never stay up");
  assert.equal(fol.getState().error, "boom");
  playhead = T0 + 100;
  step(16, 40);
  assert.equal(f.pending.length, 2, "a scrub back to a read hour comes from memory");
  assert.equal(fol.getState().data?.hour, "2026-12-04T14");
  fol.dispose();
  playhead = T0 + 9 * 3600;
  step(16, 40);
  assert.equal(f.pending.length, 2, "nothing reads after teardown");
});
