// /data map work order Part 2, piece 3: the stale alarm for built map datasets.
// Each dataset declares how old its data may get (datacore/datasets.json
// max_age_h); past it the freshness table's row is "stale", which degrades
// /api/health's informational block and NEVER the HTTP code.
import { test } from "node:test";
import assert from "node:assert/strict";
import { datasetAge, datasetAgeSentence, whenMs, type DatasetDecl, type DatasetManifestLite } from "../shared/datasetFreshness";
import { DATASET_DECLS, datasetRows, liveDatasetRows, setTilesetManifestSource, tilesetSnapshotLite, useTilesetPointerModule } from "./datasetFreshness";
import { refreshTilesets, tilesetsSnapshot, resetTilesetsForTest, type TilesetState } from "./tilesetPointers";
import { buildFreshnessTable, freshnessHealthBlock, type FaaInputs } from "./freshnessTable";
import { healthHttpCode } from "./healthGate";
import indexJson from "../datacore/dataset_manifests.json";

const H = 3_600_000;
const DECL: DatasetDecl = { id: "wells", label: "Oil and gas wells", layer: "wells", storage: "repo", builder: "scripts/wells_build.py", rebuild_every_h: 720, max_age_h: 2160 };
const SRC = Date.UTC(2026, 11, 1);
const M: DatasetManifestLite = { dataset_id: "wells", version: "20261208T001206Z-3f2a9c1b", built_at: "2026-12-08T00:12:06Z", source_date: "2026-12-01", feature_count: 55123 };
const noFaa: FaaInputs = { cifp: null, dtpp: null, nasr: null, aero: null };

test("age runs from the OLDEST source date, not the build date", () => {
  const a = datasetAge(DECL, M, SRC + 10 * 24 * H);
  assert.deepEqual(a, { status: "fresh", age_h: 240, basis: "source_date", as_of: "2026-12-01T00:00:00.000Z", rebuild_due: false, version: M.version });
});

test("stale only past max_age_h; at the limit it is still fresh; rebuild due after rebuild_every_h", () => {
  assert.equal(datasetAge(DECL, M, SRC + 2160 * H).status, "fresh");
  assert.equal(datasetAge(DECL, M, SRC + 2160.1 * H).status, "stale");
  assert.equal(datasetAge(DECL, M, SRC + 720 * H).rebuild_due, false);
  const due = datasetAge(DECL, M, SRC + 721 * H);
  assert.equal(due.rebuild_due, true);
  assert.equal(due.status, "fresh"); // due is the scheduler's cue, not an alarm
});

test("no stated source date: the build date, labelled as such; no manifest: dead, never a guessed age", () => {
  const a = datasetAge(DECL, { ...M, source_date: null }, Date.parse("2026-12-09T00:12:06Z"));
  assert.equal(a.basis, "built_at");
  assert.equal(a.age_h, 24);
  assert.match(datasetAgeSentence(DECL, a), /^built 2026-12-08, 1 d old/);
  const d = datasetAge(DECL, null, SRC);
  assert.deepEqual(d, { status: "dead", age_h: null, basis: null, as_of: null, rebuild_due: false, version: null });
  assert.match(datasetAgeSentence(DECL, d), /no manifest recorded/);
  assert.equal(datasetAge(DECL, { ...M, source_date: "not a date", built_at: "nor this" }, SRC).status, "dead");
  assert.equal(whenMs("2026-12-01"), SRC);
});

test("the sentence says stale, the limit, a due rebuild and a refused build", () => {
  const a = datasetAge(DECL, M, SRC + 95 * 24 * H);
  const s = datasetAgeSentence(DECL, a, { version: "x", built_at: "2027-03-01T00:00:00Z", reason: "feature_count fell 10.0% (5,381 -> 4,842), limit 5%" });
  assert.equal(s, "data as of 2026-12-01, 95 d old; STALE: past its 90 d limit; rebuild due (every 30 d); last rebuild refused 2027-03-01: feature_count fell 10.0% (5,381 -> 4,842), limit 5%");
  assert.equal(datasetAgeSentence(DECL, datasetAge(DECL, M, SRC + 5 * H)), "data as of 2026-12-01, 5 h old; stale after 90 d");
});

test("rows: repo manifests judged; a missing one is dead; an r2 tileset waits for its pointer, then is judged", () => {
  const r2: DatasetDecl = { ...DECL, id: "rigs", label: "Rigs", storage: "r2" };
  const gone: DatasetDecl = { ...DECL, id: "gone", label: "Gone" };
  const now = SRC + 100 * 24 * H;
  const rows = datasetRows([DECL, gone, r2], { wells: M }, {}, null, now);
  assert.deepEqual(rows.map((r) => [r.id, r.group, r.status, r.cadence_h]), [
    ["dataset:wells", "dataset", "stale", 720], ["dataset:gone", "dataset", "dead", 720], ["dataset:rigs", "dataset", "idle", 720]]);
  assert.match(rows[0].note!, /^20261208T001206Z-3f2a9c1b, 55,123 features; data as of 2026-12-01, 100 d old; STALE/);
  assert.equal(rows[0].newest, "2026-12-01T00:00:00.000Z");
  assert.match(rows[2].note!, /pointers have not been read yet/);
});

test("an r2 tileset's row says in words whether its pointer was read, is held, or was never published", () => {
  const r2: DatasetDecl = { ...DECL, id: "rigs", label: "Rigs", storage: "r2" };
  const rigs = { ...M, dataset_id: "rigs" };
  const snap = (t: Record<string, unknown>, unavailable: Record<string, string> = {}) =>
    ({ tilesets: t, unavailable } as unknown as Parameters<typeof datasetRows>[3]);
  // read: judged by age, the read time shown
  const read = datasetRows([r2], {}, {}, snap({ rigs: { manifest: rigs, read_at: "2026-12-02T00:05:00Z", held: null } }), SRC + 24 * H)[0];
  assert.equal(read.status, "fresh");
  assert.match(read.note!, /1 d old; stale after 90 d; pointer read 2026-12-02 00:05 UTC$/);
  // held: the last version read is served; an alarm (late) even while its data is young; stale wins when old
  const held = { rigs: { manifest: rigs, read_at: "2026-12-02T00:05:00Z", held: { since: "2026-12-02T06:00:00Z", reason: "R2 GET 503" } } };
  const h = datasetRows([r2], {}, {}, snap(held), SRC + 24 * H)[0];
  assert.equal(h.status, "late");
  assert.match(h.note!, /HELD: the pointer could not be re-read since 2026-12-02 06:00 UTC \(R2 GET 503\), so the version last read 2026-12-02 00:05 UTC is served$/);
  assert.equal(datasetRows([r2], {}, {}, snap(held), SRC + 100 * 24 * H)[0].status, "stale");
  // unavailable: declared, never published
  const u = datasetRows([r2], {}, {}, snap({}, { rigs: "no tiles/rigs.current.json in the bucket" }), SRC)[0];
  assert.equal(u.status, "dead");
  assert.equal(u.note, "declared but not published: no tiles/rigs.current.json in the bucket");
  assert.equal(datasetRows([r2], {}, {}, snap({}), SRC)[0].note, "declared but not published: no pointer in the bucket for this tileset");
});

test("a stale dataset degrades the freshness block and never changes the HTTP code", () => {
  const rows = datasetRows([DECL], { wells: M }, {}, null, SRC + 100 * 24 * H);
  const t = buildFreshnessTable({ streams: [], faa: noFaa, jobs: [], datasets: rows }, SRC + 100 * 24 * H);
  assert.equal(t.status, "degraded");
  assert.ok(t.not_fresh.includes("dataset:wells"));
  assert.equal(t.rows[0].id, "dataset:wells"); // the alarm sorts first
  const payload = { status: "degraded", checks: { server: { status: "ok" }, database: { status: "ok" }, freshness: freshnessHealthBlock(t) } };
  assert.equal(healthHttpCode(payload), 200);
  // control: the same dataset inside its age leaves the block ok
  const ok = buildFreshnessTable({ streams: [], faa: noFaa, jobs: [], datasets: datasetRows([DECL], { wells: M }, {}, null, SRC + 24 * H) }, SRC + 24 * H);
  assert.equal(ok.status, "ok");
});

test("live rows: every declared dataset has a row; every repo dataset has a served manifest and is judged from it", () => {
  setTilesetManifestSource(null);
  const idx = indexJson as unknown as { datasets: Record<string, DatasetManifestLite> };
  const repo = DATASET_DECLS.filter((d) => d.storage === "repo");
  assert.ok(repo.length >= 3);
  for (const d of repo) {
    const m = idx.datasets[d.id];
    assert.ok(m, `${d.id}: no served manifest`);
    // the age runs from the oldest stated source date, else from the build ("built")
    const src = whenMs(m.source_date) ?? whenMs(m.built_at)!;
    const row = (t: number) => liveDatasetRows(t).find((r) => r.id === `dataset:${d.id}`)!;
    const fresh = row(src + 24 * H);
    assert.equal(fresh.newest, new Date(src).toISOString(), d.id);
    if (m.source_date == null) assert.match(fresh.note!, / built \d{4}-\d{2}-\d{2}, /, d.id);
    if (d.builder == null) assert.match(fresh.note!, /cannot be rebuilt: no build script in the repo/, d.id);
    if (d.max_age_h == null) {
      // not aged: shown with its date, never judged, however old
      assert.equal(fresh.status, "session", d.id);
      assert.equal(row(src + 50 * 8760 * H).status, "session", d.id);
      assert.match(fresh.note!, new RegExp(`not aged: ${d.max_age_note!.slice(0, 20).replace(/[()]/g, ".")}`), d.id);
      continue;
    }
    assert.equal(fresh.status, "fresh", d.id);
    assert.equal(row(src + (d.max_age_h + 1) * H).status, "stale", d.id);
  }
  assert.equal(liveDatasetRows().length, DATASET_DECLS.length);
});

test("the scheduler's last run reaches the row: a failure or a timeout says why; a refusal is said once, by the refusal", () => {
  const now = SRC + 24 * H;
  const lr = (outcome: "published" | "unchanged" | "refused" | "failed" | "timeout", reason: string | null = null) =>
    ({ wells: { started_at: "2026-12-02T01:00:00Z", finished_at: "2026-12-02T01:20:00Z", outcome, version: M.version, reason } });
  const note = (x: ReturnType<typeof lr>) => datasetRows([DECL], { wells: M }, {}, null, now, x)[0].note!;
  assert.match(note(lr("failed", "Traceback...\nSystemExit: no Overpass mirror answered")), /; last scheduled rebuild 2026-12-02 failed: SystemExit: no Overpass mirror answered$/);
  assert.match(note(lr("timeout")), /; last scheduled rebuild 2026-12-02 ran out of its time budget$/);
  assert.match(note(lr("unchanged")), /; last scheduled rebuild 2026-12-02 unchanged$/);
  assert.doesNotMatch(note(lr("refused", "x")), /last scheduled rebuild/);
  // control: no run recorded, no clause
  assert.doesNotMatch(datasetRows([DECL], { wells: M }, {}, null, now)[0].note!, /scheduled/);
  // a run never changes the status: the age does
  assert.equal(datasetRows([DECL], { wells: M }, {}, null, now, lr("failed", "x"))[0].status, "fresh");
});

test("bucket archives (power grid): judged from their bundled manifest; a header-only manifest says so", () => {
  const idx = indexJson as unknown as { datasets: Record<string, DatasetManifestLite> };
  const bucket = DATASET_DECLS.filter((d) => d.storage === "bucket");
  assert.ok(bucket.length >= 6);
  for (const d of bucket) {
    const m = idx.datasets[d.id];
    assert.ok(m, d.id);
    const r = liveDatasetRows(whenMs(m.built_at)! + 24 * H).find((x) => x.id === `dataset:${d.id}`)!;
    assert.equal(r.status, "fresh", d.id);
    assert.match(r.note!, / built \d{4}-\d{2}-\d{2}, /); // no OSM extract date in the archive: the upload date, labelled "built"
    assert.equal(/header-verified only/.test(r.note!), m.verification === "header", d.id);
  }
  // control: the same manifest marked header-only gains the clause
  const d = bucket[0];
  const head = { ...idx.datasets[d.id], verification: "header" as const };
  assert.match(datasetRows([d], { [d.id]: head }, {}, null, Date.now())[0].note!, /; header-verified only: size, ETag and counts read from the bucket, sha256 not yet read$/);
});

test("the tileset pointer module's registration is read, and a throwing source is treated as not read", () => {
  const r2 = DATASET_DECLS.find((d) => d.storage === "r2");
  setTilesetManifestSource(() => { throw new Error("boom"); });
  assert.doesNotThrow(() => liveDatasetRows());
  if (r2) assert.equal(liveDatasetRows().find((r) => r.id === `dataset:${r2.id}`)!.status, "idle");
  setTilesetManifestSource(null);
});

test("the pointer module's own state becomes the rows: not read, read, then held when a re-read fails", async () => {
  const r2: DatasetDecl = { ...DECL, id: "rigs", label: "Rigs", storage: "r2" };
  const pointer = {
    ...M, dataset_id: "rigs", status: "published",
    tileset: { contract: 1, file: "rigs_20261208t001206z_3f2a9c1b.pmtiles", minzoom: 0, maxzoom: 10, bounds: [-180, -85, 180, 85], sublayers: [{ id: "rigs", geometry: "point", feature_count: 55123 }] },
  };
  const empty: TilesetState = { tilesets: {}, unavailable: {}, checked_at: null };
  // before the first read there is no snapshot, so the row says so
  assert.equal(tilesetSnapshotLite(empty), null);
  assert.equal(datasetRows([r2], {}, {}, tilesetSnapshotLite(empty), SRC)[0].status, "idle");
  // a good read: the module's millisecond times arrive as the UTC minute the row prints
  const t0 = Date.parse("2026-12-02T00:05:00Z");
  const ok = async () => ({ ok: true, status: 200, text: async () => JSON.stringify(pointer) });
  const s1 = await refreshTilesets(empty, ["rigs"], "https://bucket.example", ok, t0);
  const read = datasetRows([r2], {}, {}, tilesetSnapshotLite(s1), SRC + 24 * H)[0];
  assert.equal(read.status, "fresh");
  assert.match(read.note!, /pointer read 2026-12-02 00:05 UTC$/);
  // the next read fails: the version last read is held, and the row is an alarm
  const t1 = Date.parse("2026-12-02T06:00:00Z");
  const down = async () => ({ ok: false, status: 503, text: async () => "" });
  const s2 = await refreshTilesets(s1, ["rigs"], "https://bucket.example", down, t1);
  const held = datasetRows([r2], {}, {}, tilesetSnapshotLite(s2), SRC + 24 * H)[0];
  assert.equal(held.status, "late");
  assert.match(held.note!, /HELD: the pointer could not be re-read since 2026-12-02 06:00 UTC .*so the version last read 2026-12-02 00:05 UTC is served$/);
  // a pointer with no top-level count is still a row (its count is simply not stated)
  const { feature_count: _drop, ...noCount } = pointer;
  const s3 = await refreshTilesets(empty, ["rigs"], "https://bucket.example", async () => ({ ok: true, status: 200, text: async () => JSON.stringify(noCount) }), t0);
  const bare = datasetRows([r2], {}, {}, tilesetSnapshotLite(s3), SRC + 24 * H)[0];
  assert.equal(bare.status, "fresh");
  assert.match(bare.note!, /^20261208T001206Z-3f2a9c1b; data as of/);
});

test("with nothing replaced, the live rows read the pointer module's snapshot", () => {
  resetTilesetsForTest();
  useTilesetPointerModule();
  assert.equal(tilesetsSnapshot().checked_at, null);
  assert.doesNotThrow(() => liveDatasetRows());
  for (const d of DATASET_DECLS.filter((x) => x.storage === "r2")) {
    assert.equal(liveDatasetRows().find((r) => r.id === `dataset:${d.id}`)!.status, "idle", d.id);
  }
});

// 2026-12-09: a source with its own limit (an annual report joined onto a register read fresh)
test("a source with its own limit does not age the dataset, and alarms by its own limit", () => {
  const withFcc: DatasetManifestLite = { ...M, source_limits: [{ id: "fcc", as_of: "2025-12-17", max_age_h: 13140 }] };
  // the dataset's clock is one day old; the report is 350 days old and inside its 18 months: fresh
  const now = SRC + 24 * H;
  const a = datasetAge(DECL, withFcc, now);
  assert.equal(a.status, "fresh");
  assert.equal(a.clock_stale, false);
  assert.deepEqual(a.sources!.map((x) => [x.id, x.stale]), [["fcc", false]]);
  const row = datasetRows([DECL], { wells: withFcc }, {}, null, now)[0];
  assert.equal(row.status, "fresh");
  assert.match(row.note!, /data as of 2026-12-01, 1 d old; stale after 90 d; source fcc as of 2025-12-17 \(its own limit 548 d\)$/);
  // the report passes its own limit while the clock is still young: stale, and the sentence says which
  const later = Date.UTC(2027, 5, 20); // 550 days after 2025-12-17
  const young: DatasetManifestLite = { ...withFcc, source_date: "2027-06-19" };
  const b = datasetAge(DECL, young, later);
  assert.equal(b.status, "stale");
  assert.equal(b.clock_stale, false);
  assert.match(datasetAgeSentence(DECL, b), /stale after 90 d; STALE source fcc: as of 2025-12-17, past its own 548 d limit$/);
  // the clock passes its limit while the report is fine: stale by the clock, said as before
  const c = datasetAge(DECL, withFcc, SRC + 100 * 24 * H);
  assert.equal(c.status, "stale");
  assert.equal(c.clock_stale, true);
  assert.match(datasetAgeSentence(DECL, c), /STALE: past its 90 d limit; source fcc as of 2025-12-17/);
  // a dataset that is not aged still alarms when a limited source passes its limit
  const notAged = { ...DECL, max_age_h: null, max_age_note: "a closed catalogue" };
  assert.equal(datasetAge(notAged, withFcc, now).status, "unjudged");
  assert.equal(datasetAge(notAged, young, later).status, "stale");
  // control: without source_limits nothing changes
  assert.equal(datasetAge(DECL, M, now).sources, undefined);
  assert.doesNotMatch(datasetAgeSentence(DECL, datasetAge(DECL, M, now)), /source /);
});
