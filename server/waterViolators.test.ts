// waterViolators battery — ECHO CWA chronic violators: CSV parse + the
// data-quality gate + the two-step qid->download fetch.
import { test } from "node:test";
import assert from "node:assert/strict";
import { parseCsvLine, violatorFromRow, parseDownloadCsv, fetchWaterViolators, facilitiesUrl, downloadUrl,
  resolveEchoColumns, metadataUrl, EchoSchemaError, ECHO_PINNED_QCOLUMNS, waterViolatorsLastError } from "./waterViolators";

test("parseCsvLine: quoted fields, embedded commas + quotes", () => {
  assert.deepEqual(parseCsvLine('"A, B","C""D",plain,'), ["A, B", 'C"D', "plain", ""]);
});

const HEADER = '"CWPName","SourceID","CWPCity","CWPState","FacLat","FacLong","CWPPermitTypeDesc","CWPSNCStatus","CWPQtrsWithNC","CWPFormalEaCnt"';
const goodRow = '"ACME OUTFALL, PLANT 2","TX0012345","VICTORIA","TX",28.891,-96.823,"NPDES Individual Permit","Effluent - Monthly Average Limit",9,2';

test("violatorFromRow: clean row parses fully", () => {
  const rec: Record<string, string> = {};
  parseCsvLine(HEADER).forEach((h, i) => { rec[h] = parseCsvLine(goodRow)[i] ?? ""; });
  const { v, issues } = violatorFromRow(rec);
  assert.equal(issues.length, 0);
  assert.equal(v!.name, "ACME OUTFALL, PLANT 2");
  assert.equal(v!.qtrs, 9);
  assert.equal(v!.snc, "Effluent - Monthly Average Limit");
  assert.equal(v!.actions, 2);
});

test("data-quality gate: bad rows quarantined (coords, name, quarters bounds)", () => {
  const base: Record<string, string> = {};
  parseCsvLine(HEADER).forEach((h, i) => { base[h] = parseCsvLine(goodRow)[i] ?? ""; });
  assert.ok(violatorFromRow({ ...base, FacLat: "0", FacLong: "0" }).issues.some((i) => i.rule === "coordValid"));
  assert.ok(violatorFromRow({ ...base, FacLat: "", FacLong: "" }).issues.some((i) => i.rule === "coordValid"));
  assert.ok(violatorFromRow({ ...base, CWPName: "" }).issues.some((i) => i.rule === "required"));
  assert.ok(violatorFromRow({ ...base, CWPQtrsWithNC: "13" }).issues.some((i) => i.rule === "max"));
  assert.ok(violatorFromRow({ ...base, CWPQtrsWithNC: "-1" }).issues.some((i) => i.rule === "min"));
});

test("parseDownloadCsv: splits clean vs suspect, header-driven", () => {
  const csv = [HEADER, goodRow, '"NO COORDS","X1","C","ST",,,"P","",9,'].join("\n");
  const { violators, suspect } = parseDownloadCsv(csv);
  assert.equal(violators.length, 1);
  assert.equal(suspect, 1);
});

// ECHO's own metadata, trimmed to the columns that matter, as read 2026-12-05:
// 24/25 are NAICS now; FacLat/FacLong moved to 26/27 (they were 24/25 on 2026-07-12).
const META_2026_12_05 = { Results: { Message: "Success", ResultColumns: [
  { ColumnID: "1", ObjectName: "CWPName" }, { ColumnID: "2", ObjectName: "SourceID" },
  { ColumnID: "4", ObjectName: "CWPCity" }, { ColumnID: "5", ObjectName: "CWPState" },
  { ColumnID: "24", ObjectName: "CWPNAICSCodes" }, { ColumnID: "25", ObjectName: "CWPNAICSDescs" },
  { ColumnID: "26", ObjectName: "FacLat" }, { ColumnID: "27", ObjectName: "FacLong" },
  { ColumnID: "56", ObjectName: "CWPPermitTypeDesc" }, { ColumnID: "100", ObjectName: "CWPSNCStatus" },
  { ColumnID: "103", ObjectName: "CWPQtrsWithNC" }, { ColumnID: "116", ObjectName: "CWPFormalEaCnt" },
] } };

test("fetchWaterViolators: metadata -> qid -> csv download, with the column ids looked up by name", async () => {
  const calls: string[] = [];
  const spy = async (url: string) => {
    calls.push(url);
    if (url.includes(".metadata")) return { ok: true, status: 200, text: async () => JSON.stringify(META_2026_12_05) };
    if (url.includes("get_facilities")) return { ok: true, status: 200, text: async () => JSON.stringify({ Results: { QueryID: "814", QueryRows: "2" } }) };
    return { ok: true, status: 200, text: async () => [HEADER, goodRow].join("\n") };
  };
  const { violators, suspect } = await fetchWaterViolators(spy as any);
  assert.equal(calls.length, 3);
  assert.equal(calls[0], metadataUrl());
  assert.match(calls[1], /p_qiv=GT8/);
  assert.match(calls[2], /qid=814/);
  assert.match(calls[2], /qcolumns=1,2,4,5,26,27,56,100,103,116$/);
  assert.equal(violators.length, 1);
  assert.equal(suspect, 0);
  assert.equal(waterViolatorsLastError(), null);
});

test("urls: chronic-violator filter + the pinned fallback column ids (ECHO metadata 2026-12-05)", () => {
  assert.match(facilitiesUrl(), /p_act=Y&p_qiv=GT8/);
  assert.match(downloadUrl("9"), /qcolumns=1,2,4,5,26,27,56,100,103,116$/);
  assert.equal(ECHO_PINNED_QCOLUMNS, "1,2,4,5,26,27,56,100,103,116");
});

// ── REGRESSION 2026-12-05: EPA renumbered the ECHO columns; the layer read
// "warming up" forever because 24/25 (asked for as lat/long) had become NAICS. ──
test("the 2026-07-12 ids now fetch NAICS where lat/long were: resolving by name finds 26/27", () => {
  const { qcolumns, missing } = resolveEchoColumns(META_2026_12_05);
  assert.deepEqual(missing, []);
  assert.equal(qcolumns, "1,2,4,5,26,27,56,100,103,116");
  assert.ok(!qcolumns!.split(",").includes("24") && !qcolumns!.split(",").includes("25"));
  // a further renumbering is followed, not hard-coded
  const moved = JSON.parse(JSON.stringify(META_2026_12_05));
  moved.Results.ResultColumns.find((c: { ObjectName: string }) => c.ObjectName === "FacLat").ColumnID = "30";
  assert.match(resolveEchoColumns(moved).qcolumns!, /,30,27,/);
});

test("a CSV without lat/long is a schema error, never zero quiet rows", async () => {
  const naicsHeader = HEADER.replace('"FacLat","FacLong"', '"CWPNAICSCodes","CWPNAICSDescs"');
  assert.throws(() => parseDownloadCsv([naicsHeader, goodRow].join("\n")), (e: unknown) => e instanceof EchoSchemaError && /FacLat, FacLong/.test((e as Error).message));
  // through the fetch: the refresh fails loudly and the reason is kept for the route
  const spy = async (url: string) => {
    if (url.includes(".metadata")) return { ok: false, status: 503, text: async () => "" };
    if (url.includes("get_facilities")) return { ok: true, status: 200, text: async () => JSON.stringify({ Results: { QueryID: "1" } }) };
    return { ok: true, status: 200, text: async () => [naicsHeader, goodRow].join("\n") };
  };
  const out = await fetchWaterViolators(spy as Parameters<typeof fetchWaterViolators>[0]);
  assert.equal(out.violators.length, 0);
  assert.match(waterViolatorsLastError() ?? "", /^ECHO SCHEMA CHANGED: ECHO CSV lacks FacLat, FacLong/);
});

test("metadata that no longer lists lat/long stops the refresh before the download", async () => {
  const noLat = JSON.parse(JSON.stringify(META_2026_12_05));
  noLat.Results.ResultColumns = noLat.Results.ResultColumns.filter((c: { ObjectName: string }) => c.ObjectName !== "FacLat");
  const calls: string[] = [];
  const spy = async (url: string) => { calls.push(url); return { ok: true, status: 200, text: async () => JSON.stringify(noLat) }; };
  const out = await fetchWaterViolators(spy as Parameters<typeof fetchWaterViolators>[0]);
  assert.equal(out.violators.length, 0);
  assert.equal(calls.length, 1, "no facility query or download after a schema change");
  assert.match(waterViolatorsLastError() ?? "", /ECHO SCHEMA CHANGED: ECHO metadata no longer lists FacLat/);
});
