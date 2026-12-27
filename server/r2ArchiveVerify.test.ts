// r2_archive probe battery (2026-12-06, owner addendum: confirm uploads to
// voltrade-archive are landing before any storage-rule change). A fake R2
// client holds: one good object, one the ledger claims but R2 lacks, one whose
// bytes differ from the recorded sha, and one R2 holds that no ledger records.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import zlib from "zlib";
import crypto from "crypto";
import { fileURLToPath } from "node:url";
import type { R2Client, R2ListObject } from "./r2Client";
import type { OffloadManifest } from "./archiveOffload";
import type { PermanentManifest } from "./archivePermanentTier";
import {
  checkKey, listReport, probePath, r2ArchiveProbe, R2_PROBE_MAX_KEYS, SHA_SHOWN, type R2ProbeSource,
} from "./r2ArchiveVerify";
import { DIAG_PROBES, sanitizeDiag } from "./diag";

const here = path.dirname(fileURLToPath(import.meta.url));
const sha = (b: Buffer) => crypto.createHash("sha256").update(b).digest("hex");
const gz = (lines: string[]) => zlib.gzipSync(Buffer.from(lines.join("\n") + "\n"));

const GOOD = "archive/aircraft/2026-11-06/12.jsonl.gz";
const MISSING = "archive/aircraft/2026-11-06/13.jsonl.gz";
const CORRUPT = "archive/vessels/2026-11-06/12.jsonl.gz";
const STRAY = "archive/vessels/2026-11-07/00.jsonl.gz";
const PERM = "permanent/aircraft_tracks/2026-11-01.jsonl.gz";

const goodBody = gz(['{"i":"a1","t":1}', '{"i":"a2","t":2}', '{"i":"a3","t":3}']);
const recordedCorrupt = gz(['{"i":"v1","t":1}']);
const servedCorrupt = gz(['{"i":"v1","t":1}', '{"i":"v2","t":2}']); // same key, other bytes
const strayBody = gz(['{"i":"v9","t":9}']);
const permBody = gz(["a", "b", "", "c"]); // 3 non-empty records

function fakeClient(objects: Record<string, Buffer>, opts: { pagesTruncated?: boolean } = {}): R2Client & { gets: string[] } {
  const gets: string[] = [];
  const no = async () => { throw new Error("the probe must not write"); };
  return {
    configured: true,
    gets,
    putObject: no as unknown as R2Client["putObject"],
    deleteObjects: no as unknown as R2Client["deleteObjects"],
    deleteObject: no as unknown as R2Client["deleteObject"],
    getObjectToFile: no as unknown as R2Client["getObjectToFile"],
    async headObject(key) { return { ok: true, exists: key in objects, size: objects[key]?.length }; },
    async getObject(key) {
      gets.push(key);
      return key in objects ? { ok: true, status: 200, body: objects[key] } : { ok: false, status: 404, error: "NoSuchKey" };
    },
    async listObjects(prefix) {
      const list: R2ListObject[] = Object.keys(objects).filter((k) => k.startsWith(prefix)).sort().map((k) => ({ key: k, size: objects[k].length }));
      return { ok: true, status: 200, objects: list, prefixes: [], truncated: !!opts.pagesTruncated, pages: 1 };
    },
  };
}

function source(client: R2Client): R2ProbeSource {
  const offload: OffloadManifest = {
    version: 1, lastDailyRunAt: null,
    entries: {
      [GOOD]: { kind: "aircraft", date: "2026-11-06", bytes: goodBody.length, src: "gz", srcBytes: goodBody.length, sha256: sha(goodBody), at: 1 },
      [MISSING]: { kind: "aircraft", date: "2026-11-06", bytes: 100, src: "gz", srcBytes: 100, sha256: "ab".repeat(32), at: 1 },
      [CORRUPT]: { kind: "vessels", date: "2026-11-06", bytes: recordedCorrupt.length, src: "gz", srcBytes: recordedCorrupt.length, sha256: sha(recordedCorrupt), at: 1 },
    },
  };
  const permanent: PermanentManifest = {
    version: 1, conflicts: {}, missing: [], lastReconcileAt: null,
    entries: {
      [PERM]: { stream: "aircraft_tracks", file: "2026-11-01.jsonl.gz", date: "2026-11-01", bytes: permBody.length, sha256: sha(permBody), lines: 3, src: "uploaded", srcMtimeMs: 1, at: 1, evictedAt: 1 },
    },
  };
  return { client, offloadManifest: () => offload, permanentManifest: () => permanent, bucket: "voltrade-archive" };
}

const objects = () => ({ [GOOD]: goodBody, [CORRUPT]: servedCorrupt, [STRAY]: strayBody, [PERM]: permBody });

test("probePath: only archive/ and permanent/, no traversal, keys vs prefixes", () => {
  assert.equal(probePath("archive", true), "archive/");
  assert.equal(probePath("archive/aircraft", true), "archive/aircraft/");
  assert.equal(probePath("permanent/", true), "permanent/");
  assert.equal(probePath(GOOD, false), GOOD);
  for (const bad of ["", "plates/2612/x.pdf", "archive/../secrets", "/archive/x", "archive//x", "ARCHIVE/x", "archive/x?y"]) {
    assert.equal(probePath(bad, true), null, bad);
    assert.equal(probePath(bad, false), null, bad);
  }
  assert.equal(probePath("archive/aircraft/", false), null, "a key is never a prefix");
});

test("list: counts from R2 itself, two-way diff against the ledger, size disagreement", async () => {
  const r = await listReport(source(fakeClient(objects())), "archive/");
  assert.ok("mode" in r);
  if (!("mode" in r)) return;
  assert.equal(r.bucket, "voltrade-archive");
  assert.equal(r.listing.objects, 3, "R2 holds GOOD, CORRUPT, STRAY under archive/");
  assert.equal(r.listing.bytes, goodBody.length + servedCorrupt.length + strayBody.length);
  assert.equal(r.byGroup.aircraft.objects, 1);
  assert.equal(r.byGroup.vessels.objects, 2);
  assert.equal(r.byGroup.vessels.firstKey, CORRUPT);
  assert.equal(r.byGroup.vessels.lastKey, STRAY);
  assert.equal(r.ledger.entries, 3);
  assert.deepEqual(r.diff.inLedgerNotR2, { count: 1, keys: [MISSING] });
  assert.deepEqual(r.diff.inR2NotLedger, { count: 1, keys: [STRAY] });
  assert.equal(r.diff.sizeMismatch.count, 1);
  assert.deepEqual(r.diff.sizeMismatch.items[0], { key: CORRUPT, r2Bytes: servedCorrupt.length, ledgerBytes: recordedCorrupt.length });
  assert.equal(r.diff.complete, true);
  assert.match(r.verdict, /DISAGREE: 1 claimed but absent, 1 unrecorded, 1 size mismatches/);
});

test("list: agreement reads as agreement; a truncated listing never claims a clean diff", async () => {
  const clean = { [GOOD]: goodBody };
  const src = source(fakeClient(clean));
  const only = { ...src, offloadManifest: () => ({ ...src.offloadManifest(), entries: { [GOOD]: src.offloadManifest().entries[GOOD] } }) };
  const r = await listReport(only, "archive/aircraft/");
  assert.ok("mode" in r && r.verdict === "R2 and the ledger agree: 1 objects, every key and size matches");
  const t = await listReport({ ...only, client: fakeClient(clean, { pagesTruncated: true }) }, "archive/aircraft/");
  assert.ok("mode" in t && t.diff.complete === false && /truncated/.test(t.verdict));
});

test("keys: good matches sha + bytes; missing is a 404; corrupt is a sha mismatch; permanent checks the line count", async () => {
  const client = fakeClient(objects());
  const src = source(client);
  const good = await checkKey(src, GOOD);
  assert.equal(good.present, true);
  assert.equal(good.bytesMatch, true);
  assert.equal(good.shaMatch, true);
  assert.equal(good.gunzipOk, true);
  assert.equal(good.lines, 3);
  assert.equal(good.ledgerLines, null, "the offload ledger records no line count");
  assert.equal(good.linesMatch, null);
  assert.equal(good.sha256, sha(goodBody).slice(0, SHA_SHOWN));

  const missing = await checkKey(src, MISSING);
  assert.equal(missing.present, false);
  assert.equal(missing.inLedger, true);
  assert.equal(missing.error, "absent from R2 (404)");

  const corrupt = await checkKey(src, CORRUPT);
  assert.equal(corrupt.present, true);
  assert.equal(corrupt.shaMatch, false, "R2's bytes are not the bytes the offload recorded");
  assert.equal(corrupt.bytesMatch, false);

  const perm = await checkKey(src, PERM);
  assert.equal(perm.shaMatch, true);
  assert.equal(perm.lines, 3, "non-empty lines, as the permanent tier counts them");
  assert.equal(perm.linesMatch, true);

  const stray = await checkKey(src, STRAY);
  assert.equal(stray.inLedger, false);
  assert.equal(stray.shaMatch, null, "nothing recorded = nothing to match, never a pass");
});

test("probe body: key mode verdict names the failures; caps and whitelist; no writes; survives the diag sanitizer", async () => {
  const client = fakeClient(objects());
  const src = source(client);
  const out = await r2ArchiveProbe({ key: `${GOOD},${MISSING},${CORRUPT}` }, src);
  assert.equal(out.mode, "keys");
  assert.equal(out.verdict, `2 of 3 FAIL: ${MISSING}, ${CORRUPT}`);
  assert.deepEqual(client.gets, [GOOD, MISSING, CORRUPT], "one GET per key, in order");

  const all = await r2ArchiveProbe({ key: GOOD }, src);
  assert.equal(all.verdict, "1 of 1 present, readable and matching the ledger where it records a value");

  const tooMany = Array.from({ length: R2_PROBE_MAX_KEYS + 1 }, (_, i) => `archive/aircraft/2026-11-06/${String(i).padStart(2, "0")}.jsonl.gz`).join(",");
  assert.match(String((await r2ArchiveProbe({ key: tooMany }, src)).error), /1\.\.5/);
  assert.match(String((await r2ArchiveProbe({ key: "plates/2612/x.pdf" }, src)).error), /not allowed/);
  assert.match(String((await r2ArchiveProbe({ prefix: "plates/" }, src)).error), /not allowed/);
  assert.match(String((await r2ArchiveProbe({}, null)).error), /not registered/);

  // the diag sanitizer redacts long hex: the probe shows 12-char prefixes, which survive it
  const s = sanitizeDiag(await r2ArchiveProbe({ key: GOOD }, src)) as { checks: Array<{ sha256: string }>; bucket: string };
  assert.equal(s.checks[0].sha256, sha(goodBody).slice(0, SHA_SHOWN));
  assert.equal(s.bucket, "voltrade-archive");
});

test("wiring: whitelisted probe, bot.ts case calls the module, the offload registers the source", () => {
  assert.ok((DIAG_PROBES as readonly string[]).includes("r2_archive"));
  const bot = fs.readFileSync(path.join(here, "bot.ts"), "utf8");
  assert.match(bot, /case "r2_archive": \{[\s\S]{0,800}sanitizeDiag\(await r2ArchiveProbe\(/);
  const off = fs.readFileSync(path.join(here, "archiveOffload.ts"), "utf8");
  assert.match(off, /setR2ProbeSource\(\{[\s\S]{0,300}permanentManifest: svc\.permanent\.getManifest/);
});
