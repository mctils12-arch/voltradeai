// gz-1 (2026-12-09): a file read through zlib must never turn a read failing
// part-way into an uncaught exception (on the server that restarts the
// container, the trading loop with it). The helper joins source and zlib with
// stream.pipeline; every reader that piped a file into gunzip uses it now.
// Model: server/vesselHistory.test.ts (a source that pushes 100 bytes, then fails).
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import { Readable } from "node:stream";
import { gunzipStream, gzipStream, openFileStream } from "./gunzipStream";
import { countFileLines } from "./platformStats";
import { streamJsonlLines } from "./datacoreArchive";
import { streamVesselFile } from "./vesselArchiveFold";
import { gzBodyFor } from "./archiveOffload";
import { countGzipLines, gzipLineBatches } from "./dtccIdsStore";

const LINE = '{"i":"123456789","t":1765000000,"la":1.2,"lo":103.9}\n';
const GOOD = zlib.gzipSync(Buffer.from(LINE.repeat(2000)));
const CORRUPT = Buffer.concat([GOOD.subarray(0, 200), Buffer.from("garbage-garbage-garbage"), GOOD.subarray(260)]);

/** pushes `head` then fails, as a disk read error part-way through a file would */
function failingSource(head: Buffer): Readable {
  let sent = false;
  return new Readable({
    read() {
      if (sent) return;
      sent = true;
      this.push(head);
      process.nextTick(() => this.destroy(new Error("EIO: read failed")));
    },
  });
}

async function drain(r: Readable): Promise<number> {
  let n = 0;
  for await (const c of r) n += (c as Buffer).length;
  return n;
}

/** Runs `fn` while every uncaught exception is recorded instead of ending the run. */
async function noUncaught<T>(fn: () => Promise<T>): Promise<{ value: T; uncaught: Error[] }> {
  const uncaught: Error[] = [];
  const h = (e: Error) => { uncaught.push(e); };
  process.on("uncaughtException", h);
  try {
    const value = await fn();
    await new Promise((r) => setTimeout(r, 50)); // let a late error surface
    return { value, uncaught };
  } finally { process.off("uncaughtException", h); }
}

/** Every fs.createReadStream of `fp` fails after its first 100 bytes, as a disk error would. */
async function withFailingFile<T>(fp: string, bytes: Buffer, fn: () => Promise<T>): Promise<T> {
  const real = fs.createReadStream;
  (fs as { createReadStream: typeof fs.createReadStream }).createReadStream = ((p: fs.PathLike, o?: unknown) =>
    String(p) === fp ? failingSource(bytes.subarray(0, 100)) as unknown as fs.ReadStream
      : real(p, o as Parameters<typeof fs.createReadStream>[1])) as typeof fs.createReadStream;
  try { return await fn(); } finally { (fs as { createReadStream: typeof fs.createReadStream }).createReadStream = real; }
}

function tmpFile(name: string, bytes: Buffer): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gz1-"));
  const fp = path.join(dir, name);
  fs.writeFileSync(fp, bytes);
  return fp;
}

test("helper: a source failing part-way rejects; a corrupt gzip rejects; intact bytes read to the end", async () => {
  const r = await noUncaught(async () => {
    await assert.rejects(drain(gunzipStream(failingSource(GOOD.subarray(0, 100)))), /EIO: read failed/);
    await assert.rejects(drain(gunzipStream(Readable.from([CORRUPT]))));
    // control: the same bytes intact
    assert.equal(await drain(gunzipStream(Readable.from([GOOD]))), LINE.length * 2000);
    // gzip direction: round trip, and a failing source rejects there too
    const back = zlib.gunzipSync(Buffer.concat(await (async () => { const a: Buffer[] = []; for await (const c of gzipStream(Readable.from([Buffer.from("abc\n")]))) a.push(c as Buffer); return a; })()));
    assert.equal(back.toString(), "abc\n");
    await assert.rejects(drain(gzipStream(failingSource(Buffer.from("x".repeat(100))))), /EIO: read failed/);
    return true;
  });
  assert.deepEqual(r.uncaught, []);
});

test("helper: both streams are torn down on a failure, and onDone hears it", async () => {
  const src = failingSource(GOOD.subarray(0, 100));
  let heard: Error | null = null;
  const out = gunzipStream(src, (e) => { heard = e; });
  await assert.rejects(drain(out));
  assert.ok(src.destroyed && out.destroyed);
  assert.match(String(heard), /EIO: read failed/);
  // a missing file is an 'error' on the returned stream, never a throw at open
  await assert.rejects(drain(openFileStream(path.join(os.tmpdir(), "gz1-no-such-file.jsonl.gz"))), /ENOENT/);
});

test("readline consumer (platformStats.countFileLines): a file failing mid-read resolves 0, its documented degraded answer", async () => {
  const fp = tmpFile("2026-12-01-00.jsonl.gz", GOOD);
  const { value, uncaught } = await noUncaught(() => withFailingFile(fp, GOOD, () => countFileLines(fp)));
  assert.equal(value, 0);
  assert.deepEqual(uncaught, []);
  assert.equal(await countFileLines(fp), 2000); // control: the intact file counts every line
});

test("readline consumers that report a partial read: datacoreArchive.streamJsonlLines -> false, vesselArchiveFold.streamVesselFile -> ok:false", async () => {
  const fp = tmpFile("2026-12-01-00.jsonl.gz", GOOD);
  const r = await noUncaught(() => withFailingFile(fp, GOOD, async () => ({
    archive: await streamJsonlLines(fp, true, () => {}),
    vessel: await streamVesselFile(fp, 0, 2_000_000_000, () => {}),
  })));
  assert.deepEqual(r.uncaught, []);
  assert.equal(r.value.archive, false, "a caller that deletes after reading must not delete this file");
  assert.equal(r.value.vessel.ok, false);
  // control
  let n = 0;
  assert.equal(await streamJsonlLines(fp, true, () => { n += 1; }), true);
  assert.equal(n, 2000);
  assert.equal((await streamVesselFile(fp, 0, 2_000_000_000, () => {})).ok, true);
});

test("'data' consumer (archiveOffload.gzBodyFor, the gzip upload body): a file failing mid-read rejects, as documented", async () => {
  const plain = Buffer.from(LINE.repeat(2000));
  const fp = tmpFile("2026-12-01-00.jsonl", plain);
  const r = await noUncaught(() => withFailingFile(fp, plain, () => gzBodyFor(fp, "plain").then(() => "resolved", (e: Error) => e.message)));
  assert.deepEqual(r.uncaught, []);
  assert.match(r.value, /EIO: read failed/);
  const ok = await gzBodyFor(fp, "plain"); // control: the body gunzips to the file
  assert.ok(zlib.gunzipSync(ok.body).equals(plain));
});

test("DTCC index reads (dtccIdsStore): count and batches reject on a mid-read failure, so the store's catch rebuilds from the day files", async () => {
  const ids = Buffer.from(Array.from({ length: 5000 }, (_, k) => `id${k}`).join("\n") + "\n");
  const gzIds = zlib.gzipSync(ids);
  const fp = tmpFile("dtcc_seen_ids.txt.gz", gzIds);
  const r = await noUncaught(() => withFailingFile(fp, gzIds, async () => {
    const count = await countGzipLines(fp).then(() => "resolved", (e: Error) => e.message);
    const batches = await (async () => { try { for await (const b of gzipLineBatches(fp)) void b; return "resolved"; } catch (e) { return (e as Error).message; } })();
    return { count, batches };
  }));
  assert.deepEqual(r.uncaught, []);
  assert.match(r.value.count, /EIO: read failed/);
  assert.match(r.value.batches, /EIO: read failed/);
  // control
  assert.equal(await countGzipLines(fp), 5000);
  let n = 0;
  for await (const b of gzipLineBatches(fp)) n += b.length;
  assert.equal(n, 5000);
});
