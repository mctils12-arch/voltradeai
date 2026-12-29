// Run: npx tsx --test client/src/lib/replay/snapshotRead.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { LatestRead, sliderAt } from "./snapshotRead.ts";

test("a layer picked while another loads: the first read is called off and may show nothing", async () => {
  const reads = new LatestRead();
  const shown: string[] = [];
  const read = async (layer: string, answer: Promise<void>) => {
    const signal = reads.start();
    await answer;
    if (!reads.wanted(signal)) return;
    shown.push(layer);
    reads.end(signal);
  };
  let slow = () => {};
  const trains = read("trains", new Promise<void>((r) => { slow = r; }));
  const fires = read("fires", Promise.resolve());
  slow();
  await Promise.all([trains, fires]);
  assert.deepEqual(shown, ["fires"]);
  assert.equal(reads.busy, false);
});

test("the end of a read that was called off does not free the one after it; closing the panel stops it", () => {
  const reads = new LatestRead();
  const a = reads.start(), b = reads.start();
  assert.deepEqual([a.aborted, b.aborted], [true, false]);
  reads.end(a);
  assert.equal(reads.busy, true);
  reads.stop();
  assert.deepEqual([b.aborted, reads.busy], [true, false]);
});

test("now is at the slider's right end, and the hours run back to the left", () => {
  assert.equal(sliderAt(0, 168), 168);
  assert.equal(sliderAt(168, 168), 0);
  assert.equal(sliderAt(sliderAt(24, 168), 168), 24);
  assert.equal(sliderAt(400, 168), 0, "further back than the record goes");
});

test("wiring: the panel reads through it, clears the old dots at once, and stops when it closes", () => {
  const src = fs.readFileSync(new URL("../../components/TimeScrubber.tsx", import.meta.url), "utf8");
  const read = src.slice(src.indexOf("const fetchSnapshot = async"), src.indexOf("// ── window mode"));
  assert.match(read, /const signal = reads\.current\.start\(\);/);
  assert.match(read, /&bbox=\$\{encodeURIComponent\(bbox\)\}`, \{ signal \}\)/);
  assert.equal((read.match(/if \(!reads\.current\.wanted\(signal\)\) return;/g) || []).length, 2, "after the answer, and after a failure");
  assert.doesNotMatch(src, /inFlight/);
  assert.match(src, /setSnap\(null\);\s*clearMapLayer\(\);\s*if \(!isWindowMode\) fetchSnapshot\(hoursBack, layer\);\s*else reads\.current\.stop\(\);/);
  assert.match(src, /useEffect\(\(\) => \(\) => \{ reads\.current\.stop\(\); clearMapLayer\(\);/);
  assert.match(src, /value=\{sliderAt\(hoursBack, maxHours\)\}/);
});
