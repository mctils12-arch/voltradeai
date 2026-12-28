// The public Data sources list names data sources, not our own records (2026-12-27).
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { publicInventory, type StreamInventoryEntry } from "./streamsInventory";

test("sign-ups, API metering and health samples are not listed as data sources", () => {
  const row = (stream: string) => ({ stream }) as StreamInventoryEntry;
  const inv = { time: 1, count: 4, streams: ["apiusage", "earthquakes", "pipeline_health", "waitlist"].map(row) };
  const out = publicInventory(inv);
  assert.deepEqual(out.streams.map((s) => s.stream), ["earthquakes"]);
  assert.equal(out.count, 1);
  assert.equal(inv.streams.length, 4, "the server's own copy keeps them");
});

test("the public route serves that list", () => {
  assert.match(readFileSync(new URL("./routes.ts", import.meta.url), "utf8"), /res\.json\(publicInventory\(inv\)\)/);
});
