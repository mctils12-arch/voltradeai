// [RULE-REVIEW] 2026-12-16: the long-watch battery (scripts/visual_check.mjs,
// `--page longwatch`) is the ruler for the owner's report that on a plane's
// card Watch and Follow "tangle with each other, the card's scroll gets
// jumbled, and it gets worse the longer a plane has been watched". No CI job
// runs the harness, so this pins the two things that would let the ruler rot
// quietly: its checks being deleted, and the card dropping the hooks it reads
// (the battery would then fail on "no Watch control", but only for a session
// that happens to run it).
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const harness = fs.readFileSync(path.join(here, "..", "scripts", "visual_check.mjs"), "utf8");
const datamap = fs.readFileSync(path.join(here, "..", "client", "src", "pages", "datamap.tsx"), "utf8");

const start = harness.indexOf("A LONG WATCH ([RULE-REVIEW] 2026-12-16");
const body = harness.slice(start, harness.indexOf('label: "long-watch"', start));

test("the long-watch battery is in the harness and runs at a desktop and at the owner's phone size", () => {
  assert.ok(start > 0, "the battery is still in scripts/visual_check.mjs");
  assert.match(body, /if \(!only \|\| only === "longwatch"\) for \(const \[lwW, lwH\] of \[\[1440, 900\], \[412, 915\]\]\)/);
  // 35 simulated minutes, read at five points
  assert.match(body, /for \(const minute of \[5, 10, 20, 35\]\)/);
});

test("the long-watch battery keeps every check of the owner's report", () => {
  // Watch and Follow never flip each other, and neither rebuilds the card or moves its scroll
  assert.match(body, /pressing \$\{which === "watch" \? "Watch" : "Follow"\} changed \$\{other === "watch" \? "Watch" : "Follow"\}/);
  assert.match(body, /rebuilt or closed the card/);
  assert.match(body, /moved the card's scroll/);
  // pressed four times at the start and four times after the long run
  assert.match(body, /independence\("at the start"\)/);
  assert.match(body, /independence\("after 35 minutes"\)/);
  // nothing drifts while nobody touches it
  assert.match(body, /min the card's scroll is at/);
  assert.match(body, /min Follow is/);
  assert.match(body, /min Watch is/);
  // bounded, not growing with the minutes watched
  assert.match(body, /a35\.cardNodes > a5\.cardNodes \* 1\.25 \+ 20/);
  assert.match(body, /a35\.heapMB - a5\.heapMB > 40/);
  assert.match(body, /HeapProfiler\.collectGarbage/);
});

test("the plane card still carries the hooks the long-watch battery reads", () => {
  assert.match(datamap, /data-vt-flight-follow/);
  assert.match(datamap, /aria-pressed=\{flightFollow\}/);
  assert.match(datamap, /data-testid="plane-watch-trips"/);
  assert.match(datamap, /<div className="vt-card-trips-actions">/);
  assert.match(datamap, /\{watched \? "★ Watched — tap to remove" : "☆ Watch this plane"\}/);
  assert.match(datamap, /__vtTrailLen = /);
});
