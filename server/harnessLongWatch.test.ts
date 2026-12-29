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
const panel = fs.readFileSync(path.join(here, "..", "client", "src", "components", "FlightProfilePanel.tsx"), "utf8");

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

// [PRODUCT] 2026-12-16: the same brief's layout item ("Fixed header (identity + Watch + Follow), one scroll
// region for details, the altitude/time scrubber docked at the bottom with its minimize arrow working"). The
// battery reads the action row with the card scrolled and again at 35 minutes.
test("the long-watch battery keeps every check of the card's layout", () => {
  assert.match(body, /lwInfo\.layoutScrolled = await layout\("with the card scrolled", rowWas\)/);
  assert.match(body, /lwInfo\.layoutAt35 = await layout\("at 35 minutes", rowWas\)/);
  // both controls: in the window, on top at their centres, outside the scroll region, unmoved by the scroll
  assert.match(body, /document\.elementFromPoint\(q\.l \+ q\.w \/ 2, q\.t \+ q\.h \/ 2\)/);
  assert.match(body, /is not in the window/);
  assert.match(body, /is covered at its centre by/);
  assert.match(body, /is inside the card's scroll region \(it scrolls away\)/);
  assert.match(body, /when the card was scrolled \(it must stay put\)/);
  // one row, 44 px on the phone, one scroll region
  assert.match(body, /Math\.abs\(L\.watch\.t - L\.follow\.t\) > 1/);
  assert.match(body, /if \(lwPhone && q\.h < 43\.5\)/);
  assert.match(body, /if \(L\.regions !== 1\)/);
  // the desktop card never touches the altitude/time panel, open, folded or opened again; a panel that is not
  // on screen is a failure, never a pass
  assert.match(body, /the card covers the altitude\/time panel by/);
  assert.match(body, /the altitude\/time panel is not on screen, so the card cannot be checked against it/);
  assert.match(body, /clearOfPanel\(folded, "with the panel folded"\)/);
  assert.match(body, /clearOfPanel\(again, "with the panel opened again"\)/);
  assert.match(body, /the minimize arrow did not fold the altitude\/time panel/);
  // on and off read differently
  assert.match(body, /changed its state \(\$\{a\[which\]\} -> \$\{b\[which\]\}\) but not its words/);
});

// The long watch runs at 1440 and 412. The detail-card battery (`--page detailcard`) opens the same card at 390,
// 412, 768 and 1440, so it carries the action row's place and the panel check to the other two widths.
test("the detail-card battery reads the action row at all four widths and the panel at the side-card widths", () => {
  const dcStart = harness.indexOf("THE ONE DETAIL CARD (owner 2026-12-15");
  const dc = harness.slice(dcStart, harness.indexOf('label: "detailcard"', dcStart));
  assert.ok(dcStart > 0 && dc.length > 1000, "the detail-card battery is still in the harness");
  assert.match(dc, /for \(const \[w, h\] of \[\[390, 844\], \[412, 915\], \[768, 1024\], \[1440, 900\]\]/);
  assert.match(dc, /card\.querySelector\("\[data-vt-plane-watch\]"\)/);
  assert.match(dc, /card\.querySelector\("\[data-vt-flight-follow\]"\)/);
  assert.match(dc, /Watch and Follow are not one row/);
  assert.match(dc, /is inside the card's scroll region \(it scrolls away\)/);
  assert.match(dc, /leaves the card or the window/);
  assert.match(dc, /the card covers the altitude\/time panel by/);
  assert.match(dc, /the altitude\/time panel is not on screen, so the card cannot be checked against it/);
  // the card's one scroll region, and a header fixed above it
  assert.match(dc, /the header is not fixed above the card's scroll region/);
  assert.match(dc, /the card's own box scrolls as well as its scroll region/);
  assert.match(dc, /something inside the card scrolls on its own/);
});

test("the plane card still carries the hooks the long-watch battery reads", () => {
  assert.match(datamap, /data-vt-flight-follow/);
  assert.match(datamap, /aria-pressed=\{flightFollow\}/);
  // (2026-12-16) Watch moved from the flight block's first row to the fixed action row, beside Follow: the
  // battery finds it by its own hook, reads its state from aria-pressed, and reads the card's scroll region
  assert.match(datamap, /data-vt-plane-watch/);
  assert.match(datamap, /aria-pressed=\{row\.watch\.pressed\}/);
  assert.match(datamap, /<div className="vt-card-actionrow" role="group" aria-label="Watch, follow and inspect" data-vt-card-actionrow>/);
  assert.match(datamap, /<span data-wide=\{WATCH_LABEL\.on\}>\{row\.watch\.label\}<\/span>/);
  assert.match(datamap, /<div className="vt-card-scroll om-sb" data-vt-card-scroll>/);
  assert.match(body, /c\.querySelector\("\[data-vt-plane-watch\]"\)/);
  assert.match(body, /watch\.getAttribute\("aria-pressed"\) === "true" \? "on" : "off"/);
  // the flight block keeps its own hook (the replay-flight battery reads it)
  assert.match(datamap, /data-testid="plane-watch-trips"/);
  assert.match(datamap, /__vtTrailLen = /);
  // the panel the card must stay clear of, and its minimize arrow
  assert.match(panel, /className=\{`vt-flight-profile\$\{expanded \? "" : " vt-flight-profile-min"\}`\}/);
  assert.match(panel, /<button className="vt-flight-profile-toggle" aria-expanded=\{expanded\}/);
});
