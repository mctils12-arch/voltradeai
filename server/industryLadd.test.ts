// The FAA list's own store. Every mark here is made up.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";
import { applyBy, IndustryLadd, LADD_RECHECK_MS, oldestAllowedPublication, parseMarks, updateTuesday } from "./industryLadd";
import { nNumberToIcao } from "../shared/nNumber";

const day = (s: string) => Date.parse(`${s}T00:00:00Z`);
const at = (s: string) => Date.parse(s);
const fill = (n = 120, from = 0) => Array.from({ length: n }, (_, i) => `ZZ9Q${String(i + from).padStart(3, "0")}`);
const dir = () => fs.mkdtempSync(path.join(os.tmpdir(), "ladd-"));
const make = (now: string) => { let t = at(now); const d = dir(); return { d, l: new IndustryLadd(d, () => t), go: (s: string) => { t = at(s); }, wait: () => { t += LADD_RECHECK_MS + 1; } }; };

test("dates: updates come on Tuesdays and have to be in use within five business days", () => {
  assert.equal(updateTuesday(day("2026-12-29")), day("2026-12-29"));
  assert.equal(updateTuesday(at("2027-01-04T23:00:00Z")), day("2026-12-29"));
  assert.equal(updateTuesday(day("2027-01-05"), 1), day("2026-12-29"));
  assert.equal(applyBy(day("2026-12-29")), day("2027-01-06"), "to the end of Tuesday January 5");
  assert.equal(oldestAllowedPublication(at("2027-01-05T23:59:00Z")), day("2026-12-22"));
  assert.equal(oldestAllowedPublication(at("2027-01-06T00:00:00Z")), day("2026-12-29"));
});

test("an empty store is not ready and hides nothing", () => {
  const { l } = make("2026-12-29T12:00:00Z");
  assert.equal(l.state().ready, false);
  assert.equal(l.empty(), true); assert.equal(l.lost(), false);
  assert.equal(l.lists({ registration: "ZZ9Q001" }), false);
});

test("a list hides by registration, call sign and the US address worked out from the N-number; case and dashes don't matter", () => {
  const { l } = make("2026-12-29T12:00:00Z");
  const s = l.install({ published: "2026-12-29", list: [...fill(), "N98765", "ZZ-TST"].join("\n") });
  assert.deepEqual(s, { ready: true, reason: null, published: "2026-12-29", goodThrough: "2027-01-12" });
  assert.equal(l.lists({ registration: "n98765" }), true);
  assert.equal(l.lists({ callsign: "N98765 " }), true);
  assert.equal(l.lists({ hex: nNumberToIcao("N98765")!.toUpperCase() }), true);
  assert.equal(l.lists({ hex: `~${nNumberToIcao("N98765")}` }), true);
  assert.equal(l.lists({ registration: "zz-tst" }), true);
  assert.equal(l.lists({ hex: nNumberToIcao("N98764") }), false);
  assert.equal(l.lists({}), false);
  // a non-US address is learned from the first row that names both, and kept
  assert.equal(l.lists({ hex: "f00001" }), false);
  assert.equal(l.lists({ hex: "f00001", registration: "ZZTST" }), true);
  assert.equal(l.lists({ hex: "f00001" }), true);
  assert.equal(new IndustryLadd(l.dir, () => at("2026-12-29T13:00:00Z")).lists({ hex: "f00001" }), true);
});

test("out of date: not ready, and it goes on hiding", () => {
  const { l, go } = make("2026-12-29T12:00:00Z");
  l.install({ published: "2026-12-29", list: [...fill(), "N98765"].join("\n") });
  go("2027-01-12T23:00:00Z"); assert.equal(l.state().ready, true);
  go("2027-01-13T00:01:00Z");
  assert.equal(l.state().ready, false);
  assert.match(l.state().reason!, /out of date/);
  assert.equal(l.lists({ registration: "N98765" }), true);
});

test("a mark taken off the list: its flights from before that day stay hidden, later ones don't", () => {
  const { l, go } = make("2026-12-29T12:00:00Z");
  l.install({ published: "2026-12-29", list: [...fill(), "N98765"].join("\n") });
  go("2027-01-05T12:00:00Z");
  l.install({ published: "2027-01-05", list: fill().join("\n") });
  assert.equal(l.lists({ registration: "N98765" }), false, "now");
  assert.equal(l.lists({ registration: "N98765" }, day("2027-01-04") / 1000), true);
  assert.equal(l.lists({ hex: nNumberToIcao("N98765") }, day("2027-01-04") / 1000), true);
  assert.equal(l.lists({ registration: "N98765" }, day("2027-01-06") / 1000), false);
  // the removals file alone says it too, and a later list keeps it
  go("2027-01-12T12:00:00Z");
  l.install({ published: "2027-01-12", list: fill().join("\n"), removals: "ZZOFF1\n" });
  assert.equal(l.lists({ registration: "ZZOFF1" }, day("2027-01-01") / 1000), true);
  assert.equal(l.lists({ registration: "N98765" }, day("2027-01-04") / 1000), true);
  // back on: hidden again, all of it
  l.install({ published: "2027-01-12", list: [...fill(), "N98765"].join("\n") });
  assert.equal(l.lists({ registration: "N98765" }), true);
});

test("a wrong file is refused, the list in use stays, and no error quotes the file", () => {
  const { l } = make("2026-12-29T12:00:00Z");
  l.install({ published: "2026-12-29", list: fill(400).join("\n") });
  const refuse = (o: Parameters<IndustryLadd["install"]>[0]) => {
    try { l.install(o); } catch (e) { assert.doesNotMatch((e as Error).message, /ZZ9Q|SECRET/); assert.equal(l.lists({ registration: "ZZ9Q399" }), true); return; }
    assert.fail("it should have been refused");
  };
  refuse({ published: "2026-12-29", list: "ZZ9Q001" });
  refuse({ published: "last week", list: fill(400).join("\n") });
  refuse({ published: "2027-02-01", list: fill(400).join("\n") });
  refuse({ published: "2026-12-22", list: fill(400).join("\n") });
  refuse({ published: "2026-12-29", list: fill(400).map((x) => `${x} SECRET-NAME-LLC`).join("\n") });
  refuse({ published: "2026-12-29", list: fill(150).join("\n") });
  assert.equal(l.install({ published: "2026-12-29", list: fill(150).join("\n"), confirmSmaller: true }).ready, true);
});

test("a damaged file: the one before it hides, nothing is ready; with neither, the list in memory stays; a new start with neither says so", () => {
  const { l, d, wait } = make("2026-12-29T12:00:00Z");
  l.install({ published: "2026-12-22", list: [...fill(), "ZZOLD1"].join("\n") });
  l.install({ published: "2026-12-29", list: [...fill(), "ZZOLD1", "ZZNEW1"].join("\n") });
  fs.writeFileSync(path.join(d, "list.json"), "{ cut");
  wait();
  assert.equal(l.state().ready, false);
  assert.equal(l.lists({ registration: "ZZOLD1" }), true);
  fs.writeFileSync(path.join(d, "list.prev.json"), "");
  wait();
  assert.equal(l.lists({ registration: "ZZOLD1" }), true, "from memory");
  const fresh = new IndustryLadd(d, () => at("2026-12-29T12:10:00Z"));
  assert.equal(fresh.lost(), true);
  assert.equal(fresh.state().ready, false);
});

test("a damaged file of learned addresses costs only those addresses, and is written anew", () => {
  const { l, d } = make("2026-12-29T12:00:00Z");
  l.install({ published: "2026-12-29", list: [...fill(), "ZZTST"].join("\n") });
  l.lists({ hex: "f00001", registration: "ZZTST" });
  for (const bad of ["{ cut", "null", '{"f00001":5}']) {
    fs.writeFileSync(path.join(d, "learned.json"), bad);
    const again = new IndustryLadd(d, () => at("2026-12-29T13:00:00Z"));
    assert.equal(again.lists({ registration: "ZZTST" }), true);
    assert.equal(again.lists({ hex: "f00001" }), false, bad);
    assert.equal(again.lists({ hex: "f00001", registration: "ZZTST" }), true);
    assert.equal(again.lists({ hex: "f00001" }), true);
  }
});

test("the files are readable by the server's own user only, and listeners hear of a new list once", () => {
  const { l, d } = make("2026-12-29T12:00:00Z");
  let n = 0; l.onChange(() => { n++; });
  l.install({ published: "2026-12-29", list: fill().join("\n") });
  assert.equal(n, 1);
  assert.equal(fs.statSync(path.join(d, "list.json")).mode & 0o777, 0o600);
});

test("parseMarks: several layouts of a plain list; quotes, commas, a heading and a byte-order mark", () => {
  assert.deepEqual(Array.from(parseMarks('\uFEFFLADD LIST - REGISTRATIONS\r\n"ZZ1AA",ZZ2BB\r\nzz-3cc\tZZ4DD;ZZ5EE\r\n\r\n')), ["ZZ1AA", "ZZ2BB", "ZZ3CC", "ZZ4DD", "ZZ5EE"]);
  assert.throws(() => parseMarks(Array(50).fill("a sentence about something, with REGISTRATIONS").join("\n")), /not laid out/);
});
