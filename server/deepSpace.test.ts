// The craft far from Earth: what we ask NASA/JPL Horizons, how its answers and its refusals are read (both copied from
// ssd.jpl.nasa.gov on Dec 29, 2026), that it is asked rarely and one at a time, and that a restart asks for nothing.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";
import { CRAFT_ORBITS, type CraftOrbit } from "../shared/deepSpace";
import { askHorizons, deepSpaceAnswer, horizonsUrl, parseVectors, refreshDeepSpace, resetDeepSpaceForTests } from "./deepSpace";

const NOW = Date.UTC(2026, 11, 29, 17), DAY = 86_400_000;
const row = (jd: number, x = 2.007566986990793e5): string => `${jd.toFixed(9)}, A.D. 2026-Dec-29 17:01:00.0000,  ${x.toExponential(15).toUpperCase()},  1.647507939320916E+06, -3.147948373069743E+05, -6.696650695350650E-02, -1.217516454490659E-02,  5.927518323735184E-02,`;
const answer = (rows: string[]): string => JSON.stringify({ signature: { version: "1.2", source: "NASA/JPL Horizons API" }, result: `\nTarget body name: James Webb Space Telescope (spacecraft) (-170)\n JDTDB, Calendar Date (TDB), X, Y, Z, VX, VY, VZ,\n****\n$$SOE\n${rows.join("\n")}\n$$EOE\n****` });
const refusal = (name: string, when = "after A.D. 2026-DEC-07 21:30:00.0000 TDB"): string => JSON.stringify({ error: `No ephemeris for target "${name}" ${when}`, result: `\nNo ephemeris for target "${name}" ${when}\n`, signature: {} });
const ok = (body: string) => ({ ok: true, status: 200, text: async () => body });
const wait = async (): Promise<void> => { /* no pause in tests */ };
const webb = CRAFT_ORBITS.find((o) => o.id === "webb")!;
/** a table for exactly what was asked, 40 rows. */
const table = (url: string) => {
  const q = (k: string): string => /'([^']*)'/.exec(decodeURIComponent(new RegExp(`[?&]${k}=([^&]*)`).exec(url)![1]))![1];
  const a = Date.parse(`${q("START_TIME").replace(" ", "T")}Z`), b = Date.parse(`${q("STOP_TIME").replace(" ", "T")}Z`);
  return answer(Array.from({ length: 40 }, (_, i) => row((a + ((b - a) * i) / 39) / DAY + 2_440_587.5, 2e5 + 1000 * (i % 3))));
};

test("the question: one craft, from the middle of its body, places and speeds in km, in UTC turned to JPL's own time", () => {
  const u = decodeURIComponent(horizonsUrl(webb, NOW, NOW + DAY));
  for (const part of ["COMMAND='-170'", "CENTER='500@399'", "EPHEM_TYPE='VECTORS'", "REF_PLANE='ECLIPTIC'", "OUT_UNITS='KM-S'", "VEC_TABLE='2'", "CSV_FORMAT='YES'", "START_TIME='2026-12-29 17:01'", "STEP_SIZE='6h'"]) assert.ok(u.includes(part), part);
});

test("the answer is read to the second, and the end of a craft's positions is understood", () => {
  const got = parseVectors(answer([row(2_461_404.209027778), row(2_461_414.209027778)]), NOW);
  assert.ok("rows" in got);
  assert.deepEqual(got.rows.map((r) => r[0]), [-9, 10 * 86_400 - 9]);       // 17:01:00 TDB is 16:59:51 UTC
  assert.equal(got.rows[0][1], 200_756.6986990793);
  const no = parseVectors(refusal("Mars Odyssey (spacecraft)"), NOW);
  assert.ok("no" in no);
  assert.equal(new Date(no.endsAt!).toISOString(), "2026-12-07T21:28:50.816Z");
  assert.ok("no" in parseVectors("<html>Bad gateway</html>", NOW));
  assert.ok("no" in parseVectors(answer(["2461404.2, x, NaN, 1, 1, 1, 1, 1,", row(1)]), NOW));
});

test("positions that end soon are asked for up to their end; ones that have ended are not invented", async () => {
  const asked: string[] = [];
  const soon = await askHorizons(webb, NOW, async (u) => { asked.push(u); return ok(asked.length === 1 ? refusal("DSCOVR", "after A.D. 2027-JAN-11 00:01:09.1840 TDB") : table(u)); }, wait);
  assert.ok("track" in soon);
  assert.equal(asked.length, 2);
  assert.ok(decodeURIComponent(asked[1]).includes("STOP_TIME='2027-01-11 00:00'"));
  const over = await askHorizons(webb, NOW, async () => ok(refusal("Mars Odyssey (spacecraft)")), wait);
  assert.deepEqual(over, { no: "positions ended 2026-12-07" });
});

test("a round asks for each craft once, never two at a time; a restart and the next hours ask for nothing", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "deep-space-"));
  resetDeepSpaceForTests();
  let open = 0, most = 0, asked = 0;
  const f = async (u: string) => { asked++; most = Math.max(most, ++open); await new Promise((r) => setImmediate(r)); open--; return ok(table(u)); };
  await Promise.all([refreshDeepSpace(f, () => NOW, dir, 0), refreshDeepSpace(f, () => NOW, dir, 0)]);
  assert.equal(asked, CRAFT_ORBITS.length);
  assert.equal(most, 1);
  const a = deepSpaceAnswer(NOW, dir);
  assert.equal(Object.keys(a.craft).length, CRAFT_ORBITS.length);
  assert.ok(JSON.stringify(a).length < 200_000);
  resetDeepSpaceForTests();                                                          // a restart
  assert.equal(await refreshDeepSpace(f, () => NOW + 3 * 3_600_000, dir, 0), 0);
  assert.equal(Object.keys(deepSpaceAnswer(NOW, dir).craft).length, CRAFT_ORBITS.length);
  // a day on, only the ones that circle a body closely are due
  const next = await refreshDeepSpace(f, () => NOW + 24 * 3_600_000, dir, 0);
  assert.equal(next, CRAFT_ORBITS.filter((o: CraftOrbit) => o.plan.everyH <= 24).length);
  assert.ok(next < 10);
  fs.rmSync(dir, { recursive: true });
});

test("Horizons down: the round stops at once, the kept copy stays, and what is too old is not shown", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "deep-space-"));
  resetDeepSpaceForTests();
  await refreshDeepSpace(async (u) => ok(table(u)), () => NOW, dir, 0);
  let asked = 0;
  await refreshDeepSpace(async () => { asked++; return { ok: false, status: 503, text: async () => "" }; }, () => NOW + 30 * 3_600_000, dir, 0);
  assert.equal(asked, 1);
  assert.ok(deepSpaceAnswer(NOW + 30 * 3_600_000, dir).craft.lro);
  const late = deepSpaceAnswer(NOW + 5 * DAY, dir);
  assert.equal(late.craft.lro, undefined);
  assert.ok(late.missing.lro);
  assert.ok(late.craft.voyager1, "a craft on a long way still has a good forecast");
  fs.rmSync(dir, { recursive: true });
});
