// Which NOAA file, which bytes, and what happens when a run or a host is missing.
// Run: npx tsx --test client/src/lib/weather/gfs.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { GFS_HOSTS, fetchFields, fetchStep, gfsPath, gfsSteps, idxRange, type FetchLike } from "./gfs.ts";

const T = Date.UTC(2026, 11, 27, 21, 10);
const IDX = [
  "1:0:d=2026122712:PRMSL:mean sea level:9 hour fcst:",
  "2:100:d=2026122712:TMP:surface:9 hour fcst:",
  "3:160:d=2026122712:TMP:2 m above ground:9 hour fcst:",
  "4:200:d=2026122712:UGRD:10 m above ground:9 hour fcst:",
  "5:250:d=2026122712:VGRD:10 m above ground:9 hour fcst:",
  "6:330:d=2026122712:PRES:surface:9 hour fcst:",
].join("\n");

test("the hour shown is the one nearest now; the run is the newest that is up, then older ones for the SAME hour", () => {
  const s = gfsSteps(T);
  assert.equal(s[0].validMs, Date.UTC(2026, 11, 27, 21));
  assert.equal(s[0].runMs, Date.UTC(2026, 11, 27, 12));
  assert.equal(s[0].fhour, 9);
  assert.equal(s[1].fhour, 15);
  assert.ok(s.every((x) => x.validMs === s[0].validMs && x.runMs + x.fhour * 3_600_000 === x.validMs));
  assert.equal(gfsSteps(Date.UTC(2026, 11, 27, 21, 40))[0].runMs, Date.UTC(2026, 11, 27, 18), "the 18Z run is up 3.5 h after it starts");
  assert.equal(gfsPath(s[0]), "/gfs.20261227/12/atmos/gfs.t12z.pgrb2.0p25.f009");
});

test("byte ranges come from the index: the right parameter at the right height", () => {
  assert.deepEqual(idxRange(IDX, "t2"), [160, 199]);
  assert.deepEqual(idxRange(IDX, "u10"), [200, 249]);
  assert.deepEqual(idxRange(IDX, "v10"), [250, 329]);
  assert.equal(idxRange(IDX.split("\n").slice(0, 3).join("\n"), "t2"), null, "no next line: the end is unknown");
  assert.equal(idxRange("<html>", "t2"), null);
});

function fake(answer: (url: string, range?: string) => Response): { f: FetchLike; asked: string[] } {
  const asked: string[] = [];
  return { asked, f: async (url, init) => { asked.push(url); return answer(url, init?.headers?.Range); } };
}
const bytes = (range: string) => { const [a, b] = range.slice(6).split("-").map(Number); return new Response(new Uint8Array(b - a + 1), { status: 206 }); };

test("a run that is not up yet falls back to the one before it, for the same hour", async () => {
  const { f, asked } = fake((u, r) => (u.includes("/12/atmos") ? new Response("", { status: 404 }) : u.endsWith(".idx") ? new Response(IDX) : bytes(r!)));
  const got = await fetchStep(["u10", "v10"], T, f);
  assert.equal(got.step.fhour, 15);
  assert.equal(got.step.validMs, Date.UTC(2026, 11, 27, 21));
  assert.equal(got.bytes.u10.byteLength, 50);
  assert.ok(asked.some((u) => u.startsWith(GFS_HOSTS[0])) && asked.some((u) => u.startsWith(GFS_HOSTS[1])), "both copies were tried");
});

test("one copy down: the other one serves", async () => {
  const { f } = fake((u, r) => { if (u.startsWith(GFS_HOSTS[0])) throw new TypeError("network"); return u.endsWith(".idx") ? new Response(IDX) : bytes(r!); });
  assert.equal((await fetchStep(["t2"], T, f)).host, GFS_HOSTS[1]);
});

test("a host that ignores the byte range is refused: the whole 540 MB file is never read", async () => {
  let cancelled = false;
  const { f } = fake((u) => (u.endsWith(".idx") ? new Response(IDX) : new Response(new ReadableStream({ cancel() { cancelled = true; } }), { status: 200 })));
  await assert.rejects(fetchFields(GFS_HOSTS[0], gfsSteps(T)[0], ["t2"], f), /HTTP 200/);
  assert.ok(cancelled);
  const short = fake((u) => (u.endsWith(".idx") ? new Response(IDX) : new Response(new Uint8Array(3), { status: 206 })));
  await assert.rejects(fetchFields(GFS_HOSTS[0], gfsSteps(T)[0], ["t2"], short.f), /incomplete/);
});

test("this hour's cached fields are used, but a newer run is asked for first", async () => {
  const older = { t2: new ArrayBuffer(4) };
  const { f, asked } = fake((u, r) => (u.endsWith(".idx") ? new Response(IDX) : bytes(r!)));
  const got = await fetchStep(["t2"], T, f, async (s) => (s.fhour === 15 ? older : null));
  assert.equal(got.step.fhour, 9, "the newer run is up: it wins over the cached older one");
  assert.ok(asked.length > 0);
  const same = fake(() => new Response("", { status: 500 }));
  assert.equal((await fetchStep(["t2"], T, same.f, async (s) => (s.fhour === 9 ? older : null))).bytes, older);
  assert.equal(same.asked.length, 0, "nothing is downloaded twice");
});

test("nothing answers: it says so", async () => {
  const { f } = fake(() => new Response("", { status: 503 }));
  await assert.rejects(fetchStep(["t2"], T, f), /503/);
});
