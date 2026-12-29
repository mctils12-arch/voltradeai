import { test } from "node:test";
import assert from "node:assert/strict";
import { Copyrights, GOOGLE_ROOT, Pace, ROOT_TTL_MS, __clearRoot, google3dFetch, googleRoot, detailFor, isPhone, pauseMap, rangeForZoom, refusalWords, sessionOf, tileProxyUrl, zoomForRange } from "./google3d";
import { is3dTilesUrl } from "../../../server/tiles3dProxy";

const ROOT = { root: { children: [{ children: [{ content: { uri: "/v1/3dtiles/datasets/CgA/files/x.json?session=S1" } }] }] } };
const answer = (calls: string[], status = 200, body: unknown = ROOT) =>
  (async (u: string) => { calls.push(String(u)); return new Response(JSON.stringify(body), { status }); }) as unknown as typeof fetch;

test("the session is read from the root and put on every tile; our server accepts the address; no key travels", () => {
  assert.equal(sessionOf(ROOT), "S1");
  assert.equal(sessionOf({ root: {} }), null);
  const p = tileProxyUrl("https://tile.googleapis.com/v1/3dtiles/datasets/CgA/files/y.glb?key=K", "S1");
  const u = new URL(p, "https://x.test").searchParams.get("u")!;
  assert.equal(u, "https://tile.googleapis.com/v1/3dtiles/datasets/CgA/files/y.glb?session=S1");
  assert.ok(is3dTilesUrl(u));
});

test("one billable root serves two openings at once and every re-opening until its session runs out", async () => {
  __clearRoot();
  const calls: string[] = [], f = answer(calls);
  await Promise.all([googleRoot(f, 0), googleRoot(f, 0)]);
  await googleRoot(f, ROOT_TTL_MS - 1);
  assert.equal(calls.length, 1);
  await googleRoot(f, ROOT_TTL_MS);
  assert.equal(calls.length, 2);
  __clearRoot();
});

test("root goes to our root route, tiles to the proxy; a refusal says Google's words and is not kept", async () => {
  __clearRoot();
  const calls: string[] = [];
  const go = google3dFetch(answer(calls), () => assert.fail("no refusal"));
  assert.deepEqual(await (await go(GOOGLE_ROOT)).json(), ROOT);
  await go("https://tile.googleapis.com/v1/3dtiles/datasets/CgA/files/y.glb");
  assert.equal(calls[0], "/api/data/3dtiles/root");
  assert.match(calls[1], /^\/api\/data\/3dtiles\/proxy\?u=.*session%3DS1$/);
  __clearRoot();
  let said = "";
  const no = google3dFetch(answer([], 502, { google: { http: 404, status: "NOT_FOUND", reason: null, message: "Requested entity was not found." } }), (w) => { said = w; });
  await assert.rejects(no(GOOGLE_ROOT));
  assert.match(said, /404.*NOT_FOUND.*active billing/);
  assert.match(refusalWords(429, null), /free limit/);
});

test("a busy answer for a tile is asked again, later each time, and is not a refusal", async () => {
  __clearRoot();
  const waits: number[] = [];
  let left = 2, asked = 0;
  const net = (async (u: string) => {
    if (String(u).endsWith("/root")) return new Response(JSON.stringify(ROOT));
    asked++;
    return new Response("x", { status: left-- > 0 ? 429 : 200 });
  }) as unknown as typeof fetch;
  const go = google3dFetch(net, () => assert.fail("no refusal"), async (ms) => { waits.push(ms); });
  const tile = "https://tile.googleapis.com/v1/3dtiles/datasets/CgA/files/y.glb";
  assert.equal((await go(tile)).status, 200);
  assert.deepEqual(waits, [1000, 3000]);
  left = 99; asked = 0;
  assert.equal((await go(tile)).status, 429, "it gives up in the end");
  assert.equal(asked, 4);
  __clearRoot();
});

test("a phone is asked for detail that shows windows; a very big window accepts a little less", () => {
  assert.equal(detailFor(true, 360, 780).errorTarget, 10);
  assert.equal(detailFor(false, 1366, 700).errorTarget, 8);
  const big = detailFor(false, 2844, 1450).errorTarget;
  assert.ok(big > 15 && big < 17, String(big));
  assert.ok(detailFor(true, 360, 780).maxMB < detailFor(false, 1366, 700).maxMB);
});

test("a low window on a computer gets the computer's picture; a phone is a phone both ways up", () => {
  assert.equal(isPhone(1280, 551, false), false);
  assert.equal(isPhone(360, 780, true), true);
  assert.equal(isPhone(780, 360, true), true);
  assert.equal(isPhone(820, 1180, true), false, "a tablet");
});

test("a costly step runs only after a change, and rests in step with what it cost", () => {
  const p = new Pace(100, 4);
  assert.equal(p.take(0), true);
  p.ran(0, 60); // rests 240 ms from its end
  assert.equal(p.take(1000), false, "nothing changed");
  p.dirty = true;
  assert.equal(p.take(250), false);
  assert.equal(p.take(300), true);
  p.dirty = true; // a change while the step runs is kept for the next one
  p.ran(300, 310);
  assert.equal(p.take(400), false);
  assert.equal(p.take(410), true);
});

test("the map under the view stops asking for frames, and asks for one when it is back", () => {
  let asked = 0;
  class M { triggerRepaint() { asked++; } }
  const m = new M();
  const back = pauseMap(m);
  m.triggerRepaint();
  assert.equal(asked, 0);
  back();
  assert.equal(asked, 1);
  assert.ok(!Object.hasOwn(m, "triggerRepaint"));
});

test("every data provider on screen is credited once, most used first", () => {
  const c = new Copyrights();
  c.change("Google;Airbus", 1); c.change("Google; Landsat / Copernicus", 1);
  assert.equal(c.toString(), "Google; Airbus; Landsat / Copernicus");
  c.change("Google;Airbus", -1);
  assert.equal(c.toString(), "Google; Landsat / Copernicus");
});

test("the camera distance follows the map's zoom and comes back to it", () => {
  assert.ok(rangeForZoom(17, 35.2, 800) < rangeForZoom(14, 35.2, 800));
  const z = zoomForRange(rangeForZoom(15.5, 35.2, 800), 35.2, 800);
  assert.ok(Math.abs(z - 15.5) < 0.01, String(z));
});
