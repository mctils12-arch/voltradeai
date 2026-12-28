import { test } from "node:test";
import assert from "node:assert/strict";
import { Copyrights, GOOGLE_ROOT, ROOT_TTL_MS, __clearRoot, google3dFetch, googleRoot, detailFor, rangeForZoom, refusalWords, sessionOf, tileProxyUrl, zoomForRange } from "./google3d";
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

test("a phone is asked for detail that shows windows, not the far-away version", () => {
  assert.ok(detailFor(true).errorTarget <= 12);
  assert.ok(detailFor(false).errorTarget <= detailFor(true).errorTarget);
  assert.ok(detailFor(true).maxMB < detailFor(false).maxMB);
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
