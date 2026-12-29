import { test } from "node:test";
import assert from "node:assert/strict";
import { Copyrights, LoadSteps, LOAD_STEPS, boxHolds, endWay, groundSeen, startWay, GOOGLE_ROOT, Pace, ROOT_TTL_MS, __clearRoot, google3dFetch, googleRoot, detailFor, isPhone, pauseMap, rangeForZoom, refusalWords, sessionOf, tileProxyUrl, zoomForRange } from "./google3d";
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

// a made-up index: the root names a.json, that names b.json, and that names the city
const HERE = { lat: 35.2271, lng: -80.8431, ground: 220, bearing: 0 };
const P = groundSeen(HERE, 845, 1422, 612, 8)[12].at; // the middle of the view, in Earth-centred metres
const spot = (enough: number) => [{ at: P, enough }];
const boxAt = (c: readonly number[], half: number) => ({ box: [...c, half, 0, 0, 0, half, 0, 0, 0, half] });
const index = () => {
  const node = (half: number, uri?: string, geometricError = half) => ({ boundingVolume: boxAt(P, half), geometricError, ...(uri ? { content: { uri } } : {}) });
  const far = { boundingVolume: boxAt([-P[0], P[1], P[2]], 1e5), geometricError: 1e5, content: { uri: "/v1/3dtiles/datasets/C/files/elsewhere.json?session=S2" } };
  const files: Record<string, unknown> = {
    "a.json": { root: { ...node(1e5), children: [far, node(5e4, "b.json")] } },
    "b.json": { root: { ...node(5e4), children: [node(2000, "city.glb"), node(1000, "fine.json", 5)] } },
  };
  return { root: { root: { children: [{ ...node(6e6, "/v1/3dtiles/datasets/C/files/a.json?session=S2") }] } }, files };
};
const quiet = async () => { for (let i = 0; i < 30; i++) await new Promise((r) => setImmediate(r)); };
function indexNet(calls: string[], signals: Array<AbortSignal | null | undefined> = []): typeof fetch {
  const { root, files } = index();
  return (async (u: string, o?: RequestInit) => {
    if (u.endsWith("/root")) { calls.push("root"); return new Response(JSON.stringify(root)); }
    const f = new URL(new URL(u, "https://x.test").searchParams.get("u")!), name = f.pathname.split("/").pop()!;
    assert.equal(f.searchParams.get("session"), "S2");
    calls.push(name); signals.push(o?.signal);
    return new Response(JSON.stringify(files[name] ?? {}));
  }) as unknown as typeof fetch;
}

test("a tile that breaks off half-way is asked for again, never handed on in part; a stopped one is not", async () => {
  __clearRoot();
  let asked = 0;
  const cut = () => new Response(new ReadableStream({ start(c) { c.enqueue(new Uint8Array(4)); }, pull(c) { c.error(new TypeError("network error")); } }));
  const net = (async (u: string) => String(u).endsWith("/root") ? new Response(JSON.stringify(ROOT)) : ++asked < 3 ? cut() : new Response(new Uint8Array(8))) as unknown as typeof fetch;
  const waits: number[] = [], go = google3dFetch(net, () => assert.fail("no refusal"), async (ms) => { waits.push(ms); });
  const tile = "https://tile.googleapis.com/v1/3dtiles/datasets/CgA/files/y.glb";
  assert.equal((await (await go(tile)).arrayBuffer()).byteLength, 8);
  assert.deepEqual(waits, [1000, 3000]);
  asked = -99;
  await assert.rejects(go(tile), "it gives up in the end");
  assert.equal(asked, -95);
  asked = -99;
  await assert.rejects(go(tile, { signal: AbortSignal.abort() }));
  assert.equal(asked, -98, "the view is closed: once is enough");
  __clearRoot();
});

test("a press goes down Google's index to the place, and no further than the first picture needs", async () => {
  __clearRoot(); endWay();
  const calls: string[] = [], net = indexNet(calls);
  startWay(net, HERE, spot(20));
  await quiet();
  assert.deepEqual(calls, ["root", "a.json", "b.json"], "not elsewhere, no city pieces, nothing finer than 20 m");
  startWay(net, { ...HERE }, spot(20)); // the tap after the press
  const go = google3dFetch(net, () => assert.fail("no refusal"));
  await go(GOOGLE_ROOT);
  const a = await (await go("https://tile.googleapis.com/v1/3dtiles/datasets/C/files/a.json?session=S2")).json();
  assert.equal(a.root.children.length, 2);
  assert.equal(calls.length, 3, "the view takes what is there");
  await go("https://tile.googleapis.com/v1/3dtiles/datasets/C/files/a.json");
  assert.equal(calls.length, 4, "given out once, not kept");
  endWay(); __clearRoot();
});

test("a press that slides off stops the way down; the one counted answer is kept for the next tap", async () => {
  __clearRoot(); endWay();
  const calls: string[] = [], signals: Array<AbortSignal | null | undefined> = [], net = indexNet(calls, signals);
  startWay(net, HERE, spot(20));
  endWay();
  await quiet();
  assert.deepEqual(calls, ["root"], "nothing after the root");
  startWay(net, HERE, spot(20));
  await quiet();
  assert.equal(calls.filter((c) => c === "root").length, 1);
  endWay();
  assert.ok(signals.length > 0 && signals.every((s) => s?.aborted));
  await google3dFetch(net, () => {})("https://tile.googleapis.com/v1/3dtiles/datasets/C/files/a.json");
  assert.equal(calls.at(-1), "a.json", "the view fetches for itself");
  __clearRoot();
});

test("a file that fails on the way down is asked for again by the view", async () => {
  __clearRoot(); endWay();
  let bad = true;
  const calls: string[] = [], good = indexNet(calls);
  const net = (async (u: string, o?: RequestInit) => { if (!u.endsWith("/root") && bad) return new Response("", { status: 502 }); return good(u, o); }) as unknown as typeof fetch;
  startWay(net, HERE, spot(20));
  await quiet();
  bad = false;
  assert.equal((await google3dFetch(net, () => {})("https://tile.googleapis.com/v1/3dtiles/datasets/C/files/a.json")).status, 200);
  assert.deepEqual(calls, ["root", "a.json"]);
  endWay(); __clearRoot();
});

test("a box holds the points inside it, turned or not", () => {
  assert.ok(boxHolds(boxAt(P, 500).box, P));
  assert.ok(!boxHolds(boxAt(P, 500).box, [P[0] + 700, P[1], P[2]]));
  const r = Math.SQRT1_2 * 1000, turned = [0, 0, 0, r, r, 0, -r, r, 0, 0, 0, 1000];
  assert.ok(boxHolds(turned, [1300, 0, 0]));
  assert.ok(!boxHolds(turned, [1000, 1000, 0]));
  assert.ok(!boxHolds(undefined, P));
});

test("the view loads rough first, and a move never skips the step with the neighbours", () => {
  const t = { errorTarget: 0, loadSiblings: true, loadAncestors: true };
  let s = new LoadSteps(t, 8);
  assert.deepEqual(t, { errorTarget: 48, loadSiblings: false, loadAncestors: false });
  for (let i = 1; i < LOAD_STEPS.length; i++) assert.equal(s.loaded(), true);
  assert.equal(s.loaded(), false);
  assert.deepEqual(t, { errorTarget: 8, loadSiblings: true, loadAncestors: true });
  s = new LoadSteps(t, 8);
  assert.equal(s.touched(), true);
  assert.deepEqual(t, { errorTarget: 48, loadSiblings: true, loadAncestors: true });
  assert.equal(s.touched(), false, "still waiting for them");
  assert.equal(s.loaded(), true);
  assert.equal(t.errorTarget, 8);
});

test("the ground that the view shows: the middle is the place, the bottom is near and the top far, and it turns with the map", () => {
  const far = 845, up = groundSeen(HERE, far, 1422, 612, 8), east = groundSeen({ ...HERE, bearing: 90 }, far, 1422, 612, 8);
  const off = (a: readonly number[], b: readonly number[]) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  assert.ok(Math.abs(Math.hypot(...P) - 6_371_500) < 1500, "on the Earth's surface at 35 degrees north");
  const mid = up[12], near = up[2], top = up[22];
  assert.ok(Math.abs(mid.enough - (48 * far * 2 * Math.tan(Math.PI * 25 / 180)) / 612) < 0.5, String(mid.enough));
  assert.ok(off(near.at, P) < 450 && off(top.at, P) > 2000, `${off(near.at, P)} and ${off(top.at, P)}`);
  assert.ok(near.enough < mid.enough && top.enough > 3 * mid.enough);
  assert.ok(top.at[2] > P[2] + 1500, "north is up");
  assert.ok(Math.abs(east[22].at[2] - P[2]) < 50, "facing east, the top lies east");
  assert.ok(up.every((s) => s.at.every(Number.isFinite)));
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
