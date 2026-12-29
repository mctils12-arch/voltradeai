// How many pieces Google 3D fetches, measured with the real tile renderer on a made-up city: a square of
// 4 km cut into quarters eight times over, seen by a phone. No network, no graphics.
import { test } from "node:test";
import assert from "node:assert/strict";
import { BoxGeometry, Mesh, MeshBasicMaterial, PerspectiveCamera, Vector3, type Object3D } from "three";
import { LoadSteps } from "./google3d";

const g = globalThis as unknown as Record<string, unknown>;
let frames: Array<(t: number) => void> = [];
g.window ??= g;
g.location ??= { href: "http://city/" };
g.requestAnimationFrame = (f: (t: number) => void) => frames.push(f);
g.cancelAnimationFrame = () => {};

const CITY = 4096, DEPTH = 8, SHARP = 10, LATENCY = 8; // metres, levels, error in pixels, frames per download
interface Piece { boundingVolume: { box: number[] }; geometricError: number; refine: string; content: { uri: string }; children?: Piece[] }
function piece(x: number, y: number, s: number, d: number): Piece {
  const h = s / 2;
  return {
    boundingVolume: { box: [x + h, y + h, 0, h, 0, 0, 0, h, 0, 0, 0, 5] }, geometricError: d < DEPTH ? s / 16 : 0, refine: "REPLACE",
    content: { uri: `${x}_${y}_${s}.piece` },
    ...(d < DEPTH ? { children: [[0, 0], [h, 0], [0, h], [h, h]].map(([a, b]) => piece(x + a, y + b, h, d + 1)) } : {}),
  };
}

async function visit(mode: "everything" | "steps" | "onlyInView", touchAt: "first" | "fallback" | "sharp" | "end" = "end") {
  const { TilesRenderer } = await import("3d-tiles-renderer/three");
  let fetched = 0, clock = 0;
  const waiting: Array<[number, () => void]> = [];
  const tiles = new TilesRenderer("http://city/root.json");
  tiles.registerPlugin({
    name: "CITY",
    fetchData: async (url: string) => {
      if (url.endsWith("root.json")) return new Response(JSON.stringify({ asset: { version: "1.1" }, geometricError: 1e6, root: piece(-CITY / 2, -CITY / 2, CITY, 0) }));
      fetched++;
      await new Promise<void>((done) => waiting.push([clock + LATENCY, done]));
      return new Response(new ArrayBuffer(8));
    },
    parseToMesh: async (_: unknown, t: Piece) => {
      const b = t.boundingVolume.box, m = new Mesh(new BoxGeometry(2 * b[3], 2 * b[7], 10), new MeshBasicMaterial());
      m.position.set(b[0], b[1], 0);
      m.userData.half = b[3];
      return m;
    },
  } as never);
  tiles.downloadQueue.maxJobsPerOrigin = 8; // the same for all: what is compared is which pieces
  const cam = new PerspectiveCamera(50, 360 / 780, 1, 1e5);
  cam.up.set(0, 0, 1);
  const look = (x: number, y: number) => { cam.position.set(x, y - 500, 350); cam.lookAt(x, y, 0); cam.updateMatrixWorld(); };
  look(0, 0);
  tiles.setCamera(cam);
  tiles.setResolution(cam, 360, 780);
  let ends = 0, first = 0, sharp = 0, sharpFetched = 0;
  const sharpEnd = mode === "steps" ? 3 : 2, stopAt = { first: 1, fallback: 2, sharp: sharpEnd, end: Infinity }[touchAt];
  const steps = mode === "steps" ? new LoadSteps(tiles, SHARP) : null;
  if (!steps) tiles.errorTarget = SHARP * 3;
  if (mode === "onlyInView") tiles.loadAncestors = tiles.loadSiblings = false;
  tiles.addEventListener("tiles-load-end", () => {
    if (++ends === 1) first = clock;
    if (ends === sharpEnd) { sharp = clock; sharpFetched = fetched; }
    if (steps) steps.loaded(); else tiles.errorTarget = SHARP;
  });

  /** The share of the ground on screen with no piece drawn on it. */
  const empty = () => {
    const drawn: Object3D[] = [];
    tiles.group.traverse((o) => { if (o.userData.half) drawn.push(o); });
    let all = 0, bare = 0;
    for (let i = -0.95; i < 1; i += 0.1) for (let j = -0.95; j < 0.6; j += 0.1) {
      const d = new Vector3(i, j, 0.5).unproject(cam).sub(cam.position);
      if (d.z >= 0) continue;
      const k = -cam.position.z / d.z, x = cam.position.x + d.x * k, y = cam.position.y + d.y * k;
      if (Math.abs(x) > CITY / 2 || Math.abs(y) > CITY / 2) continue;
      all++;
      if (!drawn.some((o) => Math.abs(x - o.position.x) <= o.userData.half && Math.abs(y - o.position.y) <= o.userData.half)) bare++;
    }
    return bare / all;
  };
  const frame = async () => {
    tiles.update();
    const run = frames; frames = []; clock++;
    for (const f of run) f(0);
    for (let i = waiting.length - 1; i >= 0; i--) if (waiting[i][0] <= clock) waiting.splice(i, 1)[0][1]();
    for (let i = 0; i < 3; i++) await new Promise((r) => setImmediate(r));
  };
  const settle = async (until = Infinity) => { for (let calm = 0, n = 0; calm < 12 && n < 3000 && ends < until; n++) { await frame(); calm = (tiles as unknown as { isLoading: boolean }).isLoading ? 0 : calm + 1; } };
  let emptyWhileMoving = 0;
  await settle(stopAt);
  const opened = { first, sharp, sharpFetched, fetched, empty: empty(), shown: tiles.stats.visible };
  steps?.touched();
  for (let i = 1; i <= 30; i++) { look(i * 12, i * 6); await frame(); emptyWhileMoving = Math.max(emptyWhileMoving, empty()); }
  await settle();
  const moved = { fetched, empty: empty() };
  tiles.dispose();
  return { opened, emptyWhileMoving, moved };
}

test("Google 3D is sharp after fewer pieces, and moving never shows bare ground", async () => {
  const before = await visit("everything"), steps = await visit("steps"), early = await visit("steps", "sharp"), fallback = await visit("steps", "fallback"), atOnce = await visit("steps", "first"), bare = await visit("onlyInView");
  assert.equal(steps.opened.shown, before.opened.shown, "just as sharp");
  assert.ok(steps.opened.sharpFetched < before.opened.sharpFetched * 0.9, `${steps.opened.sharpFetched} of ${before.opened.sharpFetched} pieces`);
  assert.ok(steps.opened.sharp < before.opened.sharp * 0.9, `${steps.opened.sharp} of ${before.opened.sharp} frames`);
  assert.equal(steps.opened.fetched, before.opened.fetched, "in the end the same pieces are ready for a move");
  assert.equal(steps.opened.empty + steps.emptyWhileMoving + steps.moved.empty, 0);
  assert.equal(early.opened.empty + early.emptyWhileMoving + early.moved.empty, 0, "a touch as soon as it is sharp");
  assert.equal(fallback.opened.empty + fallback.emptyWhileMoving + fallback.moved.empty, 0, "a touch as soon as the neighbours are there");
  assert.equal(atOnce.opened.empty + atOnce.emptyWhileMoving + atOnce.moved.empty, 0, "a touch on the first picture");
  assert.ok(steps.opened.first < before.opened.first * 0.5, `${steps.opened.first} of ${before.opened.first} frames to the first picture`);
  assert.ok(bare.emptyWhileMoving > 0.2, "why the neighbours are fetched too");
});
