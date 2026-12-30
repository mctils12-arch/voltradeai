// Clouds and weather radar in one drawing: what is asked for with one of them off.
// Run: npx tsx --test client/src/lib/clouds3d/*.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { NX, NY } from "./air";
import { frameAt } from "./geo";
import { PLAIN_LOOK } from "./rainLook";
import { CLOUD_FRAG } from "./shader";
import { M_STEP } from "./column";
import { hillsFace } from "./satellites";
import { CloudView, type WorkerLike } from "./view";
import { CloudDesk, type Ask, type Told } from "./worker";
import type { Parts } from "./renderer";

const wait = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms));
function stage(parts?: Parts) {
  const asks: Ask[] = [], events: Record<string, () => void> = {}; let repaints = 0, bases = 0, lost = 0;
  const worker: WorkerLike = { postMessage: (m) => { asks.push(m); }, terminate: () => undefined, onmessage: null, onerror: null };
  const map = { getContainer: () => ({ clientWidth: 1400, clientHeight: 900 }), getCanvas: () => ({ addEventListener: (k: string, f: () => void) => { events[k] = f; }, removeEventListener: () => undefined }), triggerRepaint: () => { repaints++; }, getLayer: () => null, removeLayer: () => undefined, getTerrain: () => null, transform: {} };
  const view = new CloudView({ map: map as never, worker, loop: { register: () => () => undefined } as never, parts, loadBases: async () => { bases++; return null; }, onLost: () => { lost++; } });
  return { view, asks, events, waiting: () => (view.state() as { waiting: number }).waiting, counts: () => ({ repaints, bases, lost }) };
}

test("with the clouds off nothing of theirs is asked for, only the hills; switched on they are asked for once", async () => {
  const s = stage({ clouds: 0, rain: 1, classic: true }); await wait(2);
  assert.deepEqual(s.asks.map((a) => [a.type, (a as { clouds?: boolean }).clouds]), [["world", false]]); assert.equal(s.counts().bases, 0, "no airports' bases either");
  s.view.show({ clouds: 0.8, rain: 1, classic: true }); await wait(2);
  assert.deepEqual(s.asks.map((a) => [a.type, (a as { clouds?: boolean }).clouds]), [["world", false], ["world", undefined]]); assert.equal((s.asks[1] as { again?: boolean }).again, true, "the chip has no picture of the world yet"); assert.equal(s.counts().bases, 1);
  s.view.show({ clouds: 0.4, rain: 0.5, classic: true }); s.view.show({ clouds: 0.4, rain: 0.5, classic: true }); assert.equal(s.asks.length, 2, "a slider asks for nothing");
  s.view.dispose();
});
test("radar data waits its turn, a newer picture takes an older one's place, null takes it away, and a lost chip says so", () => {
  const s = stage({ clouds: 0, rain: 1, classic: true }), dots = new Uint8Array(8);
  for (let k = 0; k < 2; k++) for (let face = 0; face < 6; face++) s.view.radar({ type: "radarFace", face, n: 2, dots });
  s.view.radar({ type: "radarClose", frame: frameAt(0, 0, 500), n: 2, dots }); assert.equal(s.waiting(), 7);
  s.view.radar(null); assert.equal(s.waiting(), 0);
  s.events.webglcontextrestored(); assert.equal(s.counts().lost, 1, "whoever brought it hands it over again");
  s.view.dispose(); s.view.radar({ type: "radarFace", face: 0, n: 2, dots }); assert.equal(s.waiting(), 0, "nothing after it is off");
});
test("the hills alone: their height and how high they reach around, and the worker tells nothing else", async () => {
  const g = new Float32Array(NX * NY); g[90 * NX + 10] = 3000; // one hill at 10 E on the equator
  const at = (d: Uint8Array): number[] => { let best = 0; for (let i = 0; i < d.length; i += 4) if (d[i + 3] > d[best + 3]) best = i; return [d[best + 1] * M_STEP, d[best + 3] * M_STEP]; };
  const [ground, peaks] = at(hillsFace(g, 0, 128)); assert.ok(peaks > 2400 && peaks <= 3700 && ground <= peaks, `${ground} ${peaks}`);
  assert.equal(Math.max(...hillsFace(g, 1, 16)), 0);
  const told: Told[] = [], asked: string[] = [], desk = new CloudDesk((m) => told.push(m), async (u) => { asked.push(u); return new Response("no", { status: 503 }); });
  await desk.hear({ type: "world", atMs: Date.UTC(2026, 11, 29, 20), n: 64, clouds: false });
  assert.ok(asked.length > 0 && asked.every((u) => u.endsWith(".idx")), "no satellite is asked"); assert.deepEqual([...new Set(told.map((m) => m.type))], ["noise", "failed"]);
});
test("one walk for both: the radar's own words go in, clouds and rain can each be left out", () => {
  const mine = { ...PLAIN_LOOK, color: "vec3 classicColor(float dbz) { return vec3(0.125); }" };
  for (const f of [false, true]) {
    const s = CLOUD_FRAG(f, mine); assert.ok(s.includes("vec3(0.125)") && !s.includes(PLAIN_LOOK.color) && s.includes(PLAIN_LOOK.shape));
    assert.match(CLOUD_FRAG(f), /cloud \*= u_clouds; under \*= u_clouds;/); assert.match(s, /if \(u_wet <= 0\.0\) return 0\.0;/); assert.match(s, /return max\(v \* /);
  }
});
