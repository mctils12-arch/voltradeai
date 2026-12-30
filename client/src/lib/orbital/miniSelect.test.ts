// Auto-3D minis — EARTH TWIN O6-2. Pins the selection honesty (catalogued only,
// sentinel slots never shown, followed object excluded), that forms come at one
// distance from ANY angle and on ANY screen, and that every form picked is one
// the reader can see. Runs on the installed MapLibre's own globe.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { FormPicker, formShare, formView, formsFromSatcat, viewKmPerPx, FORM_NEAR_KM, FORM_FULL_KM, MINI_CAP, MINI_CAP_WEAK, type FormView, type PickOptions } from './miniSelect.js';
import type { FormKind } from './model3d.js';
import { SAT_STRIDE } from './satBuffer.js';
import { cameraFromClippingPlane } from './occlusion.js';
import { FrameProjection, projectFrameClip } from '../glElev.js';
import { cameraAltitudeKmFromMap } from '../lod.js';
import { GlobeTransform, LngLat } from './mapTransformForTests';

const PHONES = [[360, 780], [384, 824], [412, 915], [824, 384]], DESK = [1280, 800];
type Row = [lng: number, lat: number, km: number, cls?: number];
const mercX = (lng: number) => lng / 360 + 0.5, mercY = (lat: number) => 0.5 - Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / (2 * Math.PI);
function buf(rows: Row[]): Float32Array {
  const b = new Float32Array(rows.length * SAT_STRIDE);
  rows.forEach(([lng, lat, km, cls = 0], i) => b.set([(mercX(lng) % 1 + 1) % 1, mercY(lat), km * 1000, cls], i * SAT_STRIDE));
  return b;
}
/** the map at this distance from the ground at its centre, km */
function look([w, h]: number[], km: number, pitch = 0, at: [number, number] = [-80, 35], bearing = 0): FormView & { zoom: number } {
  const tr = new GlobeTransform({ minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 84, renderWorldCopies: false }) as any;
  const px = 0.5 * h / Math.tan((36.87 / 2) * Math.PI / 180), zoom = Math.log2((40075016.686 * Math.cos(at[1] * Math.PI / 180) / 512) * px / (km * 1000));
  tr.resize(w, h); tr.setCenter(new LngLat(...at)); tr.setZoom(zoom); tr.setPitch(pitch); tr.setBearing(bearing);
  const frame = new FrameProjection(), pd = tr.getProjectionDataForCustomLayer(true);
  frame.capture(pd, 1);
  return { frame, camera: cameraFromClippingPlane(pd.clippingPlane), width: w, height: h, kmPerPx: viewKmPerPx({ getCenter: () => ({ lat: at[1] }), getZoom: () => zoom }), zoom };
}
const picks = (b: Float32Array, v: FormView, o: PickOptions = {}, forms: (FormKind | null)[] = new Array<FormKind>(b.length / SAT_STRIDE).fill('bus')) => new FormPicker().pick(b, forms, v, o);
const ids = (r: { show: { index: number }[] }) => r.show.map((m) => m.index);
/** a sky of low satellites, evenly spread, 550 km up: about as many as fly there */
const SKY = buf(Array.from({ length: 11000 }, (_, i): Row => [(i * 137.50776) % 360 - 180, Math.asin(1.62 * ((i + 0.5) / 11000) - 0.81) * 180 / Math.PI, 550]));
const onScreen = (b: Float32Array, i: number, v: FormView) => { const c = projectFrameClip(v.frame, b[i * SAT_STRIDE], b[i * SAT_STRIDE + 1], b[i * SAT_STRIDE + 2], new Float64Array(3)); return { w: c[2], x: c[0] / c[2] * v.width / 2, y: -c[1] / c[2] * v.height / 2 }; };

test('FROM STRAIGHT ABOVE: the forms are there as soon as the satellites are near, on every phone and on a computer', () => {
  for (const s of [...PHONES, DESK]) for (const km of [4500, 3500, 2500, 1700]) {
    const n = picks(SKY, look(s, km)).show.length;
    assert.ok(n >= (km > 2000 ? 5 : 2), `${s} ${km} km up: ${n} forms`);
  }
});

test('one distance for every angle: tilting neither brings the forms nor takes them away', () => {
  // one satellite over the map's centre, at the same distance from the camera however it is tilted
  for (const s of [...PHONES, DESK]) for (const [km, want] of [[4300, 1], [5200, 0]] as const) for (const pitch of [0, 30, 60, 80]) {
    assert.equal(picks(buf([[-80, 35, 1]]), look(s, km, pitch)).show.length, want, `${s} ${km} km, tilt ${pitch}`);
  }
});

test('every form picked is on the screen and in front of the camera, at any height, tilt and bearing', () => {
  for (const s of [PHONES[1], DESK]) for (const km of [6000, 3000, 1500, 900, 600, 400]) for (const pitch of [0, 45, 70, 80]) for (const bearing of [0, 130]) {
    const v = look(s, km, pitch, [-80, 35], bearing), r = picks(SKY, v);
    for (const m of r.show) { const p = onScreen(SKY, m.index, v); assert.ok(p.w > 0 && Math.abs(p.x) <= v.width / 2 + 35 && Math.abs(p.y) <= v.height / 2 + 35, `${s} ${km} km tilt ${pitch}: ${JSON.stringify(p)}`); }
    // and when plenty are there to see, plenty are picked
    let near = 0; for (let i = 0; i < SKY.length / SAT_STRIDE; i++) { const p = onScreen(SKY, i, v); if (p.w > 0 && p.w * v.kmPerPx < FORM_NEAR_KM * 0.8 && Math.abs(p.x) < v.width / 2 && Math.abs(p.y) < v.height / 2) near++; }
    if (near > 60) assert.ok(r.show.length >= 12, `${s} ${km} km tilt ${pitch}: ${near} near, ${r.show.length} drawn`);
  }
});

test('high satellites between the camera and the ground stand as forms too', () => {
  const b = buf([[-80, 35, 20_200, 1], [-80.5, 35.2, 550]]);
  assert.deepEqual(ids(picks(b, look(DESK, 23_000))), [0], 'the navigation satellite is near, the low one is not');
  assert.deepEqual(ids(picks(b, look(DESK, 3_000))), [1], 'now the high one is behind the camera');
});

test('nothing behind the Earth is ever picked', () => {
  const v = look(DESK, 2000, 80), r = picks(SKY, v);
  assert.ok(r.show.length > 0);
  assert.deepEqual(ids(picks(buf([[100, -35, 550]]), v)), [], 'the other side of the world');
});

test('catalogued only, never an empty slot, the one in the middle first', () => {
  const b = buf([[-80, 35, 500], [-77, 36, 500], [-79, 35, 500], [-81, 35, 500, -1]]);
  const r = picks(b, look(DESK, 2400), {}, ['bus', 'cubesat', null, 'bus']);
  assert.deepEqual(ids(r), [0, 1], 'centre first, honest exclusions');
  assert.equal(r.show[0].form, 'bus');
  assert.ok(Math.abs(r.show[0].altMeters - 500_000) < 1);
});

test('the cap bounds the draw count; the followed object keeps its big model instead, and its place', () => {
  const v = look(DESK, 2500);
  assert.equal(picks(SKY, v).show.length, MINI_CAP);
  assert.equal(picks(SKY, v, { cap: MINI_CAP_WEAK }).show.length, MINI_CAP_WEAK);
  const first = ids(picks(SKY, v))[0];
  assert.ok(!ids(picks(SKY, v, { exclude: first })).includes(first));
  // docked craft are catalogued on their own and fly at the station
  const iss = buf([[-80, 35, 420], [-80.02, 35.02, 419], [-76, 36, 500], [-75.98, 36.02, 501]]);
  assert.deepEqual(ids(picks(iss, look(DESK, 2000), { exclude: 0 })), [2], 'away from the focus, and one of the pair');
  assert.equal(picks(iss, look(DESK, 2000)).show.length, 2, 'none followed: one form for each place');
});

test('across the date line the forms are there as anywhere else', () => {
  const b = buf([[179.5, 10, 500], [-178, 10, 500]]);
  for (const at of [[180, 10], [-179.9, 10]] as [number, number][]) assert.equal(picks(b, look(DESK, 2200, 0, at)).show.length, 2);
});

test('a form keeps its place until another is clearly before it; each carries its speed', () => {
  const v = look(DESK, 2400), at = (d: number) => { const b = buf([[-80 + d, 35, 500], [-82, 35, 500]]); b.set([1e-4, 2e-4, 3], 4); return b; };
  const one = (d: number, keep: number[]) => picks(at(d), v, { cap: 1, keep: new Set(keep) }).show[0];
  assert.equal(one(2.1, [0]).index, 0, 'a hair further out than its neighbor: it stays');
  assert.equal(one(2.1, []).index, 1);
  assert.equal(one(10, [0]).index, 1, 'clearly further: it goes');
  const m = one(1, []);
  assert.ok(Math.abs(m.velX - 1e-4) < 1e-9 && Math.abs(m.velY - 2e-4) < 1e-9 && m.velAlt === 3);
  // and at the edge of the distance too
  const edge = buf([[-80, 35, 1]]), far = look(DESK, FORM_NEAR_KM * 1.03);
  assert.equal(picks(edge, far).show.length, 0);
  assert.equal(picks(edge, far, { keep: new Set([0]) }).show.length, 1);
});

test('what is about to show is named ahead, and only that', () => {
  const r = picks(SKY, look(PHONES[1], 5600));
  assert.equal(r.show.length, 0);
  assert.ok(r.ahead.length > 0 && r.ahead.length <= 24, String(r.ahead.length));
  assert.equal(picks(SKY, look(PHONES[1], 12_000)).ahead.length, 0, 'from afar nothing is asked for');
});

test('the rough look from places a few seconds old leaves out no one: same picks as a fresh one while they fly', () => {
  const p = new FormPicker(), forms = new Array<FormKind>(SKY.length / SAT_STRIDE).fill('bus'), v = look(DESK, 1500, 50);
  p.pick(SKY, forms, v, { nowMs: 0 });
  const later = SKY.slice(); for (let i = 0; i < later.length; i += SAT_STRIDE) later[i] = (later[i] + (7.6 * 3.9) / 40075) % 1; // 3.9 s on
  assert.deepEqual(ids(p.pick(later, forms, v, { nowMs: 3900 })), ids(picks(later, v)));
  const warp = SKY.slice(); for (let i = 0; i < warp.length; i += SAT_STRIDE) warp[i] = (warp[i] + 0.2) % 1;
  assert.deepEqual(ids(p.pick(warp, forms, v, { nowMs: 3950, steady: false })), ids(picks(warp, v)), 'time running fast');
});

test('a form grows from its mark: small where it first shows, whole well before he is there, never a jump', () => {
  assert.ok(formShare(FORM_NEAR_KM) <= 0.5 && formShare(FORM_FULL_KM) === 1 && formShare(0) === 1);
  for (let km = FORM_NEAR_KM, was = formShare(FORM_NEAR_KM); km > 0; km -= 25) { const s = formShare(km); assert.ok(s >= was && s - was < 0.02); was = s; }
});

test('the measure is the page, not the canvas: a sharp phone screen used to halve the height the forms came at', () => {
  // MapLibre itself gives no height on the globe, so lod.ts falls back to its formula, on the canvas's own pixels
  const tr = new GlobeTransform({ minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 84, renderWorldCopies: false }) as any;
  tr.resize(384, 824); tr.setCenter(new LngLat(-80, 35)); tr.setZoom(5);
  assert.ok(!Number.isFinite(tr.getCameraAltitude()));
  const map = (ratio: number) => ({ transform: tr, getZoom: () => 5, getPitch: () => 0, getCenter: () => ({ lat: 35 }), getCanvas: () => ({ height: 824 * ratio, clientWidth: 384, clientHeight: 824 }) });
  assert.ok(cameraAltitudeKmFromMap(map(2))! > 1.9 * cameraAltitudeKmFromMap(map(1))!);
  const frame = look(PHONES[1], 2500).frame, layer = { getFrame: () => frame, getGlobeCamera: () => null };
  assert.deepEqual(formView(map(2), layer), formView(map(1), layer));
  assert.equal(formView(map(2), { ...layer, getFrame: () => null }), null, 'before the first frame there is nothing to go by');
});

test('formsFromSatcat: index-aligned, null where the catalog has no row', () => {
  const gp = [{ noradId: 1 }, { noradId: 2 }, { noradId: 3 }] as any;
  const byNorad = new Map<number, any>([
    [1, { objectType: 'PAYLOAD', rcsSize: 'LARGE' }],
    [3, { objectType: 'ROCKET BODY', rcsSize: null }],
  ]);
  assert.deepEqual(formsFromSatcat(gp, byNorad), ['bus', null, 'rocket-body']);
});

test('constants: a close-zoom feature with a sane draw budget', () => {
  assert.ok(FORM_NEAR_KM > 100 && FORM_NEAR_KM <= 5000, 'not the whole-globe view');
  assert.ok(MINI_CAP >= 4 && MINI_CAP <= 32 && MINI_CAP_WEAK < MINI_CAP, 'draw-call budget stays sane');
});
