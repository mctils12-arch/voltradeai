// The space_junk map layer: tracked debris and dead rocket stages, moving on
// their real orbits. It draws nothing itself. It drives the parts the
// satellites layer is made of (SatLayer points, the SGP4 worker, the orbit
// line) with its own data and colours, in its own instances, so either layer
// can be on without the other and neither one's code knows about the other.
//
// MOTION. The worker works every orbit out every two seconds and SatLayer's
// shader glides each piece along its real velocity in between. Orbital speed
// bends a straight-line glide by under 20 m in that time, less than a pixel at
// any zoom this layer is drawn at, for half the processor time of one pass a
// second. When the tab is hidden the worker stops; on return the first thing it
// does is a pass at the present time, so pieces are where they belong at once.
//
// LAW I. Camera-height fading is read on the shared frame loop, never in a map
// event handler. LAW IV. dispose() frees the three layers, the worker, the timer,
// the frame callback and both listeners.

import type { Map as MapLibreMap } from 'maplibre-gl';
import { SatLayer, glideDtSecWarp, tickAnchorFromEpoch, tickAnchorFromSimEpoch } from './satLayer.js';
import { ArcLayer } from './arcLayer.js';
import { SAT_STRIDE } from './satBuffer.js';
import { sampleOrbitArc } from './orbitArc.js';
import { pickNearestSatelliteScreen, pickNearestSatelliteScreenMercator, type PickResult } from './pick.js';
import type { OwnHit } from '../tapPick.js';
import { colorByKind, fetchJunk, glidePositions, junkShapes, type JunkRecord } from './spaceJunk.js';
import type { JunkWorkerOutbound } from './spaceJunkWorker.js';
import type { SatWorkerOutbound } from './satWorker.js';
import type { GpRecord } from './tle.js';
import { cameraAltitudeKmFromMap, lodOpacity, type LodEnvelope } from '../lod.js';
import { getSimClock, isRealtime, simNow, simNowMs, subscribeSimClock } from '../celestial/simClock.js';
import { frameCore, PRIORITY } from '../../render/frameCore.js';

// Law IV budget. SAT_STRIDE(7) position floats + 1 shape float a piece:
//   20,000 x 8 x 4 B = 640 KB, plus one highlighted point and one orbit line.
// The list held 12,505 pieces on 2026-12-27; the room above that is for the
// next big break-up. Past the cap the count on the row says so.
export const maxFeatures = 20_000;
export const vramBudget = 4; // MB

export const JUNK_LAYER_ID = 'space_junk';
const HALO_ID = 'space_junk_selected';
const ARC_ID = 'space_junk_orbit';

const TICK_SEC = 2;
const WARP_TICK_HZ = 4; // the satellites layer's rate under a sped-up clock

/** --accent-red and --text-primary: apart from the satellites' blue, amber and violet. */
const DEBRIS_RGBA: [number, number, number, number] = [1.0, 0.353, 0.431, 0.9];
const STAGE_RGBA: [number, number, number, number] = [0.933, 0.953, 0.984, 0.95];
const HALO_RGBA: [number, number, number, number] = [1.0, 0.82, 0.4, 0.45];
const ARC_RGBA: [number, number, number, number] = [1.0, 0.82, 0.4, 0.85];

/** The point drawn nearest to (x, y) in a SatLayer, through the projection of
 *  its last frame: what is under the finger, not what flies over that ground. */
export function pickInLayer(
  layer: SatLayer | null, recs: readonly GpRecord[] | null, map: MapLibreMap,
  x: number, y: number, tolerancePx: number, skip?: ReadonlySet<number>,
): PickResult | null {
  const pass = layer?.getPositions();
  if (!layer || !pass || !recs?.length || layer.getGlobalOpacity() <= 0) return null;
  const at = layer.getTickTime();
  const pos = glidePositions(pass, at == null ? 0 : glideDtSecWarp(performance.now(), at, layer.getTimeScale()));
  const c = map.getCanvas();
  const w = c.clientWidth || 1, h = c.clientHeight || 1;
  const globe = layer.getGlobeProjection();
  const cam = layer.getGlobeCamera();
  if (globe) return pickNearestSatelliteScreen(pos, layer.getStride(), recs as GpRecord[], globe, x, y, w, h, tolerancePx, cam, skip);
  const merc = layer.getMercatorProjection();
  return merc ? pickNearestSatelliteScreenMercator(pos, layer.getStride(), recs as GpRecord[], merc, x, y, w, h, tolerancePx, cam, skip) : null;
}

/** The nearest few under a tap, for the one place that decides what a tap picks (lib/tapPick.ts). */
export function nearInLayer(
  layer: SatLayer | null, recs: readonly GpRecord[] | null, map: MapLibreMap, p: { x: number; y: number }, r: number, max: number, name: (g: GpRecord) => string,
): OwnHit[] {
  const out: OwnHit[] = [], seen = new Set<number>(), pos = layer?.getPositions(), stride = layer?.getStride() ?? 0;
  while (out.length < max) {
    const h = pickInLayer(layer, recs, map, p.x, p.y, r, seen);
    if (!h) break;
    seen.add(h.index);
    out.push({ index: h.index, dist: h.distPx ?? 0, label: name(h.gp), height: pos?.[h.index * stride + 2] });
  }
  return out;
}

/** Read and parse the list in a one-shot worker; `signal` stops it. */
export function fetchJunkOffThread(signal: AbortSignal): Promise<JunkRecord[]> {
  return new Promise((resolve, reject) => {
    let worker: Worker;
    try {
      worker = new Worker(new URL('./spaceJunkWorker.ts', import.meta.url), { type: 'module' });
    } catch {
      fetchJunk((url) => fetch(url, { signal })).then(resolve, reject);
      return;
    }
    const abort = () => { worker.terminate(); reject(new DOMException('aborted', 'AbortError')); };
    const end = () => { signal.removeEventListener('abort', abort); worker.terminate(); };
    signal.addEventListener('abort', abort, { once: true });
    worker.onmessage = (ev: MessageEvent<JunkWorkerOutbound>) => {
      end();
      if (ev.data.type === 'rows') resolve(ev.data.rows);
      else reject(new Error(ev.data.message));
    };
    worker.onerror = () => { end(); reject(new Error('the reader failed')); };
    worker.postMessage(null);
  });
}

export interface SpaceJunkOptions {
  /** the registry's camera-height envelope */
  lod: () => LodEnvelope;
  /** pieces drawn this pass, or hidden because the camera is too close */
  onShown: (shown: number, hiddenByHeight: boolean) => void;
  /** the page re-adds registered custom layers after a lost graphics context */
  registry: Map<string, unknown>;
}

export class SpaceJunkLayer {
  private readonly points = new SatLayer({ id: JUNK_LAYER_ID, colorLEO: DEBRIS_RGBA, colorMEO: STAGE_RGBA });
  private readonly halo = new SatLayer({ id: HALO_ID, pointSize: 20, colorLEO: HALO_RGBA, colorMEO: HALO_RGBA });
  private readonly arc = new ArcLayer({ id: ARC_ID });
  private worker: Worker | null = null;
  private recs: JunkRecord[] = [];
  private selected = -1;
  private shown = 0;
  private hiddenByHeight = false;
  private warpTimer: ReturnType<typeof setInterval> | null = null;
  private readonly offs: (() => void)[] = [];

  constructor(private readonly map: MapLibreMap, private readonly opts: SpaceJunkOptions) {
    this.points.setRenderCap(maxFeatures);
    for (const l of [this.arc, this.halo, this.points]) {
      map.addLayer(l);
      opts.registry.set(l.id, l);
    }
    this.offs.push(frameCore().register(() => this.fade(), PRIORITY.SIM, { label: 'space-junk-fade' }));
    this.offs.push(subscribeSimClock(() => this.drive()));
    const onVisible = () => this.drive();
    document.addEventListener('visibilitychange', onVisible);
    this.offs.push(() => document.removeEventListener('visibilitychange', onVisible));
  }

  records(): readonly JunkRecord[] { return this.recs; }
  selectedId(): number | null { return this.recs[this.selected]?.noradId ?? null; }

  /** Put a list on the map (the first one, or a newer one over it). */
  setRecords(recs: JunkRecord[]): void {
    const keep = this.recs[this.selected]?.noradId;
    this.recs = recs;
    // the old pass is indexed by the old list: draw nothing until the new one lands (~0.1 s)
    this.points.updatePositions(new Float32Array(0));
    this.select(keep == null ? -1 : recs.findIndex((r) => r.noradId === keep));
    this.points.setShapeCodes(junkShapes(recs));
    if (!this.worker) {
      this.worker = new Worker(new URL('./satWorker.ts', import.meta.url), { type: 'module' });
      this.worker.onmessage = (ev: MessageEvent<SatWorkerOutbound>) => {
        if (ev.data.type === 'positions') this.onPositions(ev.data);
      };
    }
    this.worker.postMessage({ type: 'init', gp: recs });
    this.drive();
  }

  /** The piece drawn at a screen point, or null. */
  near(p: { x: number; y: number }, r: number, max: number): OwnHit[] {
    return nearInLayer(this.points, this.recs, this.map, p, r, max, (g) => `${g.name ?? "Unnamed"} (${g.noradId})`);
  }

  altMetersOf(index: number): number {
    return this.points.getPositions()?.[index * this.points.getStride() + 2] ?? 0;
  }

  /** Mark one piece and draw its orbit; -1 clears. */
  select(index: number): void {
    this.selected = index;
    const r = this.recs[index];
    const pts = r ? sampleOrbitArc(r, simNow()) : null;
    this.arc.setArcs(pts ? [{ pts, color: ARC_RGBA }] : null);
    this.drawHalo();
  }

  dispose(): void {
    for (const off of this.offs.splice(0)) off();
    this.stopWarp();
    this.worker?.terminate();
    this.worker = null;
    for (const l of [this.points, this.halo, this.arc]) {
      this.opts.registry.delete(l.id);
      // leaving the page removes the map first: it then has no style, and getLayer throws
      if (this.map.style && this.map.getLayer(l.id)) this.map.removeLayer(l.id);
      l.dispose();
    }
  }

  // ── one pass from the worker ──
  private onPositions(m: Extract<SatWorkerOutbound, { type: 'positions' }>): void {
    if (m.total !== this.recs.length) return; // a pass over the list before this one
    const st = getSimClock();
    const live = isRealtime(st);
    const buf = colorByKind(new Float32Array(m.buf), this.recs);
    this.points.updatePositions(buf, m, live ? TICK_SEC : undefined);
    this.points.setTickTime(live
      ? tickAnchorFromEpoch(m.timeMs, Date.now(), performance.now())
      : tickAnchorFromSimEpoch(m.timeMs, simNowMs(st, Date.now()), performance.now(), st.rate));
    this.drawHalo();
    this.shown = Math.min(m.shown, maxFeatures);
    this.opts.onShown(this.shown, this.hiddenByHeight);
  }

  /** The selected piece's own slot of the same pass, glided by the same shader
   *  from the same moment, so the mark cannot drift off the piece. */
  private drawHalo(): void {
    const pos = this.points.getPositions();
    const at = this.selected * SAT_STRIDE;
    const one = pos && this.selected >= 0 ? pos.slice(at, at + SAT_STRIDE) : new Float32Array(0);
    this.halo.updatePositions(one);
    const t = this.points.getTickTime();
    if (one.length && t != null) this.halo.setTickTime(t);
  }

  // ── who runs the clock ──
  private stopWarp(): void {
    if (this.warpTimer != null) clearInterval(this.warpTimer);
    this.warpTimer = null;
  }

  private drive(): void {
    const w = this.worker;
    if (!w) return;
    this.stopWarp();
    const st = getSimClock();
    this.points.setTimeScale(st.rate);
    this.halo.setTimeScale(st.rate);
    if (this.hiddenByHeight || document.hidden) { w.postMessage({ type: 'stop' }); return; }
    if (isRealtime(st)) { w.postMessage({ type: 'start', hz: 1 / TICK_SEC }); return; } // passes at once, then every 2 s
    w.postMessage({ type: 'stop' });
    const tick = () => w.postMessage({ type: 'tick', timeMs: simNow() });
    tick();
    if (st.rate > 0) this.warpTimer = setInterval(tick, 1000 / (st.rate > 1 ? WARP_TICK_HZ : 1));
  }

  private fade(): void {
    const op = lodOpacity(this.opts.lod(), cameraAltitudeKmFromMap(this.map as never));
    if (op === this.points.getGlobalOpacity()) return;
    this.points.setGlobalOpacity(op);
    this.halo.setGlobalOpacity(op);
    const hidden = op <= 0;
    if (hidden === this.hiddenByHeight) return;
    this.hiddenByHeight = hidden;
    this.drive();
    this.opts.onShown(this.shown, hidden);
  }
}
