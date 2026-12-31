// worker - reads NOAA's files and works the clouds out, off the page's thread.
// The page asks for the world, a close-up, a block of rain or one spot; the
// newest ask of a kind wins, and a job between two steps looks whether it is
// still wanted. Free when off: the page closes it with the layer.

import { loadAir } from "./air.ts";
import { baseField, nearestStation, stationsOf, type BaseReport, type Station } from "./bases.ts";
import type { FetchLike } from "./bytes.ts";
import { BASE_FROM } from "./column.ts";
import { frameAt, type Frame } from "./geo.ts";
import { noiseTexels } from "./noise.ts";
import { HEIGHTS, buildVolume, echoAt, newestScan, rainField, readSlices, stampMs, type RainField, type Slice } from "./radar.ts";
import { Sky, closeColumn, closePicture, goesFor, loadCloseUp, loadMosaic, lowFace, newestGoes, worldFace, type CloseUp } from "./satellites.ts";

export type Ask =
  /** `again`: the graphics chip lost its pictures, tell them all once more */
  | { type: "world"; atMs: number; n: number; again?: boolean }
  | { type: "close"; atMs: number; frame: Frame; lon: number; lat: number; n: number }
  | { type: "rain"; atMs: number; levels: number; wide: { frame: Frame; w: number; h: number }; near: { frame: Frame; n: number } | null }
  | { type: "bases"; report: BaseReport; nowMs: number }
  | { type: "spot"; id: number; lon: number; lat: number }
  | { type: "source"; prefix: string };

/** what a tap tells: heights in m above the sea */
export interface SpotReading {
  cloud: boolean; topM: number; baseM: number; depth: number; from: number;
  /** where the top comes from: a satellite's own height, one worked out from its temperature, or the model */
  topBy: "goes" | "mosaic" | "model"; satellite: string | null; skyAtMs: number;
  under: boolean;
  rain: { dbz: number; topKm: number; atMs: number } | null;
  airport: { id: string; km: number; baseFt: number | null; cover: string | null; atMs: number } | null;
  groundM: number;
}
export type Told =
  | { type: "noise"; dots: Uint8Array }
  | { type: "face"; which: "world" | "low"; face: number; n: number; dots: Uint8Array }
  | { type: "world"; skyMs: number; modelMs: number; runMs: number; done: boolean }
  | { type: "close"; frame: Frame; dots: Uint8Array; sure: Uint8Array; name: string | null; atMs: number | null }
  /** nothing sharper than the world's picture exists there */
  | { type: "noClose"; frame: Frame }
  | { type: "rain"; which: "rain" | "rainNear"; frame: Frame; block: Uint8Array; atMs: number; levels: number; done: boolean }
  | { type: "spot"; id: number; reading: SpotReading | null }
  | { type: "failed"; what: "world" | "close" | "rain"; why: string };

export interface Scope { onmessage: ((e: MessageEvent<Ask>) => void) | null; postMessage(m: Told, t: Transferable[]): void }
const soon = (): Promise<void> => new Promise((r) => setTimeout(r, 0));

export class CloudDesk {
  private sky: Sky | null = null;
  private closeUp: CloseUp | null = null;
  private goes: { key: string; files: NonNullable<Awaited<ReturnType<typeof newestGoes>>> } | null = null;
  private stations: Station[] = [];
  private slices = new Map<number, Slice>();
  private stamp = "";
  private falls: RainField | null = null;
  private turn = { world: 0, close: 0, rain: 0 };
  private lastClose: Extract<Ask, { type: "close" }> | null = null;
  private prefix = "";
  private readonly tell: (m: Told, t?: Transferable[]) => void;
  private readonly net: FetchLike;
  constructor(tell: (m: Told, t?: Transferable[]) => void, net: FetchLike = (u, i) => fetch(u, i)) { this.tell = tell; this.net = net; }

  private get: FetchLike = (u, i) => this.net(this.prefix ? this.prefix + u.replace(/^https:\/\//, "") : u, i);

  async hear(m: Ask): Promise<void> {
    switch (m.type) {
      case "source": this.prefix = m.prefix; return;
      case "world": return this.guard("world", () => this.world(m));
      case "close": this.lastClose = m; return this.guard("close", () => this.close(m));
      case "rain": return this.guard("rain", () => this.rain(m));
      case "bases": this.stations = stationsOf(m.report, m.nowMs); if (this.lastClose && this.sky) return this.guard("close", () => this.close(this.lastClose!)); return;
      case "spot": this.tell({ type: "spot", id: m.id, reading: this.spot(m.lon, m.lat) });
    }
  }
  private async guard(what: "world" | "close" | "rain", job: () => Promise<void>): Promise<void> {
    try { await job(); } catch (e) { this.tell({ type: "failed", what, why: e instanceof Error ? e.message : String(e) }); }
  }

  private async world(m: Extract<Ask, { type: "world" }>): Promise<void> {
    const turn = ++this.turn.world, first = !this.sky;
    if (first || m.again) { const dots = noiseTexels(); this.tell({ type: "noise", dots }, [dots.buffer]); }
    const old = this.sky, [air, mosaic] = await Promise.all([loadAir(m.atMs, this.get, Date.now(), old?.air), loadMosaic(m.atMs, this.get, m.n <= 512 ? 2 : 1, old?.mosaic)]);
    if (turn !== this.turn.world) return;
    if (old && !air && mosaic === old.mosaic && !m.again) { this.tell({ type: "world", skyMs: mosaic.atMs, modelMs: old.air.validMs, runMs: old.air.runMs, done: true }); return; }
    const sky = new Sky(air ?? old!, mosaic), said = { type: "world" as const, skyMs: mosaic.atMs, modelMs: sky.air.validMs, runMs: sky.air.runMs };
    this.sky = sky;
    // a rough world in half a second, then the fine one; an update brings only the fine one
    for (const n of first && m.n > 256 ? [m.n / (m.n > 512 ? 3 : 2), m.n] : [m.n]) {
      for (let face = 0; face < 6; face++) {
        const dots = worldFace(sky, face, n), low = lowFace(sky, face, 64);
        this.tell({ type: "face", which: "low", face, n: 64, dots: low }, [low.buffer]);
        this.tell({ type: "face", which: "world", face, n, dots }, [dots.buffer]);
        await soon();
        if (turn !== this.turn.world) return;
      }
      this.tell({ ...said, done: n === m.n });
      // where someone is looking comes before the rest of the world
      if (n !== m.n && this.lastClose) { await this.guard("close", () => this.close(this.lastClose!)); if (turn !== this.turn.world) return; }
    }
  }

  private async close(m: Extract<Ask, { type: "close" }>): Promise<void> {
    const turn = ++this.turn.close, sky = this.sky;
    if (!sky) return; // asked again when the world is there
    const sat = goesFor(m.lon, m.lat);
    let up: CloseUp | null = null, why = "";
    if (sat) try {
      const slot = `${sat.name},${Math.floor(m.atMs / 600_000)}`;
      if (this.goes?.key !== slot) { const files = await newestGoes(sat, m.atMs, this.get); if (files) this.goes = { key: slot, files }; else if (this.goes?.files.height.name !== sat.name) this.goes = null; }
      if (turn !== this.turn.close) return;
      if (this.goes) up = await loadCloseUp(this.goes.files, m.frame, m.n, this.get);
    } catch (e) { why = e instanceof Error ? e.message : String(e); } // the world's own picture still serves, with airports' bases
    if (turn !== this.turn.close || !this.sky) return;
    if (!up && !this.stations.length && !why) { this.closeUp = null; this.tell({ type: "noClose", frame: m.frame }); return; }
    this.closeUp = up;
    this.picture(m, up);
    if (why) this.tell({ type: "failed", what: "close", why });
  }

  private picture(m: { frame: Frame; n: number }, up: CloseUp | null): void {
    const { dots, sure } = closePicture(this.sky!, up, this.stations.length ? baseField(this.stations) : null, m.frame, m.n, this.falls);
    this.tell({ type: "close", frame: m.frame, dots, sure, name: up?.name ?? null, atMs: up?.atMs ?? null }, [dots.buffer, sure.buffer]);
  }

  private async rain(m: Extract<Ask, { type: "rain" }>): Promise<void> {
    const turn = ++this.turn.rain, stamp = await newestScan(m.atMs, this.get);
    if (turn !== this.turn.rain) return;
    const fresh = stamp !== this.stamp, have = fresh ? new Map<number, Slice>() : this.slices;
    const want = [...HEIGHTS.first, ...HEIGHTS.more].slice(0, m.levels).filter((k) => !have.has(k));
    const show = async (done: boolean): Promise<void> => {
      const all = [...have.values()], atMs = stampMs(stamp);
      if (m.near) { const b = buildVolume(all, m.near.frame, m.near.n, m.near.n); this.tell({ type: "rain", which: "rainNear", frame: m.near.frame, block: b, atMs, levels: all.length, done }, [b.buffer]); await soon(); if (turn !== this.turn.rain) return; }
      const b = buildVolume(all, m.wide.frame, m.wide.w, m.wide.h);
      this.tell({ type: "rain", which: "rain", frame: m.wide.frame, block: b, atMs, levels: all.length, done }, [b.buffer]);
    };
    const keep = (): void => { this.slices = have; this.stamp = stamp; if (fresh) this.falls = rainField([...have.values()]); };
    const first = want.filter((k) => (HEIGHTS.first as readonly number[]).includes(k)), rest = want.filter((k) => !first.includes(k));
    for (const part of [first, rest]) {
      if (!part.length) continue;
      try { for (const s of await readSlices(part, stamp, this.get)) have.set(s.km, s); } catch (e) { if (part === first || !have.size) throw e; } // the finer heights missing leaves the coarse ones
      if (turn !== this.turn.rain) return;
      // an update with fewer heights than what is on screen waits for all of them
      if (part === rest || !rest.length || !this.slices.size) { keep(); await show(part === rest || !rest.length); }
      if (turn !== this.turn.rain) return;
    }
    if (!want.length) await show(true);
    // a new scan says where a storm's top hangs over dry air: the close-up is drawn again with it, nothing is fetched
    if (fresh && this.closeUp && this.sky && turn === this.turn.rain) this.picture(this.closeUp, this.closeUp);
  }

  private spot(lon: number, lat: number): SpotReading | null {
    const sky = this.sky;
    if (!sky) return null;
    const c = closeColumn(sky, this.closeUp, this.stations.length ? baseField(this.stations) : null, lon, lat, this.falls), e = echoAt([...this.slices.values()], lon, lat), a = nearestStation(this.stations, lon, lat);
    const by = c.modelled ? "model" : this.closeUp && goesFor(lon, lat)?.name === this.closeUp.name ? "goes" : "mosaic";
    return {
      cloud: c.look > 0.02, topM: c.topM, baseM: c.baseM, depth: c.depth, from: c.look > 0.02 ? c.from : BASE_FROM.none, under: c.under > 0.15,
      topBy: by, satellite: by === "goes" ? this.closeUp!.name : null, skyAtMs: by === "goes" ? this.closeUp!.atMs : by === "model" ? sky.air.validMs : sky.mosaic.atMs,
      rain: e && this.stamp ? { ...e, atMs: stampMs(this.stamp) } : null,
      airport: a ? { id: a.station.id, km: a.km, baseFt: a.station.baseFt, cover: a.station.cover, atMs: a.station.atMs } : null,
      groundM: sky.under(lon, lat).ground,
    };
  }
}

/** the square of air over the United States that the wide rain block covers */
export const RAIN_WIDE = frameAt(-96, 38.2, 2950, 1660);

export function install(scope: Scope): void {
  const desk = new CloudDesk((m, t) => scope.postMessage(m, t ?? []));
  scope.onmessage = (e) => { void desk.hear(e.data); };
}
// a dedicated worker has no `window`; tests import this file without installing it
if (typeof (globalThis as { WorkerGlobalScope?: unknown }).WorkerGlobalScope !== "undefined") install(globalThis as unknown as Scope);
