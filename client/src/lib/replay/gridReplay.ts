// GRID DEMAND ON THE TIME MACHINE CLOCK (World Replay, Part B step 2, layer
// 4 of 4). A follower of the replay leader's playhead (the same `clock` the
// ships controller and the GPS / flight restriction followers use).
//
// What it shows: per balancing authority, the EIA-930 demand for the hour
// the playhead falls in and its change from the same hour 24 h earlier, from
// the server's griddemand archive (server/replayGrid.ts). No forecast: the
// archive's first-received day-ahead forecast is a partial sum for
// aggregates, so a strain figure from it would be wrong.
// A PANEL reading, not a map layer: the repo holds no balancing-authority
// outlines, so nothing is drawn at an invented place. Descriptive only — the
// stress index built on these numbers failed validation and is not shown.
//
// Law I: the playhead is polled in the one frameCore loop (STREAM); a read
// is decided there, one at a time, once per playhead hour. Law IV: no map
// state to hold; dispose() unregisters and aborts. Law V: each region's
// line states the age of its hour at the playhead.

import { frameCore, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";

export const GRID_BUCKET_SEC = 3600;
const MIN_FETCH_INTERVAL_MS = 400;
const CACHE_MAX = 96;

export interface GridRegionReading {
  respondent: string;
  label: string;
  status: "ok" | "stale" | "none";
  hour: string | null;
  demand_mwh: number | null;
  demand_24h_earlier_mwh: number | null;
  change_24h_pct: number | null;
  age_sec: number | null;
}

export interface GridAtAnswer {
  kind: "raw";
  layer: "grid";
  predictive: false;
  at: number;
  hour: string;
  status: "ok" | "partial" | "not_recorded";
  regions: GridRegionReading[];
  note: string;
  basis: string;
}

export function asGridAnswer(d: unknown): GridAtAnswer | null {
  if (!d || typeof d !== "object") return null;
  const a = d as Partial<GridAtAnswer>;
  if (a.layer !== "grid" || !Array.isArray(a.regions) || typeof a.at !== "number" || typeof a.status !== "string") return null;
  return a as GridAtAnswer;
}

export function gridUrl(atSec: number): string {
  return `/api/data/replay/grid?at=${Math.floor(atSec / GRID_BUCKET_SEC) * GRID_BUCKET_SEC}`;
}

/** MW per hour as EIA-930 publishes it: thousands as "k" so a phone row fits */
export function fmtMw(mwh: number | null): string {
  if (mwh == null) return "–";
  return mwh >= 10_000 ? `${Math.round(mwh / 1000).toLocaleString("en-US")}k MW` : `${Math.round(mwh).toLocaleString("en-US")} MW`;
}

export function fmtChange(pct: number | null): string {
  if (pct == null) return "no reading 24 h earlier";
  return `${pct > 0 ? "+" : ""}${pct.toFixed(1)}% vs 24 h earlier`;
}

/** one region's line; the age is against the playhead, not the bucket */
export function gridRegionLine(r: GridRegionReading, playheadSec: number, answerAt: number): string {
  if (r.status === "none" || r.demand_mwh == null || !r.hour) return `${r.label}: no reading in the 6 hours before this time`;
  const hourStart = Date.parse(`${r.hour}:00:00Z`) / 1000;
  const age = Math.max(0, playheadSec - (Number.isFinite(hourStart) ? hourStart : answerAt));
  const ageWords = age < 5400 ? `${Math.round(age / 60)} min` : `${(age / 3600).toFixed(1)} h`;
  return `${r.label}: ${fmtMw(r.demand_mwh)}, ${fmtChange(r.change_24h_pct)} · hour ${r.hour.slice(11)} UTC, ${ageWords} before the playhead`;
}

export function gridStatusLine(a: GridAtAnswer | null, loading: boolean): string {
  if (!a) return loading ? "Grid demand: reading the archive…" : "Grid demand: no read yet.";
  if (a.status === "not_recorded") return "Grid demand: the archive holds no reading for this time, so nothing is shown.";
  const ok = a.regions.filter((r) => r.status === "ok").length;
  return `Grid demand (EIA-930), hour ${a.hour.slice(11)} UTC: ${ok} of ${a.regions.length} regions report this hour` +
    (a.status === "partial" ? "; the rest show an earlier hour or nothing" : "") + ". Descriptive, not a stress signal.";
}

export interface GridFollowerState {
  data: GridAtAnswer | null;
  loading: boolean;
  error: string | null;
  playheadSec: number;
}

type FetchLike = (url: string, init?: { signal?: AbortSignal }) => Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>;

export class GridReplayFollower {
  private readonly loop: FrameLoop;
  private readonly clock: () => { value: number; target: number };
  private readonly onState: (s: GridFollowerState) => void;
  private readonly fetchImpl: FetchLike;
  private readonly unregister: Array<() => void> = [];
  private readonly cache = new Map<string, GridAtAnswer>();
  private state: GridFollowerState = { data: null, loading: false, error: null, playheadSec: 0 };
  private ac: AbortController | null = null;
  private fetchedBucket: number | null = null;
  private inFlight = false;
  private lastFetchAt = 0;
  private lastReportAt = 0;
  private disposed = false;

  constructor(opts: {
    clock: () => { value: number; target: number };
    onState: (s: GridFollowerState) => void;
    fetchImpl?: FetchLike;
    loop?: FrameLoop;
  }) {
    this.clock = opts.clock;
    this.onState = opts.onState;
    this.fetchImpl = opts.fetchImpl ?? ((u, i) => fetch(u, i));
    this.loop = opts.loop ?? frameCore();
    this.unregister.push(this.loop.register((_dt, now) => this.streamTick(now), PRIORITY.STREAM, { label: "gridReplay.stream" }));
  }

  private patch(p: Partial<GridFollowerState>): void {
    this.state = { ...this.state, ...p };
    this.onState(this.state);
  }

  /** STREAM: a new playhead hour → (maybe) one abortable read */
  private streamTick(now: number): void {
    if (this.disposed) return;
    const playhead = this.clock().value;
    const bucket = Math.floor(playhead / GRID_BUCKET_SEC) * GRID_BUCKET_SEC;
    if (now - this.lastReportAt > 1000) { this.lastReportAt = now; this.patch({ playheadSec: playhead }); }
    if (bucket === this.fetchedBucket || this.inFlight) return;
    if (now - this.lastFetchAt < MIN_FETCH_INTERVAL_MS) return;
    const url = gridUrl(bucket);
    const hit = this.cache.get(url);
    if (hit) { this.fetchedBucket = bucket; this.patch({ data: hit, error: null }); return; }
    this.lastFetchAt = now;
    this.inFlight = true;
    const ac = new AbortController();
    this.ac = ac;
    this.patch({ loading: true });
    this.fetchImpl(url, { signal: ac.signal })
      .then(async (r) => ({ ok: r.ok, status: r.status, d: await r.json() }))
      .then(({ ok, status, d }) => {
        if (this.disposed || ac.signal.aborted) return;
        this.inFlight = false;
        this.fetchedBucket = bucket;
        const a = ok ? asGridAnswer(d) : null;
        if (!a) {
          const err = (d && typeof d === "object" && "error" in d && typeof (d as { error: unknown }).error === "string")
            ? (d as { error: string }).error : `request failed (${status})`;
          this.patch({ loading: false, error: err, data: null }); // another hour's numbers never stay up
          return;
        }
        this.cache.set(url, a);
        while (this.cache.size > CACHE_MAX) this.cache.delete(this.cache.keys().next().value as string);
        this.patch({ loading: false, error: null, data: a });
      })
      .catch((e: unknown) => {
        if (this.disposed || ac.signal.aborted) return;
        this.inFlight = false;
        this.patch({ loading: false, error: e instanceof Error ? e.message : "network error" });
      });
  }

  getState(): GridFollowerState { return this.state; }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.ac?.abort();
    for (const u of this.unregister.splice(0)) u();
    this.cache.clear();
  }
}
