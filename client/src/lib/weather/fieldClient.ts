// fieldClient — the page's side of fieldWorker: numbered requests, one worker.

import type { Clearing, FlowTile, Lattice } from "./field.ts";
import type { PointReading, TileKind } from "./fieldEngine.ts";
import type { GfsStep } from "./gfs.ts";
import type { WorkerReply, WorkerRequest } from "./fieldWorker.ts";

export interface WorkerLike {
  postMessage(m: WorkerRequest): void;
  terminate(): void;
  onmessage: ((e: MessageEvent<WorkerReply>) => void) | null;
  onerror: ((e: ErrorEvent) => void) | null;
}

type Ok = Extract<WorkerReply, { ok: true }>;
type Ask = WorkerRequest extends infer T ? (T extends { id: number } ? Omit<T, "id"> : never) : never;

export class FieldClient {
  private seq = 0;
  private readonly waiting = new Map<number, { resolve: (r: Ok) => void; reject: (e: Error) => void }>();
  private loads: Promise<unknown> = Promise.resolve();
  private closed = false;
  /** the hour and run on screen, shared by both layers */
  step: GfsStep | null = null;
  private host: string | null = null;

  constructor(private readonly worker: WorkerLike) {
    worker.onmessage = (e) => {
      const r = e.data, w = this.waiting.get(r.id);
      if (!w) return;
      this.waiting.delete(r.id);
      if (r.ok) w.resolve(r); else w.reject(new Error(r.error));
    };
    worker.onerror = (e) => {
      const err = new Error(e.message || "weather worker failed");
      this.waiting.forEach((w) => w.reject(err));
      this.waiting.clear();
    };
  }

  private ask(m: Ask): Promise<Ok> {
    if (this.closed) return Promise.reject(new Error("weather layer is off"));
    const id = ++this.seq;
    return new Promise((resolve, reject) => {
      this.waiting.set(id, { resolve, reject });
      this.worker.postMessage({ ...m, id } as WorkerRequest);
    });
  }

  /** One load at a time, so the second layer joins the first one's hour and run. */
  load(kind: TileKind, nowMs: number): Promise<GfsStep> {
    const run = this.loads.then(async () => {
      const validMs = Math.round(nowMs / 3_600_000) * 3_600_000;
      const same = this.step?.validMs === validMs;
      const r = await this.ask({ type: "load", kind, nowMs, step: same ? this.step : null, host: same ? this.host : null });
      this.step = r.step!;
      this.host = r.host!;
      return this.step;
    });
    this.loads = run.catch(() => undefined); // a failed load must not block the next one; the caller has the error
    return run;
  }

  drop(kind: TileKind): void {
    // switching the last layer off closes the worker before it can answer; there is nothing left to free then
    if (!this.closed) this.ask({ type: "drop", kind }).catch((e) => { if (!this.closed) console.warn("[weather] drop:", e); });
  }
  async tile(kind: TileKind, z: number, x: number, y: number, size: number): Promise<ImageBitmap | null> {
    return (await this.ask({ type: "tile", kind, z, x, y, size })).image ?? null;
  }
  async flow(z: number, x: number, y: number, perSide: number, clear: Clearing[]): Promise<FlowTile | null> {
    return (await this.ask({ type: "flow", z, x, y, perSide, clear })).flow ?? null;
  }
  async labels(lattice: Lattice): Promise<PointReading[]> { return (await this.ask({ type: "labels", lattice })).points ?? []; }
  async point(lon: number, lat: number): Promise<PointReading> { return (await this.ask({ type: "point", lon, lat })).point!; }

  close(): void {
    this.closed = true;
    this.worker.terminate();
    const err = new Error("weather layer is off");
    this.waiting.forEach((w) => w.reject(err));
    this.waiting.clear();
  }
}
