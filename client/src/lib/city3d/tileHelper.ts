// The tile builder's helpers: started with the first tile, a job to the one with the least to do, stopped with the city.
import { doTile, type TileAsk, type TileDone, type TileJob, type TileSaid } from "./tileWorker.ts";

interface Hand { worker: Worker; jobs: Map<number, { done: (d: TileDone) => void; fail: (e: Error) => void }> }
export class TileHelper {
  private hands: Hand[] = [];
  private broken = false;
  private next = 0;
  constructor(private readonly count: number, private readonly start: () => Worker = () => new Worker(new URL("./tileWorker.ts", import.meta.url), { type: "module" })) {}
  /** The tile, built by a helper; by the page itself where helpers cannot start. A tile that is wrong is an error either way. */
  async build(job: TileJob): Promise<TileDone> {
    const h = this.hand(); if (!h) return doTile(job);
    const id = this.next++, bytes = "walls" in job ? job.walls : job.trees;
    try {
      // the bytes are copied, not handed over: a helper that breaks must leave them to the page
      return await new Promise<TileDone>((done, fail) => { h.jobs.set(id, { done, fail }); h.worker.postMessage({ id, job } satisfies TileAsk); });
    } catch (e) { if (!(e instanceof HelperGone) || this.stopped || !bytes.byteLength) throw e; return doTile(job); }
  }
  private stopped = false;
  private hand(): Hand | null {
    if (this.broken || this.stopped) return null;
    if (this.hands.length < this.count && this.hands.every((h) => h.jobs.size > 0)) {
      try {
        const worker = this.start(), h: Hand = { worker, jobs: new Map() };
        worker.onmessage = (e: MessageEvent<TileSaid>) => { const m = e.data, j = h.jobs.get(m.id); h.jobs.delete(m.id); if ("error" in m) j?.fail(new Error(m.error)); else j?.done(m.done); };
        worker.onerror = () => { this.broken = true; this.stop(new HelperGone()); };
        this.hands.push(h);
      } catch { this.broken = true; return null; }
    }
    return this.hands.reduce((a, b) => (b.jobs.size < a.jobs.size ? b : a));
  }
  private stop(why: Error): void { for (const h of this.hands) { h.worker.terminate(); for (const j of h.jobs.values()) j.fail(why); h.jobs.clear(); } this.hands = []; }
  dispose(): void { this.stopped = true; this.stop(new Error("no longer needed")); }
}
class HelperGone extends Error { constructor() { super("tile helper stopped"); } }
