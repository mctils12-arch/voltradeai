// PUBLIC LOOK-UP GATE (2026-12-27). The symbol look-up routes (analyze, insights,
// research, ETF, planner, tax) are open to every visitor and each call starts a
// whole Python interpreter (100-250 MB). bot.ts runs its own Python one at a time
// for that reason; these routes had no bound at all. One gate for all of them:
//   * at most `maxRunning` interpreters at once, the rest wait in a short line;
//   * two visitors asking for the same symbol at the same moment share one run;
//   * a finished answer is reused for a short while (the caller picks how long);
//   * a full line, or a wait past `maxWaitMs`, is a PublicPythonBusy, which the
//     route answers as 429 with a plain sentence.
// The bot's own Python lanes (bot.ts execPythonSerialized, pyJobQueue.ts) are
// not touched and never wait here.

export class PublicPythonBusy extends Error {
  constructor() {
    super("The look-up service is busy right now. Please try again in a minute.");
    this.name = "PublicPythonBusy";
  }
}

export interface PublicPythonOptions {
  maxRunning?: number;
  maxQueued?: number;
  maxWaitMs?: number;
  maxCached?: number;
  now?: () => number;
}

interface Waiter { start: () => void; giveUp: (e: Error) => void; timer: ReturnType<typeof setTimeout> }

export class PublicPythonGate {
  private running = 0;
  private readonly line: Waiter[] = [];
  private readonly inFlight = new Map<string, Promise<unknown>>();
  private readonly cache = new Map<string, { at: number; ttlMs: number; value: unknown }>();
  private readonly maxRunning: number;
  private readonly maxQueued: number;
  private readonly maxWaitMs: number;
  private readonly maxCached: number;
  private readonly now: () => number;

  constructor(o: PublicPythonOptions = {}) {
    this.maxRunning = o.maxRunning ?? 4; // one opened symbol asks for four panels at once
    this.maxQueued = o.maxQueued ?? 12;
    this.maxWaitMs = o.maxWaitMs ?? 45_000;
    this.maxCached = o.maxCached ?? 40;
    this.now = o.now ?? Date.now;
  }

  /** Run `job` under the gate. `key` null = never shared or reused (a posted form). */
  run<T>(key: string | null, job: () => Promise<T>, ttlMs = 0): Promise<T> {
    if (key === null) return this.gated(job);
    const hit = this.cache.get(key);
    if (hit && this.now() - hit.at < hit.ttlMs) return Promise.resolve(hit.value as T);
    if (hit) this.cache.delete(key);
    const shared = this.inFlight.get(key);
    if (shared) return shared as Promise<T>;
    const p = this.gated(job).then(
      (value) => { this.inFlight.delete(key); if (ttlMs > 0) this.keep(key, value, ttlMs); return value; },
      (err) => { this.inFlight.delete(key); throw err; }, // a failure is never kept
    );
    this.inFlight.set(key, p);
    return p;
  }

  stats() { return { running: this.running, queued: this.line.length, cached: this.cache.size }; }

  private keep(key: string, value: unknown, ttlMs: number) {
    this.cache.set(key, { at: this.now(), ttlMs, value });
    while (this.cache.size > this.maxCached) this.cache.delete(this.cache.keys().next().value as string);
  }

  private async gated<T>(job: () => Promise<T>): Promise<T> {
    await this.enter();
    try { return await job(); }
    finally {
      this.running--;
      const next = this.line.shift();
      if (next) { clearTimeout(next.timer); this.running++; next.start(); }
    }
  }

  private enter(): Promise<void> {
    if (this.running < this.maxRunning) { this.running++; return Promise.resolve(); }
    if (this.line.length >= this.maxQueued) return Promise.reject(new PublicPythonBusy());
    return new Promise<void>((resolve, reject) => {
      const w: Waiter = {
        start: resolve,
        giveUp: reject,
        timer: setTimeout(() => {
          const i = this.line.indexOf(w);
          if (i >= 0) { this.line.splice(i, 1); w.giveUp(new PublicPythonBusy()); }
        }, this.maxWaitMs),
      };
      this.line.push(w);
    });
  }
}

export const publicPython = new PublicPythonGate();
