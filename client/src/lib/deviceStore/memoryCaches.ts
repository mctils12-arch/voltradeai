// memoryCaches.ts — an in-memory stand-in for the browser's Cache Storage, for
// the tests and the measurement script. It keeps the one rule that shapes the
// store: a partial (206) answer cannot be stored.
import type { CacheLike, CachesLike } from "./store";

export class MemoryCaches implements CachesLike {
  private boxes = new Map<string, Map<string, { body: ArrayBuffer; headers: [string, string][]; status: number }>>();
  full = false;
  async open(name: string): Promise<CacheLike> {
    let box = this.boxes.get(name);
    if (!box) this.boxes.set(name, (box = new Map()));
    const b = box;
    return {
      match: async (key) => { const e = b.get(key); return e ? new Response(e.body.slice(0), { status: e.status, headers: e.headers }) : undefined; },
      put: async (key, res) => {
        if (res.status === 206) throw new TypeError("a partial answer cannot be stored");
        const body = await res.arrayBuffer();
        if (this.full) throw new DOMException("full", "QuotaExceededError");
        b.set(key, { body, headers: [...res.headers.entries()], status: res.status });
      },
    };
  }
  async delete(name: string) { return this.boxes.delete(name); }
  async keys() { return [...this.boxes.keys()]; }
  bytes() { let n = 0; for (const b of this.boxes.values()) for (const e of b.values()) n += e.body.byteLength; return n; }
}
