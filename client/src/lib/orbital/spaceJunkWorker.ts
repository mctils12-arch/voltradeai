// One-shot worker: read and parse the space junk orbits off the main thread
// (1.9 MB of CSV, about 12,500 rows), the same shape as ./gpWorker.

import { fetchJunk, type JunkRecord } from './spaceJunk.js';

export type JunkWorkerOutbound =
  | { type: 'rows'; rows: JunkRecord[] }
  | { type: 'error'; message: string };

interface DedicatedScopeLike {
  postMessage(message: JunkWorkerOutbound): void;
  onmessage: (() => void) | null;
}

const g = globalThis as unknown as { DedicatedWorkerGlobalScope?: new () => unknown; self?: unknown };
if (typeof g.DedicatedWorkerGlobalScope === 'function' && g.self instanceof g.DedicatedWorkerGlobalScope) {
  const scope = g.self as DedicatedScopeLike;
  scope.onmessage = () => {
    fetchJunk((url) => fetch(url)).then(
      (rows) => scope.postMessage({ type: 'rows', rows }),
      (e) => scope.postMessage({ type: 'error', message: e instanceof Error ? e.message : 'read failed' }),
    );
  };
}
