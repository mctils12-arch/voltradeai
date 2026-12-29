// The page's end of the fleet: hands the view to the worker, takes back packed
// planes, and asks it for single rows and searches.
import type { AdaptedAircraft } from "@/lib/air/globalFeed";
import { FleetCore, type FleetFrame, type FleetView } from "./fleetCore";
import type { Fetcher } from "./api";

export type ToWorker =
  | { k: "start"; base: string; origin: number } | { k: "view"; view: FleetView } | { k: "hide"; hex: string | null; own: string[] } | { k: "pause"; on: boolean }
  | { k: "row"; id: number; seq: number; kind: "fleet" | "air"; i: number } | { k: "search"; id: number; q: string; max?: number } | { k: "everyone"; id: number };

export interface FleetLink {
  origin: number;
  view(v: FleetView): void; hide(hex: string | null, own?: string[]): void; pause(on: boolean): void;
  row(seq: number, kind: "fleet" | "air", i: number): Promise<AdaptedAircraft | null>;
  search(q: string, max?: number): Promise<AdaptedAircraft[]>;
  everyone(): Promise<number | null>;
  stop(): void;
}
export type FleetOut = (f: FleetFrame | null) => void;

/** the fleet in its own thread */
export function workerFleet(make: () => Worker, base: string, out: FleetOut): FleetLink {
  const w = make(), origin = Date.now(), waiting = new Map<number, (v: unknown) => void>();
  let id = 0;
  w.onmessage = ({ data: m }) => {
    if (m.k === "fleet") out(m.f); else if (m.k === "fail") out(null);
    else { waiting.get(m.id)?.(m.v); waiting.delete(m.id); }
  };
  const send = (m: ToWorker) => w.postMessage(m);
  const ask = <T,>(m: (id: number) => ToWorker) => new Promise<T>((ok) => { waiting.set(++id, ok as (v: unknown) => void); send(m(id)); });
  send({ k: "start", base, origin });
  return {
    origin, view: (view) => send({ k: "view", view }), hide: (hex, own = []) => send({ k: "hide", hex, own }), pause: (on) => send({ k: "pause", on }),
    row: (seq, kind, i) => ask((n) => ({ k: "row", id: n, seq, kind, i })),
    search: async (q, max) => (await ask<AdaptedAircraft[] | null>((n) => ({ k: "search", id: n, q, max }))) ?? [],
    everyone: () => ask((n) => ({ k: "everyone", id: n })), stop: () => w.terminate(),
  };
}
/** the same thing on this thread: tests, and phones that refuse a worker */
export function localFleet(get: Fetcher, out: FleetOut): FleetLink {
  const origin = Date.now(), core = new FleetCore(get, origin, out), t = setInterval(() => core.tick(), 1000);
  return {
    origin, view: (v) => { core.view = v; core.tick(); }, hide: (h, own) => core.hide(h, own), pause: (on) => { core.paused = on; core.tick(); },
    row: async (s, k, i) => core.row(s, k, i), search: async (q, max) => core.search(q, max), everyone: () => core.everyone().catch(() => null), stop: () => clearInterval(t),
  };
}
