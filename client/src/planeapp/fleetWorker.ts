import { FleetCore } from "./fleetCore";
import { httpGetFrom } from "./api";
import type { ToWorker } from "./fleet";

const scope = self as unknown as { onmessage: (e: MessageEvent<ToWorker>) => void; postMessage(m: unknown, t?: Transferable[]): void };
let core: FleetCore | null = null, beat: ReturnType<typeof setInterval> | undefined;
scope.onmessage = async ({ data: m }) => {
  if (m.k === "start") {
    core = new FleetCore(httpGetFrom(m.base), m.origin, (f) => (f ? scope.postMessage({ k: "fleet", f }, [f.inst.buffer, f.air.buffer]) : scope.postMessage({ k: "fail" })));
    clearInterval(beat); beat = setInterval(() => core?.tick(), 1000);
    return;
  }
  if (!core) return;
  if (m.k === "view") { core.view = m.view; core.tick(); }
  else if (m.k === "hide") core.hide(m.hex, m.own);
  else if (m.k === "pause") { core.paused = m.on; core.tick(); }
  else {
    try { scope.postMessage({ k: "answer", id: m.id, v: m.k === "row" ? core.row(m.seq, m.kind, m.i) : m.k === "search" ? core.search(m.q, m.max) : await core.everyone() }); }
    catch { scope.postMessage({ k: "answer", id: m.id, v: null }); }
  }
};
