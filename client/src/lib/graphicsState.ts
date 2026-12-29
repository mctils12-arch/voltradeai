// Can this browser draw in 3D right now, and if not, what brings it back?
//
// After a few graphics failures Chrome switches 3D off for EVERY site until it is closed and opened again (seen on the
// owner's PC, Dec 28 2026: vendor "Disabled" on every page). A reload can't help there, and the map used to tell people to
// reload. After a single failure it only holds back the site that had it, and lets it draw again a little later.
//
// Hermetic. `npx tsx --test client/src/lib/graphicsState.test.ts`.

/** ok: 3D works. off: off for the whole browser. held: held back for this site, or no reason given. */
export type Graphics = "ok" | "off" | "held";

/** The browser's own reason, as Chrome words it, to a state. */
export function graphicsFrom(hasContext: boolean, reason: string): Graphics {
  if (hasContext) return "ok";
  return /GL_(VENDOR|RENDERER)\s*=\s*Disabled|VENDOR\s*=\s*0xffff|3D APIs are disabled|disabled by (policy|the user)|not supported/i.test(reason) ? "off" : "held";
}

type Canvas = Pick<HTMLCanvasElement, "getContext" | "addEventListener">;
/** Asks the browser for one tiny drawing surface and gives it straight back. */
export function graphicsNow(make: () => Canvas = () => document.createElement("canvas")): Graphics {
  let reason = "";
  try {
    const c = make();
    c.addEventListener("webglcontextcreationerror", (e) => { reason = String((e as WebGLContextEvent).statusMessage ?? ""); });
    const gl = (c.getContext("webgl2") ?? c.getContext("webgl")) as WebGLRenderingContext | null;
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
    return graphicsFrom(!!gl, reason);
  } catch { return "held"; }
}

export interface GraphicsWords { title: string; text: string; more?: string; reload: boolean }
/** What to tell the reader. `reload`: a reload can bring the map back. */
export function graphicsWords(g: Graphics): GraphicsWords {
  if (g === "off") return {
    title: "Close and reopen your browser",
    text: "It has switched off 3D graphics for every site, so the map can't draw. Close all of its windows, then open it again. Reloading this page won't help.",
    more: "Still off after that? Restart the device, or turn on graphics acceleration in the browser's System settings.",
    reload: false,
  };
  if (g === "held") return {
    title: "The map is waiting for 3D graphics",
    text: "The browser stopped them for this site after a graphics failure. The map comes back here by itself as soon as they return.",
    more: "Nothing after five minutes? Close all browser windows and open it again.",
    reload: true,
  };
  return { title: "The map stopped", text: "The graphics of this device restarted. Reload to draw the map again; your layers and view are kept.", reload: true };
}

// ── a run of failures ──────────────────────────────────────────────────────
// Chrome forgives one graphics failure every five minutes (kForgiveGpuCrashMinutes in its gpu_process_host.cc) and gives up
// on 3D when a few come faster than that. The map drew everything again after each one, 3D ground, sky and all, and so
// could bring on the next. After the second in ten minutes it goes easy.
const LOSSES = "vt-gl-losses", RUN_MS = 10 * 60_000;
type Store = Pick<Storage, "getItem" | "setItem">;
function lossesIn(store: Store | null, now: number): number[] {
  try { const a = JSON.parse(store?.getItem(LOSSES) ?? "[]"); return Array.isArray(a) ? a.filter((t) => typeof t === "number" && t <= now && now - t < RUN_MS) : []; }
  catch { return []; }
}
export function noteLoss(store: Store | null, now: number): void {
  try { store?.setItem(LOSSES, JSON.stringify([...lossesIn(store, now), now])); } catch (e) { console.warn("[graphics] the failure could not be noted:", e); }
}
/** Twice in ten minutes: no sky, no 3D ground until it has been quiet. */
export const isStrained = (store: Store | null, now: number): boolean => lossesIn(store, now).length >= 2;
