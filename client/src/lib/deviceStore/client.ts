// deviceStore/client.ts — the page's side of the on-device map store: start
// it, ask how much it holds, empty it, turn it off (Map settings > Saved maps).
import type { StoreStats } from "./store";

const PREF_KEY = "vt-device-store";
/** Starts OFF: the visitor turns it on in Map settings. The worker's logic is
 *  tested against a real server (client/src/sw.test.ts), but the build machine
 *  has no browser, so it is switched on for everyone only after it has been
 *  watched on a real phone and a real Windows computer. Then this is one word. */
export const DEVICE_STORE_DEFAULT_ON: boolean = false;

export function deviceStoreSupported(): boolean {
  return typeof navigator !== "undefined" && "serviceWorker" in navigator && typeof caches !== "undefined"
    && typeof window !== "undefined" && window.isSecureContext;
}

export function deviceStoreEnabled(): boolean {
  try {
    const p = localStorage.getItem(PREF_KEY);
    return p === null ? DEVICE_STORE_DEFAULT_ON : p === "on";
  } catch { return false; } // no storage allowed here: keep nothing
}

/** Called once from main.tsx. Waits for the page to finish loading: the store
 *  must never compete with the first map. */
export function startDeviceStore(): void {
  if (!import.meta.env.PROD || !deviceStoreSupported() || !deviceStoreEnabled()) return;
  const go = () => { void register(); };
  if (document.readyState === "complete") setTimeout(go, 0);
  else window.addEventListener("load", go, { once: true });
}

async function register(): Promise<boolean> {
  try { await navigator.serviceWorker.register("/sw.js", { updateViaCache: "none" }); return true; }
  catch { return false; } // blocked by the browser's settings: the map works as before
}

async function ask(type: "vt-store-stats" | "vt-store-clear"): Promise<StoreStats | null> {
  if (!deviceStoreSupported()) return null;
  const reg = await navigator.serviceWorker.getRegistration("/").catch(() => undefined);
  const worker = reg?.active;
  if (!worker) return null;
  return new Promise((resolve) => {
    const ch = new MessageChannel();
    const t = setTimeout(() => resolve(null), 4000);
    ch.port1.onmessage = (e: MessageEvent<{ ok: boolean; stats?: StoreStats }>) => {
      clearTimeout(t);
      resolve(e.data.ok && e.data.stats ? e.data.stats : null);
    };
    worker.postMessage({ type }, [ch.port2]);
  });
}

export const deviceStoreStats = () => ask("vt-store-stats");
export const clearDeviceStore = () => ask("vt-store-clear");

/** Off also deletes what was kept and removes the worker. */
export async function setDeviceStoreEnabled(on: boolean): Promise<void> {
  try { localStorage.setItem(PREF_KEY, on ? "on" : "off"); }
  catch (err) { console.warn("[saved maps] choice not saved, it applies to this visit:", err); }
  if (!deviceStoreSupported()) return;
  if (on) { await register(); return; }
  await clearDeviceStore();
  const reg = await navigator.serviceWorker.getRegistration("/").catch(() => undefined);
  await reg?.unregister().catch(() => false);
}

/** "0 MB", "3.4 MB", "212 MB" */
export function fmtStoreMB(bytes: number): string {
  const mb = bytes / (1024 * 1024);
  return `${mb < 0.05 ? "0" : mb < 10 ? mb.toFixed(1) : Math.round(mb)} MB`;
}
