// sw.ts — the site's service worker: answers map files that never change from
// the visitor's own device. Built by script/build.ts to dist/public/sw.js and
// registered by lib/deviceStore/client.ts. What is kept: deviceStore/rules.ts.
// How it is kept within a limit: deviceStore/store.ts.
//
// It never touches a page, a script or anything under /api/. If anything in it
// fails, the request goes to the network exactly as if it were not there.
import { storeRule } from "./lib/deviceStore/rules";
import { DeviceStore, budgetFor } from "./lib/deviceStore/store";

interface ExtendableEv extends Event { waitUntil(p: Promise<unknown>): void }
interface FetchEv extends ExtendableEv { request: Request; respondWith(r: Promise<Response>): void }
interface MessageEv extends ExtendableEv { data: unknown; ports: readonly MessagePort[] }
interface InstallEv extends ExtendableEv { addRoutes?: (r: unknown[]) => Promise<void> }
interface Scope {
  location: Location;
  caches: CacheStorage;
  navigator: Navigator;
  clients: { claim(): Promise<void> };
  skipWaiting(): Promise<void>;
  addEventListener(t: "install", f: (e: InstallEv) => void): void;
  addEventListener(t: "activate", f: (e: ExtendableEv) => void): void;
  addEventListener(t: "fetch", f: (e: FetchEv) => void): void;
  addEventListener(t: "message", f: (e: MessageEv) => void): void;
}
const sw = self as unknown as Scope;

let store: Promise<DeviceStore> | null = null;
function open(): Promise<DeviceStore> {
  return (store ??= (async () => {
    // unknown quota: budgetFor has a default
    const quota = await Promise.resolve().then(() => sw.navigator.storage.estimate()).then((e) => e.quota, () => undefined);
    return new DeviceStore(sw.caches, budgetFor(quota));
  })());
}

sw.addEventListener("install", (e) => {
  // Pages, scripts and live data skip this worker entirely where the browser
  // can be told so (Chrome 123+): opening the site never waits for it to start.
  if (typeof e.addRoutes === "function") {
    e.waitUntil(e.addRoutes([
      { condition: { requestMode: "navigate" }, source: "network" },
      { condition: { urlPattern: { pathname: "/api/*" } }, source: "network" },
      { condition: { urlPattern: { pathname: "/assets/*" } }, source: "network" },
    ]).catch(() => {}));
  }
  e.waitUntil(sw.skipWaiting());
});
sw.addEventListener("activate", (e) => e.waitUntil(sw.clients.claim()));

async function answer(e: FetchEv, rule: NonNullable<ReturnType<typeof storeRule>>): Promise<Response> {
  let s: DeviceStore | null = null;
  try {
    s = await open();
    if (!rule.refresh) {
      const hit = await s.get(rule.key);
      if (hit) {
        if (hit.promote) e.waitUntil(hit.promote().catch(() => {}));
        return hit.res;
      }
    }
  } catch (err) {
    console.warn("[saved maps] the store failed, the network answers:", err);
  }
  const res = await fetch(e.request);
  const lasting = !rule.confirm || /\bimmutable\b/.test(res.headers.get("cache-control") ?? "");
  if (s && lasting && (res.status === 200 || res.status === 206)) {
    const copy = res.clone(), st = s;
    e.waitUntil(st.put(rule.key, rule.range, copy).catch(() => {}));
  }
  return res;
}

sw.addEventListener("fetch", (e) => {
  const r = e.request;
  const rule = storeRule({ method: r.method, url: r.url, range: r.headers.get("range"), cache: r.cache }, sw.location.origin);
  if (rule) e.respondWith(answer(e, rule));
});

sw.addEventListener("message", (e) => {
  const type = (e.data as { type?: string } | null)?.type;
  const port = e.ports[0];
  if (!port || (type !== "vt-store-stats" && type !== "vt-store-clear")) return;
  e.waitUntil((async () => {
    try {
      const s = await open();
      if (type === "vt-store-clear") await s.clear();
      port.postMessage({ ok: true, stats: await s.stats() });
    } catch (err) {
      port.postMessage({ ok: false, error: String(err) });
    }
  })());
});
