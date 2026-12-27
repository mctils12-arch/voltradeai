import "maplibre-gl/dist/maplibre-gl.css";
import "./style.css";
import { httpGet } from "./api";
import { localFleet, workerFleet, type FleetLink, type FleetOut } from "./fleet";
import FleetWorker from "./fleetWorker?worker&inline";
import { createMap } from "./map";
import { Quality } from "./quality";
import { startApp } from "./ui";
import { watchForUpdate } from "./update";

const root = document.getElementById("app")!;
const store = (() => { try { return window.localStorage; } catch { return null; } })();
const REOPEN = "plane-reopen";
const makeFleet = (out: FleetOut): FleetLink => { try { return workerFleet(() => new FleetWorker(), location.origin, out); } catch { return localFleet(httpGet, out); } };
try {
  let app: ReturnType<typeof startApp> | null = null;
  const quality = new Quality((r) => app?.view.map.setPixelRatio(Math.min(window.devicePixelRatio || 1, r)), store);
  let open; try { open = JSON.parse(sessionStorage.getItem(REOPEN) || "null") ?? undefined; sessionStorage.removeItem(REOPEN); } catch { /* storage off */ }
  app = startApp(root, (el, now) => createMap(el, { ratio: quality.ratio, base: location.origin, now }), httpGet, makeFleet, { open, frame: (t, moving) => quality.frame(t, moving) });
  (window as any).__planes = app; // a handle for checks, like the site's __vtMap
  watchForUpdate(() => {
    const p = app!.plane;
    try { if (p) sessionStorage.setItem(REOPEN, JSON.stringify({ hex: p.hex, reg: p.reg, callsign: p.callsign, type: p.type })); } catch { /* storage off */ }
    location.reload();
  });
} catch (e) {
  console.error(e);
  root.innerHTML = `<div id="nogl"><div>The 3D map couldn't start on this phone.<br><br>Update Chrome and Android System WebView in the Play Store, then open the app again.</div></div>`;
}
(window as any).__ready = true;
