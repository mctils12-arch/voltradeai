import "maplibre-gl/dist/maplibre-gl.css";
import "./style.css";
import { surfacePixelRatio } from "@/lib/deviceTier";
import { httpGet, httpSave } from "./api";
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
  const quality = new Quality((r) => app?.view.map.setPixelRatio(Math.min(surfacePixelRatio(), r)), store);
  let open; try { open = JSON.parse(sessionStorage.getItem(REOPEN) || "null") ?? undefined; sessionStorage.removeItem(REOPEN); } catch (e) { console.warn("planes: can't tell which plane was open", e); }
  app = startApp(root, (el, now) => createMap(el, { ratio: quality.ratio, base: location.origin, now }), httpGet, makeFleet, { open, history: window.history, save: httpSave, frame: (t, moving) => quality.frame(t, moving) });
  Object.assign(window, { __planes: app }); // a handle for checks, like the site's __vtMap
  watchForUpdate(() => {
    const p = app!.plane;
    try { if (p) sessionStorage.setItem(REOPEN, JSON.stringify({ hex: p.hex, reg: p.reg, callsign: p.callsign, type: p.type })); } catch (e) { console.warn("planes: can't keep the open plane", e); }
    location.reload();
  });
} catch (e) {
  console.error(e);
  root.innerHTML = `<div id="nogl"><div>The 3D map couldn't start on this phone.<br><br>Update Chrome and Android System WebView in the Play Store, then open the app again.</div></div>`;
}
Object.assign(window, { __ready: true });
