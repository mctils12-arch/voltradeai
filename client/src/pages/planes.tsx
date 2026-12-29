// THE PLANE PAGE, /planeapp/ (owner 2026-12-28: "It should look like my website
// but for mobile and show the renders of the planes it shouldn't be something
// new"). The map, the search, the layers button, the 3D planes and the card are
// the site's own page (./datamap), with only what goes with planes
// (lib/planesPage.ts). Around it stands the site's phone bar with this page's
// three places: Map, Fleet, Schedule. The two lists open over the map, and a tap
// in them opens the site's card. On a computer the bar is a strip at the top
// and the lists a column at the left (planes.css).
import { useEffect, useMemo, useRef, useState } from "react";
import { CalendarDays, ChevronLeft, Globe, Plane } from "lucide-react";
import type { Map as MlMap } from "maplibre-gl";
import DataMapPage from "./datamap";
import { PLANES_PATH, type PlanesHost, type PlanesMapApi } from "@/lib/planesPage";
import { httpGet, httpSave } from "@/planeapp/api";
import { addAirportNames } from "@/planeapp/airportNames";
import { backSteps } from "@/planeapp/back";
import { SCREENS, startScreens, type Tab } from "@/planeapp/screens";
import "@/planeapp/planes.css";

const TABS: readonly { id: Tab; label: string; icon: JSX.Element }[] = [
  { id: "map", label: "Map", icon: <Globe size={20} /> },
  { id: "fleet", label: "Fleet", icon: <Plane size={20} /> },
  { id: "schedule", label: "Schedule", icon: <CalendarDays size={20} /> },
];
/** a choice kept on this device; without storage it starts anew each time */
const kept = (key: string): string | null => { try { return localStorage.getItem(key); } catch { return null; } };
const keep = (key: string, v: string): void => { try { localStorage.setItem(key, v); } catch (e) { console.warn("planes: nothing can be kept on this device", e); } };
/** wide enough for the list to stay open beside a picked plane; on a smaller window it makes room for the card */
const isWide = () => window.innerWidth >= 1700;

export default function PlanesPage() {
  const [tab, setTab] = useState<Tab>("map"), [lent, setLent] = useState(false);
  const root = useRef<HTMLDivElement>(null), screens = useRef<ReturnType<typeof startScreens> | null>(null), api = useRef<PlanesMapApi | null>(null);
  const open = useRef({ tab: "map" as Tab, card: 0 }), steps = useRef<ReturnType<typeof backSteps> | null>(null);

  const go = (t: Tab) => { open.current.tab = t; setTab(t); screens.current?.show(t); steps.current?.changed(); };
  const goRef = useRef(go); goRef.current = go;

  // the same object for the page's whole life: the map reads it when it starts
  const host = useMemo<PlanesHost>(() => {
    let undo: (() => void) | null = null, wait: ReturnType<typeof setTimeout> | undefined;
    return {
      // after the site has put its own layers on: the topmost name gets a spot first, and here that is the airport's
      ready(a) { clearTimeout(wait); undo?.(); undo = null; api.current = a; if (a) wait = setTimeout(() => { undo = addAirportNames(a.map as MlMap); }, 0); },
      depth(n) { open.current.card = n; steps.current?.changed(); },
    };
  }, []);

  useEffect(() => {
    document.title = "Plane Tracker"; document.body.classList.add("vt-planes");
    const el = root.current!; el.innerHTML = SCREENS;
    const s = startScreens({
      root: el, get: httpGet, save: httpSave, kept, keep,
      lent: setLent,
      signIn: () => window.location.assign(`/login?next=${encodeURIComponent(PLANES_PATH)}`),
      open: (p, trip) => { api.current?.open(p, trip?.start_t); if (!isWide()) goRef.current("map"); },
    });
    screens.current = s;
    // the phone's back button closes what was opened last: the list, the card, its bar
    const back = backSteps(window.history, () => (open.current.tab === "map" ? 0 : 1) + open.current.card,
      () => { if (open.current.tab !== "map") goRef.current("map"); else { open.current.card--; api.current?.back(); } });
    steps.current = back;
    const popped = (e: PopStateEvent) => back.popped(e.state);
    window.addEventListener("popstate", popped);
    return () => { window.removeEventListener("popstate", popped); s.stop(); screens.current = null; steps.current = null; document.body.classList.remove("vt-planes"); };
  }, []);

  // opened from the Flight Department app: a slim bar that goes back to it, past what is open here.
  // Started from an icon of its own there is nothing to go back to, and no bar.
  const toApp = lent && window.history.length > 1;
  useEffect(() => { document.body.classList.toggle("vt-planes-lent", toApp); return () => document.body.classList.remove("vt-planes-lent"); }, [toApp]);

  return (
    <>
      {toApp && <button className="vt-planes-toapp" onClick={() => window.history.go(-(steps.current?.held() ?? 0) - 1)}><ChevronLeft size={18} />Flight Department</button>}
      <main className="page-container tab-page"><DataMapPage planes={host} /></main>
      <div ref={root} className="vt-planes-screens" data-tab={tab} />
      <nav className="mobile-bottom-bar vt-planes-bar" aria-label="Plane tracker">
        {TABS.map((t) => (
          <button key={t.id} className={`mobile-tab-btn ${tab === t.id ? "active" : ""}`} aria-current={tab === t.id ? "page" : undefined}
                  onClick={() => go(t.id !== "map" && t.id === tab ? "map" : t.id)}>
            {t.icon}<span className="mobile-tab-label">{t.label}</span>
          </button>
        ))}
      </nav>
    </>
  );
}
