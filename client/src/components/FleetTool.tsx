// FLEET (owner, 2026-12-29: "a feature where you can do fleet tracking somehow and then have it
// displayed on the map and have all the overlays. So it's sort of like another tool"). The account's
// saved planes as one list, and each of them ringed with its tail number on the map, over whatever
// layers are on. A tap on a row or on the map opens the plane's ordinary card.
//
// COST. One small request when the map is up. An empty fleet asks for nothing more. Otherwise the
// positions every 15 s; past flights and filed routes only while the list is open. All of it stops
// while the tab is hidden.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Map as MlMap } from "maplibre-gl";
import { Plane } from "lucide-react";
import { FleetPanel } from "@/components/FleetPanel";
import { httpGet } from "@/planeapp/api";
import { filedAhead, legOf, type Filed, type Leg, type MyPlane } from "@/planeapp/myFleet";
import { pollWhenVisible } from "@/lib/tabResume";
import { M_PER_FT } from "@/lib/units";
import { SHEET_PCT } from "@/lib/cardSheet";
import { fleetBounds, fleetPlanes, headWords, readFleet, type FleetAnswer } from "@/lib/fleet/fleetView";
import { FleetMarks, coast, type FleetMark } from "@/lib/fleet/fleetMarks";
import "./fleetTool.css";

const LIST = "/api/account/fleet", POLL_MS = 15_000, PAST_MS = 5 * 60_000;
export interface FleetToolProps {
  map: MlMap; phone: boolean;
  open: boolean; setOpen: (open: boolean) => void;
  /** the page's own layer switches */
  enabled: Readonly<Record<string, boolean>>; toggleLayer: (id: string) => void; openLayers: () => void;
  /** hide every other plane */
  only: boolean; setOnly: (hexes: ReadonlySet<string> | null) => void;
  selected: () => string | null;
  openPlane: (p: { hex: string; reg: string; callsign: string; type: string }) => void;
  /** the plane as the feed draws it now; null: the feed doesn't have it */
  drawnAt: (hex: string, now: number) => { lon: number; lat: number } | null;
  /** metres above the drawn ground at this zoom */
  heightAt: (altM: number | null, lon: number, lat: number, onGround: boolean) => number;
  keepLayer: (layer: FleetMarks | null) => void;
}

const markOf = (p: MyPlane): FleetMark | null => (p.lat == null || p.lon == null ? null : { hex: p.hex, reg: p.reg, state: p.state, lon: p.lon, lat: p.lat, altM: p.altFt == null ? null : p.altFt * M_PER_FT, trackDeg: p.trackDeg, gsMs: p.gsMs, seenMs: p.seenMs });

export default function FleetTool(p: FleetToolProps) {
  const [fleet, setFleet] = useState<FleetAnswer | null>(null);
  const [past, setPast] = useState<unknown>(null);
  const [failed, setFailed] = useState(false);
  const [routes, setRoutes] = useState<ReadonlyMap<string, { leg: Leg | null; filed: Filed | null }>>(new Map());
  const live = useRef(p); live.current = p;
  const planes = useMemo(() => (fleet ? fleetPlanes(fleet, past) : []), [fleet, past]);
  const has = planes.length > 0;

  const load = useCallback(async () => {
    try { setFleet(readFleet(await httpGet(LIST))); setFailed(false); } catch { setFailed(true); } // the last list stays on screen
  }, []);
  useEffect(() => { void load(); }, [load]);
  useEffect(() => (has || failed || p.open ? pollWhenVisible(load, POLL_MS) : undefined), [has, failed, p.open, load]);

  // past flights, then where each one is going: only for the open list, one plane at a time
  const tails = planes.map((x) => x.reg).sort().join(",");
  const planesNow = useRef(planes); planesNow.current = planes;
  useEffect(() => {
    if (!p.open || !tails) return;
    const ac = new AbortController();
    const more = async () => {
      try { setPast(await httpGet(`/api/data/aircraft/fleet?tails=${encodeURIComponent(tails)}`, ac.signal)); } catch (e) { if (!ac.signal.aborted) console.warn("fleet: past flights didn't load", e); } // the rows say what is known without them
      for (const x of planesNow.current) {
        if (ac.signal.aborted) return;
        if (!x.hex) continue;
        try {
          const air = x.state === "air", now = Date.now();
          const a = await httpGet(air ? `/api/data/aircraft/plan/${x.hex}${x.callsign ? `?callsign=${encodeURIComponent(x.callsign)}` : ""}` : `/api/data/aircraft/filed/${encodeURIComponent(x.reg)}?hex=${x.hex}`, ac.signal);
          setRoutes((r) => new Map(r).set(x.reg, { leg: air ? legOf(x, a, now) : null, filed: air ? null : filedAhead(x, a, now) }));
        } catch (e) { if (!ac.signal.aborted) console.warn("fleet: one plane's route didn't load", e); } // its row says that the route isn't known
      }
    };
    void more();
    const stop = pollWhenVisible(more, PAST_MS);
    return () => { ac.abort(); stop(); };
  }, [p.open, tails]);

  // ── on the map ──
  const layer = useRef<FleetMarks | null>(null);
  useEffect(() => {
    if (!has) return;
    const map = p.map;
    const marks = new FleetMarks({
      place: (m, now) => {
        const d = m.hex ? live.current.drawnAt(m.hex, now) : null, at = d ?? coast(m, now);
        return { ...at, altM: live.current.heightAt(m.altM, at.lon, at.lat, m.state !== "air"), drawn: !!d };
      },
      selected: () => live.current.selected(),
      open: (m) => { const x = planesNow.current.find((y) => y.reg === m.reg); if (x) openRow.current(x); },
      closer: (lon, lat) => map.easeTo({ center: [lon, lat], zoom: Math.min(16, map.getZoom() + 3), duration: 900 }),
      moving: () => !!live.current.enabled.aircraft,
    });
    layer.current = marks;
    if (!map.getLayer(marks.id)) map.addLayer(marks);
    live.current.keepLayer(marks);
    return () => { live.current.keepLayer(null); layer.current = null; if (map.getLayer(marks.id)) map.removeLayer(marks.id); };
  }, [has, p.map]);
  useEffect(() => { layer.current?.set(planes.map(markOf).filter((m): m is FleetMark => !!m)); }, [planes, has]);

  const hexes = planes.map((x) => x.hex ?? "").filter(Boolean).sort().join(",");
  useEffect(() => { if (live.current.only) live.current.setOnly(hexes ? new Set(hexes.split(",")) : null); }, [hexes]);

  const openRow = useRef((_: MyPlane) => {});
  openRow.current = (x) => { if (!x.hex) return; if (p.phone) p.setOpen(false); p.openPlane({ hex: x.hex, reg: x.reg, callsign: x.callsign, type: x.type }); };
  const showAll = () => {
    const b = fleetBounds(planes);
    if (b) p.map.fitBounds(b, { padding: p.phone ? { top: 90, left: 40, right: 60, bottom: Math.round(p.map.getContainer().clientHeight * SHEET_PCT / 100) + 40 } : { top: 80, bottom: 80, left: 440, right: 240 }, maxZoom: 9, duration: 1400 });
  };

  const flying = planes.filter((x) => x.state === "air").length;
  return (
    <>
      <button className="vt-fleet-fab" data-only={p.only || undefined} aria-expanded={p.open} aria-label={`Fleet${has ? `, ${headWords(planes)}` : ""}${p.only ? ", other planes hidden" : ""}`} title="Fleet" onClick={() => p.setOpen(!p.open)}>
        <Plane size={19} />
        {flying > 0 && <span className="vt-fleet-count">{flying}</span>}
      </button>
      {p.open && (
        <FleetPanel {...{ planes, routes, failed, loaded: !!fleet, cap: fleet?.cap ?? 20, phone: p.phone, enabled: p.enabled, only: p.only }} now={Date.now()}
          onClose={() => p.setOpen(false)} onOpen={(x) => openRow.current(x)} onShowAll={showAll} onRetry={load}
          onOnly={() => p.setOnly(p.only || !hexes ? null : new Set(hexes.split(",")))} onLayer={p.toggleLayer} onLayers={p.openLayers}
          change={async (reg, add) => {
            const r = await fetch(`${LIST}/${encodeURIComponent(reg)}`, { method: add ? "POST" : "DELETE", headers: { accept: "application/json" } });
            const body: unknown = await r.json().catch(() => null);
            if (!r.ok) throw new Error(String((body as { error?: unknown } | null)?.error ?? "That didn't save. Try again."));
            setFleet(readFleet(body)); setFailed(false);
          }} />
      )}
    </>
  );
}
