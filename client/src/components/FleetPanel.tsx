// The fleet's list (FleetTool.tsx): add a plane, see each one's place and flight, open it, remove it.
// A box under the search field on a computer; on a phone a sheet over the lower half of the map.
import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { CloudRain, Crosshair, Cylinder, Layers, Plane, Plus, ShieldAlert, Trash2, TriangleAlert, X } from "lucide-react";
import { cleanQuery } from "@/planeapp/parts";
import { pictureOf } from "@/planeapp/pictures";
import type { Filed, Leg, MyPlane } from "@/planeapp/myFleet";
import { sheetDragProps } from "@/lib/cardSheet";
import { headWords, rowWords } from "@/lib/fleet/fleetView";

/** how long a removal can be taken back, ms */
const UNDO_MS = 8000;
/** what a fleet is most often looked at with; everything else is one tap further, in Layers */
export const FLEET_OVERLAYS = [
  { id: "weather", name: "Weather", icon: CloudRain },
  { id: "class_airspace", name: "Airspace", icon: Cylinder },
  { id: "flight_restrictions", name: "Restrictions", icon: ShieldAlert },
  { id: "faa_airports", name: "Delays", icon: TriangleAlert },
] as const;


export interface FleetPanelProps {
  planes: readonly MyPlane[]; routes: ReadonlyMap<string, { leg: Leg | null; filed: Filed | null }>;
  loaded: boolean; failed: boolean; cap: number; phone: boolean; only: boolean; enabled: Readonly<Record<string, boolean>>; now: number;
  onClose: () => void; onOpen: (p: MyPlane) => void; onShowAll: () => void; onOnly: () => void; onRetry: () => void;
  onLayer: (id: string) => void; onLayers: () => void;
  change: (reg: string, add: boolean) => Promise<void>;
  /** for the pictures and tests */
  start?: { edit?: boolean; adding?: string };
}
export function FleetPanel(p: FleetPanelProps) {
  const [q, setQ] = useState(p.start?.adding ?? ""), [edit, setEdit] = useState(p.start?.edit ?? false);
  const [busy, setBusy] = useState(false), [error, setError] = useState(""), [gone, setGone] = useState("");
  const [page, setPage] = useState(false);
  const box = useRef<HTMLElement>(null);
  const bar = useMemo(() => sheetDragProps(() => box.current, (r) => { if (r.at === "bar") p.onClose(); else setPage(r.at === "page"); }), [p.onClose]);
  useEffect(() => { if (!gone) return; const t = setTimeout(() => setGone(""), UNDO_MS); return () => clearTimeout(t); }, [gone]);
  const change = async (reg: string, add: boolean) => {
    setBusy(true); setError("");
    try { await p.change(reg, add); if (add) { setQ(""); setGone(""); } else setGone(reg); } catch (e) { setError(e instanceof TypeError ? "No connection. Try again." : (e as Error).message); }
    setBusy(false);
  };
  const add = (e: FormEvent) => { e.preventDefault(); if (q && !busy) void change(q, true); };
  const empty = p.loaded && !p.planes.length, full = p.planes.length >= p.cap;
  return (
    <section ref={box} className="vt-fleet-panel" data-page={page || undefined} role="region" aria-label="Fleet">
      <header {...(p.phone ? bar : {})}>
        {p.phone && <i className="vt-fleet-grip" aria-hidden="true" />}
        <div><h2>My fleet</h2>{p.planes.length > 0 && <p>{headWords(p.planes)}</p>}</div>
        {p.planes.length > 0 && <button type="button" className="txt" aria-pressed={edit} onClick={() => setEdit(!edit)}>{edit ? "Done" : "Edit"}</button>}
        <button type="button" className="vt-icon-btn vt-fleet-x" aria-label="Close fleet" onClick={p.onClose}><X size={18} /></button>
      </header>
      <div className="vt-fleet-scroll om-sb">
        <form onSubmit={add}>
          <input value={q} onChange={(e) => { setQ(cleanQuery(e.target.value)); setError(""); }} placeholder={full ? `Your fleet is full (${p.cap})` : "Add a tail number"} aria-label="Tail number to add" disabled={full}
            autoCapitalize="characters" autoCorrect="off" autoComplete="off" spellCheck={false} enterKeyHint="done" />
          <button type="submit" disabled={!q || busy || full}><Plus size={16} /> Add</button>
        </form>
        {error && <p className="note bad" role="alert">{error}</p>}
        {gone && <p className="note" role="status">{gone} removed. <button type="button" className="txt" onClick={() => void change(gone, true)}>Undo</button></p>}
        {!p.loaded && <p className="note" role="status">{p.failed ? <>Your fleet didn't load. <button type="button" className="txt" onClick={p.onRetry}>Try again</button></> : "Loading your fleet"}</p>}
        {p.loaded && p.failed && <p className="note" role="status">No connection. These are the last known places.</p>}
        {empty && <div className="empty"><Plane size={26} /><b>No planes yet</b><span>Add a tail number and the plane stays marked on the map, with any layers you turn on.</span></div>}
        {p.planes.length > 0 && (
          <>
            <div className="acts">
              <button type="button" onClick={p.onShowAll}><Crosshair size={15} /> Show all</button>
              {p.enabled.aircraft && <button type="button" role="switch" aria-checked={p.only} onClick={p.onOnly}><i /> Only my fleet</button>}
            </div>
            <ul>
              {p.planes.map((x) => {
                const r = p.routes.get(x.reg), w = rowWords(x, r?.leg ?? null, r?.filed ?? null, p.now), pic = pictureOf(x.type);
                return (
                  <li key={x.reg} data-state={x.state}>
                    <button type="button" className="row" disabled={!x.hex} onClick={() => p.onOpen(x)}>
                      <span className="pic">{pic ? <img src={pic} alt="" loading="lazy" /> : <Plane size={22} />}</span>
                      <span className="say"><span className="who"><b>{x.reg}</b>{w.model && <em>{w.model}</em>}</span><span>{w.where}</span><span className="st"><i />{w.status}</span></span>
                    </button>
                    {edit && <button type="button" className="del" aria-label={`Remove ${x.reg}`} disabled={busy} onClick={() => void change(x.reg, false)}><Trash2 size={17} /></button>}
                  </li>
                );
              })}
            </ul>
          </>
        )}
      </div>
      <footer aria-label="Overlays">
        {FLEET_OVERLAYS.map((o) => <button key={o.id} type="button" aria-pressed={!!p.enabled[o.id]} onClick={() => p.onLayer(o.id)}><o.icon size={17} /><span>{o.name}</span></button>)}
        <button type="button" onClick={p.onLayers}><Layers size={17} /><span>All layers</span></button>
      </footer>
    </section>
  );
}
