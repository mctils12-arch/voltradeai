// One decision per tap on the map (lib/tapPick.ts), and what the reader sees of
// it: a ring on what is picked, its name under the mouse before the click, and
// a short list when several things are equally near.

import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { Map as MapLibreMap, MapMouseEvent } from "maplibre-gl";
import { candidatesAt, decide, type Candidate, type PickMap, type PickedEvent, type TapPick } from "@/lib/tapPick";
import { outlinePicked } from "@/lib/pickedOutline";

type Ref<T> = { readonly current: T };
type Event = MouseEvent & PickedEvent & { pointerType?: string };
export interface TapPickArgs {
  mapRef: Ref<MapLibreMap | null>;
  mapReady: boolean;
  /** the space view has its own taps */
  spaceActiveRef: Ref<boolean>;
  layerName: (layerId: string) => string;
  /** a line with no card of its own gets the general one */
  openLine: (c: Candidate, e: MapMouseEvent) => void;
  /** the open card, as one string; null when none is open: the mark ends with it */
  card: string | null;
}
/** a card may open this long after the tap (its data is fetched first) */
const CARD_MS = 4000;
const HOVER_MS = 70;

export function useTapPick(a: TapPickArgs) {
  const args = useRef(a);
  args.current = a;
  const [menu, setMenu] = useState<{ x: number; y: number; items: Candidate[]; oe: Event } | null>(null);
  const menuRef = useRef(menu);
  menuRef.current = menu;
  const [box, setBox] = useState<HTMLElement | null>(null);
  const ring = useRef<HTMLDivElement>(null);
  const tip = useRef<HTMLDivElement>(null);
  const marked = useRef<{ c: Candidate; t: number; clear: () => void } | null>(null);
  const hovered = useRef<Candidate | null>(null);
  const place = useRef(() => {});

  const mark = (c: Candidate | null) => {
    marked.current?.clear();
    marked.current = null;
    const map = args.current.mapRef.current;
    if (c && map) marked.current = { c, t: performance.now(), clear: c.kind === "area" ? outlinePicked(map, c.features?.[0]) : () => {} };
    place.current();
  };

  useEffect(() => {
    const map = a.mapRef.current;
    if (!map || !a.mapReady) return;
    const el = map.getCanvasContainer();
    setBox(map.getContainer());
    const look = (p: { x: number; y: number }, coarse: boolean) => {
      try { return decide(candidatesAt(map as unknown as PickMap, p, coarse, args.current.layerName), coarse); }
      catch (err) { console.warn("[VT] tap pick skipped:", err); return null; } // style mid-swap: every layer answers for itself, as before
    };
    const at = (e: MouseEvent) => { const r = el.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
    const coarse = (e: Event) => (e.pointerType ? e.pointerType === "touch" : window.matchMedia("(pointer: coarse)").matches);

    // before the map tells any layer of the click
    let down = { x: 0, y: 0 };
    const onDown = (e: PointerEvent) => { down = { x: e.clientX, y: e.clientY }; };
    const before = (e: Event) => {
      setMenu(null);
      if (args.current.spaceActiveRef.current) return;
      // the end of a drag that surfaced as a click picks nothing
      if (Math.abs(e.clientX - down.x) + Math.abs(e.clientY - down.y) > 6) { e.__vtPick = { kind: "list", items: [] }; return; }
      const pick = look(at(e), coarse(e));
      if (pick) e.__vtPick = pick;
    };
    const onClick = (e: MapMouseEvent) => {
      const pick: TapPick | undefined = (e.originalEvent as Event).__vtPick;
      if (!pick) { mark(null); return; }
      hover(null);
      if (pick.kind === "list") { if (pick.items.length) setMenu({ x: e.point.x, y: e.point.y, items: pick.items, oe: e.originalEvent as Event }); return; }
      mark(pick);
      if (pick.kind === "own") return; // its layer opens it
      if (!pick.handler) { args.current.openLine(pick, e); return; }
      const ll = pick.at && { lng: pick.at[0], lat: pick.at[1] };
      // a near miss is handed over as a hit: some cards look again at the very spot
      pick.handler({ ...e, point: pick.on || !pick.at ? e.point : map.project(pick.at), lngLat: ll ?? e.lngLat, originalEvent: e.originalEvent, features: pick.features, vtChosen: true });
    };

    // the name of what a click would pick, once the mouse slows down
    let timer = 0, last: Event | null = null;
    const hover = (c: Candidate | null, p?: { x: number; y: number }, more = 0) => {
      hovered.current = c;
      const t = tip.current;
      if (t) {
        t.hidden = !c;
        if (c && p) {
          t.textContent = more ? `${c.label} and ${more} more here` : c.label === c.layer ? c.label : `${c.label} · ${c.layer}`;
          t.style.transform = `translate(${Math.min(p.x + 14, el.clientWidth - 40)}px, ${p.y + 16}px)`;
        }
      }
      place.current();
    };
    const onMove = (e: Event) => {
      if (e.pointerType !== "mouse" || e.buttons) { if (hovered.current) hover(null); return; }
      last = e;
      if (!timer) timer = window.setTimeout(() => {
        timer = 0;
        if (!last || map.isMoving() || args.current.spaceActiveRef.current || menuRef.current) return;
        const p = at(last), pick = look(p, false);
        if (!pick) hover(null); else if (pick.kind === "list") hover(pick.items[0], p, pick.items.length - 1); else hover(pick, p);
        map.getCanvas().style.cursor = pick ? "pointer" : "";
      }, HOVER_MS);
    };
    const onLeave = () => { last = null; hover(null); };

    // the ring stays on the thing while the map moves; a moving thing is looked up again when its layer has news
    const spot = (c: Candidate | null | undefined) => {
      if (!c?.at || map.transform.isLocationOccluded?.({ lng: c.at[0], lat: c.at[1] } as never)) return null;
      return map.project(c.at);
    };
    place.current = () => {
      const r = ring.current;
      if (!r) return;
      // a picked plane is drawn at its height, with its own tag and trail
      const m = marked.current?.c.layerId.startsWith("aircraft") ? null : spot(marked.current?.c), h = m ? null : spot(hovered.current), p = m ?? h;
      r.hidden = !p || args.current.spaceActiveRef.current;
      if (p) { r.dataset.on = m ? "picked" : "near"; r.style.transform = `translate(${p.x}px, ${p.y}px)`; }
    };
    const onData = (e: { sourceId?: string; isSourceLoaded?: boolean }) => {
      const c = marked.current?.c, f = c?.features?.[0] as { source?: string; properties?: Record<string, unknown> } | undefined;
      if (!c?.moving || !f || e.sourceId !== f.source || !e.isSourceLoaded) return;
      const key = ["icao24", "mmsi", "id"].find((k) => f.properties?.[k] != null);
      const now = key && map.querySourceFeatures(e.sourceId!, { filter: ["==", ["get", key], f.properties![key]] as never })[0];
      if (now && now.geometry.type === "Point") { c.at = now.geometry.coordinates as [number, number]; place.current(); }
    };
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape" && menuRef.current) { e.stopPropagation(); setMenu(null); } };
    const shut = () => { if (menuRef.current) setMenu(null); };

    el.addEventListener("pointerdown", onDown, { capture: true });
    el.addEventListener("click", before as EventListener, { capture: true });
    el.addEventListener("pointermove", onMove as EventListener);
    el.addEventListener("pointerleave", onLeave);
    window.addEventListener("keydown", onKey, { capture: true });
    map.on("click", onClick);
    map.on("render", place.current);
    map.on("sourcedata", onData as never);
    map.on("movestart", shut);
    const placed = place.current;
    return () => {
      window.clearTimeout(timer);
      el.removeEventListener("pointerdown", onDown, { capture: true });
      el.removeEventListener("click", before as EventListener, { capture: true });
      el.removeEventListener("pointermove", onMove as EventListener);
      el.removeEventListener("pointerleave", onLeave);
      window.removeEventListener("keydown", onKey, { capture: true });
      map.off("click", onClick);
      map.off("render", placed);
      map.off("sourcedata", onData as never);
      map.off("movestart", shut);
      marked.current?.clear();
      marked.current = null;
    };
    // everything else is read through `args`
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [a.mapReady]);

  // the mark lives as long as the card it opened
  useEffect(() => {
    const m = marked.current;
    if (m && (a.card === null || performance.now() - m.t > CARD_MS)) mark(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [a.card]);

  const choose = (c: Candidate) => {
    const map = a.mapRef.current;
    const m = menu;
    setMenu(null);
    if (!map || !m) return;
    // the same click again, now decided: every layer and the camera hear it as usual
    const oe = { clientX: m.oe.clientX, clientY: m.oe.clientY, pointerType: m.oe.pointerType, __vtPick: c };
    map.fire("click", { point: { x: m.x, y: m.y }, lngLat: map.unproject([m.x, m.y]), originalEvent: oe } as never);
  };

  if (!box) return null;
  const W = 260, rows = menu?.items.length ?? 0, H = 40 + rows * 46;
  return createPortal(
    <div className="vt-pick" data-vt-pick-layer="">
      <div ref={ring} className="vt-pick-ring" hidden />
      <div ref={tip} className="vt-pick-tip" role="tooltip" hidden />
      {menu && (
        <div
          className="vt-pick-menu" role="menu" aria-label="Several things are here"
          style={{ left: Math.max(8, Math.min(menu.x - W / 2, box.clientWidth - W - 8)), top: Math.max(64, menu.y + 18 + H > box.clientHeight - 72 ? menu.y - H - 18 : menu.y + 18), width: W }}
        >
          <div className="vt-pick-head">{rows} things here</div>
          {menu.items.map((c) => (
            <button key={c.key} type="button" role="menuitem" onClick={() => choose(c)}>
              <b>{c.label}</b>
              {c.label !== c.layer && <span>{c.layer}</span>}
            </button>
          ))}
        </div>
      )}
    </div>,
    box,
  );
}
