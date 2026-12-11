// The one search field on the map (GridVision overhaul, Workstream C item 3,
// first slice, 2026-12-10). Top left of the map; its results sheet opens
// under it (on a phone it reaches down to just above the map's nav cluster,
// and the floating Legend steps aside while it is open, as it does for the
// layers panel). The search itself is lib/search/mapSearch.ts (pure); every
// selection goes through the page's EXISTING path for that kind:
//   airline   -> setAirFilter (the Legend chips' filter) + AirlineGroupNav,
//                which flies to the densest cluster on the user's pick
//   plane     -> onFindPlane, the Legend's plane finder (in view, else its
//                server lookup /api/data/aircraft/find)
//   satellite -> onFindSat, SatFinder's own entrance
//   airport   -> onFly to the table's reference point
// Nothing visual moves from a map event (Law I): only a pick or a key press.
// Keyboard: "/" or Ctrl/Cmd-K focuses the field (unless another field has
// focus); arrows walk the results; Enter picks; Escape closes.
import { memo, useEffect, useMemo, useRef, useState } from "react";
import { Search, X } from "lucide-react";
import { iconDataURL } from "@/lib/mapIcons";
import { AIRPORT_COORDS } from "@/lib/faaAirports";
import { flatResults, isSearchHotkey, moveActive, searchMap, type PlaneRowLike, type SearchAnswer, type SearchResult } from "@/lib/search/mapSearch";
import type { GpRecord } from "@/lib/orbital/tle";
import type { FlyTarget } from "@/lib/air/fleetGroupNav";
import { AirlineGroupNav } from "./AirlineGroupNav";

export const AIRPORT_ZOOM = 10;
const DEBOUNCE_MS = 120;
const LIST_ID = "vt-map-search-list";

export interface MapSearchProps {
  /** the aircraft rows the map has loaded (read on each search, never polled) */
  getPlaneRows: () => readonly PlaneRowLike[];
  /** the Satellites layer's GP catalog, null while not loaded */
  getSatCatalog: () => readonly GpRecord[] | null;
  airFilter: string | null;
  setAirFilter: (p: string | null) => void;
  /** the Legend's plane finder; returns a note, or null when it found and opened the plane */
  onFindPlane: (q: string, setNote: (note: string | null) => void) => string | null;
  onFindSat: (index: number) => void;
  onFly: (t: FlyTarget) => void;
  /** open the symbol key (the Legend, in this slice) */
  onOpenKey: () => void;
}

export const MapSearch = memo(function MapSearch(p: MapSearchProps) {
  const [text, setText] = useState("");
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const [note, setNote] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const pRef = useRef(p);
  pRef.current = p;

  // typed text -> query, debounced (local tables only: nothing is fetched per keystroke)
  useEffect(() => {
    const t = setTimeout(() => setQuery(text), DEBOUNCE_MS);
    return () => clearTimeout(t);
  }, [text]);

  // the sources are re-read on each new query and each time the field gains
  // focus (the satellite catalogue or the rows in view may have arrived since)
  const [readRev, setReadRev] = useState(0);
  const answer: SearchAnswer = useMemo(
    () => searchMap(query, { planesInView: pRef.current.getPlaneRows(), satCatalog: pRef.current.getSatCatalog(), airports: AIRPORT_COORDS }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [query, readRev],
  );
  const flat = useMemo(() => flatResults(answer), [answer]);
  useEffect(() => { setActive(flat.length ? 0 : -1); }, [flat]);

  // "/" and Ctrl/Cmd-K
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = document.activeElement as HTMLElement | null;
      if (!isSearchHotkey(e, el ? el.tagName : null, !!el?.isContentEditable)) return;
      e.preventDefault();
      inputRef.current?.focus();
      setOpen(true);
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);

  // a press outside the field and its sheet closes the sheet
  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", onDown);
    return () => document.removeEventListener("pointerdown", onDown);
  }, [open]);

  // the floating Legend steps aside on a phone while the sheet is open (CSS)
  useEffect(() => {
    const page = rootRef.current?.closest(".vt-map-page");
    if (!page) return;
    if (open) page.setAttribute("data-vt-search-open", "true");
    else page.removeAttribute("data-vt-search-open");
    return () => page.removeAttribute("data-vt-search-open");
  }, [open]);

  const close = () => { setOpen(false); inputRef.current?.blur(); };

  const pick = (r: SearchResult) => {
    const a = r.action;
    if (a.type === "airline") {
      // keep the sheet open: its cluster control flies and shows "1 of N · M planes"
      pRef.current.setAirFilter(a.prefix);
      setNote(null);
      return;
    }
    if (a.type === "plane") {
      setNote(pRef.current.onFindPlane(a.q, setNote));
    } else if (a.type === "satellite") {
      setNote(null);
      pRef.current.onFindSat(a.index);
    } else if (a.type === "airport") {
      setNote(null);
      pRef.current.onFly({ lon: a.lon, lat: a.lat, zoom: AIRPORT_ZOOM });
    }
    close();
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Escape") { e.preventDefault(); close(); return; }
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      setOpen(true);
      setActive((i) => moveActive(i, flat.length, e.key === "ArrowDown" ? 1 : -1));
      return;
    }
    if (e.key === "Enter") {
      e.preventDefault();
      const r = flat[active] ?? flat[0];
      if (r) pick(r);
    }
  };

  const activeId = active >= 0 && flat[active] ? `vt-map-search-opt-${active}` : undefined;
  let optIndex = -1;
  return (
    <div className="vt-map-search" ref={rootRef} data-vt-map-search>
      <div className="vt-map-search-field">
        <Search size={15} aria-hidden className="vt-map-search-glass" />
        <input
          ref={inputRef}
          type="search"
          role="combobox"
          aria-label="Search the map"
          aria-expanded={open}
          aria-controls={LIST_ID}
          aria-autocomplete="list"
          aria-activedescendant={open ? activeId : undefined}
          placeholder="Search airlines, planes, airports, satellites"
          value={text}
          onChange={(e) => { setText(e.target.value); setOpen(true); }}
          onFocus={() => { setOpen(true); setReadRev((n) => n + 1); }}
          onKeyDown={onKeyDown}
          data-testid="map-search-input"
        />
        {text && (
          <button type="button" className="vt-map-search-clear" aria-label="Clear the search"
                  onClick={() => { setText(""); setQuery(""); inputRef.current?.focus(); }}>
            <X size={15} aria-hidden />
          </button>
        )}
      </div>
      {open && (
        <div className="vt-map-search-sheet" data-testid="map-search-sheet">
          <div className="vt-map-search-head">
            <span>{query.length >= 2 ? (flat.length ? "Results" : "No match") : "Type 2 or more letters"}</span>
            <button type="button" className="vt-map-search-key" aria-label="Symbol key" title="Symbol key"
                    onClick={() => { close(); pRef.current.onOpenKey(); }} data-testid="map-search-key">?</button>
            <button type="button" className="vt-map-search-close" aria-label="Close the search" onClick={close}>
              <X size={15} aria-hidden />
            </button>
          </div>
          <AirlineGroupNav prefix={p.airFilter} onFly={p.onFly} />
          <ul className="vt-map-search-list" id={LIST_ID} role="listbox" aria-label="Search results">
            {answer.groups.map((g) => (
              <li key={g.kind} role="presentation" className="vt-map-search-group">
                <div className="vt-map-search-group-head" role="presentation">
                  {g.icon ? <img src={iconDataURL(g.icon, g.iconColor)} width={16} height={16} alt="" aria-hidden /> : <span className="vt-map-search-noicon" aria-hidden>·</span>}
                  <span>{g.label}</span>
                  <span className="vt-map-search-count" data-testid={`map-search-count-${g.kind}`}>{g.count}</span>
                </div>
                {g.note && <div className="vt-map-search-note">{g.note}</div>}
                <ul role="presentation">
                  {g.results.map((r) => {
                    optIndex++;
                    const i = optIndex;
                    return (
                      <li key={r.key} id={`vt-map-search-opt-${i}`} role="option" aria-selected={i === active}
                          className={`vt-map-search-opt${i === active ? " vt-map-search-opt-on" : ""}`}
                          data-kind={r.kind} data-testid={`map-search-opt-${r.key}`}
                          onMouseDown={(e) => e.preventDefault()}
                          onMouseEnter={() => setActive(i)}
                          onClick={() => pick(r)}>
                        <span className="vt-map-search-opt-title">{r.title}</span>
                        <span className="vt-map-search-opt-sub">{r.subtitle}</span>
                      </li>
                    );
                  })}
                </ul>
              </li>
            ))}
          </ul>
          {answer.unavailable.length > 0 && (
            <div className="vt-map-search-note vt-map-search-unavailable">Not searchable here: {answer.unavailable.join("; ")}.</div>
          )}
        </div>
      )}
      {note && <div className="vt-map-search-status" role="status" data-testid="map-search-status">{note}</div>}
    </div>
  );
});
