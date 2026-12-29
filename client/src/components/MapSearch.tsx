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
//   satellite -> onFindSat, SatFinder's own entrance (layer off: onTurnOnSats
//                switches it on, then opens the match)
//   airport   -> onOpenAirport: fly there and open its card
//   ship      -> onOpenShip: fly to it and open the vessel card through the
//                vessels layer's own click path (second slice, 2026-12-11)
// REPLAY (second slice): when the results hold exactly one plane in view or
// exactly one ship, a "Replay" entry reads that object's track ONCE, on the
// press, through the cards' own read and asks (lib/search/searchReplay.ts),
// and opens the Time Machine only when the card would.
// STANDING ENTRIES (2026-12-16; the analyst and the Time Machine left the
// rail): with the field focused and nothing typed the sheet shows "Replay
// this view" and "Ask the analyst" (lib/search/searchEntries.ts). They are
// the standing way into the two panels, so neither depends on what was typed
// and "Replay this view" opens the panel even if its range is refused.
// Nothing visual moves from a map event (Law I): only a pick or a key press.
// Keyboard: "/" or Ctrl/Cmd-K focuses the field (unless another field has
// focus); arrows walk the results; Enter picks from the text as typed, even
// before the list has caught up; Escape closes the sheet and nothing else.
import { memo, useEffect, useMemo, useRef, useState } from "react";
import { Play, Search, X } from "lucide-react";
import { iconDataURL } from "@/lib/mapIcons";
import { AIRPORT_COORDS } from "@/lib/faaAirports";
import { enterPick, flatResults, isSearchHotkey, moveActive, searchMap, type AirportPick, type PlaneRowLike, type SearchAnswer, type SearchResult } from "@/lib/search/mapSearch";
import { airlineOnlyLabel } from "@/lib/air/airFilter";
import { SHIP_DEBOUNCE_MS, fetchShipFind, shipHits, shipNote, shipQueryOf, type ShipFindAnswer, type ShipHit } from "@/lib/search/shipFind";
import { VIEW_REPLAY_SPAN_SEC, askSearchReplay, isReplayViewQuery, replayTargetOf } from "@/lib/search/searchReplay";
import { isAnalystQuery, openViewReplay } from "@/lib/search/searchEntries";
import { openReplay } from "@/lib/replay/openReplay";
import type { GpRecord } from "@/lib/orbital/tle";
import type { FlyTarget } from "@/lib/air/fleetGroupNav";
import { AirlineGroupNav } from "./AirlineGroupNav";
import { MapBannerButton } from "./MapBanner";

const DEBOUNCE_MS = 120;
const LIST_ID = "vt-map-search-list";

export interface MapSearchProps {
  /** the aircraft rows the map has loaded (read on each search, never polled) */
  getPlaneRows: () => readonly PlaneRowLike[];
  /** the Satellites layer's GP catalog, null while not loaded */
  getSatCatalog: () => readonly GpRecord[] | null;
  airFilter: string | null;
  setAirFilter: (p: string | null) => void;
  /** what the last search said has had its time: a past flight is on the map now, its bar stands where the note does */
  noteOver?: boolean;
  /** the Legend's plane finder; returns a note, or null when it found and opened the plane */
  onFindPlane: (q: string, setNote: (note: string | null) => void) => string | null;
  onFindSat: (index: number) => void;
  /** the Satellites layer is off: turn it on, then open the best match; returns a note, and setNote ends it */
  onTurnOnSats: (q: string, setNote: (note: string | null) => void) => string | null;
  onFly: (t: FlyTarget) => void;
  /** fly to an airport and open its card */
  onOpenAirport: (a: AirportPick) => void;
  /** open the symbol key (the Legend, in this slice) */
  onOpenKey: () => void;
  /** fly to a ship and open its card (the vessels layer's click path); returns a note or null */
  onOpenShip: (h: ShipHit) => string | null;
  /** open the Time Machine plain (live, its own default window): the fallback when a view replay is refused */
  onOpenTimeMachine: () => void;
  /** open the analyst pane (the page's lazy chunk; this component loads none of it) */
  onOpenAnalyst: () => void;
}

export const MapSearch = memo(function MapSearch(p: MapSearchProps) {
  const [text, setText] = useState("");
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const [note, setNote] = useState<string | null>(null);
  useEffect(() => { if (p.noteOver) setNote(null); }, [p.noteOver]);
  const inputRef = useRef<HTMLInputElement>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const pRef = useRef(p);
  pRef.current = p;

  // typed text -> query, debounced (local tables only: nothing is fetched per keystroke)
  useEffect(() => {
    const t = setTimeout(() => setQuery(text), DEBOUNCE_MS);
    return () => clearTimeout(t);
  }, [text]);

  // ships: the server lookup, only for text that can be a ship query
  // (shipFind.shipQueryOf), once the text has been still SHIP_DEBOUNCE_MS; a
  // newer query aborts the older request
  const [ships, setShips] = useState<{ q: string; answer: ShipFindAnswer | null } | null>(null);
  useEffect(() => {
    const q = shipQueryOf(text);
    if (!q) return;
    const ac = new AbortController();
    const t = setTimeout(() => {
      void fetchShipFind(q, { signal: ac.signal }).then((answer) => {
        if (!ac.signal.aborted) setShips({ q, answer });
      });
    }, SHIP_DEBOUNCE_MS);
    return () => { clearTimeout(t); ac.abort(); };
  }, [text]);
  const shipQ = shipQueryOf(query);
  const shipsNow = ships && shipQ && ships.q === shipQ ? ships : null;

  // the sources are re-read on each new query and each time the field gains
  // focus (the satellite catalogue or the rows in view may have arrived since)
  const [readRev, setReadRev] = useState(0);
  const answerTo = (q: string): SearchAnswer => {
    const asked = shipQueryOf(q), got = ships && asked && ships.q === asked ? ships : null;
    return searchMap(q, {
      planesInView: pRef.current.getPlaneRows(), satCatalog: pRef.current.getSatCatalog(), airports: AIRPORT_COORDS,
      ships: got ? shipHits(got.answer) : null, shipNote: got ? shipNote(got.answer) : null, shipsPending: !!asked && !got,
    });
  };
  const answer = useMemo(
    () => answerTo(query),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [query, readRev, shipsNow],
  );
  const flat = useMemo(() => flatResults(answer), [answer]);
  const replayTarget = useMemo(() => replayTargetOf(flat), [flat]);
  const [replayBusy, setReplayBusy] = useState(false);
  const replayAbortRef = useRef<AbortController | null>(null);
  const doReplay = () => {
    if (!replayTarget || replayBusy) return;
    replayAbortRef.current?.abort();
    const ac = new AbortController();
    replayAbortRef.current = ac;
    setReplayBusy(true);
    setNote(`Reading the archive for ${replayTarget.label}…`);
    void askSearchReplay(replayTarget, { signal: ac.signal }).then((r) => {
      if (ac.signal.aborted) return;
      setReplayBusy(false);
      if (!r.ok) { setNote(`${replayTarget.label}: ${r.reason}`); return; }
      const res = openReplay(r.ask);
      if (!res.ok) { setNote(`${replayTarget.label}: the Time Machine refused (${res.error})`); return; }
      setNote(null);
      close();
    });
  };
  useEffect(() => () => replayAbortRef.current?.abort(), []);
  // "Replay this view": the Time Machine on the current view, the last 6 h.
  // The camera is not moved (no box is sent: searchReplay.viewReplayAsk).
  // It always opens the panel (plain, if the range is refused): with the rail
  // button gone this entry is the standing way in.
  const showViewReplay = isReplayViewQuery(text);
  const doViewReplay = () => {
    openViewReplay(Date.now() / 1000, { openReplay, openPlain: pRef.current.onOpenTimeMachine });
    setNote(null);
    close();
  };
  // "Ask the analyst": opens the existing pane (the sheet closes first; the pane docks in this slot)
  const showAnalyst = isAnalystQuery(text);
  const doAnalyst = () => {
    setNote(null);
    close();
    pRef.current.onOpenAnalyst();
  };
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
    } else if (a.type === "satLayer") {
      setNote(pRef.current.onTurnOnSats(a.q, setNote));
    } else if (a.type === "ship") {
      setNote(pRef.current.onOpenShip(a.hit));
    } else if (a.type === "airport") {
      setNote(null);
      pRef.current.onOpenAirport(a);
    }
    close();
  };

  // Escape anywhere in the field or its sheet closes the sheet; the card and the panels behind it stay
  const onEscape = (e: React.KeyboardEvent) => {
    if (e.key !== "Escape" || !(open || e.target === inputRef.current)) return;
    e.preventDefault();
    e.stopPropagation();
    close();
  };
  const onKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      setOpen(true);
      setActive((i) => moveActive(i, flat.length, e.key === "ArrowDown" ? 1 : -1));
      return;
    }
    if (e.key === "Enter") {
      e.preventDefault();
      const typed = e.currentTarget.value;
      const r = enterPick({ typed, listed: query, list: flat, active }, (q) => flatResults(answerTo(q)));
      if (typed !== query) setQuery(typed);
      if (r) pick(r);
    }
  };

  const activeId = active >= 0 && flat[active] ? `vt-map-search-opt-${active}` : undefined;
  let optIndex = -1;
  return (
    <div className="vt-map-search" ref={rootRef} data-vt-map-search onKeyDown={onEscape}>
      <div className="vt-map-search-field" tabIndex={-1} data-vt-map-search-park>
        <MapBannerButton />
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
          placeholder="Search planes, ships, airports, satellites"
          value={text}
          onChange={(e) => { setText(e.target.value); setOpen(true); }}
          onFocus={() => { setOpen(true); setReadRev((n) => n + 1); }}
          onKeyDown={onKeyDown}
          data-testid="map-search-input"
        />
        {/* an airline picked here (or in the Legend) hides every other plane: said in the field, with its way out */}
        {p.airFilter && (
          <button type="button" className="vt-map-search-only" data-testid="map-search-only"
                  aria-label={`${airlineOnlyLabel(p.airFilter)}: show all planes again`} title="Show all planes again"
                  onClick={() => { setNote(null); p.setAirFilter(null); }}>
            {airlineOnlyLabel(p.airFilter)}<X size={13} aria-hidden />
          </button>
        )}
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
          {(showViewReplay || showAnalyst) && (
            <div className="vt-map-search-entries" data-testid="map-search-entries">
              {showViewReplay && (
                <button type="button" className="vt-satfinder-chip vt-map-search-replay" data-testid="map-search-replay-view"
                        onClick={doViewReplay} title="Open the Time Machine on what this view shows, over the last 6 hours">
                  <Play size={12} aria-hidden className="vt-btn-icon" />{`Replay this view (last ${VIEW_REPLAY_SPAN_SEC / 3600} h)`}
                </button>
              )}
              {showAnalyst && (
                <button type="button" className="vt-satfinder-chip vt-map-search-replay" data-testid="map-search-ask-analyst"
                        onClick={doAnalyst} title="Open the analyst: ask a question answered strictly from the platform's own data">
                  Ask the analyst
                </button>
              )}
            </div>
          )}
          {replayTarget && (
            <button type="button" className="vt-satfinder-chip vt-map-search-replay" data-testid="map-search-replay"
                    disabled={replayBusy} onClick={doReplay}
                    title={`Open the Time Machine on ${replayTarget.label}'s archived ${replayTarget.kind === "plane" ? "flight" : "voyage"}`}>
              {replayBusy ? "Reading the archive…" : <><Play size={12} aria-hidden className="vt-btn-icon" />{`Replay ${replayTarget.label}`}</>}
            </button>
          )}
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
                        <span className="vt-map-search-opt-title">
                          {r.icon && <img src={iconDataURL(r.icon, g.iconColor)} width={14} height={14} alt="" aria-hidden className="vt-map-search-opt-icon" />}
                          {r.title}
                        </span>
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
