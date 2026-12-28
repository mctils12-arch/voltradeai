// PLANNED ROUTE — the React surface of the gray planned-route curtain
// (FLIGHT PROGRAM 2026-09-28): one hook the map page calls once, and the
// flight-card row it renders (toggle + provenance).
//
// usePlannedRoute owns the lifecycle and nothing else: while an aircraft is
// selected AND the toggle is on AND no archived-trip replay owns the curtain,
// it runs lib/air/planRouteController (abortable fetch, 60 s refresh, >10 nm
// re-fetch, PlanCurtainLayer, destination label); any change of those
// tears it down completely (Law IV — zero work when off). The card-row state
// arrives through the controller's external store, so a refresh re-renders
// only this row — never the map page.
//
// PROVENANCE ROW (PREMIUM EXPERIENCE STANDARD c — every number carries
// freshness, provenance, confidence): FILED vs PREDICTED badge, origin →
// destination, the server's own label, deviation state (distances through
// units.ts), whether altitudes are estimated, and the plan data's age. The
// server's one-sentence honesty disclosure rides the row's tooltip.

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { fmtKm, subscribeUnits } from "@/lib/units";
import {
  HEX_RE,
  deviationText,
  fmtAgeShort,
  planAgeSec,
  planKind,
  planRouteText,
  planVectoringText,
  wasReplanned,
  type FlightPlan,
} from "@/lib/air/flightPlan";
import { arrivalText } from "@/lib/air/filedPlan";
import {
  createPlanRouteStore,
  startPlanRoute,
  type PlanLive,
  type PlanMapLike,
  type PlanRouteStore,
} from "@/lib/air/planRouteController";
import type { PlanSeam } from "@/lib/air/planCurtainLayer";
import { groundElevationSync } from "@/lib/elevation";
import { EtaSmoother, etaProvenance, flightEta } from "@/lib/air/flightEta";
import { fmtEta, getTimeMode, subscribeTimeMode, zoneAt } from "@/lib/timeDisplay";

export interface UsePlannedRouteOpts {
  mapRef: { current: unknown };
  mapReady: boolean;
  /** the selected aircraft's ICAO24 hex (anything else = not selected). */
  hex: string | null | undefined;
  /** the card was opened for a plane with NO live signal: the tail or flight
   *  number whose FILED route is drawn until a live fix arrives (2026-12-27) */
  filedIdent?: string | null;
  /** once per card, when that filed route is first drawn */
  /** the same, read at the moment of a request (the prop is one render behind) */
  getFiledIdent?: () => string | null;
  onFiledRoute?: (plan: FlightPlan) => void;
  /** true while an archived-trip replay owns the curtain — the CURRENT
   *  plan next to a past trip would mislead, so it is hidden. */
  suppressed?: boolean;
  /** the plane's latest real fix (query params, DEM radius centre). */
  getLive: () => PlanLive | null;
  /** last known real callsign of the selected plane (no live fix). */
  getCallsign?: () => string | null;
  /** where the live curtain currently ends — the seam. */
  getSeam: () => PlanSeam | null;
  /** datamap's context-restore registry (re-added after a GL restore). */
  registry?: Map<string, unknown> | null;
  /** the plane's DRAWN position and broadcast ground speed, for the ETA
   *  (Part 16); null = no live fix, no ETA */
  getEtaPos?: () => { lat: number; lon: number; gsKt: number | null; onGround: boolean } | null;
  /** the other half of the card's two-option route control (owner
   *  2026-12-15): the actual flown track, shown or hidden on the map. */
  flown?: { shown: boolean; onToggle: () => void } | null;
}

/** The ETA readout for the selected plane, shared by the card row and the
 *  destination label (one computation, one smoothing). */
export interface EtaReadout { text: string; provenance: string; filed: boolean }

export function usePlannedRoute(opts: UsePlannedRouteOpts): { row: JSX.Element | null; store: PlanRouteStore; eta: EtaReadout | null } {
  const hex = opts.hex && HEX_RE.test(opts.hex) ? opts.hex.toLowerCase() : null;
  const filedIdent = opts.filedIdent?.trim().toUpperCase() || null;
  // what is selected: the aircraft, or (address unknown) the flight searched for
  const sel = hex ?? (filedIdent ? `filed:${filedIdent}` : null);
  // default ON per selection: the user's OFF applies to that plane only
  const [offFor, setOffFor] = useState<string | null>(null);
  useEffect(() => { setOffFor(null); }, [sel]);
  const on = !!sel && offFor !== sel;

  const storeRef = useRef<PlanRouteStore | null>(null);
  if (!storeRef.current) storeRef.current = createPlanRouteStore();
  const store = storeRef.current;
  // latest-closure ref: the controller reads the page's refs through these
  // without the effect re-running every render
  const optsRef = useRef(opts);
  optsRef.current = opts;

  const active = !!sel && on && !opts.suppressed && opts.mapReady;
  const handleRef = useRef<{ setEtaText(t: string | null): void; refetch(reason?: string): void } | null>(null);
  useEffect(() => {
    if (!active || !sel) return;
    const map = optsRef.current.mapRef.current as PlanMapLike | null;
    if (!map) return;
    const h = handleRef.current = startPlanRoute({
      map,
      hex,
      store,
      getLive: () => optsRef.current.getLive(),
      getCallsign: () => optsRef.current.getCallsign?.() ?? null,
      getSeam: () => optsRef.current.getSeam(),
      getFiledIdent: () => (optsRef.current.getFiledIdent ? optsRef.current.getFiledIdent() : optsRef.current.filedIdent ?? null),
      onFiledRoute: (p) => optsRef.current.onFiledRoute?.(p),
      doc: typeof document !== "undefined" ? document : null,
      registry: optsRef.current.registry ?? null,
      demGround: groundElevationSync,
    });
    return () => { h.stop(); if (handleRef.current === h) handleRef.current = null; };
  }, [active, sel, hex, store]);
  // the signal was lost, or is back (lib/air/signalGap): the other plan now, not at the next minute's refresh
  const askedForRef = useRef<{ sel: string | null; ident: string | null }>({ sel: null, ident: null });
  useEffect(() => {
    const was = askedForRef.current;
    askedForRef.current = { sel, ident: filedIdent };
    if (was.sel === sel && was.ident !== filedIdent) handleRef.current?.refetch("signal");
  }, [sel, filedIdent]);

  // ETA (Part 16, 2026-12-15): 1 Hz while a plan with a destination is on
  // screen — remaining route distance at the current ground speed, smoothed,
  // in the site-wide time setting; the same text goes on the destination label
  const st = useSyncExternalStore(store.subscribe, store.get, store.get);
  const mode = useSyncExternalStore(subscribeTimeMode, getTimeMode, getTimeMode);
  const smootherRef = useRef(new EtaSmoother());
  const [eta, setEta] = useState<EtaReadout | null>(null);
  const plan = st.status === "ok" && !st.landed ? st.plan : null; // landed: no time of arrival left
  useEffect(() => {
    if (!active || !plan || !sel) { setEta(null); smootherRef.current.reset(); handleRef.current?.setEtaText(null); return; }
    const destZone = plan.destination ? zoneAt(plan.destination.lat, plan.destination.lon) : null;
    const tick = () => {
      if (plan.filed) {
        // no live signal: the FAA's own time for this flight, never a projection
        const text = arrivalText(plan.filed, Date.now(), { destZone });
        setEta((prev) => (prev && prev.text === text ? prev : { text, provenance: "the filed plan's own time", filed: true }));
        handleRef.current?.setEtaText(text);
        return;
      }
      const pos = optsRef.current.getEtaPos?.() ?? null;
      const now = Date.now();
      const e = pos ? flightEta(plan, pos, now) : null;
      if (!e) { setEta(null); handleRef.current?.setEtaText(null); return; }
      const shown = smootherRef.current.update(`${sel}|${e.destCode ?? ""}|${e.destLat},${e.destLon}`, e.etaMs, now);
      const text = fmtEta(shown, now, { destZone });
      const r = { text, provenance: etaProvenance(e), filed: e.filed };
      setEta((prev) => (prev && prev.text === r.text && prev.provenance === r.provenance ? prev : r));
      handleRef.current?.setEtaText(e.filed ? text : `${text} · est.`);
    };
    tick();
    const iv = window.setInterval(tick, 1000);
    return () => window.clearInterval(iv);
  }, [active, plan, sel, mode]);

  const row = sel ? (
    <PlannedRouteRow
      store={store}
      eta={eta}
      on={on}
      suppressed={!!opts.suppressed}
      onToggle={() => setOffFor(on ? sel : null)}
      flown={opts.flown ?? null}
    />
  ) : null;
  // the store rides out too (read-only use: FlightProcedures reads the
  // plan's airports from it — one plan fetch, never a second one)
  return { row, store, eta };
}

function PlannedRouteRow({ store, eta, on, suppressed, onToggle, flown }: {
  store: PlanRouteStore;
  eta: EtaReadout | null;
  on: boolean;
  suppressed: boolean;
  onToggle: () => void;
  flown: { shown: boolean; onToggle: () => void } | null;
}) {
  const st = useSyncExternalStore(store.subscribe, store.get, store.get);
  const [, setTick] = useState(0);
  useEffect(() => subscribeUnits(() => setTick((t) => t + 1)), []);
  // age ticker — 1 Hz only while a plan is on screen (zero cost otherwise)
  useEffect(() => {
    if (!on || st.status !== "ok") return;
    const iv = window.setInterval(() => setTick((t) => t + 1), 1000);
    return () => window.clearInterval(iv);
  }, [on, st.status]);

  const plan = st.plan;
  const kind = plan ? planKind(plan.source) : null;
  // COMPACT by design: the card is a 60vh box whose always-visible chrome
  // must not grow enough to squeeze the archived-trips block — at most three
  // one-line readouts beside the toggle; the server's full label and its
  // honesty sentence ride the tooltip (the lines ellipsize, never wrap).
  const line = { whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" } as const;
  let lines: JSX.Element[] = [];
  let tip: string | undefined;
  if (on && suppressed) {
    lines = [<div key="s" style={line}>hidden during archived-trip replay</div>];
  } else if (on && (st.status === "idle" || st.status === "loading")) {
    lines = [<div key="l" style={line} aria-live="polite">loading planned route…</div>];
  } else if (on && st.status === "error") {
    lines = [<div key="e" style={line}>unavailable right now</div>, <div key="e2" style={line}>retrying every 60 s</div>];
  } else if (on && st.status === "none" && plan) {
    tip = [plan.label, plan.honesty].filter(Boolean).join(" — ");
    lines = [
      <div key="n" style={line}>{plan.label || "No flight plan available"}</div>,
      <div key="n2" style={line}>{plan.privacy === "LADD" || plan.filed ? "nothing drawn" : "no filed or predicted route · nothing drawn"}</div>,
    ];
  } else if (on && st.status === "ok" && plan?.filed) {
    // no live signal: the card above already says the route, the times and that it is a plan (NoSignalPlan.tsx),
    // so nothing is repeated under the buttons; the server's own words stay on the tooltip
    tip = [plan.label, plan.honesty].filter(Boolean).join(" ");
    if (st.refreshFailed) lines = [<div key="r" style={line}>could not be refreshed just now</div>];
  } else if (on && st.status === "ok" && plan) {
    const route = planRouteText(plan);
    const age = planAgeSec(plan, st.receivedAtMs, Date.now());
    const estAlt = plan.cruiseAltEstimated || plan.points.some((p) => p.altEstimated);
    const off = plan.deviation.state === "OFF_PLAN";
    // terminal-area vectoring: the connector from the plane is ATC vectors,
    // not the plan — said on the row, not only drawn dotted
    const vectors = st.landed ? null : planVectoringText(plan);
    tip = [plan.label, plan.honesty, estAlt ? "Dashed top edge = estimated altitude." : "",
      vectors ? "Faint dotted connector = ATC vectors, not the planned route." : ""]
      .filter(Boolean).join(" — ");
    lines = [
      <div key="k" style={line}>
        <span style={{
          fontWeight: 700, letterSpacing: ".06em", marginRight: 6,
          color: kind === "FILED" ? "var(--accent-green)" : "var(--accent-orange)",
        }}>{kind}</span>
        {route && <span style={{ color: "var(--flight-ink)", fontWeight: 600 }}>{route}</span>}
      </div>,
      <div key="d" style={line}>
        <span data-vt-plan-vectoring={vectors ? "" : undefined}
              style={{ color: vectors || (off && !st.landed) ? "var(--accent-orange)" : "var(--flight-ink)" }}>
          {st.landed ? "Landed, nothing left ahead" : vectors ?? deviationText(plan.deviation, (km, d) => fmtKm(km, d))}
        </span>
        {wasReplanned(plan) && " · re-planned"}
        {" · "}{fmtAgeShort(age)} old{st.refreshFailed && " · refresh failed"}
      </div>,
      eta ? (
        <div key="eta" style={line} data-testid="plane-eta" title={eta.provenance}>
          <span style={{ color: "var(--flight-ink)", fontWeight: 600 }}>{eta.text}</span>
          {" · "}{eta.provenance}
        </div>
      ) : (
        <div key="b" style={line}>
          {estAlt && !st.landed ? "est. altitudes · " : ""}{plan.label}
        </div>
      ),
    ];
  }

  // TWO-OPTION ROUTE CONTROL (owner 2026-12-15: "make sure there's no overlap
  // between the buttons for the flight-plan route they filed with the FAA and
  // the actual route they flew"): the two toggles share one row as equal
  // halves of a grid with a fixed gap — they can never overlap each other —
  // and the plan's provenance lines sit on their OWN full-width line below,
  // never squeezed beside a button. Each half is a finger-sized (44 px on a
  // phone) two-line button: what it draws, and where that comes from.
  return (
    <div data-testid="planned-route-row" className="vt-route-row">
      <div className="vt-route-seg" role="group" aria-label="Routes drawn on the map">
        <button
          className={`vt-route-opt vt-route-opt-plan${on ? " on" : ""}`}
          aria-pressed={on}
          data-vt-plan-toggle
          title={plan?.filed && tip ? tip : "Planned route — gray 3D curtain from where the aircraft is now to its destination (FILED = filed flight plan · PREDICTED = estimated route)"}
          onClick={onToggle}
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" aria-hidden>
            <path d="M4 18c4-1 5-8 9-9s5 3 7-3" strokeDasharray="3 3" /><circle cx="20" cy="6" r="2" />
          </svg>
          <span className="vt-route-opt-text">
            <span className="vt-route-opt-l">{on ? "Planned route" : "Planned route · off"}</span>
            <span className="vt-route-opt-s">filed plan</span>
          </span>
        </button>
        {flown && (
          <button
            className={`vt-route-opt vt-route-opt-flown${flown.shown ? " on" : ""}`}
            aria-pressed={flown.shown}
            data-vt-flown-toggle
            title="Flown track — the colored curtain of where this aircraft actually flew (our own ADS-B archive + live fixes)"
            onClick={flown.onToggle}
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" aria-hidden>
              <path d="M3 17c4 0 5-9 9-9s5 6 9 6" />
            </svg>
            <span className="vt-route-opt-text">
              <span className="vt-route-opt-l">{flown.shown ? "Flown track" : "Flown track · off"}</span>
              <span className="vt-route-opt-s">our ADS-B archive</span>
            </span>
          </button>
        )}
      </div>
      {lines.length > 0 && (
        <div data-vt-plan-provenance title={tip} className="vt-route-prov">
          {lines}
        </div>
      )}
    </div>
  );
}
