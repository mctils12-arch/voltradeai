// NO SIGNAL: THE FILED PLAN (owner, Dec 2026: "when a searched aircraft has no
// ADS-B signal, look up whether a flight plan is filed and show its route/ETA
// instead"). Two small readers of the planned-route store (PlannedRoute.tsx owns
// the one fetch and the map drawing; nothing is fetched here):
//   NoSignalPlan     on the card, in the place of the four live readouts, which
//                    can only be dashes without a signal: the route, when it
//                    leaves, its ETA, and that this is a plan, not a position;
//   NoSignalBarText  the same in one line on a phone's folded bar.
// Both fall back to the Find answer that opened the card until the store has the
// plan, and both give way to the live readouts (kept mounted: the flight clock
// writes them through refs) as soon as the store's plan is no longer a filed,
// not-live one. Times follow the site-wide time setting.

import { useEffect, useState, useSyncExternalStore, type ReactNode } from "react";
import { M_PER_FT, fmtMeters, subscribeUnits } from "@/lib/units";
import { fmtAge, getTimeMode, subscribeTimeMode, zoneAt } from "@/lib/timeDisplay";
import { planRouteText } from "@/lib/air/flightPlan";
import { NOT_LIVE_BADGE, NOT_LIVE_NOTE, arrivalLine, departureLine, filedBarText, type FiledTimes } from "@/lib/air/filedPlan";
import type { PlanRouteStore } from "@/lib/air/planRouteController";

/** what the Find answer already said, shown until the route itself arrives */
export interface NoSignalSeed { route: string; times: FiledTimes; cruiseAltFt: number | null }

interface Shown { route: string | null; times: FiledTimes; cruiseAltFt: number | null; destZone: string | null }

function useShown(store: PlanRouteStore, active: boolean, seed: NoSignalSeed | null | undefined): Shown | null {
  const st = useSyncExternalStore(store.subscribe, store.get, store.get);
  useSyncExternalStore(subscribeTimeMode, getTimeMode, getTimeMode);
  const [, tick] = useState(0);
  const p = st.plan;
  const shown: Shown | null = !active ? null
    : p?.filed ? { route: planRouteText(p) ?? seed?.route ?? null, times: p.filed, cruiseAltFt: p.cruiseAltEstimated ? null : p.cruiseAltFt, destZone: p.destination ? zoneAt(p.destination.lat, p.destination.lon) : null }
      : !p && seed ? { route: seed.route, times: seed.times, cruiseAltFt: seed.cruiseAltFt, destZone: null }
        : null;
  const on = !!shown;
  useEffect(() => {
    if (!on) return;
    const iv = window.setInterval(() => tick((n) => n + 1), 10_000); // "in 38 min"
    const off = subscribeUnits(() => tick((n) => n + 1));
    return () => { window.clearInterval(iv); off(); };
  }, [on]);
  return shown;
}

export function NoSignalPlan({ store, active, seed, children }: {
  store: PlanRouteStore; active: boolean; seed?: NoSignalSeed | null; children: ReactNode;
}) {
  const s = useShown(store, active, seed);
  const now = Date.now();
  const dep = s ? departureLine(s.times, now) : null;
  const arr = s ? arrivalLine(s.times, now, { destZone: s.destZone }) : null;
  return (
    <>
      {s && arr && (
        <section className="vt-nosig" data-testid="no-signal-plan" aria-label="Filed flight plan, no live signal">
          <div className="vt-nosig-badge">{NOT_LIVE_BADGE}</div>
          {s.route && <div className="vt-nosig-route">{s.route}</div>}
          <dl className="vt-nosig-times">
            {dep && <div><dt>{dep.label}</dt><dd>{dep.value}</dd></div>}
            <div><dt>{arr.label}</dt><dd data-testid="no-signal-eta">{arr.value}</dd></div>
            {s.cruiseAltFt != null && <div><dt>Filed altitude</dt><dd>{fmtMeters(s.cruiseAltFt * M_PER_FT)}</dd></div>}
          </dl>
          <p className="vt-nosig-note">
            {NOT_LIVE_NOTE}
            {s.times.updatedMs != null && ` Plan updated ${fmtAge(now - s.times.updatedMs)} ago.`}
          </p>
        </section>
      )}
      <div hidden={!!s}>{children}</div>
    </>
  );
}

export function NoSignalBarText({ store, active, seed, children }: {
  store: PlanRouteStore; active: boolean; seed?: NoSignalSeed | null; children: ReactNode;
}) {
  const s = useShown(store, active, seed);
  return (
    <>
      {s && (
        <span className="vt-bar-stats" data-testid="no-signal-bar">
          {filedBarText(s.route, s.times, Date.now(), { destZone: s.destZone })}
        </span>
      )}
      <span hidden={!!s} style={s ? undefined : { display: "contents" }}>{children}</span>
    </>
  );
}
