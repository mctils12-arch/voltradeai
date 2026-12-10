// "Take me there" on an airline (2026-12-10; GridVision overhaul Workstream
// C item 4). Lives in the legend under the airline chips. Picking a chip
// still filters the map's rows (airFilter.ts); this asks the server where
// that airline's callsigns are WORLDWIDE (GET /api/data/aircraft/group, the
// snapshot the server already holds), clusters them (fleetClusters.ts) and
// flies to the densest cluster. "Next cluster" steps through the rest.
// The camera moves only on the user's pick or tap, through the parent's
// onFly (map.easeTo) — never from a map event (Law I).
import { memo, useEffect, useRef, useState } from "react";
import { buildFleetNav, clusterLabel, fetchFleetGroup, fleetNote, flyTargetOf, type FleetNav, type FlyTarget } from "@/lib/air/fleetGroupNav";

export interface AirlineGroupNavProps {
  /** the chosen callsign prefix (null: no airline picked) */
  prefix: string | null;
  onFly: (t: FlyTarget) => void;
}

type State =
  | { kind: "idle" }
  | { kind: "loading"; prefix: string }
  | { kind: "error"; prefix: string }
  | { kind: "ready"; nav: FleetNav; index: number };

function viewportMinPx(): number {
  try { return Math.min(window.innerWidth, window.innerHeight); } catch { return 800; }
}

export const AirlineGroupNav = memo(function AirlineGroupNav({ prefix, onFly }: AirlineGroupNavProps) {
  const [st, setSt] = useState<State>({ kind: "idle" });
  const flyRef = useRef(onFly);
  flyRef.current = onFly;
  useEffect(() => {
    if (!prefix) { setSt({ kind: "idle" }); return; }
    const ac = new AbortController();
    setSt({ kind: "loading", prefix });
    void fetchFleetGroup(prefix, { signal: ac.signal }).then((ans) => {
      if (ac.signal.aborted) return;
      if (!ans) { setSt({ kind: "error", prefix }); return; }
      const nav = buildFleetNav(ans);
      setSt({ kind: "ready", nav, index: 0 });
      // the user's pick: fly to where most of them are
      const t = flyTargetOf(nav, 0, viewportMinPx());
      if (t) flyRef.current(t);
    });
    return () => ac.abort();
  }, [prefix]);

  if (st.kind === "idle") return null;
  if (st.kind === "loading") {
    return <span className="vt-legend-note" role="status" data-testid="fleet-nav-note">Finding {st.prefix}* callsigns worldwide…</span>;
  }
  if (st.kind === "error") {
    return <span className="vt-legend-note" role="status" data-testid="fleet-nav-note">The worldwide snapshot could not be read for {st.prefix}*; the map still filters the planes in view.</span>;
  }
  const { nav, index } = st;
  const many = nav.clusters.length > 1;
  const step = () => {
    const next = (index + 1) % nav.clusters.length;
    setSt({ kind: "ready", nav, index: next });
    const t = flyTargetOf(nav, next, viewportMinPx());
    if (t) onFly(t);
  };
  return (
    <div className="vt-fleet-nav" data-testid="fleet-nav">
      {nav.clusters.length > 0 && (
        <div className="vt-fleet-nav-row">
          <span className="vt-fleet-nav-count" data-testid="fleet-nav-label">{clusterLabel(nav, index)}</span>
          {many && (
            <button type="button" className="vt-satfinder-chip vt-fleet-nav-next" data-testid="fleet-nav-next" onClick={step}
                    aria-label={`Next cluster of ${nav.prefix} planes`}>
              Next cluster ›
            </button>
          )}
        </div>
      )}
      <span className="vt-legend-note" role="status" data-testid="fleet-nav-note">{fleetNote(nav)}</span>
    </div>
  );
});
