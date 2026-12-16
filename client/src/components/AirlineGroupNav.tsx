// "Take me there" on an airline (2026-12-10; GridVision overhaul Workstream
// C item 4). Lives in the legend under the airline chips. Picking a chip
// still filters the map's rows (airFilter.ts); this asks the server where
// that airline's callsigns are WORLDWIDE (GET /api/data/aircraft/group, the
// snapshot the server already holds), clusters them (fleetClusters.ts) and
// flies to the densest cluster. "Next cluster" steps through the rest.
// The camera moves only on the user's pick or tap, through the parent's
// onFly (map.easeTo) — never from a map event (Law I), and never because the
// Legend mounted again with an airline still picked (isUsersPick).
import { memo, useEffect, useRef, useState } from "react";
import { buildFleetNav, claimFleetFly, clusterLabel, fetchFleetGroupShared, fleetNote, fleetStepWords, flyTargetOf, isUsersPick, nextFleetStep, type FleetNav, type FlyTarget } from "@/lib/air/fleetGroupNav";

export interface AirlineGroupNavProps {
  /** the chosen callsign prefix (null: no airline picked) */
  prefix: string | null;
  onFly: (t: FlyTarget) => void;
}

type State =
  | { kind: "idle" }
  | { kind: "loading"; prefix: string }
  | { kind: "error"; prefix: string }
  | { kind: "ready"; nav: FleetNav; index: number; flown: boolean };

function viewportMinPx(): number {
  try { return Math.min(window.innerWidth, window.innerHeight); } catch { return 800; }
}

export const AirlineGroupNav = memo(function AirlineGroupNav({ prefix, onFly }: AirlineGroupNavProps) {
  const [st, setSt] = useState<State>({ kind: "idle" });
  const flyRef = useRef(onFly);
  flyRef.current = onFly;
  // a prefix that changed while this control was on screen is the user's
  // pick; the prefix it mounted with is not (the Legend reopening must not
  // move the camera)
  const mountPrefixRef = useRef(prefix);
  const changedRef = useRef(false);
  useEffect(() => {
    if (prefix !== mountPrefixRef.current) changedRef.current = true;
    const picked = isUsersPick(mountPrefixRef.current, prefix, changedRef.current);
    if (!prefix) { setSt({ kind: "idle" }); return; }
    const ac = new AbortController();
    setSt({ kind: "loading", prefix });
    // one request shared with any other airline control on screen (the
    // Legend's and the search sheet's), and one camera move for the pick
    void fetchFleetGroupShared(prefix, { signal: ac.signal }).then((ans) => {
      if (ac.signal.aborted) return;
      if (!ans) { setSt({ kind: "error", prefix }); return; }
      const nav = buildFleetNav(ans);
      // the user's pick: fly to where most of them are. Mounted on an
      // airline already picked: show the count and wait for the tap.
      const t = picked ? flyTargetOf(nav, 0, viewportMinPx()) : null;
      setSt({ kind: "ready", nav, index: 0, flown: !!t });
      if (t && claimFleetFly(ans)) flyRef.current(t);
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
  const { nav, index, flown } = st;
  const words = fleetStepWords({ index, flown }, nav.clusters.length);
  const step = () => {
    const next = nextFleetStep({ index, flown }, nav.clusters.length);
    setSt({ kind: "ready", nav, index: next.index, flown: next.flown });
    const t = flyTargetOf(nav, next.index, viewportMinPx());
    if (t) onFly(t);
  };
  return (
    <div className="vt-fleet-nav" data-testid="fleet-nav">
      {nav.clusters.length > 0 && (
        <div className="vt-fleet-nav-row">
          <span className="vt-fleet-nav-count" data-testid="fleet-nav-label">{clusterLabel(nav, index)}</span>
          {words && (
            <button type="button" className="vt-satfinder-chip vt-fleet-nav-next" data-testid="fleet-nav-next" onClick={step}
                    aria-label={flown ? `Next cluster of ${nav.prefix} planes` : `Go to where most ${nav.prefix} planes are`}>
              {words}
            </button>
          )}
        </div>
      )}
      <span className="vt-legend-note" role="status" data-testid="fleet-nav-note">{fleetNote(nav)}</span>
    </div>
  );
});
