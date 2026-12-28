// "Replay this voyage" on the ship card (2026-12-10) — the ship half of the
// owner's replay entry point ("Replay is reached from a plane's or ship's
// card"); the plane card's "Replay this flight" is the pattern: the same chip,
// the same row, the same fold-to-pill on click.
//
// The voyage is what the card's own track read returned (lib/replay/
// voyageReplay.ts summarizeCardVoyage) — no second read. Until that read
// lands there is no control; with no voyage it is disabled and says why.

import { Play } from "lucide-react";
import { openReplay } from "@/lib/replay/openReplay";
import { voyageReplayAsk, voyageReplayTitle, type CardVoyageSummary } from "@/lib/replay/voyageReplay";

export function VoyageReplayRow(props: {
  mmsi: string;
  voyage: (CardVoyageSummary & { id: string }) | null | undefined;
  /** the card folds to its pill so the replay is on screen */
  onOpened: () => void;
}): JSX.Element | null {
  const v = props.voyage && props.voyage.id === props.mmsi ? props.voyage : null;
  if (!v) return null;
  const ask = voyageReplayAsk(props.mmsi, v, Date.now() / 1000);
  return (
    <div className="vt-card-trips" data-testid="vessel-replay">
      <div className="vt-card-trips-actions">
        <button className="vt-satfinder-chip vt-replay-flight-chip" data-vt-replay-voyage disabled={!ask.ok}
                title={ask.ok ? voyageReplayTitle(ask) : ask.reason}
                onClick={() => {
                  if (!ask.ok) return;
                  const res = openReplay(ask.ask);
                  if (!res.ok) { console.warn(`[replay voyage] refused: ${res.error}`); return; }
                  props.onOpened();
                }}>
          {ask.ok ? <><Play size={12} aria-hidden className="vt-btn-icon" />Replay this voyage</> : ask.reason}
        </button>
      </div>
    </div>
  );
}
