// PastFlightBar.tsx: "Past flight · AAL3196 · Dec 22, 2:30 PM" and the one way back (2026-12-28).
//
// Mike, with a past flight on the map: "Then how do I go back to normal the live plane after the flight log
// there is no way". The way was to press the same row again, which nothing said, and it left the view and the
// time bar in the past. This line stands over the map, and on the card under Watch and Follow, for as long as
// a past flight shows; its button (and Escape) puts everything back at once (datamap.tsx backToLiveRef).

import React from "react";

/** "Dec 22, 2:30 PM", in the viewer's own words and zone */
export function pastFlightWhen(startSec: number, locale?: string, timeZone?: string): string {
  return new Date(startSec * 1000)
    .toLocaleString(locale, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZone })
    .replace(/\u202f/g, " ");
}

/** the number that flight flew under. A plane changes numbers from one leg to the next, so the card's title (the
 *  number it has now) is never put on an old flight; with none recorded, the plane is named by its registration */
export function pastFlightName(trip: { callsigns?: (string | null)[] | null } | null | undefined, reg?: string | null): string {
  const own = [...new Set((trip?.callsigns ?? []).map((c) => (c || "").trim()).filter(Boolean))];
  return own.length ? own.join(" / ") : reg || "number not recorded";
}

export default function PastFlightBar({ name, startSec, onBack, where }: {
  name: string; startSec: number; onBack: () => void; where: "map" | "card";
}) {
  return (
    <div className={`vt-past-flight vt-past-flight-${where}`} data-vt-past-flight={where}
         role={where === "map" ? "status" : undefined}>
      {/* breaks between the flight and its time, never inside either */}
      <span className="vt-past-flight-line">
        <span><b>Past flight</b>{" · "}{name}</span> <span className="vt-past-flight-when">{pastFlightWhen(startSec)}</span>
      </span>
      <button className="vt-past-flight-back" data-vt-back-to-live onClick={onBack}
              title="Back to where the plane is now (Esc)">
        Back to live
      </button>
    </div>
  );
}
