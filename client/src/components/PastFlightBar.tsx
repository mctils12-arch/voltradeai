// PastFlightBar.tsx: "Past flight · AAL2674 · Dec 22, 2:30 PM" and the one way back (2026-12-28).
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

/** a card title without the drawn plane in front of it */
export const flightName = (title: string) => title.replace(/^✈\s*/, "");

export default function PastFlightBar({ name, startSec, onBack, where }: {
  name: string; startSec: number; onBack: () => void; where: "map" | "card";
}) {
  // the card's header already says which plane
  const parts = where === "map" ? [flightName(name), pastFlightWhen(startSec)] : [pastFlightWhen(startSec)];
  return (
    <div className={`vt-past-flight vt-past-flight-${where}`} data-vt-past-flight={where}
         role={where === "map" ? "status" : undefined}>
      <span className="vt-past-flight-line"><b>Past flight</b>{" · "}{parts.join(" · ")}</span>
      <button className="vt-past-flight-back" data-vt-back-to-live onClick={onBack}
              title="Back to where the plane is now (Esc)">
        Back to live
      </button>
    </div>
  );
}
