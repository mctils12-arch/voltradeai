// PastFlightBar.tsx: "Past flight · AAL3196 · Dec 22, 2:30 PM" and the one way back (2026-12-28).
//
// Mike, with a past flight on the map: "Then how do I go back to normal the live plane after the flight log
// there is no way". The way was to press the same row again, which nothing said, and it left the view and the
// time bar in the past. This line stands over the map, and on the card under Watch and Follow, for as long as
// a past flight shows; its button (and Escape) puts everything back at once (datamap.tsx backToLiveRef).
// A plane opened from the watch list may not be flying at all: then there is no live plane to go back to, the
// line says so, and the button gives back the map as it was.

import React from "react";
import type { PastSkyState } from "@/lib/air/pastSky";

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

/** what the card says of the planes around it: a count, or plainly that there are none to show */
export function pastSkyLine(sky: PastSkyState | null): string | null {
  if (!sky) return null;
  if (sky.status === "loading") return "Loading the planes around it…";
  if (sky.status === "shown") return sky.seen > sky.shown ? `${sky.shown} of the ${sky.seen.toLocaleString()} planes recorded around it` : `${sky.shown} recorded planes around it`;
  return "The planes around it aren't recorded for this day.";
}

export default function PastFlightBar({ name, startSec, onBack, where, flying = true, state = "shown", about, note, sky = null, credit = null }: {
  name: string; startSec: number; onBack: () => void; where: "map" | "card";
  /** the plane has a live position to go back to */
  flying?: boolean;
  state?: "loading" | "shown" | "failed";
  /** "MIA to LGA · 2 h 26 min" */
  about?: string | null;
  /** what its record lacks */
  note?: string | null;
  sky?: PastSkyState | null;
  credit?: { text: string; url: string } | null;
}) {
  const words = state === "loading" ? "Loading this flight…" : state === "failed" ? "This flight's track could not be read just now." : null;
  const around = state === "shown" ? pastSkyLine(sky) : null;
  return (
    <div className={`vt-past-flight vt-past-flight-${where}`} data-vt-past-flight={where}
         role={where === "map" ? "status" : undefined}>
      {/* breaks between the flight and its time, never inside either */}
      <span className="vt-past-flight-line">
        <span><b>Past flight</b>{" · "}{name}</span> <span className="vt-past-flight-when">{pastFlightWhen(startSec)}</span>
        {!flying && <span className="vt-past-flight-when">Not flying now</span>}
      </span>
      <button className="vt-past-flight-back" data-vt-back-to-live onClick={onBack}
              title={flying ? "Back to where the plane is now (Esc)" : "Back to the map as it was (Esc)"}>
        {flying ? "Back to live" : "Back to the map"}
      </button>
      {where === "card" && (about || words || note || around || credit) && (
        <div className="vt-past-flight-more" data-vt-past-flight-more>
          {about && <span className="vt-past-flight-about">{about}</span>}
          {words && <span>{words}</span>}
          {state === "shown" && note && <span>{note}</span>}
          {around && <span>{around}</span>}
          {credit && <a href={credit.url} target="_blank" rel="noreferrer">{credit.text}</a>}
        </div>
      )}
    </div>
  );
}
