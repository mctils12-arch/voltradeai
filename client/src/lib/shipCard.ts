// The ship card, written from the ship's own row in the vessel feed.
//
// ONLY WHAT IT SENDS. A ship opened from the search is known by name, number,
// type and place; its speed, heading and destination are not known until its
// row arrives, and the card says so instead of "0°" or "not broadcast". A ship
// that sends no heading but a course shows the course, under that name.
//
// WHILE THE CARD IS OPEN it is written again from the newest row
// (lib/liveCard.ts), so speed, heading and size follow the ship and the unit
// setting. When the ship leaves the view the feed stops listing it; ShipFeed
// keeps its last row, so the card and the way back to it (the edge arrow) stay.
//
// Hermetic: `npx tsx --test client/src/lib/shipCard.test.ts`.

import { VESSEL_CLASS_LABEL, classifyVessel } from "./mapIcons";
import { mmsiFlag } from "./mmsiFlag";
import { shipModelLabel } from "./models/shipTypes";
import { SOG_OFF_SCALE } from "./vesselLine";
import { fmtMeters } from "./units";
import type { CardFace } from "./liveCard";
import type { VesselRow } from "./vesselLayer";

/** a row of GET /api/data/vessels */
export interface ShipRow extends VesselRow { destination?: string | null; /** how old its report was when the server answered, seconds */ age?: number | null }

/** what a tap or a search result knows of a ship before its row is found */
export interface ShipSeed { mmsi: string; name: string; shiptype?: number | null; lat: number; lon: number }

export class ShipFeed {
  private rows: readonly ShipRow[] = [];
  private id: string | null = null;
  private last: ShipRow | null = null;

  /** a new answer of the vessel feed */
  take(rows: readonly ShipRow[]): void {
    this.rows = rows;
    if (this.id) this.last = this.find(this.id) ?? this.last;
  }
  find(mmsi: string): ShipRow | null {
    return this.rows.find((r) => String(r.mmsi) === mmsi) ?? null;
  }
  /** follow this ship: its newest row, kept when it leaves the view */
  watch(mmsi: string): void {
    if (this.id !== mmsi) this.last = null;
    this.id = mmsi;
    this.last = this.find(mmsi) ?? this.last;
  }
  row(mmsi: string): ShipRow | null { return this.id === mmsi ? this.last : null; }
}

const known = (v: number | null | undefined, below: number): number | null =>
  v != null && Number.isFinite(Number(v)) && Number(v) >= 0 && Number(v) < below ? Number(v) : null;

/** Where the bow points when the ship says so, else its course, else nothing. */
export function shipBearing(r: Pick<ShipRow, "hdg" | "cog"> | null): { label: "Heading" | "Course"; deg: number | null } {
  const h = known(r?.hdg, 360), c = known(r?.cog, 360);
  return h == null && c != null ? { label: "Course", deg: c } : { label: "Heading", deg: h };
}

export function shipCardFace(seed: ShipSeed, row: ShipRow | null): Required<Pick<CardFace, "title" | "subtitle" | "body" | "stats">> {
  const type = row?.shiptype ?? seed.shiptype ?? null, len = row?.len ?? null, beam = row?.beam ?? null;
  const name = String(row?.name || seed.name || seed.mmsi).trim();
  const flag = mmsiFlag(seed.mmsi), at = shipBearing(row), kts = known(row?.sog, SOG_OFF_SCALE);
  return {
    title: name,
    // class and flag stand here in full, so they need no box below
    subtitle: [VESSEL_CLASS_LABEL[classifyVessel(type)] || "Vessel", `MMSI ${seed.mmsi}`, flag].filter(Boolean).join(" · "),
    // knots stay knots in both unit systems (lib/units.ts)
    stats: [
      { label: "Speed kt", value: kts != null ? String(Math.round(kts)) : "—" },
      { label: at.label, value: at.deg != null ? `${Math.round(at.deg) % 360}°` : "—" },
    ],
    body: [
      row ? (row.destination ? `Destination, as the ship sends it: ${row.destination}` : "Destination: the ship sends none")
        : "Speed, heading and destination are not known yet: they come with this ship's next report.",
      len ? `Size, as the ship sends it: ${fmtMeters(len)} long${beam ? `, ${fmtMeters(beam)} wide` : ""}` : null,
      `On the map in 3D: ${shipModelLabel(type, name, len, beam)}.`,
    ].filter(Boolean).join("\n"),
  };
}
