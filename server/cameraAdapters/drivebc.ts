/**
 * BC HighwayCams (British Columbia Ministry of Transportation and Transit,
 * DriveBC) — the province's highway webcams as published in the BC Data
 * Catalogue under the Open Government Licence – British Columbia:
 *   dataset  https://catalogue.data.gov.bc.ca/dataset/bc-highwaycams
 *   catalog  .../resource/a9d52d85-8402-4ce7-b2ac-a2779837c48a/download/webcams.csv
 *   images   https://www.drivebc.ca/images/{id}.jpg
 * BC HighwayCam Terms of Use (images.drivebc.ca/bchighwaycam/pub/html/www/
 * terms.html): images "may be republished under the terms and conditions of
 * the Open Government License (OGL)". OGL-BC allows commercial use with the
 * attribution statement "Contains information licensed under the Open
 * Government Licence – British Columbia".
 *
 * HEADING: the CSV's `orientation` (N, NE, … NW) is the direction the
 * camera LOOKS — the row's caption says so in words ("…, looking
 * southeast." for orientation SE). Checked against all 1,045 captions in
 * the 2026-12-16 file: 1,003 agree, 26 have no "looking …" phrase, 16
 * differ — most by one compass point (NW vs "looking north"), a few by 90°
 * or more (NE vs "looking south"). It maps to the 8-point compass bearing;
 * where the caption's own "looking <direction>" contradicts it by MORE than
 * 45°, the two source fields conflict and the heading is treated as NOT
 * PUBLISHED (null) rather than guessed. A few cameras note "View may temporarily change when operators
 * monitor incidents" — their heading is the published home view.
 *
 * Not used: DriveBC's site JSON (www.drivebc.ca/api/webcams/) also carries a
 * nearby weather-station code, but it is the website's own undocumented
 * endpoint, so no readings are attached (sensors stay empty).
 */

import type { CameraAdapter, IngestedCamera } from "../cameras";

export const DRIVEBC_CSV_URL = "https://catalogue.data.gov.bc.ca/dataset/6b39a910-6c77-476f-ac96-7b4f18849b1c/resource/a9d52d85-8402-4ce7-b2ac-a2779837c48a/download/webcams.csv";

export const COMPASS8: Record<string, number> = { N: 0, NE: 45, E: 90, SE: 135, S: 180, SW: 225, W: 270, NW: 315 };

/** Minimal RFC 4180 CSV parse (quoted fields, doubled quotes, CRLF). Pure. */
export function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let f = "";
  let q = false;
  const t = text.replace(/^﻿/, "");
  for (let i = 0; i < t.length; i++) {
    const ch = t[i];
    if (q) {
      if (ch === '"') { if (t[i + 1] === '"') { f += '"'; i++; } else q = false; } else f += ch;
    } else if (ch === '"') q = true;
    else if (ch === ",") { row.push(f); f = ""; }
    else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && t[i + 1] === "\n") i++;
      row.push(f); f = "";
      if (row.length > 1 || row[0] !== "") rows.push(row);
      row = [];
    } else f += ch;
  }
  if (f !== "" || row.length) { row.push(f); rows.push(row); }
  return rows;
}

const CAPTION_DIR: Record<string, number> = { north: 0, northeast: 45, east: 90, southeast: 135, south: 180, southwest: 225, west: 270, northwest: 315 };

/** orientation -> heading, unless the caption's own "looking <dir>"
 *  contradicts it by more than 45° (then null). Pure. */
export function driveBcHeading(orientation: string, caption: string): number | null {
  const o = orientation.trim().toUpperCase();
  if (!(o in COMPASS8)) return null;
  const h = COMPASS8[o];
  const m = /looking\s+(north(?:east|west)?|south(?:east|west)?|east|west)/gi;
  let last: string | null = null;
  for (let x = m.exec(caption); x; x = m.exec(caption)) last = x[1].toLowerCase();
  if (last == null) return h;
  const d = Math.abs(((CAPTION_DIR[last] - h + 540) % 360) - 180);
  return d > 45 ? null : h;
}

export function parseDriveBc(csv: string): IngestedCamera[] {
  const rows = parseCsv(csv);
  if (rows.length < 2) return [];
  const h = rows[0].map((x) => x.trim());
  const col = (name: string) => h.indexOf(name);
  const I = { id: col("id"), name: col("camName"), img: col("links_imageURL"), hwy: col("highway_number"), cap: col("caption"), region: col("region_name"), or: col("orientation"), lat: col("latitude"), lon: col("longitude") };
  if (I.id < 0 || I.lat < 0 || I.lon < 0) return [];
  const out: IngestedCamera[] = [];
  const seen = new Set<string>();
  for (const r of rows.slice(1)) {
    const id = (r[I.id] || "").trim();
    if (!/^\d{1,6}$/.test(id) || seen.has(id)) continue;
    const lat = Number(r[I.lat]), lon = Number(r[I.lon]);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || (lat === 0 && lon === 0) || Math.abs(lat) > 90 || Math.abs(lon) > 180) continue;
    seen.add(id);
    const heading = driveBcHeading(r[I.or] || "", I.cap >= 0 ? r[I.cap] || "" : "");
    const img = (r[I.img] || "").trim();
    const hwy = (r[I.hwy] || "").trim();
    out.push({
      id: `drivebc:${id}`,
      source: "drivebc",
      source_id: id,
      name: (r[I.name] || "").trim() || `DriveBC camera ${id}`,
      src_lat: lat, src_lon: lon, lat, lon,
      snapped: false, snap_m: null, snap_ref: null,
      heading_deg: heading,
      heading_field: heading == null ? null : "orientation",
      road: { ref: hwy ? `BC ${hwy}` : null, travel_direction: null, locality: (r[I.region] || "").trim() || null },
      stream_url: null,
      in_service: true,
      still_update_s: null,
      sensors: [],
      record_at: null,
      still_url: /^https:\/\/www\.drivebc\.ca\/images\/\d+\.jpg$/.test(img) ? img : `https://www.drivebc.ca/images/${id}.jpg`,
    });
  }
  return out;
}

export const drivebcAdapter: CameraAdapter = {
  id: "drivebc",
  label: "BC HighwayCams (British Columbia, Canada)",
  credit: "DriveBC — BC Ministry of Transportation and Transit. Contains information licensed under the Open Government Licence – British Columbia",
  commercial_ok: true,
  terms_url: "https://www2.gov.bc.ca/gov/content/data/open-data/open-government-licence-bc",
  catalogTtlMs: 6 * 3_600_000, // the catalogue file changes rarely
  minStillIntervalMs: 120_000,
  stillRatePerSec: 2,
  stillBurst: 6,
  async fetchCatalog(fetchImpl) {
    const r = await fetchImpl(DRIVEBC_CSV_URL, { signal: AbortSignal.timeout(30_000), redirect: "follow" });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const cams = parseDriveBc(await r.text());
    if (cams.length === 0) throw new Error("BC HighwayCams CSV parsed to 0 cameras");
    return cams;
  },
};
