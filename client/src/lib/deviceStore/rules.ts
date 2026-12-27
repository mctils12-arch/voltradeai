// deviceStore/rules.ts — WHICH map files the visitor's own device keeps, and
// under what name (2026-12-27).
//
// WHY (measured, research/device_tile_store_2026-12-27.md): files that never
// change were asked for again on every visit.
//   - 3D terrain comes from a public bucket that sends no Cache-Control, so the
//     browser asks again for every tile it already holds.
//   - Our own tile archives are read in byte ranges. On Chrome for Windows the
//     pmtiles library turns the browser's cache OFF for those reads (a Chrome
//     bug it works around), so a Windows computer kept none of them, ever.
//
// THE RULE: a file is kept only when its address can never mean different
// bytes later. That is: a version in the address (`?v=`), a content hash in
// the name, or a finished survey (terrain model, NASA planet mosaics).
// Everything else goes to the network untouched. NEVER kept:
//   - anything under /api/ (live data, and anything tied to a signed-in person),
//   - pages and scripts (the browser's own cache already holds hashed scripts),
//   - the Esri satellite picture: its terms for keeping copies on a device are
//     not cleared, so it stays in the browser's ordinary cache as before.
//
// Pure: no browser objects. Unit-tested with
// `npx tsx --test client/src/lib/deviceStore/*.test.ts`.

export interface StoreRequest {
  method: string;
  url: string;
  /** the Range header, or null */
  range: string | null;
  /** Request.cache */
  cache?: string;
}

export interface StoreRule {
  /** the name it is kept under (address + byte range) */
  key: string;
  /** [first, last] byte asked for, or null for a whole file */
  range: [number, number] | null;
  /** keep the answer only if the server marked it as unchanging (our own ?v= addresses:
   *  a tab opened before a release asks for the old version and is sent the new file) */
  confirm: boolean;
  /** the page asked for a fresh copy: read the network and replace what is held */
  refresh: boolean;
}

const TERRAIN_HOST = "s3.amazonaws.com";
const TERRAIN_PATH = /^\/elevation-tiles-prod\/terrarium\/\d+\/\d+\/\d+\.png$/;
/** NASA Trek mosaics of other worlds: finished products, one address per tile */
const PLANET_HOST = "trek.nasa.gov";
const PLANET_PATH = /^\/tiles\/(Moon|Mars|Mercury|Venus)\/.+\.(jpg|jpeg|png)$/;

/** `<id>_<YYYYMMDD>t<HHMMSS>z_<8 hex>.pmtiles` — same shape as server/tileCacheControl.ts */
const CONTENT_NAMED = /^\/tiles-r2\/[a-z0-9_]+_\d{8}t\d{6}z_[0-9a-f]{8}\.pmtiles$/;
/** 3D city pieces carry their hash in the name (scripts/city3d) */
const HASHED_PIECE = /^\/(city3d|tiles-r2\/city3d)\/.+-[0-9a-f]{10}\.(bin|webp)$/;
/** folders whose files may carry `?v=<8 hex>` (lib/fileVersions.ts) */
const VERSIONED = /^\/(tiles|tiles-r2|cables|airspace|datacenters|platforms|ocean|tz|space|models)\/[^?]+$/;
const VERSION = /^[0-9a-f]{8}$/;

export function parseRange(h: string | null): [number, number] | null {
  const m = h ? /^bytes=(\d+)-(\d+)$/.exec(h.trim()) : null;
  if (!m) return null;
  const a = Number(m[1]), b = Number(m[2]);
  return Number.isSafeInteger(a) && Number.isSafeInteger(b) && b >= a ? [a, b] : null;
}

/** Is this address one whose bytes can never change? */
export function isUnchanging(u: URL, origin: string): boolean {
  if (u.origin === origin) {
    if (CONTENT_NAMED.test(u.pathname) || HASHED_PIECE.test(u.pathname)) return true;
    return VERSIONED.test(u.pathname) && VERSION.test(u.searchParams.get("v") ?? "");
  }
  if (u.protocol !== "https:") return false;
  if (u.hostname === TERRAIN_HOST) return TERRAIN_PATH.test(u.pathname);
  if (u.hostname === PLANET_HOST) return PLANET_PATH.test(u.pathname);
  return false;
}

/** How to keep this request, or null to leave it entirely to the network. */
export function storeRule(req: StoreRequest, origin: string): StoreRule | null {
  if (req.method !== "GET") return null;
  let u: URL;
  try { u = new URL(req.url); } catch { return null; }
  if (!isUnchanging(u, origin)) return null;
  const range = parseRange(req.range);
  // an open-ended or multi-part range is not something we can answer from the store
  if (req.range && !range) return null;
  const v = u.searchParams.get("v");
  const base = `${u.origin}${u.pathname}${v ? `?v=${v}` : ""}`;
  const key = range ? `${base}${v ? "&" : "?"}bytes=${range[0]}-${range[1]}` : base;
  return { key, range, confirm: u.origin === origin, refresh: req.cache === "reload" };
}
