// One way to push a polled payload into a GeoJSON source that costs nothing
// when the payload did not change (2026-12-08).
//
// WHY: source.setData is never free, even with identical data. MapLibre
// re-sends the whole collection to its worker, re-tiles it and reloads every
// tile of the source; with 3D terrain on, each of those tile reloads frees
// the terrain texture under it, so every draped layer (imagery, boundaries,
// fills, lines) is baked again. A layer that polls each minute and gets the
// same answer was paying that each minute.
//
// HOW: the source remembers the JSON text of what it last received. A write
// with the same text is skipped. The memory is keyed on the source object
// (WeakMap), so removing a source forgets it and a re-added source starts
// clean. Nothing is thinned or delayed: a payload that differs by one
// character is written at once.
//
// COST of asking: one JSON.stringify of the payload per poll (about 1 ms per
// 100 KB) and that text held in memory, one copy per source. Use it for
// sources that are polled; a source written once at load gains nothing.
//
// FUTURE LAYERS: a polled GeoJSON layer calls writeSourceData instead of
// src.setData, and noteSourceData after addSource. Nothing else is needed.

import { bump } from "../render/perfMetrics.js";

/** the part of a MapLibre GeoJSON source this needs */
export interface WritableSource {
  setData(data: unknown): unknown;
}

/** perfMetrics counters: writes that reached MapLibre, writes skipped as unchanged, and
 *  writes held back because the change could not yet be seen (lib/livePoints (d)) */
export const SOURCE_WRITE_METRIC = { written: "source.write", skipped: "source.write.skipped", held: "source.write.held" } as const;

const lastText = new WeakMap<object, string>();

/**
 * Record what a source was CREATED with (the `data` handed to addSource), so
 * the first refresh after it can be skipped too when nothing changed.
 */
export function noteSourceData(src: unknown, data: unknown): void {
  if (src && typeof src === "object") lastText.set(src, JSON.stringify(data));
}

/**
 * setData, unless `data` is what this source already holds.
 * Returns true when MapLibre was written to, false when the write was skipped.
 */
export function writeSourceData(src: WritableSource, data: unknown): boolean {
  const text = JSON.stringify(data);
  if (lastText.get(src) === text) {
    bump(SOURCE_WRITE_METRIC.skipped);
    return false;
  }
  src.setData(data);
  lastText.set(src, text);
  bump(SOURCE_WRITE_METRIC.written);
  return true;
}
