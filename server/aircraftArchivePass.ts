/**
 * aircraftArchivePass.ts — ONE streaming pass over the aircraft position
 * archive (<base>/aircraft/*.jsonl[.gz]), each line parsed once and handed to
 * every visitor (2026-12-09, cold-scan [REPAIR]).
 *
 * Before this, aircraftEntities.distinctArchivedAircraft (the /hexes list)
 * and fleetUtilization.buildFleetSeries (the fleet series) each read and
 * parsed the whole 30-day archive on their own, and each ran inside the first
 * request after a boot: production 2026-12-09 measured 26 s to the first byte
 * on both routes. Both now use this pass; aircraftArchiveWarm.ts runs it once
 * for both in the background.
 *
 * Same reading discipline as the two scans it replaces: gz-aware streaming
 * (never a whole file in memory), files in name order, a truncated or corrupt
 * file ends that file's lines and never the process, and a missing directory
 * is an empty pass. Between files it yields one event-loop turn.
 */
import fs from "fs";
import path from "path";
import readline from "readline";
import { openFileStream } from "./gunzipStream";
import { lineFilter } from "./hiddenAircraft";

/** One parsed archive line. Visitors check the fields they need. */
export type ArchiveRecord = Record<string, unknown>;
export type ArchiveVisitor = (r: ArchiveRecord) => void;

const yieldToLoop = (): Promise<void> => new Promise<void>((resolve) => setImmediate(resolve));

/** The archive's hour files in name order (= time order), or [] without a directory. */
export function aircraftArchiveFiles(base: string): string[] {
  const dir = path.join(base, "aircraft");
  try {
    return fs.readdirSync(dir).filter((f) => f.endsWith(".jsonl") || f.endsWith(".jsonl.gz")).sort()
      .map((f) => path.join(dir, f));
  } catch {
    return []; // no archive directory: an empty pass
  }
}

function passFile(fp: string, visitors: ArchiveVisitor[], counts: { lines: number }): Promise<void> {
  const may = lineFilter(); // planes on the FAA's private list are not in the lists built here
  return new Promise((resolve) => {
    try {
      // gunzip joined by stream.pipeline (server/gunzipStream.ts): a read failing part-way is an 'error' on `stream`, never uncaught
      const stream = openFileStream(fp);
      const rl = readline.createInterface({ input: stream, crlfDelay: Infinity });
      rl.on("line", (l) => {
        if (!l.trim() || (may && !may(l))) return;
        let r: unknown;
        try { r = JSON.parse(l); } catch { return; }
        if (!r || typeof r !== "object") return;
        counts.lines++;
        for (const v of visitors) v(r as ArchiveRecord);
      });
      rl.on("close", () => resolve());
      stream.on("error", () => resolve());
      // readline.Interface re-emits a piped-in stream's error on ITSELF too
      // (separate from stream.on("error", ...) above) — unlistened, that
      // crashes the whole process on a truncated/corrupt .gz. See
      // datacoreArchive.ts's streamJsonlLines for the full writeup.
      rl.on("error", () => resolve());
    } catch { resolve(); }
  });
}

/** Stream every archive file once, calling each visitor on each parsed line. */
export async function passAircraftArchive(base: string, visitors: ArchiveVisitor[]): Promise<{ files: number; lines: number }> {
  return passAircraftFiles(aircraftArchiveFiles(base), visitors);
}

/** The same pass over a named list of files (the weekly fold before rollup). */
export async function passAircraftFiles(files: string[], visitors: ArchiveVisitor[]): Promise<{ files: number; lines: number }> {
  const counts = { lines: 0 };
  for (const fp of files) {
    await passFile(fp, visitors, counts);
    await yieldToLoop();
  }
  return { files: files.length, lines: counts.lines };
}
