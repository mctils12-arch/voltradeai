// livePositionsStore.ts: the worldwide snapshot's rows, kept through a restart
// (2026-12-28).
//
// WHY. globalSnapshot.ts holds the latest fix of every plane in memory only, so
// every release (several a day) threw all of them away. The free feeds answer
// for one 250 nm disc at a time, so the map filled again over minutes, and a
// close-up view opened while a feed was making us wait had nothing to show at
// all: with no held row its answer is a 502 (aircraftViewportFirst.ts).
//
// WHAT. The rows are written to the data volume once a minute while they change,
// and once more when a release stops the process. At boot the rows whose fix is
// still under the snapshot's own age limit (10 min) go back in, each at ITS OWN
// fix time: the map shows their true age, dims them after 2 min as always and
// drops them at 10. Nothing is re-stamped, moved or guessed.
//
// WHAT IS NOT WRITTEN: an aircraft in the FAA's privacy program (laddRegistry.ts).
// It comes back when it is next heard.
//
// LICENCES. This is a working copy of what the map is showing, replaced every
// minute and useless after ten; it is not the aircraft archive and nothing sells
// or serves from it. In commercial mode the rows of a provider that mode may not
// ask are neither written nor read back.
//
// KILL SWITCH: LIVE_POSITIONS_KEEP=0 (default on).

import { loadSnapshot, saveSnapshot, snapshotDir } from "./derivedSnapshot";
import type { GlobalSnapshot, SnapRow } from "./globalSnapshot";
import { legacyCallAllowed } from "./providers/aircraft/index";

export const LIVE_POSITIONS_SNAPSHOT = "live_positions";
export const LIVE_POSITIONS_SAVE_MS = 60_000;
/** a saved fix dated further ahead of our clock than this is not believed */
export const LIVE_POSITIONS_MAX_AHEAD_MS = 60_000;

/** column order of a saved row */
const COLUMNS = ["hex", "lon", "lat", "altFt", "gsKt", "trk", "callsign", "type", "cat", "gnd", "reg", "src", "via", "seenAt"] as const;
const HEX_RE = /^~?[0-9a-f]{6}$/;

type Cell = string | number | null;

const toSaved = (r: SnapRow): Cell[] => COLUMNS.map((c) => (c === "gnd" ? (r.gnd ? 1 : 0) : r[c]));

/** One saved row back into a snapshot row, or null when it does not hold together. */
export function savedPosition(v: unknown): SnapRow | null {
  if (!Array.isArray(v) || v.length !== COLUMNS.length) return null;
  const at = (c: (typeof COLUMNS)[number]): unknown => v[COLUMNS.indexOf(c)];
  const num = (x: unknown): number | null => (typeof x === "number" && Number.isFinite(x) ? x : null);
  const text = (x: unknown): string | null => (typeof x === "string" && x ? x : null);
  const hex = text(at("hex")), src = text(at("src")), via = text(at("via"));
  const lon = num(at("lon")), lat = num(at("lat")), seenAt = num(at("seenAt"));
  if (!hex || !HEX_RE.test(hex) || !src || !via || lon == null || lat == null || seenAt == null) return null;
  if (Math.abs(lat) > 90 || Math.abs(lon) > 180) return null;
  return {
    hex, lon, lat, altFt: num(at("altFt")), gsKt: num(at("gsKt")), trk: num(at("trk")),
    callsign: text(at("callsign")), type: text(at("type")), cat: text(at("cat")), gnd: at("gnd") === 1,
    reg: text(at("reg")), src, via, seenAt,
  };
}

export function livePositionsKept(env: NodeJS.ProcessEnv = process.env): boolean {
  const v = String(env.LIVE_POSITIONS_KEEP ?? "1").trim().toLowerCase();
  return !(v === "0" || v === "false" || v === "off" || v === "no");
}

export interface LivePositionsHandle {
  status: () => {
    enabled: boolean;
    /** rows put back at boot; null = there was no usable copy */
    restored_at_boot: number | null;
    /** when that copy was written (unix ms) */
    restored_from: number | null;
    last_saved_at: number | null;
    rows_last_saved: number | null;
    save_errors: number;
  };
  /** write now if anything changed since the last write (the timer and SIGTERM call it) */
  save: () => boolean;
  stop: () => void;
}

export function keepLivePositions(snapshot: GlobalSnapshot, deps: {
  /** where the copy lives (default the data volume) */
  dir?: string;
  env?: NodeJS.ProcessEnv;
  now?: () => number;
  /** an aircraft whose position is never written */
  isPrivate: (hex: string, callsign: string | null, registration: string | null, src: string) => boolean;
  saveMs?: number;
}): LivePositionsHandle {
  const env = deps.env ?? process.env;
  const now = deps.now ?? Date.now;
  const dir = deps.dir ?? snapshotDir(env);
  const enabled = livePositionsKept(env);
  let restored: number | null = null;
  let restoredFrom: number | null = null;
  let savedVersion = -1;
  let lastSavedAt: number | null = null;
  let rowsSaved: number | null = null;
  let errors = 0;
  // one answer per provider: the licence does not change while the process runs
  const licence = new Map<string, boolean>();
  const allowed = (src: string): boolean => {
    let ok = licence.get(src);
    if (ok === undefined) licence.set(src, ok = legacyCallAllowed(src, env));
    return ok;
  };

  if (enabled) {
    try {
      const t = now();
      const copy = loadSnapshot(LIVE_POSITIONS_SNAPSHOT, dir, t);
      const rows = (copy?.data as { rows?: unknown } | undefined)?.rows;
      if (copy && Array.isArray(rows)) {
        const good: SnapRow[] = [];
        for (const v of rows) {
          const r = savedPosition(v);
          if (r && r.seenAt <= t + LIVE_POSITIONS_MAX_AHEAD_MS && allowed(r.src) && !deps.isPrivate(r.hex, r.callsign, r.reg, r.src)) good.push(r);
        }
        restored = snapshot.restore(good, t);
        restoredFrom = copy.at;
        console.log(`[live-positions] ${restored} of ${rows.length} aircraft kept through the restart (written ${Math.round((t - copy.at) / 1000)} s ago)`);
      }
    } catch (e) {
      console.error("[live-positions] restore failed:", e instanceof Error ? e.message : String(e));
    }
  }

  const save = (): boolean => {
    if (!enabled || snapshot.version === savedVersion) return false;
    const version = snapshot.version;
    const t = now();
    const rows = snapshot.rows({ sinceMs: t - snapshot.evictMs })
      .filter((r) => allowed(r.src) && !deps.isPrivate(r.hex, r.callsign, r.reg, r.src));
    if (!saveSnapshot(LIVE_POSITIONS_SNAPSHOT, { at: t, data: { rows: rows.map(toSaved) } }, dir)) {
      errors++;
      if (errors === 1 || errors % 100 === 0) console.error(`[live-positions] could not write the copy (x${errors})`);
      return false;
    }
    savedVersion = version;
    lastSavedAt = t;
    rowsSaved = rows.length;
    return true;
  };
  const timer = enabled ? setInterval(save, deps.saveMs ?? LIVE_POSITIONS_SAVE_MS) : null;
  timer?.unref?.();
  // a release stops the process with SIGTERM; bot.ts exits only after its own
  // network call, so this synchronous write (like visitHistory.ts's) is done first
  const onTerm = () => { save(); };
  if (enabled) process.on("SIGTERM", onTerm);

  return {
    save,
    status: () => ({
      enabled, restored_at_boot: restored, restored_from: restoredFrom,
      last_saved_at: lastSavedAt, rows_last_saved: rowsSaved, save_errors: errors,
    }),
    stop: () => {
      if (timer) clearInterval(timer);
      process.off("SIGTERM", onTerm);
    },
  };
}
