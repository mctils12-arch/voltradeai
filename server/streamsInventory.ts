/**
 * streamsInventory.ts — DATACORE MAXIMUS Phase 4: the streams inventory
 * aggregate behind the /data "Streams" tab.
 *
 * Design (2026-07-06): join the STATIC manifest envelope
 * (datacore/manifests/*.json — source, license, attribution, started,
 * cadence, confidence_model) with DYNAMIC facts scanned from the archive
 * directories (file count, bytes, newest-file age, latest-record peek).
 * The aggregator enumerates the manifest directory at runtime, so every
 * manifested stream appears in the inventory mechanically — no hardcoded
 * stream list to fall stale. That property is pinned by the
 * inventory-coverage ratchet in streamsInventory.test.ts (Phase 5).
 *
 * Event-loop rule: the request path serves a cache only; the scan (which
 * gunzips newest files for peeks) runs on a timer + eager boot, fully
 * async, one stream at a time.
 *
 * HEALTH HONESTY: "health" is judged by the ONE freshness ruler
 * (freshnessTable.ts: STREAM_CADENCE + cadenceStatus, the same rows
 * /api/data/freshness serves), so a stream can never read "live" here and
 * "late" on the freshness table ([RULE-REVIEW] 2026-12-16). `status` carries
 * the table's own word; `health` is its four-bucket reading for the Streams
 * filters and the quality dashboard tiles. The raw age is always reported
 * alongside so the verdict can be second-guessed. Streams with no archive
 * dir report "no-data" (key-gated, warming, or never landed) — never hidden.
 */
import fs from "fs";
import path from "path";
import zlib from "zlib";
import { promisify } from "util";
import { archiveBaseDir, coldDayFilesHeldInR2, isPrivateArchiveDir, newestDataFile, PRIVATE_ARCHIVE_DIRS } from "./datacoreArchive";
import { repoDataPath } from "./repoFiles";
import { snapshotStreams, type SnapshotStamp } from "./snapshotStreams";
import { SQUEEZE_SUMMARY_FILE } from "./squeezeGex";
// A cycle with freshnessTable.ts (it reads this module's cache): both sides use
// the other's exports only inside functions, never at module load.
import { STREAM_CADENCE, archiveRows, heartbeatsNow, type FreshStatus, type Heartbeat } from "./freshnessTable";

const gunzip = promisify(zlib.gunzip);

// Resolved through repoDataPath, NOT bare process.cwd(): the production
// image ships only dist/ (frozen Dockerfile) — the working-tree datacore/
// is absent there and the manifests live in the dist/datacore copy that
// script/build.ts stages ([REPAIR 2026-07-07], see repoFiles.ts).
export const MANIFEST_DIR_DEFAULT = repoDataPath(path.join("datacore", "manifests"));

// Peek safety: never load more than this many compressed bytes for the
// latest-record preview — honesty over completeness on jumbo files.
const PEEK_MAX_BYTES = 8 * 1024 * 1024;
const PEEK_CHARS = 700;

export interface StreamInventoryEntry {
  stream: string;
  // static (manifest envelope)
  source: string;
  attribution: string;
  license: string;
  started: string;
  cadence: string;
  hypothesis: string; // confidence_model — what this stream is FOR
  storage: string;
  written_by: string;
  // dynamic (archive scan)
  /** day files held: on the volume + only in the permanent R2 tier */
  files: number;
  bytes: number;
  /** of which held only in the permanent R2 tier (archivePermanentTier.ts:
   *  local copy deleted after a byte-for-byte read-back, never expired) */
  cold_files: number;
  cold_bytes: number;
  newest_file: string | null;
  age_hours: number | null; // newest file mtime → now
  // records in the NEWEST file only — full-archive record counts already
  // run in platformStats (10-min TTL); duplicating that scan here every
  // 5 min would double the volume read for a number files/bytes proxies.
  records_newest_file: number | null;
  latest_peek: string | null; // last record of newest file, truncated
  peek_note: string | null; // why a peek is absent, when it is
  health: "live" | "recent" | "stale" | "no-data";
  /** the freshness table's word for this stream (freshnessTable.ts), or null
   *  when the stream has no STREAM_CADENCE entry and the keyword fallback judged it */
  status: FreshStatus | null;
  health_note: string;
}

function readManifests(manifestDir: string): Record<string, any> {
  const out: Record<string, any> = {};
  let files: string[] = [];
  try {
    files = fs.readdirSync(manifestDir).filter((f) => f.endsWith(".json"));
  } catch {
    return out;
  }
  for (const f of files) {
    try {
      out[f.replace(/\.json$/, "")] = JSON.parse(fs.readFileSync(path.join(manifestDir, f), "utf8"));
    } catch {
      // a corrupt manifest still gets an inventory row (name only) — the
      // envelope test will fail CI; the inventory must not hide it
      out[f.replace(/\.json$/, "")] = { stream: f.replace(/\.json$/, ""), _corrupt: true };
    }
  }
  return out;
}

// FALLBACK ONLY: cadence keyword → stale threshold in hours. Used solely for a
// stream with no STREAM_CADENCE entry in freshnessTable.ts (the table's
// ratchet requires one per manifest, so in production this is reached only by
// a manifest added without its cadence, and by test fixtures). Every listed
// stream is judged by the table's ruler in judgeStreamHealth below. The
// default is deliberately generous — false "stale" on a slow stream is noise,
// false "live" on a dead one is a lie.
function staleThresholdHours(cadence: string): number {
  const c = (cadence || "").toLowerCase();
  // 2026-11-02: rare-event sources ("failures as they occur") write a file
  // only when an event happens; a quiet stretch is NOT a dead writer. The
  // "12h poll" in the cadence text previously matched the hourly branch and
  // flagged fdicfailures stale after 26h (no bank failed since 2026-08-25).
  if (/as they occur/.test(c)) return 400 * 24;
  if (/annual|year/.test(c)) return 400 * 24;
  if (/quarter/.test(c)) return 110 * 24;
  if (/month/.test(c)) return 40 * 24;
  if (/week/.test(c)) return 10 * 24;
  if (/daily|overnight|day/.test(c)) return 3 * 24;
  if (/hour|minute|min\b|live|real-?time|continuous|\d+\s*h\b/.test(c)) return 26;
  return 8 * 24; // unknown cadence: generous
}

function heuristicHealth(ageHours: number | null, cadence: string): { health: StreamInventoryEntry["health"]; note: string } {
  if (ageHours === null) {
    return { health: "no-data", note: "no archive files yet — key-gated, warming up, or first write pending" };
  }
  const stale = staleThresholdHours(cadence);
  if (ageHours <= Math.min(stale, 26)) return { health: "live", note: `newest file ${ageHours.toFixed(1)}h old` };
  if (ageHours <= stale) return { health: "recent", note: `newest file ${ageHours.toFixed(1)}h old (within cadence ~${Math.round(stale)}h)` };
  return { health: "stale", note: `newest file ${ageHours.toFixed(1)}h old — exceeds cadence-derived threshold ~${Math.round(stale)}h` };
}

/** The freshness table's word → this inventory's four buckets. late is an
 *  alarm on the table, so it lands with stale (never in a calm bucket);
 *  event-, session-written, off-season and not-yet-polled streams are shown,
 *  not judged, so they land in "recent" (the Streams page labels that bucket
 *  "not judged"). */
export const STATUS_TO_HEALTH: Readonly<Record<FreshStatus, StreamInventoryEntry["health"]>> = {
  fresh: "live", late: "stale", stale: "stale", dead: "no-data",
  event: "recent", session: "recent", off: "recent", idle: "recent",
};

/** One stream's health. A stream listed in STREAM_CADENCE is judged by the
 *  freshness table's own row builder (archiveRows: cadence, heartbeat and
 *  season rules included) on the same 0.1 h-rounded age the table sees; only
 *  an unlisted stream falls back to the cadence-prose keyword heuristic. */
export function judgeStreamHealth(
  stream: string, ageHours: number | null, cadence: string, now: number, heartbeats: Readonly<Record<string, Heartbeat>> = {},
): { health: StreamInventoryEntry["health"]; status: FreshStatus | null; note: string } {
  if (!STREAM_CADENCE[stream]) return { ...heuristicHealth(ageHours, cadence), status: null };
  const age = ageHours === null ? null : Math.round(ageHours * 10) / 10;
  const row = archiveRows([{ stream, age_hours: age, newest_file: null }], now, heartbeats)[0];
  // An empty archive is "no-data" whatever the table's mode: the table shows an
  // event- or session-written stream (and judges a heartbeat one on its
  // poller) without a record, but this inventory never lets an empty archive
  // sit in a calm bucket.
  const health = age === null ? "no-data" : STATUS_TO_HEALTH[row.status];
  const ageText = age === null
    ? "no archive files yet — key-gated, warming up, or first write pending"
    : `newest file ${age.toFixed(1)}h old`;
  const rule = row.cadence_h != null && row.status !== "off" && row.status !== "idle"
    ? `; cadence ${row.cadence_h}h (fresh <= ${2 * row.cadence_h}h, late <= ${5 * row.cadence_h}h)` : "";
  return { health, status: row.status, note: `${row.status}: ${ageText}${rule}${row.note ? `; ${row.note}` : ""}` };
}

async function peekNewest(dir: string, newest: string | null): Promise<{ peek: string | null; records: number | null; note: string | null }> {
  if (!newest) return { peek: null, records: null, note: "no files" };
  const fp = path.join(dir, newest);
  try {
    const st = await fs.promises.stat(fp);
    if (st.size > PEEK_MAX_BYTES) {
      return { peek: null, records: null, note: `peek skipped: newest file ${(st.size / 1e6).toFixed(1)}MB > ${(PEEK_MAX_BYTES / 1e6).toFixed(0)}MB cap` };
    }
    let buf = await fs.promises.readFile(fp);
    if (newest.endsWith(".gz")) buf = (await gunzip(buf)) as Buffer;
    const text = buf.toString("utf8");
    const lines = text.split("\n").filter((l) => l.trim());
    const records = lines.length;
    if (!records) return { peek: null, records: 0, note: "newest file empty" };
    const line = lines[lines.length - 1].trim();
    // parse to prove it's a record; re-serialize truncated for display
    try {
      JSON.parse(line);
      return { peek: line.length > PEEK_CHARS ? line.slice(0, PEEK_CHARS) + "…" : line, records, note: null };
    } catch {
      return { peek: null, records, note: "newest file tail is not valid JSON (partial write in progress?)" };
    }
  } catch (e: any) {
    return { peek: null, records: null, note: `peek failed: ${e?.code || e?.message || "unknown"}` };
  }
}

/**
 * Streams whose archive is ONE keyed JSON on the volume, written by Python
 * outside <archive>/<stream>/ (cot: cftc_cot.py → voltrade_cot_archive.json).
 * They read "no-data" in the dir scan though data exists (2026-10-12 follow-up).
 * Age = the file's mtime = last successful pull (NOT the newest report_date,
 * which is 3-10 days old by CFTC design and would read falsely stale).
 * squeeze_gex (2026-11-06) keeps no archive at all — SqueezeMetrics' file is
 * read in memory — so its row ages from the derived summary each successful
 * read writes (server/squeezeGex.ts), never "no-data / warming up".
 */
export function defaultVolumeFiles(): Record<string, string> {
  const dataDir = process.env.DATA_DIR || (fs.existsSync("/data") ? "/data/voltrade" : "/tmp");
  return {
    cot: path.join(dataDir, "voltrade_cot_archive.json"),
    squeeze_gex: path.join(dataDir, SQUEEZE_SUMMARY_FILE),
  };
}

export async function buildStreamsInventory(
  baseDir?: string,
  manifestDir?: string,
  now: number = Date.now(),
  snapshots: Record<string, SnapshotStamp> = snapshotStreams(),
  volumeFiles: Record<string, string> = defaultVolumeFiles(),
  heartbeats: Readonly<Record<string, Heartbeat>> = heartbeatsNow(),
): Promise<{ time: number; count: number; manifest_dir_found: boolean; note?: string; streams: StreamInventoryEntry[] }> {
  const base = baseDir || archiveBaseDir();
  const mdir = manifestDir || MANIFEST_DIR_DEFAULT;
  // Never silently empty: a missing manifest dir is a deploy/packaging
  // defect (the 2026-07-07 prod finding), not "no streams".
  const dirFound = fs.existsSync(mdir);
  const manifests = readManifests(mdir);
  const streams: StreamInventoryEntry[] = [];
  const cold = new Map<string, { files: number; bytes: number }>();
  for (const f of coldDayFilesHeldInR2()) {
    const c = cold.get(f.stream) || { files: 0, bytes: 0 };
    c.files++; c.bytes += f.bytes;
    cold.set(f.stream, c);
  }
  for (const name of Object.keys(manifests).sort()) {
    const m = manifests[name];
    const dir = path.join(base, name);
    let files = 0, bytes = 0, newestMtime = 0;
    const mtimes = new Map<string, number>();
    try {
      for (const f of (await fs.promises.readdir(dir)).sort()) {
        let st;
        try { st = await fs.promises.stat(path.join(dir, f)); } catch { continue; }
        if (!st.isFile()) continue;
        files++; bytes += st.size;
        mtimes.set(f, st.mtimeMs);
      }
    } catch {
      // dir missing → no-data row (never hidden)
    }
    // A stream kept ONE DIRECTORY PER ENTITY (manifest "layout":
    // "per_entity_dirs" — aircraft_tracked/<HEX>/YYYY-MM.jsonl, 2026-11-17)
    // has no file at its top level and would read "no-data" while holding
    // data: its files are one level down. Names become "<entity>/<file>",
    // ordered oldest write first so the newest file is the last one.
    if (m.layout === "per_entity_dirs") {
      const found: Array<[string, number]> = [];
      const subdirs = await fs.promises.readdir(dir, { withFileTypes: true }).catch(() => []);
      for (const d of subdirs) {
        if (!d.isDirectory()) continue;
        const names = await fs.promises.readdir(path.join(dir, d.name)).catch(() => [] as string[]);
        for (const f of names) {
          const st = await fs.promises.stat(path.join(dir, d.name, f)).catch(() => null);
          if (!st || !st.isFile()) continue;
          files++; bytes += st.size;
          found.push([`${d.name}/${f}`, st.mtimeMs]);
        }
      }
      for (const [name2, mt] of found.sort((a, b) => a[1] - b[1])) mtimes.set(name2, mt);
    }
    // name order == time order for day/hour files; sentinels (backfill_done
    // .json, _seen_ids_index…) are skipped so they can't masquerade as newest
    let newest = newestDataFile(Array.from(mtimes.keys()));
    if (newest) newestMtime = mtimes.get(newest)!;
    let ageHours = newest ? (now - newestMtime) / 3.6e6 : null;
    // Git-versioned bundled snapshot (no volume dir): age = the dataset's
    // own embedded build time, so a served-but-stale dataset reads "stale",
    // not "no-data / warming up" (2026-10-12).
    const snap = !newest ? snapshots[name] : undefined;
    let snapFiles = false;
    if (snap) {
      newest = snap.artifact;
      snapFiles = true;
      ageHours = snap.built ? Math.max(0, (now - Date.parse(snap.built)) / 3.6e6) : null;
    }
    // Volume-resident single keyed file (no dir, no bundled snapshot).
    let volNote: string | null = null;
    if (!newest && volumeFiles[name]) {
      // absent file → st null → row stays honest no-data
      const st = await fs.promises.stat(volumeFiles[name]).catch(() => null);
      if (st && st.isFile() && st.size > 2) {
        newest = path.basename(volumeFiles[name]);
        ageHours = Math.max(0, (now - st.mtimeMs) / 3.6e6);
        volNote = "single keyed volume file; age = last successful write";
      }
    }
    let { health, status, note } = judgeStreamHealth(name, ageHours, m.cadence || "", now, heartbeats);
    if (volNote) note += `; ${volNote}`;
    if (snap) {
      note = snap.built
        ? `${snap.origin === "refreshed" ? "snapshot refreshed by the server's nightly job, built" : "bundled snapshot built"} ${snap.built.slice(0, 10)} (${ageHours!.toFixed(1)}h ago); ${note.replace("newest file ", "")}`
        : "bundled snapshot with no embedded build time — age unknown";
      if (!snap.built) { health = "no-data"; if (status) status = "dead"; }
    }
    // A manifest with "peek": false never has a record shown (2026-11-06:
    // squeeze_gex — this public route served SqueezeMetrics' latest raw row
    // from the archive; their terms allow no redistribution).
    // Our own operating records (sign-ups, API use) never show one either.
    const { peek, records, note: peekNote } = isPrivateArchiveDir(base, name)
      ? { peek: null, records: null, note: "operating records, not shown" }
      : m.peek === false
      ? { peek: null, records: null, note: `peek withheld by the manifest: ${String(m.peek_reason || "licence")}`.slice(0, 200) }
      : files > 0
        ? await peekNewest(dir, newest)
        : { peek: null, records: null, note: snapFiles ? "whole-file JSON snapshot — no record tail to peek" : volNote ? "single keyed JSON — no record tail to peek" : "no files" };
    streams.push({
      stream: name,
      source: String(m.source || "").slice(0, 500),
      attribution: String(m.attribution || ""),
      license: String(m.license || "").slice(0, 300),
      started: String(m.started || ""),
      cadence: String(m.cadence || "").slice(0, 300),
      hypothesis: String(m.confidence_model || "").slice(0, 500),
      storage: String(m.storage || "").slice(0, 300),
      written_by: String(m.written_by || "").slice(0, 200),
      files: (snapFiles || volNote ? 1 : files) + (cold.get(name)?.files ?? 0),
      bytes: bytes + (cold.get(name)?.bytes ?? 0),
      cold_files: cold.get(name)?.files ?? 0,
      cold_bytes: cold.get(name)?.bytes ?? 0,
      newest_file: newest,
      age_hours: ageHours === null ? null : Math.round(ageHours * 10) / 10,
      records_newest_file: records,
      latest_peek: peek,
      peek_note: peekNote,
      health,
      status,
      health_note: note,
    });
  }
  return {
    time: now,
    count: streams.length,
    manifest_dir_found: dirFound,
    ...(dirFound ? {} : { note: `manifest directory not found at ${mdir} — packaging defect, not an empty archive (see repoFiles.ts)` }),
    streams,
  };
}

/** Our own records, which share the archive's layout but are no data source:
 *  sign-ups, API metering and this server's health samples. */
const OWN_RECORDS: ReadonlySet<string> = new Set([...PRIVATE_ARCHIVE_DIRS, "pipeline_health"]);

/** The inventory as the public Data sources page gets it: data sources only. */
export function publicInventory<T extends { count: number; streams: StreamInventoryEntry[] }>(inv: T): T {
  const streams = inv.streams.filter((s) => !OWN_RECORDS.has(s.stream));
  return { ...inv, count: streams.length, streams };
}

// ── cache + poller (event-loop rule: routes serve the cache only) ───────────
let cache: { time: number; count: number; streams: StreamInventoryEntry[] } | null = null;
let building = false;
let timer: ReturnType<typeof setInterval> | null = null;

export function getStreamsInventoryCached() {
  return cache; // null until first scan lands → route reports warming_up
}

/** How many feeds hold saved data, for the landing page: the inventory's rows
 *  that are not "no-data". Null until the first scan after a start has landed. */
export function feedsWithSavedData(inv: { streams: Pick<StreamInventoryEntry, "health">[] } | null = cache): number | null {
  return inv ? inv.streams.filter((s) => s.health !== "no-data").length : null;
}

async function refresh(): Promise<void> {
  if (building) return;
  building = true;
  try {
    cache = await buildStreamsInventory();
  } catch (e: any) {
    console.error(`[streamsInventory] scan failed: ${e?.message || e}`);
  } finally {
    building = false;
  }
}

export function bootStreamsInventoryPoll(intervalMs = 5 * 60 * 1000): void {
  if (timer) return;
  void refresh(); // eager boot
  timer = setInterval(() => void refresh(), intervalMs);
  (timer as any).unref?.();
}

export function _resetStreamsInventoryForTests(): void {
  cache = null;
  building = false;
  if (timer) { clearInterval(timer); timer = null; }
}
