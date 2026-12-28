/**
 * satellites.ts — CelesTrak GP (general perturbations) element sets,
 * archived per group (ANALYST CONSOLE W2, research/console_charter.md —
 * orbit history is another accumulating asset; the client globe layer
 * propagates these with satellite.js in a later PR).
 *
 * Source: CelesTrak GP query API, OMM JSON format
 * (https://celestrak.org/NORAD/elements/gp.php?GROUP=<g>&FORMAT=json).
 * Contract live-verified 2026-07-07: array of OMM objects with
 * OBJECT_NAME, OBJECT_ID, EPOCH, MEAN_MOTION, ECCENTRICITY, INCLINATION,
 * RA_OF_ASC_NODE, ARG_OF_PERICENTER, MEAN_ANOMALY, EPHEMERIS_TYPE,
 * CLASSIFICATION_TYPE, NORAD_CAT_ID, ELEMENT_SET_NO, REV_AT_EPOCH,
 * BSTAR, MEAN_MOTION_DOT, MEAN_MOTION_DDOT. JSON (not TLE) is the format
 * CelesTrak explicitly directs users to — TLE breaks at catalog number
 * 69999, predicted mid-July 2026.
 *
 * Production reads the owner-approved mirror of the same catalog instead of
 * CelesTrak itself, which firewalls Railway (see "The mirror" below).
 *
 * Licensing (usage-policy.php, verified 2026-07-07): data is freely
 * available to all users (non-profit; no redistribution restriction
 * stated; donations encouraged). Courtesy limits are the binding terms:
 * GP data updates once every 2 hours — never fetch a group more often;
 * on ANY non-200 response, STOP querying (403/404 will not change on
 * retry and repeat offenders are firewalled). Our cadence: each group
 * every 6 HOURS (3x the update interval), spaced within a sweep, one
 * eager sweep on boot. Attribution carried on every surface.
 *
 * Keyless. Dedup key NORAD_CAT_ID|EPOCH: an element set only changes
 * when its EPOCH advances, so re-fetching the same epoch never
 * duplicates, while every epoch advance appends — the archive is the
 * orbit HISTORY, not just the current state.
 */

import fs from "fs";
import path from "path";
import zlib from "zlib";
import { archiveBaseDir } from "./datacoreArchive";
import { trackMap, trackSet } from "./heapDiag";
import { catalogFetchPlan } from "./catalogMirror";

/** Verified against https://celestrak.org/NORAD/elements/ 2026-07-07.
 *  NOTE: the console charter's "active-geosynchronous" is not a CelesTrak
 *  group — the documented group for "Active Geosynchronous" is `geo`. */
export const GROUPS = ["stations", "starlink", "gps-ops", "geo"] as const;
export type GpGroup = (typeof GROUPS)[number];

export const GROUP_LABELS: Record<GpGroup, string> = {
  stations: "Space stations",
  starlink: "Starlink",
  "gps-ops": "GPS operational",
  geo: "Active geosynchronous",
};

export const POLL_INTERVAL_MS = 6 * 60 * 60_000; // 6h — 3x CelesTrak's 2h update cycle
const GROUP_SPACING_MS = 10_000;                 // stagger groups within a sweep

export const ATTRIBUTION =
  "Orbital data courtesy of CelesTrak (celestrak.org), Dr. T.S. Kelso";

/** One OMM record as CelesTrak publishes it, plus our fetch timestamp. */
export interface GpRecord {
  NORAD_CAT_ID: number;
  EPOCH: string;        // UTC ISO — lexicographic order = time order
  OBJECT_NAME?: string;
  rt?: string;          // as-fetched UTC ISO timestamp (ours)
  [k: string]: unknown;
}

/** Both official CelesTrak hosts. R17 2026-07-07: the first two prod boots
 *  failed with connection-level errors on celestrak.org ("fetch failed",
 *  abort-timeout) while the same fetch works off-cloud — consistent with
 *  their documented firewalling of abusive datacenter ranges. On a
 *  TRANSPORT-level failure (no HTTP response ever reached us) we try the
 *  alternate host once; an HTTP non-200 still stops the sweep immediately
 *  (the M2M rule governs server RESPONSES — a connection that never
 *  reached them returned none). */
export const GP_HOSTS = ["https://celestrak.org", "https://celestrak.com"] as const;

export function gpUrl(group: string, host: string = GP_HOSTS[0]): string {
  return `${host}/NORAD/elements/gp.php?GROUP=${encodeURIComponent(group)}&FORMAT=json`;
}

/** undici buries the real network error (ENOTFOUND / ETIMEDOUT / TLS) in
 *  error.cause — surface it so the issues map names the actual failure. */
export function fetchFailureDetail(e: any): string {
  const cause = e?.cause;
  const parts = [String(e?.message || e)];
  if (cause) parts.push(String(cause?.code || cause?.message || cause));
  return parts.join(" | ").slice(0, 200);
}

/** Parsed-JSON payload -> valid GpRecords. Malformed entries are dropped,
 *  never guessed; a non-array payload yields []. */
export function parseGp(payload: unknown): GpRecord[] {
  if (!Array.isArray(payload)) return [];
  const out: GpRecord[] = [];
  for (const r of payload) {
    if (!r || typeof r !== "object") continue;
    const cat = (r as any).NORAD_CAT_ID;
    const epoch = (r as any).EPOCH;
    if (!Number.isFinite(cat) || typeof epoch !== "string" || !epoch) continue;
    out.push(r as GpRecord);
  }
  return out;
}

// ── Fetch ───────────────────────────────────────────────────────────────────

type FetchFn = (url: string, init?: any) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** Per-group outcome of the LAST sweep (euLoad precedent: a silently
 *  missing group must be self-diagnosing from the route). */
const lastIssues: Record<string, string> = {};

export function satIssues(): Record<string, string> {
  return { ...lastIssues };
}

export async function fetchGroup(group: GpGroup, fetchImpl: FetchFn = fetch as any): Promise<GpRecord[] | null> {
  const transportFailures: string[] = [];
  for (const host of GP_HOSTS) {
    try {
      const r = await fetchImpl(gpUrl(group, host), {
        headers: { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" },
        // 120s: starlink is a multi-MB document; the R17 prod evidence
        // included a 60s abort on it. A slow-but-working pipe deserves
        // the window; a blocked one fails on connect long before this.
        signal: AbortSignal.timeout(120000) as any,
      });
      if (!r.ok) {
        // CelesTrak policy: a non-200 RESPONSE will not change on retry —
        // record and stop the whole attempt (no alternate host: their
        // server answered). Next attempt is the next 6h sweep.
        lastIssues[group] = `${host.replace("https://", "")}: http ${r.status} — per CelesTrak usage policy, not retried until next sweep`;
        console.error(`[datacore] satellites ${group} -> ${lastIssues[group]}`);
        return null;
      }
      let parsed: unknown;
      try { parsed = JSON.parse(await r.text()); } catch {
        lastIssues[group] = "unparseable JSON body";
        console.error(`[datacore] satellites ${group}: unparseable JSON body`);
        return null;
      }
      const recs = parseGp(parsed);
      if (!recs.length) {
        lastIssues[group] = "empty document (no valid GP records)";
        return null;
      }
      delete lastIssues[group];
      return recs;
    } catch (e: any) {
      // Transport-level failure (no HTTP response) — record the REAL cause
      // and try the alternate host once. If both hosts fail at transport
      // level, the issues map carries per-host causes for the next session.
      transportFailures.push(`${host.replace("https://", "")}: ${fetchFailureDetail(e)}`);
    }
  }
  lastIssues[group] = transportFailures.join(" ; ").slice(0, 300);
  console.error(`[datacore] satellites ${group}:`, lastIssues[group]);
  return null;
}

// ── The mirror (production's source since 2026-12-27) ───────────────────────
// CelesTrak firewalls Railway's addresses (R17), so every sweep from
// production timed out on connect and the archive never held a record. We do
// not go round that: production no longer asks CelesTrak at all. It reads the
// catalog the owner approved for exactly this (2026-07-18), which our own
// GitHub workflow collects from CelesTrak every 6 h and the map already uses
// (server/catalogMirror.ts). The mirror holds one file, every active object,
// so the four groups are cut from it here.

/** Group members cut from the whole active catalog. These are OUR rules, close
 *  to CelesTrak's groups but not their lists: gps-ops here is every active
 *  NAVSTAR (spares included), geo is CelesTrak's published definition
 *  (0.99-1.01 revolutions a day, eccentricity under 0.01), and stations is
 *  what flies attached to or beside the ISS or Tiangong. */
export function groupFromCatalog(group: GpGroup, all: readonly GpRecord[]): GpRecord[] {
  const name = (r: GpRecord) => String(r.OBJECT_NAME ?? "");
  const num = (r: GpRecord, k: string) => Number(r[k]);
  if (group === "starlink") return all.filter((r) => name(r).startsWith("STARLINK"));
  if (group === "gps-ops") return all.filter((r) => /^(NAVSTAR|GPS) /.test(name(r)));
  if (group === "geo") {
    return all.filter((r) => num(r, "MEAN_MOTION") >= 0.99 && num(r, "MEAN_MOTION") <= 1.01 && num(r, "ECCENTRICITY") < 0.01);
  }
  const hubs = all.filter((r) => r.NORAD_CAT_ID === 25544 || r.NORAD_CAT_ID === 48274);
  const apart = (a: number, b: number) => Math.abs(((a - b + 540) % 360) - 180);
  return all.filter((r) => hubs.some((h) =>
    Math.abs(num(r, "MEAN_MOTION") - num(h, "MEAN_MOTION")) < 0.002 &&
    Math.abs(num(r, "INCLINATION") - num(h, "INCLINATION")) < 0.1 &&
    apart(num(r, "RA_OF_ASC_NODE"), num(h, "RA_OF_ASC_NODE")) < 2));
}

/** Starlink is served but not archived from the mirror: about 11,000 objects a
 *  sweep is some 20 MB a day on a volume that is nearly full (1.5 GB free on
 *  2026-12-27). The other three groups are about 0.6 MB a sweep at most. */
export const MIRROR_ARCHIVED_GROUPS: readonly GpGroup[] = ["stations", "gps-ops", "geo"];

/** Production is where CelesTrak does not answer; anywhere else asks it directly. */
export function useCatalogMirror(env: NodeJS.ProcessEnv = process.env): boolean {
  return Boolean(env.RAILWAY_ENVIRONMENT);
}

let catalogAt: string | null = null; // the mirror's own fetched_at, for the route

/** One mirror read -> a loader for refreshSatellites. The file is fetched once
 *  per sweep, whatever the number of groups. */
export function mirrorLoader(token = process.env.GITHUB_CATALOG_TOKEN || ""): (group: GpGroup, fetchImpl: FetchFn) => Promise<GpRecord[] | null> {
  let whole: Promise<GpRecord[]> | null = null;
  const read = async (fetchImpl: FetchFn): Promise<GpRecord[]> => {
    const get = async (file: string) => {
      const plan = catalogFetchPlan(file, token);
      const r = await fetchImpl(plan.url, { headers: plan.headers, signal: AbortSignal.timeout(60000) as any });
      if (!r.ok) throw new Error(`catalog mirror ${file}: http ${r.status}`);
      return JSON.parse(await r.text());
    };
    const meta = await get("meta.json");
    catalogAt = typeof meta?.fetched_at === "string" ? meta.fetched_at : null;
    const recs = parseGp(await get("gp_active.json"));
    if (!recs.length) throw new Error("catalog mirror gp_active.json: no valid GP records");
    return recs;
  };
  return async (group, fetchImpl) => {
    try {
      whole ??= read(fetchImpl);
      const recs = groupFromCatalog(group, await whole);
      if (!recs.length) throw new Error("no object in the mirrored catalog matches this group");
      delete lastIssues[group];
      return recs;
    } catch (e: any) {
      lastIssues[group] = fetchFailureDetail(e);
      console.error(`[datacore] satellites ${group}:`, lastIssues[group]);
      return null;
    }
  };
}

// ── Archive (append-only JSONL day-file per UTC fetch day per group) ────────

const seenByGroup = new Map<string, Set<string>>();
trackMap("satellites.seenByGroup", seenByGroup); // memory audit 2026-11-03 A0
const seededGroups = new Set<string>();
trackSet("satellites.seededGroups", seededGroups); // memory audit 2026-11-03 A0

const gpKey = (r: GpRecord) => `${r.NORAD_CAT_ID}|${r.EPOCH}`;

function groupDir(group: string, baseDir?: string): string {
  return path.join(baseDir || archiveBaseDir(), "satellites", group);
}

/** GP epochs are days old at most — 30d bounds the seed heap (euLoad
 *  120d precedent scaled to this stream: starlink alone is ~10k keys/day). */
export const SEED_WINDOW_DAYS = 30;

export function seedFileInWindow(fileName: string, nowMs: number): boolean {
  const day = Date.parse(fileName.slice(0, 10));
  return Number.isFinite(day) && nowMs - day <= SEED_WINDOW_DAYS * 86400_000;
}

function seedSeen(group: string, dir: string, nowMs: number): Set<string> {
  const seen = new Set<string>();
  try {
    for (const f of fs.readdirSync(dir)) {
      if (!/^\d{4}-\d{2}-\d{2}\.jsonl(\.gz)?$/.test(f)) continue;
      if (!seedFileInWindow(f, nowMs)) continue;
      const fp = path.join(dir, f);
      let text: string;
      try {
        text = f.endsWith(".gz")
          ? zlib.gunzipSync(fs.readFileSync(fp)).toString("utf8")
          : fs.readFileSync(fp, "utf8");
      } catch { continue; }
      for (const line of text.split("\n")) {
        if (!line) continue;
        try { seen.add(gpKey(JSON.parse(line))); } catch {}
      }
    }
  } catch {}
  return seen;
}

/** Appends UNSEEN element sets (NORAD_CAT_ID|EPOCH) to the group's
 *  day-file for the UTC FETCH day, stamping each row with rt. Returns
 *  rows appended. Same-epoch re-fetches append nothing. */
export function archiveGp(group: GpGroup, records: GpRecord[], baseDir?: string, nowMs?: number): number {
  if (!records.length) return 0;
  const now = nowMs ?? Date.now();
  const dir = groupDir(group, baseDir);
  if (!seededGroups.has(group)) {
    seenByGroup.set(group, seedSeen(group, dir, now));
    seededGroups.add(group);
  }
  const seen = seenByGroup.get(group)!;
  const rt = new Date(now).toISOString();
  const fresh = records.filter((r) => !seen.has(gpKey(r)));
  if (!fresh.length) return 0;
  try {
    fs.mkdirSync(dir, { recursive: true });
    const day = rt.slice(0, 10);
    fs.appendFileSync(path.join(dir, `${day}.jsonl`),
                      fresh.map((r) => JSON.stringify({ ...r, rt })).join("\n") + "\n");
    fresh.forEach((r) => seen.add(gpKey(r)));
    return fresh.length;
  } catch (e: any) {
    console.error("[datacore] satellites archive:", e?.message || e);
    return 0;
  }
}

/** gz day-files older than 3 days, merge-not-overwrite (a late append can
 *  land a plain file after the day was gz'd — euLoad precedent). */
export function gzipOldSatDays(baseDir?: string, nowMs?: number): number {
  const now = nowMs ?? Date.now();
  let n = 0;
  for (const group of GROUPS) {
    const dir = groupDir(group, baseDir);
    try {
      for (const f of fs.readdirSync(dir)) {
        if (!f.endsWith(".jsonl")) continue;
        if (now - Date.parse(f.slice(0, 10)) < 3 * 86400_000) continue;
        const fp = path.join(dir, f);
        const gzPath = `${fp}.gz`;
        const prior = fs.existsSync(gzPath) ? zlib.gunzipSync(fs.readFileSync(gzPath)) : Buffer.alloc(0);
        fs.writeFileSync(gzPath, zlib.gzipSync(Buffer.concat([prior, fs.readFileSync(fp)])));
        fs.unlinkSync(fp);
        n++;
      }
    } catch {}
  }
  return n;
}

// ── Cache + poll (route is cache-only; never fetches on request) ────────────

export interface GroupCache {
  at: number;            // fetch wall time (ms)
  newest_epoch: string;  // newest EPOCH across the group
  records: GpRecord[];   // latest element set per NORAD_CAT_ID
}

const cache = new Map<GpGroup, GroupCache>();
trackMap("satellites.cache", cache); // memory audit 2026-11-03 A0

export function latestGroup(group: GpGroup): GroupCache | null {
  return cache.get(group) ?? null;
}

/** Latest element set per NORAD_CAT_ID (highest EPOCH wins; feed is
 *  normally one-per-satellite, but never trust that). */
export function latestPerSatellite(records: GpRecord[]): GpRecord[] {
  const best = new Map<number, GpRecord>();
  for (const r of records) {
    const prior = best.get(r.NORAD_CAT_ID);
    if (!prior || r.EPOCH > prior.EPOCH) best.set(r.NORAD_CAT_ID, r);
  }
  return Array.from(best.values());
}

/** Full records (not just dedup keys) from this group's already-archived
 *  day-files within SEED_WINDOW_DAYS — mirrors seedSeen's own file-reading
 *  loop but returns the parsed rows instead of a key set. Used to backfill
 *  the live cache when a boot's fetch fails, so a CelesTrak transport
 *  failure doesn't report warming_up over real archived epochs (Freshness
 *  Law; same pattern as githubOrgActivity.ts's cold-cache backfill,
 *  v1.0.881 — the systemic-audit item that fix's own NEXT named). */
export function readArchivedGroup(group: GpGroup, baseDir?: string, nowMs?: number): GpRecord[] {
  const now = nowMs ?? Date.now();
  const dir = groupDir(group, baseDir);
  const out: GpRecord[] = [];
  let files: string[];
  try { files = fs.readdirSync(dir); } catch { return out; }
  for (const f of files) {
    if (!/^\d{4}-\d{2}-\d{2}\.jsonl(\.gz)?$/.test(f)) continue;
    if (!seedFileInWindow(f, now)) continue;
    const fp = path.join(dir, f);
    let text: string;
    try {
      text = f.endsWith(".gz")
        ? zlib.gunzipSync(fs.readFileSync(fp)).toString("utf8")
        : fs.readFileSync(fp, "utf8");
    } catch { continue; }
    for (const line of text.split("\n")) {
      if (!line) continue;
      try { out.push(JSON.parse(line)); } catch { continue; }
    }
  }
  return out;
}

export async function refreshSatellites(fetchImpl: FetchFn = fetch as any,
                                        nowMs?: number, baseDir?: string,
                                        spacingMs = GROUP_SPACING_MS,
                                        load: (group: GpGroup, fetchImpl: FetchFn) => Promise<GpRecord[] | null> = fetchGroup,
                                        archived: readonly GpGroup[] = GROUPS): Promise<void> {
  for (const group of GROUPS) {
    const recs = await load(group, fetchImpl);
    if (recs) {
      if (archived.includes(group)) archiveGp(group, recs, baseDir, nowMs);
      const latest = latestPerSatellite(recs);
      let newest = "";
      for (const r of latest) if (r.EPOCH > newest) newest = r.EPOCH;
      cache.set(group, { at: nowMs ?? Date.now(), newest_epoch: newest, records: latest });
    } else if (!cache.has(group)) {
      const archived = readArchivedGroup(group, baseDir, nowMs);
      if (archived.length) {
        const latest = latestPerSatellite(archived);
        let newest = "";
        for (const r of latest) if (r.EPOCH > newest) newest = r.EPOCH;
        cache.set(group, { at: nowMs ?? Date.now(), newest_epoch: newest, records: latest });
      }
    }
    if (spacingMs > 0) await sleep(spacingMs);
  }
  try { gzipOldSatDays(baseDir, nowMs); } catch {}
}

let polling = false;

/** 6h cadence per group (CelesTrak updates GP every 2h; usage policy asks
 *  for at most once per update — we poll at 3x that interval). Eager boot. */
export function bootSatellitesPoll(intervalMs = POLL_INTERVAL_MS): void {
  if (polling) return;
  polling = true;
  const sweep = () => useCatalogMirror()
    ? refreshSatellites(fetch as any, undefined, undefined, 0, mirrorLoader(), MIRROR_ARCHIVED_GROUPS)
    : refreshSatellites();
  sweep();
  setInterval(sweep, intervalMs).unref?.();
}

// ── Route response (logic here so rejection/warming/envelope are testable;
//    routes.ts stays a thin cache-only shell) ────────────────────────────────

export function satellitesResponse(groupParam: unknown): { status: number; body: any } {
  const g = typeof groupParam === "string" && groupParam ? groupParam : "all";
  const base = {
    kind: "raw" as const,
    source: "CelesTrak GP element sets (OMM JSON)",
    attribution: ATTRIBUTION,
    groups: [...GROUPS],
    ...(catalogAt ? {
      catalog_fetched_at: catalogAt,
      group_basis: "groups cut from a 6-hourly copy of CelesTrak's active catalog by our own rules, not CelesTrak's group lists; Starlink is served, not archived",
    } : {}),
  };
  if (g === "all") {
    const summary = GROUPS.map((group) => {
      const hit = cache.get(group);
      return {
        group,
        label: GROUP_LABELS[group],
        count: hit ? hit.records.length : 0,
        newest_epoch: hit ? hit.newest_epoch : null,
        fetched_at: hit ? hit.at : null,
        warming_up: !hit,
      };
    });
    return { status: 200, body: { ...base, group: "all", summary, issues: satIssues() } };
  }
  if (!(GROUPS as readonly string[]).includes(g)) {
    return { status: 400, body: { error: `unknown group '${g}'`, groups: [...GROUPS] } };
  }
  const hit = cache.get(g as GpGroup);
  if (!hit) {
    return { status: 200, body: { ...base, group: g, warming_up: true, count: 0, satellites: [],
                                  issue: lastIssues[g] || null } };
  }
  return {
    status: 200,
    body: {
      ...base,
      group: g,
      count: hit.records.length,
      freshness: { newest_epoch: hit.newest_epoch, fetched_at: hit.at },
      note: "latest GP element set per NORAD_CAT_ID from the last 6h poll; " +
            "EPOCH is the element-set epoch (propagate with SGP4, e.g. satellite.js) — " +
            "positions are NOT included, only mean elements; full epoch history accumulates in the archive",
      satellites: hit.records,
    },
  };
}

/** TEST-ONLY: clears module state so restart seeding is testable. */
export function resetSatellitesForTests(): void {
  seenByGroup.clear();
  seededGroups.clear();
  cache.clear();
  catalogAt = null;
  for (const k of Object.keys(lastIssues)) delete lastIssues[k];
}
