/**
 * deepSpace.ts: where the craft far from Earth are, for the space view (owner, 2026-12-29).
 *
 * Source: NASA/JPL Horizons, https://ssd.jpl.nasa.gov/api/horizons.api (keyless). Its rules, read 2026-12-29 at
 * ssd-api.jpl.nasa.gov: one request at a time, only what the use needs, keep what you got, and never call it from a web
 * page. So this server asks, one craft after another, and keeps the answers on disk: a restart asks for nothing that is
 * still good. All craft together come to about 16 requests a day.
 *
 * An answer is a table of places and speeds for a stretch of days (shared/deepSpace.ts, `plan`), which is why an old
 * copy goes on being right: it is JPL's own forecast of the path. Rows that the ones beside them give back are left out.
 *
 * Horizons says "no" with HTTP 200 and a sentence. The one it says most is that its positions end on some date: then the
 * stretch is cut there and asked for once more. Any other no, or a server that is down, ends the round.
 */
import { errText } from "./r2Client";
import fs from "fs";
import path from "path";
import { archiveBaseDir } from "./datacoreArchive";
import { CRAFT_ORBITS, HORIZONS_CENTER, thinTrack, trackTo, type CraftOrbit, type CraftTrack, type DeepSpaceAnswer } from "../shared/deepSpace";

export const HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api";
export const SOURCE = "NASA/JPL Horizons";
const DAY = 86_400_000;
const SPACING_MS = 5_000;
const LOOK_EVERY_MS = 60 * 60_000;
const FIRST_LOOK_MS = 90_000;            // after a restart the site itself comes first
/** Horizons counts in TDB, 69.184 s ahead of UTC (no leap second is announced). */
const TDB_AHEAD_MS = 69_184;

type FetchFn = (url: string, init?: RequestInit) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;
interface Kept { craft: Record<string, CraftTrack>; missing: Record<string, string>; askedAt: Record<string, number> }

const when = (ms: number): string => new Date(ms + TDB_AHEAD_MS).toISOString().slice(0, 16).replace("T", " ");
const step = (min: number): string => (min % 1440 === 0 ? `${min / 1440}d` : min % 60 === 0 ? `${min / 60}h` : `${min}m`);

export function horizonsUrl(o: CraftOrbit, fromMs: number, toMs: number): string {
  const q: Record<string, string> = {
    format: "json", COMMAND: `'${o.naif}'`, OBJ_DATA: "'NO'", MAKE_EPHEM: "'YES'", EPHEM_TYPE: "'VECTORS'", CENTER: `'${HORIZONS_CENTER[o.home]}'`,
    REF_PLANE: "'ECLIPTIC'", REF_SYSTEM: "'ICRF'", OUT_UNITS: "'KM-S'", VEC_TABLE: "'2'", VEC_CORR: "'NONE'", CSV_FORMAT: "'YES'",
    START_TIME: `'${when(fromMs)}'`, STOP_TIME: `'${when(toMs)}'`, STEP_SIZE: `'${step(o.plan.stepMin)}'`,
  };
  return `${HORIZONS_URL}?${Object.entries(q).map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join("&")}`;
}

/** The words of an answer: JPL's own from its JSON, else the page as it came (a proxy, an error page). */
function said(body: string): string {
  try {
    const j = JSON.parse(body);
    return j?.error ? `${j.error}\n${j.result ?? ""}` : String(j?.result ?? "");
  } catch { return body; }
}

/** The table between $$SOE and $$EOE as rows from `t0`; the reason in words when there is none. */
export function parseVectors(body: string, t0: number): { rows: number[][] } | { no: string; endsAt?: number; startsAt?: number } {
  const text = said(body);
  const a = text.indexOf("$$SOE"), b = text.indexOf("$$EOE");
  if (a < 0 || b < a) {
    // "No ephemeris for target "X" after A.D. 2026-DEC-07 21:28:50.8169 TDB" (and "prior to A.D. ...")
    const m = /No ephemeris for target.*?(after|prior to)\s+A\.D\.\s+(\d{4})-([A-Z]{3})-(\d{2})\s+(\d{2}):(\d{2})/is.exec(text);
    if (m) {
      const at = Date.parse(`${m[4]} ${m[3]} ${m[2]} ${m[5]}:${m[6]}:00 UTC`) - TDB_AHEAD_MS;
      return m[1].toLowerCase() === "after" ? { no: "positions ended", endsAt: at } : { no: "positions not started", startsAt: at };
    }
    return { no: text.replace(/\s+/g, " ").trim().slice(-160) || "empty answer" };
  }
  const rows: number[][] = [];
  for (const line of text.slice(a + 5, b).split("\n")) {
    const f = line.split(",");
    if (f.length < 8) continue;
    const n = [Number(f[0]), ...f.slice(2, 8).map(Number)];
    if (!n.every(Number.isFinite)) return { no: "unreadable row" };
    const s = Math.round(((n[0] - 2_440_587.5) * DAY - TDB_AHEAD_MS - t0) / 1000);
    rows.push([s, ...n.slice(1)]);
  }
  return rows.length > 1 ? { rows } : { no: "too few rows" };
}

/** Numbers as short as the picture can use: ten metres near a body, a kilometre far out; speeds to match. */
function shorten(rows: number[][]): number[][] {
  return rows.map(([s, x, y, z, ...v]) => {
    const far = Math.hypot(x, y, z) > 1e5, f = far ? 1 : 100;
    return [s, ...[x, y, z].map((n) => Math.round(n * f) / f), ...v.map((n) => Number(n.toFixed(far ? 7 : 5)))];
  });
}

/** One craft's stretch around now. Asks twice at most: the second time inside the dates JPL just named. */
export async function askHorizons(o: CraftOrbit, nowMs: number, fetchImpl: FetchFn, wait: () => Promise<void>): Promise<{ track: CraftTrack } | { no: string; down?: boolean }> {
  const t0 = Math.floor(nowMs / 1000) * 1000;
  let from = t0 - o.plan.backD * DAY, to = t0 + o.plan.aheadD * DAY;
  for (let go = 0; go < 3; go++) {
    if (go) await wait();
    let r: Awaited<ReturnType<FetchFn>>, body: string;
    try {
      r = await fetchImpl(horizonsUrl(o, from, to), { headers: { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" }, signal: AbortSignal.timeout(60_000) });
      body = await r.text();
    } catch (e) { return { no: `not reached: ${errText(e).slice(0, 80)}`, down: true }; }
    if (!r.ok) return { no: `http ${r.status}`, down: true };
    const got = parseVectors(body, t0);
    if ("rows" in got) return { track: { t0, rows: shorten(thinTrack(got.rows)), gotAt: nowMs } };
    if (got.endsAt !== undefined && got.endsAt < to) to = got.endsAt - 60_000;
    else if (got.startsAt !== undefined && got.startsAt > from) from = got.startsAt + 60_000;
    else return { no: got.no };
    if (to <= nowMs) return { no: `positions ended ${new Date(to).toISOString().slice(0, 10)}` };
    if (from >= to) return { no: got.no };
  }
  return { no: "dates did not settle" };
}

let kept: Kept | null = null;
const file = (baseDir?: string): string => path.join(baseDir || archiveBaseDir(), "deep-space", "positions.json");

function load(baseDir?: string): Kept {
  if (!kept) {
    kept = { craft: {}, missing: {}, askedAt: {} };
    const f = file(baseDir);
    if (fs.existsSync(f)) try {
      const j = JSON.parse(fs.readFileSync(f, "utf8"));
      const listed = new Set(CRAFT_ORBITS.map((o) => o.id));
      for (const k of ["craft", "missing", "askedAt"] as const) for (const [id, v] of Object.entries(j?.[k] ?? {})) if (listed.has(id)) Object.assign(kept[k], { [id]: v });
    } catch (e) { console.error("[datacore] deep space: the kept copy could not be read, asking again:", errText(e)); }
  }
  return kept;
}
function save(k: Kept, baseDir?: string): void {
  const f = file(baseDir);
  try {
    fs.mkdirSync(path.dirname(f), { recursive: true });
    fs.writeFileSync(`${f}.tmp`, JSON.stringify(k));
    fs.renameSync(`${f}.tmp`, f);
  } catch (e) { console.error("[datacore] deep space: could not keep the copy:", errText(e)); }
}

/** Due when never asked, older than its plan, or when its rows run out within a day. A no is asked again after a day. */
export function isDue(o: CraftOrbit, k: Kept, nowMs: number): boolean {
  const asked = k.askedAt[o.id] ?? 0, t = k.craft[o.id];
  if (nowMs - asked < 20 * 3_600_000) return false;
  return !t || nowMs - t.gotAt > o.plan.everyH * 3_600_000 || trackTo(t) - nowMs < DAY;
}

let busy = false;
/** One round: whoever is due, one after another. Stops at the first sign that Horizons is down or does not want us. */
export async function refreshDeepSpace(fetchImpl: FetchFn = fetch as any, now: () => number = Date.now, baseDir?: string, spacingMs = SPACING_MS): Promise<number> {
  if (busy) return 0;
  busy = true;
  const wait = (): Promise<void> => new Promise((r) => { setTimeout(r, spacingMs); });
  let asked = 0;
  try {
    const k = load(baseDir);
    for (const o of CRAFT_ORBITS) {
      if (!isDue(o, k, now())) continue;
      if (asked++) await wait();
      const got = await askHorizons(o, now(), fetchImpl, wait);
      if ("track" in got) { k.craft[o.id] = got.track; delete k.missing[o.id]; }
      else {
        k.missing[o.id] = got.no;
        if (got.down) { console.error(`[datacore] deep space: ${got.no}, next look in an hour`); break; }
      }
      k.askedAt[o.id] = now();
      save(k, baseDir);
    }
  } finally { busy = false; }
  return asked;
}

/** Only craft that JPL has a place for at this moment. */
export function deepSpaceAnswer(nowMs = Date.now(), baseDir?: string): DeepSpaceAnswer {
  const k = load(baseDir), craft: DeepSpaceAnswer["craft"] = {}, missing: DeepSpaceAnswer["missing"] = {};
  for (const o of CRAFT_ORBITS) {
    const t = k.craft[o.id];
    if (t && t.rows.length > 1 && trackTo(t) > nowMs) craft[o.id] = t;
    else missing[o.id] = k.missing[o.id] ?? (t ? "copy too old" : "not asked yet");
  }
  return { source: SOURCE, craft, missing };
}

let polling = false;
export function bootDeepSpacePoll(): void {
  if (polling) return;
  polling = true;
  const look = (): void => { void refreshDeepSpace().catch((e) => console.error("[datacore] deep space:", errText(e))); };
  setTimeout(look, FIRST_LOOK_MS).unref?.();
  setInterval(look, LOOK_EVERY_MS).unref?.();
}

/** Tests only. */
export function resetDeepSpaceForTests(): void { kept = null; busy = false; }
