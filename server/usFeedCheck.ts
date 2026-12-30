// usFeedCheck.ts — a MEASUREMENT of the plane feeds over the United States (2026-12-29, owner: test the
// other feeds next to the current ones; "It's just we're testing it at the moment. It's not we're implementing it").
//
// OFF BY DEFAULT. Nothing here runs, and nothing is asked, unless US_FEED_CHECK=on. Then it runs FOUR
// rounds (SLOTS, New York time), each once, writes how many planes each feed saw, and stops for good: the
// file it keeps says which rounds are done, so a restart neither repeats nor forgets one. EXPIRES_MS after
// its first round it stops whatever is left.
//
// WHAT IT ASKS, the same area in the same moment:
//   - FlyItalyADSB (allowed in a paid product) and adsb.fi (today's main source over the US) at every look;
//   - adsb.lol at LOL_LOOKS of the six looks: it allows 500 requests a day, which the watched planes need.
// Its requests come LAST everywhere: a turn from the shared budget behind the viewers and the watched planes
// (budget.ts), adsb.fi through its one lane (lane.ts), adsb.lol only while its own count shows more than
// LOL_KEEP of what is left of the day (adsbGovernor.ts). No retry: a feed that
// refuses is left alone for the round.
//
// COUNTS ONLY. Addresses are compared in memory within one look and dropped. No address, registration,
// callsign, type or position is kept, logged or served. Nothing goes to the map, the fix bus or the
// archive, and nothing on the map reads this file. No route: the result is in the kept file and one log line per area.
//
// LICENSING. adsb.fi (opendata.adsb.fi) is non-commercial: no look is made in commercial mode or while billing is active.
// REMOVE this file, its start in routes.ts and its test once the four rounds are read.

import fs from "fs";
import path from "path";
import { adsbLolGovernor, adsbLolRequestHeaders, parseRetryAfter, type UpstreamGovernor } from "./adsbGovernor";
import { localHour, metres } from "./airportArrivals";
import { archiveBaseDir } from "./datacoreArchive";
import { flyItalyDiscProvider, type FailoverDiscProvider } from "./flyItalyFeed";
import { UA } from "./globalSweep";
import { billingActive } from "./providerCompliance";
import { ADSB_FI } from "./providers/aircraft/adsbfi";
import { ADSB_LOL } from "./providers/aircraft/adsblol";
import { TURN_ORDER, providerBudget, type ProviderBudget } from "./providers/aircraft/budget";
import { legacyCallAllowed } from "./providers/aircraft/index";
import { providerLane, type ProviderLane } from "./providers/aircraft/lane";

export const CHECK_ENV = "US_FEED_CHECK";
export const CHECK_CALLER = "us-feed-check";
/** adsb.fi's registry key: the gate below asks the licence for it */
const FI_KEY = "adsbfi";
export const TZ = "America/New_York";
/** the hours a round may start in, New York time */
export const SLOTS = [8, 13, 17, 23] as const;
/** minutes past the hour within which a round starts */
export const SLOT_MINUTES = { from: 5, to: 45 } as const;
/** a round cut off (a restart, a feed that refused) may be tried once more, another day */
export const MAX_ATTEMPTS = 2;
export const RETRY_AFTER_MS = 12 * 3_600_000;
/** a feed that fails this often in a round is left alone for it; a refusal does it at once */
export const MAX_FAILS = 3;
const REFUSALS = new Set([401, 403, 429, 503]);
export const LOOKS = 6;
/** the looks (0-based) at which adsb.lol is asked too */
export const LOL_LOOKS: readonly number[] = [0, 3];
/** adsb.lol: this share of its daily limit, for the rest of the day, stays with the others (they plan about 0.6) */
export const LOL_KEEP = 0.8;
/** one area every 6 s: at most 10 requests a minute to any feed */
export const STEP_MS = 6_000;
export const CHECK_TURN_WAIT_MS = 4_000;
export const TIMEOUT_MS = 8_000;
export const EXPIRES_MS = 4 * 86_400_000;
export const RADIUS_NM = 100;
/** a plane counts when a feed has it this far inside the edge, so that one crossing the edge is not a difference */
export const COUNT_NM = 95;
/** a position older than this is not one */
export const FRESH_S = 60;
const LOW_FT = 1_500, NEAR_M = 10_000, FIELD_M = 5_000, NM = 1_852;

export interface CheckAirport { id: string; lat: number; lon: number; elevFt: number }
export interface CheckArea { name: string; kind: "busy" | "quiet"; lat: number; lon: number; airports: CheckAirport[] }
const ap = (id: string, lat: number, lon: number, elevFt: number): CheckAirport => ({ id, lat, lon, elevFt });
export const AREAS: readonly CheckArea[] = [
  { name: "Charlotte", kind: "busy", lat: 35.214, lon: -80.943, airports: [ap("KCLT", 35.214, -80.9431, 748)] },
  { name: "New York", kind: "busy", lat: 40.85, lon: -74.061, airports: [ap("KTEB", 40.8501, -74.0608, 9), ap("KHPN", 41.067, -73.7076, 439)] },
  { name: "Dallas", kind: "busy", lat: 32.847, lon: -96.852, airports: [ap("KDAL", 32.8448, -96.8477, 487), ap("KADS", 32.9686, -96.8364, 644)] },
  { name: "Los Angeles", kind: "busy", lat: 34.1, lon: -118.4, airports: [ap("KVNY", 34.2098, -118.49, 802), ap("KBUR", 34.2028, -118.3581, 778)] },
  { name: "South Florida", kind: "busy", lat: 26.2, lon: -80.17, airports: [ap("KOPF", 25.907, -80.2784, 8), ap("KBCT", 26.3785, -80.1077, 13)] },
  { name: "Aspen and Eagle", kind: "quiet", lat: 39.43, lon: -106.89, airports: [ap("KASE", 39.2232, -106.869, 7820), ap("KEGE", 39.6426, -106.918, 6548)] },
  { name: "Bozeman and Jackson", kind: "quiet", lat: 44.7, lon: -110.95, airports: [ap("KBZN", 45.7789, -111.1537, 4473), ap("KJAC", 43.6073, -110.738, 6451)] },
  { name: "West Texas", kind: "quiet", lat: 31.65, lon: -101.35, airports: [ap("KMAF", 31.9425, -102.202, 2871), ap("KSJT", 31.3577, -100.496, 1919)] },
  { name: "Northern Maine", kind: "quiet", lat: 45.75, lon: -68.43, airports: [ap("KBGR", 44.8064, -68.8267, 192), ap("KPQI", 46.689, -68.0448, 534)] },
  { name: "Northern Nevada", kind: "quiet", lat: 40.8, lon: -116.5, airports: [ap("KEKO", 40.8249, -115.792, 5140)] },
];

/** business jets, by ICAO type */
const JETS = new Set(("C25A C25B C25C C25M C500 C501 C510 C525 C550 C560 C56X C650 C680 C68A C700 C750 CL30 CL35 CL60 GL5T GL6T GL7T GLEX "
  + "GLF2 GLF3 GLF4 GLF5 GLF6 GA4C GA5C GA6C GA7C GA8C G150 G280 GALX ASTR FA10 FA20 FA50 FA7X FA8X F900 F2TH FA6X LJ23 LJ24 LJ25 LJ31 LJ35 LJ40 "
  + "LJ45 LJ55 LJ60 LJ70 LJ75 H25A H25B H25C HA4T HDJT PC24 E50P E55P E545 E550 PRM1 BE40 SF50 EA50 MU30 WW24").split(" "));

/** F = FlyItalyADSB, A = adsb.fi, L = adsb.lol */
export type Feed = "F" | "A" | "L";
export const FEEDS: Record<Feed, string> = { F: "FlyItalyADSB", A: "adsb.fi", L: "adsb.lol" };
const ORDER: readonly Feed[] = ["F", "A", "L"];
/** all planes; business jets; in the air under 1,500 ft near the area's airports; on the ground at them */
export type Group = "all" | "jets" | "low" | "ground";
const GROUPS: readonly Group[] = ["all", "jets", "low", "ground"];

interface Seen { lat: number; lon: number; age: number; jet: boolean; alt: number | null; ground: boolean }

/** One answer (ADS-B Exchange v2 rows) as planes by address; null = not an aircraft list. */
export function readAnswer(raw: unknown, area: { lat: number; lon: number }): Map<string, Seen> | null {
  const r = raw as { ac?: unknown; aircraft?: unknown } | null;
  const rows = Array.isArray(r?.ac) ? r!.ac : Array.isArray(r?.aircraft) ? r!.aircraft : null;
  if (!rows) return null;
  const out = new Map<string, Seen>();
  for (const a of rows as Array<Record<string, unknown>>) {
    const hex = String(a?.hex ?? "").toLowerCase(), lat = a?.lat, lon = a?.lon, age = a?.seen_pos ?? 0;
    // "~" is a made-up address (relayed radar, traffic without one): two feeds never share it
    if (!/^[0-9a-f]{6}$/.test(hex) || typeof lat !== "number" || typeof lon !== "number" || typeof age !== "number" || !(age <= FRESH_S)) continue;
    if (metres(area.lat, area.lon, lat, lon) > RADIUS_NM * NM) continue;
    const alt = a.alt_baro;
    out.set(hex, { lat, lon, age: Math.max(0, age), jet: JETS.has(String(a.t ?? "")), ground: alt === "ground", alt: typeof alt === "number" && Number.isFinite(alt) ? alt : null });
  }
  return out;
}

const heightNear = (s: Seen, airports: readonly CheckAirport[]): { id: string; ft: number } | null => {
  if (s.ground || s.alt == null) return null;
  let best: { id: string; ft: number; m: number } | null = null;
  for (const p of airports) {
    const m = metres(p.lat, p.lon, s.lat, s.lon);
    if (m <= NEAR_M && (!best || m < best.m)) best = { id: p.id, ft: Math.max(0, Math.round(s.alt - p.elevFt)), m };
  }
  return best;
};

export interface AreaResult {
  area: string; kind: "busy" | "quiet";
  /** looks, by the feeds that answered in them ("FA", "FAL") */
  looks: Record<string, number>;
  /** planes, added over the looks: feeds that answered -> group -> exactly which of them had the plane */
  seen: Record<string, Partial<Record<Group, Record<string, number>>>>;
  /** ages of the positions (s), as counts: under 1, under 5, under 15, under 30, up to 60 */
  age: Partial<Record<Feed, number[]>>;
  /** lowest height seen in the air near each airport (ft above it, by pressure: good to a few hundred feet) */
  lowest: Partial<Record<Feed, Record<string, number>>>;
}
const AGE_STEPS = [1, 5, 15, 30, Infinity];
export const newArea = (a: CheckArea): AreaResult => ({ area: a.name, kind: a.kind, looks: {}, seen: {}, age: {}, lowest: {} });

/** Add one look to the counts. The addresses live only in `answers`. */
export function addLook(res: AreaResult, area: CheckArea, answers: Partial<Record<Feed, Map<string, Seen>>>): void {
  const on = ORDER.filter((f) => answers[f]);
  if (on.length < 2) return; // nothing to compare
  const key = on.join("");
  res.looks[key] = (res.looks[key] ?? 0) + 1;
  const every = new Set<string>();
  for (const f of on) {
    const ages = (res.age[f] ??= AGE_STEPS.map(() => 0)), low = (res.lowest[f] ??= {});
    answers[f]!.forEach((s, hex) => {
      every.add(hex);
      ages[AGE_STEPS.findIndex((x) => s.age < x)]++;
      const h = heightNear(s, area.airports);
      if (h) low[h.id] = Math.min(low[h.id] ?? Infinity, h.ft);
    });
  }
  const table = (res.seen[key] ??= {});
  every.forEach((hex) => {
    const had = on.filter((f) => answers[f]!.has(hex)), rows = had.map((f) => answers[f]!.get(hex)!);
    if (!rows.some((s) => metres(area.lat, area.lon, s.lat, s.lon) <= COUNT_NM * NM)) return;
    const is: Record<Group, boolean> = {
      all: true,
      jets: rows.some((s) => s.jet),
      low: rows.some((s) => { const h = heightNear(s, area.airports); return h != null && h.ft < LOW_FT; }),
      ground: rows.some((s) => s.ground && area.airports.some((p) => metres(p.lat, p.lon, s.lat, s.lon) <= FIELD_M)),
    };
    for (const g of GROUPS) if (is[g]) { const t = (table[g] ??= {}), k = had.join(""); t[k] = (t[k] ?? 0) + 1; }
  });
}

export interface RoundResult { slot: number; started_at: string; ended_at: string; asked: Record<Feed, number>; answered: Record<Feed, number>; left_alone: Partial<Record<Feed, string>>; skipped: { turn: number; lol_kept_for_others: number }; areas: AreaResult[] }
export interface CheckState { v: 1; first_at: number | null; slots: Record<string, { attempts: number; done: boolean; at: number }>; rounds: RoundResult[]; finished: string | null }
const fresh = (): CheckState => ({ v: 1, first_at: null, slots: {}, rounds: [], finished: null });

export function checkOffReason(env: NodeJS.ProcessEnv = process.env): string | null {
  if (String(env[CHECK_ENV] ?? "").trim().toLowerCase() !== "on") return `${CHECK_ENV} is not "on"`;
  if (billingActive(env)) return "billing is active: adsb.fi is non-commercial";
  if (!legacyCallAllowed(FI_KEY, env)) return "commercial mode: adsb.fi is non-commercial";
  if (!flyItalyDiscProvider(env)) return "no FlyItalyADSB key: nothing to compare";
  return null;
}

/** the round that may start now, or null */
export function dueSlot(state: CheckState, now: number): number | null {
  if (state.finished) return null;
  const hour = localHour(now, TZ), minute = new Date(now).getUTCMinutes(); // New York is whole hours from UTC
  if (!(SLOTS as readonly number[]).includes(hour) || minute < SLOT_MINUTES.from || minute >= SLOT_MINUTES.to) return null;
  const s = state.slots[hour];
  return s && (s.done || s.attempts >= MAX_ATTEMPTS || now - s.at < RETRY_AFTER_MS) ? null : hour;
}

export function finishedReason(state: CheckState, now: number): string | null {
  if (SLOTS.every((h) => { const s = state.slots[h]; return !!s && (s.done || s.attempts >= MAX_ATTEMPTS); })) return "all four rounds are over";
  return state.first_at != null && now - state.first_at > EXPIRES_MS ? "time is up" : null;
}

export interface CheckDeps {
  env?: NodeJS.ProcessEnv; now?: () => number; sleep?: (ms: number) => Promise<void>; fetchImpl?: typeof fetch; file?: string; log?: (line: string) => void;
  fly?: FailoverDiscProvider | null; flyBudget?: Pick<ProviderBudget, "tryTake"> | null;
  fiBudget?: Pick<ProviderBudget, "acquire"> | null; fiLane?: Pick<ProviderLane, "send" | "heldUntil"> | null; governor?: UpstreamGovernor;
}
export const checkFile = (): string => path.join(path.dirname(archiveBaseDir()), "feed_check", "us.json");

export interface FeedCheck { tick(): Promise<"off" | "finished" | "busy" | "waiting" | "ran">; state(): CheckState; start(): void; stop(): void }

export function createFeedCheck(deps: CheckDeps = {}): FeedCheck {
  const env = deps.env ?? process.env, now = deps.now ?? Date.now, fetchImpl = deps.fetchImpl ?? fetch, log = deps.log ?? ((l: string) => console.log(l));
  const file = deps.file ?? checkFile(), gov = deps.governor ?? adsbLolGovernor;
  const sleep = deps.sleep ?? ((ms: number) => new Promise<void>((r) => { const t = setTimeout(r, ms); (t as { unref?: () => void }).unref?.(); }));
  const fly = deps.fly !== undefined ? deps.fly : flyItalyDiscProvider(env);
  const flyBudget = deps.flyBudget !== undefined ? deps.flyBudget : providerBudget("flyitalyadsb");
  const fiBudget = deps.fiBudget !== undefined ? deps.fiBudget : providerBudget(FI_KEY), fiLane = deps.fiLane !== undefined ? deps.fiLane : providerLane(FI_KEY);
  let state: CheckState | null = null, busy = false, stopped = false;
  let timer: ReturnType<typeof setInterval> | null = null;

  const load = async (): Promise<CheckState> => {
    if (state) return state;
    try {
      const s = JSON.parse(await fs.promises.readFile(file, "utf8")) as CheckState;
      if (s?.v !== 1 || typeof s.slots !== "object" || !Array.isArray(s.rounds)) throw new Error("not a feed check file");
      state = s;
    } catch (e) {
      // a file that is there and cannot be read must not start the rounds over
      if ((e as NodeJS.ErrnoException).code !== "ENOENT") { state = { ...fresh(), finished: "its file could not be read" }; log(`[feed-check] ${state.finished}: nothing is asked`); }
      else state = fresh();
    }
    return state;
  };
  const save = async (s: CheckState): Promise<void> => {
    await fs.promises.mkdir(path.dirname(file), { recursive: true });
    await fs.promises.writeFile(`${file}.tmp`, JSON.stringify(s));
    await fs.promises.rename(`${file}.tmp`, file);
  };

  const round = async (slot: number): Promise<{ r: RoundResult; whole: boolean }> => {
    const r: RoundResult = { slot, started_at: new Date(now()).toISOString(), ended_at: "", asked: { F: 0, A: 0, L: 0 }, answered: { F: 0, A: 0, L: 0 }, left_alone: {}, skipped: { turn: 0, lol_kept_for_others: 0 }, areas: AREAS.map(newArea) };
    type Res = Awaited<ReturnType<typeof fetch>>;
    const fails: Record<Feed, number> = { F: 0, A: 0, L: 0 };
    const failed = (f: Feed, why: string, refused = false): null => { if (refused || ++fails[f] >= MAX_FAILS) r.left_alone[f] = why; return null; };
    /** one request, never sent again */
    const ask = async (f: Feed, area: CheckArea, send: () => Promise<Res | null>): Promise<Map<string, Seen> | null> => {
      try {
        const res = await send();
        if (!res) return null;
        if (!res.ok) return failed(f, `answered ${res.status}`, REFUSALS.has(res.status));
        const planes = readAnswer(await res.json(), area);
        if (!planes) return failed(f, "answered without an aircraft list");
        r.answered[f]++;
        return planes;
      } catch (e) {
        return failed(f, e instanceof Error && e.name === "TimeoutError" ? "no answer in time" : "no answer");
      }
    };
    const get = (url: string, headers: Record<string, string>) => fetchImpl(url, { headers, signal: AbortSignal.timeout(TIMEOUT_MS) });

    for (let look = 0; look < LOOKS; look++) {
      for (let i = 0; i < AREAS.length; i++) {
        if (stopped || checkOffReason(env)) return { r, whole: false };
        const area = AREAS[i], began = now();
        // both main feeds or neither: a look with one of them compares nothing
        if (r.left_alone.F || r.left_alone.A) return { r, whole: false };
        const held = fly?.month?.heldUntil(began) ?? 0;
        if (!fly || held > 0) { r.left_alone.F = "its month is nearly used"; return { r, whole: false }; }
        const turn = !!fiBudget && !!fiLane && !fiLane.heldUntil()
          && await fiBudget.acquire(CHECK_CALLER, CHECK_TURN_WAIT_MS, sleep, now, { rank: TURN_ORDER.ground + 1, asked: began })
          && (flyBudget ? flyBudget.tryTake(now(), CHECK_CALLER, "fg") : true);
        if (!turn) r.skipped.turn++;
        else {
          let lol = LOL_LOOKS.includes(look) && !r.left_alone.L;
          if (lol && (gov.quotaBlocked(now()) || !gov.dayTrackAllowed(now(), LOL_KEEP))) { lol = false; r.skipped.lol_kept_for_others++; }
          const [A, F, L] = await Promise.all([
            ask("A", area, async () => {
              const out = await fiLane!.send(CHECK_CALLER, () => { r.asked.A++; return get(ADSB_FI.endpoints.disc!(area.lat, area.lon, RADIUS_NM), { ...UA }); }, CHECK_TURN_WAIT_MS);
              return out.sent ? out.res : null;
            }),
            ask("F", area, async () => {
              r.asked.F++;
              const res = await get(fly.url(area.lat, area.lon, RADIUS_NM), { ...UA, ...fly.headers });
              fly.month?.note(res.headers, now());
              return res;
            }),
            lol ? ask("L", area, async () => {
              r.asked.L++;
              gov.noteRequest("fg", now());
              let answered = false;
              try {
                const res = await get(ADSB_LOL.endpoints.disc!(area.lat, area.lon, RADIUS_NM), adsbLolRequestHeaders(env));
                answered = true;
                gov.noteQuota(res.headers, now(), res.status);
                gov.noteResult("fg", res.status, now(), parseRetryAfter(res.headers.get("retry-after"), now()));
                return res;
              } finally { if (!answered) gov.noteResult("fg", 0, now()); }
            }) : Promise.resolve(null),
          ]);
          if (A && F) addLook(r.areas[i], area, { F, A, ...(L ? { L } : {}) });
        }
        await sleep(Math.max(0, STEP_MS - (now() - began)));
      }
    }
    return { r, whole: true };
  };

  const self: FeedCheck = {
    state: () => state ?? fresh(),
    async tick() {
      if (busy) return "busy";
      if (checkOffReason(env)) return "off";
      busy = true;
      try {
        const s = await load();
        const over = s.finished ?? finishedReason(s, now());
        if (over) {
          if (!s.finished) { s.finished = over; await save(s); }
          log(`[feed-check] finished (${over}): nothing more is asked`);
          self.stop();
          return "finished";
        }
        const slot = dueSlot(s, now());
        if (slot == null) return "waiting";
        s.first_at ??= now();
        const mark = (s.slots[slot] ??= { attempts: 0, done: false, at: 0 });
        mark.attempts++;
        mark.at = now();
        await save(s); // before the first request: a round that cannot be recorded is not run
        log(`[feed-check] round ${slot}:00 starts`);
        const { r, whole } = await round(slot);
        r.ended_at = new Date(now()).toISOString();
        if (stopped) return "ran";
        mark.done = whole; // else it is tried once more, another day
        s.rounds.push(r);
        await save(s);
        const { areas, ...head } = r;
        log(`[feed-check] ${JSON.stringify(head)}`);
        for (const a of areas) log(`[feed-check] ${slot}:00 ${JSON.stringify(a)}`);
        return "ran";
      } catch (e) {
        log(`[feed-check] stopped: ${(e as NodeJS.ErrnoException).code ?? "error"}`);
        self.stop();
        return "finished";
      } finally { busy = false; }
    },
    start() {
      if (timer || checkOffReason(env)) return;
      log(`[feed-check] on: four rounds, ${SLOTS.map((h) => `${h}:00`).join(", ")} New York time, then it stops`);
      timer = setInterval(() => { void self.tick(); }, 60_000);
      (timer as { unref?: () => void }).unref?.();
    },
    stop() { stopped = true; if (timer) { clearInterval(timer); timer = null; } },
  };
  return self;
}

/** Called once at boot. Off (the default): no timer, no file, no request. */
export function startUsFeedCheck(deps: CheckDeps = {}): FeedCheck | null {
  if (checkOffReason(deps.env ?? process.env)) return null;
  const c = createFeedCheck(deps);
  c.start();
  return c;
}
