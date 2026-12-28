// ARRIVAL LOG (2026-12-28; see airportArrivals.ts for what is worked out and cltGround.ts
// for the feed): keeps every landing at Charlotte Douglas, one line each, and answers
//   GET /api/data/airport-arrivals/kclt     runways, taxi times, planes taxiing in, recent landings
//   GET /api/data/aircraft/landing/:hex     one plane: its landing runway and when it should be in
// The plane card reads the second one through /api/data/procedures/runway (procedures.ts).
//
// KEPT: one JSON line per landing in airport_arrivals/KCLT-YYYY-MM.jsonl beside the archive
// (about 3 MB a month), read back at start. It is not a stream of positions and has no public
// download. A list of who parked where and when is about people for a private or company plane,
// so visitors get scheduled airline flights only (filedPlanPrivacy.ts's table); the signed-in owner gets every row. The counts and the
// times use every landing.
//
// AN ESTIMATE SAYS SO. Until this log has MIN_OWN timed taxis for a runway, the time given is
// the recorded days' time to the terminal's SIDE (KCLT.json `prior`), never called a gate time.

import fs from "fs";
import path from "path";
import type { Express } from "express";
import {
  ArrivalTracker, MIN_OWN, airlineOf, estimateTaxi, likelyArea, spread, stripOf,
  type AirportSpec, type ArrivalFix, type Landing, type Spread, type TaxiEstimate,
} from "./airportArrivals";
import { subscribeFixes, type FixBatch } from "./aircraftFixBus";
import { archiveBaseDir } from "./datacoreArchive";
import { createGroundWatch, type GroundWatch } from "./cltGround";
import { isOwnerSession } from "./ownerAccess";
import { runwayEnds, type RunwayEnd } from "./runwayDetect";
import { registerHeapGauge } from "./heapDiag";
import type { AirportData } from "./cifp";
import kclt from "../datacore/airports/KCLT.json";

export const KCLT = kclt as unknown as AirportSpec;
const M_FT = 3.28084, KT = 1.943844, FPM = 196.85;

/** one mapped row of the fix bus → a position report with its own time; null = no usable time or position */
export function fixOf(b: FixBatch, a: FixBatch["aircraft"][number]): ArrivalFix | null {
  if (!Number.isFinite(a.lat) || !Number.isFinite(a.lon) || typeof a.icao24 !== "string") return null;
  const age = (a as { seen_pos?: number | null }).seen_pos;
  const t = a.seen_at_ms ?? (typeof age === "number" ? (b.upstreamNowMs ?? b.fetchedAt) - age * 1000 : null);
  if (t == null || !Number.isFinite(t) || t > b.fetchedAt + 5_000 || b.fetchedAt - t > 10 * 60_000) return null;
  return {
    hex: a.icao24.toLowerCase(), reg: a.registration || null, type: a.type ?? null, callsign: a.callsign || null,
    lat: a.lat, lon: a.lon, altFt: a.altitude_m == null ? null : a.altitude_m * M_FT, onGround: a.on_ground,
    gsKt: a.velocity_ms == null ? null : a.velocity_ms * KT, trk: a.heading ?? null,
    vsFpm: a.vertical_rate_ms == null ? null : a.vertical_rate_ms * FPM, t: Math.round(t),
  };
}

export interface LandingView {
  airport: string; airport_name: string;
  state: "on_final" | "taxiing" | "parked" | "landed";
  runway: string; strip: string | null;
  /** [lon, lat] of the runway's two ends, the landing end first */
  line: [[number, number], [number, number]] | null;
  /** touchdown: seen, or (on final) expected */
  down_at: number; down_expected: boolean;
  /** an airline flight seen between the inner runways, where the terminals are */
  on_side: boolean;
  parked_at: number | null; place: string | null; taxi_min: number | null;
  /** where this plane usually parks, from its own (or its airline's) past stops; null when they don't agree */
  usual: string | null;
  estimate: TaxiEstimate | null;
  honesty: string;
}
export const LANDING_HONESTY = "Runway and times are read from the plane's own position reports against the FAA's published runways. Not an ATC assignment, and not from the airline.";

/** Pure: what the card says about one plane now. null = nothing at this airport. */
export function landingView(tr: ArrivalTracker, hex: string, now: number): LandingView | null {
  const spec = tr.spec, rows = tr.history();
  const base = { airport: spec.icao, airport_name: spec.name, honesty: LANDING_HONESTY };
  const line = (id: string): LandingView["line"] => {
    const at = (x: string | undefined) => tr.runways().find((r) => r.id === x), a = at(id), b = at(stripOf(spec, id)?.ends.find((e) => e !== id));
    return a && b ? [[a.lon, a.lat], [b.lon, b.lat]] : null;
  };
  const est = (runway: string, downAt: number, callsign: string | null) =>
    estimateTaxi(spec, rows, { runway, downAt, area: likelyArea(rows, { hex, callsign }), airline: airlineOf(callsign) != null });
  const usual = (callsign: string | null) => { const k = likelyArea(rows, { hex, callsign }); return spec.areas.find((a) => a.key === k)?.name ?? null; };
  const fin = tr.onFinal(hex, now);
  if (fin) {
    return { ...base, state: "on_final", runway: fin.runway, strip: stripOf(spec, fin.runway)?.name ?? null, line: line(fin.runway), down_at: fin.lands_at, down_expected: true, on_side: false,
      parked_at: null, place: null, taxi_min: null, usual: usual(tr.callsign(hex)), estimate: est(fin.runway, fin.lands_at, tr.callsign(hex)) };
  }
  const l = tr.latest(hex, now);
  if (!l) return null;
  const out = { ...base, runway: l.runway, strip: stripOf(spec, l.runway)?.name ?? null, line: line(l.runway), down_at: l.down_at, down_expected: false, on_side: l.side_seen && airlineOf(l.callsign) != null,
    parked_at: l.parked_at, place: l.place, taxi_min: l.taxi_s == null ? null : Math.round(l.taxi_s / 60), usual: l.parked_at != null ? null : usual(l.callsign) };
  if (l.parked_at != null) return { ...out, state: "parked", estimate: null };
  const e = est(l.runway, l.down_at, l.callsign);
  const live = tr.moving(now).includes(l);
  // it is on the terminal side already: a time to get there has nothing left to say
  return { ...out, state: live ? "taxiing" : "landed", estimate: live && !(e?.to === "side" && l.side_seen) ? e : null };
}

export interface TaxiRow { runway: string; strip: string | null; landings: number; gate: Spread | null; ramp: Spread | null; side: Spread | null }
/** Pure: the board for the airport card and the plot. `all` = the owner. */
export function board(tr: ArrivalTracker, now: number, all: boolean) {
  const spec = tr.spec, rows = tr.history();
  const kind = (l: Landing) => spec.areas.find((a) => a.key === l.area)?.kind;
  const mins = (list: Landing[]) => spread(list.filter((l) => l.taxi_s != null).map((l) => (l.taxi_s as number) / 60));
  const taxi: TaxiRow[] = spec.runways.map(({ id }) => {
    const on = rows.filter((l) => l.runway === id);
    return { runway: id, strip: stripOf(spec, id)?.key ?? null, landings: on.length,
      gate: mins(on.filter((l) => kind(l) === "terminal")), ramp: mins(on.filter((l) => kind(l) === "ramp")), side: spec.prior?.by_runway[id] ?? null };
  });
  const show = (l: Landing) => all || airlineOf(l.callsign) != null;
  const row = (l: Landing) => ({ hex: l.hex, reg: l.reg, type: l.type, callsign: l.callsign, runway: l.runway, down_at: l.down_at, parked_at: l.parked_at, place: l.place, taxi_min: l.taxi_s == null ? null : Math.round(l.taxi_s / 6) / 10, note: l.note });
  const moving = tr.moving(now);
  const day = [...rows, ...tr.taxiing()].filter((l) => now - l.down_at < 86_400_000);
  const lastHour = day.filter((l) => now - l.down_at < 3600_000);
  return {
    airport: spec.icao, name: spec.name, at: now, tz: spec.tz,
    runways: tr.runways().map((e) => ({ id: e.id, lat: e.lat, lon: e.lon, heading: Math.round(e.headingTrue), length_m: Math.round(e.lengthM) })),
    strips: spec.strips, taxi, min_own: MIN_OWN, prior: spec.prior ? { what: spec.prior.what, source: spec.prior.source, days: spec.prior.days, landings: spec.prior.landings, from: spec.prior.from, to: spec.prior.to } : null,
    since: rows[0]?.down_at ?? null, landings: rows.length, landings_24h: day.length,
    landing_now: spec.runways.map((r) => ({ runway: r.id, n: lastHour.filter((l) => l.runway === r.id).length })).filter((x) => x.n > 0),
    taxiing: moving.filter(show).map((l) => ({ ...row(l), estimate: landingView(tr, l.hex, now)?.estimate ?? null })),
    // a plane that went quiet before it was seen to park is listed too, without a time
    recent: [...rows, ...tr.taxiing().filter((l) => !moving.includes(l))].filter(show).sort((a, b) => b.down_at - a.down_at).slice(0, 40).map(row),
    private_hidden: all ? 0 : day.filter((l) => !show(l)).length,
    sources: spec.source, honesty: LANDING_HONESTY,
  };
}

// ── the kept file ──────────────────────────────────────────────────────────
export const logDir = (): string => path.join(path.dirname(archiveBaseDir()), "airport_arrivals");
const monthFile = (dir: string, icao: string, ms: number) => path.join(dir, `${icao}-${new Date(ms).toISOString().slice(0, 7)}.jsonl`);

export async function readLog(dir: string, icao: string, now: number): Promise<Landing[]> {
  const out: Landing[] = [];
  const months = new Set([0, 31, 62].map((d) => monthFile(dir, icao, now - d * 86_400_000)));
  for (const fp of Array.from(months)) {
    let text = "";
    try { text = await fs.promises.readFile(fp, "utf8"); } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== "ENOENT") console.error("[arrival-log] read:", fp, (e as Error).message);
      continue;
    }
    for (const line of text.split("\n")) {
      if (!line) continue;
      try { const l = JSON.parse(line) as Landing; if (typeof l.hex === "string" && Number.isFinite(l.down_at) && typeof l.runway === "string") out.push(l); } catch { console.warn("[arrival-log] skipped a line cut by a crash:", fp); }
    }
  }
  return out;
}

export interface ArrivalLog { tracker: ArrivalTracker; watch: GroundWatch; onBatch(b: FixBatch): void; ready: Promise<void>; stop(): void }
let running: ArrivalLog | null = null;
/** may this reader be told about this plane's landing? */
export const tellable = (tr: ArrivalTracker, hex: string, now: number, all: boolean): boolean => all || airlineOf(tr.latest(hex, now)?.callsign ?? tr.callsign(hex)) != null;
/** The plane card's lines, from /api/data/procedures/runway; null before the log runs. A plane the
 *  card shows flying has no landing to tell, however recent (it may have left while this was down).
 *  `all` = the owner: a visitor gets airline flights only, as on the board. */
export function landingFor(hex: string, fix: { onGround: boolean; altFt: number | null }, all: boolean, now = Date.now()): LandingView | null {
  const v = running && tellable(running.tracker, hex, now, all) ? landingView(running.tracker, hex, now) : null;
  const flying = !fix.onGround && fix.altFt != null && fix.altFt > KCLT.elev_ft + 500;
  return v && flying && v.state !== "on_final" ? null : v;
}

export function startArrivalLog(deps: { dir?: string; watch?: GroundWatch; now?: () => number; poll?: boolean; cifp?: () => Promise<AirportData | null> | AirportData | null } = {}): ArrivalLog {
  const now = deps.now ?? Date.now, dir = deps.dir ?? logDir();
  let writes: Promise<void> = Promise.resolve();
  const tracker = new ArrivalTracker(KCLT, (l) => {
    writes = writes.then(async () => {
      await fs.promises.mkdir(dir, { recursive: true });
      await fs.promises.appendFile(monthFile(dir, KCLT.icao, l.down_at), JSON.stringify(l) + "\n");
    }).catch((e) => console.error("[arrival-log] write:", (e as Error).message));
  });
  const watch = deps.watch ?? createGroundWatch({ center: KCLT.center, tz: KCLT.tz });
  let feedOk: number | null = null;
  const onBatch = (b: FixBatch) => {
    watch.onBatch(b);
    for (const a of b.aircraft) { const f = fixOf(b, a); if (f) tracker.push(f); }
  };
  const off = subscribeFixes(onBatch);
  const ready = readLog(dir, KCLT.icao, now()).then((rows) => tracker.restore(rows));
  const runways = async () => {
    try {
      const ap = await deps.cifp?.();
      const ends: RunwayEnd[] | null = ap ? runwayEnds(ap) : null;
      tracker.setEnds(ends);
    } catch (e) { console.warn("[arrival-log] FAA runway file not read, using the saved ends:", (e as Error).message); }
  };
  const minute = setInterval(() => { feedOk = watch.feedOkAt() ?? feedOk; tracker.tick(now(), feedOk); }, 60_000);
  const daily = setInterval(() => { void runways(); }, 6 * 3600_000);
  const first = setTimeout(() => { void runways(); }, 90_000);
  for (const t of [minute, daily, first]) (t as { unref?: () => void }).unref?.();
  if (deps.poll !== false) watch.start();
  registerHeapGauge("arrivalLog.landings", () => ({ entries: tracker.history().length, cap: 60_000 }));
  running = { tracker, watch, onBatch, ready, stop() { off(); watch.stop(); clearInterval(minute); clearInterval(daily); clearTimeout(first); running = null; } };
  return running;
}

export function registerArrivalRoutes(app: Express, log: ArrivalLog): void {
  app.get("/api/data/airport-arrivals/:icao", (req, res) => {
    if (String(req.params.icao).toUpperCase() !== KCLT.icao) return res.status(404).json({ error: "Landings are kept for KCLT only.", airports: [KCLT.icao] });
    const owner = isOwnerSession(req);
    res.set("Cache-Control", owner ? "no-store" : "public, max-age=15");
    res.json({ ...board(log.tracker, Date.now(), owner), feed: log.watch.status() });
  });
  app.get("/api/data/aircraft/landing/:hex", (req, res) => {
    const hex = String(req.params.hex || "").toLowerCase();
    if (!/^[0-9a-f]{6}$/.test(hex)) return res.status(400).json({ error: "icao24 hex required (6 hex digits)" });
    const owner = isOwnerSession(req), now = Date.now();
    res.set("Cache-Control", owner ? "no-store" : "public, max-age=5");
    res.json({ hex, landing: tellable(log.tracker, hex, now, owner) ? landingView(log.tracker, hex, now) : null });
  });
}
