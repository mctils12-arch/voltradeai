// THIRD AIS SOURCE — Kystverket (Norwegian Coastal Administration), open live
// stream, added 2026-12-27 (owner's choice).
//
// WHY NOW: aisstream.io, the only worldwide ship source this server has, says
// on its own page that its stream ends on 31 December 2026 and existing keys
// stop working. After that only Fintraffic/Digitraffic (Finnish waters) would
// be left. This adds the Norwegian economic zone and the protection zones off
// Svalbard and Jan Mayen. It is NOT a worldwide replacement and nothing here
// says it is.
//
// ACCESS: a raw TCP stream of NMEA 0183 AIS sentences, no key and no sign-up,
// at the address Kystverket publishes (kystverket.no, "Access to AIS data",
// read 2026-12-27). Fishing vessels under 15 m and leisure craft under 45 m
// are left out by Kystverket at the source.
//
// LICENCE (MONETIZATION TRIPWIRE): NLOD 2.0. Use, storage, redistribution and
// commercial use are allowed with the credit below.
//
// HONESTY: every position is a decoded broadcast. Sentences whose checksum
// fails, positions marked "not available" and unknown message types are
// dropped and counted, never repaired or guessed.
//
// No trading imports (SPINOUT-READY DATA LAYER).

import net from "net";
import type { AisFix } from "./aisFeed";

/** the credit NLOD 2.0 asks for */
export const KYSTVERKET_AIS_ATTRIBUTION =
  "Contains data under the Norwegian licence for Open Government data (NLOD) distributed by Kystverket";
export const KYSTVERKET_AIS_HOST = "153.44.253.27";
export const KYSTVERKET_AIS_PORT = 5631;
export const KYSTVERKET_AIS_COVERAGE = "Norwegian economic zone, Svalbard and Jan Mayen";

// ── AIS payload bits (ITU-R M.1371) ─────────────────────────────────────────
/** 6-bit armoured payload -> one byte (0/1) per bit; null for an illegal character */
export function payloadBits(payload: string, fill: number): Uint8Array | null {
  if (!(fill >= 0 && fill <= 5)) return null;
  const n = payload.length * 6 - fill;
  if (n <= 0) return null;
  const out = new Uint8Array(payload.length * 6);
  for (let i = 0; i < payload.length; i++) {
    let c = payload.charCodeAt(i) - 48;
    if (c < 0 || c > 71 || (c > 39 && c < 48)) return null;
    if (c > 40) c -= 8;
    for (let b = 0; b < 6; b++) out[i * 6 + b] = (c >> (5 - b)) & 1;
  }
  return out.subarray(0, n);
}
const uint = (b: Uint8Array, at: number, len: number): number => {
  let v = 0;
  for (let i = 0; i < len; i++) v = v * 2 + (b[at + i] ?? 0);
  return v;
};
const sint = (b: Uint8Array, at: number, len: number): number => {
  const v = uint(b, at, len);
  return b[at] ? v - 2 ** len : v;
};
const text = (b: Uint8Array, at: number, chars: number): string | null => {
  let s = "";
  for (let i = 0; i < chars && at + i * 6 + 6 <= b.length; i++) {
    const c = uint(b, at + i * 6, 6);
    if (c === 0) break; // '@' ends the text
    s += String.fromCharCode(c < 32 ? c + 64 : c);
  }
  s = s.trim();
  return s.length ? s : null;
};

export interface AisStatic { mmsi: string; name: string | null; shiptype: number | null; destination: string | null }
export type AisDecoded =
  | { kind: "position"; fix: Omit<AisFix, "at" | "name" | "shiptype" | "destination"> }
  | { kind: "static"; static: AisStatic };

/** Only ship stations (MID 201-775 first): base stations, aids to navigation,
 *  SAR aircraft and handhelds use other MMSI forms and are not ships. */
const isShipMmsi = (m: number): boolean => m >= 201_000_000 && m <= 775_999_999;

/** One complete payload -> a position, a static report, or null. */
export function decodeAis(payload: string, fill: number): AisDecoded | null {
  const b = payloadBits(payload, fill);
  if (!b || b.length < 38) return null;
  const type = uint(b, 0, 6);
  const id = uint(b, 8, 30);
  if (!isShipMmsi(id)) return null;
  const mmsi = String(id);

  // [longitude bit, speed bit, course bit] by message type
  const at = type >= 1 && type <= 3 ? { lon: 61, sog: 50, cog: 116, min: 128 }
    : type === 18 || type === 19 ? { lon: 57, sog: 46, cog: 112, min: 124 } : null;
  if (at) {
    if (b.length < at.min) return null;
    const lon = sint(b, at.lon, 28) / 600_000;
    const lat = sint(b, at.lon + 28, 27) / 600_000;
    if (Math.abs(lat) > 90 || Math.abs(lon) > 180) return null; // 91 / 181 = not available
    const sog = uint(b, at.sog, 10);
    const cog = uint(b, at.cog, 12);
    const nav = type <= 3 ? uint(b, 38, 4) : 15;
    return { kind: "position", fix: {
      mmsi, lat: +lat.toFixed(6), lon: +lon.toFixed(6),
      sog: sog === 1023 ? null : sog / 10, cog: cog >= 3600 ? null : cog / 10,
      navStatus: nav <= 14 ? nav : null,
    } };
  }
  const ship = (n: number): number | null => (n > 0 ? n : null); // 0 = not available
  if (type === 5 && b.length >= 420) {
    return { kind: "static", static: { mmsi, name: text(b, 112, 20), shiptype: ship(uint(b, 232, 8)), destination: text(b, 302, 20) } };
  }
  if (type === 24 && b.length >= 160) {
    const part = uint(b, 38, 2);
    if (part === 0) return { kind: "static", static: { mmsi, name: text(b, 40, 20), shiptype: null, destination: null } };
    if (part === 1) return { kind: "static", static: { mmsi, name: null, shiptype: ship(uint(b, 40, 8)), destination: null } };
  }
  return null;
}

// ── NMEA sentences ──────────────────────────────────────────────────────────
const xor = (s: string): number => { let x = 0; for (let i = 0; i < s.length; i++) x ^= s.charCodeAt(i); return x; };
const goodSum = (body: string, sum: string): boolean => /^[0-9A-Fa-f]{2}$/.test(sum) && xor(body) === parseInt(sum, 16);

export interface AisCounters { lines: number; bad: number; positions: number; statics: number; ignored: number }
/** parts of an unfinished multi-sentence message are dropped after this */
export const PART_TTL_MS = 30_000;
export const MAX_PENDING_PARTS = 2_000;

/** Line in, decoded message (and its broadcast time) out. Holds only the
 *  unfinished multi-sentence messages, bounded by count and age. */
export class AisSentenceDecoder {
  readonly counters: AisCounters = { lines: 0, bad: 0, positions: 0, statics: 0, ignored: 0 };
  private pending = new Map<string, { parts: (string | undefined)[]; at: number; time: number | null }>();

  push(raw: string, nowMs: number): { msg: AisDecoded; atSec: number | null } | null {
    let line = raw.trim();
    if (!line) return null;
    this.counters.lines++;
    // NMEA tag block: \s:<station>,c:<unix seconds>*hh\ before the sentence
    let time: number | null = null;
    let station = "";
    if (line[0] === "\\") {
      const end = line.indexOf("\\", 1);
      const m = end > 0 ? /^(.*)\*([0-9A-Fa-f]{2})$/.exec(line.slice(1, end)) : null;
      if (m && goodSum(m[1], m[2])) {
        for (const f of m[1].split(",")) {
          if (f.startsWith("c:")) { const c = Number(f.slice(2)); if (Number.isFinite(c) && c > 0) time = c > 1e11 ? Math.floor(c / 1000) : c; }
          else if (f.startsWith("s:")) station = f.slice(2);
        }
      }
      line = end > 0 ? line.slice(end + 1) : "";
    }
    const s = /^[!$]([A-Z]{2}VDM,(\d),(\d),(\d?),([AB12]?),([^,]*),(\d))\*([0-9A-Fa-f]{2})/.exec(line);
    if (!s || !goodSum(s[1], s[8])) { this.counters.bad++; return null; }
    const total = Number(s[2]), part = Number(s[3]);
    let payload = s[6];
    if (total > 1) {
      const key = `${station}|${s[4]}|${s[5]}|${total}`;
      let p = this.pending.get(key);
      if (!p || part === 1 || nowMs - p.at > PART_TTL_MS) {
        p = { parts: new Array(total), at: nowMs, time };
        this.pending.delete(key);
        this.pending.set(key, p);
        while (this.pending.size > MAX_PENDING_PARTS) this.pending.delete(this.pending.keys().next().value as string);
      }
      if (part < 1 || part > total) { this.counters.bad++; return null; }
      p.parts[part - 1] = payload;
      for (let i = 0; i < total; i++) if (p.parts[i] === undefined) return null;
      this.pending.delete(key);
      payload = p.parts.join("");
      time = p.time ?? time;
    }
    const msg = decodeAis(payload, Number(s[7]));
    if (!msg) { this.counters.ignored++; return null; }
    this.counters[msg.kind === "position" ? "positions" : "statics"]++;
    return { msg, atSec: time };
  }
  get pendingSize(): number { return this.pending.size; }
}

/** The broadcast time in SECONDS: the station's own stamp when it is close to
 *  our clock, else when we received it. A wrong station clock never dates a ship. */
export function fixTimeSec(stampSec: number | null, nowMs: number): number {
  const now = Math.floor(nowMs / 1000);
  return stampSec != null && stampSec <= now + 60 && stampSec >= now - 600 ? stampSec : now;
}

// ── the connection ──────────────────────────────────────────────────────────
/** no byte for this long = a dead connection: closed and dialled again */
export const NORWAY_SILENT_MS = 90_000;
export const NORWAY_RETRY_MIN_MS = 5_000;
export const NORWAY_RETRY_MAX_MS = 5 * 60_000;
const MAX_LINE = 8_192;

export interface NorwaySourceStatus {
  status: "ok" | "error" | "never";
  /** ships with a position in the last 10 minutes */
  count: number;
  last_message_at?: number;
  error?: string;
  counters: AisCounters;
}
export interface NorwayFeedDeps {
  onFix: (f: AisFix) => void;
  onStatic: (s: AisStatic) => void;
  connect?: () => net.Socket;
  now?: () => number;
  log?: (m: string) => void;
}

/** Open the stream and keep it open. `stop()` closes it for good. */
export function startNorwayAis(deps: NorwayFeedDeps): { status: () => NorwaySourceStatus; stop: () => void } {
  const now = deps.now ?? Date.now;
  const log = deps.log ?? ((m: string) => console.error(m));
  const connect = deps.connect ?? (() => net.connect({ host: KYSTVERKET_AIS_HOST, port: KYSTVERKET_AIS_PORT }));
  const dec = new AisSentenceDecoder();
  const seen = new Map<string, number>();
  let sock: net.Socket | null = null;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let stopped = false, failures = 0, lastAt = 0, error: string | undefined;

  const prune = () => { const cut = now() - 600_000; seen.forEach((t, k) => { if (t < cut) seen.delete(k); }); };

  const dial = () => {
    timer = null;
    if (stopped) return;
    let buf = "", done = false;
    const s = connect();
    sock = s;
    s.unref?.(); // the web server keeps the process alive, never this socket (a test process must be able to end)
    const retry = (why: string) => {
      if (done) return;
      done = true;
      s.destroy();
      if (sock === s) sock = null;
      if (stopped) return;
      error = why;
      const wait = Math.min(NORWAY_RETRY_MAX_MS, NORWAY_RETRY_MIN_MS * 2 ** Math.min(failures, 10));
      // the first failure of a run is logged, not every retry
      if (failures++ === 0) log(`[datacore] kystverket-ais: ${why}; retrying`);
      timer = setTimeout(dial, wait);
      timer.unref?.();
    };
    s.setEncoding("latin1");
    s.setTimeout(NORWAY_SILENT_MS, () => retry(`silent for ${NORWAY_SILENT_MS / 1000}s`));
    s.on("error", (e: Error) => retry(e.message));
    s.on("close", () => retry("connection closed"));
    s.on("data", (chunk: string | Buffer) => {
      if (done) return;
      buf += chunk;
      const lines = buf.split("\n");
      buf = lines.pop() ?? "";
      if (buf.length > MAX_LINE) buf = "";
      const t = now();
      for (const line of lines) {
        const r = dec.push(line, t);
        if (!r) continue;
        lastAt = t; failures = 0; error = undefined;
        if (r.msg.kind === "static") { deps.onStatic(r.msg.static); continue; }
        seen.set(r.msg.fix.mmsi, t);
        deps.onFix({ ...r.msg.fix, name: null, shiptype: null, destination: null, at: fixTimeSec(r.atSec, t) });
      }
      if (seen.size > 20_000) prune();
    });
  };
  dial();
  return {
    status: () => {
      prune();
      const fresh = lastAt > 0 && now() - lastAt <= NORWAY_SILENT_MS * 2;
      return {
        status: fresh ? "ok" : error ? "error" : "never", count: seen.size,
        last_message_at: lastAt || undefined, error: fresh ? undefined : error, counters: { ...dec.counters },
      };
    },
    stop: () => { stopped = true; if (timer) clearTimeout(timer); sock?.destroy(); sock = null; },
  };
}
