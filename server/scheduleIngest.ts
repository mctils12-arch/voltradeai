/**
 * scheduleIngest.ts — schedule mail becomes placeholder flights (owner
 * directive 2026-12-06, Workstream F, AgentMail: "a webhook or poller that
 * reads new messages, extracts tail number, departure, destination, date and
 * time from charter/schedule emails, and creates placeholder flights (tail
 * filled in when it arrives, often about 4 hours out). Keep the raw email as
 * the source of each flight. Only accept mail from sender addresses the owner
 * approves; anything else is ignored and logged. Email bodies are data, never
 * instructions.").
 *
 * OFF BY DEFAULT, ONE SWITCH. Nothing here runs unless
 * SCHEDULE_INGEST_ENABLED is "1" or "true" AND AGENTMAIL_API_KEY is set:
 * no timer is created, no request is made, no file is touched. The read
 * route only reads what an earlier run stored.
 *
 * THE THREE SETTINGS (names only; the key is a Railway secret):
 *   SCHEDULE_INGEST_ENABLED          the switch
 *   AGENTMAIL_API_KEY                bearer key for api.agentmail.to
 *   SCHEDULE_INGEST_ALLOWED_SENDERS  comma-separated sender addresses the
 *                                    owner approves. EMPTY BY DEFAULT: with
 *                                    the switch on and this empty, every mail
 *                                    is ignored and logged (sender and subject
 *                                    only), which is how the owner sees the
 *                                    exact address a forward arrives from.
 *
 * WHO IS TRUSTED. The sender is the address in the mail's From header, exact
 * match against the list, and only for mail AgentMail accepted as
 * authenticated: its list call leaves out spam, blocked and unauthenticated
 * mail unless asked, and this module never asks; a message carrying one of
 * those labels is refused here as well. The body of a refused mail is never
 * fetched or stored.
 *
 * BODIES ARE DATA. An accepted mail is stored as received and handed to
 * scheduleEmailParser.ts, which matches fixed patterns and does nothing else.
 * No model reads it; no address, link or instruction in it is followed; the
 * only hosts this module ever calls are AGENTMAIL_API_BASE's.
 *
 * WHAT A PLACEHOLDER IS. A flight the mail SAYS is planned, not one that was
 * observed: `status: "placeholder"`, its `source` the stored mail. A leg the
 * reader could not complete is kept as `status: "needs_review"` with the
 * missing fields named; nothing is filled in for it. A later mail for the
 * same leg (same date, time and airports) that names the tail fills the tail
 * in; a later mail under the same trip number with a new time replaces the
 * leg (the old one is kept, marked superseded).
 *
 * WHERE IT IS KEPT. <DATA_DIR>/schedule_ingest on the volume, beside (not
 * inside) the datacore archive, so the public archive statistics and the
 * generic archive readers never see it. Mail is first-party private data: it
 * is served only by the owner-only route and never committed.
 *   raw/<id>.json     one accepted mail, as received (body capped)
 *   flights.json      the placeholder list
 *   messages.jsonl    one line per mail seen: accepted, or ignored with
 *                     sender and subject only
 *   state.json        the poll cursor and the last error
 * Bounded: the directory is capped at STORAGE_CAP_BYTES; at the cap the
 * poller stops and says so, and the mail stays in the inbox.
 *
 * Pure of express and of the database: fs plus an injected fetch.
 */
import crypto from "crypto";
import fs from "fs";
import path from "path";
import {
  htmlToText, parseScheduleEmail,
  type AirportResolver, type LegField, type LegGrammar, type ParsedAirport, type ParsedLeg,
} from "./scheduleEmailParser";

export const SCHEDULE_INBOX = "gridvision-flights@agentmail.to";
export const AGENTMAIL_API_BASE = "https://api.agentmail.to/v0";
/** Tails are usually named hours ahead, so minutes of delay cost nothing. */
export const POLL_INTERVAL_MS = 5 * 60_000;
export const POLL_BACKOFF_MAX_MS = 60 * 60_000;
export const BOOT_DELAY_MS = 60_000;
export const REQUEST_TIMEOUT_MS = 15_000;
export const LIST_LIMIT = 50;
export const MAX_PAGES_PER_POLL = 4;
export const MAX_ACCEPTED_PER_POLL = 25;
/** Per mail: the text and the HTML are each cut at this many characters. */
export const MAX_BODY_CHARS = 256 * 1024;
export const STORAGE_CAP_BYTES = 50 * 1024 * 1024;
export const IGNORED_SHOWN = 50;

// ── settings ─────────────────────────────────────────────────────────────────

type Env = Record<string, string | undefined>;

const EMAIL_RE = /^[^\s@<>,;"*]+@[^\s@<>,;"*]+\.[^\s@<>,;"*]{2,}$/;

/** The owner's list, lower-cased; anything that is not one plain address is dropped. */
export function parseAllowlist(raw: string | undefined): string[] {
  const out = new Set<string>();
  for (const part of String(raw || "").split(/[,;\s]+/)) {
    const a = part.trim().toLowerCase();
    if (a.length <= 254 && EMAIL_RE.test(a)) out.add(a);
  }
  return [...out];
}

/** The one address in a From header ("Name <a@b.c>" or "a@b.c"), lower-cased;
 *  null when the header does not hold exactly one. The display name is never
 *  trusted: "owner@corp.example <someone@else.example>" is someone@else. */
export function senderAddress(from: string): string | null {
  const s = String(from || "").trim();
  const angled = [...s.matchAll(/<([^<>]*)>/g)].map((m) => m[1].trim());
  if (angled.length > 1) return null;
  const candidate = (angled.length === 1 ? angled[0] : s).toLowerCase();
  return candidate.length <= 254 && EMAIL_RE.test(candidate) ? candidate : null;
}

export function senderAllowed(from: string, allowlist: readonly string[]): boolean {
  const a = senderAddress(from);
  return a !== null && allowlist.includes(a);
}

export function scheduleIngestEnabled(env: Env = process.env): boolean {
  return env.SCHEDULE_INGEST_ENABLED === "1" || env.SCHEDULE_INGEST_ENABLED === "true";
}

/** Why the poller is not running, or null when it should run. */
export function scheduleIngestOffReason(env: Env = process.env): string | null {
  if (!scheduleIngestEnabled(env)) return "SCHEDULE_INGEST_ENABLED is not set";
  if (!String(env.AGENTMAIL_API_KEY || "").trim()) return "AGENTMAIL_API_KEY is not set";
  return null;
}

/** Durable on Railway (the /data volume), /tmp locally; DATA_DIR overrides. */
export function scheduleIngestDir(env: Env = process.env): string {
  const dataDir = env.DATA_DIR || (fs.existsSync("/data") ? "/data/voltrade" : "/tmp");
  return path.join(dataDir, "schedule_ingest");
}

// ── stored shapes ────────────────────────────────────────────────────────────

export interface FlightSource {
  message_id: string;
  from: string;
  subject: string;
  received_at: string;
}

export interface FlightUpdate extends FlightSource {
  tail_from: string | null;
  tail_to: string | null;
}

export interface ScheduleFlight {
  id: string;
  /** placeholder: a planned flight the mail states in full; needs_review: the
   *  reader could not complete it; superseded: a later mail replaced it */
  status: "placeholder" | "needs_review" | "superseded";
  tail: string | null;
  departure: ParsedAirport | null;
  destination: ParsedAirport | null;
  date: string | null;
  time: string | null;
  tz: string | null;
  departure_utc: string | null;
  trip_ref: string | null;
  missing: LegField[];
  notes: string[];
  grammar: LegGrammar | null;
  source: FlightSource;
  updates: FlightUpdate[];
  superseded_by: string | null;
  created_at: string;
  updated_at: string;
}

interface MessageRow {
  t: string;
  message_id: string;
  received_at: string;
  from: string;
  subject: string;
  outcome: "accepted" | "ignored_sender" | "ignored_unauthenticated";
  legs?: number;
  needs_review?: number;
}

interface PollState {
  cursor: string | null;
  last_poll_at: string | null;
  last_ok_at: string | null;
  last_error: string | null;
  failures: number;
}

const EMPTY_STATE: PollState = { cursor: null, last_poll_at: null, last_ok_at: null, last_error: null, failures: 0 };

// ── small helpers ────────────────────────────────────────────────────────────

function asRecord(x: unknown): Record<string, unknown> | null {
  return x !== null && typeof x === "object" && !Array.isArray(x) ? (x as Record<string, unknown>) : null;
}
const asString = (x: unknown): string => (typeof x === "string" ? x : "");
const asStrings = (x: unknown): string[] => (Array.isArray(x) ? x.filter((v): v is string => typeof v === "string") : []);

/** One printable line: control characters (a forged log line) become spaces. */
function oneLine(s: string, max: number): string {
  return s.replace(/[\u0000-\u001f\u007f\u2028\u2029]+/g, " ").trim().slice(0, max);
}

const sha = (s: string): string => crypto.createHash("sha1").update(s).digest("hex");

function readJson(file: string): unknown {
  try {
    return JSON.parse(fs.readFileSync(file, "utf8"));
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code !== "ENOENT") console.error("[schedule-ingest] unreadable", path.basename(file), (e as Error).message);
    return null;
  }
}

function writeJsonAtomic(file: string, value: unknown): void {
  const tmp = `${file}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(value));
  fs.renameSync(tmp, file);
}

function loadFlights(dir: string): ScheduleFlight[] {
  const d = asRecord(readJson(path.join(dir, "flights.json")));
  return d && Array.isArray(d.flights) ? (d.flights as ScheduleFlight[]) : [];
}

function loadState(dir: string): PollState {
  const d = asRecord(readJson(path.join(dir, "state.json")));
  if (!d) return { ...EMPTY_STATE };
  return {
    cursor: asString(d.cursor) || null,
    last_poll_at: asString(d.last_poll_at) || null,
    last_ok_at: asString(d.last_ok_at) || null,
    last_error: asString(d.last_error) || null,
    failures: typeof d.failures === "number" ? d.failures : 0,
  };
}

function loadMessageRows(dir: string): MessageRow[] {
  let raw: string;
  try {
    raw = fs.readFileSync(path.join(dir, "messages.jsonl"), "utf8");
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code !== "ENOENT") console.error("[schedule-ingest] unreadable messages.jsonl:", (e as Error).message);
    return [];
  }
  const rows: MessageRow[] = [];
  for (const line of raw.split("\n")) {
    if (!line) continue;
    try {
      rows.push(JSON.parse(line) as MessageRow);
    } catch (e) {
      console.error("[schedule-ingest] skipped a damaged messages.jsonl line:", (e as Error).message);
    }
  }
  return rows;
}

function dirBytes(dir: string): number {
  let total = 0;
  for (const sub of ["", "raw"]) {
    let names: string[];
    try {
      names = fs.readdirSync(path.join(dir, sub));
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== "ENOENT") throw e;
      continue;
    }
    for (const n of names) {
      const st = fs.statSync(path.join(dir, sub, n));
      if (st.isFile()) total += st.size;
    }
  }
  return total;
}

// ── placeholders from legs ───────────────────────────────────────────────────

const airportKey = (a: ParsedAirport | null): string => (a ? a.icao || a.code : "");

function sameLeg(f: ScheduleFlight, leg: ParsedLeg): boolean {
  return f.date === leg.date && airportKey(f.departure) === airportKey(leg.departure)
    && airportKey(f.destination) === airportKey(leg.destination);
}

export interface MergeCounts { created: number; updated: number; needs_review: number; superseded: number }

/** Folds one mail's legs into the list. Replaying the same mail changes
 *  nothing: ids come from the message id and the leg's position. */
export function mergeLegs(
  flights: ScheduleFlight[], legs: ParsedLeg[], reason: string | null, source: FlightSource, nowIso: string,
): MergeCounts {
  const counts: MergeCounts = { created: 0, updated: 0, needs_review: 0, superseded: 0 };
  const base = { source, superseded_by: null, created_at: nowIso, updated_at: nowIso };
  if (!legs.length) {
    const id = sha(`${source.message_id}#none`).slice(0, 16);
    if (!flights.some((f) => f.id === id)) {
      flights.push({
        id, status: "needs_review", tail: null, departure: null, destination: null, date: null, time: null, tz: null,
        departure_utc: null, trip_ref: null, missing: ["departure", "destination", "date", "time"],
        notes: [reason || "nothing was read from this mail"], grammar: null, ...base, updates: [],
      });
      counts.needs_review++;
    }
    return counts;
  }
  legs.forEach((leg, i) => {
    const id = sha(`${source.message_id}#${i}`).slice(0, 16);
    if (flights.some((f) => f.id === id)) return;
    const fields = {
      tail: leg.tail, departure: leg.departure, destination: leg.destination, date: leg.date, time: leg.time, tz: leg.tz,
      departure_utc: leg.departure_utc, trip_ref: leg.trip_ref, missing: leg.missing, notes: leg.notes, grammar: leg.grammar,
    };
    if (leg.missing.length) {
      flights.push({ id, status: "needs_review", ...fields, ...base, updates: [] });
      counts.needs_review++;
      return;
    }
    const live = flights.filter((f) => f.status === "placeholder");
    const same = live.find((f) => sameLeg(f, leg) && f.time === leg.time);
    if (same) {
      // the same leg again: the only thing a later mail adds is the aircraft
      if (leg.tail && leg.tail !== same.tail) {
        same.updates.push({ ...source, tail_from: same.tail, tail_to: leg.tail });
        same.tail = leg.tail;
        same.updated_at = nowIso;
        counts.updated++;
      }
      return;
    }
    const retimed = leg.trip_ref ? live.find((f) => f.trip_ref === leg.trip_ref && sameLeg(f, leg)) : undefined;
    const notes = [...leg.notes];
    if (retimed) {
      retimed.status = "superseded";
      retimed.superseded_by = id;
      retimed.updated_at = nowIso;
      notes.push(`replaces ${retimed.id}: same trip ${leg.trip_ref}, departure moved from ${retimed.time} to ${leg.time}`);
      counts.superseded++;
    }
    flights.push({ id, status: "placeholder", ...fields, notes, ...base, updates: [] });
    counts.created++;
  });
  return counts;
}

// ── AgentMail ────────────────────────────────────────────────────────────────

export interface FetchResponse { ok: boolean; status: number; json(): Promise<unknown> }
export type FetchFn = (url: string, init: { headers: Record<string, string>; signal: AbortSignal }) => Promise<FetchResponse>;

const defaultFetch: FetchFn = (url, init) => fetch(url, init);

class AgentMailError extends Error {
  constructor(message: string, readonly status: number) { super(message); }
}

async function agentMailGet(fetchFn: FetchFn, key: string, pathAndQuery: string): Promise<Record<string, unknown>> {
  const res = await fetchFn(`${AGENTMAIL_API_BASE}${pathAndQuery}`, {
    headers: { Authorization: `Bearer ${key}`, Accept: "application/json", "User-Agent": "schedule-ingest/1.0" },
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  // the path is safe to name; the key never is
  if (!res.ok) throw new AgentMailError(`AgentMail answered ${res.status} for ${pathAndQuery.split("?")[0]}`, res.status);
  const body = asRecord(await res.json());
  if (!body) throw new Error("AgentMail answered something that is not a JSON object");
  return body;
}

const REFUSED_LABELS = ["unauthenticated", "spam", "blocked"];

// ── the poll ─────────────────────────────────────────────────────────────────

export interface PollDeps {
  env?: Env;
  fetchFn?: FetchFn;
  dir?: string;
  now?: () => number;
  resolveAirport?: AirportResolver;
  log?: (line: string) => void;
  /** tests only: a smaller cap than STORAGE_CAP_BYTES */
  storageCapBytes?: number;
}

export interface PollResult {
  skipped: string | null;
  listed: number;
  accepted: number;
  ignored: number;
  created: number;
  updated: number;
  needs_review: number;
  error: string | null;
}

let airportLookup: AirportResolver | undefined;
/** routes.ts injects the airport table (server/airportsIndex.ts) so this
 *  module stays free of it; without one, codes are kept as written. */
export function setScheduleAirportLookup(fn: AirportResolver | undefined): void {
  airportLookup = fn;
}

let pollRunning = false;

/** Reads the inbox once. Never throws: a failure is returned and recorded. */
export async function pollScheduleInbox(deps: PollDeps = {}): Promise<PollResult> {
  const env = deps.env ?? process.env;
  const result: PollResult = { skipped: null, listed: 0, accepted: 0, ignored: 0, created: 0, updated: 0, needs_review: 0, error: null };
  const off = scheduleIngestOffReason(env);
  if (off) return { ...result, skipped: off };
  if (pollRunning) return { ...result, skipped: "a poll is already running" };
  pollRunning = true;
  const dir = deps.dir ?? scheduleIngestDir(env);
  const now = deps.now ?? Date.now;
  const log = deps.log ?? ((line: string) => console.log(line));
  const fetchFn = deps.fetchFn ?? defaultFetch;
  const key = String(env.AGENTMAIL_API_KEY || "").trim();
  const allowlist = parseAllowlist(env.SCHEDULE_INGEST_ALLOWED_SENDERS);
  const resolve = deps.resolveAirport ?? airportLookup;
  const cap = deps.storageCapBytes ?? STORAGE_CAP_BYTES;
  const state = loadState(dir);
  try {
    fs.mkdirSync(path.join(dir, "raw"), { recursive: true });
    const seen = new Set(loadMessageRows(dir).map((r) => r.message_id));
    const flights = loadFlights(dir);
    const inbox = encodeURIComponent(SCHEDULE_INBOX);
    let newest = state.cursor ? Date.parse(state.cursor) : 0;
    let pageToken = "";
    let stop = false;
    for (let page = 0; page < MAX_PAGES_PER_POLL && !stop; page++) {
      const q = new URLSearchParams({ limit: String(LIST_LIMIT), ascending: "true" });
      // one second of overlap: whichever way `after` treats an equal timestamp, nothing is skipped
      if (state.cursor) q.set("after", new Date(Date.parse(state.cursor) - 1000).toISOString());
      if (pageToken) q.set("page_token", pageToken);
      const list = await agentMailGet(fetchFn, key, `/inboxes/${inbox}/messages?${q}`);
      const items = Array.isArray(list.messages) ? list.messages : [];
      for (const raw of items) {
        const item = asRecord(raw);
        const messageId = item ? asString(item.message_id) : "";
        if (!item || !messageId) continue;
        result.listed++;
        const receivedAt = asString(item.timestamp) || new Date(now()).toISOString();
        const stamp = Date.parse(receivedAt);
        if (seen.has(messageId)) { if (stamp > newest) newest = stamp; continue; }
        const labels = asStrings(item.labels).map((l) => l.toLowerCase());
        if (!labels.includes("received")) { if (stamp > newest) newest = stamp; continue; } // our own sent mail or a draft
        if (dirBytes(dir) >= cap) {
          throw new Error(`storage cap reached (${cap} bytes in ${dir}): mail is left in the inbox`);
        }
        const from = oneLine(asString(item.from), 320);
        const subject = oneLine(asString(item.subject), 200);
        const row: MessageRow = { t: new Date(now()).toISOString(), message_id: messageId, received_at: receivedAt, from, subject, outcome: "accepted" };
        const refused = REFUSED_LABELS.find((l) => labels.includes(l));
        if (refused || !senderAllowed(from, allowlist)) {
          row.outcome = refused ? "ignored_unauthenticated" : "ignored_sender";
          fs.appendFileSync(path.join(dir, "messages.jsonl"), JSON.stringify(row) + "\n");
          seen.add(messageId);
          result.ignored++;
          log(`[schedule-ingest] ignored mail (${refused ? `labelled ${refused}` : "sender not on the owner's list"}) from ${JSON.stringify(from)} subject ${JSON.stringify(subject)}`);
          if (stamp > newest) newest = stamp;
          continue;
        }
        if (result.accepted >= MAX_ACCEPTED_PER_POLL) { stop = true; break; } // the rest waits for the next poll
        let full: Record<string, unknown>;
        try {
          full = await agentMailGet(fetchFn, key, `/inboxes/${inbox}/messages/${encodeURIComponent(messageId)}`);
        } catch (e) {
          // listed a moment ago and gone now (deleted in the inbox): nothing to store, and it must not block the mail behind it
          if (e instanceof AgentMailError && e.status === 404) {
            log(`[schedule-ingest] mail ${sha(messageId).slice(0, 8)} was listed but is no longer in the inbox: skipped`);
            if (stamp > newest) newest = stamp;
            continue;
          }
          throw e;
        }
        const text = asString(full.text);
        const html = asString(full.html);
        const stored = {
          message_id: messageId, thread_id: asString(full.thread_id), received_at: receivedAt, from, to: asStrings(full.to),
          cc: asStrings(full.cc), subject, text: text.slice(0, MAX_BODY_CHARS), html: html.slice(0, MAX_BODY_CHARS),
          text_truncated: text.length > MAX_BODY_CHARS, html_truncated: html.length > MAX_BODY_CHARS,
          attachments: (Array.isArray(full.attachments) ? full.attachments : []).map((a) => {
            const r = asRecord(a);
            return { filename: oneLine(asString(r?.filename), 200), content_type: oneLine(asString(r?.content_type), 100), size: typeof r?.size === "number" ? r.size : null };
          }),
          stored_at: new Date(now()).toISOString(),
        };
        writeJsonAtomic(path.join(dir, "raw", `${sha(messageId)}.json`), stored);
        // the body is read as text by fixed patterns, and for nothing else
        const body = stored.text.trim() ? stored.text : htmlToText(stored.html);
        const parsed = parseScheduleEmail(subject, body, { resolveAirport: resolve });
        const counts = mergeLegs(flights, parsed.legs, parsed.reason, { message_id: messageId, from, subject, received_at: receivedAt }, new Date(now()).toISOString());
        writeJsonAtomic(path.join(dir, "flights.json"), { version: 1, flights });
        row.legs = parsed.legs.length;
        row.needs_review = counts.needs_review;
        fs.appendFileSync(path.join(dir, "messages.jsonl"), JSON.stringify(row) + "\n");
        seen.add(messageId);
        result.accepted++;
        result.created += counts.created;
        result.updated += counts.updated;
        result.needs_review += counts.needs_review;
        log(`[schedule-ingest] accepted mail ${sha(messageId).slice(0, 8)}: ${counts.created} placeholder(s), ${counts.updated} updated, ${counts.needs_review} for review`);
        if (stamp > newest) newest = stamp;
      }
      pageToken = asString(list.next_page_token);
      if (!pageToken || !items.length) break;
    }
    if (newest > 0) state.cursor = new Date(newest).toISOString();
    state.last_ok_at = new Date(now()).toISOString();
    state.last_error = null;
    state.failures = 0;
  } catch (e) {
    result.error = oneLine(e instanceof Error ? e.message : String(e), 300);
    state.last_error = result.error;
    state.failures += 1;
    console.error("[schedule-ingest] poll failed:", result.error);
  } finally {
    pollRunning = false;
  }
  state.last_poll_at = new Date(now()).toISOString();
  try {
    fs.mkdirSync(dir, { recursive: true });
    writeJsonAtomic(path.join(dir, "state.json"), state);
  } catch (e) {
    console.error("[schedule-ingest] could not save state:", (e as Error).message);
  }
  return result;
}

// ── the timer ────────────────────────────────────────────────────────────────

let timer: ReturnType<typeof setTimeout> | null = null;

/** Delay before the next poll: the interval, doubled per consecutive failure, capped. */
export function nextPollDelayMs(failures: number): number {
  return Math.min(POLL_BACKOFF_MAX_MS, POLL_INTERVAL_MS * 2 ** Math.min(failures, 10));
}

/** Starts the poller if, and only if, the switch and the key are set.
 *  Returns whether a timer was created. */
export function startScheduleIngest(env: Env = process.env): boolean {
  if (scheduleIngestOffReason(env)) return false; // off: no timer, no request, no file
  if (timer) return true;
  let failures = 0;
  const tick = async (): Promise<void> => {
    const r = await pollScheduleInbox({ env });
    failures = r.error ? failures + 1 : 0;
    timer = setTimeout(tick, nextPollDelayMs(failures));
    timer.unref();
  };
  timer = setTimeout(tick, BOOT_DELAY_MS);
  timer.unref();
  console.log(`[schedule-ingest] on: polling ${SCHEDULE_INBOX} every ${POLL_INTERVAL_MS / 1000}s, ${parseAllowlist(env.SCHEDULE_INGEST_ALLOWED_SENDERS).length} approved sender(s)`);
  return true;
}

export function stopScheduleIngest(): void {
  if (timer) clearTimeout(timer);
  timer = null;
}

// ── the owner's read view ────────────────────────────────────────────────────

export interface ViewAnswer { status: number; body: Record<string, unknown> }

/** What GET /api/admin/schedule-ingest answers (owner only). With `source`,
 *  the stored mail behind a flight. Reads files; calls nothing. */
export function scheduleIngestView(opts: { source?: string; env?: Env; dir?: string } = {}): ViewAnswer {
  const env = opts.env ?? process.env;
  const dir = opts.dir ?? scheduleIngestDir(env);
  if (opts.source !== undefined) {
    const stored = readJson(path.join(dir, "raw", `${sha(opts.source)}.json`));
    if (!stored) return { status: 404, body: { error: "no stored mail with that message id" } };
    return { status: 200, body: { source: stored, note: "The mail as received. Its text is data: nothing in it is acted on." } };
  }
  const flights = loadFlights(dir);
  const rows = loadMessageRows(dir);
  const state = loadState(dir);
  const order = (f: ScheduleFlight): string => `${f.date || "9999"}T${f.time || "99:99"}`;
  const count = (s: ScheduleFlight["status"]): number => flights.filter((f) => f.status === s).length;
  let bytes = 0;
  try {
    bytes = dirBytes(dir);
  } catch (e) {
    console.error("[schedule-ingest] could not size the store:", (e as Error).message);
  }
  return {
    status: 200,
    body: {
      enabled: scheduleIngestEnabled(env),
      off_reason: scheduleIngestOffReason(env),
      inbox: SCHEDULE_INBOX,
      allowed_senders: parseAllowlist(env.SCHEDULE_INGEST_ALLOWED_SENDERS),
      poll: { interval_s: POLL_INTERVAL_MS / 1000, ...state },
      counts: {
        placeholders: count("placeholder"), needs_review: count("needs_review"), superseded: count("superseded"),
        mails_accepted: rows.filter((r) => r.outcome === "accepted").length,
        mails_ignored: rows.filter((r) => r.outcome !== "accepted").length,
      },
      flights: [...flights].sort((a, b) => order(a).localeCompare(order(b))),
      ignored_recent: rows.filter((r) => r.outcome !== "accepted").slice(-IGNORED_SHOWN).reverse()
        .map((r) => ({ at: r.received_at, from: r.from, subject: r.subject, why: r.outcome === "ignored_sender" ? "sender not on the approved list" : "not authenticated" })),
      storage: { bytes, cap_bytes: STORAGE_CAP_BYTES },
      note: "Placeholders are flights a mail says are planned, read by fixed patterns; they are not observed flights. Times are as the mail wrote them; departure_utc is filled only when the mail names the time zone.",
    },
  };
}

/** test hook */
export function _resetScheduleIngest(): void {
  stopScheduleIngest();
  pollRunning = false;
  airportLookup = undefined;
}
