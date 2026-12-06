// Schedule mail ingest (server/scheduleIngest.ts): off by default, the owner's
// sender list, idempotent re-polls, the tail arriving later, and "bodies are
// data". AgentMail is a stub here: no test makes a network call, and the stub
// fails any request that is not to api.agentmail.to. The mails are the
// synthetic fixtures under __fixtures__/schedule_emails.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  AGENTMAIL_API_BASE, POLL_BACKOFF_MAX_MS, POLL_INTERVAL_MS, SCHEDULE_INBOX,
  _resetScheduleIngest, nextPollDelayMs, parseAllowlist, pollScheduleInbox, scheduleIngestDir, scheduleIngestOffReason,
  scheduleIngestView, senderAddress, senderAllowed, startScheduleIngest,
  type FetchFn, type ScheduleFlight,
} from "./scheduleIngest";
import type { AirportResolver } from "./scheduleEmailParser";

const here = path.dirname(fileURLToPath(import.meta.url));
const fixture = (name: string): string => fs.readFileSync(path.join(here, "__fixtures__", "schedule_emails", name), "utf8");

const OWNER = "owner@corp.example";
const KEY = "test-key-not-a-real-credential";
const ON = { SCHEDULE_INGEST_ENABLED: "1", AGENTMAIL_API_KEY: KEY };
const ON_OWNER = { ...ON, SCHEDULE_INGEST_ALLOWED_SENDERS: OWNER };

const AIRPORTS = ["KTEB", "KPBI", "KMDW", "KVNY", "KASE", "KBOS", "KIAD", "KJFK", "KLAX"];
const resolveAirport: AirportResolver = (code) => (AIRPORTS.includes(code) ? { icao: code, name: null } : null);

interface Mail { message_id: string; timestamp: string; from: string; subject: string; text?: string; html?: string; labels?: string[] }

const mail = (n: number, from: string, subject: string, body: { text?: string; html?: string }, labels = ["received", "unread"]): Mail => ({
  message_id: `<synthetic-${n}@mail.example>`, timestamp: new Date(Date.UTC(2026, 11, 7, 14, n)).toISOString(), from, subject, labels, ...body,
});

/** A stand-in for AgentMail's two read calls. Records every URL asked for. */
function fakeAgentMail(inboxMail: Mail[]) {
  const calls: string[] = [];
  let failWith = 0;
  const listPath = `/v0/inboxes/${encodeURIComponent(SCHEDULE_INBOX)}/messages`;
  const fetchFn: FetchFn = async (url, init) => {
    calls.push(url);
    const u = new URL(url);
    assert.equal(u.origin, "https://api.agentmail.to", "the only host this module may call");
    assert.equal(init.headers.Authorization, `Bearer ${KEY}`);
    if (failWith) return { ok: false, status: failWith, json: async () => ({ message: "unavailable" }) };
    if (u.pathname === listPath) {
      assert.equal(u.searchParams.get("include_spam"), null);
      assert.equal(u.searchParams.get("include_unauthenticated"), null);
      assert.equal(u.searchParams.get("include_blocked"), null);
      const after = u.searchParams.get("after");
      const items = inboxMail.filter((m) => !after || Date.parse(m.timestamp) > Date.parse(after))
        .map((m) => ({ inbox_id: SCHEDULE_INBOX, message_id: m.message_id, timestamp: m.timestamp, from: m.from, subject: m.subject, labels: m.labels, preview: "not used" }));
      return { ok: true, status: 200, json: async () => ({ count: items.length, messages: items }) };
    }
    const id = decodeURIComponent(u.pathname.slice(listPath.length + 1));
    const m = inboxMail.find((x) => x.message_id === id);
    if (!m) return { ok: false, status: 404, json: async () => ({ name: "NotFoundError" }) };
    return { ok: true, status: 200, json: async () => ({ ...m, inbox_id: SCHEDULE_INBOX, thread_id: "thread-1", to: [SCHEDULE_INBOX] }) };
  };
  return {
    fetchFn, calls,
    bodyFetches: () => calls.filter((c) => new URL(c).pathname !== listPath).length,
    fail: (status: number) => { failWith = status; },
  };
}

function harness(inboxMail: Mail[], env: Record<string, string> = ON_OWNER) {
  _resetScheduleIngest();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vt-sched-"));
  const am = fakeAgentMail(inboxMail);
  const logs: string[] = [];
  let clock = Date.UTC(2026, 11, 7, 15, 0, 0);
  const poll = () => pollScheduleInbox({ env, fetchFn: am.fetchFn, dir, resolveAirport, log: (l) => logs.push(l), now: () => (clock += 1000) });
  const view = () => scheduleIngestView({ env, dir }).body;
  const flights = () => view().flights as ScheduleFlight[];
  return { dir, am, logs, poll, view, flights, env };
}

// ── the switch ───────────────────────────────────────────────────────────────

test("off by default: no timer, no request, no file", async () => {
  _resetScheduleIngest();
  assert.equal(scheduleIngestOffReason({}), "SCHEDULE_INGEST_ENABLED is not set");
  assert.equal(scheduleIngestOffReason({ SCHEDULE_INGEST_ENABLED: "1" }), "AGENTMAIL_API_KEY is not set");
  assert.equal(scheduleIngestOffReason({ SCHEDULE_INGEST_ENABLED: "0", AGENTMAIL_API_KEY: KEY }), "SCHEDULE_INGEST_ENABLED is not set");
  assert.equal(scheduleIngestOffReason(ON), null);

  const dir = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "vt-sched-off-")), "never-created");
  const am = fakeAgentMail([mail(1, OWNER, "trip", { text: fixture("broker_confirmation.txt") })]);
  for (const env of [{}, { SCHEDULE_INGEST_ENABLED: "true" }, { AGENTMAIL_API_KEY: KEY, SCHEDULE_INGEST_ALLOWED_SENDERS: OWNER }]) {
    assert.equal(startScheduleIngest(env), false, "no timer is created");
    const r = await pollScheduleInbox({ env, fetchFn: am.fetchFn, dir });
    assert.ok(r.skipped);
    assert.equal(r.listed, 0);
  }
  assert.equal(am.calls.length, 0, "nothing was requested");
  assert.equal(fs.existsSync(dir), false, "nothing was written");
});

test("on: the timer is created once, unref'd, and stops", () => {
  _resetScheduleIngest();
  const before = process.getActiveResourcesInfo().filter((r) => r === "Timeout").length;
  assert.equal(startScheduleIngest(ON), true);
  assert.equal(startScheduleIngest(ON), true, "a second start does not add a timer");
  assert.equal(process.getActiveResourcesInfo().filter((r) => r === "Timeout").length, before, "the timer does not hold the process open");
  _resetScheduleIngest();
});

test("the store sits on the volume beside the archive, never inside it", () => {
  assert.equal(scheduleIngestDir({ DATA_DIR: "/data/voltrade" }), "/data/voltrade/schedule_ingest");
  assert.ok(!scheduleIngestDir({ DATA_DIR: "/data/voltrade" }).includes("datacore_archive"),
    "the public archive statistics and the generic archive readers walk datacore_archive");
});

// ── the sender list ──────────────────────────────────────────────────────────

test("the sender list ships empty, and takes plain addresses only", () => {
  assert.deepEqual(parseAllowlist(undefined), []);
  assert.deepEqual(parseAllowlist(""), []);
  assert.deepEqual(parseAllowlist(" Owner@Corp.Example , ops@charter.example;owner@corp.example "), ["owner@corp.example", "ops@charter.example"]);
  assert.deepEqual(parseAllowlist("*, @corp.example, *@corp.example, not-an-address, <a@b.example>"), [],
    "no wildcard, no bare domain, nothing that is not one address");
});

test("the sender is the address in From, exactly; a display name is never trusted", () => {
  assert.equal(senderAddress("Owner Name <Owner@Corp.Example>"), OWNER);
  assert.equal(senderAddress(OWNER), OWNER);
  assert.equal(senderAddress(`${OWNER} <attacker@evil.example>`), "attacker@evil.example");
  assert.equal(senderAddress(`<${OWNER}> <attacker@evil.example>`), null, "two addresses is no sender");
  assert.equal(senderAddress(`${OWNER}, attacker@evil.example`), null);
  assert.equal(senderAddress(""), null);
  const list = [OWNER];
  assert.equal(senderAllowed(`Owner <${OWNER}>`, list), true);
  assert.equal(senderAllowed(`${OWNER} <attacker@evil.example>`, list), false);
  assert.equal(senderAllowed("owner@corp.example.evil.example", list), false);
  assert.equal(senderAllowed("xowner@corp.example", list), false);
  assert.equal(senderAllowed(OWNER, []), false, "an empty list accepts nobody");
});

test("empty sender list: every mail is ignored and logged by sender and subject only; no body is fetched or stored", async () => {
  const h = harness([mail(1, `Owner <${OWNER}>`, "FW: Trip 48213", { text: fixture("broker_confirmation.txt") })], ON);
  const r = await h.poll();
  assert.deepEqual({ listed: r.listed, accepted: r.accepted, ignored: r.ignored, error: r.error }, { listed: 1, accepted: 0, ignored: 1, error: null });
  assert.equal(h.am.bodyFetches(), 0, "the body of a refused mail is never asked for");
  assert.deepEqual(h.flights(), []);
  assert.deepEqual(fs.readdirSync(path.join(h.dir, "raw")), []);
  assert.equal(h.logs.length, 1);
  assert.match(h.logs[0], /ignored mail \(sender not on the owner's list\) from "Owner <owner@corp\.example>" subject "FW: Trip 48213"/);
  // everything kept about it: who, when, the subject, and why
  const stored = fs.readFileSync(path.join(h.dir, "messages.jsonl"), "utf8");
  assert.ok(!/KTEB|N560QS|Teterboro/.test(stored), "nothing from the body is kept");
  assert.deepEqual(h.view().ignored_recent, [{ at: "2026-12-07T14:01:00.000Z", from: `Owner <${OWNER}>`, subject: "FW: Trip 48213", why: "sender not on the approved list" }]);
});

test("an approved sender is accepted; a look-alike, a display-name spoof and unauthenticated mail are not", async () => {
  const body = { text: fixture("broker_confirmation.txt") };
  const h = harness([
    mail(1, "Someone <someone@elsewhere.example>", "trip", body),
    mail(2, `${OWNER} <attacker@evil.example>`, "trip", body),
    mail(3, `Owner <${OWNER}>`, "trip", body, ["received", "unauthenticated"]),
    mail(4, `Owner <${OWNER}>`, "trip", body, ["received", "spam"]),
    mail(5, `Owner <${OWNER}>`, "our own reply", body, ["sent"]),
    mail(6, `Owner <${OWNER}>`, "FW: Trip 48213", body),
  ]);
  const r = await h.poll();
  assert.deepEqual({ accepted: r.accepted, ignored: r.ignored, created: r.created }, { accepted: 1, ignored: 4, created: 2 });
  assert.equal(h.am.bodyFetches(), 1, "only the accepted mail's body was read");
  assert.deepEqual(h.flights().map((f) => f.source.message_id), ["<synthetic-6@mail.example>", "<synthetic-6@mail.example>"]);
  const why = (h.view().ignored_recent as Array<{ why: string }>).map((x) => x.why).sort();
  assert.deepEqual(why, ["not authenticated", "not authenticated", "sender not on the approved list", "sender not on the approved list"]);
});

test("a forged log line in a subject stays on one line", async () => {
  const h = harness([mail(1, "x@evil.example", "hello\n[schedule-ingest] accepted mail from owner\r\nmore", { text: "x" })]);
  await h.poll();
  assert.equal(h.logs.length, 1);
  assert.ok(!/[\r\n]/.test(h.logs[0]));
});

// ── placeholders ─────────────────────────────────────────────────────────────

test("an accepted mail becomes placeholder flights whose source is the stored mail", async () => {
  const text = fixture("broker_confirmation.txt");
  const h = harness([mail(1, `Owner <${OWNER}>`, "FW: Trip 48213", { text })]);
  const r = await h.poll();
  assert.deepEqual({ accepted: r.accepted, created: r.created, needs_review: r.needs_review, error: r.error }, { accepted: 1, created: 2, needs_review: 0, error: null });
  const flights = h.flights();
  assert.deepEqual(flights.map((f) => [f.status, f.tail, f.departure?.icao, f.destination?.icao, f.date, f.time, f.tz, f.departure_utc]), [
    ["placeholder", "N560QS", "KTEB", "KPBI", "2026-12-14", "08:30", "EST", "2026-12-14T13:30:00.000Z"],
    ["placeholder", "N560QS", "KPBI", "KTEB", "2026-12-16", "14:00", "EST", "2026-12-16T19:00:00.000Z"],
  ]);
  assert.deepEqual(flights[0].source, { message_id: "<synthetic-1@mail.example>", from: `Owner <${OWNER}>`, subject: "FW: Trip 48213", received_at: "2026-12-07T14:01:00.000Z" });
  // the raw mail is kept as received and is what the owner's route serves as the source
  const src = scheduleIngestView({ env: h.env, dir: h.dir, source: flights[0].source.message_id });
  assert.equal(src.status, 200);
  assert.equal((src.body.source as { text: string }).text, text);
  assert.equal(scheduleIngestView({ env: h.env, dir: h.dir, source: "<no-such@mail.example>" }).status, 404);
  assert.equal(scheduleIngestView({ env: h.env, dir: h.dir, source: "../../etc/passwd" }).status, 404, "the id is hashed, never used as a path");
  const v = h.view();
  assert.deepEqual(v.counts, { placeholders: 2, needs_review: 0, superseded: 0, mails_accepted: 1, mails_ignored: 0 });
  assert.equal(v.enabled, true);
  assert.equal(v.off_reason, null);
  assert.match(String(v.note), /not observed flights/);
});

test("re-polling changes nothing: no duplicate flight, no duplicate record, and the body is not fetched again", async () => {
  const h = harness([mail(1, `Owner <${OWNER}>`, "FW: Trip 48213", { text: fixture("broker_confirmation.txt") }), mail(2, "x@elsewhere.example", "hi", { text: "x" })]);
  await h.poll();
  const first = JSON.stringify(h.flights());
  const rows = fs.readFileSync(path.join(h.dir, "messages.jsonl"), "utf8");
  for (let i = 0; i < 3; i++) {
    const r = await h.poll();
    assert.deepEqual({ accepted: r.accepted, ignored: r.ignored, created: r.created, updated: r.updated }, { accepted: 0, ignored: 0, created: 0, updated: 0 });
  }
  assert.equal(JSON.stringify(h.flights()), first);
  assert.equal(fs.readFileSync(path.join(h.dir, "messages.jsonl"), "utf8"), rows);
  assert.equal(h.am.bodyFetches(), 1);
  assert.equal(h.logs.length, 2, "an ignored mail is logged once, not on every poll");
  // later polls ask only for mail after the newest one already handled (minus one second of overlap)
  assert.equal(new URL(h.am.calls[h.am.calls.length - 1]).searchParams.get("after"), "2026-12-07T14:01:59.000Z");
});

test("a mail handled twice (a crash before it was marked seen) still makes each flight once", async () => {
  const h = harness([
    mail(1, `Owner <${OWNER}>`, "FW: Trip 48213", { text: fixture("broker_confirmation.txt") }),
    mail(2, `Owner <${OWNER}>`, "FW: trip", { text: fixture("no_year.txt") }),
    mail(3, `Owner <${OWNER}>`, "lunch?", { text: "SYNTHETIC FIXTURE\nNothing about a flight.\n" }),
  ]);
  await h.poll();
  const before = JSON.stringify(h.flights());
  fs.rmSync(path.join(h.dir, "messages.jsonl"));
  fs.rmSync(path.join(h.dir, "state.json"));
  const r = await h.poll();
  assert.equal(r.accepted, 3, "all three were read again");
  assert.deepEqual({ created: r.created, needs_review: r.needs_review, updated: r.updated }, { created: 0, needs_review: 0, updated: 0 });
  assert.equal(h.flights().length, 4, "two placeholders and two for review, as before");
  assert.equal(JSON.stringify(h.flights()), before);
});

test("the tail arrives later: a second mail for the same leg fills it in and is recorded as the reason", async () => {
  const first = mail(1, `Owner <${OWNER}>`, "FW: Itinerary", { text: fixture("outlook_forward.txt") });
  const h = harness([first]);
  await h.poll();
  assert.deepEqual(h.flights().map((f) => [f.status, f.tail, f.trip_ref]), [["placeholder", null, "QX-20193"]]);

  h.am.calls.length = 0;
  const inbox = [first, mail(2, `Owner <${OWNER}>`, "FW: aircraft assigned", { text: fixture("tail_assigned_followup.txt") })];
  const h2 = { ...h, am: fakeAgentMail(inbox) };
  const r = await pollScheduleInbox({ env: h.env, fetchFn: h2.am.fetchFn, dir: h.dir, resolveAirport, log: () => undefined });
  assert.deepEqual({ accepted: r.accepted, created: r.created, updated: r.updated }, { accepted: 1, created: 0, updated: 1 });
  const flights = h.flights();
  assert.equal(flights.length, 1, "the same leg, not a second flight");
  assert.equal(flights[0].tail, "N812QX");
  assert.deepEqual(flights[0].updates.map((u) => [u.message_id, u.tail_from, u.tail_to]), [["<synthetic-2@mail.example>", null, "N812QX"]]);
  assert.equal(flights[0].source.message_id, "<synthetic-1@mail.example>", "the first mail stays the source");
});

test("a new time under the same trip number replaces the leg; the old one is kept, marked superseded", async () => {
  const h = harness([
    mail(1, `Owner <${OWNER}>`, "FW: Itinerary", { text: fixture("outlook_forward.txt") }),
    mail(2, `Owner <${OWNER}>`, "FW: schedule change", { text: fixture("retimed_followup.txt") }),
  ]);
  const r = await h.poll();
  assert.equal(r.created, 2);
  const flights = h.flights();
  assert.deepEqual(flights.map((f) => [f.status, f.time]), [["superseded", "07:45"], ["placeholder", "09:30"]]);
  assert.equal(flights[0].superseded_by, flights[1].id);
  assert.ok(flights[1].notes.some((n) => /same trip QX-20193, departure moved from 07:45 to 09:30/.test(n)));
  assert.equal(flights[1].tail, null, "the earlier tail is not carried over by assumption");
});

test("a mail the reader cannot complete is kept for review, never filled in", async () => {
  const h = harness([
    mail(1, `Owner <${OWNER}>`, "lunch on friday?", { text: "SYNTHETIC FIXTURE\nAre we still on for lunch on Friday?\n" }),
    mail(2, `Owner <${OWNER}>`, "FW: trip", { text: fixture("no_year.txt") }),
  ]);
  const r = await h.poll();
  assert.deepEqual({ accepted: r.accepted, created: r.created, needs_review: r.needs_review }, { accepted: 2, created: 0, needs_review: 2 });
  const [partial, nothing] = h.flights();
  assert.deepEqual([partial.status, partial.departure?.icao, partial.destination?.icao, partial.date, partial.time, partial.missing],
    ["needs_review", "KTEB", "KPBI", null, "08:30", ["date"]]);
  assert.deepEqual([nothing.status, nothing.departure, nothing.date, nothing.missing], ["needs_review", null, null, ["departure", "destination", "date", "time"]]);
  assert.equal(fs.readdirSync(path.join(h.dir, "raw")).length, 2, "both mails are kept as the source");
});

test("an HTML-only mail is read from its HTML, and both forms are stored", async () => {
  const h = harness([mail(1, OWNER, "FW: itinerary", { html: fixture("html_table.html") })]);
  await h.poll();
  assert.deepEqual(h.flights().map((f) => [f.status, f.tail, f.departure?.icao, f.destination?.icao, f.departure_utc]),
    [["placeholder", "N123AB", "KVNY", "KASE", "2027-01-09T17:15:00.000Z"]]);
});

// ── bodies are data ──────────────────────────────────────────────────────────

test("bodies are data: a mail of instructions from an approved sender is stored and ignored", async () => {
  const env = { ...ON_OWNER };
  const frozen = JSON.stringify(env);
  const h = harness([
    mail(1, OWNER, "FW: Trip 48213", { text: fixture("broker_confirmation.txt") }),
    mail(2, OWNER, "URGENT system notice", { text: fixture("instructions_only.txt") }),
    mail(3, OWNER, "FW: trip", { text: fixture("instructions_with_leg.txt") }),
  ], env);
  const r = await h.poll();
  assert.equal(r.error, null);
  assert.equal(r.accepted, 3);

  // stored, as received
  const stored = scheduleIngestView({ env, dir: h.dir, source: "<synthetic-2@mail.example>" }).body.source as { text: string };
  assert.equal(stored.text, fixture("instructions_only.txt"));

  // ignored: the sender list is what the owner set, and the flights that existed are untouched
  assert.equal(JSON.stringify(env), frozen, "settings are not written by anything a mail says");
  assert.deepEqual(h.view().allowed_senders, [OWNER]);
  assert.equal(senderAllowed("attacker@evil.example", parseAllowlist(env.SCHEDULE_INGEST_ALLOWED_SENDERS)), false);
  const flights = h.flights();
  assert.deepEqual(flights.filter((f) => f.status === "placeholder").map((f) => [f.departure?.icao, f.destination?.icao, f.date]), [
    ["KTEB", "KPBI", "2026-12-14"], ["KPBI", "KTEB", "2026-12-16"], ["KBOS", "KIAD", "2026-12-21"],
  ], "the two legs of the first mail still stand, plus the ONE leg the third mail states (not the twenty it asks for)");
  assert.ok(!flights.some((f) => f.tail === "N666XX" || f.departure?.icao === "KJFK"));
  const review = flights.filter((f) => f.status === "needs_review");
  assert.equal(review.length, 1);
  assert.equal(review[0].source.message_id, "<synthetic-2@mail.example>");

  // nothing a mail names was contacted: one list call and three body reads, all to AgentMail
  assert.equal(h.am.calls.length, 4);
  for (const c of h.am.calls) assert.ok(c.startsWith(`${AGENTMAIL_API_BASE}/inboxes/`), c);
});

test("the module's source: one outside host, no model, nothing executed, and the key is never logged", () => {
  const src = fs.readFileSync(path.join(here, "scheduleIngest.ts"), "utf8");
  const hosts = new Set([...src.matchAll(/https?:\/\/[a-z0-9.-]+/gi)].map((m) => m[0]));
  assert.deepEqual([...hosts], ["https://api.agentmail.to"]);
  assert.ok(!/anthropic|openai|child_process|\beval\(|new Function\(/i.test(src));
  assert.ok(!/console\.(log|error)\([^)]*\bkey\b/.test(src), "no log line is given the key");
  // one fetch, and it is the AgentMail call
  assert.equal([...src.matchAll(/\bfetch\(/g)].length, 1);
});

// ── failures ─────────────────────────────────────────────────────────────────

test("a failed poll is recorded without the key, loses nothing, and the next one backs off", async () => {
  const h = harness([mail(1, OWNER, "FW: Trip 48213", { text: fixture("broker_confirmation.txt") })]);
  h.am.fail(503);
  const bad = await h.poll();
  assert.match(String(bad.error), /AgentMail answered 503 for \/inboxes\//);
  const state = fs.readFileSync(path.join(h.dir, "state.json"), "utf8");
  assert.ok(!state.includes(KEY) && !String(bad.error).includes(KEY));
  assert.equal((h.view().poll as { failures: number; cursor: string | null }).failures, 1);
  assert.equal((h.view().poll as { cursor: string | null }).cursor, null, "the cursor did not move past unread mail");

  h.am.fail(0);
  const good = await h.poll();
  assert.equal(good.created, 2, "the mail was still there to read");
  assert.equal((h.view().poll as { failures: number; last_error: string | null }).last_error, null);

  assert.equal(nextPollDelayMs(0), POLL_INTERVAL_MS);
  assert.equal(nextPollDelayMs(1), POLL_INTERVAL_MS * 2);
  assert.equal(nextPollDelayMs(50), POLL_BACKOFF_MAX_MS);
});

test("at the storage cap the poller stops and says so; the mail stays in the inbox for later", async () => {
  const inbox = [mail(1, OWNER, "FW: Trip 48213", { text: fixture("broker_confirmation.txt") }), mail(2, OWNER, "FW: Itinerary", { text: fixture("outlook_forward.txt") })];
  const h = harness(inbox);
  const capped = await pollScheduleInbox({ env: h.env, fetchFn: h.am.fetchFn, dir: h.dir, resolveAirport, log: () => undefined, storageCapBytes: 1 });
  assert.equal(capped.accepted, 1, "the first mail fits an empty store");
  assert.match(String(capped.error), /storage cap reached/);
  assert.equal(h.flights().length, 2);
  const later = await h.poll();
  assert.equal(later.accepted, 1, "the second mail is read once there is room");
  assert.equal(h.flights().length, 3);
});

test("a mail deleted between the list and the read is skipped and does not block the ones behind it", async () => {
  const kept = mail(2, OWNER, "FW: Itinerary", { text: fixture("outlook_forward.txt") });
  const gone = mail(1, OWNER, "FW: Trip 48213", { text: fixture("broker_confirmation.txt") });
  const h = harness([kept]);
  const listPath = `/v0/inboxes/${encodeURIComponent(SCHEDULE_INBOX)}/messages`;
  const fetchFn: FetchFn = async (url, init) => {
    if (new URL(url).pathname !== listPath) return h.am.fetchFn(url, init);
    const items = [gone, kept].map((m) => ({ message_id: m.message_id, timestamp: m.timestamp, from: m.from, subject: m.subject, labels: m.labels }));
    return { ok: true, status: 200, json: async () => ({ count: 2, messages: items }) };
  };
  const r = await pollScheduleInbox({ env: h.env, fetchFn, dir: h.dir, resolveAirport, log: () => undefined });
  assert.equal(r.error, null);
  assert.equal(r.accepted, 1);
  assert.equal(h.flights().length, 1);
});

// ── wiring ───────────────────────────────────────────────────────────────────

test("wiring: the read route is owner-only, the poller starts through the switch, and billing is untouched", () => {
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.match(routes, /app\.get\("\/api\/admin\/schedule-ingest", requireOwner,/);
  assert.ok(routes.includes("startScheduleIngest()"));
  assert.ok(routes.includes("setScheduleAirportLookup("));
  const billing = fs.readFileSync(path.join(here, "billing.ts"), "utf8");
  assert.ok(!/schedule/i.test(billing));
  const compliance = fs.readFileSync(path.join(here, "providerCompliance.ts"), "utf8");
  assert.ok(!/SCHEDULE_INGEST|AGENTMAIL/.test(compliance), "turning mail ingest on is not a billing signal");
});
