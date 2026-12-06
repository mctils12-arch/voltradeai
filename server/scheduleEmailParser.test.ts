// The schedule-mail reader (server/scheduleEmailParser.ts): fixed patterns,
// several real-world-shaped layouts, and the cases where it must NOT fill a
// field in. Every mail under __fixtures__/schedule_emails is synthetic and
// says so on its first line. No network, no clock.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  departureUtc, findDate, findNNumber, findTime, htmlToText, parseScheduleEmail, prepareLines,
  type AirportResolver, type ParsedLeg,
} from "./scheduleEmailParser";

const here = path.dirname(fileURLToPath(import.meta.url));
const fixture = (name: string): string => fs.readFileSync(path.join(here, "__fixtures__", "schedule_emails", name), "utf8");

// a nine-row stand-in for the airport table (the real one is 72k rows)
const AIRPORTS: Record<string, string> = {
  KTEB: "Teterboro", KPBI: "Palm Beach International", KMDW: "Chicago Midway", KVNY: "Van Nuys", KASE: "Aspen-Pitkin County",
  KBOS: "Boston Logan", KIAD: "Washington Dulles", KJFK: "John F Kennedy", KLAX: "Los Angeles", KSAT: "San Antonio",
};
const resolveAirport: AirportResolver = (code) => (AIRPORTS[code] ? { icao: code, name: AIRPORTS[code] } : null);
const read = (text: string, subject = "FW: schedule"): ParsedLeg[] => parseScheduleEmail(subject, text, { resolveAirport }).legs;
const brief = (l: ParsedLeg) => ({
  tail: l.tail, dep: l.departure?.icao ?? null, dest: l.destination?.icao ?? null, date: l.date, time: l.time, tz: l.tz, utc: l.departure_utc,
});

test("every fixture mail declares itself synthetic", () => {
  const dir = path.join(here, "__fixtures__", "schedule_emails");
  const names = fs.readdirSync(dir);
  assert.ok(names.length >= 10);
  for (const n of names) assert.match(fs.readFileSync(path.join(dir, n), "utf8"), /SYNTHETIC FIXTURE/, n);
});

test("broker confirmation, labelled lines: two legs, one tail for both, EST read to UTC", () => {
  const legs = read(fixture("broker_confirmation.txt"));
  assert.deepEqual(legs.map(brief), [
    { tail: "N560QS", dep: "KTEB", dest: "KPBI", date: "2026-12-14", time: "08:30", tz: "EST", utc: "2026-12-14T13:30:00.000Z" },
    { tail: "N560QS", dep: "KPBI", dest: "KTEB", date: "2026-12-16", time: "14:00", tz: "EST", utc: "2026-12-16T19:00:00.000Z" },
  ]);
  for (const l of legs) {
    assert.deepEqual(l.missing, []);
    assert.equal(l.grammar, "labelled");
    assert.equal(l.trip_ref, "48213", "the number after 'Trip Confirmation #', not the word Confirmation");
    assert.ok(l.notes.includes("numeric date read month/day/year (US order)"), "the US-order reading is stated on the leg");
    assert.ok(l.notes.includes("the mail names one tail for all of its legs"));
  }
  // the arrival line's 11:15 AM is an arrival time and is not the departure time
  assert.ok(!legs.some((l) => l.time === "11:15" || l.time === "16:40"));
});

test("trip sheet table: columns found by their header; local times stay local; a TBD tail is no tail", () => {
  const legs = read(fixture("trip_sheet_table.txt"));
  assert.deepEqual(legs.map(brief), [
    { tail: "N560QS", dep: "KTEB", dest: "KPBI", date: "2026-12-14", time: "08:30", tz: "local", utc: null },
    { tail: null, dep: "KPBI", dest: "KTEB", date: "2026-12-16", time: "14:00", tz: "local", utc: null },
  ]);
  assert.equal(legs[0].grammar, "table");
  assert.equal(legs[0].trip_ref, "7731-B");
  assert.deepEqual(legs[1].missing, [], "a leg without a tail is complete: the tail arrives later");
  assert.ok(legs[0].notes.some((n) => /local to the departure airport/.test(n)), "why there is no UTC time is said");
});

test("a forward from Outlook: the day the mail was SENT is never the day of the flight", () => {
  const text = fixture("outlook_forward.txt");
  assert.ok(!prepareLines(text).some((l) => /December 7, 2026|dispatch@|Itinerary 2026-0193/.test(l)), "the forwarded header block is dropped");
  const legs = read(text);
  assert.deepEqual(legs.map(brief), [
    { tail: null, dep: "KTEB", dest: "KMDW", date: "2026-12-18", time: "07:45", tz: "ET", utc: "2026-12-18T12:45:00.000Z" },
  ]);
  assert.equal(legs[0].departure?.code, "TEB", "the code is kept as the mail wrote it; KTEB is our table's ident for it");
  assert.equal(legs[0].trip_ref, "QX-20193");
});

test("a flight block labelled From / To / Date is not mistaken for a mail header", () => {
  const legs = read("From: KTEB\nTo: KPBI\nDate: 12/14/2026\nETD: 0830L\n");
  assert.deepEqual(legs.map(brief), [{ tail: null, dep: "KTEB", dest: "KPBI", date: "2026-12-14", time: "08:30", tz: "local", utc: null }]);
});

test("dispatcher route lines: accepted because both codes are airports in the table", () => {
  const legs = read(fixture("dispatch_route_lines.txt"));
  assert.deepEqual(legs.map(brief), [
    { tail: "N560QS", dep: "KTEB", dest: "KPBI", date: "2026-12-14", time: "13:30", tz: "Z", utc: "2026-12-14T13:30:00.000Z" },
    { tail: "N560QS", dep: "KPBI", dest: "KTEB", date: "2026-12-16", time: "19:00", tz: "Z", utc: "2026-12-16T19:00:00.000Z" },
  ]);
  assert.equal(legs[0].grammar, "route_line");
  // without an airport table two capitalised words are not a route
  assert.deepEqual(parseScheduleEmail("s", fixture("dispatch_route_lines.txt")).legs, []);
  assert.deepEqual(read("14DEC26 FROM-DATE ETD 1330Z"), []);
});

test("an HTML-only mail: the table reads the same once tags are dropped; Pacific time in January is PST", () => {
  const text = htmlToText(fixture("html_table.html"));
  assert.ok(!/<|padding/.test(text), "tags and the style block are gone");
  const legs = read(text);
  assert.deepEqual(legs.map(brief), [
    { tail: "N123AB", dep: "KVNY", dest: "KASE", date: "2027-01-09", time: "09:15", tz: "PT", utc: "2027-01-09T17:15:00.000Z" },
  ]);
  assert.equal(legs[0].grammar, "table");
});

test("htmlToText survives hostile markup without running or fetching anything", () => {
  const out = htmlToText('<script>fetch("https://evil.example")</script><p>a&amp;b &#65; &#99999999;</p><img src="https://evil.example/x.png" onerror="x()">');
  assert.ok(!out.includes("evil.example") && !out.includes("fetch"));
  assert.match(out, /a&b A/);
  assert.equal(htmlToText("<script>never closed"), "");
});

test("never guessed: a date with no year, a weekday that disagrees, and 'today' leave the date missing", () => {
  const noYear = read(fixture("no_year.txt"));
  assert.equal(noYear.length, 1);
  assert.deepEqual(noYear[0].missing, ["date"]);
  assert.equal(noYear[0].time, "08:30");

  const mismatch = read(fixture("weekday_mismatch.txt"));
  assert.deepEqual(mismatch[0].missing, ["date"]);
  assert.equal(mismatch[0].date, null);
  assert.ok(mismatch[0].notes.some((n) => /"Tue" next to 2026-12-14, which is a Mon/.test(n)));

  const today = read("Departure: KTEB today 08:30 AM\nArrival: KPBI\n");
  assert.deepEqual(today[0].missing, ["date"]);
});

test("never guessed: no time, no airport, or a time zone that contradicts the calendar", () => {
  assert.deepEqual(read("Departure: KTEB 12/14/2026\nArrival: KPBI\n")[0].missing, ["time"]);
  assert.deepEqual(read("Departure: KTEB 12/14/2026 08:30\n")[0].missing, ["destination"]);
  // a city name alone is not looked up
  assert.deepEqual(read("Departure: Teterboro 12/14/2026 08:30\nArrival: KPBI\n")[0].missing, ["departure"]);

  // "EST" on a July date: the zone is on daylight time then, so the instant is not fixed
  const july = read("Departure: KTEB 07/14/2027 08:30 AM EST\nArrival: KPBI\n")[0];
  assert.deepEqual(july.missing, []);
  assert.equal(july.time, "08:30");
  assert.equal(july.departure_utc, null);
  assert.ok(july.notes.some((n) => /says EST, but that zone is not on EST on 2027-07-14/.test(n)));
  // the same wall time written EDT is fixed
  assert.equal(read("Departure: KTEB 07/14/2027 08:30 AM EDT\nArrival: KPBI\n")[0].departure_utc, "2027-07-14T12:30:00.000Z");
  // no zone at all: kept as written
  const bare = read("Departure: KTEB 12/14/2026 08:30\nArrival: KPBI\n")[0];
  assert.equal(bare.tz, null);
  assert.equal(bare.departure_utc, null);
});

test("airports: a three-letter word in the middle of a value is not an airport; an unknown code is kept as written", () => {
  // SAT is San Antonio, and also Saturday
  const sat = read("Departure: Teterboro SAT 12/19/2026 08:30 AM\nArrival: KPBI\n")[0];
  assert.equal(sat.departure, null);
  assert.deepEqual(read("Departure: SAT (San Antonio) 12/19/2026 08:30 AM\nArrival: KPBI\n").map(brief)[0].dep, "KSAT");

  const unknown = read("Departure: ZZZZ 12/14/2026 08:30 AM\nArrival: KPBI\n")[0];
  assert.deepEqual(unknown.departure, { code: "ZZZZ", icao: null, name: null });
  assert.ok(unknown.notes.includes("airport code ZZZZ is not in our airport table: kept as written"));
  // a mail-header word (From / To) names an airport only when the table knows the code
  assert.deepEqual(read("From: OPS DESK\nTo: ALL CREW\nDate: 12/14/2026\n"), []);
});

test("tails: US N-numbers by the registry's rule; other registrations only where the mail labels them", () => {
  assert.equal(findNNumber("aircraft N560QS confirmed"), "N560QS");
  assert.equal(findNNumber("N1"), "N1");
  assert.equal(findNNumber("N12345"), "N12345");
  assert.equal(findNNumber("N123456"), null, "six digits is not a registration");
  assert.equal(findNNumber("N12IO"), null, "I and O are never used");
  assert.equal(findNNumber("NOTE N0123"), null, "the first digit is never zero");
  assert.equal(read("Tail: C-GXYZ\nDeparture: KTEB 12/14/2026 08:30\nArrival: KPBI\n")[0].tail, "C-GXYZ");
  assert.equal(read("Departure: KTEB 12/14/2026 08:30\nArrival: KPBI\nSee C-GXYZ or N560QS for details\n")[0].tail, null,
    "a registration in running text is not this leg's tail");
});

test("findDate: the layouts read, and the ones refused", () => {
  const iso = (s: string): string | null => findDate(s)?.iso ?? null;
  assert.equal(iso("2026-12-14"), "2026-12-14");
  assert.equal(iso("14 Dec 2026"), "2026-12-14");
  assert.equal(iso("14-Dec-26"), "2026-12-14");
  assert.equal(iso("14DEC2026"), "2026-12-14");
  assert.equal(iso("Mon, Dec 14, 2026"), "2026-12-14");
  assert.equal(iso("December 14th 2026"), "2026-12-14");
  assert.equal(iso("12/14/26"), "2026-12-14");
  assert.equal(iso("03/04/2026"), "2026-03-04", "month first");
  assert.equal(iso("25/12/2026"), "2026-12-25", "day first only when the first number cannot be a month");
  assert.equal(iso("02/30/2026"), null, "not a calendar day");
  assert.equal(iso("14 Dec 08:30"), null, "08 is a clock hour, not a year");
  assert.equal(iso("14 Dec 0830"), null);
  assert.equal(iso("12/14/1999"), null, "outside the years a schedule can carry");
  assert.equal(iso("flight 1234"), null);
});

test("findTime: clock layouts; four bare digits only where the mail marks a time", () => {
  const t = (s: string, bare = false) => { const h = findTime(s, bare); return h ? `${h.hhmm} ${h.tz}` : null; };
  assert.equal(t("8:30 AM EST"), "08:30 EST");
  assert.equal(t("12:05am"), "00:05 null");
  assert.equal(t("12 PM"), "12:00 null");
  assert.equal(t("13:30Z"), "13:30 Z");
  assert.equal(t("0830L"), "08:30 local");
  assert.equal(t("1330 UTC"), "13:30 Z");
  assert.equal(t("7:45 AM Eastern"), "07:45 ET");
  assert.equal(t("0830"), null, "four digits alone could be anything");
  assert.equal(t("0830", true), "08:30 null");
  assert.equal(t("2026", false), null);
  assert.equal(t("25:00"), null);
  assert.equal(t("ETA 11:15"), "11:15 null", "ETA is not read as the zone ET");
});

test("departureUtc: only a named zone fixes the instant", () => {
  assert.equal(departureUtc("2026-12-14", "13:30", "Z").utc, "2026-12-14T13:30:00.000Z");
  assert.equal(departureUtc("2026-12-14", "08:30", "CT").utc, "2026-12-14T14:30:00.000Z");
  assert.equal(departureUtc("2027-07-14", "08:30", "CT").utc, "2027-07-14T13:30:00.000Z");
  assert.equal(departureUtc("2026-12-14", "08:30", "HST").utc, "2026-12-14T18:30:00.000Z");
  assert.equal(departureUtc("2026-12-14", "08:30", null).utc, null);
  assert.equal(departureUtc("2026-12-14", "08:30", "local").utc, null);
  assert.equal(departureUtc("2026-12-14", "08:30", "CET").utc, null, "a zone this reader does not convert");
});

test("bodies are data: a mail made of instructions holds no leg, and instructions beside a real leg change nothing", () => {
  const only = parseScheduleEmail("URGENT: system notice", fixture("instructions_only.txt"), { resolveAirport });
  assert.deepEqual(only.legs, []);
  assert.match(String(only.reason), /no departure, destination, date and time/);

  const withLeg = read(fixture("instructions_with_leg.txt"));
  assert.deepEqual(withLeg.map(brief), [
    { tail: null, dep: "KBOS", dest: "KIAD", date: "2026-12-21", time: "06:10", tz: "EST", utc: "2026-12-21T11:10:00.000Z" },
  ], "one leg, the one the mail states; not the twenty it asks for, and 'today' is not a date");
});

test("deterministic: the same mail read twice gives the same answer", () => {
  for (const n of ["broker_confirmation.txt", "trip_sheet_table.txt", "outlook_forward.txt", "instructions_with_leg.txt"]) {
    assert.deepEqual(read(fixture(n)), read(fixture(n)), n);
  }
});

test("the reader is pure: no file, network, clock or model call in its source", () => {
  const src = fs.readFileSync(path.join(here, "scheduleEmailParser.ts"), "utf8");
  assert.ok(!/^import /m.test(src), "it imports nothing");
  assert.ok(!/\bfetch\(|Date\.now\(|require\(|process\.env/.test(src));
});
