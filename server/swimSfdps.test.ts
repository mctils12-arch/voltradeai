import { test } from "node:test";
import assert from "node:assert/strict";
import {
  parseXmlLite, attr, findAll, parseSfdpsMessages, altitudeFeet, SwimPlanStore, planDiff,
  rootElementName, classifySfdpsPayload, flightChunks, needsFullParse, lightFlight,
  handleSfdpsPayload, sfdpsCounters, sfdpsStatus, startSfdps, routePointsOf, packRoute,
  _resetSfdpsCountersForTests, droppedPlanOver, SWIM_ROUTE_MAX_POINTS, routeShapeSamples, xmlShape, detachString, type StoredSwimPlan,
  etaPossible, etaCounters, type SwimFlightMessage,
} from "./swimSfdps";
import { _resetSwimConnectorForTests } from "./swimConnector";

// ── hand-written SFDPS fixtures ─────────────────────────────────────────────
// Modeled on the FAA SFDPS FIXM 3.0 + NAS-extension message shape
// (MessageCollection > message > flight with source=FH/AH/HZ/HX). The exact
// production schema could not be verified offline; the parser is tolerant by
// design and these fixtures deliberately mix prefix and point encodings.
const NS = `xmlns:ns2="http://www.fixm.aero/base/3.0" xmlns:ns3="http://www.fixm.aero/flight/3.0" ` +
  `xmlns:ns5="http://www.faa.aero/nas/3.0" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"`;

const FH = `<?xml version="1.0" encoding="UTF-8"?>
<ns5:MessageCollection ${NS}>
  <!-- flight plan information -->
  <message xsi:type="ns5:FlightMessageType">
    <flight centre="ZBW" source="FH" system="SLC" timestamp="2026-09-28T14:02:11.123Z" xsi:type="ns5:NasFlightType">
      <arrival arrivalPoint="KATL">
        <runwayPositionAndTime><runwayTime><estimated time="2026-09-28T16:40:00Z"/></runwayTime></runwayPositionAndTime>
      </arrival>
      <departure departurePoint="KBOS">
        <runwayPositionAndTime><runwayTime><estimated time="2026-09-28T14:30:00Z"/></runwayTime></runwayPositionAndTime>
      </departure>
      <flightIdentification aircraftIdentification="DAL1234" computerId="45A" siteSpecificPlanId="3312"/>
      <flightStatus fdpsFlightStatus="PROPOSED"/>
      <gufi codeSpace="urn:uuid">5a8c6a52-2f2b-4d1e-9a4f-0f0b8b2f1c11</gufi>
      <requestedAltitude><ns5:simple uom="FEET">35000.0</ns5:simple></requestedAltitude>
      <agreed>
        <route nasRouteText="KBOS.SSOXS5.SSOXS..QZQZQ..SEY..HTO.J150.OOD..BROSS..KATL &amp; notes" initialFlightRules="IFR">
          <ns5:expandedRoute>
            <ns5:routePoint>
              <ns2:point xsi:type="ns2:FixPointType" fix="KBOS">
                <ns2:location srsName="urn:ogc:def:crs:EPSG::4326"><ns2:pos>42.3630 -71.0064</ns2:pos></ns2:location>
              </ns2:point>
            </ns5:routePoint>
            <ns5:routePoint>
              <ns2:point fix="SSOXS"><ns2:location><ns2:pos>42.0203 -70.4480</ns2:pos></ns2:location></ns2:point>
            </ns5:routePoint>
            <ns5:routePoint>
              <!-- a fix with no position: must be skipped, never guessed -->
              <ns2:point fix="QZQZQ"/>
            </ns5:routePoint>
            <ns5:routePoint>
              <ns2:point designator="HTO"><ns2:position latitude="40.9195" longitude="-72.3166"/></ns2:point>
              <ns5:altitude uom="FL">350</ns5:altitude>
            </ns5:routePoint>
            <ns5:routePoint>
              <ns2:point fix="OOD"><ns2:location><ns2:pos>39.6358 -75.3031</ns2:pos></ns2:location></ns2:point>
            </ns5:routePoint>
            <ns5:routePoint>
              <ns2:point fix="KATL"><ns2:location><ns2:pos>33.6367 -84.4281</ns2:pos></ns2:location></ns2:point>
            </ns5:routePoint>
          </ns5:expandedRoute>
        </route>
      </agreed>
    </flight>
  </message>
</ns5:MessageCollection>`;

const FH_TEXT_ONLY = `<ns5:MessageCollection ${NS}>
  <message><flight source="FH" timestamp="2026-09-28T15:00:00Z">
    <flightIdentification aircraftIdentification="N123AB"/>
    <gufi>gufi-text-only</gufi>
    <departure departurePoint="KTEB"/><arrival arrivalPoint="KPBI"/>
    <requestedAltitude><simple uom="FL">410</simple></requestedAltitude>
    <agreed><route nasRouteText="KTEB..WHITE..J209..KPBI"/></agreed>
  </flight></message>
</ns5:MessageCollection>`;

const AH = FH.replace('source="FH"', 'source="AH"')
  .replace("timestamp=\"2026-09-28T14:02:11.123Z\"", "timestamp=\"2026-09-28T14:20:00Z\"")
  .replace("<ns2:pos>39.6358 -75.3031</ns2:pos>", "<ns2:pos>39.9000 -76.0000</ns2:pos>")
  .replace("J150.OOD", "J150.XYZ");

const HZ = `<ns5:MessageCollection ${NS}>
  <message><flight source="HZ" timestamp="2026-09-28T14:45:00Z">
    <flightIdentification aircraftIdentification="DAL1234"/>
    <gufi>5a8c6a52-2f2b-4d1e-9a4f-0f0b8b2f1c11</gufi>
    <enRoute><position positionTime="2026-09-28T14:45:00Z">
      <position srsName="urn:ogc:def:crs:EPSG::4326"><pos>41.5 -72.1</pos></position>
      <altitude uom="FEET">28000.0</altitude>
    </position></enRoute>
  </flight></message>
</ns5:MessageCollection>`;

// HX = converted route: ERAM's fixes with the time over each, sent again with every
// FH and AH (SFDPS Data Consumer Reference Manual v2.1.4, 2.1). Not a cancellation.
const HX = `<ns5:MessageCollection ${NS}><message><flight source="HX" timestamp="2026-09-28T14:02:12Z">
  <flightIdentification aircraftIdentification="DAL1234"/><gufi>5a8c6a52-2f2b-4d1e-9a4f-0f0b8b2f1c11</gufi>
  <flightStatus fdpsFlightStatus="PROPOSED"/>
  <agreed><route><ns5:expandedRoute>
    <ns5:routePoint estimatedTime="2026-09-28T14:40:00Z"><ns2:point fix="SEY"><ns2:location><ns2:pos>41.1675 -71.5761</ns2:pos></ns2:location></ns2:point></ns5:routePoint>
  </ns5:expandedRoute></route></agreed>
</flight></message></ns5:MessageCollection>`;
const status = (code: string, source: string, at = "2026-09-28T17:00:00Z") => `<ns5:MessageCollection ${NS}><message><flight source="${source}" timestamp="${at}">
  <flightIdentification aircraftIdentification="DAL1234"/><gufi>5a8c6a52-2f2b-4d1e-9a4f-0f0b8b2f1c11</gufi>
  <flightStatus fdpsFlightStatus="${code}"/>
</flight></message></ns5:MessageCollection>`;
const CANCELLED = status("CANCELLED", "CL");

// FIXM 4.x element forms (aerodromes as elements, flight level as element)
const FIXM4 = `<fx:Flight xmlns:fx="http://www.fixm.aero/flight/4.2">
  <fx:flight>
    <fx:aircraftIdentification>UAL1</fx:aircraftIdentification>
    <fx:gufi>gufi-4x</fx:gufi>
    <fx:departure><fx:departureAerodrome><fx:locationIndicator>KSFO</fx:locationIndicator></fx:departureAerodrome></fx:departure>
    <fx:arrival><fx:destinationAerodrome><fx:locationIndicator>WSSS</fx:locationIndicator></fx:destinationAerodrome></fx:arrival>
    <fx:routeTrajectoryGroup><fx:agreed><fx:routeInformation>
      <fx:cruisingLevel><fx:flightLevel uom="FL">370</fx:flightLevel></fx:cruisingLevel>
      <fx:routeText>KSFO DCT PYE ... WSSS</fx:routeText>
    </fx:routeInformation></fx:agreed></fx:routeTrajectoryGroup>
  </fx:flight>
</fx:Flight>`;

// ── XML-lite ────────────────────────────────────────────────────────────────

test("parseXmlLite: prefixes stripped, attributes kept, entities + CDATA decoded, comments skipped", () => {
  const root = parseXmlLite(`<?xml version="1.0"?><!-- c --><a:root x:k="1 &amp; 2" plain='q'><b>t&lt;1</b><c/><d><![CDATA[<raw>]]></d></a:root>`)!;
  const r = root.children[0];
  assert.equal(r.name, "root");
  assert.equal(attr(r, "k"), "1 & 2");
  assert.equal(attr(r, "plain"), "q");
  assert.deepEqual(r.children.map((c) => c.name), ["b", "c", "d"]);
  assert.equal(r.children[0].text, "t<1");
  assert.equal(r.children[2].text, "<raw>");
  assert.equal(findAll(root, "c").length, 1);
});

test("parseXmlLite: malformed input degrades instead of throwing; oversized is refused", () => {
  assert.ok(parseXmlLite("<a><b>unclosed"));
  assert.equal(parseXmlLite("x".repeat(5 * 1024 * 1024)), null);
  assert.deepEqual(parseSfdpsMessages("not xml at all"), []);
  assert.deepEqual(parseSfdpsMessages(""), []);
});

// ── FIXM extraction ─────────────────────────────────────────────────────────

test("parseSfdpsMessages: FH flight plan — identity, aerodromes, filed cruise, route text, expanded points", () => {
  const [f] = parseSfdpsMessages(FH);
  assert.equal(f.gufi, "5a8c6a52-2f2b-4d1e-9a4f-0f0b8b2f1c11");
  assert.equal(f.callsign, "DAL1234");
  assert.equal(f.departure, "KBOS");
  assert.equal(f.arrival, "KATL");
  assert.equal(f.cruiseAltFt, 35000);
  assert.equal(f.routeText, "KBOS.SSOXS5.SSOXS..QZQZQ..SEY..HTO.J150.OOD..BROSS..KATL & notes");
  assert.equal(f.messageType, "FH");
  assert.equal(f.isAmendment, false);
  assert.equal(f.isCancellation, false);
  assert.equal(f.timestamp, Date.parse("2026-09-28T14:02:11.123Z"));
  assert.equal(f.departureTime, Date.parse("2026-09-28T14:30:00Z"));
  // 6 route points, QZQZQ (a fictitious ident: not in the NASR gazetteer) has no position -> 5 placed, in order
  assert.deepEqual(f.routePoints.map((p) => p.name), ["KBOS", "SSOXS", "HTO", "OOD", "KATL"]);
  assert.deepEqual({ lat: f.routePoints[0].lat, lon: f.routePoints[0].lon }, { lat: 42.363, lon: -71.0064 });
  assert.equal(f.routePoints[2].lat, 40.9195, "latitude/longitude attribute form accepted");
  assert.equal(f.routePoints[2].altFt, 35000, "per-point FL350 -> feet");
  assert.equal(f.routePoints[0].altFt, undefined);
});

test("parseSfdpsMessages: route-text-only plan keeps text + aerodromes, no invented points; FL cruise", () => {
  const [f] = parseSfdpsMessages(FH_TEXT_ONLY);
  assert.equal(f.callsign, "N123AB");
  assert.equal(f.departure, "KTEB");
  assert.equal(f.arrival, "KPBI");
  assert.equal(f.cruiseAltFt, 41000);
  assert.equal(f.routeText, "KTEB..WHITE..J209..KPBI");
  assert.deepEqual(f.routePoints, []);
});

test("parseSfdpsMessages: amendment, track-only and cancellation message types", () => {
  const [a] = parseSfdpsMessages(AH);
  assert.equal(a.messageType, "AH");
  assert.equal(a.isAmendment, true);
  const [h] = parseSfdpsMessages(HZ);
  assert.equal(h.messageType, "HZ");
  assert.equal(h.departure, null);
  assert.deepEqual(h.position, { lat: 41.5, lon: -72.1, altFt: 28000 });
  const [x] = parseSfdpsMessages(HX);
  assert.equal(x.isCancellation, false, "a converted route is not a cancellation");
  assert.equal(parseSfdpsMessages(CANCELLED)[0].isCancellation, true);
  assert.equal(parseSfdpsMessages(status("DROPPED", "RH"))[0].isCancellation, false, "updates stopped before landing: not a cancellation");
});

test("parseSfdpsMessages: FIXM 4.x element forms are accepted", () => {
  const [f] = parseSfdpsMessages(FIXM4);
  assert.equal(f.callsign, "UAL1");
  assert.equal(f.departure, "KSFO");
  assert.equal(f.arrival, "WSSS");
  assert.equal(f.cruiseAltFt, 37000);
  assert.equal(f.routeText, "KSFO DCT PYE ... WSSS");
});

test("altitudeFeet: FEET / FL / METERS / VFR / garbage", () => {
  const n = (x: string) => parseXmlLite(x)!.children[0];
  assert.equal(altitudeFeet(n(`<a><simple uom="FEET">12000</simple></a>`)), 12000);
  assert.equal(altitudeFeet(n(`<a uom="FL">250</a>`)), 25000);
  assert.equal(altitudeFeet(n(`<a><altitude uom="METERS">3000</altitude></a>`)), 9843);
  assert.equal(altitudeFeet(n(`<a><vfr/></a>`)), null);
  assert.equal(altitudeFeet(n(`<a><simple uom="FEET">abc</simple></a>`)), null);
  assert.equal(altitudeFeet(null), null);
});

// ── store ───────────────────────────────────────────────────────────────────


// ── classification (no DOM for ignored services) ────────────────────────────

const AIXM = `<?xml version="1.0" encoding="UTF-8"?>
<message:AIXMBasicMessage xmlns:message="http://www.aixm.aero/schema/5.1/message" xmlns:aixm="http://www.aixm.aero/schema/5.1" gml:id="m1">
  <message:hasMember><aixm:Airspace gml:id="SAA-1"/></message:hasMember>
</message:AIXMBasicMessage>`;
const STATUS = `<?xml version="1.0"?><ns2:StatusMessage xmlns:ns2="urn:us:gov:dot:faa:atm:status"><service>SFDPS</service><state>UP</state></ns2:StatusMessage>`;
const GENERAL = `<ns5:MessageCollection ${NS}><message xsi:type="ns5:NasGeneralMessageType"><text>WX ADVISORY</text></message></ns5:MessageCollection>`;

test("rootElementName skips BOM, declaration, comments and DOCTYPE", () => {
  assert.equal(rootElementName(`﻿<?xml version="1.0"?>\n<!-- x --><!DOCTYPE a><ns5:MessageCollection a="1">`), "MessageCollection");
  assert.equal(rootElementName("   <flight/>"), "flight");
  assert.equal(rootElementName("plain text"), null);
  assert.equal(rootElementName(""), null);
});

test("classifySfdpsPayload: the four services on the one SFDPS queue", () => {
  assert.equal(classifySfdpsPayload(FH), "FLIGHT");
  assert.equal(classifySfdpsPayload(HZ), "FLIGHT");
  assert.equal(classifySfdpsPayload(AIXM), "AIRSPACE_AIXM");
  assert.equal(classifySfdpsPayload(STATUS), "STATUS");
  assert.equal(classifySfdpsPayload(GENERAL), "GENERAL_MESSAGE");
  assert.equal(classifySfdpsPayload("<foo><bar/></foo>"), "UNKNOWN");
  assert.equal(classifySfdpsPayload("garbage"), "UNKNOWN");
});

test("flightChunks: one chunk per flight, message tag captured, flightIdentification not mistaken for flight", () => {
  const two = `<ns5:MessageCollection ${NS}>` +
    `<message source="HZ" timestamp="2026-09-28T14:45:00Z"><flight><flightIdentification aircraftIdentification="AAL1"/><gufi>g-a</gufi></flight></message>` +
    `<message><flight source="OH"><flightIdentification aircraftIdentification="AAL2"/><gufi>g-b</gufi></flight></message>` +
    `</ns5:MessageCollection>`;
  const c = flightChunks(two);
  assert.equal(c.length, 2);
  assert.ok(c[0].chunk.startsWith("<flight>") && c[0].chunk.endsWith("</flight>"));
  assert.match(c[0].messageTag || "", /source="HZ"/);
  assert.match(c[1].chunk, /AAL2/);
  assert.equal(flightChunks(FH).length, 1);
});

test("needsFullParse: plan-bearing types/contents only", () => {
  const [fh] = flightChunks(FH);
  assert.equal(needsFullParse(fh.chunk, "FH"), true);
  const [hz] = flightChunks(HZ);
  assert.equal(needsFullParse(hz.chunk, "HZ"), false);
  assert.equal(needsFullParse(flightChunks(HX)[0].chunk, "HX"), false, "a converted route only refreshes its plan");
  assert.equal(needsFullParse("<flight/>", "DH"), true, "a departure carries times");
  assert.equal(needsFullParse("<flight><agreed><route nasRouteText='X'/></agreed></flight>", "OH"), true);
});

test("lightFlight: identity + filed aerodromes + status by regex", () => {
  const chunk = `<flight source="HZ" timestamp="2026-09-28T14:45:00Z"><arrival arrivalPoint="KATL"/><departure departurePoint="KBOS"/>` +
    `<flightIdentification aircraftIdentification="DAL1234"/><flightStatus fdpsFlightStatus="ACTIVE"/><gufi codeSpace="urn:uuid">g-1</gufi></flight>`;
  const f = lightFlight(chunk, null)!;
  assert.equal(f.callsign, "DAL1234");
  assert.equal(f.gufi, "g-1");
  assert.equal(f.departure, "KBOS");
  assert.equal(f.arrival, "KATL");
  assert.equal(f.messageType, "HZ");
  assert.equal(f.flightStatus, "ACTIVE");
  assert.equal(f.timestamp, Date.parse("2026-09-28T14:45:00Z"));
  assert.deepEqual(f.routePoints, []);
  assert.equal(lightFlight(`<flight source="HZ"/>`, null), null, "no identity -> nothing");
  assert.equal(lightFlight(chunk.replace("ACTIVE", "COMPLETED"), null)!.isCompleted, true);
});

// ── store ───────────────────────────────────────────────────────────────────

test("SwimPlanStore: track messages never erase the filed route; amendments are detected and reported", () => {
  const amended: string[] = [];
  const store = new SwimPlanStore({ onAmended: (_p, d) => amended.push(d) });
  const t0 = Date.parse("2026-09-28T14:03:00Z");
  for (const f of parseSfdpsMessages(FH)) store.upsert(f, t0);
  for (const f of parseSfdpsMessages(HZ)) store.upsert(f, t0 + 60_000);
  let p = store.lookup("DAL1234", t0 + 61_000)!;
  assert.equal(routePointsOf(p).length, 5, "HZ kept the route");
  assert.equal(amended.length, 0);
  for (const f of parseSfdpsMessages(AH)) store.upsert(f, t0 + 120_000);
  assert.equal(amended.length, 1);
  assert.match(amended[0], /route text changed/);
  assert.match(amended[0], /expanded route changed/);
  p = store.lookup("DAL1234", t0 + 121_000)!;
  assert.equal(p.amendments, 1);
  assert.equal(routePointsOf(p)[3].lat, 39.9);
  assert.equal(store.size, 1, "same GUFI = same entry");
  for (const f of parseSfdpsMessages(CANCELLED)) store.upsert(f, t0 + 180_000);
  assert.equal(store.lookup("DAL1234", t0 + 181_000), null, "cancellation drops the plan");
});

test("SwimPlanStore: COMPLETED status removes the plan (store holds active flights only)", () => {
  const store = new SwimPlanStore();
  for (const f of parseSfdpsMessages(FH)) store.upsert(f, 1000);
  assert.ok(store.lookup("DAL1234", 1001));
  const done = parseSfdpsMessages(FH.replace('fdpsFlightStatus="PROPOSED"', 'fdpsFlightStatus="COMPLETED"').replace('source="FH"', 'source="HZ"'));
  for (const f of done) store.upsert(f, 2000);
  assert.equal(store.lookup("DAL1234", 2001), null);
  assert.equal(store.size, 0);
});

test("SwimPlanStore: the converted route that follows a plan (HX) keeps the plan, its times, route and tail number", () => {
  const amended: string[] = [];
  const store = new SwimPlanStore({ onAmended: (_p, d) => amended.push(d) });
  const t0 = Date.parse("2026-09-28T14:02:11Z");
  for (const f of parseSfdpsMessages(FH.replace("<gufi codeSpace", '<aircraftDescription registration="N123DL"/><gufi codeSpace'))) store.upsert(f, t0);
  const before = store.lookup("DAL1234", t0 + 1)!;
  assert.equal(before.arrivalTime, Date.parse("2026-09-28T16:40:00Z"));
  // through the payload path the server runs, not only the parser
  assert.equal(handleSfdpsPayload(HX, store, t0 + 1000), 1);
  const p = store.lookup("DAL1234", t0 + 1001)!;
  assert.ok(p, "the plan is still on file");
  assert.equal(p.arrivalTime, before.arrivalTime);
  assert.equal(p.departureTime, before.departureTime);
  assert.equal(p.registration, "N123DL");
  assert.equal(p.cruiseAltFt, 35000);
  assert.deepEqual(routePointsOf(p), routePointsOf(before), "the filed route is kept, not replaced by the converted fixes");
  assert.equal(p.amendments, 0);
  assert.deepEqual(amended, [], "and it is not an amendment");
  assert.equal(store.plansFor("N123DL", t0 + 1001).length, 1);
});

test("SwimPlanStore: a flight whose updates stopped before landing (DROPPED) keeps its plan until 90 min past its ETA", () => {
  const store = new SwimPlanStore();
  const t0 = Date.parse("2026-09-28T14:02:11Z"), eta = Date.parse("2026-09-28T16:40:00Z"), min = 60_000;
  for (const f of parseSfdpsMessages(FH)) store.upsert(f, t0);
  handleSfdpsPayload(status("DROPPED", "RH", "2026-09-28T15:00:00Z"), store, eta - 100 * min);
  const p = store.lookup("DAL1234", eta - 99 * min)!;
  assert.equal(p.flightStatus, "DROPPED");
  assert.equal(p.arrivalTime, eta);
  assert.equal(store.plansFor("DAL1234", eta + 89 * min).length, 1);
  assert.equal(store.plansFor("DAL1234", eta + 91 * min).length, 0);
  assert.equal(store.lookup("DAL1234", eta + 91 * min), null);
  // no ETA on file: two hours after the last message
  assert.equal(droppedPlanOver({ flightStatus: "DROPPED", updatedAt: 0 }, 119 * min), false);
  assert.equal(droppedPlanOver({ flightStatus: "DROPPED", updatedAt: 0 }, 121 * min), true);
  assert.equal(droppedPlanOver({ flightStatus: "ACTIVE", updatedAt: 0, arrivalTime: 0 }, 999 * min), false, "only a dropped flight is over by its times");
});

test("SwimPlanStore: a departure message (DH) brings the actual departure and the new ETA", () => {
  const store = new SwimPlanStore();
  const t0 = Date.parse("2026-09-28T14:02:11Z");
  for (const f of parseSfdpsMessages(FH)) store.upsert(f, t0);
  const DH = `<ns5:MessageCollection ${NS}><message><flight source="DH" timestamp="2026-09-28T14:41:00Z">
    <arrival arrivalPoint="KATL"><runwayPositionAndTime><runwayTime><estimated time="2026-09-28T16:52:00Z"/></runwayTime></runwayPositionAndTime></arrival>
    <departure departurePoint="KBOS"><runwayPositionAndTime><runwayTime><actual time="2026-09-28T14:40:00Z"/></runwayTime></runwayPositionAndTime></departure>
    <flightIdentification aircraftIdentification="DAL1234"/><flightStatus fdpsFlightStatus="ACTIVE"/><gufi>5a8c6a52-2f2b-4d1e-9a4f-0f0b8b2f1c11</gufi>
  </flight></message></ns5:MessageCollection>`;
  const unplaced = routeShapeSamples().counters.noExpanded;
  handleSfdpsPayload(DH, store, t0 + 40 * 60_000);
  const p = store.lookup("DAL1234", t0 + 41 * 60_000)!;
  assert.equal(p.departureTime, Date.parse("2026-09-28T14:40:00Z"));
  assert.equal(p.arrivalTime, Date.parse("2026-09-28T16:52:00Z"));
  assert.equal(p.flightStatus, "ACTIVE");
  assert.equal(routePointsOf(p).length, 5, "the route is kept");
  assert.equal(routeShapeSamples().counters.noExpanded, unplaced, "a message with no route is not a route that failed to place");
});

test("SwimPlanStore: AH with no drawable change is still recorded honestly", () => {
  const amended: string[] = [];
  const store = new SwimPlanStore({ onAmended: (_p, d) => amended.push(d) });
  for (const f of parseSfdpsMessages(FH)) store.upsert(f, 1000);
  for (const f of parseSfdpsMessages(FH.replace('source="FH"', 'source="AH"'))) store.upsert(f, 2000);
  assert.deepEqual(amended, ["amendment message (no route, destination or cruise change detected)"]);
});

test("SwimPlanStore: TTL expiry, LRU cap, bare entries are not plans, no-GUFI keying", () => {
  const store = new SwimPlanStore({ ttlMs: 10_000, max: 2 });
  const base = parseSfdpsMessages(FH_TEXT_ONLY)[0];
  store.upsert({ ...base, gufi: null, callsign: "AAA1" }, 0);
  store.upsert({ ...base, gufi: null, callsign: "AAA1", cruiseAltFt: 39000 }, 1000);
  assert.equal(store.size, 1, "no-GUFI follow-up merges into the live callsign entry");
  assert.equal(store.lookup("AAA1", 1500)!.cruiseAltFt, 39000);
  store.upsert({ ...base, gufi: "g2", callsign: "BBB2" }, 2000);
  store.upsert({ ...base, gufi: "g3", callsign: "CCC3" }, 3000);
  assert.equal(store.size, 2, "capped");
  assert.equal(store.lookup("AAA1", 3000), null, "oldest evicted");
  assert.equal(store.lookup("CCC3", 20_000), null, "expired");
  const trackOnly = parseSfdpsMessages(HZ)[0];
  store.upsert({ ...trackOnly, gufi: "g4", callsign: "DDD4" }, 20_000);
  assert.equal(store.lookup("DDD4", 20_001), null, "an entry with no aerodromes is not a plan");
});

test("packRoute / routePointsOf: compact round trip, capped point count", () => {
  const pts = [{ lat: 42.363, lon: -71.0064, name: "KBOS" }, { lat: 40.9195, lon: -72.3166, altFt: 35000 }];
  const packed = packRoute(pts);
  assert.equal(packed.route.length, 6);
  const plan = { route: packed.route, routeNames: packed.routeNames } as StoredSwimPlan;
  assert.deepEqual(routePointsOf(plan), [{ lat: 42.363, lon: -71.0064, name: "KBOS" }, { lat: 40.9195, lon: -72.3166, altFt: 35000 }]);
  const many = Array.from({ length: SWIM_ROUTE_MAX_POINTS + 50 }, (_, i) => ({ lat: i / 100, lon: 0 }));
  assert.equal(packRoute(many).route.length, SWIM_ROUTE_MAX_POINTS * 3);
});

test("planDiff: destination / cruise changes are named", () => {
  const store = new SwimPlanStore();
  store.upsert(parseSfdpsMessages(FH)[0], 1);
  const a = store.lookup("DAL1234", 2)!;
  assert.equal(planDiff(a, { ...a }), null);
  assert.equal(planDiff(a, { ...a, arrival: "KCLT" }), "destination KATL→KCLT");
  assert.equal(planDiff(a, { ...a, cruiseAltFt: 37000 }), "cruise 35000→37000 ft");
});

// ── payload routing + counters ──────────────────────────────────────────────

test("handleSfdpsPayload: flights into the store, other services counted and ignored, per-type counters", () => {
  _resetSfdpsCountersForTests();
  const store = new SwimPlanStore();
  assert.equal(handleSfdpsPayload(FH, store, 1000), 1);
  assert.equal(handleSfdpsPayload(HZ, store, 2000), 1);
  assert.equal(handleSfdpsPayload(AIXM, store, 3000), 0);
  assert.equal(handleSfdpsPayload(STATUS, store, 3000), 0);
  assert.equal(handleSfdpsPayload(GENERAL, store, 3000), 0);
  assert.equal(handleSfdpsPayload("<<not xml", store, 3000), 0);
  const c = sfdpsCounters();
  assert.deepEqual(c.byService, { FLIGHT: 2, AIRSPACE_AIXM: 1, GENERAL_MESSAGE: 1, STATUS: 1, UNKNOWN: 1 });
  assert.deepEqual(c.flightByType, { FH: 1, HZ: 1 });
  assert.equal(c.fullParses, 1, "FH parsed fully");
  assert.equal(c.lightParses, 1, "HZ took the light path");
  const p = store.lookup("DAL1234", 3000)!;
  assert.equal(routePointsOf(p).length, 5);
  assert.equal(p.updatedAt, 2000, "HZ refreshed the TTL clock");
  assert.equal(sfdpsStatus(store).storeSize, 1);
});

test("handleSfdpsPayload: a flight first seen mid-air via a track message records its FILED aerodromes", () => {
  _resetSfdpsCountersForTests();
  const store = new SwimPlanStore();
  const hz = `<ns5:MessageCollection ${NS}><message><flight source="HZ" timestamp="2026-09-28T14:45:00Z">` +
    `<arrival arrivalPoint="KSEA"/><departure departurePoint="KJFK"/>` +
    `<flightIdentification aircraftIdentification="JBU263"/><gufi>g-jbu</gufi></flight></message></ns5:MessageCollection>`;
  handleSfdpsPayload(hz, store, 5000);
  const p = store.lookup("JBU263", 5001)!;
  assert.equal(p.departure, "KJFK");
  assert.equal(p.arrival, "KSEA");
  assert.equal(p.route.length, 0, "no route invented");
});

test("startSfdps: zero cost without env; routes consumer payloads through the SFDPS handler", async () => {
  _resetSwimConnectorForTests();
  _resetSfdpsCountersForTests();
  let imported = 0;
  const h = await startSfdps(new SwimPlanStore(), { env: {} as NodeJS.ProcessEnv, importer: async () => { imported++; return {}; } });
  assert.equal(imported, 0);
  assert.equal(h.status().configured, false);
  assert.equal(sfdpsStatus().configured, false);
});

// ── route-shape sampler: gate-1 instrument for the empty-routePoints bug ────
const UNPLACED = (id: string) => `<m:MessageCollection xmlns:m="urn:x"><message><flight source="FH" timestamp="2026-09-29T12:00:00Z">
  <flightIdentification aircraftIdentification="${id}"/>
  <agreed><route nasRouteText="KBOS..HTO..KATL"><expandedRoute>
    <routePoint><nasFix fixName="QZQZR" lat="40N" lon="073W"/></routePoint>
    <routePoint><nasFix fixName="QZQZS"/></routePoint>
  </expandedRoute></route></agreed></flight></message></m:MessageCollection>`;

test("route-shape sampler: unplaced route is recorded as SHAPE only (no real values), deduped with a count", () => {
  _resetSfdpsCountersForTests();
  parseSfdpsMessages(UNPLACED("DAL123"));
  parseSfdpsMessages(UNPLACED("UAL456"));
  const r = routeShapeSamples();
  assert.equal(r.counters.expandedNoPoints, 2);
  assert.equal(r.counters.placed, 0);
  assert.equal(r.samples.length, 1, "identical shapes dedupe");
  assert.equal(r.samples[0].count, 2);
  assert.equal(r.samples[0].where, "expandedRoute");
  assert.match(r.samples[0].shape, /routePoint\(nasFix\[fixName=AA\+,lat=99A,lon=99\+A\]/);
  assert.doesNotMatch(r.samples[0].shape, /QZQZR|QZQZS|KBOS|40N|073W|DAL123/, "no real values leak");
});

test("route-shape sampler: placed routes only bump the counter; missing expandedRoute is labelled", () => {
  _resetSfdpsCountersForTests();
  const placed = `<message><flight source="FH"><flightIdentification aircraftIdentification="DAL1"/>
    <agreed><route><expandedRoute><routePoint><pos>40.1 -70.2</pos></routePoint></expandedRoute></route></agreed></flight></message>`;
  parseSfdpsMessages(placed);
  parseSfdpsMessages(`<message><flight source="FH"><flightIdentification aircraftIdentification="DAL2"/><agreed><route nasRouteText="A B"/></agreed></flight></message>`);
  const r = routeShapeSamples();
  assert.equal(r.counters.placed, 1);
  assert.equal(r.counters.noExpanded, 1);
  assert.equal(r.samples.length, 1);
  assert.equal(r.samples[0].where, "route(no expandedRoute)");
});

test("route-shape sampler: bounded samples and depth", () => {
  _resetSfdpsCountersForTests();
  for (let i = 0; i < 20; i++) parseSfdpsMessages(`<message><flight source="FH"><flightIdentification aircraftIdentification="AAL${i}"/><agreed><route><expandedRoute><p${i}/></expandedRoute></route></agreed></flight></message>`);
  assert.ok(routeShapeSamples().samples.length <= 6);
  const deep = parseXmlLite("<a><b><c><d><e><f><g><h><i><j><k>x</k></j></i></h></g></f></e></d></c></b></a>")!;
  assert.ok(!xmlShape(deep).includes("k{"), "depth-capped");
});

// ── NASR gazetteer: fix NAMES resolve to positions (live SFDPS carries no coords) ──
const NAME_ONLY = (pts: string) => `<message><flight source="FH"><flightIdentification aircraftIdentification="DAL9"/>
  <agreed><route nasRouteText="X"><expandedRoute>${pts}</expandedRoute></route></agreed></flight></message>`;

test("fix-name-only routePoints are placed from the FAA NASR gazetteer; unknown names and offset points are not", () => {
  _resetSfdpsCountersForTests();
  const [f] = parseSfdpsMessages(NAME_ONLY(`
    <routePoint><point fix="HTO"/></routePoint>
    <routePoint><point fix="QZQZQ"/></routePoint>
    <routePoint><point fix="OOD"><distance uom="NM">12.5</distance><radial uom="DEG">270.0</radial></point></routePoint>
    <routePoint><point fix="bos"/></routePoint>`));
  assert.deepEqual(f.routePoints.map((p) => p.name), ["HTO", "bos"], "unknown + place-bearing-distance offset are not placed");
  assert.deepEqual({ lat: f.routePoints[0].lat, lon: f.routePoints[0].lon }, { lat: 40.919, lon: -72.3167 });
  assert.ok(Math.abs(f.routePoints[1].lat - 42.357) < 0.01, "navaid ident resolves, case-insensitive");
  assert.equal(routeShapeSamples().counters.placed, 1);
});

test("explicit coordinates win over the gazetteer", () => {
  const [f] = parseSfdpsMessages(NAME_ONLY(`<routePoint><point fix="HTO" lat="1.5" lon="2.5"/></routePoint>`));
  assert.deepEqual({ lat: f.routePoints[0].lat, lon: f.routePoints[0].lon }, { lat: 1.5, lon: 2.5 });
});

// ── memory-leak repair 2026-09-30: stored plans must not pin their payloads ──
// V8 keeps a whole parent string alive behind any ≥13-char slice of it; the
// store used to hold regex-captured gufi/routeText/key strings, so every live
// plan pinned its latest SFDPS payload (live heap climbed with the store).
test("detachString: same value, and null/empty pass through", () => {
  const big = "x".repeat(1000) + "5a8c6a52-2f2b-4d1e-9a4f-0f0b8b2f1c11";
  assert.equal(detachString(big.slice(1000)), "5a8c6a52-2f2b-4d1e-9a4f-0f0b8b2f1c11");
  assert.equal(detachString(null), null);
  assert.equal(detachString(""), "");
});

test("SwimPlanStore does not retain the SFDPS payloads its plans were parsed from", async () => {
  const v8 = await import("node:v8");
  const vm = await import("node:vm");
  v8.setFlagsFromString("--expose-gc");
  const gc = vm.runInNewContext("gc") as () => void;
  _resetSfdpsCountersForTests();
  const store = new SwimPlanStore();
  const at = Date.parse("2026-09-28T14:45:00Z");
  const N = 120, PAD = 200_000; // 120 payloads × ~200 KB ≈ 23 MB if pinned
  const payloadFor = (i: number, src: string) => `<ns5:MessageCollection ${NS}><!-- ${"x".repeat(PAD)}${i}${src} -->` +
    `<message><flight source="${src}" timestamp="2026-09-28T14:45:00Z">` +
    `<flightIdentification aircraftIdentification="DAL${i}"/><gufi>5a8c6a52-2f2b-4d1e-9a4f-${String(i).padStart(12, "0")}</gufi>` +
    `<departure departurePoint="KBOS"/><arrival arrivalPoint="KATL"/>` +
    (src === "FH" ? `<agreed><route nasRouteText="KBOS.SSOXS5.SSOXS..SEY..HTO.J150.OOD..BROSS..KATL"/></agreed>` : "") +
    `</flight></message></ns5:MessageCollection>`;
  gc();
  const before = process.memoryUsage().heapUsed;
  // light path (TH track message) AND full path (FH plan with route text)
  for (let i = 0; i < N; i++) handleSfdpsPayload(payloadFor(i, i % 2 ? "TH" : "FH"), store, at);
  gc();
  const grownMB = (process.memoryUsage().heapUsed - before) / 1048576;
  assert.equal(store.size, N);
  assert.ok(store.lookup("DAL0", at)?.routeText?.startsWith("KBOS.SSOXS5"), "plan content intact");
  // pinned payloads would be ~23 MB; the plans themselves are a few KB
  assert.ok(grownMB < 6, `store retained ${grownMB.toFixed(1)} MB for ${N} plans — payload strings are being pinned`);
});

// ── plan history survives a restart (first-seen no longer censored at uptime) ──

test("SwimPlanStore: seedHistory restores firstSeen/amendments across a restart; rows are consumed once", () => {
  const a = new SwimPlanStore();
  const t0 = Date.parse("2026-10-15T10:00:00Z");
  for (const f of parseSfdpsMessages(FH)) a.upsert(f, t0);
  for (const f of parseSfdpsMessages(AH)) a.upsert(f, t0 + 120_000);
  const rows = JSON.parse(JSON.stringify(a.exportHistory())); // the snapshot round trip
  assert.equal(rows.length, 1);

  const b = new SwimPlanStore(); // the new container
  const t1 = t0 + 3600_000;
  assert.equal(b.seedHistory(rows, t1), 1);
  for (const f of parseSfdpsMessages(FH)) b.upsert(f, t1);
  const p = b.lookup("DAL1234", t1 + 1)!;
  assert.equal(p.firstSeen, t0, "age is measured from the first container's sighting, not the boot");
  assert.equal(p.amendments, 1);
  assert.equal(b.seedSize, 0, "seed consumed");
  assert.ok(p.updatedAt === t1);
});

test("SwimPlanStore: seedHistory drops stale, malformed and impossible rows; unseeded plans stay now-stamped", () => {
  const s = new SwimPlanStore();
  const now = 10 * 3600_000;
  const rows = [
    ["gufi:ok", now - 3600_000, 2, now - 60_000],
    ["gufi:stale", 1, 0, now - 7 * 3600_000],           // past the 6h TTL
    ["gufi:future", now, 0, now + 3600_000],             // updatedAt in the future
    ["gufi:inverted", now, 0, now - 1000],               // firstSeen after updatedAt
    ["gufi:neg", now - 5000, -1, now - 1000],
    ["gufi:nan", NaN, 0, now - 1000],
    [42, 1, 1, 1], "junk", null,
  ];
  assert.equal(s.seedHistory(rows, now), 1);
  assert.equal(s.seedHistory("not-an-array", now), 0);
  const f = parseSfdpsMessages(FH)[0];
  s.upsert(f, now);
  assert.equal(s.lookup("DAL1234", now)!.firstSeen, now, "no matching seed row -> first-seen is now");
});

test("arrival ETA (2026-12-04): parsed from <arrival> runwayTime, kept through messages that carry none", () => {
  const [f] = parseSfdpsMessages(FH);
  assert.equal(f.arrivalTime, Date.parse("2026-09-28T16:40:00Z"));
  assert.equal(f.arrivalTimeActual, false);
  assert.equal(f.departureTime, Date.parse("2026-09-28T14:30:00Z"), "the departure time is not mistaken for the arrival");
  const store = new SwimPlanStore();
  const now = Date.parse("2026-09-28T14:00:00Z");
  store.upsert(f, now);
  store.upsert({ ...f, arrivalTime: null, arrivalTimeActual: undefined, routePoints: [] }, now + 60_000);
  const p = store.lookup("DAL1234", now + 60_000);
  assert.equal(p?.arrivalTime, Date.parse("2026-09-28T16:40:00Z"));
  assert.equal(p?.arrivalTimeActual, false);
});

// ── the ETA follows the departure (2026-12-28: AAL2486 held an ETA 18 min after leaving CLT for STL) ──
const T = (hhmm: string) => Date.parse(`2026-12-28T${hhmm}:00Z`);
const times = (o: Partial<SwimFlightMessage>): SwimFlightMessage => ({
  gufi: "g-eta", callsign: "AAL2486", departure: "KCLT", arrival: "KSTL", cruiseAltFt: null, routeText: null, routePoints: [],
  messageType: "FH", isAmendment: false, isCancellation: false, isCompleted: false, timestamp: null, departureTime: null, position: null,
  flightStatus: "ACTIVE", ...o,
});

test("SwimPlanStore: a departure that moves without a new ETA takes the old ETA along; a new ETA is taken as sent", () => {
  const store = new SwimPlanStore();
  store.upsert(times({ departureTime: T("14:40"), arrivalTime: T("16:13") }), T("14:00"));
  store.upsert(times({ departureTime: T("15:35"), departureTimeActual: true }), T("15:36"));
  let p = store.lookup("AAL2486", T("15:37"))!;
  assert.equal(p.departureTime, T("15:35"));
  assert.equal(p.arrivalTime, T("17:08"), "an hour and 33 minutes after leaving, as first filed");
  // no departure in the message: nothing moves
  store.upsert(times({}), T("15:40"));
  assert.equal(store.lookup("AAL2486", T("15:41"))!.arrivalTime, T("17:08"));
  // both in the message: as sent
  store.upsert(times({ departureTime: T("15:35"), departureTimeActual: true, arrivalTime: T("17:02") }), T("15:50"));
  p = store.lookup("AAL2486", T("15:51"))!;
  assert.equal(p.arrivalTime, T("17:02"));
  // a reported departure is final: a later estimate moves neither time
  store.upsert(times({ departureTime: T("15:55") }), T("15:56"));
  p = store.lookup("AAL2486", T("15:57"))!;
  assert.deepEqual([p.departureTime, p.departureTimeActual, p.arrivalTime], [T("15:35"), true, T("17:02")]);
  // a reported landing never moves
  store.upsert(times({ arrivalTime: T("17:05"), arrivalTimeActual: true }), T("17:06"));
  store.upsert(times({ departureTime: T("15:34"), departureTimeActual: true }), T("17:07"));
  assert.equal(store.lookup("AAL2486", T("17:08"))!.arrivalTime, T("17:05"));
});

test("SwimPlanStore: an ETA the flight could not make is not kept, whatever sent it", () => {
  assert.equal(etaPossible("KCLT", "KSTL", T("15:55"), T("16:13")), false, "500 nm in 18 minutes");
  assert.equal(etaPossible("KCLT", "KSTL", T("15:35"), T("17:06")), true);
  assert.equal(etaPossible("KJFK", "KLAX", T("12:00"), T("17:00")), true);
  assert.equal(etaPossible("KCLT", "KCLT", T("12:00"), T("12:30")), true, "a local flight");
  assert.equal(etaPossible("ZZZZ", "KSTL", T("12:00"), T("12:01")), true, "an airport we cannot place: not judged by distance");
  assert.equal(etaPossible(null, null, T("12:00"), T("11:59")), false, "but never before it leaves");
  const store = new SwimPlanStore();
  const n = etaCounters.impossibleDropped;
  store.upsert(times({ departureTime: T("15:55"), arrivalTime: T("16:13") }), T("15:42"));
  const p = store.lookup("AAL2486", T("16:16"))!;
  assert.equal(p.arrivalTime, undefined);
  assert.equal(p.departureTime, T("15:55"), "the plan and its departure stay");
  assert.equal(etaCounters.impossibleDropped, n + 1);
});

test("SwimPlanStore: a late departure that still carries the first ETA gets the filed flight time instead of none", () => {
  const store = new SwimPlanStore(), n = { ...etaCounters };
  store.upsert(times({ departureTime: T("14:40"), arrivalTime: T("16:13") }), T("14:00"));
  // it left at 15:55 and the message repeats 16:13: 500 nm in 18 minutes
  store.upsert(times({ departureTime: T("15:55"), departureTimeActual: true, arrivalTime: T("16:13") }), T("15:56"));
  assert.equal(store.lookup("AAL2486", T("15:57"))!.arrivalTime, T("17:28"), "an hour and 33 minutes after leaving, as first filed");
  assert.deepEqual([etaCounters.impossibleReplaced - n.impossibleReplaced, etaCounters.impossibleDropped - n.impossibleDropped, etaCounters.sameWithLaterDeparture - n.sameWithLaterDeparture], [1, 0, 1]);
  // the old ETA once more: the good one stays
  store.upsert(times({ arrivalTime: T("16:13") }), T("16:05"));
  assert.equal(store.lookup("AAL2486", T("16:06"))!.arrivalTime, T("17:28"));
  // a real one replaces it as sent
  store.upsert(times({ arrivalTime: T("17:12") }), T("16:10"));
  assert.equal(store.lookup("AAL2486", T("16:11"))!.arrivalTime, T("17:12"));
});

test("SwimPlanStore: the filed flight time is not borrowed from another destination", () => {
  const store = new SwimPlanStore();
  store.upsert(times({ departureTime: T("14:40"), arrivalTime: T("16:13") }), T("14:00"));
  store.upsert(times({ arrival: "KLAX", departureTime: T("15:55"), departureTimeActual: true, arrivalTime: T("16:13") }), T("15:56"));
  assert.equal(store.lookup("AAL2486", T("15:57"))!.arrivalTime, undefined);
});

test("SwimPlanStore: an actual departure is read from the message and survives a restart", () => {
  const xml = FH.replace(/<estimated time="2026-09-28T14:\d\d:00Z"\/>/, '<actual time="2026-09-28T14:35:00Z"/>');
  assert.notEqual(xml, FH);
  const [m] = parseSfdpsMessages(xml);
  assert.equal(m.departureTimeActual, true);
  assert.equal(parseSfdpsMessages(FH)[0].departureTimeActual, undefined);
  const a = new SwimPlanStore(), b = new SwimPlanStore();
  a.upsert(m, 1000);
  assert.equal(b.restorePlans(JSON.parse(JSON.stringify(a.exportPlans())), 2000), 1);
  assert.equal(b.lookup("DAL1234", 2001)!.departureTimeActual, true);
});
