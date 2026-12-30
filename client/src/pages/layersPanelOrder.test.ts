// Source-text pins for the layers panel's ORDER (GridVision Workstream C
// item 2, 2026-12-06; owner: "the panel top is a stack of page launchers …
// and you scroll past all of them to reach the actual map layers. Flip it").
//
// What is pinned here:
//  · the layer groups render first, Live tracking then Base;
//  · every page launcher the panel had before the move still exists, with the
//    same harness hook, the same hash route and the same opener, exactly once;
//  · every one of them sits inside the ONE "Dashboards & data" group, which is
//    the last thing in the panel and is collapsed on a fresh visit;
//  · the number on the group's head is the number of launchers in it;
//  · the launchers are 44px touch targets, and the unit switch has not moved
//    (it goes to the settings popover in a later change).
// What the browser has to prove (reachable by keyboard and touch, nothing
// covered, nothing off-page, at 390 / S24 / 768 / 1440) is the harness's
// `panelorder` battery in scripts/visual_check.mjs.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";

const here = path.dirname(new URL(import.meta.url).pathname);
const read = (rel: string) => readFileSync(path.resolve(here, rel), "utf8");
const datamap = read("./datamap.tsx");
const css = read("../index.css");

/** Every launcher the layers panel carried on main before the move
 *  (v1.0.1599, 584fd29): [harness hook, hash route, opener, first words of
 *  its label]. A launcher may be ADDED to this list; none may leave it. */
const LAUNCHERS: ReadonlyArray<readonly [string, string, string, string]> = [
  ["data-vt-streams-launch", "#/data/streams", "setStreamsOpen", "Streams inventory"],
  ["data-vt-quality-launch", "#/data/quality", "setQualityOpen", "Data quality"],
  ["data-vt-validated-signals-launch", "#/data/validated-signals", "setValidatedSignalsOpen", "Signals"],
  ["data-vt-signals-launch", "#/data/signals", "setSignalsOpen", "Signal strength"],
  ["data-vt-pipelinehealth-launch", "#/data/pipeline-health", "setPipelineHealthOpen", "Pipeline health"],
  ["data-vt-gridstress-launch", "#/data/grid-stress", "setGridStressOpen", "Grid stress (TX)"],
  ["data-vt-cropcond-launch", "#/data/crop-conditions", "setCropCondOpen", "Crop conditions"],
  ["data-vt-drought-launch", "#/data/drought", "setDroughtOpen", "Drought severity"],
  ["data-vt-firesfacilities-launch", "#/data/fires-near-facilities", "setFiresFacilitiesOpen", "Facilities near active fires"],
  ["data-vt-plantsalerts-launch", "#/data/plants-under-alerts", "setPlantsAlertsOpen", "Power plants under weather warnings"],
  ["data-vt-airquality-launch", "#/data/air-quality", "setAirQualityOpen", "Air quality at strategic sites"],
  ["data-vt-portimports-launch", "#/data/imports", "setPortImportsOpen", "US port imports"],
  ["data-vt-railtraffic-launch", "#/data/rail-traffic", "setRailTrafficOpen", "Rail carloads"],
  ["data-vt-facilityevents-launch", "#/data/facility-events", "setFacilityEventsOpen", "Media events near facilities"],
  ["data-vt-appstore-launch", "#/data/appstore-rankings", "setAppStoreOpen", "App Store rankings"],
  ["data-vt-githubactivity-launch", "#/data/github-activity", "setGithubActivityOpen", "GitHub engineering momentum"],
  ["data-vt-vixterm-launch", "#/data/vix-term-structure", "setVixTermOpen", "Volatility term structure"],
  ["data-vt-jodioil-launch", "#/data/jodi-oil-stocks", "setJodiOilOpen", "World oil closing-stock levels"],
  ["data-vt-dtccswaps-launch", "#/data/dtcc-swaps", "setDtccSwapsOpen", "Equity swap dissemination"],
  ["data-vt-xbrlfundamentals-launch", "#/data/xbrl-fundamentals", "setXbrlFundamentalsOpen", "Company fundamentals (SEC filings)"],
  ["data-vt-fmcsaoos-launch", "#/data/fmcsa-oos", "setFmcsaOosOpen", "Out-of-service orders (FMCSA)"],
  ["data-vt-eumacro-launch", "#/data/eu-macro", "setEuMacroOpen", "European macro cluster"],
  ["data-vt-eupower-launch", "#/data/eu-power", "setEuPowerOpen", "EU power markets (ENTSO-E)"],
  ["data-vt-filings13f-launch", "#/data/filings13f", "setFilings13fOpen", "Institutional holdings (13F)"],
  ["data-vt-fredmacro-launch", "#/data/fred-macro", "setFredMacroOpen", "US macro cluster (FRED)"],
  ["data-vt-shortinterest-launch", "#/data/short-interest", "setShortInterestOpen", "Short interest &amp; threshold list (FINRA)"],
  ["data-vt-uncomtrade-launch", "#/data/un-comtrade", "setUnComtradeOpen", "USA bilateral goods trade (UN Comtrade)"],
];

const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const at = (needle: string | RegExp, from = 0): number => {
  if (typeof needle === "string") return datamap.indexOf(needle, from);
  const m = needle.exec(datamap.slice(from));
  return m ? from + m.index : -1;
};

// the panel, from its opening tag to the floating Legend that follows it
const panelStart = at('<div className="vt-layer-panel om-sb" role="region" aria-label="Map layers">');
const panelEnd = at("{/* FLOATING LEGEND", panelStart);
// the "Dashboards & data" group and the list inside it
const groupStart = at('<div className="vt-layer-group" data-vt-dashboards>', panelStart);
const listStart = at('<div className="vt-dash-list" id="vt-dashboards-list"', groupStart);
// the list's own closing tags: `</div>` then the `)}` of `{dashOpen && (`
const listEnd = at(/\n {16}<\/div>\n {14}\)\}\n {12}<\/div>\n/, listStart);
const groupsRender = at("{PANEL_GROUPS.flatMap((g) => {", panelStart);

test("the panel, its layer groups and the Dashboards group are all found, in that order", () => {
  assert.ok(panelStart > 0 && panelEnd > panelStart, "the layers panel block is present");
  assert.ok(groupsRender > panelStart && groupsRender < panelEnd, "the layer groups render inside the panel");
  assert.ok(groupStart > groupsRender, "the Dashboards group comes after the layer groups");
  assert.ok(listStart > groupStart && listEnd > listStart && listEnd < panelEnd, "the launcher list sits inside the group, inside the panel");
});

test("the layer groups start with Live tracking, then Base", () => {
  const decl = /const PANEL_GROUPS = \[\n([\s\S]*?)\n\] as const;/.exec(datamap);
  assert.ok(decl, "PANEL_GROUPS declared");
  const ids = Array.from(decl![1].matchAll(/\{ id: "([a-z_]+)", label: "([^"]+)" \}/g)).map((m) => [m[1], m[2]]);
  assert.deepEqual(ids.slice(0, 2), [["live", "Live tracking"], ["base", "Base"]]);
  // the rest of the groups are the ones the panel had, none dropped but "filings" and "graph": their rows drew
  // nothing on the map, and their pages open from the Data menu (Mike, 2026-12-29; lib/filingsPages.test.ts)
  assert.deepEqual(ids.map((g) => g[0]).sort(), ["base", "cameras", "environmental", "facilities", "grid", "grid_as",
    "grid_ca", "grid_eu", "grid_sa", "hazards", "live", "signals"]);
  // and both leading groups still open on a fresh visit
  assert.match(datamap, /const OPEN_GROUPS_BY_DEFAULT = new Set\(\["base", "live"\]\);/);
});

test("nothing but notes stands between the panel head and the layer groups; the unit switch is behind the head's gear", () => {
  const top = datamap.slice(panelStart, groupsRender);
  assert.doesNotMatch(top, /vt-streams-launch"/, "no page launcher above the layer groups");
  assert.doesNotMatch(top, /window\.location\.hash = "#\/data\//, "no page route opens from above the layer groups");
  // 2026-12-16: Units moved to the settings popover, as this test said it would (was: the unit switch stays
  // here). Stronger pair: no settings row is left above the groups, AND the switch is still in the page, in the
  // rows the popover renders, behind a gear that IS in the panel's head.
  assert.doesNotMatch(top, /vt-units-toggle|time-display-toggle|vt-credits-link/, "a settings row above the layer groups");
  assert.match(top, /<MapSettingsButton open=\{settingsOpen\} onOpenChange=\{setSettingsOpen\} btnRef=\{settingsBtnRef\} \/>/, "the gear is in the panel's head");
  const settings = datamap.slice(at("const renderMapSettings = () => {", 0), at("const renderOnNow = () => {", 0));
  assert.match(settings, /<div className="vt-units-toggle" role="group" aria-label="Unit system">/);
});

test("every launcher the panel had still exists, exactly once, with its hook, route and opener", () => {
  for (const [hook, hash, opener, label] of LAUNCHERS) {
    const re = new RegExp(
      `<button type="button" className="vt-streams-launch" ${esc(hook)}\\s+` +
      `onClick=\\{\\(\\) => \\{ window\\.location\\.hash = "${esc(hash)}"; ${esc(opener)}\\(true\\); \\}\\}>\\s*` +
      `<[A-Za-z0-9]+ size=\\{13\\} /> ${esc(label)}`, "g");
    const hits = Array.from(datamap.matchAll(re));
    assert.equal(hits.length, 1, `${hook} (${hash}) is present exactly once, unchanged`);
    const pos = hits[0].index!;
    assert.ok(pos > listStart && pos < listEnd, `${hook} is inside the Dashboards & data list`);
  }
  assert.equal(new Set(LAUNCHERS.map((l) => l[0])).size, LAUNCHERS.length, "the pinned list has no duplicate hook");
  assert.equal(new Set(LAUNCHERS.map((l) => l[1])).size, LAUNCHERS.length, "the pinned list has no duplicate route");
});

test("the Dashboards group holds every launcher button in the file and nothing sits after it", () => {
  const all = Array.from(datamap.matchAll(/<button type="button" className="vt-streams-launch"/g)).map((m) => m.index!);
  assert.ok(all.length >= LAUNCHERS.length, "at least the launchers the panel had before");
  for (const pos of all) assert.ok(pos > listStart && pos < listEnd, "a launcher button outside the Dashboards & data list");
  // the count on the group's head is the number of launchers in the list
  const n = /const DASHBOARD_PAGE_COUNT = (\d+);/.exec(datamap);
  assert.ok(n, "DASHBOARD_PAGE_COUNT declared");
  assert.equal(Number(n![1]), all.length, "the head's page count matches the launchers in the list");
  assert.match(datamap.slice(groupStart, listStart), /data-vt-dashboards-count>\{DASHBOARD_PAGE_COUNT\} pages</);
  // last in the panel: after the group closes, only the panel's own closing tags remain
  const after = datamap.slice(listEnd, panelEnd).replace(/\s+/g, " ").trim();
  assert.equal(after, "</div> )} </div> </div> )} </div>", "the Dashboards group is the last block of the panel");
  // and it comes after every other group the panel renders
  for (const marker of ["{PANEL_GROUPS.flatMap((g) => {", '<div className="vt-layer-group" data-vt-celestial>', 'renderPanelGroup("_more", "More", orphans)']) {
    const p = at(marker, panelStart);
    assert.ok(p > panelStart && p < groupStart, `"${marker.slice(0, 40)}" renders above the Dashboards group`);
  }
});

test("the group is one real button, closed on a fresh visit, and labels what it opens", () => {
  assert.match(datamap, /const \[dashOpen, setDashOpen\] = useState\(false\);/, "collapsed on every visit");
  const head = datamap.slice(groupStart, listStart);
  assert.match(head, /<button className="vt-layer-group-head" aria-expanded=\{dashOpen\}\s+aria-controls="vt-dashboards-list" data-vt-dashboards-head\s+onClick=\{\(\) => setDashOpen\(\(v\) => !v\)\}>/);
  assert.match(head, /<span>Dashboards &amp; data<\/span>/);
  assert.match(head, /\{dashOpen && \(/, "the launchers are not in the page at all while the group is closed");
  assert.match(datamap.slice(listStart, listStart + 200), /role="group"\s+aria-label="Dashboards and data pages"/);
});

test("the launchers are 44px targets inside the group and keep the panel's group head", () => {
  assert.match(css, /\.vt-dash-list \.vt-streams-launch \{[^}]*min-height: 44px;[^}]*\}/);
  assert.match(css, /\.vt-dash-list \.vt-streams-launch \{[^}]*text-align: left;[^}]*\}/, "a wrapped label lines up with the others");
  assert.match(css, /\.vt-dash-list \{[^}]*padding: 2px 10px 10px;[^}]*\}/, "inset like the layer rows, not edge to edge");
  assert.match(css, /\.vt-streams-launch:focus-visible \{[^}]*outline: 2px solid var\(--accent\);/, "keyboard focus is visible");
  assert.match(css, /\.vt-layer-group-head \{[^}]*min-height: 44px;/, "the group head it reuses is a 44px target");
  // one more block at the panel bottom pushed the last layer row's switch under the
  // round nav button at 768 with the analyst pane open: its footprint is scroll room there too
  assert.match(css.replace(/\s+/g, " "), /@media \(min-width: 640px\) and \(max-width: 1279px\) \{ \.vt-map-page\[data-vt-analyst-open="true"\] \.vt-layer-panel \{ padding-bottom: 152px; scroll-padding-bottom: 152px; \} \}/);
});
