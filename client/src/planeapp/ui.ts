import type { AdaptedAircraft } from "@/lib/air/globalFeed";
import { typeInfo, countryFromIcao24 } from "@/lib/air/planeIdentity";
import { decidePlaneFind, fetchPlaneFind, filedPlanSentence, type PlaneFindAnswer } from "@/lib/air/planeFind";
import { airportCode, type PlanAirport } from "@/lib/air/flightPlan";
import { backSteps, type Steps } from "./back";
import { ApiError, list, record, type Fetcher, type Saver } from "./api";
import { mercOf, type MapView } from "./map";
import type { Box } from "./details";
import { airportName, filedEnds, findAirports, shortCode, type AirportRow } from "./airports";
import { CREDITS, CREDIT_LINE, PUBLIC } from "./credits";
import { esc, ic, ICON, picture } from "./parts";
import { SCREENS, clock, modelName, startScreens } from "./screens";
import { Plane, type PlaneSeed, type Trip, type TripPort } from "./plane";
import type { FleetLink, FleetOut } from "./fleet";
import { cleanQuery } from "./fleetCore";
import { AIR_3D_MIN_ZOOM } from "@/lib/air/airLayer";
import { tripTime, type MyPlane } from "./myFleet";
import {
  KT_PER_MS, ago, ahead, departedAt, duration, feet, knots, nm, placeClock, placeClockDay, profilePaths, progress, readingAt, trackNotes,
  type Flight, type TrackNote, bow, noRoute } from "./data";

type Snap = "peek" | "half" | "full";
/** the card as it opens: one line with its name, where it goes and when it lands */
const STRIP = 58;
/** the card pulled up: down to its two buttons */
const HALF = 366;
/** from this width on, a computer or a tablet: a panel at the side, and the map beside it at its full height */
const PANEL_FROM = 700;
/** the bar with Map, Fleet and Schedule */
const BAR = 64;
const JET = `<svg viewBox="0 0 64 64" fill="currentColor" aria-hidden="true"><path d="M32 5c3 4 3.5 9 3.5 19L58 39v5l-22.500-7-1 14 8.500 6v3l-11-3-11 3v-3l8.500-6-1-14L6 44v-5l22.500-15C28.500 14 29 9 32 5z"/></svg>`;
const SHELL = `
<div id="map"></div><div id="notes"></div>
<button id="toApp" hidden>${ic(ICON.back, 18)}<span>Flight Department</span></button>
<button id="find" class="glass">${ic(ICON.search)}<span>Tail number, flight or airport</span></button>
<div id="count" class="glass" role="status">Loading planes</div>
<button id="close" class="glass sq" aria-label="Back to the map" hidden>${ic(ICON.back)}</button>
<button id="star" class="glass sq" aria-label="Save to your fleet" aria-pressed="false" hidden>${ic(ICON.star)}</button>
<div id="tools">
  <button id="layers" class="glass sq" aria-expanded="false" aria-label="Map layers">${ic(ICON.layers)}</button>
  <button id="north" class="glass sq" aria-label="Face north">${ic(ICON.compass)}</button>
  <button id="tilt" class="glass sq" aria-pressed="false" aria-label="Switch between 2D and 3D">${ic(ICON.cube)}</button>
  <button id="here" class="glass sq" aria-pressed="false" aria-label="Stay with the plane" hidden>${ic(ICON.aim)}</button>
</div>
<div id="layerBox" class="box" role="group" aria-label="Map layers" hidden>
  <button id="details" role="switch" aria-checked="true"><span>States, places and airports</span><i></i></button>
  <button id="tz" role="switch" aria-checked="false"><span>Time zone lines</span><i></i></button>
</div>
<button id="info" aria-label="Whose map and data this is" aria-expanded="false">${ic(ICON.info, 20)}<span>${CREDIT_LINE}</span></button>
<div id="credits" class="box" hidden><h2>Map and data</h2>${CREDITS.map((c) => `<p>${c.what}<a href="${c.url}" target="_blank" rel="noopener">${c.who}</a></p>`).join("")}<p>${PUBLIC}</p></div>
${SCREENS}
<div id="sheet" class="sheet" aria-label="Plane">
  <div id="head"><div class="name"><div><div id="title" class="num"></div><div id="sub"><span id="kind"></span><span id="sig"></span></div><div id="strip"><span id="stripR"></span><span id="stripN" class="num"></span></div></div><div id="pic"></div></div>
    <div class="stats"><div><span>Altitude</span><b id="alt" class="num"></b></div><div><span>Speed</span><b id="spd" class="num"></b></div><div><span id="etaL">Lands in</span><b id="eta" class="num"></b></div></div>
  </div>
  <div id="body">
    <section id="route"><div class="ends"><div><b id="oC"></b><span id="oN"></span><span id="oT"></span></div><div><b id="dC"></b><span id="dN"></span><span id="dT"></span></div></div>
      <div class="bar"><i></i><u></u>${JET}</div></section>
    <div class="acts"><button id="whole" class="main">${ic(ICON.route, 20)}<span>Whole flight</span></button><button id="follow" aria-pressed="false">${ic(ICON.eye, 20)}<span>Follow</span></button></div>
    <div class="why" id="why"></div>
    <section><h2 id="chartH">Altitude</h2><div id="read"><span id="readT" class="num"></span><button id="toLive" hidden>Back to now</button></div>
      <div id="chart"><svg viewBox="0 0 320 92" preserveAspectRatio="none"><defs><linearGradient id="g" gradientUnits="userSpaceOnUse" x1="0" y1="92" x2="0" y2="0"><stop offset="0" stop-color="#38d1c1"/><stop offset=".5" stop-color="#4da3ff"/><stop offset="1" stop-color="#a06bff"/></linearGradient></defs>
      <path id="area" fill="url(#g)" opacity=".22"/><path id="gap" fill="none" stroke="var(--soft)" stroke-width="1.500" stroke-dasharray="4 5" opacity=".8" vector-effect="non-scaling-stroke"/><path id="line" fill="none" stroke="url(#g)" stroke-width="2.500" vector-effect="non-scaling-stroke"/></svg><div id="tzs"></div><div class="pin" hidden></div></div>
      <div class="why" id="trackWhy"></div></section>
    <section id="zonesS"><h2>Time zones crossed</h2><div id="zones"></div></section>
    <section><h2>Details</h2><dl id="facts"></dl></section>
    <section id="tripsS"><h2>Recent flights</h2><div id="trips"></div></section>
  </div>
</div>
<div id="search" hidden><form><button type="button" id="back" aria-label="Back to the map">${ic(ICON.back)}</button><input id="q" placeholder="Tail number, flight or airport" autocomplete="off" autocorrect="off" autocapitalize="characters" spellcheck="false" enterkeyhint="search" maxlength="24" aria-label="Tail number, flight or airport"><button type="button" id="clear" aria-label="Clear" hidden>${ic(ICON.x, 20)}</button></form><div id="hits"></div></div>`;

const RECENT = "plane-recent", DETAILS = "plane-details";
/** a choice kept on this phone; without storage the app starts from the default each time */
const kept = (key: string): string | null => { try { return localStorage.getItem(key); } catch (e) { console.warn("planes: nothing can be kept on this phone", e); return null; } };
const keep = (key: string, v: string): void => { try { localStorage.setItem(key, v); } catch (e) { console.warn("planes: nothing can be kept on this phone", e); } };
interface Recent { hex: string; reg: string; callsign: string; type: string }
/** a US code of three letters is known by four in the list of names */
const FULL = (code: string): string => (/^[A-Z]{3}$/.test(code) ? `K${code}` : code);
const readRecent = (): Recent[] => { try { return list(JSON.parse(kept(RECENT) || "[]")).slice(0, 8) as Recent[]; } catch { return []; } };

export interface AppOpts { open?: PlaneSeed; frame?: (now: number, moving: boolean) => void; history?: Steps; save?: Saver }
export function startApp(root: HTMLElement, makeMap: (el: HTMLElement, now: () => number) => MapView, get: Fetcher, makeFleet: (out: FleetOut) => FleetLink, opts: AppOpts = {}) {
  root.innerHTML = SHELL;
  const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
  const set = (id: string, v: string) => { const e = $(id); if (e.textContent !== v) e.textContent = v; };
  const html = (id: string, v: string) => { const e = $(id) as HTMLElement & { _h?: string }; if (e._h !== v) { e._h = v; e.innerHTML = v; } };
  const isWide = () => window.innerWidth >= PANEL_FROM; document.body.classList.toggle("wide", isWide());
  let origin = Date.now();
  const view = makeMap($("map"), () => (Date.now() - origin) / 1000), map = view.map;
  let plane: Plane | null = null, follow = false, snap: Snap = "peek", zonesOn = false, detailsOn = kept(DETAILS) !== "off";
  let screens: ReturnType<typeof startScreens> | null = null;
  /** close what was opened last: the search, the plane, then the screen under it */
  /** the screen under everything: with a panel the fleet has its place beside the map */
  const home = () => (box.wide ? "fleet" as const : "map" as const);
  const opened = () => (plane ? 1 : 0) + ($("search").hidden ? 0 : 1) + (screens && screens.tab !== home() ? 1 : 0);
  const closeTop = () => { if (!$("search").hidden) closeSearch(); else if (plane) select(null); else screens?.show(home()); };
  const back = opts.history && backSteps(opts.history, () => opened(), closeTop);
  window.addEventListener("keydown", (e) => { if (e.key === "Escape" && opened()) closeTop(); });
  if (back) window.addEventListener("popstate", (e) => back.popped(e.state));
  let notes: (TrackNote & { mx: number; my: number })[] = [], shownFlight: Flight | null = null, shownPlan: { points: { lon: number; lat: number }[] } | null = null, shownRest = -1, seenPlane = false;

  // ── planes around the view, worked out in their own thread ──
  const fleet = makeFleet((f) => {
    if (f) { view.setFleet(f); set("count", `${f.up.toLocaleString("en-US")} planes in the air here`); }
    else set("count", "No connection to the plane feed. Trying again.");
    $("count").className = `glass${f ? " fine" : " bad"}`;
  });
  origin = fleet.origin;
  let told = 0, tellTimer: ReturnType<typeof setTimeout> | undefined;
  const tell = () => {
    const wait = told + 400 - performance.now(); clearTimeout(tellTimer);
    if (wait > 0) { tellTimer = setTimeout(tell, wait); return; }
    told = performance.now(); const b = map.getBounds(), c = map.getCenter();
    fleet.view({ bounds: { north: b.getNorth(), south: b.getSouth(), east: b.getEast(), west: b.getWest() }, zoom: map.getZoom(), lat: c.lat, lon: c.lng });
  };
  map.on("moveend", tell); tell(); view.onStyle(() => plane?.restoreRoute());
  document.addEventListener("visibilitychange", () => fleet.pause(document.hidden));

  // ── sheet ──
  // sizes are read once and kept: asking the page for them on every frame is slow
  const sheet = $("sheet");
  const cssPx = (name: string) => parseFloat(getComputedStyle(document.documentElement).getPropertyValue(name)) || 0;
  let box = { wide: isWide(), far: null as boolean | null, w: 0, h: 0, sat: 0, snaps: { peek: 0, half: 0, full: 0 } as Record<Snap, number> };
  const measure = () => {
    const wide = isWide(); document.body.classList.toggle("wide", wide);
    const h = window.innerHeight, sat = cssPx("--sat"), full = h - sat - 8, peek = STRIP + cssPx("--sab");
    box = { wide, far: box.far, w: $("map").clientWidth, h: $("map").clientHeight, sat, snaps: { peek, half: Math.max(peek, Math.min(full, HALF + cssPx("--sab"), Math.round(h * 0.6))), full } };
  };
  measure();
  const heights = () => box.snaps;
  let sheetH = -1;
  const place = (h: number) => {
    if (box.wide) { sheetH = -1; sheet.style.height = ""; sheet.style.transform = plane ? "none" : "translateX(-101%)"; $("body").style.visibility = plane ? "visible" : "hidden"; sheet.classList.remove("strip"); return; }
    const full = heights().full; if (full !== sheetH) { sheetH = full; sheet.style.height = `${full}px`; }
    sheet.style.transform = plane ? `translateY(${Math.max(0, full - h)}px)` : "translateY(100%)";
    // hidden parts must not be reachable by a screen reader or a stray tap
    const open = !!plane && h > heights().peek + 24, seen = open ? "visible" : "hidden"; if ($("body").style.visibility !== seen) $("body").style.visibility = seen;
    sheet.classList.toggle("strip", !open);
  };
  const setSnap = (s: Snap, move = true) => {
    measure(); if (box.wide) s = "half"; snap = s; const h = plane && !box.wide ? heights()[s] : 0; place(h);
    $("body").style.paddingBottom = `${box.wide ? 28 : Math.max(28, heights().full - h + 28)}px`;
    document.body.classList.toggle("open", !!plane);
    document.documentElement.style.setProperty("--sheet", `${s === "full" ? 0 : h}px`);
    chrome();
    if (s === "peek") $("body").scrollTop = 0;
    if (move && s !== "full" && !box.wide) map.easeTo({ padding: { top: 90, bottom: h || floor(), left: 0, right: 0 }, duration: 280 });
  };
  /** how much of the map's foot the bar and the card about the fleet cover */
  const floor = () => (screens && !box.wide ? cssPx("--sab") + BAR + (parseFloat(document.documentElement.style.getPropertyValue("--mine")) || 0) : 0);
  /** what is on the screen beside the map: it depends on the plane, its card and the screen that is open */
  const chrome = () => {
    const onMap = !plane && (screens?.tab ?? "map") === "map", top = !!plane && snap === "full";
    const free = onMap || box.wide; appBar();
    $("find").hidden = $("count").hidden = !free; $("tools").hidden = $("info").hidden = plane ? top : !free;
    $("close").hidden = !plane; $("here").hidden = !plane; $("tabs").hidden = !!plane; $("mine").hidden = !onMap;
    document.body.classList.toggle("under", !!plane); // the plane's card covers the screen it was opened from
    const reg = plane?.reg ?? "", can = !!plane && !!opts.save && !!screens?.fleet && !screens.readOnly && /^[A-Z0-9-]{2,10}$/.test(reg); $("star").hidden = !can || top;
    if (can) { const on = screens!.saved(reg); $("star").setAttribute("aria-pressed", String(on)); $("star").setAttribute("aria-label", on ? "Saved to your fleet" : "Save to your fleet"); }
    if (top || !(free || plane)) { box$("layerBox", "layers", false); box$("credits", "info", false); }
  };
  /** opened from the Flight Department app: a slim bar that goes back to it, and everything else moves down by it.
   *  Started from an icon of its own there is nothing to go back to, and no bar. */
  const APP_BAR = 40;
  const appBar = () => {
    const on = !!screens?.readOnly && (opts.history as { length?: number } | undefined)?.length !== 1; if (on === !$("toApp").hidden) return;
    const s = document.documentElement.style, at = cssPx("--sat"); $("toApp").hidden = !on; $("toApp").style.paddingTop = `${on ? at : 0}px`; s.setProperty("--sat", `${at + (on ? APP_BAR : -APP_BAR)}px`);
    setSnap(snap, false);
  };
  $("toApp").onclick = () => opts.history?.go(-(back?.held() ?? 0) - 1);
  const box$ = (id: string, by: string, on: boolean) => { $(id).hidden = !on; $(by).setAttribute("aria-expanded", String(on)); };
  // The card follows the finger from its head, and from its body once that is scrolled to
  // the top. Let go, it settles on the size it was heading for. Pulled all the way down it
  // becomes a strip and the plane stays selected: only the cross closes it.
  let drag: { y: number; h: number; moved: boolean; at: number; t: number; v: number } | null = null;
  const grab = (y: number, moved = false) => { drag = { y, h: heights()[snap], moved, at: y, t: performance.now(), v: 0 }; };
  const pull = (y: number) => {
    if (!drag) return; const d = drag.y - y, now = performance.now(), h = heights();
    if (Math.abs(d) > 5) drag.moved = true;
    if (now > drag.t) { drag.v = drag.v * 0.6 + ((drag.at - y) / (now - drag.t)) * 0.4; drag.at = y; drag.t = now; }
    if (drag.moved) { sheet.classList.add("drag"); place(Math.max(h.peek, Math.min(h.full, drag.h + d))); }
  };
  const drop = () => {
    if (!drag) return; const g = drag; drag = null; sheet.classList.remove("drag");
    if (!g.moved) return setSnap(snap === "peek" ? "half" : snap === "half" ? "full" : "half");
    const h = heights(), at = Math.max(h.peek, Math.min(h.full, g.h + g.y - g.at)), all: Snap[] = ["peek", "half", "full"];
    // a finger that rested before it let go was placing the card, not throwing it
    const v = performance.now() - g.t > 120 ? 0 : g.v;
    if (v < -0.35) return setSnap(at < h.half ? "peek" : "half");
    if (v > 0.35) return setSnap(at > h.half ? "full" : "half");
    setSnap(all.reduce((a, b) => (Math.abs(h[b] - at) < Math.abs(h[a] - at) ? b : a)));
  };
  $("head").addEventListener("pointerdown", (e) => {
    if (!plane || box.wide || (e.target as Element).closest("button")) return;
    grab(e.clientY); $("head").setPointerCapture?.(e.pointerId);
  });
  $("head").addEventListener("pointermove", (e) => pull(e.clientY));
  $("head").addEventListener("pointerup", drop); $("head").addEventListener("pointercancel", drop);
  let touch: { y: number; mine: boolean | null } | null = null;
  $("body").addEventListener("touchstart", (e) => { touch = plane && !box.wide && e.touches.length === 1 && !(e.target as Element).closest("#chart") ? { y: e.touches[0].clientY, mine: null } : null; }, { passive: true });
  $("body").addEventListener("touchmove", (e) => {
    if (!touch) return; const y = e.touches[0].clientY;
    if (touch.mine == null) {
      if (Math.abs(y - touch.y) < 4) return;
      touch.mine = y > touch.y && $("body").scrollTop <= 0; if (touch.mine) grab(touch.y, true);
    }
    if (touch.mine) { if (e.cancelable) e.preventDefault(); pull(y); }
  }, { passive: false });
  for (const k of ["touchend", "touchcancel"] as const) $("body").addEventListener(k, () => { if (touch?.mine) drop(); touch = null; });

  // ── selection ──
  const remember = (p: Plane) => {
    const r: Recent = { hex: p.hex, reg: p.reg, callsign: p.callsign, type: p.type };
    keep(RECENT, JSON.stringify([r, ...readRecent().filter((x) => x.hex !== p.hex)].slice(0, 8)));
  };
  const setFollow = (on: boolean) => { follow = on; $("follow").setAttribute("aria-pressed", String(on)); $("follow").lastElementChild!.textContent = on ? "Following" : "Follow"; $("here").setAttribute("aria-pressed", String(on)); };
  /** the fleet is what the map shows, and the other planes step back: beside a panel only for its past flights */
  const overFleet = () => screens?.tab === "fleet" && (!box.wide || screens.past);
  /** the owner's planes in the air carry a white mark, so their ordinary icon stays away */
  const hideOwn = (hex: string | null) => fleet.hide(hex, hex ? [] : (screens?.tags() ?? []).flatMap((t) => (t.at && t.p.hex ? [t.p.hex] : [])));
  function select(seed: PlaneSeed | null) {
    back?.changed(); plane?.stop(); plane = null; setFollow(false); shownFlight = null; shownPlan = null; view.setRoute([]); notes = []; seenPlane = false;
    hideOwn(seed?.hex.toLowerCase() ?? null); view.focus(!!seed || overFleet());
    if (!seed) { setSnap("peek", screens?.tab === "map"); if (screens && screens.tab !== "map") frameFleet(); paintNotes(); return; }
    if (seed.hex && seed.type) screens?.learn(seed.hex.toLowerCase(), seed.type);
    view.setPast([]);
    plane = new Plane(view, get, seed, draw);
    draw(); setSnap("peek", false); goTo();
    remember(plane);
  }
  const pad = () => box.wide ? { top: 0, bottom: 0, left: 0, right: 0 } : ({ top: 70, bottom: plane ? (snap !== "full" ? heights()[snap] : 0) : floor(), left: 0, right: 0 });
  /** as on the website: come in to the plane, tilt, and stay with it */
  const goTo = () => {
    const p = plane?.position; if (!p) return; seenPlane = true;
    map.easeTo({ center: [p.lon, p.lat], zoom: Math.max(9.2, map.getZoom()), pitch: Math.max(55, map.getPitch()), padding: pad(), duration: 1500 });
    if (plane!.live && !plane!.past) setFollow(true);
    $("tilt").setAttribute("aria-pressed", "true");
  };
  const wholeFlight = () => {
    if (!plane) return; setFollow(false);
    const pts: { lon: number; lat: number }[] = [...(plane.flight?.samples ?? [])];
    if (plane.current && plane.planState.plan?.points.length) pts.push(...plane.planState.plan.points);
    for (const p of [plane.from, plane.to]) if (p) pts.push(p);
    if (!pts.length) return goTo();
    let lon = pts[0].lon, w = lon, e = lon, s = 90, n = -90;
    for (const p of pts) { let d = p.lon - lon; d -= Math.round(d / 360) * 360; lon += d; w = Math.min(w, lon); e = Math.max(e, lon); s = Math.min(s, p.lat); n = Math.max(n, p.lat); }
    if (snap === "full") setSnap("half", false);
    map.setPadding(pad()); // fitBounds adds its own padding to the map's
    map.fitBounds([[w, s], [e, n]], { padding: box.wide ? 90 : { top: 40, bottom: 24, left: 66, right: 66 }, pitch: 40, maxZoom: 11, duration: 1400 });
    $("tilt").setAttribute("aria-pressed", "true");
  };
  const setDetails = (on: boolean) => { detailsOn = on; view.showDetails(on); $("details").setAttribute("aria-checked", String(on)); };
  const setZones = (on: boolean) => { zonesOn = on; view.showZones(on); $("tz").setAttribute("aria-checked", String(on)); };

  // ── drawing the card ──
  const portWords = (a: { code?: string; name?: string } | null | undefined): string => (a && (a.name || a.code) ? airportName(FULL(a.code ?? ""), a.name ?? "") : "");
  const end = (a: PlanAirport | null, c: string, n: string, bare: string) => { const v = portWords(a && { code: a.icao ?? a.iata ?? "", name: a.name ?? "" }) || bare; set(c, v || "Not known"); set(n, v ? shortCode(airportCode(a) ?? "") : ""); };
  function draw() {
    const p = plane; if (!p) return;
    const now = Date.now(), r = p.row, st = p.planState, plan = st.plan, f = p.flight;
    if (!seenPlane && p.position) goTo();
    const ty = modelName(p.type);
    set("title", p.reg || p.callsign || p.hex.toUpperCase());
    set("kind", [ty, p.callsign && p.callsign !== p.reg ? p.callsign : ""].filter(Boolean).join(", ") || "Type not sent"); html("pic", picture(p.type));
    if (p.type) screens?.learn(p.hex, p.type);
    // how fresh the position is
    const age = r ? now - r.fixMs : null, lastT = r?.fixMs ?? (f && !p.past ? f.t1 * 1000 : p.trips?.[0] ? p.trips[0].end_t * 1000 : null);
    const cls = !p.liveOk ? "old" : p.live ? "live" : "old";
    if ($("sig").className !== cls) $("sig").className = cls;
    $("sig").textContent = p.past && !p.stale ? `Flight on ${placeClockDay(p.past.start_t * 1000, 0, f?.samples[0].lat ?? 0, f?.samples[0].lon ?? 0)}`
      : !p.liveOk ? "No connection. Trying again." : p.live ? (age! < 15_000 ? (r!.on_ground ? "Live, on the ground" : `Live, ${Math.max(1, Math.round(age! / 1000))} s ago`) : `Last position ${ago(age!)}`)
      : lastT ? `No signal now. Last seen ${ago(now - lastT)}` : "No signal now";
    // the three numbers
    const s = p.scrubT != null && f ? readingAt(f, p.scrubT) : null, past = p.scrubT != null || !!p.past;
    const vs = r?.baroRateFpm ?? null;
    if (past) { const q = s ?? (f ? f.samples[f.samples.length - 1] : null); set("alt", q && !q.gap ? feet(q.altM) : "–"); set("spd", q ? knots(q.gsKt / KT_PER_MS) : "–"); }
    else {
      set("alt", !r ? "–" : r.on_ground ? "On ground" : feet(r.altitude_m) + (p.live && vs != null && Math.abs(vs) >= 300 ? (vs > 0 ? " ↑" : " ↓") : ""));
      set("spd", knots(r?.velocity_ms));
    }
    const e = p.arrival(now), dest = plan?.destination ?? null;
    const left = e ? (e.shownMs - now) / 1000 : 0;
    set("etaL", e ? "Lands in" : "Lands"); set("eta", e ? (left < 60 ? "Now" : `${left >= 3600 ? `${Math.floor(left / 3600)}h ` : ""}${Math.floor((left % 3600) / 60)}m`) : "–");
    const a = portWords(p.from), b = portWords(p.to), went = a && b ? `${a} to ${b}` : a ? `From ${a}` : b ? `To ${b}` : "";
    set("stripR", went || $("kind").textContent!);
    set("stripN", e && left >= 60 ? `in ${$("eta").textContent}` : e || !p.live ? "" : $("alt").textContent!);
    // the route
    const has = !!plan && plan.source !== "NONE" && !!(plan.origin || dest) && !(p.past && !p.stale);
    $("route").hidden = !has && st.status !== "none" && st.status !== "error" && st.status !== "loading";
    for (const q of document.querySelectorAll<HTMLElement>("#route .ends,#route .bar")) q.hidden = !has;
    if (has) {
      const [from, to] = filedEnds(plan!.label); end(plan!.origin, "oC", "oN", from); end(dest, "dC", "dN", to);
      const dep = departedAt(f, plan!.origin);
      set("oT", dep && plan!.origin ? `Left ${placeClock(dep, plan!.origin.lat, plan!.origin.lon)}` : "");
      set("dT", e && dest ? `Lands ${placeClock(e.shownMs, e.destLat, e.destLon)}` : "");
      const pr = progress(plan!.origin, p.live ? p.position : null, p.live ? p.remainingKm() : null);
      const bar = document.querySelector<HTMLElement>("#route .bar")!; bar.hidden = pr == null;
      if (pr != null) { (bar.children[0] as HTMLElement).style.width = `${pr * 100}%`; (bar.children[2] as unknown as HTMLElement).style.left = `${pr * 100}%`; bar.children[1].innerHTML = crossed.map((u) => `<s style="left:${(u * pr * 100).toFixed(1)}%"></s>`).join(""); }
    }
    // from far out only what is still to fly: behind the plane is the track
    const rest = ahead(has ? plan!.points : [], p.live && p.current ? p.position : null);
    if (shownPlan !== (has ? plan : null) || shownRest !== rest.i) {
      shownPlan = has ? plan : null; shownRest = rest.i; let last = NaN;
      view.setRoute(rest.points.map((q): [number, number] => { last = Number.isNaN(last) ? q.lon : q.lon - Math.round((q.lon - last) / 360) * 360; return [last, q.lat]; }));
    }
    const filed = plan?.source === "FILED_FAA";
    set("why", (p.note ? `${p.note} ` : "") + (p.past && !p.stale ? "" : st.status === "loading" ? "Looking for its route" : st.status === "error" ? "Couldn't load the route. Trying again."
      : !has ? noRoute(String(record(plan).honesty ?? ""))
      : `${filed ? "Route filed with the FAA" : plan!.source === "HISTORY_PREDICTED" ? "Predicted from its past flights, not filed" : "Usual route for this flight number, not filed"}${plan!.cruiseAltFt ? `, cruise ${plan!.cruiseAltFt.toLocaleString("en-US")} ft${plan!.cruiseAltEstimated ? " (estimate)" : ""}` : ""}.${e && dest ? ` ${nm(e.remainingKm)} to go.` : ""}${plan!.pathEstimated ? " The line itself is an estimate." : ""}${plan!.deviation?.state === "OFF_PLAN" ? " It is off that route now." : ""}`));
    if (p.past && !p.stale) $("route").hidden = true;
    drawTrack(p, f);
    facts(p, now); trips(p);
  }
  let crossed: number[] = [];
  function drawTrack(p: Plane, f: Flight | null) {
    if (f !== shownFlight) {
      shownFlight = f; notes = f ? trackNotes(f).map((n) => { const m = mercOf(n.lon, n.lat); return { ...n, mx: m.x, my: m.y }; }) : [];
      const d = f ? profilePaths(f, 320, 92) : { line: "", area: "", gap: "" };
      $("line").setAttribute("d", d.line); $("area").setAttribute("d", d.area); $("gap").setAttribute("d", d.gap);
      const span = f ? Math.max(1, f.t1 - f.t0) : 1;
      crossed = f ? f.crossings.map((c) => (c.t - f.t0) / span) : [];
      html("tzs", f ? f.crossings.map((c) => `<div class="tz" style="left:${(((c.t - f.t0) / span) * 100).toFixed(2)}%"></div>`).join("") : "");
      html("zones", f ? f.crossings.map((c) => { const q = readingAt(f, c.t); return `<div class="row"><b class="gold">${esc(c.label)}</b><em class="num">${esc(q ? placeClock(c.t * 1000, q.lat, q.lon) : "")}</em></div>`; }).join("") : "");
      $("zonesS").hidden = !f?.crossings.length;
    }
    const pin = document.querySelector<HTMLElement>("#chart .pin")!; pin.hidden = !f;
    $("toLive").hidden = p.scrubT == null && (!p.past || p.stale); set("toLive", p.past && p.scrubT == null ? "Back to now" : p.past ? "To the end" : "Back to now");
    if (f) {
      const t = p.scrubT ?? f.t1, s = readingAt(f, t);
      pin.style.left = `${((t - f.t0) / Math.max(1, f.t1 - f.t0)) * 100}%`;
      set("readT", s ? `${placeClock(t * 1000, s.lat, s.lon)}  ${s.gap ? "no altitude sent" : feet(s.altM)}` : "No signal here");
    } else set("readT", "");
    set("trackWhy", p.trackState === "loading" ? "Loading the flown track" : p.trackState === "error" ? "Couldn't load the track. Trying again." : !f ? "No recorded track for this plane yet."
      : `${p.stale && p.past ? `Last flight, ${placeClockDay(f.t0 * 1000, 0, f.samples[0].lat, f.samples[0].lon)}. ` : ""}${duration(f.t1 - f.t0)} recorded${f.gaps.length ? `, with ${f.gaps.length} ${f.gaps.length === 1 ? "stretch" : "stretches"} without signal, shown dashed` : ""}. ${began(p, f)}Slide to look back.`);
  }
  /** what the line shows of the start: recorded, filed, or not known */
  const began = (p: Plane, f: Flight) => {
    if (p.lead) return `The start wasn't recorded: the dashed line from ${portWords(p.from) || "the airport"} is an estimate along its ${p.planState.plan?.source === "FILED_FAA" ? "filed" : "usual"} route. `;
    return !f.samples[0].gap && f.samples[0].altM > 3000 && !p.from ? "It was already in the air when the recording starts, and no route is known. " : "";
  };
  const fact = (k: string, v: string | null | undefined) => (v ? `<div><dt>${esc(k)}</dt><dd class="num">${esc(v)}</dd></div>` : "");
  function facts(p: Plane, now: number) {
    const r = p.row, i = p.intent, n = (v: unknown, u: string) => (typeof v === "number" ? `${Math.round(v).toLocaleString("en-US")} ${u}` : null);
    const sel = i.nav_altitude_mcp ?? i.nav_altitude_fms ?? null;
    html("facts", fact("Tail number", p.reg) + fact("Callsign", p.callsign) + fact("Type code", p.type) + fact("Registered in", countryFromIcao24(p.hex)) + fact("Mode S code", p.hex.toUpperCase())
      + (r ? fact("Climb rate", r.baroRateFpm == null ? null : n(r.baroRateFpm, "ft/min")) + fact("Track", r.heading == null ? null : `${Math.round(r.heading)}°`) + fact("GPS altitude", n(i.alt_geom, "ft")) + fact("Selected altitude", n(sel, "ft"))
        + fact("Position", `${r.lat.toFixed(3)}, ${r.lon.toFixed(3)}`) + fact("Last position", p.live ? `${Math.round((now - r.fixMs) / 5000) * 5} s ago` : ago(now - r.fixMs)) + fact("Received by", r.provider === "adsbfi" ? "adsb.fi" : r.provider === "adsblol" ? "adsb.lol" : r.provider) : ""));
  }
  const portName = (a: TripPort | null) => portWords(a && { code: a.id, name: a.n });
  const tripName = (t: Trip) => { const a = portName(t.from_airport), b = portName(t.to_airport); return a && b ? `${a} to ${b}` : b ? `To ${b}` : a ? `From ${a}` : "Seen in the air only"; };
  let tripKey = "";
  function trips(p: Plane) {
    const list = (p.trips ?? []).slice(0, 12); $("tripsS").hidden = !!p.trips && !list.length;
    const key = `${p.hex}|${p.past?.start_t}|${list.map((t) => t.start_t).join()}|${!p.trips}`; if (key === tripKey) return; tripKey = key;
    html("trips", !p.trips ? `<div class="msg">Loading past flights</div>` : list.map((t, k) => `<button class="row${p.past === t ? " on" : ""}" data-k="${k}"><div><b>${esc(tripName(t))}</b><span>${esc(new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", ...(t.began ? { hour: "numeric", minute: "2-digit" } : {}) }).format(t.start_t * 1000))}</span></div><em>${esc(tripTime(t))}</em></button>`).join(""));
  }
  $("trips").addEventListener("click", (e) => {
    const b = (e.target as Element).closest<HTMLElement>("[data-k]"), t: Trip | undefined = b ? plane?.trips?.[Number(b.dataset.k)] : undefined;
    if (!t || !plane) return; const p = plane;
    setFollow(false); setSnap("peek", false); void p.showTrip(t, true).then(() => { if (plane === p && p.past === t) wholeFlight(); });
  });

  // ── scrubber ──
  const chart = $("chart");
  const scrub = (e: PointerEvent) => {
    const f = plane?.flight; if (!plane || !f) return;
    const b = chart.getBoundingClientRect(), u = Math.max(0, Math.min(1, (e.clientX - b.left) / Math.max(1, b.width)));
    plane.scrubT = u > 0.985 && !plane.past ? null : f.t0 + u * (f.t1 - f.t0);
    plane.frame(performance.now()); draw();
  };
  chart.addEventListener("pointerdown", (e) => { chart.setPointerCapture?.(e.pointerId); chart.dataset.on = "1"; scrub(e); });
  chart.addEventListener("pointermove", (e) => { if (chart.dataset.on) scrub(e); });
  for (const k of ["pointerup", "pointercancel"] as const) chart.addEventListener(k, () => { delete chart.dataset.on; });
  $("toLive").onclick = () => { if (!plane) return; if (plane.scrubT != null) { plane.scrubT = null; plane.frame(performance.now()); draw(); } else if (plane.past && !plane.stale) { void plane.showTrip(null); goTo(); } };

  // ── buttons ──
  $("close").onclick = () => select(null);
  $("whole").onclick = wholeFlight;
  $("follow").onclick = () => { if (!plane?.position) return; if (plane.past || plane.scrubT != null) { plane.scrubT = null; if (plane.past && !plane.stale) void plane.showTrip(null); } setFollow(!follow); if (follow) { if (snap === "full") setSnap("half", false); if (map.getZoom() < 7) goTo(); } };
  $("here").onclick = () => $("follow").click();
  $("details").onclick = () => { setDetails(!detailsOn); keep(DETAILS, detailsOn ? "on" : "off"); };
  $("tz").onclick = () => setZones(!zonesOn);
  $("layers").onclick = () => { box$("credits", "info", false); box$("layerBox", "layers", $("layerBox").hidden === true); };
  // the credit is a line for a moment, as its licences ask, and an "i" that opens the whole list from then on
  $("info").onclick = () => { fold(); box$("layerBox", "layers", false); box$("credits", "info", $("credits").hidden === true); };
  const fold = () => { $("info").classList.add("small"); };
  setTimeout(fold, 6000);
  $("star").onclick = async () => { const p = plane; if (!p || !screens) return; const on = !screens.saved(p.reg); $("star").setAttribute("aria-pressed", String(on)); const why = await screens.save(p.reg, on); if (why && plane === p) p.note = why; if (plane === p) { chrome(); draw(); } };
  $("tilt").onclick = () => { const on = map.getPitch() < 20; map.easeTo({ pitch: on ? 60 : 0, duration: 500 }); $("tilt").setAttribute("aria-pressed", String(on)); };
  $("north").onclick = () => map.easeTo({ bearing: 0, duration: 400 });
  map.on("rotate", () => { const b = map.getBearing(); ($("north").firstElementChild as unknown as HTMLElement).style.transform = `rotate(${-b}deg)`; });
  map.on("pitch", () => $("tilt").setAttribute("aria-pressed", String(map.getPitch() >= 20)));
  // Moving the camera ends any gesture that is just starting, so while a finger is on the map
  // the camera isn't moved to keep up with the plane.
  const fingers = new Set<number>(); let touched = false;
  $("map").addEventListener("pointerdown", (e) => { fingers.add(e.pointerId); touched = true; }, true);
  for (const k of ["pointerup", "pointercancel"] as const) window.addEventListener(k, (e) => { fingers.delete(e.pointerId); }, true);
  // one finger moves away from the plane; two fingers only turn, tilt or zoom around it
  map.on("click", () => { box$("layerBox", "layers", false); box$("credits", "info", false); });
  map.on("dragstart", (e) => { if (((e.originalEvent as TouchEvent | undefined)?.touches?.length ?? 1) < 2) setFollow(false); });
  view.onPick(async (at, s) => {
    // the owner's own planes answer first: their mark is larger than the icon it replaces
    const own = plane ? null : ownAt.find((o) => Math.hypot(o.x - s.x, o.y - s.y) < 24)?.p, mine = own && screens?.seedOf(own); if (mine) return select(mine);
    const a = at && (await fleet.row(at.seq, at.kind, at.i)); if (a?.icao24) { if (a.icao24 !== plane?.hex) select({ hex: a.icao24, reg: a.registration, callsign: a.callsign, type: a.type, row: a }); } else if (plane && snap !== "peek") setSnap("peek"); });

  // ── search ──
  const q = $<HTMLInputElement>("q"); let hits: AdaptedAircraft[] = [], ports: readonly AirportRow[] = [], message = "", busy = 0;
  const line = (type: string, a: string, b: string, c: string, attr: string, cls = "") => `<button class="plane" ${attr}>${picture(type)}<span class="who"><b class="num">${esc(a)}</b><span>${esc(b)}</span></span><span class="now"><b class="${cls}">${esc(c)}</b></span></button>`;
  let shown: PlaneSeed[] = [];
  const paintSearch = () => {
    const k = cleanQuery(q.value); shown = []; let h = message ? `<div class="msg" role="status">${esc(message)}</div>` : "";
    const add = (s: PlaneSeed, a: string, b: string, c: string, cls = "") => { shown.push(s); h += line(s.type ?? "", a, b, c, `data-i="${shown.length - 1}"`, cls); };
    const mine = screens?.fleet ?? []; $("clear").hidden = !q.value;
    if (k.length >= 2) {
      const own = mine.filter((p) => p.reg.includes(k)); if (own.length) h += `<h2>Your fleet</h2>${own.map((p) => screens!.line(p)).join("")}`;
      const near = findAirports(ports, q.value); if (near.length) h += `<h2>Airports</h2>${near.map((a) => `<button class="plane" data-port="${esc(a[0])}"><span class="pic none">${ic(ICON.port, 24)}</span><span class="who"><b>${esc(a[1])}</b><span class="num">${esc(shortCode(a[5] ?? a[0]))}</span></span></button>`).join("")}`;
      const rest = hits.filter((a) => !own.some((p) => p.reg === a.registration)); if (rest.length) h += "<h2>Planes</h2>";
      for (const a of rest) add({ hex: a.icao24!, reg: a.registration, callsign: a.callsign, type: a.type, row: a }, a.registration || a.callsign || a.icao24!, [modelName(a.type ?? ""), a.callsign !== a.registration ? a.callsign : ""].filter(Boolean).join(", "), a.on_ground ? "On ground" : feet(a.altitude_m), a.on_ground ? "" : "go");
      if (/\d/.test(k) && !hits.some((a) => a.registration.toUpperCase() === k || a.callsign.toUpperCase() === k)) h += line("", `Look up ${k}`, "Also checks planes with no signal", "", "data-find");
      else if (!own.length && !near.length && !hits.length && !message) h += `<div class="msg">Nothing found yet. Try a full tail number or flight number.</div>`;
    } else {
      if (mine.length) h += `<h2>Your fleet</h2>${mine.map((p) => screens!.line(p)).join("")}`;
      const rec = readRecent().filter((r) => !mine.some((p) => p.hex === r.hex));
      if (rec.length) { h += "<h2>Recent</h2>"; for (const r of rec) add(r, r.reg || r.callsign || r.hex.toUpperCase(), modelName(r.type) || r.callsign, ""); }
      if (!rec.length && !mine.length && !message) h += `<div class="msg">Type a tail number like N12345, a flight like DAL1243, or an airport like Charlotte.</div>`;
    }
    html("hits", h);
  };
  const find = async () => {
    const k = cleanQuery(q.value), r = k.length < 2 ? [] : await fleet.search(k);
    if (cleanQuery(q.value) === k && !$("search").hidden) { hits = r; paintSearch(); }
  };
  const openSearch = () => {
    $("search").hidden = false; back?.changed(); ports.length || void view.airports().then((l) => { ports = l; if (!$("search").hidden) paintSearch(); return view.fields(); }).then((l) => { ports = [...ports, ...l]; if (!$("search").hidden) paintSearch(); }).catch((e) => console.warn("planes: the airport list didn't load", e)); q.value = ""; message = ""; hits = []; paintSearch(); q.focus();
    // until the whole world is in, the planes on screen are searched
    void fleet.everyone().then(find);
    void screens?.reload();
  };
  const closeSearch = () => { q.blur(); $("search").hidden = true; busy++; back?.changed(); };
  const lookUp = async () => {
    const k = cleanQuery(q.value); if (k.length < 2) return;
    const me = ++busy; message = `Looking up ${k}`; paintSearch();
    const ans = await fetchPlaneFind(k, { fetchImpl: (async (u: string) => { try { const j = await get(u); return { ok: true, status: 200, json: async () => j }; } catch (e) { if (e instanceof ApiError) return { ok: false, status: e.status }; throw e; } }) as unknown as typeof fetch });
    if (me !== busy) return;
    const d = decidePlaneFind(k, ans, Date.now(), "imperial"), full = ans && ans !== "invalid" ? (ans as PlaneFindAnswer) : null, hex = full?.hex?.toLowerCase() ?? null;
    if (d.kind === "live" && d.row.icao24) { closeSearch(); return select({ hex: d.row.icao24, reg: d.row.registration || full?.reg, callsign: d.row.callsign, type: d.row.type, row: d.row as unknown as AdaptedAircraft }); }
    if (hex) { closeSearch(); return select({ hex, reg: full!.reg ?? (/^N\d/.test(k) ? k : null), callsign: full!.filed_plan?.callsign ?? null }); }
    const plan = full ? filedPlanSentence(full, Date.now()) : "";
    message = ans === null ? "Can't reach the plane feed. Check your connection and try again." : ans === "invalid" ? "That isn't a callsign or tail number." : `No plane found for ${k}. It may be parked with its transponder off or out of range.${plan ? ` ${plan[0].toUpperCase()}${plan.slice(1)}.` : ""}`;
    paintSearch();
  };
  $("clear").onclick = () => { q.value = ""; message = ""; hits = []; busy++; paintSearch(); q.focus(); };
  $("find").onclick = openSearch; $("back").onclick = closeSearch;
  q.addEventListener("input", () => { message = ""; busy++; void find(); if (cleanQuery(q.value).length < 2) paintSearch(); });
  document.querySelector<HTMLFormElement>("#search form")!.addEventListener("submit", async (e) => {
    e.preventDefault(); const k = cleanQuery(q.value), hit = (await fleet.search(k, 1))[0];
    if (hit && (hit.registration.toUpperCase() === k || hit.callsign.toUpperCase() === k)) { closeSearch(); select({ hex: hit.icao24!, reg: hit.registration, callsign: hit.callsign, type: hit.type, row: hit }); } else void lookUp();
  });
  $("hits").addEventListener("click", (e) => {
    const b = (e.target as Element).closest<HTMLElement>("button"); if (!b) return;
    if (b.dataset.find != null) return void lookUp();
    if (b.dataset.port) { const a = ports.find((x) => x[0] === b.dataset.port); closeSearch(); if (a) { screens?.show(home()); map.easeTo({ center: [a[3], a[2]], zoom: 11, pitch: 45, padding: pad(), duration: 1500 }); } return; }
    const own = b.dataset.reg ? screens?.fleet?.find((p) => p.reg === b.dataset.reg) : null, s = own ? screens!.seedOf(own) : shown[Number(b.dataset.i)]; if (s) { closeSearch(); select(s); }
  });

  // ── the names over the map: the plane, its two airports, the fleet, then times along the track ──
  const pool = Array.from({ length: 24 }, () => { const e = document.createElement("div"); e.className = "note"; e.style.display = "none"; $("notes").append(e); return e; });
  const NARROW = 6.3, WIDE = 7; // widths of a letter in the two sizes: measuring each label on every frame is slow
  // the owner's own planes stand out: white, larger, over their icon on the map
  const marks = Array.from({ length: 12 }, () => { const e = document.createElement("div"); e.className = "mark"; e.innerHTML = JET; e.style.display = "none"; $("notes").append(e); return e; });
  let ownAt: { p: MyPlane; x: number; y: number }[] = [], covered = "", coverAt = 0;
  /** at most once a second while the map moves: the names are worked out again each time */
  const cover = (boxes: Box[]) => {
    const now = performance.now(), c = map.getCenter(), key = `${detailsOn}|${map.getZoom().toFixed(2)}|${c.lng.toFixed(3)}|${c.lat.toFixed(3)}|${map.getPitch().toFixed(0)}|${map.getBearing().toFixed(0)}|${boxes.map((b) => b.map((v) => Math.round(v / 4)).join()).join(";")}`;
    if (key === covered || now - coverAt < (map.isMoving() || follow ? 1000 : 250)) return; covered = key; coverAt = now; view.setCover(boxes);
  };
  function paintNotes() {
    const { w, h, sat } = box, taken: Box[] = []; let k = 0, n = 0; const far = map.getZoom() < 7; if (box.far !== far) { box.far = far; $("map").classList.toggle("far", far); }
    const foot = box.wide ? h - 6 : h - (plane ? (snap === "full" ? h : heights()[snap]) : $("fleet").hidden ? floor() : h * 0.7) - 6, off = !box.wide && !plane && (screens?.tab ?? "map") === "schedule";
    const hit = (b: Box) => taken.some((t) => b[0] < t[2] + 3 && b[2] > t[0] - 3 && b[1] < t[3] + 3 && b[3] > t[1] - 3);
    // the search bar or the two top buttons, and the column of buttons on the right
    if (box.wide) taken.push([w - 66, 0, w, sat + (plane ? 222 : 170)], [0, 0, 240, $("count").classList.contains("fine") ? 0 : sat + 56]);
    else if (plane || $("fleet").hidden) { taken.push([0, 0, plane ? 66 : w, sat + 66], [w - 66, 0, w, sat + 66 + ($("tools").hidden ? 0 : plane ? 208 : 156)]); } else taken.push([0, 0, w, sat + 4]);
    /** small plain text at a point, on the map itself: to its right, else left, above or below. must: never left out */
    const put = (x: number, y: number, text: string, cls: string, gap: number, must = false) => {
      if (k >= pool.length || off || x < -8 || x > w + 8 || y < sat || y > foot + 8) return;
      const wd = text.length * (cls === "tail" ? WIDE : NARROW) + 4, ht = 16, inX = (l: number) => Math.max(6, Math.min(w - wd - 6, l));
      const at = (l: number, t: number): Box => [l, t, l + wd, t + ht];
      const tries = [at(x + gap, y - ht / 2), at(x - gap - wd, y - ht / 2), at(inX(x - wd / 2), y - gap - ht), at(inX(x - wd / 2), y + gap)].filter((b) => b[0] >= 5 && b[2] <= w - 5 && b[1] >= sat + 4 && b[3] <= foot);
      const b = tries.find((q) => !hit(q)) ?? (must ? tries[0] : undefined); if (!b) return;
      taken.push(b); const e = pool[k++], c = `note ${cls}`; if (e.className !== c) e.className = c; if (e.textContent !== text) e.textContent = text;
      if (e.style.display) e.style.display = ""; e.style.width = `${wd}px`; e.style.transform = `translate(${b[0].toFixed(1)}px,${b[1].toFixed(1)}px)`;
    };
    const spot = (lon: number, lat: number) => { const m = mercOf(lon, lat); return view.spot(m.x, m.y, w, h); };
    if (plane) {
      const m = view.track.getMarker(), ends = [plane.from, plane.to].map((a) => a && { a, s: spot(a.lon, a.lat) });
      const s = m && view.track.projectToScreen(m.mercX, m.mercY, m.altM, w, h);
      // the spots themselves stay clear: a label over the plane or an airport hides what it names
      if (s) taken.push([s.x - 12, s.y - 12, s.x + 12, s.y + 12]);
      for (const e of ends) if (e?.s) taken.push([e.s.x - 7, e.s.y - 7, e.s.x + 7, e.s.y + 7]);
      if (s) put(s.x, s.y, plane.reg || plane.callsign || plane.hex.toUpperCase(), "tail", 16, true);
      for (const e of ends) if (e?.s) put(e.s.x, e.s.y, portWords(e.a), "port", 10);
      if (!far) for (const kind of ["zone", "start", "hour"]) for (const n of notes) if (n.kind === kind) { const q = view.track.projectToScreen(n.mx, n.my, n.altM, w, h); if (q) put(q.x, q.y, n.text, kind, 6); }
    } else if (!off) {
      const own = [...(screens?.past ? [] : screens?.tags() ?? []), ...(screens?.tab === "fleet" && !screens.past ? screens.resting() : [])].flatMap((t) => { const s = t.at && spot(t.at.lon, t.at.lat); return s ? [{ ...t, s }] : []; });
      ownAt = own.map(({ p, s }) => ({ p, x: s.x, y: s.y }));
      for (const { p, s } of own) {
        if (p.state === "air" && map.getZoom() >= AIR_3D_MIN_ZOOM) continue; // drawn as a 3D shape from here on
        taken.push([s.x - 12, s.y - 12, s.x + 12, s.y + 12]);
        if (n < marks.length && s.y < foot) { const e = marks[n++]; if (e.style.display) e.style.display = ""; e.classList.toggle("rest", p.state !== "air"); e.style.transform = `translate(${(s.x - 13).toFixed(1)}px,${(s.y - 13).toFixed(1)}px) rotate(${Math.round((p.trackDeg ?? 0) - map.getBearing())}deg)`; }
      }
      for (const { p, s } of own) put(s.x, s.y, p.reg, "tail", 16);
    }
    // the map's own names stay clear of all of that, of the card's top and of the screen's two edges
    cover([...taken, [0, foot - 34, $("info").classList.contains("small") ? 42 : 250, foot], [0, foot, w, foot + 24], [-20, 0, 4, h], [w - 4, 0, w + 20, h]]);
    for (; n < marks.length; n++) if (marks[n].style.display !== "none") marks[n].style.display = "none";
    for (; k < pool.length; k++) if (pool[k].style.display !== "none") pool[k].style.display = "none";
  }
  map.on("render", paintNotes);

  // ── motion: one loop. A frame is drawn whenever something would move by a visible
  // step (an eighth of a point), up to the screen's own rate, and not otherwise. ──
  let lastTick = 0, lastDraw = 0, lastPlane = 0, lastFleet = 0;
  const stepMs = (speed: number, mpp: number) => Math.min(1000, (125 * mpp) / Math.max(1, speed));
  const loop = (now: number) => {
    requestAnimationFrame(loop);
    const dt = now - lastTick; lastTick = now;
    if (document.hidden) return;
    const moving = map.isMoving(); opts.frame?.(now, moving || follow);
    const mpp = (40_075_017 * Math.cos((map.getCenter().lat * Math.PI) / 180)) / (512 * 2 ** map.getZoom());
    if (view.fleetEasing() || now - lastFleet >= stepMs(280, mpp)) { lastFleet = now; map.triggerRepaint(); }
    if (!plane) return;
    if (now - lastDraw > 1000 && !drag) { lastDraw = now; draw(); }
    if (now - lastPlane < (plane.live ? stepMs(plane.row?.velocity_ms ?? 0, mpp) : 1000)) return;
    lastPlane = now; plane.frame(now);
    const p = plane.position;
    if (!follow || moving || fingers.size || !p) return;
    // close the distance smoothly, so joining it after a pinch or a turn is no jump
    const c = map.getCenter(), k = 1 - Math.exp(-Math.min(dt, 100) / 140); let dLon = p.lon - c.lng; dLon -= Math.round(dLon / 360) * 360;
    const near = Math.abs(dLon) + Math.abs(p.lat - c.lat) < (mpp * 0.5) / 111_320;
    map.jumpTo({ center: near ? [p.lon, p.lat] : [c.lng + dLon * k, c.lat + (p.lat - c.lat) * k] });
  };
  requestAnimationFrame(loop);

  window.addEventListener("resize", () => {
    const was = box.wide; setSnap(snap, false); if (was === box.wide) return;
    map.setPadding(pad()); before = null; framed = ""; if (screens?.tab !== "schedule") screens?.show(home());
  });
  const w = window as unknown as { __back(): boolean; __insets(top: number, bottom: number, ime: number): void };
  /** the Android app's back button: true = handled here */
  w.__back = () => { if (!$("search").hidden) { closeSearch(); return true; } if (plane) { if (snap !== "peek" && !box.wide) setSnap("peek"); else select(null); return true; } if (screens!.tab !== home()) { screens!.show(home()); return true; } return false; };
  /** bar and keyboard sizes from Android, in CSS pixels */
  w.__insets = (top: number, bottom: number, ime: number) => { const s = document.documentElement.style; s.setProperty("--sat", `${top}px`); s.setProperty("--sab", `${bottom}px`); s.setProperty("--ime", `${ime}px`); setSnap(snap, false); };
  // ── the bar: Map, Fleet, Schedule ──
  /** the Fleet screen's map: where the planes are and where they have been, and back to the old view after */
  let foot0 = 0, before: { center: [number, number]; zoom: number; pitch: number; bearing: number } | null = null, framed = "";
  function frameFleet() {
    if (!screens || screens.tab !== "fleet" || plane) return;
    const ends = screens.ends(), key = JSON.stringify([screens.past, ends, screens.resting().map((r) => r.at)]); if (key === framed) return; framed = key;
    if (box.wide) { view.focus(overFleet()); if (!screens.past) return view.setPast([]); }
    view.setPast(ends.map(({ from, to }) => bow(from, to)));
    const pts = [...ends.flatMap((e) => [e.from, e.to]), ...(ends.length ? [] : [...screens.tags(), ...screens.resting()].flatMap((t) => (t.at ? [t.at] : [])))]; if (!pts.length) return;
    const lon = pts.map((p) => p.lon), lat = pts.map((p) => p.lat);
    map.setPadding({ top: 0, bottom: 0, left: 0, right: 0 });
    map.fitBounds([[Math.min(...lon), Math.min(...lat)], [Math.max(...lon), Math.max(...lat)]], { padding: box.wide ? 90 : { top: 34, bottom: Math.round(window.innerHeight * 0.7) + 12, left: 34, right: 34 }, pitch: 0, bearing: 0, maxZoom: 8, duration: 700 });
  }
  screens = startScreens({
    get, save: opts.save, kept, keep,
    open: (seed, trip) => { select(seed); const p = plane; if (trip && p) void p.showTrip(trip, true).then(() => { if (plane === p && p.past === trip) wholeFlight(); }); },
    changed: () => {
      if (!screens) return; chrome();
      // the card about the fleet has come in under the map: what was in the middle stays in the middle
      if (!plane && screens.tab === "map" && !touched && floor() !== foot0) { foot0 = floor(); map.setPadding(pad()); }
      if (!plane) hideOwn(null); if (screens.tab === "fleet") frameFleet(); paintNotes(); },
    tab: (t) => {
      back?.changed(); chrome();
      view.focus(overFleet());
      if (t === "fleet") { if (box.wide) { framed = ""; return frameFleet(); } const c = map.getCenter(); before ??= { center: [c.lng, c.lat], zoom: map.getZoom(), pitch: map.getPitch(), bearing: map.getBearing() }; framed = ""; frameFleet(); }
      else { view.setPast([]); if (before && t === "map") { map.easeTo({ ...before, padding: pad(), duration: 500 }); before = null; } }
    },
  });
  document.body.dataset.tab = "map"; setSnap("peek", false); setDetails(detailsOn); map.setPadding(pad());
  if (box.wide) screens.show("fleet");
  if (opts.open) select(opts.open);
  return { select, screens, get plane() { return plane; }, get snap() { return snap; }, fleet, view, openSearch, lookUp, find };
}
