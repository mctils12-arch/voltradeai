import type { AdaptedAircraft } from "@/lib/air/globalFeed";
import { typeInfo, countryFromIcao24 } from "@/lib/air/planeIdentity";
import { decidePlaneFind, fetchPlaneFind, filedPlanSentence, type PlaneFindAnswer } from "@/lib/air/planeFind";
import { airportCode, type PlanAirport } from "@/lib/air/flightPlan";
import { backSteps, type Steps } from "./back";
import { ApiError, list, record, type Fetcher } from "./api";
import { CREDIT, mercOf, type MapView } from "./map";
import { Plane, type PlaneSeed, type Trip, type TripPort } from "./plane";
import type { FleetLink, FleetOut } from "./fleet";
import { cleanQuery } from "./fleetCore";
import {
  KT_PER_MS, ago, ahead, departedAt, duration, feet, knots, nm, placeClock, placeClockDay, profilePaths, progress, readingAt, trackNotes,
  type Flight, type TrackNote,
} from "./data";

type Snap = "peek" | "half" | "full";
/** the card pulled down: its name and one line of numbers */
const STRIP = 82;
const ic = (d: string, s = 22) => `<svg width="${s}" height="${s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;
const JET = `<svg viewBox="0 0 64 64" fill="currentColor" aria-hidden="true"><path d="M32 5c3 4 3.5 9 3.5 19L58 39v5l-22.500-7-1 14 8.500 6v3l-11-3-11 3v-3l8.500-6-1-14L6 44v-5l22.500-15C28.500 14 29 9 32 5z"/></svg>`;
const esc = (s: unknown) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);

const SHELL = `
<div id="map"></div><div id="notes"></div>
<button id="find" class="glass">${ic('<circle cx="11" cy="11" r="7"/><path d="m20 20-3.500-3.500"/>', 20)}<span>Callsign or tail number</span></button>
<div id="count" class="glass" role="status">Loading planes</div>
<div id="tools">
  <button id="tilt" class="glass" aria-pressed="false" aria-label="Tilt to 3D">3D</button>
  <button id="tz" class="glass gold" aria-pressed="false" aria-label="Time zone lines">${ic('<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>')}</button>
  <button id="details" class="glass" aria-pressed="true" aria-label="Map details: place names, roads and airports">${ic('<path d="M12 3 2 8.500l10 5.500 10-5.500z"/><path d="m2 13.500 10 5.500 10-5.500"/>')}</button>
  <button id="north" class="glass" aria-label="Point north" hidden>${ic('<path d="M12 3l5 17-5-4-5 4z"/>')}</button>
</div>
<button id="here" class="glass" aria-pressed="false" aria-label="Stay with the plane" hidden>${ic('<circle cx="12" cy="12" r="6"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/>')}</button>
<div id="credit">${CREDIT}</div>
<div id="sheet" class="glass" aria-label="Plane">
  <div id="head"><div id="title"></div><div id="sub"></div><div id="strip" class="num"></div><div id="sig"><i></i><span></span></div>
    <button id="close" aria-label="Close">${ic('<path d="M6 6l12 12M18 6 6 18"/>')}</button>
    <div class="stats"><div><span>Altitude</span><b id="alt" class="num"></b></div><div><span>Speed</span><b id="spd" class="num"></b></div><div><span id="etaL">Arrives</span><b id="eta" class="num"></b></div></div>
  </div>
  <div id="body">
    <div class="acts"><button id="follow" aria-pressed="false">Follow</button><button id="whole">Whole flight</button></div>
    <section id="route"><div class="ends"><div><b id="oC"></b><span id="oN"></span><span id="oT"></span></div><div><b id="dC"></b><span id="dN"></span><span id="dT"></span></div></div>
      <div class="bar"><i></i>${JET}</div><div class="why" id="why"></div></section>
    <section><h2 id="chartH">Altitude</h2><div id="read"><span id="readT" class="num"></span><button id="toLive" hidden>Back to now</button></div>
      <div id="chart"><svg viewBox="0 0 320 92" preserveAspectRatio="none"><defs><linearGradient id="g" gradientUnits="userSpaceOnUse" x1="0" y1="92" x2="0" y2="0"><stop offset="0" stop-color="#38d1c1"/><stop offset=".5" stop-color="#4da3ff"/><stop offset="1" stop-color="#a06bff"/></linearGradient></defs>
      <path id="area" fill="url(#g)" opacity=".22"/><path id="line" fill="none" stroke="url(#g)" stroke-width="2.500" vector-effect="non-scaling-stroke"/></svg><div id="tzs"></div><div class="pin" hidden></div></div>
      <div class="why" id="trackWhy"></div></section>
    <section id="zonesS"><h2>Time zones crossed</h2><div id="zones"></div></section>
    <section><h2>Details</h2><dl id="facts"></dl></section>
    <section id="tripsS"><h2>Recent flights</h2><div id="trips"></div></section>
  </div>
</div>
<div id="search" hidden><form><button type="button" id="back" aria-label="Back">${ic('<path d="M15 5l-7 7 7 7"/>')}</button><input id="q" placeholder="Callsign or tail number" autocomplete="off" autocorrect="off" autocapitalize="characters" spellcheck="false" enterkeyhint="search" maxlength="12" aria-label="Callsign or tail number"></form><div id="hits"></div></div>`;

const RECENT = "plane-recent", DETAILS = "plane-details";
/** a choice kept on this phone; without storage the app starts from the default each time */
const kept = (key: string): string | null => { try { return localStorage.getItem(key); } catch (e) { console.warn("planes: nothing can be kept on this phone", e); return null; } };
const keep = (key: string, v: string): void => { try { localStorage.setItem(key, v); } catch (e) { console.warn("planes: nothing can be kept on this phone", e); } };
interface Recent { hex: string; reg: string; callsign: string; type: string }
const readRecent = (): Recent[] => { try { return list(JSON.parse(kept(RECENT) || "[]")).slice(0, 8) as Recent[]; } catch { return []; } };

export interface AppOpts { open?: PlaneSeed; frame?: (now: number, moving: boolean) => void; history?: Steps }
export function startApp(root: HTMLElement, makeMap: (el: HTMLElement, now: () => number) => MapView, get: Fetcher, makeFleet: (out: FleetOut) => FleetLink, opts: AppOpts = {}) {
  root.innerHTML = SHELL;
  const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
  const set = (id: string, v: string) => { const e = $(id); if (e.textContent !== v) e.textContent = v; };
  const html = (id: string, v: string) => { const e = $(id) as HTMLElement & { _h?: string }; if (e._h !== v) { e._h = v; e.innerHTML = v; } };
  let origin = Date.now();
  const view = makeMap($("map"), () => (Date.now() - origin) / 1000), map = view.map;
  let plane: Plane | null = null, follow = false, snap: Snap = "peek", zonesOn = false, zonesAuto = "", detailsOn = kept(DETAILS) !== "off";
  const back = opts.history && backSteps(opts.history, () => (plane ? 1 : 0) + ($("search").hidden ? 0 : 1), () => { if ($("search").hidden) select(null); else closeSearch(); });
  if (back) window.addEventListener("popstate", (e) => back.popped(e.state));
  let notes: (TrackNote & { mx: number; my: number })[] = [], shownFlight: Flight | null = null, shownPlan: { points: { lon: number; lat: number }[] } | null = null, shownRest = -1, seenPlane = false;

  // ── planes around the view, worked out in their own thread ──
  const fleet = makeFleet((f) => {
    if (f) { view.setFleet(f); set("count", `${f.up.toLocaleString("en-US")} planes in the air here`); }
    else set("count", "No connection to the plane feed. Trying again.");
    $("count").classList.toggle("bad", !f);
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
  let box = { w: 0, h: 0, sat: 0, snaps: { peek: 0, half: 0, full: 0 } as Record<Snap, number> };
  const measure = () => {
    const h = window.innerHeight, sat = cssPx("--sat"), full = h - sat - 8, peek = STRIP + cssPx("--sab");
    box = { w: $("map").clientWidth, h: $("map").clientHeight, sat, snaps: { peek, half: Math.max(peek, Math.min(full, Math.round(h * 0.46))), full } };
  };
  measure();
  const heights = () => box.snaps;
  let sheetH = -1;
  const place = (h: number) => {
    const full = heights().full; if (full !== sheetH) { sheetH = full; sheet.style.height = `${full}px`; }
    sheet.style.transform = plane ? `translateY(${Math.max(0, full - h)}px)` : "translateY(100%)";
    // hidden parts must not be reachable by a screen reader or a stray tap
    const open = !!plane && h > heights().peek + 24, seen = open ? "visible" : "hidden"; if ($("body").style.visibility !== seen) $("body").style.visibility = seen;
    sheet.classList.toggle("strip", !open);
  };
  const setSnap = (s: Snap, move = true) => {
    measure(); snap = s; const h = plane ? heights()[s] : 0; place(h);
    $("body").style.paddingBottom = `${Math.max(28, heights().full - h + 28)}px`;
    document.body.classList.toggle("open", !!plane);
    document.documentElement.style.setProperty("--sheet", `${s === "full" ? 0 : h}px`);
    $("find").hidden = $("tools").hidden = $("credit").hidden = !!plane && s === "full"; $("count").hidden = !!plane; $("here").hidden = !plane || s === "full";
    if (s === "peek") $("body").scrollTop = 0;
    if (move && s !== "full") map.easeTo({ padding: { top: 90, bottom: h, left: 0, right: 0 }, duration: 280 });
  };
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
    if (!plane || (e.target as Element).closest("button")) return;
    grab(e.clientY); $("head").setPointerCapture?.(e.pointerId);
  });
  $("head").addEventListener("pointermove", (e) => pull(e.clientY));
  $("head").addEventListener("pointerup", drop); $("head").addEventListener("pointercancel", drop);
  let touch: { y: number; mine: boolean | null } | null = null;
  $("body").addEventListener("touchstart", (e) => { touch = plane && e.touches.length === 1 && !(e.target as Element).closest("#chart") ? { y: e.touches[0].clientY, mine: null } : null; }, { passive: true });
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
  const setFollow = (on: boolean) => { follow = on; $("follow").setAttribute("aria-pressed", String(on)); set("follow", on ? "Following" : "Follow"); $("here").setAttribute("aria-pressed", String(on)); };
  function select(seed: PlaneSeed | null) {
    back?.changed(); plane?.stop(); plane = null; setFollow(false); shownFlight = null; shownPlan = null; view.setRoute([]); notes = []; seenPlane = false;
    if (zonesAuto) { zonesAuto = ""; setZones(false); }
    fleet.hide(seed?.hex.toLowerCase() ?? null); view.focus(!!seed);
    if (!seed) { setSnap("peek"); paintNotes(); return; }
    plane = new Plane(view, get, seed, draw);
    draw(); setSnap("half", false); goTo();
    remember(plane);
  }
  const pad = () => ({ top: 90, bottom: plane && snap !== "full" ? heights()[snap] : 0, left: 0, right: 0 });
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
    map.fitBounds([[w, s], [e, n]], { padding: { top: 40, bottom: 24, left: 66, right: 66 }, pitch: 40, maxZoom: 11, duration: 1400 });
    $("tilt").setAttribute("aria-pressed", "true");
  };
  const setDetails = (on: boolean) => { detailsOn = on; view.showDetails(on); $("details").setAttribute("aria-pressed", String(on)); };
  const setZones = (on: boolean) => { zonesOn = on; view.showZones(on); $("tz").setAttribute("aria-pressed", String(on)); };

  // ── drawing the card ──
  const end = (a: PlanAirport | null, c: string, n: string) => { set(c, airportCode(a) ?? "–"); set(n, a?.name ?? ""); };
  function draw() {
    const p = plane; if (!p) return;
    const now = Date.now(), r = p.row, st = p.planState, plan = st.plan, f = p.flight;
    if (!seenPlane && p.position) goTo();
    const ty = typeInfo(p.type).label;
    set("title", p.reg || p.callsign || p.hex.toUpperCase());
    set("sub", [p.callsign && p.callsign !== p.reg ? p.callsign : "", ty].filter(Boolean).join(", ") || "Type not sent");
    // how fresh the position is
    const age = r ? now - r.fixMs : null, lastT = r?.fixMs ?? (f && !p.past ? f.t1 * 1000 : p.trips?.[0] ? p.trips[0].end_t * 1000 : null);
    const cls = !p.liveOk ? "old" : p.live ? "live" : "old";
    if ($("sig").className !== cls) $("sig").className = cls;
    $("sig").lastElementChild!.textContent = p.past && !p.stale ? `Flight on ${placeClockDay(p.past.start_t * 1000, 0, f?.samples[0].lat ?? 0, f?.samples[0].lon ?? 0)}`
      : !p.liveOk ? "No connection. Trying again." : p.live ? (age! < 15_000 ? (r!.on_ground ? "Live, on the ground" : "Live") : `Last position ${ago(age!)}`)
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
    set("etaL", e ? (e.filed ? "Arrives" : "Arrives, estimate") : "Arrives"); set("eta", e ? placeClock(e.shownMs, e.destLat, e.destLon) : "–");
    const went = p.from?.code && p.to?.code ? `${p.from.code} to ${p.to.code}` : p.from?.code ? `From ${p.from.code}` : p.to?.code ? `To ${p.to.code}` : "";
    set("strip", [went, $("alt").textContent, $("spd").textContent].filter((x) => x && x !== "–").join(" · ") || $("sig").lastElementChild!.textContent!);
    // the route
    const has = !!plan && plan.source !== "NONE" && !!(plan.origin || dest) && !(p.past && !p.stale);
    $("route").hidden = !has && st.status !== "none" && st.status !== "error" && st.status !== "loading";
    for (const q of document.querySelectorAll<HTMLElement>("#route .ends,#route .bar")) q.hidden = !has;
    if (has) {
      end(plan!.origin, "oC", "oN"); end(dest, "dC", "dN");
      const dep = departedAt(f, plan!.origin);
      set("oT", dep && plan!.origin ? `Left ${placeClock(dep, plan!.origin.lat, plan!.origin.lon)}` : "");
      set("dT", e && dest ? `${nm(e.remainingKm)} to go` : "");
      const pr = progress(plan!.origin, p.live ? p.position : null, p.live ? p.remainingKm() : null);
      const bar = document.querySelector<HTMLElement>("#route .bar")!; bar.hidden = pr == null;
      if (pr != null) { (bar.children[0] as HTMLElement).style.width = `${pr * 100}%`; (bar.children[1] as unknown as HTMLElement).style.left = `${pr * 100}%`; }
    }
    // from far out only what is still to fly: behind the plane is the track
    const rest = ahead(has ? plan!.points : [], p.live && p.current ? p.position : null);
    if (shownPlan !== (has ? plan : null) || shownRest !== rest.i) {
      shownPlan = has ? plan : null; shownRest = rest.i; let last = NaN;
      view.setRoute(rest.points.map((q): [number, number] => { last = Number.isNaN(last) ? q.lon : q.lon - Math.round((q.lon - last) / 360) * 360; return [last, q.lat]; }));
    }
    const filed = plan?.source === "FILED_FAA";
    set("why", p.past && !p.stale ? "" : st.status === "loading" ? "Looking for its route" : st.status === "error" ? "Couldn't load the route. Trying again."
      : !has ? (/LADD/.test(JSON.stringify(record(plan).honesty ?? "")) ? "Its owner keeps the filed route private." : "No filed route or known route for this plane right now.")
      : `${filed ? "Route filed with the FAA" : plan!.source === "HISTORY_PREDICTED" ? "Predicted from its past flights, not filed" : "Usual route for this flight number, not filed"}${plan!.cruiseAltFt ? `, cruise ${plan!.cruiseAltFt.toLocaleString("en-US")} ft${plan!.cruiseAltEstimated ? " (estimate)" : ""}` : ""}.${plan!.pathEstimated ? " The line itself is an estimate." : ""}${plan!.deviation?.state === "OFF_PLAN" ? " It is off that route now." : ""}`);
    if (p.past && !p.stale) $("route").hidden = true;
    drawTrack(p, f);
    facts(p, now); trips(p);
  }
  function drawTrack(p: Plane, f: Flight | null) {
    if (f !== shownFlight) {
      shownFlight = f; notes = f ? trackNotes(f).map((n) => { const m = mercOf(n.lon, n.lat); return { ...n, mx: m.x, my: m.y }; }) : [];
      const d = f ? profilePaths(f, 320, 92) : { line: "", area: "" };
      $("line").setAttribute("d", d.line); $("area").setAttribute("d", d.area);
      const span = f ? Math.max(1, f.t1 - f.t0) : 1;
      html("tzs", f ? f.crossings.map((c) => `<div class="tz" style="left:${(((c.t - f.t0) / span) * 100).toFixed(2)}%"></div>`).join("") : "");
      html("zones", f ? f.crossings.map((c) => { const q = readingAt(f, c.t); return `<div class="row"><b class="gold">${esc(c.label)}</b><em class="num">${esc(q ? placeClock(c.t * 1000, q.lat, q.lon) : "")}</em></div>`; }).join("") : "");
      $("zonesS").hidden = !f?.crossings.length;
      if (f?.crossings.length && zonesAuto !== p.hex && !zonesOn) { zonesAuto = p.hex; setZones(true); }
    }
    const pin = document.querySelector<HTMLElement>("#chart .pin")!; pin.hidden = !f;
    $("toLive").hidden = p.scrubT == null && (!p.past || p.stale); set("toLive", p.past && p.scrubT == null ? "Back to now" : p.past ? "To the end" : "Back to now");
    if (f) {
      const t = p.scrubT ?? f.t1, s = readingAt(f, t);
      pin.style.left = `${((t - f.t0) / Math.max(1, f.t1 - f.t0)) * 100}%`;
      set("readT", s ? `${placeClock(t * 1000, s.lat, s.lon)}  ${s.gap ? "no altitude sent" : feet(s.altM)}` : "No signal here");
    } else set("readT", "");
    set("trackWhy", p.trackState === "loading" ? "Loading the flown track" : p.trackState === "error" ? "Couldn't load the track. Trying again." : !f ? "No recorded track for this plane yet."
      : `${p.stale && p.past ? `Last flight, ${placeClockDay(f.t0 * 1000, 0, f.samples[0].lat, f.samples[0].lon)}. ` : ""}${duration(f.t1 - f.t0)} recorded${f.gaps.length ? `, with ${f.gaps.length} ${f.gaps.length === 1 ? "stretch" : "stretches"} without signal, dashed on the map` : ""}. ${began(p, f)}Slide to look back.`);
  }
  /** what the line shows of the start: recorded, filed, or not known */
  const began = (p: Plane, f: Flight) => {
    if (p.lead) return `The start wasn't recorded: the dashed line from ${p.from?.code || "the airport"} is an estimate along its ${p.planState.plan?.source === "FILED_FAA" ? "filed" : "usual"} route. `;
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
  const portName = (a: TripPort | null) => a?.id ?? a?.n ?? "";
  const tripName = (t: Trip) => { const a = portName(t.from_airport), b = portName(t.to_airport); return a && b ? `${a} to ${b}` : b ? `To ${b}` : a ? `From ${a}` : "Seen in the air only"; };
  let tripKey = "";
  function trips(p: Plane) {
    const list = (p.trips ?? []).slice(0, 12); $("tripsS").hidden = !!p.trips && !list.length;
    const key = `${p.hex}|${p.past?.start_t}|${list.map((t) => t.start_t).join()}|${!p.trips}`; if (key === tripKey) return; tripKey = key;
    html("trips", !p.trips ? `<div class="msg">Loading past flights</div>` : list.map((t, k) => `<button class="row${p.past === t ? " on" : ""}" data-k="${k}"><div><b>${esc(tripName(t))}</b><span>${esc(new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }).format(t.start_t * 1000))}</span></div><em>${esc(duration(t.duration_s ?? t.end_t - t.start_t))}</em></button>`).join(""));
  }
  $("trips").addEventListener("click", (e) => {
    const b = (e.target as Element).closest<HTMLElement>("[data-k]"), t: Trip | undefined = b ? plane?.trips?.[Number(b.dataset.k)] : undefined;
    if (!t || !plane) return; const p = plane;
    setFollow(false); setSnap("half", false); void p.showTrip(t, true).then(() => { if (plane === p && p.past === t) wholeFlight(); });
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
  $("tz").onclick = () => { zonesAuto = plane?.hex ?? ""; setZones(!zonesOn); };
  $("tilt").onclick = () => { const on = map.getPitch() < 20; map.easeTo({ pitch: on ? 60 : 0, duration: 500 }); $("tilt").setAttribute("aria-pressed", String(on)); };
  $("north").onclick = () => map.easeTo({ bearing: 0, duration: 400 });
  map.on("rotate", () => { const b = map.getBearing(); $("north").hidden = Math.abs(b) < 2; ($("north").firstElementChild as unknown as HTMLElement).style.transform = `rotate(${-b}deg)`; });
  map.on("pitch", () => $("tilt").setAttribute("aria-pressed", String(map.getPitch() >= 20)));
  // Moving the camera ends any gesture that is just starting, so while a finger is on the map
  // the camera isn't moved to keep up with the plane.
  const fingers = new Set<number>();
  $("map").addEventListener("pointerdown", (e) => { fingers.add(e.pointerId); }, true);
  for (const k of ["pointerup", "pointercancel"] as const) window.addEventListener(k, (e) => { fingers.delete(e.pointerId); }, true);
  // one finger moves away from the plane; two fingers only turn, tilt or zoom around it
  map.on("dragstart", (e) => { if (((e.originalEvent as TouchEvent | undefined)?.touches?.length ?? 1) < 2) setFollow(false); });
  view.onPick(async (at) => { const a = at && (await fleet.row(at.seq, at.kind, at.i)); if (a?.icao24) { if (a.icao24 !== plane?.hex) select({ hex: a.icao24, reg: a.registration, callsign: a.callsign, type: a.type, row: a }); } else if (plane && snap !== "peek") setSnap("peek"); });

  // ── search ──
  interface Saved { hex?: string; reg: string; last_seen?: number | null }
  const q = $<HTMLInputElement>("q"); let hits: AdaptedAircraft[] = [], tracked: Saved[] | null = null, message = "", busy = 0;
  const line = (a: string, b: string, c: string, attr: string) => `<button class="row" ${attr}><div><b>${esc(a)}</b><span>${esc(b)}</span></div><em>${esc(c)}</em></button>`;
  let shown: PlaneSeed[] = [];
  const paintSearch = () => {
    const k = cleanQuery(q.value); shown = []; let h = message ? `<div class="msg" role="status">${esc(message)}</div>` : "";
    const add = (s: PlaneSeed, a: string, b: string, c: string) => { shown.push(s); h += line(a, b, c, `data-i="${shown.length - 1}"`); };
    if (k.length >= 2) {
      if (hits.length) h += "<h2>Flying or on the ground now</h2>";
      for (const a of hits) add({ hex: a.icao24!, reg: a.registration, callsign: a.callsign, type: a.type, row: a }, a.registration || a.callsign || a.icao24!, [a.callsign !== a.registration ? a.callsign : "", typeInfo(a.type).label].filter(Boolean).join(", "), a.on_ground ? "On ground" : feet(a.altitude_m));
      if (!hits.some((a) => a.registration.toUpperCase() === k || a.callsign.toUpperCase() === k)) h += line(`Look up ${k}`, "Also checks planes with no signal", "", "data-find");
    } else {
      const rec = readRecent();
      if (rec.length) { h += "<h2>Recent</h2>"; for (const r of rec) add(r, r.reg || r.callsign || r.hex.toUpperCase(), typeInfo(r.type).label || r.callsign, ""); }
      const tr = (tracked ?? []).filter((t) => t?.hex && !rec.some((r) => r.hex === String(t.hex).toLowerCase()));
      if (tr.length) { h += "<h2>Saved on your site</h2>"; for (const t of tr) add({ hex: t.hex!, reg: t.reg }, t.reg, "", t.last_seen ? ago(Date.now() - t.last_seen) : "Not seen yet"); }
      if (!rec.length && !tr.length && !message) h += `<div class="msg">Type a callsign like DAL1243 or a tail number like N843S.</div>`;
    }
    html("hits", h);
  };
  const find = async () => {
    const k = cleanQuery(q.value), r = k.length < 2 ? [] : await fleet.search(k);
    if (cleanQuery(q.value) === k && !$("search").hidden) { hits = r; paintSearch(); }
  };
  const openSearch = () => {
    $("search").hidden = false; back?.changed(); q.value = ""; message = ""; hits = []; paintSearch(); q.focus();
    // until the whole world is in, the planes on screen are searched
    void fleet.everyone().then(find);
    get("/api/data/aircraft/tracked").then((d) => { tracked = list(record(d).planes) as Saved[]; if (!$("search").hidden) paintSearch(); }).catch((e) => console.warn("planes: the saved planes didn't load", e));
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
  $("find").onclick = openSearch; $("back").onclick = closeSearch;
  q.addEventListener("input", () => { message = ""; busy++; void find(); if (cleanQuery(q.value).length < 2) paintSearch(); });
  document.querySelector<HTMLFormElement>("#search form")!.addEventListener("submit", async (e) => {
    e.preventDefault(); const k = cleanQuery(q.value), hit = (await fleet.search(k, 1))[0];
    if (hit && (hit.registration.toUpperCase() === k || hit.callsign.toUpperCase() === k)) { closeSearch(); select({ hex: hit.icao24!, reg: hit.registration, callsign: hit.callsign, type: hit.type, row: hit }); } else void lookUp();
  });
  $("hits").addEventListener("click", (e) => {
    const b = (e.target as Element).closest<HTMLElement>("button"); if (!b) return;
    if (b.dataset.find != null) return void lookUp();
    const s = shown[Number(b.dataset.i)]; if (s) { closeSearch(); select(s); }
  });

  // ── notes along the track ──
  const pool = Array.from({ length: 14 }, () => { const e = document.createElement("div"); e.className = "note"; e.style.display = "none"; $("notes").append(e); return e; });
  function paintNotes() {
    const { w, h, sat } = box, taken: [number, number, number, number][] = []; let k = 0;
    const floor = h - (plane ? (snap === "full" ? h : heights()[snap]) : 0);
    const put = (x: number, y: number, text: string, cls: string) => {
      const wd = text.length * 6.8 + 14, b: [number, number, number, number] = [x - wd / 2, y - 24, x + wd / 2, y - 4];
      // never over the search bar, the buttons, the sheet or another note
      if (k >= pool.length || b[0] < 4 || b[2] > w - 4 || b[1] < sat + 66 || b[3] > floor || (b[2] > w - 64 && b[1] < sat + 240)) return;
      if (taken.some((t) => b[0] < t[2] && b[2] > t[0] && b[1] < t[3] && b[3] > t[1])) return;
      taken.push(b); const e = pool[k++], c = `note ${cls}`; if (e.className !== c) e.className = c; if (e.textContent !== text) e.textContent = text;
      if (e.style.display) e.style.display = ""; e.style.transform = `translate(${b[0].toFixed(1)}px,${b[1].toFixed(1)}px)`;
    };
    if (plane) {
      const m = view.track.getMarker();
      if (m) { const s = view.track.projectToScreen(m.mercX, m.mercY, m.altM, w, h); if (s) put(s.x, s.y - 16, plane.reg || plane.callsign || plane.hex.toUpperCase(), "plane"); }
      for (const kind of ["zone", "start", "hour"]) for (const n of notes) if (n.kind === kind) { const s = view.track.projectToScreen(n.mx, n.my, n.altM, w, h); if (s) put(s.x, s.y, n.text, kind); }
    }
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

  window.addEventListener("resize", () => setSnap(snap, false));
  const w = window as unknown as { __back(): boolean; __insets(top: number, bottom: number, ime: number): void };
  /** the Android app's back button: true = handled here */
  w.__back = () => { if (!$("search").hidden) { closeSearch(); return true; } if (plane) { if (snap !== "peek") setSnap("peek"); else select(null); return true; } return false; };
  /** bar and keyboard sizes from Android, in CSS pixels */
  w.__insets = (top: number, bottom: number, ime: number) => { const s = document.documentElement.style; s.setProperty("--sat", `${top}px`); s.setProperty("--sab", `${bottom}px`); s.setProperty("--ime", `${ime}px`); setSnap(snap, false); };
  setSnap("peek", false); setDetails(detailsOn);
  if (opts.open) select(opts.open);
  return { select, get plane() { return plane; }, get snap() { return snap; }, fleet, view, openSearch, lookUp, find };
}
