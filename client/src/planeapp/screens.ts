// The bar at the bottom and what it opens: the card about the owner's planes on
// the map, the Fleet screen and the Schedule screen.
import { typeInfo } from "@/lib/air/planeIdentity";
import { M_PER_FT } from "@/lib/units";
import { ApiError, httpLeave, list, record, type Fetcher, type Saver } from "./api";
import { MY_FLEET_POLL_MS, carried, filedAhead, flying, legOf, legWords, myFleet, openTrip, pastEnds, pastFlights, portLabel, restsAt, stops, tripState, tripTime, tripWords, type Filed, type Leg, type MyFleet, type MyPlane, type Stop } from "./myFleet";
import { pictureOf, typeOfModel } from "./pictures";
import { ago, duration, feet } from "./data";
import { cleanQuery } from "./fleetCore";
import type { PlaneSeed, Trip } from "./plane";
import { esc, ic, ICON, picture } from "./parts";

export type Tab = "map" | "fleet" | "schedule";
export const SCREENS = `
<section id="mine" aria-label="Your planes" hidden></section>
<section id="fleet" class="sheet" aria-label="My fleet" hidden>
  <div class="grip"></div><div class="top"><h1>My fleet</h1><button id="add" aria-label="Add a plane" aria-expanded="false" hidden>${ic(ICON.plus, 24)}</button></div>
  <form id="addForm" hidden><input id="addReg" placeholder="Tail number" autocomplete="off" autocorrect="off" autocapitalize="characters" spellcheck="false" maxlength="10" aria-label="Tail number to add"><button>Add</button></form>
  <div id="addWhy" class="why" role="status"></div>
  <div id="seg" class="seg" role="group" aria-label="Show"><button data-seg="planes" aria-pressed="true">Planes</button><button data-seg="past" aria-pressed="false">Past flights</button></div>
  <div id="planes" class="scroll"></div>
</section>
<section id="schedule" aria-label="Schedule" hidden><div class="scroll"><h1 id="dayT"></h1><p id="dayS"></p><div id="days" role="group" aria-label="Day"></div><div id="stops"></div></div></section>
<nav id="tabs" aria-label="Main">${([["map", "Map", ICON.globe], ["fleet", "Fleet", ICON.plane], ["schedule", "Schedule", ICON.cal]] as const).map(([k, n, i]) => `<button data-tab="${k}"${k === "map" ? ' aria-current="page"' : ""}>${ic(i)}<span>${n}</span></button>`).join("")}</nav>`;

const DAY = 86_400_000, PLAN_MS = 5 * 60_000, MAX_ASK = 24;
const at = (ms: number, o: Intl.DateTimeFormatOptions): string => new Intl.DateTimeFormat("en-US", o).format(ms);
export const clock = (ms: number): string => at(ms, { hour: "numeric", minute: "2-digit" });
const dayStart = (ms: number, plus = 0): number => { const d = new Date(ms); return new Date(d.getFullYear(), d.getMonth(), d.getDate() + plus).getTime(); };
export const dayWord = (ms: number, now: number): string => (ms >= dayStart(now) && ms < dayStart(now, 1) ? "Today" : ms >= dayStart(now, -1) && ms < dayStart(now) ? "Yesterday" : at(ms, { month: "short", day: "numeric" }));
/** the model name without its maker: Falcon 7X */
export const modelName = (type: string): string => { const t = typeInfo(type); return t.model ?? t.label; };

export interface ScreensDeps {
  get: Fetcher; save?: Saver;
  /** a plane was tapped: open it, with that flight when one was tapped */
  open(seed: PlaneSeed, trip?: Trip): void;
  /** the screen or the list changed */
  tab(t: Tab): void; changed(): void;
  kept(key: string): string | null; keep(key: string, v: string): void;
}
const TYPES = "plane-types";
export function startScreens(d: ScreensDeps) {
  const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
  const html = (id: string, v: string) => { const e = $(id) as HTMLElement & { _h?: string }; if (e._h !== v) { e._h = v; e.innerHTML = v; } };
  let tab: Tab = "map", /** the card on the map is pulled up */ wide = false, mineH = 0, mine: MyFleet = null, state: "loading" | "ok" | "error" = "loading", flightsIn = false, seg: "planes" | "past" = "planes", day = 0, timer: ReturnType<typeof setTimeout> | undefined;
  const legs = new Map<string, Leg | null>(), plans = new Map<string, { at: number; answer: unknown }>(), filed = new Map<string, Filed | null>();
  let types: Record<string, string> = {}; try { types = record(JSON.parse(d.kept(TYPES) || "{}")) as Record<string, string>; } catch { types = {}; }
  const learn = (hex: string, type: string) => { if (type && types[hex] !== type) { types[hex] = type; d.keep(TYPES, JSON.stringify(types)); } };

  // ── the list ──
  let tracked: unknown = null, history: unknown = null;
  /** opened from the Flight Department app: the list can be read here, not changed */
  const readOnly = () => mine !== null && record(tracked).read_only === true;
  const build = () => { mine = myFleet(tracked, history, (hex) => types[hex] ?? ""); };
  const load = async (): Promise<void> => {
    clearTimeout(timer);
    try {
      tracked = await d.get("/api/data/aircraft/tracked"); state = "ok"; build(); paint();
      if (mine?.length) { history = await d.get("/api/data/aircraft/fleet"); flightsIn = true; build(); paint(); await more(); } else flightsIn = true;
    } catch (e) { if (state !== "ok") state = "error"; console.warn("planes: the saved planes didn't load", e); paint(); }
    timer = setTimeout(() => { if (document.hidden) document.addEventListener("visibilitychange", () => void load(), { once: true }); else void load(); }, state === "error" ? 10_000 : MY_FLEET_POLL_MS);
  };
  /** where each one is going or is filed to go, and its type: asked one at a time, and kept for a while */
  const more = async () => {
    for (const p of (mine ?? []).slice(0, MAX_ASK)) {
      if (!p.hex) continue; const now = Date.now(), key = `${p.reg}|${p.state === "air" ? p.callsign : ""}`, held = plans.get(key);
      if (!held || now - held.at > PLAN_MS) try {
        const answer = await d.get(p.state === "air" ? `/api/data/aircraft/plan/${p.hex}${p.callsign ? `?callsign=${encodeURIComponent(p.callsign)}` : ""}` : `/api/data/aircraft/filed/${encodeURIComponent(p.reg)}?hex=${p.hex}`);
        plans.set(key, { at: now, answer });
      } catch (e) { console.warn("planes: one plane's route didn't load", e); }
      if (!types[p.hex]) try {
        const live = p.state === "air" ? record(await d.get(`/api/data/aircraft/live/${p.hex}`)) : {}, f = list(live.fields), row = list(list(live.rows)[0]);
        learn(p.hex, String(row[f.indexOf("type")] ?? "") || typeOfModel(record(record(await d.get(`/api/data/aircraft/entity/${p.hex}`)).entity).model));
      } catch (e) { console.warn("planes: one plane's type didn't load", e); }
      const a = plans.get(key)?.answer; if (p.state === "air") { legs.set(p.reg, legOf(p, a, now)); filed.delete(p.reg); } else { legs.delete(p.reg); filed.set(p.reg, filedAhead(p, a, now)); }
    }
    build(); paint();
  };

  // ── painting ──
  const row = (pic: string, a: string, b: string, c: string, cls: string, e: string, attr: string) => `<button class="plane" ${attr}>${pic}<span class="who"><b class="num">${esc(a)}</b><span>${esc(b)}</span></span><span class="now"><b class="${cls}">${esc(c)}</b><span>${esc(e)}</span></span></button>`;
  const line = (p: MyPlane, now: number): string => {
    const leg = legs.get(p.reg), next = filed.get(p.reg), last = p.flights[0], spot = last ? portLabel(last.to_airport) : "", name = modelName(p.type), k = `data-reg="${esc(p.reg)}"`;
    if (p.state === "air") return row(picture(p.type), p.reg, leg ? legWords(leg) : name || "In the air", "In flight", "go", leg?.landsMs ? `Lands ${clock(leg.landsMs)}` : p.altFt != null ? `${p.altFt.toLocaleString("en-US")} ft` : "", k);
    if (next) return row(picture(p.type), p.reg, `${next.from} to ${next.to}`, "Filed", "", `Leaves ${next.leavesMs < dayStart(now, 1) ? "" : `${dayWord(next.leavesMs, now)}, `}${clock(next.leavesMs)}`, k);
    const seen = p.seenMs ? ago(now - p.seenMs) : "";
    if (p.state === "ground") return row(picture(p.type), p.reg, spot ? `At ${spot}` : name || "On the ground", "On the ground", "", seen && `Seen ${seen}`, k);
    return row(picture(p.type), p.reg, spot ? `Last at ${spot}` : last ? tripWords(last) : name || (flightsIn ? "No flights seen yet" : ""), spot ? "Landed" : p.seenMs ? "Last seen" : name && flightsIn ? "No flights seen yet" : "", "", spot ? dayWord(last!.end_t * 1000, now) : seen, k);
  };
  const mineRow = (p: MyPlane, now: number): string => { const leg = legs.get(p.reg); return row(picture(p.type), p.reg, leg ? legWords(leg) : modelName(p.type), leg?.landsMs ? clock(leg.landsMs) : p.altFt != null ? feet(p.altFt * M_PER_FT) : "In flight", "num", leg?.landsMs ? `lands in ${duration((leg.landsMs - now) / 1000)}` : "", `data-reg="${esc(p.reg)}"`); };
  const signIn = `<div class="empty"><b>Sign in to see your fleet</b><p>Your saved planes show only to you.</p><button class="big" data-signin>Sign in</button></div>`;
  const lent = () => (readOnly() ? `<div class="lent"><p>Opened from the Flight Department app. Sign in to VolTradeAI to add or remove planes.</p><button data-signin>Sign in</button><button data-leave>Sign out here</button></div>` : "");
  function paint() {
    const now = Date.now(), up = flying(mine).sort((a, b) => (legs.get(a.reg)?.landsMs ?? Infinity) - (legs.get(b.reg)?.landsMs ?? Infinity));
    // the card on the map
    const n = up.length, title = mine === null ? "See your fleet here" : !mine.length ? "No planes saved yet" : !n ? "None of your planes are flying" : n === 1 ? "1 of your planes is flying" : `${n} of your planes are flying`;
    html("mine", state === "loading" ? "" : state === "error" ? `<div class="grip"></div><div class="top"><h2>Your planes didn't load</h2></div><p class="why">Trying again.</p>`
      : `<div class="grip"></div><div class="top"><button data-pull aria-expanded="${wide}"><h2>${title}</h2></button>${mine === null ? `<button data-signin>Sign in</button>` : `<button data-go="fleet">Fleet</button>`}</div>`
      + (wide ? up.slice(0, 3).map((p) => mineRow(p, now)).join("") : ""));
    // the Fleet screen
    $("add").hidden = !mine || !d.save || readOnly(); $("seg").hidden = !mine?.length;
    for (const b of document.querySelectorAll<HTMLElement>("#seg button")) b.setAttribute("aria-pressed", String(b.dataset.seg === seg));
    const past = pastFlights(mine);
    html("planes", state === "loading" ? `<div class="msg">Loading your planes</div>` : state === "error" ? `<div class="msg">Can't reach your site. Trying again.</div>` : mine === null ? signIn
      : !mine.length ? `<div class="empty"><b>No planes saved yet</b><p>${readOnly() ? "Sign in to VolTradeAI to add a tail number." : "Tap the plus to add a tail number."}</p></div>${lent()}`
      : seg === "planes" ? mine.map((p) => line(p, now)).join("") + lent()
      : past.length ? past.map(({ plane: p, trip: t }, i) => `<button class="flight" data-past="${i}"><span class="day">${esc(dayWord(t.start_t * 1000, now))}</span><span class="who"><b>${esc(t === openTrip(p) && legs.get(p.reg) ? legWords(legs.get(p.reg)!) : tripWords(t))}</b><span class="num">${esc(p.reg)}</span></span><span class="when">${esc(t === openTrip(p) ? "Flying" : tripTime(t))}</span></button>`).join("")
      : `<div class="msg">${flightsIn ? "No flights recorded for these planes yet." : "Loading past flights"}</div>`);
    paintDay(now);
    const h = tab === "map" ? $("mine").offsetHeight : 0; if (h !== mineH) { mineH = h; document.documentElement.style.setProperty("--mine", `${h}px`); }
    d.changed();
  }
  let shownStops: Stop[] = [];
  function paintDay(now: number) {
    const all = stops(mine, legs, Array.from(filed.values()).filter((x): x is Filed => !!x)), inDay = (k: number) => all.filter((s) => s.t >= dayStart(now, k) && s.t < dayStart(now, k + 1));
    shownStops = inDay(day); const n = shownStops.length, when = day === 0 ? "Today" : day === 1 ? "Tomorrow" : day === -1 ? "Yesterday" : at(dayStart(now, day), { weekday: "long" });
    const text = (id: string, v: string) => { if ($(id).textContent !== v) $(id).textContent = v; };
    text("dayT", mine?.length ? `${when}, ${n || "no"} flight${n === 1 ? "" : "s"}` : "Schedule");
    text("dayS", mine === null && state === "ok" ? "" : "Recorded flights and plans filed with the FAA");
    html("days", !mine?.length ? "" : [-3, -2, -1, 0, 1].map((k) => { const t = dayStart(now, k); return `<button data-day="${k}" aria-pressed="${k === day}"><span>${at(t, { weekday: "short" })}</span><b>${at(t, { day: "numeric" })}</b><span>${inDay(k).length}</span></button>`; }).join(""));
    const card = (s: Stop, i: number) => `<button class="stop" data-stop="${i}"><span class="num">${esc(s.state === "air" && !s.open ? "Now" : clock(s.t))}</span><span class="who"><b>${esc(s.words)}</b><span>${esc([s.reg, modelName(s.type)].filter(Boolean).join(", "))}</span><span class="${s.state === "air" ? "go" : ""}">${s.state === "air" ? `In flight${s.endMs ? `, lands ${clock(s.endMs)}` : ""}${s.open && !s.began ? `. First seen ${clock(s.t)}` : ""}` : s.state === "filed" ? "Filed with the FAA" : esc(s.trip ? tripState(s.trip) : "")}</span></span></button>`;
    html("stops", state === "loading" ? `<div class="msg">Loading</div>` : mine === null ? signIn : !mine.length ? `<div class="empty"><b>No planes saved yet</b><p>Add your planes on the Fleet screen.</p></div>`
      : `${shownStops.map(card).join("") || `<div class="empty"><b>${day > 0 ? "Nothing filed yet" : "No flights"}</b><p>${day > 0 ? "A flight shows here once its plan is filed with the FAA." : day === 0 ? "Nothing flown or filed so far today." : "None recorded that day."}</p></div>`}<p class="note2">${ic(ICON.cal, 18)}<span>Your trip schedule isn't connected yet, so trips that aren't filed don't show.</span></p>`);
  }

  // ── taps ──
  const show = (t: Tab) => {
    tab = t; document.body.dataset.tab = t;
    for (const b of document.querySelectorAll<HTMLElement>("#tabs button")) { if (b.dataset.tab === t) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current"); }
    $("fleet").hidden = t !== "fleet"; $("schedule").hidden = t !== "schedule"; if (t !== "schedule") day = 0;
    if (t !== "fleet") adding(false); paint(); d.tab(t);
  };
  const adding = (on: boolean) => { $("addForm").hidden = !on; $("add").setAttribute("aria-expanded", String(on)); if (!on && $("addWhy").textContent) $("addWhy").textContent = ""; if (on) $("addReg").focus(); };
  const seedOf = (p: MyPlane): PlaneSeed | null => (p.hex ? { hex: p.hex, reg: p.reg, callsign: p.callsign, type: p.type } : null);
  const tap = (e: Event) => {
    const b = (e.target as Element).closest<HTMLElement>("button"); if (!b) return; const x = b.dataset;
    if (x.signin != null) return window.location.assign(`/login?next=${encodeURIComponent("/planeapp/")}`);
    if (x.leave != null) return void httpLeave().then(load).catch((err) => console.warn("planes: signing out here failed", err));
    if (x.pull != null) { if (!pulled) { wide = !wide; paint(); } return; }
    if (x.go) return show(x.go as Tab);
    if (x.tab) return show(x.tab as Tab);
    if (x.seg) { seg = x.seg as typeof seg; return paint(); }
    if (x.day) { day = Number(x.day); return paint(); }
    const f = x.past ? pastFlights(mine)[Number(x.past)] : null, s = x.stop ? shownStops[Number(x.stop)] : null, p = f?.plane ?? mine?.find((q) => q.reg === (x.reg ?? s?.reg)), seed = p && seedOf(p);
    if (seed) d.open(seed, f?.trip ?? s?.trip ?? undefined);
  };
  // pulled up or down by its top, or tapped: the tap that ends a pull doesn't turn it back
  let from: number | null = null, pulled = false;
  $("mine").addEventListener("pointerdown", (e) => { from = e.clientY; pulled = false; });
  $("mine").addEventListener("pointermove", (e) => { if (from == null || Math.abs(e.clientY - from) < 14) return; const up = e.clientY < from; from = null; pulled = true; if (up !== wide) { wide = up; paint(); } });
  for (const k of ["pointerup", "pointercancel"] as const) $("mine").addEventListener(k, () => { from = null; });
  for (const id of ["mine", "fleet", "schedule", "tabs"]) $(id).addEventListener("click", tap);
  $("add").onclick = () => adding($("addForm").hidden);
  const save = async (reg: string, on: boolean): Promise<string> => {
    if (!d.save) return "Saving isn't available here.";
    try { await d.save(reg, on); await load(); return ""; }
    catch (e) { return !(e instanceof ApiError) ? "Can't reach your site. Try again." : e.status === 409 ? "Your list is full. Remove a plane first." : e.status === 400 ? "That isn't a tail number." : e.status === 401 || e.status === 403 ? "Sign in first." : "That didn't save. Try again."; }
  };
  $("addForm").addEventListener("submit", async (e) => {
    e.preventDefault(); const box = $<HTMLInputElement>("addReg"), reg = cleanQuery(box.value); if (reg.length < 2) return;
    $("addWhy").textContent = `Adding ${reg}`; const why = await save(reg, true);
    if (why) $("addWhy").textContent = why; else { box.value = ""; adding(false); }
  });
  void load(); paint();
  return {
    show, save, learn, reload: load, repaint: paint, seedOf, line: (p: MyPlane) => line(p, Date.now()),
    get tab() { return tab; }, get fleet() { return mine; }, get known() { return state === "ok"; }, get readOnly() { return readOnly(); },
    saved: (reg: string) => !!mine?.some((p) => p.reg === reg),
    /** the owner's planes in the air, for the labels on the map */
    tags: () => flying(mine).map((p) => ({ p, at: carried(p, Date.now()), to: legs.get(p.reg)?.to ?? "" })),
    /** and on the Fleet screen the others too, where they stand */
    resting: () => (mine ?? []).flatMap((p) => { const at = p.state === "air" ? null : restsAt(p); return at ? [{ p, at, to: "" }] : []; }),
    get past() { return seg === "past" && pastEnds(mine).length > 0; },
    ends: () => (seg === "past" ? pastEnds(mine) : []),
    stop: () => clearTimeout(timer),
  };
}
