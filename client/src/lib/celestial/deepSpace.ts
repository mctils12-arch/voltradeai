// deepSpace: NASA/JPL's positions for the craft far from Earth, turned into bodies the space frame can draw and the
// card can speak of (owner, 2026-12-29: "can we see other sat far out in space?"). The rows come from our own server
// (server/deepSpace.ts); between two of them the place is a cubic through both places and speeds, which gives JPL's
// rows back to a hundred thousandth of the distance and
// stays within a few ten thousandths in between, at the fast end of the longest loops. Outside the rows there is no place, and the craft is not drawn.
import { KM_PER_MI, getUnits } from "../units";
import type { CardRow } from "../liveCard";
import { CRAFT_ORBITS, between, rowAt, trackFrom, trackTo, type CraftHome, type CraftTrack, type DeepSpaceAnswer } from "@shared/deepSpace";
import { CHECKED, CRAFT_FACTS, STATE_WORDS, type CraftFacts, type CraftState } from "./craftFacts";
import type { SpaceCard } from "./spaceCards";
import type { SpaceBodyDef, Vec3 } from "./spaceFrame";
import { dayNumber } from "./solarSystem";

const DEG = Math.PI / 180;
const LIGHT_KM_S = 299_792.458;
const HOME_NAME: Record<CraftHome, string> = { sun: "the Sun", mercury: "Mercury", earth: "Earth", moon: "the Moon", mars: "Mars", jupiter: "Jupiter" };

/** JPL's axes are those of the year 2000; the frame's turn with the date (solarSystem.ts). Same turn, other way round. */
export function toDateAxes(v: { [i: number]: number }, o: number, timeMs: number): void {
  const a = 3.82394e-5 * dayNumber(timeMs) * DEG, c = Math.cos(a), s = Math.sin(a), x = v[o], y = v[o + 1];
  v[o] = x * c - y * s; v[o + 1] = x * s + y * c;
}

/** Metres from its home at a moment, into out[o..o+2]; a moment outside the rows gives the nearest end. */
export function craftOffsetM(t: CraftTrack, timeMs: number, out: { [i: number]: number }, o = 0): void {
  const s = Math.max(t.rows[0][0], Math.min(t.rows[t.rows.length - 1][0], (timeMs - t.t0) / 1000));
  const i = Math.min(rowAt(t.rows, s), t.rows.length - 2);
  between(t.rows[i], t.rows[i + 1], s, out, o);
  toDateAxes(out, o, timeMs);
  for (let k = 0; k < 3; k++) out[o + k] *= 1000;
}

/** What the frame needs beyond a body's own fields. */
export interface CraftDraw { state: CraftState; track: CraftTrack; fromMs: number; toMs: number }

/** The craft as bodies riding their home, in the list's order. `homePos` gives a home's place (the frame's own). */
export function craftBodies(a: DeepSpaceAnswer, homePos: (id: string, timeMs: number) => Vec3): SpaceBodyDef[] {
  const out: SpaceBodyDef[] = [];
  for (const o of CRAFT_ORBITS) {
    const t = a.craft[o.id], f = CRAFT_FACTS[o.id];
    if (!t || !f || t.rows.length < 2) continue;
    const p = [0, 0, 0];
    out.push({
      id: o.id, name: f.name, radiusKm: (f.halfM ?? 5) / 1000, color: "#9fe3ff", mapAnchor: null,
      parentId: o.home === "sun" ? null : o.home,
      craft: { state: f.state, track: t, fromMs: trackFrom(t), toMs: trackTo(t) },
      ephemeris: (ms) => {
        craftOffsetM(t, ms, p);
        const h = o.home === "sun" ? null : homePos(o.home, ms);
        return { x: (h?.x ?? 0) + p[0], y: (h?.y ?? 0) + p[1], z: (h?.z ?? 0) + p[2] };
      },
    });
  }
  return out;
}

/** "1,084,000 mi", "93.2 million mi", "15.9 billion mi": a length this long is not read to the mile. */
export function farWords(km: number, system = getUnits()): string {
  const v = system === "imperial" ? km / KM_PER_MI : km, u = system === "imperial" ? "mi" : "km";
  if (v >= 1e9) return `${(v / 1e9).toFixed(v >= 1e10 ? 1 : 2)} billion ${u}`;
  if (v >= 1e7) return `${(v / 1e6).toFixed(1)} million ${u}`;
  const step = v >= 1e5 ? 1000 : v >= 1e4 ? 100 : 1;
  return `${(Math.round(v / step) * step).toLocaleString("en-US")} ${u}`;
}

/** "8 h 52 min", "1.3 s". */
export function signalTime(km: number): string {
  const s = km / LIGHT_KM_S;
  if (s < 10) return `${s.toFixed(1)} s`;
  if (s < 90) return `${Math.round(s)} s`;
  const m = Math.round(s / 60);
  return m < 90 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

const day = (ms: number): string => new Date(ms).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });
/** "12 minutes ago", "3 days ago". */
export function ageWords(ms: number): string {
  const min = Math.max(0, Math.round(ms / 60_000)), h = Math.round(min / 60), d = Math.round(h / 24);
  const n = (v: number, w: string): string => `${v} ${w}${v === 1 ? "" : "s"} ago`;
  return min < 90 ? n(min, "minute") : h < 48 ? n(h, "hour") : n(d, "day");
}

export function craftFacts(id: string): CraftFacts | null { return CRAFT_FACTS[id] ?? null; }

/** The card: what it is, who runs it, how far, how long a signal takes, and how old the position is. */
export function craftCard(id: string, a: DeepSpaceAnswer, fromEarthM: number, fromHomeM: number, timeMs: number, nowMs = Date.now()): SpaceCard | null {
  const f = CRAFT_FACTS[id], t = a.craft[id], o = CRAFT_ORBITS.find((c) => c.id === id);
  if (!f || !t || !o) return null;
  const km = fromEarthM / 1000, gone = timeMs > trackTo(t) || timeMs < trackFrom(t);
  const stats = gone ? [] : [{ label: "From Earth", value: farWords(km) }, { label: "Signal takes", value: signalTime(km) }];
  const facts: CardRow[] = [
    { label: "Run by", value: f.who },
    { label: "Left Earth", value: day(Date.parse(`${f.launched}T12:00:00Z`)) },
    ...(gone ? [] : [{ label: `From the middle of ${HOME_NAME[o.home]}`, value: farWords(fromHomeM / 1000) }]),
    ...(f.since && f.state !== "unsure" ? [{ label: "Since then", value: f.since }] : []),
  ];
  const real = Math.abs(timeMs - nowMs) < 120_000;
  return {
    title: f.name,
    subtitle: f.where ?? (o.home === "sun" ? "On its own way round the Sun" : o.home === "earth" ? "Beside the Earth, about a million miles out" : `Around ${HOME_NAME[o.home]}`),
    stats: [...stats, { label: "State", value: STATE_WORDS[f.state] }],
    peek: gone ? STATE_WORDS[f.state] : `${farWords(km)} from Earth · signal ${signalTime(km)}`,
    facts,
    body: `${f.what}${f.state === "unsure" && f.since ? ` ${f.since}.` : ""}\n\n${gone
      ? `NASA's positions for it run from ${day(trackFrom(t))} to ${day(trackTo(t))}, so it is not drawn at the time you have set.`
      : `Its place is NASA's own, worked out from its path for ${real ? "this moment" : "the time you have set"}. The view may squeeze the distances to fit; these figures never are.`}`,
    technical: [
      { label: "Positions", value: a.source },
      { label: "Fetched", value: `${day(t.gotAt)}, ${ageWords(nowMs - t.gotAt)}` },
      { label: "Good until", value: day(trackTo(t)) },
      { label: "State last checked", value: CHECKED },
    ],
  };
}

/** The layer's own line: how many, and how old the oldest position is. */
export function layerLine(a: DeepSpaceAnswer, nowMs = Date.now()): string {
  const t = Object.values(a.craft);
  if (!t.length) return "NASA's positions have not come in yet";
  return `${t.length} craft, positions from ${a.source}, the oldest fetched ${ageWords(nowMs - Math.min(...t.map((c) => c.gotAt)))}`;
}

let answer: { at: number; a: DeepSpaceAnswer } | null = null;
/** Our server's copy, at most once in half an hour per page. */
export async function loadDeepSpace(): Promise<DeepSpaceAnswer | null> {
  if (answer && Date.now() - answer.at < 30 * 60_000) return answer.a;
  try {
    const r = await fetch("/api/data/deep-space");
    if (!r.ok) return answer?.a ?? null;
    const a = await r.json() as DeepSpaceAnswer;
    if (!a?.craft) return answer?.a ?? null;
    answer = { at: Date.now(), a };
    return a;
  } catch { return answer?.a ?? null; }
}
