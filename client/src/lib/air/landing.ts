// LANDING AT A TIMED AIRPORT (2026-12-28, human request: "show the eta ... and at least at
// clt have the plane shown what runway it landed on"): the words for one plane's landing.
// Data: `landing` in GET /api/data/procedures/runway, or GET /api/data/aircraft/landing/:hex
// (server/arrivalLog.ts). Pure, no React and no map, so the plane page can use it as it is.
// An arrival that has not happened is always "about", with its range; "terminal side" is
// never worded as a gate. Pinned by landing.test.ts.

export interface LandingEstimate { to: "gate" | "ramp" | "side"; words: string; at: number; early: number; late: number; basis: string }
export interface Landing {
  airport: string; state: "on_final" | "taxiing" | "parked" | "landed";
  runway: string; strip: string | null; down_at: number;
  /** [lon, lat] of this runway's two ends, the landing end first */
  line: [[number, number], [number, number]] | null;
  on_side: boolean; parked_at: number | null; place: string | null; taxi_min: number | null;
  usual: string | null; estimate: LandingEstimate | null; honesty: string;
}
const fin = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const str = (v: unknown): string | null => (typeof v === "string" && v ? v : null);
const STATES = new Set(["on_final", "taxiing", "parked", "landed"]);

/** the route's field → a landing; null when it is absent or not in the expected form */
export function parseLanding(raw: unknown): Landing | null {
  const o = raw && typeof raw === "object" ? (raw as Record<string, unknown>) : null;
  if (!o || !STATES.has(String(o.state)) || !str(o.runway) || !fin(o.down_at)) return null;
  const e = o.estimate && typeof o.estimate === "object" ? (o.estimate as Record<string, unknown>) : null;
  const estimate = e && fin(e.at) && fin(e.early) && fin(e.late) && str(e.words)
    ? { to: (e.to === "gate" || e.to === "ramp" ? e.to : "side") as LandingEstimate["to"], words: str(e.words) as string, at: e.at, early: e.early, late: e.late, basis: str(e.basis) ?? "" } : null;
  return {
    airport: str(o.airport) ?? "", state: o.state as Landing["state"], runway: str(o.runway) as string, strip: str(o.strip), down_at: o.down_at,
    line: Array.isArray(o.line) && o.line.length === 2 && o.line.every((p) => Array.isArray(p) && p.length === 2 && p.every(fin)) ? (o.line as Landing["line"]) : null,
    on_side: o.on_side === true,
    parked_at: fin(o.parked_at) ? o.parked_at : null, place: str(o.place), taxi_min: fin(o.taxi_min) ? o.taxi_min : null,
    usual: str(o.usual), estimate, honesty: str(o.honesty) ?? "",
  };
}

const minutes = (ms: number): number => Math.max(0, Math.round(ms / 60_000));
export const agoWords = (ms: number): string => { const m = minutes(ms); return m < 1 ? "just now" : m < 60 ? `${m} min ago` : `${Math.floor(m / 60)} h ${m % 60} min ago`; };

/** The card's lines. `clock` writes a time the way the rest of the card does. */
export function landingLines(l: Landing, now: number, clock: (ms: number) => string): { landed: string; arrival: string | null; estimated: boolean; detail: string | null } {
  const on = `runway ${l.runway}`;
  const strip = l.strip ? l.strip[0].toUpperCase() + l.strip.slice(1) : null;
  if (l.state === "parked" && l.parked_at != null) {
    const where = l.place ? (l.place.startsWith("gate ") ? `At ${l.place}` : `On the ${l.place}`) : "Parked";
    return { landed: `Landed ${clock(l.down_at)} on ${on}`, arrival: `${where} since ${clock(l.parked_at)}`, estimated: false, detail: [l.taxi_min != null ? `${l.taxi_min} min taxi` : null, strip].filter(Boolean).join(". ") || null };
  }
  const landed = l.state === "on_final" ? `Lining up for ${on}, down ${clock(l.down_at)}` : `Landed ${clock(l.down_at)} on ${on}, ${agoWords(now - l.down_at)}`;
  const e = l.estimate;
  // its usual spot, unless the time already names the place
  const spot = l.usual && e?.to !== "ramp" && (l.state === "on_final" || l.state === "taxiing") ? `Usual spot: ${l.usual}` : null;
  if (!e) {
    const side = l.state === "taxiing" && l.on_side ? (l.usual && !/^Concourse/.test(l.usual) ? null : "On the terminal side, taxiing to its gate") : null;
    return { landed, arrival: side ?? spot, estimated: false, detail: [side ? spot : null, strip].filter(Boolean).join(". ") || null };
  }
  const lo = minutes(e.early - l.down_at), hi = Math.max(lo + 1, minutes(e.late - l.down_at));
  // the countdown runs to the middle time; past it the plane is due
  const left = Math.ceil((e.at - now) / 60_000);
  return { landed, arrival: left < 1 ? `${e.words} any minute` : `${e.words} in about ${left} min`, estimated: true, detail: `About ${clock(e.at)}. ${spot ? `${spot}. ` : ""}${strip ? `${strip}. ` : ""}Usually ${lo ? `${lo} to ${hi}` : `under ${hi}`} min, from ${e.basis}` };
}
