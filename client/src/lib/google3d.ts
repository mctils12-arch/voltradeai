// GOOGLE PHOTOREALISTIC 3D TILES, the client half (server half: server/tiles3dRoutes.ts).
//
// Every request goes through our own routes: the server adds the key and counts the one billable
// request, the ROOT. A root answers for up to three hours of tiles, so the page keeps it in memory
// and re-opening the view costs nothing until it runs out. Google's policies forbid storing the
// tiles themselves (developers.google.com/maps/documentation/tile/policies): nothing is written to
// disk, to R2 or to browser storage.

import { EARTH_EQ_RADIUS_M } from "./celestial/solarSystem";

export const GOOGLE_ROOT = "https://tile.googleapis.com/v1/3dtiles/root.json";
export const ROOT_TTL_MS = 2.5 * 3600_000; // Google allows 3 h; leave room for a long look
export const CITY3D_MIN_ZOOM = 13;         // below this the map itself is the better view

interface TileNode { content?: { uri?: string; url?: string }; contents?: Array<{ uri?: string }>; children?: TileNode[];
  geometricError?: number; boundingVolume?: { box?: number[] }; transform?: number[] }

/** The session token Google puts on the first content link of a root answer. */
export function sessionOf(root: { root?: TileNode } | null | undefined): string | null {
  const stack: TileNode[] = root?.root ? [root.root] : [];
  while (stack.length) {
    const t = stack.pop()!;
    for (const c of [t.content, ...(t.contents ?? [])]) {
      const uri = c && ("uri" in c ? c.uri : undefined);
      const q = uri?.split("?")[1];
      const s = q ? new URLSearchParams(q).get("session") : null;
      if (s) return s;
    }
    stack.push(...(t.children ?? []));
  }
  return null;
}

/** Our proxy's address for one Google tile, with the session it belongs to. */
export function tileProxyUrl(googleUrl: string, session: string | null): string {
  const u = new URL(googleUrl);
  u.searchParams.delete("key");
  if (session && !u.searchParams.get("session")) u.searchParams.set("session", session);
  return `/api/data/3dtiles/proxy?u=${encodeURIComponent(u.toString())}`;
}

/** Google's refusal in words the owner can act on. */
export function refusalWords(status: number, body: { error?: string; reason?: string; google?: { http?: number; status?: string | null; reason?: string | null; message?: string | null } } | null): string {
  if (status === 401) return "Sign in again to open Google 3D.";
  if (status === 403) return "Google 3D is open to the site owner only.";
  if (status === 429) return "Google 3D has reached its free limit for now. It opens again when the limit resets.";
  if (status === 503) return "The Google Maps key is not set on the server.";
  const g = body?.google;
  if (g) {
    const said = [g.status, g.reason, g.message].filter(Boolean).join(" · ");
    return `Google refused the request (${g.http ?? "no code"})${said ? `: ${said.replace(/\.$/, "")}` : ""}. ${g.http === 404 ? "In Google Cloud, check that this project has active billing and that Map Tiles API is on" : "Check that Map Tiles API is on for this key in Google Cloud"}.`;
  }
  return `Google 3D did not load (${body?.error ?? status}).`;
}

export class Google3dRefused extends Error {}

interface Root { json: unknown; session: string | null; at: number }
let held: Root | null = null;
let asking: Promise<Root> | null = null; // a remount while the first answer is on its way must not buy a second
export function __clearRoot(): void { held = null; asking = null; }

/** The root answer: held in memory while its session lasts, else one billable request. */
export function googleRoot(fetchImpl: typeof fetch, nowMs: number): Promise<Root> {
  if (held && nowMs - held.at < ROOT_TTL_MS) return Promise.resolve(held);
  asking ??= (async () => {
    try {
      const r = await fetchImpl("/api/data/3dtiles/root", { credentials: "same-origin" });
      if (!r.ok) throw new Google3dRefused(refusalWords(r.status, await r.json().catch(() => null)));
      const json = await r.json();
      held = { json, session: sessionOf(json as { root?: TileNode }), at: nowMs };
      return held;
    } finally { asking = null; }
  })();
  return asking;
}

// THE WAY DOWN. Google's index of the Earth is a chain of small files: each names the next one, and only the
// last ones name the city. The renderer asks for the next only after it has started, unpacked the last one and
// drawn a frame. So the page goes down the chain itself, from the moment the button is pressed. It holds the
// files in memory until the renderer takes them, once each, and drops them when the press or the view ends.
const WAY_FILES = 16; // boxes overlap: a place can lie in two of them

/** A place on the ground in the Earth-centred metres that Google's boxes are in. */
function earthPoint(lat: number, lng: number, h: number): [number, number, number] {
  const la = (lat * Math.PI) / 180, lo = (lng * Math.PI) / 180, e2 = 2 / 298.257 - 1 / 298.257 ** 2;
  const n = EARTH_EQ_RADIUS_M / Math.sqrt(1 - e2 * Math.sin(la) ** 2);
  return [(n + h) * Math.cos(la) * Math.cos(lo), (n + h) * Math.cos(la) * Math.sin(lo), (n * (1 - e2) + h) * Math.sin(la)];
}
/** Is the point inside a 3D Tiles box (its centre, then three half axes)? Every side counts as `slack`
 *  metres longer: our ground height and Google's differ by some tens of metres. */
export function boxHolds(box: number[] | undefined, p: readonly number[], slack = 100): boolean {
  if (box?.length !== 12) return false;
  for (let a = 3; a < 12; a += 3) {
    const long = Math.hypot(box[a], box[a + 1], box[a + 2]);
    const along = (p[0] - box[0]) * box[a] + (p[1] - box[1]) * box[a + 1] + (p[2] - box[2]) * box[a + 2];
    if (Math.abs(along) > long * (long + slack)) return false;
  }
  return true;
}

interface Spot { lat: number; lng: number; ground: number }
class WayDown {
  readonly stop = new AbortController();
  private files = new Map<string, Promise<string | null>>();
  constructor(private fetchImpl: typeof fetch, readonly at: Spot, private enough: number) { void this.go(); }
  /** The file's text, given out once; undefined for a file that is not on the way. */
  take(path: string): Promise<string | null> | undefined {
    const f = this.files.get(path);
    this.files.delete(path);
    return f;
  }
  private async go(): Promise<void> {
    try {
      const root = await googleRoot(this.fetchImpl, Date.now()); // counted once, whatever happens to the press
      this.follow((root.json as { root?: TileNode })?.root, GOOGLE_ROOT, root.session, earthPoint(this.at.lat, this.at.lng, this.at.ground), { left: WAY_FILES });
    } catch { /* the view asks again and says why */ }
  }
  private follow(t: TileNode | undefined, base: string, session: string | null, p: readonly number[], n: { left: number }): void {
    // a box inside a moved frame is not in Earth metres: the renderer finds that part alone
    if (!t || t.transform || this.stop.signal.aborted || (t.boundingVolume?.box && !boxHolds(t.boundingVolume.box, p))) return;
    if ((t.geometricError ?? Infinity) <= this.enough) return; // sharp enough here for the first picture
    for (const c of t.children ?? []) this.follow(c, base, session, p, n);
    const url = t.content?.uri && new URL(t.content.uri, base);
    if (!url || !url.pathname.endsWith(".json") || this.files.has(url.pathname) || n.left-- <= 0) return;
    this.files.set(url.pathname, (async () => {
      try {
        const r = await this.fetchImpl(tileProxyUrl(url.href, session), { credentials: "same-origin", signal: this.stop.signal });
        if (!r.ok) return null;
        const text = await r.text();
        this.follow((JSON.parse(text) as { root?: TileNode }).root, url.href, session, p, n);
        return text;
      } catch { return null; }
    })());
  }
}
let way: WayDown | null = null;

/** The button is pressed: start down to this place. `enough` is the error in metres that the first picture
 *  accepts. A second call for the same place keeps the first one's work. */
export function startWay(fetchImpl: typeof fetch, at: Spot, enough: number): void {
  if (way?.at.lat === at.lat && way.at.lng === at.lng) return;
  endWay();
  way = new WayDown(fetchImpl, at, enough);
}
/** The press slid off the button, or the view has closed: stop what is on its way and let go of the rest. */
export function endWay(): void { way?.stop.abort(); way = null; }

// The renderer gives up on a tile for good after one failed answer, and the ground above it then stays
// the coarse far-away version. A busy answer (ours or Google's) is asked again instead, later each time.
const RETRY_MS = [1000, 3000, 8000];
const busy = (status: number) => status === 429 || status === 502 || status === 503 || status === 504;
const pause = (ms: number, signal?: AbortSignal | null) => new Promise<void>((done, stop) => {
  const t = setTimeout(done, ms);
  signal?.addEventListener("abort", () => { clearTimeout(t); stop(signal.reason); }, { once: true });
});

/** The renderer's fetch hook: root from memory or our route, every tile through our proxy. */
export function google3dFetch(fetchImpl: typeof fetch, onRefused: (words: string) => void, wait = pause) {
  return async (url: string, options: RequestInit = {}): Promise<Response> => {
    try {
      const root = await googleRoot(fetchImpl, Date.now());
      if (url.startsWith(GOOGLE_ROOT)) return new Response(JSON.stringify(root.json), { headers: { "content-type": "application/json" } });
      const text = await way?.take(new URL(url).pathname);
      if (text) return new Response(text, { headers: { "content-type": "application/json" } });
      for (let i = 0; ; i++) {
        const r = await fetchImpl(tileProxyUrl(url, root.session), { ...options, credentials: "same-origin" });
        if (!busy(r.status) || i === RETRY_MS.length) return r;
        await wait(RETRY_MS[i], options.signal);
      }
    } catch (e) {
      if (e instanceof Google3dRefused) onRefused(e.message);
      throw e;
    }
  };
}

/** Every data provider on screen, most used first, once each (Google asks for one line). */
export class Copyrights {
  private n = new Map<string, number>();
  change(line: string | undefined, by: 1 | -1): void {
    for (const c of (line ?? "").split(";").map((s) => s.trim()).filter(Boolean)) {
      const v = (this.n.get(c) ?? 0) + by;
      if (v > 0) this.n.set(c, v); else this.n.delete(c);
    }
  }
  toString(): string { return Array.from(this.n).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).map(([c]) => c).join("; "); }
}

/** A phone: a finger and a short side under 700. A mouse means a computer, however low its window is. */
export function isPhone(w: number, h: number, finger: boolean): boolean { return finger && Math.min(w, h) < 700; }
/** How sharp the view is and what it may hold. The renderer measures `errorTarget` in CSS pixels, not
 *  screen pixels: at 28 a phone was sent towers with no windows and stopped there. The count of pieces
 *  grows with the window's area: at 8 a 2844x1450 window wanted about 2,500 and was half built after
 *  100 s, so a bigger window accepts a little more error and stays near 900. */
export function detailFor(small: boolean, w: number, h: number): { errorTarget: number; pixelRatio: number; maxMB: number } {
  const fit = Math.sqrt((w * h) / 16_000);
  return small ? { errorTarget: Math.max(10, fit), pixelRatio: 2, maxMB: 512 } : { errorTarget: Math.max(8, fit), pixelRatio: 2, maxMB: 1024 };
}
/** How the view loads, one step after the other, each when the one before is done:
 *  1. the first picture: rough, and only what is on screen. The map stays in sight until it is whole;
 *  2. the same with every neighbour: the picture that a move falls back on;
 *  3. sharp, and only what is on screen;
 *  4. the sharp neighbours, then 5. the versions in between, so that a move shows no hole and no blur.
 *  A touch goes straight to the last step, through the second. `error` multiplies the final error in pixels. */
export const LOAD_STEPS = [
  { error: 6, siblings: false, ancestors: false },
  { error: 6, siblings: true, ancestors: true },
  { error: 1, siblings: false, ancestors: false },
  { error: 1, siblings: true, ancestors: false },
  { error: 1, siblings: true, ancestors: true },
] as const;
const FALLBACK = 1, LAST = LOAD_STEPS.length - 1;
export class LoadSteps {
  private step = 0;
  private hurry = false;
  constructor(private tiles: { errorTarget: number; loadSiblings: boolean; loadAncestors: boolean }, private finalError: number) { this.go(0); }
  /** The step's pieces are all here. True when there is a next step to choose pieces for. */
  loaded(): boolean { return this.go(this.hurry && this.step >= FALLBACK ? LAST : this.step + 1); }
  /** The view moves. Without the fallback a move would show bare ground, so that comes first. */
  touched(): boolean { this.hurry = true; return this.step !== FALLBACK && this.go(this.step < FALLBACK ? FALLBACK : LAST); }
  private go(to: number): boolean {
    const s = LOAD_STEPS[to];
    if (!s || (to > 0 && to <= this.step)) return false;
    this.step = to;
    this.tiles.errorTarget = this.finalError * s.error;
    this.tiles.loadSiblings = s.siblings;
    this.tiles.loadAncestors = s.ancestors;
    return true;
  }
}
export const FOV_DEG = 50; // the view's lens, top to bottom
/** The error in metres that the first picture accepts at this distance, for the way down. */
export function firstError(rangeM: number, viewportH: number, finalError: number): number {
  return (finalError * LOAD_STEPS[0].error * rangeM * 2 * Math.tan((FOV_DEG * Math.PI) / 360)) / viewportH;
}
/** Pieces asked for at a time. The road to our server carries them side by side (HTTP/2), the server's limit is
 *  3,000 a minute and Google's 12,000; a whole view is under 1,000. */
export const TOGETHER = 24;
/** The view opens on the map's ground height. It moves to Google's own only when that is this share of the
 *  camera distance away: a move chooses and fetches the pieces again. */
export const GROUND_OFF = 0.03;
/** How far from the middle the ground is looked for, as a share of the camera distance: on a slope of
 *  30 percent that is still less than GROUND_OFF. */
export const GROUND_LOOK = 0.08;

/** When a costly step runs: only after something changed, not sooner than `gapMs` after the last run;
 *  after a costly run it rests `share` times as long as that run took. */
export class Pace {
  dirty = true;
  private last = -Infinity;
  private cost = 0;
  constructor(private gapMs: number, private share = 0) {}
  /** Is it time? A yes uses the change up: one that comes while the step runs counts for the next. */
  take(now: number): boolean {
    if (!this.dirty || this.since(now) < Math.max(this.gapMs, this.cost * this.share)) return false;
    this.dirty = false;
    return true;
  }
  ran(start: number, end: number): void { this.last = end; this.cost = end - start; }
  since(now: number): number { return now - this.last; }
}

/** The map under the view stops drawing until the returned function is called. MapLibre has no pause:
 *  every frame it draws is asked for through `triggerRepaint`. */
export function pauseMap(map: { triggerRepaint(): void }): () => void {
  map.triggerRepaint = () => {};
  return () => {
    delete (map as { triggerRepaint?: () => void }).triggerRepaint; // back to the class's own
    map.triggerRepaint();
  };
}

/** Camera distance (m) that shows about what a map at this zoom shows, inside what 3D is good for. */
export function rangeForZoom(zoom: number, lat: number, viewportH: number): number {
  const mPerPx = (40075016.7 * Math.cos((lat * Math.PI) / 180)) / (512 * 2 ** zoom);
  return Math.min(6000, Math.max(450, mPerPx * viewportH));
}
/** The map zoom that matches a camera distance, for the way back. */
export function zoomForRange(rangeM: number, lat: number, viewportH: number): number {
  const z = Math.log2((40075016.7 * Math.cos((lat * Math.PI) / 180) * viewportH) / (512 * Math.max(1, rangeM)));
  return Math.min(18, Math.max(3, z));
}
