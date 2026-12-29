// GOOGLE PHOTOREALISTIC 3D TILES, the client half (server half: server/tiles3dRoutes.ts).
//
// Every request goes through our own routes: the server adds the key and counts the one billable
// request, the ROOT. A root answers for up to three hours of tiles, so the page keeps it in memory
// and re-opening the view costs nothing until it runs out. Google's policies forbid storing the
// tiles themselves (developers.google.com/maps/documentation/tile/policies): nothing is written to
// disk, to R2 or to browser storage.

export const GOOGLE_ROOT = "https://tile.googleapis.com/v1/3dtiles/root.json";
export const ROOT_TTL_MS = 2.5 * 3600_000; // Google allows 3 h; leave room for a long look
export const CITY3D_MIN_ZOOM = 13;         // below this the map itself is the better view

interface TileNode { content?: { uri?: string; url?: string }; contents?: Array<{ uri?: string }>; children?: TileNode[] }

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
 *  1. the whole view, rough, with every neighbour: the picture that a move falls back on;
 *  2. sharp, and only what is on screen;
 *  3. the sharp neighbours, then 4. the versions in between, so that a move shows no hole and no blur.
 *  A touch goes straight to the last step. `error` multiplies the final error in pixels. */
export const LOAD_STEPS = [
  { error: 3, siblings: true, ancestors: true },
  { error: 1, siblings: false, ancestors: false },
  { error: 1, siblings: true, ancestors: false },
  { error: 1, siblings: true, ancestors: true },
] as const;
export class LoadSteps {
  private step = 0;
  constructor(private tiles: { errorTarget: number; loadSiblings: boolean; loadAncestors: boolean }, private finalError: number) { this.go(0); }
  /** The step's pieces are all here. True when there is a next step to choose pieces for. */
  loaded(): boolean { return this.go(this.step + 1); }
  touched(): boolean { return this.go(LOAD_STEPS.length - 1); }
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
