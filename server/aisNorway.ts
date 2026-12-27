// THIRD AIS SOURCE — ships in Norwegian waters, through BarentsWatch.
//
// WHY THIS PATH (2026-12-27): Kystverket (the Norwegian Coastal Administration)
// publishes this data as an open TCP stream at 153.44.253.27:5631. That was
// built first, went live as v1.0.1803, and never delivered: from Railway every
// connect packet went unanswered (Railway network flows, 21:18Z to 21:20Z), and
// another public project recorded the same on 28 October and 2 and 3 December.
// BarentsWatch, the Norwegian state's ocean data service, serves the same
// Kystverket data over HTTPS. This file replaced the TCP reader.
//
// ACCESS: free; needs a BarentsWatch user with an "AIS client" (id and secret),
// read from BARENTSWATCH_CLIENT_ID and BARENTSWATCH_CLIENT_SECRET. Without
// both, nothing is requested and the source says it is waiting for its key.
//
// COVERAGE: the Norwegian economic zone and the protection zones off Svalbard
// and Jan Mayen. Fishing vessels under 15 m and leisure craft under 45 m are
// left out at the source. It is NOT a worldwide replacement for aisstream.io.
//
// TERMS (barentswatch.no/en/articles/api-terms-and-conditions, read
// 2026-12-27; MONETIZATION TRIPWIRE): commercial use and redistribution are
// allowed with the credit below. They ask to be contacted before high-traffic
// use, which may be charged. So the SERVER asks, once every two minutes, only
// for ships heard since the last answer; a visitor never causes a request.
//
// HONESTY: positions pass through as received. A row without a usable position
// or time is dropped, and "not available" is null, never a guess.
//
// No trading imports (SPINOUT-READY DATA LAYER).

import type { AisFix } from "./aisFeed";

/** BarentsWatch's credit line, with the data's owner and licence */
export const BARENTSWATCH_ATTRIBUTION =
  "Data delivered by BarentsWatch. AIS: Kystverket (Norwegian Coastal Administration), NLOD 2.0";
export const NORWAY_AIS_COVERAGE = "Norwegian economic zone, Svalbard and Jan Mayen";
export const BARENTSWATCH_TOKEN_URL = "https://id.barentswatch.no/connect/token";
export const BARENTSWATCH_LATEST_URL = "https://live.ais.barentswatch.no/v1/latest/combined";

export const NORWAY_POLL_MS = 2 * 60_000;
export const NORWAY_RETRY_MAX_MS = 30 * 60_000;
/** the first request, and one after a long outage, reaches back this far: the map drops older ships anyway */
export const NORWAY_FIRST_WINDOW_MS = 20 * 60_000;
/** asked again on the next poll, so a message that reached them late is not missed */
export const NORWAY_OVERLAP_MS = 60_000;

export interface NorwayKeys { id: string; secret: string }
export function norwayKeys(env: Record<string, string | undefined> = process.env): NorwayKeys | null {
  const id = (env.BARENTSWATCH_CLIENT_ID ?? "").trim(), secret = (env.BARENTSWATCH_CLIENT_SECRET ?? "").trim();
  return id && secret ? { id, secret } : null;
}

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const str = (v: unknown): string | null => (typeof v === "string" && v.trim() ? v.trim() : null);

/** /v1/latest/combined rows -> fixes. Pure. */
export function mapBarentsWatch(rows: unknown, nowMs: number): AisFix[] {
  if (!Array.isArray(rows)) throw new Error("barentswatch: the answer is not a list");
  const out: AisFix[] = [];
  for (const r of rows as Record<string, unknown>[]) {
    const id = num(r?.mmsi), lat = num(r?.latitude), lon = num(r?.longitude);
    // ship stations only: base stations, buoys and aircraft use other MMSI forms
    if (id == null || id < 201_000_000 || id > 775_999_999) continue;
    if (lat == null || lon == null || Math.abs(lat) > 90 || Math.abs(lon) > 180) continue; // 91 / 181 = not available
    const at = Date.parse(String(r.msgtime));
    if (!Number.isFinite(at) || at > nowMs + 60_000) continue;
    const sog = num(r.speedOverGround), cog = num(r.courseOverGround);
    const nav = num(r.navigationalStatus), type = num(r.shipType);
    out.push({
      mmsi: String(id), lat, lon,
      sog: sog == null || sog < 0 || sog >= 102.3 ? null : sog,
      cog: cog == null || cog < 0 || cog >= 360 ? null : cog,
      name: str(r.name), shiptype: type != null && type > 0 ? type : null, destination: str(r.destination),
      navStatus: nav != null && nav >= 0 && nav <= 14 ? nav : null,
      at: Math.floor(at / 1000),
    });
  }
  return out;
}

export interface NorwaySourceStatus {
  status: "ok" | "error" | "never" | "awaiting_key";
  /** ships heard in the last 20 minutes */
  count: number;
  last_ok_at?: number;
  error?: string;
}
export interface NorwayFeedDeps {
  keys: NorwayKeys | null;
  onFixes: (f: AisFix[]) => void;
  fetchImpl?: typeof fetch;
  now?: () => number;
  log?: (m: string) => void;
}

/** Poll for good. `poll` is one round (tests call it); `stop` ends it. */
export function startNorwayAis(deps: NorwayFeedDeps): { status: () => NorwaySourceStatus; poll: () => Promise<void>; stop: () => void } {
  const now = deps.now ?? Date.now;
  const doFetch = deps.fetchImpl ?? fetch;
  const log = deps.log ?? ((m: string) => console.error(m));
  const seen = new Map<string, number>();
  let token = "", tokenUntil = 0, newest = 0, lastOk = 0, failures = 0, error: string | undefined;
  let timer: ReturnType<typeof setTimeout> | null = null, stopped = !deps.keys;

  // an error names the step and the HTTP status only: never the id, the secret or an answer's body
  async function getToken(k: NorwayKeys): Promise<string> {
    if (token && now() < tokenUntil) return token;
    const res = await doFetch(BARENTSWATCH_TOKEN_URL, {
      method: "POST", headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({ grant_type: "client_credentials", scope: "ais", client_id: k.id, client_secret: k.secret }).toString(),
      signal: AbortSignal.timeout(15_000),
    });
    if (!res.ok) throw new Error(`barentswatch sign-in ${res.status}${res.status === 400 || res.status === 401 ? ": check BARENTSWATCH_CLIENT_ID and BARENTSWATCH_CLIENT_SECRET" : ""}`);
    const j = await res.json() as { access_token?: unknown; expires_in?: unknown };
    if (typeof j.access_token !== "string" || !j.access_token) throw new Error("barentswatch sign-in: no token in the answer");
    token = j.access_token;
    tokenUntil = now() + Math.max(60, (num(j.expires_in) ?? 3600) - 120) * 1000;
    return token;
  }

  async function poll(): Promise<void> {
    if (!deps.keys) return;
    try {
      const t = await getToken(deps.keys);
      const since = Math.max(newest - NORWAY_OVERLAP_MS, now() - NORWAY_FIRST_WINDOW_MS);
      const q = new URLSearchParams({ since: new Date(since).toISOString(), modelType: "Full", modelFormat: "Json" });
      const res = await doFetch(`${BARENTSWATCH_LATEST_URL}?${q}`, {
        headers: { Authorization: `Bearer ${t}`, "Accept-Encoding": "gzip" }, signal: AbortSignal.timeout(30_000),
      });
      if (res.status === 401 || res.status === 403) token = "";
      if (!res.ok) throw new Error(`barentswatch ships ${res.status}`);
      const fixes = mapBarentsWatch(await res.json(), now());
      for (const f of fixes) {
        newest = Math.max(newest, f.at * 1000);
        seen.set(f.mmsi, Math.max(seen.get(f.mmsi) ?? 0, f.at * 1000));
      }
      deps.onFixes(fixes);
      if (failures) log("[datacore] barentswatch-ais: delivering again");
      lastOk = now(); failures = 0; error = undefined;
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
      if (failures++ === 0) log(`[datacore] barentswatch-ais: ${error}; retrying`); // one line per outage
    }
  }

  const loop = async () => {
    timer = null;
    await poll();
    if (stopped) return;
    timer = setTimeout(loop, Math.min(NORWAY_RETRY_MAX_MS, NORWAY_POLL_MS * 2 ** Math.min(failures, 8)));
    timer.unref?.();
  };
  if (!stopped) void loop();

  return {
    poll,
    stop: () => { stopped = true; if (timer) clearTimeout(timer); timer = null; },
    status: () => {
      if (!deps.keys) return { status: "awaiting_key", count: 0, error: "BARENTSWATCH_CLIENT_ID and BARENTSWATCH_CLIENT_SECRET not set" };
      const cut = now() - NORWAY_FIRST_WINDOW_MS;
      seen.forEach((t, m) => { if (t < cut) seen.delete(m); });
      // an answer that brings no ship is not a working source
      const fresh = lastOk > 0 && now() - lastOk <= 5 * NORWAY_POLL_MS && seen.size > 0;
      return { status: fresh ? "ok" : lastOk || error ? "error" : "never", count: seen.size,
        last_ok_at: lastOk || undefined, error: error ?? (fresh || !lastOk ? undefined : "no ships in the last 20 minutes") };
    },
  };
}
