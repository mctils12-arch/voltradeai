// The licence gate every aircraft request path passes before it asks a
// provider (2026-12-06): AIRCRAFT_MODE made binding.
//
// `licenceGate(provider, path, env)` answers "may this path ask this provider
// now?" by the registry's rule (index.ts legacyCallDecision). A refusal is a
// request NOT SENT: it is counted per provider and path, and said once in the
// log per provider and path (Law V: a provider dropped from the chain is said
// loudly, never silently). It holds no secret and sends nothing.
//
// It also holds the reader of the worldwide snapshot's rows-by-provider, which
// globalAircraft.ts registers at boot, so the health block can state what
// commercial mode costs without this folder importing a feed module.

import { legacyCallDecision } from "./index";

/** the request paths that name providers themselves */
export type LicencePath = "viewport" | "gapfill" | "selected" | "sweep-failover" | "tracked-backup" | "opensky";

const refused = new Map<string, number>(); // `${provider}|${path}` -> requests not sent
const said = new Set<string>();

/** May `path` ask `provider` under `env`? Counts and (once) logs a refusal. */
export function licenceGate(provider: string, path: LicencePath, env: NodeJS.ProcessEnv = process.env, requests = 1): boolean {
  const d = legacyCallDecision(provider, env);
  if (d.allowed) return true;
  const k = `${provider}|${path}`;
  refused.set(k, (refused.get(k) ?? 0) + Math.max(0, requests));
  if (!said.has(k)) {
    said.add(k);
    console.error(`[aircraft-licence] ${provider} is not asked by the ${path} path: ${d.reason}`);
  }
  return false;
}

/** Requests not sent because of the licence rule, since boot: provider -> path -> count. */
export function licenceRefusals(): Record<string, Record<string, number>> {
  const out: Record<string, Record<string, number>> = {};
  for (const [k, n] of refused) {
    const [provider, path] = k.split("|");
    (out[provider] ??= {})[path] = n;
  }
  return out;
}

/** tests */
export function resetLicenceRefusals(): void {
  refused.clear();
  said.clear();
}

// ── the worldwide snapshot's rows by provider (registered by globalAircraft.ts) ──

type SourceReader = () => Record<string, number>;
let sourceReader: SourceReader | null = null;
let cached: { at: number; rows: Record<string, number> } | null = null;
/** the snapshot is walked at most this often for the readout */
export const SOURCE_READ_CACHE_MS = 30_000;

export function setAircraftSourceReader(r: SourceReader | null): void {
  sourceReader = r;
  cached = null;
}

/** Unregister `r` if it is still the registered reader (a stopped snapshot must not be read). */
export function clearAircraftSourceReader(r: SourceReader): void {
  if (sourceReader === r) setAircraftSourceReader(null);
}

/** Rows in the worldwide snapshot by provider key; null when no snapshot is
 *  registered (tests, a boot in progress) or the read failed. */
export function aircraftRowsBySource(now: number = Date.now()): Record<string, number> | null {
  if (!sourceReader) return null;
  if (cached && now - cached.at >= 0 && now - cached.at < SOURCE_READ_CACHE_MS) return cached.rows;
  try {
    cached = { at: now, rows: sourceReader() };
    return cached.rows;
  } catch {
    return null;
  }
}
