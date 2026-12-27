// layerRuntimeStatus.ts — the status a /data layer shows is DERIVED at runtime,
// never read straight off a static string (owner item, 2026-12-16: "Make the
// status the registry/UI shows come from runtime state (key present +
// freshness) rather than a static string, so no layer's label can drift
// again").
//
// WHY: datacore/layers.json declared `vessels` and `fires` "awaiting_key" for
// months after their keys were set in production. /api/data/layers patched
// those two ids by hand, but every other reader of the registry (the landing
// hero's "layers live" count, the analyst's layer list, the coverage report)
// still saw the stale string — and the next key-gated layer (grid_demand,
// grid_generation, weather_temp, weather_wind) declared "live" with nothing
// that would ever say "awaiting API key" if its key went missing.
//
// THE RULE:
//   - the registry's `status` is the DECLARED steady state: live | planned
//     (awaiting_key is a runtime verdict, not a declaration);
//   - a layer that needs a key names it: `requiresEnv: ["EIA_API_KEY"]` (any
//     one of the names present activates it — FIRMS accepts two spellings);
//   - at request time: planned stays planned; a missing key gives
//     awaiting_key with the variable named; a feed-specific health check
//     (vessels socket, trains cache) may then say "down"; otherwise the
//     declared status stands.
//   - freshness is the layer-contract verdict (server/layerContract.ts),
//     already attached as `contract` and shown as the row's age chip; this
//     module records it in `status_basis` rather than building a second
//     freshness system, and does not disable a stale layer's toggle (stale
//     data is still worth seeing, with its age).
//
// Presence only: this module reads whether a variable is non-empty and never
// returns, logs or stores its value.

export type DeclaredStatus = "live" | "awaiting_key" | "planned";
export type RuntimeStatus = DeclaredStatus | "down";

export interface RegistryLayer {
  id: string;
  status: string;
  requiresEnv?: readonly string[];
}

export interface StatusBasis {
  /** the registry's declared status */
  declared: string;
  /** the key gate, when the layer declares one: which names, and whether any is set */
  key?: { env: readonly string[]; present: boolean };
  /** a feed-specific health override decided the status ("down") */
  health?: string;
}

export interface HealthOverride { status: string; status_note?: string }

/** true when at least one of the names is set to a non-empty value */
export function keyPresent(names: readonly string[], env: Record<string, string | undefined>): boolean {
  return names.some((n) => typeof env[n] === "string" && env[n]!.trim().length > 0);
}

/** One layer's runtime status. `health` is the feed-specific check, consulted
 *  only once the key gate has passed (a keyless feed is awaiting its key, not
 *  "down"). */
export function runtimeLayerStatus(
  l: RegistryLayer,
  env: Record<string, string | undefined>,
  health?: () => HealthOverride | null,
): { status: string; status_note?: string; status_basis: StatusBasis } {
  const basis: StatusBasis = { declared: l.status };
  if (l.status === "planned") return { status: "planned", status_basis: basis };
  const names = l.requiresEnv ?? [];
  if (names.length) {
    const present = keyPresent(names, env);
    basis.key = { env: names, present };
    if (!present) {
      return { status: "awaiting_key", status_note: `${names.join(" or ")} not set`, status_basis: basis };
    }
  } else if (l.status === "awaiting_key") {
    // a declared awaiting_key with no key named cannot be checked: say so
    // rather than echo the string (the ratchet in the test forbids this)
    return { status: "awaiting_key", status_note: "no key variable declared for this layer", status_basis: basis };
  }
  const h = health ? health() : null;
  if (h && h.status !== "live") {
    basis.health = h.status;
    return { ...h, status_basis: basis };
  }
  // key present (or none needed): a declared awaiting_key is the stale-string
  // case this module exists for — the layer is live
  // a live layer may still carry a note (part of its coverage is missing)
  return { status: "live", ...(h?.status_note ? { status_note: h.status_note } : {}), status_basis: basis };
}

/** Every layer's runtime status, without mutating the registry objects. */
export function applyRuntimeStatus<T extends RegistryLayer>(
  layers: readonly T[],
  env: Record<string, string | undefined>,
  health: Readonly<Record<string, () => HealthOverride | null>> = {},
): (T & { status: string; status_note?: string; status_basis: StatusBasis })[] {
  return layers.map((l) => ({ ...l, ...runtimeLayerStatus(l, env, health[l.id]) }));
}
