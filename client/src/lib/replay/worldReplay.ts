// WORLD REPLAY (human directive 2026-12-04): "every single airplane that
// comes online through the entire day is shown and tracked … every single
// ship … the entire world is moving. And you can go back, zoom in, slow it
// down, pause it". The Time Machine replayed ONE kind at a time (aircraft OR
// vessels). The "world" choice runs one FleetReplayController per kind on the
// same map and ONE clock: the first kind leads (its playhead is the clock),
// every other kind follows it frame by frame (FleetReplayController's
// `clock` option). Dated layers already follow the global time axis the
// leader publishes (lib/timeAxis), so imagery moves with the same instant.
//
// Pure module: which kinds a Time Machine choice replays, and each kind's
// GL layer id — testable headless with `npx tsx --test`.

import type { ReplayKind } from "../air/fleetReplayController.js";

export const WORLD_CHOICE = "world";

/** kinds replayed for a Time Machine choice; the FIRST one leads the clock */
export function replayKindsFor(choice: string): ReplayKind[] {
  if (choice === WORLD_CHOICE) return ["aircraft", "vessels"];
  if (choice === "aircraft" || choice === "vessels") return [choice];
  return [];
}

/** one GL layer per kind so two controllers never share a layer id; the
 *  aircraft id stays the one the visual harness already reads */
export function replayLayerId(kind: ReplayKind): string {
  return kind === "aircraft" ? "fleet-replay-3d" : `fleet-replay-3d-${kind}`;
}

/** one status line per kind, in replay order ("812 aircraft · 340 vessels") */
export function worldCountsText(parts: Array<{ kind: ReplayKind; shown: number; seen: number } | null>): string {
  return parts
    .filter((p): p is { kind: ReplayKind; shown: number; seen: number } => !!p)
    .map((p) => `${p.shown} ${p.kind}${p.seen > p.shown ? ` (of ${p.seen})` : ""}`)
    .join(" · ");
}
