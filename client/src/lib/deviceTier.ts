// Device capability tier + adaptive render-fidelity governor.
//
// WHY (live incident 2026-07-21, round 15): a user's machine lost its WebGL
// context outright ("3D rendering lost" banner, blank map) with all layers +
// terrain on — the map must MEASURE what the machine can do and adapt,
// instead of assuming every device can push a 2×-DPR canvas with terrain
// RTT, 10k satellites, and instanced aircraft at 60fps.
//
// HONESTY CONTRACT: adaptation NEVER drops data — every layer stays on and
// every number stays real. The only lever is canvas pixel density
// (map.setPixelRatio): smooth-but-softer beats sharp-but-dead. Every step
// is surfaced to the user (one small mark, see DEVICE_NOTES), never silent.
//
// Two halves, both pure and unit-tested:
//   classifyDevice  — static reading of the machine at startup (GPU class
//                     from the renderer string, RAM, cores) → starting cap.
//   frame governor  — runtime feedback loop on real rAF frame times with
//                     hysteresis; pixels are the last resort, given up only
//                     while that helps, and given back in one step.

export type DeviceTier = "full" | "reduced" | "minimal";

export interface TierReading {
  tier: DeviceTier;
  /** starting cap for map pixelRatio (device may be higher; we never render above this) */
  pixelRatioCap: number;
  /** honest, user-showable reasons for the classification */
  reasons: string[];
}

// Software rasterizers: no GPU at all (VMs, remote desktop, blocklisted
// drivers, corporate lockdowns). Same detection the sky/atmosphere tier
// uses (globeAtmosphere.skyForRenderer).
const SOFTWARE_GL = /swiftshader|llvmpipe|softpipe|software rasterizer|microsoft basic render/i;
// Old low-end integrated GPUs that predate the UHD 620 class — real GPUs,
// but terrain RTT at 2× DPR is beyond them. Deliberately narrow: a wrong
// "full" is recoverable (the governor steps down); a wrong "reduced" would
// permanently soften a capable machine.
const WEAK_IGPU = /intel(\(r\))?\s*(hd|uhd)\s*graphics\s*(4|5)\d\d\b/i;

/** Effective backing-store pixel ratio for a canvas surface: the device's DPR,
 *  clamped to this machine's tier cap.
 *
 *  WHY THIS EXISTS (F-C, 2026-08-14). `datamap.tsx` has always clamped its map
 *  canvas to `tier.pixelRatioCap`, but the two celestial surfaces —
 *  `celestialSky.ts` (a second WebGL2 context) and `spaceFrame.ts` (2D
 *  canvases) — sized their backing stores from raw `devicePixelRatio` and
 *  imported this module not at all. On a 3× phone that is 9× the backing-store
 *  pixels of a 1× surface, for every raster op those files perform.
 *
 *  Reuses the reading `datamap.tsx` already publishes on `__vtDeviceTier` when
 *  present, so all three surfaces agree on one classification rather than
 *  computing three. Falls back to classifying from the caller's own renderer
 *  string (2D canvases have none — they land on the full-tier cap of 2, which
 *  is still a cap).
 *
 *  SCOPE HONESTY: this bounds MEMORY and FILL RATE. It does NOT speed up the
 *  Moon's CPU raycast — that buffer is sized by `patchBufDims()` in CSS pixels
 *  against MOON_PATCH_*_LONG_PX, so it is independent of DPR. See
 *  research/PROGRAM_STATE.md L16. */
export function surfacePixelRatio(renderer = ""): number {
  const dpr = Math.max(1, (globalThis.devicePixelRatio as number | undefined) || 1);
  const shared = (globalThis as { __vtDeviceTier?: TierReading }).__vtDeviceTier;
  if (shared && typeof shared.pixelRatioCap === "number") {
    return Math.max(1, Math.min(dpr, shared.pixelRatioCap));
  }
  const nav = (globalThis as { navigator?: { deviceMemory?: number; hardwareConcurrency?: number } }).navigator;
  const cap = classifyDevice({
    renderer,
    deviceMemoryGB: nav?.deviceMemory,
    cores: nav?.hardwareConcurrency,
    devicePixelRatio: dpr,
  }).pixelRatioCap;
  return Math.max(1, Math.min(dpr, cap));
}

export function classifyDevice(input: {
  renderer: string;
  deviceMemoryGB?: number;
  cores?: number;
  devicePixelRatio: number;
}): TierReading {
  const reasons: string[] = [];
  const dpr = Math.max(1, input.devicePixelRatio || 1);
  if (SOFTWARE_GL.test(input.renderer)) {
    reasons.push("software 3D renderer (no GPU acceleration available)");
    return { tier: "minimal", pixelRatioCap: 1, reasons };
  }
  if (WEAK_IGPU.test(input.renderer)) reasons.push("older integrated graphics");
  if (input.deviceMemoryGB != null && input.deviceMemoryGB <= 4) reasons.push("limited system memory");
  if (input.cores != null && input.cores <= 2) reasons.push("few CPU cores");
  if (reasons.length) return { tier: "reduced", pixelRatioCap: Math.min(dpr, 1.5), reasons };
  // Full tier still caps at 2×: above that, extra canvas pixels are
  // invisible on a map but quadratic in GPU cost (3× phone DPRs).
  return { tier: "full", pixelRatioCap: Math.min(dpr, 2), reasons };
}

// ── frame governor ─────────────────────────────────────────────────────────
// Feedback loop with hysteresis. Inputs are rolling MEDIAN frame times from
// real requestAnimationFrame deltas (what jank feels like), not GPU timers.
// Steps down late and only while it helps, goes back up in one step as soon
// as the map runs well enough, and never flaps: the hold doubles each time.

/** ratio ladder — steps the governor walks; floor 1 keeps text readable */
export const GOV_LADDER = [2, 1.75, 1.5, 1.25, 1] as const;
/** median frame time that counts as overload (~11 fps) */
export const GOV_OVERLOAD_MS = 90;
/** overload must persist this long before a step down */
export const GOV_OVERLOAD_HOLD_MS = 8_000;
/** median frame time that counts as calm (~30+ fps) */
export const GOV_CALM_MS = 30;
/** minimum spacing between any two steps */
export const GOV_COOLDOWN_MS = 10_000;
/** SHARPNESS IS THE LAST RESORT (owner 2026-12-27: "Get rid of this resolution
 *  thing here not a good fix … this would be a last resort"). The overload FLAG
 *  (animation tick-stretch, lean terrain bake) engages at GOV_OVERLOAD_HOLD_MS.
 *  Canvas pixels are touched only when the map is STILL under ~11 fps this much
 *  later, and never during the first load, whose jank is loading, not fill. */
export const GOV_STRETCH_GRACE_MS = 52_000;
export const GOV_BOOT_GRACE_MS = 90_000;
/** a step down is a TRIAL: fewer pixels only help when drawing pixels is what is
 *  slow. After this long the frame time is compared with the one before it … */
export const GOV_TRIAL_MS = 12_000;
/** … and unless it fell to this share of it, the sharpness goes straight back … */
export const GOV_TRIAL_KEEP = 0.8;
/** … and is left alone for this long. */
export const GOV_FUTILE_MS = 600_000;
/** good enough to be sharp again (~22 fps): full sharpness, in one step, after a
 *  hold that doubles each time the map has to come down again (no flapping). The
 *  old rule wanted 33 fps for a minute per notch, so a map running at 20 to 30 fps
 *  stayed soft for good. */
export const GOV_SHARP_MS = 45;
export const GOV_SHARP_HOLD_MS = 15_000;
export const GOV_SHARP_HOLD_MAX_MS = 240_000;

export interface GovState {
  /** current applied ratio */
  ratio: number;
  /** ceiling: the device's classified cap — never exceeded on step-up */
  ceil: number;
  startedAt: number;
  overloadSince: number | null;
  calmSince: number | null;
  /** when the frame time last became good enough to be sharp */
  sharpSince: number | null;
  lastStepAt: number;
  /** the step down being judged */
  trial: { from: number; medianMs: number; at: number } | null;
  /** no step down before this (the last one did not help) */
  futileUntil: number;
  /** the hold the next return to full sharpness needs */
  sharpHoldMs: number;
}

/** The window is on a screen of another sharpness (another monitor, or the page zoomed): what the map draws at there.
 *  null: at the screen's own, nothing to override. `ceil` is where the governor starts again. */
export function ratioOn(dpr: number, cap: number): { ceil: number; override: number | null } {
  const ceil = Math.min(dpr || 1, cap);
  return { ceil, override: ceil < (dpr || 1) - 1e-6 ? ceil : null };
}

export function govInit(startRatio: number, now = 0): GovState {
  return {
    ratio: startRatio, ceil: startRatio, startedAt: now, overloadSince: null, calmSince: null, sharpSince: null,
    lastStepAt: now, trial: null, futileUntil: 0, sharpHoldMs: GOV_SHARP_HOLD_MS,
  };
}

export interface GovDecision {
  state: GovState;
  /** when set, apply this ratio to the map and start a fresh sample window */
  apply?: number;
  why?: "overload" | "no help" | "sharp again";
}

const nextDown = (r: number): number | null => {
  for (const step of GOV_LADDER) if (step < r - 1e-6) return step;
  return null;
};

export function govStep(st: GovState, medianFrameMs: number, now: number): GovDecision {
  const s: GovState = { ...st };
  // classify the instant
  if (medianFrameMs > GOV_OVERLOAD_MS) {
    s.overloadSince = s.overloadSince ?? now;
    s.calmSince = null;
  } else if (medianFrameMs < GOV_CALM_MS) {
    s.calmSince = s.calmSince ?? now;
    s.overloadSince = null;
  } else {
    // between bands: neither trend accumulates
    s.overloadSince = null;
    s.calmSince = null;
  }
  s.sharpSince = medianFrameMs < GOV_SHARP_MS ? s.sharpSince ?? now : null;
  const to = (ratio: number, why: GovDecision["why"]): GovDecision => {
    s.ratio = ratio;
    s.lastStepAt = now;
    s.overloadSince = null; // each further step waits out its own full hold
    return { state: s, apply: ratio, why };
  };
  if (s.trial && now - s.trial.at >= GOV_TRIAL_MS) {
    const { from, medianMs } = s.trial;
    s.trial = null;
    if (medianFrameMs > medianMs * GOV_TRIAL_KEEP) {
      s.futileUntil = now + GOV_FUTILE_MS;
      return to(from, "no help");
    }
  }
  const cooled = now - s.lastStepAt >= GOV_COOLDOWN_MS;
  if (!cooled || s.trial) return { state: s };
  if (s.overloadSince != null && now - s.overloadSince >= GOV_OVERLOAD_HOLD_MS + GOV_STRETCH_GRACE_MS
    && now - s.startedAt >= GOV_BOOT_GRACE_MS && now >= s.futileUntil) {
    const down = nextDown(s.ratio);
    if (down != null) {
      s.trial = { from: s.ratio, medianMs: medianFrameMs, at: now };
      return to(down, "overload");
    }
  }
  if (s.ratio < s.ceil - 1e-6 && s.sharpSince != null && now - s.sharpSince >= s.sharpHoldMs) {
    s.sharpHoldMs = Math.min(s.sharpHoldMs * 2, GOV_SHARP_HOLD_MAX_MS);
    return to(s.ceil, "sharp again");
  }
  return { state: s };
}

// ── what the map says about itself ──────────────────────────────────────────
// Every adaptation stays visible (the honesty contract above), as one small mark
// that explains itself when pressed. Nothing pops up over the map by itself.
export const DEVICE_NOTES = {
  recovered: "The 3D view crashed and restarted. Terrain height went back to normal to keep it steady; you can raise it again in Map settings.",
  strained: "The 3D view failed twice in a few minutes, so the 3D ground and the sky are off for now to keep the map running. You can turn the 3D ground on again under Layers.",
  software: "This browser is drawing the map without the graphics chip, so heavy layers feel slow. Turning on hardware acceleration in the browser fixes that.",
  capped: "The map is drawn a little softer on this device, which has less graphics power or memory.",
  soft: "The map is drawn a little softer for now, because nothing else kept it moving. It goes back to full sharpness by itself.",
  lean: "What lies on the 3D ground is drawn softer for now to keep the map moving.",
  eased: "Moving objects update less often for now to keep the map moving.",
} as const;
export type DeviceNote = keyof typeof DEVICE_NOTES;
/** the lines the mark shows, in a fixed order; the data line only when something was eased */
export function deviceNoteLines(notes: readonly DeviceNote[]): string[] {
  const on = (Object.keys(DEVICE_NOTES) as DeviceNote[]).filter((k) => notes.includes(k)).map((k) => DEVICE_NOTES[k]);
  return on.length ? [...on, ...(notes.includes("strained") ? [] : ["Every layer and all the data stay on."])] : [];
}

/** median of an array (probe/governor shared helper) */
export function median(xs: readonly number[]): number {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

// ── overload flag ───────────────────────────────────────────────────────────
// Second governor lever, for machines already at the 1× pixel floor (probe
// finding 2026-07-21: terrain render cost ∝ loaded tiles is paid on EVERY
// frame, and animation ticks — aircraft glide etc. — keep the renderer
// awake; a drowning machine needs idle gaps, not more frames). While
// overloaded, animation drivers skip alternate ticks: motion updates at
// half cadence, positions stay exact per poll — a fidelity trade, no data
// loss. Module-level store so render-loop code reads it without React.
let overloadedFlag = false;
export const setOverloaded = (v: boolean): void => { overloadedFlag = v; };
export const isOverloaded = (): boolean => overloadedFlag;

/** derive the overload flag from a governor state + current reading:
 *  ON after overload has held its window; OFF once calm has held 10s */
export function overloadFromState(st: GovState, now: number, prev: boolean): boolean {
  if (st.overloadSince != null && now - st.overloadSince >= GOV_OVERLOAD_HOLD_MS) return true;
  if (st.calmSince != null && now - st.calmSince >= 10_000) return false;
  return prev;
}

/** True when the GPU identity string marks a machine that needs the
 *  conservative shared-memory mitigations (smaller tile cache, etc.).
 *  Intel HD/UHD/Iris are shared-memory integrated parts (Arc is discrete;
 *  Apple/ARM integrated GPUs are not fragile the same way — scoped to
 *  Intel). FAIL-SAFE (repair 2026-08-05, GL-loss case file): an
 *  affirmative "no-webgl" probe means Chrome's GPU process was down at
 *  boot — direct evidence of the fragile-driver state the mitigations
 *  exist for; those machines must get them, not lose them. An unknown
 *  probe ("unavailable", empty) stays non-fragile — fail-safe applies
 *  only to the affirmative dead-GPU read. */
export function isFragileGpu(gpuInfo: string): boolean {
  if (gpuInfo === "no-webgl") return true;
  return /intel/i.test(gpuInfo) && !/\barc\b/i.test(gpuInfo);
}
