// The DESIGN.md theme-token colour values, once, for code that cannot read a
// CSS variable (MapLibre paint properties, canvas-drawn icons). CSS keeps
// using var(--token). A test holds every value equal to client/src/index.css
// and DESIGN.md's "Canonical theme tokens" table, so the copy cannot drift.
//
// Hermetic: no imports. `npx tsx --test client/src/lib/designTokens.test.ts`.

export const DESIGN_TOKEN_VALUE = {
  "--accent": "#4d9fff",
  "--accent-bright": "#7cc4ff",
  "--accent-green": "#4ade80",
  "--accent-red": "#ff5a6e",
  "--accent-orange": "#fbb24c",
  "--accent-purple": "#c084fc",
  "--text-secondary": "#b3c2d8",
  "--text-tertiary": "#6680a0",
} as const;
export type DesignColorToken = keyof typeof DESIGN_TOKEN_VALUE;

export function tokenColor(tok: DesignColorToken): string {
  return DESIGN_TOKEN_VALUE[tok];
}
