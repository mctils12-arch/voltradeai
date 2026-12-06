// elevationDecode — the terrarium DEM decode, shared by lib/elevation.ts
// (main-thread fallback) and lib/elevationWorker.ts (the normal path). Kept
// in its own module so the worker bundle never imports the module that
// constructs the worker. Pure.

/** terrarium RGB → meters. */
export function terrariumDecode(r: number, g: number, b: number): number {
  return r * 256 + g + b / 256 - 32768;
}

/** Terrarium RGBA pixels → whole metres, row-major size×size. */
export function decodeTerrariumRGBA(px: ArrayLike<number>, size: number): Int16Array {
  const grid = new Int16Array(size * size);
  for (let i = 0, q = 0; i < grid.length; i++, q += 4) grid[i] = Math.round(terrariumDecode(px[q], px[q + 1], px[q + 2]));
  return grid;
}
