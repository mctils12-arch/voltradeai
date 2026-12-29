// canvasSize — how large the map is, without a layout.
//
// WHY. The planned route, the flight track, the aircraft models, the space junk
// and the tag over a followed plane ask the map's canvas for its clientWidth and
// clientHeight on every frame. The browser answers from the page's layout, and
// while a plane is followed the page has just moved the tag, so each frame
// stopped to lay the page out before it could be drawn (3.6 ms a frame at phone
// size on the owner's laptop, 2026-12-28).
//
// WHAT THIS DOES. MapLibre writes the canvas's size itself, in whole CSS pixels,
// as the canvas's own style (map.ts `_resizeCanvas`), and the map canvas has no
// border or padding. The canvas answers with that number. Anything else than a
// plain pixel size there, and the browser is asked as before.

const SIDES = { clientWidth: "width", clientHeight: "height" } as const;

/** Give this map's canvas its size from the style MapLibre writes. Returns undo. */
export function installCanvasSize(map: unknown): () => void {
  const canvas = (map as { getCanvas?(): HTMLCanvasElement } | null)?.getCanvas?.();
  if (!canvas?.style || Object.prototype.hasOwnProperty.call(canvas, "clientWidth")) return () => undefined;
  for (const [ask, side] of Object.entries(SIDES) as [keyof typeof SIDES, "width" | "height"][]) {
    let proto: object | null = Object.getPrototypeOf(canvas), stock: (() => number) | undefined;
    for (; proto && !stock; proto = Object.getPrototypeOf(proto)) stock = Object.getOwnPropertyDescriptor(proto, ask)?.get;
    let text = "", px = 0;
    Object.defineProperty(canvas, ask, {
      configurable: true,
      get(this: HTMLCanvasElement): number {
        const now = this.style[side];
        if (now !== text) { text = now; px = /^\d+px$/.test(now) ? parseInt(now, 10) : 0; }
        return px || (stock ? stock.call(this) : 0);
      },
    });
  }
  return () => { for (const ask of Object.keys(SIDES)) delete (canvas as unknown as Record<string, unknown>)[ask]; };
}
