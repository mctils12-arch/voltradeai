// spaceText: the lettering of the space view's canvas, the page's own (index.css --font-body), so space, the Moon and the
// map read as one instrument. Figures keep one width, so a running height does not shiver.
export const spaceFont = (px: number, weight = 500): string => `${weight} ${px}px Geist, -apple-system, system-ui, sans-serif`;
/** dark-edged text: it reads on bright ground and on black. */
export function edgedText(c: CanvasRenderingContext2D, text: string, x: number, y: number, fill: string): void {
  c.lineJoin = "round"; c.lineWidth = 3; c.strokeStyle = "rgba(4,8,16,0.75)";
  c.strokeText(text, x, y);
  c.fillStyle = fill;
  c.fillText(text, x, y);
}
