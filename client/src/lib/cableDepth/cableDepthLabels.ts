// cableDepthLabels - the depths written over the cables, drawn in the map's own
// picture: each text once on a small sheet, then one box a frame for each.
//
// WHY NOT A CANVAS ON TOP: one the size of the window, cleared and written again
// in every frame of a turn, was 1.4 of the 2 ms a frame this layer cost
// (measured 2026-12-28 on the owner's laptop, 1280 x 551 at 1.5).

import { BELT_MARK_FRAG as MARK_FRAG, BELT_MARK_VERT as MARK_VERT } from "../beltCloud/beltShader.ts";
import type { DepthMark } from "./cableDepthModel.ts";

interface Pt { x: number; y: number }
/** one mark's place on the page: its texts top down, its dot on the water and the one on the cable */
export interface DepthLabel { top: Pt; foot: Pt; lines: string[]; y: number }

const LINE_PX = 14;
/** Which marks get a label, and where: none over another, each cable named once, on the first mark that shows. */
export function layoutDepthLabels(marks: readonly DepthMark[], at: (d: DepthMark) => { top: Pt; foot: Pt } | null, depth: (d: DepthMark) => string, w: number, h: number, widthOf: (text: string) => number): DepthLabel[] {
  const out: DepthLabel[] = [], named = new Set<string>(), taken: Array<[number, number, number, number]> = [];
  for (const d of marks) {
    const p = at(d);
    if (!p || p.foot.x < 40 || p.foot.x > w - 40 || p.top.y < 30 || p.foot.y > h - 20) continue;
    const lines = d.name && !named.has(d.name) ? [d.name, depth(d)] : [depth(d)];
    const half = Math.max(...lines.map(widthOf)) / 2 + 6, y = p.top.y - 8 - lines.length * LINE_PX;
    const box: [number, number, number, number] = [p.top.x - half, y, p.top.x + half, p.top.y];
    if (taken.some((t) => t[0] < box[2] && t[2] > box[0] && t[1] < box[3] && t[3] > box[1])) continue;
    taken.push(box); named.add(d.name);
    out.push({ ...p, lines, y });
  }
  return out;
}

const ROW_PX = 20, PAD = 4, DOT_PX = 8;
type Gl = WebGL2RenderingContext;

export class DepthLabels {
  private readonly gl: Gl;
  private readonly program: WebGLProgram;
  private readonly at: Record<string, WebGLUniformLocation | null>;
  private readonly texture: WebGLTexture;
  private readonly words = new Map<string, { row: number; width: number }>();
  private key = "";
  private sheet = { w: 1, h: 1, dpr: 1 };

  constructor(gl: Gl) {
    this.gl = gl;
    const p = (this.program = gl.createProgram()!);
    for (const [type, src] of [[gl.VERTEX_SHADER, MARK_VERT], [gl.FRAGMENT_SHADER, MARK_FRAG]] as const) {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(p, s); gl.deleteShader(s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`cable label program: ${gl.getProgramInfoLog(p)}`);
    this.at = Object.fromEntries(["page", "from", "sides", "words4", "words", "plain", "alpha"].map((n) => [n, gl.getUniformLocation(p, `u_${n}`)]));
    this.texture = gl.createTexture()!;
  }

  widthOf = (text: string): number => this.words.get(text)?.width ?? text.length * 7;

  /** the sheet for these texts: written again only when they, or the screen, change */
  write(names: readonly string[], depths: readonly string[], dpr: number): void {
    const key = `${dpr}|${names.join("|")}||${depths.join("|")}`;
    if (key === this.key) return;
    this.key = key;
    const c = document.createElement("canvas"), pen = c.getContext("2d", { willReadFrequently: true });
    if (!pen) return;
    this.words.clear();
    const rows = [...names.map((t) => ({ t, font: "11px Inter, system-ui, sans-serif", fill: "#a9ecff" })), ...depths.map((t) => ({ t, font: "600 12px Inter, system-ui, sans-serif", fill: "#ffffff" }))];
    let wide = 2 * DOT_PX;
    rows.forEach((r, i) => { pen.font = r.font; const width = pen.measureText(r.t).width; wide = Math.max(wide, width); this.words.set(r.t, { row: i + 1, width }); });
    c.width = Math.ceil((wide + 2 * PAD) * dpr); c.height = Math.ceil((rows.length + 1) * ROW_PX * dpr);
    pen.scale(dpr, dpr);
    // row 0: the dot on the water, the dot on the cable
    pen.fillStyle = "rgba(232,244,255,0.95)"; pen.beginPath(); pen.arc(DOT_PX / 2, DOT_PX / 2, 2, 0, 7); pen.fill();
    pen.fillStyle = "#4df2ff"; pen.beginPath(); pen.arc(DOT_PX * 1.5, DOT_PX / 2, 3.2, 0, 7); pen.fill();
    pen.textBaseline = "middle"; pen.lineJoin = "round"; pen.lineWidth = 3.5; pen.strokeStyle = "rgba(4,10,20,0.85)";
    rows.forEach((r, i) => { const y = (i + 1.5) * ROW_PX; pen.font = r.font; pen.strokeText(r.t, PAD, y); pen.fillStyle = r.fill; pen.fillText(r.t, PAD, y); });
    this.sheet = { w: c.width, h: c.height, dpr };
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.texture);
    for (const f of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, f, gl.LINEAR);
    for (const f of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, f, gl.CLAMP_TO_EDGE);
    gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, c);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  /** over whatever is drawn; w, h: page pixels. Expects blending on and no vertex attributes in use. */
  draw(labels: readonly DepthLabel[], w: number, h: number, alpha: number): void {
    if (!labels.length) return;
    const gl = this.gl, at = this.at, s = this.sheet, dot = w / gl.drawingBufferWidth;
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(this.program);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.uniform1i(at.words, 0); gl.uniform2f(at.page, w, h); gl.uniform1f(at.alpha, alpha); gl.uniform2f(at.plain, 0, 1);
    const box = (x: number, y: number, bw: number, bh: number, sx: number, sy: number): void => {
      gl.uniform2f(at.from, Math.round(x / dot) * dot, Math.round(y / dot) * dot); gl.uniform4f(at.sides, bw, 0, 0, bh);
      gl.uniform4f(at.words4, (sx * s.dpr) / s.w, (sy * s.dpr) / s.h, (bw * s.dpr) / s.w, (bh * s.dpr) / s.h);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    };
    for (const l of labels) {
      box(l.top.x - DOT_PX / 2, l.top.y - DOT_PX / 2, DOT_PX, DOT_PX, 0, 0);
      box(l.foot.x - DOT_PX / 2, l.foot.y - DOT_PX / 2, DOT_PX, DOT_PX, DOT_PX, 0);
      l.lines.forEach((t, i) => {
        const word = this.words.get(t);
        if (word) box(l.top.x - word.width / 2 - PAD, l.y + 7 + i * LINE_PX - ROW_PX / 2, word.width + 2 * PAD, ROW_PX, 0, word.row * ROW_PX);
      });
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  dispose(): void { this.gl.deleteProgram(this.program); this.gl.deleteTexture(this.texture); }
}
