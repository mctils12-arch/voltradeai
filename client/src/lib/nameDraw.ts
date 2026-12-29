// nameDraw — names and icons on the map: every setting is sent to the graphics chip once, not once a piece.
//
// WHY (owner, 2026-12-28: every layer on, no slowdown). With every layer on, about
// 60 layers of names and icons take 450 to 650 draws a frame. For each of them
// MapLibre builds the same matrices again and walks through some 45 settings to see
// whether one has changed. That is most of what these draws cost.
//
// WHAT THIS DOES. The same draws in the same order with the same settings. What
// holds for a whole layer is set once a layer, what holds for a tile once a tile;
// the second draw of a name (its letters over their outline) changes two settings;
// and where a tile lies on the screen is worked out once a frame, not once a layer.
// nameDraw.test.ts runs both and compares every setting at every draw.
//
// Names along lines, and layers with moving anchors, a shift, or icons mixed into
// their text, go the ordinary way. It reads MapLibre internals, pinned by the test;
// if one is missing the map behaves as stock.

import { sizeAt, type ZoomSize } from "./lineNames.ts";

type Restore = () => void;
const none: Restore = () => undefined;
const EXTENT = 8192;

interface Setting { set(v: unknown): void }
interface Program { program: unknown; failedToCreate?: boolean; fixedUniforms: Record<string, Setting>; terrainUniforms: Record<string, Setting>; projectionUniforms: Record<string, Setting>; binderUniforms: unknown[] }
interface Vao { bind(...a: unknown[]): void }
interface Segment { sortKey?: number; vertexOffset: number; primitiveOffset: number; primitiveLength: number; vaos?: Record<string, Vao> }
interface Config { cacheKey: string; setUniforms(context: unknown, uniforms: unknown[], paint: Values, at: { zoom: number }): void; getPaintVertexBuffers(): unknown[] }
interface Buffers { segments: { get(): Segment[] }; hasVisibleVertices: boolean; programConfigurations: { get(id: string): Config }; layoutVertexBuffer: unknown; indexBuffer: unknown; dynamicLayoutVertexBuffer: unknown; opacityVertexBuffer: unknown }
interface Bucket { text?: Buffers; icon?: Buffers; textSizeData: { kind: "constant" | "source" | "camera" | "composite" }; iconSizeData: Bucket["textSizeData"]; sdfIcons: boolean; iconsInText: boolean; iconsNeedLinear?: boolean; canOverlap: boolean }
interface Atlas { size: [number, number]; bind(filter: number, wrap: number): void }
interface Coord { key: string; overscaledZ: number }
interface Tile { tileID: Coord; tileSize: number; glyphAtlasTexture: Atlas; imageAtlasTexture: Atlas; getBucket(layer: Layer): Bucket | undefined }
interface Constant { constantOr(d: unknown): unknown; isConstant(): boolean }
interface Values { get(name: string): unknown }
interface Layer { id: string; layout: Values; paint: Values; _unevaluatedLayout: { hasValue(name: string): boolean } }
interface TerrainData { depthTexture: unknown; texture: unknown; [name: string]: unknown }
interface Transform { zoom: number; pitch: number; width: number; height: number; cameraToCenterDistance: number; modelViewProjectionMatrix: ArrayLike<number>; clipSpaceToPixelsMatrix: unknown; pixelsToClipSpaceMatrix: unknown; isGlobeRendering?: boolean; getCircleRadiusCorrection(): number; getProjectionData(o: object): Record<string, unknown> }
interface State { set(v: unknown): void }
interface Context { gl: WebGL2RenderingContext; program: State; activeTexture: State; setDepthMode(m: unknown): void; setStencilMode(m: unknown): void; setColorMode(m: unknown): void; setCullFace(m: unknown): void }
interface Options { isRenderingToTexture?: boolean }
type Draw = (p: Painter, tm: Manager, layer: Layer, coords: Coord[], offsets: unknown, options: Options) => void;
interface Manager { map: { showCollisionBoxes?: boolean }; getTile(c: Coord): Tile }
interface Painter {
  context: Context; transform: Transform; renderPass: string; pixelRatio: number; symbolFadeChange: number;
  options: { rotating?: boolean; zooming?: boolean; fadeDuration?: number };
  style: { map: { terrain?: { getTerrainData(c: Coord): TerrainData } | null }; projection?: { transitionState?: number } };
  drawFunctions?: { symbol?: Draw };
  useProgram(name: string, config: Config): Program; colorModeForRenderPass(): unknown; getDepthModeForSublayer(n: number, mask: boolean): unknown;
}

/** MapLibre's names for where a tile lies, and the shader's (projection_program.ts) */
const PLACE = { mainMatrix: "u_projection_matrix", tileMercatorCoords: "u_projection_tile_mercator_coords", clippingPlane: "u_projection_clipping_plane", projectionTransition: "u_projection_transition", fallbackMatrix: "u_projection_fallback_matrix" } as const;
const NO_STENCIL = { test: { func: 0x0207, mask: 0 }, ref: 0, mask: 0, fail: 0x1e00, depthFail: 0x1e00, pass: 0x1e00 };
const BACK_CCW = { enable: true, mode: 0x0405, frontFace: 0x0901 };
/** The placement of a letter's box is in the shader already. */
const AS_IS = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]), ZERO = [0, 0] as const;
const scaled = (s: number) => { const m = new Float32Array(AS_IS); m[0] = m[5] = s; return m; };

/** Where each tile lies on the screen, kept while the camera is the same. */
export function createPlaces(): (tr: Transform, c: Coord, globe: boolean, transition: number) => Record<string, unknown> {
  let of: Transform | null = null, zoom = NaN, step = NaN, round = false;
  const m = new Float64Array(16), kept = [new Map<string, Record<string, unknown>>(), new Map<string, Record<string, unknown>>()];
  return (tr, c, globe, transition) => {
    const now = tr.modelViewProjectionMatrix;
    let same = of === tr && zoom === tr.zoom && step === transition && round === !!tr.isGlobeRendering;
    for (let i = 0; i < 16 && same; i++) same = m[i] === now[i];
    if (!same) { of = tr; zoom = tr.zoom; step = transition; round = !!tr.isGlobeRendering; m.set(now); kept[0].clear(); kept[1].clear(); }
    const map = kept[globe ? 1 : 0];
    let p = map.get(c.key);
    if (!p) map.set(c.key, p = tr.getProjectionData({ overscaledTileID: c, applyGlobeMatrix: globe, applyTerrainMatrix: true }));
    return p;
  };
}

interface Piece { segments: Segment[]; sortKey: number; s: Ready }
interface Ready { program: Program; z: number; buffers: Buffers; config: Config; size: ZoomSize; kind: string; place: Record<string, unknown>; terrain: TerrainData | undefined; atlas: Atlas; filter: number; plane: unknown; coord: unknown; outlined: boolean; sdf: boolean }

const shifted = (layer: Layer, w: string): boolean => { const t = layer.paint.get(`${w}-translate`) as number[]; return !!(t[0] || t[1]); };

/** Can this layer be drawn here? The same for as long as its style stands. */
function ours(layer: Layer, tm: Manager): boolean {
  const has = (n: string) => layer._unevaluatedLayout.hasValue(n), l = layer.layout;
  if (tm.map.showCollisionBoxes || l.get("symbol-placement") !== "point" || has("text-variable-anchor") || has("text-variable-anchor-offset")) return false;
  for (const w of ["text", "icon"]) if (shifted(layer, w) || (l.get(`${w}-pitch-alignment`) === "map" && l.get(`${w}-rotation-alignment`) !== "map")) return false;
  return true;
}

/** Draw the names or the icons of a layer. Null: something here goes the ordinary way (nothing was drawn). */
function prepare(p: Painter, layer: Layer, tiles: [Coord, Tile, Bucket][], isText: boolean, options: Options, places: ReturnType<typeof createPlaces>): Piece[] | null {
  const w = isText ? "text" : "icon", { context, transform: tr } = p, gl = context.gl, flat = layer.layout.get(`${w}-pitch-alignment`) === "map";
  const sorted = !(layer.layout.get("symbol-sort-key") as Constant).isConstant(), outline = (layer.paint.get(`${w}-halo-width`) as Constant).constantOr(1) !== 0;
  const plainIcon = isText || (layer.layout.get("icon-size") as Constant).constantOr(0) === 1, tilted = flat || tr.pitch !== 0;
  const out: Piece[] = [];
  let sort = false, of = "", program: Program | null = null;
  for (const [c, tile, bucket] of tiles) {
    const buffers = isText ? bucket.text : bucket.icon;
    if (!buffers?.segments.get().length || !buffers.hasVisibleVertices) continue;
    if (bucket.iconsInText) return null;
    const data = isText ? bucket.textSizeData : bucket.iconSizeData, size = sizeAt(data, tr.zoom);
    if (!size) return null;
    const config = buffers.programConfigurations.get(layer.id), sdf = isText || bucket.sdfIcons, key = config.cacheKey + sdf;
    if (!program || key !== of) { program = p.useProgram(sdf ? "symbolSDF" : "symbolIcon", config); of = key; }
    const pixel = EXTENT / (tile.tileSize * Math.pow(2, tr.zoom - tile.tileID.overscaledZ));
    const s: Ready = {
      program, z: c.overscaledZ, buffers, config, size, kind: data.kind, sdf, outlined: sdf && outline,
      place: places(tr, c, !options.isRenderingToTexture, p.style.projection?.transitionState ?? 0), terrain: p.style.map.terrain?.getTerrainData(c),
      atlas: isText ? tile.glyphAtlasTexture : tile.imageAtlasTexture,
      filter: isText || sdf || p.options.rotating || p.options.zooming || !plainIcon || bucket.iconsNeedLinear || tilted ? gl.LINEAR : gl.NEAREST,
      plane: flat ? scaled(1 / pixel) : tr.clipSpaceToPixelsMatrix, coord: flat ? scaled(pixel) : tr.pixelsToClipSpaceMatrix,
    };
    if (sorted && bucket.canOverlap) { sort = true; for (const g of buffers.segments.get()) out.push({ segments: [g], sortKey: g.sortKey!, s }); }
    else out.push({ segments: buffers.segments.get(), sortKey: 0, s });
  }
  return sort ? out.sort((a, b) => a.sortKey - b.sortKey) : out;
}

function paint(p: Painter, layer: Layer, pieces: Piece[], isText: boolean, vao: () => Vao): void {
  if (!pieces.length) return;
  const w = isText ? "text" : "icon", { context, transform: tr } = p, gl = context.gl;
  const flat = layer.layout.get(`${w}-pitch-alignment`) === "map", turned = layer.layout.get(`${w}-rotation-alignment`) === "map";
  const width = ((layer.paint.get(`${w}-halo-width`) as Constant).constantOr(null) ?? Infinity) as number;
  const twice = ((layer.layout.get("text-letter-spacing") as Constant).constantOr(0) as number) * 24 < 0 || width > 1;
  context.setDepthMode(p.getDepthModeForSublayer(0, false)); context.setStencilMode(NO_STENCIL); context.setColorMode(p.colorModeForRenderPass()); context.setCullFace(BACK_CCW);
  const known = new Map<Program, number>(); // and the zoom of the tile it was last set for
  let last: Ready | null = null, buffersOf: unknown[] = [], depth: unknown, ground: unknown;
  for (const { segments, s } of pieces) {
    const { program, buffers } = s, u = program.fixedUniforms;
    if (program.failedToCreate) continue;
    if (last?.program !== program) context.program.set(program.program);
    if (!known.has(program)) { // what holds for the whole layer
      u.u_camera_to_center_distance.set(tr.cameraToCenterDistance); u.u_pitch.set(tr.pitch / 360 * 2 * Math.PI); u.u_rotate_symbol.set(+(turned && !flat));
      u.u_aspect_ratio.set(tr.width / tr.height); u.u_fade_change.set(p.options.fadeDuration ? p.symbolFadeChange : 1);
      u.u_is_text.set(+isText); u.u_pitch_with_map.set(+flat); u.u_is_along_line.set(false); u.u_is_variable_anchor.set(false);
      u.u_texture.set(0); u.u_translation.set(ZERO); u.u_pitched_scale.set(tr.getCircleRadiusCorrection());
      if (s.sdf) { u.u_gamma_scale.set(flat ? Math.cos(tr.pitch * Math.PI / 180) * tr.cameraToCenterDistance : 1); u.u_device_pixel_ratio.set(p.pixelRatio); }
    }
    if (last !== s) { // what holds for the tile
      context.activeTexture.set(gl.TEXTURE0);
      s.atlas.bind(s.filter, gl.CLAMP_TO_EDGE);
      if (s.terrain) {
        if (depth !== s.terrain.depthTexture) { depth = s.terrain.depthTexture; context.activeTexture.set(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, depth as WebGLTexture); }
        if (ground !== s.terrain.texture) { ground = s.terrain.texture; context.activeTexture.set(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, ground as WebGLTexture); }
        for (const n in program.terrainUniforms) program.terrainUniforms[n].set(s.terrain[n]);
      }
      for (const f in s.place) program.projectionUniforms[PLACE[f as keyof typeof PLACE]].set(s.place[f]);
      u.u_is_size_zoom_constant.set(+(s.kind === "constant" || s.kind === "source")); u.u_is_size_feature_constant.set(+(s.kind === "constant" || s.kind === "camera"));
      u.u_size_t.set(s.size.uSizeT); u.u_size.set(s.size.uSize); u.u_label_plane_matrix.set(s.plane); u.u_coord_matrix.set(s.coord); u.u_texsize.set(s.atlas.size);
      if (known.get(program) !== s.z) { known.set(program, s.z); s.config.setUniforms(context, program.binderUniforms, layer.paint, { zoom: tr.zoom }); }
      buffersOf = s.config.getPaintVertexBuffers();
    }
    last = s;
    let bound: Segment | null = null;
    const draw = () => {
      for (const g of segments) {
        if (bound !== g) {
          g.vaos ||= {};
          (g.vaos[layer.id] ||= vao()).bind(context, program, buffers.layoutVertexBuffer, buffersOf, buffers.indexBuffer, g.vertexOffset, buffers.dynamicLayoutVertexBuffer, buffers.opacityVertexBuffer, undefined);
          bound = g;
        }
        gl.drawElements(gl.TRIANGLES, g.primitiveLength * 3, gl.UNSIGNED_SHORT, g.primitiveOffset * 6);
      }
    };
    if (s.outlined && twice) { u.u_is_halo.set(1); u.u_is_plain.set(0); draw(); u.u_is_halo.set(0); u.u_is_plain.set(1); draw(); }
    else { if (s.sdf) { u.u_is_halo.set(+s.outlined); u.u_is_plain.set(1); } draw(); }
  }
}

/** Installed after installLineNames(), which has the names along lines. */
export function installNameDraw(map: unknown): Restore {
  const painter = (map as { painter?: Painter } | null)?.painter, fns = painter?.drawFunctions, stock = fns?.symbol;
  if (!painter || !fns || typeof stock !== "function" || typeof painter.useProgram !== "function" || typeof painter.context?.setDepthMode !== "function") return none;
  const places = createPlaces();
  let Kind: (new () => Vao) | null = null; // MapLibre's own class, from the first piece it has drawn
  const learn = (tiles: [Coord, Tile, Bucket][]): void => {
    for (const [, , b] of tiles) for (const q of [b.text, b.icon]) for (const g of q?.segments?.get() ?? []) for (const id in g.vaos) { Kind = g.vaos[id].constructor as new () => Vao; return; }
  };
  const symbol: Draw = (p, tm, layer, coords, offsets, options) => {
    if (p.renderPass !== "translucent" || !ours(layer, tm)) return stock(p, tm, layer, coords, offsets, options);
    const tiles: [Coord, Tile, Bucket][] = [];
    for (const c of coords) { const tile = tm.getTile(c), b = tile.getBucket(layer); if (b) tiles.push([c, tile, b]); }
    if (!tiles.length) return;
    if (!Kind) { stock(p, tm, layer, coords, offsets, options); learn(tiles); return; }
    const wanted = (w: string) => (layer.paint.get(`${w}-opacity`) as Constant).constantOr(1) !== 0;
    const icons = wanted("icon") ? prepare(p, layer, tiles, false, options, places) : [], text = icons && wanted("text") ? prepare(p, layer, tiles, true, options, places) : [];
    if (!icons || !text) return stock(p, tm, layer, coords, offsets, options);
    const make = () => new Kind!();
    paint(p, layer, icons, false, make); paint(p, layer, text, true, make);
  };
  painter.drawFunctions = { ...fns, symbol };
  const mine = painter.drawFunctions;
  return () => { if (painter.drawFunctions === mine) painter.drawFunctions = fns; };
}
