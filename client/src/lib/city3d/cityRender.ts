// The drawn half: buildings as solid shapes inside MapLibre's own GL context and depth buffer.
import {
  BufferAttribute, BufferGeometry, ClampToEdgeWrapping, CustomBlending, DoubleSide, FrontSide, GLSL3, LinearFilter, LinearMipmapLinearFilter, Matrix4, Mesh, OneFactor, PerspectiveCamera,
  RawShaderMaterial, Scene, Sphere, SrcAlphaFactor, Texture, Vector2, Vector3, Vector4, WebGLRenderer, ZeroFactor, type WebGLRenderTarget,
} from "three";
import { DEPTH_FRAG, DEPTH_VERT, FRAG, KIT_MAX, SHADE_FRAG, SHADE_VERT, VERT } from "./buildingShader.ts";
import { splitCamera, type Origin } from "./camera.ts";
import { CityLight } from "./cityLight.ts";
import { KITS } from "./kits.ts";
import type { Looks } from "./looks.ts";
import { LAY_FRAG, noPlan, PhotoSet, photoUniforms, planTarget, PLAN_FRAG, PLAN_VERT, PLAN_W, SEEN_FRAG, SEEN_VERT, type PhotoCam, type PhotoMore, type PhotoNot, type PhotoPictures } from "./photo.ts";
import type { Chunk, MeshTile } from "./meshTile.ts";

const GROW_MS = 450, DETAIL_M = 600, FAR_M = 2400, FIRST_M = 500, MIRROR_M = 1100;

export interface Drawn { meshes: Mesh[]; casters: Mesh[]; firsts: Mesh[]; shade: Mesh | null; plan: WebGLRenderTarget | null; planRows: number; material: RawShaderMaterial; texture: Texture | null; roofPx: number; age: number; bytes: number }

export class CityRender {
  readonly renderer: WebGLRenderer;
  readonly scene = new Scene();
  readonly camera = new PerspectiveCamera();
  private readonly drawn = new Set<Drawn>();
  private readonly exag = { value: 0 };
  private readonly cam = { value: new Vector3() };
  /** how far off glass still mirrors what stands across from it, in metres */
  private readonly mirrorM = { value: MIRROR_M };
  /** what throws shadows, and the ground they fall on */
  private readonly casters = new Scene();
  private readonly ground = new Scene();
  /** the nearest shapes once more, depth only, so the costly look is worked out once for each pixel they cover */
  private readonly first = new Scene();
  private readonly depthOnly: RawShaderMaterial;
  private readonly light: CityLight;
  private readonly heights: RawShaderMaterial;
  private readonly shade: RawShaderMaterial;
  private readonly looks = { uWalls: { value: null as unknown }, uRelief: { value: null as unknown }, uSky: { value: null as unknown }, uHasWalls: { value: 0 }, uMean: { value: Array.from({ length: KIT_MAX }, () => new Vector3(0.3, 0.3, 0.3)) } };
  private readonly kits = { value: Array.from({ length: KIT_MAX }, (_, i) => { const k = KITS[i]; return k ? new Vector4(k.bay, k.floor, k.glass, k.base) : new Vector4(1, 1, 0, -1); }) };
  private photos: PhotoSet | null = null;
  private readonly photoU = photoUniforms();
  private readonly photoOn = { value: 0 };
  private readonly which = { value: 0 };
  private readonly planner: RawShaderMaterial;
  private readonly planSize = { value: new Vector2(1, 1) };
  private readonly planScene = new Scene();
  /** tiles whose walls still wait to learn which photo shows them, nearest last */
  private toPlan: Drawn[] = [];
  private readonly seen: RawShaderMaterial;
  private readonly lay: RawShaderMaterial;
  private readonly none = noPlan();
  private lookBytes = 0;
  private lookTextures: Texture[] = [];
  private disposed = false;

  constructor(gl: WebGL2RenderingContext, readonly origin: Origin, shadowPx = 2048) {
    this.renderer = new WebGLRenderer({ canvas: gl.canvas as HTMLCanvasElement, context: gl, antialias: false });
    this.renderer.autoClear = false;
    this.camera.matrixAutoUpdate = false;
    this.light = new CityLight(shadowPx);
    const raw = (vertexShader: string, fragmentShader: string, uniforms: RawShaderMaterial["uniforms"]) => new RawShaderMaterial({ glslVersion: GLSL3, vertexShader, fragmentShader, uniforms });
    this.heights = raw(DEPTH_VERT, DEPTH_FRAG, { uExag: this.exag }); this.heights.side = DoubleSide;
    this.depthOnly = raw(DEPTH_VERT, DEPTH_FRAG, { uExag: this.exag }); this.depthOnly.colorWrite = false;
    this.shade = raw(SHADE_VERT, SHADE_FRAG, { ...this.light.uniforms, uSky: this.looks.uSky, uExag: this.exag, uCam: this.cam, uPhotoOn: this.photoOn, ...this.photoU });
    this.planner = raw(PLAN_VERT, PLAN_FRAG, { uPlanSize: this.planSize, ...this.photoU }); this.planner.side = DoubleSide; this.planner.depthTest = this.planner.depthWrite = false;
    this.seen = raw(SEEN_VERT, SEEN_FRAG, { uNot: this.photoU.uNot, uNotFor: this.photoU.uNotFor, uWhich: this.which }); this.seen.side = DoubleSide;
    this.lay = raw(SEEN_VERT, LAY_FRAG, { ...this.photoU }); this.lay.side = DoubleSide;
    this.shade.blending = CustomBlending; this.shade.blendSrc = OneFactor; this.shade.blendDst = SrcAlphaFactor; this.shade.blendSrcAlpha = ZeroFactor; this.shade.blendDstAlpha = OneFactor; this.shade.transparent = true; this.shade.depthTest = this.shade.depthWrite = false; this.shade.side = FrontSide;
  }

  get anisotropy(): number { return Math.min(4, this.renderer.capabilities.getMaxAnisotropy()); }
  /** can the graphics card draw from packed pictures (bc7.ts)? Computers can; most phones cannot */
  get packs(): boolean { return this.renderer.extensions.has("EXT_texture_compression_bptc"); }
  /** a slow device keeps the light and the walls, and lets go of the mirrored skyline */
  set simple(on: boolean) { this.mirrorM.value = on ? -600 : MIRROR_M; }
  /** the pictures of the walls have arrived */
  dress(l: Looks): void {
    if (this.disposed) { l.walls.dispose(); l.relief.dispose(); l.sky.dispose(); return; }
    this.looks.uWalls.value = l.walls; this.looks.uRelief.value = l.relief; this.looks.uSky.value = l.sky; this.looks.uHasWalls.value = 1; this.lookBytes = l.bytes; this.lookTextures = [l.walls, l.relief, l.sky];
    l.mean.forEach((m, i) => this.looks.uMean.value[i]?.set(m[0], m[1], m[2]));
  }

  /** A tile's place in the scene: its middle, and its own metre against the scene's. */
  place(x: number, y: number, unitsPerM: number): Matrix4 {
    const w = 2 ** 15, u = this.origin.unitsPerM, s = unitsPerM / u;
    return new Matrix4().makeTranslation(((x + 0.5) / w - this.origin.x) / u, -((y + 0.5) / w - this.origin.y) / u, 0).scale(new Vector3(s, s, 1));
  }

  add(x: number, y: number, tiles: MeshTile[]): Drawn {
    const material = new RawShaderMaterial({
      glslVersion: GLSL3, vertexShader: VERT, fragmentShader: FRAG, side: FrontSide,
      uniforms: { uRoof: { value: null }, uHasRoof: { value: 0 }, uGrow: { value: 0 }, uExag: this.exag, uCam: this.cam, uMirrorM: this.mirrorM, uKit: this.kits, ...this.light.uniforms, ...this.looks, uPhotoOn: this.photoOn, uPlan: { value: this.none }, ...this.photoU },
    });
    const d: Drawn = { meshes: [], casters: [], firsts: [], shade: null, plan: null, planRows: Math.max(0, ...tiles.map((t) => t.planRows ?? 0)), material, texture: null, roofPx: 0, age: 0, bytes: 0 };
    for (const t of tiles) {
      const attrs: Array<[string, BufferAttribute]> = [["position", new BufferAttribute(t.position, 3)], ["uv", new BufferAttribute(t.uv, 2)], ["aGround", new BufferAttribute(t.ground, 1)], ["aNormal", new BufferAttribute(t.normal, 4, true)],
        ["aWall", new BufferAttribute(t.wall, 4, true)], ["aGlass", new BufferAttribute(t.glass, 4, true)], ["aTop", new BufferAttribute(t.high, 1)], ["aMate", new BufferAttribute(t.mate ?? new Float32Array(t.high.length * 4), 4)], ["aPlan", new BufferAttribute(t.plan ?? new Float32Array(t.high.length * 2), 2)], ["aRect", new BufferAttribute(t.rect ?? new Uint16Array(t.high.length * 4), 4)]], index = new BufferAttribute(t.index, 1), at = this.place(x, y, t.unitsPerM);
      d.bytes += t.position.byteLength * 2.6 + t.index.byteLength;
      for (const c of t.chunks) {
        const g = new BufferGeometry();
        for (const [name, a] of attrs) g.setAttribute(name, a);
        g.setIndex(index); g.setDrawRange(c.from, c.all - c.from);
        g.boundingSphere = new Sphere(new Vector3(c.x, c.y, c.top / 2), Math.hypot(c.r, c.top) + c.top * 0.6); // roomy: the ground lift is not in the positions
        const m = new Mesh(g, material), s = new Mesh(g, this.heights), f = new Mesh(g, this.depthOnly);
        m.userData.chunk = s.userData.chunk = c; 
        for (const o of [m, s, f]) { o.matrixAutoUpdate = false; o.matrix.copy(at); }
        d.meshes.push(m); this.scene.add(m); d.casters.push(s); this.casters.add(s); d.firsts.push(f); this.first.add(f);
      }
    }
    if (tiles[0]) {
      const { n, grid, half, unitsPerM } = tiles[0], p = new Float32Array(n * n * 3), ix: number[] = [], g = new BufferGeometry();
      for (let j = 0, k = 0; j < n; j++) for (let i = 0; i < n; i++, k++) { p[k * 3] = (i / (n - 1) * 2 - 1) * half; p[k * 3 + 1] = (j / (n - 1) * 2 - 1) * half; p[k * 3 + 2] = grid[k] / 10; if (i < n - 1 && j < n - 1) ix.push(k, k + 1, k + n + 1, k, k + n + 1, k + n); }
      g.setAttribute("position", new BufferAttribute(p, 3)); g.setIndex(ix); g.boundingSphere = new Sphere(new Vector3(0, 0, 0), half * 1.5 + 2000);
      d.shade = new Mesh(g, this.shade); d.shade.matrixAutoUpdate = false; d.shade.matrix.copy(this.place(x, y, unitsPerM)); this.ground.add(d.shade);
    }
    this.drawn.add(d);
    return d;
  }

  roof(d: Drawn, image: ImageBitmap): void {
    if (this.disposed || !this.drawn.has(d)) { image.close(); return; }
    const t = new Texture(image as unknown as HTMLImageElement);
    t.flipY = false; t.wrapS = t.wrapT = ClampToEdgeWrapping; t.minFilter = LinearMipmapLinearFilter; t.magFilter = LinearFilter; t.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy()); t.needsUpdate = true;
    t.onUpdate = () => image.close();
    this.dropTexture(d);
    d.texture = t; d.roofPx = image.width; d.material.uniforms.uRoof.value = t; d.material.uniforms.uHasRoof.value = 1;
  }

  private dropTexture(d: Drawn): void { d.texture?.dispose(); d.texture = null; }

  remove(d: Drawn): void {
    if (!this.drawn.delete(d)) return;
    for (const m of d.casters) this.casters.remove(m);
    if (d.shade) { this.ground.remove(d.shade); d.shade.geometry.dispose(); }
    for (const m of d.firsts) this.first.remove(m);
    this.light.version++;
    for (const m of d.meshes) { this.scene.remove(m); m.geometry.dispose(); }
    this.dropTexture(d); d.plan?.dispose(); d.material.dispose();
  }

  /** what the photos for the walls take, part of `bytes` */
  get photoBytes(): number { return this.photos?.bytes ?? 0; }
  get bytes(): number { let n = this.light.bytes + this.lookBytes + (this.photos?.bytes ?? 0); for (const d of this.drawn) n += d.bytes + d.roofPx * d.roofPx * 5.4; return n; }

  /** One frame, looking at `at` (mercator). True while something is still rising. */
  draw(mercToClip: ArrayLike<number>, proj: ArrayLike<number>, exaggeration: number, dtMs: number, at: { x: number; y: number }): boolean {
    if (this.disposed) return false;
    const c = splitCamera(mercToClip, proj, this.origin);
    if (!c) return false;
    this.camera.projectionMatrix.fromArray(c.projection);
    this.camera.projectionMatrixInverse.copy(this.camera.projectionMatrix).invert();
    this.camera.matrixWorldInverse.fromArray(c.view);
    this.camera.matrixWorld.copy(this.camera.matrixWorldInverse).invert();
    this.camera.matrix.copy(this.camera.matrixWorld);
    this.cam.value.setFromMatrixPosition(this.camera.matrixWorld);
    this.exag.value = exaggeration;
    let rising = false;
    for (const d of this.drawn) if (d.age < GROW_MS) { d.age += dtMs; const k = Math.min(1, d.age / GROW_MS); if (k === 1) this.light.version++; d.material.uniforms.uGrow.value = 1 - (1 - k) ** 3; rising = true; }
    const fx = (at.x - this.origin.x) / this.origin.unitsPerM, fy = -(at.y - this.origin.y) / this.origin.unitsPerM, away = this.cam.value.distanceTo(new Vector3(fx, fy, 0)), r = Math.min(2800, Math.max(450, away * 1.25)), now = performance.now();
    if (this.drawn.size && this.light.due(fx, fy, r, now)) this.relight(fx, fy, r, now);
    if (this.photos && !rising) this.planPhotos(now);
    this.renderer.resetState();
    if (this.light.uniforms.uLit.value) this.renderer.render(this.ground, this.camera);
    this.sort();
    if (!rising) this.renderer.render(this.first, this.camera);
    this.renderer.render(this.scene, this.camera);
    this.renderer.resetState();
    return rising;
  }

  /** Nearest first, so what is hidden is not worked out; low houses and what stands on roofs only from nearby. */
  private sort(): void {
    const c = this.cam.value;
    for (const d of this.drawn) for (let i = 0; i < d.meshes.length; i++) {
      const m = d.meshes[i], k = m.userData.chunk as Chunk, e = m.matrix.elements, far = Math.max(0, Math.hypot(e[12] + k.x * e[0] - c.x, e[13] + k.y * e[5] - c.y, c.z) - k.r);
      m.renderOrder = Math.round(far); m.geometry.setDrawRange(k.from, (far > FAR_M ? k.tall : far > DETAIL_M || (this.photoOn.value > 0.5 && Math.hypot(e[12] + k.x * e[0] - this.photos!.at.x, e[13] + k.y * e[5] - this.photos!.at.y) < 1900) ? k.plain : k.all) - k.from);
      d.firsts[i].visible = far < FIRST_M; d.firsts[i].renderOrder = m.renderOrder;
    }
  }

  /** Real photos for the walls. x, y: the set's anchor in the scene, metres. */
  setPhotos(photos: PhotoCam[], not: PhotoNot[], x: number, y: number, pictures: PhotoPictures, more: PhotoMore = {}): void {
    if (this.disposed) return;
    this.photos?.dispose(); this.photos = new PhotoSet(photos, not, x, y, pictures, this.photoU, more); this.planned = -1;
  }
  /** back to drawn walls */
  dropPhotos(): void { if (!this.photos) return; this.photos.dispose(); this.photos = null; this.toPlan = []; this.planned = -1; this.photoOn.value = 0; for (const d of this.drawn) { d.plan?.dispose(); d.plan = null; d.material.uniforms.uPlan.value = this.none; } }
  private planned = -1;
  private changedAt = 0;
  /** Once the tiles have settled: what each photo sees, then the plans, a few tiles a frame. */
  private planPhotos(now: number): void {
    const v = this.light.version; if (this.planned !== v && this.changedFor !== v) { this.changedFor = v; this.changedAt = now; }
    if (this.planned !== v && now - this.changedAt < 350) return;
    if (this.planned === v && !this.toPlan.length) return;
    const gl = this.renderer.getContext() as WebGL2RenderingContext, fb = gl.getParameter(gl.FRAMEBUFFER_BINDING) as WebGLFramebuffer | null, vp = gl.getParameter(gl.VIEWPORT) as Int32Array;
    this.renderer.resetState();
    if (this.photos!.send(this.renderer)) { this.renderer.resetState(); return; }
    if (this.planned !== v) {
      for (const d of this.drawn) for (const o of d.meshes) { const k = o.userData.chunk as Chunk; o.geometry.setDrawRange(k.from, k.plain - k.from); }
      this.casters.overrideMaterial = this.seen; this.photos!.look(this.renderer, this.casters, v, this.which); this.casters.overrideMaterial = this.ground.overrideMaterial = this.lay; this.photos!.layDown(this.renderer, this.ground, this.casters); this.casters.overrideMaterial = this.ground.overrideMaterial = null; this.planned = v;
      const c = this.cam.value, far = (d: Drawn) => { const e = d.meshes[0]?.matrix.elements; return e ? Math.hypot(e[12] - c.x, e[13] - c.y) : 1e9; };
      this.toPlan = [...this.drawn].filter((d) => d.planRows > 0).sort((a, b) => far(b) - far(a));
    } else for (let n = 0; n < 2 && this.toPlan.length; n++) this.plan(this.toPlan.pop()!);
    this.renderer.resetState(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(vp[0], vp[1], vp[2], vp[3]);
  }
  private changedFor = -1;
  private plan(d: Drawn): void {
    if (!this.drawn.has(d)) return;
    d.plan ??= planTarget(d.planRows); this.planSize.value.set(PLAN_W, d.planRows);
    for (const m of d.casters) { const k = m.userData.chunk as Chunk; m.geometry.setDrawRange(k.from, k.plain - k.from); this.planScene.add(m); }
    this.planScene.overrideMaterial = this.planner; this.renderer.setRenderTarget(d.plan); this.renderer.setClearColor(0x000000, 0); this.renderer.clear(true, false, false); this.renderer.render(this.planScene, this.camera); this.renderer.setRenderTarget(null);
    for (const m of d.casters) this.casters.add(m);
    d.material.uniforms.uPlan.value = d.plan.texture; this.photoOn.value = 1;
  }
  get planning(): number { return this.photos ? this.toPlan.length + (this.planned === this.light.version ? 0 : 1) : 0; }

  /** The map may be drawing into a buffer of its own: it gets it back as it was. */
  private relight(x: number, y: number, r: number, now: number): void {
    const gl = this.renderer.getContext() as WebGL2RenderingContext, fb = gl.getParameter(gl.FRAMEBUFFER_BINDING) as WebGLFramebuffer | null, vp = gl.getParameter(gl.VIEWPORT) as Int32Array;
    this.renderer.resetState();
    this.light.draw(this.renderer, this.casters, x, y, r, now);
    this.renderer.resetState();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(vp[0], vp[1], vp[2], vp[3]);
  }

  dispose(): void {
    if (this.disposed) return;
    for (const d of [...this.drawn]) this.remove(d);
    this.disposed = true; this.photos?.dispose();
    this.light.dispose(); this.heights.dispose(); this.depthOnly.dispose(); this.shade.dispose(); for (const t of this.lookTextures) t.dispose();
    this.renderer.dispose();
  }
}
