// The drawn half: buildings as solid shapes inside MapLibre's own GL context and depth buffer.
import {
  BufferAttribute, BufferGeometry, ClampToEdgeWrapping, CustomBlending, DoubleSide, FrontSide, GLSL3, LinearFilter, LinearMipmapLinearFilter, Matrix4, Mesh, OneFactor, PerspectiveCamera,
  RawShaderMaterial, Scene, Sphere, SrcAlphaFactor, Texture, Vector3, Vector4, WebGLRenderer, ZeroFactor,
} from "three";
import { DEPTH_FRAG, DEPTH_VERT, FRAG, KIT_MAX, SHADE_FRAG, SHADE_VERT, VERT } from "./buildingShader.ts";
import { splitCamera, type Origin } from "./camera.ts";
import { CityLight } from "./cityLight.ts";
import { KITS } from "./kits.ts";
import type { Looks } from "./looks.ts";
import { PhotoWall, SEEN_FRAG, SEEN_VERT, type PhotoCam } from "./photo.ts";
import type { Chunk, MeshTile } from "./meshTile.ts";

const GROW_MS = 450, DETAIL_M = 600, FAR_M = 2400, FIRST_M = 500, MIRROR_M = 1100;

export interface Drawn { meshes: Mesh[]; casters: Mesh[]; firsts: Mesh[]; shade: Mesh | null; material: RawShaderMaterial; texture: Texture | null; roofPx: number; age: number; bytes: number }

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
  private photo: PhotoWall | null = null;
  private readonly photoU = { uPhoto: { value: null as unknown }, uSeen: { value: null as unknown }, uPhotoAt: { value: new Vector3() }, uPhotoR: { value: new Vector3() }, uPhotoU: { value: new Vector3() }, uPhotoF: { value: new Vector3() }, uPhotoLens: { value: new Vector4(1, 1, 0, 0) }, uPhotoOn: { value: 0 }, uNot: { value: Array.from({ length: 16 }, () => new Vector4()) }, uBlot: { value: new Vector4() } };
  private readonly seen: RawShaderMaterial;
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
    this.shade = raw(SHADE_VERT, SHADE_FRAG, { ...this.light.uniforms, uSky: this.looks.uSky, uExag: this.exag, uCam: this.cam, ...this.photoU });
    this.seen = raw(SEEN_VERT, SEEN_FRAG, { uNot: this.photoU.uNot }); this.seen.side = DoubleSide;
    this.shade.blending = CustomBlending; this.shade.blendSrc = OneFactor; this.shade.blendDst = SrcAlphaFactor; this.shade.blendSrcAlpha = ZeroFactor; this.shade.blendDstAlpha = OneFactor; this.shade.transparent = true; this.shade.depthTest = this.shade.depthWrite = false; this.shade.side = FrontSide;
  }

  get anisotropy(): number { return Math.min(4, this.renderer.capabilities.getMaxAnisotropy()); }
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
      uniforms: { uRoof: { value: null }, uHasRoof: { value: 0 }, uGrow: { value: 0 }, uExag: this.exag, uCam: this.cam, uMirrorM: this.mirrorM, uKit: this.kits, ...this.light.uniforms, ...this.looks, ...this.photoU },
    });
    const d: Drawn = { meshes: [], casters: [], firsts: [], shade: null, material, texture: null, roofPx: 0, age: 0, bytes: 0 };
    for (const t of tiles) {
      const attrs: Array<[string, BufferAttribute]> = [["position", new BufferAttribute(t.position, 3)], ["uv", new BufferAttribute(t.uv, 2)], ["aGround", new BufferAttribute(t.ground, 1)], ["aNormal", new BufferAttribute(t.normal, 4, true)],
        ["aWall", new BufferAttribute(t.wall, 4, true)], ["aGlass", new BufferAttribute(t.glass, 4, true)], ["aTop", new BufferAttribute(t.high, 1)], ["aMate", new BufferAttribute(t.mate ?? new Float32Array(t.high.length * 3), 3)]], index = new BufferAttribute(t.index, 1), at = this.place(x, y, t.unitsPerM);
      d.bytes += t.position.byteLength * 2.6 + t.index.byteLength;
      for (const c of t.chunks) {
        const g = new BufferGeometry();
        for (const [name, a] of attrs) g.setAttribute(name, a);
        g.setIndex(index); g.setDrawRange(c.from, c.all - c.from);
        g.boundingSphere = new Sphere(new Vector3(c.x, c.y, c.top / 2), Math.hypot(c.r, c.top) + c.top * 0.6); // roomy: the ground lift is not in the positions
        const m = new Mesh(g, material), s = new Mesh(g, this.heights), f = new Mesh(g, this.depthOnly);
        m.userData.chunk = c;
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
    this.dropTexture(d); d.material.dispose();
  }

  get bytes(): number { let n = this.light.bytes + this.lookBytes; for (const d of this.drawn) n += d.bytes + d.roofPx * d.roofPx * 5.4; return n; }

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
    if (this.photo && !rising) this.lookPhoto();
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
      m.renderOrder = Math.round(far); m.geometry.setDrawRange(k.from, (far > FAR_M ? k.tall : far > DETAIL_M || (this.photo && Math.hypot(e[12] + k.x * e[0] - this.photo.uniforms.uPhotoAt.value.x, e[13] + k.y * e[5] - this.photo.uniforms.uPhotoAt.value.y) < 1400) ? k.plain : k.all) - k.from);
      d.firsts[i].visible = far < FIRST_M; d.firsts[i].renderOrder = m.renderOrder;
    }
  }

  /** x, y: metres of the photo's anchor from the scene's middle */
  setPhoto(p: PhotoCam, x: number, y: number, image: ImageBitmap): void {
    this.photo?.dispose(); this.photo = new PhotoWall(p, x, y, image);
    for (const k of Object.keys(this.photoU) as (keyof typeof this.photoU)[]) (this.photoU[k] as { value: unknown }).value = this.photo.uniforms[k].value;
  }
  private lookPhoto(): void {
    const gl = this.renderer.getContext() as WebGL2RenderingContext, fb = gl.getParameter(gl.FRAMEBUFFER_BINDING) as WebGLFramebuffer | null, vp = gl.getParameter(gl.VIEWPORT) as Int32Array;
    this.renderer.resetState(); this.casters.overrideMaterial = this.seen; for (const m of this.drawn) for (const o of m.meshes) { const k = o.userData.chunk as Chunk; o.geometry.setDrawRange(k.from, k.plain - k.from); }
    this.photo!.look(this.renderer, [this.casters], this.light.version); this.casters.overrideMaterial = null; this.photoU.uPhotoOn.value = this.photo!.uniforms.uPhotoOn.value;
    this.renderer.resetState(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(vp[0], vp[1], vp[2], vp[3]);
  }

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
    this.disposed = true;
    this.light.dispose(); this.heights.dispose(); this.depthOnly.dispose(); this.shade.dispose(); for (const t of this.lookTextures) t.dispose();
    this.renderer.dispose();
  }
}
