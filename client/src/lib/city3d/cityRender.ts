// The drawn half: buildings as solid shapes inside MapLibre's own GL context and depth buffer.
import {
  BufferAttribute, BufferGeometry, ClampToEdgeWrapping, FrontSide, LinearFilter, LinearMipmapLinearFilter, Matrix4, Mesh, PerspectiveCamera, Scene,
  ShaderMaterial, Sphere, Texture, Vector3, WebGLRenderer,
} from "three";
import { FRAG, VERT } from "./buildingShader.ts";
import { splitCamera, type Origin } from "./camera.ts";
import type { MeshTile } from "./meshTile.ts";

const SUN = new Vector3(-0.32, -0.62, 0.72).normalize();
const GROW_MS = 450;

export interface Drawn { meshes: Mesh[]; material: ShaderMaterial; texture: Texture | null; roofPx: number; age: number; bytes: number }

export class CityRender {
  readonly renderer: WebGLRenderer;
  readonly scene = new Scene();
  readonly camera = new PerspectiveCamera();
  private readonly drawn = new Set<Drawn>();
  private readonly exag = { value: 0 };
  private readonly cam = { value: new Vector3() };
  private readonly sun = { value: SUN };
  private disposed = false;

  constructor(gl: WebGL2RenderingContext, readonly origin: Origin) {
    this.renderer = new WebGLRenderer({ canvas: gl.canvas as HTMLCanvasElement, context: gl, antialias: false });
    this.renderer.autoClear = false;
    this.camera.matrixAutoUpdate = false;
  }

  /** A tile's place in the scene: its middle, and its own metre against the scene's. */
  place(x: number, y: number, unitsPerM: number): Matrix4 {
    const w = 2 ** 15, u = this.origin.unitsPerM, s = unitsPerM / u;
    return new Matrix4().makeTranslation(((x + 0.5) / w - this.origin.x) / u, -((y + 0.5) / w - this.origin.y) / u, 0).scale(new Vector3(s, s, 1));
  }

  add(x: number, y: number, tiles: MeshTile[]): Drawn {
    const material = new ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, side: FrontSide,
      uniforms: { uRoof: { value: null }, uHasRoof: { value: 0 }, uGrow: { value: 0 }, uExag: this.exag, uCam: this.cam, uSun: this.sun },
    });
    const d: Drawn = { meshes: [], material, texture: null, roofPx: 0, age: 0, bytes: 0 };
    for (const t of tiles) {
      const g = new BufferGeometry();
      g.setAttribute("position", new BufferAttribute(t.position, 3));
      g.setAttribute("uv", new BufferAttribute(t.uv, 2));
      g.setAttribute("aGround", new BufferAttribute(t.ground, 1));
      g.setAttribute("aNormal", new BufferAttribute(t.normal, 4, true));
      g.setAttribute("aWall", new BufferAttribute(t.wall, 4, true));
      g.setAttribute("aGlass", new BufferAttribute(t.glass, 4, true));
      g.setIndex(new BufferAttribute(t.index, 1));
      g.boundingSphere = new Sphere(new Vector3(0, 0, t.top), t.radius * 1.5 + t.top * 2); // roomy: the ground lift is not in the positions
      d.bytes += t.position.byteLength * 2.6 + t.index.byteLength;
      const m = new Mesh(g, material);
      m.matrixAutoUpdate = false; m.matrix.copy(this.place(x, y, t.unitsPerM));
      d.meshes.push(m); this.scene.add(m);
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
    for (const m of d.meshes) { this.scene.remove(m); m.geometry.dispose(); }
    this.dropTexture(d); d.material.dispose();
  }

  get bytes(): number { let n = 0; for (const d of this.drawn) n += d.bytes + d.roofPx * d.roofPx * 5.4; return n; }

  /** One frame. True while something is still rising. */
  draw(mercToClip: ArrayLike<number>, proj: ArrayLike<number>, exaggeration: number, dtMs: number): boolean {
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
    for (const d of this.drawn) if (d.age < GROW_MS) { d.age += dtMs; const k = Math.min(1, d.age / GROW_MS); d.material.uniforms.uGrow.value = 1 - (1 - k) ** 3; rising = true; }
    this.renderer.resetState();
    this.renderer.render(this.scene, this.camera);
    this.renderer.resetState();
    return rising;
  }

  dispose(): void {
    if (this.disposed) return;
    for (const d of [...this.drawn]) this.remove(d);
    this.disposed = true;
    this.renderer.dispose();
  }
}
