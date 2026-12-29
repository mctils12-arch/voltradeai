// WHERE THE SUN REACHES. The sun stands still, so its shadows are drawn once into a small depth picture around the
// place being looked at, with a second picture of heights from above for the dim light between tall buildings. Both are
// drawn again only when the view moves on or tiles come and go, never every frame.
import { DepthTexture, FloatType, HalfFloatType, LessEqualCompare, LinearFilter, LinearMipmapLinearFilter, Matrix4, NearestFilter, OrthographicCamera, RGBAFormat, Vector3, Vector4, WebGLRenderTarget, type Scene, type WebGLRenderer } from "three";
import { SUN_WAY } from "./treeTile";

export const SUN = new Vector3().fromArray(SUN_WAY);
const FAR = 5200, AGAIN_MS = 350;

export class CityLight {
  readonly uniforms: Record<"uSunDepth" | "uHigh" | "uSunMat" | "uHighBox" | "uSun" | "uLit", { value: unknown }>;
  private readonly depth: WebGLRenderTarget;
  private readonly high: WebGLRenderTarget;
  private readonly cam = new OrthographicCamera(-1, 1, 1, -1, 1, FAR);
  private readonly mat = new Matrix4();
  private readonly box = new Vector4();
  private x = Infinity; private y = Infinity; private r = 0; private drawnFor = -1; private at = -Infinity;
  /** goes up when a tile comes, goes or has finished rising */
  version = 0;

  constructor(px: number) {
    this.depth = new WebGLRenderTarget(px, px, { minFilter: NearestFilter, magFilter: NearestFilter });
    this.depth.depthTexture = new DepthTexture(px, px, FloatType);
    this.depth.depthTexture.compareFunction = LessEqualCompare; this.depth.depthTexture.minFilter = this.depth.depthTexture.magFilter = LinearFilter;
    this.high = new WebGLRenderTarget(px >> 2, px >> 2, { type: HalfFloatType, format: RGBAFormat, minFilter: LinearMipmapLinearFilter, magFilter: LinearFilter, generateMipmaps: true });
    this.uniforms = { uSunDepth: { value: this.depth.depthTexture }, uHigh: { value: this.high.texture }, uSunMat: { value: this.mat }, uHighBox: { value: this.box }, uSun: { value: SUN }, uLit: { value: 0 } };
  }
  get bytes(): number { return this.depth.width ** 2 * 8 + this.high.width ** 2 * 11; }

  /** Is the light around (x, y), as wide as r, still right? Metres in the scene. */
  due(x: number, y: number, r: number, now: number): boolean {
    if (now - this.at < AGAIN_MS) return false;
    return this.drawnFor !== this.version || Math.hypot(x - this.x, y - this.y) > this.r * 0.22 || r > this.r * 1.3 || r < this.r * 0.55;
  }

  /** `scene` holds only what throws shadows, in a material that writes heights. */
  draw(gl: WebGLRenderer, scene: Scene, x: number, y: number, r: number, now: number): void {
    // whole texels, so the edge of a shadow does not crawl when the view moves on
    const step = (r * 2) / this.depth.width * 8; x = Math.round(x / step) * step; y = Math.round(y / step) * step;
    this.x = x; this.y = y; this.r = r; this.at = now; this.drawnFor = this.version;
    const c = this.cam; c.left = c.bottom = -r; c.right = c.top = r; c.near = 1; c.far = FAR; c.updateProjectionMatrix();
    c.up.set(0, 1, 0); c.position.set(x, y, 0).addScaledVector(SUN, FAR / 2); c.lookAt(x, y, 0); c.updateMatrixWorld(true);
    this.mat.multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse);
    gl.setRenderTarget(this.depth); gl.clear(true, true, false); gl.render(scene, c);
    c.position.set(x, y, FAR / 2); c.lookAt(x, y, 0); c.updateMatrixWorld(true);
    gl.setRenderTarget(this.high); gl.clear(true, true, false); gl.render(scene, c);
    gl.setRenderTarget(null);
    this.box.set(x - r, y - r, 1 / (2 * r), 1 / (2 * r));
    this.uniforms.uLit.value = 1;
  }
  dispose(): void { this.depth.depthTexture?.dispose(); this.depth.dispose(); this.high.dispose(); }
}
