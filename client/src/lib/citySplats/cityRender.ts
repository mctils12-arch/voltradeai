// The drawn half of the city splats: Spark (MIT) inside MapLibre's own GL context, against the terrain's own depth.
import * as THREE from "three";
import { SparkRenderer, SplatFileType, SplatMesh, dyno } from "@sparkjsdev/spark";
import { cityCamera, type CityFile } from "./cityModel.ts";

export class CityRender {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly spark: SparkRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera();
  private readonly meshes: SplatMesh[] = [];
  private readonly ground: THREE.DataTexture;
  private readonly exag = dyno.dynoFloat(0);
  private readonly origin: { x: number; y: number; unitsPerM: number };
  private disposed = false;

  constructor(gl: WebGL2RenderingContext, private readonly file: CityFile, origin: { x: number; y: number; unitsPerM: number }, maxSplats: number, onDirty: () => void) {
    this.origin = origin;
    this.renderer = new THREE.WebGLRenderer({ canvas: gl.canvas as HTMLCanvasElement, context: gl, antialias: false });
    this.renderer.autoClear = false;
    this.spark = new SparkRenderer({ renderer: this.renderer, onDirty, lodSplatCount: maxSplats });
    this.scene.add(this.spark);
    this.camera.matrixAutoUpdate = false;
    const { n, dm } = file.ground;
    this.ground = new THREE.DataTexture(Float32Array.from(dm, (v) => v / 10), n, n, THREE.RedFormat, THREE.FloatType);
    this.ground.needsUpdate = true;
  }

  /** Each splat stands on the map's terrain: its ground height times the exaggeration the map draws with now. */
  private onTerrain() {
    const { n, cell_m } = this.file.ground, half = (n * cell_m) / 2;
    const tex = dyno.dynoSampler2D(this.ground);
    return dyno.dynoBlock({ gsplat: dyno.Gsplat }, { gsplat: dyno.Gsplat }, ({ gsplat }) => {
      const lift = new dyno.Dyno({
        inTypes: { gsplat: dyno.Gsplat, tex: "sampler2D", exag: "float" }, outTypes: { gsplat: dyno.Gsplat },
        statements: ({ inputs, outputs }) => dyno.unindentLines(`
          ${outputs.gsplat} = ${inputs.gsplat};
          vec2 g = clamp((${inputs.gsplat}.center.xy + ${half.toFixed(3)}) / ${cell_m.toFixed(5)} - 0.5, 0.0, ${(n - 1.001).toFixed(3)});
          ivec2 a = ivec2(g); vec2 f = g - vec2(a);
          float h = mix(mix(texelFetch(${inputs.tex}, a, 0).r, texelFetch(${inputs.tex}, a + ivec2(1, 0), 0).r, f.x),
                        mix(texelFetch(${inputs.tex}, a + ivec2(0, 1), 0).r, texelFetch(${inputs.tex}, a + ivec2(1, 1), 0).r, f.x), f.y);
          ${outputs.gsplat}.center.z += h * ${inputs.exag};`),
      });
      return lift.apply({ gsplat, tex, exag: this.exag });
    });
  }

  async add(bytes: Uint8Array): Promise<void> {
    const mesh = new SplatMesh({ fileBytes: bytes, fileType: SplatFileType.SPZ, lod: true, raycastable: false, objectModifier: this.onTerrain() });
    mesh.opacity = 0;
    await mesh.initialized;
    if (this.disposed) { mesh.dispose(); return; }
    this.meshes.push(mesh);
    this.scene.add(mesh);
  }

  /** Splats held; 0 until the first file is in. */
  get count(): number { let n = 0; for (const m of this.meshes) n += m.numSplats; return n; }

  /** One frame. True while a part is still fading in. */
  draw(mercToClip: ArrayLike<number>, proj: ArrayLike<number>, exaggeration: number, dtMs: number): boolean {
    if (this.disposed || !this.meshes.length) return false;
    const cam = cityCamera(mercToClip, proj, this.origin);
    if (!cam) return false;
    this.camera.projectionMatrix.fromArray(cam.projection);
    this.camera.projectionMatrixInverse.copy(this.camera.projectionMatrix).invert();
    this.camera.matrixWorldInverse.fromArray(cam.view);
    this.camera.matrixWorld.copy(this.camera.matrixWorldInverse).invert();
    this.camera.matrix.copy(this.camera.matrixWorld);
    let fading = false;
    const lift = this.exag.value !== exaggeration;
    if (lift) this.exag.value = exaggeration;
    for (const m of this.meshes) {
      if (m.opacity < 1) { m.opacity = Math.min(1, m.opacity + dtMs / 700); fading = true; }
      if (lift || fading) m.updateVersion();
    }
    this.renderer.resetState();
    this.renderer.render(this.scene, this.camera);
    this.renderer.resetState();
    return fading;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const m of this.meshes.splice(0)) { this.scene.remove(m); m.dispose(); }
    this.spark.dispose();
    this.ground.dispose();
    this.renderer.dispose();
  }
}
