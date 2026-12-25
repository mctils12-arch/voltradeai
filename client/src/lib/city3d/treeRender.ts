// Trees as Gaussian splats (Spark, MIT), added to the building scene. A chunk of its own: 2.7 MB nobody fetches until
// a device with room to spare is close enough to see leaves.
import { SparkRenderer, SplatFileType, SplatMesh } from "@sparkjsdev/spark";
import type { CityRender } from "./cityRender.ts";

export class TreeRender {
  private readonly spark: SparkRenderer;
  private disposed = false;
  constructor(private readonly city: CityRender, maxSplats: number, onDirty: () => void) {
    this.spark = new SparkRenderer({ renderer: city.renderer, onDirty, lodSplatCount: maxSplats });
    city.scene.add(this.spark);
  }
  budget(n: number): void { this.spark.lodSplatCount = n; }
  async add(x: number, y: number, unitsPerM: number, spz: Uint8Array): Promise<SplatMesh | null> {
    const m = new SplatMesh({ fileBytes: spz, fileType: SplatFileType.SPZ, lod: true, raycastable: false });
    await m.initialized;
    if (this.disposed) { m.dispose(); return null; }
    this.city.place(x, y, unitsPerM).decompose(m.position, m.quaternion, m.scale);
    m.scale.setScalar(m.scale.x); // splats take one scale; the difference is under 0.1 %
    this.city.scene.add(m);
    return m;
  }
  remove(m: SplatMesh): void { this.city.scene.remove(m); m.dispose(); }
  dispose(): void { if (this.disposed) return; this.disposed = true; this.city.scene.remove(this.spark); this.spark.dispose(); }
}
