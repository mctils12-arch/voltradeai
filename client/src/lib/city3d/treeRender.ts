// Trees as Gaussian splats (Spark, MIT), added to the building scene. A chunk of its own: 2.7 MB nobody fetches until
// a device with room to spare is close enough to see leaves.
import { SparkRenderer, SplatFileType, SplatMesh } from "@sparkjsdev/spark";
import type { CityRender } from "./cityRender.ts";

/** No leaf cluster is drawn smaller than this many dots: smaller ones are joined, or 600,000 of them went out every frame, most under two dots wide. */
export const LEAF_DOTS = 2.5;
/** While the camera moves, which leaves are drawn and in which order is worked out this often, ms, not every frame; they stand where they stand meanwhile. */
export const SORT_MS = 70;

export class TreeRender {
  private readonly spark: SparkRenderer;
  private disposed = false;
  constructor(private readonly city: CityRender, maxSplats: number, private readonly onDirty: () => void) {
    this.spark = new SparkRenderer({ renderer: city.renderer, onDirty, lodSplatCount: maxSplats, lodRenderScale: LEAF_DOTS });
    city.scene.add(this.spark);
  }
  private sorted = 0;
  private again: ReturnType<typeof setTimeout> | null = null;
  /** once a frame, before it is drawn. A frame that is left out asks for one more, so the last move is always sorted */
  pace(moving: boolean, now: number): void {
    const due = !moving || now - this.sorted >= SORT_MS; this.spark.autoUpdate = due;
    if (due) this.sorted = now; else this.again ??= setTimeout(() => { this.again = null; if (!this.disposed) this.onDirty(); }, SORT_MS);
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
  dispose(): void { if (this.disposed) return; this.disposed = true; if (this.again) clearTimeout(this.again); this.city.scene.remove(this.spark); this.spark.dispose(); }
}
