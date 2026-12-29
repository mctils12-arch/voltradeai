// The installed MapLibre's own transforms (its published TypeScript source), typed as far as the satellite
// camera's tests use them. Test support: nothing in the app imports this file.
export interface LngLatLike { lng: number; lat: number }
export interface TestTransform {
  width: number; height: number; fov: number; elevation: number; zoom: number; bearing: number; pitch: number;
  center: LngLatLike;
  cameraPosition: [number, number, number];
  currentTransform: TestTransform;
  constrainOverride?: unknown;
  resize(w: number, h: number): void;
  setCenter(c: unknown): void; setZoom(z: number): void; setBearing(b: number): void; setPitch(p: number): void;
  setElevation(m: number): void; setFov(f: number): void;
  setPadding(p: { top: number; bottom: number; left: number; right: number }): void;
  getClippingPlane(): [number, number, number, number];
  screenPointToLocation(p: { x: number; y: number }): LngLatLike;
  clone(): TestTransform;
  apply(from: TestTransform, constrain: boolean): void;
}
const SRC = "../../../../node_modules/maplibre-gl/src/geo";
const load = async <T>(file: string): Promise<T> => (await import(`${SRC}/${file}` as string)) as T;

export const { GlobeTransform } = await load<{ GlobeTransform: new (o?: object) => TestTransform }>("projection/globe_transform.ts");
export const { MercatorTransform } = await load<{ MercatorTransform: new (o?: object) => TestTransform }>("projection/mercator_transform.ts");
export const { LngLat } = await load<{ LngLat: new (lng: number, lat: number) => LngLatLike }>("lng_lat.ts");
export const { coveringTiles } = await load<{ coveringTiles: (t: TestTransform, o: object) => { canonical: { z: number } }[] }>("projection/covering_tiles.ts");
