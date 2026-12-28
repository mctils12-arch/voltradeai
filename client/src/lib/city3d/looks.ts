// The pictures the walls are made of: one strip of 512 px squares a picture, one square a wall type (kits.ts order).
import { DataArrayTexture, LinearFilter, LinearMipmapLinearFilter, LinearSRGBColorSpace, RepeatWrapping, RGBAFormat, RGFormat, Texture, UnsignedByteType } from "three";

export interface LookFiles { walls: string; relief: string; sky: string; mean: number[][] }
export interface Looks { walls: DataArrayTexture; relief: DataArrayTexture; sky: Texture; mean: number[][]; bytes: number }

async function strip(url: string, px: number, signal: AbortSignal): Promise<{ data: Uint8ClampedArray; layers: number }> {
  const r = await fetch(url, { signal });
  if (!r.ok) throw new Error(`${r.status}`);
  const blob = await r.blob(), whole = await createImageBitmap(blob), layers = Math.round(whole.height / whole.width), c = new OffscreenCanvas(px, px * layers), g = c.getContext("2d", { willReadFrequently: true })!;
  g.imageSmoothingQuality = "high"; g.drawImage(whole, 0, 0, px, px * layers); whole.close();
  return { data: g.getImageData(0, 0, px, px * layers).data, layers };
}
function array(data: Uint8Array, px: number, layers: number, format: typeof RGBAFormat | typeof RGFormat, anisotropy: number): DataArrayTexture {
  const t = new DataArrayTexture(data, px, px, layers);
  t.format = format; t.type = UnsignedByteType; t.colorSpace = LinearSRGBColorSpace; t.wrapS = t.wrapT = RepeatWrapping; t.minFilter = LinearMipmapLinearFilter; t.magFilter = LinearFilter; t.generateMipmaps = true; t.anisotropy = anisotropy; t.unpackAlignment = 1;
  t.onUpdate = () => { (t.image as { data: unknown }).data = null; }; // the graphics chip has it now
  t.needsUpdate = true;
  return t;
}
export async function loadLooks(base: string, files: LookFiles, px: 256 | 512, anisotropy: number, signal: AbortSignal): Promise<Looks> {
  const [w, r, skyBlob] = await Promise.all([strip(base + files.walls, px, signal), strip(base + files.relief, px, signal), fetch(base + files.sky, { signal }).then((x) => { if (!x.ok) throw new Error(`${x.status}`); return x.blob(); })]);
  const n = px * px * w.layers, a = new Uint8Array(n * 4), b = new Uint8Array(n * 2);
  for (let i = 0; i < n; i++) { a[i * 4] = w.data[i * 4]; a[i * 4 + 1] = w.data[i * 4 + 1]; a[i * 4 + 2] = w.data[i * 4 + 2]; a[i * 4 + 3] = r.data[i * 4 + 2]; b[i * 2] = r.data[i * 4]; b[i * 2 + 1] = r.data[i * 4 + 1]; }
  const img = await createImageBitmap(skyBlob), sky = new Texture(img as unknown as HTMLImageElement);
  sky.flipY = false; sky.wrapS = RepeatWrapping; sky.minFilter = LinearMipmapLinearFilter; sky.magFilter = LinearFilter; sky.needsUpdate = true; sky.onUpdate = () => img.close();
  return { walls: array(a, px, w.layers, RGBAFormat, anisotropy), relief: array(b, px, w.layers, RGFormat, anisotropy), sky, mean: files.mean, bytes: n * 8 };
}
