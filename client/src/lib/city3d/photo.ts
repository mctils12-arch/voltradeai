// REAL PHOTOS ON THE CITY. A photo whose camera is known (where it stood, how it was held, its lens) is thrown back onto
// everything that camera could see: walls, roofs and streets get the picture's own pixels. Which photo shows which piece
// of a wall is worked out once, when the buildings arrive, into a small picture of plans (one dot for every COL_M x ROW_M of wall);
// drawing then looks up one dot and one photo. A piece no photo shows borrows one from the same building, never from another.
import { BufferAttribute, BufferGeometry, ClampToEdgeWrapping, CompressedArrayTexture, DataArrayTexture, DataTexture, HalfFloatType, LinearFilter, LinearMipmapLinearFilter, Mesh, MeshBasicMaterial, NearestFilter, OrthographicCamera, PerspectiveCamera, RedFormat, RGBA_BPTC_Format, RGBAFormat, Scene, UnsignedByteType, Vector2, Vector3, Vector4, WebGLArrayRenderTarget, WebGLRenderTarget, type WebGLRenderer } from "three";
import earcut from "earcut";
import type { CityPhotoSet } from "@shared/cityPhotoSets";
import { copies, packedBytes } from "./bc7.ts";
import { COL_M, PLAN_W, ROW_M } from "./plan.ts";
import type { PhotoAsk, PhotoSaid } from "./photoWorker.ts";

/** x, y: metres east and north of the set's anchor; z above the sea; yaw from north to the east, pitch up, roll, in degrees; f: focal length, cx, cy: how far the lens's middle is off the picture's, in pixels; k: how the lens bends */
export interface PhotoCam {
  url: string; width: number; height: number; x: number; y: number; z: number; yaw: number; pitch: number; roll: number; f: number; k: number; cx: number; cy: number;
  /** haze per metre, how bright the haze is, brightness, and how much this photo is liked against the others (1: as it comes) */
  haze?: number; veil?: number; gain?: number; like?: number; tint?: [number, number, number];
  /** right of this part of its width the photo is not used */
  right?: number;
  /** how much of the photo's own color stays, 1 all of it: a print can come out far bluer than the glass is */
  color?: number;
  /** x, y, r, metres from the anchor: the photo is used inside this circle only. Signs and masts our model lacks would fall on what lies behind them */
  within?: readonly [x: number, y: number, r: number];
}
/** x, y, r (metres from the anchor): what stands there now is not what these photos show; `blocks`: it still hides what is behind it */
export interface PhotoNot { x: number; y: number; r: number; photos: number[]; blocks?: boolean; /** heights between which there is lettering */ sign?: readonly [number, number]; /** rows above this height only are repeated where the wall is hidden */ plain?: number }
/** `sharp`: a wall gets no photo with fewer dots a metre than the first, and its full say from the second on; `own`, `across`: the part of a wall's rows
 * that has to be seen before the wall wears the photo at all, its own and one it borrows; `water`: outlines round open water, x and y in
 * metres from the anchor one after another, holes after their outline: the photos stop there (photoWater.ts, fetched with them), a river has another color in each;
 * `ground`: how high the city's own ground lies, metres above the sea */
export interface PhotoMore { sharp?: readonly [number, number]; own?: number; across?: number; ground?: number; water?: readonly (readonly (readonly number[])[])[] }
export const PHOTO_MAX = 8, NOT_MAX = 24;
export { COL_M, PLAN_W, ROW_M };
/** a listed photo as a camera, its picture asked of our own server at px x px; and what has changed since, by the photos' places in the list */
export function photoCams(set: CityPhotoSet, px: number): { cams: PhotoCam[]; not: PhotoNot[]; more: PhotoMore } {
  return {
    more: { ...set.rules },
    cams: set.photos.map((p) => { const [x, y, z, yaw, pitch, roll, f, k, cx, cy] = p.cam; return { url: `/city3d-photo/${p.id}.webp?px=${px}`, width: p.width, height: p.height, x, y, z, yaw, pitch, roll, f, k, cx, cy, haze: p.haze, veil: p.veil, gain: p.gain, like: p.like, right: p.right, color: p.color, within: p.within }; }),
    not: set.gaps.map((g) => ({ x: g.x, y: g.y, r: g.r, photos: g.photos.map((id) => set.photos.findIndex((p) => p.id === id)), blocks: g.stands, sign: g.sign, plain: g.plain })),
  };
}
/** The pictures, px x px each: `plain` one after another, four bytes a dot, or `packed` (bc7.ts), one stack of copies a photo, where the graphics card reads those: a quarter of the size, so twice as sharp a photo fits. */
export type PhotoPictures = { px: number } & ({ plain: Uint8Array } | { packed: Uint8Array[] });
/** a photo taken from lower than this was taken from the water, a street or a low roof: trees, boats and piers then hide what stands lower than SHORE_M, metres above the place's own ground */
export const WATER_M = 60, SHORE_M = 26;
export const PLAIN_PX = 2048, PACKED_PX = 3840;
/** the plan of what lies flat, roofs and streets: seen from straight above, this far around the anchor, this many dots a side */
const LAY_M = 1950, LAY_PX = 2048;
const NEAR = 24, FAR = 9000, OVER = 1.12, D = Math.PI / 180;

const many = <T,>(n: number, f: () => T): T[] => Array.from({ length: n }, f);
/** a photo camera as the shaders take it */
export function photoVectors(p: PhotoCam): { f: Vector3; r: Vector3; u: Vector3; lens: Vector4 } {
  const y = p.yaw * D, t = p.pitch * D, o = p.roll * D, f = new Vector3(Math.sin(y) * Math.cos(t), Math.cos(y) * Math.cos(t), Math.sin(t)), s = new Vector3().crossVectors(f, new Vector3(0, 0, 1)).normalize(), u = new Vector3().crossVectors(s, f);
  return { f, r: s.clone().multiplyScalar(Math.cos(o)).addScaledVector(u, Math.sin(o)), u: u.clone().multiplyScalar(Math.cos(o)).addScaledVector(s, -Math.sin(o)), lens: new Vector4((2 * p.f) / p.width, (2 * p.f) / p.height, p.k, OVER) };
}
export function photoUniforms() {
  return {
    uPhotos: { value: null as unknown }, uSeen: { value: null as unknown }, uPhotoN: { value: 0 }, uLay: { value: new Vector3(0, 0, 1) }, uLayMap: { value: null as unknown }, uNot: { value: many(NOT_MAX, () => new Vector4()) }, uNotFor: { value: many(NOT_MAX, () => new Vector4()) },
    uCamAt: { value: many(PHOTO_MAX, () => new Vector4()) }, uCamR: { value: many(PHOTO_MAX, () => new Vector3()) }, uCamU: { value: many(PHOTO_MAX, () => new Vector3()) }, uCamF: { value: many(PHOTO_MAX, () => new Vector3()) },
    uLens: { value: many(PHOTO_MAX, () => new Vector4()) }, uMid: { value: many(PHOTO_MAX, () => new Vector4()) }, uTone: { value: many(PHOTO_MAX, () => new Vector4()) }, uSharp: { value: new Vector2(0.7, 2) }, uWithin: { value: many(PHOTO_MAX, () => new Vector3()) }, uShare: { value: new Vector3(0, 0, 0) },
  };
}
export type PhotoUniforms = ReturnType<typeof photoUniforms>;

export class PhotoSet {
  readonly at = new Vector3();
  private readonly seen: WebGLArrayRenderTarget;
  private readonly cams: PerspectiveCamera[];
  private readonly texture: DataArrayTexture | CompressedArrayTexture;
  private toSend = 0;
  private readonly lay = new WebGLRenderTarget(LAY_PX, LAY_PX, { type: UnsignedByteType, format: RGBAFormat, minFilter: NearestFilter, magFilter: NearestFilter });
  private readonly above = new OrthographicCamera(-LAY_M, LAY_M, LAY_M, -LAY_M, 1, 3000);
  private drawnFor = -1;
  private readonly wet = new Scene();
  /** x, y: the anchor in the scene, metres. */
  constructor(readonly photos: PhotoCam[], not: PhotoNot[], x: number, y: number, private readonly pictures: PhotoPictures, readonly u: PhotoUniforms, more: PhotoMore = {}) {
    const n = Math.min(PHOTO_MAX, photos.length); this.at.set(x, y, 0);
    u.uSharp.value.set(...(more.sharp ?? [0.7, 2])); u.uShare.value.set(more.own ?? 0, more.across ?? 0, more.ground ?? 0);
    const { at, index } = waterMesh(more.water ?? []);
    if (index.length) { const g = new BufferGeometry(); g.setAttribute("position", new BufferAttribute(at, 3)); g.setIndex(index); const m = new Mesh(g, new MeshBasicMaterial({ color: 0x000000, depthTest: false, depthWrite: false })); m.position.set(x, y, 0); m.frustumCulled = false; this.wet.add(m); }
    const { px } = pictures, t = (this.texture = "plain" in pictures ? new DataArrayTexture(pictures.plain, px, px, n) : stack(pictures.packed.slice(0, n), px)); t.minFilter = LinearMipmapLinearFilter; t.magFilter = LinearFilter; t.wrapS = t.wrapT = ClampToEdgeWrapping; t.anisotropy = 4;
    if ("plain" in pictures) { t.format = RGBAFormat; t.type = UnsignedByteType; t.generateMipmaps = true; t.needsUpdate = true; } else this.toSend = n;
    const w = 2048, h = 1536; this.seen = new WebGLArrayRenderTarget(w, h, n, { type: HalfFloatType, format: RedFormat, minFilter: NearestFilter, magFilter: NearestFilter });
    this.cams = photos.slice(0, n).map((p, i) => {
      const v = photoVectors(p), c = new PerspectiveCamera(), A = new Vector3(x + p.x, y + p.y, p.z), tan = [OVER / v.lens.x, OVER / v.lens.y], mid = [p.cx / p.f, -p.cy / p.f];
      u.uCamAt.value[i].set(A.x, A.y, A.z, p.like ?? 1); u.uCamR.value[i].copy(v.r); u.uCamU.value[i].copy(v.u); u.uCamF.value[i].copy(v.f); u.uLens.value[i].copy(v.lens); u.uMid.value[i].set((2 * p.cx) / p.width, (-2 * p.cy) / p.height, p.f, p.right ?? 1); u.uTone.value[i].set(p.haze ?? 0, p.veil ?? 0.7, p.gain ?? 1, p.color ?? 1); const [ox, oy, or] = p.within ?? [0, 0, 0]; u.uWithin.value[i].set(x + ox, y + oy, or);
      c.matrixAutoUpdate = c.matrixWorldAutoUpdate = false; c.matrix.set(v.r.x, v.u.x, -v.f.x, A.x, v.r.y, v.u.y, -v.f.y, A.y, v.r.z, v.u.z, -v.f.z, A.z, 0, 0, 0, 1); c.matrixWorld.copy(c.matrix); c.matrixWorldInverse.copy(c.matrix).invert();
      c.projectionMatrix.set(1 / tan[0], 0, -mid[0] / tan[0], 0, 0, 1 / tan[1], -mid[1] / tan[1], 0, 0, 0, (FAR + NEAR) / (NEAR - FAR), (2 * FAR * NEAR) / (NEAR - FAR), 0, 0, -1, 0); c.projectionMatrixInverse.copy(c.projectionMatrix).invert();
      return c;
    });
    not.slice(0, NOT_MAX).forEach((q, i) => { u.uNot.value[i].set(x + q.x, y + q.y, q.r, q.blocks ? 1 : 0); u.uNotFor.value[i].set(q.photos.reduce((a, b) => a + 2 ** b, 0), q.sign?.[0] ?? 0, q.sign?.[1] ?? 0, q.plain ?? 0); });
    u.uPhotos.value = t; u.uSeen.value = this.seen.texture; u.uLay.value.set(x - LAY_M, y - LAY_M, 2 * LAY_M); u.uLayMap.value = this.lay.texture;
    this.above.position.set(x, y, 2500); this.above.updateMatrixWorld(); this.above.matrixAutoUpdate = this.above.matrixWorldAutoUpdate = false;
  }
  get bytes(): number { const { px } = this.pictures; return this.photos.length * (("plain" in this.pictures ? px ** 2 * 5.4 : packedBytes(px)) + 2048 * 1536 * 2) + LAY_PX ** 2 * 8; }
  /** Hands the graphics card one packed photo a frame: all at once would hold the map still for a moment. False once it has them all. */
  send(gl: WebGLRenderer): boolean {
    if (!this.toSend) return false;
    const t = this.texture as CompressedArrayTexture; t.addLayerUpdate(--this.toSend); t.needsUpdate = true; gl.initTexture(t);
    if (!this.toSend) for (const m of t.mipmaps!) m.data = new Uint8Array(0); // the card has them: the page's own copy goes
    return this.toSend > 0;
  }
  /** how far the nearest thing is in every direction of every photo; drawn again when tiles come or go. True when it was. `which` tells the material whose turn it is */
  look(gl: WebGLRenderer, scene: Scene, version: number, which: { value: number }): boolean {
    if (version === this.drawnFor) return false;
    this.drawnFor = version; gl.setClearColor(0x000000, 0);
    this.cams.forEach((c, i) => { which.value = i; gl.setRenderTarget(this.seen, i); gl.clear(true, true, false); gl.render(scene, c); });
    gl.setRenderTarget(null); this.u.uPhotoN.value = this.cams.length; return true;
  }
  /** which photo each roof and street wears: streets first, open water taken out again, then the buildings over them, from straight above */
  layDown(gl: WebGLRenderer, flat: Scene, scene: Scene): void {
    gl.setRenderTarget(this.lay); gl.setClearColor(0x000000, 0); gl.clear(true, true, false); gl.render(flat, this.above); if (this.wet.children.length) gl.render(this.wet, this.above); gl.render(scene, this.above); gl.setRenderTarget(null);
  }
  dispose(): void { this.wet.traverse((o) => { if (o instanceof Mesh) { o.geometry.dispose(); (o.material as MeshBasicMaterial).dispose(); } }); this.lay.dispose(); this.seen.dispose(); this.texture.dispose(); this.u.uPhotoN.value = 0; }
}
/** open water as triangles, x, y, 0 a corner */
export function waterMesh(water: NonNullable<PhotoMore["water"]>): { at: Float32Array; index: number[] } {
  const at: number[] = [], index: number[] = [];
  for (const rings of water) { const flat = rings.flat(), holes: number[] = [], first = at.length / 3; let n = 0; for (const r of rings.slice(0, -1)) holes.push((n += r.length / 2)); for (const i of earcut(flat, holes)) index.push(first + i); for (let i = 0; i < flat.length; i += 2) at.push(flat[i], flat[i + 1], 0); }
  return { at: new Float32Array(at), index };
}
export function planTarget(rows: number): WebGLRenderTarget { return new WebGLRenderTarget(PLAN_W, Math.max(1, rows), { type: UnsignedByteType, format: RGBAFormat, minFilter: NearestFilter, magFilter: NearestFilter, depthBuffer: false }); }
export const noPlan = (): DataTexture => { const t = new DataTexture(new Uint8Array(4), 1, 1, RGBAFormat); t.needsUpdate = true; return t; };

const NOT = `uniform vec4 uNot[${NOT_MAX}], uNotFor[${NOT_MAX}];
/** 1: something newer than photo i stands here; 2: and that photo shows its beginnings */
int newer(vec2 p, int i) { for (int j = 0; j < ${NOT_MAX}; j++) { if (uNot[j].z <= 0.0) break; if (distance(p, uNot[j].xy) < uNot[j].z && ((int(uNotFor[j].x) >> i) & 1) == 1) return uNot[j].w > 0.5 ? 2 : 1; } return 0; }
`;
const COMMON = `
uniform highp sampler2DArray uSeen; uniform vec4 uCamAt[${PHOTO_MAX}], uLens[${PHOTO_MAX}], uMid[${PHOTO_MAX}], uTone[${PHOTO_MAX}]; uniform vec3 uWithin[${PHOTO_MAX}], uCamR[${PHOTO_MAX}], uCamU[${PHOTO_MAX}], uCamF[${PHOTO_MAX}]; uniform int uPhotoN; uniform vec2 uSharp; uniform vec3 uShare;
${NOT}
const float ROW = ${ROW_M.toFixed(1)};
const float WATER = ${WATER_M.toFixed(1)}, SHORE = ${SHORE_M.toFixed(1)};
/** how far the crowns, tanks and masts our model lacks stand above its roofs: a wall this close over the roof in front may show them */
const float CROWN = 34.0;
bool low(int i) { return uCamAt[i].z < WATER + uShare.z; }
vec2 along(vec3 n) { return vec2(-n.y, n.x) / max(length(n.xy), 1e-4); }
vec2 inPhoto(int i, vec3 d) { float w = max(dot(d, uCamF[i]), 0.01); vec2 q = vec2(dot(d, uCamR[i]), dot(d, uCamU[i])) / w; return (q * uLens[i].xy * (1.0 + uLens[i].z * dot(q, q)) + uMid[i].xy) * 0.5 + 0.5; }
/** a lens that bends inwards folds back over itself far outside its picture: what lies there would come back into it as streaks */
const float FOLD = -0.25;
/** is p, on a face looking along n, in plain sight of photo i? */
float inSight(int i, vec3 p, vec3 n, bool soft) {
  if (low(i) && p.z < SHORE + uShare.z) return 0.0;
  vec3 d = p - uCamAt[i].xyz; float w = dot(d, uCamF[i]); if (w < 26.0 || w > 2600.0) return 0.0; vec2 q = vec2(dot(d, uCamR[i]), dot(d, uCamU[i])) / w; if (uLens[i].z * dot(q, q) < FOLD) return 0.0; float face = dot(n, -d) / length(d); if (face < 0.02) return 0.0;
  vec2 c = inPhoto(i, d), e = min(c, 1.0 - c); if (min(e.x, e.y) < 0.004 || c.x > uMid[i].w) return 0.0;
  vec2 s = (q * uLens[i].xy + uMid[i].xy) / uLens[i].w * 0.5 + 0.5; float slack = 1.8 + 2.4 * (1.0 - face) + w * 0.005;
  if (!soft) { float z = textureLod(uSeen, vec3(s, float(i)), 0.0).r; return z <= 0.0 || abs(w - z) < slack * 1.6 ? 1.0 : 0.0; }
  vec2 px = 1.0 / vec2(textureSize(uSeen, 0).xy); float far = 0.0; for (int k = 0; k < 4; k++) { float z = textureLod(uSeen, vec3(s + (vec2(float(k & 1), float(k >> 1)) - 0.5) * 2.4 * px, float(i)), 0.0).r; far += z <= 0.0 || w < z + slack ? 0.25 : 0.0; }
  return smoothstep(0.4, 0.9, far);
}
/** does something of ours stand between photo i and p? p may hang in the air beside a wall */
bool behind(int i, vec3 p) { vec3 d = p - uCamAt[i].xyz; float w = max(dot(d, uCamF[i]), 1.0); vec2 q = vec2(dot(d, uCamR[i]), dot(d, uCamU[i])) / w, s = (q * uLens[i].xy + uMid[i].xy) / uLens[i].w * 0.5 + 0.5; float z = textureLod(uSeen, vec3(s, float(i)), 0.0).r; return z > 0.0 && w > z + (3.0 + w * 0.008); }
/** how good photo i is for a face there: how large, how square on, how much liked */
float worth(int i, vec3 p, vec3 n) { if (uWithin[i].z > 0.0 && distance(p.xy, uWithin[i].xy) > uWithin[i].z) return 0.0; vec3 d = p - uCamAt[i].xyz; float l = length(d), face = max(dot(n, -d) / l, 0.0); return uCamAt[i].w * smoothstep(0.02, 0.35, face) * smoothstep(uSharp.x, uSharp.y, uMid[i].z * face / l) * (0.35 + 0.65 * min(1.0, uMid[i].z * face / l / 6.0)); }
/** the face of the block a wall borrows from: 0 itself, 1 the one across, 2 and 3 round its corners. k, f: its column and how far into it, 0 to 1 */
vec3 borrowed(int face, vec3 p, vec3 n, vec4 mate, float k, float f, out vec3 m) {
  m = n; if (face == 0) return p; vec2 s = along(n), r = p.xy - mate.xy; float a = dot(r, s), h = abs(dot(r, n.xy));
  if (face == 1) { m = -n; return vec3(mate.xy - s * a - n.xy * h, p.z); }
  m = vec3(s * (face == 2 ? 1.0 : -1.0), 0.0); float t = -h + mod(k * mate.w, max(2.0 * h - mate.w, 0.5)) + f * mate.w; return vec3(mate.xy + m.xy * mate.z + along(m) * t, p.z);
}
`;
const SKY = `
uniform highp sampler2DArray uPhotos;
/** open sky where our building says there is a wall: the real one is lower or narrower there. Only what stands above the camera's own horizon can be sky */
bool sky(int i, vec3 q) { vec3 d = q - uCamAt[i].xyz; bool fog = uTone[i].x > 0.0005; if (d.z < (fog ? -0.07 : -0.012) * length(d)) return false; vec2 c = inPhoto(i, d); vec3 t = textureLod(uPhotos, vec3(c.x, 1.0 - c.y, float(i)), 2.0).rgb; if (fog && min(t.r, t.b) > 0.5) return true; // a foggy day's sky is white
  bool blue = (min(t.g, t.b) > 0.42 && t.b >= t.r + 0.015) || (t.b > 0.40 && t.b > t.r + 0.12); if (!blue || !low(i)) return blue;
  // from the water every tower stands higher than the camera, and glass is as blue as the sky it mirrors: the sky is also plain, without the lines of floors, and has the color at the top of the picture
  vec2 s = uLens[i].xy * ROW * 0.2 / max(dot(d, uCamF[i]), 1.0); float lo = 1.0, hi = 0.0;
  for (int k = 0; k < 9; k++) { vec2 a = c + s * vec2(float(k % 3) - 1.0, float(k / 3) - 1.0) * vec2(0.6, 1.0); float l = dot(textureLod(uPhotos, vec3(a.x, 1.0 - a.y, float(i)), 0.5).rgb, vec3(0.3, 0.59, 0.11)); lo = min(lo, l); hi = max(hi, l); }
  if (hi - lo >= 0.03) return false; if (distance(t, textureLod(uPhotos, vec3(c.x, 0.03, float(i)), 3.0).rgb) < 0.2) return true;
  // near the horizon the sky is paler than at the top: it is still sky when nothing but sky stands over it, all the way up
  vec3 was = t; for (int k = 0; k < 6; k++) { float y = mix(c.y, 0.97, k == 0 ? 0.015 : k == 1 ? 0.04 : k == 2 ? 0.09 : k == 3 ? 0.2 : k == 4 ? 0.5 : 1.0); vec3 o = textureLod(uPhotos, vec3(c.x, 1.0 - y, float(i)), 2.0).rgb; if (min(o.g, o.b) < 0.40 || o.b < o.r || distance(o, was) > 0.16) return false; was = o; }
  return true; }
`;
/** draws the plan: a wall's own coordinates in the plan become the place on the picture */
export const PLAN_VERT = `precision highp float; precision highp int;
in vec3 position; in float aGround; in vec4 aNormal, aMate, aRect; in vec2 aPlan; uniform mat4 modelMatrix; uniform vec2 uPlanSize; out vec3 vTrue; out vec3 vN; out vec2 vPlan; flat out vec4 vRect; flat out vec4 vMate;
void main() { vec4 w = modelMatrix * vec4(position.xy, position.z + aGround, 1.0); vTrue = w.xyz; vN = aNormal.xyz; vPlan = aPlan; vRect = aRect; vMate = vec4((modelMatrix * vec4(aMate.xy, 0.0, 1.0)).xy, aMate.zw); gl_Position = vec4(aRect.z > 0.0 ? aPlan / uPlanSize * 2.0 - 1.0 : vec2(3.0), 0.0, 1.0); }`;
export const PLAN_FRAG = `precision highp float; precision highp int; precision highp sampler2DArray;
in vec3 vTrue; in vec3 vN; in vec2 vPlan; flat in vec4 vRect; flat in vec4 vMate; out vec4 outColor;
${COMMON}
${SKY}
vec2 S; float cw;
/** how many pieces down the plain floors under a sign begin; 0 where there is no lettering */
float under(vec3 p) { for (int j = 0; j < ${NOT_MAX}; j++) { if (uNot[j].z <= 0.0) break; if (uNotFor[j].z > 0.0 && distance(p.xy, uNot[j].xy) < uNot[j].z && p.z + ROW * 0.5 > uNotFor[j].y && p.z < uNotFor[j].z) return ceil((p.z + ROW * 0.5 - uNotFor[j].y) / ROW); } return 0.0; }
/** the height under which this building's rows are never repeated: a dark machine floor there would come back again and again; 0 for most */
float lowest(vec3 p) { for (int j = 0; j < ${NOT_MAX}; j++) { if (uNot[j].z <= 0.0) break; if (uNotFor[j].w > 0.0 && distance(p.xy, uNot[j].xy) < uNot[j].z) return uNotFor[j].w; } return 0.0; }
/** one piece of a wall, all of it in sight? Across the water a dot of error is meters: no sky at its edges either, and nothing may stand close by in front, whose pointed roof or water tank our model lacks */
bool whole(int i, vec3 q, vec3 m) { if (sky(i, q)) return false; vec3 a = vec3(along(m) * cw * 0.40, 0.0), b = vec3(0.0, 0.0, ROW * 0.40); if (!(inSight(i, q, m, false) > 0.5 && inSight(i, q + a + b, m, false) > 0.5 && inSight(i, q - a + b, m, false) > 0.5 && inSight(i, q + a - b, m, false) > 0.5 && inSight(i, q - a - b, m, false) > 0.5)) return false;
  return !low(i) || !(behind(i, q + a * 2.5) || behind(i, q - a * 2.5) || behind(i, q - vec3(0.0, 0.0, CROWN)) || sky(i, q + a) || sky(i, q - a) || sky(i, q + b)); }
void main() {
  vec3 n = normalize(vN); vec2 cell = floor(vPlan); cw = vMate.w; S = along(n); float col = cell.x - vRect.x, row = cell.y - vRect.y, cols = vRect.z, rows = vRect.w; vec2 f = vPlan - cell; outColor = vec4(0.0);
  vec3 p = vTrue; // the middle of this piece
  float down = under(p); if (down > 0.0 && row + down >= rows) return; p.z -= down * ROW; row += down; // a crown that is all sign is drawn, not photographed
  float best = -1.0, low = lowest(p); vec4 pick = vec4(0.0);
  for (int face = 0; face < 4; face++) {
    if (face > 0 && (vMate.z <= 0.0 || best > 0.0)) break;
    // which photos show this face at all, and how much of it
    int one = -1, two = -1; float s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < uPhotoN; i++) {
      if (newer(p.xy, i) != 0) continue; float got = 0.0; vec3 m, mid = borrowed(face, p + vec3(S * (cols * 0.5 - col - 0.5) * cw, (row - rows * 0.35) * ROW), n, vMate, floor(cols * 0.5), 0.5, m); if (dot(m, uCamAt[i].xyz - mid) <= 0.0) continue;
      for (int a = 0; a < 5; a++) for (int b = 0; b < 5; b++) { float c = floor((float(a) + 0.5) / 5.0 * cols), r = floor((float(b) + 0.3) / 5.0 * rows); vec3 q = borrowed(face, p + vec3(S * (c - col) * cw, (row - r) * ROW), n, vMate, c, 0.5, m); got += inSight(i, q, m, false); }
      got = got / 25.0; float v = got < 0.04 ? 0.0 : (0.25 + got) * worth(i, mid, m); if (v > s1) { two = one; s2 = s1; one = i; s1 = v; } else if (v > s2) { two = i; s2 = v; }
    }
    for (int t = 0; t < 2 && best < 0.0; t++) { int i = t == 0 ? one : two; if (i < 0) break;
      // A WALL WEARS THE PHOTO AS A WHOLE OR NOT AT ALL. Nine columns spread over it say whether enough rows, from under the roof down, are in sight; every piece asks the same nine, so all of them hear the same answer.
      float first = rows > 2.0 ? 1.0 : 0.0, need = min(rows - 1.0, 5.0), least = max(min(need, rows > 12.0 ? 3.0 : 2.0), min(rows, 26.0) * (face > 0 ? uShare.y : uShare.x)), most = 0.0, from = 0.0, own = 0.0, near = -1.0, seenThere = 0.0, enough = 0.0, last = -1.0;
      // then its own column, then the nearest ones beside it
      for (int g = 0; g < 18; g++) {
        float c = g < 9 ? floor((float(g) + 0.5) / 9.0 * cols) : col + float((g - 8) / 2) * ((g & 1) == 0 ? 1.0 : -1.0) * (g > 13 ? 2.0 : 1.0);
        if (g < 9) { if (c == last || most >= max(need, least)) continue; last = c; }
        if (g == 9) { if (most <= 0.0 || most < least) break; enough = max(need, most * 0.6); }
        if (g > 9 && (near >= 0.0 || c < 0.0 || c >= cols)) continue;
        float seen = 0.0; for (float r = first; r < min(rows, 26.0); r += 1.0) { if (seen >= 3.0 && p.z + (row - r - 0.5) * ROW < low) break; vec3 m, q = borrowed(face, p + vec3(S * (c - col) * cw, (row - r) * ROW), n, vMate, c, 0.5, m); if (!whole(i, q, m)) break; seen += 1.0; }
        if (g < 9) { if (seen > most) { most = seen; from = c; } } else { if (g == 9) own = seen; if (seen >= enough) { near = c; seenThere = seen; } }
      }
      if (most <= 0.0 || most < least) continue;
      best = 1.0; if (near < 0.0) { near = from; seenThere = most; }
      // its own place on the photo, where it is in sight all the way down from the roof, or stands in the middle of a piece that is: a loose scrap shows a tree or the sky between two towers
      bool plain = row >= first && row < first + own;
      if (!plain) { plain = true; for (int k = 0; k < 5 && plain; k++) { vec2 o = k == 0 ? vec2(0.0) : k == 1 ? vec2(1.0, 0.0) : k == 2 ? vec2(-1.0, 0.0) : k == 3 ? vec2(0.0, 1.0) : vec2(0.0, -1.0); if (col + o.x < 0.0 || col + o.x >= cols || row + o.y < 0.0 || row + o.y >= rows) continue; vec3 m, q = borrowed(face, p + vec3(S * o.x * cw, -o.y * ROW), n, vMate, col + o.x, 0.5, m); plain = whole(i, q, m); } }
      if (plain) { pick = vec4(float(i + 1 + 16 * face), 128.0, 128.0, 255.0); continue; }
      // hidden: the same wall's own rows, from under the roof down as far as they are seen, over again. A sign, a crown or dishes near the roof show once: only the plain rows below them repeat, and half a word borrowed from the next piece reads as nonsense
      float r = row, top = seenThere > 6.0 ? 3.0 : seenThere > 3.0 ? 1.0 : 0.0;
      if (row < first) r = first + top; else if (row >= first + seenThere) r = first + top + mod(row - first - seenThere, seenThere - top); else if (near != col && seenThere > 5.0 && row < 3.0) r = row + 3.0;
      pick = vec4(float(i + 1 + 16 * face), 128.0 + row - r, 128.0 + near - col, 255.0); }
  }
  pick.y -= down; outColor = pick / 255.0;
}`;
export const PHOTO_GLSL = `
uniform highp sampler2D uPlan, uLayMap; uniform vec3 uLay;
${COMMON}
${SKY}
/** the haze between that camera and the wall taken out, then all photos to one brightness */
vec3 clear_(int i, vec3 c, float w) { vec4 t = uTone[i]; float k = max(exp(-w * t.x), 0.25); c = max((c - t.y * (1.0 - k)) / k * t.z, 0.0); c = max(mix(vec3(dot(c, vec3(0.30, 0.59, 0.11))), c, t.w), 0.0); float l = max(c.r, max(c.g, c.b)), top = l < 0.68 ? l : 0.68 + 0.24 * (1.0 - exp((0.68 - l) / 0.24)); return c * (top / max(l, 0.001)); } // sunlit stone keeps its marks: no flat white
vec3 shot(int i, vec3 p, vec3 dx, vec3 dy) { vec3 d = p - uCamAt[i].xyz; vec2 c = inPhoto(i, d), a = inPhoto(i, d + dx) - c, b = inPhoto(i, d + dy) - c; return clear_(i, textureGrad(uPhotos, vec3(c.x, 1.0 - c.y, float(i)), vec2(a.x, -a.y), vec2(b.x, -b.y)).rgb, length(d)); }
/** roofs and streets: the photo picked for this place from above. How p changes from pixel to pixel (dx, dy) is worked out by the caller, before any branch: a driver that finds it inside one runs both sides of it for every pixel */
vec4 photoAt(vec3 p, vec3 dx, vec3 dy) {
  vec4 t = textureLod(uLayMap, (p.xy - uLay.xy) / uLay.z, 0.0); int i = int(t.r * 255.0 + 0.5) - 1; if (i < 0) return vec4(0.0);
  return vec4(shot(i, p, dx, dy), t.g);
}
/** a wall by its plan: rgb, and 1 when there is one */
vec4 photoWall(vec3 p, vec3 n, vec2 plan, vec4 rect, vec4 mate, vec3 dx, vec3 dy) {
  vec2 cell = clamp(floor(plan), rect.xy, rect.xy + rect.zw - 1.0); vec4 t = floor(texelFetch(uPlan, ivec2(cell), 0) * 255.0 + 0.5); if (t.a < 1.0) return vec4(0.0);
  int code = int(t.r), i = (code & 15) - 1, face = code >> 4; float c = t.b - 128.0; vec2 s = along(n); vec3 m, q = borrowed(face, vec3(p.xy + s * c * mate.w, p.z + (t.g - 128.0) * ROW), n, mate, cell.x - rect.x + c, plan.x - cell.x, m); vec2 r = along(m);
  if (face != 0) { dx = vec3(r * dot(dx.xy, s), dx.z); dy = vec3(r * dot(dy.xy, s), dy.z); } return vec4(shot(i, q, dx, dy), 1.0);
}
/** a face that is neither a wall nor a roof, like the leaning sides of the Shard: no plan holds it, so every pixel picks its photo. Few buildings are shaped like that */
vec4 photoShape(vec3 p, vec3 n, vec3 dx, vec3 dy) {
  int best = -1; float top = 0.02;
  for (int i = 0; i < uPhotoN; i++) { float v = worth(i, p, n); if (v <= top || inSight(i, p, n, true) < 0.5 || newer(p.xy, i) != 0 || sky(i, p)) continue; best = i; top = v; }
  return best < 0 ? vec4(0.0) : vec4(shot(best, p, dx, dy), 1.0);
}
/** a touch of punch: photos through haze come out flat */
vec3 crisp(vec3 c) { return clamp(mix(c, c * c * (3.0 - 2.0 * c), 0.35), 0.0, 1.0); }
`;
export const SEEN_VERT = `precision highp float; precision highp int;
in vec3 position; in float aGround; uniform mat4 modelMatrix, viewMatrix, projectionMatrix; out float vW; out vec2 vAt; out float vZ;
void main() { vec4 w = modelMatrix * vec4(position.xy, position.z + aGround, 1.0), v = viewMatrix * w; vW = -v.z; vAt = w.xy; vZ = w.z; gl_Position = projectionMatrix * v; }`;
export const SEEN_FRAG = `precision highp float; precision highp int; in float vW; in vec2 vAt; out vec4 outColor; uniform int uWhich;
${NOT}
void main() { if (newer(vAt, uWhich) == 1) discard; outColor = vec4(vW, 0.0, 0.0, 1.0); }`;

export const LAY_FRAG = `precision highp float; precision highp int; precision highp sampler2DArray; in float vW; in vec2 vAt; in float vZ; out vec4 outColor;
${COMMON}
${SKY}
void main() {
  vec3 p = vec3(vAt, vZ), n = vec3(0.0, 0.0, 1.0); int best = -1; float top = 0.0, sure = 0.0;
  for (int i = 0; i < uPhotoN; i++) { float v = worth(i, p, n); if (v <= top) continue; float s = inSight(i, p, n, true); if (s < 0.3 || newer(p.xy, i) != 0 || sky(i, p)) continue; best = i; top = v; sure = s; }
  outColor = vec4(float(best + 1) / 255.0, sure * smoothstep(0.02, 0.12, top), 0.0, 1.0);
}`;

function stack(photos: Uint8Array[], px: number): CompressedArrayTexture {
  let at = 0; const levels = copies(px).map((s) => { const data = new Uint8Array(s * s * photos.length); photos.forEach((p, i) => data.set(p.subarray(at, at + s * s), i * s * s)); at += s * s; return { data, width: s, height: s }; });
  return new CompressedArrayTexture(levels, px, px, photos.length, RGBA_BPTC_Format, UnsignedByteType);
}
/** the photos fetched and packed by helpers of their own, a few side by side; anything that goes wrong is an error, never a photo short */
export async function packPhotos(photos: PhotoCam[], px: number, signal: AbortSignal, helper: () => Worker = () => new Worker(new URL("./photoWorker.ts", import.meta.url), { type: "module" })): Promise<Uint8Array[]> {
  const out: Uint8Array[] = [], todo = photos.map((_, i) => i), hands = Array.from({ length: Math.min(photos.length, Math.max(1, Math.min(3, (navigator.hardwareConcurrency || 4) - 2))) }, helper);
  try {
    await Promise.all(hands.map((w) => new Promise<void>((done, fail) => {
      const next = () => { const id = todo.shift(); if (id === undefined) done(); else w.postMessage({ id, url: new URL(photos[id].url, location.href).href, px } satisfies PhotoAsk); };
      w.onmessage = (e: MessageEvent<PhotoSaid>) => { if ("error" in e.data) fail(new Error(e.data.error)); else { out[e.data.id] = e.data.packed; next(); } };
      w.onerror = (e) => fail(new Error(e.message || "photo helper stopped")); signal.addEventListener("abort", () => fail(new Error("no longer needed")), { once: true }); next();
    })));
  } finally { for (const w of hands) w.terminate(); }
  return out;
}
/** The photos themselves, each stretched to px x px, one after another. */
export async function loadPhotos(photos: PhotoCam[], px: number, signal: AbortSignal): Promise<Uint8Array> {
  const out = new Uint8Array(photos.length * px * px * 4), c = new OffscreenCanvas(px, px), x = c.getContext("2d", { willReadFrequently: true })!;
  await Promise.all(photos.map(async (p, i) => {
    const r = await fetch(p.url, { signal }); if (!r.ok) throw new Error(`photo ${r.status}`);
    const b = await createImageBitmap(await r.blob(), { resizeWidth: px, resizeHeight: px, resizeQuality: "high" }); if (signal.aborted) { b.close(); return; }
    x.drawImage(b, 0, 0); b.close(); out.set(x.getImageData(0, 0, px, px).data, i * px * px * 4);
  }));
  return out;
}
