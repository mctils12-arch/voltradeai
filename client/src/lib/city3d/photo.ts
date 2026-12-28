// REAL PHOTOS ON THE CITY. A photo whose camera is known (where it stood, how it was held, its lens) is thrown back onto
// everything that camera could see: walls, roofs and streets get the picture's own pixels. What it could not see keeps the
// rendered look. The camera of each photo is worked out once from building corners (scripts/city3d/photo_pose.py).
import { FloatType, LinearFilter, LinearMipmapLinearFilter, Matrix4, NearestFilter, PerspectiveCamera, RedFormat, SRGBColorSpace, NoColorSpace, Texture, Vector3, Vector4, WebGLRenderTarget, type Scene, type WebGLRenderer } from "three";

/** lng, lat, z: where the camera stood; yaw from north to the east, pitch up, roll, in radians; f: focal length in pixels; k: how the lens bends */
export interface PhotoCam { url: string; width: number; height: number; lng: number; lat: number; dx: number; dy: number; z: number; yaw: number; pitch: number; roll: number; f: number; k: number;
  /** x, y, r (metres from the anchor): what stands there now is not what the photo shows; r < 0: it still hides what is behind it */
  not?: number[][];
  /** a crane or the like across the picture: from u, v to u, v, in shares of its width and height */
  blot?: number[] }

export class PhotoWall {
  readonly uniforms = { uPhoto: { value: null as unknown }, uSeen: { value: null as unknown }, uPhotoAt: { value: new Vector3() }, uPhotoR: { value: new Vector3() }, uPhotoU: { value: new Vector3() }, uPhotoF: { value: new Vector3() }, uPhotoLens: { value: new Vector4(1, 1, 0, 0) }, uPhotoOn: { value: 0 }, uNot: { value: Array.from({ length: 16 }, () => new Vector4()) }, uBlot: { value: new Vector4(0, 0, 0, 0) } };
  private readonly cam = new PerspectiveCamera();
  private readonly seen: WebGLRenderTarget;
  private drawnFor = -1;
  constructor(readonly p: PhotoCam, x: number, y: number, image: ImageBitmap, px = 2048) {
    const f = new Vector3(Math.sin(p.yaw) * Math.cos(p.pitch), Math.cos(p.yaw) * Math.cos(p.pitch), Math.sin(p.pitch)), s = new Vector3().crossVectors(f, new Vector3(0, 0, 1)).normalize(), u = new Vector3().crossVectors(s, f), U = this.uniforms;
    U.uPhotoAt.value.set(x + p.dx, y + p.dy, p.z); U.uPhotoF.value.copy(f);
    U.uPhotoR.value.copy(s).multiplyScalar(Math.cos(p.roll)).addScaledVector(u, Math.sin(p.roll)); U.uPhotoU.value.copy(u).multiplyScalar(Math.cos(p.roll)).addScaledVector(s, -Math.sin(p.roll));
    U.uPhotoLens.value.set((2 * p.f) / p.width, (2 * p.f) / p.height, p.k, 1.12);
    (p.not ?? []).slice(0, 16).forEach(([a, b, r], i) => U.uNot.value[i].set(x + a, y + b, Math.abs(r), r < 0 ? 1 : 0)); if (p.blot) U.uBlot.value.fromArray(p.blot);
    const t = new Texture(image as unknown as HTMLImageElement); t.flipY = false; t.colorSpace = NoColorSpace; t.minFilter = LinearMipmapLinearFilter; t.magFilter = LinearFilter; t.anisotropy = 8; t.needsUpdate = true; U.uPhoto.value = t;
    this.seen = new WebGLRenderTarget(px, Math.round(px * p.height / p.width), { type: FloatType, format: RedFormat, minFilter: NearestFilter, magFilter: NearestFilter }); U.uSeen.value = this.seen.texture;
    const c = this.cam, w = U.uPhotoLens.value.w; c.matrixAutoUpdate = false;
    const R = U.uPhotoR.value, Q = U.uPhotoU.value, A = U.uPhotoAt.value;
    c.matrix.set(R.x, Q.x, -f.x, A.x, R.y, Q.y, -f.y, A.y, R.z, Q.z, -f.z, A.z, 0, 0, 0, 1); c.matrixWorld.copy(c.matrix); c.matrixWorldInverse.copy(c.matrix).invert(); c.matrixWorldAutoUpdate = false;
    const n = 24, z = 9000; c.projectionMatrix.set(U.uPhotoLens.value.x / w, 0, 0, 0, 0, U.uPhotoLens.value.y / w, 0, 0, 0, 0, (z + n) / (n - z), (2 * z * n) / (n - z), 0, 0, -1, 0); c.projectionMatrixInverse.copy(c.projectionMatrix).invert();
  }
  /** how far the nearest thing is in every direction of the photo; again when tiles come or go */
  look(gl: WebGLRenderer, scenes: Scene[], version: number): void {
    if (version === this.drawnFor) return;
    this.drawnFor = version; gl.setRenderTarget(this.seen); gl.setClearColor(0x000000, 0); gl.clear(true, true, false); for (const s of scenes) gl.render(s, this.cam); gl.setRenderTarget(null); this.uniforms.uPhotoOn.value = 1;
  }
  dispose(): void { this.seen.dispose(); (this.uniforms.uPhoto.value as Texture | null)?.dispose(); }
}

const NOT = `uniform vec4 uNot[16];
/** 1: something newer than the photo stands here; 2: and the photo shows its beginnings */
int newer(vec2 p) { for (int i = 0; i < 16; i++) { if (uNot[i].z <= 0.0) break; if (distance(p, uNot[i].xy) < uNot[i].z) return uNot[i].w > 0.5 ? 2 : 1; } return 0; }
`;
export const PHOTO_GLSL = `
uniform sampler2D uPhoto; uniform highp sampler2D uSeen; uniform vec3 uPhotoAt, uPhotoR, uPhotoU, uPhotoF; uniform vec4 uPhotoLens, uBlot; uniform float uPhotoOn;
${NOT}
/** a dull day's picture, a touch clearer */
vec3 crisp(vec3 c) { c = mix(vec3(dot(c, vec3(0.3, 0.59, 0.11))), c, 0.94); return clamp(mix(c, c * c * (3.0 - 2.0 * c), 0.40) * 1.02 - 0.012, 0.0, 1.0); }
vec2 inPhoto(vec3 d) { float w = dot(d, uPhotoF); vec2 q = vec2(dot(d, uPhotoR), dot(d, uPhotoU)) / max(w, 0.01); return q * uPhotoLens.xy * (1.0 + uPhotoLens.z * dot(q, q)) * 0.5 + 0.5; }
/** how far to trust the photo at p on a face looking along n: 0 where its camera could not see it. thick: also turn down points floating before what it saw */
float seenAt(vec3 p, vec3 n, bool thick) {
  vec3 d = p - uPhotoAt; float w = dot(d, uPhotoF); if (w < 24.0) return 0.0; float face = dot(n, -d) / length(d); if (face < 0.02) return 0.0;
  vec2 q = vec2(dot(d, uPhotoR), dot(d, uPhotoU)) / w, s = q * uPhotoLens.xy / uPhotoLens.w * 0.5 + 0.5, c = q * uPhotoLens.xy * (1.0 + uPhotoLens.z * dot(q, q)) * 0.5 + 0.5, e = min(c, 1.0 - c); float ok = smoothstep(0.0, 0.03, min(e.x, e.y)); if (ok <= 0.0) return 0.0;
  // pixels of the photo to a metre of this face
  ok *= smoothstep(0.55, 1.25, uPhotoLens.x * 2000.0 * face / w); if (ok <= 0.0) return 0.0;
  if (uBlot.z > 0.0) { vec2 a = uBlot.xy, b = uBlot.zw - a, u = vec2(c.x, 1.0 - c.y) - a; ok *= smoothstep(0.011, 0.015, abs(u.x - b.x * clamp(u.y / b.y, 0.0, 1.0)) + 9.0 * max(0.0, max(-u.y, u.y - b.y))); }
  vec2 px = 1.0 / vec2(textureSize(uSeen, 0)); float far = 0.0, slack = 1.4 + 2.0 * (1.0 - clamp(face, 0.0, 1.0)) + w * 0.004;
  for (int i = 0; i < 5; i++) { vec2 o = i == 0 ? vec2(0.0) : i == 1 ? vec2(2.0, 0.0) : i == 2 ? vec2(-2.0, 0.0) : i == 3 ? vec2(0.0, 2.0) : vec2(0.0, -2.0); float z = texture(uSeen, s + o * px).r; far += (z <= 0.0 || w < z + slack) && (!thick || (z > 0.0 && w > z - slack * 2.0)) ? 0.2 : 0.0; }
  return ok * smoothstep(0.55, 0.95, far);
}
vec3 photoColor(vec3 p, vec3 dx, vec3 dy) { vec3 d = p - uPhotoAt; vec2 c = inPhoto(d), a = inPhoto(d + dx) - c, b = inPhoto(d + dy) - c; return textureGrad(uPhoto, vec2(c.x, 1.0 - c.y), vec2(a.x, -a.y), vec2(b.x, -b.y)).rgb; }
vec4 photoAt(vec3 p, vec3 n) {
  vec3 dx = dFdx(p), dy = dFdy(p); if (newer(p.xy) != 0) return vec4(0.0); float k = seenAt(p, n, false); return k > 0.0 ? vec4(photoColor(p, dx, dy), k) : vec4(0.0);
}
/** a wall: its own picture; where something stood before it, the same wall higher up; where it looked away, the wall across the block or round the corner */
vec4 photoWall(vec3 p, vec3 n, vec3 mate, float top) {
  vec3 dx = dFdx(p), dy = dFdy(p); if (newer(p.xy) != 0) return vec4(0.0); vec3 sum = vec3(0.0); float left = 1.0, k = seenAt(p, n, false);
  if (k > 0.0) { sum += photoColor(p, dx, dy) * k; left -= k; } if (left < 0.02) return vec4(sum, 1.0); if (mate.z <= 0.0) return vec4(sum / max(1.0 - left, 1e-4), 1.0 - left);
  vec2 r = p.xy - mate.xy, s = vec2(-n.y, n.x); float a = dot(r, s), h = dot(r, n.xy); vec3 toCam = uPhotoAt - p; float side = dot(toCam.xy, s) > 0.0 ? 1.0 : -1.0;
  for (int f = 0; f < 3 && left > 0.02; f++) {
    vec3 q = p, m = n, ex = dx, ey = dy;
    if (f == 1) { q.xy -= 2.0 * h * n.xy; m = -n; } // straight across
    if (f == 2) { m = vec3(s * side, 0.0); float t = mod(a + mate.z, max(2.0 * h, 1.0)) - h; q.xy = mate.xy + m.xy * (mate.z - 0.02) + n.xy * t; ex.xy = n.xy * dot(dx.xy, s); ey.xy = n.xy * dot(dy.xy, s); } // round the corner
    if (dot(m, uPhotoAt - q) <= 0.0) continue;
    // the tallest piece from the top down that the photo saw whole in this column of windows, repeated down to the street
    float down = top - p.z, cap = top > 30.0 ? 5.0 : 0.6; vec2 t = vec2(-m.y, m.x); vec3 col = q; col.xy += t * (4.0 * floor(dot(q.xy, t) / 4.0) + 2.0 - dot(q.xy, t));
    for (int i = 0; i < 6 && left > 0.02; i++) {
      float H = i == 0 ? 86.4 : i == 1 ? 57.6 : i == 2 ? 36.0 : i == 3 ? 21.6 : i == 4 ? 14.4 : 7.2; if (H > top * 0.95 && i < 5) continue;
      float v = min(seenAt(vec3(col.xy, top - cap), m, true), min(seenAt(vec3(col.xy, top - cap - H), m, true), seenAt(vec3(col.xy, top - cap - H * 0.5), m, true)));
      if (v > 0.0) { q.z = down < cap ? p.z : top - cap - mod(down - cap, H); sum += photoColor(q, ex, ey) * v * left; left *= 1.0 - v; }
    }
  }
  return vec4(sum / max(1.0 - left, 1e-4), 1.0 - left);
}
`;
export const SEEN_VERT = `precision highp float; precision highp int;
in vec3 position; in float aGround; uniform mat4 modelMatrix, viewMatrix, projectionMatrix; out float vW; out vec2 vAt;
void main() { vec4 w = modelMatrix * vec4(position.xy, position.z + aGround, 1.0), v = viewMatrix * w; vW = -v.z; vAt = w.xy; gl_Position = projectionMatrix * v; }`;
export const SEEN_FRAG = `precision highp float; precision highp int; in float vW; in vec2 vAt; out vec4 outColor;
${NOT}
void main() { if (newer(vAt) == 1) discard; outColor = vec4(vW, 0.0, 0.0, 1.0); }`;
