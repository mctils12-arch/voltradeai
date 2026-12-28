// LIGHTING for the craft models — one GLSL function every model layer shares,
// so a plane, a ship and a satellite are lit by the same sun with the same
// materials. Material codes mirror scripts/models/meshkit.mjs MAT.
//
// Inputs are in the craft's local east/north/up frame: N the surface normal,
// V toward the camera, L toward the sun. `day` is 0 (night) to 1 (full sun);
// `space` 1 = above the air (black sky, bright Earth below). The night side
// keeps a floor of light: these are map symbols too and must stay readable.

export const MATERIAL = { PAINT: 0, METAL: 1, GLASS: 2, CELL: 3, FOIL: 4, LIGHT: 5, MATTE: 6, DISC: 7, WINDOW: 8 } as const;
export const PAINT_SLOT = { NONE: 0, BODY: 1, TAIL: 2, BELLY: 3, ENGINE: 4, STRIPE: 5 } as const;
export const VERTEX_FLAG = { DECAL: 1, GEAR: 2, ONESIDE: 4 } as const;

export const VT_LIT_GLSL = `
vec3 vtEnv(vec3 r, float day, float space) {
  float up = smoothstep(-0.55, 0.05, r.z);
  vec3 air = mix(vec3(0.24, 0.23, 0.20), mix(vec3(0.62, 0.70, 0.80), vec3(0.24, 0.42, 0.72), clamp(r.z, 0.0, 1.0)), up) * mix(0.16, 1.0, day);
  // Night light is neutral: a blue sky on white paint read as the map's blue "cruise" band.
  air = mix(vec3(dot(air, vec3(0.3, 0.5, 0.2))) * vec3(1.18, 1.2, 1.24), air, clamp(day * 2.0 - 1.0, 0.0, 1.0));
  vec3 orbit = mix(vec3(0.20, 0.34, 0.52) * mix(0.10, 1.0, day), vec3(0.012, 0.014, 0.02), smoothstep(-0.25, 0.35, r.z));
  return mix(air, orbit, space);
}
float vtHash(vec3 p) { return fract(sin(dot(p, vec3(12.9898, 78.233, 37.719))) * 43758.55); }
vec3 vtCrinkle(vec3 p) {                       // smooth random tilt for foil
  vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  vec3 r = vec3(0.0);
  for (int k = 0; k < 8; k++) {
    vec3 c = vec3(float(k & 1), float((k >> 1) & 1), float((k >> 2) & 1));
    vec3 w = mix(1.0 - f, f, c); vec3 q = i + c;
    r += w.x * w.y * w.z * vec3(vtHash(q), vtHash(q + 7.1), vtHash(q + 3.7));
  }
  return r - 0.5;
}
vec4 vtLit(vec3 srgb, int mat, vec3 N, vec3 V, vec3 L, float ao, float day, float space, vec3 local) {
  vec3 base = pow(srgb, vec3(2.2));
  if (mat == 5) return vec4(srgb * mix(1.25, 1.0, day), 1.0);
  if (mat == 7) return vec4(srgb * mix(0.35, 0.9, day), 0.22);
  float rough = 0.42, metal = 0.0, f0 = 0.04;
  if (mat == 1) { rough = 0.34; metal = 0.85; }
  else if (mat == 2) { rough = 0.08; f0 = 0.10; }
  else if (mat == 3) { rough = 0.16; f0 = 0.09; }
  else if (mat == 4) {                       // crinkled insulation foil
    N = normalize(N + 0.75 * vtCrinkle(local * 7.0) + 0.45 * vtCrinkle(local * 19.0));
    rough = 0.28; metal = 0.80;
  }
  else if (mat == 6) { rough = 0.9; f0 = 0.02; }
  else if (mat == 8) { rough = 0.10; f0 = 0.09; }
  float nl = max(dot(N, L), 0.0), nv = max(dot(N, V), 0.02);
  vec3 H = normalize(L + V);
  float nh = max(dot(N, H), 0.0), vh = max(dot(V, H), 0.0);
  float a2 = pow(rough, 4.0) + 1e-4;
  float d = nh * nh * (a2 - 1.0) + 1.0;
  float k = (rough + 1.0) * (rough + 1.0) * 0.125;
  float spec = a2 / (3.14159 * d * d) / (4.0 * (nl * (1.0 - k) + k) * (nv * (1.0 - k) + k));
  vec3 F0 = mix(vec3(f0), base, metal);
  vec3 F = F0 + (1.0 - F0) * pow(1.0 - vh, 5.0);
  vec3 Fe = F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(1.0 - nv, 5.0);
  vec3 diff = base * (1.0 - metal);
  float sunUp = smoothstep(-0.05, 0.12, L.z);
  float sun = mix(day * sunUp * 2.1, day * 2.9, space); // no air, no haze: harder and brighter in orbit
  vec3 col = (diff / 3.14159 * 3.0 + min(spec, 6.0) * F) * nl * sun * vec3(1.0, 0.965, 0.90) * mix(0.35, 1.0, ao) * 0.72;
  // sky and ground bounce, plus the readability floor
  vec3 amb = mix(vtEnv(N, day, space) * 0.95 + 0.05, vtEnv(N, day, space) * 0.9 + 0.13, space);
  col += diff * amb * ao;
  col += vtEnv(reflect(-V, N), day, space) * Fe * mix(1.0, ao, 0.8) * (1.0 - rough * 0.55);
  if (mat == 8) col += vec3(1.0, 0.72, 0.36) * 0.9 * (1.0 - day);   // cabin lights at night
  col = col * (2.51 * col + 0.03) / (col * (2.43 * col + 0.59) + 0.14);
  return vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
`;
