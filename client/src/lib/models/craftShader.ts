// SURFACE LOOK for planes and ships — what separates a photo from a toy:
// paint that mirrors the horizon, seams and rivets that appear as the camera
// closes in, weathered steel, corrugated boxes, and a shadow from the sun.
// Everything here is computed from the craft's own coordinates in metres, so it
// costs no textures and no downloads, and each detail fades out before it is
// too small for a pixel (no shimmer). Satellites keep litShader.ts.
//
// Material codes past litShader's: see scripts/models/meshkit.mjs MAT.

export const CRAFT_MATERIAL = { CORRUGATED: 9, HULL: 10, DECK: 11, FOAM: 12, WOOD: 13, TYRE: 14 } as const;

export const VT_CRAFT_GLSL = `
float vtH1(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float vtNoise(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(vtH1(i), vtH1(i + vec2(1.0, 0.0)), f.x), mix(vtH1(i + vec2(0.0, 1.0)), vtH1(i + vec2(1.0, 1.0)), f.x), f.y);
}
float vtFbm(vec2 p) { return 0.5 * vtNoise(p) + 0.27 * vtNoise(p * 2.07 + 7.3) + 0.15 * vtNoise(p * 4.13 + 1.9) + 0.08 * vtNoise(p * 8.3 + 5.1); }
/** coverage of a seam of width w metres every s metres, at px metres per pixel */
float vtSeam(float x, float s, float w, float px) {
  float d = abs(fract(x / s + 0.5) - 0.5) * s, r = max(w, px);
  return (1.0 - smoothstep(0.0, r, d)) * min(1.0, w / r) * (1.0 - smoothstep(0.12, 0.35, px / s));
}
/** the world a craft mirrors: sky with haze and soft cloud, ground or water */
vec3 vtSky(vec3 r, float rough, float day, vec3 below) {
  float h = max(r.z, 0.0);
  vec3 sky = mix(vec3(0.74, 0.84, 0.95), vec3(0.17, 0.36, 0.74), pow(h, 0.55));
  float cl = smoothstep(0.42, 0.78, vtFbm(r.xy / (h + 0.22) * 1.3 + 3.1));
  sky = mix(sky, vec3(1.02, 1.02, 1.03), cl * (1.0 - rough) * smoothstep(0.02, 0.25, h) * 0.75);
  vec3 low = mix(vec3(0.52, 0.57, 0.60), below, smoothstep(0.0, -0.22, r.z));
  float w = 0.015 + rough * 0.75;
  vec3 c = mix(low, sky, smoothstep(-w, w, r.z));
  // after dark the light is neutral, as in litShader: blue would read as the map's cruise colour
  return mix(vec3(dot(c, vec3(0.3, 0.5, 0.2))) * 0.9, c, clamp(day * 2.0 - 1.0, 0.0, 1.0)) * mix(0.30, 1.0, day);
}
/** N, V, L in east/north/up; Nm the normal and p the position in the craft's own metres;
 *  sunlit 0..1 from the shadow map; px metres per pixel; water 1 = ship */
vec4 vtCraft(vec3 srgb, int mat, int slot, vec3 N, vec3 Nm, vec3 V, vec3 L, float ao, float day, float sunlit, vec3 p, float px, float water, mat3 toWorld) {
  vec3 base = pow(srgb, vec3(2.2));
  if (mat == 5) return vec4(srgb * mix(1.25, 1.0, day), 1.0);
  if (mat == 7) return vec4(srgb * mix(0.35, 0.9, day), 0.22);
  float rough = 0.30, metal = 0.0, f0 = 0.045, coat = 1.0;
  vec3 bump = vec3(0.0);            // tilt of the normal, craft frame
  vec3 an = abs(Nm);
  if (mat == 0) {                   // painted skin
    float seam = 0.0, tone = 0.0;
    if (slot == 1 || slot == 3) {   // fuselage: frames and stringer laps
      float th = atan(p.x, p.z);
      seam = max(vtSeam(p.y, 2.12, 0.011, px), 0.8 * vtSeam(th * 1.9, 1.32, 0.009, px));
      tone = vtH1(vec2(floor(p.y / 2.12 + 0.5), floor(th * 1.9 / 1.32 + 0.5))) - 0.5;
      float rivets = (1.0 - smoothstep(0.004, 0.009, length(vec2((fract(p.y / 0.53 + 0.5) - 0.5) * 0.53, (fract(p.z / 0.05) - 0.5) * 0.05)))) * (1.0 - smoothstep(0.004, 0.012, px));
      seam = max(seam, rivets * 0.35);
      bump.y = 0.010 * sin(p.y * 11.85) * (1.0 - smoothstep(0.06, 0.2, px)); // skin pillows between frames
      bump.z = 0.006 * sin(th * 19.0) * (1.0 - smoothstep(0.03, 0.12, px));
    } else if (slot == 2) {         // fin
      seam = max(0.7 * vtSeam(p.z, 1.45, 0.010, px), 0.5 * vtSeam(p.y + p.z * 0.75, 1.9, 0.009, px));
      tone = vtH1(floor(vec2(p.z / 1.45 + 0.5, (p.y + p.z * 0.75) / 1.9 + 0.5))) - 0.5;
    } else if (slot == 4) {         // nacelle
      seam = 0.0;
    } else if (an.z > 0.55) {       // wing and tailplane skins
      seam = max(0.75 * vtSeam(p.x, 2.35, 0.012, px), 0.6 * vtSeam(p.y + abs(p.x) * 0.52, 1.25, 0.010, px));
      tone = 1.6 * (vtH1(floor(vec2(p.x / 2.35 + 0.5, (p.y + abs(p.x) * 0.52) / 1.25 + 0.5))) - 0.5);
      rough = 0.40;
    }
    base *= 1.0 + 0.055 * tone;
    base *= 1.0 - 0.42 * seam;
    // belly and trailing surfaces carry a film of oil and dust, streaked aft
    float dirt = vtFbm(vec2(p.x * 2.6 + p.z * 1.7, p.y * 0.32)) * smoothstep(0.15, -0.9, Nm.z);
    base *= mix(vec3(1.0), vec3(0.80, 0.765, 0.71), clamp(dirt * 0.9, 0.0, 0.75));
    rough = mix(rough, 0.55, dirt);
  }
  else if (mat == 1) { rough = 0.22; metal = 0.92; coat = 0.0; float g = vtNoise(vec2(p.x * 9.0 + p.z * 9.0, p.y * 1.3)); rough += 0.10 * g; base *= 0.92 + 0.12 * g; }
  else if (mat == 2) { rough = 0.05; f0 = 0.07; base *= 0.5; }
  else if (mat == 8) { rough = 0.07; f0 = 0.07; base *= 0.6; }
  else if (mat == 3) { rough = 0.16; f0 = 0.09; }
  else if (mat == 4) { rough = 0.30; metal = 0.8; coat = 0.0; }
  else if (mat == 6) { rough = 0.92; f0 = 0.02; coat = 0.0; }
  else if (mat == 14) { rough = 0.80; f0 = 0.03; coat = 0.0; base *= 0.85 + 0.3 * vtNoise(p.yz * 14.0); }
  else if (mat == 9) {              // corrugated steel box: ribs run up the walls and across the roof
    float along = an.y > 0.6 ? p.x : p.y, ph = along / 0.36 * 6.2832, k = 1.0 - smoothstep(0.10, 0.24, px);
    float t = clamp(sin(ph) * 2.2, -1.0, 1.0) * 0.55 * k;
    if (an.y > 0.6) bump.x = t; else bump.y = t;
    float dent = vtFbm(p.yz * 0.9 + p.x * 0.7);
    bump += (vec3(vtNoise(p.yz * 1.1), vtNoise(p.xz * 1.1 + 4.0), 0.5) - 0.5) * 0.05;
    base *= 1.0 - 0.10 * k * (0.5 + 0.5 * cos(ph));
    base = mix(base, base * vec3(0.72, 0.62, 0.52), smoothstep(0.50, 0.80, dent) * 0.55);
    base *= 0.86 + 0.2 * vtH1(floor(vec2(p.x / 2.44, p.y / 12.2)) + floor(p.z / 2.6));
    rough = 0.52;
  }
  else if (mat == 10) {             // painted ship steel: plates, weld seams, run-off rust, scum at the waterline
    bool house = slot == 2;         // superstructure: smaller plates, cleaner, streaks under the ledges
    float al = an.x > an.y ? p.y : p.x, px1 = house ? 6.0 : 11.5, pz1 = house ? 2.8 : 2.7;
    float seam = max(vtSeam(al, px1, 0.05, px), vtSeam(p.z, pz1, 0.045, px)) * (1.0 - smoothstep(0.7, 0.9, an.z));
    vec2 plate = floor(vec2(al / px1 + 0.5, p.z / pz1 + 0.5));
    bump += (vec3(vtNoise(vec2(al, p.z) * 0.42), vtNoise(vec2(al, p.z) * 0.42 + 9.0), 0.5) - 0.5) * vec3(0.05, 0.07, 0.0) * (house ? 0.5 : 1.0);
    base *= 1.0 + (house ? 0.05 : 0.10) * (vtH1(plate) - 0.5);
    base *= 1.0 - (house ? 0.12 : 0.22) * seam;
    float run = vtNoise(vec2(al * 1.25, p.z * 0.07)) * vtNoise(vec2(al * 0.21 + 3.0, 1.7));
    float rust = smoothstep(0.34, 0.62, run) * smoothstep(0.35, 0.75, vtFbm(vec2(al * 2.2, p.z * 0.35)));
    if (house) rust *= 0.22;
    base = mix(base, vec3(0.15, 0.062, 0.026), rust * 0.44);
    if (house) base *= 1.0 - 0.13 * smoothstep(0.45, 0.8, vtFbm(vec2(al * 1.6, p.z * 0.22)));
    else {
      base = mix(base, base * 0.55 + vec3(0.02, 0.024, 0.018), smoothstep(1.6, 0.0, p.z + 0.5 * vtNoise(vec2(al * 0.7, 2.0))) * 0.7);
      base = mix(base, vec3(dot(base, vec3(0.333))), 0.12 + 0.12 * vtFbm(p.yz * 0.11));
    }
    rough = (house ? 0.48 : 0.42) + 0.25 * rust; coat = house ? 0.5 : 1.0 - rust;
  }
  else if (mat == 11) {             // painted steel deck, worn by feet and weather
    float g = vtFbm(p.xy * 0.55), w = vtFbm(p.xy * vec2(1.7, 0.9) + 11.0);
    base *= 0.74 + 0.48 * g; base = mix(base, vec3(0.16, 0.085, 0.05), smoothstep(0.56, 0.82, w) * 0.4);
    base = mix(base, vec3(dot(base, vec3(0.333))), 0.22);
    base *= 1.0 - 0.16 * max(vtSeam(p.y, 6.0, 0.05, px), vtSeam(p.x, 3.0, 0.05, px));
    rough = 0.85; f0 = 0.03; coat = 0.0;
  }
  else if (mat == 13) { float g = vtNoise(vec2(p.x * 7.0, p.y * 0.6)); base *= 0.8 + 0.35 * g; base *= 1.0 - 0.45 * vtSeam(p.x, 0.14, 0.008, px); rough = 0.7; coat = 0.0; }
  if (dot(bump, bump) > 0.0) { Nm = normalize(Nm + bump); N = normalize(toWorld * Nm); }
  float nl = max(dot(N, L), 0.0), nv = max(dot(N, V), 0.03);
  vec3 H = normalize(L + V);
  float nh = max(dot(N, H), 0.0), vh = max(dot(V, H), 0.0);
  float a2 = pow(rough, 4.0) + 2e-5, d = nh * nh * (a2 - 1.0) + 1.0, k = (rough + 1.0) * (rough + 1.0) * 0.125;
  float spec = a2 / (3.14159 * d * d) / (4.0 * (nl * (1.0 - k) + k) * (nv * (1.0 - k) + k));
  vec3 F0 = mix(vec3(f0), base, metal), F = F0 + (1.0 - F0) * pow(1.0 - vh, 5.0);
  vec3 Fe = F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(1.0 - nv, 5.0);
  if (mat == 0) Fe = min(Fe, vec3(0.30)); // aircraft paint is never a full mirror, even edge on: a dark colour stays dark
  vec3 diff = base * (1.0 - metal), below = mix(vec3(0.235, 0.235, 0.205), vec3(0.035, 0.085, 0.105), water);
  float sun = day * smoothstep(-0.05, 0.12, L.z) * sunlit;
  vec3 sunC = mix(vec3(1.0, 0.80, 0.58), vec3(1.0, 0.965, 0.91), smoothstep(0.05, 0.45, L.z));
  vec3 col = (diff * 0.92 + min(min(spec, 40.0) * F, vec3(mat == 0 ? 0.15 : 40.0)) * 0.9) * nl * sun * sunC * 1.62;
  // light from the whole sky, and what the ground throws back up
  vec3 up = vec3(0.50, 0.60, 0.76) * mix(0.55, 1.0, day), dn = below * (0.55 + 0.75 * max(L.z, 0.0)) * day;
  float dayW = clamp(day * 2.0 - 1.0, 0.0, 1.0);
  up = mix(vec3(dot(up, vec3(0.333))), up, dayW);
  // light trapped in a corner keeps bouncing off pale paint: white hollows go grey, dark ones black
  float hollow = 0.10 + 0.90 * ao; vec3 open = hollow / (1.0 - clamp(base * 1.05, 0.0, 0.92) * (1.0 - hollow));
  col += diff * mix(dn * 1.7, up, smoothstep(-1.0, 1.0, N.z)) * open * 0.78;
  float occ = clamp(ao * 1.25 - 0.1, 0.0, 1.0);
  vec3 R = reflect(-V, N);
  col += vtSky(R, metal > 0.5 ? rough : max(0.04, rough * rough * 1.6), day, below) * Fe * occ * mix(1.0 - rough * 0.6, 1.0, max(metal, coat * 0.6));
  if (mat == 8) col += vec3(1.0, 0.72, 0.36) * 1.6 * (1.0 - day);
  col *= 0.90;
  col = col * (2.51 * col + 0.03) / (col * (2.43 * col + 0.59) + 0.14);
  return vec4(pow(clamp(col, 0.0, 1.0), vec3(0.4545)), 1.0);
}
/** foam a moving hull leaves: broken white water over pale, aerated green;
 *  p in the ship's metres, edge the strength baked into the sheet */
vec4 vtFoam(vec3 srgb, vec3 p, float edge, float speed, float day, float px) {
  float e = edge * (0.55 + 0.45 * clamp(speed, 0.0, 1.0)) * smoothstep(0.0, 0.10, speed);
  vec2 q = p.xy + (vec2(vtFbm(p.xy * 0.19), vtFbm(p.xy * 0.19 + 17.0)) - 0.5) * 3.2; // no straight streaks
  float big = vtNoise(q * vec2(0.12, 0.05)), mid = vtFbm(q * vec2(0.40, 0.17) + 5.0), fine = vtFbm(q * vec2(1.9, 1.2)), lace = vtFbm(q * 6.5 + 2.0);
  fine = mix(fine, 0.5, smoothstep(0.25, 1.0, px)); lace = mix(lace, 0.5, smoothstep(0.05, 0.2, px));
  float close = 1.0 - smoothstep(0.02, 0.12, px), n = big * 0.26 + mid * mix(0.38, 0.24, close) + fine * 0.24 + lace * mix(0.12, 0.26, close);
  float t = mix(0.75, 0.27, pow(clamp(e, 0.0, 1.0), 0.75));
  float white = smoothstep(t, t + 0.20, n) * smoothstep(0.0, 0.10, e);
  white *= 0.72 + 0.28 * smoothstep(0.30, 0.62, mix(fine, lace, 0.4)); // thin places let the water through
  float haze = smoothstep(0.10, 0.80, e) * (0.4 + 0.6 * smoothstep(0.35, 0.7, mid));
  vec3 c = mix(vec3(0.36, 0.60, 0.63), srgb, clamp(white * 1.25, 0.0, 1.0));
  return vec4(c * mix(0.55, 0.96, day), clamp(max(white * 0.94, haze * 0.34), 0.0, 1.0));
}
`;
