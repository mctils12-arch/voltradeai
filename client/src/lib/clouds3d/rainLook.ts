// rainLook - what the 3D weather radar brings to the clouds' own walk (GLSL).
//
// Clouds and radar are walked in one pass, so each hides the other rightly and
// both together cost little more than one. The radar layer hands its own words
// in here (CloudViewOptions.look); these stand in until it does. Pure text.

export interface RainLook {
  /** vec3 classicColor(float dbz): the radar's own colours, 0..1 */
  color: string;
  /** float classicDense(float dbz): how much an echo hides, per km of it (the clouds' own rain: up to 0.8) */
  dense: string;
  /** float shaped(float dbz, float topKm, float h): an echo known only from above, strength and top, at a height (km) */
  shape: string;
}

export const PLAIN_LOOK: RainLook = {
  color: `vec3 classicColor(float dbz) {
  vec3 c = mix(vec3(0.02, 0.62, 0.95), vec3(0.00, 0.20, 0.90), smoothstep(10.0, 19.0, dbz));
  c = mix(c, vec3(0.05, 0.80, 0.15), smoothstep(19.0, 24.0, dbz));
  c = mix(c, vec3(0.00, 0.50, 0.05), smoothstep(27.0, 34.0, dbz));
  c = mix(c, vec3(1.00, 0.90, 0.05), smoothstep(34.0, 39.0, dbz));
  c = mix(c, vec3(1.00, 0.55, 0.00), smoothstep(42.0, 48.0, dbz));
  c = mix(c, vec3(0.90, 0.02, 0.02), smoothstep(48.0, 53.0, dbz));
  return mix(c, vec3(0.85, 0.10, 0.85), smoothstep(62.0, 67.0, dbz));
}`,
  dense: `float classicDense(float dbz) { float k = smoothstep(9.0, 55.0, dbz); return 0.10 + 1.6 * k * k; }`,
  shape: `float shaped(float dbz, float topKm, float h) { // as strong as measured up to half its height, then weaker up to 18 dBZ at the top
  if (dbz <= 0.0 || h > topKm + 0.6) return 0.0;
  return mix(dbz, min(dbz, 18.0), smoothstep(0.45, 1.0, h / max(topKm, 0.5))) * (1.0 - smoothstep(topKm, topKm + 0.6, h));
}`,
};
