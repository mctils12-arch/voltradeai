// galaxy/starSystems: other stars' planets. Past a third of a light year from a star the Milky Way part draws it; inside
// that this one does: the star as a ball, its planets where they are at the clock's time, their orbits, and the band
// where water could be liquid. One system is on the picture at a time, whichever star the camera is nearest.
//
// WHAT LOADS WHEN: the list of stars with the deep sky, this part's shaders with it, one small file of planets when the
// camera comes within three light years of a system. Leaving frees them again.
//
// SIZES. In an overview a true Earth beside its orbit is a quarter of a pixel. So a planet is never drawn smaller than a
// few pixels, always told by the card and the credit line, and by the time it fills a finger's width it is true.
import type { SpaceCard } from "../celestial/spaceCards";
import type { PartMaker } from "./deepSky";
import { AU_M, EARTH_RADIUS_M, LY_M, PC_M, SUN_RADIUS_M, add, cross, dot, len, mul, sub, toScreen, unit, type DeepPart, type DeepSpot, type DeepTarget, type DeepView, type Vec3 } from "./types";
import { keepsOneSide, loadShard, loadSystems, temperateBand, type PlanetFacts, type StarFacts, type SystemFacts, type SystemRow, type Systems } from "./systems/catalog";
import { glowRgb, lightRgb, lookOf, type Look, type Rgb } from "./systems/looks";
import { chance, eccentricAnomaly, fillFor, onOrbit, orbitAngle, orbitOf, skyAxes, type Orbit } from "./systems/orbits";
import { ballAxes, systemGl, type Lamp } from "./systems/systemGl";
import { planetCard, systemCard } from "./systems/systemCards";

/** Inside this the star is a ball of ours, and the sky's own point for it should be gone. */
export const BORDER_M = 0.3 * LY_M;
const LOAD_M = 3 * LY_M;
export const maxFeatures = 4000;
export const vramBudget = 3; // MB: the noise cube, the host points

export interface Body { id: string; name: string; radiusM: number }
export interface PlanetBody extends Body { p: PlanetFacts; orbit: Orbit; look: Look; faces: boolean; warm: number; line: Rgb }
export interface StarBody extends Body { s: StarFacts; rgb: Rgb; cool: Rgb; light: Rgb; orbit: Orbit | null; share: number; tempK: number }
export interface Home { row: SystemRow; facts: SystemFacts; stars: StarBody[]; planets: PlanetBody[]; N: Vec3; earth: Vec3; band: { inner: number; outer: number } | null; bx: Vec3; by: Vec3; widestM: number; closestM: number }

/** A system ready to draw: everything that does not change with the clock. */
export function settle(row: SystemRow, facts: SystemFacts, epochJd: number): Home {
  const sky = skyAxes(row.pos), base = `planet:${row.slug}:`;
  const planets = facts.planets.map((p, k): PlanetBody => {
    const orbit = orbitOf(p, sky, epochJd, fillFor(row, facts.planets, k)), look = lookOf(`${row.slug}:${p.n}`, p);
    const m = Math.max(look.b[0], look.b[1], look.b[2], 0.05);
    return { id: base + p.n, name: p.n.length === 1 ? `${row.name} ${p.n}` : p.n, radiusM: p.r * EARTH_RADIUS_M, p, orbit, look, faces: keepsOneSide(p, facts.stars[0]?.m), warm: Math.min(1, Math.max(0, ((p.T ?? 255) - 225) / 65)),
      line: [0, 1, 2].map((i) => 0.45 * (look.b[i] / m) + 0.3) as unknown as Rgb };
  });
  const mass = facts.stars.reduce((a, s) => a + (s.m ?? 0), 0) || 1;
  const pairOrbit = facts.pair && facts.stars.length === 2 ? facts.pair : null;
  const stars = facts.stars.slice(0, pairOrbit ? 2 : 1).map((s, i): StarBody => {
    const t = s.t ?? row.tempK;
    let orbit: Orbit | null = null, share = 0;
    if (pairOrbit) {
      share = (i ? 1 : -1) * ((facts.stars[1 - i].m ?? mass / 2) / mass);
      orbit = orbitOf({ a: pairOrbit.a, e: pairOrbit.e, P: pairOrbit.P, w: 0 }, sky, epochJd, { ...fillFor(row, facts.planets, 0), M0: 360 * chance(row.slug, 9) });
    }
    return { id: i ? `star:${row.slug}:${i}` : `sys:${row.slug}`, name: facts.stars.length > 1 && pairOrbit ? s.n : row.name, radiusM: (s.r ?? row.radiusSun) * SUN_RADIUS_M, s, rgb: glowRgb(t), cool: glowRgb(t * 0.8), light: lightRgb(t), orbit, share, tempK: t };
  });
  const N = planets[0]?.orbit.N ?? sky.north;
  const bx = unit(planets[0]?.orbit.A ?? sky.east);
  return { row, facts, stars, planets, N, earth: sky.earth, band: facts.L ? temperateBand(facts.L, stars[0].tempK) : null, bx, by: cross(N, bx),
    widestM: Math.max(...planets.map((p) => p.orbit.a * (1 + p.orbit.e))), closestM: Math.min(...planets.map((p) => p.orbit.a * (1 - p.orbit.e))) };
}
export const planetAt = (b: PlanetBody, timeMs: number): Vec3 => onOrbit(b.orbit, orbitAngle(b.orbit, timeMs));
export const starAt = (b: StarBody, timeMs: number): Vec3 => (b.orbit ? mul(onOrbit(b.orbit, orbitAngle(b.orbit, timeMs)), b.share) : { x: 0, y: 0, z: 0 });

/** The size a ball is drawn at, pixels across the middle to the edge: its true one, never under `least`, with no step between. */
export const drawnPx = (truePx: number, least: number): number => (truePx ** 4 + least ** 4) ** 0.25;
const ramp = (a: number, b: number, x: number): number => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/** How much of a height a thing may fill when you fly to it; a phone held upright is narrower than it is high. */
const FAR_FILL = 5.2;

export const starSystems: PartMaker = ({ gl, signal, onUpdate }) => {
  const G = systemGl(gl, onUpdate, signal);
  let all: Systems | null = null, home: Home | null = null, asking = "", failed = 0, gone = false;
  let near: { row: SystemRow; dist: number } | null = null, nearKey = "";
  let dotRows: SystemRow[] = [];
  const files = new Map<number, Promise<Record<string, SystemFacts>>>();
  loadSystems(signal).then((s) => {
    if (gone) return;
    all = s;
    // the hosts the star catalogue does not hold, in parsecs, with how bright each really is
    dotRows = s.rows.filter((r) => !r.hip);
    const p = new Float32Array(dotRows.length * 4), c = new Float32Array(dotRows.length * 3);
    dotRows.forEach((r, i) => { p.set([r.pos.x / PC_M, r.pos.y / PC_M, r.pos.z / PC_M, r.radiusSun ** 2 * (r.tempK / 5772) ** 4], i * 4); c.set(glowRgb(r.tempK), i * 3); });
    G.setDots(p, c);
    onUpdate();
  }).catch((e) => { if (!signal.aborted) console.error("[star systems] the list did not load", e); });

  function nearest(cam: Vec3): typeof near {
    const k = `${cam.x},${cam.y},${cam.z}`;
    if (!all || k === nearKey) return near;
    nearKey = k;
    let best = Infinity, row: SystemRow | null = null;
    for (const r of all.rows) { const dx = r.pos.x - cam.x, dy = r.pos.y - cam.y, dz = r.pos.z - cam.z, d = dx * dx + dy * dy + dz * dz; if (d < best) { best = d; row = r; } }
    return (near = row ? { row, dist: Math.sqrt(best) } : null);
  }
  function want(row: SystemRow): void {
    if (home?.row === row || asking === row.slug || failed > 3) return;
    asking = row.slug;
    let f = files.get(row.shard);
    if (!f) { if (files.size > 5) files.clear(); files.set(row.shard, (f = loadShard(row.shard, signal))); }
    f.then((d) => {
      if (gone || asking !== row.slug || !all) return;
      asking = "";
      if (d[row.slug]?.planets.length) { home = settle(row, d[row.slug], all.epochJd); targetList = null; failed = 0; onUpdate(); }
    }).catch((e) => {
      files.delete(row.shard);
      if (signal.aborted || gone) return;
      failed++; console.error("[star systems] a system's planets did not load", row.slug, e);
      setTimeout(() => { if (asking === row.slug) asking = ""; onUpdate(); }, 1500 * failed);
    });
  }

  let targetList: DeepTarget[] | null = null;
  const from = (h: Home): Vec3 => unit(add(mul(h.earth, 0.75), mul(h.N, dot(h.N, h.earth) < -0.2 ? -0.62 : 0.62)));   // the side you come from, a little above the orbits
  function targets(): DeepTarget[] {
    if (targetList || !all) return targetList ?? [];
    const out: DeepTarget[] = all.rows.map((r) => ({
      id: `sys:${r.slug}`, name: r.name, kind: "system", at: () => r.pos, radiusM: r.radiusSun * SUN_RADIUS_M,
      viewM: Math.max(r.widestAu * AU_M * 3.1, r.radiusSun * SUN_RADIUS_M * 8), nearM: r.radiusSun * SUN_RADIUS_M * 1.6,
    }));
    if (home) {
      const h = home, sys = out.find((t) => t.id === `sys:${h.row.slug}`)!;
      sys.from = () => from(h);
      for (const b of h.planets) out.push({
        id: b.id, name: b.name, kind: "planet", parentId: sys.id, at: (t) => add(h.row.pos, planetAt(b, t)), radiusM: b.radiusM, viewM: b.radiusM * FAR_FILL, nearM: b.radiusM * 1.35,
        // three quarters lit, with the terminator in view
        from: (t) => { const s = unit(mul(planetAt(b, t), -1)); return unit(add(add(mul(s, 0.62), mul(cross(b.orbit.N, s), -0.72)), mul(b.orbit.N, 0.24))); },
      });
      for (const s of h.stars.slice(1)) out.push({ id: s.id, name: s.name, kind: "star", parentId: sys.id, at: (t) => add(h.row.pos, starAt(s, t)), radiusM: s.radiusM, viewM: s.radiusM * FAR_FILL, nearM: s.radiusM * 1.6 });
    }
    return (targetList = out);
  }

  /** what is where this frame, from the camera, with the size it is drawn at. */
  interface Placed { rel: Vec3; pos: Vec3; dist: number; px: number; truePx: number; depth: number }
  interface Scene { h: Home; stars: (Placed & { b: StarBody })[]; planets: (Placed & { b: PlanetBody })[]; spread: number; show: number; close: number }
  let sceneKey = "", scene: Scene | null = null;
  function place(v: DeepView): Scene | null {
    const n = nearest(v.cam);
    if (!n || !home || home.row !== n.row || n.dist > BORDER_M) return null;
    const key = `${home.row.slug},${v.timeMs},${v.k},${v.cam.x},${v.cam.y},${v.cam.z},${v.basis.f.x},${v.basis.f.y},${v.basis.f.z}`;
    if (key === sceneKey) return scene;
    sceneKey = key;
    const h = home, origin = sub(h.row.pos, v.cam);
    const put = (pos: Vec3, R: number): Placed => { const rel = add(origin, pos), dist = len(rel); return { rel, pos, dist, truePx: (v.k * R) / Math.max(dist, R * 1.0001), px: 0, depth: dot(rel, v.basis.f) }; };
    const stars = h.stars.map((b) => ({ b, ...put(starAt(b, v.timeMs), b.radiusM) })), planets = h.planets.map((b) => ({ b, ...put(planetAt(b, v.timeMs), b.radiusM) }));
    const spread = (v.k * h.widestM) / Math.max(n.dist, 1), show = ramp(5, 22, spread);
    const close = ramp(9, 46, Math.max(0, ...planets.map((p) => p.truePx)));            // 1 beside a planet: the others go back to true
    for (const s of stars) s.px = drawnPx(s.truePx, Math.min(9 + 3 * ramp(200, 900, v.w), Math.max(1.4, ((v.k * h.closestM) / Math.max(s.dist, 1)) * 0.36 + 1.2)) * (1 - 0.8 * close));
    for (const p of planets) {
      const least = Math.min(15, Math.max(4.6, 6.2 * (p.b.p.r ** 0.38)));
      const room = (v.k * p.b.orbit.a * 0.2) / Math.max(p.dist, 1);
      p.px = drawnPx(p.truePx, Math.max(0.9, Math.min(least, room) * (1 - 0.72 * close)));
    }
    return (scene = { h, stars, planets, spread, show, close });
  }

  const part: DeepPart = {
    draw(v, alpha) {
      if (G.failed()) return false;
      if (!all || !G.ready()) return true;
      const n = nearest(v.cam);
      if (n && n.dist < LOAD_M) want(n.row); else if (home && n && n.dist > LOAD_M * 2) { home = null; targetList = null; files.clear(); }
      G.begin(v);
      const s = place(v);
      G.dots(mul(v.cam, 1 / PC_M), n && n.dist < BORDER_M && s ? dotRows.indexOf(n.row) : -1, alpha);
      if (!s) return !!n && n.dist < LOAD_M && home?.row !== n.row && failed <= 3;
      const { h } = s, fade = ramp(BORDER_M, BORDER_M * 0.2, n!.dist);
      const lampsAt = (pos: Vec3): Lamp[] => {
        const l = s.stars.map((x) => { const d = sub(x.pos, pos), D = len(d); return { dir: mul(d, 1 / D), half: Math.asin(Math.min(1, x.b.radiusM / D)), flux: (x.b.radiusM / D) ** 2 * x.b.tempK ** 4, x }; });
        const sum = l.reduce((a, b) => a + b.flux, 0) || 1;
        return l.map((q) => ({ dir: q.dir, half: q.half, rgb: q.x.b.light.map((c) => c * 1.3 * (q.flux / sum)) as unknown as Rgb }));
      };
      const suns = s.stars.map((x) => { const q = toScreen(add(x.pos, h.row.pos), v); return [q?.x ?? 0, q?.y ?? 0, q ? x.px : -1, x.depth] as const; });
      const lines = (): void => {
        if (s.show <= 0.01) return;
        for (const p of s.planets) G.orbit({ rel: p.rel, A: p.b.orbit.A, B: p.b.orbit.B, E: orbitAngle(p.b.orbit, v.timeMs), rgb: p.b.line, wide: 1.25, alpha: alpha * s.show * (1 - 0.9 * s.close) * 0.5, suns });
      };
      if (h.band && s.show > 0.01) G.band(sub(h.row.pos, v.cam), h.bx, h.by, h.band.inner, h.band.outer, alpha * s.show * (1 - s.close));
      const drawStar = (x: Scene["stars"][number]): void => {
        const R = (x.px / x.truePx) * x.b.radiusM, big = ramp(12, 160, x.px), t = x.b.tempK, ax = ballAxes(h.N, h.bx);
        // a point of light far out, and close by dim enough to see its face
        G.star({ rel: x.rel, radiusM: Math.min(R, x.dist * 0.98), ...ax, alpha: alpha * fade }, { rgb: x.b.rgb, cool: x.b.cool, spots: t < 5300 ? 0.95 : t < 6500 ? 0.5 : 0, cells: t < 4000 ? 5 : t < 6500 ? 7 : 10, power: 2.8 - 1.75 * big, halo: 1 - 0.55 * big, seed: chance(x.b.id, 4) * 40, reach: x.px < 40 ? 7 : x.px < 160 ? 4.2 : 2.3 });
      };
      const drawPlanet = (p: Scene["planets"][number]): void => {
        const a = alpha * s.show;
        if (a > 0.01) G.planet({ rel: p.rel, radiusM: (p.px / p.truePx) * p.b.radiusM, ...ballAxes(p.b.orbit.N, unit(sub(s.stars[0].pos, p.pos))), alpha: a }, p.b.look, lampsAt(p.pos), p.b.faces, p.b.warm, 0.42 * (1 - ramp(10, 40, p.truePx)) * (1 - ramp(0.2, 0.8, s.close)));
      };
      // a planet whose picture meets a star's from behind goes first, then the stars, the orbits, and every other planet
      const behind = (p: Scene["planets"][number]): boolean => { const q = toScreen(add(p.pos, h.row.pos), v); return !!q && s.stars.some((x, i) => p.dist > x.dist && Math.hypot(q.x - suns[i][0], q.y - suns[i][1]) < x.px + p.px); };
      const far = (a: Placed, b: Placed): number => b.dist - a.dist, hid = s.planets.filter(behind);
      hid.sort(far).forEach(drawPlanet);
      s.stars.slice().sort(far).forEach(drawStar);
      lines();
      s.planets.filter((p) => !hid.includes(p)).sort(far).forEach(drawPlanet);
      return false;
    },
    spots(v) {
      if (!all) return [];
      const out: DeepSpot[] = [], s = place(v), W = v.w + 40, H = v.h + 20;
      const say = (p: Vec3, o: Omit<DeepSpot, "x" | "y">): void => { const q = toScreen(p, v); if (q && q.x > -40 && q.y > -20 && q.x < W && q.y < H && o.alpha > 0.03) out.push({ ...o, x: q.x, y: q.y }); };
      if (s) {
        const lead = s.planets.some((p) => p.truePx > 60);
        for (const p of s.planets) say(add(p.pos, s.h.row.pos), { id: p.b.id, name: p.b.name, r: Math.max(16, p.px + 6), rank: 60 + p.px - (p.dist > s.stars[0].dist ? 1 : 0), alpha: lead && p.truePx > 60 ? 0 : s.show });
        for (const x of s.stars) say(add(x.pos, s.h.row.pos), { id: x.b.id, name: x.b.name, note: s.show < 0.5 ? `${s.h.planets.length} ${s.h.planets.length === 1 ? "planet" : "planets"}` : undefined, r: Math.max(18, x.px + 6), rank: 80, alpha: x.truePx > 90 ? 0 : 1 });
        return out;
      }
      // between the stars: the ones near the camera, and the famous ones from farther off
      const c = v.cam;
      const seen: { r: SystemRow; d: number; k: number }[] = [];
      for (const r of all.rows) { const d = Math.hypot(r.pos.x - c.x, r.pos.y - c.y, r.pos.z - c.z), reach = (5 + r.fame * 9) * PC_M; if (d < reach) seen.push({ r, d, k: r.fame * 4 + 10 * (1 - d / reach) }); }
      if (Math.hypot(c.x, c.y, c.z) < 0.02 * PC_M) return [];           // still among our own planets
      seen.sort((a, b) => b.k - a.k).slice(0, 14).forEach(({ r, d, k }) => say(r.pos, { id: `sys:${r.slug}`, name: r.name, note: `${r.planets} ${r.planets === 1 ? "planet" : "planets"}`, r: 18, rank: 20 + k, alpha: ramp((5 + r.fame * 9) * PC_M, (5 + r.fame * 9) * 0.8 * PC_M, d) }));
      return out;
    },
    targets,
    card(id): SpaceCard | null {
      if (!all) return null;
      const [kind, slug, n] = id.split(":"), row = all.bySlug.get(slug);
      if (!row || (kind !== "sys" && kind !== "planet" && kind !== "star")) return null;
      const f = home?.row === row ? home.facts : null;
      if (kind !== "planet") return systemCard(row, f, all);
      const p = f?.planets.find((q) => q.n === n);
      return p && f ? planetCard(row, f, p, all) : null;
    },
    credits(v) {
      const s = place(v);
      if (!s || !all) return [];
      const larger = s.planets.some((p) => p.px > p.truePx * 1.6 && p.px > 2);
      return [{ text: `Planets' looks are an artist's view; orbits and sizes are measured. Star systems: ${all.source} (MIT), as of ${all.asOf}.${larger ? " Planets are drawn larger than they are until you come close." : ""}`, short: "Artist's view" }];
    },
    dispose() { gone = true; G.dispose(); files.clear(); home = null; scene = null; all = null; },
  };
  return part;
};
export { eccentricAnomaly };
