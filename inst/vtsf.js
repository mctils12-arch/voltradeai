"use strict";
var VTSF = (() => {
  var __defProp = Object.defineProperty;
  var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
  var __getOwnPropNames = Object.getOwnPropertyNames;
  var __hasOwnProp = Object.prototype.hasOwnProperty;
  var __export = (target, all) => {
    for (var name in all)
      __defProp(target, name, { get: all[name], enumerable: true });
  };
  var __copyProps = (to, from, except, desc) => {
    if (from && typeof from === "object" || typeof from === "function") {
      for (let key of __getOwnPropNames(from))
        if (!__hasOwnProp.call(to, key) && key !== except)
          __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
    }
    return to;
  };
  var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

  // e.ts
  var e_exports = {};
  __export(e_exports, {
    LUNAR_SITES: () => LUNAR_SITES,
    mountSpaceFrame: () => mountSpaceFrame
  });

  // client/src/lib/celestial/solarSystem.ts
  var DEG = Math.PI / 180;
  var DAY0_MS = Date.UTC(1999, 11, 31, 0, 0, 0);
  var MS_PER_DAY = 864e5;
  function dayNumber(dateMs) {
    return (dateMs - DAY0_MS) / MS_PER_DAY;
  }
  var AU_M = 149597870700;
  var EARTH_EQ_RADIUS_M = 6378137;
  var BODY_RADIUS_M = {
    sun: 6957e5,
    mercury: 2439700,
    venus: 6051800,
    earth: 6371e3,
    moon: 1737400,
    mars: 3389500,
    jupiter: 69911e3,
    saturn: 58232e3,
    uranus: 25362e3,
    neptune: 24622e3
  };
  var BODY_ORDER = [
    "sun",
    "mercury",
    "venus",
    "earth",
    "moon",
    "mars",
    "jupiter",
    "saturn",
    "uranus",
    "neptune"
  ];
  var ELEMENTS = {
    sunGeocentric: (d) => ({
      N: 0,
      i: 0,
      w: 282.9404 + 470935e-10 * d,
      a: 1,
      e: 0.016709 - 1151e-12 * d,
      M: 356.047 + 0.9856002585 * d
    }),
    moon: (d) => ({
      N: 125.1228 - 0.0529538083 * d,
      i: 5.1454,
      w: 318.0634 + 0.1643573223 * d,
      a: 60.2666,
      // Earth radii (§4 note)
      e: 0.0549,
      M: 115.3654 + 13.0649929509 * d
    }),
    mercury: (d) => ({
      N: 48.3313 + 324587e-10 * d,
      i: 7.0047 + 5e-8 * d,
      w: 29.1241 + 101444e-10 * d,
      a: 0.387098,
      e: 0.205635 + 559e-12 * d,
      M: 168.6562 + 4.0923344368 * d
    }),
    venus: (d) => ({
      N: 76.6799 + 24659e-9 * d,
      i: 3.3946 + 275e-10 * d,
      w: 54.891 + 138374e-10 * d,
      a: 0.72333,
      e: 6773e-6 - 1302e-12 * d,
      M: 48.0052 + 1.6021302244 * d
    }),
    mars: (d) => ({
      N: 49.5574 + 211081e-10 * d,
      i: 1.8497 - 178e-10 * d,
      w: 286.5016 + 292961e-10 * d,
      a: 1.523688,
      e: 0.093405 + 2516e-12 * d,
      M: 18.6021 + 0.5240207766 * d
    }),
    jupiter: (d) => ({
      N: 100.4542 + 276854e-10 * d,
      i: 1.303 - 1557e-10 * d,
      w: 273.8777 + 164505e-10 * d,
      a: 5.20256,
      e: 0.048498 + 4469e-12 * d,
      M: 19.895 + 0.0830853001 * d
    }),
    saturn: (d) => ({
      N: 113.6634 + 23898e-9 * d,
      i: 2.4886 - 1081e-10 * d,
      w: 339.3939 + 297661e-10 * d,
      a: 9.55475,
      e: 0.055546 - 9499e-12 * d,
      M: 316.967 + 0.0334442282 * d
    }),
    uranus: (d) => ({
      N: 74.0005 + 13978e-9 * d,
      i: 0.7733 + 19e-9 * d,
      w: 96.6612 + 30565e-9 * d,
      a: 19.18171 - 155e-10 * d,
      e: 0.047318 + 745e-11 * d,
      M: 142.5905 + 0.011725806 * d
    }),
    neptune: (d) => ({
      N: 131.7806 + 30173e-9 * d,
      i: 1.77 - 255e-9 * d,
      w: 272.8461 - 6027e-9 * d,
      a: 30.05826 + 3313e-11 * d,
      e: 8606e-6 + 215e-11 * d,
      M: 260.2471 + 5995147e-9 * d
    })
  };
  var norm360 = (deg) => (deg % 360 + 360) % 360;
  function eccentricAnomalyRad(Mdeg, e) {
    const M = norm360(Mdeg) * DEG;
    let E = M + e * Math.sin(M) * (1 + e * Math.cos(M));
    for (let iter = 0; iter < 25; iter++) {
      const dE = (E - e * Math.sin(E) - M) / (1 - e * Math.cos(E));
      E -= dE;
      if (Math.abs(dE) < 1e-9) break;
    }
    return E;
  }
  function elementsToSpherical(el) {
    const E = eccentricAnomalyRad(el.M, el.e);
    const xv = el.a * (Math.cos(E) - el.e);
    const yv = el.a * Math.sqrt(1 - el.e * el.e) * Math.sin(E);
    const v = Math.atan2(yv, xv);
    const r = Math.hypot(xv, yv);
    const N = el.N * DEG;
    const i = el.i * DEG;
    const vw = v + el.w * DEG;
    const xh = r * (Math.cos(N) * Math.cos(vw) - Math.sin(N) * Math.sin(vw) * Math.cos(i));
    const yh = r * (Math.sin(N) * Math.cos(vw) + Math.cos(N) * Math.sin(vw) * Math.cos(i));
    const zh = r * Math.sin(vw) * Math.sin(i);
    return {
      lonDeg: norm360(Math.atan2(yh, xh) / DEG),
      latDeg: Math.atan2(zh, Math.hypot(xh, yh)) / DEG,
      r
    };
  }
  function sphericalToVec(s) {
    const lon = s.lonDeg * DEG;
    const lat = s.latDeg * DEG;
    return {
      x: s.r * Math.cos(lat) * Math.cos(lon),
      y: s.r * Math.cos(lat) * Math.sin(lon),
      z: s.r * Math.sin(lat)
    };
  }
  function moonPerturbed(d) {
    const mo = ELEMENTS.moon(d);
    const su = ELEMENTS.sunGeocentric(d);
    const base = elementsToSpherical(mo);
    const Ms = su.M;
    const Mm = mo.M;
    const Nm = mo.N;
    const Ls = Ms + su.w;
    const Lm = Mm + mo.w + Nm;
    const D = Lm - Ls;
    const F = Lm - Nm;
    const s = (x) => Math.sin(x * DEG);
    const c = (x) => Math.cos(x * DEG);
    const dLon = -1.274 * s(Mm - 2 * D) + 0.658 * s(2 * D) - 0.186 * s(Ms) - 0.059 * s(2 * Mm - 2 * D) - 0.057 * s(Mm - 2 * D + Ms) + 0.053 * s(Mm + 2 * D) + 0.046 * s(2 * D - Ms) + 0.041 * s(Mm - Ms) - 0.035 * s(D) - 0.031 * s(Mm + Ms) - 0.015 * s(2 * F - 2 * D) + 0.011 * s(Mm - 4 * D);
    const dLat = -0.173 * s(F - 2 * D) - 0.055 * s(Mm - F - 2 * D) - 0.046 * s(Mm + F - 2 * D) + 0.033 * s(F + 2 * D) + 0.017 * s(2 * Mm + F);
    const dR = -0.58 * c(Mm - 2 * D) - 0.46 * c(2 * D);
    return {
      lonDeg: norm360(base.lonDeg + dLon),
      latDeg: base.latDeg + dLat,
      r: base.r + dR
    };
  }
  function outerPerturbations(d) {
    const Mj = ELEMENTS.jupiter(d).M;
    const Ms = ELEMENTS.saturn(d).M;
    const Mu = ELEMENTS.uranus(d).M;
    const s = (x) => Math.sin(x * DEG);
    const c = (x) => Math.cos(x * DEG);
    return {
      jupiterLon: -0.332 * s(2 * Mj - 5 * Ms - 67.6) - 0.056 * s(2 * Mj - 2 * Ms + 21) + 0.042 * s(3 * Mj - 5 * Ms + 21) - 0.036 * s(Mj - 2 * Ms) + 0.022 * c(Mj - Ms) + 0.023 * s(2 * Mj - 3 * Ms + 52) - 0.016 * s(Mj - 5 * Ms - 69),
      saturnLon: 0.812 * s(2 * Mj - 5 * Ms - 67.6) - 0.229 * c(2 * Mj - 4 * Ms - 2) + 0.119 * s(Mj - 2 * Ms - 3) + 0.046 * s(2 * Mj - 6 * Ms - 69) + 0.014 * s(Mj - 3 * Ms + 32),
      saturnLat: -0.02 * c(2 * Mj - 4 * Ms - 2) + 0.018 * s(2 * Mj - 6 * Ms - 49),
      uranusLon: 0.04 * s(Ms - 2 * Mu + 6) + 0.035 * s(Ms - 3 * Mu + 33) - 0.015 * s(Mj - Mu + 20)
    };
  }
  var NAMES = {
    sun: "Sun",
    mercury: "Mercury",
    venus: "Venus",
    earth: "Earth",
    moon: "Moon",
    mars: "Mars",
    jupiter: "Jupiter",
    saturn: "Saturn",
    uranus: "Uranus",
    neptune: "Neptune"
  };
  var sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
  var len = (v) => Math.hypot(v.x, v.y, v.z);
  function angularDiameterDeg(radiusM, distanceM) {
    if (!(distanceM > radiusM)) return 180;
    return 2 * Math.asin(radiusM / distanceM) / DEG;
  }
  function solarSystemState(dateMs) {
    const d = dayNumber(dateMs);
    const sunGeoSph = elementsToSpherical(ELEMENTS.sunGeocentric(d));
    const sunGeo = sphericalToVec(sunGeoSph);
    const earthHelio = { x: -sunGeo.x, y: -sunGeo.y, z: -sunGeo.z };
    const moonSph = moonPerturbed(d);
    const moonGeo = sphericalToVec({
      lonDeg: moonSph.lonDeg,
      latDeg: moonSph.latDeg,
      r: moonSph.r * EARTH_EQ_RADIUS_M / AU_M
    });
    const pert = outerPerturbations(d);
    const helioSph = (id) => {
      const s = elementsToSpherical(ELEMENTS[id](d));
      if (id === "jupiter") s.lonDeg = norm360(s.lonDeg + pert.jupiterLon);
      if (id === "saturn") {
        s.lonDeg = norm360(s.lonDeg + pert.saturnLon);
        s.latDeg += pert.saturnLat;
      }
      if (id === "uranus") s.lonDeg = norm360(s.lonDeg + pert.uranusLon);
      return s;
    };
    const helioOf = {
      sun: { x: 0, y: 0, z: 0 },
      earth: earthHelio,
      moon: { x: earthHelio.x + moonGeo.x, y: earthHelio.y + moonGeo.y, z: earthHelio.z + moonGeo.z },
      mercury: sphericalToVec(helioSph("mercury")),
      venus: sphericalToVec(helioSph("venus")),
      mars: sphericalToVec(helioSph("mars")),
      jupiter: sphericalToVec(helioSph("jupiter")),
      saturn: sphericalToVec(helioSph("saturn")),
      uranus: sphericalToVec(helioSph("uranus")),
      neptune: sphericalToVec(helioSph("neptune"))
    };
    return BODY_ORDER.map((id) => {
      const helio = helioOf[id];
      const geo = id === "moon" ? moonGeo : sub(helio, earthHelio);
      const rEarthAu = id === "earth" ? 0 : len(geo);
      const rEarthM = rEarthAu * AU_M;
      return {
        id,
        name: NAMES[id],
        radiusM: BODY_RADIUS_M[id],
        helioAu: helio,
        geoAu: geo,
        rSunAu: len(helio),
        rEarthAu,
        rEarthM,
        angularDiameterFromEarthDeg: id === "earth" ? 0 : angularDiameterDeg(BODY_RADIUS_M[id], rEarthM)
      };
    });
  }

  // client/src/lib/celestial/ephemeris.ts
  var DEG2 = Math.PI / 180;
  var J2000_MS = Date.UTC(2e3, 0, 1, 12, 0, 0);
  var norm3602 = (d) => (d % 360 + 360) % 360;
  function gmstDeg(dateMs) {
    const d = (dateMs - J2000_MS) / 864e5;
    return norm3602(280.46061837 + 360.98564736629 * d);
  }

  // client/src/lib/deviceTier.ts
  var SOFTWARE_GL = /swiftshader|llvmpipe|softpipe|software rasterizer|microsoft basic render/i;
  var WEAK_IGPU = /intel(\(r\))?\s*(hd|uhd)\s*graphics\s*(4|5)\d\d\b/i;
  function surfacePixelRatio(renderer = "") {
    const dpr = Math.max(1, globalThis.devicePixelRatio || 1);
    const shared = globalThis.__vtDeviceTier;
    if (shared && typeof shared.pixelRatioCap === "number") {
      return Math.max(1, Math.min(dpr, shared.pixelRatioCap));
    }
    const nav = globalThis.navigator;
    const cap = classifyDevice({
      renderer,
      deviceMemoryGB: nav?.deviceMemory,
      cores: nav?.hardwareConcurrency,
      devicePixelRatio: dpr
    }).pixelRatioCap;
    return Math.max(1, Math.min(dpr, cap));
  }
  function classifyDevice(input) {
    const reasons = [];
    const dpr = Math.max(1, input.devicePixelRatio || 1);
    if (SOFTWARE_GL.test(input.renderer)) {
      reasons.push("software 3D renderer (no GPU acceleration available)");
      return { tier: "minimal", pixelRatioCap: 1, reasons };
    }
    if (WEAK_IGPU.test(input.renderer)) reasons.push("older integrated graphics");
    if (input.deviceMemoryGB != null && input.deviceMemoryGB <= 4) reasons.push("limited system memory");
    if (input.cores != null && input.cores <= 2) reasons.push("few CPU cores");
    if (reasons.length) return { tier: "reduced", pixelRatioCap: Math.min(dpr, 1.5), reasons };
    return { tier: "full", pixelRatioCap: Math.min(dpr, 2), reasons };
  }

  // client/src/lib/units.ts
  var UNITS_PREF_KEY = "vt-units";
  var DEFAULT_SYSTEM = "imperial";
  function readUnitsPref() {
    try {
      const v = globalThis.localStorage?.getItem(UNITS_PREF_KEY);
      if (v === "imperial" || v === "metric") return v;
    } catch {
    }
    return DEFAULT_SYSTEM;
  }
  var current = readUnitsPref();
  function getUnits() {
    return current;
  }
  var KM_PER_MI = 1.609344;
  var bad = (v) => v == null || Number.isNaN(Number(v));
  function fmtKm(km, digits = 0, system = current) {
    if (bad(km)) return "no data";
    return system === "imperial" ? `${(Number(km) / KM_PER_MI).toFixed(digits)} mi` : `${Number(km).toFixed(digits)} km`;
  }

  // client/src/lib/celestial/zoomSeam.ts
  var ZOOM_STEP_PER_NOTCH = 1.18;
  function zoomStepFactor(deltaY) {
    return Math.pow(ZOOM_STEP_PER_NOTCH, deltaY / 100);
  }
  function wheelDeltaForFactor(factor) {
    return 100 * Math.log(factor) / Math.log(ZOOM_STEP_PER_NOTCH);
  }
  var ZOOM_BUTTON_DELTAY = wheelDeltaForFactor(2);

  // client/src/lib/celestial/scaleModel.ts
  var AU_M2 = 149597870700;
  var SIZE_MULT_MIN = 1;
  var SIZE_MULT_MAX = 5e3;
  var SIZE_RESPONSE_EXP = 0.78;
  var SIZE_REL_EXP = 0.22;
  var SIZE_REL_EARTH_KM = 6371;
  var SUN_SIZE_MULT_CAP = 20;
  var SIZE_APPARENT_CAP_PX = 40;
  var COMPRESS_EXP_SPAN = 0.55;
  function clampScaleState(st) {
    const c = Number(st?.c);
    const s = Number(st?.s);
    return {
      c: Number.isFinite(c) ? Math.min(1, Math.max(0, c)) : SCALE_PRESET_VISIBLE.c,
      s: Number.isFinite(s) ? Math.min(SIZE_MULT_MAX, Math.max(SIZE_MULT_MIN, s)) : SCALE_PRESET_VISIBLE.s
    };
  }
  var SCALE_PRESET_TRUE = Object.freeze({ c: 0, s: 1 });
  var SCALE_PRESET_VISIBLE = Object.freeze({ c: 1, s: 647 });
  function isTrueScale(st) {
    return st.c === 0 && st.s === 1;
  }
  function compressExponent(c) {
    const cc = Math.min(1, Math.max(0, c));
    return 1 - COMPRESS_EXP_SPAN * cc;
  }
  function compressDistance(rM, c) {
    if (!(rM > 0)) return 0;
    const cc = Math.min(1, Math.max(0, c));
    if (cc === 0) return rM;
    return AU_M2 * Math.pow(rM / AU_M2, compressExponent(cc));
  }
  function applyDistanceCompression(bodies, c, out) {
    const res = out ?? {};
    const setV = (id, x, y, z) => {
      const v = res[id];
      if (v) {
        v.x = x;
        v.y = y;
        v.z = z;
      } else {
        res[id] = { x, y, z };
      }
    };
    for (const b of bodies) {
      if (b.parentId) continue;
      const r = Math.hypot(b.pos.x, b.pos.y, b.pos.z);
      const k = r > 0 ? compressDistance(r, c) / r : 0;
      setV(b.id, b.pos.x * k, b.pos.y * k, b.pos.z * k);
    }
    for (const b of bodies) {
      if (!b.parentId) continue;
      const parent = bodies.find((p) => p.id === b.parentId);
      const pOut = parent ? res[parent.id] : void 0;
      if (!parent || !pOut) {
        const r = Math.hypot(b.pos.x, b.pos.y, b.pos.z);
        const k = r > 0 ? compressDistance(r, c) / r : 0;
        setV(b.id, b.pos.x * k, b.pos.y * k, b.pos.z * k);
        continue;
      }
      setV(
        b.id,
        pOut.x + (b.pos.x - parent.pos.x),
        pOut.y + (b.pos.y - parent.pos.y),
        pOut.z + (b.pos.z - parent.pos.z)
      );
    }
    return res;
  }
  function renderedDiscPx(trueDiscPx, sizeMult, relEarthRadii, isMapAnchor, isEmissive, parentIsMapAnchor = false) {
    if (!(trueDiscPx > 0)) return 0;
    if (isMapAnchor || parentIsMapAnchor) return trueDiscPx;
    let m = Math.min(SIZE_MULT_MAX, Math.max(SIZE_MULT_MIN, sizeMult));
    if (isEmissive) m = Math.min(m, SUN_SIZE_MULT_CAP);
    if (m === 1) return trueDiscPx;
    if (trueDiscPx >= SIZE_APPARENT_CAP_PX) return trueDiscPx;
    const rel = relEarthRadii > 0 && Number.isFinite(relEarthRadii) ? relEarthRadii : 1;
    const mEff = Math.max(1, Math.pow(m, SIZE_RESPONSE_EXP) * Math.pow(rel, -SIZE_REL_EXP));
    return Math.min(mEff * trueDiscPx, SIZE_APPARENT_CAP_PX);
  }
  var SCALE_PREF_KEY = "vt-celestial-scale";
  function readScalePref() {
    try {
      const raw = globalThis.localStorage?.getItem(SCALE_PREF_KEY);
      if (raw) return clampScaleState(JSON.parse(raw));
    } catch {
    }
    return { ...SCALE_PRESET_VISIBLE };
  }
  var current2 = readScalePref();
  function getCelestialScale() {
    return current2;
  }

  // client/src/lib/celestial/moons.ts
  var DEG3 = Math.PI / 180;
  var MOON_IDS = Object.freeze([
    "phobos",
    "deimos",
    "io",
    "europa",
    "ganymede",
    "callisto",
    "titan",
    "triton"
  ]);
  var MOON_EPOCH_MS = Date.UTC(2e3, 0, 1, 12, 0, 0);
  var MOONS = {
    phobos: {
      parent: "mars",
      aKm: 9375,
      e: 0.015,
      wDeg: 216.3,
      MDeg: 189.7,
      iDeg: 1.1,
      nodeDeg: 169.2,
      PDays: 0.3187,
      PapsisYr: 1.1,
      PnodeYr: 2.3,
      poleRaDeg: 317.7,
      poleDecDeg: 52.9,
      radiusKm: 11.08
    },
    deimos: {
      parent: "mars",
      aKm: 23457,
      e: 0,
      wDeg: 0,
      MDeg: 205,
      iDeg: 1.8,
      nodeDeg: 54.3,
      PDays: 1.2625,
      PapsisYr: 0,
      PnodeYr: 56.2,
      poleRaDeg: 316.6,
      poleDecDeg: 53.5,
      radiusKm: 6.2
    },
    io: {
      parent: "jupiter",
      aKm: 421800,
      e: 4e-3,
      wDeg: 49.1,
      MDeg: 330.9,
      iDeg: 0,
      nodeDeg: 0,
      PDays: 1.762732,
      PapsisYr: 1.333,
      PnodeYr: 0,
      poleRaDeg: 268.1,
      poleDecDeg: 64.5,
      radiusKm: 1821.49
    },
    europa: {
      parent: "jupiter",
      aKm: 671100,
      e: 9e-3,
      wDeg: 45,
      MDeg: 345.4,
      iDeg: 0.5,
      nodeDeg: 184,
      PDays: 3.525463,
      PapsisYr: 1.394,
      PnodeYr: 30.202,
      poleRaDeg: 268.1,
      poleDecDeg: 64.5,
      radiusKm: 1560.8
    },
    ganymede: {
      parent: "jupiter",
      aKm: 1070400,
      e: 1e-3,
      wDeg: 198.3,
      MDeg: 324.8,
      iDeg: 0.2,
      nodeDeg: 58.5,
      PDays: 7.155588,
      PapsisYr: 68.301,
      PnodeYr: 137.812,
      poleRaDeg: 268.2,
      poleDecDeg: 64.6,
      radiusKm: 2631.2
    },
    callisto: {
      parent: "jupiter",
      aKm: 1882700,
      e: 7e-3,
      wDeg: 43.8,
      MDeg: 87.4,
      iDeg: 0.3,
      nodeDeg: 309.1,
      PDays: 16.69044,
      PapsisYr: 277.921,
      PnodeYr: 577.264,
      poleRaDeg: 268.7,
      poleDecDeg: 64.8,
      radiusKm: 2410.3
    },
    titan: {
      parent: "saturn",
      aKm: 1221900,
      e: 0.029,
      wDeg: 78.3,
      MDeg: 11.7,
      iDeg: 0.3,
      nodeDeg: 78.6,
      PDays: 15.945448,
      PapsisYr: 346.68,
      PnodeYr: 687.37,
      poleRaDeg: 36.4,
      poleDecDeg: 84,
      radiusKm: 2574.76
    },
    triton: {
      parent: "neptune",
      aKm: 354800,
      e: 0,
      wDeg: 0,
      MDeg: 63,
      iDeg: 157.3,
      nodeDeg: 178.1,
      PDays: 5.876994,
      PapsisYr: 0,
      PnodeYr: 340.379,
      poleRaDeg: 299.8,
      poleDecDeg: 43.1,
      radiusKm: 1352.6
    }
  };
  var YR_DAYS = 365.25;
  function moonRates(el) {
    const dL = 360 / el.PDays;
    const dW = el.PapsisYr > 0 ? 360 / (el.PapsisYr * YR_DAYS) : 0;
    const retro = Math.cos(el.iDeg * DEG3) < 0 ? -1 : 1;
    const dNode = el.PnodeYr > 0 ? -retro * 360 / (el.PnodeYr * YR_DAYS) : 0;
    return { dNode, dW, dM: dL - dW - dNode, dL };
  }
  function moonOrbitPeriodDays(id) {
    return 360 / moonRates(MOONS[id]).dM;
  }
  function obliquityRad(dateMs) {
    const d = (dateMs - Date.UTC(1999, 11, 31)) / 864e5;
    return (23.4393 - 3563e-10 * d) * DEG3;
  }
  function eqToEcl(v, dateMs) {
    const e = obliquityRad(dateMs);
    return {
      x: v.x,
      y: Math.cos(e) * v.y + Math.sin(e) * v.z,
      z: -Math.sin(e) * v.y + Math.cos(e) * v.z
    };
  }
  function keplerLaplaceOffsetEclM(el, dateMs) {
    const t = (dateMs - MOON_EPOCH_MS) / 864e5;
    const r8 = (x) => (x % 360 + 360) % 360;
    const rates = moonRates(el);
    const node = (el.nodeDeg + rates.dNode * t) * DEG3;
    const w = (el.wDeg + rates.dW * t) * DEG3;
    const M = r8(el.MDeg + rates.dM * t);
    const E = eccentricAnomalyRad(M, el.e);
    const aM = el.aKm * 1e3;
    const xv = aM * (Math.cos(E) - el.e);
    const yv = aM * Math.sqrt(1 - el.e * el.e) * Math.sin(E);
    const i = el.iDeg * DEG3;
    const cosw = Math.cos(w);
    const sinw = Math.sin(w);
    const cosn = Math.cos(node);
    const sinn = Math.sin(node);
    const cosi = Math.cos(i);
    const sini = Math.sin(i);
    const xw = xv * cosw - yv * sinw;
    const yw = xv * sinw + yv * cosw;
    const xr = xw * cosn - yw * cosi * sinn;
    const yr = xw * sinn + yw * cosi * cosn;
    const zr = yw * sini;
    if (el.poleRaDeg == null || el.poleDecDeg == null) {
      return { x: xr, y: yr, z: zr };
    }
    const ra = el.poleRaDeg * DEG3;
    const dec = el.poleDecDeg * DEG3;
    const nx = Math.cos(ra + Math.PI / 2);
    const ny = Math.sin(ra + Math.PI / 2);
    const nz = 0;
    const px = Math.cos(dec) * Math.cos(ra);
    const py = Math.cos(dec) * Math.sin(ra);
    const pz = Math.sin(dec);
    const yx = py * nz - pz * ny;
    const yy = pz * nx - px * nz;
    const yz = px * ny - py * nx;
    const eq = {
      x: nx * xr + yx * yr + px * zr,
      y: ny * xr + yy * yr + py * zr,
      z: nz * xr + yz * yr + pz * zr
    };
    return eqToEcl(eq, dateMs);
  }
  function moonLocalOffsetEclM(id, dateMs) {
    return keplerLaplaceOffsetEclM(MOONS[id], dateMs);
  }
  var MOON_COLOR = {
    phobos: "#8a8078",
    deimos: "#968c82",
    io: "#d9c05b",
    europa: "#d8cfc2",
    ganymede: "#a89b8a",
    callisto: "#7d7468",
    titan: "#d9a75b",
    triton: "#d8c8c4"
  };
  var MOON_NAME = {
    phobos: "Phobos",
    deimos: "Deimos",
    io: "Io",
    europa: "Europa",
    ganymede: "Ganymede",
    callisto: "Callisto",
    titan: "Titan",
    triton: "Triton"
  };

  // client/src/lib/celestial/rotation.ts
  var DEG4 = Math.PI / 180;
  var J2000_MS2 = Date.UTC(2e3, 0, 1, 12, 0, 0);
  var MOON_E = [
    [125.045, -1935.5364525],
    [250.089, -3871.072905],
    [260.008, 475263.3328725],
    [176.625, 487269.629985],
    [357.529, 35999.0509575],
    [311.589, 964468.49931],
    [134.963, 477198.869325],
    [276.617, 12006.300765],
    [34.226, 63863.5132425],
    [15.134, -5806.6093575],
    [119.743, 131.84064],
    [239.961, 6003.1503825],
    [25.053, 473327.79642]
  ];
  var MOON_RA_A = [-3.8787, -0.1204, 0.07, -0.0172, 0, 72e-4, 0, 0, 0, -52e-4, 0, 0, 43e-4];
  var MOON_DEC_A = [1.5419, 0.0239, -0.0278, 68e-4, 0, -29e-4, 9e-4, 0, 0, 8e-4, 0, 0, -9e-4];
  var MOON_PM_A = [3.561, 0.1208, -0.0642, 0.0158, 0.0252, -66e-4, -47e-4, -46e-4, 28e-4, 52e-4, 4e-3, 19e-4, -44e-4];
  var MOON_NUT = MOON_E.map(([th0, th1], i) => ({
    th0,
    th1,
    ra: MOON_RA_A[i],
    dec: MOON_DEC_A[i],
    pm: MOON_PM_A[i]
  }));
  var J3 = [283.9, 4850.7];
  var J4 = [355.8, 1191.3];
  var J5 = [119.9, 262.1];
  var J6 = [229.8, 64.3];
  var J8 = [113.35, 6070];
  var NEP_N = [357.85, 52.316];
  var N7 = [177.85, 52.316];
  var M1 = [190.72646643, 15917.10818695, 0];
  var M2 = [21.4689247, 31834.27934054, 0];
  var M3 = [332.86082793, 19139.89694742, 0];
  var M4 = [394.93256437, 38280.79631835, 0];
  var M5 = [189.6327156, 412151581842005e-7, 12.711923222];
  var M6 = [121.46893664, 660.22803474, 0];
  var M7 = [231.05028581, 660.9912354, 0];
  var M8 = [251.37314025, 1320.50145245, 0];
  var M9 = [217.98635955, 38279.9612555, 0];
  var M10 = [196.19729402, 19139.83628608, 0];
  var term = (th, ra, dec, pm) => ({ th0: th[0], th1: th[1], th2: th.length > 2 ? th[2] : void 0, ra, dec, pm });
  var MODELS = {
    sun: { ra: [286.13, 0], dec: [63.87, 0], pm: [84.176, 14.1844] },
    mercury: { ra: [281.0103, -0.0328], dec: [61.4155, -49e-4], pm: [329.5988, 6.1385108] },
    venus: { ra: [272.76, 0], dec: [67.16, 0], pm: [160.2, -1.4813688] },
    earth: { ra: [0, -0.641], dec: [90, -0.557], pm: [190.147, 360.9856235] },
    moon: { ra: [269.9949, 31e-4], dec: [66.5392, 0.013], pm: [38.3213, 13.17635815, -14e-13], nut: MOON_NUT },
    mars: {
      ra: [317.269202, -0.10927547],
      dec: [54.432516, -0.05827105],
      pm: [176.049863, 350.891982443297],
      // only the >0.1° slow terms (see truncation note)
      nut: [
        term([79.398797, 0.5042615, 0], 0.419057, 0, 0),
        term([166.325722, 0.5042615, 0], 0, 1.591274, 0),
        term([95.391654, 0.5042615, 0], 0, 0, 0.584542)
      ]
    },
    jupiter: { ra: [268.056595, -6499e-6], dec: [64.495303, 2413e-6], pm: [284.95, 870.536] },
    saturn: { ra: [40.589, -0.036], dec: [83.537, -4e-3], pm: [38.9, 810.7939024] },
    uranus: { ra: [257.311, 0], dec: [-15.175, 0], pm: [203.81, -501.1600928] },
    neptune: {
      ra: [299.36, 0],
      dec: [43.46, 0],
      pm: [249.978, 541.1397757],
      nut: [term(NEP_N, 0.7, -0.51, -0.48)]
    },
    phobos: {
      ra: [317.67071657, -0.10844326],
      dec: [52.88627266, -0.06134706],
      pm: [35.1877444, 1128.84475928, 9536137031212154e-24],
      nut: [
        term(M1, -1.78428399, -1.07516537, 1.42421769),
        term(M2, 0.02212824, 668626e-8, -0.02273783),
        term(M3, -0.01028251, -64874e-7, 410711e-8),
        term(M4, -475595e-8, 281576e-8, 631964e-8),
        term(M5, 0, 0, -1.143)
      ]
    },
    deimos: {
      ra: [316.65705808, -0.10518014],
      dec: [53.50992033, -0.05979094],
      pm: [79.39932954, 285.16188899],
      nut: [
        term(M6, 3.09217726, 1.83936004, -2.73954829),
        term(M7, 0.22980637, 0.1432532, -0.39968606),
        term(M8, 0.06418655, 0.01911409, -0.06563259),
        term(M9, 0.02533537, -0.0148259, -0.0291294),
        term(M10, 778695e-8, 19243e-7, 0.0169916)
      ]
    },
    io: {
      ra: [268.05, -9e-3],
      dec: [64.5, 3e-3],
      pm: [200.39, 203.4889538],
      nut: [term(J3, 0.094, 0.04, -0.085), term(J4, 0.024, 0.011, -0.022)]
    },
    europa: {
      ra: [268.08, -9e-3],
      dec: [64.51, 3e-3],
      pm: [36.022, 101.3747235],
      nut: [
        term(J4, 1.086, 0.468, -0.98),
        term(J5, 0.06, 0.026, -0.054),
        term(J6, 0.015, 7e-3, -0.014),
        term([352.25, 2382.6], 9e-3, 2e-3, -8e-3)
        // J7
      ]
    },
    ganymede: {
      ra: [268.2, -9e-3],
      dec: [64.57, 3e-3],
      pm: [44.064, 50.3176081],
      nut: [
        term(J4, -0.037, -0.016, 0.033),
        term(J5, 0.431, 0.186, -0.389),
        term(J6, 0.091, 0.039, -0.082)
      ]
    },
    callisto: {
      ra: [268.72, -9e-3],
      dec: [64.83, 3e-3],
      pm: [259.51, 21.5710715],
      nut: [
        term(J5, -0.068, -0.029, 0.061),
        term(J6, 0.59, 0.254, -0.533),
        term(J8, 0.01, -4e-3, -9e-3)
      ]
    },
    titan: { ra: [39.4827, 0], dec: [83.4279, 0], pm: [186.5855, 22.5769768] },
    triton: {
      ra: [299.36, 0],
      dec: [41.17, 0],
      pm: [296.53, -61.2572637],
      // pole/meridian cone about Neptune's pole: harmonics k·N7, k = 1..9
      nut: [
        term(N7, -32.35, 22.55, 22.25),
        term([2 * N7[0], 2 * N7[1]], -6.28, 2.1, 6.73),
        term([3 * N7[0], 3 * N7[1]], -2.08, 0.55, 2.05),
        term([4 * N7[0], 4 * N7[1]], -0.74, 0.16, 0.74),
        term([5 * N7[0], 5 * N7[1]], -0.28, 0.05, 0.28),
        term([6 * N7[0], 6 * N7[1]], -0.11, 0.02, 0.11),
        term([7 * N7[0], 7 * N7[1]], -0.07, 0.01, 0.05),
        term([8 * N7[0], 8 * N7[1]], -0.02, 0, 0.02),
        term([9 * N7[0], 9 * N7[1]], -0.01, 0, 0.01)
      ]
    }
  };
  var ROTATION_IDS = Object.freeze(Object.keys(MODELS));
  function hasRotationModel(id) {
    return Object.prototype.hasOwnProperty.call(MODELS, id);
  }
  function poleRaDecDeg(id, dateMs) {
    const m = MODELS[id];
    const T = (dateMs - J2000_MS2) / 864e5 / 36525;
    let ra = m.ra[0] + m.ra[1] * T;
    let dec = m.dec[0] + m.dec[1] * T;
    if (m.nut) {
      for (const n of m.nut) {
        const th = (n.th0 + n.th1 * T + (n.th2 ?? 0) * T * T) * DEG4;
        if (n.ra) ra += n.ra * Math.sin(th);
        if (n.dec) dec += n.dec * Math.cos(th);
      }
    }
    return { raDeg: ra, decDeg: dec };
  }
  function primeMeridianDeg(id, dateMs) {
    const m = MODELS[id];
    const d = (dateMs - J2000_MS2) / 864e5;
    const T = d / 36525;
    let w = m.pm[0] + m.pm[1] * d + (m.pm[2] ?? 0) * d * d;
    if (m.nut) {
      for (const n of m.nut) {
        const th = (n.th0 + n.th1 * T + (n.th2 ?? 0) * T * T) * DEG4;
        if (n.pm) w += n.pm * Math.sin(th);
      }
    }
    return (w % 360 + 360) % 360;
  }
  function rotationRateDegPerDay(id) {
    return MODELS[id].pm[1];
  }
  function rotationPeriodDays(id) {
    return 360 / Math.abs(MODELS[id].pm[1]);
  }
  function obliquityRad2(dateMs) {
    const d = (dateMs - Date.UTC(1999, 11, 31)) / 864e5;
    return (23.4393 - 3563e-10 * d) * DEG4;
  }
  function eqToEcl2(v, dateMs) {
    const e = obliquityRad2(dateMs);
    return {
      x: v.x,
      y: Math.cos(e) * v.y + Math.sin(e) * v.z,
      z: -Math.sin(e) * v.y + Math.cos(e) * v.z
    };
  }
  function axisEclOfDate(id, dateMs) {
    const { raDeg, decDeg } = poleRaDecDeg(id, dateMs);
    const ra = raDeg * DEG4;
    const dec = decDeg * DEG4;
    return eqToEcl2(
      { x: Math.cos(dec) * Math.cos(ra), y: Math.cos(dec) * Math.sin(ra), z: Math.sin(dec) },
      dateMs
    );
  }
  function equatorNodeDirEclOfDate(id, dateMs) {
    const { raDeg } = poleRaDecDeg(id, dateMs);
    const ra = raDeg * DEG4;
    return eqToEcl2({ x: Math.cos(ra + Math.PI / 2), y: Math.sin(ra + Math.PI / 2), z: 0 }, dateMs);
  }

  // client/src/lib/fileVersions.ts
  function readFileVersions(doc) {
    const d = doc ?? (typeof document !== "undefined" ? document : null);
    try {
      const t = d?.getElementById("vt-file-versions")?.textContent;
      const o = t ? JSON.parse(t) : null;
      return o && typeof o === "object" ? o : {};
    } catch {
      return {};
    }
  }
  var TABLE = readFileVersions();
  function versioned(path, table = TABLE) {
    const bucket = /^\/tiles-r2\/([a-z0-9_]+)\.pmtiles$/.exec(path);
    const v = bucket ? table.bucket?.[bucket[1]] : table.files?.[path.replace(/^\//, "")];
    return v && /^[0-9a-f]{8}$/.test(v) ? `${path}?v=${v}` : path;
  }

  // client/src/lib/celestial/starCatalog.ts
  var DEG5 = Math.PI / 180;
  function obliquityDeg(dateMs) {
    const d = (dateMs - Date.UTC(1999, 11, 31)) / 864e5;
    return 23.4393 - 3563e-10 * d;
  }
  function eqToEclDir(veq, dateMs) {
    const e = obliquityDeg(dateMs) * DEG5;
    return {
      x: veq.x,
      y: Math.cos(e) * veq.y + Math.sin(e) * veq.z,
      z: -Math.sin(e) * veq.y + Math.cos(e) * veq.z
    };
  }
  var MAG_LIMIT = 8;
  var SIZE_MIN = 0.5;
  var SIZE_MAX = 2.8;
  var SIZE_SLOPE = 0.26;
  var INTENSITY_FLOOR = 0.12;
  var MAG_FULL = 1.5;
  function starSizePx(mag) {
    const s = SIZE_MIN + (MAG_LIMIT - mag) * SIZE_SLOPE;
    return s < SIZE_MIN ? SIZE_MIN : s > SIZE_MAX ? SIZE_MAX : s;
  }
  function starIntensity(mag) {
    const t = (MAG_LIMIT - mag) / (MAG_LIMIT - MAG_FULL);
    return t < INTENSITY_FLOOR ? INTENSITY_FLOOR : t > 1 ? 1 : t;
  }
  function projectStarScreen(dirEcl, basis, k, cxPx, cyPx) {
    const fwd = dirEcl.x * basis.f.x + dirEcl.y * basis.f.y + dirEcl.z * basis.f.z;
    if (fwd <= 1e-6) return { x: NaN, y: NaN, front: false };
    const rr = dirEcl.x * basis.r.x + dirEcl.y * basis.r.y + dirEcl.z * basis.r.z;
    const uu = dirEcl.x * basis.u.x + dirEcl.y * basis.u.y + dirEcl.z * basis.u.z;
    return { x: cxPx + k * rr / fwd, y: cyPx - k * uu / fwd, front: true };
  }
  var STAR_MAGIC = "VTSTAR01";
  var STAR_STRIDE = 12;
  function decodeStarAsset(buf) {
    const dv = new DataView(buf);
    for (let i = 0; i < 8; i++) {
      if (dv.getUint8(i) !== STAR_MAGIC.charCodeAt(i)) throw new Error("bad star asset magic");
    }
    const count = dv.getUint32(8, true);
    const stride = dv.getUint32(12, true);
    if (stride !== STAR_STRIDE) throw new Error(`unexpected stride ${stride}`);
    if (buf.byteLength < 16 + count * stride) throw new Error("star asset truncated");
    const dirEq = new Float32Array(count * 3);
    const mag = new Float32Array(count);
    const rgb = new Uint8Array(count * 3);
    for (let i = 0; i < count; i++) {
      const o = 16 + i * stride;
      let ex = dv.getInt16(o, true) / 32767;
      let ey = dv.getInt16(o + 2, true) / 32767;
      let ez = dv.getInt16(o + 4, true) / 32767;
      const l = Math.hypot(ex, ey, ez) || 1;
      ex /= l;
      ey /= l;
      ez /= l;
      dirEq[i * 3] = ex;
      dirEq[i * 3 + 1] = ey;
      dirEq[i * 3 + 2] = ez;
      mag[i] = dv.getInt16(o + 6, true) / 100;
      rgb[i * 3] = dv.getUint8(o + 8);
      rgb[i * 3 + 1] = dv.getUint8(o + 9);
      rgb[i * 3 + 2] = dv.getUint8(o + 10);
    }
    return { count, dirEq, mag, rgb, names: /* @__PURE__ */ new Map() };
  }

  // client/src/lib/celestial/spaceAssets.ts
  var SPACE_TEXTURE_BASE = "/space/";
  var SPACE_TEXTURE_FILES = {
    sun: "sunmap.jpg",
    mercury: "mercurymap.jpg",
    venus: "venusmap.jpg",
    mars: "marsmap1k.jpg",
    jupiter: "jupitermap.jpg",
    saturn: "saturnmap.jpg",
    uranus: "uranusmap.jpg",
    neptune: "neptunemap.jpg",
    moon: "moonmap1k.jpg"
  };
  var MOON_TIER_FILES = {
    "1k": "moonmap1k.jpg",
    "2k": "2k_moon.jpg",
    "8k": "moon_8k.jpg"
  };
  var TEXTURE_LON_OFFSET_DEG = {
    mars: 180,
    mercury: 180,
    venus: 180
  };
  function textureLonOffsetDeg(id) {
    return TEXTURE_LON_OFFSET_DEG[id] ?? 0;
  }
  var MOON_BUMP_FILE = "moonbump1k.jpg";
  var SATURN_RING_FILES = {
    color: "saturnringcolor.jpg",
    alpha: "saturnringpattern.gif"
  };
  var MILKY_WAY_FILE = "8k_stars_milky_way.jpg";
  var STAR_CATALOG_FILE = "bsc5.bin";
  var STAR_NAMES_FILE = "bsc5_bright.json";
  var DECODE_CAPS = {
    low: { w: 1024, h: 512 },
    "2k": { w: 2048, h: 1024 },
    "8k": { w: 4096, h: 2048 },
    milkyway: { w: 4096, h: 2048 },
    ring: { w: 1024, h: 128 }
  };
  var MILKY_WAY_CREDIT = "Milky Way: solarsystemscope.com CC-BY 4.0";
  var MILKY_WAY_FADE_START_AU = 8;
  var MILKY_WAY_FADE_SPAN_AU = 25;
  function milkyWayOpacity(camAU) {
    if (!Number.isFinite(camAU)) return 0;
    const t = (camAU - MILKY_WAY_FADE_START_AU) / MILKY_WAY_FADE_SPAN_AU;
    return t < 0 ? 0 : t > 1 ? 1 : t;
  }
  var STAR_FIELD_FADE_START_AU = 2;
  var STAR_FIELD_FADE_SPAN_AU = 4;
  function starFieldOpacity(camAU) {
    if (!Number.isFinite(camAU)) return 0;
    const t = (camAU - STAR_FIELD_FADE_START_AU) / STAR_FIELD_FADE_SPAN_AU;
    return t < 0 ? 0 : t > 1 ? 1 : t;
  }
  async function loadStarCatalog(base = SPACE_TEXTURE_BASE, signal) {
    try {
      const res = await fetch(versioned(base + STAR_CATALOG_FILE), { signal });
      if (!res.ok) return null;
      const buf = await res.arrayBuffer();
      const cat = decodeStarAsset(buf);
      try {
        const nres = await fetch(versioned(base + STAR_NAMES_FILE), { signal });
        if (nres.ok) {
          const names = await nres.json();
          for (const n of names) {
            if (Number.isInteger(n.i) && n.i >= 0 && n.i < cat.count) cat.names.set(n.i, n.name);
          }
        }
      } catch {
      }
      return cat;
    } catch {
      return null;
    }
  }
  var MOON_TIER_2K_MIN_DISC_PX = 90;
  var MOON_TIER_8K_MIN_DISC_PX = 260;
  function moonTextureTier(discPx, focused) {
    if (focused && discPx >= MOON_TIER_8K_MIN_DISC_PX) return "8k";
    if (discPx >= MOON_TIER_2K_MIN_DISC_PX) return "2k";
    return "1k";
  }
  function makeBoolPref(key, def) {
    let cur = def;
    try {
      const raw = globalThis.localStorage?.getItem(key);
      if (raw === "0") cur = false;
      else if (raw === "1") cur = true;
    } catch {
    }
    const listeners = /* @__PURE__ */ new Set();
    return {
      get: () => cur,
      set: (on) => {
        if (on === cur) return;
        cur = on;
        try {
          globalThis.localStorage?.setItem(key, on ? "1" : "0");
        } catch {
        }
        for (const fn of Array.from(listeners)) {
          try {
            fn();
          } catch {
          }
        }
      },
      subscribe: (fn) => {
        listeners.add(fn);
        return () => {
          listeners.delete(fn);
        };
      }
    };
  }
  var milkyPref = makeBoolPref("vt-celestial-milkyway", true);
  var getMilkyWayPref = milkyPref.get;
  var setMilkyWayPref = milkyPref.set;
  var subscribeMilkyWayPref = milkyPref.subscribe;
  var starsPref = makeBoolPref("vt-celestial-stars", true);
  var getStarsPref = starsPref.get;
  var setStarsPref = starsPref.set;
  var subscribeStarsPref = starsPref.subscribe;
  var gridPref = makeBoolPref("vt-celestial-grid", false);
  var getEclipticGridPref = gridPref.get;
  var setEclipticGridPref = gridPref.set;
  var subscribeEclipticGridPref = gridPref.subscribe;
  var lockHorizonPref = makeBoolPref("vt-celestial-lockhorizon", true);
  var getLockHorizonPref = lockHorizonPref.get;
  var setLockHorizonPref = lockHorizonPref.set;
  var subscribeLockHorizonPref = lockHorizonPref.subscribe;
  var realisticLightingPref = makeBoolPref("vt-celestial-realistic", true);
  var getRealisticLightingPref = realisticLightingPref.get;
  var setRealisticLightingPref = realisticLightingPref.set;
  var subscribeRealisticLightingPref = realisticLightingPref.subscribe;
  var trailsPref = makeBoolPref("vt-celestial-trails", true);
  var getMotionTrailsPref = trailsPref.get;
  var setMotionTrailsPref = trailsPref.set;
  var subscribeMotionTrailsPref = trailsPref.subscribe;
  var labelsPref = makeBoolPref("vt-celestial-labels", true);
  var getBodyLabelsPref = labelsPref.get;
  var setBodyLabelsPref = labelsPref.set;
  var subscribeBodyLabelsPref = labelsPref.subscribe;
  function createSpaceTextureManager(base = SPACE_TEXTURE_BASE) {
    const store = /* @__PURE__ */ new Map();
    let disposed = false;
    let started = false;
    let running = false;
    let maxChunkMs = 0;
    let mainThreadDecode = false;
    let update = () => {
    };
    const abort = new AbortController();
    const queue = [];
    const queued = /* @__PURE__ */ new Set();
    const bytes = () => {
      let b = 0;
      for (const t of Array.from(store.values())) b += t.data.byteLength;
      return b;
    };
    const mirrorBytes = () => {
      try {
        globalThis.__vtSpaceTexBytes = bytes();
      } catch {
      }
    };
    async function decodeToTex(blob, cap, tier) {
      let bmp;
      if (typeof createImageBitmap === "function") {
        let full = await createImageBitmap(blob);
        const scale2 = Math.min(1, cap.w / full.width, cap.h / full.height);
        if (scale2 < 1) {
          const scaled = await createImageBitmap(full, {
            resizeWidth: Math.max(1, Math.round(full.width * scale2)),
            resizeHeight: Math.max(1, Math.round(full.height * scale2)),
            resizeQuality: "high"
          });
          try {
            full.close();
          } catch {
          }
          full = scaled;
        }
        bmp = full;
      } else {
        mainThreadDecode = true;
        const url = URL.createObjectURL(blob);
        const img = new Image();
        img.src = url;
        await img.decode();
        URL.revokeObjectURL(url);
        bmp = img;
      }
      const srcW = "width" in bmp ? bmp.width : 1;
      const srcH = "height" in bmp ? bmp.height : 1;
      const scale = Math.min(1, cap.w / srcW, cap.h / srcH);
      const w = Math.max(1, Math.round(srcW * scale));
      const h = Math.max(1, Math.round(srcH * scale));
      const oneToOne = w === srcW && h === srcH;
      const out = new Uint8ClampedArray(w * h * 4);
      const bandRows = Math.max(16, Math.floor(3e5 / Math.max(1, w)));
      const cv = document.createElement("canvas");
      cv.width = w;
      cv.height = Math.min(h, bandRows);
      const ctx = cv.getContext("2d", { willReadFrequently: true });
      for (let y = 0; y < h; y += bandRows) {
        const rows = Math.min(bandRows, h - y);
        const t0 = performance.now();
        ctx.clearRect(0, 0, w, rows);
        if (oneToOne) {
          ctx.drawImage(bmp, 0, y, w, rows, 0, 0, w, rows);
        } else {
          ctx.drawImage(bmp, 0, y / scale, srcW, rows / scale, 0, 0, w, rows);
        }
        const band = ctx.getImageData(0, 0, w, rows);
        out.set(band.data.subarray(0, rows * w * 4), y * w * 4);
        const ms = performance.now() - t0;
        if (ms > maxChunkMs) maxChunkMs = ms;
        if (y + rows < h) await new Promise((r) => setTimeout(r, 0));
      }
      if ("close" in bmp) {
        try {
          bmp.close();
        } catch {
        }
      }
      return { data: out, width: w, height: h, tier };
    }
    function enqueue(key, file, cap, tier) {
      if (disposed || store.has(key) || queued.has(key)) return;
      queued.add(key);
      queue.push({ key, file, cap, tier });
      void run();
    }
    async function run() {
      if (running || disposed) return;
      running = true;
      while (queue.length && !disposed) {
        const job = queue.shift();
        try {
          const res = await fetch(versioned(base + job.file), { signal: abort.signal });
          if (!res.ok) throw new Error(`${res.status}`);
          const blob = await res.blob();
          if (disposed) break;
          const tex = await decodeToTex(blob, job.cap, job.tier);
          if (disposed) break;
          store.set(job.key, tex);
          mirrorBytes();
          update();
        } catch {
        }
      }
      running = false;
    }
    return {
      start() {
        if (started || disposed) return;
        started = true;
        enqueue("sun", SPACE_TEXTURE_FILES.sun, DECODE_CAPS.low, "1k");
        enqueue("moon", MOON_TIER_FILES["1k"], DECODE_CAPS.low, "1k");
        enqueue("moon:bump", MOON_BUMP_FILE, DECODE_CAPS.low, "1k");
        enqueue("ring:color", SATURN_RING_FILES.color, DECODE_CAPS.ring, "ring");
        enqueue("ring:alpha", SATURN_RING_FILES.alpha, DECODE_CAPS.ring, "ring");
        for (const id of ["mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune"]) {
          enqueue(id, SPACE_TEXTURE_FILES[id], DECODE_CAPS.low, "1k");
        }
        enqueue("milkyway", MILKY_WAY_FILE, DECODE_CAPS.milkyway, "2k");
      },
      get(id) {
        if (id === "moon") {
          return store.get("moon:8k") ?? store.get("moon:2k") ?? store.get("moon") ?? null;
        }
        return store.get(id) ?? null;
      },
      getMoonBump() {
        return store.get("moon:bump") ?? null;
      },
      getRing() {
        const color = store.get("ring:color");
        const alpha = store.get("ring:alpha");
        return color && alpha ? { color, alpha } : null;
      },
      getMilkyWay() {
        return store.get("milkyway") ?? null;
      },
      noteMoonView(discPx, focused) {
        if (disposed || !started) return;
        const tier = moonTextureTier(discPx, focused);
        if (tier === "8k") enqueue("moon:8k", MOON_TIER_FILES["8k"], DECODE_CAPS["8k"], "8k");
        if (tier === "8k" || tier === "2k") enqueue("moon:2k", MOON_TIER_FILES["2k"], DECODE_CAPS["2k"], "2k");
        if (!focused && store.has("moon:8k")) {
          store.delete("moon:8k");
          queued.delete("moon:8k");
          mirrorBytes();
          update();
        }
      },
      stats() {
        const ids = Array.from(store.keys());
        const moonTier = store.has("moon:8k") ? "8k" : store.has("moon:2k") ? "2k" : store.has("moon") ? "1k" : "none";
        return { loaded: ids.length, ids, moonTier, bytes: bytes(), maxChunkMs, mainThreadDecode };
      },
      onUpdate(cb) {
        update = cb;
      },
      dispose() {
        if (disposed) return;
        disposed = true;
        try {
          abort.abort();
        } catch {
        }
        queue.length = 0;
        queued.clear();
        store.clear();
        mirrorBytes();
        update = () => {
        };
      }
    };
  }

  // client/src/lib/celestial/bodyLighting.ts
  var dot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
  function shadowConeFactor(pRel, sunDir, occluderRadiusM, sunRadiusM, sunDistM) {
    const su = dot(pRel, sunDir);
    const dAlong = -su;
    if (dAlong <= 0) return { factor: 1, region: "sunlit" };
    const off2 = dot(pRel, pRel) - su * su;
    const rOff = Math.sqrt(Math.max(0, off2));
    const tanUmbra = (sunRadiusM - occluderRadiusM) / sunDistM;
    const tanPen = (sunRadiusM + occluderRadiusM) / sunDistM;
    const rUmbra = occluderRadiusM - dAlong * tanUmbra;
    const rPen = occluderRadiusM + dAlong * tanPen;
    if (rUmbra > 0 && rOff <= rUmbra) return { factor: 0, region: "umbra" };
    if (rOff >= rPen) return { factor: 1, region: "sunlit" };
    const span = Math.max(1, rPen - Math.max(0, rUmbra));
    const f = (rOff - Math.max(0, rUmbra)) / span;
    return { factor: Math.max(0, Math.min(1, f)), region: "penumbra" };
  }
  function surfaceInRingShadow(p, sun, rInner, rOuter) {
    if (dot(p, sun) <= 0) return false;
    if (Math.abs(sun.z) < 1e-4) return false;
    const t = -p.z / sun.z;
    if (t <= 0) return false;
    const cx = p.x + t * sun.x;
    const cy = p.y + t * sun.y;
    const rho = Math.hypot(cx, cy);
    return rho >= rInner && rho <= rOuter;
  }
  function pointInSphereShadow(qRel, sunDir, sphereRadius) {
    const along = dot(qRel, sunDir);
    if (along >= 0) return false;
    const perp2 = dot(qRel, qRel) - along * along;
    return perp2 < sphereRadius * sphereRadius;
  }

  // client/src/lib/celestial/textureSphere.ts
  var DEG6 = Math.PI / 180;
  var RAD = 180 / Math.PI;
  var v3 = (x, y, z) => ({ x, y, z });
  var dot2 = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
  var cross = (a, b) => v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
  var norm3 = (a) => {
    const l = Math.hypot(a.x, a.y, a.z) || 1;
    return v3(a.x / l, a.y / l, a.z / l);
  };
  function createEmptySphereLUT(shadeR, withTangents = false) {
    const R = Math.max(2, Math.round(shadeR));
    const size = R * 2 + 2;
    const n = size * size;
    return {
      shadeR: R,
      size,
      nx: new Float32Array(n),
      ny: new Float32Array(n),
      nz: new Float32Array(n),
      lonNode: new Float32Array(n),
      lat: new Float32Array(n),
      ex: withTangents ? new Float32Array(n) : null,
      ey: withTangents ? new Float32Array(n) : null,
      ez: withTangents ? new Float32Array(n) : null,
      mask: new Uint8Array(n)
    };
  }
  function fillSphereLUTRows(lut, axisCam, nodeCam, rowStart, rowEnd) {
    const { shadeR: R, size, nx, ny, nz, lonNode, lat, mask, ex, ey, ez } = lut;
    const withTangents = !!ex;
    const Z = norm3(axisCam);
    const X = norm3(nodeCam);
    const Y = cross(Z, X);
    const y0 = Math.max(0, rowStart);
    const y1 = Math.min(size, rowEnd);
    for (let py = y0; py < y1; py++) {
      for (let px = 0; px < size; px++) {
        const x = (px - R - 1) / R;
        const y = -(py - R - 1) / R;
        const z2 = 1 - x * x - y * y;
        if (z2 < 0) continue;
        const z = Math.sqrt(z2);
        const i = py * size + px;
        mask[i] = 1;
        nx[i] = x;
        ny[i] = y;
        nz[i] = z;
        const bx = x * X.x + y * X.y + z * X.z;
        const by = x * Y.x + y * Y.y + z * Y.z;
        const bz = x * Z.x + y * Z.y + z * Z.z;
        lonNode[i] = Math.atan2(by, bx) * RAD;
        lat[i] = Math.asin(Math.max(-1, Math.min(1, bz))) * RAD;
        if (withTangents && ex && ey && ez) {
          let tx = Z.y * z - Z.z * y;
          let ty = Z.z * x - Z.x * z;
          let tz = Z.x * y - Z.y * x;
          const tl = Math.hypot(tx, ty, tz) || 1;
          tx /= tl;
          ty /= tl;
          tz /= tl;
          ex[i] = tx;
          ey[i] = ty;
          ez[i] = tz;
        }
      }
    }
  }
  function buildSphereLUT(shadeR, axisCam, nodeCam, withTangents = false) {
    const lut = createEmptySphereLUT(shadeR, withTangents);
    fillSphereLUTRows(lut, axisCam, nodeCam, 0, lut.size);
    return lut;
  }
  function lambertWeight(lit) {
    const day = Math.max(0, Math.min(1, (lit + 0.03) / 0.07));
    const shade = 0.05 + 0.95 * Math.max(lit, 0);
    return 0.05 + 0.95 * day * shade;
  }
  var APPROACH_LIT_LO_R = 0.3;
  var APPROACH_LIT_HI_R = 1.5;
  function approachLitBlend(distM, radiusM) {
    if (!(radiusM > 0) || !Number.isFinite(distM)) return 0;
    const altR = Math.max(0, distM - radiusM) / radiusM;
    const t = Math.max(0, Math.min(1, (altR - APPROACH_LIT_LO_R) / (APPROACH_LIT_HI_R - APPROACH_LIT_LO_R)));
    return 1 - t * t * (3 - 2 * t);
  }
  function composeTexturedSprite(lut, tex, wDeg, lightCam, out, opts) {
    const { size, nx, ny, nz, lonNode, lat, mask, ex, ey, ez } = lut;
    const tw = tex.width;
    const th = tex.height;
    const td = tex.data;
    const bump2 = opts?.bump ?? null;
    const bk = opts?.bumpStrength ?? 1.2;
    const fullBright = !!opts?.fullBright;
    const litBlend = Math.max(0, Math.min(1, opts?.litBlend ?? 0));
    const shadowFactor = opts?.shadowFactor ?? 1;
    const ring = opts?.ringShadow ?? null;
    const s = lightCam && !fullBright ? norm3(lightCam) : null;
    const texOff = (opts?.texLonOffsetDeg ?? 0) / 360;
    const i0 = Math.max(0, opts?.rowStart ?? 0) * size;
    const n = Math.min(size, opts?.rowEnd ?? size) * size;
    for (let i = i0; i < n; i++) {
      const o = i * 4;
      if (!mask[i]) {
        out[o + 3] = 0;
        continue;
      }
      const lon = lonNode[i] - wDeg;
      let u = lon / 360 + 0.5 + texOff;
      u -= Math.floor(u);
      const v = Math.min(1, Math.max(0, 0.5 - lat[i] / 180));
      const tx = Math.min(tw - 1, u * tw | 0);
      const ty = Math.min(th - 1, v * th | 0);
      const ti = (ty * tw + tx) * 4;
      let w = 1;
      if (s) {
        let lit = nx[i] * s.x + ny[i] * s.y + nz[i] * s.z;
        if (bump2 && ex && ey && ez) {
          const bw = bump2.width;
          const bh = bump2.height;
          const bx = Math.min(bw - 1, u * bw | 0);
          const by = Math.min(bh - 1, v * bh | 0);
          const xm = (by * bw + (bx > 0 ? bx - 1 : bw - 1)) * 4;
          const xp = (by * bw + (bx < bw - 1 ? bx + 1 : 0)) * 4;
          const ym = ((by > 0 ? by - 1 : 0) * bw + bx) * 4;
          const yp = ((by < bh - 1 ? by + 1 : bh - 1) * bw + bx) * 4;
          const gu = (bump2.data[xp] - bump2.data[xm]) / 255;
          const gv = (bump2.data[yp] - bump2.data[ym]) / 255;
          const nxx = ny[i] * ez[i] - nz[i] * ey[i];
          const nyy = nz[i] * ex[i] - nx[i] * ez[i];
          const nzz = nx[i] * ey[i] - ny[i] * ex[i];
          const se = s.x * ex[i] + s.y * ey[i] + s.z * ez[i];
          const sn = s.x * nxx + s.y * nyy + s.z * nzz;
          lit -= bk * (gu * se - gv * sn);
          if (lit > 1) lit = 1;
          else if (lit < -1) lit = -1;
        }
        w = lambertWeight(lit);
        if (shadowFactor !== 1) w *= shadowFactor;
        if (litBlend > 0) w += (1 - w) * litBlend;
        if (ring && lit > 0) {
          const la = lat[i] * DEG6;
          const lo = lonNode[i] * DEG6;
          const cl = Math.cos(la);
          const px = cl * Math.cos(lo);
          const py = cl * Math.sin(lo);
          const pz = Math.sin(la);
          if (surfaceInRingShadow({ x: px, y: py, z: pz }, ring.sun, ring.rInner, ring.rOuter)) {
            w *= ring.strength;
          }
        }
      }
      out[o] = td[ti] * w;
      out[o + 1] = td[ti + 1] * w;
      out[o + 2] = td[ti + 2] * w;
      out[o + 3] = 255;
    }
  }
  var SATURN_RING_INNER_REL = 74658 / 60268;
  var SATURN_RING_OUTER_REL = 136775 / 60268;
  function stripSample(tex, t) {
    const alongX = tex.width >= tex.height;
    const len4 = alongX ? tex.width : tex.height;
    const cw = alongX ? tex.height : tex.width;
    const p = Math.min(len4 - 1, Math.max(0, Math.floor(t * len4)));
    let r = 0;
    let g = 0;
    let b = 0;
    for (let c = 0; c < cw; c++) {
      const i = alongX ? (c * tex.width + p) * 4 : (p * tex.width + c) * 4;
      r += tex.data[i];
      g += tex.data[i + 1];
      b += tex.data[i + 2];
    }
    return [r / cw, g / cw, b / cw];
  }
  function ringBandsFromTextures(colorTex, alphaTex, nBands, innerRel = SATURN_RING_INNER_REL, outerRel = SATURN_RING_OUTER_REL) {
    const bands = [];
    const n = Math.max(4, nBands);
    for (let i = 0; i < n; i++) {
      const t = (i + 0.5) / n;
      const [r, g, b] = stripSample(colorTex, t);
      const [a] = stripSample(alphaTex, t);
      bands.push({
        r0: innerRel + (outerRel - innerRel) * i / n,
        r1: innerRel + (outerRel - innerRel) * (i + 1) / n,
        r,
        g,
        b,
        alpha: a / 255 * 0.85
      });
    }
    return bands;
  }
  function ringCircle3D(center, axis, radius, nSeg) {
    const Z = norm3(axis);
    const helper = Math.abs(Z.z) < 0.9 ? v3(0, 0, 1) : v3(1, 0, 0);
    const A = norm3(cross(Z, helper));
    const B = cross(Z, A);
    const out = new Float64Array(nSeg * 3);
    for (let i = 0; i < nSeg; i++) {
      const t = i / nSeg * Math.PI * 2;
      const c = Math.cos(t) * radius;
      const sn = Math.sin(t) * radius;
      out[i * 3] = center.x + A.x * c + B.x * sn;
      out[i * 3 + 1] = center.y + A.y * c + B.y * sn;
      out[i * 3 + 2] = center.z + A.z * c + B.z * sn;
    }
    return out;
  }
  var GALACTIC_CENTER_EQ = { raDeg: 266.405, decDeg: -28.936 };
  var GALACTIC_NORTH_POLE_EQ = { raDeg: 192.85948, decDeg: 27.12825 };
  function obliquityRad3(dateMs) {
    const d = (dateMs - Date.UTC(1999, 11, 31)) / 864e5;
    return (23.4393 - 3563e-10 * d) * DEG6;
  }
  function eqToEcl3(v, dateMs) {
    const e = obliquityRad3(dateMs);
    return v3(
      v.x,
      Math.cos(e) * v.y + Math.sin(e) * v.z,
      -Math.sin(e) * v.y + Math.cos(e) * v.z
    );
  }
  function radecUnit(raDeg, decDeg) {
    const ra = raDeg * DEG6;
    const dec = decDeg * DEG6;
    return v3(Math.cos(dec) * Math.cos(ra), Math.cos(dec) * Math.sin(ra), Math.sin(dec));
  }
  function galacticBasisEcl(dateMs) {
    const Z = norm3(eqToEcl3(radecUnit(GALACTIC_NORTH_POLE_EQ.raDeg, GALACTIC_NORTH_POLE_EQ.decDeg), dateMs));
    let X = eqToEcl3(radecUnit(GALACTIC_CENTER_EQ.raDeg, GALACTIC_CENTER_EQ.decDeg), dateMs);
    const d = dot2(X, Z);
    X = norm3(v3(X.x - Z.x * d, X.y - Z.y * d, X.z - Z.z * d));
    const Y = cross(Z, X);
    return { X, Y, Z };
  }
  function buildSkyRays(w, h, fovDeg) {
    const out = new Float32Array(w * h * 3);
    const k = h / 2 / Math.tan(fovDeg / 2 * DEG6);
    const cx = (w - 1) / 2;
    const cy = (h - 1) / 2;
    for (let py = 0; py < h; py++) {
      for (let px = 0; px < w; px++) {
        const x = (px - cx) / k;
        const y = -(py - cy) / k;
        const l = Math.hypot(x, y, 1);
        const i = (py * w + px) * 3;
        out[i] = x / l;
        out[i + 1] = y / l;
        out[i + 2] = 1 / l;
      }
    }
    return out;
  }
  function renderSkyToBuffer(rays, w, h, f, r, u, g, tex, out, bilinear = false, exposure = 1, rowStart = 0, rowEnd = -1) {
    const tw = tex.width;
    const th = tex.height;
    const td = tex.data;
    const y1 = rowEnd < 0 ? h : Math.min(h, rowEnd);
    const iStart = Math.max(0, rowStart) * w;
    const n = y1 * w;
    const ex = exposure;
    for (let i = iStart; i < n; i++) {
      const rx = rays[i * 3];
      const ry = rays[i * 3 + 1];
      const rz = rays[i * 3 + 2];
      const dx = r.x * rx + u.x * ry + f.x * rz;
      const dy = r.y * rx + u.y * ry + f.y * rz;
      const dz = r.z * rx + u.z * ry + f.z * rz;
      const gx = dx * g.X.x + dy * g.X.y + dz * g.X.z;
      const gy = dx * g.Y.x + dy * g.Y.y + dz * g.Y.z;
      const gz = dx * g.Z.x + dy * g.Z.y + dz * g.Z.z;
      const lon = Math.atan2(gy, gx) * RAD;
      const lat = Math.asin(gz > 1 ? 1 : gz < -1 ? -1 : gz) * RAD;
      let tu = 0.5 - lon / 360;
      tu -= Math.floor(tu);
      const tv = Math.min(1, Math.max(0, 0.5 - lat / 180));
      const o = i * 4;
      let cr;
      let cg;
      let cb;
      if (bilinear) {
        const fx = tu * tw - 0.5;
        const fy = tv * th - 0.5;
        const x0 = Math.floor(fx);
        const y0 = Math.floor(fy);
        const wx = fx - x0;
        const wy = fy - y0;
        const xa = (x0 % tw + tw) % tw;
        const xb = (xa + 1) % tw;
        const ya = y0 < 0 ? 0 : y0 >= th ? th - 1 : y0;
        const yb = y0 + 1 < 0 ? 0 : y0 + 1 >= th ? th - 1 : y0 + 1;
        const iAA = (ya * tw + xa) * 4;
        const iBA = (ya * tw + xb) * 4;
        const iAB = (yb * tw + xa) * 4;
        const iBB = (yb * tw + xb) * 4;
        const w00 = (1 - wx) * (1 - wy);
        const w10 = wx * (1 - wy);
        const w01 = (1 - wx) * wy;
        const w11 = wx * wy;
        cr = td[iAA] * w00 + td[iBA] * w10 + td[iAB] * w01 + td[iBB] * w11;
        cg = td[iAA + 1] * w00 + td[iBA + 1] * w10 + td[iAB + 1] * w01 + td[iBB + 1] * w11;
        cb = td[iAA + 2] * w00 + td[iBA + 2] * w10 + td[iAB + 2] * w01 + td[iBB + 2] * w11;
      } else {
        const tx = Math.min(tw - 1, tu * tw | 0);
        const ty = Math.min(th - 1, tv * th | 0);
        const ti = (ty * tw + tx) * 4;
        cr = td[ti];
        cg = td[ti + 1];
        cb = td[ti + 2];
      }
      if (ex !== 1) {
        cr *= ex;
        cg *= ex;
        cb *= ex;
      }
      out[o] = cr;
      out[o + 1] = cg;
      out[o + 2] = cb;
      out[o + 3] = 255;
    }
  }
  function spinObliquityDeg(axisEcl, rotationRateDegPerDay2) {
    const a = norm3(axisEcl);
    const s = rotationRateDegPerDay2 < 0 ? -1 : 1;
    return Math.acos(Math.max(-1, Math.min(1, s * a.z))) * RAD;
  }

  // client/src/lib/celestial/orbitPath.ts
  var ORBIT_SAMPLES_PLANET = 192;
  var ORBIT_SAMPLES_MOON = 96;
  var ORBIT_RESAMPLE_MS = 30 * 864e5;
  function sampleOrbitPolyline(bodyId, parentId, eph, parentEph, t0Ms, periodDays, n) {
    const pts = new Float64Array(n * 3);
    const periodMs = periodDays * 864e5;
    let maxR = 0;
    for (let i = 0; i < n; i++) {
      const t = t0Ms + i / n * periodMs;
      const p = eph(t);
      let x = p.x;
      let y = p.y;
      let z = p.z;
      if (parentEph) {
        const q = parentEph(t);
        x -= q.x;
        y -= q.y;
        z -= q.z;
      }
      pts[i * 3] = x;
      pts[i * 3 + 1] = y;
      pts[i * 3 + 2] = z;
      const r = Math.hypot(x, y, z);
      if (r > maxR) maxR = r;
    }
    return { bodyId, parentId, pts, sampledAtMs: t0Ms, periodDays, maxRadiusM: maxR };
  }
  function layoutOrbitPolyline(pts, c, out) {
    const dst = out && out.length === pts.length ? out : new Float64Array(pts.length);
    for (let i = 0; i < pts.length; i += 3) {
      const x = pts[i];
      const y = pts[i + 1];
      const z = pts[i + 2];
      const r = Math.hypot(x, y, z);
      const k = r > 0 ? compressDistance(r, c) / r : 0;
      dst[i] = x * k;
      dst[i + 1] = y * k;
      dst[i + 2] = z * k;
    }
    return dst;
  }
  function orbitPolylineStale(sampledAtMs, timeMs) {
    return Math.abs(timeMs - sampledAtMs) > ORBIT_RESAMPLE_MS;
  }
  var ORBIT_PATHS_PREF_KEY = "vt-celestial-orbits";
  function readOrbitPathsPref() {
    try {
      const raw = globalThis.localStorage?.getItem(ORBIT_PATHS_PREF_KEY);
      if (raw === "0") return false;
      if (raw === "1") return true;
    } catch {
    }
    return true;
  }
  var orbitsOn = readOrbitPathsPref();
  function getOrbitPathsPref() {
    return orbitsOn;
  }

  // client/src/lib/celestial/lroc.ts
  var MOON_TREK = {
    baseUrl: "https://trek.nasa.gov/tiles/Moon/EQ/LRO_WAC_Mosaic_Global_303ppd_v02/1.0.0/default/default028mm",
    tilePx: 256,
    maxZ: 8
  };
  var MOON_TREK_CREDIT = "Moon: NASA LRO \xB7 LROC WAC 303 ppd \xB7 trek.nasa.gov";
  var MARS_TREK = {
    baseUrl: "https://trek.nasa.gov/tiles/Mars/EQ/Mars_Viking_MDIM21_ClrMosaic_global_232m/1.0.0/default/default028mm",
    tilePx: 256,
    maxZ: 7,
    ext: "jpg"
  };
  var MARS_TREK_CREDIT = "Mars: NASA/USGS Viking MDIM21 \xB7 trek.nasa.gov";
  var MERCURY_TREK = {
    baseUrl: "https://trek.nasa.gov/tiles/Mercury/EQ/Mercury_MESSENGER_MDIS_Basemap_BDR_Mosaic_Global_166m/1.0.0/default/default028mm",
    tilePx: 256,
    maxZ: 7,
    ext: "jpg"
  };
  var MERCURY_TREK_CREDIT = "Mercury: NASA/JHUAPL MESSENGER MDIS \xB7 trek.nasa.gov";
  var VENUS_TREK = {
    baseUrl: "https://trek.nasa.gov/tiles/Venus/EQ/Venus_Magellan_C3-MDIR_Global_Mosaic_2025m/1.0.0/default/default028mm",
    tilePx: 256,
    maxZ: 5,
    ext: "png"
  };
  var VENUS_TREK_CREDIT = "Venus: NASA/JPL Magellan C3-MDIR \xB7 trek.nasa.gov";
  var TREK_BODIES = {
    moon: { scheme: MOON_TREK, credit: MOON_TREK_CREDIT },
    mars: { scheme: MARS_TREK, credit: MARS_TREK_CREDIT },
    mercury: { scheme: MERCURY_TREK, credit: MERCURY_TREK_CREDIT },
    venus: { scheme: VENUS_TREK, credit: VENUS_TREK_CREDIT }
  };
  function trekBody(id) {
    return TREK_BODIES[id] ?? null;
  }
  var nacScheme = (label, maxZ) => ({
    baseUrl: `https://trek.nasa.gov/tiles/Moon/EQ/${label}/1.0.0/default/default028mm`,
    tilePx: 256,
    maxZ,
    ext: "png"
  });
  var APOLLO_NAC_SITES = [
    {
      id: "apollo11",
      scheme: nacScheme("LRO_NAC_Apollo11_Mosaic_p", 15),
      bbox: { lonMin: 23.4484977, lonMax: 23.5396839, latMin: 0.1464484, latMax: 1.1149051 },
      credit: "Apollo 11 site: NASA LRO \xB7 LROC NAC ~0.5 m/px \xB7 trek.nasa.gov"
    },
    {
      id: "apollo12",
      scheme: nacScheme("LRO_NAC_Apollo12_Mosaic_p", 15),
      bbox: { lonMin: -23.4442323, lonMax: -23.3571898, latMin: -3.4713148, latMax: -2.5018766 },
      credit: "Apollo 12 site: NASA LRO \xB7 LROC NAC ~0.5 m/px \xB7 trek.nasa.gov"
    },
    {
      id: "apollo14",
      scheme: nacScheme("LRO_NAC_Apollo14_Mosaic_p", 15),
      bbox: { lonMin: -17.4900752, lonMax: -17.3907622, latMin: -4.1920876, latMax: -3.2253601 },
      credit: "Apollo 14 site: NASA LRO \xB7 LROC NAC ~0.5 m/px \xB7 trek.nasa.gov"
    },
    {
      id: "apollo15",
      scheme: nacScheme("LRO_NAC_Apollo15_Mosaic_p", 15),
      bbox: { lonMin: 3.581094, lonMax: 3.689933, latMin: 25.7965264, latMax: 26.7635835 },
      credit: "Apollo 15 site: NASA LRO \xB7 LROC NAC ~0.5 m/px \xB7 trek.nasa.gov"
    },
    {
      id: "apollo16",
      scheme: nacScheme("LRO_NAC_Apollo16_Mosaic_p", 14),
      bbox: { lonMin: 15.3788327, lonMax: 15.5545346, latMin: -9.6060973, latMax: -8.6616783 },
      credit: "Apollo 16 site: NASA LRO \xB7 LROC NAC ~1.3 m/px \xB7 trek.nasa.gov"
    },
    {
      id: "apollo17",
      scheme: nacScheme("NAC_DTM_APOLLO17_MOSAIC_120CM", 14),
      bbox: { lonMin: 29.9059014, lonMax: 31.6579562, latMin: 19.3905439, latMax: 21.3035034 },
      credit: "Apollo 17 site: NASA LRO \xB7 LROC NAC ~1.2 m/px \xB7 trek.nasa.gov"
    }
  ];
  var NAC_ACTIVATE_PX_PER_DEG = 256 / (180 / 2 ** MOON_TREK.maxZ);
  var NAC_MIN_Z = 10;
  function fitHalfSpanDeg(wantPxPerDeg, s, minZ, maxPx = 2048) {
    const z = zoomForResolution(wantPxPerDeg, s, minZ);
    const tilesPerAxis = Math.max(3, Math.floor(maxPx / s.tilePx));
    return (tilesPerAxis - 2) * degPerTile(z) / 2;
  }
  function nacSiteFor(lonDeg, latDeg) {
    const lon = normLonDeg(lonDeg);
    for (const s of APOLLO_NAC_SITES) {
      if (lon >= s.bbox.lonMin && lon <= s.bbox.lonMax && latDeg >= s.bbox.latMin && latDeg <= s.bbox.latMax) return s;
    }
    return null;
  }
  function matrixWidth(z) {
    return 2 ** (z + 1);
  }
  function matrixHeight(z) {
    return 2 ** z;
  }
  function degPerTile(z) {
    return 180 / 2 ** z;
  }
  function tilePxPerDeg(z, s = MOON_TREK) {
    return s.tilePx / degPerTile(z);
  }
  function normLonDeg(lon) {
    return ((lon + 180) % 360 + 360) % 360 - 180;
  }
  function clampLatDeg(lat) {
    return lat < -90 ? -90 : lat > 90 ? 90 : lat;
  }
  function tileColForLon(lonDeg, z) {
    const w = matrixWidth(z);
    const x = Math.floor((normLonDeg(lonDeg) + 180) / 360 * w);
    return (x % w + w) % w;
  }
  function tileRowForLat(latDeg, z) {
    const h = matrixHeight(z);
    const y = Math.floor((90 - clampLatDeg(latDeg)) / 180 * h);
    return y < 0 ? 0 : y >= h ? h - 1 : y;
  }
  function tileUrl(t, s = MOON_TREK) {
    return `${s.baseUrl}/${t.z}/${t.y}/${t.x}.${s.ext ?? "jpg"}`;
  }
  function zoomForResolution(wantPxPerDeg, s = MOON_TREK, minZ = 2) {
    let z = minZ;
    while (z < s.maxZ && tilePxPerDeg(z, s) < wantPxPerDeg) z++;
    return z;
  }
  function tilesForBbox(bbox, z) {
    const w = matrixWidth(z);
    const y0 = tileRowForLat(bbox.latMax, z);
    const y1 = tileRowForLat(bbox.latMin, z);
    const cx0 = tileColForLon(bbox.lonMin, z);
    const span = Math.max(0, bbox.lonMax - bbox.lonMin);
    const nCols = span >= 360 ? w : Math.min(w, Math.floor(span / degPerTile(z)) + 2);
    const out = [];
    const seen = /* @__PURE__ */ new Set();
    for (let y = y0; y <= y1; y++) {
      for (let i = 0; i < nCols; i++) {
        const x = (cx0 + i) % w;
        const key = y * w + x;
        if (seen.has(key)) continue;
        seen.add(key);
        out.push({ z, x, y });
      }
    }
    return out;
  }
  function mosaicWindow(tiles, s = MOON_TREK) {
    if (!tiles.length) return null;
    const z = tiles[0].z;
    const dpt = degPerTile(z);
    const cols = /* @__PURE__ */ new Set();
    const rows = /* @__PURE__ */ new Set();
    for (const t of tiles) {
      cols.add(t.x);
      rows.add(t.y);
    }
    const nCols = cols.size;
    const nRows = rows.size;
    const first = tiles[0];
    return {
      z,
      cols: nCols,
      rows: nRows,
      lonMin: -180 + first.x * dpt,
      lonSpan: nCols * dpt,
      latMax: 90 - first.y * dpt,
      latSpan: nRows * dpt,
      pxW: nCols * s.tilePx,
      pxH: nRows * s.tilePx
    };
  }

  // client/src/lib/celestial/moonTiles.ts
  var MOON_MOSAIC_MAX_PX = 2048;
  var MOON_MAX_TILES = 72;
  var MOON_FETCH_CONCURRENCY = 6;
  var TILE_CACHE_MAX = 512;
  var TILE_FETCH_RETRIES = 2;
  var TILE_RETRY_BASE_MS = 180;
  function planMoonTarget(subLonDeg, subLatDeg, pxPerDeg, halfSpanDeg, opts = {}) {
    const scheme = opts.scheme ?? MOON_TREK;
    const maxTiles = opts.maxTiles ?? MOON_MAX_TILES;
    const maxPx = opts.maxPx ?? MOON_MOSAIC_MAX_PX;
    const minZ = opts.minZ ?? 2;
    const latMax = clampLatDeg(subLatDeg + halfSpanDeg);
    const latMin = clampLatDeg(subLatDeg - halfSpanDeg);
    const bbox = {
      lonMin: subLonDeg - halfSpanDeg,
      lonMax: subLonDeg + halfSpanDeg,
      latMin,
      latMax
    };
    let z = zoomForResolution(pxPerDeg, scheme, minZ);
    for (; z >= minZ; z--) {
      const tiles = tilesForBbox(bbox, z);
      if (!tiles.length) continue;
      const mosaic = mosaicWindow(tiles, scheme);
      if (mosaic && mosaic.pxW <= maxPx && mosaic.pxH <= maxPx && tiles.length <= maxTiles) {
        return { z, bbox, tiles, mosaic };
      }
    }
    return null;
  }
  function targetKey(t) {
    return `${t.z}|${t.tiles[0]?.x},${t.tiles[0]?.y}|${t.mosaic.cols}x${t.mosaic.rows}`;
  }
  function tilePlacements(tiles) {
    if (!tiles.length) return [];
    const z = tiles[0].z;
    const w = matrixWidth(z);
    const firstX = tiles[0].x;
    const firstY = tiles[0].y;
    return tiles.map((tile) => ({
      tile,
      col: ((tile.x - firstX) % w + w) % w,
      row: tile.y - firstY
    }));
  }
  function blitTile(tileRgba, place, mosaic, tilePx, out, rowStart, rowEnd) {
    const oy0 = place.row * tilePx;
    const ox0 = place.col * tilePx;
    const y0 = Math.max(oy0, rowStart);
    const y1 = Math.min(oy0 + tilePx, rowEnd, mosaic.pxH);
    const x1 = Math.min(ox0 + tilePx, mosaic.pxW);
    for (let y = y0; y < y1; y++) {
      const sy = y - oy0;
      let di = (y * mosaic.pxW + ox0) * 4;
      let si = sy * tilePx * 4;
      for (let x = ox0; x < x1; x++) {
        out[di] = tileRgba.data[si];
        out[di + 1] = tileRgba.data[si + 1];
        out[di + 2] = tileRgba.data[si + 2];
        out[di + 3] = tileRgba.data[si + 3];
        di += 4;
        si += 4;
      }
    }
  }
  async function defaultFetchTile(url, signal) {
    const res = await fetch(url, { signal, mode: "cors" });
    if (!res.ok) throw new Error(`${res.status}`);
    const blob = await res.blob();
    const bmp = await createImageBitmap(blob);
    const w = bmp.width;
    const h = bmp.height;
    const cv = document.createElement("canvas");
    cv.width = w;
    cv.height = h;
    const ctx = cv.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(bmp, 0, 0);
    try {
      bmp.close();
    } catch {
    }
    const img = ctx.getImageData(0, 0, w, h);
    return { data: img.data, width: w, height: h };
  }
  function createMoonTileManager(deps = {}) {
    const scheme = deps.scheme ?? MOON_TREK;
    const fetchTile = deps.fetchTile ?? defaultFetchTile;
    const bandRows = deps.bandRows ?? 32;
    const tilePx = scheme.tilePx;
    const tileCache = /* @__PURE__ */ new Map();
    let tileFetchFailures = 0;
    let mosaic = null;
    let builtKey = "";
    let building = false;
    let pending = null;
    let disposed = false;
    let gen = 0;
    let maxChunkMs = 0;
    const mainThreadDecode = false;
    let update = () => {
    };
    const abort = new AbortController();
    const mirror = () => {
      try {
        globalThis.__vtMoonTileBytes = mosaic ? mosaic.tex.data.byteLength : 0;
      } catch {
      }
    };
    const tkey = (t) => `${t.z}/${t.x}/${t.y}`;
    async function build(target) {
      if (building || disposed) return;
      building = true;
      const myGen = gen;
      try {
        const placements = tilePlacements(target.tiles);
        const missing = target.tiles.filter((t) => !tileCache.has(tkey(t)));
        let next = 0;
        const worker = async () => {
          while (next < missing.length && !disposed && myGen === gen) {
            const t = missing[next++];
            const k = tkey(t);
            if (tileCache.has(k)) continue;
            let img = null;
            for (let attempt = 0; attempt <= TILE_FETCH_RETRIES; attempt++) {
              if (disposed || myGen !== gen) return;
              try {
                img = await fetchTile(tileUrl(t, scheme), abort.signal);
                break;
              } catch (err) {
                if (abort.signal.aborted || disposed || myGen !== gen) return;
                if (attempt === TILE_FETCH_RETRIES) {
                  tileFetchFailures++;
                  break;
                }
                await new Promise((r) => setTimeout(r, TILE_RETRY_BASE_MS * (1 << attempt)));
              }
            }
            if (disposed || myGen !== gen) return;
            if (!img) continue;
            tileCache.set(k, img);
            while (tileCache.size > TILE_CACHE_MAX) {
              const oldest = tileCache.keys().next();
              if (oldest.done) break;
              tileCache.delete(oldest.value);
            }
          }
        };
        await Promise.all(
          Array.from({ length: Math.min(MOON_FETCH_CONCURRENCY, Math.max(1, missing.length)) }, () => worker())
        );
        if (disposed || myGen !== gen) return;
        if (mosaic && pending && targetKey(pending) !== targetKey(target)) return;
        const m = target.mosaic;
        const out = new Uint8ClampedArray(m.pxW * m.pxH * 4);
        let composited = 0;
        for (let y = 0; y < m.pxH; y += bandRows) {
          const yEnd = Math.min(y + bandRows, m.pxH);
          const t0 = nowMs();
          for (const p of placements) {
            const img = tileCache.get(tkey(p.tile));
            if (!img) continue;
            blitTile(img, p, m, tilePx, out, y, yEnd);
          }
          const ms = nowMs() - t0;
          if (ms > maxChunkMs) maxChunkMs = ms;
          if (yEnd < m.pxH) await new Promise((r) => setTimeout(r, 0));
        }
        for (const p of placements) if (tileCache.has(tkey(p.tile))) composited++;
        if (disposed || myGen !== gen) return;
        mosaic = {
          tex: { data: out, width: m.pxW, height: m.pxH },
          lonMin: m.lonMin,
          lonSpan: m.lonSpan,
          latMax: m.latMax,
          latSpan: m.latSpan,
          z: m.z,
          tiles: composited
        };
        builtKey = targetKey(target);
        mirror();
        update();
      } finally {
        building = false;
        if (pending && !disposed) {
          const next = pending;
          pending = null;
          if (targetKey(next) !== builtKey) void build(next);
        }
      }
    }
    return {
      request(subLonDeg, subLatDeg, pxPerDeg, halfSpanDeg) {
        if (disposed) return;
        const target = planMoonTarget(subLonDeg, subLatDeg, pxPerDeg, halfSpanDeg, { scheme, minZ: deps.minZ });
        if (!target) return;
        const key = targetKey(target);
        if (key === builtKey && mosaic) return;
        if (building) {
          pending = target;
          return;
        }
        void build(target);
      },
      current() {
        return mosaic;
      },
      clear() {
        gen++;
        if (!mosaic && !tileCache.size) return;
        mosaic = null;
        builtKey = "";
        pending = null;
        tileCache.clear();
        mirror();
        update();
      },
      stats() {
        return {
          bytes: mosaic ? mosaic.tex.data.byteLength : 0,
          tiles: mosaic ? mosaic.tiles : 0,
          z: mosaic ? mosaic.z : null,
          maxChunkMs,
          building,
          mainThreadDecode,
          fetchFailures: tileFetchFailures,
          cachedTiles: tileCache.size
        };
      },
      onUpdate(cb) {
        update = cb;
      },
      dispose() {
        if (disposed) return;
        disposed = true;
        gen++;
        try {
          abort.abort();
        } catch {
        }
        tileCache.clear();
        mosaic = null;
        pending = null;
        mirror();
        update = () => {
        };
      }
    };
  }
  function nowMs() {
    try {
      return performance.now();
    } catch {
      return Date.now();
    }
  }

  // client/src/lib/celestial/moonSurface.ts
  var RAD2 = 180 / Math.PI;
  function raySphereNearT(o, d, c, R) {
    const ox = o.x - c.x;
    const oy = o.y - c.y;
    const oz = o.z - c.z;
    const A = d.x * d.x + d.y * d.y + d.z * d.z;
    const B = 2 * (ox * d.x + oy * d.y + oz * d.z);
    const C = ox * ox + oy * oy + oz * oz - R * R;
    const disc = B * B - 4 * A * C;
    if (disc < 0) return -1;
    const sq = Math.sqrt(disc);
    const t0 = (-B - sq) / (2 * A);
    if (t0 > 0) return t0;
    const t1 = (-B + sq) / (2 * A);
    return t1 > 0 ? t1 : -1;
  }
  function surfaceLonLat(n, X, Y, Z, wDeg) {
    const bx = n.x * X.x + n.y * X.y + n.z * X.z;
    const by = n.x * Y.x + n.y * Y.y + n.z * Y.z;
    let bz = n.x * Z.x + n.y * Z.y + n.z * Z.z;
    if (bz > 1) bz = 1;
    else if (bz < -1) bz = -1;
    return { lonDeg: Math.atan2(by, bx) * RAD2 - wDeg, latDeg: Math.asin(bz) * RAD2 };
  }
  function normalFromLonLat(lonDeg, latDeg, X, Y, Z, wDeg) {
    const lon = (lonDeg + wDeg) / RAD2;
    const lat = latDeg / RAD2;
    const cx = Math.cos(lat) * Math.cos(lon);
    const cy = Math.cos(lat) * Math.sin(lon);
    const cz = Math.sin(lat);
    const nx = X.x * cx + Y.x * cy + Z.x * cz;
    const ny = X.y * cx + Y.y * cy + Z.y * cz;
    const nz = X.z * cx + Y.z * cy + Z.z * cz;
    const L = Math.hypot(nx, ny, nz) || 1;
    return { x: nx / L, y: ny / L, z: nz / L };
  }
  function sampleDetail(ov, lonDeg, latDeg) {
    let d = (lonDeg - ov.lonMin) % 360;
    if (d < 0) d += 360;
    if (d > ov.lonSpan) return null;
    const dv = ov.latMax - latDeg;
    if (dv < 0 || dv > ov.latSpan) return null;
    const tex = ov.tex;
    const u = d / ov.lonSpan;
    const v = dv / ov.latSpan;
    let tx = u * tex.width | 0;
    let ty = v * tex.height | 0;
    if (tx >= tex.width) tx = tex.width - 1;
    if (ty >= tex.height) ty = tex.height - 1;
    const i = (ty * tex.width + tx) * 4;
    if (tex.data[i + 3] < 8) return null;
    return [tex.data[i], tex.data[i + 1], tex.data[i + 2]];
  }
  function sampleBase(tex, lonDeg, latDeg, texOff) {
    let u = lonDeg / 360 + 0.5 + texOff;
    u -= Math.floor(u);
    let v = 0.5 - latDeg / 180;
    if (v < 0) v = 0;
    else if (v > 1) v = 1;
    let tx = u * tex.width | 0;
    let ty = v * tex.height | 0;
    if (tx >= tex.width) tx = tex.width - 1;
    if (ty >= tex.height) ty = tex.height - 1;
    const i = (ty * tex.width + tx) * 4;
    return [tex.data[i], tex.data[i + 1], tex.data[i + 2]];
  }
  function renderMoonSurfaceRows(view, base, detail, out, rowStart, rowEnd) {
    const { bw, bh, originX, originY, stepX, stepY, cx, cy, k, r, u, f, cam, center, radius, X, Y, Z, wDeg, sun } = view;
    const tiers = Array.isArray(detail) ? detail : detail ? [detail] : [];
    const texOff = (view.texLonOffsetDeg ?? 0) / 360;
    const fullBright = !!view.fullBright;
    const litBlend = Math.max(0, Math.min(1, view.litBlend ?? 0));
    const shadowFactor = view.shadowFactor ?? 1;
    const y0 = Math.max(0, rowStart);
    const y1 = Math.min(bh, rowEnd);
    let hits = 0;
    for (let by = y0; by < y1; by++) {
      const py = originY + by * stepY;
      const b = (cy - py) / k;
      for (let bx = 0; bx < bw; bx++) {
        const o = (by * bw + bx) * 4;
        const px = originX + bx * stepX;
        const a = (px - cx) / k;
        const dx = a * r.x + b * u.x + f.x;
        const dy = a * r.y + b * u.y + f.y;
        const dz = a * r.z + b * u.z + f.z;
        const t = raySphereNearT(cam, { x: dx, y: dy, z: dz }, center, radius);
        if (t < 0) {
          out[o + 3] = 0;
          continue;
        }
        let nx = cam.x + t * dx - center.x;
        let ny = cam.y + t * dy - center.y;
        let nz = cam.z + t * dz - center.z;
        const nl = Math.hypot(nx, ny, nz) || 1;
        nx /= nl;
        ny /= nl;
        nz /= nl;
        const n = { x: nx, y: ny, z: nz };
        const { lonDeg, latDeg } = surfaceLonLat(n, X, Y, Z, wDeg);
        let rgb = null;
        for (let ti = 0; ti < tiers.length && !rgb; ti++) rgb = sampleDetail(tiers[ti], lonDeg, latDeg);
        if (!rgb) rgb = sampleBase(base, lonDeg, latDeg, texOff);
        const lit = nx * sun.x + ny * sun.y + nz * sun.z;
        let w = fullBright ? 1 : lambertWeight(lit) * shadowFactor;
        if (!fullBright && litBlend > 0) w += (1 - w) * litBlend;
        out[o] = rgb[0] * w;
        out[o + 1] = rgb[1] * w;
        out[o + 2] = rgb[2] * w;
        out[o + 3] = 255;
        hits++;
      }
    }
    return { hits };
  }

  // client/src/lib/celestial/apolloSites.ts
  var APOLLO_SITES_PREF_KEY = "vt.celestial.apolloSites";
  function readApolloSitesPref() {
    try {
      const raw = globalThis.localStorage?.getItem(APOLLO_SITES_PREF_KEY);
      if (raw === "0") return false;
      if (raw === "1") return true;
    } catch {
    }
    return true;
  }
  var apolloOn = readApolloSitesPref();
  function getApolloSitesPref() {
    return apolloOn;
  }

  // client/src/lib/celestial/moonGlobeMath.ts
  var D2R = Math.PI / 180;
  var MOON_RADIUS_M = 1737400;
  var HEIGHT = { W: 2048, H: 1024, STEP_M: 4, BASE_M: -9200, MAX_M: 10800 };
  var FIRST_TILE_LEVEL = 4;
  var ROOT_LEVEL = 2;
  var PATCH_SEGS = 32;
  var SPLIT_TEXEL_PX = 1.35;
  var KAGUYA_SCHEME = {
    baseUrl: "https://trek.nasa.gov/tiles/Moon/EQ/Kaguya_TCortho_Mosaic_Global_4096ppd/1.0.0/default/default028mm",
    tilePx: 256,
    maxZ: 10,
    ext: "png"
  };
  var WHOLE_MOON_LEVEL = 10;
  var NAC_AREAS = [
    ["LRO_NAC_Mosaic_43S349E_50cmp", 14, -12.105, -43.643, -10.301, -42.323],
    // Tycho, with its central peak
    ["LRO_NAC_Mosaic_25N311E_50cmp", 14, -49.041, 24.089, -48.435, 25.29],
    // Aristarchus
    ["LRO_NAC_Mosaic_19N005E_50cmp", 14, 5.229, 18.129, 5.505, 19.086],
    // Ina
    ["LRO_NAC_Mosaic_0_82mpp_Shioli", 15, 25.06, -14.173, 25.844, -12.587]
    // SLIM's landing site
  ];
  var MOON_SOURCES = [
    { id: "wac", scheme: MOON_TREK, minZ: FIRST_TILE_LEVEL, maxZ: 8, bbox: null, gain: 1, credit: "NASA LRO WAC" },
    { id: "kaguya", scheme: KAGUYA_SCHEME, minZ: 9, maxZ: 10, bbox: null, gain: 1.13, credit: "JAXA/SELENE Kaguya" },
    ...APOLLO_NAC_SITES.map((s) => ({
      id: s.id,
      scheme: s.scheme,
      minZ: 11,
      maxZ: s.scheme.maxZ,
      bbox: s.bbox,
      gain: 0,
      credit: "NASA LRO NAC"
    })),
    ...NAC_AREAS.map(([label, maxZ, lonMin, latMin, lonMax, latMax]) => ({
      id: label,
      scheme: { baseUrl: `https://trek.nasa.gov/tiles/Moon/EQ/${label}/1.0.0/default/default028mm`, tilePx: 256, maxZ, ext: "png" },
      minZ: 11,
      maxZ,
      bbox: { lonMin, lonMax, latMin, latMax },
      gain: 0,
      credit: "NASA LRO NAC"
    }))
  ];
  function tileBbox(t) {
    const d = degPerTile(t.level);
    const lonMin = -180 + t.x * d;
    const latMax = 90 - t.y * d;
    return { lonMin, lonMax: lonMin + d, latMin: latMax - d, latMax };
  }
  var overlaps = (a, b) => a.lonMin < b.lonMax && a.lonMax > b.lonMin && a.latMin < b.latMax && a.latMax > b.latMin;
  function sourceForTile(t) {
    for (const s of MOON_SOURCES) {
      if (t.level < s.minZ || t.level > s.maxZ) continue;
      if (!s.bbox || overlaps(s.bbox, tileBbox(t))) return s;
    }
    return null;
  }
  function moonTileUrl(t) {
    const s = sourceForTile(t);
    return s ? tileUrl({ z: t.level, x: t.x, y: t.y }, s.scheme) : "";
  }
  function finestMetresPerTexel(lonDeg, latDeg) {
    const lon = ((lonDeg + 180) % 360 + 360) % 360 - 180;
    let z = 0;
    for (const s of MOON_SOURCES) {
      const b = s.bbox;
      if (b && !(lon >= b.lonMin && lon <= b.lonMax && latDeg >= b.latMin && latDeg <= b.latMax)) continue;
      if (s.maxZ > z) z = s.maxZ;
    }
    return degPerTile(z) * D2R * MOON_RADIUS_M / 256;
  }
  function minAltitudeM(lonDeg, latDeg, k) {
    return Math.max(400, finestMetresPerTexel(lonDeg, latDeg) * Math.max(1, k) / 3);
  }
  var dot3 = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
  var len2 = (a) => Math.hypot(a.x, a.y, a.z);
  function worldToBody(v, X, Y, Z, wDeg) {
    const a = dot3(v, X), b = dot3(v, Y), c = Math.cos(wDeg * D2R), s = Math.sin(wDeg * D2R);
    return { x: a * c + b * s, y: -a * s + b * c, z: dot3(v, Z) };
  }
  function patchFrame(t) {
    const d = degPerTile(t.level) * D2R;
    const lon0 = -Math.PI + (t.x + 0.5) * d;
    const lat0 = Math.PI / 2 - (t.y + 0.5) * d;
    const cl = Math.cos(lon0), sl = Math.sin(lon0), cp = Math.cos(lat0), sp = Math.sin(lat0);
    return {
      lon0,
      lat0,
      half: d / 2,
      c: { x: cp * cl, y: cp * sl, z: sp },
      e: { x: -sl, y: cl, z: 0 },
      n: { x: -sp * cl, y: -sp * sl, z: cp }
    };
  }
  var MAX_H = HEIGHT.MAX_M / MOON_RADIUS_M;
  function selectTiles(view, opts = {}) {
    const s = 1 / (1 + (opts.groundM ?? 0) / MOON_RADIUS_M);
    const v = { ...view, eye: { x: view.eye.x * s, y: view.eye.y * s, z: view.eye.z * s } };
    const splitPx = opts.splitPx ?? SPLIT_TEXEL_PX;
    const maxTiles = opts.maxTiles ?? 260;
    const eyeLen = Math.max(1.00001, len2(v.eye));
    const horizon = Math.acos(1 / eyeLen);
    const eyeDir = { x: v.eye.x / eyeLen, y: v.eye.y / eyeLen, z: v.eye.z / eyeLen };
    const pad = 24;
    const plane = (a, sa, m) => {
      const n = { x: a.x * sa * v.k + v.f.x * m, y: a.y * sa * v.k + v.f.y * m, z: a.z * sa * v.k + v.f.z * m };
      const l = len2(n) || 1;
      return { x: n.x / l, y: n.y / l, z: n.z / l };
    };
    const planes = [plane(v.r, 1, v.cx + pad), plane(v.r, -1, v.w - v.cx + pad), plane(v.u, -1, v.cy + pad), plane(v.u, 1, v.h - v.cy + pad)];
    let out = [];
    let split = splitPx, full = false;
    const visit = (t) => {
      const f = patchFrame(t);
      const ang = Math.min(Math.PI, f.half * (1 + Math.cos(Math.max(0, Math.abs(f.lat0) - f.half))));
      const toC = Math.acos(Math.max(-1, Math.min(1, dot3(f.c, eyeDir))));
      const [lo, hi] = opts.range ? opts.range(t).map((m) => (1 + m / MOON_RADIUS_M) * s - 1) : [-MAX_H, MAX_H];
      const mid = (lo + hi) / 2;
      if (toC - ang > horizon + (hi > 0 ? Math.acos(1 / (1 + hi)) : 0)) return;
      const rel = { x: f.c.x * (1 + mid) - v.eye.x, y: f.c.y * (1 + mid) - v.eye.y, z: f.c.z * (1 + mid) - v.eye.z };
      const br = 2 * Math.sin(Math.min(Math.PI, ang) / 2) + (hi - lo) / 2;
      for (const p of planes) if (dot3(rel, p) < -br) return;
      const gap = Math.max(0, toC - ang);
      const alt = eyeLen - 1;
      const dist = Math.max(1e-6, Math.sqrt(alt * alt + 4 * eyeLen * Math.sin(gap / 2) ** 2));
      const cosView = Math.max(0.3, Math.min(1, (eyeLen * Math.cos(gap) - 1) / dist));
      const texelPx = degPerTile(t.level) * D2R / 256 / dist * v.k * v.dpr * Math.sqrt(cosView);
      const kids = t.level < ROOT_LEVEL + 1 || texelPx > split && canSplit(t);
      if (kids && out.length >= maxTiles) full = true;
      if (kids && !full) {
        for (let i = 0; i < 4; i++) visit({ level: t.level + 1, x: t.x * 2 + (i & 1), y: t.y * 2 + (i >> 1) });
        return;
      }
      const depth = Math.max(1e-9, dot3(rel, v.f));
      const sx = v.k * dot3(rel, v.r) / depth, sy = v.k * dot3(rel, v.u) / depth;
      out.push({ id: t, frame: f, dist, screen: Math.hypot(sx, sy) });
    };
    for (let tries = 0; tries < 10; tries++, split *= 1.2) {
      out = [];
      full = false;
      for (let y = 0; y < matrixHeight(ROOT_LEVEL); y++) for (let x = 0; x < matrixWidth(ROOT_LEVEL); x++) visit({ level: ROOT_LEVEL, x, y });
      if (!full) break;
    }
    return out;
  }
  function canSplit(t) {
    if (t.level + 1 < FIRST_TILE_LEVEL) return true;
    if (t.level + 1 <= WHOLE_MOON_LEVEL) return true;
    const b = tileBbox(t);
    return MOON_SOURCES.some((s) => !!s.bbox && t.level + 1 <= s.maxZ && overlaps(s.bbox, b));
  }
  function litArrivalDir(dir, toSun, minLit = 0.72) {
    const maxPhase = Math.acos(Math.max(-1, Math.min(1, 2 * minLit - 1)));
    const c = Math.max(-1, Math.min(1, dot3(dir, toSun)));
    const ang = Math.acos(c);
    if (ang <= maxPhase) return dir;
    let px = dir.x - toSun.x * c, py = dir.y - toSun.y * c, pz = dir.z - toSun.z * c;
    let pl = Math.hypot(px, py, pz);
    if (pl < 1e-6) {
      const a = Math.abs(toSun.z) < 0.9 ? { x: 0, y: 0, z: 1 } : { x: 1, y: 0, z: 0 };
      px = toSun.y * a.z - toSun.z * a.y;
      py = toSun.z * a.x - toSun.x * a.z;
      pz = toSun.x * a.y - toSun.y * a.x;
      pl = Math.hypot(px, py, pz) || 1;
    }
    const s = Math.sin(maxPhase) / pl, q = Math.cos(maxPhase);
    return { x: toSun.x * q + px * s, y: toSun.y * q + py * s, z: toSun.z * q + pz * s };
  }
  function sampleHeightM(grid, lonDeg, latDeg, w = HEIGHT.W, h = HEIGHT.H) {
    if (!grid) return 0;
    const fx = ((lonDeg + 180) / 360 * w - 0.5 + w * 4) % w;
    const fy = Math.max(0, Math.min(h - 1, (90 - latDeg) / 180 * h - 0.5));
    const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = (x0 + 1) % w, y1 = Math.min(h - 1, y0 + 1), a = fx - x0, b = fy - y0;
    return (grid[y0 * w + x0] * (1 - a) + grid[y0 * w + x1] * a) * (1 - b) + (grid[y1 * w + x0] * (1 - a) + grid[y1 * w + x1] * a) * b;
  }

  // client/src/render/perfMetrics.ts
  var METRIC = {
    /** Gauges — current state. */
    DRAW_CALLS: "drawCalls",
    TEXTURES: "textures",
    VRAM_BYTES: "vramBytes",
    IN_FLIGHT: "inFlight",
    TILES_RESIDENT: "tilesResident",
    TILES_PENDING: "tilesPending",
    FEATURES: "features",
    /** Counters — monotonic totals. */
    TILES_UPLOADED: "tilesUploaded",
    TILES_EVICTED: "tilesEvicted",
    REQUESTS_ABORTED: "requestsAborted",
    /** Frames that drew a node which was not FADING/RESIDENT. Law II.1 says
     *  this must be zero; the harness asserts on it (self-see #2). */
    UNREADY_DRAWS: "unreadyDraws"
  };
  var gauges = /* @__PURE__ */ new Map();
  var counters = /* @__PURE__ */ new Map();
  function setGauge(name, value) {
    gauges.set(name, value);
  }
  function bump(name, delta = 1) {
    counters.set(name, (counters.get(name) ?? 0) + delta);
  }
  var BYTES_PER_PIXEL = {
    /** ETC1S / BC1 / ETC2-RGB — 4 bits per pixel. */
    compressed4bpp: 0.5,
    /** BC7 / ASTC 4x4 / ETC2-RGBA — 8 bits per pixel. */
    compressed8bpp: 1,
    rgba8: 4,
    rgb8: 3
  };
  function textureBytes(widthPx, heightPx, format = "rgba8", mipped = false) {
    if (!(widthPx > 0) || !(heightPx > 0)) return 0;
    const base = widthPx * heightPx * BYTES_PER_PIXEL[format];
    return mipped ? base * (4 / 3) : base;
  }

  // client/src/render/tileCore.ts
  var TILE = {
    SIZE_PX: 512,
    // 1/4 the request count of 256
    SSE_SPLIT_PX: 2,
    SSE_MERGE_PX: 1,
    // hysteresis gap prevents split/merge thrash
    FRUSTUM_PAD_TILES: 1,
    PREFETCH_LEVELS_AHEAD: 1,
    SKIRT_DEPTH_FACTOR: 2
    // × geometricError, seals LOD cracks
  };
  var STREAM = {
    MAX_INFLIGHT: 8,
    MAX_UPLOADS_PER_FRAME: 2,
    UPLOAD_BUDGET_MS: 4,
    // whichever limit hits first
    DECODE_WORKERS: 3,
    // clamp(hardwareConcurrency-1, 2, 4)
    CROSSFADE_MS: 200,
    // valid range 150–300
    REQUEST_TIMEOUT_MS: 15e3,
    MAX_RETRIES: 2,
    RETRY_BASE_MS: 400
    // exponential + jitter
  };
  var CACHE = {
    VRAM_BUDGET_MB_MOBILE: 256,
    VRAM_BUDGET_MB_DESKTOP: 768,
    EVICT_TO_FRACTION: 0.9,
    // when over budget, evict down to 90%
    PINNED_BASE_LEVEL: 0
    // never evicted
  };
  function tileKey(t) {
    return `${t.level}/${t.x}/${t.y}`;
  }
  function parentOf(t) {
    if (t.level <= 0) return null;
    return { level: t.level - 1, x: t.x >> 1, y: t.y >> 1 };
  }
  function isAncestorOf(ancestor, node) {
    if (ancestor.level >= node.level) return false;
    const shift = node.level - ancestor.level;
    return node.x >> shift === ancestor.x && node.y >> shift === ancestor.y;
  }
  function uvSubsetIn(ancestor, node) {
    if (tileKey(ancestor) === tileKey(node)) return { scale: 1, offsetU: 0, offsetV: 0 };
    if (!isAncestorOf(ancestor, node)) return null;
    const shift = node.level - ancestor.level;
    const span = 1 << shift;
    const scale = 1 / span;
    return {
      scale,
      offsetU: (node.x - (ancestor.x << shift)) * scale,
      offsetV: (node.y - (ancestor.y << shift)) * scale
    };
  }
  var NodeState = {
    PENDING: "PENDING",
    REQUESTED: "REQUESTED",
    DECODING: "DECODING",
    UPLOADED: "UPLOADED",
    FADING: "FADING",
    RESIDENT: "RESIDENT",
    FAILED: "FAILED"
  };
  function isDrawable(state) {
    return state === NodeState.FADING || state === NodeState.RESIDENT;
  }
  var LEGAL_NEXT = {
    PENDING: [NodeState.REQUESTED, NodeState.FAILED],
    REQUESTED: [NodeState.DECODING, NodeState.FAILED],
    DECODING: [NodeState.UPLOADED, NodeState.FAILED],
    UPLOADED: [NodeState.FADING],
    FADING: [NodeState.RESIDENT],
    RESIDENT: [],
    FAILED: []
  };
  function canTransition(from, to) {
    if (to === NodeState.PENDING) return true;
    return LEGAL_NEXT[from].includes(to);
  }
  function fadeProgress(elapsedMs, durationMs = STREAM.CROSSFADE_MS) {
    if (!(durationMs > 0)) return 1;
    if (!(elapsedMs > 0)) return 0;
    return Math.min(1, elapsedMs / durationMs);
  }
  var TileNode = class {
    id;
    key;
    state = NodeState.PENDING;
    /**
     * Bumped whenever this node is merged, evicted, or otherwise reset.
     * Every async continuation captures the epoch it started under and
     * discards its result if the epoch moved. This — not AbortController —
     * is the real guard: aborting a fetch does NOT cancel an in-flight
     * createImageBitmap, so the decode can still resolve after the node is
     * gone.
     */
    epoch = 0;
    /** Whatever the sink handed back for this node (a WebGLTexture, a canvas
     *  region handle, …). tileCore never inspects it. */
    payload = null;
    bytes = 0;
    attempts = 0;
    controller = null;
    /** Distance from the camera at the last selection pass — the LRU key. */
    cameraDistance = Infinity;
    /** Distance from screen centre — the request priority key. */
    screenDistance = Infinity;
    /** frameCore time the fade began. */
    fadeStartMs = 0;
    /** frameCore time this node was last selected — LRU tiebreak. */
    lastUsedMs = 0;
    constructor(init) {
      this.id = init.id;
      this.key = tileKey(init.id);
      this.bytes = init.bytes ?? 0;
    }
    get drawable() {
      return isDrawable(this.state);
    }
    get pinned() {
      return this.id.level <= CACHE.PINNED_BASE_LEVEL;
    }
    /** Transition, refusing anything that jumps the ready-gate. */
    transition(to, nowMs2 = 0) {
      if (!canTransition(this.state, to)) return false;
      this.state = to;
      if (to === NodeState.FADING) this.fadeStartMs = nowMs2;
      return true;
    }
    /** Invalidate: bump the epoch and abort in-flight work. Anything that
     *  lands after this is discarded by its own epoch check. */
    invalidate() {
      this.epoch++;
      this.controller?.abort();
      this.controller = null;
    }
    fade(nowMs2) {
      if (this.state === NodeState.RESIDENT) return 1;
      if (this.state !== NodeState.FADING) return 0;
      return fadeProgress(nowMs2 - this.fadeStartMs);
    }
  };
  function sortRequests(candidates) {
    return candidates.slice().sort((a, b) => {
      if (a.screenDistance !== b.screenDistance) return a.screenDistance - b.screenDistance;
      if (a.level !== b.level) return a.level - b.level;
      return a.key < b.key ? -1 : a.key > b.key ? 1 : 0;
    });
  }
  function retryDelayMs(attempt, rand = Math.random, baseMs = STREAM.RETRY_BASE_MS) {
    const exp = baseMs * Math.pow(2, Math.max(0, attempt));
    return exp * 0.5 * (1 + Math.max(0, Math.min(1, rand())));
  }
  function isLowPowerDevice(caps) {
    const mem = caps.deviceMemoryGB ?? 4;
    const maxTex = caps.maxTextureSize ?? 8192;
    const cores = caps.hardwareConcurrency ?? 8;
    if (mem < 4 || maxTex < 8192 || cores <= 4) return true;
    if (caps.renderer) {
      const tier = classifyDevice({
        renderer: caps.renderer,
        deviceMemoryGB: caps.deviceMemoryGB,
        cores: caps.hardwareConcurrency,
        devicePixelRatio: caps.devicePixelRatio ?? 1
      });
      if (tier.tier !== "full") return true;
    }
    return false;
  }
  function vramBudgetBytes(lowPower) {
    return (lowPower ? CACHE.VRAM_BUDGET_MB_MOBILE : CACHE.VRAM_BUDGET_MB_DESKTOP) * 1024 * 1024;
  }
  function evictionPlan(nodes, budgetBytes) {
    let total = 0;
    for (const n of nodes) if (n.resident) total += n.bytes;
    const plan = { evict: [], bytesBefore: total, bytesAfter: total, budgetBytes };
    if (total <= budgetBytes) return plan;
    const target = budgetBytes * CACHE.EVICT_TO_FRACTION;
    const candidates = nodes.filter((n) => n.resident && !n.pinned).sort((a, b) => b.cameraDistance - a.cameraDistance || a.lastUsedMs - b.lastUsedMs);
    for (const n of candidates) {
      if (total <= target) break;
      plan.evict.push(n.key);
      total -= n.bytes;
    }
    plan.bytesAfter = total;
    return plan;
  }
  function canUpload(st, maxPerFrame = STREAM.MAX_UPLOADS_PER_FRAME, budgetMs = STREAM.UPLOAD_BUDGET_MS) {
    return st.uploaded < maxPerFrame && st.elapsedMs < budgetMs;
  }
  function uncompressedTileBytes(tileSizePx = TILE.SIZE_PX) {
    return textureBytes(tileSizePx, tileSizePx, "rgba8", true);
  }
  var TileStreamer = class {
    nodes = /* @__PURE__ */ new Map();
    opts;
    bytesPerTile;
    budgetBytes;
    maxInflight;
    /** Decoded and waiting for a budgeted upload slot. */
    uploadQueue = [];
    inflight = 0;
    disposed = false;
    constructor(opts) {
      this.opts = opts;
      this.bytesPerTile = opts.source.bytesPerTile?.() ?? uncompressedTileBytes(TILE.SIZE_PX);
      this.budgetBytes = vramBudgetBytes(opts.lowPower ?? false);
      this.maxInflight = opts.maxInflight ?? STREAM.MAX_INFLIGHT;
    }
    get inflightCount() {
      return this.inflight;
    }
    get residentBytes() {
      let n = 0;
      this.nodes.forEach((node) => {
        if (node.drawable) n += node.bytes;
      });
      return n;
    }
    node(id) {
      return this.nodes.get(tileKey(id));
    }
    /**
     * The best DRAWABLE stand-in for `id`: the node itself if ready, else
     * the nearest ready ancestor plus the UV subset to sample it through.
     *
     * This is the ready-gate's public face. A layer asks for what it should
     * draw and gets back something that is always safe to draw — it is
     * structurally unable to render an unready tile.
     */
    drawableFor(id) {
      let cur = id;
      while (cur) {
        const n = this.nodes.get(tileKey(cur));
        if (n?.drawable) {
          const uv = uvSubsetIn(n.id, id);
          if (uv) return { node: n, uv };
        }
        cur = parentOf(cur);
      }
      return null;
    }
    /**
     * Declare what the camera wants this frame. Creates missing nodes,
     * refreshes LRU keys, and issues requests up to MAX_INFLIGHT in
     * priority order. Call from a STREAM-priority frame callback, AFTER sim
     * has advanced — so `wanted` is derived from the spring's TARGET, not
     * from where the camera happens to be (Law II.4).
     */
    select(input) {
      if (this.disposed) return;
      const now = this.opts.now();
      const candidates = [];
      for (const w of input.wanted) {
        const key = tileKey(w.id);
        let node = this.nodes.get(key);
        if (!node) {
          node = new TileNode({ id: w.id, bytes: this.bytesPerTile });
          this.nodes.set(key, node);
        }
        node.cameraDistance = w.cameraDistance;
        node.screenDistance = w.screenDistance;
        node.lastUsedMs = now;
        if (node.state === NodeState.PENDING || node.state === NodeState.FAILED) {
          candidates.push({ key, level: w.id.level, screenDistance: w.screenDistance });
        }
      }
      for (const c of sortRequests(candidates)) {
        if (this.inflight >= this.maxInflight) break;
        const node = this.nodes.get(c.key);
        if (node) void this.request(node);
      }
      this.publishMetrics();
    }
    async request(node) {
      if (node.state !== NodeState.PENDING && node.state !== NodeState.FAILED) return;
      if (node.state === NodeState.FAILED && !node.transition(NodeState.PENDING)) return;
      const epoch = node.epoch;
      const controller = new AbortController();
      node.controller = controller;
      node.transition(NodeState.REQUESTED);
      this.inflight++;
      const timeout = setTimeout(() => controller.abort(), STREAM.REQUEST_TIMEOUT_MS);
      try {
        const res = await this.opts.fetchImpl(this.opts.source.url(node.id), { signal: controller.signal });
        if (this.disposed || node.epoch !== epoch) return;
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const blob = await res.blob();
        if (this.disposed || node.epoch !== epoch) return;
        node.transition(NodeState.DECODING);
        const bitmap = await this.opts.decodeImpl(blob, controller.signal);
        if (this.disposed || node.epoch !== epoch) {
          bitmap.close();
          return;
        }
        this.uploadQueue.push({ node, bitmap, epoch });
      } catch (err) {
        if (this.disposed || node.epoch !== epoch) return;
        node.attempts++;
        if (node.attempts <= STREAM.MAX_RETRIES) {
          node.transition(NodeState.PENDING);
          const delay = retryDelayMs(node.attempts - 1, this.opts.rand);
          setTimeout(() => {
            if (!this.disposed && node.epoch === epoch && node.state === NodeState.PENDING) void this.request(node);
          }, delay);
        } else {
          node.transition(NodeState.FAILED);
          this.opts.onFailure?.(node.id, err);
          console.error(`[tileCore] ${this.opts.source.id} gave up on ${node.key} after ${node.attempts} attempts`, err);
        }
      } finally {
        clearTimeout(timeout);
        this.inflight--;
        if (node.controller === controller) node.controller = null;
      }
    }
    /**
     * Spend this frame's upload budget. Returns how many textures were
     * uploaded. Call from a STREAM-priority frame callback.
     */
    pumpUploads() {
      if (this.disposed) return 0;
      const start = this.opts.now();
      const st = { uploaded: 0, elapsedMs: 0 };
      while (this.uploadQueue.length && canUpload(st)) {
        const item = this.uploadQueue.shift();
        const { node, bitmap, epoch } = item;
        if (node.epoch !== epoch) {
          bitmap.close();
          continue;
        }
        try {
          node.payload = this.opts.sink.upload(node, bitmap);
          node.transition(NodeState.UPLOADED);
          node.transition(NodeState.FADING, this.opts.now());
          st.uploaded++;
          bump(METRIC.TILES_UPLOADED);
        } finally {
          bitmap.close();
        }
        st.elapsedMs = this.opts.now() - start;
      }
      this.advanceFades();
      this.enforceBudget();
      this.publishMetrics();
      return st.uploaded;
    }
    /** Promote finished crossfades to RESIDENT. */
    advanceFades() {
      const now = this.opts.now();
      this.nodes.forEach((node) => {
        if (node.state === NodeState.FADING && node.fade(now) >= 1) node.transition(NodeState.RESIDENT);
      });
    }
    enforceBudget() {
      const plan = evictionPlan(
        Array.from(this.nodes.values()).map((n) => ({
          key: n.key,
          bytes: n.bytes,
          pinned: n.pinned,
          cameraDistance: n.cameraDistance,
          lastUsedMs: n.lastUsedMs,
          resident: n.drawable
        })),
        this.budgetBytes
      );
      for (const key of plan.evict) this.evict(key);
    }
    /** Drop a node's GPU payload and reset it to PENDING. The epoch bump is
     *  what makes any in-flight work for it harmless. */
    evict(key) {
      const node = this.nodes.get(key);
      if (!node || node.pinned) return;
      node.invalidate();
      if (node.payload !== null) {
        this.opts.sink.release(node);
        node.payload = null;
      }
      node.state = NodeState.PENDING;
      node.attempts = 0;
      bump(METRIC.TILES_EVICTED);
    }
    /**
     * Merge a subtree: the children are gone, the parent covers their
     * footprint. Bumps every descendant's epoch so nothing in flight for
     * them can land on a node that no longer exists.
     */
    merge(parent) {
      Array.from(this.nodes.values()).forEach((node) => {
        if (isAncestorOf(parent, node.id)) {
          this.evict(node.key);
          this.nodes.delete(node.key);
          bump(METRIC.REQUESTS_ABORTED);
        }
      });
    }
    publishMetrics() {
      let resident = 0;
      let pending = 0;
      this.nodes.forEach((n) => {
        if (n.drawable) resident++;
        else if (n.state !== NodeState.FAILED) pending++;
      });
      setGauge(METRIC.TILES_RESIDENT, resident);
      setGauge(METRIC.TILES_PENDING, pending);
      setGauge(METRIC.IN_FLIGHT, this.inflight);
      setGauge(METRIC.VRAM_BYTES, this.residentBytes);
      setGauge(METRIC.TEXTURES, resident);
    }
    /** Law IV teardown. Aborts everything, releases every payload, closes
     *  every queued bitmap, and empties the table. */
    dispose() {
      this.disposed = true;
      for (const item of this.uploadQueue) item.bitmap.close();
      this.uploadQueue.length = 0;
      this.nodes.forEach((node) => {
        node.invalidate();
        if (node.payload !== null) {
          this.opts.sink.release(node);
          node.payload = null;
        }
      });
      this.nodes.clear();
      this.inflight = 0;
      setGauge(METRIC.TILES_RESIDENT, 0);
      setGauge(METRIC.TILES_PENDING, 0);
      setGauge(METRIC.IN_FLIGHT, 0);
      setGauge(METRIC.VRAM_BYTES, 0);
      setGauge(METRIC.TEXTURES, 0);
    }
  };

  // client/src/lib/celestial/moonRelief.ts
  var RELIEF = {
    /** a patch starts on this grid (5.625 degrees, the Trek level 5 tiles), so a drawn tile is inside it or outside. */
    LEVEL: 5,
    CELL_DEG: 5.625,
    SPAN_DEG: 11.25,
    PX: 1024,
    STEP_M: 1,
    BASE_M: -9200
  };
  var RELIEF_PATCHES = [
    [32, 10, "Apollo 15, Hadley Rille and the Apennines"],
    [36, 11, "Apollo 17, Taurus-Littrow"],
    [35, 15, "Apollo 11"],
    [34, 17, "Apollo 16, Descartes"],
    [27, 16, "Apollo 12 and 14"],
    [29, 23, "Tycho"],
    [27, 13, "Copernicus"],
    [22, 11, "Aristarchus"],
    [63, 23, "Chang'e 4, Von Karman"],
    [35, 17, "SLIM, Theophilus"],
    [23, 8, "Chang'e 5, Gruithuisen domes"],
    [26, 7, "Chang'e 3, Sinus Iridum"],
    [32, 6, "the Alps and Vallis Alpes"],
    [28, 25, "Clavius"],
    [14, 19, "Mare Orientale"],
    [54, 19, "Tsiolkovskiy"],
    [42, 12, "Blue Ghost, Mare Crisium"],
    [37, 27, "Chandrayaan-3"],
    [4, 22, "Chang'e 6, Apollo basin"],
    [31, 17, "Ptolemaeus and Alphonsus"],
    [21, 14, "Reiner Gamma"],
    [42, 19, "Petavius"],
    [22, 13, "Marius Hills"]
  ];
  function toHalf(v) {
    const s = v < 0 ? 32768 : 0;
    let a = Math.abs(v);
    if (a < 2 ** -24) return s;
    if (a >= 65504) return s | 31743;
    let e = Math.floor(Math.log2(a));
    if (e < -14) return s | Math.round(a * 2 ** 24);
    let m = Math.round((a / 2 ** e - 1) * 1024);
    if (m === 1024) {
      m = 0;
      e++;
    }
    return s | e + 15 << 10 | m;
  }
  var slopeByte = (g) => Math.round(127.5 + 127.5 * Math.sign(g) * Math.sqrt(Math.min(Math.abs(g), 1)));
  function reliefFromPixels(px, spec) {
    const { w, h, stepM, baseM, radiusM } = spec;
    const n = w * h;
    const grid = new Int16Array(n);
    let cur = new Float32Array(n);
    for (let i = 0; i < n; i++) cur[i] = grid[i] = (px[i * 4] * 256 + px[i * 4 + 1]) * stepM + baseM;
    let slope = null;
    if (spec.slopeFrom) {
      slope = new Uint8Array(n * 2);
      const { latTop, spanDeg } = spec.slopeFrom;
      const dS = spanDeg / h * Math.PI / 180 * radiusM;
      for (let y = 0; y < h; y++) {
        const dE = dS * Math.max(0.02, Math.cos((latTop - (y + 0.5) * spanDeg / h) * Math.PI / 180));
        const up = y > 0 ? -w : 0, down = y < h - 1 ? w : 0, spanY = (down - up) / w;
        for (let x = 0; x < w; x++) {
          const i = y * w + x, l = x > 0 ? -1 : 0, r = x < w - 1 ? 1 : 0;
          slope[i * 2] = slopeByte((grid[i + r] - grid[i + l]) / ((r - l) * dE));
          slope[i * 2 + 1] = slopeByte((grid[i + down] - grid[i + up]) / (spanY * dS));
        }
      }
    }
    const halves = /* @__PURE__ */ new Map();
    const pack = (a) => {
      const d = new Uint16Array(a.length);
      for (let i = 0; i < a.length; i++) {
        const m = Math.round(a[i]);
        let v = halves.get(m);
        if (v === void 0) halves.set(m, v = toHalf(m / radiusM));
        d[i] = v;
      }
      return d;
    };
    const levels = [{ w, h, d: pack(cur) }];
    for (let lw = w, lh = h; lw > 1 || lh > 1; ) {
      const nw = Math.max(1, lw >> 1), nh = Math.max(1, lh >> 1), next = new Float32Array(nw * nh);
      const sx = lw > 1 ? 1 : 0, sy = lh > 1 ? lw : 0;
      for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {
        const i = (lh > 1 ? y * 2 : y) * lw + (lw > 1 ? x * 2 : x);
        next[y * nw + x] = (cur[i] + cur[i + sx] + cur[i + sy] + cur[i + sx + sy]) / 4;
      }
      cur = next;
      lw = nw;
      lh = nh;
      levels.push({ w: lw, h: lh, d: pack(cur) });
    }
    return { grid, levels, slope, ...spec.ranges ? { ranges: heightRanges(grid, w, h) } : {} };
  }
  var RANGE_LEVEL = 8;
  var RANGE_PAD_M = 500;
  function heightRanges(grid, w, h) {
    let cw = 2 ** (RANGE_LEVEL + 1), ch = cw / 2;
    const step = w / cw, levels = [];
    let lo = new Int16Array(cw * ch), hi = new Int16Array(cw * ch);
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
      let a = 32767, b = -32768;
      for (let j = Math.max(0, y * step - 1); j < Math.min(h, (y + 1) * step + 1); j++) for (let i = x * step - 1; i < (x + 1) * step + 1; i++) {
        const v = grid[j * w + (i + w) % w];
        if (v < a) a = v;
        if (v > b) b = v;
      }
      lo[y * cw + x] = a;
      hi[y * cw + x] = b;
    }
    for (let z = RANGE_LEVEL; ; z--) {
      levels[z] = { w: cw, lo, hi };
      if (z === 0) return levels;
      const nw = cw / 2, nh = ch / 2, l = new Int16Array(nw * nh), g = new Int16Array(nw * nh);
      for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {
        const i = y * 2 * cw + x * 2;
        l[y * nw + x] = Math.min(lo[i], lo[i + 1], lo[i + cw], lo[i + cw + 1]);
        g[y * nw + x] = Math.max(hi[i], hi[i + 1], hi[i + cw], hi[i + cw + 1]);
      }
      lo = l;
      hi = g;
      cw = nw;
      ch = nh;
    }
  }
  function rangeOf(levels, t) {
    const up = Math.max(0, t.level - RANGE_LEVEL), c = levels[t.level - up], i = (t.y >> up) * c.w + (t.x >> up);
    return [c.lo[i] - RANGE_PAD_M, c.hi[i] + RANGE_PAD_M];
  }
  function packRows(px, w, y0, H, form, out) {
    if (form === "rgba") {
      out.set(px, y0 * w * 4);
      return;
    }
    const n = px.length / 4;
    if (form === "r") {
      for (let i = 0, o = y0 * w; i < n; i++) out[o + i] = px[i * 4];
      return;
    }
    const half = (H >> 1) * w;
    for (let i = 0, p = y0 * w; i < n; i++, p++) {
      if (p < half) out[p * 2] = px[i * 4];
      else out[(p - half) * 2 + 1] = px[i * 4];
    }
  }
  async function fetchPixels(url, form) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const bmp = await createImageBitmap(await res.blob(), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
    const w = bmp.width, H = bmp.height, rows = Math.min(256, H), h = form === "rg-stacked" ? H >> 1 : H;
    const data = new Uint8Array(w * h * (form === "r" ? 1 : form === "rgba" ? 4 : 2));
    let cv;
    if (typeof OffscreenCanvas !== "undefined") cv = new OffscreenCanvas(w, rows);
    else {
      cv = document.createElement("canvas");
      cv.width = w;
      cv.height = rows;
    }
    const ctx = cv.getContext("2d", { willReadFrequently: true });
    if (!ctx) throw new Error("no 2d context");
    for (let y = 0; y < H; y += rows) {
      const n = Math.min(rows, H - y);
      ctx.drawImage(bmp, 0, y, w, n, 0, 0, w, n);
      packRows(ctx.getImageData(0, 0, w, n).data, w, y, H, form, data);
    }
    bmp.close();
    return { w, h, data };
  }
  var RELIEF_LIST = RELIEF_PATCHES.map(([x, y]) => {
    const lonMin = -180 + x * RELIEF.CELL_DEG, latMax = 90 - y * RELIEF.CELL_DEG;
    const sx = 360 / RELIEF.SPAN_DEG, sy = 180 / RELIEF.SPAN_DEG;
    return { id: `${x}_${y}`, lonMin, latMax, sx, sy, ox: -(lonMin + 180) / 360 * sx, oy: -(90 - latMax) / 180 * sy };
  });
  function inReliefPatch(p, lonDeg, latDeg) {
    const x = ((lonDeg - p.lonMin) % 360 + 360) % 360 / RELIEF.SPAN_DEG, y = (p.latMax - latDeg) / RELIEF.SPAN_DEG;
    return x < 1 && y >= 0 && y < 1 ? { x, y } : null;
  }
  function tileInRelief(p, t) {
    if (t.level < RELIEF.LEVEL) return false;
    const d = 180 / 2 ** t.level;
    return inReliefPatch(p, -180 + (t.x + 0.5) * d, 90 - (t.y + 0.5) * d) !== null;
  }
  function wantedRelief(lonDeg, latDeg, altKm, max) {
    if (altKm > 1200) return [];
    const D = Math.PI / 180, R = 1737.4;
    const reach = Math.acos(R / (R + Math.max(0, altKm))) / D + 3;
    const out = [];
    for (const p of RELIEF_LIST) {
      const la = p.latMax - RELIEF.SPAN_DEG / 2, lo = p.lonMin + RELIEF.SPAN_DEG / 2;
      const c = Math.sin(la * D) * Math.sin(latDeg * D) + Math.cos(la * D) * Math.cos(latDeg * D) * Math.cos((lo - lonDeg) * D);
      const d = Math.acos(Math.max(-1, Math.min(1, c))) / D;
      if (d < Math.min(reach, 28) + RELIEF.SPAN_DEG * 0.6) out.push({ p, d });
    }
    return out.sort((a, b) => a.d - b.d).slice(0, max).map((o) => o.p);
  }
  function samplePatchM(grid, x, y, n = RELIEF.PX) {
    const fx = Math.max(0, Math.min(n - 1, x * n - 0.5)), fy = Math.max(0, Math.min(n - 1, y * n - 0.5));
    const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = Math.min(n - 1, x0 + 1), y1 = Math.min(n - 1, y0 + 1), a = fx - x0, b = fy - y0;
    return (grid[y0 * n + x0] * (1 - a) + grid[y0 * n + x1] * a) * (1 - b) + (grid[y1 * n + x0] * (1 - a) + grid[y1 * n + x1] * a) * b;
  }

  // client/src/lib/celestial/moonGlobe.ts
  var MOON_BASE = "/space/moon/";
  var FINE_UV = `uniform vec4 uHM;
vec2 fineUv(vec2 q){ vec2 p=q*uHM.xy+uHM.zw; p.x=mod(p.x+8.,uHM.x)-8.; return p; }`;
  var VERT = `#version 300 es
precision highp float; precision highp sampler2D;
layout(location=0) in vec3 aPos;            // x,y in -1..1 over the patch; z = 1 on the skirt
uniform vec3 uCam;                          // patch centre minus eye, in view axes (right, up, forward)
uniform mat3 uAxes;                         // patch (east, north, up) to view axes
uniform vec4 uPatch;                        // lon0, lat0, half angle, skirt depth
uniform vec4 uProj;                         // 2k/w, 2k/h, centre offsets
uniform vec2 uDepth; uniform float uRelief, uHLod;
uniform sampler2D uHeight, uHeightG, uWac;  // the elevation of this patch, the global one
${FINE_UV}
uniform float uHLodG, uFine;   // map position to uHeight's own; how far a fine patch has risen (0..1)
uniform vec2 uUnder;                        // the ground under the eye, lon/lat
out vec2 vD; out vec3 vN; out vec3 vPos; out float vDist; out float vExp; out float vLoc;
void main(){
  float dlon=aPos.x*uPatch.z, dlat=aPos.y*uPatch.z, lat=uPatch.y+dlat;
  float sh=sin(dlon*.5), sv=sin(dlat*.5), omc=2.*sh*sh;
  vec3 o=vec3(cos(lat)*sin(dlon), sin(dlat)+cos(lat)*sin(uPatch.y)*omc, -2.*sv*sv-cos(lat)*cos(uPatch.y)*omc);
  vec3 up=vec3(o.xy, o.z+1.);
  vec2 g=vec2((uPatch.x+dlon)*.15915494309+.5, .5-lat*.31830988618);
  float hgt=textureLod(uHeightG,g,uHLodG).r;
  if(uFine>0.) hgt=mix(hgt,textureLod(uHeight,fineUv(g),uHLod).r,uFine);
  hgt=hgt*uRelief - aPos.z*uPatch.w;
  vec3 p=o+up*hgt;
  vec3 c=uCam+uAxes*p;
  gl_Position=vec4(c.x*uProj.x+c.z*uProj.z, c.y*uProj.y+c.z*uProj.w, c.z*uDepth.x+uDepth.y, c.z);
  vD=vec2(dlon,dlat); vN=up; vPos=p; vDist=length(c);
  // the eye adapts: partly to the ground under it (one value for the frame), mostly to the surroundings of each point,
  // so a dark sea is not a black hole and the bright massifs beside it are not white paper
  float here=textureLod(uWac,vec2(uUnder.x*.15915494309+.5,.5-uUnder.y*.31830988618),7.).r;
  vLoc=max(textureLod(uWac,g,3.5).r,.03);
  vExp=clamp(.08/max(pow(here,.7)*pow(vLoc,1.7),.008),.22,1.7);
}`;
  var FRAG = `#version 300 es
precision highp float; precision highp sampler2D;
in vec2 vD; in vec3 vN; in vec3 vPos; in float vDist; in float vExp; in float vLoc;
uniform vec4 uPatch; uniform vec3 uSun, uEye, uEarth;   // directions in patch axes
uniform sampler2D uHeight, uSlope, uHeightG, uSlopeG, uWac, uColor, uTone, uA, uB;
${FINE_UV}
uniform float uFine, uMatch;   // uMatch: the level of uB that averages the ground one level-5 texel of uA covers
uniform vec4 uUvA, uUvB; uniform vec2 uGain, uHas;      // per layer: gain (0 = match), weight
uniform float uRelief, uMap, uReal, uSunlit, uPxRad;
uniform vec2 uNearFar;   // this patch reaches into the near look / the far look (0 or 1)
out vec4 frag;
const float RKM=1737.4;
vec2 guv(float lon,float lat){ return vec2(lon*.15915494309+.5, .5-lat*.31830988618); }
float dec(float v){ float s=(v-.5)*2.; return s*abs(s); }
// elevation at a map position: the fine patch where it reaches, the global grid beyond it
float hAt(vec2 q){
  vec2 p=fineUv(q);
  return uFine>=1. && p.x>0. && p.y>0. && p.x<1. && p.y<1. ? textureLod(uHeight,p,0.).r : textureLod(uHeightG,q,0.).r;
}
vec2 tileUv(vec4 m){ return m.xy+(vec2(vD.x,-vD.y)/(2.*uPatch.z)+.5)*m.z; }
void main(){
  float lon=uPatch.x+vD.x, lat=uPatch.y+vD.y; vec2 q=guv(lon,lat);
  vec3 N=normalize(vN), axis=vec3(0.,cos(uPatch.y),sin(uPatch.y));
  vec3 E=normalize(cross(axis,N)+vec3(1e-7,0.,0.)), Nn=cross(N,E);
  vec2 sl=vec2(.5);
  if(uFine<1.) sl=texture(uSlopeG,q).rg;
  if(uFine>0.) sl=mix(sl,texture(uSlope,fineUv(q)).rg,uFine);
  float dE=dec(sl.r)*uRelief, dS=dec(sl.g)*uRelief;
  vec3 n=normalize(N-E*dE+Nn*dS);

  // ONE TONE. Near: any imagery source times the tone map. Far: the colour map, which carries the least baked shadow
  // and so takes the real relief lighting best. Both share the same broad brightness by construction.
  // Every branch is on a per-patch uniform: a settled patch reads one image and the tone map, not seven textures.
  float nearW=uNearFar.x>0.?1.-smoothstep(.8,3.2,vDist*uPxRad*RKM):0.;
  vec3 alb=vec3(0.);
  if(uNearFar.x>0.){
    float g=.5; bool whole=uHas.x>=1.&&uGain.x>0.;      // the top image is opaque and carries its own tone
    if(!whole){ g=texture(uWac,q).r; if(uHas.y>0.) g=mix(g,texture(uB,tileUv(uUvB)).r*uGain.y,uHas.y); }
    if(uHas.x>0.){
      vec2 p=tileUv(uUvA); vec4 s=texture(uA,p);
      if(uGain.x>0.) g=mix(g,s.r*uGain.x,uHas.x);
      else {
        // a close-up strip: its broad brightness is taken from the picture under it, both averaged over the same
        // ground (the strip's own average leaves out its see-through part), and its edge melts into that picture
        vec4 m=textureLod(uA,p,5.);
        float under=uHas.y>0.?textureLod(uB,tileUv(uUvB),uMatch).r*uGain.y:textureLod(uWac,q,0.).r;
        g=mix(g,s.r*clamp(under/max(m.r/max(m.a,.02),.06),.3,3.),s.a*smoothstep(.45,.98,m.a)*uHas.x);
      }
    }
    // the mosaics are close to linear light: a sunlit massif reads 200 beside ground at 55. Shown as they are, every
    // peak is white paper, so what stands above its surroundings is eased down and keeps its own texture
    g=vLoc*pow(max(g,.004)/vLoc, g>vLoc?.48:.85);
    alb=g*texture(uTone,q).rgb*6.;
  }
  if(uNearFar.y>0.) alb=mix(texture(uColor,q).rgb,alb,nearW);
  alb=pow(clamp(alb,0.,1.3),vec3(2.2));
  alb=mix(vec3(dot(alb,vec3(.2126,.7152,.0722))),alb,.45);   // the colour map is stretched; the eye sees a greyer Moon

  vec3 V=normalize(uEye-vPos);
  // map light: from the west at 40 degrees, the side the WAC mosaic itself was mostly lit from, flat ground = 1
  vec3 Lm=normalize(-E*.77+N*.64);
  float mapL=mix(1.,clamp(dot(n,Lm)/.64,.3,1.5),mix(.5,.22,nearW));   // close up the pictures carry their own sunlight: lighting them twice bleached the peaks
  float light=mapL; vec3 amb=vec3(0.);
  if(uReal>0. && uMap<1.){
    // the Moon's own reflection law (lunar-Lambert): a full Moon is a flat bright disc, not a shaded ball
    float m0=dot(n,uSun), m1=max(dot(n,V),.02), flat0=dot(N,uSun);
    float c0=max(m0,0.);
    float refl=mix(c0, 2.*c0/(c0+m1), .55);
    refl*=smoothstep(-.02,.06,m0);
    // cast shadows from the elevation grid where the Sun is low: march toward it, dropping with the ground's curve
    if(flat0<.42 && flat0>-.12 && uRelief>.5){
      vec3 H=uSun-N*flat0; float hl=length(H); H/=max(hl,1e-4);
      float tanS=flat0/max(hl,1e-4), h0=hAt(q)*RKM+(uFine>=1.?.03:.25), lit=1.;
      vec2 st=vec2(dot(H,E)/max(cos(lat),.05), dot(H,Nn));
      float d=uFine>=1.?.7:3.;       // finer ground throws shorter shadows: start closer
      for(int i=0;i<9;i++){
        float a=d/RKM; float h=hAt(guv(lon+st.x*a,lat+st.y*a))*RKM;
        float ray=h0+d*tanS+d*d/(2.*RKM);
        lit=min(lit,(ray-h)/(d*.014)+.5); d*=1.66;
      }
      refl*=clamp(lit,0.,1.);
    }
    // night side: sunlight reflected by the Earth (near side only); in Earth's shadow, the red ring of its sunsets
    float es=.25+.75*smoothstep(-.1,.5,dot(N,uEarth));
    amb=vec3(.0092,.0102,.0122)*es*(.6+.4*max(dot(n,V),0.))+(1.-uSunlit)*vec3(.075,.017,.006);
    light=mix(refl*uSunlit*1.12, mapL, uMap); amb*=1.-uMap;
  }
  vec3 c=alb*light+amb*(.35+alb);
  c*=mix(1.,vExp,nearW*uMap);
  c=mix(c,.86-.5*exp(-(c-.36)/.5),step(.36,c));      // roll bright ray craters off instead of clipping them
  // the limb is feathered here: 4x multisampling doubled the frame time on a laptop chip to soften this one edge
  float rim=dot(N,V), a=uNearFar.y>0.?clamp(rim/max(fwidth(rim),1e-6)+.15,0.,1.):1.;
  frag=vec4(pow(max(c,0.),vec3(1./2.2))*a,a);
}`;
  function createMoonGlobe(deps) {
    const { gl } = deps;
    const base = deps.base ?? MOON_BASE;
    const lowPower = deps.lowPower ?? false;
    const abort = new AbortController();
    let disposed = false;
    const shader = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      return s;
    };
    const compiled = (p, ...shaders) => {
      if (gl.getProgramParameter(p, gl.LINK_STATUS)) return;
      throw new Error(`moon program: ${gl.getProgramInfoLog(p)} ${shaders.map((s) => gl.getShaderInfoLog(s)).join(" ")}`);
    };
    const prog = gl.createProgram();
    const vs = shader(gl.VERTEX_SHADER, VERT);
    const fs = shader(gl.FRAGMENT_SHADER, FRAG);
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    const parallel = gl.getExtension("KHR_parallel_shader_compile");
    const U = (n) => gl.getUniformLocation(prog, n);
    const locate = () => ({
      cam: U("uCam"),
      axes: U("uAxes"),
      patch: U("uPatch"),
      proj: U("uProj"),
      depth: U("uDepth"),
      relief: U("uRelief"),
      hlod: U("uHLod"),
      sun: U("uSun"),
      eye: U("uEye"),
      earth: U("uEarth"),
      uvA: U("uUvA"),
      uvB: U("uUvB"),
      gain: U("uGain"),
      has: U("uHas"),
      map: U("uMap"),
      real: U("uReal"),
      sunlit: U("uSunlit"),
      pxRad: U("uPxRad"),
      under: U("uUnder"),
      nearFar: U("uNearFar"),
      hm: U("uHM"),
      hlodG: U("uHLodG"),
      fine: U("uFine"),
      match: U("uMatch")
    });
    let u = null;
    let broken = false;
    function program() {
      if (u || broken) return u;
      if (parallel && !gl.getProgramParameter(prog, parallel.COMPLETION_STATUS_KHR)) return null;
      try {
        compiled(prog, vs, fs);
      } catch (err) {
        broken = true;
        failures++;
        console.error("[moonGlobe]", err);
        return null;
      }
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      gl.useProgram(prog);
      const units = { uHeight: 0, uSlope: 1, uWac: 2, uColor: 3, uTone: 4, uA: 5, uB: 6, uHeightG: 8, uSlopeG: 9 };
      for (const n of Object.keys(units)) gl.uniform1i(U(n), units[n]);
      return u = locate();
    }
    function awaitProgram() {
      if (disposed || broken) return;
      if (program()) {
        deps.onUpdate();
        return;
      }
      setTimeout(awaitProgram, 30);
    }
    const N = PATCH_SEGS + 1;
    const verts = [];
    const idx = [];
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) verts.push(i / PATCH_SEGS * 2 - 1, 1 - j / PATCH_SEGS * 2, 0);
    for (let j = 0; j < PATCH_SEGS; j++) for (let i = 0; i < PATCH_SEGS; i++) {
      const a = j * N + i;
      idx.push(a, a + N, a + 1, a + 1, a + N, a + N + 1);
    }
    const rim = [];
    for (let i = 0; i < PATCH_SEGS; i++) rim.push(i);
    for (let j = 0; j < PATCH_SEGS; j++) rim.push(j * N + PATCH_SEGS);
    for (let i = PATCH_SEGS; i > 0; i--) rim.push(PATCH_SEGS * N + i);
    for (let j = PATCH_SEGS; j > 0; j--) rim.push(j * N);
    const s0 = verts.length / 3;
    for (const r of rim) verts.push(verts[r * 3], verts[r * 3 + 1], 1);
    for (let i = 0; i < rim.length; i++) {
      const a = rim[i], b = rim[(i + 1) % rim.length], sa = s0 + i, sb = s0 + (i + 1) % rim.length;
      idx.push(a, b, sa, b, sb, sa);
    }
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const ibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(idx), gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    const aniso = gl.getExtension("EXT_texture_filter_anisotropic");
    const anisoMax = aniso ? Math.min(lowPower ? 2 : 4, gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)) : 0;
    const textures = /* @__PURE__ */ new Set();
    function makeTex(wrapS, upload, mips = true) {
      const t = gl.createTexture();
      textures.add(t);
      gl.activeTexture(gl.TEXTURE7);
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      upload();
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapS);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mips ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
      if (mips) finishMips(t);
      return t;
    }
    function finishMips(t) {
      gl.activeTexture(gl.TEXTURE7);
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.generateMipmap(gl.TEXTURE_2D);
      if (aniso && anisoMax > 1) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, anisoMax);
    }
    const flat = (v) => makeTex(gl.CLAMP_TO_EDGE, () => gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(v)), false);
    const none = flat([128, 128, 128, 255]);
    const tex = {
      height: makeTex(gl.CLAMP_TO_EDGE, () => gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, 1, 1, 0, gl.RED, gl.FLOAT, new Float32Array([0])), false),
      slope: none,
      wac: none,
      color: none,
      tone: none
    };
    let grid = null;
    let ranges = [];
    let colorReady = false;
    let reliefAt = 0;
    const RELIEF_MS = 500;
    let failures = 0;
    const SEND_MS = 4, SEND_BYTES = 4 << 20;
    let turnEnds = 0, spentMs = 0, spentBytes = 0;
    async function paced(bytes, send) {
      for (; ; ) {
        if (disposed) return;
        const t = deps.now();
        if (t >= turnEnds) {
          turnEnds = t + 16;
          spentMs = spentBytes = 0;
        }
        if (spentMs < SEND_MS && spentBytes < SEND_BYTES) {
          spentBytes += bytes;
          const _t = performance.now();
          send();
          const _d = performance.now() - _t;
          if (_d > 25) globalThis.__ev?.push(Math.round(_t) + " send " + Math.round(_d) + " " + bytes);
          spentMs += deps.now() - t;
          return;
        }
        await new Promise((r) => setTimeout(r, Math.max(1, turnEnds - t)));
      }
    }
    async function uploadMap(m) {
      const { w, h, data } = m, ch = data.length / (w * h);
      const [internal, format] = ch === 1 ? [gl.R8, gl.RED] : ch === 2 ? [gl.RG8, gl.RG] : [gl.RGBA8, gl.RGBA];
      const t = makeTex(gl.REPEAT, () => gl.texStorage2D(gl.TEXTURE_2D, Math.floor(Math.log2(Math.max(w, h))) + 1, internal, w, h), false);
      const rows = Math.max(1, Math.floor((1 << 20) / (w * ch)));
      for (let y = 0; y < h; y += rows) {
        const n = Math.min(rows, h - y);
        await paced(w * n * ch, () => {
          gl.activeTexture(gl.TEXTURE7);
          gl.bindTexture(gl.TEXTURE_2D, t);
          gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
          gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, y, w, n, format, gl.UNSIGNED_BYTE, data.subarray(y * w * ch, (y + n) * w * ch));
        });
      }
      await paced(SEND_BYTES, () => finishMips(t));
      return disposed ? null : t;
    }
    async function attempt(name, once) {
      for (let n = 0; ; n++) {
        try {
          await once();
          return;
        } catch (err) {
          if (disposed || abort.signal.aborted) return;
          if (n >= 2) {
            failures++;
            console.error(`[moonGlobe] ${name} did not load`, err);
            return;
          }
          await new Promise((r) => setTimeout(r, 500 * (n + 1)));
        }
      }
    }
    const load = (key, file, form) => attempt(file, async () => {
      const t = await uploadMap(await deps.loadMap(base + file, form, abort.signal));
      if (t) tex[key] = t;
    });
    async function uploadHeight(r, wrapS) {
      const { levels } = r;
      const t = makeTex(wrapS, () => gl.texStorage2D(gl.TEXTURE_2D, levels.length, gl.R16F, levels[0].w, levels[0].h), false);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      for (let i = 0; i < levels.length; i++) {
        const l = levels[i];
        for (let y = 0; y < l.h; y += 256) {
          const n = Math.min(256, l.h - y);
          await paced(l.w * n * 2, () => {
            gl.activeTexture(gl.TEXTURE7);
            gl.bindTexture(gl.TEXTURE_2D, t);
            gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
            gl.texSubImage2D(gl.TEXTURE_2D, i, 0, y, l.w, n, gl.RED, gl.HALF_FLOAT, l.d.subarray(y * l.w, (y + n) * l.w));
          });
        }
      }
      return disposed ? null : t;
    }
    const loadGlobalHeight = () => attempt("height_2k.webp", async () => {
      const { W, H, STEP_M, BASE_M } = HEIGHT;
      const r = await deps.loadRelief(`${base}height_2k.webp`, { ranges: true, w: W, h: H, stepM: STEP_M, baseM: BASE_M, radiusM: MOON_RADIUS_M }, abort.signal);
      const t = await uploadHeight(r, gl.REPEAT);
      if (t) {
        ranges = r.ranges ?? [];
        grid = r.grid;
        tex.height = t;
      }
    });
    const fine = /* @__PURE__ */ new Map();
    const FINE_MAX = lowPower ? 2 : 4;
    let fineLoading = false;
    const drop = (t) => {
      if (t) {
        gl.deleteTexture(t);
        textures.delete(t);
      }
    };
    async function loadFine(f) {
      fineLoading = true;
      try {
        const { PX, STEP_M, BASE_M, SPAN_DEG } = RELIEF;
        const r = await deps.loadRelief(
          `${base}relief/${f.p.id}.webp`,
          { w: PX, h: PX, stepM: STEP_M, baseM: BASE_M, radiusM: MOON_RADIUS_M, slopeFrom: { latTop: f.p.latMax, spanDeg: SPAN_DEG } },
          abort.signal
        );
        if (disposed || !r.slope) return;
        const height = await uploadHeight(r, gl.CLAMP_TO_EDGE);
        if (!height) return;
        const slope = makeTex(gl.CLAMP_TO_EDGE, () => gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG8, PX, PX, 0, gl.RG, gl.UNSIGNED_BYTE, r.slope));
        Object.assign(f, { height, slope, grid: r.grid, at: deps.now() });
      } catch (err) {
        if (!disposed) {
          f.retryAt = deps.now() + 6e4;
          console.warn(`[moonGlobe] fine relief ${f.p.id} did not load`, err);
        }
      } finally {
        fineLoading = false;
        if (!disposed) deps.onUpdate();
      }
    }
    function updateFine(v, t0) {
      if (!reliefAt) return [];
      const l = Math.hypot(v.eye.x, v.eye.y, v.eye.z) || 1;
      const lon = Math.atan2(v.eye.y, v.eye.x) * 180 / Math.PI, lat = Math.asin(v.eye.z / l) * 180 / Math.PI;
      const wanted = wantedRelief(lon, lat, (l - 1) * MOON_RADIUS_M / 1e3, FINE_MAX);
      const out = [];
      for (const p of wanted) {
        let f = fine.get(p.id);
        if (!f) fine.set(p.id, f = { p, grid: null, height: null, slope: null, at: 0, used: t0, retryAt: 0 });
        f.used = t0;
        if (f.height) out.push(f);
        else if (!fineLoading && t0 >= f.retryAt) void loadFine(f);
      }
      if (fine.size > FINE_MAX + 2) {
        const old = Array.from(fine.values()).filter((f) => f.used !== t0 && (f.height || f.retryAt)).sort((a, b) => a.used - b.used)[0];
        if (old) {
          drop(old.height);
          drop(old.slope);
          fine.delete(old.p.id);
        }
      }
      return out;
    }
    const risen = (f, t) => Math.min(1, (t - f.at) / RELIEF_MS);
    function heightAt(lon, lat, t) {
      if (!reliefAt) return 0;
      let m = sampleHeightM(grid, lon, lat);
      for (const f of Array.from(fine.values())) {
        if (!f.grid) continue;
        const at = inReliefPatch(f.p, lon, lat);
        if (!at) continue;
        const w = risen(f, t);
        m = m * (1 - w) + samplePatchM(f.grid, at.x, at.y) * w;
        break;
      }
      return m * Math.min(1, (t - reliefAt) / RELIEF_MS);
    }
    awaitProgram();
    void Promise.all([
      load("tone", "tone_1k.webp", "rgba"),
      load("wac", "wac_4k.webp", "r"),
      load("color", "color_4k.webp", "rgba")
    ]).then(() => {
      if (disposed || failures) return;
      colorReady = true;
      deps.onUpdate();
      void Promise.all([
        // east slopes above, south slopes below (one grey picture compresses best); the shader wants both in one read
        load("slope", "slope_4k.webp", "rg-stacked"),
        loadGlobalHeight()
      ]).then(() => {
        if (disposed || failures) return;
        reliefAt = deps.now();
        deps.onUpdate();
      });
    });
    const dead = /* @__PURE__ */ new Map();
    const streamer = new TileStreamer({
      source: { id: "moon", url: moonTileUrl, maxLevel: 15, bodyRadius: MOON_RADIUS_M, bytesPerTile: () => Math.round(256 * 256 * 2 * 1.34) },
      sink: {
        upload: (_node, bmp) => ({
          t: makeTex(gl.CLAMP_TO_EDGE, () => gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE_ALPHA, gl.LUMINANCE_ALPHA, gl.UNSIGNED_BYTE, bmp))
        }),
        release: (node) => {
          const p = node.payload;
          if (p) {
            gl.deleteTexture(p.t);
            textures.delete(p.t);
          }
        }
      },
      fetchImpl: deps.fetchTile,
      decodeImpl: async (blob, signal) => {
        const img = await deps.decodeTile(blob, signal);
        setTimeout(deps.onUpdate, 0);
        return img;
      },
      now: deps.now,
      lowPower,
      onFailure: (id) => {
        failures++;
        dead.set(tileKey(id), deps.now() + 6e4);
      }
    });
    let drawn = 0;
    let finest = 0;
    let frameMs = 0;
    const onScreen = /* @__PURE__ */ new Set();
    const isStrip = (id) => id.level > WHOLE_MOON_LEVEL;
    const ancestor = (id, level) => ({ level, x: id.x >> id.level - level, y: id.y >> id.level - level });
    function bind(unit2, t) {
      gl.activeTexture(gl.TEXTURE0 + unit2);
      gl.bindTexture(gl.TEXTURE_2D, t);
    }
    function render(v, light, scale = 1) {
      if (disposed || !colorReady || gl.isContextLost()) return false;
      const u2 = program();
      if (!u2) return false;
      const t0 = deps.now();
      globalThis.__mk?.("start");
      const patches = updateFine(v, t0);
      globalThis.__mk?.("fine");
      const tiles = selectTiles(v, { splitPx: lowPower ? 1.7 : SPLIT_TEXEL_PX, maxTiles: lowPower ? 150 : 260, groundM: groundRadii(v, t0) * MOON_RADIUS_M, range: reliefAt && ranges.length ? (t) => rangeOf(ranges, t) : void 0 });
      globalThis.__mk?.("select");
      const want = /* @__PURE__ */ new Map();
      const ask = (id, screen, dist) => {
        const key = tileKey(id);
        const until = dead.get(key);
        if (until !== void 0) {
          if (until > t0) return;
          dead.delete(key);
        }
        const had = want.get(key);
        if (!had) want.set(key, { id, screenDistance: screen, cameraDistance: dist });
        else if (screen < had.screenDistance) had.screenDistance = screen;
      };
      for (const t of tiles) {
        let id = t.id;
        while (id && id.level >= FIRST_TILE_LEVEL && !sourceForTile(id)) id = parentOf(id);
        if (!id || id.level < FIRST_TILE_LEVEL) continue;
        ask(id, t.screen, t.dist);
        const up = { level: id.level - 2, x: id.x >> 2, y: id.y >> 2 };
        if (up.level >= FIRST_TILE_LEVEL) ask(up, t.screen * 0.35, t.dist);
        if (isStrip(id)) ask(ancestor(id, WHOLE_MOON_LEVEL), t.screen * 0.2, t.dist);
      }
      globalThis.__mk?.("want");
      streamer.select({ wanted: Array.from(want.values()) });
      globalThis.__mk?.("sselect");
      streamer.pumpUploads();
      globalThis.__mk?.("pump");
      const W = Math.max(1, Math.round(gl.drawingBufferWidth * scale)), H = Math.max(1, Math.round(gl.drawingBufferHeight * scale));
      gl.viewport(0, 0, W, H);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
      gl.disable(gl.CULL_FACE);
      gl.useProgram(prog);
      gl.bindVertexArray(vao);
      bind(0, tex.height);
      bind(1, tex.slope);
      bind(8, tex.height);
      bind(9, tex.slope);
      bind(2, tex.wac);
      bind(3, tex.color);
      bind(4, tex.tone);
      const relief = reliefAt ? Math.min(1, (t0 - reliefAt) / RELIEF_MS) : 0;
      const eyeLen = Math.hypot(v.eye.x, v.eye.y, v.eye.z);
      const alt = Math.max(1e-7, eyeLen - 1 - groundRadii(v, t0));
      const near = Math.max(1e-7, alt * 0.1);
      const far = Math.sqrt(Math.max(0, eyeLen * eyeLen - 1)) + 0.12;
      gl.uniform4f(u2.proj, 2 * v.k / v.w, 2 * v.k / v.h, 2 * v.cx / v.w - 1, 1 - 2 * v.cy / v.h);
      gl.uniform2f(u2.depth, (far + near) / (far - near), -2 * far * near / (far - near));
      gl.uniform1f(u2.relief, relief);
      gl.uniform1f(u2.map, light.realistic ? light.mapLight : 1);
      gl.uniform1f(u2.real, light.realistic ? 1 : 0);
      gl.uniform1f(u2.sunlit, light.sunlit);
      gl.uniform1f(u2.pxRad, 1 / (v.k * v.dpr));
      gl.uniform2f(u2.under, Math.atan2(v.eye.y, v.eye.x), Math.asin(Math.max(-1, Math.min(1, v.eye.z / eyeLen))));
      const kmPx = MOON_RADIUS_M / 1e3 / (v.k * v.dpr);
      drawn = 0;
      finest = 0;
      onScreen.clear();
      let fading = relief > 0 && relief < 1;
      const ax = new Float32Array(9);
      const D = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
      const setLayer = (hit, unit2, uvLoc) => {
        if (!hit) {
          bind(unit2, none);
          return [1, 0];
        }
        bind(unit2, hit.node.payload.t);
        gl.uniform4f(uvLoc, hit.uv.offsetU, hit.uv.offsetV, hit.uv.scale, 0);
        hit.node.lastUsedMs = t0;
        const src = sourceForTile(hit.node.id);
        if (src) onScreen.add(src.id);
        if (hit.node.id.level > finest) finest = hit.node.id.level;
        const f = hit.node.fade(t0);
        if (hit.node.state === NodeState.FADING) fading = true;
        return [src ? src.gain : 1, f];
      };
      let bound;
      globalThis.__mk?.("setup");
      tiles.sort((a, b) => a.dist - b.dist);
      globalThis.__mk?.("sort");
      for (const t of tiles) {
        const f = t.frame;
        const rel = { x: f.c.x - v.eye.x, y: f.c.y - v.eye.y, z: f.c.z - v.eye.z };
        gl.uniform3f(u2.cam, D(rel, v.r), D(rel, v.u), D(rel, v.f));
        ax[0] = D(f.e, v.r);
        ax[1] = D(f.e, v.u);
        ax[2] = D(f.e, v.f);
        ax[3] = D(f.n, v.r);
        ax[4] = D(f.n, v.u);
        ax[5] = D(f.n, v.f);
        ax[6] = D(f.c, v.r);
        ax[7] = D(f.c, v.u);
        ax[8] = D(f.c, v.f);
        gl.uniformMatrix3fv(u2.axes, false, ax);
        gl.uniform4f(u2.patch, f.lon0, f.lat0, f.half, f.half * 0.04);
        const lod = (around) => Math.max(0, Math.log2(f.half * 2 * around / (PATCH_SEGS * 2 * Math.PI)));
        gl.uniform1f(u2.hlodG, lod(HEIGHT.W));
        const r = patches.find((q) => tileInRelief(q.p, t.id));
        if (r !== bound) {
          bind(0, r ? r.height : tex.height);
          bind(1, r ? r.slope : tex.slope);
          if (r) gl.uniform4f(u2.hm, r.p.sx, r.p.sy, r.p.ox, r.p.oy);
          bound = r;
        }
        const up = r ? risen(r, t0) : 0;
        if (r) gl.uniform1f(u2.hlod, lod(RELIEF.PX * 360 / RELIEF.SPAN_DEG));
        if (r && up < 1) fading = true;
        gl.uniform1f(u2.fine, up);
        gl.uniform3f(u2.sun, D(f.e, v.sun), D(f.n, v.sun), D(f.c, v.sun));
        gl.uniform3f(u2.eye, -D(rel, f.e), -D(rel, f.n), -D(rel, f.c));
        gl.uniform3f(u2.earth, f.e.x, f.n.x, f.c.x);
        gl.uniform2f(u2.nearFar, t.dist * kmPx < 3.2 ? 1 : 0, (t.dist + f.half * 3) * kmPx > 0.8 ? 1 : 0);
        const a = streamer.drawableFor(t.id);
        const strip = !!a && isStrip(a.node.id);
        const pa = a ? strip ? ancestor(a.node.id, WHOLE_MOON_LEVEL) : parentOf(a.node.id) : null;
        const under = pa ? streamer.drawableFor(pa) : null;
        const uvB = under ? uvSubsetIn(under.node.id, t.id) : null;
        const b = under && uvB ? { node: under.node, uv: uvB } : null;
        const [gA, wA] = setLayer(a, 5, u2.uvA);
        const [gB, wB] = setLayer(b, 6, u2.uvB);
        gl.uniform2f(u2.gain, gA, gB);
        const from = strip ? parentOf(a.node.id) : null, over = from ? streamer.drawableFor(from) : null;
        gl.uniform2f(u2.has, over && isStrip(over.node.id) ? 1 : wA, wB);
        if (strip) gl.uniform1f(u2.match, Math.max(0, 5 - (a.node.id.level - (under?.node.id.level ?? 0))));
        gl.drawElements(gl.TRIANGLES, idx.length, gl.UNSIGNED_SHORT, 0);
        drawn++;
      }
      globalThis.__mk?.("loop");
      gl.bindVertexArray(null);
      frameMs = deps.now() - t0;
      globalThis.__mk?.("end");
      return fading || fineLoading || streamer.inflightCount > 0;
    }
    function groundRadii(v, t) {
      const l = Math.hypot(v.eye.x, v.eye.y, v.eye.z) || 1;
      return heightAt(Math.atan2(v.eye.y, v.eye.x) * 180 / Math.PI, Math.asin(v.eye.z / l) * 180 / Math.PI, t) / MOON_RADIUS_M;
    }
    return {
      render,
      get ready() {
        return colorReady && u !== null && !disposed && !gl.isContextLost();
      },
      // rises with the drawn ground, so the camera and the labels never jump when it arrives
      heightM: (lon, lat) => heightAt(lon, lat, deps.now()),
      credit() {
        return `Moon: NASA LRO${onScreen.has("kaguya") ? ", JAXA Kaguya" : ""} \xB7 NASA Moon Trek, USGS`;
      },
      stats() {
        let resident = 0;
        streamer.nodes.forEach((n) => {
          if (n.drawable) resident++;
        });
        return { ready: colorReady, relief: reliefAt > 0, tilesDrawn: drawn, tilesResident: resident, tilesLoading: streamer.inflightCount, finestLevel: finest, frameMs, failures, fineRelief: Array.from(fine.values()).filter((f) => f.height).length };
      },
      dispose() {
        if (disposed) return;
        disposed = true;
        abort.abort();
        streamer.dispose();
        textures.forEach((t) => gl.deleteTexture(t));
        textures.clear();
        fine.clear();
        gl.deleteBuffer(vbo);
        gl.deleteBuffer(ibo);
        gl.deleteVertexArray(vao);
        gl.deleteProgram(prog);
        grid = null;
        dead.clear();
      }
    };
  }
  function mapLoader() {
    let worker = null;
    let seq = 0;
    const open = /* @__PURE__ */ new Map();
    const onPage = (job) => fetchPixels(job.url, "form" in job ? job.form : "rgba").then((m) => "form" in job ? m : reliefFromPixels(m.data, job.spec));
    const giveUp = () => {
      worker?.terminate();
      worker = null;
      for (const [id, j] of Array.from(open)) {
        open.delete(id);
        onPage(j.job).then(j.ok, j.no);
      }
    };
    try {
      worker = new Worker(new URL("./moonReliefWorker.ts", "https://voltradeai.com/w/x.js"), { type: "module" });
      worker.onmessage = (ev) => {
        const j = open.get(ev.data.id);
        if (!j) return;
        open.delete(ev.data.id);
        if (ev.data.data) j.ok(ev.data.data);
        else j.no(new Error(ev.data.error ?? "no answer"));
      };
      worker.onerror = giveUp;
    } catch (err) {
      console.debug("[moonGlobe] no worker, the maps are prepared on the page", err);
    }
    const run = (job, signal) => new Promise((done, no) => {
      const ok = done;
      if (signal.aborted) {
        no(new Error("aborted"));
        return;
      }
      if (!worker) {
        onPage(job).then(ok, no);
        return;
      }
      const id = ++seq;
      open.set(id, { job, ok, no });
      worker.postMessage({ id, ...job, url: new URL(job.url, location.href).href });
    });
    return {
      loadMap: (url, form, signal) => run({ url, form }, signal),
      loadRelief: (url, spec, signal) => run({ url, spec }, signal),
      close() {
        worker?.terminate();
        worker = null;
        open.clear();
      }
    };
  }
  function mountMoonGlobe(onUpdate) {
    const canvas = document.createElement("canvas");
    const gl = canvas.getContext("webgl2", { alpha: true, antialias: false, premultipliedAlpha: true, powerPreference: "high-performance" });
    if (!gl) return null;
    const opts = { premultiplyAlpha: "none", colorSpaceConversion: "none" };
    const nav = navigator;
    const maps = mapLoader();
    let globe;
    try {
      globe = createMoonGlobe({
        gl,
        lowPower: isLowPowerDevice({
          deviceMemoryGB: nav.deviceMemory,
          hardwareConcurrency: nav.hardwareConcurrency,
          maxTextureSize: gl.getParameter(gl.MAX_TEXTURE_SIZE),
          devicePixelRatio: surfacePixelRatio()
        }),
        loadMap: maps.loadMap,
        loadRelief: maps.loadRelief,
        fetchTile: (url, init) => fetch(url, { signal: init.signal, mode: "cors" }),
        decodeTile: (blob) => createImageBitmap(blob, opts),
        now: () => performance.now(),
        onUpdate
      });
    } catch (err) {
      maps.close();
      console.error("[moonGlobe] falling back to the CPU Moon", err);
      return null;
    }
    const dispose = globe.dispose.bind(globe);
    return Object.assign(globe, {
      canvas,
      dispose() {
        maps.close();
        dispose();
      },
      resize(w, h, dpr) {
        const W = Math.max(1, Math.round(w * dpr)), H = Math.max(1, Math.round(h * dpr));
        if (canvas.width !== W) canvas.width = W;
        if (canvas.height !== H) canvas.height = H;
      }
    });
  }

  // client/src/lib/celestial/surfaceNav.ts
  var D2R2 = Math.PI / 180;
  var MAX_TILT_DEG = 82;
  var TILT_FADE_LO_R = 0.35;
  var TILT_FADE_HI_R = 1.6;
  var FAR_DRAG_DEG_PER_PX = 0.25;
  var mul = (a, s) => ({ x: a.x * s, y: a.y * s, z: a.z * s });
  var add = (a, b) => ({ x: a.x + b.x, y: a.y + b.y, z: a.z + b.z });
  var dot4 = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
  var cross2 = (a, b) => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });
  var unit = (a) => mul(a, 1 / (Math.hypot(a.x, a.y, a.z) || 1));
  function tiltWeight(dist, R) {
    const t = Math.max(0, Math.min(1, ((dist - R) / R - TILT_FADE_LO_R) / (TILT_FADE_HI_R - TILT_FADE_LO_R)));
    return 1 - t * t * (3 - 2 * t);
  }
  function surfaceCamera(p, R, upRef) {
    let r0 = cross2(mul(p.n, -1), upRef);
    if (Math.hypot(r0.x, r0.y, r0.z) < 1e-6) r0 = cross2(mul(p.n, -1), Math.abs(upRef.x) < 0.9 ? { x: 1, y: 0, z: 0 } : { x: 0, y: 0, z: 1 });
    r0 = unit(r0);
    const u0 = unit(cross2(r0, mul(p.n, -1)));
    const w = tiltWeight(p.dist, R);
    const H = p.headingDeg * w * D2R2, T = p.tiltDeg * w * D2R2;
    const ahead = add(mul(u0, Math.cos(H)), mul(r0, Math.sin(H)));
    const r = add(mul(r0, Math.cos(H)), mul(u0, -Math.sin(H)));
    const back = add(mul(p.n, Math.cos(T)), mul(ahead, -Math.sin(T)));
    return {
      off: add(mul(p.n, R), mul(back, p.dist - R)),
      basis: { f: mul(back, -1), r, u: add(mul(ahead, Math.cos(T)), mul(p.n, Math.sin(T))) }
    };
  }
  function groundUnder(p, R, upRef, k, dx, dy) {
    const { off, basis } = surfaceCamera(p, R, upRef);
    const d = unit(add(add(mul(basis.r, dx / k), mul(basis.u, dy / k)), basis.f));
    const b = dot4(off, d), c = dot4(off, off) - R * R, disc = b * b - c;
    if (disc < 0) return null;
    const den = -b + Math.sqrt(disc);
    const t = den !== 0 ? c / den : -1;
    return t > 0 ? unit(add(off, mul(d, t))) : null;
  }
  function carry(v, from, to) {
    const ax = cross2(from, to), s = Math.hypot(ax.x, ax.y, ax.z), c = dot4(from, to);
    if (s < 1e-15) return v;
    const a = mul(ax, 1 / s);
    return unit(add(add(mul(v, c), mul(cross2(a, v), s)), mul(a, dot4(a, v) * (1 - c))));
  }
  function holdGround(p, R, upRef, k, dx, dy, g) {
    let q = p;
    for (let i = 0; i < 3; i++) {
      const now = groundUnder(q, R, upRef, k, dx, dy);
      if (!now) return i ? q : p;
      q = { ...q, n: carry(q.n, now, g) };
    }
    return q;
  }
  function dragDegPerPx(dist, R, k) {
    return Math.min(FAR_DRAG_DEG_PER_PX, Math.max(0, dist - R) / (Math.max(1, k) * R) / D2R2);
  }
  function dragToTurn(dx, dy, p, R, k, upRef) {
    const w = tiltWeight(p.dist, R), H = p.headingDeg * w * D2R2, T = p.tiltDeg * w * D2R2;
    const rate = dragDegPerPx(p.dist, R, k);
    const sy = dy / Math.max(0.3, Math.cos(T));
    const east = dx * Math.cos(H) - sy * Math.sin(H), north = dx * Math.sin(H) + sy * Math.cos(H);
    const sinPolar = Math.sqrt(Math.max(0, 1 - dot4(p.n, upRef) ** 2));
    const near = rate < FAR_DRAG_DEG_PER_PX;
    return { yaw: -east * rate / (near ? Math.max(0.12, sinPolar) : 1), pitch: -north * rate };
  }

  // client/src/lib/celestial/lunarMissions.ts
  var LROC_WAGNER = "https://lroc.im-ldi.com/images/938";
  var LUNAR_SITES = [
    // ── Apollo — crewed. Coordinates are the LRO-surveyed descent-stage
    //    positions (Wagner et al. 2017). The six ids are FROZEN STRINGS: they
    //    are the join key into lroc.ts APOLLO_NAC_SITES (the ~0.5 m/px NAC
    //    strips) and into the site card. Never renumber them.
    {
      id: "apollo11",
      mission: "Apollo 11",
      agency: "NASA",
      country: "USA",
      lat: 0.67416,
      lon: 23.47314,
      date_utc: "1969-07-20T20:17:40Z",
      outcome: "landed",
      kind: "crewed",
      near_side: true,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 0.3,
      region: "Mare Tranquillitatis (Tranquility Base)",
      source_url: LROC_WAGNER,
      note: "First crewed landing. The single EVA stayed within ~60 m of the LM Eagle.",
      crew: { surface: ["Neil Armstrong", "Buzz Aldrin"], cmp: "Michael Collins", evas: 1, eva_hours: 2.5, max_eva_km: 0.06, rover: false }
    },
    {
      id: "apollo12",
      mission: "Apollo 12",
      agency: "NASA",
      country: "USA",
      lat: -3.0128,
      lon: -23.4219,
      date_utc: "1969-11-19T06:54:35Z",
      outcome: "landed",
      kind: "crewed",
      near_side: true,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 2.2,
      region: "Oceanus Procellarum",
      source_url: LROC_WAGNER,
      note: "Precision landing ~155 m from Surveyor 3 \u2014 the crew walked to the robotic probe and returned parts of it to Earth.",
      crew: { surface: ["Pete Conrad", "Alan Bean"], cmp: "Richard Gordon", evas: 2, eva_hours: 7.75, max_eva_km: 0.41, rover: false }
    },
    {
      id: "apollo14",
      mission: "Apollo 14",
      agency: "NASA",
      country: "USA",
      lat: -3.64589,
      lon: -17.47194,
      date_utc: "1971-02-05T09:18:11Z",
      outcome: "landed",
      kind: "crewed",
      near_side: true,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 0.4,
      region: "Fra Mauro highlands",
      source_url: LROC_WAGNER,
      note: "Cone Crater trek with the pulled MET tool cart; the crew turned back ~30 m below the crater rim.",
      crew: { surface: ["Alan Shepard", "Edgar Mitchell"], cmp: "Stuart Roosa", evas: 2, eva_hours: 9.35, max_eva_km: 1.45, rover: false }
    },
    {
      id: "apollo15",
      mission: "Apollo 15",
      agency: "NASA",
      country: "USA",
      lat: 26.13239,
      lon: 3.6333,
      date_utc: "1971-07-30T22:16:29Z",
      outcome: "landed",
      kind: "crewed",
      near_side: true,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 1,
      region: "Hadley\u2013Apennine (Hadley Rille)",
      source_url: LROC_WAGNER,
      note: "First Lunar Roving Vehicle. LROC has mapped this traverse but has not released it as vector data, so no route line is drawn \u2014 only surveyed points.",
      crew: { surface: ["David Scott", "James Irwin"], cmp: "Alfred Worden", evas: 3, eva_hours: 18.55, max_eva_km: 5, rover: true },
      hardware: [{ label: "LRV final parking", lat: 26.13174, lon: 3.63803, uncertainty_m: 0.5 }]
    },
    {
      id: "apollo16",
      mission: "Apollo 16",
      agency: "NASA",
      country: "USA",
      lat: -8.9734,
      lon: 15.5011,
      date_utc: "1972-04-21T02:23:35Z",
      outcome: "landed",
      kind: "crewed",
      near_side: true,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 3,
      region: "Descartes highlands",
      source_url: LROC_WAGNER,
      note: "Only highlands landing. As with Apollo 15 the traverse is mapped but unreleased as data \u2014 surveyed points only, no drawn route.",
      crew: { surface: ["John Young", "Charles Duke"], cmp: "Ken Mattingly", evas: 3, eva_hours: 20.23, max_eva_km: 4.5, rover: true },
      hardware: [{ label: "LRV final parking", lat: -8.9729, lon: 15.5037, uncertainty_m: 3.7 }]
    },
    {
      id: "apollo17",
      mission: "Apollo 17",
      agency: "NASA",
      country: "USA",
      lat: 20.1911,
      lon: 30.7723,
      date_utc: "1972-12-11T19:54:57Z",
      outcome: "landed",
      kind: "crewed",
      near_side: true,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 3.5,
      region: "Taurus\u2013Littrow valley",
      source_url: LROC_WAGNER,
      note: "Last crewed landing; the only geologist on the Moon. Longest traverses \u2014 the rover reached 7.6 km from the LM.",
      crew: { surface: ["Eugene Cernan", "Harrison Schmitt"], cmp: "Ronald Evans", evas: 3, eva_hours: 22.06, max_eva_km: 7.6, rover: true }
    },
    // ── Soviet programme ───────────────────────────────────────────────────────
    {
      id: "luna2",
      mission: "Luna 2",
      agency: "OKB-1",
      country: "USSR",
      lat: 29.1,
      lon: 0,
      date_utc: "1959-09-13T21:02:24Z",
      outcome: "impact_intentional",
      kind: "impactor",
      near_side: true,
      coord_confidence: "estimated",
      uncertainty_deg: 1,
      region: "Palus Putredinis, near Autolycus/Archimedes",
      source_url: "https://nssdc.gsfc.nasa.gov/nmc/spacecraft/display.action?id=1959-014A",
      note: "First human-made object to reach another world. The impact crater has NEVER been located \u2014 this is the reported impact region (\xB1~1\xB0, roughly 30 km), not a found site."
    },
    {
      id: "luna9",
      mission: "Luna 9",
      agency: "Lavochkin",
      country: "USSR",
      lat: 7.08,
      lon: -64.37,
      date_utc: "1966-02-03T18:45:30Z",
      outcome: "landed",
      kind: "robotic_lander",
      near_side: true,
      coord_confidence: "catalogued",
      region: "Oceanus Procellarum, west of Reiner and Marius",
      source_url: "https://nssdc.gsfc.nasa.gov/nmc/spacecraft/display.action?id=1966-006A",
      note: "First soft landing on another world. The lander has not been confirmed in NAC imagery; two recent candidate identifications disagree with each other by kilometres, so the catalogued mission-era position is what we show."
    },
    {
      id: "luna13",
      mission: "Luna 13",
      agency: "Lavochkin",
      country: "USSR",
      lat: 18.87,
      lon: -62.05,
      date_utc: "1966-12-24T18:01:00Z",
      outcome: "landed",
      kind: "robotic_lander",
      near_side: true,
      coord_confidence: "catalogued",
      region: "Oceanus Procellarum, between Krafft and Seleucus",
      source_url: "https://nssdc.gsfc.nasa.gov/nmc/spacecraft/display.action?id=1966-116A",
      note: "Third soft landing; measured soil density with a penetrometer. Not included in the 2016 LROC coordinate release \u2014 position is tracking-derived."
    },
    {
      id: "luna16",
      mission: "Luna 16",
      agency: "Lavochkin",
      country: "USSR",
      lat: -0.5137,
      lon: 56.3638,
      date_utc: "1970-09-20T05:18:00Z",
      outcome: "landed",
      kind: "sample_return",
      near_side: true,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 3.7,
      region: "Mare Fecunditatis",
      source_url: LROC_WAGNER,
      note: "First robotic sample return \u2014 101 g brought back by an uncrewed craft."
    },
    {
      id: "luna17",
      mission: "Luna 17",
      agency: "Lavochkin",
      country: "USSR",
      lat: 38.23764,
      lon: -35.00163,
      date_utc: "1970-11-17T03:46:50Z",
      outcome: "landed",
      kind: "robotic_lander",
      near_side: true,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 0.5,
      region: "Mare Imbrium",
      source_url: LROC_WAGNER,
      note: "Delivered Lunokhod 1, the first rover on another world."
    },
    {
      id: "lunokhod1",
      mission: "Lunokhod 1",
      agency: "Lavochkin",
      country: "USSR",
      lat: 38.315,
      lon: -35.0081,
      date_utc: "1970-11-17T03:46:50Z",
      outcome: "landed",
      kind: "rover",
      rover_name: "Lunokhod 1",
      near_side: true,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 3.8,
      region: "Mare Imbrium",
      source_url: LROC_WAGNER,
      note: "Drove 10.54 km over 322 days. This marker is its FINAL PARKING SPOT (~2.9 km north of its lander), not the landing point. Its route was digitized from NAC imagery by MIIGAiK, but that archive is offline and unlicensed \u2014 so no route line is drawn.",
      hardware: [{ label: "Laser retroreflector", lat: 38.3151705, lon: -35.0079815, note: "position from laser ranging \u2014 uncertainty effectively zero" }]
    },
    {
      id: "luna20",
      mission: "Luna 20",
      agency: "Lavochkin",
      country: "USSR",
      lat: 3.7863,
      lon: 56.6242,
      date_utc: "1972-02-21T19:19:00Z",
      outcome: "landed",
      kind: "sample_return",
      near_side: true,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 4.3,
      region: "Apollonius highlands",
      source_url: LROC_WAGNER,
      note: "Returned 55 g of highland material."
    },
    {
      id: "luna21",
      mission: "Luna 21",
      agency: "Lavochkin",
      country: "USSR",
      lat: 25.9994,
      lon: 30.4076,
      date_utc: "1973-01-15T22:35:00Z",
      outcome: "landed",
      kind: "robotic_lander",
      near_side: true,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 13.4,
      region: "Le Monnier crater, Mare Serenitatis",
      source_url: LROC_WAGNER,
      note: "Delivered Lunokhod 2. Landing time is cited as 22:35 or 23:35 UTC in different sources."
    },
    {
      id: "lunokhod2",
      mission: "Lunokhod 2",
      agency: "Lavochkin",
      country: "USSR",
      lat: 25.8323,
      lon: 30.9222,
      date_utc: "1973-01-15T22:35:00Z",
      outcome: "landed",
      kind: "rover",
      rover_name: "Lunokhod 2",
      near_side: true,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 7.5,
      region: "Le Monnier crater, Mare Serenitatis",
      source_url: LROC_WAGNER,
      note: "The longest distance driven on another world until Opportunity \u2014 re-measured from NAC imagery at 39.16 km, more than the 37 km claimed in 1973. This marker is its FINAL PARKING SPOT (~19 km southeast of its lander). Route data is not obtainable or licensed, so no route line is drawn.",
      hardware: [{ label: "Laser retroreflector", lat: 25.8323185, lon: 30.9221468, note: "position from laser ranging \u2014 uncertainty effectively zero" }]
    },
    {
      id: "luna24",
      mission: "Luna 24",
      agency: "Lavochkin",
      country: "USSR",
      lat: 12.7142,
      lon: 62.2129,
      date_utc: "1976-08-18T06:36:00Z",
      outcome: "landed",
      kind: "sample_return",
      near_side: true,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 3.7,
      region: "Mare Crisium",
      source_url: LROC_WAGNER,
      note: "Final Soviet lunar mission and the last soft landing by anyone until 2013 \u2014 returned 170.1 g."
    },
    // ── Surveyor (US robotic precursors) ───────────────────────────────────────
    {
      id: "surveyor1",
      mission: "Surveyor 1",
      agency: "NASA",
      country: "USA",
      lat: -2.4745,
      lon: -43.3398,
      date_utc: "1966-06-02T06:17:36Z",
      outcome: "landed",
      kind: "robotic_lander",
      near_side: true,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 5.6,
      region: "Oceanus Procellarum",
      source_url: LROC_WAGNER,
      note: "First US soft landing, four months after Luna 9."
    },
    {
      id: "surveyor3",
      mission: "Surveyor 3",
      agency: "NASA",
      country: "USA",
      lat: -3.0162,
      lon: -23.418,
      date_utc: "1967-04-20T00:04:53Z",
      outcome: "landed",
      kind: "robotic_lander",
      near_side: true,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 2.6,
      region: "Oceanus Procellarum",
      source_url: LROC_WAGNER,
      note: "Bounced twice before settling (the time given is final touchdown). Apollo 12 landed ~155 m away and brought pieces of it home."
    },
    // ── China ─────────────────────────────────────────────────────────────────
    {
      id: "change3",
      mission: "Chang'e 3",
      agency: "CNSA",
      country: "China",
      lat: 44.1214,
      lon: -19.5116,
      date_utc: "2013-12-14T13:11:00Z",
      outcome: "landed",
      kind: "rover",
      rover_name: "Yutu",
      near_side: true,
      coord_confidence: "surveyed_lro",
      region: "Mare Imbrium, near Sinus Iridum",
      source_url: "https://lroc.im-ldi.com/images/637",
      note: "First soft landing since 1976. This is the LANDER's surveyed position; Yutu's final parked position is not precisely published, and its route (mapped in the literature) is not available as licensed data \u2014 so no rover line is drawn."
    },
    {
      id: "change4",
      mission: "Chang'e 4",
      agency: "CNSA",
      country: "China",
      lat: -45.457,
      lon: 177.589,
      date_utc: "2019-01-03T02:26:00Z",
      outcome: "landed",
      kind: "rover",
      rover_name: "Yutu-2",
      near_side: false,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 20,
      region: "Von K\xE1rm\xE1n crater, South Pole\u2013Aitken basin (FAR SIDE)",
      source_url: "https://lroc.im-ldi.com/images/1087",
      note: "First soft landing on the lunar FAR SIDE \u2014 only visible when the far side faces you. Yutu-2 is the longest-lived lunar rover; its 132 mapped waypoints exist only in paywalled figures, so no route line is drawn."
    },
    {
      id: "change5",
      mission: "Chang'e 5",
      agency: "CNSA",
      country: "China",
      lat: 43.0576,
      lon: -51.9161,
      date_utc: "2020-12-01T15:11:00Z",
      outcome: "landed",
      kind: "sample_return",
      near_side: true,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 20,
      region: "Oceanus Procellarum, near Mons R\xFCmker",
      source_url: "https://lroc.im-ldi.com/images/1172",
      note: "Returned 1,731 g \u2014 the first lunar samples brought to Earth since 1976."
    },
    {
      id: "change6",
      mission: "Chang'e 6",
      agency: "CNSA",
      country: "China",
      lat: -41.6385,
      lon: -153.9852,
      date_utc: "2024-06-01T22:23:00Z",
      outcome: "landed",
      kind: "sample_return",
      near_side: false,
      coord_confidence: "surveyed_lro",
      uncertainty_m: 30,
      region: "Apollo basin, South Pole\u2013Aitken basin (FAR SIDE)",
      source_url: "https://lroc.im-ldi.com/images/1374",
      note: "The first sample return from the lunar FAR SIDE \u2014 1,935.3 g. Only visible when the far side faces you."
    },
    // ── India / Russia / Japan ────────────────────────────────────────────────
    {
      id: "chandrayaan3",
      mission: "Chandrayaan-3 (Vikram)",
      agency: "ISRO",
      country: "India",
      lat: -69.3741,
      lon: 32.32,
      date_utc: "2023-08-23T12:33:00Z",
      outcome: "landed",
      kind: "rover",
      rover_name: "Pragyan",
      near_side: true,
      coord_confidence: "surveyed_lro",
      region: "High southern latitudes \u2014 Statio Shiv Shakti",
      source_url: "https://lroc.im-ldi.com/images/1314",
      note: "First landing in the high-southern-latitude region and India's first soft landing. Pragyan drove ~100 m; the route is not published as data."
    },
    {
      id: "luna25",
      mission: "Luna 25",
      agency: "Roscosmos",
      country: "Russia",
      lat: -57.865,
      lon: 61.36,
      date_utc: "2023-08-19T11:58:00Z",
      outcome: "crashed",
      kind: "robotic_lander",
      near_side: true,
      coord_confidence: "surveyed_lro",
      attribution_certain: false,
      region: "Pont\xE9coulant G crater region",
      source_url: "https://www.nasa.gov/missions/lro/nasas-lro-observes-crater-likely-from-luna-25-impact/",
      note: "Russia's first lunar attempt since 1976, lost on descent ~400 km from target. LRO found a new ~10 m crater that NASA says is LIKELY from this impact \u2014 the identification is probable, not proven."
    },
    {
      id: "slim",
      mission: "SLIM",
      agency: "JAXA",
      country: "Japan",
      lat: -13.316,
      lon: 25.251,
      date_utc: "2024-01-19T15:20:00Z",
      outcome: "landed",
      kind: "robotic_lander",
      near_side: true,
      coord_confidence: "surveyed_lro",
      region: "Shioli crater, near Mare Nectaris",
      source_url: "https://lroc.im-ldi.com/images/1358",
      note: '"Moon Sniper" \u2014 landed ~55 m from its target, the most precise lunar landing yet, but came to rest nose-down.'
    },
    {
      id: "hakutor1",
      mission: "Hakuto-R M1",
      agency: "ispace",
      country: "Japan",
      lat: 47.581,
      lon: 44.094,
      date_utc: "2023-04-25T16:40:00Z",
      outcome: "crashed",
      kind: "robotic_lander",
      near_side: true,
      coord_confidence: "surveyed_lro",
      region: "Atlas crater, Mare Frigoris",
      source_url: "https://www.nasa.gov/",
      note: "Ran out of propellant during descent after a misread altitude. Carried the UAE's Rashid rover and JAXA's SORA-Q \u2014 both lost. LRO imaged the debris field."
    },
    {
      id: "hakutor2",
      mission: "Hakuto-R M2 (Resilience)",
      agency: "ispace",
      country: "Japan",
      lat: 60.4445,
      lon: -4.588,
      date_utc: "2025-06-05T19:24:00Z",
      outcome: "crashed",
      kind: "robotic_lander",
      near_side: true,
      coord_confidence: "surveyed_lro",
      region: "Mare Frigoris",
      source_url: "https://lroc.im-ldi.com/images/1456",
      note: "Lost during descent when its laser rangefinder failed to slow the craft in time."
    },
    {
      id: "beresheet",
      mission: "Beresheet",
      agency: "SpaceIL / IAI",
      country: "Israel",
      lat: 32.5956,
      lon: 19.3496,
      date_utc: "2019-04-11T19:23:00Z",
      outcome: "crashed",
      kind: "robotic_lander",
      near_side: true,
      coord_confidence: "surveyed_lro",
      region: "Mare Serenitatis",
      source_url: "https://www.nasa.gov/",
      note: "The first privately funded lunar landing attempt; an engine shutdown during braking ended it. LRO imaged the impact smudge."
    },
    // ── US commercial (CLPS) ──────────────────────────────────────────────────
    {
      id: "im1",
      mission: "IM-1 (Odysseus)",
      agency: "Intuitive Machines / NASA CLPS",
      country: "USA",
      lat: -80.13,
      lon: 1.44,
      date_utc: "2024-02-22T23:24:00Z",
      outcome: "partial",
      kind: "robotic_lander",
      near_side: true,
      coord_confidence: "surveyed_lro",
      region: "Malapert A crater, south polar region",
      source_url: "https://www.nasa.gov/",
      note: "First US soft landing since Apollo 17 and the first by a private company \u2014 it touched down intact but caught a footpad and tipped over."
    },
    {
      id: "im2",
      mission: "IM-2 (Athena)",
      agency: "Intuitive Machines / NASA CLPS",
      country: "USA",
      lat: -84.7906,
      lon: 29.1957,
      date_utc: "2025-03-06T17:30:00Z",
      outcome: "partial",
      kind: "robotic_lander",
      near_side: true,
      coord_confidence: "surveyed_lro",
      region: "Mons Mouton, south polar region",
      source_url: "https://lroc.im-ldi.com/images/1408",
      note: "Reached the surface but came to rest on its side inside a ~20 m crater, ending the mission early."
    },
    {
      id: "blueghost1",
      mission: "Blue Ghost Mission 1",
      agency: "Firefly Aerospace / NASA CLPS",
      country: "USA",
      lat: 18.562,
      lon: 61.81,
      date_utc: "2025-03-02T08:34:00Z",
      outcome: "landed",
      kind: "robotic_lander",
      near_side: true,
      coord_confidence: "surveyed_lro",
      region: "Mare Crisium",
      source_url: "https://lroc.im-ldi.com/images/1400",
      note: "The first fully successful commercial soft landing \u2014 upright, stable, and operated a full lunar day."
    },
    // ── Deliberate impacts (science end-of-mission) ───────────────────────────
    {
      id: "lcross",
      mission: "LCROSS (Centaur impact)",
      agency: "NASA",
      country: "USA",
      lat: -84.6796,
      lon: -48.7093,
      date_utc: "2009-10-09T11:31:19Z",
      outcome: "impact_intentional",
      kind: "impactor",
      near_side: true,
      coord_confidence: "published_precise",
      uncertainty_m: 115,
      region: "Cabeus crater floor (permanently shadowed)",
      source_url: "https://arxiv.org/abs/1103.1687",
      note: "Deliberately crashed to loft a debris plume \u2014 the observation that confirmed water ice in a polar cold trap. It sits on a PERMANENTLY SHADOWED crater floor: sunlight never reaches it, so with realistic lighting on it stays dark even when facing you."
    },
    {
      id: "grail_a",
      mission: "GRAIL A (Ebb)",
      agency: "NASA",
      country: "USA",
      lat: 75.609,
      lon: -26.593,
      date_utc: "2012-12-17T22:28:00Z",
      outcome: "impact_intentional",
      kind: "impactor",
      near_side: true,
      coord_confidence: "surveyed_lro",
      region: "Unnamed massif near the north pole \u2014 Sally K. Ride Impact Site",
      source_url: "https://lroc.im-ldi.com/posts/596",
      note: "End-of-mission impact of the first GRAIL gravity-mapping twin."
    },
    {
      id: "grail_b",
      mission: "GRAIL B (Flow)",
      agency: "NASA",
      country: "USA",
      lat: 75.651,
      lon: -26.832,
      date_utc: "2012-12-17T22:29:00Z",
      outcome: "impact_intentional",
      kind: "impactor",
      near_side: true,
      coord_confidence: "surveyed_lro",
      region: "Unnamed massif near the north pole \u2014 Sally K. Ride Impact Site",
      source_url: "https://lroc.im-ldi.com/posts/596",
      note: "Impacted seconds after its twin; the exact separation in time is approximate."
    },
    {
      id: "ladee",
      mission: "LADEE",
      agency: "NASA",
      country: "USA",
      lat: 11.8494,
      lon: -93.2493,
      date_utc: "2014-04-18",
      date_is_day_only: true,
      outcome: "impact_intentional",
      kind: "impactor",
      near_side: false,
      coord_confidence: "surveyed_lro",
      region: "Eastern rim of Sundman V crater (FAR SIDE)",
      source_url: "https://lroc.im-ldi.com/images/822",
      note: "Dust/atmosphere orbiter, deorbited into the FAR SIDE. The impact time was never published (only that it fell between 04:30 and 05:22 UTC) \u2014 so we show the date alone rather than invent a timestamp."
    }
  ];
  var LUNAR_FAR_SIDE_SITES = LUNAR_SITES.filter((s) => !s.near_side);
  var LUNAR_SIDE_NOTE = `${LUNAR_SITES.length - LUNAR_FAR_SIDE_SITES.length} of ${LUNAR_SITES.length} sites are on the near side (Earth-facing); ${LUNAR_FAR_SIDE_SITES.map((s) => s.mission).join(", ")} ${LUNAR_FAR_SIDE_SITES.length === 1 ? "is" : "are"} on the FAR side and only appear when the far side faces the camera \u2014 use the fly-to chips to reach them`;
  var LUNAR_COVERAGE_NOTE = `${LUNAR_SITES.length} verified surface sites (1959\u20132025) \u2014 a checked subset, NOT a complete catalogue of everything that has reached the Moon (Ranger impacts, Surveyor 5\u20137, Luna 23 and others are not included). Every coordinate is a published value with its source on the card.`;

  // client/src/lib/celestial/lunarSymbols.ts
  var COUNTRY_COLOR = {
    USA: "#6fb2ff",
    USSR: "#ff6b6b",
    Russia: "#ff6b6b",
    China: "#ffd166",
    India: "#66d9a6",
    Japan: "#c39bff",
    Israel: "#7ec8e3"
  };
  var DEFAULT_SITE_COLOR = "#dfe8f5";
  function countryColor(country) {
    return COUNTRY_COLOR[country] ?? DEFAULT_SITE_COLOR;
  }
  var KIND_LABEL = {
    crewed: "Crewed landing",
    robotic_lander: "Robotic lander",
    rover: "Rover",
    sample_return: "Sample return",
    impactor: "Impact (deliberate)"
  };
  var GLYPH_HIT_R = 11;
  var isSolid = (o) => o === "landed" || o === "impact_intentional";
  function drawSiteGlyph(ctx, x, y, spec, scale = 1) {
    const c = countryColor(spec.country);
    const solid = isSolid(spec.outcome);
    const s = scale;
    ctx.save();
    ctx.setLineDash([]);
    ctx.strokeStyle = c;
    ctx.fillStyle = c;
    ctx.lineWidth = 1.4 * s;
    if (spec.coord_confidence === "catalogued" || spec.coord_confidence === "estimated") {
      ctx.save();
      ctx.setLineDash([2 * s, 2.5 * s]);
      ctx.lineWidth = 1 * s;
      ctx.strokeStyle = c;
      ctx.beginPath();
      ctx.arc(x, y, 7.5 * s, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
    switch (spec.kind) {
      case "crewed": {
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x, y - 11 * s);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(x, y - 11 * s);
        ctx.lineTo(x + 7 * s, y - 8.5 * s);
        ctx.lineTo(x, y - 6 * s);
        ctx.closePath();
        if (solid) ctx.fill();
        else ctx.stroke();
        break;
      }
      case "robotic_lander": {
        ctx.beginPath();
        ctx.moveTo(x - 4.5 * s, y - 5 * s);
        ctx.lineTo(x + 4.5 * s, y - 5 * s);
        ctx.lineTo(x + 3 * s, y - 9.5 * s);
        ctx.lineTo(x - 3 * s, y - 9.5 * s);
        ctx.closePath();
        if (solid) ctx.fill();
        else ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(x - 4 * s, y - 5 * s);
        ctx.lineTo(x - 6 * s, y);
        ctx.moveTo(x + 4 * s, y - 5 * s);
        ctx.lineTo(x + 6 * s, y);
        ctx.stroke();
        break;
      }
      case "rover": {
        ctx.beginPath();
        ctx.moveTo(x - 5 * s, y - 4 * s);
        ctx.lineTo(x + 5 * s, y - 4 * s);
        ctx.lineTo(x + 5 * s, y - 9 * s);
        ctx.lineTo(x - 5 * s, y - 9 * s);
        ctx.closePath();
        if (solid) ctx.fill();
        else ctx.stroke();
        ctx.beginPath();
        ctx.arc(x - 3.2 * s, y - 2.2 * s, 2 * s, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(x + 3.2 * s, y - 2.2 * s, 2 * s, 0, Math.PI * 2);
        ctx.stroke();
        break;
      }
      case "sample_return": {
        ctx.beginPath();
        ctx.moveTo(x - 4.5 * s, y - 4 * s);
        ctx.lineTo(x + 4.5 * s, y - 4 * s);
        ctx.lineTo(x + 3 * s, y - 8 * s);
        ctx.lineTo(x - 3 * s, y - 8 * s);
        ctx.closePath();
        if (solid) ctx.fill();
        else ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(x, y - 8 * s);
        ctx.lineTo(x, y - 15 * s);
        ctx.moveTo(x - 2.6 * s, y - 12.4 * s);
        ctx.lineTo(x, y - 15 * s);
        ctx.lineTo(x + 2.6 * s, y - 12.4 * s);
        ctx.stroke();
        break;
      }
      case "impactor": {
        ctx.beginPath();
        ctx.moveTo(x - 4.5 * s, y - 11 * s);
        ctx.lineTo(x, y - 5 * s);
        ctx.lineTo(x + 4.5 * s, y - 11 * s);
        ctx.stroke();
        ctx.beginPath();
        for (let i = 0; i < 6; i++) {
          const a = Math.PI * 2 * i / 6;
          ctx.moveTo(x, y);
          ctx.lineTo(x + Math.cos(a) * 4.2 * s, y + Math.sin(a) * 4.2 * s);
        }
        ctx.stroke();
        break;
      }
    }
    if (spec.outcome === "crashed") {
      ctx.beginPath();
      ctx.moveTo(x - 7 * s, y - 12 * s);
      ctx.lineTo(x + 7 * s, y - 1 * s);
      ctx.stroke();
    }
    if (spec.outcome === "partial") {
      ctx.beginPath();
      ctx.moveTo(x - 5 * s, y - 0.5 * s);
      ctx.lineTo(x + 1 * s, y - 0.5 * s);
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(x, y, 1.6 * s, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(255,255,255,0.95)";
    ctx.fill();
    ctx.restore();
  }
  var LEGEND_KINDS = Object.keys(KIND_LABEL).map((k) => ({ kind: k, label: KIND_LABEL[k] }));

  // client/src/lib/celestial/spaceFrame.ts
  function surfaceRelativeStep(d, R, g) {
    return R + Math.max(0, d - R) * g;
  }
  function skyLagOffsetPx(oldB, liveB, k) {
    const cl = (x) => Math.max(-1, Math.min(1, x));
    const fwd = Math.max(0.2, dot5(oldB.f, liveB.f));
    return {
      dx: k * cl(dot5(oldB.f, liveB.r)) / fwd,
      dy: -k * cl(dot5(oldB.f, liveB.u)) / fwd
    };
  }
  var DEG7 = Math.PI / 180;
  var RAD3 = 180 / Math.PI;
  var DEFAULT_FOV_DEG = 36.87;
  var MARKER_MAX_DISC_PX = 2;
  var MAP_FADE_HI_PX = 24;
  var MAP_FADE_LO_PX = 14;
  var FRAME_DISC_FRACTION = 0.68;
  var MIN_DISTANCE_RADII = 3.2;
  var MIN_ZOOM_RADII = 1.02;
  var ORBIT_INERTIA_DAMP = 0.9;
  var ORBIT_INERTIA_EPS_DEG = 0.015;
  var LOCK_POLAR_MIN = 0.12;
  var LOCK_POLAR_MAX = Math.PI / 2 + 0.42;
  var UNLOCK_POLAR_MIN = 0.05;
  var UNLOCK_POLAR_MAX = Math.PI - 0.05;
  function polarClampDots(locked) {
    return {
      dotHi: Math.cos(locked ? LOCK_POLAR_MIN : UNLOCK_POLAR_MIN),
      dotLo: Math.cos(locked ? LOCK_POLAR_MAX : UNLOCK_POLAR_MAX)
    };
  }
  var CAMERA_UP_ECL = { x: 0, y: 0, z: 1 };
  function seamRollBlendFactor(cssScale, exitArmed) {
    if (!exitArmed) return 1;
    if (!Number.isFinite(cssScale)) return 1;
    const t = Math.min(1, Math.max(0, (cssScale - 0.5) / 0.5));
    return 1 - t;
  }
  function orbitInertiaStep(velDeg, damp = ORBIT_INERTIA_DAMP, epsDeg = ORBIT_INERTIA_EPS_DEG) {
    if (!Number.isFinite(velDeg) || Math.abs(velDeg) < epsDeg) return { stepDeg: 0, velDeg: 0 };
    return { stepDeg: velDeg, velDeg: velDeg * damp };
  }
  var ZOOM_EASE_ALPHA = 0.34;
  var CURSOR_PULL_GAIN = 1;
  var PAN_MAX_OFFSET_RADII = 1.2;
  function screenRayDir(mx, my, k, cx, cy, basis) {
    const a = (mx - cx) / k;
    const b = (cy - my) / k;
    return v32(
      basis.f.x + a * basis.r.x + b * basis.u.x,
      basis.f.y + a * basis.r.y + b * basis.u.y,
      basis.f.z + a * basis.r.z + b * basis.u.z
    );
  }
  function raycastSphere(o, d, c, R) {
    const ox = o.x - c.x;
    const oy = o.y - c.y;
    const oz = o.z - c.z;
    const A = d.x * d.x + d.y * d.y + d.z * d.z;
    const B = 2 * (ox * d.x + oy * d.y + oz * d.z);
    const C = ox * ox + oy * oy + oz * oz - R * R;
    const disc = B * B - 4 * A * C;
    if (disc < 0) return null;
    const sq = Math.sqrt(disc);
    let t = (-B - sq) / (2 * A);
    if (t <= 0) t = (-B + sq) / (2 * A);
    if (t <= 0) return null;
    return v32(o.x + t * d.x, o.y + t * d.y, o.z + t * d.z);
  }
  function clampOffset(off, maxMag) {
    const m = len3(off);
    if (m <= maxMag || m === 0) return off;
    const s = maxMag / m;
    return v32(off.x * s, off.y * s, off.z * s);
  }
  function cursorPullOffset(off, target, alpha, maxMag) {
    const a = alpha < 0 ? 0 : alpha > 1 ? 1 : alpha;
    return clampOffset(
      v32(
        off.x + (target.x - off.x) * a,
        off.y + (target.y - off.y) * a,
        off.z + (target.z - off.z) * a
      ),
      maxMag
    );
  }
  function panOffset(off, dxPx, dyPx, basis, metersPerPx, maxMag) {
    const kr = -dxPx * metersPerPx;
    const ku = dyPx * metersPerPx;
    return clampOffset(
      v32(
        off.x + kr * basis.r.x + ku * basis.u.x,
        off.y + kr * basis.r.y + ku * basis.u.y,
        off.z + kr * basis.r.z + ku * basis.u.z
      ),
      maxMag
    );
  }
  function smoothZoomStep(cur, target, alpha, snapFrac = 4e-3) {
    if (!(cur > 0) || !(target > 0)) return target;
    if (Math.abs(Math.log(target / cur)) < snapFrac) return target;
    return Math.exp(Math.log(cur) + (Math.log(target) - Math.log(cur)) * alpha);
  }
  var ARRIVAL_LOOKBACK_OFFSET_DEG = 15;
  var MAX_CAMERA_DISTANCE_M = 7e12;
  var LABEL_COLLIDE_PX = 14;
  var LABEL_BOX_W_PX = 130;
  var SPRITE_MAX_SHADE_RADIUS = 180;
  var TEXTURE_MAX_SHADE_RADIUS = 224;
  var FAST_SHADE_RADIUS = 112;
  var UPGRADE_CHUNK_PX = 45e3;
  var MOON_PATCH_ACTIVATE_RADII = 3.5;
  var MOON_GPU_MIN_DISC_PX = 24;
  var MOON_SCALE_MIN = 0.55;
  var NEAR_POLE_DOT = Math.cos(0.01);
  var SITE_ARRIVAL_ALT_M = 95e3;
  var SITE_ARRIVAL_TILT_DEG = 48;
  var MOON_PATCH_FAST_LONG_PX = 116;
  var MOON_PATCH_FULL_LONG_PX = 1100;
  var MOON_PATCH_MOTION_KEEP_COS = Math.cos(40 * Math.PI / 180);
  var MOON_PATCH_CHUNK_PX = 6e3;
  var MOON_PATCH_SETTLE_MS = 150;
  var MOON_PATCH_MOVING_LONG_PX = 480;
  var MOON_PATCH_MOVING_MS = 240;
  var MOON_PATCH_COVER_MARGIN = 2.8;
  var MOON_PATCH_MIN_HALFSPAN_DEG = 2;
  function wacCoverHalfSpanDeg(wantedHalfSpanDeg, pxPerSurfDeg, scheme, minZ, maxPx = MOON_MOSAIC_MAX_PX) {
    const fit = fitHalfSpanDeg(pxPerSurfDeg, scheme, minZ, maxPx);
    return Math.max(MOON_PATCH_MIN_HALFSPAN_DEG, Math.min(wantedHalfSpanDeg, fit));
  }
  var LABEL_DOT_MAX_DISC_PX = 9;
  var SUN_GLOW_SCALE = 7;
  var RING_SHADOW_STRENGTH = 0.32;
  var GRID_AU = Object.freeze([0.5, 1, 2, 5, 10, 20, 40]);
  var TRAIL_ARC_DEG = 60;
  var MILKY_WAY_EASE_MS = 270;
  var v32 = (x, y, z) => ({ x, y, z });
  var sub2 = (a, b) => v32(a.x - b.x, a.y - b.y, a.z - b.z);
  var add2 = (a, b) => v32(a.x + b.x, a.y + b.y, a.z + b.z);
  var scale3 = (a, s) => v32(a.x * s, a.y * s, a.z * s);
  var dot5 = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
  var cross3 = (a, b) => v32(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
  var len3 = (a) => Math.hypot(a.x, a.y, a.z);
  var norm32 = (a) => {
    const l = len3(a) || 1;
    return v32(a.x / l, a.y / l, a.z / l);
  };
  function perspectiveScalePx(fovDeg, viewportHPx) {
    return viewportHPx / 2 / Math.tan(fovDeg / 2 * DEG7);
  }
  function bodyDiscPx(radiusM, distM, k) {
    if (!(distM > radiusM)) return Number.POSITIVE_INFINITY;
    return 2 * k * Math.tan(Math.asin(radiusM / distM));
  }
  function distanceForDiscPx(radiusM, discPx, k) {
    const theta = Math.atan(discPx / (2 * k));
    return radiusM / Math.sin(Math.max(1e-12, theta));
  }
  function mapGlobeDiscPx(zoom, centerLatDeg) {
    const worldSize = 512 * Math.pow(2, zoom);
    return worldSize / Math.PI / Math.cos(centerLatDeg * DEG7);
  }
  function mapAnchorOpacity(discPx) {
    if (discPx >= MAP_FADE_HI_PX) return 1;
    if (discPx <= MAP_FADE_LO_PX) return 0;
    const t = (discPx - MAP_FADE_LO_PX) / (MAP_FADE_HI_PX - MAP_FADE_LO_PX);
    return t * t * (3 - 2 * t);
  }
  function occludedByNearerDisc(target, bodies) {
    for (const b of bodies) {
      if (b.id !== void 0 && b.id === target.id) continue;
      if (!(b.layoutDistM < target.layoutDistM)) continue;
      const r = b.discPx / 2 - 2;
      if (r < 2) continue;
      if (Math.hypot(target.x - b.x, target.y - b.y) < r) return true;
    }
    return false;
  }
  function anchorSightlineBlocked(camPos, anchorPos, nearer) {
    const d = sub2(anchorPos, camPos);
    const distToAnchor = Math.hypot(d.x, d.y, d.z);
    if (!(distToAnchor > 0)) return false;
    for (const b of nearer) {
      const hit = raycastSphere(camPos, d, b.pos, b.radiusM);
      if (!hit) continue;
      if (Math.hypot(hit.x - camPos.x, hit.y - camPos.y, hit.z - camPos.z) < distToAnchor) return true;
    }
    return false;
  }
  function markerNeeded(discPx) {
    return discPx < MARKER_MAX_DISC_PX;
  }
  function apparentLitFraction(toSun, toCam) {
    return (1 + dot5(toSun, toCam)) / 2;
  }
  function obliquityDeg2(dateMs) {
    const d = (dateMs - Date.UTC(1999, 11, 31)) / 864e5;
    return 23.4393 - 3563e-10 * d;
  }
  function eclFromEq(veq, dateMs) {
    const e = obliquityDeg2(dateMs) * DEG7;
    return v32(
      veq.x,
      Math.cos(e) * veq.y + Math.sin(e) * veq.z,
      -Math.sin(e) * veq.y + Math.cos(e) * veq.z
    );
  }
  function eqFromEcl(vecl, dateMs) {
    const e = obliquityDeg2(dateMs) * DEG7;
    return v32(
      vecl.x,
      Math.cos(e) * vecl.y - Math.sin(e) * vecl.z,
      Math.sin(e) * vecl.y + Math.cos(e) * vecl.z
    );
  }
  function earthAxisEcl(dateMs) {
    return eclFromEq(v32(0, 0, 1), dateMs);
  }
  function entryCameraDir(latDeg, lonDeg, dateMs) {
    const raDeg = gmstDeg(dateMs) + lonDeg;
    const dec = latDeg * DEG7;
    const ra = raDeg * DEG7;
    const veq = v32(Math.cos(dec) * Math.cos(ra), Math.cos(dec) * Math.sin(ra), Math.sin(dec));
    return eclFromEq(veq, dateMs);
  }
  function subCameraLatLon(dirEcl, dateMs) {
    const veq = eqFromEcl(norm32(dirEcl), dateMs);
    const latDeg = Math.asin(Math.max(-1, Math.min(1, veq.z))) * RAD3;
    let lonDeg = Math.atan2(veq.y, veq.x) * RAD3 - gmstDeg(dateMs);
    lonDeg = (lonDeg % 360 + 360) % 360;
    if (lonDeg > 180) lonDeg -= 360;
    return { latDeg, lonDeg };
  }
  function slerpUnit(a, b, t) {
    const s = t < 0 ? 0 : t > 1 ? 1 : t;
    const d = Math.max(-1, Math.min(1, dot5(a, b)));
    if (d > 0.999999) return norm32(v32(a.x + (b.x - a.x) * s, a.y + (b.y - a.y) * s, a.z + (b.z - a.z) * s));
    if (d < -0.999999) {
      const helper = Math.abs(a.z) < 0.9 ? v32(0, 0, 1) : v32(1, 0, 0);
      const mid = norm32(cross3(a, helper));
      return s < 0.5 ? slerpUnit(a, mid, s * 2) : slerpUnit(mid, b, s * 2 - 1);
    }
    const ang = Math.acos(d);
    const sa = Math.sin((1 - s) * ang) / Math.sin(ang);
    const sb = Math.sin(s * ang) / Math.sin(ang);
    return norm32(v32(a.x * sa + b.x * sb, a.y * sa + b.y * sb, a.z * sa + b.z * sb));
  }
  function rotateAbout(vec, axis, angleDeg) {
    const a = angleDeg * DEG7;
    const c = Math.cos(a);
    const s = Math.sin(a);
    const k = norm32(axis);
    return add2(
      add2(scale3(vec, c), scale3(cross3(k, vec), s)),
      scale3(k, dot5(k, vec) * (1 - c))
    );
  }
  function easeInOutCubic(t) {
    const s = t < 0 ? 0 : t > 1 ? 1 : t;
    return s < 0.5 ? 4 * s * s * s : 1 - Math.pow(-2 * s + 2, 3) / 2;
  }
  function expLerp(a, b, t) {
    return Math.exp(Math.log(a) + (Math.log(b) - Math.log(a)) * t);
  }
  function flyDurationMs(distRatio, swingDeg) {
    const r = Math.abs(Math.log10(Math.max(1e-9, distRatio)));
    const ms = 900 + 260 * r + 9 * swingDeg;
    return Math.max(1100, Math.min(3200, ms));
  }
  function camBasis(dir, upRef) {
    const f = scale3(dir, -1);
    let r = cross3(f, upRef);
    if (len3(r) < 1e-6) r = cross3(f, Math.abs(upRef.x) < 0.9 ? v32(1, 0, 0) : v32(0, 0, 1));
    r = norm32(r);
    const u = norm32(cross3(r, f));
    return { f, r, u };
  }
  function northRollDeg(basis, axis) {
    return Math.atan2(dot5(axis, basis.r), dot5(axis, basis.u)) * RAD3;
  }
  function seamExitArmed(flying, exitOnArrival, focusIsAnchor) {
    return flying ? exitOnArrival : focusIsAnchor;
  }
  function projectPoint(world, camPos, basis, k, cxPx, cyPx) {
    const rel = sub2(world, camPos);
    const depth = dot5(rel, basis.f);
    if (depth <= 0) return { x: Number.NaN, y: Number.NaN, depth };
    return {
      x: cxPx + k * dot5(rel, basis.r) / depth,
      y: cyPx - k * dot5(rel, basis.u) / depth,
      depth
    };
  }
  function layoutLabelStacks(anchors, boxW = LABEL_BOX_W_PX) {
    const offsets = new Array(anchors.length).fill(0);
    for (let i = 0; i < anchors.length; i++) {
      let y = anchors[i].y;
      let moved = true;
      while (moved) {
        moved = false;
        for (let j = 0; j < i; j++) {
          const yj = anchors[j].y + offsets[j];
          if (Math.abs(anchors[i].x - anchors[j].x) < boxW && Math.abs(y - yj) < LABEL_COLLIDE_PX) {
            const ny = yj + LABEL_COLLIDE_PX;
            if (ny > y) {
              y = ny;
              moved = true;
            }
          }
        }
      }
      offsets[i] = y - anchors[i].y;
    }
    return offsets;
  }
  function fmtSpaceDistance(meters) {
    if (meters < 0.01 * AU_M) return fmtKm(meters / 1e3, 0);
    const au = meters / AU_M;
    return `${au.toFixed(au >= 10 ? 1 : au >= 1 ? 2 : 3)} AU`;
  }
  function reanchorPose(camPos, focusPos, minDistM) {
    const rel = sub2(camPos, focusPos);
    return { dir: norm32(rel), dist: Math.max(len3(rel), minDistM) };
  }
  var SCALE_BAR_MAX_W_PX = 100;
  var SCALE_BAR_AU_SWITCH_M = 0.01 * AU_M;
  var M_PER_MI = 1609.344;
  function niceScaleFloor(target) {
    if (!(target > 0) || !Number.isFinite(target)) return 1;
    const exp = Math.floor(Math.log10(target));
    const base = Math.pow(10, exp);
    for (const m of [5, 3, 2, 1]) if (m * base <= target) return m * base;
    return base;
  }
  function spaceScaleBar(metersPerPx, system = getUnits(), maxWidthPx = SCALE_BAR_MAX_W_PX) {
    const mpp = Math.max(1e-9, metersPerPx);
    const maxM = mpp * maxWidthPx;
    let unitM;
    let suffix;
    if (maxM >= SCALE_BAR_AU_SWITCH_M) {
      unitM = AU_M;
      suffix = " AU";
    } else if (system === "imperial") {
      unitM = M_PER_MI;
      suffix = " mi";
    } else {
      unitM = 1e3;
      suffix = " km";
    }
    const nice = niceScaleFloor(maxM / unitM);
    const label = nice >= 1e3 ? `${nice.toLocaleString("en-US")}${suffix}` : `${Number(nice.toFixed(3))}${suffix}`;
    return { widthPx: nice * unitM / mpp, label };
  }
  var BODY_COLOR = {
    sun: "#ffd76e",
    mercury: "#b5a9a0",
    venus: "#e6d5a8",
    earth: "#5b8fd9",
    moon: "#c9c9c9",
    mars: "#d97b5b",
    jupiter: "#d9b08c",
    saturn: "#e0cba8",
    uranus: "#9fd4d9",
    neptune: "#6e8fd9"
  };
  var NAMES2 = {
    sun: "Sun",
    mercury: "Mercury",
    venus: "Venus",
    earth: "Earth",
    moon: "Moon",
    mars: "Mars",
    jupiter: "Jupiter",
    saturn: "Saturn",
    uranus: "Uranus",
    neptune: "Neptune"
  };
  var PLANET_ORBIT_PERIOD_DAYS = {
    mercury: 87.969,
    venus: 224.701,
    earth: 365.256,
    moon: 27.3217,
    mars: 686.98,
    jupiter: 4332.589,
    saturn: 10759.22,
    uranus: 30685.4,
    neptune: 60189
  };
  function defaultBodyRegistry() {
    let memo = null;
    const at = (timeMs) => {
      if (!memo || memo.t !== timeMs) {
        const pos = {};
        for (const b of solarSystemState(timeMs)) {
          pos[b.id] = v32(b.helioAu.x * AU_M, b.helioAu.y * AU_M, b.helioAu.z * AU_M);
        }
        memo = { t: timeMs, pos };
      }
      return memo.pos;
    };
    const core = BODY_ORDER.map((id) => ({
      id,
      name: NAMES2[id],
      radiusKm: BODY_RADIUS_M[id] / 1e3,
      ephemeris: (timeMs) => at(timeMs)[id],
      color: BODY_COLOR[id],
      emissive: id === "sun" ? true : void 0,
      mapAnchor: id === "earth" ? "maplibre" : null,
      parentId: id === "moon" ? "earth" : null,
      orbitPeriodDays: id === "sun" ? null : PLANET_ORBIT_PERIOD_DAYS[id]
    }));
    const moons = MOON_IDS.map((id) => ({
      id,
      name: MOON_NAME[id],
      radiusKm: MOONS[id].radiusKm,
      ephemeris: (timeMs) => {
        const p = at(timeMs)[MOONS[id].parent];
        const o = moonLocalOffsetEclM(id, timeMs);
        return v32(p.x + o.x, p.y + o.y, p.z + o.z);
      },
      color: MOON_COLOR[id],
      mapAnchor: null,
      parentId: MOONS[id].parent,
      orbitPeriodDays: moonOrbitPeriodDays(id)
    }));
    return [...core, ...moons];
  }
  function fmtDayLength(id) {
    if (!hasRotationModel(id)) return "\u2014";
    const p = rotationPeriodDays(id);
    const retro = rotationRateDegPerDay(id) < 0 ? " \xB7 retrograde" : "";
    return (p < 2 ? `${(p * 24).toFixed(1)} h` : `${p.toFixed(1)} days`) + retro;
  }
  function fmtOrbitPeriod(days) {
    if (days < 2) return `${(days * 24).toFixed(1)} h`;
    const yr = days / 365.25;
    if (yr < 1) return `${days < 100 ? days.toFixed(1) : String(Math.round(days))} days`;
    return yr < 20 ? `${yr.toFixed(1)} years` : `${Math.round(yr)} years`;
  }
  function bodyCardInfo(id, timeMs) {
    const isPlanet = BODY_ORDER.includes(id);
    const isCurated = MOON_IDS.includes(id);
    if (!isPlanet && !isCurated) return null;
    const name = isPlanet ? NAMES2[id] : MOON_NAME[id];
    const helio = new Map(solarSystemState(timeMs).map((b) => [b.id, b.helioAu]));
    let typeLabel;
    let distRow;
    let orbitRow;
    let radiusKm;
    if (id === "sun") {
      typeLabel = "STAR";
      distRow = "\u2014";
      orbitRow = "\u2014";
      radiusKm = BODY_RADIUS_M.sun / 1e3;
    } else if (id === "moon") {
      typeLabel = "MOON \xB7 orbits Earth";
      const e = helio.get("earth");
      const m = helio.get("moon");
      const dM = Math.hypot(m.x - e.x, m.y - e.y, m.z - e.z) * AU_M;
      distRow = `${fmtKm(dM / 1e3, 0)} from Earth`;
      orbitRow = `${fmtOrbitPeriod(PLANET_ORBIT_PERIOD_DAYS.moon)} \xB7 around Earth`;
      radiusKm = BODY_RADIUS_M.moon / 1e3;
    } else if (isCurated) {
      const el = MOONS[id];
      const parentName = NAMES2[el.parent];
      typeLabel = `MOON \xB7 orbits ${parentName}`;
      const o = moonLocalOffsetEclM(id, timeMs);
      distRow = `${fmtKm(Math.hypot(o.x, o.y, o.z) / 1e3, 0)} from ${parentName}`;
      orbitRow = `${fmtOrbitPeriod(moonOrbitPeriodDays(id))} \xB7 around ${parentName}`;
      radiusKm = el.radiusKm;
    } else {
      typeLabel = "PLANET";
      const p = helio.get(id);
      distRow = `${fmtSpaceDistance(Math.hypot(p.x, p.y, p.z) * AU_M)} from Sun`;
      orbitRow = fmtOrbitPeriod(PLANET_ORBIT_PERIOD_DAYS[id]);
      radiusKm = BODY_RADIUS_M[id] / 1e3;
    }
    const tilt = hasRotationModel(id) ? `${spinObliquityDeg(axisEclOfDate(id, timeMs), rotationRateDegPerDay(id)).toFixed(1)}\xB0 to ecliptic` : "\u2014";
    return {
      id,
      name,
      typeLabel,
      rows: [
        { label: "day length", value: fmtDayLength(id) },
        { label: "orbit period", value: orbitRow },
        { label: "distance", value: distRow },
        { label: "radius", value: fmtKm(radiusKm, 0) },
        { label: "axial tilt", value: tilt }
      ]
    };
  }
  function mountSpaceFrame(container, opts) {
    const fovDeg = opts.fovDeg ?? DEFAULT_FOV_DEG;
    let timeMs = opts.timeMs ?? Date.now();
    let disposed = false;
    let exited = false;
    const canvas = document.createElement("canvas");
    canvas.className = "vt-space-frame";
    canvas.style.position = "absolute";
    canvas.style.inset = "0";
    canvas.style.width = "100%";
    canvas.style.height = "100%";
    canvas.style.pointerEvents = "none";
    container.insertBefore(canvas, container.firstChild);
    const ctx = canvas.getContext("2d");
    const defs = opts.bodies && opts.bodies.length ? opts.bodies : defaultBodyRegistry();
    const defById = new Map(defs.map((d) => [d.id, d]));
    const sunDef = defs.find((d) => d.emissive) ?? defs[0];
    const anchorDef = defs.find((d) => d.mapAnchor === "maplibre") ?? defs[0];
    const radiusM = (id) => (defById.get(id)?.radiusKm ?? 1) * 1e3;
    let scaleSt = clampScaleState(opts.scale ?? getCelestialScale());
    const trueMemo = { t: Number.NaN, pos: {} };
    const positionsNow = (t) => {
      if (trueMemo.t !== t) {
        for (const d of defs) trueMemo.pos[d.id] = d.ephemeris(t);
        trueMemo.t = t;
      }
      return trueMemo.pos;
    };
    const scaleInput = defs.map((d) => ({
      id: d.id,
      parentId: d.parentId ?? null,
      pos: { x: 0, y: 0, z: 0 }
    }));
    const layoutMemo = { t: Number.NaN, c: Number.NaN, pos: {} };
    for (const d of defs) layoutMemo.pos[d.id] = { x: 0, y: 0, z: 0 };
    const layoutNow = (t) => {
      if (layoutMemo.t !== t || layoutMemo.c !== scaleSt.c) {
        const truePos = positionsNow(t);
        for (const si of scaleInput) si.pos = truePos[si.id];
        applyDistanceCompression(scaleInput, scaleSt.c, layoutMemo.pos);
        layoutMemo.t = t;
        layoutMemo.c = scaleSt.c;
      }
      return layoutMemo.pos;
    };
    const discPxOf = (id, layoutDistM, k) => renderedDiscPx(
      bodyDiscPx(radiusM(id), layoutDistM, k),
      scaleSt.s,
      (defById.get(id)?.radiusKm ?? SIZE_REL_EARTH_KM) / SIZE_REL_EARTH_KM,
      defById.get(id)?.mapAnchor === "maplibre",
      !!defById.get(id)?.emissive,
      // the Moon rides Earth (the anchor): render it TRUE like Earth so the
      // Earth/Moon size ratio stays real AND the far sprite matches the close
      // true-geometry sphere (no cap-pinned "stuck then snap" zoom).
      defById.get(id)?.parentId === anchorDef.id
    );
    let orbitsOn2 = opts.orbitPaths ?? getOrbitPathsPref();
    let apolloSitesOn = opts.apolloSites ?? getApolloSitesPref();
    const orbitCache = /* @__PURE__ */ new Map();
    const orbitTotal = defs.filter((d) => d.orbitPeriodDays).length;
    let orbitJob = null;
    function nextOrbitBody() {
      for (const d of defs) {
        if (!d.orbitPeriodDays) continue;
        const e = orbitCache.get(d.id);
        if (!e || orbitPolylineStale(e.line.sampledAtMs, timeMs)) return d;
      }
      return null;
    }
    function scheduleOrbitSampling() {
      if (orbitJob || disposed || !orbitsOn2 && !trailsOn || !nextOrbitBody()) return;
      orbitJob = setTimeout(() => {
        orbitJob = null;
        if (disposed || !orbitsOn2 && !trailsOn) return;
        const def = nextOrbitBody();
        if (!def) return;
        const parentId = def.parentId ?? null;
        const parentDef = parentId ? defById.get(parentId) : null;
        const line = sampleOrbitPolyline(
          def.id,
          parentId,
          def.ephemeris,
          parentDef ? parentDef.ephemeris : null,
          timeMs,
          def.orbitPeriodDays,
          parentId ? ORBIT_SAMPLES_MOON : ORBIT_SAMPLES_PLANET
        );
        orbitCache.set(def.id, { line, layout: null, layoutC: Number.NaN });
        kick();
        scheduleOrbitSampling();
      }, 0);
    }
    function pathStroke(hex, alpha) {
      return `rgba(${parseInt(hex.slice(1, 3), 16)},${parseInt(hex.slice(3, 5), 16)},${parseInt(hex.slice(5, 7), 16)},${alpha})`;
    }
    function drawOrbitPaths(c2d, pos, camPos, basis, k, cx, cy) {
      c2d.lineWidth = 1;
      for (const def of defs) {
        const entry = orbitCache.get(def.id);
        if (!entry) continue;
        const parentId = entry.line.parentId;
        let px = 0;
        let py = 0;
        let pz = 0;
        let verts;
        if (parentId) {
          const pp = pos[parentId];
          if (!pp) continue;
          const pdx = pp.x - camPos.x;
          const pdy = pp.y - camPos.y;
          const pdz = pp.z - camPos.z;
          const pDist = Math.hypot(pdx, pdy, pdz);
          if (pDist > 0 && entry.line.maxRadiusM / pDist * k < 2) continue;
          px = pp.x;
          py = pp.y;
          pz = pp.z;
          verts = entry.line.pts;
        } else {
          if (entry.layoutC !== scaleSt.c) {
            entry.layout = layoutOrbitPolyline(entry.line.pts, scaleSt.c, entry.layout ?? void 0);
            entry.layoutC = scaleSt.c;
          }
          verts = entry.layout;
        }
        c2d.strokeStyle = pathStroke(def.color, 0.3);
        c2d.beginPath();
        let open = false;
        const n = verts.length / 3;
        for (let i = 0; i <= n; i++) {
          const j = i % n * 3;
          const wx = px + verts[j] - camPos.x;
          const wy = py + verts[j + 1] - camPos.y;
          const wz = pz + verts[j + 2] - camPos.z;
          const depth = wx * basis.f.x + wy * basis.f.y + wz * basis.f.z;
          if (depth <= 0) {
            open = false;
            continue;
          }
          const sx = cx + k * (wx * basis.r.x + wy * basis.r.y + wz * basis.r.z) / depth;
          const sy = cy - k * (wx * basis.u.x + wy * basis.u.y + wz * basis.u.z) / depth;
          if (!open) {
            c2d.moveTo(sx, sy);
            open = true;
          } else {
            c2d.lineTo(sx, sy);
          }
        }
        c2d.stroke();
      }
    }
    function projTo(wx, wy, wz, camPos, basis, k, cx, cy) {
      const rx = wx - camPos.x;
      const ry = wy - camPos.y;
      const rz = wz - camPos.z;
      const depth = rx * basis.f.x + ry * basis.f.y + rz * basis.f.z;
      if (depth <= 0) return null;
      return {
        x: cx + k * (rx * basis.r.x + ry * basis.r.y + rz * basis.r.z) / depth,
        y: cy - k * (rx * basis.u.x + ry * basis.u.y + rz * basis.u.z) / depth,
        depth
      };
    }
    function drawMilkyWay(w, h, basis) {
      if (!ctx || milkyShown <= 3e-3) return;
      const tex = texman.getMilkyWay();
      if (!tex) return;
      const skyW = Math.min(900, Math.max(240, Math.round(w / 1.6)));
      const skyH = Math.max(150, Math.round(skyW * h / w));
      if (!skyRays || skyRays.w !== skyW || skyRays.h !== skyH) {
        skyRays = { w: skyW, h: skyH, rays: buildSkyRays(skyW, skyH, fovDeg) };
        skyReadyKey = "";
        skyWorkKey = "";
      }
      if (!galBasis) galBasis = galacticBasisEcl(timeMs);
      const key = `${skyW}x${skyH}|${q2(basis.f.x)},${q2(basis.f.y)},${q2(basis.f.z)}|${q2(basis.u.x)},${q2(basis.u.y)},${q2(basis.u.z)}`;
      if (!skyCanvas || skyCanvas.width !== skyW || skyCanvas.height !== skyH) {
        skyCanvas = document.createElement("canvas");
        skyCanvas.width = skyW;
        skyCanvas.height = skyH;
        skyReadyKey = "";
        skyWorkKey = "";
      }
      if (skyReadyKey !== key) {
        if (skyWorkKey !== key) {
          skyWorkKey = key;
          skyWorkRow = 0;
          skyWorkBasis = { f: { ...basis.f }, r: { ...basis.r }, u: { ...basis.u } };
          if (!skyWork || skyWork.length !== skyW * skyH * 4) skyWork = new Uint8ClampedArray(skyW * skyH * 4);
        }
        const t0 = performance.now();
        const BUDGET_MS = 8;
        const bandRows = Math.max(4, Math.floor(24e3 / skyW));
        while (skyWorkRow < skyH && performance.now() - t0 < BUDGET_MS) {
          const end = Math.min(skyH, skyWorkRow + bandRows);
          renderSkyToBuffer(skyRays.rays, skyW, skyH, basis.f, basis.r, basis.u, galBasis, tex, skyWork, true, 1.12, skyWorkRow, end);
          skyWorkRow = end;
        }
        skyMsLast = performance.now() - t0;
        if (skyWorkRow >= skyH) {
          const scc = skyCanvas.getContext("2d");
          scc.putImageData(new ImageData(new Uint8ClampedArray(skyWork), skyW, skyH), 0, 0);
          skyReadyKey = key;
          skyReadyBasis = skyWorkBasis;
          skyWorkKey = "";
          skyRenderPending = false;
        } else {
          skyRenderPending = true;
        }
      }
      if (skyReadyKey && skyCanvas) {
        let dx = 0, dy = 0;
        if (skyReadyBasis) {
          const kFocal = h / 2 / Math.tan(fovDeg * DEG7 / 2);
          ({ dx, dy } = skyLagOffsetPx(skyReadyBasis, basis, kFocal));
        }
        ctx.save();
        ctx.translate(w / 2 + dx, h / 2 + dy);
        ctx.globalAlpha = milkyShown;
        ctx.drawImage(skyCanvas, -w / 2, -h / 2, w, h);
        ctx.globalCompositeOperation = "lighter";
        ctx.globalAlpha = milkyShown * 0.55;
        ctx.drawImage(skyCanvas, -w / 2, -h / 2, w, h);
        ctx.restore();
      }
    }
    function ensureStars() {
      if (starLoadStarted || disposed) return;
      starLoadStarted = true;
      void loadStarCatalog(void 0, starAbort.signal).then((cat) => {
        if (disposed || !cat) return;
        starCat = cat;
        const n = cat.count;
        starSizeArr = new Float32Array(n);
        starAlphaArr = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          starSizeArr[i] = starSizePx(cat.mag[i]);
          starAlphaArr[i] = starIntensity(cat.mag[i]);
        }
        computeStarEcl(timeMs);
        kick();
      });
    }
    function computeStarEcl(t) {
      if (!starCat) return;
      const n = starCat.count;
      if (!starEclDir || starEclDir.length !== n * 3) starEclDir = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        const e = eqToEclDir(
          { x: starCat.dirEq[i * 3], y: starCat.dirEq[i * 3 + 1], z: starCat.dirEq[i * 3 + 2] },
          t
        );
        starEclDir[i * 3] = e.x;
        starEclDir[i * 3 + 1] = e.y;
        starEclDir[i * 3 + 2] = e.z;
      }
      starEclEpochMs = t;
      starKey = "";
    }
    function drawStarfield(w, h, basis, k, cx, cy) {
      if (!ctx || !starsOn || starsShown <= 3e-3 || !starCat || !starEclDir || !starSizeArr || !starAlphaArr) {
        starRendered = 0;
        return;
      }
      if (Math.abs(timeMs - starEclEpochMs) > 400 * 864e5) computeStarEcl(timeMs);
      const key = `${w}x${h}|${Math.round(k)}|${q2(basis.f.x)},${q2(basis.f.y)},${q2(basis.f.z)}|${q2(basis.u.x)},${q2(basis.u.y)},${q2(basis.u.z)}`;
      if (!starCanvas || starCanvas.width !== w || starCanvas.height !== h) {
        starCanvas = document.createElement("canvas");
        starCanvas.width = w;
        starCanvas.height = h;
        starKey = "";
      }
      if (starKey !== key) {
        const t0 = performance.now();
        const scc = starCanvas.getContext("2d");
        scc.clearRect(0, 0, w, h);
        const n = starCat.count;
        const fx = basis.f.x, fy = basis.f.y, fz = basis.f.z;
        const rx = basis.r.x, ry = basis.r.y, rz = basis.r.z;
        const ux = basis.u.x, uy = basis.u.y, uz = basis.u.z;
        let drew = 0;
        for (let i = 0; i < n; i++) {
          const dx = starEclDir[i * 3];
          const dy = starEclDir[i * 3 + 1];
          const dz = starEclDir[i * 3 + 2];
          const fwd = dx * fx + dy * fy + dz * fz;
          if (fwd <= 1e-6) continue;
          const sx = cx + k * (dx * rx + dy * ry + dz * rz) / fwd;
          const sy = cy - k * (dx * ux + dy * uy + dz * uz) / fwd;
          if (sx < -3 || sy < -3 || sx > w + 3 || sy > h + 3) continue;
          const size = starSizeArr[i];
          const ri = i * 3;
          scc.fillStyle = `rgba(${starCat.rgb[ri]},${starCat.rgb[ri + 1]},${starCat.rgb[ri + 2]},${starAlphaArr[i]})`;
          const side = size < 1.3 ? 1 : size < 2 ? 2 : Math.round(size);
          scc.fillRect(sx - side / 2, sy - side / 2, side, side);
          if (size > 2.1) {
            scc.globalAlpha = starAlphaArr[i] * 0.3;
            scc.beginPath();
            scc.arc(sx, sy, size * 1.4, 0, Math.PI * 2);
            scc.fill();
            scc.globalAlpha = 1;
          }
          drew++;
        }
        starRendered = drew;
        starKey = key;
        starMsLast = performance.now() - t0;
      }
      ctx.save();
      ctx.globalAlpha = starsShown;
      ctx.globalCompositeOperation = "lighter";
      ctx.drawImage(starCanvas, 0, 0);
      ctx.restore();
      if (labelsOn && starsShown > 0.55 && starCat.names.size) {
        ctx.save();
        ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = `rgba(150,166,190,${(0.7 * starsShown).toFixed(3)})`;
        const sd = starEclDir;
        const c2 = ctx;
        starCat.names.forEach((name, i) => {
          if (i >= starCat.count) return;
          const dx = sd[i * 3];
          const dy = sd[i * 3 + 1];
          const dz = sd[i * 3 + 2];
          const fwd = dx * basis.f.x + dy * basis.f.y + dz * basis.f.z;
          if (fwd <= 1e-6) return;
          const sx = cx + k * (dx * basis.r.x + dy * basis.r.y + dz * basis.r.z) / fwd;
          const sy = cy - k * (dx * basis.u.x + dy * basis.u.y + dz * basis.u.z) / fwd;
          if (sx < 0 || sy < 0 || sx > w || sy > h) return;
          c2.fillText(name, sx + 5, sy - 4);
        });
        ctx.restore();
      }
    }
    function drawEclipticGrid(c2d, sunPos, camPos, basis, k, cx, cy, w, h) {
      c2d.strokeStyle = "rgba(30,42,68,0.85)";
      c2d.lineWidth = 1;
      c2d.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
      const seg = 96;
      for (const a of GRID_AU) {
        const rr = compressDistance(a * AU_M, scaleSt.c);
        c2d.beginPath();
        let open = false;
        let labelPt = null;
        for (let i = 0; i <= seg; i++) {
          const t = i / seg * Math.PI * 2;
          const p = projTo(
            sunPos.x + Math.cos(t) * rr,
            sunPos.y + Math.sin(t) * rr,
            sunPos.z,
            camPos,
            basis,
            k,
            cx,
            cy
          );
          if (!p) {
            open = false;
            continue;
          }
          if (!open) {
            c2d.moveTo(p.x, p.y);
            open = true;
          } else c2d.lineTo(p.x, p.y);
          if (i === 0) labelPt = p;
        }
        c2d.stroke();
        if (labelPt && labelPt.x > -20 && labelPt.x < w && labelPt.y > 0 && labelPt.y < h) {
          c2d.fillStyle = "rgba(61,74,102,0.9)";
          c2d.fillText(`${a} AU`, labelPt.x + 4, labelPt.y - 4);
        }
      }
      const r0 = compressDistance(0.3 * AU_M, scaleSt.c);
      const r1 = compressDistance(45 * AU_M, scaleSt.c);
      c2d.beginPath();
      for (let i = 0; i < 12; i++) {
        const t = i * 30 * DEG7;
        const p0 = projTo(sunPos.x + Math.cos(t) * r0, sunPos.y + Math.sin(t) * r0, sunPos.z, camPos, basis, k, cx, cy);
        const p1 = projTo(sunPos.x + Math.cos(t) * r1, sunPos.y + Math.sin(t) * r1, sunPos.z, camPos, basis, k, cx, cy);
        if (!p0 || !p1) continue;
        c2d.moveTo(p0.x, p0.y);
        c2d.lineTo(p1.x, p1.y);
      }
      c2d.stroke();
    }
    function drawMotionTrails(c2d, pos, camPos, basis, k, cx, cy) {
      c2d.lineWidth = 1.5;
      for (const def of defs) {
        const entry = orbitCache.get(def.id);
        if (!entry) continue;
        const parentId = entry.line.parentId;
        let px = 0;
        let py = 0;
        let pz = 0;
        let verts;
        if (parentId) {
          const pp = pos[parentId];
          if (!pp) continue;
          const pdx = pp.x - camPos.x;
          const pdy = pp.y - camPos.y;
          const pdz = pp.z - camPos.z;
          const pDist = Math.hypot(pdx, pdy, pdz);
          if (pDist > 0 && entry.line.maxRadiusM / pDist * k < 2) continue;
          px = pp.x;
          py = pp.y;
          pz = pp.z;
          verts = entry.line.pts;
        } else {
          if (entry.layoutC !== scaleSt.c) {
            entry.layout = layoutOrbitPolyline(entry.line.pts, scaleSt.c, entry.layout ?? void 0);
            entry.layoutC = scaleSt.c;
          }
          verts = entry.layout;
        }
        const n = verts.length / 3;
        const periodMs = entry.line.periodDays * 864e5;
        const f = ((timeMs - entry.line.sampledAtMs) / periodMs % 1 + 1) % 1;
        const count = Math.max(6, Math.round(n * TRAIL_ARC_DEG / 360));
        const endIdx = Math.floor(f * n);
        c2d.strokeStyle = pathStroke(def.color, 0.7);
        c2d.beginPath();
        let open = false;
        for (let s = 0; s <= count; s++) {
          const j = ((endIdx - count + s) % n + n) % n * 3;
          const p = projTo(px + verts[j], py + verts[j + 1], pz + verts[j + 2], camPos, basis, k, cx, cy);
          if (!p) {
            open = false;
            continue;
          }
          if (!open) {
            c2d.moveTo(p.x, p.y);
            open = true;
          } else c2d.lineTo(p.x, p.y);
        }
        const bp = pos[def.id];
        if (bp && open) {
          const p = projTo(bp.x, bp.y, bp.z, camPos, basis, k, cx, cy);
          if (p) c2d.lineTo(p.x, p.y);
        }
        c2d.stroke();
      }
    }
    const seam0 = opts.getMapSeam();
    const entryDiscPx = mapGlobeDiscPx(seam0.zoom, seam0.centerLatDeg);
    let focusId = anchorDef.id;
    let dir = entryCameraDir(seam0.centerLatDeg, seam0.centerLonDeg, timeMs);
    let kNow = perspectiveScalePx(fovDeg, container.clientHeight || 600);
    let dist = distanceForDiscPx(radiusM(anchorDef.id), entryDiscPx, kNow);
    let focusOff = v32(0, 0, 0);
    let focusOffTarget = v32(0, 0, 0);
    let distTarget = dist;
    let tiltDeg = 0;
    let headingDeg = 0;
    let zoomHold = null;
    let flight = null;
    let renderMsLast = 0;
    let lastState = null;
    let lastRecenterAt = 0;
    let lastRecenterLat = seam0.centerLatDeg;
    let lastRecenterLon = seam0.centerLonDeg;
    let moonGlobe = null;
    let moonGlobeTried = false;
    let moonGlobeBusy = false;
    let moonGlobeDrew = false;
    let moonSpinW = null;
    let moonScale = 1;
    let gapEma = 16;
    let lastLoopAt = 0;
    function ensureMoonGlobe() {
      if (moonGlobeTried) return;
      moonGlobeTried = true;
      moonGlobe = mountMoonGlobe(() => kick());
    }
    const moonGlobeOn = () => !!moonGlobe && moonGlobe.ready;
    function moonAxes() {
      const Z = norm32(axisEclOfDate("moon", timeMs));
      const X = norm32(equatorNodeDirEclOfDate("moon", timeMs));
      return { X, Y: norm32(cross3(Z, X)), Z, wDeg: primeMeridianDeg("moon", timeMs) };
    }
    function groundHeightM(bodyId, n) {
      if (bodyId !== "moon" || !moonGlobe) return 0;
      const a = moonAxes();
      const ll = surfaceLonLat(n, a.X, a.Y, a.Z, a.wDeg);
      return moonGlobe.heightM(ll.lonDeg, ll.latDeg);
    }
    const overGround = (id) => id !== anchorDef.id && !!trekBody(id);
    const pivotR = (id, n) => radiusM(id) + groundHeightM(id, n);
    const canTilt = () => focusId === "moon" && moonGlobeOn();
    function floorDistM(id, n) {
      if (id !== "moon" || !moonGlobeOn()) return MIN_ZOOM_RADII * radiusM(id);
      const a = moonAxes();
      const ll = surfaceLonLat(n, a.X, a.Y, a.Z, a.wDeg);
      return pivotR(id, n) + minAltitudeM(ll.lonDeg, ll.latDeg, perspectiveScalePx(fovDeg, cssSize().h));
    }
    function poseOffset(id, n, d, R, tilt, heading) {
      if (tilt < 0.01 && Math.abs(heading) < 0.01) return { off: scale3(n, d), basis: camBasis(n, CAMERA_UP_ECL), tilt: 0 };
      const at = (t2) => surfaceCamera({ n, dist: d, tiltDeg: t2, headingDeg: heading }, R, CAMERA_UP_ECL);
      const clear = (c2) => {
        const l = len3(c2.off);
        return l - radiusM(id) - groundHeightM(id, scale3(c2.off, 1 / l)) > Math.max(250, 0.04 * (d - R));
      };
      let t = tilt;
      let c = at(t);
      if (id === "moon" && !clear(c)) {
        let lo = 0;
        let hi = tilt;
        for (let i = 0; i < 9; i++) {
          const mid = (lo + hi) / 2;
          if (clear(at(mid))) lo = mid;
          else hi = mid;
        }
        t = lo;
        c = at(t);
      }
      return { ...c, tilt: t };
    }
    function poseNow() {
      if (!overGround(focusId)) return { off: add2(focusOff, scale3(dir, dist)), basis: camBasis(dir, CAMERA_UP_ECL), tilt: 0 };
      return poseOffset(focusId, dir, dist, pivotR(focusId, dir), tiltDeg, headingDeg);
    }
    function flightPose(f, s) {
      const Ra = pivotR(f.fromId, f.fromDir);
      const Rb = pivotR(f.toId, f.toDir);
      const R = expLerp(Ra, Rb, s);
      const n = slerpUnit(f.fromDir, f.toDir, s);
      let d = R + expLerp(Math.max(1, f.fromDist - Ra), Math.max(1, f.toDist - Rb), s);
      if (f.fromId === f.toId) {
        const swing = Math.acos(Math.max(-1, Math.min(1, dot5(f.fromDir, f.toDir))));
        d += R * Math.min(0.8, 0.4 * swing) * Math.sin(Math.PI * s);
      }
      const tilt = f.fromTilt + (f.toTilt - f.fromTilt) * s;
      const heading = f.fromHeading * (1 - s);
      const o = poseOffset(f.toId, n, d, R, tilt, heading);
      return { off: o.off, basis: o.basis, dir: n, dist: d, tilt, heading };
    }
    const spriteCache = /* @__PURE__ */ new Map();
    let milkyOn = opts.milkyWay ?? getMilkyWayPref();
    let starsOn = opts.stars ?? getStarsPref();
    let gridOn = opts.eclipticGrid ?? getEclipticGridPref();
    let trailsOn = opts.motionTrails ?? getMotionTrailsPref();
    let labelsOn = opts.bodyLabels ?? getBodyLabelsPref();
    let lockHorizon = opts.lockHorizon ?? getLockHorizonPref();
    let realistic = opts.realisticLighting ?? getRealisticLightingPref();
    let ringBands = null;
    let spriteBuildMsMax = 0;
    let lutBuildMsMax = 0;
    let texturedIds = [];
    let milkyShown = 0;
    let milkyEasePending = false;
    let lastDrawAt = 0;
    let skyCanvas = null;
    let skyRays = null;
    let galBasis = null;
    let skyMsLast = 0;
    let skyWork = null;
    let skyWorkRow = 0;
    let skyWorkKey = "";
    let skyReadyKey = "";
    let skyRenderPending = false;
    let skyWorkBasis = null;
    let skyReadyBasis = null;
    let starCat = null;
    let starLoadStarted = false;
    const starAbort = new AbortController();
    let starEclDir = null;
    let starSizeArr = null;
    let starAlphaArr = null;
    let starEclEpochMs = 0;
    let starCanvas = null;
    let starKey = "";
    let starMsLast = 0;
    let starsShown = 0;
    let starEasePending = false;
    let starRendered = 0;
    let lastBasis = null;
    let lastK = 0;
    let lastCx = 0;
    let lastCy = 0;
    let glowSprite = null;
    const lutCache = /* @__PURE__ */ new Map();
    const q2 = (n) => Math.round(n / 0.01) * 0.01;
    const texman = createSpaceTextureManager();
    texman.onUpdate(() => {
      spriteCache.clear();
      ringBands = null;
      kick();
    });
    texman.start();
    const bodyTileManagers = /* @__PURE__ */ new Map();
    function tileManagerFor(bodyId) {
      const tb = trekBody(bodyId);
      if (!tb) return null;
      let m = bodyTileManagers.get(bodyId);
      if (!m) {
        m = createMoonTileManager({ scheme: tb.scheme });
        m.onUpdate(() => {
          kick();
        });
        bodyTileManagers.set(bodyId, m);
      }
      return m;
    }
    const nacTileManagers = /* @__PURE__ */ new Map();
    function nacManagerFor(site) {
      let m = nacTileManagers.get(site.id);
      if (!m) {
        m = createMoonTileManager({ scheme: site.scheme, minZ: NAC_MIN_Z });
        m.onUpdate(() => {
          kick();
        });
        nacTileManagers.set(site.id, m);
      }
      return m;
    }
    const RAD4 = 180 / Math.PI;
    let mpFast = null;
    let mpFull = null;
    let mpBuilding = null;
    let mpLastBuildAt = 0;
    let mpTimer = null;
    let moonPatchOn = false;
    let moonPatchDrewThisFrame = false;
    let moonPatchFullThisFrame = false;
    let moonPatchMsMax = 0;
    let moonCreditOn = false;
    let patchBodyId = null;
    let patchCreditText = "";
    let nacActiveSiteId = null;
    function patchBufDims(bw, bh, longPx) {
      const long = Math.max(bw, bh);
      const s = long > longPx ? longPx / long : 1;
      return { bufW: Math.max(2, Math.round(bw * s)), bufH: Math.max(2, Math.round(bh * s)) };
    }
    function patchView(bufW, bufH, bx, by, bw, bh, camPos, center, R, basis, k, cx, cy, X, Y, Z, wDeg, sun, texLonOffsetDeg, shadowFactor) {
      const stepX = bw / bufW;
      const stepY = bh / bufH;
      return {
        bw: bufW,
        bh: bufH,
        originX: bx + stepX / 2,
        originY: by + stepY / 2,
        stepX,
        stepY,
        cx,
        cy,
        k,
        r: basis.r,
        u: basis.u,
        f: basis.f,
        cam: camPos,
        center,
        radius: R,
        X,
        Y,
        Z,
        wDeg,
        sun,
        texLonOffsetDeg,
        // B6: realistic OFF ⇒ full-bright patch; the eclipse scalar matches the
        // far sprite so the terminator/eclipse read consistently across zoom.
        fullBright: !realistic,
        litBlend: realistic ? approachLitBlend(Math.hypot(camPos.x - center.x, camPos.y - center.y, camPos.z - center.z), R) : 0,
        shadowFactor
      };
    }
    function pumpMoonPatch() {
      mpTimer = null;
      if (!mpBuilding || disposed) return;
      const b = mpBuilding;
      const rows = Math.max(4, Math.round(MOON_PATCH_CHUNK_PX / b.bufW));
      const t0 = performance.now();
      const end = Math.min(b.bufH, b.row + rows);
      renderMoonSurfaceRows(b.view, b.base, b.detail, b.img.data, b.row, end);
      const ms = performance.now() - t0;
      if (ms > moonPatchMsMax) moonPatchMsMax = ms;
      b.row = end;
      if (b.row >= b.bufH) {
        b.canvas.getContext("2d").putImageData(b.img, 0, 0);
        b.ready = true;
        mpFull = b;
        mpBuilding = null;
        kick();
        return;
      }
      mpTimer = setTimeout(pumpMoonPatch, 0);
    }
    function eclipseFactor(id, posT) {
      const parentId = defById.get(id)?.parentId;
      if (!parentId) return 1;
      const bc = posT[id];
      const pc = posT[parentId];
      const sc = posT[sunDef.id];
      if (!bc || !pc || !sc) return 1;
      const pRel = sub2(bc, pc);
      const sunV = sub2(sc, pc);
      const sunDist = len3(sunV);
      if (sunDist <= 0) return 1;
      const sunDir = { x: sunV.x / sunDist, y: sunV.y / sunDist, z: sunV.z / sunDist };
      return shadowConeFactor(pRel, sunDir, radiusM(parentId), radiusM(sunDef.id), sunDist).factor;
    }
    function drawBodyPatch(bodyId, d, sunPos, pos, camPos, basis, k, cx, cy, w, h, shadowFactor) {
      if (!ctx) return false;
      const mgr = tileManagerFor(bodyId);
      if (!mgr) return false;
      const base = texman.get(bodyId);
      if (!base) return false;
      if (patchBodyId && patchBodyId !== bodyId) evictBodyPatch();
      patchBodyId = bodyId;
      const rid = bodyId;
      const texLon = textureLonOffsetDeg(bodyId);
      const R = radiusM(bodyId);
      const center = pos[bodyId];
      const distC = Math.max(R * 1.0001, d.layoutDistM);
      const Z = norm32(axisEclOfDate(rid, timeMs));
      const X = norm32(equatorNodeDirEclOfDate(rid, timeMs));
      const Y = norm32(cross3(Z, X));
      const wDeg = primeMeridianDeg(rid, timeMs);
      const nCam = norm32(sub2(camPos, center));
      const subPt = surfaceLonLat(nCam, X, Y, Z, wDeg);
      const horizonDeg = Math.acos(Math.min(1, R / distC)) * RAD4;
      const rDisc = bodyDiscPx(R, distC, k) / 2;
      const bx = Math.max(0, Math.floor(d.p.x - rDisc));
      const by = Math.max(0, Math.floor(d.p.y - rDisc));
      const bw = Math.min(w, Math.ceil(d.p.x + rDisc)) - bx;
      const bh = Math.min(h, Math.ceil(d.p.y + rDisc)) - by;
      if (bw <= 0 || bh <= 0) return false;
      const sun = norm32(sub2(sunPos, center));
      const pxPerSurfDeg = k * R * DEG7 / Math.max(1, distC - R);
      const bboxLongPx = Math.max(bw, bh);
      const coverHalfDegWanted = Math.min(
        horizonDeg,
        Math.max(MOON_PATCH_MIN_HALFSPAN_DEG, bboxLongPx / pxPerSurfDeg / 2 * MOON_PATCH_COVER_MARGIN)
      );
      const coverHalfDeg = wacCoverHalfSpanDeg(coverHalfDegWanted, pxPerSurfDeg, trekBody(bodyId).scheme, 2);
      mgr.request(subPt.lonDeg, subPt.latDeg, pxPerSurfDeg, coverHalfDeg);
      const mos = mgr.current();
      const wacOv = mos ? { tex: mos.tex, lonMin: mos.lonMin, lonSpan: mos.lonSpan, latMax: mos.latMax, latSpan: mos.latSpan } : null;
      const nacSite = bodyId === "moon" && pxPerSurfDeg > NAC_ACTIVATE_PX_PER_DEG ? nacSiteFor(subPt.lonDeg, subPt.latDeg) : null;
      let nacMosZ = "0";
      let nacOv = null;
      if (nacSite) {
        const nm = nacManagerFor(nacSite);
        nm.request(
          subPt.lonDeg,
          subPt.latDeg,
          pxPerSurfDeg,
          Math.min(coverHalfDeg, fitHalfSpanDeg(pxPerSurfDeg, nacSite.scheme, NAC_MIN_Z, MOON_MOSAIC_MAX_PX))
        );
        const nmos = nm.current();
        if (nmos) {
          nacOv = { tex: nmos.tex, lonMin: nmos.lonMin, lonSpan: nmos.lonSpan, latMax: nmos.latMax, latSpan: nmos.latSpan };
          nacMosZ = `${nacSite.id}:${nmos.z}:${nmos.tiles}`;
        }
      }
      const detail = nacOv && wacOv ? [nacOv, wacOv] : nacOv ?? wacOv;
      nacActiveSiteId = nacOv && nacSite ? nacSite.id : null;
      moonCreditOn = !!(mos || nacOv);
      patchCreditText = nacOv && nacSite ? nacSite.credit : trekBody(bodyId).credit;
      const distBucket = Math.round(Math.log(distC) / 0.02);
      const mosKey = (mos ? `${mos.z}:${mos.tiles}:${Math.round(mos.lonMin)}` : "0") + `|n${nacMosZ}`;
      const key = `${bodyId}|${q2(nCam.x)},${q2(nCam.y)},${q2(nCam.z)}|${distBucket}|${Math.round(wDeg * 2)}|${q2(sun.x)},${q2(sun.y)},${q2(sun.z)}|${bx},${by},${bw},${bh}|${mosKey}|L${realistic ? 1 : 0}|e${Math.round(shadowFactor * 40)}`;
      const fullUsable = !!(mpFull && mpFull.ready);
      if (fullUsable) {
        ctx.drawImage(mpFull.canvas, bx, by, bw, bh);
        moonPatchFullThisFrame = true;
      } else {
        const fd = patchBufDims(bw, bh, MOON_PATCH_FAST_LONG_PX);
        if (!mpFast || mpFast.bufW !== fd.bufW || mpFast.bufH !== fd.bufH) {
          const cv = document.createElement("canvas");
          cv.width = fd.bufW;
          cv.height = fd.bufH;
          mpFast = { canvas: cv, img: cv.getContext("2d").createImageData(fd.bufW, fd.bufH), bufW: fd.bufW, bufH: fd.bufH };
        }
        const fView = patchView(fd.bufW, fd.bufH, bx, by, bw, bh, camPos, center, R, basis, k, cx, cy, X, Y, Z, wDeg, sun, texLon, shadowFactor);
        const tf = performance.now();
        renderMoonSurfaceRows(fView, base, detail, mpFast.img.data, 0, fd.bufH);
        const fms = performance.now() - tf;
        if (fms > moonPatchMsMax) moonPatchMsMax = fms;
        mpFast.canvas.getContext("2d").putImageData(mpFast.img, 0, 0);
        ctx.drawImage(mpFast.canvas, bx, by, bw, bh);
      }
      const patchSettled = !flight && performance.now() - lastInputAt >= MOON_PATCH_SETTLE_MS;
      const movingDue = !patchSettled && !!mpFull && mpFull.key !== key && performance.now() - mpLastBuildAt >= MOON_PATCH_MOVING_MS;
      const fullUpgradeDue = patchSettled && !!mpFull && mpFull.key === key && (mpFull.long ?? MOON_PATCH_FULL_LONG_PX) < MOON_PATCH_FULL_LONG_PX;
      if (((!mpFull || mpFull.key !== key) && (patchSettled || !mpFull) || movingDue || fullUpgradeDue) && !mpBuilding) {
        const tierPx = patchSettled || !mpFull ? MOON_PATCH_FULL_LONG_PX : MOON_PATCH_MOVING_LONG_PX;
        mpLastBuildAt = performance.now();
        const ld = patchBufDims(bw, bh, tierPx);
        const cv = document.createElement("canvas");
        cv.width = ld.bufW;
        cv.height = ld.bufH;
        mpBuilding = {
          key,
          long: tierPx,
          canvas: cv,
          img: cv.getContext("2d").createImageData(ld.bufW, ld.bufH),
          bufW: ld.bufW,
          bufH: ld.bufH,
          bx,
          by,
          bw,
          bh,
          view: patchView(ld.bufW, ld.bufH, bx, by, bw, bh, camPos, center, R, basis, k, cx, cy, X, Y, Z, wDeg, sun, texLon, shadowFactor),
          base,
          detail,
          row: 0,
          ready: false,
          nCam
        };
        if (!mpTimer) mpTimer = setTimeout(pumpMoonPatch, 0);
      }
      return true;
    }
    function drawMoonGlobe(d, sunPos, moonPos, camPos, basis, k, cx, cy, w, h, sunlit) {
      if (!ctx || !moonGlobe || !moonGlobe.ready) return false;
      const R = radiusM("moon");
      const a = moonAxes();
      const toBody = (v) => worldToBody(v, a.X, a.Y, a.Z, a.wDeg);
      const trueDisc = bodyDiscPx(R, d.layoutDistM, k);
      const grow = Number.isFinite(trueDisc) && trueDisc > 0 && d.layoutDistM > 4 * R ? d.discPx / trueDisc : 1;
      const dpr = surfacePixelRatio();
      const view = {
        eye: scale3(toBody(sub2(camPos, moonPos)), 1 / R),
        r: toBody(basis.r),
        u: toBody(basis.u),
        f: toBody(basis.f),
        sun: toBody(norm32(sub2(sunPos, moonPos))),
        k: k * grow,
        cx: grow === 1 ? cx : d.p.x + (cx - d.p.x) * grow,
        cy: grow === 1 ? cy : d.p.y + (cy - d.p.y) * grow,
        w,
        h,
        dpr: dpr * moonScale
      };
      moonGlobe.resize(w, h, dpr);
      moonGlobeBusy = moonGlobe.render(view, {
        realistic,
        sunlit,
        mapLight: realistic ? approachLitBlend(d.layoutDistM, R) : 1
      }, moonScale);
      const cv = moonGlobe.canvas;
      globalThis.__mk?.("ret");
      const sw = Math.max(1, Math.round(cv.width * moonScale));
      const sh = Math.max(1, Math.round(cv.height * moonScale));
      ctx.drawImage(cv, 0, cv.height - sh, sw, sh, 0, 0, w, h);
      globalThis.__mk?.("drawImage");
      moonGlobeDrew = true;
      return true;
    }
    function evictBodyPatch() {
      if (patchBodyId) bodyTileManagers.get(patchBodyId)?.clear();
      for (const m of Array.from(nacTileManagers.values())) m.clear();
      nacActiveSiteId = null;
      mpFull = null;
      mpFast = null;
      mpBuilding = null;
      if (mpTimer) {
        clearTimeout(mpTimer);
        mpTimer = null;
      }
      patchBodyId = null;
      moonCreditOn = false;
      patchCreditText = "";
    }
    function ringBandsNow() {
      if (ringBands) return ringBands;
      const rt = texman.getRing();
      if (!rt) return null;
      ringBands = ringBandsFromTextures(rt.color, rt.alpha, 14);
      return ringBands;
    }
    function sunGlowSprite() {
      if (glowSprite) return glowSprite;
      const c = document.createElement("canvas");
      c.width = c.height = 256;
      const g = c.getContext("2d");
      const gr = g.createRadialGradient(128, 128, 10, 128, 128, 128);
      gr.addColorStop(0, "rgba(255,220,150,0.9)");
      gr.addColorStop(0.25, "rgba(255,180,80,0.35)");
      gr.addColorStop(1, "rgba(255,150,50,0)");
      g.fillStyle = gr;
      g.fillRect(0, 0, 256, 256);
      glowSprite = c;
      return c;
    }
    let upgrade = null;
    let upgradeTimer = null;
    const lastFullReq = /* @__PURE__ */ new Map();
    function pumpUpgrade() {
      upgradeTimer = null;
      if (!upgrade || disposed) return;
      const u = upgrade;
      const rows = Math.max(4, Math.round(UPGRADE_CHUNK_PX / u.lut.size));
      const t0 = performance.now();
      if (u.lutRow < u.lut.size) {
        fillSphereLUTRows(u.lut, u.axisCam, u.nodeCam, u.lutRow, u.lutRow + rows);
        u.lutRow += rows;
        const ms = performance.now() - t0;
        if (ms > lutBuildMsMax) lutBuildMsMax = ms;
      } else if (u.composeRow < u.lut.size) {
        composeTexturedSprite(
          u.lut,
          u.tex,
          u.wq,
          u.def.emissive ? null : u.sunCam,
          u.img.data,
          {
            bump: u.bump,
            bumpStrength: 1.2,
            rowStart: u.composeRow,
            rowEnd: u.composeRow + rows,
            texLonOffsetDeg: textureLonOffsetDeg(u.def.id),
            fullBright: !u.light.realistic,
            litBlend: u.light.litBlend,
            shadowFactor: u.light.shadowFactor,
            ringShadow: u.light.ring
          }
        );
        u.composeRow += rows;
        const ms = performance.now() - t0;
        if (ms > spriteBuildMsMax) spriteBuildMsMax = ms;
      } else {
        u.canvas.getContext("2d").putImageData(u.img, 0, 0);
        if (spriteCache.size > 48) spriteCache.clear();
        spriteCache.set(u.key, u.canvas);
        upgrade = null;
        kick();
        return;
      }
      upgradeTimer = setTimeout(pumpUpgrade, 0);
    }
    function lightKey(l) {
      const sq = (n) => Math.round(n / 0.06) * 0.06;
      const r = l.ring ? `r${sq(l.ring.sun.x)},${sq(l.ring.sun.y)},${sq(l.ring.sun.z)}` : "r0";
      return `L${l.realistic ? 1 : 0}|e${Math.round(l.shadowFactor * 40)}|b${Math.round(l.litBlend * 10)}|${r}`;
    }
    function spriteKey(id, tier, shadeR, wq, sunCam, axisCam, light) {
      const sq = (n) => Math.round(n / 0.06) * 0.06;
      return `${id}|t${tier}|${shadeR}|${wq}|${sq(sunCam.x)},${sq(sunCam.y)},${sq(sunCam.z)}|${q2(axisCam.x)},${q2(axisCam.y)},${q2(axisCam.z)}|${lightKey(light)}`;
    }
    function texturedSprite(def, radiusPx, sunCam, axisCam, nodeCam, wDeg, tex, bump2, light) {
      const rq = Math.max(2, Math.round(Math.exp(Math.round(Math.log(radiusPx) / 0.06) * 0.06)));
      const fullR = Math.min(rq, TEXTURE_MAX_SHADE_RADIUS);
      const fastR = Math.min(rq, FAST_SHADE_RADIUS);
      const wq = Math.round(wDeg * 2) / 2;
      const wantTangents = def.id === "moon" && !!bump2;
      const fullKey = spriteKey(def.id, tex.tier, fullR, wq, sunCam, axisCam, light);
      const fullHit = spriteCache.get(fullKey);
      if (fullHit) return fullHit;
      const settled = !flight && performance.now() - lastInputAt >= 160;
      if (settled && fullR > fastR) {
        if (lastFullReq.get(def.id) === fullKey) {
          if (!upgrade || upgrade.key !== fullKey) {
            const size2 = Math.max(2, Math.round(fullR)) * 2 + 2;
            const canvas2 = document.createElement("canvas");
            canvas2.width = size2;
            canvas2.height = size2;
            upgrade = {
              key: fullKey,
              def,
              shadeR: fullR,
              sunCam,
              axisCam,
              nodeCam,
              wq,
              tex,
              bump: bump2,
              light,
              lut: createEmptySphereLUT(fullR, wantTangents),
              lutRow: 0,
              composeRow: 0,
              canvas: canvas2,
              img: canvas2.getContext("2d").createImageData(size2, size2)
            };
            if (!upgradeTimer) upgradeTimer = setTimeout(pumpUpgrade, 0);
          }
        } else {
          lastFullReq.set(def.id, fullKey);
          kick();
        }
      }
      const key = spriteKey(def.id, tex.tier, fastR, wq, sunCam, axisCam, light);
      const hit = spriteCache.get(key);
      if (hit) return hit;
      if (spriteCache.size > 48) spriteCache.clear();
      const lutKey = `${fastR}|${q2(axisCam.x)},${q2(axisCam.y)},${q2(axisCam.z)}|${q2(nodeCam.x)},${q2(nodeCam.y)},${q2(nodeCam.z)}|b${wantTangents ? 1 : 0}`;
      let ent = lutCache.get(def.id);
      if (!ent || ent.key !== lutKey) {
        const t02 = performance.now();
        ent = { key: lutKey, lut: buildSphereLUT(fastR, axisCam, nodeCam, wantTangents) };
        const ms2 = performance.now() - t02;
        if (ms2 > lutBuildMsMax) lutBuildMsMax = ms2;
        if (lutCache.size > 4) lutCache.clear();
        lutCache.set(def.id, ent);
      }
      const size = ent.lut.size;
      const c = document.createElement("canvas");
      c.width = size;
      c.height = size;
      const cc = c.getContext("2d");
      const img = cc.createImageData(size, size);
      const t0 = performance.now();
      composeTexturedSprite(
        ent.lut,
        tex,
        wq,
        def.emissive ? null : sunCam,
        img.data,
        {
          ...wantTangents ? { bump: bump2, bumpStrength: 1.2 } : {},
          texLonOffsetDeg: textureLonOffsetDeg(def.id),
          fullBright: !light.realistic,
          litBlend: light.litBlend,
          shadowFactor: light.shadowFactor,
          ringShadow: light.ring
        }
      );
      const ms = performance.now() - t0;
      if (ms > spriteBuildMsMax) spriteBuildMsMax = ms;
      cc.putImageData(img, 0, 0);
      spriteCache.set(key, c);
      return c;
    }
    function shadedSprite(def, radiusPx, sunCam, light) {
      const rq = Math.max(2, Math.round(Math.exp(Math.round(Math.log(radiusPx) / 0.06) * 0.06)));
      const sq = (n) => Math.round(n / 0.06) * 0.06;
      const key = `${def.id}|${rq}|${sq(sunCam.x)},${sq(sunCam.y)},${sq(sunCam.z)}|${lightKey(light)}`;
      const hit = spriteCache.get(key);
      if (hit) return hit;
      if (spriteCache.size > 48) spriteCache.clear();
      const shadeR = Math.min(rq, SPRITE_MAX_SHADE_RADIUS);
      const size = shadeR * 2 + 2;
      const c = document.createElement("canvas");
      c.width = size;
      c.height = size;
      const cc = c.getContext("2d");
      if (def.emissive) {
        const g = cc.createRadialGradient(shadeR + 1, shadeR + 1, 0, shadeR + 1, shadeR + 1, shadeR);
        g.addColorStop(0, "#fff6dd");
        g.addColorStop(0.75, "#ffd76e");
        g.addColorStop(1, "rgba(255,190,80,0.25)");
        cc.fillStyle = g;
        cc.beginPath();
        cc.arc(shadeR + 1, shadeR + 1, shadeR, 0, Math.PI * 2);
        cc.fill();
      } else {
        const img = cc.createImageData(size, size);
        const color = def.color;
        const cr = parseInt(color.slice(1, 3), 16);
        const cg = parseInt(color.slice(3, 5), 16);
        const cb = parseInt(color.slice(5, 7), 16);
        const s = norm32(sunCam);
        for (let py = 0; py < size; py++) {
          for (let px = 0; px < size; px++) {
            const nx = (px - shadeR - 1) / shadeR;
            const ny = -(py - shadeR - 1) / shadeR;
            const nz2 = 1 - nx * nx - ny * ny;
            if (nz2 < 0) continue;
            const nz = Math.sqrt(nz2);
            const lit = nx * s.x + ny * s.y + nz * s.z;
            const day = Math.max(0, Math.min(1, (lit + 0.03) / 0.07));
            const shade = 0.05 + 0.95 * Math.max(lit, 0);
            let w = light.realistic ? (0.05 + 0.95 * (day * shade)) * light.shadowFactor : 1;
            if (light.realistic && light.litBlend > 0) w += (1 - w) * light.litBlend;
            const i = (py * size + px) * 4;
            img.data[i] = cr * w;
            img.data[i + 1] = cg * w;
            img.data[i + 2] = cb * w;
            img.data[i + 3] = 255;
          }
        }
        cc.putImageData(img, 0, 0);
      }
      spriteCache.set(key, c);
      return c;
    }
    function cssSize() {
      return { w: canvas.clientWidth || container.clientWidth || 1, h: canvas.clientHeight || container.clientHeight || 1 };
    }
    function resizeBacking() {
      const dpr = surfacePixelRatio();
      const { w, h } = cssSize();
      const bw = Math.max(1, Math.round(w * dpr));
      const bh = Math.max(1, Math.round(h * dpr));
      if (canvas.width !== bw || canvas.height !== bh) {
        canvas.width = bw;
        canvas.height = bh;
      }
      ctx?.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    function beginFlight(toId, o) {
      cancelFlight();
      if (toId === "moon") ensureMoonGlobe();
      focusOff = v32(0, 0, 0);
      focusOffTarget = v32(0, 0, 0);
      const pos = layoutNow(timeMs);
      const from = pos[focusId];
      const to = pos[toId];
      let toDir;
      let toDist;
      if (o?.toDir && o?.toDist) {
        toDir = o.toDir;
        toDist = o.toDist;
      } else {
        const outbound = sub2(to, from);
        const away = len3(outbound) > 1 ? norm32(outbound) : dir;
        toDir = rotateAbout(away, camBasis(away, CAMERA_UP_ECL).u, ARRIVAL_LOOKBACK_OFFSET_DEG);
        if (toId === "moon") toDir = litArrivalDir(toDir, norm32(sub2(pos[sunDef.id], to)));
        const { w, h } = cssSize();
        toDist = o?.toDist ?? Math.max(
          MIN_DISTANCE_RADII * radiusM(toId),
          distanceForDiscPx(
            radiusM(toId),
            FRAME_DISC_FRACTION * Math.min(w, h),
            perspectiveScalePx(fovDeg, h)
          )
        );
      }
      const swing = Math.acos(Math.max(-1, Math.min(1, dot5(dir, toDir)))) * RAD4;
      flight = {
        fromId: focusId,
        toId,
        fromDir: dir,
        toDir,
        fromDist: dist,
        toDist,
        startedAt: performance.now(),
        durMs: flyDurationMs(Math.max(1, toDist - radiusM(toId)) / Math.max(1, dist - radiusM(focusId)), swing),
        exitOnArrival: o?.exitOnArrival ?? false,
        fromTilt: tiltDeg,
        toTilt: o?.toTilt ?? 0,
        fromHeading: headingDeg
      };
      zoomHold = null;
      if (o?.siteClaim) opts.onFocusBody?.(null);
      else opts.onFocusBody?.(o?.exitOnArrival ? null : toId);
      kick();
    }
    function cancelFlight() {
      if (!flight) return;
      const pos = layoutNow(timeMs);
      const s = easeInOutCubic((performance.now() - flight.startedAt) / flight.durMs);
      const target = add2(
        scale3(pos[flight.fromId], 1 - s),
        scale3(pos[flight.toId], s)
      );
      const fp = flightPose(flight, s);
      const sameBody = flight.fromId === flight.toId;
      focusId = flight.toId;
      flight = null;
      if (sameBody) {
        dir = fp.dir;
        dist = fp.dist;
        tiltDeg = fp.tilt;
        headingDeg = fp.heading;
      } else {
        const rel = sub2(add2(target, fp.off), pos[focusId]);
        dist = Math.max(len3(rel), (overGround(focusId) ? MIN_ZOOM_RADII : MIN_DISTANCE_RADII) * radiusM(focusId));
        dir = norm32(rel);
        tiltDeg = 0;
        headingDeg = 0;
      }
      zoomHold = null;
      focusOff = v32(0, 0, 0);
      focusOffTarget = v32(0, 0, 0);
      distTarget = dist;
    }
    function draw() {
      if (disposed || !ctx || exited) return;
      const t0 = performance.now();
      resizeBacking();
      const { w, h } = cssSize();
      kNow = perspectiveScalePx(fovDeg, h);
      const posT = positionsNow(timeMs);
      const pos = layoutNow(timeMs);
      const axis = earthAxisEcl(timeMs);
      moonPatchDrewThisFrame = false;
      moonPatchFullThisFrame = false;
      moonGlobeDrew = false;
      moonGlobeBusy = false;
      turnWithMoon();
      let camPos;
      let camTrue;
      let basis;
      if (flight) {
        const raw = (performance.now() - flight.startedAt) / flight.durMs;
        const s = easeInOutCubic(raw);
        const target = add2(scale3(pos[flight.fromId], 1 - s), scale3(pos[flight.toId], s));
        const fp = flightPose(flight, s);
        basis = fp.basis;
        camPos = add2(target, fp.off);
        camTrue = add2(
          add2(scale3(posT[flight.fromId], 1 - s), scale3(posT[flight.toId], s)),
          fp.off
        );
        if (raw >= 1) {
          focusId = flight.toId;
          dir = flight.toDir;
          dist = flight.toDist;
          tiltDeg = flight.toTilt;
          headingDeg = 0;
          const exiting = flight.exitOnArrival;
          flight = null;
          if (exiting) {
            dist = distanceForDiscPx(
              radiusM(anchorDef.id),
              mapGlobeDiscPx(opts.getMapSeam().zoom, opts.getMapSeam().centerLatDeg) + 0.5,
              kNow
            );
          }
          focusOff = v32(0, 0, 0);
          focusOffTarget = v32(0, 0, 0);
          distTarget = dist;
          const pose = poseNow();
          basis = pose.basis;
          camPos = add2(pos[focusId], pose.off);
          camTrue = add2(posT[focusId], pose.off);
        }
      } else {
        const pose = poseNow();
        basis = pose.basis;
        camPos = add2(pos[focusId], pose.off);
        camTrue = add2(posT[focusId], pose.off);
      }
      const cx = w / 2;
      const cy = h / 2;
      lastBasis = basis;
      lastK = kNow;
      lastCx = cx;
      lastCy = cy;
      ctx.fillStyle = "#020409";
      ctx.fillRect(0, 0, w, h);
      const skyHidden = moonGlobeOn() && [[0, 0], [w, 0], [0, h], [w, h]].every(([x, y]) => raycastSphere(camPos, screenRayDir(x, y, kNow, cx, cy, basis), pos.moon, radiusM("moon") - 9e3) !== null);
      const nowDraw = performance.now();
      const easeDt = lastDrawAt ? nowDraw - lastDrawAt : 1e9;
      lastDrawAt = nowDraw;
      const camAUtrue = len3(camTrue) / AU_M;
      const milkyTarget = milkyOn ? milkyWayOpacity(camAUtrue) : 0;
      if (easeDt > 1e3) milkyShown = milkyTarget;
      else milkyShown += (milkyTarget - milkyShown) * (1 - Math.exp(-easeDt / MILKY_WAY_EASE_MS));
      if (Math.abs(milkyTarget - milkyShown) < 5e-3) milkyShown = milkyTarget;
      milkyEasePending = Math.abs(milkyTarget - milkyShown) > 0.01;
      if (skyHidden) skyRenderPending = false;
      else drawMilkyWay(w, h, basis);
      const starTarget = starsOn ? starFieldOpacity(camAUtrue) : 0;
      if (starTarget > 0) ensureStars();
      if (easeDt > 1e3) starsShown = starTarget;
      else starsShown += (starTarget - starsShown) * (1 - Math.exp(-easeDt / MILKY_WAY_EASE_MS));
      if (Math.abs(starTarget - starsShown) < 5e-3) starsShown = starTarget;
      starEasePending = Math.abs(starTarget - starsShown) > 0.01;
      if (!skyHidden) drawStarfield(w, h, basis, kNow, cx, cy);
      if (gridOn && !skyHidden) drawEclipticGrid(ctx, pos[sunDef.id], camPos, basis, kNow, cx, cy, w, h);
      if (orbitsOn2 || trailsOn) scheduleOrbitSampling();
      if (orbitsOn2 && !skyHidden) drawOrbitPaths(ctx, pos, camPos, basis, kNow, cx, cy);
      if (trailsOn && !skyHidden) drawMotionTrails(ctx, pos, camPos, basis, kNow, cx, cy);
      const sunPos = pos[sunDef.id];
      const drawn = [];
      for (const def of defs) {
        const bp = pos[def.id];
        const rel = sub2(bp, camPos);
        const layoutDistM = len3(rel);
        const p = projectPoint(bp, camPos, basis, kNow, cx, cy);
        const behind = !(p.depth > 0);
        const toSun = def.emissive ? v32(0, 0, 1) : norm32(sub2(sunPos, bp));
        const toCam = norm32(scale3(rel, -1));
        drawn.push({
          id: def.id,
          p,
          distM: len3(sub2(posT[def.id], camTrue)),
          layoutDistM,
          discPx: discPxOf(def.id, layoutDistM, kNow),
          lit: def.emissive ? 1 : apparentLitFraction(toSun, toCam),
          behind
        });
      }
      drawn.sort((a, b) => b.layoutDistM - a.layoutDistM);
      const margin = 60;
      const onScreen = drawn.filter(
        (d) => !d.behind && d.p.x > -margin && d.p.x < w + margin && d.p.y > -margin && d.p.y < h + margin
      );
      const moonD = drawn.find((x) => x.id === "moon");
      const moonNear = !!moonD && moonD.layoutDistM < 4 * radiusM("moon");
      if (moonD && (focusId === "moon" || !moonD.behind && moonD.discPx >= 48)) ensureMoonGlobe();
      const moonOnGpu = !!moonD && moonGlobeOn() && (moonNear || moonD.discPx >= MOON_GPU_MIN_DISC_PX);
      const painted = moonOnGpu && moonNear && !onScreen.includes(moonD) ? drawn.filter((d) => d === moonD || onScreen.includes(d)) : onScreen;
      if (moonOnGpu) texman.noteMoonView(0, false);
      else if (!moonGlobe) texman.noteMoonView(moonD ? moonD.discPx : 0, focusId === "moon");
      texturedIds = [];
      for (const d of painted) {
        const r = d.discPx / 2;
        const rings = d.id === "saturn" && d.discPx >= 6 ? ringBandsNow() : null;
        let ringEdges = null;
        let ringShadowGrid = null;
        if (rings) {
          const trueDisc = bodyDiscPx(radiusM(d.id), d.layoutDistM, kNow);
          const enlarge = trueDisc > 0 && Number.isFinite(trueDisc) ? d.discPx / trueDisc : 1;
          const axisE = axisEclOfDate("saturn", timeMs);
          const SEGS = 40;
          const Rp = radiusM(d.id);
          const sunDirEcl = realistic ? norm32(sub2(posT[sunDef.id], posT[d.id])) : null;
          ringEdges = [];
          ringShadowGrid = sunDirEcl ? [] : null;
          for (let e = 0; e <= rings.length; e++) {
            const rel = e === 0 ? rings[0].r0 : rings[e - 1].r1;
            const pts = ringCircle3D(pos[d.id], axisE, Rp * rel * enlarge, SEGS);
            const row = [];
            for (let i = 0; i < SEGS; i++) {
              row.push(projTo(pts[i * 3], pts[i * 3 + 1], pts[i * 3 + 2], camPos, basis, kNow, cx, cy));
            }
            ringEdges.push(row);
            if (sunDirEcl && ringShadowGrid) {
              const off = ringCircle3D({ x: 0, y: 0, z: 0 }, axisE, Rp * rel, SEGS);
              const srow = [];
              for (let i = 0; i < SEGS; i++) {
                srow.push(pointInSphereShadow({ x: off[i * 3], y: off[i * 3 + 1], z: off[i * 3 + 2] }, sunDirEcl, Rp));
              }
              ringShadowGrid.push(srow);
            }
          }
        }
        const paintRings = (back) => {
          if (!rings || !ringEdges) return;
          const segs = ringEdges[0].length;
          for (let b = 0; b < rings.length; b++) {
            const band = rings[b];
            if (band.alpha < 0.02) continue;
            for (let j = 0; j < segs; j++) {
              const j2 = (j + 1) % segs;
              const a = ringEdges[b][j];
              const bq = ringEdges[b][j2];
              const c = ringEdges[b + 1][j2];
              const dq = ringEdges[b + 1][j];
              if (!a || !bq || !c || !dq) continue;
              const isBack = (a.depth + bq.depth + c.depth + dq.depth) / 4 > d.p.depth;
              if (isBack !== back) continue;
              let shade = 1;
              if (ringShadowGrid) {
                const nShadow = (ringShadowGrid[b][j] ? 1 : 0) + (ringShadowGrid[b][j2] ? 1 : 0) + (ringShadowGrid[b + 1][j2] ? 1 : 0) + (ringShadowGrid[b + 1][j] ? 1 : 0);
                if (nShadow >= 3) shade = RING_SHADOW_STRENGTH;
              }
              ctx.fillStyle = `rgba(${Math.round(band.r * shade)},${Math.round(band.g * shade)},${Math.round(band.b * shade)},${band.alpha})`;
              ctx.beginPath();
              ctx.moveTo(a.x, a.y);
              ctx.lineTo(bq.x, bq.y);
              ctx.lineTo(c.x, c.y);
              ctx.lineTo(dq.x, dq.y);
              ctx.closePath();
              ctx.fill();
            }
          }
        };
        paintRings(true);
        if (r >= 3) {
          const def = defById.get(d.id);
          const eclipse = eclipseFactor(d.id, posT);
          if (d.id === "moon" && moonOnGpu && drawMoonGlobe(d, sunPos, pos.moon, camPos, basis, kNow, cx, cy, w, h, eclipse)) continue;
          if (trekBody(d.id) && d.layoutDistM < MOON_PATCH_ACTIVATE_RADII * radiusM(d.id) && drawBodyPatch(d.id, d, sunPos, pos, camPos, basis, kNow, cx, cy, w, h, eclipse)) {
            moonPatchDrewThisFrame = true;
            continue;
          }
          const toSunW = def.emissive ? basis.f : norm32(sub2(sunPos, pos[d.id]));
          const sunCam = v32(dot5(toSunW, basis.r), dot5(toSunW, basis.u), -dot5(toSunW, basis.f));
          if (def.emissive) {
            const glow = sunGlowSprite();
            const gs = d.discPx * SUN_GLOW_SCALE;
            ctx.save();
            ctx.globalCompositeOperation = "lighter";
            ctx.drawImage(glow, d.p.x - gs / 2, d.p.y - gs / 2, gs, gs);
            ctx.restore();
          }
          const tex = texman.get(d.id);
          let sprite;
          if (tex && hasRotationModel(d.id)) {
            const rid = d.id;
            const axisE = axisEclOfDate(rid, timeMs);
            const nodeE = equatorNodeDirEclOfDate(rid, timeMs);
            const axisCam = v32(dot5(axisE, basis.r), dot5(axisE, basis.u), -dot5(axisE, basis.f));
            const nodeCam = v32(dot5(nodeE, basis.r), dot5(nodeE, basis.u), -dot5(nodeE, basis.f));
            let ring = null;
            if (d.id === "saturn" && realistic && ringBandsNow()) {
              const Zc = norm32(axisCam);
              const Xc = norm32(nodeCam);
              const Yc = cross3(Zc, Xc);
              ring = {
                sun: { x: dot5(sunCam, Xc), y: dot5(sunCam, Yc), z: dot5(sunCam, Zc) },
                rInner: SATURN_RING_INNER_REL,
                rOuter: SATURN_RING_OUTER_REL,
                strength: RING_SHADOW_STRENGTH
              };
            }
            const light = {
              realistic,
              shadowFactor: eclipse,
              ring,
              litBlend: realistic ? approachLitBlend(d.distM, radiusM(d.id)) : 0
            };
            sprite = texturedSprite(
              def,
              r,
              sunCam,
              axisCam,
              nodeCam,
              primeMeridianDeg(rid, timeMs),
              tex,
              d.id === "moon" ? texman.getMoonBump() : null,
              light
            );
            texturedIds.push(d.id);
          } else {
            sprite = shadedSprite(def, r, sunCam, {
              realistic,
              shadowFactor: eclipse,
              ring: null,
              litBlend: realistic ? approachLitBlend(d.distM, radiusM(d.id)) : 0
            });
          }
          const shadeR = sprite.width / 2 - 1;
          const box = r / shadeR * sprite.width;
          ctx.drawImage(sprite, d.p.x - box / 2, d.p.y - box / 2, box, box);
          paintRings(false);
        } else if (r >= 0.5) {
          ctx.fillStyle = defById.get(d.id).color;
          ctx.beginPath();
          ctx.arc(d.p.x, d.p.y, r, 0, Math.PI * 2);
          ctx.fill();
        } else if (r > 0) {
          ctx.globalAlpha = 0.9;
          ctx.fillStyle = defById.get(d.id).color;
          ctx.fillRect(Math.round(d.p.x), Math.round(d.p.y), 1, 1);
          ctx.globalAlpha = 1;
        }
      }
      const siteRects = [];
      {
        const moonDrawnS = drawn.find((x) => x.id === "moon");
        const moonPos = pos["moon"];
        if (apolloSitesOn && moonDrawnS && moonPos && (!moonDrawnS.behind || moonGlobeDrew && moonNear) && moonDrawnS.discPx >= 56) {
          const R = radiusM("moon");
          const Zs = norm32(axisEclOfDate("moon", timeMs));
          const Xs = norm32(equatorNodeDirEclOfDate("moon", timeMs));
          const Ys = norm32(cross3(Zs, Xs));
          const wDegS = primeMeridianDeg("moon", timeMs);
          const toCamV = sub2(camPos, moonPos);
          const distCS = len3(toCamV);
          const toCamN = scale3(toCamV, 1 / (distCS || 1));
          const patchMode = moonGlobeDrew ? moonNear : distCS < MOON_PATCH_ACTIVATE_RADII * R;
          const rBelow = R + (moonGlobeDrew ? groundHeightM("moon", toCamN) : 0);
          const horizonRad = Math.acos(Math.min(1, rBelow / Math.max(rBelow, distCS)));
          const labelBoxes = [];
          for (const site of LUNAR_SITES) {
            const n = normalFromLonLat(site.lon, site.lat, Xs, Ys, Zs, wDegS);
            const facing = n.x * toCamN.x + n.y * toCamN.y + n.z * toCamN.z;
            const rSite = R + (moonGlobeDrew && moonGlobe ? moonGlobe.heightM(site.lon, site.lat) : 0);
            if (patchMode ? facing < Math.cos(horizonRad + Math.acos(Math.min(1, rBelow / Math.max(rBelow, rSite)))) : facing <= 0.02) continue;
            let sx, sy;
            if (patchMode) {
              const wp = add2(moonPos, scale3(n, rSite));
              const pp = projectPoint(wp, camPos, basis, kNow, cx, cy);
              if (!Number.isFinite(pp.x) || pp.depth <= 0) continue;
              sx = pp.x;
              sy = pp.y;
            } else {
              const r = moonDrawnS.discPx / 2;
              sx = moonDrawnS.p.x + r * (n.x * basis.r.x + n.y * basis.r.y + n.z * basis.r.z);
              sy = moonDrawnS.p.y - r * (n.x * basis.u.x + n.y * basis.u.y + n.z * basis.u.z);
            }
            if (sx < -20 || sy < -20 || sx > w + 20 || sy > h + 20) continue;
            if (occludedByNearerDisc(
              { id: "moon", x: sx, y: sy, layoutDistM: moonDrawnS.layoutDistM },
              onScreen.map((b) => ({ id: b.id, x: b.p.x, y: b.p.y, discPx: b.discPx, layoutDistM: b.layoutDistM }))
            ) && !(moonGlobeDrew && moonNear)) continue;
            drawSiteGlyph(ctx, sx, sy, {
              kind: site.kind,
              outcome: site.outcome,
              country: site.country,
              coord_confidence: site.coord_confidence
            });
            if (moonDrawnS.discPx >= 140) {
              ctx.save();
              ctx.font = "9px var(--font-mono, monospace)";
              ctx.textAlign = "left";
              const tw = ctx.measureText(site.mission).width;
              const box = { x0: sx + 9, y0: sy - 11, x1: sx + 9 + tw, y1: sy + 2 };
              const clash = labelBoxes.some((b) => box.x0 < b.x1 && box.x1 > b.x0 && box.y0 < b.y1 && box.y1 > b.y0);
              if (!clash) {
                labelBoxes.push(box);
                ctx.fillStyle = "rgba(223,232,245,0.92)";
                ctx.fillText(site.mission, sx + 9, sy - 2);
              }
              ctx.restore();
            }
            siteRects.push({ id: site.id, x: sx, y: sy, r: GLYPH_HIT_R });
          }
        }
      }
      const insideParent = /* @__PURE__ */ new Set();
      const foldedMoons = /* @__PURE__ */ new Map();
      for (const d of onScreen) {
        const parentId = defById.get(d.id)?.parentId;
        if (!parentId) continue;
        const par = drawn.find((x) => x.id === parentId);
        if (!par || par.behind || !Number.isFinite(par.p.x)) continue;
        const sep = Math.hypot(d.p.x - par.p.x, d.p.y - par.p.y);
        if (sep < Math.max(par.discPx / 2, 8) + 4) {
          insideParent.add(d.id);
          foldedMoons.set(parentId, (foldedMoons.get(parentId) ?? 0) + 1);
        }
      }
      const occCand = onScreen.map((b) => ({
        id: b.id,
        x: b.p.x,
        y: b.p.y,
        discPx: b.discPx,
        layoutDistM: b.layoutDistM
      }));
      const occluded = /* @__PURE__ */ new Set();
      for (const c of occCand) if (occludedByNearerDisc(c, occCand)) occluded.add(c.id);
      if (moonGlobeDrew && moonNear) {
        for (const c of occCand) {
          if (c.id === "moon") continue;
          const toward = sub2(pos[c.id], camPos);
          const behindMoon = c.layoutDistM > moonD.layoutDistM && !!raycastSphere(camPos, norm32(toward), pos.moon, radiusM("moon"));
          if (behindMoon) occluded.add(c.id);
          else occluded.delete(c.id);
        }
      }
      const labeled = [...onScreen].reverse().filter((d) => !insideParent.has(d.id) && !occluded.has(d.id));
      const anchorDrawn = onScreen.find((d) => d.id === anchorDef.id);
      const phantoms = [];
      if (anchorDrawn && anchorDrawn.discPx >= 16 && mapAnchorOpacity(anchorDrawn.discPx) > 0.05) {
        const reach = anchorDrawn.discPx / 2 + 7;
        for (let py = anchorDrawn.p.y - reach; py <= anchorDrawn.p.y + reach && phantoms.length < 14; py += LABEL_COLLIDE_PX) {
          phantoms.push({ x: anchorDrawn.p.x - LABEL_BOX_W_PX / 2, y: py });
        }
      }
      const offsets = layoutLabelStacks([
        ...phantoms,
        ...labeled.map((d) => ({ x: d.p.x + Math.max(d.discPx / 2, 8) + 6, y: d.p.y }))
      ]).slice(phantoms.length);
      ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      let markers = 0;
      const markerIds = /* @__PURE__ */ new Set();
      const labelRects = [];
      labeled.forEach((d, i) => {
        const r = d.discPx / 2;
        const isMarker = markerNeeded(d.discPx);
        const isSunBody = !!defById.get(d.id).emissive;
        if (isMarker) {
          markers++;
          markerIds.add(d.id);
        }
        if (d.discPx < LABEL_DOT_MAX_DISC_PX && (labelsOn || isMarker)) {
          const ring = isSunBody ? 7 : 4.5;
          ctx.beginPath();
          ctx.arc(d.p.x, d.p.y, ring, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(59,130,246,0.12)";
          ctx.fill();
          ctx.strokeStyle = isSunBody ? "rgba(232,217,168,0.95)" : "rgba(159,180,216,0.9)";
          ctx.lineWidth = 1.5;
          ctx.stroke();
          ctx.lineWidth = 1;
        }
        if (!labelsOn) return;
        const anchorX = d.p.x + Math.max(r, 8) + 6;
        const ly = d.p.y + offsets[i];
        if (offsets[i] > 0) {
          ctx.strokeStyle = "rgba(190,205,225,0.35)";
          ctx.beginPath();
          ctx.moveTo(d.p.x + Math.max(r, 8), d.p.y);
          ctx.lineTo(anchorX, ly);
          ctx.stroke();
        }
        const extra = d.id === anchorDef.id && mapAnchorOpacity(d.discPx) < 0.5 ? " \xB7 live map resumes on approach" : "";
        const folded = foldedMoons.get(d.id) ?? 0;
        const moonsNote = folded ? ` \xB7 +${folded} moon${folded > 1 ? "s" : ""}` : "";
        const name = defById.get(d.id).name;
        const dim = ` \xB7 ${fmtSpaceDistance(d.distM)}${extra}${moonsNote}`;
        ctx.fillStyle = "rgba(210,222,238,0.92)";
        ctx.fillText(name, anchorX, ly);
        const nameW = ctx.measureText(name).width;
        ctx.fillStyle = "rgba(139,150,170,0.9)";
        ctx.fillText(dim, anchorX + nameW, ly);
        labelRects.push({ id: d.id, x: anchorX, y: ly - 7, w: nameW + ctx.measureText(dim).width, h: 14 });
      });
      const overMoon = moonGlobeDrew && moonNear;
      const plate = (x, y, text) => {
        if (!overMoon) return;
        const keep = ctx.fillStyle;
        ctx.fillStyle = "rgba(5,10,19,0.72)";
        ctx.fillRect(x - 4, y - 7, ctx.measureText(text).width + 8, 14);
        ctx.fillStyle = keep;
      };
      plate(72, 22, new Date(timeMs).toISOString().replace(/\.\d{3}Z$/, "Z"));
      ctx.fillStyle = "rgba(210,222,238,0.85)";
      ctx.fillText(new Date(timeMs).toISOString().replace(/\.\d{3}Z$/, "Z"), 72, 22);
      const focus = drawn.find((d) => d.id === focusId);
      ctx.fillStyle = "rgba(160,175,198,0.8)";
      const hudName = defById.get(flight ? flight.toId : focusId).name;
      const trackSuffix = !flight && focusId !== sunDef.id && focusId !== anchorDef.id ? ` \xB7 tracking ${hudName}` : "";
      const hudLine = (() => {
        const tId = flight ? flight.toId : focusId;
        const dC = flight ? len3(sub2(camTrue, posT[flight.toId])) : focus.distM;
        const up = scale3(sub2(camPos, pos[tId]), 1 / (len3(sub2(camPos, pos[tId])) || 1));
        return `${flight ? "flying to" : "at"} ${hudName} \xB7 alt ${fmtSpaceDistance(Math.max(0, dC - pivotR(tId, up)))}${trackSuffix}`;
      })();
      plate(72, 38, hudLine);
      ctx.fillText(hudLine, 72, 38);
      const trueNow = isTrueScale(scaleSt);
      const rate = opts.getTimeRate ? opts.getTimeRate() : 1;
      const rateStr = rate === 0 ? "paused" : `\xD7${Math.round(rate).toLocaleString("en-US")}`;
      const capLines = [];
      if (milkyShown > 0.02) capLines.push({ text: MILKY_WAY_CREDIT, color: "rgba(140,155,178,0.7)" });
      if (moonPatchDrewThisFrame && moonCreditOn && patchCreditText) {
        capLines.push({ text: patchCreditText, color: "rgba(140,155,178,0.7)" });
      }
      if (moonGlobeDrew && moonGlobe && moonD.discPx >= 160) {
        capLines.push({ text: moonGlobe.credit(), color: "rgba(140,155,178,0.7)" });
      }
      const amberHi = "rgba(251,178,76,0.9)";
      const amberLo = "rgba(251,178,76,0.6)";
      const grayHi = "rgba(160,175,198,0.8)";
      const grayLo = "rgba(140,155,178,0.65)";
      if (trueNow) {
        const timeNote = rate !== 1 ? ` \xB7 time ${rateStr}` : "";
        if (w < 700) {
          capLines.push(
            { text: "TRUE SCALE \u2014 real ephemeris positions & sizes", color: grayHi },
            { text: "the camera does the compressing \xB7 sub-pixel bodies get markers", color: grayLo },
            { text: `Schlyter/van Flandern (~arcmin) \xB7 Moon phase real${timeNote}`, color: grayLo }
          );
        } else {
          capLines.push(
            { text: "TRUE SCALE \u2014 real ephemeris positions & sizes \xB7 the camera does the compressing", color: grayHi },
            { text: `markers flag bodies smaller than a pixel \xB7 Schlyter/van Flandern (~arcmin) \xB7 Moon phase real${timeNote}`, color: grayLo }
          );
        }
      } else if (w < 700) {
        capLines.push(
          { text: "distances/sizes compressed for visibility", color: amberHi },
          { text: "\u2014 labels always show real values", color: amberHi },
          { text: `compression ${Math.round(scaleSt.c * 100)}% \xB7 size \xD7${Math.round(scaleSt.s)} \xB7 Sun cap \xD7${SUN_SIZE_MULT_CAP} \xB7 time ${rateStr} \xB7 Earth + Moon true`, color: amberLo }
        );
      } else {
        capLines.push(
          { text: "distances/sizes compressed for visibility \u2014 labels always show real values", color: amberHi },
          { text: `compression ${Math.round(scaleSt.c * 100)}% \xB7 body size \xD7${Math.round(scaleSt.s)} \xB7 Sun cap \xD7${SUN_SIZE_MULT_CAP} \xB7 time ${rateStr} \xB7 Earth + Moon always true \xB7 Schlyter/van Flandern (~arcmin)`, color: amberLo }
        );
      }
      capLines.forEach((line, i) => {
        plate(16, h - 16 - (capLines.length - 1 - i) * 14, line.text);
        ctx.fillStyle = overMoon ? line.color.replace(/[\d.]+\)$/, "1)") : line.color;
        ctx.fillText(line.text, 16, h - 16 - (capLines.length - 1 - i) * 14);
      });
      let scaleBarOut = null;
      {
        const barId = flight ? flight.toId : focusId;
        const focusForBar = drawn.find((d) => d.id === barId);
        if (focusForBar) {
          const mpp = Math.max(1e-9, (!flight && overGround(barId) ? dist - pivotR(barId, dir) : focusForBar.distM - radiusM(barId)) / kNow);
          const bar = spaceScaleBar(mpp, getUnits());
          scaleBarOut = bar;
          const bx = 16;
          const by = h - 16 - capLines.length * 14 - 12;
          ctx.fillStyle = "rgba(5,10,19,0.6)";
          ctx.fillRect(bx - 4, by - 20, bar.widthPx + 8, 24);
          ctx.strokeStyle = "rgba(102,128,160,0.5)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(bx + 0.5, by - 6);
          ctx.lineTo(bx + 0.5, by + 0.5);
          ctx.lineTo(bx + bar.widthPx - 0.5, by + 0.5);
          ctx.lineTo(bx + bar.widthPx - 0.5, by - 6);
          ctx.stroke();
          ctx.fillStyle = "rgba(170,185,205,0.9)";
          ctx.fillText(bar.label, bx + 4, by - 10);
        }
      }
      const seam = opts.getMapSeam();
      const earth = drawn.find((d) => d.id === anchorDef.id);
      const mapDisc = mapGlobeDiscPx(seam.zoom, seam.centerLatDeg);
      let anchorOut = null;
      const anchorBlocked = anchorSightlineBlocked(
        camPos,
        pos[anchorDef.id],
        drawn.filter((d) => d.id !== anchorDef.id && (!d.behind || d.id === "moon" && moonNear) && d.layoutDistM < earth.layoutDistM).map((d) => ({ pos: pos[d.id], radiusM: radiusM(d.id) }))
      );
      if (!earth.behind && Number.isFinite(earth.p.x) && !anchorBlocked) {
        const cssScale = earth.discPx / mapDisc;
        const opacity = mapAnchorOpacity(earth.discPx);
        const exitArmed = seamExitArmed(!!flight, !!flight?.exitOnArrival, focusId === anchorDef.id);
        const sub_ = subCameraLatLon(norm32(sub2(camPos, pos[anchorDef.id])), timeMs);
        const anchor = {
          visible: Math.abs(earth.p.x - cx) < w * 2 && Math.abs(earth.p.y - cy) < h * 2,
          dxPx: earth.p.x - cx,
          dyPx: earth.p.y - cy,
          // armed: clamp at the seam (no overshoot flash); unarmed: TRUE size
          scale: exitArmed ? Math.min(cssScale, 1) : cssScale,
          // real roll of Earth's north under the ecliptic-up camera (up to
          // ±23.44°) keeps the live map glued to the tilted Earth; on the
          // ARMED approach it blends to 0 so the seam handback (transform
          // reset) lands north-up with no snap — see seamRollBlendFactor.
          rollDeg: northRollDeg(basis, axis) * seamRollBlendFactor(cssScale, exitArmed),
          opacity
        };
        opts.applyEarthAnchor(anchor);
        anchorOut = { ...anchor, subLatDeg: sub_.latDeg, subLonDeg: sub_.lonDeg };
        const now = performance.now();
        if (opacity > 0.05 && now - lastRecenterAt > 200 && (Math.abs(sub_.latDeg - lastRecenterLat) > 1.5 || Math.abs((sub_.lonDeg - lastRecenterLon + 540) % 360 - 180) > 1.5)) {
          lastRecenterAt = now;
          lastRecenterLat = sub_.latDeg;
          lastRecenterLon = sub_.lonDeg;
          opts.recenterMap(Math.max(-85, Math.min(85, sub_.latDeg)), sub_.lonDeg);
        }
        if (cssScale > 1.0001 && exitArmed && !exited) {
          exited = true;
          opts.onExitToMap();
        }
      } else {
        opts.applyEarthAnchor({ visible: false, dxPx: 0, dyPx: 0, scale: 1, rollDeg: 0, opacity: 0 });
      }
      if (moonPatchDrewThisFrame) moonPatchOn = true;
      else if (moonPatchOn) {
        moonPatchOn = false;
        evictBodyPatch();
      }
      renderMsLast = performance.now() - t0;
      lastState = {
        timeMs,
        focusId,
        distM: dist,
        focusOffM: { x: focusOff.x, y: focusOff.y, z: focusOff.z },
        tiltDeg: tiltDeg * (flight ? 1 : tiltWeight(dist, radiusM(focusId))),
        headingDeg,
        scale: { c: scaleSt.c, s: scaleSt.s },
        flying: !!flight,
        animating: !!flight || performance.now() - lastInputAt < 200 || Math.abs(orbitVelYaw) > ORBIT_INERTIA_EPS_DEG || Math.abs(orbitVelPitch) > ORBIT_INERTIA_EPS_DEG || zoomEaseActive() || moonGlobeBusy,
        renderMsLast,
        markers,
        scaleBar: scaleBarOut,
        orbitPaths: { on: orbitsOn2, ready: orbitCache.size, total: orbitTotal },
        milkyWay: { on: milkyOn, opacity: milkyShown, target: milkyTarget },
        starfield: {
          on: starsOn,
          opacity: starsShown,
          target: starTarget,
          loaded: !!starCat,
          count: starCat ? starCat.count : 0,
          rendered: starRendered,
          msLast: starMsLast
        },
        eclipticGrid: gridOn,
        motionTrails: trailsOn,
        bodyLabels: labelsOn,
        // B6: realistic (physically-lit) vs even-lit inspection mode.
        realisticLighting: realistic,
        textures: {
          ...texman.stats(),
          spriteBuildMsMax,
          lutBuildMsMax,
          skyMsLast,
          texturedThisFrame: texturedIds.slice()
        },
        labelRects,
        siteRects,
        anchor: anchorOut,
        bodies: drawn.map((d) => ({
          id: d.id,
          name: defById.get(d.id).name,
          screenX: d.p.x,
          screenY: d.p.y,
          discPx: d.discPx,
          behind: d.behind,
          // true ⇔ this body's marker was actually DRAWN this frame (in front,
          // inside the render margin, sub-threshold) — the render truth,
          // never a recomputation that could drift from it
          marker: markerIds.has(d.id),
          litFraction: d.lit,
          // B6 eclipse/umbra: direct-sunlight factor from real geometry (1 =
          // fully sunlit, 0 = total umbra) — < 1 ⇒ this body is being eclipsed
          // by its parent at the sim-clock instant (a lunar eclipse for the Moon).
          sunlitFactor: eclipseFactor(d.id, posT),
          distM: d.distM,
          layoutDistM: d.layoutDistM,
          // B3 rotation state (IAU pole + W at the sim-clock instant) — the
          // orientation truth B4/B5 surfaces will render from
          axisEcl: hasRotationModel(d.id) ? axisEclOfDate(d.id, timeMs) : null,
          primeMeridianDeg: hasRotationModel(d.id) ? primeMeridianDeg(d.id, timeMs) : null,
          insideParent: insideParent.has(d.id)
        })),
        moonPatch: (() => {
          const mgr = patchBodyId ? bodyTileManagers.get(patchBodyId) : null;
          const st = mgr ? mgr.stats() : { z: null, tiles: 0, bytes: 0, maxChunkMs: 0 };
          const nacMgr = nacActiveSiteId ? nacTileManagers.get(nacActiveSiteId) : null;
          const nst = nacMgr ? nacMgr.stats() : null;
          return {
            active: moonPatchDrewThisFrame,
            full: moonPatchFullThisFrame,
            // which rocky body's surface is streaming (Moon/Mars/Mercury/Venus)
            body: patchBodyId,
            mosaicZ: st.z,
            mosaicTiles: st.tiles,
            tileBytes: st.bytes,
            patchMsMax: moonPatchMsMax,
            tileChunkMsMax: st.maxChunkMs,
            credited: moonPatchDrewThisFrame && moonCreditOn,
            // NAC site tier (null site = WAC only): honest resolution readout
            nacSite: nacActiveSiteId,
            nacZ: nst ? nst.z : null,
            nacTiles: nst ? nst.tiles : 0,
            nacBytes: nst ? nst.bytes : 0
          };
        })(),
        moonGlobe: { drew: moonGlobeDrew, scale: moonScale, ...moonGlobe ? moonGlobe.stats() : {} }
      };
    }
    let rafId = 0;
    let lastInputAt = 0;
    function kick() {
      if (rafId || disposed || exited) return;
      const loop = () => {
        rafId = 0;
        if (disposed || exited) return;
        governMoonScale();
        if (!dragging && (Math.abs(orbitVelYaw) > ORBIT_INERTIA_EPS_DEG || Math.abs(orbitVelPitch) > ORBIT_INERTIA_EPS_DEG)) {
          zoomHold = null;
          const y = orbitInertiaStep(orbitVelYaw);
          const p = orbitInertiaStep(orbitVelPitch);
          applyOrbit(y.stepDeg, p.stepDeg);
          orbitVelYaw = y.velDeg;
          orbitVelPitch = p.velDeg;
        }
        if (!flight) advanceZoomEase();
        draw();
        const coasting = Math.abs(orbitVelYaw) > ORBIT_INERTIA_EPS_DEG || Math.abs(orbitVelPitch) > ORBIT_INERTIA_EPS_DEG;
        const moving = !!flight || coasting || zoomEaseActive() || performance.now() - lastInputAt < 200;
        if (moving || moonGlobeBusy || milkyEasePending || starEasePending || skyRenderPending) {
          rafId = requestAnimationFrame(loop);
        } else {
          lastLoopAt = 0;
          if (moonGlobeDrew && moonScale < 1) {
            moonScale = 1;
            draw();
          }
        }
      };
      rafId = requestAnimationFrame(loop);
    }
    function governMoonScale() {
      const now = performance.now();
      const gap = lastLoopAt ? now - lastLoopAt : 0;
      lastLoopAt = now;
      if (!moonGlobeOn() || gap <= 0 || gap > 250) return;
      gapEma += (gap - gapEma) * 0.12;
      if (gapEma > 24 && moonScale > MOON_SCALE_MIN) {
        moonScale = Math.max(MOON_SCALE_MIN, moonScale - 0.15);
        gapEma = 18;
      } else if (gapEma < 17.5 && moonScale < 1) {
        moonScale = Math.min(1, moonScale + 0.05);
        gapEma = 18.5;
      }
    }
    function turnWithMoon() {
      if (focusId !== "moon" || flight) {
        moonSpinW = null;
        return;
      }
      const w = primeMeridianDeg("moon", timeMs);
      const dw = moonSpinW === null ? 0 : (w - moonSpinW + 540) % 360 - 180;
      moonSpinW = w;
      if (!dw) return;
      const part = dw * tiltWeight(dist, radiusM("moon"));
      if (!part) return;
      const Z = norm32(axisEclOfDate("moon", timeMs));
      dir = rotateAbout(dir, Z, part);
      if (zoomHold) zoomHold.g = rotateAbout(zoomHold.g, Z, part);
    }
    function zoomEaseActive() {
      if (overGround(focusId)) {
        const R = pivotR(focusId, dir);
        return Math.abs(Math.log(Math.max(1, dist - R) / Math.max(1, distTarget - R))) > 4e-3;
      }
      const dr = dist > 0 && distTarget > 0 ? Math.abs(Math.log(dist / distTarget)) : 0;
      const fx = focusOff.x - focusOffTarget.x;
      const fy = focusOff.y - focusOffTarget.y;
      const fz = focusOff.z - focusOffTarget.z;
      const fd = Math.hypot(fx, fy, fz);
      return dr > 4e-3 || fd > radiusM(focusId) * 1e-4;
    }
    function advanceZoomEase() {
      if (overGround(focusId)) {
        const floor = floorDistM(focusId, dir);
        if (distTarget < floor) distTarget = floor;
        const R = pivotR(focusId, dir);
        if (!zoomEaseActive()) {
          dist = distTarget;
          zoomHold = null;
          return;
        }
        dist = R + smoothZoomStep(Math.max(1, dist - R), Math.max(1, distTarget - R), ZOOM_EASE_ALPHA);
        if (zoomHold) dir = holdGround(surfacePose(), R, CAMERA_UP_ECL, liveK(), zoomHold.dx, zoomHold.dy, zoomHold.g).n;
        return;
      }
      if (!zoomEaseActive()) {
        dist = distTarget;
        focusOff = focusOffTarget;
        return;
      }
      dist = smoothZoomStep(dist, distTarget, ZOOM_EASE_ALPHA);
      focusOff = v32(
        focusOff.x + (focusOffTarget.x - focusOff.x) * ZOOM_EASE_ALPHA,
        focusOff.y + (focusOffTarget.y - focusOff.y) * ZOOM_EASE_ALPHA,
        focusOff.z + (focusOffTarget.z - focusOff.z) * ZOOM_EASE_ALPHA
      );
    }
    const liveK = () => perspectiveScalePx(fovDeg, cssSize().h);
    const surfacePose = () => ({ n: dir, dist, tiltDeg: poseNow().tilt, headingDeg });
    function clampDist(d) {
      return Math.min(MAX_CAMERA_DISTANCE_M, Math.max(floorDistM(focusId, dir), d));
    }
    function stepDist(d, g) {
      return surfaceRelativeStep(d, pivotR(focusId, dir), g);
    }
    function liveCamera() {
      const pos = layoutNow(timeMs);
      const center = pos[focusId];
      const pose = poseNow();
      return { camPos: add2(center, pose.off), basis: pose.basis, k: liveK(), center };
    }
    function cursorHitOffset(mx, my) {
      const { camPos, basis, k, center } = liveCamera();
      const { w, h } = cssSize();
      const rd = screenRayDir(mx, my, k, w / 2, h / 2, basis);
      const hit = raycastSphere(camPos, rd, center, radiusM(focusId));
      return hit ? sub2(hit, center) : null;
    }
    function wheelZoom(deltaY, mx, my) {
      if (exited) return;
      cancelFlight();
      const g = zoomStepFactor(deltaY);
      distTarget = clampDist(stepDist(distTarget, g));
      if (focusId === anchorDef.id) {
        kick();
        return;
      }
      if (overGround(focusId)) {
        const { w, h } = cssSize();
        const dx = mx - w / 2;
        const dy = h / 2 - my;
        const R = pivotR(focusId, dir);
        const gHit = g < 1 || dist - R < 0.5 * R ? groundUnder(surfacePose(), R, CAMERA_UP_ECL, liveK(), dx, dy) : null;
        zoomHold = gHit ? { g: gHit, dx, dy } : null;
        kick();
        return;
      }
      const maxOff = PAN_MAX_OFFSET_RADII * radiusM(focusId);
      if (g < 1) {
        const hit = cursorHitOffset(mx, my);
        if (hit && Number.isFinite(hit.x + hit.y + hit.z)) {
          focusOffTarget = cursorPullOffset(focusOffTarget, hit, (1 - g) * CURSOR_PULL_GAIN, maxOff);
        }
      } else if (g > 1) {
        focusOffTarget = cursorPullOffset(focusOffTarget, v32(0, 0, 0), (1 - 1 / g) * CURSOR_PULL_GAIN, maxOff);
      }
      kick();
    }
    function nudge(deltaY) {
      if (exited) return;
      cancelFlight();
      zoomHold = null;
      distTarget = clampDist(stepDist(distTarget, zoomStepFactor(deltaY)));
      kick();
    }
    const onWheel = (e) => {
      e.preventDefault();
      lastInputAt = performance.now();
      const rect = container.getBoundingClientRect();
      wheelZoom(e.deltaY, e.clientX - rect.left, e.clientY - rect.top);
    };
    const pointers = /* @__PURE__ */ new Map();
    let pinchDist = 0;
    let pinchCx = 0;
    let pinchCy = 0;
    let dragMoved = 0;
    let dragging = false;
    let panMode = false;
    let orbitVelYaw = 0;
    let orbitVelPitch = 0;
    const DRAG_DEG_PER_PX = 0.25;
    let two = null;
    function applyOrbit(yawDeg, pitchDeg) {
      const axis = CAMERA_UP_ECL;
      const b = camBasis(dir, axis);
      let nd = rotateAbout(dir, axis, yawDeg);
      nd = rotateAbout(nd, b.r, pitchDeg);
      const nearGround = overGround(focusId) && tiltWeight(dist, radiusM(focusId)) > 0;
      const { dotHi, dotLo } = nearGround ? { dotHi: NEAR_POLE_DOT, dotLo: -NEAR_POLE_DOT } : polarClampDots(lockHorizon);
      const d = dot5(nd, axis);
      const d0 = dot5(dir, axis);
      if ((d >= dotLo || d > d0) && (d <= dotHi || d < d0)) dir = norm32(nd);
      else dir = norm32(rotateAbout(dir, axis, yawDeg));
    }
    function leanBy(dxPx, dyPx) {
      tiltDeg = Math.max(0, Math.min(MAX_TILT_DEG, tiltDeg - dyPx * 0.5));
      headingDeg = (headingDeg + dxPx * 0.8 + 540) % 360 - 180;
    }
    function twoFingers(a, b) {
      if (!two) return;
      const d2 = Math.hypot(a.x - b.x, a.y - b.y);
      const cx2 = (a.x + b.x) / 2;
      const cy2 = (a.y + b.y) / 2;
      const ang = Math.atan2(b.y - a.y, b.x - a.x) * RAD4;
      const wrap = (v) => (v + 540) % 360 - 180;
      if (two.mode === "?") {
        const spread = Math.abs(d2 - two.d0);
        const twist = Math.abs(wrap(ang - two.a0)) * d2 / RAD4 / 2;
        const rise = Math.abs(cy2 - two.cy0);
        if (Math.max(spread, twist, rise, Math.abs(cx2 - two.cx0)) < 8) return;
        two.mode = canTilt() && rise > 1.4 * Math.max(spread, twist) && rise > Math.abs(cx2 - two.cx0) ? "tilt" : "zoom";
        two.ang = ang;
        pinchDist = d2;
        pinchCy = cy2;
        return;
      }
      if (two.mode === "tilt") {
        leanBy(0, cy2 - pinchCy);
      } else {
        if (pinchDist > 0 && d2 > 0) dist = clampDist(stepDist(dist, pinchDist / d2));
        distTarget = dist;
        if (canTilt()) headingDeg = wrap(headingDeg - wrap(ang - two.ang));
        const { w, h } = cssSize();
        const rect = container.getBoundingClientRect();
        const dx = cx2 - rect.left - w / 2;
        const dy = h / 2 - (cy2 - rect.top);
        const R = pivotR(focusId, dir);
        if (two.g) dir = holdGround(surfacePose(), R, CAMERA_UP_ECL, liveK(), dx, dy, two.g).n;
        else two.g = groundUnder(surfacePose(), R, CAMERA_UP_ECL, liveK(), dx, dy);
      }
      two.ang = ang;
      pinchDist = d2;
      pinchCy = cy2;
    }
    function panOffsetBy(dxPx, dyPx) {
      const basis = camBasis(dir, CAMERA_UP_ECL);
      const k = perspectiveScalePx(fovDeg, cssSize().h);
      const maxOff = PAN_MAX_OFFSET_RADII * radiusM(focusId);
      focusOff = panOffset(focusOff, dxPx, dyPx, basis, dist / k, maxOff);
      focusOffTarget = focusOff;
    }
    const onPointerDown = (e) => {
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      dragMoved = 0;
      dragging = pointers.size === 1;
      panMode = pointers.size === 1 && (e.button === 2 || e.shiftKey);
      orbitVelYaw = 0;
      orbitVelPitch = 0;
      if (pointers.size === 2) {
        const [a, b] = Array.from(pointers.values());
        pinchDist = Math.hypot(a.x - b.x, a.y - b.y);
        pinchCx = (a.x + b.x) / 2;
        pinchCy = (a.y + b.y) / 2;
        two = null;
      }
      zoomHold = null;
    };
    const onPointerMove = (e) => {
      const prev = pointers.get(e.pointerId);
      if (!prev) return;
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      lastInputAt = performance.now();
      if (pointers.size === 2) {
        dragging = false;
        const [a, b] = Array.from(pointers.values());
        const d2 = Math.hypot(a.x - b.x, a.y - b.y);
        const cx2 = (a.x + b.x) / 2;
        const cy2 = (a.y + b.y) / 2;
        cancelFlight();
        if (overGround(focusId)) {
          if (!two) {
            const { w, h } = cssSize();
            const rect = container.getBoundingClientRect();
            two = {
              mode: "?",
              d0: d2,
              a0: Math.atan2(b.y - a.y, b.x - a.x) * RAD4,
              ang: 0,
              cx0: cx2,
              cy0: cy2,
              g: groundUnder(surfacePose(), pivotR(focusId, dir), CAMERA_UP_ECL, liveK(), cx2 - rect.left - w / 2, h / 2 - (cy2 - rect.top))
            };
          }
          twoFingers(a, b);
          kick();
          return;
        }
        if (pinchDist > 0 && d2 > 0) {
          dist = clampDist(stepDist(dist, pinchDist / d2));
          distTarget = dist;
        }
        panOffsetBy(cx2 - pinchCx, cy2 - pinchCy);
        pinchDist = d2;
        pinchCx = cx2;
        pinchCy = cy2;
        kick();
        return;
      }
      dragMoved += Math.abs(dx) + Math.abs(dy);
      if (dragMoved < 3) return;
      cancelFlight();
      if (panMode && canTilt()) {
        leanBy(dx, dy);
        orbitVelYaw = 0;
        orbitVelPitch = 0;
        kick();
        return;
      }
      if (panMode && !overGround(focusId)) {
        panOffsetBy(dx, dy);
        orbitVelYaw = 0;
        orbitVelPitch = 0;
        kick();
        return;
      }
      const turn = overGround(focusId) ? dragToTurn(dx, dy, surfacePose(), pivotR(focusId, dir), liveK(), CAMERA_UP_ECL) : { yaw: -dx * DRAG_DEG_PER_PX, pitch: -dy * DRAG_DEG_PER_PX };
      const { yaw, pitch } = turn;
      applyOrbit(yaw, pitch);
      orbitVelYaw = yaw;
      orbitVelPitch = pitch;
      kick();
    };
    const onPointerUp = (e) => {
      pointers.delete(e.pointerId);
      pinchDist = 0;
      two = null;
      if (pointers.size === 0) {
        dragging = false;
        if (Math.abs(orbitVelYaw) > ORBIT_INERTIA_EPS_DEG || Math.abs(orbitVelPitch) > ORBIT_INERTIA_EPS_DEG) kick();
      }
    };
    const siteArrival = (site, R) => {
      ensureMoonGlobe();
      return moonGlobe ? { toDist: R + moonGlobe.heightM(site.lon, site.lat) + SITE_ARRIVAL_ALT_M, toTilt: SITE_ARRIVAL_TILT_DEG } : { toDist: Math.max(MIN_ZOOM_RADII * R, 1.35 * R) };
    };
    const flyToSiteImpl = (siteId) => {
      const site = LUNAR_SITES.find((s) => s.id === siteId);
      if (!site) return;
      const Zs = norm32(axisEclOfDate("moon", timeMs));
      const Xs = norm32(equatorNodeDirEclOfDate("moon", timeMs));
      const Ys = norm32(cross3(Zs, Xs));
      const n = normalFromLonLat(site.lon, site.lat, Xs, Ys, Zs, primeMeridianDeg("moon", timeMs));
      const R = radiusM("moon");
      beginFlight("moon", { toDir: n, ...siteArrival(site, R), siteClaim: true });
      opts.onFocusSite?.(siteId);
    };
    const onClick = (e) => {
      if (dragMoved >= 4 || exited || !lastState) return;
      const rect = container.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      for (const sr of lastState.siteRects || []) {
        if (Math.hypot(mx - sr.x, my - sr.y) <= sr.r) {
          flyToSiteImpl(sr.id);
          return;
        }
      }
      for (const lr of lastState.labelRects) {
        if (mx >= lr.x - 2 && mx <= lr.x + lr.w + 2 && my >= lr.y - 2 && my <= lr.y + lr.h + 2) {
          if (lr.id === anchorDef.id) flyHome();
          else if (lr.id !== focusId || flight) beginFlight(lr.id);
          return;
        }
      }
      const hits = lastState.bodies.filter((b) => !b.behind && Number.isFinite(b.screenX)).sort((a, b) => a.layoutDistM - b.layoutDistM);
      for (const b of hits) {
        const r = Math.max(b.discPx / 2, 10);
        if (Math.hypot(mx - b.screenX, my - b.screenY) <= r + 4) {
          if (b.id === anchorDef.id) flyHome();
          else if (b.id !== focusId || flight) beginFlight(b.id);
          return;
        }
      }
      if (!flight && overGround(focusId) && cursorHitOffset(mx, my)) return;
      if (!flight && focusId !== sunDef.id && focusId !== anchorDef.id) {
        const posL = layoutNow(timeMs);
        const cam = add2(posL[focusId], poseNow().off);
        tiltDeg = 0;
        headingDeg = 0;
        zoomHold = null;
        const pose = reanchorPose(cam, posL[sunDef.id], MIN_DISTANCE_RADII * radiusM(sunDef.id));
        focusId = sunDef.id;
        dir = pose.dir;
        dist = pose.dist;
        focusOff = v32(0, 0, 0);
        focusOffTarget = v32(0, 0, 0);
        distTarget = dist;
        opts.onFocusBody?.(null);
        kick();
      }
    };
    const onContextMenu = (e) => {
      e.preventDefault();
    };
    container.addEventListener("wheel", onWheel, { passive: false });
    container.addEventListener("pointerdown", onPointerDown);
    container.addEventListener("pointermove", onPointerMove);
    container.addEventListener("pointerup", onPointerUp);
    container.addEventListener("pointercancel", onPointerUp);
    container.addEventListener("click", onClick);
    container.addEventListener("contextmenu", onContextMenu);
    let ro = null;
    if (typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver(() => draw());
      ro.observe(container);
    }
    function flyHome() {
      if (exited) return;
      cancelFlight();
      const seam = opts.getMapSeam();
      const target = distanceForDiscPx(
        radiusM(anchorDef.id),
        mapGlobeDiscPx(seam.zoom, seam.centerLatDeg) + 0.5,
        // land just inside the seam
        perspectiveScalePx(fovDeg, cssSize().h)
      );
      const pos = layoutNow(timeMs);
      const camNow = add2(pos[focusId], poseNow().off);
      const homeDir = norm32(sub2(camNow, pos[anchorDef.id]));
      beginFlight(anchorDef.id, { toDir: homeDir, toDist: target, exitOnArrival: true });
    }
    draw();
    return {
      setTime(dateMs) {
        timeMs = dateMs;
        draw();
      },
      render() {
        draw();
      },
      flyTo(id) {
        if (exited || !defById.has(id)) return;
        if (id === anchorDef.id) return flyHome();
        beginFlight(id);
      },
      flyToSite(siteId) {
        flyToSiteImpl(siteId);
      },
      flyHome,
      nudgeZoom(deltaY) {
        lastInputAt = performance.now();
        nudge(deltaY);
      },
      setScale(st) {
        const ns = clampScaleState(st);
        if (ns.c === scaleSt.c && ns.s === scaleSt.s) return;
        scaleSt = ns;
        lastInputAt = performance.now();
        kick();
      },
      setOrbitPaths(on) {
        if (on === orbitsOn2) return;
        orbitsOn2 = on;
        lastInputAt = performance.now();
        kick();
      },
      setApolloSites(on) {
        if (on === apolloSitesOn) return;
        apolloSitesOn = on;
        lastInputAt = performance.now();
        kick();
      },
      setMilkyWay(on) {
        if (on === milkyOn) return;
        milkyOn = on;
        lastInputAt = performance.now();
        kick();
      },
      setStars(on) {
        if (on === starsOn) return;
        starsOn = on;
        if (on) ensureStars();
        lastInputAt = performance.now();
        kick();
      },
      projectSkyRaDec(raDeg, decDeg) {
        if (!lastState) draw();
        if (!lastBasis) return { x: NaN, y: NaN, front: false };
        const ra = raDeg * DEG7;
        const dec = decDeg * DEG7;
        const eq = v32(Math.cos(dec) * Math.cos(ra), Math.cos(dec) * Math.sin(ra), Math.sin(dec));
        const e = eqToEclDir(eq, timeMs);
        return projectStarScreen(e, lastBasis, lastK, lastCx, lastCy);
      },
      setEclipticGrid(on) {
        if (on === gridOn) return;
        gridOn = on;
        lastInputAt = performance.now();
        kick();
      },
      setLockHorizon(on) {
        if (on === lockHorizon) return;
        lockHorizon = on;
        lastInputAt = performance.now();
        kick();
      },
      setMotionTrails(on) {
        if (on === trailsOn) return;
        trailsOn = on;
        lastInputAt = performance.now();
        kick();
      },
      setBodyLabels(on) {
        if (on === labelsOn) return;
        labelsOn = on;
        lastInputAt = performance.now();
        kick();
      },
      setRealisticLighting(on) {
        if (on === realistic) return;
        realistic = on;
        lastInputAt = performance.now();
        kick();
      },
      getBodyCard(id) {
        return bodyCardInfo(id, timeMs);
      },
      getState() {
        if (!lastState) draw();
        return lastState;
      },
      dispose() {
        if (disposed) return;
        disposed = true;
        if (rafId) cancelAnimationFrame(rafId);
        rafId = 0;
        if (orbitJob) {
          clearTimeout(orbitJob);
          orbitJob = null;
        }
        try {
          ro?.disconnect();
        } catch {
        }
        container.removeEventListener("wheel", onWheel);
        container.removeEventListener("pointerdown", onPointerDown);
        container.removeEventListener("pointermove", onPointerMove);
        container.removeEventListener("pointerup", onPointerUp);
        container.removeEventListener("pointercancel", onPointerUp);
        container.removeEventListener("click", onClick);
        container.removeEventListener("contextmenu", onContextMenu);
        spriteCache.clear();
        lutCache.clear();
        upgrade = null;
        if (upgradeTimer) {
          clearTimeout(upgradeTimer);
          upgradeTimer = null;
        }
        skyCanvas = null;
        skyRays = null;
        skyWork = null;
        skyReadyKey = "";
        skyWorkKey = "";
        skyRenderPending = false;
        ringBands = null;
        try {
          starAbort.abort();
        } catch {
        }
        starCanvas = null;
        starCat = null;
        starEclDir = null;
        starSizeArr = null;
        starAlphaArr = null;
        if (mpTimer) {
          clearTimeout(mpTimer);
          mpTimer = null;
        }
        for (const m of bodyTileManagers.values()) m.dispose();
        bodyTileManagers.clear();
        for (const m of Array.from(nacTileManagers.values())) m.dispose();
        nacTileManagers.clear();
        moonGlobe?.dispose();
        moonGlobe = null;
        patchBodyId = null;
        mpFull = null;
        mpFast = null;
        mpBuilding = null;
        texman.dispose();
        opts.applyEarthAnchor(null);
        try {
          canvas.remove();
        } catch {
        }
      }
    };
  }
  return __toCommonJS(e_exports);
})();
