// probe_paths: the paths the probes flew, from NASA/JPL Horizons, as small files the space view loads one at a time.
//   node scripts/space/probe_paths.mjs [dir of saved Horizons answers]
// Without a directory it asks Horizons itself, one leg after the other as JPL wishes. With one, every *.txt in it is an
// answer of the API (format=text, vectors, CSV) and is matched to its leg by craft, centre and first day.
// probe_list.json says which legs there are. Run it again when a mission changes its plan or a file nears `goodUntil`
// (the test probes.test.ts fails 60 days before).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url)), OUT = path.join(HERE, "../../client/public/space/probes/paths");
const { legs } = JSON.parse(fs.readFileSync(path.join(HERE, "probe_list.json"), "utf8"));
const CENTRE = { sun: "500@10", mercury: "500@199", venus: "500@299", jupiter: "500@599", saturn: "500@699" };
const GM = { sun: 1.32712440018e11, mercury: 22031.87, venus: 324858.59, jupiter: 1.26686534e8, saturn: 3.7931206e7 };
const J2000 = Date.UTC(2000, 0, 1, 12), jd = (d) => J2000 + (d - 2451545) * 86_400_000;

export function parse(text) {
  const a = text.indexOf("$$SOE"), b = text.indexOf("$$EOE");
  if (a < 0) return null;
  // the times are TDB, about a minute ahead of UTC: at the speed of these craft less than a pixel at any zoom
  return text.slice(a + 5, b).trim().split("\n").map((l) => { const c = l.split(","); return [jd(+c[0]), +c[2], +c[3], +c[4], +c[5], +c[6], +c[7]]; });
}
export function cubic(a, b, t) {
  const h = (b[0] - a[0]) / 1000, u = (t - a[0]) / 1000 / h, u2 = u * u, u3 = u2 * u, p = 2 * u3 - 3 * u2 + 1, q = 3 * u2 - 2 * u3, v = (u3 - 2 * u2 + u) * h, w = (u3 - u2) * h;
  return [0, 1, 2].map((k) => p * a[1 + k] + q * b[1 + k] + v * a[4 + k] + w * b[4 + k]);
}
/** a row carried along its own orbit by dt seconds (universal variables). */
export function kepler(r, dt, mu) {
  const R = Math.hypot(r[1], r[2], r[3]), V2 = r[4] ** 2 + r[5] ** 2 + r[6] ** 2, rv = (r[1] * r[4] + r[2] * r[5] + r[3] * r[6]) / Math.sqrt(mu), al = 2 / R - V2 / mu;
  const C = (z) => (z > 1e-6 ? (1 - Math.cos(Math.sqrt(z))) / z : z < -1e-6 ? (Math.cosh(Math.sqrt(-z)) - 1) / -z : 0.5 - z / 24), S = (z) => (z > 1e-6 ? (Math.sqrt(z) - Math.sin(Math.sqrt(z))) / Math.sqrt(z) ** 3 : z < -1e-6 ? (Math.sinh(Math.sqrt(-z)) - Math.sqrt(-z)) / Math.sqrt(-z) ** 3 : 1 / 6 - z / 120);
  const T = Math.sqrt(mu) * dt;
  let x = T * Math.max(Math.abs(al), 0.1 / R), n = 0;
  for (; n < 80; n++) { const z = al * x * x, c = C(z), s = S(z), F = rv * x * x * c + (1 - al * R) * x ** 3 * s + R * x - T, D = rv * x * (1 - z * s) + (1 - al * R) * x * x * c + R, d = F / D; x -= d; if (Math.abs(d) < 1e-9 * Math.max(1, Math.abs(x))) break; }
  const z = al * x * x, c = C(z), s = S(z), f = 1 - (x * x / R) * c, g = dt - (x ** 3 / Math.sqrt(mu)) * s, p = [0, 1, 2].map((k) => f * r[1 + k] + g * r[4 + k]), P = Math.hypot(...p), fd = (Math.sqrt(mu) / (P * R)) * x * (z * s - 1), gd = 1 - (x * x / P) * c;
  return [r[0] + dt * 1000, ...p, ...[0, 1, 2].map((k) => fd * r[1 + k] + gd * r[4 + k])];
}
/** close to a body an hour is a third of the way round: rows from the orbit itself go in between JPL's. */
function fill(rows, mu, tol) {
  const out = [rows[0]];
  const add = (a, b, deep) => {
    const h = (b[0] - a[0]) / 1000, m = [kepler(a, h / 2, mu), kepler(b, -h / 2, mu)], mid = m[0].map((v, k) => (v + m[1][k]) / 2), c = cubic(a, b, mid[0]);
    if (deep < 6 && Math.hypot(c[0] - mid[1], c[1] - mid[2], c[2] - mid[3]) > tol(Math.hypot(mid[1], mid[2], mid[3])) / 4) { add(a, mid, deep + 1); add(mid, b, deep + 1); } else out.push(b);
  };
  for (let i = 1; i < rows.length; i++) add(rows[i - 1], rows[i], 0);
  return out;
}
/** leave out every row the cubic gives back by itself. */
export function thin(rows, tol) {
  const out = [rows[0]], ok = (i, j) => { for (let k = i + 1; k < j; k++) { const r = rows[k], c = cubic(rows[i], rows[j], r[0]); if (Math.hypot(c[0] - r[1], c[1] - r[2], c[2] - r[3]) > tol(Math.hypot(r[1], r[2], r[3]))) return false; } return true; };
  for (let i = 0; i < rows.length - 1;) { let j = i + 1, s = 1; while (j + s < rows.length && ok(i, j + s)) { j += s; s *= 2; } for (; s >= 1; s >>= 1) if (j + s < rows.length && ok(i, j + s)) j += s; out.push(rows[j]); i = j; }
  return out;
}

async function answers(dir) {
  if (dir) return fs.readdirSync(dir).filter((f) => f.endsWith(".txt")).map((f) => fs.readFileSync(path.join(dir, f), "utf8"));
  const got = [];
  for (const [, id, c, from, to, step] of legs) {
    const q = Object.entries({ COMMAND: id, OBJ_DATA: "NO", MAKE_EPHEM: "YES", EPHEM_TYPE: "VECTORS", CENTER: CENTRE[c], START_TIME: from, STOP_TIME: to, STEP_SIZE: step, OUT_UNITS: "KM-S", CSV_FORMAT: "YES", VEC_TABLE: "2" }).map(([k, v]) => `${k}=${encodeURIComponent(`'${v}'`)}`).join("&");
    got.push(await (await fetch(`https://ssd.jpl.nasa.gov/api/horizons.api?format=text&${q}`)).text());
  }
  return got;
}
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const texts = (await answers(process.argv[2])).map((t) => ({ rows: parse(t), id: (t.match(/Target body name:.*?\((-?\d+)\)/) ?? t.match(/Target body name:\s*(\S+)/) ?? [])[1], centre: (t.match(/Center body name:.*?\((\d+)\)/) ?? [])[1], asked: Date.parse(((t.match(/API_USER\s+\w+ (\w+\s+\d+) [\d:]+ (\d+)/) ?? []).slice(1).join(" ")) + " UTC") })).filter((t) => t.rows);
  const files = new Map();
  for (const [key, target, home, from, to] of legs) {
    const t = texts.find((x) => x.centre === CENTRE[home].slice(4) && Math.abs(x.rows[0][0] - Date.parse(`${from}T00:00:00Z`)) < 86_400_000 && (/^-\d+$/.test(target) ? x.id === target : true) && (/^-/.test(target) || !/^-/.test(x.id)));
    if (!t) { console.log("nothing for", key); continue; }
    const tol = home === "sun" ? (r) => Math.max(500, r * 3e-5) : (r) => Math.max(3, r * 1e-4);
    const full = home === "sun" ? t.rows.filter((r) => r[0] <= Date.parse(`${to}T12:00:00Z`)) : fill(t.rows, GM[home], tol), rows = thin(full, tol), t0 = rows[0][0], id = key.split(".")[0];
    const f = files.get(id) ?? { id, source: "NASA/JPL Horizons", asked: new Date(t.asked).toISOString().slice(0, 10), legs: [] };
    f.legs.push({ home, ...(key.endsWith(".after") ? { rides: true } : {}), t0, rows: rows.map((r) => [Math.round((r[0] - t0) / 1000), ...r.slice(1, 4).map((v) => Math.round(v)), ...r.slice(4).map((v) => +v.toFixed(4))]) });
    files.set(id, f);
    console.log(key.padEnd(16), t.rows.length, "->", full.length, "->", rows.length);
  }
  fs.mkdirSync(OUT, { recursive: true });
  for (const [id, f] of files) { const s = JSON.stringify(f) + "\n"; fs.writeFileSync(path.join(OUT, `${id}.json`), s); console.log(id.padEnd(16), (s.length / 1024).toFixed(1), "KB", new Date(f.legs.at(-1).t0 + f.legs.at(-1).rows.at(-1)[0] * 1000).toISOString().slice(0, 10)); }
}
