// Airports by the names people say, for the map, the cards and the search box.
// The list is the site's own (OurAirports, public domain), written by the build.

/** [code, name, lat, lon, size: 2 one of the busiest, 1 large, 0 medium, the code in use now when the list keeps an older one] */
export type AirportRow = [string, string, number, number, 0 | 1 | 2, string?];

/** the busiest airports: the first names on a map seen from far out */
export const BUSIEST: ReadonlySet<string> = new Set(("KATL KDFW KDEN KORD KLAX KCLT KLAS KMCO KMIA KPHX KSEA KSFO KIAH KJFK KBOS KMSP KDTW KPHL KSLC KIAD KBNA KAUS PHNL PANC "
  + "CYYZ CYVR CYUL CYYC MMMX MMUN SBGR SAEZ SKBO MPTO EGLL LFPG EHAM EDDF LEMD LEBL LTFM EDDM LIRF EIDW LSZH LOWW EKCH ENGM ESSA EFHK LPPT "
  + "OMDB OTHH OERK HECA FAOR HAAB HKJK VIDP VABB VOBL WSSS WMKK VTBS WIII RPLL VVTS VHHH ZGGG ZBAA ZSPD ZUUU RCTP RKSI RJTT RJAA YSSY YMML YBBN NZAA").split(" "));

/** where the official name isn't the one in use */
const SAID: Record<string, string> = {
  KATL: "Atlanta", KDFW: "Dallas/Fort Worth", KMSP: "Minneapolis", KLAS: "Las Vegas", KIAH: "Houston Intercontinental", KHOU: "Houston Hobby",
  KDCA: "Reagan National", KOKC: "Oklahoma City", KIAD: "Washington Dulles", KBWI: "Baltimore/Washington", KDTW: "Detroit", KCLT: "Charlotte", KBOS: "Boston", KPHX: "Phoenix", KFLL: "Fort Lauderdale", KPBI: "Palm Beach",
  KSEA: "Seattle-Tacoma", KSTL: "St. Louis", KMSY: "New Orleans", KSNA: "Orange County", KSJC: "San Jose", KCMH: "Columbus", KCVG: "Cincinnati", KBED: "Hanscom Field",
  CYYZ: "Toronto", CYUL: "Montreal", CYOW: "Ottawa", MMMX: "Mexico City", LEMD: "Madrid", LEBL: "Barcelona", LIRF: "Rome Fiumicino", LFPG: "Paris Charles de Gaulle", MKJS: "Montego Bay", SBGR: "São Paulo Guarulhos",
};
/** the town or the county, without the second half that many small airports carry */
const common = (n: string): string => n.replace(/(\bAirport)\s*[-–/].*$/, "$1").replace(/^((?:(?!County).)+?)\s*[-–/]\s*[^-–/]+ County\b.*$/, "$1").replace(/^(.+ County)\s*[-–/].*$/, "$1").replace(/^((\w{4,})\w*) \2 County\b.*$/, "$1");
export function airportName(code: string, official: string): string {
  if (SAID[code]) return SAID[code];
  official = common(official);
  const plain = official.replace(/\s+Regional\b.*$/i, "").trim();
  if (plain !== official && plain) return plain;
  const n = official.replace(/\s*(\/|\(| - ).*$/, (m) => (/^\s*\//.test(m) && !/^\s+\//.test(m) ? m : "")).replace(/\s+(International|Intercontinental|Regional|Municipal|Metropolitan|Memorial|County|Executive)?\s*Airport\b.*$|\s+International$/i, (_m, kind: string | undefined) => (kind && /^(County|Executive|Memorial)$/i.test(kind) ? ` ${kind}` : "")).trim();
  return n || official || code;
}

/** the code as people type it: CLT for KCLT, and the full one too */
const codes = (id: string): string[] => (/^[KC][A-Z]{3}$/.test(id) ? [id, id.slice(1)] : [id]);
/** the names of a list in capitals, worked out once: it is searched at every letter typed */
const capitals = new WeakMap<readonly AirportRow[], string[]>();
export function findAirports(rows: readonly AirportRow[], query: string, max = 4): AirportRow[] {
  const q = query.trim().toUpperCase();
  if (q.length < 3) return [];
  const scored: [number, AirportRow][] = [], names = capitals.get(rows) ?? rows.map((r) => r[1].toUpperCase()); capitals.set(rows, names);
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i], n = names[i], s = codes(r[0]).includes(q) || (r[5] && codes(r[5]).includes(q)) ? 0 : n.startsWith(q) ? 1 : n.includes(q) && n.split(/[\s/-]+/).some((w) => w.startsWith(q)) ? 2 : -1;
    if (s >= 0) scored.push([s * 10 - r[4], r]);
  }
  return scored.sort((a, b) => a[0] - b[0]).slice(0, max).map((x) => x[1]);
}
/** the code as passengers know it: CLT, not KCLT */
export const shortCode = (id: string): string => codes(id)[codes(id).length - 1];

/** the ends of a filed plan by their bare codes, for an airport the site's list doesn't have: "US flight plan KDFW→KXYZ" */
export function filedEnds(label: string | null | undefined): [string, string] {
  const m = /flight plan ([A-Z0-9]{3,4}|\?)→([A-Z0-9]{3,4}|\?)/.exec(label ?? "");
  return m ? [m[1].replace("?", ""), m[2].replace("?", "")] : ["", ""];
}

interface Listed { id: string; n: string; la: number; lo: number; ty: string; ic?: string }
/** the site's large and medium airports, as the page reads them */
export const airportRows = (all: readonly Listed[]): AirportRow[] => all.filter((a) => a.ty === "L" || a.ty === "M").map((a) => [a.id, airportName(a.id, a.n), +a.la.toFixed(4), +a.lo.toFixed(4), BUSIEST.has(a.id) ? 2 : a.ty === "L" ? 1 : 0, ...(a.ic ? [a.ic] as const : [])] as AirportRow);
/** the small fields and seaplane bases as map points: code, name, and p for one with a worldwide code, which the public uses */
export const fieldsJson = (all: readonly Listed[]): string => JSON.stringify({ type: "FeatureCollection", features: all.filter((a) => a.ty === "S" || a.ty === "W").map((a) => ({ type: "Feature", properties: { c: a.ic ?? a.id, n: airportName(a.id, a.n), ...(a.ic ? { o: a.id } : {}), ...(/^([A-Z]{4}|K\w{3})$/.test(a.id) ? { p: 1 } : {}) }, geometry: { type: "Point", coordinates: [+a.lo.toFixed(4), +a.la.toFixed(4)] } })) });
