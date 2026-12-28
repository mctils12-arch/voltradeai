// THE PHOTOS ON THE 3D CITY'S WALLS, and where each one was taken from. Every photo is openly licensed for paid use with
// credit (no share-alike); `by`, `license` and `page` are that credit. The cameras were found by lining our buildings'
// corners and outlines up with the photo (scripts/city3d/README.md). Read by the map (which photo goes where) and by
// server/cityPhotos.ts (which files it may fetch).

export interface CityPhoto {
  id: string; title: string; by: string; license: string; licenseUrl: string; year: number;
  /** path under upload.wikimedia.org/wikipedia/commons/, and the picture's size there */
  file: string; width: number; height: number;
  /** metres east and north of the set's anchor, height above the sea; yaw, pitch, roll in degrees; focal length in pixels, lens bend, lens middle off the picture's in pixels */
  cam: readonly [x: number, y: number, z: number, yaw: number, pitch: number, roll: number, f: number, k: number, cx: number, cy: number];
  haze?: number; veil?: number; gain?: number; like?: number;
  /** right of this part of its width the photo is not used: a tree or a post stands in front there */
  right?: number;
}
/** a place that has changed since these photos: x, y, r in metres; `stands`: something stood there already that hid what is behind it */
export interface CityPhotoGap { x: number; y: number; r: number; photos: readonly string[]; stands?: boolean; /** lettering between these heights above the sea, metres: it is never cut up and repeated, the plain floors under it go there */ sign?: readonly [number, number]; /** where part of the wall is hidden, only the rows above this height are repeated into it: under it a dark machine floor would come back again and again */ plain?: number; what: string }
export interface CityPhotoSet { id: string; lng: number; lat: number; /** asked for when the camera looks at a point this near, metres */ reach: number; photos: readonly CityPhoto[]; gaps: readonly CityPhotoGap[];
  /** where a set needs other limits than Midtown's (PhotoMore in client/src/lib/city3d/photo.ts) */
  rules?: { sharp?: readonly [number, number]; own?: number; across?: number } }

export const CITY_PHOTO_SETS: readonly CityPhotoSet[] = [{
  id: "midtown", lng: -73.98566, lat: 40.74844, reach: 2600,
  photos: [
    { id: "b09", title: "Aerial photograph of Midtown Manhattan (2009)", by: "Santi Garcia", license: "CC BY 3.0", licenseUrl: "https://creativecommons.org/licenses/by/3.0/", year: 2009, file: "8/84/Aerial_photograph_of_Midtown_Manhattan%2C_New_York_--_panoramio.com_--_2009%2C10.jpg", width: 4000, height: 3000, cam: [16.6015, 6.1837, 333.795, 19.1036, -34.193, -5.058, 3041.0, -0.0956, 0.0, 0.0], haze: 0.00096, veil: 0.45, gain: 0.7, like: 0.8 },
    { id: "e23", title: "View from Empire State Building, 1506 1347 (2023)", by: "Jakub Hałun", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2023, file: "0/02/View_from_Empire_State_Building%2C_New_York_City%2C_20231001_1506_1347.jpg", width: 3844, height: 4190, cam: [-1.8012, 2.6669, 350.9479, 77.9612, -12.802, 0.5649, 4478.8267, -0.054, -6.7498, -101.3525], haze: 0.00008, veil: 0.85, gain: 1.19 },
    { id: "nw23", title: "View from Empire State Building, 1512 1371 (2023)", by: "Jakub Hałun", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2023, file: "e/e9/View_from_Empire_State_Building%2C_New_York_City%2C_20231001_1512_1371.jpg", width: 5548, height: 3704, cam: [12.1097, 10.8254, 331.6903, 7.0419, -2.5823, -0.1211, 6687.4248, -0.0018, 65.4499, 27.6983], haze: 0.00004, veil: 0.9, gain: 1.04 },
    { id: "n23", title: "View from Empire State Building, 1513 1375 (2023)", by: "Jakub Hałun", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2023, file: "a/a7/View_from_Empire_State_Building%2C_New_York_City%2C_20231001_1513_1375.jpg", width: 5562, height: 3713, cam: [-3.637, 14.3918, 333.2271, 27.0461, -2.5791, 0.3682, 7354.2743, 0.0165, 13.6275, 21.7028], haze: 0.00006, veil: 0.65, gain: 0.8 },
    { id: "c23", title: "View of Chrysler Building from Empire State Building, 1510 1364 (2023)", by: "Jakub Hałun", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2023, file: "d/d6/View_of_Chrysler_Building_from_Empire_State_Building%2C_New_York_City%2C_20231001_1510_1364.jpg", width: 3840, height: 4760, cam: [28.4769, -1.49, 343.889, 70.0797, -6.0596, -0.0101, 11031.4125, 0.0237, 29.4301, 0.8983], haze: 0.00004, veil: 0.9, gain: 1.35 },
    { id: "s13", title: "New York from the Top of the Rock (2) (2013)", by: "Daniel", license: "CC BY 2.0", licenseUrl: "https://creativecommons.org/licenses/by/2.0/", year: 2013, file: "8/83/New_York_from_the_top_of_the_rock_%282%29_%289649846118%29.jpg", width: 4608, height: 3072, cam: [553.7926, 1150.156, 258.3739, 208.6071, -3.5862, 0.0854, 3638.4549, -0.0874, -28.1884, 9.5001], haze: 0.00102, veil: 0.55, gain: 0.81, like: 0.45 },
    { id: "n09", title: "Rockefeller Center (2009)", by: "Peter Salanki", license: "CC BY 2.0", licenseUrl: "https://creativecommons.org/licenses/by/2.0/", year: 2009, file: "8/86/Rockefeller_Center_3877274356_fc73530654.jpg", width: 5616, height: 3744, cam: [559.8152, 1185.755, 282.8152, 22.3964, -2.71, -0.7323, 3688.886, -0.1549, 18.748, -40.9029], haze: 0.00008, veil: 0.85, gain: 1.2 },
  ],
  gaps: [
    { x: 592, y: 495, r: 58, photos: ["b09", "n09", "s13"], what: "One Vanderbilt, 2020" },
    { x: 438, y: 680, r: 24, photos: ["b09", "n09", "s13", "nw23", "n23"], what: "520 Fifth Avenue, 2025" },
    { x: -80, y: 363, r: 34, photos: ["b09", "n09", "s13"], what: "a tower at Broadway and 37th Street" },
    { x: 665, y: 650, r: 48, photos: ["b09", "n09", "s13", "nw23", "n23"], what: "343 Madison Avenue, being built" },
    { x: 182, y: 497, r: 16, photos: ["b09", "n09", "s13"], what: "The Bryant, 2018" },
    { x: -171, y: 1208, r: 44, photos: ["b09", "n09", "s13", "e23", "nw23", "n23"], what: "740 Eighth Avenue, being built" },
    { x: -1000, y: 440, r: 150, photos: ["b09", "n09", "s13"], what: "Hudson Yards and Manhattan West" },
    { x: 817, y: 838, r: 68, photos: ["b09", "n09", "s13", "nw23", "n23", "e23", "c23"], what: "270 Park Avenue, 2025" },
    { x: 869, y: 353, r: 38, photos: ["b09", "n09", "s13", "nw23", "n23", "e23", "c23"], stands: true, what: "the Chrysler Building: modelled whole, and the photos show little more than its crown over the towers in front" },
    { x: 753, y: 553, r: 62, photos: [], sign: [246, 275], plain: 212, what: "the name on top of the MetLife Building" },
    { x: 675, y: 272, r: 66, photos: [], sign: [186, 216], what: "the owner's name on top of 101 Park Avenue" },
    { x: 150, y: 184, r: 26, photos: ["b09", "n09"], stands: true, what: "400 Fifth Avenue, 2010" },
  ],
}, {
  // seven views from one airship flight on 8 July 2026, so nothing in them is out of date and there are no gaps
  id: "london", lng: -0.0880, lat: 51.5120, reach: 2400, rules: { sharp: [1.3, 3.2] },
  photos: [
    { id: "lc26", title: "City of London building cluster (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "5/5f/City_of_London_building_cluster_2026-07-08.jpg", width: 4032, height: 3024, cam: [575.3596, -388.8869, 337.5662, -15.2113, -11.3799, 0.5512, 5329.6138, -0.0049, 2.1303, -15.6211], haze: 0.00005, veil: 0.6 },
    { id: "lf26", title: "20 Fenchurch Street and City of London building cluster (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "5/51/20_Fenchurch_Street_and_City_of_London_building_cluster_2026-07-08.jpg", width: 4032, height: 3024, cam: [413.3023, -347.2031, 341.1657, -3.6599, -27.6467, -2.9021, 3146.2425, -0.0981, 19.6833, -38.0647], haze: 0.00005, veil: 0.6 },
    { id: "lt26", title: "City of London tall building cluster (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "e/ee/City_of_London_tall_building_cluster_2026-07-08.jpg", width: 4032, height: 3024, cam: [1294.8946, -544.6984, 350.4065, -46.0103, -10.6255, 2.0895, 8880.6216, 0.0057, 26.5248, -10.5707], haze: 0.00005, veil: 0.6 },
    { id: "lg26", title: "30 St Mary Axe (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "8/8f/30_St_Mary_Axe_2026-07-08.jpg", width: 4032, height: 3024, cam: [137.3459, -274.6757, 336.0412, 32.2277, -15.6047, -7.3164, 5530.2733, -0.0028, 31.4393, -73.368], haze: 0.00005, veil: 0.6 },
    { id: "lp26", title: "St. Paul's Cathedral and One New Change (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "0/0c/St._Paul%27s_Cathedral_and_One_New_Change_2026-07-08.jpg", width: 4032, height: 3024, cam: [-777.6967, -214.4255, 348.6483, 18.5383, -25.5796, -0.4597, 2988.7213, -0.1627, -21.2362, -43.3623], haze: 0.00005, veil: 0.6, gain: 0.95 },
    { id: "lb26", title: "Barbican Estate (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "a/a8/Barbican_Estate_2026-07-08.jpg", width: 4032, height: 3024, cam: [-1094.856, -154.9633, 306.7786, 31.277, -10.5306, -1.4754, 12251.4465, 0.0109, 5.911, -2.1352], haze: 0.00005, veil: 0.6 },
    { id: "ls26", title: "The Shard and London Bridge station (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "c/cd/The_Shard_and_London_Bridge_station_2026-07-08.jpg", width: 4032, height: 3024, cam: [158.9114, -293.1107, 335.7934, -176.9686, -19.2008, -4.679, 4062.5638, 0.0186, 5.2236, -26.129], haze: 0.00005, veil: 0.6 },
  ],
  gaps: [],
}, {
  // the same flight over Canary Wharf, from the west and the south
  id: "canary", lng: -0.0190, lat: 51.5035, reach: 2300, rules: { sharp: [1.3, 3.2] },
  photos: [
    { id: "wt26", title: "Canary Wharf tower cluster (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "0/04/Canary_Wharf_tower_cluster_2026-07-08.jpg", width: 4032, height: 3024, cam: [-778.3047, -552.4456, 308.1465, 52.6682, -11.4264, -1.5958, 4382.3813, 0.0027, 16.4102, 3.5637], haze: 0.00005, veil: 0.6 },
    { id: "wd26", title: "Canary Wharf and Docklands (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "5/5a/Canary_Wharf_and_Docklands_2026-07-08.jpg", width: 4032, height: 3024, cam: [-845.5141, -140.3488, 317.1268, 79.4724, -11.9039, -0.6525, 4037.5066, -0.0023, 6.3108, -2.9788], haze: 0.00005, veil: 0.6 },
    { id: "wb26", title: "Canary Wharf building cluster (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "d/df/Canary_Wharf_building_cluster_2026-07-08.jpg", width: 4032, height: 3024, cam: [-1083.312, 17.2175, 316.7472, 98.0836, -15.4511, -1.0341, 3502.7844, 0.0138, 7.1792, -1.3688], haze: 0.00005, veil: 0.6 },
    { id: "wc26", title: "Close-up of Canary Wharf building cluster (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "0/0e/Close-up_of_Canary_Wharf_building_cluster_2026-07-08.jpg", width: 4032, height: 3024, cam: [-997.0356, -135.1492, 312.031, 81.1751, -10.6948, 1.8663, 7422.021, 0.0143, -8.1835, 7.0649], haze: 0.00005, veil: 0.6 },
    { id: "wp26", title: "Canary Wharf (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "3/3c/Canary_Wharf_2026-07-08.jpg", width: 3024, height: 4032, cam: [-787.6634, -404.722, 311.6169, 52.9342, -12.0864, -0.29, 5498.863, 0.0026, 43.8251, 7.0906], haze: 0.00005, veil: 0.6 },
    { id: "ws26", title: "Millwall Dock and Canary Wharf (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "9/96/Millwall_Dock_and_Canary_Wharf_2026-07-08.jpg", width: 4032, height: 3024, cam: [205.8978, -2300.1767, 316.4237, -2.1336, -9.337, -1.9221, 6569.1899, -0.0051, 108.3728, 62.3888], haze: 0.00005, veil: 0.6 },
  ],
  gaps: [],
}, {
  // four views from the rivers on three days of October 2023, and one from a helicopter
  id: "downtown", lng: -74.0110, lat: 40.7080, reach: 2200, rules: { sharp: [1.3, 3.2], own: 0.12, across: 0.3 },
  photos: [
    { id: "dw23", title: "View of Manhattan from Liberty Island ferry, 1627 2026 (2023)", by: "Jakub Hałun", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2023, file: "8/87/View_of_Manhattan_from_Liberty_Island_ferry%2C_NYC%2C_20231003_1627_2026.jpg", width: 5820, height: 2756, cam: [-1361.0565, -1181.5498, 11.1682, 39.4435, 0.0416, -0.3423, 6941.6242, 0.0005, -360.8873, 573.3129], haze: 0.00005, veil: 0.6 },
    { id: "ds23", title: "View of Manhattan from Staten Island Ferry, 1652 1818 (2023)", by: "Jakub Hałun", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2023, file: "7/79/View_of_Manhattan_from_Staten_Island_Ferry%2C_NYC%2C_20231002_1652_1818.jpg", width: 4790, height: 2385, cam: [-707.9856, -1382.0174, 21.9135, 18.7749, 0.0506, 0.516, 4123.1459, -0.0301, -691.5961, 38.1061], haze: 0.00005, veil: 0.6 },
    { id: "de23", title: "View of Manhattan from Brooklyn Bridge Park, 0856 2141 (2023)", by: "Jakub Hałun", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2023, file: "5/58/View_of_Manhattan_from_Brooklyn_Bridge_Park%2C_New_York_City%2C_20231005_0856_2141.jpg", width: 5340, height: 2528, cam: [1134.7098, -1276.8227, 3.4348, -44.5541, -0.0295, 0.2999, 6049.5821, -0.0272, -152.4321, 545.9568], haze: 0.00005, veil: 0.6 },
    { id: "dn23", title: "View of Manhattan from Brooklyn Bridge Park, 0912 2144 (2023)", by: "Jakub Hałun", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2023, file: "6/60/View_of_Manhattan_from_Brooklyn_Bridge_Park%2C_New_York_City%2C_20231005_0912_2144.jpg", width: 5719, height: 3818, cam: [1182.6869, -794.6407, 2.9214, -65.2762, 0.1271, -0.3785, 5885.1977, -0.0042, -134.2374, 78.7659], haze: 0.00005, veil: 0.6, right: 0.79 },
    { id: "dh18", title: "Downtown Manhattan, views (2018)", by: "subherwal", license: "CC BY 2.0", licenseUrl: "https://creativecommons.org/licenses/by/2.0/", year: 2018, file: "9/92/Downtown_Manhattan%2C_views_%2840324359112%29.jpg", width: 5110, height: 3406, cam: [-399.2599, -1724.8379, 328.482, 19.53, -4.3153, -1.4667, 4084.6413, -0.0076, -76.697, -56.1037], haze: 0.00005, veil: 0.6, like: 0.6 },
  ],
  gaps: [
    { x: -241, y: 80, r: 22, photos: ["dw23", "ds23", "de23", "dn23", "dh18"], what: "8 Carlisle Street, 2026" },
    { x: -13, y: 464, r: 40, photos: ["dw23", "ds23", "de23", "dn23", "dh18"], what: "2 World Trade Center, being built" },
    { x: -150, y: 120, r: 22, photos: ["dh18"], what: "125 Greenwich Street, 2025" },
    { x: 522, y: -274, r: 18, photos: ["dh18"], what: "161 Maiden Lane, built after the photo" },
    { x: 400, y: 126, r: 24, photos: ["dh18"], what: "130 William Street, 2020" },
    { x: -212, y: -66, r: 18, photos: ["dh18"], what: "77 Greenwich Street, 2022" },
  ],
}];

/** The photos for a camera that looks at this place. Those already on stay a good way past their reach, so that a look back never fetches them again, but give way once another set is clearly nearer. */
export function photoSetFor(lng: number, lat: number, on?: CityPhotoSet): CityPhotoSet | undefined {
  const far = (s: CityPhotoSet) => Math.hypot((lng - s.lng) * Math.cos((s.lat * Math.PI) / 180), lat - s.lat) * 111_320;
  const next = CITY_PHOTO_SETS.filter((s) => far(s) < s.reach).sort((a, b) => far(a) - far(b))[0];
  return on && far(on) <= on.reach * 1.5 && !(next && far(next) < far(on) * 0.6) ? on : next;
}

/** the file a photo is fetched as: Commons serves a few fixed widths, and the original when it is no larger than that */
export function commonsUrl(p: Pick<CityPhoto, "file" | "width">, px: 1920 | 3840): string {
  const at = "https://upload.wikimedia.org/wikipedia/commons/", name = p.file.slice(p.file.lastIndexOf("/") + 1);
  return p.width > px ? `${at}thumb/${p.file}/${px}px-${name}` : at + p.file;
}
/** the page that shows the photo, its maker and its license */
export function commonsPage(p: Pick<CityPhoto, "file">): string { return `https://commons.wikimedia.org/wiki/File:${p.file.slice(p.file.lastIndexOf("/") + 1)}`; }
