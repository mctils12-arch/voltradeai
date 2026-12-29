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
  /** how much of its own color it keeps, 1 all of it */
  color?: number;
  /** x, y, r in metres from the anchor: used inside this circle only */
  within?: readonly [x: number, y: number, r: number];
}
/** a place that has changed since these photos: x, y, r in metres; `stands`: something stood there already that hid what is behind it */
export interface CityPhotoGap { x: number; y: number; r: number; photos: readonly string[]; stands?: boolean; /** lettering between these heights above the sea, metres: it is never cut up and repeated, the plain floors under it go there */ sign?: readonly [number, number]; /** where part of the wall is hidden, only the rows above this height are repeated into it: under it a dark machine floor would come back again and again */ plain?: number; what: string }
export interface CityPhotoSet { id: string; lng: number; lat: number; /** asked for when the camera looks at a point this near, metres */ reach: number; photos: readonly CityPhoto[]; gaps: readonly CityPhotoGap[];
  /** where a set needs other limits than Midtown's (PhotoMore in client/src/lib/city3d/photo.ts) */
  rules?: { sharp?: readonly [number, number]; own?: number; across?: number; ground?: number } }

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
    { id: "lc26", title: "City of London building cluster (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "5/5f/City_of_London_building_cluster_2026-07-08.jpg", width: 4032, height: 3024, cam: [575.3277, -388.5646, 337.3727, -15.2468, -11.469, 0.5285, 5325.7176, -0.0002, -1.2571, -6.8873], haze: 0.00005, veil: 0.6 },
    { id: "lf26", title: "20 Fenchurch Street and City of London building cluster (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "5/51/20_Fenchurch_Street_and_City_of_London_building_cluster_2026-07-08.jpg", width: 4032, height: 3024, cam: [411.1833, -333.8238, 334.5777, -3.4537, -31.3825, -2.8495, 3015.6502, -0.0404, 30.5307, 153.6815], haze: 0.00005, veil: 0.6 },
    { id: "lt26", title: "City of London tall building cluster (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "e/ee/City_of_London_tall_building_cluster_2026-07-08.jpg", width: 4032, height: 3024, cam: [1291.3324, -541.1498, 348.7725, -46.1686, -10.7138, 2.0268, 8851.2412, -0.0008, 2.2215, 5.172], haze: 0.00005, veil: 0.6 },
    { id: "lg26", title: "30 St Mary Axe (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "8/8f/30_St_Mary_Axe_2026-07-08.jpg", width: 4032, height: 3024, cam: [138.4392, -272.5039, 335.1536, 32.2851, -16.243, -7.2761, 5518.6545, -0.0024, 45.123, -13.2541], haze: 0.00005, veil: 0.6 },
    { id: "lp26", title: "St. Paul's Cathedral and One New Change (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "0/0c/St._Paul%27s_Cathedral_and_One_New_Change_2026-07-08.jpg", width: 4032, height: 3024, cam: [-772.9531, -195.2018, 342.1839, 17.9726, -30.2557, -0.715, 2831.351, -0.0982, -54.2417, 169.3156], haze: 0.00005, veil: 0.6, gain: 0.95 },
    { id: "lb26", title: "Barbican Estate (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "a/a8/Barbican_Estate_2026-07-08.jpg", width: 4032, height: 3024, cam: [-1097.5401, -160.4057, 307.2439, 31.3847, -10.5441, -1.2827, 12329.5574, -0.0002, 39.374, 8.7943], haze: 0.00005, veil: 0.6 },
    { id: "ls26", title: "The Shard and London Bridge station (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "c/cd/The_Shard_and_London_Bridge_station_2026-07-08.jpg", width: 4032, height: 3024, cam: [166.3794, -292.5083, 337.4256, -176.1819, -19.4069, -3.9604, 4073.2009, 0.0049, 35.327, -17.0829], haze: 0.00005, veil: 0.6 },
  ],
  gaps: [],
}, {
  // the same flight over Canary Wharf, from the west and the south
  id: "canary", lng: -0.0190, lat: 51.5035, reach: 2300, rules: { sharp: [1.3, 3.2] },
  photos: [
    { id: "wt26", title: "Canary Wharf tower cluster (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "0/04/Canary_Wharf_tower_cluster_2026-07-08.jpg", width: 4032, height: 3024, cam: [-778.3059, -553.1524, 309.4177, 53.0191, -11.3885, -1.4088, 4387.96, -0.0, 50.2367, -8.9539], haze: 0.00005, veil: 0.6 },
    { id: "wd26", title: "Canary Wharf and Docklands (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "5/5a/Canary_Wharf_and_Docklands_2026-07-08.jpg", width: 4032, height: 3024, cam: [-843.0196, -140.1614, 316.8443, 80.1587, -12.2545, -0.2805, 4035.2138, -0.0042, 63.168, 13.2226], haze: 0.00005, veil: 0.6 },
    { id: "wb26", title: "Canary Wharf building cluster (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "d/df/Canary_Wharf_building_cluster_2026-07-08.jpg", width: 4032, height: 3024, cam: [-1074.3964, 16.4295, 314.7398, 98.299, -17.0969, -0.8093, 3481.6864, 0.0034, 20.8151, 92.974], haze: 0.00005, veil: 0.6 },
    { id: "wc26", title: "Close-up of Canary Wharf building cluster (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "0/0e/Close-up_of_Canary_Wharf_building_cluster_2026-07-08.jpg", width: 4032, height: 3024, cam: [-1002.708, -134.0014, 315.3372, 82.4164, -11.6101, 2.5975, 7526.978, 0.0004, 133.6167, 102.2251], haze: 0.00005, veil: 0.6 },
    { id: "wp26", title: "Canary Wharf (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "3/3c/Canary_Wharf_2026-07-08.jpg", width: 3024, height: 4032, cam: [-787.4175, -404.418, 312.0595, 52.7314, -12.6705, -0.3431, 5516.4786, -0.0014, 23.4951, 56.5692], haze: 0.00005, veil: 0.6 },
    { id: "ws26", title: "Millwall Dock and Canary Wharf (2026)", by: "Matt Brown", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2026, file: "9/96/Millwall_Dock_and_Canary_Wharf_2026-07-08.jpg", width: 4032, height: 3024, cam: [192.1071, -2371.2518, 341.983, -3.8718, -10.1058, -2.4473, 7018.6088, -0.0018, -212.859, 91.8144], haze: 0.00005, veil: 0.6 },
  ],
  gaps: [],
}, {
  // four views from the rivers on three days of October 2023, and one from a helicopter
  id: "downtown", lng: -74.0110, lat: 40.7080, reach: 2200, rules: { sharp: [1.3, 3.2], own: 0.12, across: 0.3 },
  photos: [
    { id: "dw23", title: "View of Manhattan from Liberty Island ferry, 1627 2026 (2023)", by: "Jakub Hałun", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2023, file: "8/87/View_of_Manhattan_from_Liberty_Island_ferry%2C_NYC%2C_20231003_1627_2026.jpg", width: 5820, height: 2756, cam: [-1362.0077, -1182.1343, 11.3762, 39.292, -0.5978, -0.4226, 6954.55, -0.0003, -385.4349, 647.3584], haze: 0.00005, veil: 0.6 },
    { id: "ds23", title: "View of Manhattan from Staten Island Ferry, 1652 1818 (2023)", by: "Jakub Hałun", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2023, file: "7/79/View_of_Manhattan_from_Staten_Island_Ferry%2C_NYC%2C_20231002_1652_1818.jpg", width: 4790, height: 2385, cam: [-705.2936, -1375.0144, 19.9785, 19.0946, 0.5629, 0.5042, 4069.0289, -0.0065, -666.3686, 11.1369], haze: 0.00005, veil: 0.6 },
    { id: "de23", title: "View of Manhattan from Brooklyn Bridge Park, 0856 2141 (2023)", by: "Jakub Hałun", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2023, file: "5/58/View_of_Manhattan_from_Brooklyn_Bridge_Park%2C_New_York_City%2C_20231005_0856_2141.jpg", width: 5340, height: 2528, cam: [1136.9675, -1278.8888, 4.5172, -44.7163, -2.0185, 0.223, 6075.9684, -0.0032, -171.457, 740.6962], haze: 0.00005, veil: 0.6 },
    { id: "dn23", title: "View of Manhattan from Brooklyn Bridge Park, 0912 2144 (2023)", by: "Jakub Hałun", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2023, file: "6/60/View_of_Manhattan_from_Brooklyn_Bridge_Park%2C_New_York_City%2C_20231005_0912_2144.jpg", width: 5719, height: 3818, cam: [1183.6023, -794.7445, 2.8499, -65.4487, -1.7861, -0.1453, 5878.6822, 0.0106, -148.1157, 277.0743], haze: 0.00005, veil: 0.6, right: 0.79 },
    { id: "dh18", title: "Downtown Manhattan, views (2018)", by: "subherwal", license: "CC BY 2.0", licenseUrl: "https://creativecommons.org/licenses/by/2.0/", year: 2018, file: "9/92/Downtown_Manhattan%2C_views_%2840324359112%29.jpg", width: 5110, height: 3406, cam: [-408.4728, -1734.1501, 329.2879, 19.2233, -5.0096, -1.6002, 4129.6169, -0.0012, -117.1799, -5.2371], haze: 0.00005, veil: 0.6, like: 0.6 },
  ],
  gaps: [
    { x: -241, y: 80, r: 22, photos: ["dw23", "ds23", "de23", "dn23", "dh18"], what: "8 Carlisle Street, 2026" },
    { x: -13, y: 464, r: 40, photos: ["dw23", "ds23", "de23", "dn23", "dh18"], what: "2 World Trade Center, being built" },
    { x: -150, y: 120, r: 22, photos: ["dh18"], what: "125 Greenwich Street, 2025" },
    { x: 522, y: -274, r: 18, photos: ["dh18"], what: "161 Maiden Lane, built after the photo" },
    { x: 400, y: 126, r: 24, photos: ["dh18"], what: "130 William Street, 2020" },
    { x: -212, y: -66, r: 18, photos: ["dh18"], what: "77 Greenwich Street, 2022" },
    // only their upper floors show from the water, between the crowns in front: too little to dress them from the north
    { x: -90, y: 600, r: 52, photos: ["dw23", "ds23", "de23", "dn23", "dh18"], stands: true, what: "7 World Trade Center" },
    { x: 451, y: 322, r: 38, photos: ["dw23", "ds23", "de23", "dn23", "dh18"], stands: true, what: "8 Spruce Street, whose steel waves smear when repeated" },
    { x: 152, y: 540, r: 34, photos: ["dw23", "ds23", "de23", "dn23", "dh18"], stands: true, what: "30 Park Place" },
  ],
}, {
  // one view of the whole skyline from the east. What was built since stands in our own drawing
  id: "uptown", lng: -80.8431, lat: 35.2271, reach: 2100, rules: { sharp: [1.3, 3.2], own: 0.12, across: 0.12, ground: 228 },
  photos: [
    { id: "ue16", title: "Skyline of Charlotte (2016)", by: "Brandon Walker", license: "CC0", licenseUrl: "https://creativecommons.org/publicdomain/zero/1.0/", year: 2016, file: "0/0b/Skyline_of_Charlotte_2016.jpg", width: 4217, height: 2433, cam: [1340.6638, -691.028, 237.5084, -67.5999, 0.6403, -1.1842, 7545.0233, -0.0003, -0.3983, 201.6417], haze: 0.00005, veil: 0.6, gain: 0.72, color: 0.62, right: 0.965 },
    // the stadium from a drone: its whole bowl and the field. Its big screens and masts are not in our model, so the photo stops there
    { id: "us25", title: "Aerial view of Bank of America Stadium in Charlotte", by: "Quintin Soloviev", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2025, file: "b/b9/Aerial_view_of_Bank_of_America_Stadium_in_Charlotte.jpg", width: 7950, height: 5963, cam: [-705.1594, -231.2997, 358.2681, -67.1693, -39.8594, -2.334, 5521.1195, 0.0212, -0.5903, 15.1111], haze: 0.00005, veil: 0.6, gain: 0.92, color: 0.85, within: [-882, -145, 146] },
  ],
  gaps: [
    { x: -370, y: -434, r: 36, photos: ["ue16"], what: "Duke Energy Plaza, 2023" },
    { x: -414, y: -420, r: 40, photos: ["ue16"], what: "Duke Energy Plaza, 2023" },
    { x: -448, y: -399, r: 24, photos: ["ue16"], what: "Duke Energy Plaza, 2023" },
    { x: 530, y: -484, r: 62, photos: ["ue16"], what: "a block on McDowell Street, built after the photo" },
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
