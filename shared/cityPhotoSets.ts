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
}
/** a place that has changed since these photos: x, y, r in metres; `stands`: something stood there already that hid what is behind it */
export interface CityPhotoGap { x: number; y: number; r: number; photos: readonly string[]; stands?: boolean; what: string }
export interface CityPhotoSet { id: string; lng: number; lat: number; /** asked for when the camera looks at a point this near, metres */ reach: number; photos: readonly CityPhoto[]; gaps: readonly CityPhotoGap[] }

export const CITY_PHOTO_SETS: readonly CityPhotoSet[] = [{
  id: "midtown", lng: -73.98566, lat: 40.74844, reach: 2600,
  photos: [
    { id: "b09", title: "Aerial photograph of Midtown Manhattan (2009)", by: "Santi Garcia", license: "CC BY 3.0", licenseUrl: "https://creativecommons.org/licenses/by/3.0/", year: 2009, file: "8/84/Aerial_photograph_of_Midtown_Manhattan%2C_New_York_--_panoramio.com_--_2009%2C10.jpg", width: 4000, height: 3000, cam: [16.6015, 6.1837, 333.795, 19.1036, -34.193, -5.058, 3041.0, -0.0956, 0.0, 0.0] },
    { id: "e23", title: "View from Empire State Building, 1506 1347 (2023)", by: "Jakub Hałun", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2023, file: "0/02/View_from_Empire_State_Building%2C_New_York_City%2C_20231001_1506_1347.jpg", width: 3844, height: 4190, cam: [-1.8012, 2.6669, 350.9479, 77.9612, -12.802, 0.5649, 4478.8267, -0.054, -6.7498, -101.3525] },
    { id: "nw23", title: "View from Empire State Building, 1512 1371 (2023)", by: "Jakub Hałun", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2023, file: "e/e9/View_from_Empire_State_Building%2C_New_York_City%2C_20231001_1512_1371.jpg", width: 5548, height: 3704, cam: [14.7484, 19.7284, 340.5137, 6.558, -2.4873, -1.1867, 6904.6579, -0.0129, 18.1773, -6.893] },
    { id: "n23", title: "View from Empire State Building, 1513 1375 (2023)", by: "Jakub Hałun", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2023, file: "a/a7/View_from_Empire_State_Building%2C_New_York_City%2C_20231001_1513_1375.jpg", width: 5562, height: 3713, cam: [1.6352, 16.8236, 340.6353, 26.6989, -2.7557, 0.1162, 7292.2172, 0.0361, -12.4435, 4.6296] },
    { id: "c23", title: "View of Chrysler Building from Empire State Building, 1510 1364 (2023)", by: "Jakub Hałun", license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/", year: 2023, file: "d/d6/View_of_Chrysler_Building_from_Empire_State_Building%2C_New_York_City%2C_20231001_1510_1364.jpg", width: 3840, height: 4760, cam: [22.7608, 1.5958, 340.4307, 70.186, -5.9988, 0.2772, 11179.6395, 0.0088, 0.7012, -0.7356] },
    { id: "s13", title: "New York from the Top of the Rock (2) (2013)", by: "Daniel", license: "CC BY 2.0", licenseUrl: "https://creativecommons.org/licenses/by/2.0/", year: 2013, file: "8/83/New_York_from_the_top_of_the_rock_%282%29_%289649846118%29.jpg", width: 4608, height: 3072, cam: [551.3579, 1149.7837, 258.7376, 208.5328, -3.6217, 0.2554, 3613.8838, -0.0874, -23.9273, 12.8317] },
    { id: "n09", title: "Rockefeller Center (2009)", by: "Peter Salanki", license: "CC BY 2.0", licenseUrl: "https://creativecommons.org/licenses/by/2.0/", year: 2009, file: "8/86/Rockefeller_Center_3877274356_fc73530654.jpg", width: 5616, height: 3744, cam: [559.8152, 1185.755, 282.8152, 22.3964, -2.71, -0.7323, 3688.886, -0.1549, 18.748, -40.9029] },
  ],
  gaps: [
    { x: 590, y: 487, r: 42, photos: ["b09", "n09", "s13"], what: "One Vanderbilt, 2020" },
    { x: 438, y: 680, r: 24, photos: ["b09", "n09", "s13", "nw23", "n23"], what: "520 Fifth Avenue, 2025" },
    { x: -80, y: 363, r: 34, photos: ["b09", "n09"], what: "a tower at Broadway and 37th Street" },
    { x: 665, y: 650, r: 48, photos: ["b09", "n09", "s13", "nw23", "n23"], what: "343 Madison Avenue, being built" },
    { x: 182, y: 497, r: 16, photos: ["b09", "n09", "s13"], what: "The Bryant, 2018" },
    { x: -1000, y: 440, r: 150, photos: ["b09", "n09", "s13"], what: "Hudson Yards and Manhattan West" },
    { x: 857, y: 830, r: 62, photos: ["b09", "n09", "s13", "nw23", "n23"], what: "270 Park Avenue, 2025" },
    { x: 150, y: 184, r: 26, photos: ["b09", "n09"], stands: true, what: "400 Fifth Avenue, 2010" },
  ],
}];

/** the file a photo is fetched as: Commons serves a few fixed widths, and the original when it is no larger than that */
export function commonsUrl(p: Pick<CityPhoto, "file" | "width">, px: 1920 | 3840): string {
  const at = "https://upload.wikimedia.org/wikipedia/commons/", name = p.file.slice(p.file.lastIndexOf("/") + 1);
  return p.width > px ? `${at}thumb/${p.file}/${px}px-${name}` : at + p.file;
}
/** the page that shows the photo, its maker and its license */
export function commonsPage(p: Pick<CityPhoto, "file">): string { return `https://commons.wikimedia.org/wiki/File:${p.file.slice(p.file.lastIndexOf("/") + 1)}`; }
