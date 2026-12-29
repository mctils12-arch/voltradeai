// The plane page's own files, /planeapp/: the page is the site's (pages/planes.tsx),
// so its index.html is the site's with the name, icon and manifest a home screen
// needs. The airports are written from the site's own list (public domain), so no
// second copy of it is kept. airports.json: the large and medium ones. fields.json:
// the small fields and seaplane bases, as the map's worker reads them. No helipads.
import { cp, mkdir, readFile, writeFile } from "fs/promises";
import { airportRows, fieldsJson } from "../client/src/planeapp/airports";

const swap = (html: string, what: RegExp, to: string): string => {
  if (!what.test(html)) throw new Error(`plane page: client/index.html no longer has ${what}`);
  return html.replace(what, to);
};
export function planePageHtml(site: string): string {
  let h = swap(site, /<title>[^<]*<\/title>/, "<title>Plane Tracker</title>\n    <meta name=\"robots\" content=\"noindex\">");
  h = swap(h, /<meta name="description"[^>]*>/, '<meta name="description" content="Live planes on the 3D map, with your fleet and its schedule.">');
  h = swap(h, /<link rel="manifest"[^>]*>/, '<link rel="manifest" href="/planeapp/manifest.json">');
  h = swap(h, /<link rel="apple-touch-icon"[^>]*>/, '<link rel="apple-touch-icon" href="/planeapp/icon-192.png">');
  return h;
}
export async function writePlanePage(out: string): Promise<void> {
  const dir = `${out}/planeapp`, d = JSON.parse(await readFile("datacore/aircraft/airports_min.json", "utf8")) as { airports: Parameters<typeof airportRows>[0] };
  await mkdir(dir, { recursive: true });
  await cp("client/planeapp/public", dir, { recursive: true });
  await writeFile(`${dir}/index.html`, planePageHtml(await readFile(`${out}/index.html`, "utf8")));
  await writeFile(`${dir}/airports.json`, JSON.stringify(airportRows(d.airports)));
  await writeFile(`${dir}/fields.json`, fieldsJson(d.airports));
}
