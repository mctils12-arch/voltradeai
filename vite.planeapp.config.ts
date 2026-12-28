// The plane app: a page of its own at /planeapp/, built apart from the main site so
// neither one's files change when the other does. `npx vite -c vite.planeapp.config.ts`
// serves it alone while working on it.
import { defineConfig, type Plugin } from "vite";
import fs from "fs";
import path from "path";

const here = import.meta.dirname;
/** airports.json: the large and medium airports of the site's own list (public domain),
 *  written at build time so no second copy of it is kept */
const airports = (): Plugin => ({
  name: "planeapp-airports",
  generateBundle() {
    const d = JSON.parse(fs.readFileSync(path.resolve(here, "datacore/aircraft/airports_min.json"), "utf8")) as { airports: { id: string; n: string; la: number; lo: number; ty: string }[] };
    const rows = d.airports.filter((a) => a.ty === "L" || a.ty === "M").map((a) => [a.id, a.n.replace(/ (International )?Airport$/, ""), +a.la.toFixed(4), +a.lo.toFixed(4), a.ty === "L" ? 1 : 0]);
    this.emitFile({ type: "asset", fileName: "airports.json", source: JSON.stringify(rows) });
  },
});
export default defineConfig({
  root: path.resolve(here, "client/planeapp"),
  base: "/planeapp/",
  resolve: { alias: { "@": path.resolve(here, "client", "src"), "@shared": path.resolve(here, "shared") } },
  // the page carries its own style sheet, not the site's Tailwind
  css: { postcss: { plugins: [] } },
  plugins: [airports()],
  build: { outDir: path.resolve(here, "dist/public/planeapp"), emptyOutDir: true, target: "chrome110", chunkSizeWarningLimit: 3000 },
  server: { fs: { allow: [here] } },
});
