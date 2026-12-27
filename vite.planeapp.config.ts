// The plane app: a page of its own at /planeapp/, built apart from the main site so
// neither one's files change when the other does. `npx vite -c vite.planeapp.config.ts`
// serves it alone while working on it.
import { defineConfig } from "vite";
import path from "path";

const here = import.meta.dirname;
export default defineConfig({
  root: path.resolve(here, "client/planeapp"),
  base: "/planeapp/",
  resolve: { alias: { "@": path.resolve(here, "client", "src"), "@shared": path.resolve(here, "shared") } },
  // the page carries its own style sheet, not the site's Tailwind
  css: { postcss: { plugins: [] } },
  build: { outDir: path.resolve(here, "dist/public/planeapp"), emptyOutDir: true, target: "chrome110", chunkSizeWarningLimit: 3000 },
  server: { fs: { allow: [here] } },
});
