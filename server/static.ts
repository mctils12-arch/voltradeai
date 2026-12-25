import express, { type Express } from "express";
import fs from "fs";
import path from "path";

/**
 * File extensions that are only ever a FILE, never a page of the app. A request
 * for one that the static folder does not hold is a missing file and gets a 404.
 *
 * 2026-12-08: until now every unmatched request got index.html with a success
 * status. Three power-grid layers asked for `/tiles/power_hifld*.pmtiles`, which
 * left the repo on 2026-07-31; the page came back (206, text/html), PMTiles
 * could not read it, and the layers drew nothing for four months with no
 * error anywhere. A 404 is what lets the client's loaders say "load failed".
 * `.html` is deliberately absent: a page-like path still gets the app.
 */
export const FILE_EXTENSIONS: ReadonlySet<string> = new Set([
  "pmtiles", "spz", "mvt", "pbf", "json", "geojson", "csv", "txt", "gz",
  "png", "jpg", "jpeg", "webp", "gif", "svg", "ico", "avif",
  "js", "mjs", "css", "map", "wasm",
  "woff", "woff2", "ttf", "otf",
  "glb", "gltf", "bin", "ktx2",
]);

/** Is this URL path a request for a file (by its last segment's extension)? */
export function isFileRequest(pathname: string): boolean {
  const last = pathname.split("/").pop() ?? "";
  const dot = last.lastIndexOf(".");
  if (dot <= 0 || dot === last.length - 1) return false;
  return FILE_EXTENSIONS.has(last.slice(dot + 1).toLowerCase());
}

export function serveStatic(app: Express, distDir?: string) {
  const distPath = distDir ?? path.resolve(__dirname, "public");
  if (!fs.existsSync(distPath)) {
    throw new Error(
      `Could not find the build directory: ${distPath}, make sure to build the client first`,
    );
  }

  /**
   * Cache strategy:
   *   - Hashed assets (e.g. /assets/*.js, *.css with content hash in filename)
   *     → cache aggressively forever (1 year, immutable)
   *   - index.html → never cache; always fetch fresh so users get the latest
   *     bundle references after a deploy. Without this, returning users see
   *     stale HTML pointing at JS chunks that no longer exist on the server,
   *     which produces "Failed to fetch dynamically imported module" errors.
   */
  app.use(
    express.static(distPath, {
      setHeaders: (res, filePath) => {
        // Vite emits hashed filenames under /assets/ — they're immutable
        if (filePath.includes(`${path.sep}assets${path.sep}`) ||
            filePath.includes("/assets/") ||
            /-[0-9a-f]{10}\.spz$/.test(filePath)) { // 3D city files carry their hash too (scripts/city_splats)
          res.setHeader("Cache-Control", "public, max-age=31536000, immutable");
        }
        // index.html (and any HTML at root) must never be cached
        else if (filePath.endsWith(".html")) {
          res.setHeader("Cache-Control", "no-cache, no-store, must-revalidate");
          res.setHeader("Pragma", "no-cache");
          res.setHeader("Expires", "0");
        }
      },
    })
  );

  // SPA fallback: any unmatched route returns a fresh index.html.
  // No-cache headers ensure the user always gets the latest bundle references.
  // A missing FILE is a 404, never the page (see FILE_EXTENSIONS). express.static
  // has already answered every file the folder holds, so reaching here with a
  // file extension means it is not there.
  app.use("/{*path}", (req, res) => {
    res.setHeader("Cache-Control", "no-cache, no-store, must-revalidate");
    res.setHeader("Pragma", "no-cache");
    res.setHeader("Expires", "0");
    // app.use trims the mount path from req.path, so read the original URL
    const pathname = new URL(req.originalUrl, "http://localhost").pathname;
    if (isFileRequest(pathname)) {
      res.status(404).type("text/plain").send("Not found");
      return;
    }
    res.sendFile(path.resolve(distPath, "index.html"));
  });
}
