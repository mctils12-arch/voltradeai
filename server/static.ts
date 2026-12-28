import express, { type Express } from "express";
import fs from "fs";
import path from "path";
import { siteOrigin } from "./accountGuards";
import { CC_KEEP, loadFileVersions } from "./fileVersions";
import { headFor, publishedIssues, withHead } from "./pageHead";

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
  "pmtiles", "mvt", "pbf", "json", "geojson", "csv", "txt", "gz",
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

const BR_TYPES: Readonly<Record<string, string>> = {
  js: "text/javascript; charset=utf-8", css: "text/css; charset=utf-8", json: "application/json; charset=utf-8",
  svg: "image/svg+xml", wasm: "application/wasm", txt: "text/plain; charset=utf-8",
};

/** The files the build compressed (script/precompress.ts), by URL path. */
function precompressedFiles(root: string): ReadonlySet<string> {
  const out = new Set<string>();
  const walk = (dir: string, url: string) => {
    for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
      if (e.isDirectory()) walk(path.join(dir, e.name), `${url}${e.name}/`);
      else if (e.name.endsWith(".br")) out.add(`${url}${e.name.slice(0, -3)}`);
    }
  };
  walk(root, "/");
  return out;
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
   *   - Map files under a fixed name (2026-12-27) → a tag made from their
   *     CONTENT, not their date. Every release rebuilds the image and re-dates
   *     every file, so the date tag made each visitor download unchanged files
   *     again after each release. Asked for with the matching ?v=, they are kept
   *     for a year (lib/fileVersions.ts, server/fileVersions.ts).
   *   - /sw.js (the on-device map store) → always checked, so a fix reaches
   *     every device on its next visit.
   */
  const versions = loadFileVersions(path.join(distPath, "..", "file-versions.json"));
  const cacheHeaders = (res: express.Response, filePath: string) => {
    const rel = path.relative(distPath, filePath).split(path.sep).join("/").replace(/\.br$/, "");
    const version = versions.files[rel];
    // Vite emits hashed filenames under /assets/ — they're immutable
    if (rel.startsWith("assets/") ||
        /-[0-9a-f]{10}\.(bin|webp)$/.test(rel)) { // 3D city tiles carry their hash too (scripts/city3d)
      res.setHeader("Cache-Control", CC_KEEP);
    }
    // index.html (and any HTML at root) must never be cached
    else if (rel.endsWith(".html")) {
      res.setHeader("Cache-Control", "no-cache, no-store, must-revalidate");
      res.setHeader("Pragma", "no-cache");
      res.setHeader("Expires", "0");
    }
    else if (rel === "sw.js") res.setHeader("Cache-Control", "no-cache");
    else if (version) {
      // no-transform: a byte range must arrive as the bytes asked for
      const ranged = rel.endsWith(".pmtiles");
      if (res.req.query.v === version) res.setHeader("Cache-Control", ranged ? `${CC_KEEP}, no-transform` : CC_KEEP);
      // a text file may leave compressed or not, so its tag is a weak one
      res.setHeader("ETag", ranged ? `"${version}"` : `W/"${version}"`);
    }
  };

  // Text files compressed at build time are sent as they are, not compressed again per request.
  const packed = precompressedFiles(distPath);
  app.use((req, res, next) => {
    if ((req.method !== "GET" && req.method !== "HEAD") || req.headers.range || !packed.has(req.path)) return next();
    res.vary("Accept-Encoding");
    if (req.acceptsEncodings("br") !== "br") return next();
    const type = BR_TYPES[req.path.slice(req.path.lastIndexOf(".") + 1)];
    if (!type) return next();
    cacheHeaders(res, path.join(distPath, req.path));
    res.setHeader("Content-Encoding", "br");
    res.setHeader("Content-Type", type);
    // `packed` holds only names found in distPath, so req.path cannot leave it
    res.sendFile(`${req.path.slice(1)}.br`, { root: distPath }, (err) => { if (err && !res.headersSent) { res.removeHeader("Content-Encoding"); next(); } });
  });
  // index: false, so the front page gets its head below like every other page;
  // redirect: false, because `newsletter` is also a folder and /newsletter is the page's address
  app.use(express.static(distPath, { setHeaders: cacheHeaders, index: false, redirect: false }));

  // SPA fallback: any unmatched route returns a fresh index.html.
  // No-cache headers ensure the user always gets the latest bundle references.
  // A missing FILE is a 404, never the page (see FILE_EXTENSIONS). express.static
  // has already answered every file the folder holds, so reaching here with a
  // file extension means it is not there.
  const page = fs.readFileSync(path.join(distPath, "index.html"), "utf8");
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
    const head = headFor(pathname, publishedIssues);
    res.status(head.status).type("html").send(withHead(page, head, siteOrigin()));
  });
}
