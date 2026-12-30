import express, { type Express } from "express";
import fs from "fs";
import path from "path";
import { siteOrigin } from "./accountGuards";
import { CC_KEEP, loadFileVersions } from "./fileVersions";
import { headFor, publishedIssues, withHead } from "./pageHead";
import { startPageFollower, type PageLayer, type PageSource } from "./pageRelease";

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

export function serveStatic(app: Express, distDir?: string, follow?: PageSource | null) {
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
  const builtIn = loadFileVersions(path.join(distPath, "..", "file-versions.json"));
  // A newer page may stand in front of the built-in one (pageRelease.ts); its table names every file, changed or not.
  const pages = follow === undefined ? startPageFollower(path.join(distPath, "..")) : follow;
  const cacheHeaders = (root: string) => (res: express.Response, filePath: string) => {
    const versions = pages?.current()?.release.versions ?? builtIn;
    const rel = path.relative(root, filePath).split(path.sep).join("/").replace(/\.br$/, "");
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
  const filesOf = (root: string): express.RequestHandler[] => {
    const packed = precompressedFiles(root), headers = cacheHeaders(root);
    return [(req, res, next) => {
      if ((req.method !== "GET" && req.method !== "HEAD") || req.headers.range || !packed.has(req.path)) return next();
      res.vary("Accept-Encoding");
      if (req.acceptsEncodings("br") !== "br") return next();
      const type = BR_TYPES[req.path.slice(req.path.lastIndexOf(".") + 1)];
      if (!type) return next();
      headers(res, path.join(root, req.path));
      res.setHeader("Content-Encoding", "br");
      res.setHeader("Content-Type", type);
      // `packed` holds only names found in root, so req.path cannot leave it
      res.sendFile(`${req.path.slice(1)}.br`, { root }, (err) => { if (err && !res.headersSent) { res.removeHeader("Content-Encoding"); next(); } });
    // index: false, so the front page gets its head below like every other page;
    // redirect: false, because `newsletter` is also a folder and /newsletter is the page's address
    }, express.static(root, { setHeaders: headers, index: false, redirect: false })];
  };
  const run = (steps: readonly express.RequestHandler[], req: express.Request, res: express.Response, next: express.NextFunction) => {
    const step = (i: number): void => { if (i === steps.length) next(); else void steps[i](req, res, (e?: unknown) => (e ? next(e) : step(i + 1))); };
    step(0);
  };

  // The newer page's files first, then the built-in page (the files that did not change), then
  // the scripts of releases shown before, for tabs still open on them.
  const own = filesOf(distPath), made = new WeakMap<PageLayer, express.RequestHandler[]>();
  const stepsOf = (l: PageLayer) => { let s = made.get(l); if (!s) made.set(l, (s = filesOf(l.dir))); return s; };
  app.use((req, res, next) => {
    const now = pages?.current();
    if (!now) return run(own, req, res, next);
    if (now.gone.has(req.path)) return next(); // left the page since this server was built
    const before = req.path.startsWith("/assets/") ? pages!.earlier().flatMap(stepsOf) : [];
    run([...stepsOf(now), ...own, ...before], req, res, next);
  });

  // SPA fallback: any unmatched route returns a fresh index.html.
  // No-cache headers ensure the user always gets the latest bundle references.
  // A missing FILE is a 404, never the page (see FILE_EXTENSIONS). express.static
  // has already answered every file the folder holds, so reaching here with a
  // file extension means it is not there.
  // read once per page release; a release that left index.html as it was brings no copy of it
  const ownIndex = fs.readFileSync(path.join(distPath, "index.html"), "utf8"), indexOf = new WeakMap<PageLayer, string>();
  const indexHtml = (): string => {
    const now = pages?.current();
    if (!now) return ownIndex;
    let html = indexOf.get(now);
    if (html === undefined) {
      const file = path.join(now.dir, "index.html");
      indexOf.set(now, (html = fs.existsSync(file) ? fs.readFileSync(file, "utf8") : ownIndex));
    }
    return html;
  };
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
    res.status(head.status).type("html").send(withHead(indexHtml(), head, siteOrigin()));
  });
}
