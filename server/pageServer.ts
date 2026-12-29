/**
 * pageServer.ts — the page server: the small Railway service that builds the page
 * and hands its files to the main server (server/pageRelease.ts says why).
 *
 * It has no address on the internet: only the private network reaches it, so the
 * main server's account check stays the one way in. No accounts, keys, database
 * or volume here. Three answers:
 *   /api/page_health     the release it holds. Railway's health check asks this, not /health: the
 *                        main server has a page for that one, so its image would pass for this one
 *   /release?have=<id>   the release and its list of files; 204 when `have` is it
 *   /file/<id>/<path>    one file of that release, and nothing that is not listed
 */
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { parseRelease } from "./pageRelease";

export function createPageServer(distDir: string): http.Server {
  const text = fs.readFileSync(path.join(distDir, "page-release.json"), "utf8");
  const release = parseRelease(JSON.parse(text));
  if (!release) throw new Error("dist/page-release.json is not a release");
  const send = (res: http.ServerResponse, status: number, body = "", type = "text/plain") => {
    res.writeHead(status, { "Content-Type": type, "Content-Length": Buffer.byteLength(body), "Cache-Control": "no-store" });
    res.end(body);
  };
  return http.createServer((req, res) => {
    const url = new URL(req.url ?? "/", "http://page");
    if (req.method !== "GET" && req.method !== "HEAD") return send(res, 405);
    if (url.pathname === "/api/page_health") return send(res, 200, JSON.stringify({ status: "ok", page_version: release.version, id: release.id }), "application/json");
    if (url.pathname === "/release") return url.searchParams.get("have") === release.id ? (res.writeHead(204), void res.end()) : send(res, 200, text, "application/json");
    const at = `/file/${release.id}/`;
    const file = url.pathname.startsWith(at) ? url.pathname.slice(at.length) : "";
    if (!Object.hasOwn(release.files, file)) return send(res, 404, "Not found");
    res.writeHead(200, { "Content-Type": "application/octet-stream", "Content-Length": release.files[file][1], "Cache-Control": "no-store" });
    if (req.method === "HEAD") return void res.end();
    fs.createReadStream(path.join(distDir, "public", file)).on("error", () => res.destroy()).pipe(res);
  });
}

if (process.env.PAGE_SERVER === "1") {
  const port = parseInt(process.env.PORT || "8080", 10);
  // no host: node takes both kinds of address (Railway's private network may use either), or the one the machine has
  createPageServer(__dirname).listen(port, () => console.log(`[page-server] listening on ${port}`));
}
