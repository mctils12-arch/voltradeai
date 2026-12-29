// New page files behind the real account check (server/accountGate.ts, server/pageRelease.ts).
import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import net from "node:net";
import type { AddressInfo } from "node:net";
import os from "node:os";
import path from "node:path";
import express from "express";
import { accountGate, LOCKED_FILES, OPEN_FILES } from "./accountGate";
import { createPageFollower, type PageRelease } from "./pageRelease";
import { createPageServer } from "./pageServer";
import { serveStatic } from "./static";

const sha = (s: string) => createHash("sha256").update(s).digest("hex");
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "vt-pagegate-"));
process.on("exit", () => fs.rmSync(tmp, { recursive: true, force: true }));
function dist(name: string, built: number, files: Record<string, string>) {
  const dir = path.join(tmp, name), table: PageRelease["files"] = {};
  for (const [f, t] of Object.entries(files)) { fs.mkdirSync(path.dirname(path.join(dir, "public", f)), { recursive: true }); fs.writeFileSync(path.join(dir, "public", f), t); table[f] = [sha(t), Buffer.byteLength(t)]; }
  const release: PageRelease = { v: 1, id: sha(name).slice(0, 16), version: "1.0.1", built_at: built, server_key: sha("k"), files: table, versions: { files: {}, bucket: {} } };
  fs.writeFileSync(path.join(dir, "page-release.json"), JSON.stringify(release));
  return { dir, release };
}
const up = async (h: http.Server) => { await new Promise<void>((ok) => h.listen(0, "127.0.0.1", ok)); return (h.address() as AddressInfo).port; };
/** the address exactly as written: fetch would tidy it first */
const raw = (port: number, p: string) => new Promise<string>((ok, no) => { let t = ""; const s = net.connect(port, "127.0.0.1", () => s.write(`GET ${p} HTTP/1.1\r\nHost: x\r\nAccept: */*\r\nConnection: close\r\n\r\n`)); s.on("data", (d) => { t += d; }).on("close", () => ok(t)).on("error", no); });

test("a file that only the new page has opens nothing without an account, however its address is written", async () => {
  const names = [...LOCKED_FILES].filter((n) => !n.includes(".")), SECRET = "ONLY-WITH-AN-ACCOUNT";
  const locked = (v: string) => Object.fromEntries([...names, "planeapp"].flatMap((n) => [[`${n}/kept.json`, SECRET], [`${n}/${v}.json`, `${SECRET} ${v}`], [`${n}/${v}.json.br`, `${SECRET} br`]]));
  const open = Object.fromEntries([...OPEN_FILES].filter((n) => !n.includes(".")).map((n) => [`${n}/x.js`, "open"]));
  const own = dist("own", 1, { "index.html": "page one", "moon.html": SECRET, ...open, ...locked("old") });
  const next = dist("next", 2, { "index.html": "page two", "moon.html": `${SECRET} two`, ...open, "assets/new.js": "new script", ...locked("new") });
  const pages = createPageServer(next.dir), pagePort = await up(pages);
  const follower = createPageFollower({ base: `http://127.0.0.1:${pagePort}`, own: own.release, workDir: path.join(tmp, "work"), log: () => {} });
  const app = express();
  app.use(accountGate({ signedIn: (r) => r.headers.cookie === "in=1", operator: () => false, version: "1.0.1" }));
  serveStatic(app, path.join(own.dir, "public"), follower);
  const main = http.createServer(app), port = await up(main);
  assert.equal(await follower.check(), "switched");
  assert.match(await raw(port, "/"), /page two/);
  assert.match(await raw(port, "/assets/new.js"), /new script/);
  let tried = 0;
  for (const n of [...names, "planeapp"]) for (const f of ["new.json", "new.json.br", "old.json", "kept.json"]) {
    const p = `/${n}/${f}`;
    for (const a of [p, p.toUpperCase(), `/${p}`, `/.${p}`, `/assets/..${p}`, `/assets/%2e%2e${p}`, `/assets/..%2f${p.slice(1)}`, `/%${n.charCodeAt(0).toString(16)}${p.slice(2)}`, `/${n}%2f${f}`, `/${n}//${f}`, `${p}/`, `${p}?v=1`, `/x/../${n}/${f}`, `/assets/%252e%252e${p}`, `/index.html/..${p}`]) {
      const got = await raw(port, a); tried++;
      assert.ok(!got.includes(SECRET), `${a}: ${got.slice(0, 40)}`);
      assert.match(got, /^HTTP\/1\.1 (30\d|4\d\d) /, a);
    }
    if (f === "new.json") assert.equal(await (await fetch(`http://127.0.0.1:${port}${p}`, { headers: { cookie: "in=1" } })).text(), `${SECRET} new`, p);
  }
  assert.ok(!(await raw(port, "/moon.html")).includes(SECRET));
  assert.ok(tried > 900, String(tried));
  main.closeAllConnections(); main.close(); pages.closeAllConnections(); pages.close();
});
