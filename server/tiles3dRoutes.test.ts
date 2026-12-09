// /api/data/3dtiles/{status,root,proxy}, driven over HTTP (3d-1, 2026-12-09).
// A real Express app with the real handlers; a fake fetch that records every
// call in place of Google, a temporary ledger and state file, and a fake
// owner check. Nothing here reaches a network.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import express from "express";
import type { AddressInfo } from "node:net";
import type { RequestHandler } from "express";
import {
  registerTiles3dRoutes, parseGoogleError, scrubGoogleText, rootStatus, GOOGLE_TEXT_CAP,
} from "./tiles3dRoutes";
import { makeRootRow } from "./tiles3dBudget";

const KEY = "AIzaFAKEfakeFAKEfakeFAKEfakeFAKEfake123"; // key-shaped, never real
const DIAG = "d".repeat(32);
const OTHER_KEY_SHAPED = "AIzaSyOTHERotherOTHERotherOTHERother99";

/** Google's error envelope for a 404 root, echoing key-looking strings. */
function googleErrorBody(): string {
  return JSON.stringify({
    error: {
      code: 404,
      status: "NOT_FOUND",
      message: `Requested entity was not found for https://tile.googleapis.com/v1/3dtiles/root.json?key=${KEY} (also ${OTHER_KEY_SHAPED})`,
      details: [{ "@type": "type.googleapis.com/google.rpc.ErrorInfo", reason: `NOT_FOUND_${KEY}`, domain: "googleapis.com" }],
    },
  });
}

interface Harness {
  base: string;
  calls: string[];
  audits: string[];
  logs: string[];
  ledgerFile: string;
  stateFile: string;
  close: () => Promise<void>;
}

/** The owner check stand-in: "owner" cookie passes, anything else 401. */
const fakeOwner: RequestHandler = (req, res, next) => {
  if (String(req.headers.cookie || "").includes("session=owner")) return next();
  return res.status(401).json({ error: "Not authenticated" });
};

async function harness(opts: {
  respond?: (url: string) => Response;
  key?: string;
  ledgerRows?: number;
}): Promise<Harness> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "tiles3d-"));
  const ledgerFile = path.join(dir, "ledger.jsonl");
  const stateFile = path.join(dir, "last.json");
  const now = Date.parse("2026-12-09T12:00:00Z");
  if (opts.ledgerRows) {
    fs.writeFileSync(ledgerFile, Array.from({ length: opts.ledgerRows }, () => JSON.stringify(makeRootRow(now))).join("\n") + "\n");
  }
  const calls: string[] = [];
  const audits: string[] = [];
  const logs: string[] = [];
  const fetchImpl = (async (u: string) => {
    calls.push(u);
    return opts.respond ? opts.respond(u) : new Response("{}", { status: 200 });
  }) as unknown as typeof fetch;
  const app = express();
  registerTiles3dRoutes(app, {
    ownerGate: fakeOwner,
    env: { GOOGLE_MAPS_API_KEY: opts.key ?? KEY, DIAG_TOKEN: DIAG } as NodeJS.ProcessEnv,
    fetchImpl,
    ledgerFile,
    stateFile,
    now: () => now,
    audit: (type, message) => audits.push(`${type}: ${message}`),
    log: (line) => logs.push(line),
  });
  const server = app.listen(0);
  await new Promise((r) => server.once("listening", r));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  return {
    base, calls, audits, logs, ledgerFile, stateFile,
    close: () => new Promise((r) => { server.close(() => { fs.rmSync(dir, { recursive: true, force: true }); r(); }); }),
  };
}

const ledgerSnapshot = (f: string) => (fs.existsSync(f) ? fs.readFileSync(f, "utf8") : null);
const statSnapshot = (f: string) => (fs.existsSync(f) ? fs.statSync(f).mtimeMs : null);

test("an unauthorised /root gets 401 before the ledger is read and before any call to Google", async () => {
  const h = await harness({ ledgerRows: 2 });
  try {
    const before = ledgerSnapshot(h.ledgerFile);
    const mtime = statSnapshot(h.ledgerFile);
    // watch the ledger file for any read
    let reads = 0;
    const origRead = fs.readFileSync;
    (fs as any).readFileSync = ((p: any, ...rest: any[]) => {
      if (String(p) === h.ledgerFile) reads++;
      return (origRead as any)(p, ...rest);
    }) as typeof fs.readFileSync;
    let r: Response;
    try {
      r = await fetch(`${h.base}/api/data/3dtiles/root`);
    } finally {
      (fs as any).readFileSync = origRead;
    }
    assert.equal(r.status, 401);
    assert.equal(h.calls.length, 0, "no call to Google");
    assert.equal(reads, 0, "the ledger is not even read");
    assert.equal(ledgerSnapshot(h.ledgerFile), before, "the ledger does not move");
    assert.equal(statSnapshot(h.ledgerFile), mtime);
    assert.equal(fs.existsSync(h.stateFile), false, "no attempt recorded");
  } finally { await h.close(); }
});

test("a wrong diag token and a non-owner session are refused the same way, for /root and /proxy", async () => {
  const h = await harness({});
  try {
    const u = encodeURIComponent("https://tile.googleapis.com/v1/3dtiles/datasets/a/files/b.glb");
    for (const pathQ of ["/api/data/3dtiles/root", `/api/data/3dtiles/proxy?u=${u}`]) {
      const a = await fetch(`${h.base}${pathQ}`, { headers: { "x-diag-token": "wrong".repeat(8) } });
      assert.equal(a.status, 401, pathQ);
      const b = await fetch(`${h.base}${pathQ}`, { headers: { cookie: "session=someone" } });
      assert.equal(b.status, 401, pathQ);
      const c = await fetch(`${h.base}${pathQ}?token=${DIAG}`);
      assert.equal(c.status, 401, `${pathQ}: the token is read from the header only`);
    }
    assert.equal(h.calls.length, 0);
    assert.equal(fs.existsSync(h.ledgerFile), false);
  } finally { await h.close(); }
});

test("the diag token or the owner session reaches Google, and a success is ledgered", async () => {
  const h = await harness({ respond: () => new Response(JSON.stringify({ asset: { version: "1.0" } }), { status: 200 }) });
  try {
    const a = await fetch(`${h.base}/api/data/3dtiles/root`, { headers: { "x-diag-token": DIAG } });
    assert.equal(a.status, 200);
    assert.deepEqual(await a.json(), { asset: { version: "1.0" } });
    const b = await fetch(`${h.base}/api/data/3dtiles/root`, { headers: { cookie: "session=owner" } });
    assert.equal(b.status, 200);
    assert.equal(h.calls.length, 2);
    assert.ok(h.calls[0].startsWith("https://tile.googleapis.com/v1/3dtiles/root.json?key="));
    assert.equal(fs.readFileSync(h.ledgerFile, "utf8").trim().split("\n").length, 2);
    const s = await (await fetch(`${h.base}/api/data/3dtiles/status`)).json();
    assert.equal(s.available, true);
    assert.equal(s.root.result, "ok");
    assert.equal(s.root.last_attempt_at, "2026-12-09T12:00:00.000Z");
  } finally { await h.close(); }
});

test("a failed root returns Google's status / reason / message, and the key appears in no body, log line or audit entry", async () => {
  const h = await harness({ respond: () => new Response(googleErrorBody(), { status: 404, headers: { "content-type": "application/json" } }) });
  try {
    const r = await fetch(`${h.base}/api/data/3dtiles/root`, { headers: { "x-diag-token": DIAG } });
    assert.equal(r.status, 502);
    const text = await r.text();
    const body = JSON.parse(text);
    assert.equal(body.error, "google 3dtiles root 404");
    assert.equal(body.google.http, 404);
    assert.equal(body.google.status, "NOT_FOUND");
    assert.match(body.google.reason, /^NOT_FOUND_/);
    assert.match(body.google.message, /Requested entity was not found/);
    assert.ok(body.google.message.length <= GOOGLE_TEXT_CAP);
    const status = await (await fetch(`${h.base}/api/data/3dtiles/status`)).text();
    const state = fs.readFileSync(h.stateFile, "utf8");
    for (const [name, where] of [["body", text], ["log", h.logs.join("\n")], ["audit", h.audits.join("\n")], ["status", status], ["state file", state]] as const) {
      assert.ok(where.length > 0, `${name} is not empty`);
      assert.equal(where.includes(KEY), false, `${name} carries the key`);
      assert.equal(where.includes(OTHER_KEY_SHAPED), false, `${name} carries a key-shaped string`);
      assert.equal(/AIza[0-9A-Za-z_-]{20,}/.test(where), false, `${name} carries a key-shaped string`);
    }
    assert.equal(h.audits.length, 1);
    assert.match(h.audits[0], /^TILES3D-ROOT-ERROR: google 3dtiles root 404 NOT_FOUND/);
    assert.equal(fs.existsSync(h.ledgerFile), false, "a failed root is not ledgered");
  } finally { await h.close(); }
});

test("/status is public, spends nothing, keeps its fields, and says not tried / the reason / available", async () => {
  const h = await harness({ respond: () => new Response(googleErrorBody(), { status: 404 }) });
  try {
    const first = await (await fetch(`${h.base}/api/data/3dtiles/status`)).json();
    for (const f of ["enabled", "awaiting_key", "note", "budget"]) assert.ok(f in first, `kept field ${f}`);
    assert.equal(first.enabled, true);
    assert.equal(first.awaiting_key, false);
    assert.equal(first.available, false);
    assert.equal(first.root.result, "not_tried");
    assert.match(first.note, /no root request tried yet/);
    assert.equal(h.calls.length, 0, "status never calls Google");
    await fetch(`${h.base}/api/data/3dtiles/root`, { headers: { "x-diag-token": DIAG } });
    const after = await (await fetch(`${h.base}/api/data/3dtiles/status`)).json();
    assert.equal(after.available, false);
    assert.equal(after.root.result, "error");
    assert.equal(after.root.http, 404);
    assert.equal(after.root.google_status, "NOT_FOUND");
    assert.match(after.note, /unavailable: the last root request \(2026-12-09T12:00:00.000Z\) failed — HTTP 404 · NOT_FOUND/);
    assert.equal(h.calls.length, 1);
  } finally { await h.close(); }
});

test("/status with no key says so and stays public", async () => {
  const h = await harness({ key: "" });
  try {
    const s = await (await fetch(`${h.base}/api/data/3dtiles/status`)).json();
    assert.equal(s.enabled, false);
    assert.equal(s.awaiting_key, true);
    assert.equal(s.available, false);
    assert.equal(s.root.result, "no_key");
    assert.match(s.note, /GOOGLE_MAPS_API_KEY not set/);
  } finally { await h.close(); }
});

test("an authorised /root past the budget is refused 429 and Google is not called", async () => {
  const h = await harness({ ledgerRows: 33 });
  try {
    const r = await fetch(`${h.base}/api/data/3dtiles/root`, { headers: { "x-diag-token": DIAG } });
    assert.equal(r.status, 429);
    assert.equal(h.calls.length, 0);
  } finally { await h.close(); }
});

test("/proxy forwards Google's Cache-Control and ETag unchanged", async () => {
  const h = await harness({
    respond: () => new Response(new Uint8Array([1, 2, 3]), {
      status: 200, headers: { "content-type": "model/gltf-binary", "cache-control": "private, max-age=600", etag: '"abc123"' },
    }),
  });
  try {
    const u = encodeURIComponent("https://tile.googleapis.com/v1/3dtiles/datasets/a/files/b.glb?session=s1");
    const r = await fetch(`${h.base}/api/data/3dtiles/proxy?u=${u}`, { headers: { "x-diag-token": DIAG } });
    assert.equal(r.status, 200);
    assert.equal(r.headers.get("cache-control"), "private, max-age=600");
    assert.equal(r.headers.get("etag"), '"abc123"');
    assert.deepEqual([...new Uint8Array(await r.arrayBuffer())], [1, 2, 3]);
    assert.match(h.calls[0], /session=s1/);
    assert.match(h.calls[0], /key=/);
  } finally { await h.close(); }
});

test("/proxy with no caching headers from Google sends private, no-store", async () => {
  const h = await harness({ respond: () => new Response("{}", { status: 200, headers: { "content-type": "application/json" } }) });
  try {
    const u = encodeURIComponent("https://tile.googleapis.com/v1/3dtiles/datasets/a/files/b.json");
    const r = await fetch(`${h.base}/api/data/3dtiles/proxy?u=${u}`, { headers: { cookie: "session=owner" } });
    assert.equal(r.status, 200);
    assert.equal(r.headers.get("cache-control"), "private, no-store");
    assert.equal(r.headers.get("etag"), null);
    await r.text();
  } finally { await h.close(); }
});

test("/proxy keeps its allowlist after the gate", async () => {
  const h = await harness({});
  try {
    const r = await fetch(`${h.base}/api/data/3dtiles/proxy?u=${encodeURIComponent("https://evil.com/v1/3dtiles/x")}`, { headers: { "x-diag-token": DIAG } });
    assert.equal(r.status, 400);
    assert.equal(h.calls.length, 0);
  } finally { await h.close(); }
});

test("parseGoogleError and scrubGoogleText: cut, key removed, non-JSON bodies kept as a message", () => {
  const long = "x".repeat(1000);
  assert.equal(scrubGoogleText(long, KEY).length, GOOGLE_TEXT_CAP);
  assert.equal(scrubGoogleText(`a ${KEY} b`, KEY).includes(KEY), false);
  assert.equal(scrubGoogleText(`token=abc123secret`, "").includes("abc123secret"), false, "shared scrubber runs");
  const g = parseGoogleError(404, "<html>Not Found</html>", KEY);
  assert.deepEqual(g, { http: 404, status: null, reason: null, message: "<html>Not Found</html>" });
  assert.deepEqual(parseGoogleError(500, "", KEY), { http: 500, status: null, reason: null, message: null });
});

test("rootStatus: available only after a success", () => {
  assert.equal(rootStatus(true, null).available, false);
  assert.equal(rootStatus(true, { at: "t", ok: false, http: 404, google_status: "NOT_FOUND", reason: null, message: null }).available, false);
  assert.equal(rootStatus(true, { at: "t", ok: true, http: 200, google_status: null, reason: null, message: null }).available, true);
  assert.equal(rootStatus(false, { at: "t", ok: true, http: 200, google_status: null, reason: null, message: null }).available, false);
});
