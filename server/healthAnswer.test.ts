import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { botRunning, healthAnswer, shortHealth } from "./healthAnswer";
import type { HealthPayload } from "./healthGate";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const full = (bot: Record<string, unknown> | undefined, status = "ok"): HealthPayload => ({
  timestamp: "2026-12-29T07:00:00.000Z", status, serving: { ok: true },
  checks: { server: { status: "ok", uptime_s: 5 }, database: { status: "ok" }, bot },
});
const active = { status: "active", engineKill: { status: "ok" }, liveness: { dark: false } };

test("the short answer is four plain fields and nothing else", () => {
  assert.deepEqual(healthAnswer(full(active), "1.0.1", false),
    { timestamp: "2026-12-29T07:00:00.000Z", status: "ok", server_version: "1.0.1", bot_running: true });
  for (const v of Object.values(shortHealth(full(active, "degraded"), "1.0.1"))) assert.notEqual(typeof v, "object");
});

test("a yes only when the loop is on and neither kill switch is latched", () => {
  assert.equal(botRunning(full(active)), true);
  assert.equal(botRunning(full({ ...active, engineKill: { status: "unknown" } })), true); // no scan yet since the boot
  for (const bot of [{ ...active, status: "killed" }, { ...active, status: "stopped" }, { ...active, engineKill: { status: "latched" } }, {}, undefined])
    assert.equal(botRunning(full(bot)), false);
});

test("the full answer keeps every check and gains the short one's fields", () => {
  const f = full(active, "degraded");
  const a = healthAnswer(f, "1.0.1", true) as Record<string, unknown>;
  assert.deepEqual(a, { ...f, server_version: "1.0.1", bot_running: true });
});

test("the handler: owner's session or the operator's token for the full one, one code for both, history from the full checks", () => {
  const src = fs.readFileSync(path.join(HERE, "bot.ts"), "utf8");
  const h = src.slice(src.indexOf('app.get("/api/health"'));
  const body = h.slice(0, h.indexOf("\n  });"));
  assert.match(body, /const trusted = isOwnerSession\(req\) \|\| checkDiagToken\(process\.env, String\(req\.headers\["x-diag-token"\] \|\| ""\)\);/);
  assert.equal(body.match(/\.json\(/g)?.length, 1);
  assert.match(body, /res\.status\(httpCode\)\.json\(healthAnswer\(checks, pkgVersion, trusted\)\)/);
  assert.ok(body.indexOf("recordHealthSnapshot(checks)") > 0 && body.indexOf("recordHealthSnapshot(checks)") < body.indexOf("healthAnswer("));
});
