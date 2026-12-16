// Runtime layer status (server/layerRuntimeStatus.ts) + the registry ratchets
// that keep a declared status from drifting away from what the runtime check
// can establish (owner item 2026-12-16: vessels and fires read
// "awaiting_key" in datacore/layers.json while live in production).
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { keyPresent, runtimeLayerStatus, applyRuntimeStatus, type RegistryLayer } from "./layerRuntimeStatus";
import { vesselStreamEnabled } from "./vesselStream";
import { firmsEnabled } from "./nasaFirms";
import { gridDemandEnabled } from "./gridDemand";
import { gridGenerationEnabled } from "./gridGeneration";

const here = path.dirname(fileURLToPath(import.meta.url));
const registry = JSON.parse(fs.readFileSync(path.join(here, "..", "datacore", "layers.json"), "utf8")) as { layers: (RegistryLayer & { source: string })[] };
const byId = new Map(registry.layers.map((l) => [l.id, l]));

// ── the pure derivation ──────────────────────────────────────────────────────
test("key presence: any one name set (non-blank) counts; blank or absent does not", () => {
  assert.equal(keyPresent(["A", "B"], { B: "x" }), true);
  assert.equal(keyPresent(["A"], { A: "" }), false);
  assert.equal(keyPresent(["A"], { A: "   " }), false);
  assert.equal(keyPresent(["A"], {}), false);
});

test("a missing key reads awaiting_key and names the variable; a present key reads the declared status", () => {
  const l = { id: "x", status: "live", requiresEnv: ["EIA_API_KEY"] };
  const off = runtimeLayerStatus(l, {});
  assert.equal(off.status, "awaiting_key");
  assert.match(off.status_note!, /EIA_API_KEY not set/);
  assert.deepEqual(off.status_basis.key, { env: ["EIA_API_KEY"], present: false });
  const on = runtimeLayerStatus(l, { EIA_API_KEY: "k" });
  assert.equal(on.status, "live");
  assert.deepEqual(on.status_basis.key, { env: ["EIA_API_KEY"], present: true });
});

test("the stale-string case: a declared awaiting_key whose key IS present reads live", () => {
  const r = runtimeLayerStatus({ id: "vessels", status: "awaiting_key", requiresEnv: ["AISSTREAM_KEY"] }, { AISSTREAM_KEY: "k" });
  assert.equal(r.status, "live");
  assert.equal(r.status_basis.declared, "awaiting_key");
});

test("planned stays planned whatever the environment; a key never promotes it", () => {
  assert.equal(runtimeLayerStatus({ id: "p", status: "planned", requiresEnv: ["K"] }, { K: "k" }).status, "planned");
});

test("health is consulted only after the key gate: keyless is awaiting_key, not down", () => {
  let called = 0;
  const down = () => { called++; return { status: "down", status_note: "socket silent" }; };
  const l = { id: "vessels", status: "live", requiresEnv: ["AISSTREAM_KEY"] };
  assert.equal(runtimeLayerStatus(l, {}, down).status, "awaiting_key");
  assert.equal(called, 0);
  const r = runtimeLayerStatus(l, { AISSTREAM_KEY: "k" }, down);
  assert.equal(r.status, "down");
  assert.equal(r.status_note, "socket silent");
  assert.equal(r.status_basis.health, "down");
  // a healthy check (null or live) leaves the layer live
  assert.equal(runtimeLayerStatus(l, { AISSTREAM_KEY: "k" }, () => null).status, "live");
  assert.equal(runtimeLayerStatus(l, { AISSTREAM_KEY: "k" }, () => ({ status: "live" })).status, "live");
});

test("a declared awaiting_key with no variable named cannot be checked and says so", () => {
  const r = runtimeLayerStatus({ id: "x", status: "awaiting_key" }, { ANY: "k" });
  assert.equal(r.status, "awaiting_key");
  assert.match(r.status_note!, /no key variable declared/);
});

test("applyRuntimeStatus never mutates the registry objects and never carries a key's value", () => {
  const src = [{ id: "a", status: "live", requiresEnv: ["SECRET_KEY"] }];
  const frozen = JSON.stringify(src);
  const out = applyRuntimeStatus(src, { SECRET_KEY: "sk-very-secret-value" });
  assert.equal(JSON.stringify(src), frozen);
  assert.equal(out[0].status, "live");
  assert.ok(!JSON.stringify(out).includes("sk-very-secret-value"), "presence only — the value never leaves");
});

// ── registry ratchets (drift guards) ─────────────────────────────────────────
test("ratchet: no layer DECLARES awaiting_key — it is a runtime verdict; key-gated layers declare live + requiresEnv", () => {
  for (const l of registry.layers) {
    assert.notEqual(l.status, "awaiting_key",
      `${l.id}: declares "awaiting_key". Declare the steady state ("live") and name the key in requiresEnv; /api/data/layers derives awaiting_key when the key is absent.`);
  }
});

test("ratchet: every awaiting_key-capable layer names the env var(s) it awaits, and each is read by server code", () => {
  const serverSrc = fs.readdirSync(here)
    .filter((f) => f.endsWith(".ts") && !f.endsWith(".test.ts"))
    .map((f) => fs.readFileSync(path.join(here, f), "utf8")).join("\n");
  let gated = 0;
  for (const l of registry.layers) {
    if (l.requiresEnv === undefined) continue;
    gated++;
    assert.ok(Array.isArray(l.requiresEnv) && l.requiresEnv.length > 0, `${l.id}: requiresEnv must be a non-empty list`);
    for (const n of l.requiresEnv) {
      assert.match(n, /^[A-Z][A-Z0-9_]+$/, `${l.id}: ${n} is not an env var name`);
      assert.ok(serverSrc.includes(`env.${n}`), `${l.id}: requiresEnv names ${n}, but no server module reads env.${n} — the gate would be fiction`);
    }
  }
  assert.ok(gated >= 6, `expected the six key-gated layers, found ${gated}`);
});

test("ratchet: layers whose client path shows 'awaiting API key' declare requiresEnv (audit 2026-12-16)", () => {
  const dm = fs.readFileSync(path.join(here, "..", "client", "src", "pages", "datamap.tsx"), "utf8");
  // every literal setStatus("<id>", "awaiting_key") in the map page
  const ids = new Set([...dm.matchAll(/setStatus\("([a-z0-9_]+)", "awaiting_key"\)/g)].map((m) => m[1]));
  // the OpenWeatherMap fields set it through a loop variable (FIELDS, /api/data/weather/global/status)
  for (const id of ["weather_temp", "weather_wind"]) ids.add(id);
  assert.ok(ids.size >= 6);
  for (const id of ids) {
    const l = byId.get(id);
    assert.ok(l, `${id}: the map page gates it on a key but the registry has no such layer`);
    assert.ok(l!.requiresEnv?.length, `${id}: the map page can show "awaiting API key" but the registry names no key (requiresEnv)`);
  }
  // and the source text of a layer that says it needs a key agrees
  for (const l of registry.layers) {
    const s = l.source.toLowerCase();
    const saysKeyed = /(api key|map_key|_key-gated|api_key)/.test(s) && !/no api key|keyless/.test(s);
    if (saysKeyed) assert.ok(l.requiresEnv?.length, `${l.id}: source says it needs a key ("${l.source}") but requiresEnv is not declared`);
  }
});

test("ratchet: each declared key gate agrees with its module's own enable check", () => {
  const pairs: [string, (env: NodeJS.ProcessEnv) => boolean][] = [
    ["vessels", vesselStreamEnabled], ["fires", firmsEnabled],
    ["grid_demand", gridDemandEnabled], ["grid_generation", gridGenerationEnabled],
  ];
  for (const [id, enabled] of pairs) {
    const names = byId.get(id)!.requiresEnv!;
    const envs: NodeJS.ProcessEnv[] = [{}, ...names.map((n) => ({ [n]: "k" }))];
    for (const env of envs) {
      assert.equal(keyPresent(names, env), enabled(env), `${id}: registry gate and module gate disagree for ${JSON.stringify(Object.keys(env))}`);
    }
  }
});

test("the real registry, keyless: exactly the key-gated layers read awaiting_key; with keys, the declared statuses", () => {
  const keyless = applyRuntimeStatus(registry.layers, {});
  const waiting = keyless.filter((l) => l.status === "awaiting_key").map((l) => l.id).sort();
  assert.deepEqual(waiting, registry.layers.filter((l) => l.requiresEnv?.length && l.status !== "planned").map((l) => l.id).sort());
  const allKeys: Record<string, string> = {};
  for (const l of registry.layers) for (const n of l.requiresEnv ?? []) allKeys[n] = "k";
  for (const l of applyRuntimeStatus(registry.layers, allKeys)) assert.equal(l.status, byId.get(l.id)!.status, l.id);
});
