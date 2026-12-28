import { test } from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { STATE_GLOSSARY, fileAge, plainCadence, plainField, plainTerms, stateWords } from "./streamWords";

const dir = path.resolve(path.dirname(new URL(import.meta.url).pathname), "../../../datacore/manifests");
const manifests = readdirSync(dir).filter((f) => f.endsWith(".json")).map((f) => JSON.parse(readFileSync(path.join(dir, f), "utf8")));

test("no source, schedule or terms line shows a file path, a setting's name or a working note", () => {
  const leak = /server\/|scripts\/|datacore\/|\.(ts|py)\b|[A-Z]{3,}_[A-Z_]{2,}|probed|keyless|tripwire|bot-internal|gate|dedup/i;
  for (const m of manifests) {
    for (const s of [plainField(m.source), plainCadence(m.cadence), plainTerms(m.license)]) {
      assert.doesNotMatch(s, leak, m.stream);
      assert.equal((s.match(/\(/g) ?? []).length, (s.match(/\)/g) ?? []).length, `${m.stream}: a bracket is cut in half: ${s}`);
    }
  }
});

test("every source still has its credit line, whatever its notes hold", () => {
  for (const m of manifests) assert.ok(String(m.attribution ?? "").length > 0, m.stream);
});

test("a working note goes, a fact stays, and a condition stays with its permission", () => {
  assert.equal(plainField("OCC volume-query (marketdata.theocc.com) — keyless CSV, probed live"), "OCC volume-query (marketdata.theocc.com)");
  assert.equal(plainCadence("hourly source (~1-2h publication lag); 2h poll with a 48h window"), "Hourly source (~1-2h publication lag)");
  assert.equal(plainCadence("30-min poll; dedup on time"), "30-min check");
  assert.equal(plainTerms("US government work, public domain; attribution 'U.S. Drought Monitor'"), "US government work, public domain; attribution 'U.S. Drought Monitor'");
  assert.equal(plainTerms("OCC informational use; redistribution of raw data needs OCC permission — bot-internal use OK"), "OCC informational use; redistribution of raw data needs OCC permission");
  assert.equal(plainField(""), "");
});

test("the state is said in words, and no data is never a calm state", () => {
  assert.equal(stateWords("fresh", "live", 6.2), "The newest file is from 6 h ago, which is on time.");
  assert.match(stateWords("late", "stale", 384), /16 days ago\. That is later than expected/);
  assert.match(stateWords("fresh", "no-data", null), /no file/);
  assert.equal(fileAge(null), "no file yet");
  assert.doesNotMatch(STATE_GLOSSARY, /key|poll|volume|manifest/i);
});
