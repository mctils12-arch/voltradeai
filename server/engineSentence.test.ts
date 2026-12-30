import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { exec } from "node:child_process";
import { promisify } from "node:util";
import { engineSentence } from "./engineSentence";

test("only a sentence the engine wrote is passed on", () => {
  assert.equal(engineSentence({ stdout: '{"error": "There is no live price for X right now."}\n' }), "There is no live price for X right now.");
  for (const other of [undefined, null, new Error("timeout"), { stdout: "" }, { stdout: "Traceback" }, { stdout: '{"error": ' }, { stdout: "null" }, { stdout: '{"error": {"code": 1}}' }, { stdout: '{"price": 1}' }]) {
    assert.equal(engineSentence(other), null);
  }
});

test("the planner's own refusal reaches the route's failure branch", async () => {
  const payload = Buffer.from(JSON.stringify({ ticker: "X", account_value: 1000, risk_pct: 0 })).toString("base64");
  const err = await promisify(exec)(`python3 -m alphadesk plan --payload "${payload}"`, { cwd: "alphadesk" }).then(() => null, (e: unknown) => e);
  assert.equal(engineSentence(err), "Risk per trade must be more than 0% and no more than 100%.");
});

test("the plan route answers 400 with it, before its general failure", () => {
  const src = fs.readFileSync("server/routes.ts", "utf8");
  const route = src.slice(src.indexOf('app.post("/api/plan"')).split("\n  });")[0];
  assert.match(route, /const said = engineSentence\(err\);\s*if \(said\) return res\.status\(400\)\.json\(\{ error: said \}\);[\s\S]*status\(500\)\.json\(\{ error: "Trade plan failed\."/);
});
