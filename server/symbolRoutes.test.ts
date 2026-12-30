// Every page look-up takes BRK-B and BRK.B alike (2026-12-27).
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { normalizeSymbol, toProviderSymbol } from "./marketSymbols";

const SRC = fs.readFileSync("server/routes.ts", "utf8");
const body = (route: string) => { const i = SRC.indexOf(route); assert.ok(i > 0, route); return SRC.slice(i, i + 700); };

test("the look-up routes share one symbol check and pass the dotted form on", () => {
  for (const r of ['app.get("/api/analyze/:ticker"', 'app.get("/api/insights/:ticker"', 'app.get("/api/research/:ticker"', 'app.get("/api/etf/:ticker"', 'app.post("/api/plan"', 'app.get("/api/news"']) {
    assert.match(body(r), /normalizeSymbol\(/, r);
    assert.match(SRC.slice(SRC.indexOf(r), SRC.indexOf(r) + 1200), /toProviderSymbol\(/, r);
  }
});

test("nothing that reaches a command line can hold a quote, space or leading dash", () => {
  for (const bad of ['A"B', "A B", "-X", "A;B", "$(x)", "`x`", "A\nB", "", "ABCDEFGHIJK"]) assert.equal(normalizeSymbol(bad), null, bad);
  assert.equal(toProviderSymbol(normalizeSymbol("brk-b") as string), "BRK.B");
});

test("the word SCAN is refused: analyze.py reads it as the whole-market command", () => {
  assert.match(body('app.get("/api/analyze/:ticker"'), /ticker === "SCAN"/);
});
