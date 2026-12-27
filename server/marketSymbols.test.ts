import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadSnapshots, normalizeSymbol, parseSymbolList, toProviderSymbol } from "./marketSymbols";

const snap = (c: number) => ({ dailyBar: { c } });

/** A provider that knows `known` and refuses a whole request over any other symbol. */
function provider(known: Record<string, number>, refuse: (bad: string) => string = (b) => `invalid symbol: ${b}`) {
  const calls: string[] = [];
  const fetchBatch = async (list: string) => {
    calls.push(list);
    const symbols = list.split(",");
    const bad = symbols.find((s) => !(s in known));
    return bad
      ? { status: 400, json: async () => ({ message: refuse(bad) }) }
      : { status: 200, json: async () => Object.fromEntries(symbols.map((s) => [s, snap(known[s])])) };
  };
  return { calls, fetchBatch };
}

test("normalizeSymbol takes dot and dash class shares and refuses anything else", () => {
  assert.equal(normalizeSymbol(" brk-b "), "BRK-B");
  assert.equal(normalizeSymbol("BRK.B"), "BRK.B");
  for (const bad of ["", "AAPL&feed=x", "AAPL,MSFT", "TOOLONGSYMBOL", "../x", undefined, ["AAPL"], 7]) {
    assert.equal(normalizeSymbol(bad), null, String(bad));
  }
});

test("only a one-letter class after a dash is mapped to a dot", () => {
  assert.equal(toProviderSymbol("BRK-B"), "BRK.B");
  assert.equal(toProviderSymbol("BRK.B"), "BRK.B");
  assert.equal(toProviderSymbol("AAPL"), "AAPL");
  assert.equal(toProviderSymbol("ABC-WS"), "ABC-WS");
});

test("parseSymbolList drops bad entries and repeats, and is capped", () => {
  assert.deepEqual(parseSymbolList("aapl,,BRK-B,$$,AAPL"), ["AAPL", "BRK-B"]);
  assert.equal(parseSymbolList("A,B,C,D", 2).length, 2);
  assert.deepEqual(parseSymbolList(["A"]), []);
});

test("BRK-B is asked as BRK.B and answered as BRK-B, next to the others", async () => {
  const p = provider({ "BRK.B": 500, AAPL: 200 });
  const { data, error } = await loadSnapshots(["AAPL", "BRK-B"], p.fetchBatch);
  assert.equal(error, null);
  assert.deepEqual(p.calls, ["AAPL,BRK.B"]);
  assert.deepEqual(data, { AAPL: snap(200), "BRK-B": snap(500) });
});

test("both spellings in one list each get the price", async () => {
  const { data } = await loadSnapshots(["BRK.B", "BRK-B"], provider({ "BRK.B": 500 }).fetchBatch);
  assert.deepEqual(Object.keys(data ?? {}), ["BRK.B", "BRK-B"]);
});

test("one refused symbol does not cost the others their price", async () => {
  const p = provider({ AAPL: 200, MSFT: 400 });
  const { data, error } = await loadSnapshots(["AAPL", "ZZZZQ", "MSFT"], p.fetchBatch);
  assert.equal(error, null);
  assert.deepEqual(data, { AAPL: snap(200), MSFT: snap(400) });
  assert.equal(p.calls.length, 2, "one extra request");
});

test("a refusal that names no symbol is narrowed by halving, within the call cap", async () => {
  const vague = () => "a symbol is invalid";
  const p = provider({ A: 1, B: 2, C: 3 }, vague);
  const { data } = await loadSnapshots(["A", "B", "BAD", "C"], p.fetchBatch);
  assert.deepEqual(data, { A: snap(1), B: snap(2), C: snap(3) });

  const none = provider({}, vague);
  const list = Array.from({ length: 100 }, (_, i) => `X${i}`);
  await loadSnapshots(list, none.fetchBatch, 12);
  assert.equal(none.calls.length, 12, "a list of junk cannot fan out into hundreds of requests");
});

test("any other refusal is an error, not a missing price", async () => {
  const down = async () => ({ status: 403, json: async () => ({ message: "subscription does not permit querying recent SIP data" }) });
  assert.deepEqual(await loadSnapshots(["AAPL"], down), { data: null, error: "subscription does not permit querying recent SIP data" });
});

test("a symbol the provider answers with null is left out", async () => {
  const nul = async () => ({ status: 200, json: async () => ({ AAPL: snap(1), HALT: null }) });
  assert.deepEqual((await loadSnapshots(["AAPL", "HALT"], nul)).data, { AAPL: snap(1) });
});

// ── Route wiring (source text: routes.ts cannot be imported under the test runner) ──

const routes = fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), "routes.ts"), "utf8");
const routeText = (head: string) => {
  const start = routes.indexOf(head);
  assert.ok(start >= 0, `${head} exists`);
  return routes.slice(start, routes.indexOf("\n  });", start));
};

test("the news route checks the ticker before it goes upstream and reports an outage", () => {
  const r = routeText('app.get("/api/market/news"');
  assert.match(r, /const ticker = asked \? normalizeSymbol\(asked\) : null;\s*if \(asked && !ticker\) \{\s*return res\.status\(400\)/);
  assert.match(r, /symbols=\$\{encodeURIComponent\(toProviderSymbol\(ticker\)\)\}/);
  assert.match(r, /const refusal = alpacaErrorBody\(newsRes\.status, json\);\s*if \(refusal\) \{[\s\S]*?res\.status\(502\)/, "an outage is not an empty list");
  assert.doesNotMatch(r, /error: e\.message/);
});

test("the snapshot route reads through loadSnapshots and answers 502 when the feed is down", () => {
  const r = routeText('app.get("/api/market/snapshots"');
  assert.match(r, /parseSymbolList\(req\.query\.symbols\)/);
  assert.match(r, /loadSnapshots\(symbols,/);
  assert.match(r, /if \(snap\.data === null\) \{[\s\S]*?res\.status\(502\)/);
});

test("the watchlist saves class shares and never answers ok after a failed save", () => {
  const add = routeText('app.post("/api/watchlist/add"');
  assert.match(add, /const ticker = normalizeSymbol\(req\.body\?\.ticker\);\s*if \(!ticker\) return res\.status\(400\)/);
  assert.match(add, /catch \(e\) \{[\s\S]*?return res\.status\(500\)/);
  assert.match(routeText('app.post("/api/watchlist/remove"'), /catch \(e\) \{[\s\S]*?return res\.status\(500\)/);
});
