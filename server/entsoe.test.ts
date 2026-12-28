// The parts the three ENTSO-E readers share: one bounded retry, and the
// variable-sized-block (A03) curve. No network: injected fetch, zero waits.
import { test } from "node:test";
import assert from "node:assert/strict";
import { entsoeGet, expandCurve } from "./entsoe";
import { parseLoad } from "./euLoad";
import { parsePrices } from "./euDayAheadPrices";

const answers = (...list: (number | Error)[]) => {
  let n = 0;
  const f = async () => {
    const a = list[n++];
    if (a instanceof Error) throw a;
    return { ok: a === 200, status: a, text: async () => `body ${n}` };
  };
  return { f, calls: () => n };
};

test("retry: a 5xx or no answer is asked once more, a 4xx never, and the second outcome stands", async () => {
  const a = answers(599, 200);
  assert.deepEqual(await entsoeGet("u", a.f, 0), { ok: true, status: 200, body: "body 2" });
  const b = answers(new Error("timeout"), 200);
  assert.equal((await entsoeGet("u", b.f, 0)).status, 200);
  const c = answers(401, 200);
  assert.equal((await entsoeGet("u", c.f, 0)).status, 401);
  assert.equal(c.calls(), 1);
  const d = answers(503, 599, 200);
  assert.equal((await entsoeGet("u", d.f, 0)).status, 599);
  assert.equal(d.calls(), 2, "never a third time");
  await assert.rejects(entsoeGet("u", answers(new Error("one"), new Error("two")).f, 0), /two/);
});

test("expandCurve: A03 holds a value to the next change and to the period's end; A01 gaps stay gaps", () => {
  const listed = [{ pos: 4, v: "7" }, { pos: 1, v: "5" }];
  assert.deepEqual(expandCurve(listed, "A03", 6).map((p) => p.v), ["5", "5", "5", "7", "7", "7"]);
  assert.deepEqual(expandCurve(listed, "A03", 6).map((p) => p.pos), [1, 2, 3, 4, 5, 6]);
  assert.deepEqual(expandCurve(listed, "A01", 6), listed);
  assert.deepEqual(expandCurve(listed, null, 6), listed);
  assert.deepEqual(expandCurve([], "A03", 6), []);
  assert.deepEqual(expandCurve(listed, "A03", NaN), listed, "an unreadable period end fills nothing");
  assert.equal(expandCurve([{ pos: 3, v: "1" }], "A03", 5)[0].pos, 3, "nothing is invented before the first listed point");
});

const series = (body: string) => `<TimeSeries><curveType>A03</curveType>${body}<Period>
 <timeInterval><start>2026-12-27T00:00Z</start><end>2026-12-27T04:00Z</end></timeInterval><resolution>PT60M</resolution>`;

test("a load that did not change since 01:00 is current to the period's end, not hours old", () => {
  const xml = `<GL_MarketDocument>${series("")}
   <Point><position>1</position><quantity>100</quantity></Point>
   <Point><position>2</position><quantity>90</quantity></Point></Period></TimeSeries></GL_MarketDocument>`;
  assert.deepEqual(parseLoad(xml, "BE", "2026-12-27").map((o) => [o.ts, o.mw]),
    [["2026-12-27T00:00", 100], ["2026-12-27T01:00", 90], ["2026-12-27T02:00", 90], ["2026-12-27T03:00", 90]]);
});

test("day-ahead prices: the hours between two listed changes carry the price that held", () => {
  const xml = `<Publication_MarketDocument>${series("<currency_Unit.name>EUR</currency_Unit.name><price_Measure_Unit.name>MWH</price_Measure_Unit.name>")}
   <Point><position>1</position><price.amount>-1.5</price.amount></Point>
   <Point><position>4</position><price.amount>20</price.amount></Point></Period></TimeSeries></Publication_MarketDocument>`;
  assert.deepEqual(parsePrices(xml, "FR", "2026-12-27").map((o) => o.price), [-1.5, -1.5, -1.5, 20]);
});
