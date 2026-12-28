import { test } from "node:test";
import assert from "node:assert/strict";
import React, { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { FeedBody, fetchJson, feedPhase, isInterim, keptAtOf, savedAgo } from "./feed";

(globalThis as { React?: typeof React }).React = React; // tsx compiles JSX to React.createElement

const answer = (status: number, body: string) =>
  (async () => new Response(body, { status, headers: { "Content-Type": "application/json" } })) as unknown as typeof fetch;

async function withFetch<T>(f: typeof fetch, run: () => Promise<T>): Promise<T> {
  const real = globalThis.fetch;
  globalThis.fetch = f;
  try { return await run(); } finally { globalThis.fetch = real; }
}

test("a 500 with a JSON body is an error, not an empty feed", async () => {
  await withFetch(answer(500, '{"error":"x"}'), () => assert.rejects(fetchJson("/api/data/x"), /^Error: 500/));
});

test("a page of HTML from the proxy is an error too", async () => {
  await withFetch(answer(200, "<html>"), () => assert.rejects(fetchJson("/api/data/x")));
});

test("a good answer comes back as its body", async () => {
  const d = await withFetch(answer(200, '{"rows":[1]}'), () => fetchJson<{ rows: number[] }>("/api/data/x"));
  assert.deepEqual(d.rows, [1]);
});

test("what a page shows: loading, error, warm-up, then data", () => {
  const base = { data: null, error: false, loading: true, warming: false };
  assert.equal(feedPhase(base), "loading");
  assert.equal(feedPhase({ ...base, loading: false, error: true }), "error");
  assert.equal(feedPhase({ ...base, loading: false, data: { warming_up: true }, warming: true }), "warming");
  assert.equal(feedPhase({ ...base, loading: false, data: { rows: [] } }), "ready");
});

test("a failed refresh keeps the last good answer on the page", () => {
  assert.equal(feedPhase({ data: { rows: [1] }, error: true, loading: false, warming: false }), "ready");
});

test("a saved answer says when it was saved, in words", () => {
  assert.equal(keptAtOf({ rows: [], kept_at: "2026-12-27T20:00:00.000Z" }), "2026-12-27T20:00:00.000Z");
  for (const d of [null, {}, { kept_at: 5 }, { kept_at: "soon" }]) assert.equal(keptAtOf(d), null);
  const at = "2026-12-27T20:00:00.000Z"; const t = Date.parse(at); const min = 60_000;
  assert.equal(savedAgo(at, t + 10_000), "less than a minute ago");
  assert.equal(savedAgo(at, t + min), "1 minute ago");
  assert.equal(savedAgo(at, t + 59.6 * min), "1 hour ago");
  assert.equal(savedAgo(at, t + 3 * 60 * min), "3 hours ago");
  assert.equal(savedAgo(at, t + 3 * 1440 * min), "3 days ago");
  assert.equal(savedAgo(at, t - 5 * min), "less than a minute ago", "a clock that runs behind never says a time to come");
});

test("the page shows a saved answer as data, with its line above", () => {
  const data = { rows: [1], kept_at: "2026-12-27T20:00:00.000Z" };
  assert.equal(feedPhase({ data, error: false, loading: false, warming: false }), "ready");
  const feed = { data, error: false, loading: false, warming: false, retry: () => {} };
  const html = (f: object) => renderToStaticMarkup(createElement(FeedBody, { feed: f as any, children: "FIGURES" }));
  assert.match(html({ ...feed, keptAt: data.kept_at }), /Saved \d+ \w+ ago\..*FIGURES/);
  assert.equal(html({ ...feed, keptAt: null }), "FIGURES");
});

test("a page that has stopped asking says so and offers the button", () => {
  const at = "2026-12-27T20:00:00.000Z";
  const base = { error: false, loading: false, retry: () => {} };
  const html = (f: object) => renderToStaticMarkup(createElement(FeedBody, { feed: f as any, children: "FIGURES" }));
  const warm = { ...base, data: { warming_up: true }, warming: true };
  assert.match(html({ ...warm, stalled: false }), /updates by itself/);
  assert.doesNotMatch(html({ ...warm, stalled: true }), /updates by itself/);
  assert.match(html({ ...warm, stalled: true }), /isn&#x27;t available right now.*Try again/);
  const kept = { ...base, data: { rows: [1], kept_at: at }, warming: false, keptAt: at };
  assert.match(html({ ...kept, stalled: false }), /updates by itself.*FIGURES/);
  assert.match(html({ ...kept, stalled: true }), /has not arrived yet.*Try again.*FIGURES/);
  assert.doesNotMatch(html({ ...kept, stalled: true }), /updates by itself/);
});

test("only a warm-up or a saved answer is asked again on its own", () => {
  assert.equal(isInterim({ warming_up: true }), true);
  assert.equal(isInterim({ rows: [], kept_at: "2026-12-27T20:00:00.000Z" }), true);
  for (const d of [null, {}, { rows: [] }, { warming_up: false }]) assert.equal(isInterim(d), false);
});
