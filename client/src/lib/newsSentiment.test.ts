import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { deriveSentiment } from "./newsSentiment";

const of = (title: string) => deriveSentiment({ title });

test("a keyword inside another word is not a match", () => {
  for (const t of ["City votes against new highway", "Buyers of enterprise software", "Glossary of terms", "Executive order", "Dismissal of the case", "A brisk recordkeeping day"]) {
    assert.equal(of(t), "Neutral", t);
  }
});

test("simple endings count", () => {
  for (const t of ["Shares gain", "Shares gains", "Chipmaker gained", "Stock surges", "Stock surged", "Oil surging", "Tech rallies", "Bank rallied", "Stock beats", "Prices rising", "Shares rose", "Close at new highs", "Profits up"]) {
    assert.equal(of(t), "Bullish", t);
  }
  for (const t of ["Shares fall", "Stock falls", "Shares dropped", "Jobs cut", "Bank warns", "Retailer misses", "Losses mount", "Results disappointing", "Shares fell", "Demand weaker"]) {
    assert.equal(of(t), "Bearish", t);
  }
});

test("each word counts once, and a tie is neutral", () => {
  assert.equal(of("Shares gain, gains, gained as sales fall and risks grow"), "Bearish");
  assert.equal(of("Stock gains despite loss"), "Neutral");
});

test("the description and keywords are read too, across punctuation", () => {
  assert.equal(deriveSentiment({ title: "Update", description: "A record-high close." }), "Bullish");
  assert.equal(deriveSentiment({ title: "Update", keywords: ["recession"] }), "Bearish");
});

test("an outage shows an error with a Try again button, not an empty list", () => {
  const news = readFileSync(new URL("../pages/news.tsx", import.meta.url), "utf8");
  assert.match(news, /import \{ deriveSentiment, type SentimentLabel \} from "@\/lib\/newsSentiment";/);
  assert.match(news, /\{isError && !isLoading && \([\s\S]*?extractErrorMessage\(error, "The news could not be loaded\."\)[\s\S]*?Try again\s*<\/button>/);
  assert.match(news, /\{!isLoading && !isError && articles\.length === 0 && \(/, "the empty text is for an answer with no stories");
  assert.match(news, /isError && articles\.length === 0 \? 'News could not be loaded'/, "the status line does not say 0 stories");
});
