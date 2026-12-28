import { test } from "node:test";
import assert from "node:assert/strict";
import { MIN_DAYS_DEFAULT, attentionHeadline, attentionStatus, scoreText, type AttentionRow } from "./wikiAttentionWords";
import { MIN_BASELINE_DAYS } from "../../../server/wikiAttentionSignal";

const row = (over: Partial<AttentionRow> = {}): AttentionRow => ({ latest_date: "2026-12-26", baseline_days: 90, z_score: 0.4, spike: false, ...over });
const none = row({ latest_date: null, baseline_days: 0, z_score: null });

test("a company with too few days is never called normal, and its score is not shown", () => {
  assert.equal(attentionStatus(row({ baseline_days: 19 }), 20), "too few days");
  assert.equal(attentionStatus(row({ baseline_days: 3, z_score: 5 }), 20), "too few days");
  assert.equal(scoreText(row({ baseline_days: 19 }), 20), "—");
  assert.equal(attentionStatus(row({ baseline_days: 20 }), 20), "normal");
  assert.equal(attentionStatus(row({ z_score: 3.1, spike: true }), 20), "unusual");
  assert.equal(scoreText(row({ z_score: 3.1, spike: true }), 20), "3.10");
  assert.equal(attentionStatus(none, 20), "no data");
  assert.equal(attentionStatus(row({ z_score: null }), 20), "no score");
});

test("no score at all is said, not counted as 0 unusual companies", () => {
  assert.equal(attentionHeadline([none, none], 20), "We hold no page views right now, so no company has a score.");
  assert.equal(attentionHeadline([none, row({ baseline_days: 5 })], 20), "No company has a score yet, because each one needs at least 20 days of page views.");
  assert.doesNotMatch(attentionHeadline([], 20), /^0 of/);
});

test("the headline counts the companies that have a score", () => {
  assert.equal(attentionHeadline([row(), row({ z_score: 2.5, spike: true, latest_date: "2026-12-27" })], 20),
    "1 of 2 companies is being read about far more than usual, as of 2026-12-27.");
  assert.equal(attentionHeadline([row(), row(), none], 20),
    "0 of the 2 companies that have a score are being read about far more than usual, as of 2026-12-26.");
});

test("the fallback minimum is the server's own", () => assert.equal(MIN_DAYS_DEFAULT, MIN_BASELINE_DAYS));
