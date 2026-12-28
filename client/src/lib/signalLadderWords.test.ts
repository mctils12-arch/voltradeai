import { test } from "node:test";
import assert from "node:assert/strict";
import { ENTRY_WORDS, STAGES, STATUS_WORDS, entryWords, ladderSummaryLine, lastUpdated, CATEGORY_WORDS } from "./signalLadderWords";
import { loadSignalLadder } from "../../../server/signalLadder";

const ladder = loadSignalLadder();
const ids = new Set(ladder.roots.map((r) => r.id));

test("every entry in the log has plain words, and no words are left over", () => {
  assert.deepEqual(ladder.roots.filter((r) => !ENTRY_WORDS[r.id]).map((r) => r.id), [], "write these in ENTRY_WORDS");
  assert.deepEqual(Object.keys(ENTRY_WORDS).filter((id) => !ids.has(id)), []);
  for (const r of ladder.roots) {
    assert.ok(STATUS_WORDS[r.status], `no words for status ${r.status}`);
    assert.ok(CATEGORY_WORDS[r.category], `no words for category ${r.category}`);
  }
});

test("an entry that failed says so in its own sentence", () => {
  for (const r of ladder.roots) {
    if (!/_fail$|^killed$/.test(r.status)) continue;
    assert.match(entryWords(r).result, /\bnot\b|fail|Neither|None|no difference|no clear|did worse|found nothing/i, r.id);
  }
});

test("an entry that only shows data claims nothing", () => {
  for (const r of ladder.roots) {
    if (r.status !== "raw_only") continue;
    assert.match(entryWords(r).result, /no forecast|have not tested|not by itself/, r.id);
  }
});

test("no entry leaks the log's own language", () => {
  const jargon = /gate|kill|hypothes|root\b|raw\b|ladder|pre-regist|bonferroni|\.(ts|tsx|py|md|json)\b|research\/|v1\.0|\bp\s?[=<]|—/i;
  for (const [id, w] of Object.entries(ENTRY_WORDS)) {
    assert.doesNotMatch(w.name, jargon, id);
    assert.doesNotMatch(w.result, jargon, id);
  }
  for (const s of STAGES) assert.doesNotMatch(s.means, jargon);
});

test("an entry added to the log before its words are written still shows, by its status", () => {
  const w = entryWords({ id: "new_one", name: "New idea", status: "gate2_fail" });
  assert.equal(w.name, "New idea");
  assert.match(w.result, /did not/);
});

test("the list's date is its newest entry, not the file's old stamp", () => {
  assert.equal(lastUpdated([{ last_update_date: "2026-07-04" }, { last_update_date: "2026-12-21" }], "2026-08-02"), "2026-12-21");
  assert.equal(lastUpdated([], undefined), null);
  const newest = lastUpdated(ladder.roots, ladder.compiled)!;
  assert.ok(ladder.roots.every((r) => r.last_update_date <= newest));
});

test("the summary counts failures as failures", () => {
  assert.equal(ladderSummaryLine([{ status: "gate2_pass" }, { status: "killed" }, { status: "gate1_fail" }, { status: "raw_only" }, { status: "gate1_pass" }]),
    "5 data sources and ideas. 1 showed a pattern, 2 failed, 1 is still open, and 1 is data that we only show.");
});
