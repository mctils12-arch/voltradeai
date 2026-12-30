// Sign-in from the Data tab keeps the map and returns to it (owner report
// 2026-12-06, open_questions.md item c2).
// Run: npx tsx --test client/src/lib/signInReturn.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { keepsShellUnderSignIn, tabAfterSignIn, keyBelongsToSignIn } from "./signInReturn.js";

const here = path.dirname(new URL(import.meta.url).pathname);
const home = readFileSync(path.resolve(here, "../pages/home.tsx"), "utf8");
const overlay = readFileSync(path.resolve(here, "../components/SignInOverMap.tsx"), "utf8");

test("the Data tab keeps its shell under the sign-in view; no other tab does", () => {
  assert.equal(keepsShellUnderSignIn("data"), true);
  for (const tab of ["analyze", "research", "scanner", "news", "watchlist", "planner", "taxes", "forecast", "brain", "dossier", "bot", ""]) {
    assert.equal(keepsShellUnderSignIn(tab), false, tab);
  }
});

test("a plain sign-in from the Data tab returns to the Data tab", () => {
  assert.equal(tabAfterSignIn(null, "data"), "data");
});

test("a plain sign-in from any other tab returns to that tab, not to the owner's bot page", () => {
  for (const tab of ["analyze", "research", "scanner", "news", "watchlist", "planner", "taxes"]) {
    assert.equal(tabAfterSignIn(null, tab), tab, tab);
  }
});

test("the tab that asked for the sign-in wins, from the Data tab too", () => {
  assert.equal(tabAfterSignIn("bot", "data"), "bot");
  assert.equal(tabAfterSignIn("forecast", "data"), "forecast");
  assert.equal(tabAfterSignIn("data", "data"), "data"); // an expired session noticed on the map
  assert.equal(tabAfterSignIn("brain", "analyze"), "brain");
});

test("a key belongs to the sign-in view only when its target is inside the view", () => {
  const inside = {};
  const view = { contains: (n: unknown) => n === inside };
  assert.equal(keyBelongsToSignIn(inside, view), true);
  assert.equal(keyBelongsToSignIn({}, view), false);       // the page body, or something behind the view
  assert.equal(keyBelongsToSignIn(null, view), false);
  assert.equal(keyBelongsToSignIn(inside, null), false);    // the view is not mounted
  assert.equal(keyBelongsToSignIn(inside, { contains() { throw new Error("detached"); } }), false);
});

// ── source ratchets: the shell is wired to the rules above ─────────────────
test("home.tsx: the sign-in view replaces the shell only when the tab does not keep it", () => {
  assert.match(home, /const signInOverMap = showLogin && keepsShellUnderSignIn\(activeTab\);/);
  // the one early return of the sign-in view is guarded by the rule
  const returns = home.match(/if \(showLogin[^)]*\) \{/g) || [];
  assert.deepEqual(returns, ["if (showLogin && !signInOverMap) {"]);
});

test("home.tsx: the tab after sign-in comes from the rule, never a bare default", () => {
  assert.match(home, /setActiveTab\(tabAfterSignIn\(pendingTab, activeTab\)\);/);
  assert.doesNotMatch(home, /setActiveTab\(pendingTab \|\| "bot"\)/);
});

test("home.tsx: the browser's Back closes the sign-in view, and closing it forgets the tab that asked", () => {
  assert.match(home, /const onHash = \(\) => \{\s*closeSignIn\(\);/, "any change of address closes it before the address is read");
  assert.match(home, /const closeSignIn = \(\) => \{ setShowLogin\(false\); setSessionNotice\(null\); setPendingTab\(null\); \};/);
  assert.match(home, /if \(!authenticated\) \{ navigate\("\/"\); return; \} closeSignIn\(\);/, "BACK does the same; signed out there is no page behind it, so it leads to the front page");
});

test("home.tsx: over the map, the shell's own controls are inert and the view is drawn by SignInOverMap", () => {
  assert.match(home, /\{signInOverMap && \(\s*<SignInOverMap>\{signInView\}<\/SignInOverMap>/);
  // every top-level part of the shell carries the inert spread: both top
  // bars, the page, the phone's More sheet and the phone's bottom bar
  const spreads = home.match(/\{\.\.\.shellInert\}/g) || [];
  assert.equal(spreads.length, 5, `five shell parts carry the inert spread, found ${spreads.length}`);
  assert.match(home, /<main className="page-container tab-page" \{\.\.\.shellInert\}>/);
});

test("SignInOverMap: keys never reach the map behind the view", () => {
  // a key pressed outside the view is stopped at the window, before any
  // window- or document-level shortcut of the map
  assert.match(overlay, /window\.addEventListener\(type, shield, true\)/);
  assert.match(overlay, /window\.removeEventListener\(type, shield, true\)/);
  assert.match(overlay, /if \(!keyBelongsToSignIn\(e\.target, ref\.current\)\) e\.stopPropagation\(\);/);
  // a key pressed inside the view stops at the view once its own handlers ran
  assert.match(overlay, /onKeyDown=\{stopKey\}/);
  assert.match(overlay, /onKeyUp=\{stopKey\}/);
  assert.match(overlay, /role="dialog"/);
  assert.match(overlay, /aria-modal="true"/);
});
