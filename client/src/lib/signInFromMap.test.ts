// Signing in from a panel of the map: the map stays, the chat stays, a failed change says so.
// Run: npx tsx --test client/src/lib/signInFromMap.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { announceSignedIn, askSignIn, onAskSignIn, onSignedIn, SIGN_IN_HREF, signInLinkProps } from "./askSignIn.ts";
import { CHAT_KEEP, forgetChat, keepChat, onForgetChat, readChat, type ChatEntry } from "./analystChat.ts";
import { trackedProblem } from "./air/trackedChange.ts";

const read = (rel: string) => fs.readFileSync(new URL(rel, import.meta.url), "utf8");
const store = () => { const m = new Map<string, string>(); return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => { m.set(k, v); }, removeItem: (k: string) => { m.delete(k); } }; };

test("a panel's Sign in opens the view over the map; with no shell to draw it, the link comes back to the map", () => {
  let kept = 0;
  const press = (over: object = {}) => { kept = 0; signInLinkProps.onClick({ preventDefault: () => { kept++; }, ctrlKey: false, metaKey: false, shiftKey: false, ...over }); return kept; };
  assert.equal(askSignIn(), false);
  assert.equal(press(), 0, "the link is followed");
  assert.equal(decodeURIComponent(SIGN_IN_HREF), "/login?next=/app#/data");
  let shown = 0;
  const off = onAskSignIn(() => { shown++; });
  assert.equal(press(), 1);
  assert.equal(press({ ctrlKey: true }), 0, "a new tab when asked for one");
  assert.equal(shown, 1);
  off();
  let told = 0;
  const offDone = onSignedIn(() => { told++; });
  announceSignedIn(); offDone(); announceSignedIn();
  assert.equal(told, 1);
});

test("the chat is there after a reload; an answer that never came is not left working", () => {
  const s = store();
  const chat: ChatEntry<string>[] = [{ id: 1, question: "a", resp: "answer" }, { id: 2, question: "b", resp: null }];
  keepChat(chat, s);
  assert.deepEqual(readChat("lost", s), [chat[0], { id: 2, question: "b", resp: "lost" }]);
  keepChat(Array.from({ length: 50 }, (_, i) => ({ id: i, question: "q", resp: "r" })), s);
  assert.equal(readChat("lost", s).length, CHAT_KEEP);
  assert.equal(readChat("lost", s)[CHAT_KEEP - 1].id, 49, "the newest");
  let cleared = 0;
  const off = onForgetChat(() => { cleared++; });
  forgetChat(s); off();
  assert.deepEqual([readChat("lost", s), cleared], [[], 1]);
});

test("what cannot be read is an empty chat, not a broken pane", (t) => {
  t.mock.method(console, "warn", () => {});
  const s = store();
  for (const bad of ["{", "7", '[null,{"id":"x"}]']) { s.setItem("vt-analyst-chat", bad); assert.deepEqual(readChat("lost", s), [], bad); }
  assert.deepEqual(readChat("lost", null), []);
});

test("a change to the tracked planes that failed says so, and says what to do", () => {
  assert.deepEqual(trackedProblem("remove", "N1", 401), { text: "You are not signed in as the owner. N1 is still tracked.", signIn: true });
  assert.equal(trackedProblem("add", "N1", 403).signIn, true);
  assert.equal(trackedProblem("remove", "N1", null).text, "No connection to the site. N1 is still tracked.");
  assert.equal(trackedProblem("add", "N1", 400, "invalid tail number").text, "Invalid tail number. N1 was not added.");
  assert.match(trackedProblem("read", null, 500).text, /could not be read/);
});

test("wiring: the shell answers, both panels link, and signing out forgets the chat", () => {
  const home = read("../pages/home.tsx"), pane = read("../components/AnalystPane.tsx"), page = read("../pages/datamap.tsx");
  assert.match(home, /useEffect\(\(\) => onAskSignIn\(/);
  assert.match(home, /const handleLoginSuccess = \(\) => \{[\s\S]{0,700}announceSignedIn\(\);/);
  assert.match(home, /const handleLogout = async \(\) => \{[\s\S]{0,450}forgetChat\(\);/);
  assert.match(pane, /\{\.\.\.signInLinkProps\}/);
  assert.match(pane, /keepChat\(next\)/);
  const box = page.slice(page.indexOf("function TrackedPlanesPanel("), page.indexOf("function ServiceLegend("));
  assert.equal((box.match(/\{\.\.\.signInLinkProps\}/g) || []).length, 1, "beside a refused change; everyone on the map is signed in, so the owner-only line offers none");
  assert.match(box, /setProblem\(trackedProblem\("remove", tail,/);
  assert.match(box, /onSignedIn\(\(\) => \{ setProblem\(null\); void load\(\); \}\)/);
});
