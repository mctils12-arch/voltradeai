import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { RESET_SENT, resetAnswer } from "./signInWords";

const page = readFileSync(path.resolve(import.meta.dirname, "../pages/login.tsx"), "utf8");

test("a reset link is said to be on its way only when the server says ok", () => {
  assert.deepEqual(resetAnswer(true, { ok: true, message: "x" }), { sent: true });
  assert.deepEqual(resetAnswer(false, { error: "Email required" }), { sent: false, error: "Email required" });
  assert.deepEqual(resetAnswer(false, { ok: true }), { sent: false, error: "Reset failed" });
  assert.deepEqual(resetAnswer(true, {}), { sent: false, error: "Reset failed" });
  assert.deepEqual(resetAnswer(false, null), { sent: false, error: "Reset failed" });
  assert.equal(RESET_SENT, "If an account uses this email, a link is on its way.");
});

test("switching between the forms keeps the email that was typed", () => {
  assert.doesNotMatch(page, /setEmail\(""\)/);
  assert.equal((page.match(/setPassword\(""\)/g) ?? []).length, 2, "the password is still cleared");
});

test("every error is announced, and the page has one heading", () => {
  const errors = page.match(/\{error && <div [^>]*>/g) ?? [];
  assert.equal(errors.length, 4);
  for (const e of errors) assert.match(e, /role="alert"/);
  assert.equal((page.match(/<h1\b/g) ?? []).length, 1);
});

test("with less motion asked for, the page is still: one frame of the city and no falling lines", () => {
  assert.match(page, /if \(!still\) animId = requestAnimationFrame\(draw\);/);
  assert.match(page, /@media \(prefers-reduced-motion: reduce\) \{\s*\.login-motion \{ animation: none !important; \}/);
  assert.equal((page.match(/className="login-motion"/g) ?? []).length, 2);
});
