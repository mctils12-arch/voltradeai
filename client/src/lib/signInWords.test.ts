import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { resetAnswer } from "./signInWords";

const page = readFileSync(path.resolve(import.meta.dirname, "../pages/login.tsx"), "utf8");

test("a reset link is said to be on its way only when the server says ok", () => {
  assert.deepEqual(resetAnswer(true, { ok: true, message: "x" }), { sent: true });
  assert.deepEqual(resetAnswer(false, { error: "Email required" }), { sent: false, error: "Email required" });
  assert.deepEqual(resetAnswer(false, { ok: true }), { sent: false, error: "Reset failed" });
  assert.deepEqual(resetAnswer(true, {}), { sent: false, error: "Reset failed" });
  assert.deepEqual(resetAnswer(false, null), { sent: false, error: "Reset failed" });
  assert.match(page, /resetAnswer\(res\.ok, await res\.json\(\)\)/);
});

test("switching between the forms keeps the email that was typed", () => {
  assert.doesNotMatch(page, /setEmail\(""\)/);
  assert.match(page, /const go = [^\n]*setPassword\(""\)/, "the password is still cleared");
});

test("every error is announced, and the page has one heading", () => {
  assert.match(page, /const problem = error && <p className="vt-signin-bad" role="alert">/);
  assert.equal((page.match(/\{problem\}/g) ?? []).length, 4);
  assert.equal((page.match(/<h1\b/g) ?? []).length, 1);
});

test("with less motion asked for, the city is a still picture", () => {
  assert.match(page, /prefers-reduced-motion: reduce/);
});
