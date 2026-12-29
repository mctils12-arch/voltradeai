// Run: npx tsx --test client/src/lib/navMenu.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { menuOnHover, menuOnPress, type OpenMenu } from "./navMenu.ts";

type M = OpenMenu<"trade" | "data"> | null;

test("a mouse: resting on it opens it, the click keeps it, a second click closes it", () => {
  let s: M = menuOnHover<"trade" | "data">(null, "data");
  assert.equal(s?.id, "data");
  s = menuOnPress(s, "data");
  assert.equal(s?.id, "data", "the click does not take away what the pointer opened");
  s = menuOnHover(s!, "data");
  assert.equal(menuOnPress(s, "data"), null, "crossing the menu does not forget the press");
});

test("a finger or the keyboard: the first press opens, the next one closes", () => {
  const tap = menuOnPress(menuOnHover<"trade" | "data">(null, "trade"), "trade"); // the browser's hover comes with the tap
  assert.equal(tap?.id, "trade");
  assert.equal(menuOnPress(tap, "trade"), null);
  const enter = menuOnPress<"trade" | "data">(null, "data");
  assert.equal(enter?.id, "data");
  assert.equal(menuOnPress(enter, "data"), null);
});

test("going to the other menu, by pointer or by press, opens that one", () => {
  const open: M = { id: "trade", by: "press" };
  assert.deepEqual(menuOnHover<"trade" | "data">(open, "data"), { id: "data", by: "hover" });
  assert.deepEqual(menuOnPress<"trade" | "data">(open, "data"), { id: "data", by: "press" });
  const home = fs.readFileSync(new URL("../pages/home.tsx", import.meta.url), "utf8");
  assert.match(home, /onClick=\{\(\) => pressMenu\(menu\.id\)\}/);
});
