import { test } from "node:test";
import assert from "node:assert/strict";
import { pressRow } from "./pressRow";

test("a table row opens from the keyboard as well as from a click", () => {
  let n = 0, stopped = 0;
  const row = {}, link = {};
  const p = pressRow(() => { n += 1; });
  const key = (k: string, target: unknown = row) => p.onKeyDown({ key: k, target, currentTarget: row, preventDefault: () => { stopped += 1; } });
  assert.equal(p.tabIndex, 0);
  p.onClick(); assert.equal(n, 1);
  key("Enter"); key(" "); assert.equal(n, 3);
  assert.equal(stopped, 2, "Space must not scroll the page");
  key("Tab"); key("a"); assert.equal(n, 3);
  key("Enter", link); assert.equal(n, 3, "a link inside the row keeps its own Enter");
});
