import { test } from "node:test";
import assert from "node:assert/strict";
import * as city from "./nightCity";

test("the picture always covers its box and its lights sit on it", () => {
  for (const [w, h] of [[1440, 900], [1920, 1080], [1024, 1366], [390, 300]]) for (const pic of [city.WIDE, city.NARROW]) {
    const r = city.coverRect({ w, h }, pic, 1, 1);
    assert.ok(r.x <= 1e-6 && r.y <= 1e-6 && r.x + r.w >= w - 1e-6 && r.y + r.h >= h - 1e-6, `${w}x${h}`);
    assert.ok(Math.abs(r.w / r.h - pic.width / pic.height) < 1e-9, "not stretched");
  }
  for (const pic of [city.WIDE, city.NARROW]) {
    assert.ok(pic.windows.length >= 40);
    for (const [x, y, w, h, dark] of pic.windows) assert.ok(x >= 0 && y >= 0 && x + w <= 10_000 && y + h <= 10_000 && /^#[0-9a-f]{6}$/.test(dark));
  }
});
test("only a few windows are dark at once, and none jumps", () => {
  const n = city.WIDE.windows.length;
  for (let t = 0; t < 300; t += 0.25) {
    let dark = 0;
    for (let i = 0; i < n; i++) {
      const d = city.windowDark(i, t); dark += d;
      assert.ok(d >= 0 && d <= 1 && Math.abs(city.windowDark(i, t + 0.25) - d) <= 0.25 / 1.2 + 1e-6);
    }
    assert.ok(dark < n * 0.4, `${dark} of ${n} dark`);
  }
  for (let t = 0; t < 10; t += 0.05) assert.ok(city.lampLight(1, t) >= 0 && city.lampLight(1, t) <= 1);
});
