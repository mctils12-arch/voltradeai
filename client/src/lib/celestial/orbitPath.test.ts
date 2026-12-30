// orbitPath tests: the switch for the orbit lines. The lines themselves: orbitCurve.test.ts.

import test from "node:test";
import assert from "node:assert/strict";

import { getOrbitPathsPref, setOrbitPathsPref, subscribeOrbitPathsPref } from "./orbitPath.js";

test("pref store: default on, set/subscribe round trip", () => {
  assert.equal(getOrbitPathsPref(), true, "default ON");
  let fired = 0;
  const off = subscribeOrbitPathsPref(() => { fired++; });
  setOrbitPathsPref(false);
  assert.equal(getOrbitPathsPref(), false);
  assert.equal(fired, 1);
  setOrbitPathsPref(false);
  assert.equal(fired, 1, "no-op set does not notify");
  setOrbitPathsPref(true);
  assert.equal(fired, 2);
  off();
  setOrbitPathsPref(false);
  assert.equal(fired, 2, "unsubscribed");
  setOrbitPathsPref(true); // leave default for other tests
});
