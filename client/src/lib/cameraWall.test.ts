import { test } from "node:test";
import assert from "node:assert/strict";
import { addToWall, parseWall, wallColumns, WALL_MAX } from "./cameraWall.ts";
import type { Camera } from "./cameras.ts";

const cam = (id: string, name = id) => ({ id, name, sensors: [] }) as unknown as Camera;
const ids = (w: Camera[]) => w.map((c) => c.id).join("");

test("wall: picks fill in order, a repeat keeps its square, the ninth pushes out the oldest", () => {
  let w: Camera[] = [];
  for (const id of "abcdefgh") w = addToWall(w, cam(id));
  assert.equal(ids(w), "abcdefgh");
  assert.equal(w.length, WALL_MAX);
  w = addToWall(w, cam("c", "renamed"));
  assert.equal(ids(w), "abcdefgh");
  assert.equal(w[2].name, "renamed");
  assert.equal(ids(addToWall(w, cam("i"))), "bcdefghi");
});

test("wall: damaged or foreign saved data never breaks the page", () => {
  assert.deepEqual(parseWall(null), []);
  assert.deepEqual(parseWall("{oops"), []);
  assert.deepEqual(parseWall('{"a":1}'), []);
  assert.equal(ids(parseWall(JSON.stringify([null, 3, { id: "x" }, cam("ok")]))), "ok");
  assert.equal(parseWall(JSON.stringify("abcdefghij".split("").map((x) => cam(x)))).length, WALL_MAX);
});

test("wall: columns suit the window", () => {
  assert.equal(wallColumns(1, 1280, 700), 1);
  assert.equal(wallColumns(2, 1280, 700), 2);
  assert.equal(wallColumns(4, 1280, 700), 2);
  assert.equal(wallColumns(8, 1920, 1000), 4);
  assert.equal(wallColumns(2, 390, 800), 1);
});
