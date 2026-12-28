// ONE NAME, ONE THING (2026-12-28): ".vt-pick" was a box with a background on the bot's page and the layer that holds the
// ring of a tapped object on the map; the bot's background painted half the live map dark. A class that a plain rule
// (".x { background: … }") paints is used by the trading pages or by the map, never by both.
// Run: npx tsx --test client/src/lib/cssClassOwners.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const files = (fs.readdirSync(root, { recursive: true }) as string[]).map((f) => f.split(path.sep).join("/"));
const read = (f: string) => fs.readFileSync(path.join(root, f), "utf8");

const TRADING = /^(?:bot|cockpit|trade)\//;
const MAP = /^(?:pages\/datamap\.tsx|hooks\/|components\/(?:Map|Panel|Time|Google3d|Past|Plan|Voyage|Flight|Layer|Year|Region|Camera|Analyst|SatFinder))/;

/** the clash itself: its own fix gives one of the two another name, and this line can go */
const KNOWN: string[] = [];

const painted = (css: string): Set<string> => new Set(
  [...css.replace(/\/\*[\s\S]*?\*\//g, "").matchAll(/(?:^|\})\s*\.([a-z][\w-]*)\s*\{([^{}]*)(?=\})/g)]
    .filter((m) => /(?:^|;)\s*background(?:-color)?\s*:/.test(m[2])).map((m) => m[1]));

const classesIn = (tsx: string): Set<string> => new Set(
  [...tsx.matchAll(/className=(?:"([^"]*)"|\{[^}]*?[`"]([^`"]*)[`"])/g)].flatMap((m) => (m[1] ?? m[2]).split(/[\s$]+/)).filter(Boolean));

test("no painted class is used by the trading pages and by the map", () => {
  const paint = painted(files.filter((f) => f.endsWith(".css")).map(read).join("\n"));
  const used = (where: RegExp) => new Set(files.filter((f) => f.endsWith(".tsx") && !f.includes(".test.") && where.test(f)).flatMap((f) => [...classesIn(read(f))]));
  const trading = used(TRADING), map = used(MAP);
  assert.ok(paint.size > 200 && trading.size > 100 && map.size > 100, "the sources were read");
  assert.deepEqual([...paint].filter((c) => trading.has(c) && map.has(c) && !KNOWN.includes(c)), []);
});

test("the readers see a plain painted rule, and a class written either way", () => {
  assert.deepEqual([...painted(".a { color: red; background: blue; } .page .b { background: red; } .c { color: red; }")], ["a"]);
  const seen = classesIn('<i className="a b" /><i className={`c${on ? " d" : ""}`} />');
  for (const c of ["a", "b", "c"]) assert.ok(seen.has(c), c);
});
