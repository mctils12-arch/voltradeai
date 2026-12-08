// client/src/lib/designTokens.ts. Run: npx tsx --test client/src/lib/designTokens.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { DESIGN_TOKEN_VALUE } from "./designTokens.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const indexCss = readFileSync(path.resolve(here, "../index.css"), "utf8");
const designMd = readFileSync(path.resolve(here, "../../../DESIGN.md"), "utf8");

test("every token value equals index.css :root and DESIGN.md's table", () => {
  for (const [tok, v] of Object.entries(DESIGN_TOKEN_VALUE)) {
    assert.match(indexCss, new RegExp(`${tok}:\\s*${v}\\b`, "i"), `${tok} in index.css`);
    assert.ok(designMd.includes(`\`${tok}\` | \`${v}\``), `${tok} in DESIGN.md`);
  }
});
