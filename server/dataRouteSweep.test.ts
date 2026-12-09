// scripts/data_route_sweep.py builds its route list from the source with a
// regex and a small scanner. This test finds the same list a second,
// independent way: the TypeScript compiler's own parser walks every
// server/*.ts file and collects each `<x>.get("<path>", ...)` call whose first
// argument is a string literal under /api/data/ or /api/v1/data/ with no ':'
// or '*'. The two lists must be identical.
//
// Why not express's router stack: registerRoutes needs the user database,
// the daemon and a dozen pollers to mount, so a booted app is not available
// in a test. The parser is independent of the script's regex (it reads
// tokens, comments and template literals as the compiler does).
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";
import ts from "typescript";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(here, "..");

function astRoutes(): string[] {
  const out = new Set<string>();
  for (const f of fs.readdirSync(here).filter((n) => n.endsWith(".ts") && !n.endsWith(".test.ts")).sort()) {
    const text = fs.readFileSync(path.join(here, f), "utf8");
    const sf = ts.createSourceFile(f, text, ts.ScriptTarget.Latest, false, ts.ScriptKind.TS);
    const visit = (n: ts.Node) => {
      if (ts.isCallExpression(n) && ts.isPropertyAccessExpression(n.expression) && n.expression.name.text === "get"
          && ts.isIdentifier(n.expression.expression) && ["app", "router"].includes(n.expression.expression.text)) {
        const a0 = n.arguments[0];
        if (a0 && (ts.isStringLiteral(a0) || ts.isNoSubstitutionTemplateLiteral(a0))) {
          const p = a0.text;
          if (/^\/api\/(v1\/)?data\//.test(p) && !p.includes(":") && !p.includes("*")) out.add(p);
        }
      }
      ts.forEachChild(n, visit);
    };
    visit(sf);
  }
  return [...out].sort();
}

function scriptRoutes(): Array<{ path: string; skip: string | null }> {
  const tmp = path.join(fs.mkdtempSync(path.join(process.env.TMPDIR || "/tmp", "sweep-")), "routes.json");
  execFileSync("python3", [path.join(root, "scripts", "data_route_sweep.py"), "--dry-run", "--json", tmp], { stdio: "pipe" });
  return JSON.parse(fs.readFileSync(tmp, "utf8")).routes;
}

test("the sweep's route list equals the TypeScript parser's, route for route", () => {
  const fromAst = astRoutes();
  const fromScript = scriptRoutes().map((r) => r.path).sort();
  assert.ok(fromAst.length > 100, `the parser found ${fromAst.length} routes`);
  assert.deepEqual(fromScript, fromAst);
});

test("the owner-only 3D tiles routes are never asked, and /status is", () => {
  const r = Object.fromEntries(scriptRoutes().map((x) => [x.path, x.skip]));
  assert.ok(r["/api/data/3dtiles/root"]);
  assert.ok(r["/api/data/3dtiles/proxy"]);
  assert.equal(r["/api/data/3dtiles/status"], null);
});
