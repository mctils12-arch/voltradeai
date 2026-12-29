// ops/railway_watch_patterns.txt — which releases Railway skips (2026-12-29,
// owner: "Start the free fixes"; the page's own list 2026-12-29). A skipped release does not restart the
// server, so nothing it skips may be part of what the server runs: the bundles,
// the files script/build.ts stages, and what the Dockerfile copies.
// Run: npx tsx --test server/watchPatterns.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";
import { listFiles, watchRules } from "../script/pageRelease";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const read = (f: string) => fs.readFileSync(path.join(root, f), "utf8");
const lines = (f: string) => read(f).split("\n").map((l) => l.trim()).filter((l) => l && !l.startsWith("#"));
const patterns = lines("ops/railway_watch_patterns.txt");
const tracked = execFileSync("git", ["ls-files", "-z"], { cwd: root, encoding: "utf8", maxBuffer: 64 * 1024 * 1024 }).split("\0").filter(Boolean);

const deploys = watchRules(read("ops/railway_watch_patterns.txt"));
/** the page server's own list */
const buildsPage = watchRules(read("ops/railway_page_watch_patterns.txt"));
const release = (...files: string[]): boolean => files.some(deploys);

test("a release of notes, tests and session tools is skipped; anything the site runs is not", () => {
  assert.equal(patterns[0], "**", "everything deploys unless it is named");
  assert.equal(release("research/experiments.md", "research/open_questions.md", "package.json"), false);
  assert.equal(release("CLAUDE.md", "docs/audits/x.md", ".github/workflows/ci.yml", "ci/quarantine.txt"), false);
  assert.equal(release("server/walkforward.test.ts", "client/src/lib/settledTiles.test.ts", "client/src/pages/a/b.test.tsx", "test_floor_study.py", "scripts/job_windows.ts"), false);
  for (const f of [
    "server/bot.ts", "shared/schema.ts", "bot_engine.py", "walkforward.py",
    "strategies/x.py", "alphadesk/x.py", "content/newsletter/2027-01-01-a.md", "datacore/layers.json", "script/build.ts", "scripts/statsUtils.ts",
    "package-lock.json", "requirements.txt", "Dockerfile", "railway.json", "railway.toml", "run_with_daemon.sh", "server/pageRelease.ts", "server/static.ts",
    "tsconfig.json", "backtest_10yr_results.json", "a_folder_nobody_listed/x.ts",
  ]) assert.equal(release("research/experiments.md", f), true, `${f} deploys, also beside a note`);
});

test("a release of the page alone builds the page and leaves the main server running; one that touches both does both", () => {
  const page = (...files: string[]) => files.some(buildsPage);
  for (const f of ["client/src/pages/datamap.tsx", "client/index.html", "client/public/tiles/x.pmtiles", "tailwind.config.ts", "postcss.config.js", "components.json", "attached_assets/login_bg.png", "Dockerfile.page", "server/pageServer.ts"]) {
    assert.equal(release(f, "package.json", "research/experiments.md", "client/src/x.test.ts"), false, `${f} does not restart the main server`);
    assert.equal(page(f), true, `${f} builds a page`);
  }
  for (const f of ["shared/geodesic.ts", "datacore/layers.json", "script/build.ts", "package-lock.json", "vite.config.ts"]) assert.ok(release(f) && page(f), `${f} does both`);
  for (const f of ["server/bot.ts", "bot_engine.py", "research/experiments.md", "package.json", "client/src/x.test.ts"]) assert.equal(page(f), false, `${f} builds no page`);
  // what neither list takes is notes, tests and session tools: nothing that is built can fall between them
  const neither = tracked.filter((f) => !deploys(f) && !buildsPage(f));
  assert.deepEqual(neither.filter((f) => !/^(research|docs|\.github|ci|ops|scripts)\/|\.test\.tsx?$|^(test_\w+|conftest)\.py$|^[^/]+\.md$|^package\.json$/.test(f)), []);
});

test("the build's walk of the folder sees exactly the files git tracks, where they count", () => {
  const seen = listFiles(root).filter(deploys);
  assert.deepEqual(tracked.filter(deploys).filter((f) => !seen.includes(f)), []);
});

test("no file the bundles are built from is skipped", async () => {
  const bundle = (entry: string, client = false) => build({
    entryPoints: [entry], absWorkingDir: root, bundle: true, write: false, metafile: true, packages: "external", outdir: "out", logLevel: "silent",
    platform: client ? "browser" : "node", format: "esm", target: "esnext", jsx: "automatic",
    ...(client ? { alias: { "@": path.join(root, "client/src"), "@shared": path.join(root, "shared"), "@assets": path.join(root, "attached_assets") } } : {}),
    loader: Object.fromEntries([".png", ".svg", ".jpg", ".webp", ".woff", ".woff2", ".wasm", ".geojson", ".glb"].map((e) => [e, "file" as const])),
  });
  const script = read("script/build.ts");
  const named = [...script.matchAll(/entryPoints: \["([^"]+)"\]/g)].map((m) => m[1]);
  const loop = [...(/for \(const \[from, to\] of (\[\[.*\]\])\)/.exec(script)?.[1] ?? "").matchAll(/\["(\w+)", "/g)].map((m) => `server/${m[1]}.ts`);
  assert.ok(named.includes("server/index.ts") && loop.length >= 3, "the build's own list of bundles was read");
  const main = /<script[^>]+src="\/(src\/[^"]+)"/.exec(read("client/index.html"))?.[1];
  assert.ok(main, "the page's entry was read");
  const entries = [...named, ...loop].map((e) => [e, e.startsWith("client/")] as const);
  const all = [...entries, [`client/${main}`, true] as const];
  const built = await Promise.all(all.map(([e, c]) => bundle(e, c)));
  const inputs = (part: boolean) => [...new Set(built.filter((_, i) => all[i][1] === part).flatMap((b) => Object.keys(b.metafile.inputs)))];
  const page = inputs(true), server = inputs(false).filter((f) => f !== "server/pageServer.ts");
  assert.ok(page.length > 300 && server.length > 300, `only ${page.length} and ${server.length} inputs`);
  // both state the release's version from package.json; a skipped release changes nothing else in it
  assert.deepEqual(server.filter((f) => !deploys(f) && f !== "package.json"), []);
  assert.deepEqual(page.filter((f) => !buildsPage(f) && f !== "package.json"), []);
});

test("no file the build stages, runs or copies into the image is skipped", () => {
  const steps = tracked.filter((f) => /^script\/[^/]+\.ts$/.test(f) && !f.endsWith(".test.ts"));
  assert.ok(steps.includes("script/build.ts"));
  const staged = steps.flatMap((f) => [...read(f).matchAll(/\bcp\("([^"]+)"/g)].map((m) => m[1]));
  assert.ok(staged.length > 30, `only ${staged.length} staged files were read`);
  const copied = [...read("Dockerfile").matchAll(/^COPY (?!--from)(.+) \S+$/gm)].flatMap((m) => m[1].split(" ")).filter((s) => s !== ".");
  assert.ok(copied.includes("*.py") && copied.includes("content/"), copied.join(" "));
  const under = (src: string) => tracked.filter((f) => f === src || f.startsWith(src.replace(/\/?$/, "/")) || (src === "*.py" && /^[^/]+\.py$/.test(f)));
  const files = [...staged, ...copied].flatMap((src) => { const hit = under(src); assert.ok(hit.length, `${src} is tracked`); return hit; });
  const skipped = [...new Set([...steps, ...files])].filter((f) => !deploys(f));
  // the page's files are the page server's to bring
  assert.deepEqual(skipped.filter((f) => f.startsWith("client/") && !buildsPage(f)), []);
  assert.deepEqual(skipped.filter((f) => !f.startsWith("client/") && !/^(test_\w+|conftest)\.py$/.test(f) && f !== "package.json"), []);
});

test("no shipped Python imports a skipped test file", () => {
  for (const f of tracked.filter((x) => /^([^/]+|strategies\/.+|alphadesk\/.+)\.py$/.test(x) && deploys(x))) {
    assert.doesNotMatch(read(f), /^\s*(from|import)\s+(test_\w+|conftest)\b/m, f);
  }
});
