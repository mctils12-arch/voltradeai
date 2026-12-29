// serverBundle.ts — how the server is bundled, in one place: script/build.ts
// writes it, scripts/live_heap_names.ts rebuilds it with a source map to name
// positions in the running bundle. Options that change the output belong here.
import { build as esbuild, type BuildOptions } from "esbuild";
import { readFile } from "fs/promises";

// server deps to bundle to reduce openat(2) syscalls
// which helps cold start times. Only names in package.json can matter here
// (externals = deps - allowlist); 17 Replit-template names that were never
// dependencies (axios, openai, passport, drizzle-orm, ...) were dropped
// 2026-11-06 as dead config — the externals list is unchanged.
// date-fns and zod were dropped with their package.json entries 2026-11-18
// (STALENESS AUDIT: no importer anywhere).
const allowlist = [
  "express",
  "stripe",
  "ws",
];

/** packages left out of every server bundle and read from node_modules at run time */
export async function serverExternals(): Promise<string[]> {
  const pkg = JSON.parse(await readFile("package.json", "utf-8"));
  const allDeps = [
    ...Object.keys(pkg.dependencies || {}),
    ...Object.keys(pkg.devDependencies || {}),
  ];
  return allDeps.filter((dep) => !allowlist.includes(dep));
}

export async function buildServer(extra: BuildOptions = {}) {
  return esbuild({
    entryPoints: ["server/index.ts"],
    platform: "node",
    bundle: true,
    format: "cjs",
    outfile: "dist/index.cjs",
    define: {
      "process.env.NODE_ENV": '"production"',
    },
    minify: true,
    external: await serverExternals(),
    logLevel: "info",
    // [A7 2026-11-03] server/lazyAssets.ts resolves its staged tables from
    // its own directory; under tsx/ESM that is import.meta.url, which the
    // cjs bundle never reaches (it takes the __dirname branch). esbuild
    // still notices the token and would print the empty-import-meta warning
    // on every build — silenced here, deliberately, for that one known site.
    logOverride: { "empty-import-meta": "silent" },
    ...extra,
  });
}
