import { build as esbuild } from "esbuild";
import { build as viteBuild } from "vite";
import { rm, readFile, cp, writeFile } from "fs/promises";
import { computeFileVersions } from "./fileVersions";
import { writePlanePage } from "./planePage";
import { precompress } from "./precompress";
import { computePageRelease } from "./pageRelease";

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

/** `--page`: the page server's build (Dockerfile.page) — the page, its list of files and the small server that hands them over */
const PAGE_ONLY = process.argv.includes("--page");

async function buildAll() {
  const startedAt = Date.now();
  await rm("dist", { recursive: true, force: true });

  console.log("building client...");
  await viteBuild();

  // The plane page's own files (/planeapp/), after the client build, because that one empties dist/public.
  await writePlanePage("dist/public");

  // The on-device map store's worker (client/src/sw.ts): one small file at the
  // site's root, because a worker only covers addresses below its own.
  await esbuild({ entryPoints: ["client/src/sw.ts"], bundle: true, minify: true, format: "iife", platform: "browser", target: "es2020", outfile: "dist/public/sw.js", logLevel: "info" });
  await writeFile("dist/file-versions.json", JSON.stringify(computeFileVersions(process.cwd())));
  const br = await precompress("dist/public");
  console.log(`compressed ${br.files} text files: ${(br.from / 1e6).toFixed(1)} MB -> ${(br.to / 1e6).toFixed(1)} MB`);

  await writeFile("dist/page-release.json", JSON.stringify(computePageRelease(process.cwd(), startedAt)));
  // In both builds: until 2027-01-01 Railway builds the page service with the root railway.json too, so with
  // the main Dockerfile, whatever its own settings say. Its start command then finds this file in either image.
  await esbuild({ entryPoints: ["server/pageServer.ts"], platform: "node", bundle: true, format: "cjs", outfile: "dist/page-server.cjs", define: { "process.env.NODE_ENV": '"production"' }, minify: true, logLevel: "info" });
  if (PAGE_ONLY) return;

  console.log("building server...");
  const pkg = JSON.parse(await readFile("package.json", "utf-8"));
  const allDeps = [
    ...Object.keys(pkg.dependencies || {}),
    ...Object.keys(pkg.devDependencies || {}),
  ];
  const externals = allDeps.filter((dep) => !allowlist.includes(dep));

  await esbuild({
    entryPoints: ["server/index.ts"],
    platform: "node",
    bundle: true,
    format: "cjs",
    outfile: "dist/index.cjs",
    define: {
      "process.env.NODE_ENV": '"production"',
    },
    minify: true,
    external: externals,
    logLevel: "info",
    // [A7 2026-11-03] server/lazyAssets.ts resolves its staged tables from
    // its own directory; under tsx/ESM that is import.meta.url, which the
    // cjs bundle never reaches (it takes the __dirname branch). esbuild
    // still notices the token and would print the empty-import-meta warning
    // on every build — silenced here, deliberately, for that one known site.
    logOverride: { "empty-import-meta": "silent" },
  });

  // the recorded-sky reader is a process of its own (server/skyHelper.ts says why)
  // and so is the night step that makes a day file (server/skyNight.ts), with its reading thread
  for (const [from, to] of [["skyReader", "sky-reader"], ["skyNightJob", "sky-night"], ["skyBuildWorker", "sky-worker"]]) {
    await esbuild({ entryPoints: [`server/${from}.ts`], platform: "node", bundle: true, format: "cjs", outfile: `dist/${to}.cjs`, define: { "process.env.NODE_ENV": '"production"' }, minify: true, external: externals, logLevel: "info", logOverride: { "empty-import-meta": "silent" } });
  }

  // [REPAIR 2026-07-07] Runtime datacore files → dist/datacore/. The
  // production image ships dist/ only (frozen Dockerfile — no repo
  // datacore/ tree), so server code that READS these from disk at
  // runtime (streamsInventory manifests, platformStats sentinel2
  // freshness) found nothing on Railway. Statically-imported JSON is
  // unaffected (esbuild inlines it). Keep this list to what the server
  // actually reads at runtime — datacore/ is 254MB (sentinel2 chips);
  // the runtime set is ~184KB. See server/repoFiles.ts for resolution.
  console.log("copying runtime datacore files into dist/ ...");
  await cp("datacore/manifests", "dist/datacore/manifests", { recursive: true });
  await cp("datacore/sentinel2/readings.jsonl", "dist/datacore/sentinel2/readings.jsonl");
  // [PIPELINE 2026-12-16] imagery_weekly_job.py (repo root) reads the watched-site list
  await cp("datacore/sites/strategic_sites.json", "dist/datacore/sites/strategic_sites.json");
  // [PRODUCT 2026-12-29] server/cushingTanks.ts and cushing_tanks.py read the tank list, the readings and the reference ground
  await cp("datacore/cushing_tanks", "dist/datacore/cushing_tanks", { recursive: true });
  // QC-2 (2026-08-11): airportsIndex reads the OurAirports catalog at runtime
  await cp("datacore/aircraft/airports_min.json", "dist/datacore/aircraft/airports_min.json");
  await cp("datacore/aircraft/nasr_fixes.json", "dist/datacore/aircraft/nasr_fixes.json");
  // [REPAIR 2026-10-03] server/navAirways.ts reads this via repoDataPath(path.join(...))
  // at runtime but was never staged: on prod the airway table was EMPTY since
  // v1.0.1007, so routeShape.airwayExpanded stayed 0 across ~29k plans and
  // placeDirectFixes() silently ignored every airway token (R14 class, 3rd
  // occurrence — the ratchet only matched the string-literal call form).
  await cp("datacore/aircraft/nasr_airways.json", "dist/datacore/aircraft/nasr_airways.json");
  // [PRODUCT 2026-10-14] server/atcFrequencies.ts reads the NASR frequency table at runtime
  await cp("datacore/aircraft/nasr_atc.json", "dist/datacore/aircraft/nasr_atc.json");
  // [REPAIR 2026-12-06] server/procCycleRollover.ts orders the plate pre-warm by FAA enplanement rank
  await cp("datacore/aircraft/airport_rank_faa_cy2025.json", "dist/datacore/aircraft/airport_rank_faa_cy2025.json");
  // [PRODUCT 2026-10-19] server/clinicalTrialsTicker.ts loadSponsorIndex reads this via repoDataPath
  await cp("datacore/clinical_trials_sponsor_map.json", "dist/datacore/clinical_trials_sponsor_map.json");
  await cp("datacore/gem/ownership.json.gz", "dist/datacore/gem/ownership.json.gz");
  await cp("datacore/gem/methane_emitters.json.gz", "dist/datacore/gem/methane_emitters.json.gz");
  // [REPAIR 2026-07-20] gemMethaneAssets.ts (server/gemMethaneAssets.ts,
  // shipped v1.0.409 2026-07-19) reads these two via repoDataPath at
  // runtime but was never added here — exactly the R14 defect class this
  // comment block already names. Live-verified 2026-07-20: production's
  // /api/data/methane-plumes served matchedCount:0/assetStats:[] on every
  // request since gate-2(a) shipped (cachedGemAssets() silently degraded
  // to zero assets, so the proximity join had nothing to match against —
  // no error anywhere, just empty results, the exact silent-failure shape
  // this resolver's own docstring warns about).
  await cp("datacore/gem/oil_gas_extraction.json.gz", "dist/datacore/gem/oil_gas_extraction.json.gz");
  await cp("datacore/gem/coal_mine_tracker.json.gz", "dist/datacore/gem/coal_mine_tracker.json.gz");
  // [PRODUCT 2026-07-21] server/gemCoalMineFeatures.ts reads this via
  // repoDataPath at runtime (new /api/data/coal-mine-features route) —
  // added here in the SAME PR this time, per the R14/2026-07-20 lesson
  // (the ratchet test below caught the miss before it ever reached prod).
  await cp("datacore/gem/coal_mine_features.geojson.gz", "dist/datacore/gem/coal_mine_features.geojson.gz");
  // [PRODUCT] server/gemCoalTerminals.ts reads this via repoDataPath at
  // runtime (new /api/data/coal-terminals route) — added in the same PR,
  // same R14/2026-07-20 lesson, caught by the ratchet test below.
  await cp("datacore/gem/coal_terminals.json", "dist/datacore/gem/coal_terminals.json");
  // [PRODUCT] server/gemIronOreMines.ts reads this via repoDataPath at
  // runtime (new /api/data/iron-ore-mines route) — added in the same PR,
  // same R14/2026-07-20 lesson, caught by the ratchet test below.
  await cp("datacore/gem/iron_ore_mines.json", "dist/datacore/gem/iron_ore_mines.json");
  // [PRODUCT] server/gemIronSteelPlants.ts reads this via repoDataPath at
  // runtime (new /api/data/iron-steel-plants route) — added in the same PR,
  // same R14/2026-07-20 lesson, caught by the ratchet test below.
  await cp("datacore/gem/iron_steel_plants.json", "dist/datacore/gem/iron_steel_plants.json");
  await cp("datacore/gem/position_fixes.json", "dist/datacore/gem/position_fixes.json");
  // [PRODUCT] server/gemChemicals.ts reads this via repoDataPath at runtime
  // (new /api/data/chemicals route) — added in the same PR, same
  // R14/2026-07-20 lesson, caught by the ratchet test below.
  await cp("datacore/gem/chemicals.json", "dist/datacore/gem/chemicals.json");
  // [PRODUCT] server/gemLngCarriers.ts reads this via repoDataPath at
  // runtime (new /api/data/lng-shipyards route) — added in the same PR,
  // same R14/2026-07-20 lesson, caught by the ratchet test below.
  await cp("datacore/gem/lng_carriers.json", "dist/datacore/gem/lng_carriers.json");
  // [PRODUCT] server/gemSteelRawMaterials.ts reads this via repoDataPath at
  // runtime (new /api/data/steel-raw-materials route) — added in the same
  // PR, same R14/2026-07-20 lesson, caught by the ratchet test below.
  await cp("datacore/gem/steel_raw_materials.json", "dist/datacore/gem/steel_raw_materials.json");
  // [PRODUCT] server/gemIronSteelPlants.ts's loadGemSteelUnits() reads this
  // via repoDataPath at runtime (furnace-unit detail joined onto
  // /api/data/iron-steel-plants) — added in the same PR, same
  // R14/2026-07-20 lesson, caught by the ratchet test below.
  await cp("datacore/gem/steel_units.json", "dist/datacore/gem/steel_units.json");

  // [A7 2026-11-03, memory audit] The LARGE datacore tables are no longer
  // statically imported (esbuild inlined ~18MB of JSON into dist/index.cjs,
  // parsed and held from boot whether or not a request ever needed it).
  // server/lazyAssets.ts reads each from THIS staged copy on first use, so
  // every entry of its LAZY_TABLES registry must be listed here — the frozen
  // Dockerfile ships dist/ only. server/lazyAssets.test.ts fails until a new
  // registry entry gets its cp() line (same R14 lesson as the gem/ block).
  await cp("datacore/powerplants/us_power_plants.json", "dist/datacore/powerplants/us_power_plants.json");
  await cp("datacore/aircraft/entity_spine.json", "dist/datacore/aircraft/entity_spine.json");
  await cp("datacore/cpc/degree_days.json", "dist/datacore/cpc/degree_days.json");
  await cp("datacore/military_installations.json", "dist/datacore/military_installations.json");
  await cp("datacore/quake_history.json", "dist/datacore/quake_history.json");
  await cp("datacore/nuclear_tests.json", "dist/datacore/nuclear_tests.json");
  await cp("datacore/boundaries/ne_110m_admin0.json", "dist/datacore/boundaries/ne_110m_admin0.json");
  await cp("datacore/boundaries/ne_50m_admin1_lines.json", "dist/datacore/boundaries/ne_50m_admin1_lines.json");
  await cp("datacore/pfas/ucmr5_detections.json", "dist/datacore/pfas/ucmr5_detections.json");
  await cp("datacore/cdc_cancer/county_rates.json", "dist/datacore/cdc_cancer/county_rates.json");
  await cp("datacore/cdc_cancer/counties-10m.topo.json", "dist/datacore/cdc_cancer/counties-10m.topo.json");
  await cp("datacore/jodi/primary_stocks.json", "dist/datacore/jodi/primary_stocks.json");
  await cp("datacore/rail/ep724_carloads.json", "dist/datacore/rail/ep724_carloads.json");
  await cp("datacore/eia/weekly_series.json", "dist/datacore/eia/weekly_series.json");
  await cp("datacore/signal_ladder.json", "dist/datacore/signal_ladder.json");
}

buildAll().catch((err) => {
  console.error(err);
  process.exit(1);
});
