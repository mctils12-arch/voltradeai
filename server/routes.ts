import { type Express } from "express";
import { type Server } from "http";
import { exec } from "child_process";
import { promisify } from "util";
import path from "path";
import fs from "fs";
import { WebSocket as WSClient } from "ws";
import cookieParser from "cookie-parser";
// SMALL datacore JSON (registry, sites, chips index, the two <10KB nuclear
// catalogs) is imported statically so esbuild bakes it into dist/index.cjs —
// the frozen Dockerfile's runtime stage copies selective paths and datacore/
// never reaches the image, which made runtime fs reads return {} in prod.
// The LARGE tables (power plants, quake history, nuclear tests, military
// installations, boundaries…) are NOT inlined any more: server/lazyAssets.ts
// reads each from the dist/datacore/ copy script/build.ts stages, on first
// use, memoized (A7, 2026-11-03 memory audit; VOLTRADE_LAZY_ASSETS=0 preloads).
import datacoreLayers from "../datacore/layers.json";
import datacoreDatasets from "../datacore/datasets.json";
import { getTilesets, declaredTilesetIds } from "./tilesetPointers";
import datacoreSites from "../datacore/sites/strategic_sites.json";
import datacoreSiteChips from "../datacore/sentinel2/site_latest_index.json";
import { LAZY_TABLES } from "./lazyAssets";
import datacoreNuclearAccidents from "../datacore/nuclear_accidents.json";
import datacoreNuclearFacilities from "../datacore/nuclear_facilities.json";
import { jodiOilStocksView } from "./jodiOil";
import { unComtradeView } from "./unComtrade";
import { railTrafficView } from "./railTraffic";
import { guardedRefresh } from "./crashSafeRefresh";
import { tilesR2Handler, tileRangeCache } from "./tilesR2Proxy";
import { cityTilesHandler } from "./cityTiles";
import { cityPhotoHandler } from "./cityPhotos";
import { saveSnapshot, loadSnapshot } from "./derivedSnapshot";
import { bootWaterViolatorsPoll, latestWaterViolators, waterViolatorsLastError } from "./waterViolators";
import { resolveAlpacaFeed, alpacaErrorBody, mergeRealtimeTrades, newestTradingDay, REALTIME_FEED } from "./alpacaFeed";
import { loadSnapshots, normalizeSymbol, parseSymbolList, toProviderSymbol } from "./marketSymbols";
import { bootAmbientRadiationPoll, latestAmbientRadiation } from "./ambientRadiation";
import { version as pkgVersion } from "../package.json";
import { pageVersion } from "./pageRelease";
import {
  archiveVessels, archiveTrains, compressOldHoursAsync, rollupOldDaysAsync,
  recentTrackCached, archiveStats, archiveBaseDir,
} from "./datacoreArchive";
import { fullTrackAsync, splitTrips, tripsCoverage } from "./aircraftTrips";
import { aircraftFlightTrack, rangeRead } from "./aircraftFlightTrack";
import { startTrackedPoller, addTracked, removeTracked, normalizeReg, TRACKED_CAP, TRACKED_POLL_MS, TRACKED_FAST_POLL_MS, TRACKED_ACTIVE_WINDOW_MS, TRACKED_MAX_REQ_PER_MIN } from "./trackedPlanes";
import { TRACKED_PROVIDER_NOTE, trackedSourceText } from "./trackedBackup";
import { trackedForVisitors, trackedOwnerOnly } from "./trackedAccess";
import { dayTraceSource } from "./dayTraceSource";
import { registerAircraftFindRoute } from "./aircraftFind";
import { filedPlanFromSwim } from "./aircraftFindFiled";
import { holdUnlistedPlan } from "./filedPlanPrivacy";
import { registerFiledRoute } from "./filedRoute";
import { laddRegistry } from "./laddRegistry";
import { registerAircraftEstimateRoute } from "./aircraftEstimate";
import { publishFixes } from "./aircraftFixBus";
import { startGlobalScopes, GLOBAL_SCOPES, GLOBAL_POLL_MS } from "./globalScopes";
import { registerGlobalAircraftRoutes } from "./globalAircraft";
import { setProviderAuditWriter } from "./providers/aircraft/providerEvents";
import { registerAircraftViewportRoute } from "./aircraftViewportRoute";
import { registerAircraftTrackDataRoutes } from "./aircraftTrackData";
import { registerPastSkyRoutes } from "./skyRoutes";
import { bootSkyNight } from "./skyNight";
import { registerAircraftDayTraceRoute } from "./aircraftDayTrace";
import { startTrackedPlaneLog } from "./trackedPlaneLog";
import { registerArrivalRoutes, startArrivalLog } from "./arrivalLog";
import { startMeteorsPoller, METEORS_QUIET_AFTER_DAYS } from "./meteors";
import { readWindow, WINDOW_MAX_SPAN_SEC, WINDOW_STEP_OPTIONS_SEC } from "./aircraftWindow";
import { nearestAirport } from "./airportsIndex";
import { registerArchiveOffloadRoutes } from "./archiveOffload";
import { registerReplayWindowRoute, replayWindowAnswer } from "./replayWindow";
import { registerReplayGnssRoute } from "./replayGnss";
import { bootChokepointTransits } from "./chokepointTransits";
import { bootDisruptionEvents, registerDisruptionsRoute, disruptionsAnswer } from "./disruptionEvents";
import { registerReplayTfrRoute } from "./replayTfr";
import { registerReplayGridRoute } from "./replayGrid";
import { registerReplayChokepointsRoute } from "./replayChokepoints";
import { attachAeroChartEditions, registerAeroChartRoutes } from "./aeroCharts";
import { registerFlightPlanRoutes, resolveFlightPlan, getFlightPlanContext } from "./flightPlans";
import { registerFlightPlanHistoryRoutes } from "./flightPlanHistory";
import { cifpAirport, registerProcedureRoutes } from "./procedures";
import { readHealthHistory, summarizeWindow } from "./pipelineHealthHistory";
import { publicEdgarPollView } from "./edgarPollHealth";
import { applyViewport } from "./viewport";
import { registerTiles3dRoutes } from "./tiles3dRoutes";
import { registerArgoRoutes } from "./argoFloat";
import { registerSalinityRoutes } from "./oceanSalinity";
import { registerAuthRoutes, db, requireOwner } from "./auth";
import { publicPython, PublicPythonBusy } from "./publicPython";
import { engineSentence } from "./engineSentence";
import { liveSiteReport } from "./siteReport";
import { registerBotRoutes, publicJobsReport } from "./bot";
import { vesselStreamEnabled, bootVesselStream, vesselFeedHealth, vesselLayerStatus, vesselNeverFramed, aisstreamDialDue, aisstreamNote, withRegionalSources, vesselReachNote } from "./vesselStream";
import { startNorwayAis, KYSTVERKET_AIS_ATTRIBUTION, KYSTVERKET_AIS_COVERAGE } from "./aisNorway";
import { mapDigitrafficAis, freshAisFixes, aisSog, aisCog, aisSize, aisHeading, DIGITRAFFIC_AIS_ATTRIBUTION, DIGITRAFFIC_AIS_LOCATIONS_URL, DIGITRAFFIC_AIS_VESSELS_URL } from "./aisFeed";
import { vesselTrackPayload, newerVesselFix } from "./vesselTrackSanity";
import { trackAnswer, trackHours, trackId, trackRequest } from "./apiTrack";
import { v1QueryProblem } from "./v1Params";
import { contractsPart, publicArchiveStats, topCount } from "./v1Answers";
import { expandBbox1dp, buildVesselSnapshot, sinceUnchanged, shouldRebuildSnapshot, VESSEL_SNAPSHOT_TTL_MS, type VesselSnapshot } from "./liveDelta";
import { vesselFindHandler } from "./vesselFind";
import { cableShipsHandler } from "./cableShips";
import { complianceAuditTick, setComplianceAuditWriter } from "./providerCompliance";
import { mapDigitraffic, mapEntur, ENTUR_VEHICLES_QUERY, trainsBackgroundDue, TRAINS_BG_TICK_MS } from "./trainsFeed";
import { computeShadowStatsAsync } from "./shadowFleet";
import { setFoldMismatchHook } from "./vesselArchiveFold";
import { computePortDwellAsync, portsFromSites } from "./portDwell";
import { registerPortAnchorage } from "./portAnchorage";
import { cachedGraphSync, bootGraphPoll, neighborhood, parseHops, resolveEntityId, setGraphPollAuditWriter } from "./entityGraph";
import { cachedGemMethaneProximity, MATCH_RADIUS_KM } from "./gemMethaneProximity";
import { cachedGemCoalMineFeatures } from "./gemCoalMineFeatures";
import { cachedGemCoalTerminals } from "./gemCoalTerminals";
import { cachedGemIronOreMines } from "./gemIronOreMines";
import { cachedGemIronSteelPlants } from "./gemIronSteelPlants";
import { cachedGemChemicals } from "./gemChemicals";
import { cachedGemSteelRawMaterials, cachedSteelRawMaterialsGeoJSON } from "./gemSteelRawMaterials";
import { cachedGemLngShipyards } from "./gemLngCarriers";
import { type GnssIntegritySignalSummary } from "./gnssIntegritySignal";
import { computeGnssIntegritySignalManaged, setGnssFoldAuditWriter } from "./gnssIntegrityFold";
import { catalogFetchPlan } from "./catalogMirror";
import { buildDossier } from "./dossier";
import {
  validateWxTile, owmTileUrl, classifyOwmStatus, owmStatusNote, makeTileCache,
  amplifyWeatherTile, TILE_TTL_MS, NEGATIVE_TTL_MS, WxLayer,
} from "./owmTiles";
import { createApiKeyStore, SELF_SERVE_MAX_KEYS, SELF_SERVE_TIER } from "./apiKeyAccounts";
import {
  parseApiKeys, makeRateLimiter, rateLimitHeaders, meterUsage, apiMeta, agentToolSpec, agentToolsAs, toolFormat, TOOL_FORMATS, openApiSpec, LICENSE_MARKS, ApiTier,
} from "./apiProduct";
import { addToWaitlist } from "./waitlist";
import {
  snapBbox, bboxKey, gridPoints, spacingKm, owmPointUrl, parseOwmPoint,
  GRID_TTL_MS, UPSTREAM_PER_MIN_GUARD, WeatherSample,
} from "./weatherGrid";
import shadowZones from "../datacore/shadow_zones.json";
import { bootForm4Poll, latestForm4Filings } from "./edgarForm4";
import { form4History } from "./edgarForm4FiledHistory";
import { peekAircraftHexes, entityForHex, loadEntitySpine } from "./aircraftEntities";
import { bootAircraftArchiveWarm, sendWarming } from "./aircraftArchiveWarm";
import { installKeptAnswers } from "./keptAnswers";
import { bootAlertsPoll, latestAlerts } from "./nwsAlerts";
import { registerStormReportRoutes } from "./spcReports";
import { registerHurricaneRoutes } from "./nhcStorms";
import { registerLightningRoutes } from "./glmLightning";
import { bootSpaceWeatherPoll, latestSpaceWeather } from "./spaceWeather";
import { createGoesBelts } from "./goesBelts";
import { createMetopBelts } from "./metopBelts";
import { bootTreasuryPoll, latestAuctions } from "./treasuryAuctions";
import { bootDroughtPoll, latestDrought } from "./droughtMonitor";
import { bootCensusPoll, latestImports, censusEnabled } from "./censusImports";
import { bootShortVolPoll, bootOrfShortVolPoll, latestShortVol, readSummaryHistory, lookupSymbolHistory } from "./finraShortVolume";
import { bootCotPoll, latestCot, searchMarkets as searchCotMarkets,
         lookupMarketHistory, readAggregateHistory as readCotAggregateHistory } from "./cftcCot";
import { bootTffPoll, latestTff } from "./cftcTff";
import { bootDtsPoll, latestDts } from "./treasuryDts";
import { bootFailuresPoll, latestFailures } from "./fdicBanks";
import { bootComplaintsPoll, latestComplaintStats } from "./nhtsaComplaints";
import { bootGridDemandPoll, latestDemand, latestDemandPoll, gridDemandEnabled } from "./gridDemand";
import { bootGridGenerationPoll, latestGeneration, latestGenerationPoll, gridGenerationEnabled } from "./gridGeneration";
import { bootEpaCamdPoll, latestEpaCamd, aggregateByFacility, quarterCoverage, epaCamdUsingDemoKey } from "./epaCamd";
import { bootGridStressPoll, latestGridStress, gridStressEnabled, REGION_LABEL, STRAIN_WITHHELD_REASON } from "./gridStress";
import { bootSuperfundPoll, latestSuperfund } from "./superfund";
import { floodZoneAt } from "./femaFlood";
import { latestPfas } from "./pfas";
import { latestCancerRates, countyFipsAt } from "./cdcCancer";
import { bootEuLoadPoll, latestLoad, euLoadEnabled } from "./euLoad";
import { bootEuGenerationMixPoll, latestGenMix, euGenerationMixEnabled } from "./euGenerationMix";
import { bootEuDayAheadPricesPoll, latestPrices as latestEuPrices, euDayAheadPricesEnabled } from "./euDayAheadPrices";
import { bootAirQualityExpiry, currentAirQuality, airQualityEnabled, AQ_ATTRIBUTION } from "./airQuality";
import { registerAirNowRoutes } from "./airNowMonitors";
import { bootSatellitesPoll, satellitesResponse } from "./satellites";
import { bootCropConditionsPoll, latestConditions, cropConditionsEnabled, lookupCropConditionHistory, readConditionsAggregateHistory } from "./cropConditions";
import { bootOccPoll, latestOcc } from "./occVolume";
import { bootCboeVixPoll, latestCboeVix } from "./cboeVix";
import { bootSqueezeGexPoll } from "./squeezeGex";
import { bootReactorStatusPoll, latestReactorStatus } from "./nrcReactorStatus";
import { bootAttentionPoll, latestAttention, lastAttentionCycle, lookupTickerHistory, readAggregateHistory, ARTICLES as WIKI_ARTICLES } from "./wikiAttention";
import { computeWikiAttentionSignal } from "./wikiAttentionSignal";
import { buildSignalProducts, gnssReading, wikiReading } from "./signalProducts";
import { bootFaaPoll, latestFaaStatus, faaPollHeartbeat } from "./faaStatus";
import { bootHealthSampler } from "./pipelineHealthSampler";
import { bootBorderWaitPoll, latestBorderWaits } from "./cbpBorderWait";
import { registerCameras } from "./cameraAdapters"; // Cameras group: GET /api/data/cameras + /still/:id (server/cameras.ts)
import { registerFirePerimeterRoutes } from "./firePerimeters";
import { bootOosPoll, latestOosOrders } from "./fmcsaOutOfService";
import { peekFleetSeries, preserveWeeklyBeforeRollup, servedOwners } from "./fleetUtilization";
import { preserveGnssIntegrityDailyBeforeRollup, loadGnssIntegrityDailyArchive } from "./gnssIntegrityDaily";
import { siteTimelineCached, type SiteRef } from "./siteTimeline";
import { queryWindowCached, querySnapshot } from "./queryEngine";
import { analystResponse } from "./analyst";
import { firmsEnabled, bootFirmsPoll, latestFirms, buildFiresResponse, buildFiresEmptyResponse, firmsPollState } from "./nasaFirms";
import { firesNearFacilities } from "./firesFacilities";
import { gaugePoints, plantsNearGauges, powerplantTable } from "./riverPlants";
import { plantsUnderAlerts } from "./plantsUnderAlerts";
import { bootChainArchive } from "./optionsChainArchive";
import { bootOiArchive } from "./optionsOiArchive";
import { bootPaperLog } from "./optionsPaperLog";
import { bootPricePanel } from "./pricePanel";
import { bootWalkforward } from "./walkforward";
import { bootEdgeP2 } from "./edgeP2";
import { bootLazyPrices } from "./lazyPrices";
import { bootLazyPricesBackfill } from "./lazyPricesBackfill";
import { bootEarningsQoq } from "./earningsQoq";
import { bootFilings13fClusters } from "./filings13fClusters";
import { bootSnapshotRefresh } from "./snapshotRefresh";
import { bootGtrendsArchive } from "./gtrendsArchive";
import { bootImageryWeekly } from "./imageryWeekly";
import { bootNasrRefresh } from "./nasrRefresh";
import { bootDtccTrsPanel } from "./dtccTrsPanel";
import { bootDtccTrsGate2 } from "./dtccTrsGate2";
import { bootGithubGate2 } from "./githubGate2";
import { bootForm4Completeness } from "./edgarForm4Completeness";
import { registerFiresCompletenessRoutes } from "./firesCompleteness";
import { registerXbrlFramesRoutes } from "./xbrlFrames";
import { boot13FCompleteness } from "./edgar13fCompleteness";
import { bootEventStudy } from "./eventStudy";
import { platformStats } from "./platformStats";
import {
  bootEarnings8kPoll, latestEarnings8Ks, parseEarnings8kHistoryQuery, readEarnings8kHistoryWindow,
  earnings8kHistoryNextQuery, omitEarnings8kText, EARNINGS8K_ARCHIVE_START,
} from "./sec8kEarnings";
import { boot13FPoll, latest13FFilings, trimHoldings, FOCUSED_MAX_HOLDINGS } from "./edgar13f";
import { filings13fHistory } from "./edgar13fFiledHistory";
import { bootFredPoll, latestFredSeries, buildMacroPayload, fredEnabled } from "./fredMacro";
import { raceDeadline, slotExpired, makeSlot, ROUTE_DEADLINE_MS, type InflightSlot } from "./routeGuards";
import { bootContractsPoll, latestContracts, contractsForPage } from "./usaSpending";
import { bootFdaPoll, latestFdaEvents, servedFdaEvents } from "./fdaEvents";
import { bootClinicalTrialsPoll, latestClinicalTrials } from "./clinicalTrials";
import { annotateWithTicker, loadSponsorIndex } from "./clinicalTrialsTicker";
import { bootAppStorePoll, latestAppStoreRankings, lookupAppStoreTickerHistory, readAppStoreAggregateHistory } from "./appStoreRankings";
import { bootGithubActivityPoll, latestGithubActivity, lookupGithubOrgHistory, readGithubActivityAggregateHistory } from "./githubOrgActivity";
import { bootUsgsPoll, latestGauges } from "./usgsWater";
import { registerRiverGaugesNational } from "./usgsWaterNational";
import { bootGdeltPoll, latestGdeltEvents, gdeltPollHeartbeat } from "./gdeltEvents";
import { bootStreamsInventoryPoll, feedsWithSavedData, getStreamsInventoryCached, publicInventory } from "./streamsInventory";
import { liveFreshnessTable, setHeartbeatSource } from "./freshnessTable";
import { attachLayerContracts, layerHealthList } from "./layerContract";
import { applyRuntimeStatus, type RegistryLayer } from "./layerRuntimeStatus";
import {
  buildStreamHealthSummary as buildQualityStreamHealth,
  buildArchiveSummary as buildQualityArchive,
  verificationCoverage as qualityVerificationCoverage,
} from "./qualityDashboard";
import { loadSignalLadder } from "./signalLadder";
import { bootFinraQueryPoll, latestFinraSi, latestFinraAts } from "./finraQuery";
import { bootFtdPoll, latestFtd } from "./secFtd";
import { bootDtccSwapsPoll, latestDtcc, setDtccIdsAuditSink, dtccSourceDaysSummary, dtccCapMarksSummary, DTCC_NOTIONAL_CAP_USD } from "./dtccSwaps";
import { bootSettlementStressPoll } from "./settlementStress";
import { bootEuMacroPoll, latestEuMacro } from "./euMacro";
import { bootQuakesPoll, latestQuakes } from "./usgsQuakes";
import { bootVolcanoesPoll, latestVolcanoAlerts } from "./usgsVolcanoes";
import { bootBuoysPoll, latestBuoys } from "./ndbcBuoys";
import { registerAirportWxRoutes } from "./airportWx";
import { registerTideRoutes } from "./coopsTides";
import { registerSnotelRoutes } from "./snotelStations";
import { bootMidasPoll, latestMidas } from "./secMidas";
import { mergeSiteImagery } from "./siteImagery";
import { registerHeapGauge, trackMap } from "./heapDiag";
import { idleTtlMap } from "./idleTtl"; // memory audit 2026-11-03 A3
import { flightRestrictionHistoryAnswer } from "./swimCapture";
import { bootPolarImagery, registerPolarImageryRoutes } from "./polarImagery";
import { createAccountSessions } from "./accountSession";
import { createAccountProfile } from "./accountProfile";
import { accountGate } from "./accountGate";
import { countLimiter, ipOf } from "./accountGuards";
import { checkDiagToken } from "./diag";
import { registerPublicGlobe } from "./publicGlobe";
import { createPlaneKeys, registerPlaneKeyRoutes } from "./planeKey";

const execAsync = promisify(exec);

// 2026-11-06: the dead public market scanner (its result type, the Tier-1 lists, its caches, the
// analyze.py batch helpers, GET /api/scan, GET /api/scan/progress and the boot pre-warm) was
// removed: no client, server or harness caller, yet every deploy started 10 analyze.py
// processes at boot and the public route could start 20 more.
// ─────────────────────────────────────────────────────────────────────────────
// Route registration
// ─────────────────────────────────────────────────────────────────────────────

export async function registerRoutes(httpServer: Server, app: Express): Promise<Server> {

  // ── Auth & Bot ────────────────────────────────────────────────────────────
  app.use(cookieParser());

  // ── AUTH MIDDLEWARE (2026-04-20 security fix Bug #22) ──────────────────
  // Centralizes the 3-step session lookup previously copy-pasted in 3 places.
  // Returns null if not authenticated, or the user object if OK.
  function _checkSession(req: any): { email: string; id: number } | null {
    const session = req?.cookies?.session;
    if (!session) return null;
    try {
      const sessionRow = db.prepare("SELECT user_id FROM sessions WHERE token = ?").get(session) as any;
      if (!sessionRow) return null;
      const user = db.prepare("SELECT id, email FROM users WHERE id = ?").get(sessionRow.user_id) as any;
      return user || null;
    } catch { return null; }
  }

  // Required-auth wrapper — returns 401 if not authenticated
  function requireAuth(handler: (req: any, res: any) => any) {
    return async (req: any, res: any) => {
      const user = _checkSession(req);
      if (!user) return res.status(401).json({ error: "Authentication required" });
      (req as any).user = user;
      return handler(req, res);
    };
  }

  // ── ALPACA_BASE from env (2026-04-20 fix Bug #23) ──────────────────────
  // Previously several endpoints had hardcoded paper URLs, meaning switching
  // to live trading would show stale paper data on the dashboard forever.
  const ALPACA_BASE_URL = process.env.ALPACA_BASE_URL || "https://paper-api.alpaca.markets";

  // ACCOUNTS (owner, 2026-12-28): everything but the front and information pages needs an
  // account. Order matters: a kept device gets its day's session back, then the auth routes
  // with their guards, then the gate, then every data route (and the files, static.ts).
  const accounts = createAccountSessions(db);
  const profiles = createAccountProfile(db, accounts);
  const HOUR = 3600_000;
  app.use(accounts.reopen);
  app.use("/api/auth/login", accounts.keepOnSignIn);
  app.use("/api/auth/logout", accounts.forgetOnSignOut);
  // each new account sends a welcome e-mail, so a flood of them would use up the day's
  // e-mails and stop password resets: a cap per visitor and one for the whole site
  app.use("/api/auth/register", profiles.signUpGuard, countLimiter({ max: 10, windowMs: HOUR }, ipOf), countLimiter({ max: 60, windowMs: HOUR }, () => "all"));
  app.use("/api/auth/reset-confirm", profiles.resetGuard);
  registerAuthRoutes(app);
  const planeKeys = createPlaneKeys(db); // the Plane Tracker app on the owner's phone (planeKey.ts)
  app.use(accountGate({
    planeKey: planeKeys.check,
    signedIn: (req) => accounts.accountOf(req) !== null,
    operator: (req) => { const t = req.headers["x-diag-token"]; return typeof t === "string" && checkDiagToken(process.env, t); },
    version: pkgVersion,
  }));
  profiles.register(app);
  registerPlaneKeyRoutes(app, planeKeys, requireOwner, (req) => accounts.accountOf(req)?.id ?? null);
  registerBotRoutes(app);

  // Data pages show their last saved answer, with its age, while the server
  // reads the data again after a restart (server/keptAnswers.ts). Before the
  // data routes, after the account and bot routes, which it never touches.
  installKeptAnswers(app);

  // ── Watchlist persistence ─────────────────────────────────────────────────
  try {
    db.prepare("CREATE TABLE IF NOT EXISTS watchlists (user_email TEXT, ticker TEXT, added_at TEXT, PRIMARY KEY (user_email, ticker))").run();
  } catch {}

  app.get("/api/watchlist", (req, res) => {
    const session = (req as any).cookies?.session;
    if (!session) return res.json({ tickers: [] });

    const sessionRow = db.prepare("SELECT user_id FROM sessions WHERE token = ?").get(session) as any;
    if (!sessionRow) return res.status(401).json({ error: "Not authenticated" });

    const user = db.prepare("SELECT email FROM users WHERE id = ?").get(sessionRow.user_id) as any;
    if (!user) return res.status(401).json({ error: "Not authenticated" });

    const rows = db.prepare("SELECT ticker FROM watchlists WHERE user_email = ? ORDER BY added_at DESC").all(user.email) as any[];
    res.json({ tickers: rows.map((r: any) => r.ticker) });
  });

  app.post("/api/watchlist/add", (req, res) => {
    const session = (req as any).cookies?.session;
    if (!session) return res.status(401).json({ error: "Not authenticated" });

    const sessionRow = db.prepare("SELECT user_id FROM sessions WHERE token = ?").get(session) as any;
    if (!sessionRow) return res.status(401).json({ error: "Not authenticated" });

    const user = db.prepare("SELECT email FROM users WHERE id = ?").get(sessionRow.user_id) as any;
    if (!user) return res.status(401).json({ error: "Not authenticated" });

    // Dash class shares (BRK-B) are fine to save; the price read maps them for the provider.
    const ticker = normalizeSymbol(req.body?.ticker);
    if (!ticker) return res.status(400).json({ error: "That is not a symbol we can look up. Use a form like AAPL or BRK.B." });

    try {
      db.prepare("INSERT OR IGNORE INTO watchlists (user_email, ticker, added_at) VALUES (?, ?, ?)").run(
        user.email, ticker, new Date().toISOString()
      );
    } catch (e) {
      // A save that failed must not answer ok: the page tells the person.
      console.error("[watchlist-add]", e);
      return res.status(500).json({ error: "Your watchlist could not be saved. Try again in a moment." });
    }

    res.json({ ok: true });
  });

  app.post("/api/watchlist/remove", (req, res) => {
    const session = (req as any).cookies?.session;
    if (!session) return res.status(401).json({ error: "Not authenticated" });

    const sessionRow = db.prepare("SELECT user_id FROM sessions WHERE token = ?").get(session) as any;
    if (!sessionRow) return res.status(401).json({ error: "Not authenticated" });

    const user = db.prepare("SELECT email FROM users WHERE id = ?").get(sessionRow.user_id) as any;
    if (!user) return res.status(401).json({ error: "Not authenticated" });

    const { ticker } = req.body || {};
    if (ticker && typeof ticker === "string") {
      try {
        db.prepare("DELETE FROM watchlists WHERE user_email = ? AND ticker = ?").run(user.email, ticker.toUpperCase());
      } catch (e) {
        console.error("[watchlist-remove]", e);
        return res.status(500).json({ error: "Your watchlist could not be saved. Try again in a moment." });
      }
    }

    res.json({ ok: true });
  });

  // ── Single-ticker analysis ────────────────────────────────────────────────
  app.get("/api/analyze/:ticker", async (req, res) => {
    const asked = normalizeSymbol(req.params.ticker);
    const ticker = asked && toProviderSymbol(asked);

    // analyze.py reads the word SCAN as its whole-market command, never as a symbol.
    if (!ticker || ticker === "SCAN") {
      return res.status(400).json({ error: "That isn't a symbol we can look up. Try one like AAPL, SPY or BRK.B." });
    }

    const scriptPath = path.resolve(process.cwd(), "analyze.py");

    try {
      const { stdout } = await publicPython.run(`analyze ${ticker.toUpperCase()}`, () => execAsync(
        `python3 "${scriptPath}" "${ticker.toUpperCase()}"`,
        { timeout: 120000, maxBuffer: 1024 * 1024 * 2 }
      ), 60_000);

      const output = stdout.trim();
      if (!output) {
        return res.status(500).json({ error: "No output from analysis engine. Try again." });
      }

      const data = JSON.parse(output);
      return res.json(data);
    } catch (err: any) {
      if (err instanceof PublicPythonBusy) return res.status(429).json({ error: err.message });
      if (err.stdout) {
        try {
          const data = JSON.parse(err.stdout.trim());
          return res.status(400).json(data);
        } catch {}
      }
      return res.status(500).json({ error: "Analysis failed. Please check the ticker and try again." });
    }
  });

  // ── Single-ticker INSIGHTS view (insider + institutional + float + S/R + options) ──
  // ALPHA AUDIT 2026-05-03 batch 3: smart-money / structure data
  // surfaced from the bot's existing data layer in a single payload.
  // Backend: insights.py. Has its own timeout because it touches more
  // sources (Finnhub, SEC EDGAR, yfinance) than /api/analyze.
  app.get("/api/insights/:ticker", async (req, res) => {
    const asked = normalizeSymbol(req.params.ticker);
    const ticker = asked && toProviderSymbol(asked);

    if (!ticker) {
      return res.status(400).json({ error: "That isn't a symbol we can look up. Try one like AAPL, SPY or BRK.B." });
    }

    const scriptPath = path.resolve(process.cwd(), "insights.py");

    try {
      const { stdout } = await publicPython.run(`insights ${ticker.toUpperCase()}`, () => execAsync(
        `python3 "${scriptPath}" "${ticker.toUpperCase()}"`,
        { timeout: 90000, maxBuffer: 1024 * 1024 * 2 }
      ), 5 * 60_000);

      const output = stdout.trim();
      if (!output) {
        return res.status(500).json({ error: "No output from insights engine. Try again." });
      }

      const data = JSON.parse(output);
      return res.json(data);
    } catch (err: any) {
      if (err instanceof PublicPythonBusy) return res.status(429).json({ error: err.message });
      if (err.stdout) {
        try {
          const data = JSON.parse(err.stdout.trim());
          return res.status(400).json(data);
        } catch {}
      }
      return res.status(500).json({ error: "Insights fetch failed. Please check the ticker and try again." });
    }
  });

  // ── AlphaDesk EQUITY RESEARCH ─────────────────────────────────────────────
  // Explainable buy/sell verdict from five weighted pillars (fundamentals,
  // valuation, supply/demand, market context, filings) + an after-tax horizon
  // comparison. Backed by the `alphadesk` Python package (clean-room engine in
  // ./alphadesk). Runs offline on sample data; fills in live vendor numbers when
  // the same Alpaca/Polygon/Finnhub keys used elsewhere are present in env.
  // Optional tax query params (?bracket=0.37&state=0.093&ltcg=0.20&niit=0)
  // tune the after-tax math. Research/education only — never places orders.
  app.get("/api/research/:ticker", async (req, res) => {
    const asked = normalizeSymbol(req.params.ticker);
    const ticker = asked && toProviderSymbol(asked);

    if (!ticker) {
      return res.status(400).json({ error: "That isn't a symbol we can look up. Try one like AAPL, SPY or BRK.B." });
    }

    // Build the optional tax flags from query params, validating each as a
    // plausible 0–1 rate so nothing untrusted reaches the shell.
    const taxFlags: string[] = [];
    const rate = (v: unknown) => {
      const n = typeof v === "string" ? parseFloat(v) : NaN;
      return Number.isFinite(n) && n >= 0 && n <= 1 ? n : null;
    };
    const bracket = rate(req.query.bracket);
    const state = rate(req.query.state);
    const ltcg = rate(req.query.ltcg);
    if (bracket !== null) taxFlags.push(`--bracket ${bracket}`);
    if (state !== null) taxFlags.push(`--state ${state}`);
    if (ltcg !== null) taxFlags.push(`--ltcg ${ltcg}`);
    if (req.query.niit === "0" || req.query.niit === "false") taxFlags.push("--no-niit");

    // AlphaDesk runs as a module (`python -m alphadesk`) from its own folder.
    const cwd = path.resolve(process.cwd(), "alphadesk");

    try {
      const { stdout, stderr } = await publicPython.run(`research ${ticker.toUpperCase()} ${taxFlags.join(" ")}`, () => execAsync(
        `python3 -m alphadesk "${ticker.toUpperCase()}" --json ${taxFlags.join(" ")}`.trim(),
        { timeout: 120000, maxBuffer: 1024 * 1024 * 2, cwd }
      ), 5 * 60_000);

      // Which source did not answer (the engine writes the kind of error only, never an address or key).
      for (const line of String(stderr || "").split("\n").filter((l) => l.startsWith("[alphadesk] ")).slice(0, 12)) {
        console.warn(`[research] ${ticker.toUpperCase()} ${line.slice(0, 160)}`);
      }

      const output = stdout.trim();
      if (!output) {
        return res.status(500).json({ error: "No output from research engine. Try again." });
      }

      const data = JSON.parse(output);
      return res.json(data);
    } catch (err: any) {
      if (err instanceof PublicPythonBusy) return res.status(429).json({ error: err.message });
      if (err.stdout) {
        try {
          const data = JSON.parse(err.stdout.trim());
          return res.status(400).json(data);
        } catch {}
      }
      console.error("[research] AlphaDesk error:", err?.message || err);
      return res.status(500).json({ error: "Research failed. Please check the ticker and try again." });
    }
  });

  // ── R2 tile passthrough (GRID VISION world rollout, 2026-07-31) ──────────
  // Streams PMTiles range requests from the public R2 bucket through our own
  // origin, so the browser needs no CORS on r2.dev. Continents too large for
  // committed repo tiles (Asia onward) serve exclusively through this path;
  // when the bucket's CORS policy is eventually set, the client can switch to
  // direct r2.dev URLs and this route becomes a fallback. Streamed, never
  // buffered — a 100KB range read costs ~0 heap. Name is allowlist-shaped
  // (power/seafloor/places pmtiles only) so this can't proxy arbitrary keys.
  const R2_TILES_BASE = process.env.R2_PUBLIC_URL || "https://pub-4d65a892936747ada1c67a1f00e286c8.r2.dev";
  // The handler (allow-list, ranges, cache headers by name class, the small range cache for
  // content-named archives, pipeWebBody streaming) lives in server/tilesR2Proxy.ts.
  const r2TileHandler = tilesR2Handler({ base: R2_TILES_BASE });
  app.get("/tiles-r2/:name", (req, res) => {
    const name = String(req.params.name || "");
    if (!/^[a-z0-9_]+\.pmtiles$/.test(name)) { res.status(400).json({ error: "bad tile name" }); return; }
    return r2TileHandler(req, res);
  });
  // 3D city files of whole countries (server/cityTiles.ts): same bucket, only the names the builder writes.
  app.get("/tiles-r2/city3d/:place/:name", cityTilesHandler({ base: R2_TILES_BASE }));
  // The openly licensed photos on the 3D city's walls (server/cityPhotos.ts): fetched once, then ours to serve.
  app.get("/city3d-photo/:id.webp", cityPhotoHandler());

  // ── which version of each baked tileset is served (tileset contract, research/tileset_contract.md) ──
  // The pointers live beside the archives in the tiles bucket; server/tilesetPointers.ts reads them over
  // the bucket's public url, cached, keeping the last good manifest when a read fails. No keys.
  app.get("/api/data/tilesets", async (_req, res) => {
    const state = await getTilesets(declaredTilesetIds(datacoreDatasets), R2_TILES_BASE);
    res.setHeader("cache-control", "public, max-age=60");
    res.json(state);
  });

  // ── DATACORE BOUNDARY (/api/data/*) ──────────────────────────────────────
  // The spinout-ready data layer's API boundary (CLAUDE.md: SPINOUT-READY
  // DATA LAYER). All /data map overlay data is served here — the frontend
  // never calls external data sources directly. Layers registry is static
  // metadata from datacore/layers.json; overlay routes land one per slice.
  app.get("/api/data/layers", (_req, res) => {
    // Status is DERIVED at runtime (server/layerRuntimeStatus.ts, 2026-12-16):
    // the registry declares the steady state and the key a layer needs
    // (`requiresEnv`); a missing key reads awaiting_key with the variable
    // named, and the feed-specific health checks below may say "down". The
    // static string alone never reaches the panel (vessels/fires sat on a
    // stale "awaiting_key" for months with their keys set).
    const layers = applyRuntimeStatus(((datacoreLayers as any).layers || []) as RegistryLayer[], process.env, {
      // [repair 2026-08-06 / 08-11] vessels: key presence alone claimed
      // "live" through socket outages; vesselLayerStatus (pure, tested)
      // decides live/down from the socket's health.
      vessels: () => {
        const vh = vesselFeedHealth(vesselSocket?.readyState ?? null, vesselLastMsgAt, Date.now(), undefined, vesselSocketUp);
        const never = vesselNeverFramed(vesselFrames, vesselFirstConnectAt, Date.now());
        return withRegionalSources(vesselLayerStatus(vesselStreamEnabled(), vh, never), regionalVesselSources());
      },
      // [REPAIR 2026-07-05, audit defect #2] trains health override: the
      // registry statically claimed "live" through the entire trains
      // outage — a dead feed advertising live is the exact "empty feed
      // that claims live status" failure mode. The eager archive tick
      // refreshes trainsCache every 10 min, so a cache >45 min old (or
      // both sources erroring) means the feed is genuinely down.
      trains: () => {
        const fresh = trainsCache && Date.now() - trainsCache.at < 45 * 60_000;
        const anyOk = (trainsCache?.data?.sources || []).some((s: any) => s.status === "ok");
        return fresh && anyOk ? null : { status: "down", status_note: "feed outage — sources unreachable; auto-recovers" };
      },
    });
    // Per-layer freshness CONTRACT (2026-12-15, server/layerContract.ts):
    // every layer gets a verdict from the ONE freshness table via
    // datacore/layer_sources.json, so a stale source is flagged on the layer
    // itself, not only on the Data quality page. (The older per-layer
    // `freshness` join, layerFreshness.ts, judged 16 layers by a second
    // ruler; removed 2026-12-16, its traced rows live on in the contract.)
    const freshRows = (() => { try { return liveFreshnessTable(null).rows; } catch (e) { console.error("[layers] freshness:", e instanceof Error ? e.message : e); return []; } })();
    const freshLayers = attachLayerContracts(attachAeroChartEditions(layers), freshRows);
    // server_version lets the client detect an OPEN-TAB VERSION SKEW: a
    // long-lived tab that remounts the /data page re-fetches this registry
    // (new layer rows) while still running an old bundle (no effects for
    // them) — pill flips, label stays "off", nothing renders (the
    // 2026-07-04 production desync). The client compares against its
    // baked-in version and tells the user to reload. page_version is what that
    // comparison uses: page files can be newer than this server (server/pageRelease.ts).
    res.json({ layers: freshLayers, server_version: pkgVersion, page_version: pageVersion() });
  });

  // Live aircraft overlay (RAW) — community ADS-B chain, THREE deep
  // (human directive 2026-07-03; self-hosted receivers declined):
  // adsb.lol primary (ODbL 1.0, the only provider lawful under
  // monetization) -> airplanes.live -> adsb.fi (both non-commercial
  // licenses — fine for the current no-revenue POC, must be dropped or
  // upgraded before billing goes live; see wishlist MONETIZATION
  // TRIPWIRE). All three are global community networks sharing the
  // readsb point+radius JSON shape (adsb.fi differs only in URL pattern
  // and array key). OpenSky removed 2026-07-03 (human decision):
  // Railway egress rejects it even with OAuth creds, and its operational-use
  // clause requires a written agreement — requested by the human; reinstate
  // and re-verify Railway connectivity if granted. One shared upstream
  // request per bbox (in-flight dedup + 30s cache) protects rate limits no
  // matter how many visitors watch. Exponential backoff per provider;
  // stale-over-error; every fresh snapshot feeds the permanent position
  // archive (datacoreArchive). Frontend never calls upstreams.
  const ARCHIVE_SITES = ((datacoreSites as any).sites || []).map((s: any) => ({ lat: s.lat, lon: s.lon }));
  // Monetization tripwire boot check (throttled inside; also ticked per
  // aircraft request) — loud COMPLIANCE-WARNING if billing activates while
  // a non-commercial-licensed provider is still in the chain. Writer wired
  // to the persistent audit_log (same table bot.ts persistAudit uses; the
  // compliance module itself stays db-free for testability).
  setComplianceAuditWriter((type, message) => {
    try {
      db.prepare("INSERT INTO audit_log (time, type, message) VALUES (?, ?, ?)").run(
        new Date().toISOString(), type, message.slice(0, 500)
      );
    } catch {}
  });
  complianceAuditTick();
  // one audit line per provider state change (backoff entered / left, daily
  // quota spent, viewport feed unavailable / back): providerEvents.ts
  setProviderAuditWriter((type, message) => {
    db.prepare("INSERT INTO audit_log (time, type, message) VALUES (?, ?, ?)").run(new Date().toISOString(), type, message.slice(0, 500));
  });
  // GET /api/data/aircraft (the live aircraft feed for one map view) is in
  // aircraftViewportRoute.ts since 2026-12-06, so it can be mounted in a test
  // with stand-in providers. The backoff table below stays here: the trains
  // and AIS feeds share it.
  const feedBackoff: Record<string, { failures: number; until: number }> = {};

  const backoffActive = (p: string) => (feedBackoff[p]?.until || 0) > Date.now();
  const backoffBump = (p: string) => {
    const b = (feedBackoff[p] ||= { failures: 0, until: 0 });
    b.failures++;
    b.until = Date.now() + Math.min(15 * 60_000, 30_000 * 2 ** (b.failures - 1));
  };
  const backoffClear = (p: string) => { feedBackoff[p] = { failures: 0, until: 0 }; };

  const { fetchAircraft } = registerAircraftViewportRoute(app, {
    sites: ARCHIVE_SITES, backoffActive, backoffBump, backoffClear,
    backoffUntil: (p) => feedBackoff[p]?.until ?? 0,
  });

  // Live vessels (RAW) — aisstream.io AIS websocket, key-gated. Without
  // AISSTREAM_KEY the route reports enabled:false (the layer panel shows
  // "awaiting API key" — signup flagged in research/wishlist.md). With the
  // key, a lazy singleton subscriber keeps an in-memory latest-positions map
  // (US coastal boxes, PositionReports only), pruned for staleness and
  // capped in size. The frontend polls this route only (boundary rule).
  const vesselPositions: Map<string, { lat: number; lon: number; sog: number | null; cog: number | null; name: string; at: number; ns?: number | null; hdg?: number | null }> = new Map();
  // Static data (ship type, destination) arrives in separate AIS messages —
  // kept in a side map and merged into position reads.
  const vesselStatics: Map<string, { shiptype: number | null; destination: string | null; name: string | null; len?: number | null; beam?: number | null }> = new Map();
  let vesselSocket: WSClient | null = null;
  let vesselSocketUp = 0;
  // frame-visibility diagnostics (repair 2026-08-11): the Aug-5 outage was
  // an OPEN socket with zero frames ever — indistinguishable from healthy
  // without these. frames counts every ws message; parsed counts frames that
  // yielded a usable position/static; the odd-frame sample surfaces schema
  // changes or aisstream error payloads directly in the route response.
  // FIRST connect of this process — never reset by the watchdog's redials,
  // so "no frames ever" cannot be masked by a fresh socket (round-2 fix)
  let vesselFirstConnectAt = 0;
  let vesselFrames = 0;
  let vesselParsed = 0;
  let vesselLastOddFrame = "";
  // SECOND AIS SOURCE (2026-08-12): Fintraffic/Digitraffic REST, polled.
  // aisstream went silent provider-side for its whole user base on 08-05, so
  // a single websocket was a single point of failure for the entire vessel
  // product line. This feeds the SAME vesselPositions/vesselStatics maps, so
  // the route, the archive, the dossier and the map layer all consume it
  // with no changes. Coverage is Finnish waters only — stated everywhere it
  // surfaces, never implied to be global. Licence CC 4.0 BY (commercial use
  // permitted with attribution); we already ingest Digitraffic for trains.
  let aisFiSource: { status: "ok" | "error" | "never"; count: number; at: number; error?: string } =
    { status: "never", count: 0, at: 0 };
  async function fetchDigitrafficAis() {
    if (backoffActive("digitraffic-ais")) return;
    try {
      const UA = { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)",
                   "Digitraffic-User": "voltradeai-datacore", "Accept-Encoding": "gzip" };
      // metadata is best-effort: positions alone are still honest data
      const [locRes, vesRes] = await Promise.all([
        fetch(DIGITRAFFIC_AIS_LOCATIONS_URL, { headers: UA, signal: AbortSignal.timeout(15000) }),
        fetch(DIGITRAFFIC_AIS_VESSELS_URL, { headers: UA, signal: AbortSignal.timeout(15000) }).catch(() => null),
      ]);
      if (!locRes.ok) throw new Error(`digitraffic-ais ${locRes.status}`);
      const nowSec = Math.floor(Date.now() / 1000);
      const meta = vesRes && vesRes.ok ? await vesRes.json().catch(() => null) : null;
      const fixes = freshAisFixes(mapDigitrafficAis(await locRes.json(), meta, nowSec), nowSec);
      for (const f of fixes) {
        // never write an older fix over a newer one (aisstream may hold a newer fix of this ship)
        if (newerVesselFix(vesselPositions.get(f.mmsi)?.at, f.at * 1000)) vesselPositions.set(f.mmsi, {
          lat: f.lat, lon: f.lon, sog: f.sog, cog: f.cog,
          name: f.name || f.mmsi, at: f.at * 1000, ns: f.navStatus, hdg: f.hdg,
        });
        if (f.name || f.shiptype != null || f.destination) {
          vesselStatics.set(f.mmsi, { shiptype: f.shiptype, destination: f.destination, name: f.name, len: f.len, beam: f.beam });
        }
      }
      backoffClear("digitraffic-ais");
      aisFiSource = { status: "ok", count: fixes.length, at: Date.now() };
    } catch (e: any) {
      backoffBump("digitraffic-ais");
      aisFiSource = { status: "error", count: 0, at: Date.now(), error: e?.message };
    }
  }
  // THIRD AIS SOURCE (2026-12-27, server/aisNorway.ts): Kystverket's open live
  // stream, Norwegian waters, no key, NLOD 2.0. Same maps, same guard as above.
  const norwayAis = startNorwayAis({
    onFix: (f) => {
      if (!newerVesselFix(vesselPositions.get(f.mmsi)?.at, f.at * 1000)) return;
      vesselPositions.set(f.mmsi, {
        lat: f.lat, lon: f.lon, sog: f.sog, cog: f.cog,
        name: vesselStatics.get(f.mmsi)?.name || f.mmsi, at: f.at * 1000, ns: f.navStatus,
      });
      boundVesselMaps();
    },
    onStatic: (s) => {
      // names, types and destinations come in separate messages: keep what is held
      const held = vesselStatics.get(s.mmsi);
      vesselStatics.set(s.mmsi, {
        shiptype: s.shiptype ?? held?.shiptype ?? null,
        destination: s.destination ?? held?.destination ?? null,
        name: s.name ?? held?.name ?? null,
        len: held?.len ?? null, beam: held?.beam ?? null,
      });
      boundVesselMaps();
    },
  });
  // bound memory: prune stale (>20min) when large, then cap hard
  function boundVesselMaps() {
    if (vesselStatics.size > 30_000) vesselStatics.clear();
    if (vesselPositions.size <= 20_000) return;
    const cutoff = Date.now() - 20 * 60_000;
    vesselPositions.forEach((v, k) => { if (v.at < cutoff) vesselPositions.delete(k); });
    while (vesselPositions.size > 20_000) {
      const first = vesselPositions.keys().next().value;
      if (first === undefined) break;
      vesselPositions.delete(first);
    }
  }
  const regionalVesselSources = () => [
    { coverage: "Finnish waters", ok: aisFiSource.status === "ok" && Date.now() - aisFiSource.at < 10 * 60_000 },
    { coverage: KYSTVERKET_AIS_COVERAGE, ok: norwayAis.status().status === "ok" },
  ];
  let vesselLastDialAt = 0;
  // last frame of ANY type from aisstream — the liveness signal the health
  // verdict + reconnect watchdog run on (repair 2026-08-06)
  let vesselLastMsgAt = 0;

  function ensureVesselStream(): boolean {
    const key = process.env.AISSTREAM_KEY || "";
    if (!key) return false;
    if (vesselSocket && vesselSocket.readyState === 1) return true;   // OPEN
    if (vesselSocket && vesselSocket.readyState === 0) return true;   // CONNECTING
    if (!aisstreamDialDue(Date.now(), vesselLastDialAt)) return false; // past its announced end: hourly
    vesselLastDialAt = Date.now();
    try { vesselSocket?.terminate(); } catch {}
    try {
      const ws = new WSClient("wss://stream.aisstream.io/v0/stream");
      vesselSocket = ws;
      ws.on("open", () => {
        vesselSocketUp = Date.now();
        if (!vesselFirstConnectAt) vesselFirstConnectAt = vesselSocketUp;
        ws.send(JSON.stringify({
          APIKey: key,
          // GLOBAL coverage. Honest limit (stated in the layer panel):
          // aisstream aggregates terrestrial receivers, so mid-ocean gaps
          // are physics, not a bug — satellite AIS is a priced product
          // (BUILD-FIRST rule: raw material inaccessible free).
          BoundingBoxes: [[[-90, -180], [90, 180]]],
          FilterMessageTypes: ["PositionReport", "ShipStaticData"],
        }));
      });
      ws.on("message", (buf: any) => {
        vesselLastMsgAt = Date.now();
        vesselFrames++;
        try {
          const m = JSON.parse(buf.toString());
          const meta = m.MetaData || {};
          const mmsi = String(meta.MMSI || "");
          if (!mmsi) { vesselLastOddFrame = String(buf).slice(0, 300); return; }
          vesselParsed++;
          if (m.MessageType === "ShipStaticData") {
            vesselParsed++;
            const s = m.Message?.ShipStaticData || {};
            vesselStatics.set(mmsi, {
              shiptype: s.Type ?? null,
              destination: (s.Destination || "").trim() || null,
              name: (s.Name || meta.ShipName || "").trim() || null,
              ...aisSize(s.Dimension?.A, s.Dimension?.B, s.Dimension?.C, s.Dimension?.D),
            });
            boundVesselMaps();
            return;
          }
          if (m.MessageType !== "PositionReport") {
            // unknown/unexpected frame type — keep a truncated sample so a
            // schema change upstream is diagnosable from the route, not logs
            vesselLastOddFrame = String(buf).slice(0, 300);
            return;
          }
          const pos = m.Message?.PositionReport || {};
          const lat = pos.Latitude ?? meta.latitude;
          const lon = pos.Longitude ?? meta.longitude;
          if (lat == null || lon == null) return;
          vesselPositions.set(mmsi, {
            lat, lon,
            sog: aisSog(pos.Sog), cog: aisCog(pos.Cog),
            name: String(meta.ShipName || "").trim() || mmsi,
            at: Date.now(), ns: pos.NavigationalStatus ?? null, hdg: aisHeading(pos.TrueHeading),
          });
          boundVesselMaps();
        } catch {}
      });
      ws.on("error", (e: any) => console.error("[datacore] aisstream:", e?.message || e));
      ws.on("close", () => { if (vesselSocket === ws) vesselSocket = null; });
      return true;
    } catch (e: any) {
      console.error("[datacore] aisstream connect:", e?.message || e);
      vesselSocket = null;
      return false;
    }
  }

  // KNOWN BROKEN #9 fix: connect at boot instead of waiting for the first
  // /api/data/vessels request, so every deploy doesn't leave the vessels
  // layer (and its archive recording) cold until someone opens the map.
  bootVesselStream(process.env, ensureVesselStream);
  // Digitraffic AIS needs no key, so it runs unconditionally: boot now, then
  // every 60s (their locations endpoint updates continuously; 60s matches the
  // vessel archive tick so a poll always has fresh data to record).
  void fetchDigitrafficAis();
  setInterval(() => { void fetchDigitrafficAis(); }, 60_000).unref?.();

  // SCALE S1(b) — vessels delta: short-TTL snapshot per expanded bbox +
  // the aircraft `time`/`since` protocol (the client's sinceRef machinery
  // already speaks it — zero client changes). Was: full 15k-vessel scan +
  // re-serialize per request per tab every poll. Pure logic in liveDelta.ts.
  // memory audit 2026-11-03 A3: idle entries dropped (idleTtl.ts); cap eviction unchanged.
  const vesselSnapCache = idleTtlMap<string, { at: number; data: VesselSnapshot }>("routes.vesselSnapCache");
  trackMap("routes.vesselSnapCache", vesselSnapCache, 20); // memory audit 2026-11-03 A0
  app.get("/api/data/vessels", (req, res) => {
    if (!vesselStreamEnabled()) {
      return res.json({
        enabled: false,
        reason: "AISSTREAM_KEY not set — free signup at aisstream.io (see research/wishlist.md)",
        vessels: [],
      });
    }
    ensureVesselStream();
    const num = (v: any, dflt: number) => {
      const n = parseFloat(String(v));
      return Number.isFinite(n) ? n : dflt;
    };
    const bbox = expandBbox1dp(
      num(req.query.lamin, -85), num(req.query.lamax, 85),
      num(req.query.lomin, -180), num(req.query.lomax, 180));
    const key = `${bbox.lamin},${bbox.lamax},${bbox.lomin},${bbox.lomax}`;
    const now = Date.now();
    let hit = vesselSnapCache.get(key);
    if (!hit || shouldRebuildSnapshot(hit, now, VESSEL_SNAPSHOT_TTL_MS)) {
      hit = { at: now, data: buildVesselSnapshot(vesselPositions, vesselStatics, bbox, now) };
      vesselSnapCache.set(key, hit);
      if (vesselSnapCache.size > 20) {
        const oldest = Array.from(vesselSnapCache.entries()).sort((a, b) => a[1].at - b[1].at)[0];
        if (oldest) vesselSnapCache.delete(oldest[0]);
      }
    }
    res.set("Cache-Control", "public, max-age=10");
    if (sinceUnchanged(hit.data, req.query.since)) {
      return res.json({ unchanged: true, time: hit.data.time, count: hit.data.count });
    }
    // feed honesty (repair 2026-08-06): a dead socket must never serve
    // aging positions stamped with a current time — the payload carries the
    // health verdict and the NEWEST DATA time so stale is visibly stale.
    const vh = vesselFeedHealth(vesselSocket?.readyState ?? null, vesselLastMsgAt, now, undefined, vesselSocketUp);
    const regional = regionalVesselSources();
    const no = norwayAis.status();
    res.json({
      enabled: true,
      source: "AIS from land receivers: aisstream.io, Fintraffic (Finland), Kystverket (Norway). Mid-ocean gaps are inherent.",
      kind: "raw",
      warming_up: hit.data.count === 0 && now - vesselSocketUp < 30_000,
      // down only when nothing delivers; the worldwide source alone is `sources[0]`
      feed_down: (vh.down && !regional.some((r) => r.ok)) || undefined,
      coverage_limited: (vh.down && regional.some((r) => r.ok)) || undefined,
      reach_note: hit.data.count === 0 ? vesselReachNote(vesselPositions, now) : undefined,
      feed_silent_s: vh.silentMs != null ? Math.round(vh.silentMs / 1000) : undefined,
      last_message_at: vesselLastMsgAt || undefined,
      sources: [
        { key: "aisstream", coverage: "global (terrestrial)", status: vesselFrames > 0 && !vh.down ? "ok" : "down",
          note: aisstreamNote(vesselFrames, vh.down, now) },
        { key: "digitraffic-ais", coverage: "Finnish waters", status: aisFiSource.status,
          count: aisFiSource.count, attribution: DIGITRAFFIC_AIS_ATTRIBUTION, error: aisFiSource.error },
        { key: "kystverket-ais", coverage: KYSTVERKET_AIS_COVERAGE, status: no.status,
          count: no.count, attribution: KYSTVERKET_AIS_ATTRIBUTION, error: no.error, last_message_at: no.last_message_at, counters: no.counters },
      ],
      feed_frames: vesselFrames,
      feed_never_framed: vesselNeverFramed(vesselFrames, vesselFirstConnectAt, now) || undefined,
      feed_parsed: vesselParsed,
      feed_odd_frame: (vesselFrames > 0 && vesselParsed === 0 && vesselLastOddFrame) || undefined,
      ...hit.data,
    });
  });

  // Cable ships, RAW overlay (2026-12-08, server/cableShips.ts): the vessel maps above filtered to the
  // committed MMSI list (datacore/cable_ships.json). No upstream request; a few KB; ?since= like /api/data/vessels.
  app.get("/api/data/cable_ships", cableShipsHandler({ enabled: vesselStreamEnabled, positions: vesselPositions, statics: vesselStatics }));
  // A ship by name or MMSI for the map's search (2026-12-11, server/vesselFind.ts): the same maps, no upstream, no socket redial.
  app.get("/api/data/vessels/find", vesselFindHandler({ enabled: vesselStreamEnabled, positions: vesselPositions, statics: vesselStatics }));

  // ── PERMANENT POSITION ARCHIVE (ARCHIVE EVERYTHING directive) ────────────
  // Vessels: snapshot the in-memory position map into the archive every 60s
  // (adaptive thinning happens inside archiveVessels). Aircraft archive on
  // every fresh upstream fetch (see fetchAircraft). Maintenance: gzip old
  // hours every 30min; roll raw days older than the retention window into
  // per-entity track summaries every 6h. All on the Railway volume.
  setInterval(() => {
    // RECONNECT WATCHDOG (repair 2026-08-06, full-code-review, verified):
    // ensureVesselStream previously had exactly two callers — one-shot boot
    // and the visitor-driven route — so an overnight socket drop with no
    // traffic left the archive dark until a human opened the map (a
    // Priority-1 gap: it never refills). Runs BEFORE the empty early-return
    // below, every 60s, regardless of whether any positions are held.
    // Zombie half-open sockets (readyState 1, silent past threshold) are
    // terminated first so the redial actually happens.
    try {
      if (vesselStreamEnabled()) {
        const vh = vesselFeedHealth(vesselSocket?.readyState ?? null, vesselLastMsgAt, Date.now(), undefined, vesselSocketUp);
        if (vh.zombie) {
          console.error("[datacore] aisstream zombie socket — silent " + Math.round((vh.silentMs || 0) / 1000) + "s, redialing");
          try { vesselSocket?.terminate(); } catch {}
          vesselSocket = null;
        }
        ensureVesselStream();
      }
    } catch {}
    try {
      if (vesselPositions.size === 0) return;
      const pts: any[] = [];
      const cutoff = Date.now() - 5 * 60_000;
      vesselPositions.forEach((v, mmsi) => {
        if (v.at < cutoff) return;
        const st = vesselStatics.get(mmsi);
        pts.push({ mmsi, name: st?.name || v.name, lat: v.lat, lon: v.lon,
                   sog: v.sog, cog: v.cog, shiptype: st?.shiptype ?? null,
                   destination: st?.destination ?? null, nav_status: v.ns ?? null });
      });
      archiveVessels(pts, ARCHIVE_SITES);
    } catch (e: any) { console.error("[archive] vessel tick:", e?.message || e); }
  }, 60_000).unref?.();
  // PERF (session #2, user-reported freezes): the sync maintenance passes
  // gzipSync'd whole hours / parsed whole days in one event-loop turn every
  // 30min/6h — periodic multi-second stalls for every response AND the
  // trading loop with zero user interaction. Streamed variants breathe.
  setInterval(() => { compressOldHoursAsync().catch(() => {}); }, 30 * 60_000).unref?.();
  // preserveWeeklyBeforeRollup / preserveGnssIntegrityDailyBeforeRollup MUST
  // both run first: they fold aircraft hour files into their own permanent
  // archives (fleet-utilization weekly totals; gnss_integrity_adsb daily
  // band x origin cells) before rollupOldDaysAsync deletes those same files
  // past RAW_RETENTION_DAYS — see fleetUtilization.ts's "permanent weekly
  // archive" section and gnssIntegrityDaily.ts's own header for why each
  // exists (same bug shape, two different fields the generic rollup drops).
  setInterval(() => {
    preserveWeeklyBeforeRollup().catch((e) => console.error("[fleet-weekly]", e?.message || e))
      .finally(() => {
        preserveGnssIntegrityDailyBeforeRollup().catch((e) => console.error("[gnss-daily]", e?.message || e))
          .finally(() => { rollupOldDaysAsync().catch(() => {}); });
      });
  }, 6 * 3600_000).unref?.();

  // NONSTOP PLANE TRACKER (human directive 2026-08-08): named tail numbers
  // polled server-side 24/7 — one batched adsb.lol registration request per
  // 30s cycle regardless of count, every fix archived with thinning
  // overridden (viewport-independent: the viewport archive only records
  // what someone happened to be looking at). Registry persists on the
  // volume; seeded with the human's N843S.
  const trackedPoller = startTrackedPoller({
    fetchImpl: fetch,
    headers: { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" },
    sites: ARCHIVE_SITES,
  });
  // The tracked tails' PERMANENT, capped flight log (owner 2026-11-17; server/trackedPlaneLog.ts):
  // every fix any path receives for a tracked tail, written once, off the fix bus.
  const trackedLog = startTrackedPlaneLog({ tracked: () => trackedPoller.getRegistry().planes });
  app.get("/api/data/aircraft/tracked", trackedForVisitors, async (_req, res) => {
    const r = trackedPoller.getRegistry();
    const trackedPacing = trackedPoller.pacing();
    const trackedBackup = trackedPoller.backupStatus();
    const logStatus = await trackedLog.log.status().catch((e: unknown) => {
      console.error("[tracked-log] status:", e instanceof Error ? e.message : String(e));
      return null;
    });
    res.json({
      // each tail's `log`: months, bytes, first/last fix, paused/why (null = the log status could not be read)
      planes: r.planes.map((p) => ({ ...p, log: logStatus ? logStatus.by_reg[p.reg] ?? null : null })),
      log: logStatus ? { enabled: logStatus.enabled, ...logStatus.total, storage: logStatus.storage, rule: logStatus.rule, cap_rule: logStatus.cap_rule, note: logStatus.note } : null,
      count: r.planes.length, cap: TRACKED_CAP,
      poll_s: TRACKED_POLL_MS / 1000,
      // 2026-11-12: a plane heard in the last active_window_s is polled by
      // hex every fast_poll_s; `heard` / `last_heard` on a row = its
      // transponder was heard (has_position false: no position decoded yet)
      fast_poll_s: TRACKED_FAST_POLL_MS / 1000,
      active_window_s: TRACKED_ACTIVE_WINDOW_MS / 1000,
      max_requests_per_min: TRACKED_MAX_REQ_PER_MIN,
      // 2026-11-17: adsb.lol's daily quota may set the interval (a small
      // quota is spent on these planes: one request per 86,400 s / (limit x
      // 0.4); a larger one is shared with the sweep and the scopes: limit x
      // 0.25), or stop the poller until the quota resets — pacing.reason says which
      effective_poll_s: trackedPacing.effective_poll_s,
      pacing: trackedPacing,
      cycles: trackedPoller.cycleStats(),
      // 2026-11-19: the same planes are also asked of adsb.fi by hex, in a loop of
      // its own (server/trackedBackup.ts); poll_s / pacing / cycles above are adsb.lol's
      backup: trackedBackup,
      // 2026-12-28: how adsb.lol last answered for a whole-day track (the 15-minute backfill)
      day_trace: dayTraceSource.status(),
      source: trackedSourceText(trackedBackup),
      note: "tracked tails are archived continuously whenever they broadcast — no viewer required; last_seen null = never seen since tracking began. last_seen / last_pos are a real position fix; heard / last_heard say the provider heard the transponder (heard.has_position false = altitude and ground speed only, no position yet)" + TRACKED_PROVIDER_NOTE,
    });
  });
  app.post("/api/data/aircraft/tracked/:reg", trackedOwnerOnly, (req, res) => {
    const reg = normalizeReg(req.params.reg);
    if (!reg) return res.status(400).json({ error: "invalid tail number" });
    const ok = trackedPoller.mutate((r) => addTracked(r, reg));
    if (!ok) return res.status(409).json({ error: `tracked list is full (${TRACKED_CAP}) — remove one first` });
    res.json({ ok: true, reg, planes: trackedPoller.getRegistry().planes });
  });
  app.delete("/api/data/aircraft/tracked/:reg", trackedOwnerOnly, (req, res) => {
    const reg = normalizeReg(req.params.reg);
    if (!reg) return res.status(400).json({ error: "invalid tail number" });
    trackedPoller.mutate((r) => removeTracked(r, reg));
    res.json({ ok: true, planes: trackedPoller.getRegistry().planes });
  });

  // GLOBAL SCOPES ARCHIVER (human directive 2026-08-08 "all over the
  // world"): mil/ladd/pia — the only globally-served free scopes (verified
  // against adsb.lol's OpenAPI: no all-aircraft endpoint exists) — archived
  // every 60s, ~1,000+ aircraft worldwide/cycle, volume-guarded so the
  // bot's state writes always outrank archive growth. All-civil global
  // live is paid-only (wishlist entry with build-first analysis).
  const globalScopes = startGlobalScopes({
    fetchImpl: fetch,
    headers: { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" },
    sites: ARCHIVE_SITES,
  });
  app.get("/api/data/aircraft/global_scopes", (_req, res) => {
    const st = globalScopes.getStatus();
    res.json({
      status: st, scopes: GLOBAL_SCOPES, poll_s: GLOBAL_POLL_MS / 1000,
      source: "adsb.lol global scope endpoints (ODbL) — military / LADD / PIA",
      note: "the free tier's worldwide coverage: these scopes are served globally in one request each; all-civil global live is a paid product (see wishlist) — per_scope -1 = that scope's fetch failed this cycle; skipped_quota true = a scope was not asked because adsb.lol's daily request quota is spent or kept for the tracked planes (mil and pia then; the LADD scope is still asked once per 15 min so the LADD privacy registry keeps learning); paced_wait true = a scope's paced turn had not come; a scope that was not asked has no per_scope entry; skipped_low_disk true = archiving paused to protect bot state writes",
    });
  });
  const globalAircraft = registerGlobalAircraftRoutes(app); // FLIGHT PROGRAM B1: GET /api/data/aircraft/global (sweep + snapshot, server/globalAircraft.ts)
  // GET /api/public/globe: the front page's Earth, open to all and thinned (server/publicGlobe.ts)
  registerPublicGlobe(app, {
    aircraft: () => globalAircraft.snapshot.rows({}),
    vessels: () => (vesselStreamEnabled() ? buildVesselSnapshot(vesselPositions, vesselStatics, expandBbox1dp(-85, 85, -180, 180), Date.now()).vessels : []),
    sites: () => (datacoreSites as { sites?: { lat: number; lon: number; category?: string }[] }).sites ?? [],
  });
  // GET /api/data/aircraft/find?q= — one plane, anywhere: live / heard / last_seen / unknown (server/aircraftFind.ts)
  registerAircraftFindRoute(app, {
    snapshot: globalAircraft.snapshot,
    tracked: () => trackedPoller.getRegistry().planes,
    publish: publishFixes,
    lastArchived: async (hex) => { const pts = await recentTrackCached("aircraft", hex); return pts.length ? pts[pts.length - 1] : null; },
    filedPlan: filedPlanFromSwim(() => getFlightPlanContext().swim, (h, c) => laddRegistry().isLadd(h, c), Date.now, holdUnlistedPlan), // a not-live tail's FAA-filed plan + ETA (never LADD)
  });
  // GET /api/data/aircraft/filed/:ident — the FAA-filed route and times of an aircraft with no signal (server/filedRoute.ts)
  registerFiledRoute(app, {
    store: () => getFlightPlanContext().swim, isLadd: (h, c) => laddRegistry().isLadd(h, c), hold: holdUnlistedPlan, cifp: () => getFlightPlanContext().cifp?.() ?? null,
  });
  // GET /api/data/aircraft/estimate/:hex — the last real fix and, beside it, an ESTIMATED position and path
  // (dead reckoning, then along the route), every part marked estimated (server/aircraftEstimate.ts)
  registerAircraftEstimateRoute(app, {
    liveRow: (hex) => globalAircraft.snapshot.get(hex),
    archiveTail: (hex) => recentTrackCached("aircraft", hex),
    plan: (q) => resolveFlightPlan(q, getFlightPlanContext()),
  });
  registerAircraftTrackDataRoutes(app, { tracked: () => trackedPoller.getRegistry().planes }); // app data: GET /api/data/aircraft/track/:hex + /fleet (server/aircraftTrackData.ts)
  registerPastSkyRoutes(app); // a past flight whole, and the real planes around it: GET /api/data/aircraft/past-track, /past-sky, /past-flights (server/skyRoutes.ts, pastSky.ts)
  // landings at Charlotte Douglas: runway, touchdown, stop, and how long the taxi takes (server/arrivalLog.ts)
  registerArrivalRoutes(app, startArrivalLog({ cifp: () => { const c = getFlightPlanContext().cifp?.() ?? null; return c ? cifpAirport(c.idx, "KCLT") : null; } }));
  // GET /api/data/aircraft/daytrace/:hex — one opened plane's whole recorded day (server/aircraftDayTrace.ts)
  registerAircraftDayTraceRoute(app, { fetchImpl: fetch });

  // Recent trail for one entity (serves the client's track-on-click).
  // PERF (session #2, user-reported freezes): was the sync recentTrack —
  // up to 48 readFileSync+gunzipSync+parse in one event-loop turn, re-fired
  // every 30s per open card, stalling every response AND the trading loop.
  // Now the streamed + 30s-cached variant (datacoreArchive.recentTrackCached).
  app.get("/api/data/track/:kind/:id", async (req, res) => {
    const kind = req.params.kind === "vessels" ? "vessels"
               : req.params.kind === "trains" ? "trains" : "aircraft";
    const checked = trackId(kind, req.params.id); // checked per kind before the archive is read (server/apiTrack.ts)
    if (!checked.ok) return res.status(400).json({ error: checked.error });
    const id = checked.id;
    try {
      // 2026-12-06 (owner report: the watched plane's logged section loses its
      // start): an aircraft gets its WHOLE flight, evenly thinned, fix times,
      // labelled altitude (server/aircraftFlightTrack.ts). Same path, same
      // fields plus new ones; vessels and trains keep the read below.
      if (kind === "aircraft") {
        const hex = id;
        return res.json(await aircraftFlightTrack(hex, req.query as Record<string, unknown>, { nearest: (la, lo) => nearestAirport(la, lo, 6, ["L", "M", "S", "W"]) }));
      }
      // plane-tracking T2: ?from=&to= (unix sec) replays a SPECIFIC archived
      // trip over the whole raw window — the default path keeps the legacy
      // 48h/500-point recent read untouched.
      const fromSec = parseInt(String(req.query.from || ""), 10);
      const toSec = parseInt(String(req.query.to || ""), 10);
      if (Number.isFinite(fromSec) && Number.isFinite(toSec) && toSec > fromSec) {
        const fixes = await fullTrackAsync(kind, id, archiveBaseDir(),
          { fromSec, toSec, maxPoints: 2000 });
        const pts = fixes.map((f) => ({ t: f.t, la: f.la, lo: f.lo, al: f.al ?? undefined }));
        // vessels: one MMSI can be two transmitters — the track sanity filter splits them (server/vesselTrackSanity.ts)
        const vs = kind === "vessels" ? vesselTrackPayload(pts, vesselStatics.get(id)?.shiptype) : null;
        return res.json({ kind, id, points: vs ? vs.points : pts, ...(vs ? { other_transmitters: vs.other_transmitters, sanity: vs.sanity } : {}),
                          count: vs ? vs.points.length : fixes.length, range: { from: fromSec, to: toSec },
                          note: fixes.length === 0 ? "no archived positions in this range (raw fixes retained 7 days)" : undefined });
      }
      const raw = await recentTrackCached(kind, id);
      const vs = kind === "vessels" ? vesselTrackPayload(raw, vesselStatics.get(id)?.shiptype) : null;
      const points = vs ? vs.points : raw;
      res.json({ kind, id, points, count: points.length, ...(vs ? { other_transmitters: vs.other_transmitters, sanity: vs.sanity } : {}),
                 note: points.length === 0 ? "no archived positions yet for this id (archive began 2026-07-03)" : undefined });
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "track read failed" });
    }
  });

  // TIME MACHINE T-1 (earth_twin_program.md, human directive 2026-08-11):
  // every aircraft (or, T-4, vessel) that moved through THIS viewport in
  // THIS time window, per-hex point arrays for the curtain fleet — ONE
  // hex-multiplexed stream pass per hour file, LOD-decimated by zoom
  // (SCALE S1), caps stated honestly in the response. 30s TTL cache on
  // quantized params (kind included — a vessels request must never serve
  // an aircraft response from cache or vice versa).
  // memory audit 2026-11-03 A3: a zoom-9 window entry measured ~6 MB (56.8k
  // points), so 32 idle entries could hold ~190 MB overnight — entries unused
  // for VOLTRADE_IDLE_TTL_MIN are dropped (idleTtl.ts); the 32-entry FIFO
  // eviction below is unchanged.
  const windowCache = idleTtlMap<string, { at: number; data: any }>("routes.windowCache");
  trackMap("routes.windowCache", windowCache, 32); // memory audit 2026-11-03 A0
  app.get("/api/data/aircraft/window", async (req, res) => {
    try {
      // T-4 vessels parity: readWindow already accepts kind="vessels" (same
      // per-mmsi track shape, no altitude); this route only needed to expose
      // it. Same whitelist pattern as /api/data/track/:kind/:id above —
      // anything not "vessels" stays "aircraft", never a passthrough string.
      const kind: "aircraft" | "vessels" = req.query.kind === "vessels" ? "vessels" : "aircraft";
      const parts = String(req.query.bbox || "").split(",").map(Number);
      const from = parseInt(String(req.query.from || ""), 10);
      const to = parseInt(String(req.query.to || ""), 10);
      const zoom = Math.max(0, Math.min(22, parseFloat(String(req.query.zoom || "")) || 5));
      if (parts.length !== 4 || parts.some((x) => !Number.isFinite(x))) {
        return res.status(400).json({ error: "bbox=w,s,e,n required" });
      }
      if (!Number.isFinite(from) || !Number.isFinite(to) || to <= from) {
        return res.status(400).json({ error: "from/to (unix seconds, to > from) required" });
      }
      if (to - from > WINDOW_MAX_SPAN_SEC) {
        return res.status(400).json({ error: `window too large (max ${WINDOW_MAX_SPAN_SEC / 86400} days — the raw archive's retention)` });
      }
      // T-2 step selector: explicit decimation step overriding zoom's
      // default (earth_twin_program.md TIME MACHINE v2 — "mins or hours
      // different thing to choose from"). Validated against the fixed
      // option set so the response stays within the same bound zoom-derived
      // requests already have.
      let stepSecOverride: number | undefined;
      if (req.query.step !== undefined) {
        const stepRaw = parseInt(String(req.query.step), 10);
        if (!WINDOW_STEP_OPTIONS_SEC.includes(stepRaw)) {
          return res.status(400).json({ error: `step must be one of ${WINDOW_STEP_OPTIONS_SEC.join(",")} (seconds)` });
        }
        stepSecOverride = stepRaw;
      }
      // FLIGHT PROGRAM replay (2026-09-28): optional `max` hex cap so a
      // capable device can replay "all planes in view" (client asks by its
      // device tier). Bounded 50..2000; the total-point cap scales with it
      // (>= the default 60k) and the "returned N of M" note stays honest.
      let caps: { maxHexes: number; maxTotalPoints: number } | undefined;
      if (req.query.max !== undefined) {
        const mx = parseInt(String(req.query.max), 10);
        if (!Number.isFinite(mx) || mx < 50 || mx > 2000) {
          return res.status(400).json({ error: "max must be an integer 50..2000 (hexes)" });
        }
        caps = { maxHexes: mx, maxTotalPoints: Math.max(60_000, mx * 100) };
      }
      const [w, s, e, n] = parts;
      const key = [kind, w.toFixed(2), s.toFixed(2), e.toFixed(2), n.toFixed(2),
                   Math.floor(from / 60), Math.floor(to / 60), Math.round(zoom),
                   stepSecOverride ?? "auto", caps?.maxHexes ?? "dflt"].join("|");
      const hit = windowCache.get(key);
      if (hit && Date.now() - hit.at < 30_000) return res.json(hit.data);
      const data = await readWindow({
        kind, bbox: { w, s, e, n }, fromSec: from, toSec: to, zoom, stepSecOverride, caps,
        // close approaches' low-level exclusion uses the nearest open
        // fixed-wing airport's field elevation (OurAirports, meters -> ft)
        closeApproaches: {
          airportNear: (la, lo, rNm) => {
            const ap = nearestAirport(la, lo, rNm * 1.852, ["L", "M", "S", "W"]);
            return ap ? { elevFt: ap.el == null ? null : ap.el * 3.28084 } : null;
          },
        },
      });
      windowCache.set(key, { at: Date.now(), data });
      if (windowCache.size > 32) {
        const oldest = windowCache.keys().next().value;
        if (oldest !== undefined) windowCache.delete(oldest);
      }
      res.json(data);
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "window read failed" });
    }
  });

  // Plane-tracking T2 (human directive 2026-08-08): per-plane trip history
  // sessionized from the raw archive. Expensive whole-window scan -> 5-min
  // TTL per-hex cache (32-entry FIFO).
  const tripsCache = new Map<string, { at: number; data: any }>();
  app.get("/api/data/aircraft/trips/:hex", async (req, res) => {
    const hex = String(req.params.hex || "").toLowerCase().slice(0, 6);
    if (!/^[0-9a-f]{6}$/.test(hex)) return res.status(400).json({ error: "icao24 hex required" });
    const hit = tripsCache.get(hex);
    if (hit && Date.now() - hit.at < 300_000) return res.json(hit.data);
    try {
      // 2026-12-06: the same fix-time-corrected, de-duplicated series the
      // track route splits (aircraftFlightTrack.rangeRead), so a trip's
      // start_t / end_t / fixes match the flight the track route returns
      const fixes = await rangeRead(hex, archiveBaseDir());
      // QC-2: verify endpoints against the OurAirports catalog (fixed-wing
      // fields only — proximity to a heliport is not a landing)
      const trips = splitTrips(fixes, undefined, undefined, undefined,
        (la, lo) => nearestAirport(la, lo, 6, ["L", "M", "S", "W"]));
      const data = {
        hex, trips, trip_count: trips.length,
        coverage: tripsCoverage(),
        source: "our own ADS-B archive (adsb.lol et al., as-broadcast)", kind: "raw",
      };
      tripsCache.set(hex, { at: Date.now(), data });
      if (tripsCache.size > 32) {
        const oldest = Array.from(tripsCache.entries()).sort((a, b) => a[1].at - b[1].at)[0];
        if (oldest) tripsCache.delete(oldest[0]);
      }
      res.json(data);
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "trips read failed" });
    }
  });

  registerFlightPlanRoutes(app); // FLIGHT PROGRAM: GET /api/data/aircraft/plan/:hex + /plan-status (server/flightPlans.ts)
  registerFlightPlanHistoryRoutes(app); // GET /api/data/aircraft/plan-history/:hex: every plan version, amendments, off-route episodes (server/flightPlanHistory.ts)
  registerProcedureRoutes(app); // FAA CIFP procedures + d-TPP plates: /api/data/procedures/* + /api/data/plates/* (server/procedures.ts)

  // Archive growth observability (volume watch — see wishlist).
  app.get("/api/data/archive/stats", (_req, res) => {
    try { res.json({ ...publicArchiveStats(archiveStats()), generated_at: new Date().toISOString() }); } catch (e: any) { res.status(500).json({ error: e?.message }); }
  });
  registerArchiveOffloadRoutes(app); // R2 cold tier: offload + rolling replay window + /api/data/archive/offload-status
  registerReplayWindowRoute(app); // GET /api/data/replay/window: per-layer source URL, held range and gaps for one window (server/replayWindow.ts)
  registerReplayGnssRoute(app); // GET /api/data/replay/gnss: GPS integrity cells as of the playhead, from the aircraft archive (server/replayGnss.ts)
  bootChokepointTransits(); // hourly strait gate-line crossings from the vessel archive -> <archive>/chokepoints (server/chokepointTransits.ts)
  bootDisruptionEvents(); // hourly GPS integrity cell counts -> <archive>/gnss_cells_hourly, the disruption rules' baseline (server/disruptionEvents.ts)
  registerDisruptionsRoute(app); // GET /api/data/disruptions: RAW disruption detections (GPS onset, strait drop, FAA programs) (server/disruptionEvents.ts)
  registerReplayTfrRoute(app); // GET /api/data/replay/tfr: the FAA flight restrictions our record held as of the playhead (server/replayTfr.ts)
  registerReplayGridRoute(app); // GET /api/data/replay/grid: EIA-930 demand and forecast per balancing authority as of the playhead (server/replayGrid.ts)
  registerReplayChokepointsRoute(app); // GET /api/data/replay/chokepoints: strait gate-line crossings as of the playhead, from the record (server/replayChokepoints.ts)
  registerAeroChartRoutes(app); // FAA chart base views: /tiles/aero/:chart/:z/:x/:y read-through cache + /api/data/aero/status (server/aeroCharts.ts)
  bootPolarImagery(registerPolarImageryRoutes(app)); // GET /api/data/polar/:pole + /status: the globe's pole caps, NASA Blue Marble + VIIRS daily baked every 6 h (server/polarImagery.ts)

  // Fires × facilities cross-tie (worldview-globe Pillar 6, backend inference).
  // Joins live NASA active-fire detections to our strategic-facility archive:
  // which assets have fires nearby right now. RAW cross-tie (gate-0 observation),
  // NOT a validated signal — the fires-near-assets→insurer/utility-returns
  // hypothesis is filed in open_questions.md and gated. Cache-only read (fires
  // poller already runs); default radius 25 km, capped 1–200. Sites-only for now
  // (16 assets = cheap exact join); powerplants need a spatial index (SCALE S3).
  app.get("/api/data/fires-near-facilities", (req, res) => {
    try {
      if (!firmsEnabled()) return res.json({ enabled: false, awaiting_key: true, note: "NASA_FIRMS_MAP_KEY not set — fires feed inactive", facilities: [] });
      const latest = latestFirms();
      if (!latest) {
        // After a poll that found no detection on any satellite this is not a
        // warm-up ([REPAIR 2026-11-20]): say so, with the poll.
        const poll = firmsPollState();
        return res.json(poll.last_attempt_at
          ? { enabled: true, no_detections: true, facilities: [], poll, note: "the last fires poll returned no detections, so there is nothing to check against the facilities" }
          : { warming_up: true, facilities: [], note: "fires feed warming up" });
      }
      const r = Math.min(200, Math.max(1, parseFloat(String(req.query.radius_km)) || 25));
      const sites: any[] = (datacoreSites as any).sites || (datacoreSites as any) || [];
      const hits = firesNearFacilities(sites, latest.detections || [], r);
      res.json({
        enabled: true, kind: "raw", as_of: latest.at, from_saved: latest.fromSaved || undefined, radius_km: r,
        fires_checked: (latest.detections || []).length,
        facilities_with_fires: hits.length,
        facilities: hits,
        note: "RAW cross-tie: strategic assets with active VIIRS 375m fire detections nearby (NRT ~3h). No predictive claim — the fires-near-assets → insurer/utility hypothesis is validation-gated. Not for safety-of-life use.",
        source: "NASA FIRMS/LANCE (VIIRS 375m NRT; each detection names its satellite) × datacore/sites strategic facilities",
      });
    } catch (e: any) { res.status(500).json({ error: e?.message }); }
  });

  // Plants × river gauges cross-tie (worldview-globe Pillar 6, backend inference).
  // Joins the WRI power-plant archive to the live barge-corridor USGS gauges: which
  // generating capacity sits near each gauge, so a LOW-WATER reading immediately
  // names the plants exposed to cooling-water limits (river-cooled thermal) and to
  // barge coal-delivery draft restrictions. RAW cross-tie (gate-0 observation), NOT
  // a validated signal — the low-water→operator/utility-returns hypothesis is filed
  // in open_questions.md and gated. Cache-only read (USGS poller already runs);
  // default radius 50 km, capped 1–200. Keyless: USGS public domain × WRI CC BY 4.0.
  app.get("/api/data/plants-near-rivergauges", (req, res) => {
    try {
      const hit = latestGauges();
      if (!hit) return res.json({ warming_up: true, gauges: [], note: "river-gauge feed warming up" });
      const r = Math.min(200, Math.max(1, parseFloat(String(req.query.radius_km)) || 50));
      const pts = gaugePoints(hit.gauges || []);
      const plants = powerplantTable(LAZY_TABLES.usPowerPlants.get());
      const gauges = plantsNearGauges(pts, plants, r);
      res.json({
        kind: "raw", as_of: hit.at, radius_km: r,
        gauges_checked: pts.length, plants_checked: plants.length,
        gauges_with_plants: gauges.length, gauges,
        note: "RAW cross-tie: generating capacity near each barge-corridor river gauge, so a low-water reading names the plants exposed to cooling-water limits and barge coal-delivery draft restrictions. No predictive claim — the low-water → operator/utility hypothesis is validation-gated. Static plant locations (WRI 2021 vintage) × live USGS gauge positions.",
        source: "USGS NWIS barge-corridor gauges (public domain) × WRI Global Power Plant DB (CC BY 4.0)",
      });
    } catch (e: any) { res.status(500).json({ error: e?.message }); }
  });

  // Plants × severe-weather warnings cross-tie (worldview-globe Pillar 6, backend
  // inference). Which generating capacity sits INSIDE an active NWS warning
  // polygon right now — a live storm-risk-to-generation read, distinct from the
  // water-risk river cross-tie above. RAW cross-tie (gate-0 observation), NOT a
  // validated signal — the warning-over-generation→operator/grid hypothesis is
  // filed in open_questions.md and gated. Cache-only read (NWS poller already
  // runs, polygon-carrying alerts only; zone-only alerts have no geometry to test
  // and are honestly excluded). Keyless: NWS public domain × WRI CC BY 4.0.
  app.get("/api/data/plants-under-alerts", (_req, res) => {
    try {
      const hit = latestAlerts();
      if (!hit) return res.json({ warming_up: true, alerts: [], note: "NWS alerts feed warming up" });
      const plants = powerplantTable(LAZY_TABLES.usPowerPlants.get());
      const alerts = plantsUnderAlerts((hit.display || []) as any, plants);
      res.json({
        kind: "raw", as_of: hit.at,
        alerts_checked: (hit.display || []).length, zone_only_excluded: hit.zoneOnly ?? 0,
        plants_checked: plants.length,
        alerts_with_plants: alerts.length, alerts,
        note: "RAW cross-tie: generating capacity inside active NWS warning polygons — the plants a severe-weather event currently covers. No predictive claim — the warning-over-generation → operator/grid-disruption hypothesis is validation-gated. Zone-only alerts (no polygon) are excluded, not silently counted as covering nothing. Static plant locations (WRI 2021 vintage) × live NWS warnings.",
        source: "NWS api.weather.gov active warnings (public domain) × WRI Global Power Plant DB (CC BY 4.0)",
      });
    } catch (e: any) { res.status(500).json({ error: e?.message }); }
  });

  // Google Photorealistic 3D Tiles (worldview-globe G3): /status (public, no
  // spend), /root (the billable request) and /proxy (child tiles). In
  // tiles3dRoutes.ts since 2026-12-09 (3d-1): root and proxy answer to the
  // owner's session or the diag token only, a failed root carries Google's
  // scrubbed reason, /status reports the last root attempt, and the proxy
  // forwards Google's caching headers. The audit line goes to audit_log.
  registerArgoRoutes(app);
  registerSalinityRoutes(app);
  registerTiles3dRoutes(app, {
    ownerGate: requireOwner,
    audit: (type, message) => {
      try {
        db.prepare("INSERT INTO audit_log (time, type, message) VALUES (?, ?, ?)").run(
          new Date().toISOString(), type, message.slice(0, 500)
        );
      } catch (e: unknown) {
        console.error("[tiles3d] audit row:", (e as Error)?.message || e);
      }
    },
  });

  // Streams inventory (DATACORE MAXIMUS Phase 4, 2026-07-06): one call =
  // every manifested stream with source/hypothesis/recording-since/count/
  // freshness/health/latest-peek. Cache-only request path (event-loop
  // rule); the scan runs on a 5-min timer + eager boot. Coverage is
  // mechanical — the aggregator enumerates datacore/manifests/ at runtime
  // (pinned by the inventory-coverage ratchet in streamsInventory.test.ts).
  bootStreamsInventoryPoll();
  app.get("/api/data/streams", (_req, res) => {
    try {
      const inv = getStreamsInventoryCached();
      if (!inv) { res.json({ warming_up: true, count: 0, streams: [] }); return; }
      res.json(publicInventory(inv));
    } catch (e: any) { res.status(500).json({ error: e?.message }); }
  });

  // MAP V2 ROADMAP R6(b) DATA-QUALITY dashboard (research/open_questions.md,
  // charter directive 2026-07-04: "dashboards from monitoring we already
  // emit, no new collection"). Pure aggregation over the streams inventory,
  // the archive-growth scan, and the imagery-verification registries —
  // zero new pollers, zero new network calls. Cache-only / sync reads, same
  // event-loop discipline as the routes it composes.
  // G.3 (2026-12-06): the freshness table, the same one /api/health carries
  // (server/freshnessTable.ts); the Data quality panel renders it. Caches only.
  app.get("/api/data/freshness", (_req, res) => {
    try {
      let jobs: ReturnType<typeof publicJobsReport>["jobs"] | null = null;
      try { jobs = publicJobsReport().jobs; } catch (e: unknown) { console.error("[freshness] jobs:", e instanceof Error ? e.message : e); }
      res.setHeader("Cache-Control", "no-store");
      const table = liveFreshnessTable(jobs);
      // per-layer verdicts (server/layerContract.ts) for the Data health list
      res.json({ ...table, layers: layerHealthList(((datacoreLayers as any).layers || []) as { id: string; name: string }[], table.rows) });
    } catch (e: unknown) {
      res.status(500).json({ error: e instanceof Error ? e.message : "freshness table failed" });
    }
  });

  app.get("/api/data/quality-dashboard", (_req, res) => {
    try {
      const inv = getStreamsInventoryCached();
      res.json({
        generated_at: new Date().toISOString(),
        streams_warming_up: !inv,
        streams: buildQualityStreamHealth(inv?.streams || []),
        archive: buildQualityArchive(archiveStats()),
        verification: qualityVerificationCoverage(),
      });
    } catch (e: any) { res.status(500).json({ error: e?.message }); }
  });

  // MAP V2 ROADMAP R6(a) SIGNAL-STRENGTH dashboard (research/open_questions.md,
  // charter directive 2026-07-04): "ladder position of every root (gate
  // passed/date/next gate), from research/ bookkeeping made machine-readable."
  // Pure read over the hand-compiled datacore/signal_ladder.json snapshot —
  // no new collection, no network calls (same class as R6(b) above).
  app.get("/api/data/signal-ladder", (_req, res) => {
    try {
      res.json({ generated_at: new Date().toISOString(), ...loadSignalLadder() });
    } catch (e: any) { res.status(500).json({ error: e?.message }); }
  });

  // MAP V2 ROADMAP R6(c) PIPELINE-HEALTH dashboard (research/open_questions.md;
  // the third and final R6 panel, 2026-07-31). Unlike (a)/(b) above, /api/health
  // (server/bot.ts) only reports the current instant — this reads the JSONL
  // history that handler now records on every hit (throttled, see
  // pipelineHealthHistory.ts) and summarizes two trailing windows. Honest with
  // zero data: uptime_pct is null (never fabricated as 100%) until snapshots
  // accumulate, which starts the moment this ships.
  app.get("/api/data/pipeline-health-dashboard", (_req, res) => {
    try {
      const rows = readHealthHistory(8);
      // Scheduled jobs (2026-11-21): every registered job against its own
      // schedule, read at request time. No free text (publicJobsView). A
      // failure to evaluate answers null and the panel says so; it never
      // takes the uptime history down with it.
      let jobs: ReturnType<typeof publicJobsReport> | null = null;
      try { jobs = publicJobsReport(); } catch (e: unknown) { console.error("[pipeline-health] jobs:", e instanceof Error ? e.message : e); }
      // EDGAR filing pollers (2026-11-24): what each of the three read on its
      // latest poll. Counts and times only; null when it cannot be read.
      let edgar: ReturnType<typeof publicEdgarPollView> | null = null;
      try { edgar = publicEdgarPollView(); } catch (e: unknown) { console.error("[pipeline-health] edgar:", e instanceof Error ? e.message : e); }
      res.json({
        generated_at: new Date().toISOString(),
        warming_up: rows.length === 0,
        jobs,
        edgar,
        // the /tiles-r2 range cache (server/tilesR2Proxy.ts): counters only, to see it working
        tile_range_cache: tileRangeCache.stats(),
        window_24h: summarizeWindow(rows, 24),
        window_7d: summarizeWindow(rows, 24 * 7),
      });
    } catch (e: any) { res.status(500).json({ error: e?.message }); }
  });

  // Aircraft entity spine v1 (GIP Part 3b; BUILD ORDER 2 #1, 2026-07-05).
  // /hexes = distinct archived icao24s (the join-key list the session-side
  // FAA build script consumes; 6h-cached scan, stale served during refresh).
  // /entity/:hex = identity from the committed spine artifact, evidence
  // envelope included; degrades to entity:null until the artifact ships.
  // 2026-12-09 cold-scan [REPAIR]: the list is built in the background by
  // aircraftArchiveWarm.ts (one pass shared with the fleet series); this
  // route never starts a scan. Until the first pass: 503 + Retry-After.
  bootAircraftArchiveWarm();
  app.get("/api/data/aircraft/hexes", (_req, res) => {
    try {
      const held = peekAircraftHexes();
      if (!held) { sendWarming(res); return; }
      const { hexes, as_of } = held;
      res.set("Cache-Control", "public, max-age=3600");
      res.json({ kind: "raw", count: hexes.length, as_of, hexes });
    } catch (e: any) { res.status(500).json({ error: e?.message }); }
  });
  app.get("/api/data/aircraft/entity/:hex", (req, res) => {
    try {
      const hex = String(req.params.hex || "").toLowerCase();
      if (!/^[0-9a-f]{6}$/.test(hex)) { res.status(400).json({ error: "hex must be 6 hex chars" }); return; }
      res.set("Cache-Control", "public, max-age=3600");
      res.json({ kind: "raw", hex, entity: entityForHex(hex), spine_built: loadEntitySpine() !== null });
    } catch (e: any) { res.status(500).json({ error: e?.message }); }
  });

  // Honest self-updating platform counters for the landing hero
  // (hero-refinements directive 2026-07-05): layers from the registry,
  // streams from registry+archive, observations = REAL line counts
  // (10-min cached). Never hardcoded — grows as the system grows.
  app.get("/api/data/platform/stats", async (_req, res) => {
    try {
      // runtime status (key gate), not the static registry string
      const s = await platformStats(applyRuntimeStatus(((datacoreLayers as any).layers || []) as RegistryLayer[], process.env));
      // 2026-11-05: an answer without a count (the first count still running)
      // is never cached — the hero retries within seconds.
      const feeds_saved = feedsWithSavedData();
      res.set("Cache-Control", s.observations === null || feeds_saved === null ? "no-store" : "public, max-age=300");
      res.json({ ...s, feeds_saved });
    } catch (e: any) { res.status(500).json({ error: e?.message }); }
  });

  // Strategic sites (RAW) — static reference data from datacore/sites.
  // Each site gets an `imagery` field (RAW, no ladder gate — a photo, not a
  // signal) when scripts/cdse_site_chips.py has pulled a latest cloud-free
  // Sentinel-2 chip for it (DATACORE MAXIMUS Phase 3b); sites never pulled
  // yet simply omit the field, never a fabricated placeholder.
  app.get("/api/data/sites", (_req, res) => {
    const d = datacoreSites as any;
    const sites = mergeSiteImagery(d.sites || [], datacoreSiteChips as any);
    res.json({ kind: "raw", categories: d.categories || {}, sites });
  });

  // US power plants (RAW) — static reference data compiled from the WRI
  // Global Power Plant Database (CC BY 4.0) by scripts/build_powerplants.py,
  // supplemented by scripts/eia860_add_missing_plants.py (2026-09-11) with
  // ~4,339 EIA-860-only solar/wind plants GPPD has no row for (verified=0).
  // Whole-file response, day-cached: ~1.1MB raw / ~340KB gzipped (14,172
  // plants), one fetch per visitor-day; clustering/decluttering is
  // client-side (DESIGN.md: heavy geo work never on the Railway box).
  app.get("/api/data/powerplants", (_req, res) => {
    res.set("Cache-Control", "public, max-age=86400");
    res.json({ kind: "raw", ...(LAZY_TABLES.usPowerPlants.get() as any) });
  });

  // Admin boundaries (RAW; Natural Earth 1:110m admin-0, PUBLIC DOMAIN —
  // atlas-parity layer 3). Self-hosted datacore compile (254KB slim):
  // no external dependency, no license constraint on resale. Day-cached,
  // fetched only when the layer is enabled (zero-cost-when-off).
  app.get("/api/data/boundaries", (_req, res) => {
    res.set("Cache-Control", "public, max-age=86400");
    res.json({ kind: "raw", source: "Natural Earth 1:110m admin-0 (public domain)", ...(LAZY_TABLES.boundariesAdmin0.get() as any) });
  });

  // State/province borders (RAW; Natural Earth 1:50m admin-1 lines, PUBLIC
  // DOMAIN — sprint W3 2026-07-17). Same self-hosted slim-compile pattern
  // (376KB, scripts/boundaries_admin1_build.py). Day-cached, fetched only
  // when the layer is enabled (zero-cost-when-off).
  // Celestial catalog RELAY (human-approved mirror, 2026-07-18): CelesTrak
  // firewalls Railway egress (R17), so the celestial-catalog-mirror GitHub
  // workflow publishes the catalogs to this repo's celestial-catalog-data
  // branch every 6h and this route relays them with an in-memory hour
  // cache. The CLIENT uses this only when its direct CelesTrak fetch fails
  // (fetch ladder in datamap) — the mirror's fetched_at rides a header so
  // the client can state the catalog's true age honestly.
  // AUTH ("use railway", human-directed 2026-07-18): the repo is private,
  // so the relay authenticates with the GITHUB_CATALOG_TOKEN Railway env
  // var (fine-grained PAT, Contents: read-only on voltradeai only) through
  // the documented contents API. URL/header planning is pure and tested in
  // server/catalogMirror.ts (full design history there). Failures are
  // never cached, so the relay recovers with no deploy the moment the
  // token lands in Railway.
  const catalogRelayCache: Record<string, { at: number; body: string; fetchedAt: string } | undefined> = {};
  const relayCatalog = async (file: string, contentType: string, res: any) => {
    try {
      const hit = catalogRelayCache[file];
      if (!hit || Date.now() - hit.at > 3600_000) {
        const tok = process.env.GITHUB_CATALOG_TOKEN || "";
        const fp = catalogFetchPlan(file, tok);
        const mp = catalogFetchPlan("meta.json", tok);
        const [fr, mr] = await Promise.all([
          fetch(fp.url, { headers: fp.headers, signal: AbortSignal.timeout(30000) }),
          fetch(mp.url, { headers: mp.headers, signal: AbortSignal.timeout(15000) }),
        ]);
        if (!fr.ok) throw new Error(`mirror ${file} ${fr.status} (${fp.source}${fp.source === "public-raw" ? ", no GITHUB_CATALOG_TOKEN set" : ""})`);
        const body = await fr.text();
        const meta = mr.ok ? await mr.json().catch(() => null) : null;
        catalogRelayCache[file] = { at: Date.now(), body, fetchedAt: meta?.fetched_at || "" };
      }
      const c = catalogRelayCache[file]!;
      res.set("Cache-Control", "public, max-age=3600");
      res.set("Content-Type", contentType);
      if (c.fetchedAt) res.set("x-catalog-fetched-at", c.fetchedAt);
      res.send(c.body);
    } catch (e: any) {
      // honest 503: the mirror branch may not exist until the workflow's
      // first run — the client ladder falls through to its stale cache.
      res.status(503).json({ error: "catalog mirror unavailable", detail: String(e?.message || e) });
    }
  };
  app.get("/api/data/orbital/catalog", (_req, res) => void relayCatalog("gp_active.json", "application/json", res));
  app.get("/api/data/orbital/satcat", (_req, res) => void relayCatalog("satcat.csv", "text/csv", res));

  app.get("/api/data/boundaries_admin1", (_req, res) => {
    res.set("Cache-Control", "public, max-age=86400");
    res.json({ kind: "raw", source: "Natural Earth 1:50m admin-1 (public domain)", ...(LAZY_TABLES.boundariesAdmin1Lines.get() as any) });
  });

  // Live trains overlay (RAW) — Finland Digitraffic (CC BY 4.0) + Norway
  // Entur (NLOD); mapping in server/trainsFeed.ts (pure, unit-tested).
  // Shared 30s cache + in-flight dedup + per-source backoff; the response
  // carries per-source status so the panel labels coverage HONESTLY
  // (launch coverage is FI+NO only). US freight rail positions are
  // proprietary — no free source exists (open_questions; do not chase).
  // Every fresh snapshot feeds the permanent position archive.
  let trainsCache: { at: number; data: any } | null = null;
  let trainsInflight: InflightSlot<any> | null = null;
  async function fetchTrains() {
    const UA = { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" };
    const sources: any[] = [];
    const trains: any[] = [];
    await Promise.all([
      (async () => {
        if (backoffActive("digitraffic")) { sources.push({ key: "digitraffic", country: "FI", status: "backoff", count: 0 }); return; }
        try {
          // Digitraffic REQUIRES gzip since 2026-07 (406 without it) —
          // explicit even though undici usually sends it, so a bundler or
          // runtime that drops the default can't silently kill the feed.
          const r = await fetch("https://rata.digitraffic.fi/api/v1/train-locations/latest",
            { headers: { ...UA, "Digitraffic-User": "voltradeai-datacore", "Accept-Encoding": "gzip" }, signal: AbortSignal.timeout(12000) });
          if (!r.ok) throw new Error(`digitraffic ${r.status}`);
          const mapped = mapDigitraffic(await r.json());
          trains.push(...mapped);
          backoffClear("digitraffic");
          sources.push({ key: "digitraffic", country: "FI", status: "ok", count: mapped.length });
        } catch (e: any) {
          backoffBump("digitraffic");
          sources.push({ key: "digitraffic", country: "FI", status: "error", count: 0, error: e?.message });
        }
      })(),
      (async () => {
        if (backoffActive("entur")) { sources.push({ key: "entur", country: "NO", status: "backoff", count: 0 }); return; }
        try {
          const r = await fetch("https://api.entur.io/realtime/v1/vehicles/graphql", {
            method: "POST",
            headers: { ...UA, "Content-Type": "application/json", "ET-Client-Name": "voltradeai-datacore" },
            body: JSON.stringify({ query: ENTUR_VEHICLES_QUERY }),
            signal: AbortSignal.timeout(12000),
          });
          if (!r.ok) throw new Error(`entur ${r.status}`);
          const mapped = mapEntur(await r.json());
          trains.push(...mapped);
          backoffClear("entur");
          sources.push({ key: "entur", country: "NO", status: "ok", count: mapped.length });
        } catch (e: any) {
          backoffBump("entur");
          sources.push({ key: "entur", country: "NO", status: "error", count: 0, error: e?.message });
        }
      })(),
    ]);
    try { archiveTrains(trains); } catch {}
    return {
      source: "Digitraffic Finland (CC BY 4.0) + Entur Norway (NLOD)",
      kind: "raw",
      time: Math.floor(Date.now() / 1000),
      coverage: "FI + NO (launch); US freight positions are proprietary — no free source",
      sources,
      count: trains.length,
      trains,
    };
  }
  app.get("/api/data/trains", async (_req, res) => {
    res.set("Cache-Control", "public, max-age=10"); // SCALE S1(b), same as aircraft/vessels
    if (trainsCache && Date.now() - trainsCache.at < 30_000) return res.json(trainsCache.data);
    // [REPAIR 2026-07-05] Production outage: one fetchTrains got stuck past
    // its per-source timeouts; `.finally()` only clears on SETTLE, so every
    // request forever after awaited the same dead promise (endpoint hung
    // >90s with zero bytes until redeploy). Defense in depth via
    // routeGuards: a stale slot is abandoned (fresh fetch starts), no
    // request waits past the route deadline (falls to stale-beats-spinner),
    // and an orphan settling late can't clobber the replacement slot.
    if (slotExpired(trainsInflight, Date.now())) {
      trainsInflight = makeSlot(fetchTrains, Date.now(), (self) => {
        if (trainsInflight === self) trainsInflight = null;
      });
    }
    const slot = trainsInflight!; // non-null: the expired branch just assigned it
    try {
      const data = await raceDeadline(slot.p, ROUTE_DEADLINE_MS, "trains");
      trainsCache = { at: Date.now(), data };
      res.json(data);
    } catch (e: any) {
      // stale-over-error: fetchTrains itself never throws (per-source
      // status instead) — this path is the route deadline firing.
      if (trainsCache) return res.json({ ...trainsCache.data, stale: true });
      res.set("Cache-Control", "no-store"); // never let an edge cache an outage
      res.status(503).json({ error: e?.message || "trains fetch failed", trains: [], count: 0 });
    }
  });
  // Viewer-independent capture (server/trainsFeed.ts trainsBackgroundDue):
  // fetchTrains archives every snapshot, but only viewers called it — with
  // nobody on /data the rail archive went silent. Skips whenever a viewer
  // refreshed the cache within the tick, so upstream load is unchanged.
  setInterval(() => {
    // an expired (stuck) slot does not block capture — same rule as the route
    if (!trainsBackgroundDue(trainsCache?.at ?? null, !slotExpired(trainsInflight, Date.now()), Date.now())) return;
    const slot = makeSlot(fetchTrains, Date.now(), (self) => {
      if (trainsInflight === self) trainsInflight = null;
    });
    trainsInflight = slot;
    slot.p.then((data) => { trainsCache = { at: Date.now(), data }; })
      .catch((e: unknown) => console.error("[trains] background capture:", e instanceof Error ? e.message : e));
  }, TRAINS_BG_TICK_MS).unref?.();

  // SEC EDGAR Form 4 (insider transactions) — RAW as-filed display (EDGE
  // DOCTRINE #1 "build data, don't buy it"; ROOT VALIDATION LADDER gate 1
  // passed, see server/edgarForm4.test.ts). No API key needed. Polls the
  // public "getcurrent" feed on a background timer started at boot (same
  // eager-boot pattern as vessels, KNOWN BROKEN #9's lesson: don't wait for
  // the first request to start collecting). This is a display of what was
  // filed, not an interpreted claim — the "does clustering predict returns"
  // question is gate 2, unattempted, tracked in research/open_questions.md.
  bootForm4Poll();
  // Nightly completeness pass (server/edgarForm4Completeness.ts): EDGAR's daily
  // form index lists every Form 4 of a day; what the poll missed is fetched
  // and appended with `backfilledAt`. VOLTRADE_FORM4_COMPLETENESS=0 disables.
  bootForm4Completeness();
  boot13FCompleteness(); // nightly 13F-HR recovery against EDGAR's daily form index (06:00-09:00 ET)
  app.get("/api/data/insider", (_req, res) => {
    const hit = latestForm4Filings();
    if (!hit) {
      return res.json({ kind: "raw", source: "SEC EDGAR (Form 4)", warming_up: true, count: 0, filings: [] });
    }
    res.json({
      kind: "raw",
      source: "SEC EDGAR (Form 4) — sec.gov/cgi-bin/browse-edgar",
      time: hit.at,
      count: hit.filings.length,
      filings: hit.filings,
    });
  });

  // Accumulated Form 4 history from the filings archive (COLLECT-EVERYTHING:
  // the poll loop appends every filing to disk; this serves the /data/filings
  // full view). Merges the live cache on top so the newest poll shows even
  // before its day file is re-read.
  // WINDOWED + PAGED (2026-11-12, same contract as earnings-language/history):
  // `?days=N` (<=90) still works; `?from=YYYY-MM-DD&to=YYYY-MM-DD` reads an
  // explicit window of UTC archive days, `?limit=` (<=2000) sets the page
  // cap. Whole archive days are atomic; `covered`/`truncated`/`next` say
  // exactly what was read and how to continue. Before this the route
  // returned the newest 2,000 filings and echoed `days` back unmodified —
  // live on 2026-11-11 that was five archive days presented as 90.
  // FILED-DAY WINDOW (2026-11-17): `?filed_from=YYYY-MM-DD&filed_to=YYYY-MM-DD`
  // reads by the day a filing was FILED (server/filedDayHistory.ts). The
  // nightly completeness pass stores a recovered filing under the night it
  // was recovered, so an archive-day window no longer means "filed then".
  app.get("/api/data/insider/history", async (req, res) => {
    try {
      res.json({
        kind: "raw",
        source: "SEC EDGAR (Form 4) — accumulated archive (began 2026-07-04)",
        ...(await form4History(req.query as Record<string, unknown>)),
      });
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "history read failed" });
    }
  });

  // NASA FIRMS active fires (RAW) — Tier-1(c) geospatial root, key-gated
  // exactly like vessels (research/wishlist.md: free MAP_KEY, commercial-
  // lawful, VIIRS 375m NRT ~3h latency, LANCE attribution + "not for
  // safety-of-life" disclaimer required). No free history exists upstream,
  // so every fetch archives from day one (see server/nasaFirms.ts). Boots
  // eagerly (KNOWN BROKEN #9 lesson) but only actually polls once a key is
  // present — bootFirmsPoll no-ops without NASA_FIRMS_MAP_KEY.
  bootFirmsPoll();
  // Daily completeness pass + refill of days with no file (server/firesCompleteness.ts):
  // GET /api/data/fires/completeness serves its per-day ledger (counts only).
  registerFiresCompletenessRoutes(app);
  // Company fundamentals record (server/xbrlFrames.ts): GET /api/data/xbrl-fundamentals[/company] + the nightly read.
  registerXbrlFramesRoutes(app);

  // Daily options-chain snapshot archive (approved options-data decision
  // 2026-07-04: forward-only history that can never be back-bought; feed=
  // indicative honesty in every record + manifest). No-ops without Alpaca
  // creds; runs once per trading day after the close.
  bootChainArchive();
  // Index-option open-interest sidecar (Edge P1 gate 1; optionsOiArchive.ts).
  bootOiArchive();
  // LOG-ONLY test of one sold-put rule at real quotes (server/optionsPaperLog.ts):
  // market-data reads and one JSON file, no orders. VOLTRADE_OPTIONS_PAPER_LOG=off.
  bootPaperLog();

  // Survivorship-reduced 2016+ daily price panel (human order 2026-10-28;
  // server/pricePanel.ts): nightly 20:15-04:00 ET, paced, resumable, disk-
  // guarded. VOLTRADE_PRICE_PANEL=0 disables; no-ops without Alpaca creds.
  bootPricePanel();

  // Weekly long-term walk-forward of the stock score's price inputs over that
  // panel (server/walkforward.ts; [RULE-REVIEW] measurement): Sat/Sun
  // 06:00-16:00 ET, once per ISO week, own long-job lane (never the Python
  // mutex or the daemon). VOLTRADE_WALKFORWARD=0 disables.
  bootWalkforward();

  // Weekly gate-2 test of pre-registration P2 (opportunistic insider purchases)
  // over the same panel (server/edgeP2.ts): Sunday 10:00-16:00 ET, after the
  // Saturday walk-forward, once per ISO week, same long-job lane.
  // VOLTRADE_EDGE_P2=0 disables.
  bootEdgeP2();

  // Weekly gate-2 test of the Lazy Prices root (server/lazyPrices.ts): Sunday
  // 16:00-18:00 ET, after edgeP2 closes. VOLTRADE_LAZY_PRICES=0 disables.
  bootLazyPrices();

  // Nightly backfill of that test's INPUT (server/lazyPricesBackfill.ts):
  // point-in-time 10-K similarity rows accumulate on the volume, raw filings
  // stay in container tmp; nightly from 21:00 ET, slices end by 03:30 ET, <= 3.5 h budget;
  // first tick 2 min after boot so a redeploy-storm container still starts the night.
  // VOLTRADE_LAZY_PRICES_BACKFILL=0 disables.
  bootLazyPricesBackfill();

  // Weekly gate-2 test of the 8-K earnings-language root's PAIRED-FILING QoQ
  // language-delta feature (server/earningsQoq.ts): Sunday 18:00-19:00 ET start,
  // after lazyPrices closes and done before the 20:15 panel build; reads the
  // volume's earnings8k archive (the public route caps at 500 filings).
  // VOLTRADE_EARNINGS_QOQ=0 disables.
  bootEarningsQoq();
  // Nightly 13F new-position cluster list (server/filings13fClusters.ts): one
  // run per ET day inside 05:00-06:00 over the volume's 13F archive; reads no
  // price. VOLTRADE_13F_CLUSTERS=0 disables.
  bootFilings13fClusters();
  // Nightly refresh of the four whole-file snapshots (server/snapshotRefresh.ts):
  // one run per ET day inside 01:00-03:00, written to the volume; the readers
  // serve the newer of that copy and the bundled one. VOLTRADE_SNAPSHOT_REFRESH=0
  // stops the job and the readers' use of the volume copies.
  bootSnapshotRefresh();
  // Nightly Google Trends archive (server/gtrendsArchive.ts, 2026-12-19): one
  // round of 20 brand terms per ET day inside 21:00-23:00, stops at the first
  // 429; each night is also the gate-1 access record. VOLTRADE_GTRENDS_ARCHIVE=0
  // disables.
  bootGtrendsArchive();
  bootSkyNight(); // off unless SKY_NIGHT=1: yesterday's recorded sky, nightly (server/skyNight.ts)
  // Weekly imagery refresh + GRID VISION retrain attempt (server/imageryWeekly.ts,
  // Map Master Prompt Part 18): Saturday 16:00-22:00 ET, once per ISO week.
  // VOLTRADE_IMAGERY_WEEKLY=0 disables.
  bootImageryWeekly();
  // FAA NASR cycle refresh (2026-12-06, server/nasrRefresh.ts): nightly build of the
  // cycle in effect and the next; the readers switch at the 0901Z rollover.
  // VOLTRADE_NASR_REFRESH=0 stops the job and the readers' use of the volume.
  bootNasrRefresh();
  // The event panel of the registered DTCC equity-swap gate-2 test, built on
  // the volume from the vendor's dated files (server/dtccTrsPanel.ts): oldest
  // days first until it is whole, then one run a night; only 20:00-04:00 ET,
  // when no Tier-2 scan runs; reads no price. VOLTRADE_DTCC_TRS_PANEL=0 disables.
  bootDtccTrsPanel();
  // The registered gate-2 test of that root (server/dtccTrsGate2.ts): Sunday
  // 18:00-19:15 ET, once per ISO week until its verdict of record, waits while
  // a panel reader or the price build runs; reads the two panels, no network.
  // VOLTRADE_DTCC_TRS_GATE2=0 disables.
  bootDtccTrsGate2();
  // Weekly re-run of the PRE-REGISTERED event-reaction study on the same panel,
  // delisted names included (server/eventStudy.ts; research/event_reaction_study.md):
  // Saturday 07:00-15:00 ET, waits while another panel reader runs, once per ISO
  // week, same long-job lane. VOLTRADE_EVENT_STUDY=0 disables.
  bootEventStudy();

  // Weekly in-process gate-2 test of the github_org_engineering_momentum root
  // (server/githubGate2.ts): Sunday 19:00-20:00 ET start, after earningsQoq and
  // done before the 20:15 panel build; archive weeks + Alpaca daily bars, the
  // first sufficient run is the registered verdict. VOLTRADE_GITHUB_GATE2=0 disables.
  bootGithubGate2();

  // [REPAIR 2026-07-05, audit defect #1] EAGER ARCHIVE TICK. Aircraft and
  // trains archiving was REQUEST-driven (fetch functions archive as a side
  // effect) — no visitors meant no archive, and 11 hourly gaps each were
  // already permanent in the archive's first 36h (gaps never refill).
  // Vessels got the eager-boot fix (KNOWN BROKEN #9); these two didn't.
  // Every 10 minutes: one aircraft snapshot rotating across four
  // strategic-site regions (point-radius API — a fixed region per tick,
  // each region ~every 40 min) + one trains snapshot (single global
  // fetch, its archive is internal). One extra upstream call per 10 min
  // per feed — negligible vs the visitor-driven load it replaces, and the
  // archive stops being visitor-biased.
  const ARCHIVE_TICK_REGIONS = [
    { lamin: 33, lamax: 39, lomin: -100, lomax: -93 },  // Cushing / south-central US
    { lamin: 37, lamax: 42, lomin: -78, lomax: -71 },   // US northeast corridor
    { lamin: 32, lamax: 36, lomin: -120, lomax: -114 }, // LA / Long Beach
    { lamin: 49, lamax: 54, lomin: 2, lomax: 9 },       // Rotterdam / ARA range
  ];
  let archiveTickIdx = 0;
  const archiveTick = () => {
    const r = ARCHIVE_TICK_REGIONS[archiveTickIdx++ % ARCHIVE_TICK_REGIONS.length];
    fetchAircraft(r.lamin, r.lamax, r.lomin, r.lomax).catch(() => {});
    fetchTrains().then((d) => { trainsCache = { at: Date.now(), data: d }; }).catch(() => {});
  };
  archiveTick();
  setInterval(archiveTick, 10 * 60_000).unref?.();

  app.get("/api/data/fires", (req, res) => {
    if (!firmsEnabled()) {
      return res.json({
        enabled: false,
        kind: "raw",
        reason: "FIRMS key not set (NASA_FIRMS_MAP_KEY or FIRMS_MAP_KEY) — free registration at firms.modaps.eosdis.nasa.gov (see research/wishlist.md)",
        fires: [],
      });
    }
    const hit = latestFirms();
    if (!hit) {
      return res.json(buildFiresEmptyResponse());
    }
    res.json(buildFiresResponse(hit.detections, req.query.bbox, hit.at));
  });
  // NIFC WFIGS current fire perimeters (keyless), paired with FIRMS above
  registerFirePerimeterRoutes(app);

  // USGS real-time earthquakes (RAW, M2.5+, global, rolling 24h) — free-data
  // pipeline build (EDGE DOCTRINE #1: build data, don't buy it). US
  // government public domain, keyless, no rate limit documented — boots
  // eagerly, no key gate needed (see server/usgsQuakes.ts). Map layer
  // (magnitude-scaled markers) shipped 2026-07-11 — see datamap.tsx's
  // "earthquakes" layer effect + datacore/layers.json.
  bootQuakesPoll();
  app.get("/api/data/earthquakes", (_req, res) => {
    const hit = latestQuakes();
    if (!hit) {
      return res.json({ kind: "raw", source: "USGS Earthquake Hazards Program", warming_up: true, count: 0, quakes: [] });
    }
    res.set("Cache-Control", "public, max-age=120");
    res.json({
      kind: "raw",
      source: "USGS Earthquake Hazards Program (M2.5+, global, rolling 24h)",
      attribution: "U.S. Geological Survey",
      time: hit.at,
      count: hit.events.length,
      quakes: hit.events,
    });
  });

  // USGS Volcano Hazards Program elevated-alert-level feed, joined against
  // the Smithsonian GVP coordinate database (RAW, keyless, global) —
  // free-data pipeline build (EDGE DOCTRINE #1), closing the "NOT
  // PREVIOUSLY FILED C.2" open_questions.md item (rescoped 2026-08-01 from
  // a static reference table to a live per-request WFS join, see
  // server/usgsVolcanoes.ts for the full licensing trace). Boots eagerly,
  // no key gate needed. Map layer (color-coded by USGS alert level) ships
  // same PR — see datamap.tsx's "volcanoes" layer effect + datacore/layers.json.
  bootVolcanoesPoll();
  app.get("/api/data/volcanoes", (_req, res) => {
    const hit = latestVolcanoAlerts();
    if (!hit) {
      return res.json({ kind: "raw", source: "USGS Volcano Hazards Program", warming_up: true, count: 0, volcanoes: [] });
    }
    res.set("Cache-Control", "public, max-age=300");
    res.json({
      kind: "raw",
      source: "USGS Volcano Hazards Program (elevated alert levels) + Smithsonian Institution Global Volcanism Program (volcano coordinates, VOTW database)",
      attribution: "U.S. Geological Survey · Global Volcanism Program, Smithsonian Institution",
      time: hit.at,
      count: hit.alerts.length,
      volcanoes: hit.alerts,
    });
  });

  // NOAA NDBC buoy/C-MAN latest observations (RAW, ~889 stations worldwide,
  // one row per station) — free-data pipeline build (EDGE DOCTRINE #1). US
  // government public domain, keyless, single global file — boots eagerly,
  // no key gate needed (see server/ndbcBuoys.ts). Map layer shipped
  // 2026-07-11 — see datamap.tsx's "buoys" layer effect + datacore/layers.json.
  // NRCS SNOTEL snow-depth map layer (snow_depth; RAW, provisional; hourly poll, server/snotelStations.ts)
  registerSnotelRoutes(app);
  bootBuoysPoll();
  app.get("/api/data/buoys", (_req, res) => {
    const hit = latestBuoys();
    if (!hit) {
      return res.json({ kind: "raw", source: "NOAA National Data Buoy Center", warming_up: true, count: 0, buoys: [] });
    }
    res.set("Cache-Control", "public, max-age=300");
    res.json({
      kind: "raw",
      source: "NOAA National Data Buoy Center (latest observations, all reporting stations)",
      attribution: "NOAA National Data Buoy Center",
      time: hit.at,
      count: hit.obs.length,
      buoys: hit.obs,
    });
  });

  registerCameras(app); // owner-published public cameras: catalog + lazily proxied stills (server/cameras.ts, adapters in server/cameraAdapters/)

  // AWC METAR/TAF for every reporting airport (RAW; server/airportWx.ts — bulk cache, one poll per server per 5 min).
  registerAirportWxRoutes(app);

  // NOAA CO-OPS water-level gauges: observed vs predicted tide (RAW; server/coopsTides.ts — slow per-server sweep).
  registerTideRoutes(app);

  // SEC 8-K Item 2.02 earnings-language (RAW as-filed exhibit display —
  // NEW DATA ROOTS #1 in research/open_questions.md: EDGAR is
  // public-record/free, no key required, same fair-access terms
  // edgarForm4.ts already relies on. ROOT VALIDATION
  // LADDER gate 1 (DATA) passed for extraction — see
  // server/sec8kEarnings.test.ts. Gate 2 (does guidance/results language
  // predict forward returns) is NOT attempted; this is a display of the
  // issuer's own as-filed press release, no predictive claim. HONEST GAP:
  // Q&A sessions are almost never filed as an exhibit — prepared remarks/
  // guidance language only. Boots eagerly (KNOWN BROKEN #9 lesson).
  bootEarnings8kPoll();
  app.get("/api/data/earnings-language", (_req, res) => {
    const hit = latestEarnings8Ks();
    if (!hit) {
      return res.json({ kind: "raw", source: "SEC EDGAR (8-K Item 2.02 / Exhibit 99)", warming_up: true, count: 0, filings: [] });
    }
    res.json({
      kind: "raw",
      source: "SEC EDGAR (8-K Item 2.02 / Exhibit 99) — sec.gov/cgi-bin/browse-edgar",
      time: hit.at,
      count: hit.filings.length,
      filings: hit.filings,
    });
  });

  // One page of the earnings-language archive for both the RAW preview route
  // and its keyed v1 mirror. Live (not-yet-archived) poll rows are merged in
  // only when the page's `to` is today — a page from the past must not gain
  // today's rows. `days` is echoed for consumers that sent it (null when the
  // window came from from/to); `count` is the true row count of THIS page.
  const earnings8kHistoryPage = (query: Record<string, unknown>) => {
    const win = parseEarnings8kHistoryQuery(query);
    const page = readEarnings8kHistoryWindow(win);
    const today = new Date().toISOString().slice(0, 10);
    let filings = page.filings;
    if (win.to === today) {
      const seen = new Set(filings.map((f) => f.accession));
      const live = (latestEarnings8Ks()?.filings || []).filter((f) => !seen.has(f.accession));
      filings = [...(win.includeText ? live : live.map(omitEarnings8kText)), ...filings];
    }
    return {
      days: win.days,
      window: page.window,
      covered: page.covered,
      truncated: page.truncated,
      next: earnings8kHistoryNextQuery(page),
      max_filings: page.max_filings,
      days_scanned: page.days_scanned,
      archive_start: EARNINGS8K_ARCHIVE_START,
      text_omitted: page.text_omitted,
      malformed_lines: page.malformed_lines,
      count: filings.length,
      filings,
    };
  };

  // Accumulated earnings-language history from the archive (COLLECT-
  // EVERYTHING: the poll loop appends every extracted filing to disk; free
  // substitute for a paid transcript-history product per BUILD-FIRST rule
  // #2 — every day not archived is permanently lost).
  // WINDOWED + PAGED (2026-11-11): `?days=N` (<=90) still works; `?from=
  // YYYY-MM-DD&to=YYYY-MM-DD` reads an explicit window of UTC archive days,
  // `?limit=` (<=500) sets the page cap, `?text=0` omits the exhibit text.
  // Whole archive days are atomic; `truncated`/`covered`/`next` say exactly
  // what was read and how to continue. Before this the route returned the
  // newest 500 filings and echoed `days` back unmodified — in the Q3 2026
  // season that was 4 trading days presented as 90 with no marker.
  app.get("/api/data/earnings-language/history", (req, res) => {
    try {
      const page = earnings8kHistoryPage(req.query as Record<string, unknown>);
      res.json({
        kind: "raw",
        source: "SEC EDGAR (8-K Item 2.02 / Exhibit 99) — accumulated archive (began 2026-07-04)",
        ...page,
      });
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "history read failed" });
    }
  });

  // SEC 13F-HR institutional holdings (RAW as-filed display — stream #2 of
  // the DATA STREAM EXPANSION build order, directive 2026-07-05; hypothesis
  // + ladder path filed in research/open_questions.md BEFORE the first
  // pull). ROOT VALIDATION LADDER gate 1 (DATA) passed for the parser —
  // see server/edgar13f.test.ts. Gate 2 (new-position clustering vs forward
  // returns, 45-day lag modeled) NOT attempted; no predictive claim here.
  // Same EDGAR fair-access terms as Form 4. Boots eagerly (KNOWN BROKEN #9
  // lesson). Holdings in API responses are trimmed to top rows by value —
  // the archive keeps the full as-filed table.
  boot13FPoll();
  app.get("/api/data/filings13f", (_req, res) => {
    const hit = latest13FFilings();
    if (!hit) {
      return res.json({ kind: "raw", source: "SEC EDGAR (13F-HR)", warming_up: true, count: 0, focused_cap: FOCUSED_MAX_HOLDINGS, filings: [] });
    }
    res.json({
      kind: "raw",
      source: "SEC EDGAR (13F-HR) — sec.gov/cgi-bin/browse-edgar",
      time: hit.at,
      count: hit.filings.length,
      focused_cap: FOCUSED_MAX_HOLDINGS,
      filings: hit.filings.map((f) => trimHoldings(f)),
    });
  });
  // WINDOWED + PAGED (2026-11-12, same contract as insider/history and
  // earnings-language/history): `?days=N` (<=120) still works; `?from=
  // YYYY-MM-DD&to=YYYY-MM-DD` reads an explicit window of UTC archive days,
  // `?limit=` (<=500) sets the page cap. Whole archive days are atomic;
  // `covered`/`truncated`/`next` say exactly what was read and how to
  // continue. Before this the route returned the newest 500 filings and
  // echoed `days` back unmodified — live on 2026-11-11, in the Q3 season,
  // that was TWO archive days presented as 120. Holdings keep the RAW page's
  // 25-row display trim (the archive holds the full table).
  // FILED-DAY WINDOW (2026-11-19): `?filed_from=YYYY-MM-DD&filed_to=YYYY-MM-DD`
  // reads by the day a filing was FILED (server/edgar13fFiledHistory.ts). The
  // nightly completeness pass stores a recovered filing under the night it
  // was recovered, so an archive-day window no longer means "filed then".
  app.get("/api/data/filings13f/history", async (req, res) => {
    try {
      res.json({
        kind: "raw",
        source: "SEC EDGAR (13F-HR) — accumulated archive (began 2026-07-05)",
        focused_cap: FOCUSED_MAX_HOLDINGS,
        ...(await filings13fHistory(req.query as Record<string, unknown>, 25)),
      });
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "history read failed" });
    }
  });

  // GDELT facility events (RAW display — stream #7 of the DATA STREAM
  // EXPANSION order): world-media unrest/strike event mentions inside
  // ~0.5° boxes around OUR strategic sites — the alert-trigger raw
  // material for burst -> own-sensor confirmation (gate-2). Geo is
  // city/ADM-approximate (stated); CAMEO can't see industrial accidents
  // (FIRMS is the fire sensor). Attribution required by license.
  bootGdeltPoll();
  // the change-written gdelt archive is judged on its poller's heartbeat (gdelt cursor [REPAIR] 2026-12-10)
  setHeartbeatSource("gdelt", () => gdeltPollHeartbeat());
  app.get("/api/data/facility-events", (_req, res) => {
    const hit = latestGdeltEvents();
    if (!hit) {
      return res.json({ kind: "raw", source: "The GDELT Project", warming_up: true, count: 0, events: [] });
    }
    res.set("Cache-Control", "public, max-age=300");
    res.json({
      kind: "raw",
      source: "The GDELT Project (https://www.gdeltproject.org/) — unrest/strike mentions near tracked facilities",
      attribution: "The GDELT Project",
      time: hit.at,
      count: hit.events.length,
      note: "media event MENTIONS, geo approximate — verification prompts for our own sensors, not confirmations",
      events: hit.events,
    });
  });

  // USGS river gauges (RAW display — stream #6 of the DATA STREAM
  // EXPANSION order): 14 live-verified Mississippi/Ohio corridor gauges,
  // keyless, public domain. Raw stage/discharge readings only — the
  // low-water barge-stress SIGNAL is gate-2-locked. The /data map layer
  // (registry + icons + legend) ships as its own [PRODUCT] PR per the
  // legend same-PR rule. Boots eagerly.
  bootUsgsPoll();
  // Nationwide extension (every USGS real-time gage; the corridor above is its filter).
  registerRiverGaugesNational(app);
  app.get("/api/data/rivergauges", (_req, res) => {
    const hit = latestGauges();
    if (!hit) {
      return res.json({ kind: "raw", source: "USGS NWIS", warming_up: true, count: 0, gauges: [] });
    }
    res.set("Cache-Control", "public, max-age=300");
    res.json({
      kind: "raw",
      source: "USGS Water Services (instantaneous values) — public domain",
      attribution: "Data courtesy U.S. Geological Survey",
      time: hit.at,
      count: hit.gauges.length,
      note: "raw stage/discharge readings; provisional values revise — the archive keeps every vintage",
      gauges: hit.gauges,
    });
  });

  // NWS active severe-weather alerts (RAW overlay — BUILD ORDER 2 #3):
  // official warnings displayed as-is with attribution, no predictive
  // claim. Zone-only alerts (no polygon) are COUNTED in the payload —
  // a visible cap, never silent. Boots eagerly.
  registerStormReportRoutes(app); // SPC storm reports + Day 1 outlook: GET /api/data/storm-reports (server/spcReports.ts, one SPC poll per server)
  registerHurricaneRoutes(app); // NHC/CPHC tropical cyclones: GET /api/data/hurricanes (server/nhcStorms.ts, one 15-min NHC poll per server)
  bootAlertsPoll();
  // NOAA GOES GLM lightning flashes (keyless; polls only while in use)
  registerLightningRoutes(app);
  app.get("/api/data/alerts", (_req, res) => {
    const hit = latestAlerts();
    if (!hit) {
      return res.json({ kind: "raw", source: "NWS api.weather.gov", warming_up: true, count: 0, zone_only: 0, alerts: [] });
    }
    res.set("Cache-Control", "public, max-age=120");
    res.json({
      kind: "raw",
      source: "National Weather Service (api.weather.gov) — US government work, public domain",
      attribution: "National Weather Service",
      time: hit.at,
      count: hit.display.length,
      zone_only: hit.zoneOnly,
      note: "polygon-carrying alerts only; zone-coded alerts without geometry are counted in zone_only (resolution is a filed follow-up)",
      alerts: hit.display,
    });
  });

  // NOAA SWPC space weather (RAW — open_questions.md SPACE WEATHER
  // hypothesis, gate-1 archiver + display). Observed Kp/scales/solar-wind/
  // X-ray flare class and NOAA's OWN model forecast (ovation aurora, 3-day
  // scales) served side by side but LABELED per row — observed vs forecast
  // never blended. The grid/utility trading hypothesis stays ladder-gated;
  // this route displays conditions and the poller archives the gate-1
  // evidence (X-ray flux salvaged from PR #640's zero-CI-unmerged delta —
  // see research/wishlist.md's zero-CI-PR entry — folded into this
  // already-merged #639 stream rather than shipped as a second, colliding
  // spaceWeather.ts module).
  bootSpaceWeatherPoll();
  // LARGE METEORS (NASA/JPL CNEOS bolides) — 6h poll into a volume-persisted
  // store; store-first serving (Freshness Law). Sibling of spaceweather.
  const meteorsPoller = startMeteorsPoller({ fetchImpl: fetch });
  app.get("/api/data/meteors", (_req, res) => {
    const snap = meteorsPoller.getSnapshot();
    res.set("Cache-Control", "public, max-age=300");
    const newest = snap.events[0]?.t ?? null;
    const quiet = newest != null && Date.now() / 1000 - newest > METEORS_QUIET_AFTER_DAYS * 86400;
    res.json({
      kind: "raw",
      source: "NASA/JPL CNEOS fireball data (US Government sensors) — public domain",
      attribution: "NASA/JPL CNEOS",
      fetched_at: snap.fetched_at,
      last_error: snap.last_error,
      count: snap.events.length,
      with_direction: snap.with_direction,
      note: "bolides — large meteors that exploded in the atmosphere, published AFTER the fact (a few dozen/yr worldwide); direction only where NASA publishes the velocity vector" +
        (quiet ? "; newest event is over " + METEORS_QUIET_AFTER_DAYS + " days old — sparse feed, not an outage" : ""),
      events: snap.events,
    });
  });
  // the radiation belts as three satellites count them; asks NOAA at most every 10 min (GOES) and 6 h (MetOp), only while someone has the layer on
  const readGoesBelts = createGoesBelts(fetch), readMetopBelts = createMetopBelts(fetch);
  app.get("/api/data/spaceweather/belts", async (_req, res) => {
    const [r, metop] = await Promise.all([readGoesBelts(), readMetopBelts()]);
    res.set("Cache-Control", r.error || metop.error ? "no-store" : "public, max-age=300");
    res.json({ kind: "raw", source: "NOAA SWPC, GOES electrons over 2 MeV (services.swpc.noaa.gov); NOAA NCEI, POES/MetOp Radiation Belt Indices (data.ngdc.noaa.gov). US government work, public domain", note: "electrons = mean of the last day, per cm2 per s per steradian, measured at 35,786 km; metop = that day's counts as times each satellite's own median day over the last year", ...r, metop });
  });
  app.get("/api/data/spaceweather", (_req, res) => {
    const hit = latestSpaceWeather();
    // 2026-09-20 fix: `!hit` alone used to miss a cold-boot-into-total-
    // outage case — the poller's own eager-boot write (KNOWN BROKEN #9)
    // makes `hit` non-null after the very first attempt regardless of
    // whether NOAA was actually reached, so this must also check
    // `everSucceeded` (spaceWeather.ts's own honesty flag) rather than
    // just presence of a cache object — see that field's doc comment.
    if (!hit || !hit.everSucceeded) {
      return res.json({ kind: "raw", source: "NOAA SWPC (services.swpc.noaa.gov)", warming_up: true });
    }
    res.set("Cache-Control", "public, max-age=120");
    res.json({
      kind: "raw",
      source: "NOAA Space Weather Prediction Center (services.swpc.noaa.gov) — US government work, public domain",
      attribution: "NOAA SWPC",
      time: hit.at,
      note: "kp_recent = observed 3-hourly planetary Kp (preliminary estimates); scales.current = observed now, scales.forecast = NOAA 3-day forecast probabilities; aurora = OVATION Prime MODEL FORECAST grid (thresholded, 2°-aggregated, max-folded), not an observation; xray_flare = GOES long-band (0.1-0.8nm) flux classified via NOAA's own published A/B/C/M/X formula, observed not forecast",
      kp_recent: hit.kpRecent,
      scales: hit.scales,
      wind: hit.wind,
      aurora: hit.aurora,
      alerts_recent: hit.alertsRecent,
      xray_latest: hit.xrayLatest,
      xray_flare: hit.flare,
      xray_recent: hit.xrayRecent,
      feed_errors: hit.errors.length ? hit.errors : undefined,
      // Phase 0.4 hardening — ADDITIVE: per-feed freshness at fetch time
      // (newest parsed record vs poll time, each feed against its own
      // threshold — FEED_MAX_AGE_MS in spaceWeather.ts). Existing fields
      // above stay byte-compatible.
      freshness: hit.freshness,
      anyStale: hit.anyStale,
    });
  });

  // Treasury auction results (RAW — BUILD ORDER 2 #4): bid-to-cover +
  // bidder-class splits per auction, keyless TreasuryDirect TA_WS.
  // The tail-vs-WI stress metric is paid data — never faked here.
  bootTreasuryPoll();
  app.get("/api/data/treasury-auctions", (_req, res) => {
    const hit = latestAuctions();
    if (!hit) {
      return res.json({ kind: "raw", source: "TreasuryDirect TA_WS", warming_up: true, count: 0, auctions: [] });
    }
    res.set("Cache-Control", "public, max-age=1800");
    res.json({
      kind: "raw",
      source: "TreasuryDirect TA_WS (securities/auctioned) — US government work, public domain",
      attribution: "U.S. Department of the Treasury (TreasuryDirect)",
      time: hit.at,
      count: hit.auctions.length,
      note: "results-complete auctions from the last 30 days; dealer_take is DERIVED (pd accepted / competitive accepted); no tail metric — WI quotes are paid data",
      auctions: hit.auctions,
    });
  });

  // Corporate-fleet utilization (DERIVED, from our own archives — BUILD
  // ORDER 3 #1; gate 1 join accuracy PASSED 20/20, experiments.md
  // v1.0.120). Owners are FAA REGISTRANTS — trustee/leasing shells hide
  // beneficial owners; hours are lower bounds under adaptive sampling.
  app.get("/api/data/fleet-utilization", (req, res) => {
    try {
      // built in the background (aircraftArchiveWarm.ts); never scans here
      const held = peekFleetSeries();
      if (!held) { sendWarming(res); return; }
      const { series, as_of, coverage } = held;
      res.set("Cache-Control", "public, max-age=1800");
      const top = topCount(req.query.top, 50, 200);
      const kept = servedOwners(series).slice(0, top);
      res.json({
        kind: "derived",
        source: "voltradeai aircraft position archive x FAA entity spine",
        attribution: "FAA Aircraft Registry (identity); own archive (positions)",
        as_of,
        owners_total: series.length,
        count: kept.length,
        note: "owners are FAA registrants (trustee/leasing entities hide beneficial owners); airborne hours are LOWER BOUNDS under adaptive archive sampling; weeks without coverage are absent, not zero; single-airframe registrants excluded from this payload (top= caps at 200); `coverage` is the archive-wide coverage index per week and its breaks — weeks either side of a break do not compare",
        // (fl1, 2026-12-18) the archive's own coverage, beside the raw hours
        coverage,
        owners: kept,
      });
    } catch (e: any) { res.status(500).json({ error: e?.message }); }
  });

  // Everything Graph R1 (BUILD ORDER 3 #5, [PRODUCT]): per-site event
  // timeline composed from archives we already record (alerts, fires,
  // gauges, own traffic density). Raw overlay composition — each element
  // labeled at its source stream; no ladder gate (standing rule).
  app.get("/api/data/site-timeline/:siteId", async (req, res) => {
    try {
      const sites: SiteRef[] = ((datacoreSites as any).sites || [])
        .filter((s: any) => s.lat != null && s.lon != null)
        .map((s: any) => ({ id: s.id, name: s.name, lat: s.lat, lon: s.lon }));
      const wanted = sites.find((s) => s.id === req.params.siteId);
      if (!wanted) { res.status(404).json({ error: "unknown site" }); return; }
      res.set("Cache-Control", "public, max-age=1800");
      const { timelines, as_of } = await siteTimelineCached(sites);
      const t = timelines.get(wanted.id);
      res.json({
        kind: "raw",
        source: "own archives: NWS alerts + FIRMS fires + USGS gauges + position density",
        as_of,
        site: wanted.id,
        window_days: 7,
        note: "events capped at 12 (newest first); zone-only alerts have no geometry and are excluded; density = archived points within 50 km under adaptive sampling (near-site is full-resolution); absent days are absent, not zero",
        events: t?.events ?? [],
        density: t?.density ?? {},
      });
    } catch (e: any) { res.status(500).json({ error: e?.message }); }
  });

  // ANALYST CONSOLE W4: cross-layer geo-temporal query — everything the
  // archives know about a point+radius+window, per-layer provenance and
  // freshness. Archive reads only; no network at query time. RAW overlay
  // composition — each element labeled at its source stream, no ladder gate.
  app.get("/api/data/query", async (req, res) => {
    try {
      const lat = parseFloat(String(req.query.lat));
      const lon = parseFloat(String(req.query.lon));
      if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
        res.status(400).json({ error: "lat and lon are required numbers" }); return;
      }
      const radiusKm = req.query.radiusKm != null ? parseFloat(String(req.query.radiusKm)) : undefined;
      const days = req.query.days != null ? parseInt(String(req.query.days), 10) : undefined;
      const layers = req.query.layers
        ? String(req.query.layers).split(",").map((s) => s.trim()).filter(Boolean)
        : undefined;
      res.set("Cache-Control", "public, max-age=300");
      res.json({ kind: "raw", ...(await queryWindowCached({ lat, lon, radiusKm, days, layers })) });
    } catch (e: any) {
      res.status(String(e?.message).startsWith("invalid") ? 400 : 500).json({ error: e?.message });
    }
  });

  // ANALYST CONSOLE W3: TIME SCRUBBER — one archived hour (position layers) or
  // day (event layers) bucket, replayed exactly as recorded. Pure archive read
  // (same LAYER_SOURCES as W4's /api/data/query, zero new data cost) — lets the
  // client scrub a slider over the raw retention window instead of only ever
  // seeing live state. RAW overlay composition (archive readout, no inference),
  // no ladder gate. bbox optional (SCALE S1 viewport pattern); point cap stated
  // in the envelope, never silent.
  app.get("/api/data/snapshot", async (req, res) => {
    try {
      const layer = String(req.query.layer || "");
      const at = String(req.query.at || "");
      res.set("Cache-Control", "public, max-age=300");
      // OUTAGE-CLASS SWEEP 2/2: streamed hour-file reads — the scrub no
      // longer stalls the event loop (or the trading loop) per position.
      res.json({ kind: "raw", ...(await querySnapshot(layer, at, req.query.bbox)) });
    } catch (e: any) {
      const msg = String(e?.message || "snapshot query failed");
      res.status(msg.startsWith("unknown layer") || msg.startsWith("invalid") || msg.includes("outside the retained") ? 400 : 500)
        .json({ error: msg });
    }
  });

  // ANALYST CONSOLE W6: LLM analyst tool-loop (key-gated on ANTHROPIC_API_KEY;
  // awaiting_key honesty like euLoad/censusImports — activates on key detect).
  // Session-required: LLM calls spend a real daily token budget, so anonymous
  // visitors can't burn it (_checkSession, same gate as the account routes).
  // v1 is single-question: { question: string }; multi-turn is a later PR.
  app.post("/api/analyst", async (req, res) => {
    const user = _checkSession(req);
    if (!user) return res.status(401).json({ error: "Authentication required" });
    const { status, body } = await analystResponse(req.body?.question);
    res.status(status).json(body);
  });

  // Census monthly port imports (RAW — BUILD ORDER 3 #4, key-gated like
  // fredMacro: awaiting_key honesty until CENSUS_API_KEY is set; activates
  // automatically on deploy with the key).
  bootCensusPoll();
  app.get("/api/data/imports", (_req, res) => {
    if (!censusEnabled()) {
      return res.json({ kind: "raw", enabled: false, reason: "CENSUS_API_KEY not set (free signup — see wishlist)", count: 0, imports: [] });
    }
    const hit = latestImports();
    if (!hit) {
      return res.json({ kind: "raw", source: "US Census Bureau", warming_up: true, count: 0, imports: [] });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "US Census Bureau intltrade (imports/porths, FT920 monthly) — public domain",
      attribution: "U.S. Census Bureau (USA Trade Online / FT920)",
      time: hit.at,
      count: hit.imports.length,
      note: "monthly port-level import values incl. containerized (~45-day lag); revisions append as new vintages in the archive",
      imports: hit.imports,
    });
  });

  // FINRA daily short-sale volume summary (RAW — BUILD ORDER 5 #1,
  // keyless). Serves the poller's cached day summary only — the full
  // ~12K-row day files live in the archive, never on the request path.
  // This is short-marked EXECUTION volume (a flow proxy), NOT short
  // interest — the label matters (manifest confidence_model).
  bootShortVolPoll();
  // ORF (OTC facility) counterpart — feeds settlementStress.ts's
  // shortVolPercentiles only (CNMS is exchange-listed only and can never
  // see the OTC-only finrathreshold universe; see settlementStress.ts's
  // 2026-07-27 root-cause note). No route of its own yet — RAW archive
  // ingestion only, same posture CNMS started with.
  bootOrfShortVolPoll();
  app.get("/api/data/short-volume", (_req, res) => {
    const hit = latestShortVol();
    if (!hit) {
      return res.json({ kind: "raw", source: "FINRA Reg SHO daily short sale volume", warming_up: true });
    }
    res.set("Cache-Control", "public, max-age=1800");
    res.json({
      kind: "raw",
      source: "FINRA Reg SHO daily short sale volume (CNMS consolidated file) — free with attribution",
      attribution: "FINRA Reg SHO daily short sale volume",
      time: hit.at,
      note: "daily short-marked execution volume (flow proxy — NOT short interest); top list floors total volume at " +
            `${hit.summary.floor_total_vol.toLocaleString()} shares and caps at ${hit.summary.top_cap} symbols (stated, not hidden)`,
      summary: hit.summary,
    });
  });

  // FINRA short-volume history (#/data/short-volume full view). Two modes,
  // both bounded reads (never the request-path-materializes-the-whole-
  // archive mistake — see finraShortVolume.ts's summary-history comment):
  // (1) no symbol — the tiny persisted market-wide trend log (one float/day,
  // separate from the 12K-row day archives); (2) ?symbol=X — reads up to
  // `days` (<=90, same cap convention as insider/earnings history) archived
  // day-files directly, one day materialized and discarded at a time, to
  // serve that ticker's ratio series from the 2024-06-17+ deep archive.
  app.get("/api/data/short-volume/history", async (req, res) => {
    const days = Math.min(90, Math.max(1, parseInt(String(req.query.days || "30"), 10) || 30));
    const symbol = typeof req.query.symbol === "string" ? req.query.symbol.trim() : "";
    try {
      if (symbol) {
        const series = lookupSymbolHistory(symbol, days, undefined);
        // how many day files the search went through: 0 is an empty archive, not an unknown ticker
        const daysOnFile = (await import("./finraShortVolume")).listArchivedDates(undefined, days).length;
        return res.json({
          kind: "raw",
          source: "FINRA Reg SHO daily short sale volume (CNMS consolidated file) — free with attribution",
          symbol: symbol.toUpperCase(),
          days,
          days_on_file: daysOnFile,
          count: series.length,
          note: series.length ? undefined
            : daysOnFile === 0 ? "the archive holds no day files yet, so no symbol can be looked up"
            : "no rows for this symbol in the archived window (delisted, not yet listed, or a typo)",
          series,
        });
      }
      res.json({
        kind: "raw",
        source: "FINRA Reg SHO daily short sale volume (CNMS consolidated file) — free with attribution",
        days,
        today: latestShortVol()?.summary ?? null,
        trend: readSummaryHistory(days, undefined),
        note: "market-wide agg_short_ratio trend; this log started accumulating 2026-07-06 — pass ?symbol=TICKER for that ticker's own daily ratio series (at most the last 90 trading days on file)",
      });
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "history read failed" });
    }
  });

  // FINRA Query API — settlement-stress datasets (DATACORE MAXIMUS
  // census build #4 part 1, contract live-verified 2026-07-07):
  // consolidatedShortInterest (semi-monthly per-symbol SHORT INTEREST —
  // positions, unlike the short-VOLUME flow above) + thresholdList
  // (daily Reg SHO threshold names). Cache-only request path.
  bootFinraQueryPoll();
  app.get("/api/data/short-interest", (_req, res) => {
    const hit = latestFinraSi();
    if (!hit) {
      return res.json({ kind: "raw", source: "FINRA Query API (consolidatedShortInterest + thresholdList)", warming_up: true });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "FINRA Query API — consolidated short interest (semi-monthly) + Reg SHO threshold list (daily); free with attribution",
      attribution: "FINRA Query API",
      time: hit.at,
      settlement_date: hit.si?.settlement_date ?? null,
      si_records: hit.si?.records ?? 0,
      note: "SHORT INTEREST (positions, ~T+9 semi-monthly publish) — distinct from /api/data/short-volume (daily flow). " +
            "Leaderboards floor ADV/position/previous-position (stated in payload) to keep near-zero-base artifacts out; " +
            "threshold list here is FINRA's OTC side only.",
      si: hit.si,
      threshold: hit.threshold,
    });
  });

  // FINRA Query API — ATS venue summaries (census build #4 part 2,
  // contract live-verified 2026-07-08): weeklySummary + monthlySummary
  // (per-symbol ATS/OTC volume leaderboards, *_SMBL rows only — see
  // finraQuery.ts header for the granularity-mixing rationale) +
  // blocksSummary (per-venue block-trading ranks). RAW, no predictive
  // claim; the settlement-stress composite hypothesis stays a queued
  // [RESEARCH] item until ladder gate 2. bootFinraQueryPoll() above
  // already polls this alongside part 1 — same 6h cadence, same cache
  // shape, cache-only request path.
  app.get("/api/data/ats-summary", (_req, res) => {
    const hit = latestFinraAts();
    if (!hit) {
      return res.json({ kind: "raw", source: "FINRA Query API (weeklySummary + monthlySummary + blocksSummary)", warming_up: true });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "FINRA Query API — ATS/OTC weekly + monthly per-symbol volume, ATS venue block-trading ranks; free with attribution",
      attribution: "FINRA Query API",
      time: hit.at,
      note: "Weekly/monthly leaderboards use only the per-symbol cross-firm rows (summaryTypeCode *_SMBL) — " +
            "composition[] on each summary states every granularity mixed in the source partition, so nothing " +
            "ranked here double-counts firm-level rows. tiers_covered states exactly which tiers fed the reading.",
      weekly: hit.weekly,
      monthly: hit.monthly,
      blocks: hit.blocks,
    });
  });

  // European macro cluster (census build #7): ECB + Eurostat +
  // Bundesbank regime features, keyless, per-series attribution
  // (all three licenses verified — commercial reuse w/ attribution).
  // Vintage-honest archive; cache-only request path.
  bootEuMacroPoll();
  app.get("/api/data/eu-macro", (_req, res) => {
    const hit = latestEuMacro();
    if (!hit) {
      return res.json({ kind: "raw", source: "ECB + Eurostat + Bundesbank (European macro cluster)", warming_up: true });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "European macro cluster — ECB Data Portal + Eurostat + Deutsche Bundesbank (keyless, free with attribution)",
      attribution: "per-series (each series carries its required attribution string)",
      time: hit.at,
      note: "REGIME INPUT feed (never a direct signal). Values as currently published; sources revise in place — " +
            "our archive keeps every vintage as-seen. Weekly ECB balance-sheet dates are the statement's Friday reference date.",
      series: hit.series,
    });
  });

  // SEC CNS fails-to-deliver (census build #6, public domain — the
  // resale-safe source). Half-month files, trailer-checksummed;
  // QUANTITY is a fail BALANCE (level), not a flow. Cache-only path.
  bootFtdPoll();
  // SETTLEMENT-STRESS COMPOSITE (queued 2026-07-07, built this session):
  // pure local join over the three archives above — zero incremental
  // network/API cost. Gate-1 feature construction only, no /data route
  // (not gate-2 validated, no predictive claim) — see server/settlementStress.ts.
  bootSettlementStressPoll();
  app.get("/api/data/ftd", (_req, res) => {
    const hit = latestFtd();
    if (!hit) {
      return res.json({ kind: "raw", source: "SEC CNS fails-to-deliver (half-month files)", warming_up: true });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "SEC CNS fails-to-deliver, half-month files (public domain)",
      attribution: "U.S. Securities and Exchange Commission (CNS fails-to-deliver)",
      time: hit.at,
      note: "aggregate net fail BALANCES per settlement date (a level, not a daily flow); published on a 2.5-4.5 week lag; " +
            "top list covers the newest settlement date, floors quantity at " +
            `${hit.summary.qty_floor.toLocaleString()} shares (stated); raw FTD spikes alone are a crowded signal — ` +
            "this stream exists for the settlement-stress composite (see manifest)",
      summary: hit.summary,
    });
  });

  // SEC MIDAS individual-security market-structure metrics (census build
  // #10, public domain). Quarterly files, multi-quarter publish lag;
  // McapRank/etc. decile scale is Stock-only, ETFs use a quartile scale —
  // never mixed. Cache-only path; smallcap_watch is sorted purely by the
  // source's own published cancel-to-trade ratio (RAW, no model applied).
  bootMidasPoll();
  app.get("/api/data/microstructure", (_req, res) => {
    const hit = latestMidas();
    if (!hit) {
      return res.json({ kind: "raw", source: "SEC MIDAS individual-security metrics (quarterly)", warming_up: true });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "SEC MIDAS individual-security market-structure metrics, quarterly files (public domain)",
      attribution: "U.S. Securities and Exchange Commission (MIDAS)",
      time: hit.at,
      note: "cross-sectional lit/hidden/odd-lot/cancel metrics per (date, ticker); rank scale differs by kind " +
            "(Stock deciles 1-10, ETF quartiles 1-4, never comparable); smallcap_watch covers the newest date, " +
            `McapRank<=${hit.summary.smallcap_max_rank} Stock rows only, floors trades-for-hidden at ` +
            `${hit.summary.min_trades_for_hidden} (stated); this is a candidate HFT-colonization FILTER, not a ` +
            "trading signal — gate-2 unattempted (see manifest)",
      summary: hit.summary,
    });
  });

  // CFTC Commitments of Traders, disaggregated futures-only (RAW —
  // BUILD ORDER 5 #2, keyless Socrata named-fields source). Weekly
  // report; serves the poller's cached week only (event-loop rule).
  bootCotPoll();
  app.get("/api/data/cot", (_req, res) => {
    const hit = latestCot();
    if (!hit) {
      return res.json({ kind: "raw", source: "CFTC Commitments of Traders (disaggregated)", warming_up: true });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "CFTC Commitments of Traders, disaggregated futures-only (public domain)",
      attribution: "CFTC Commitments of Traders (disaggregated)",
      time: hit.at,
      report_date: hit.report_date,
      count: hit.rows.length,
      note: "weekly positioning by trader category (Tuesday as-of, Friday publish); futures-ONLY report; positioning-extreme signals need trailing history the archive is only beginning to accumulate",
      markets: hit.rows,
    });
  });

  // CFTC COT history (#/data/cot full view). Three modes, all bounded
  // reads off the weekly archive (never the request-path-materializes-
  // the-whole-archive mistake): (1) no query — the market-wide trend
  // (total open interest + market count per archived week); (2) ?q= — up
  // to 20 markets matching by contract code (exact) or market/commodity
  // name (substring), since unlike shortvol/attention there is no curated
  // ticker seed to key an exact lookup off of; (3) ?code= — that exact
  // market's managed-money net-positioning series across archived weeks.
  app.get("/api/data/cot/history", (req, res) => {
    const weeks = Math.min(90, Math.max(1, parseInt(String(req.query.weeks || "26"), 10) || 26));
    const q = typeof req.query.q === "string" ? req.query.q.trim() : "";
    const code = typeof req.query.code === "string" ? req.query.code.trim() : "";
    try {
      if (code) {
        const series = lookupMarketHistory(code, weeks, undefined);
        return res.json({
          kind: "raw",
          source: "CFTC Commitments of Traders, disaggregated futures-only (public domain)",
          code: code.toUpperCase(),
          weeks,
          count: series.length,
          note: series.length ? undefined : "no rows for this contract code in the archived window (typo, or the archive hasn't seen this market's report_date yet)",
          series,
        });
      }
      if (q) {
        return res.json({
          kind: "raw",
          source: "CFTC Commitments of Traders, disaggregated futures-only (public domain)",
          query: q,
          matches: searchCotMarkets(q, undefined),
          note: "matched against the newest archived week only; pass the returned code to ?code= for its multi-week series",
        });
      }
      res.json({
        kind: "raw",
        source: "CFTC Commitments of Traders, disaggregated futures-only (public domain)",
        weeks,
        today: latestCot(),
        trend: readCotAggregateHistory(weeks, undefined),
        note: "seed-wide total open interest + market count per archived week; pass ?q=NAME to search markets or ?code=CODE for one market's series",
      });
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "history read failed" });
    }
  });

  // CFTC Traders in Financial Futures, futures-only (RAW — BUILD
  // ORDER 6 #1, keyless Socrata sibling of /api/data/cot). Weekly
  // report; serves the poller's cached week only (event-loop rule).
  bootTffPoll();
  app.get("/api/data/tff", (_req, res) => {
    const hit = latestTff();
    if (!hit) {
      return res.json({ kind: "raw", source: "CFTC Traders in Financial Futures", warming_up: true });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "CFTC Traders in Financial Futures, futures-only (public domain)",
      attribution: "CFTC Traders in Financial Futures",
      time: hit.at,
      report_date: hit.report_date,
      count: hit.rows.length,
      note: "weekly financial-futures positioning by trader category (Tuesday as-of, Friday publish); futures-ONLY report; positioning-extreme signals need trailing history the archive is only beginning to accumulate",
      markets: hit.rows,
    });
  });

  // Treasury Daily Statement, deposits & withdrawals (RAW — BUILD
  // ORDER 6 #2, keyless FiscalData). Daily statement; serves the
  // poller's cached day only (event-loop rule).
  bootDtsPoll();
  app.get("/api/data/dts", (_req, res) => {
    const hit = latestDts();
    if (!hit) {
      return res.json({ kind: "raw", source: "U.S. Treasury Fiscal Data — Daily Treasury Statement", warming_up: true });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "U.S. Treasury Fiscal Data — Daily Treasury Statement, Table II (public domain)",
      attribution: "U.S. Treasury Fiscal Data — Daily Treasury Statement",
      time: hit.at,
      record_date: hit.record_date,
      count: hit.rows.length,
      note: "daily TGA deposits/withdrawals by category, $ millions as published (~1-2 business-day lag); the withheld-tax payroll-nowcast hypothesis is gate-locked until ladder validation",
      lines: hit.rows,
    });
  });

  // FDIC bank failures (RAW — BUILD ORDER 6 #3 v1, keyless event
  // stream). Serves the poller's cached window only (event-loop rule).
  bootFailuresPoll();
  app.get("/api/data/bank-failures", (_req, res) => {
    const hit = latestFailures();
    if (!hit) {
      return res.json({ kind: "raw", source: "FDIC Bank Data API", warming_up: true });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "FDIC Bank Data API — bank failures (US government data)",
      attribution: "FDIC Bank Data API",
      time: hit.at,
      from_saved: hit.fromSaved || undefined,
      count: hit.failures.length,
      note: "most recent US bank failures/assistance events, amounts in $ thousands as published; cost is the estimated DIF loss and is null until estimated; regional-bank-stress signals stay gate-locked until ladder validation",
      failures: hit.failures,
    });
  });

  // ENTSO-E actual total load by EU bidding zone (RAW — wishlist 9c,
  // key-gated on ENTSOE_API_KEY/ENTSOE_TOKEN, activated 2026-07-07).
  // Serves the poller's cached per-zone stats only (event-loop rule).
  bootEuLoadPoll();
  app.get("/api/data/eu-load", (_req, res) => {
    if (!euLoadEnabled()) {
      return res.json({ kind: "raw", enabled: false, reason: "ENTSOE_API_KEY not set (free token — see wishlist 9c)", count: 0, zones: [] });
    }
    const hit = latestLoad();
    if (!hit) {
      return res.json({ kind: "raw", source: "ENTSO-E Transparency Platform", warming_up: true, count: 0, zones: [] });
    }
    res.set("Cache-Control", "public, max-age=1800");
    res.json({
      kind: "raw",
      source: "ENTSO-E Transparency Platform (actual total load, A65/A16)",
      attribution: "ENTSO-E Transparency Platform",
      time: hit.at,
      count: hit.stats.length,
      note: "realised total load in MW per bidding zone, ~1-2h publication lag; stored at zone-native resolution, never resampled; zones absent from a cycle are absent, never zero-filled — their last sweep outcome is in `issues`; window min/max/mean expose series shape (some TSOs under-report or publish partial leading edges)",
      zones: hit.stats,
      issues: hit.issues,
    });
  });

  // ENTSO-E actual generation per production type (fuel mix) by EU bidding
  // zone (RAW — wishlist 9c follow-up, same token as eu-load, built
  // 2026-07-21). Serves the poller's cached per-zone-per-fuel stats only
  // (event-loop rule).
  bootEuGenerationMixPoll();
  app.get("/api/data/eu-generation-mix", (_req, res) => {
    if (!euGenerationMixEnabled()) {
      return res.json({ kind: "raw", enabled: false, reason: "ENTSOE_API_KEY not set (free token — see wishlist 9c)", count: 0, zones: [] });
    }
    const hit = latestGenMix();
    if (!hit) {
      return res.json({ kind: "raw", source: "ENTSO-E Transparency Platform", warming_up: true, count: 0, zones: [] });
    }
    res.set("Cache-Control", "public, max-age=1800");
    res.json({
      kind: "raw",
      source: "ENTSO-E Transparency Platform (actual generation per type, A75/A16)",
      attribution: "ENTSO-E Transparency Platform",
      time: hit.at,
      count: hit.stats.length,
      note: "realised generation in MW per bidding zone x fuel/technology type (PSRTYPE_MAPPINGS code + name), ~1-2h publication lag; stored at zone-native resolution, never resampled; a fuel type absent from a zone's window means zero generation of that type was published, not necessarily zero output; window min/max/mean expose series shape",
      zones: hit.stats,
      issues: hit.issues,
    });
  });

  // ENTSO-E day-ahead auction clearing price by EU bidding zone (RAW —
  // wishlist 9c's last open follow-up, same token as eu-load/
  // eu-generation-mix, built 2026-07-27). Serves the poller's cached
  // per-zone stats only (event-loop rule).
  bootEuDayAheadPricesPoll();
  app.get("/api/data/eu-day-ahead-prices", (_req, res) => {
    if (!euDayAheadPricesEnabled()) {
      return res.json({ kind: "raw", enabled: false, reason: "ENTSOE_API_KEY not set (free token — see wishlist 9c)", count: 0, zones: [] });
    }
    const hit = latestEuPrices();
    if (!hit) {
      return res.json({ kind: "raw", source: "ENTSO-E Transparency Platform", warming_up: true, count: 0, zones: [] });
    }
    res.set("Cache-Control", "public, max-age=1800");
    res.json({
      kind: "raw",
      source: "ENTSO-E Transparency Platform (day-ahead auction clearing price, A44)",
      attribution: "ENTSO-E Transparency Platform",
      time: hit.at,
      count: hit.stats.length,
      note: "day-ahead auction clearing price per bidding zone, currency/unit as published (never assumed EUR/MWh); window spans 24h before to 48h after the poll, so tomorrow's auction result appears the day it publishes (~11:00-13:00 CET) rather than waiting for the next UTC day; negative prices are real (renewables oversupply) and reported as published, never clamped; zones absent from a cycle are absent, never zero-filled — their last sweep outcome is in `issues`",
      zones: hit.stats,
      issues: hit.issues,
    });
  });

  // EPA AirNow monitors map layer (air_monitors; RAW, preliminary; hourly poll, server/airNowMonitors.ts)
  registerAirNowRoutes(app);
  // Google Air Quality (RAW — strategic-site AQI/PM2.5/NO2; key-gated on
  // GOOGLE_MAPS_API_KEY, works by itself once the API is enabled). Google lets
  // a reading be kept one hour, so nothing is archived and browsers must not
  // cache it either. A request refreshes the readings when they are about to
  // lapse: one shared refresh at a time, inside the module's daily call cap.
  bootAirQualityExpiry();
  app.get("/api/data/air-quality", async (_req, res) => {
    res.set("Cache-Control", "no-store");
    if (!airQualityEnabled()) {
      return res.json({ kind: "raw", enabled: false, reason: "GOOGLE_MAPS_API_KEY not set", awaiting_key: true, count: 0, sites: [] });
    }
    const hit = await currentAirQuality();
    if (!hit) {
      return res.json({ kind: "raw", source: "Google Air Quality API", attribution: AQ_ATTRIBUTION, warming_up: true, count: 0, sites: [] });
    }
    res.json({
      kind: "raw",
      source: "Google Maps Platform Air Quality API (current conditions)",
      attribution: AQ_ATTRIBUTION,
      time: hit.at,
      awaiting_enable: hit.awaiting_enable,
      note: hit.awaiting_enable
        ? "Air Quality API is not enabled on the Google Cloud project — once it is, readings return within ten minutes of the next look"
        : "current conditions per strategic site; universal + US EPA AQI, PM2.5/NO2; held for one hour and not saved, as Google's terms require",
      budget: hit.budget,
      count: hit.readings.length,
      sites: hit.readings,
      issues: hit.issues,
    });
  });

  // CelesTrak GP satellite element sets (RAW overlay — ANALYST CONSOLE W2,
  // keyless; licensing verified 2026-07-07: freely available). In production
  // they come from our 6-hourly copy, not CelesTrak (server/satellites.ts).
  // Serves the poller's cache only (event-loop rule); never fetches here.
  bootSatellitesPoll();
  app.get("/api/data/satellites", (req, res) => {
    const { status, body } = satellitesResponse(req.query.group);
    if (status === 200) res.set("Cache-Control", "public, max-age=1800");
    res.status(status).json(body);
  });

  // EIA-930 hourly grid demand (RAW — DATACORE MAXIMUS Phase 0,
  // key-gated on EIA_API_KEY). Serves the poller's cached
  // per-respondent stats only (event-loop rule).
  bootGridDemandPoll();
  app.get("/api/data/grid-demand", (_req, res) => {
    if (!gridDemandEnabled()) {
      return res.json({ kind: "raw", enabled: false, reason: "EIA_API_KEY not set (free signup — see wishlist)", count: 0, respondents: [] });
    }
    const hit = latestDemand();
    if (!hit) {
      return res.json({ kind: "raw", source: "EIA-930 Hourly Electric Grid Monitor", warming_up: true, count: 0, respondents: [] });
    }
    res.set("Cache-Control", "public, max-age=1800");
    res.json({
      kind: "raw",
      source: "EIA-930 Hourly Electric Grid Monitor (public domain)",
      attribution: "EIA-930 Hourly Electric Grid Monitor",
      time: hit.at,
      count: hit.stats.length,
      note: "hourly demand (MWh) for US48 + major balancing authorities, ~1-2h publication lag; latest_forecast_mwh is EIA's day-ahead forecast FOR THE SAME HOUR as latest_mwh (null when not yet published); the US48 forecast aggregate back-fills progressively as BAs report, so it can understate near the leading edge; industrial-activity nowcast signals stay gate-locked until ladder validation",
      strain_withheld: STRAIN_WITHHELD_REASON, // the grid stress page's own rule, so both pages withhold or show together
      respondents: hit.stats,
      poll: latestDemandPoll(), // the last poll: newest hour, rows archived, any read-back (eia930CatchUp.ts)
    });
  });

  // EIA-930 hourly net generation by fuel type (RAW — sibling series to
  // grid-demand above, key-gated on EIA_API_KEY). Ships the missing raw
  // ingredient for FUSION HYPOTHESIS (b) in CLAUDE.md (generation shifts x
  // utility tickers) — the fusion's own gate-1 reconciliation against
  // registry capacity is a separate, later step once archive depth
  // accumulates (datacore/signal_ladder.json). Serves the poller's cached
  // per-respondent fuel mix only (event-loop rule); never fetches here.
  bootGridGenerationPoll();
  app.get("/api/data/grid-generation", (_req, res) => {
    if (!gridGenerationEnabled()) {
      return res.json({ kind: "raw", enabled: false, reason: "EIA_API_KEY not set (free signup — see wishlist)", count: 0, respondents: [] });
    }
    const hit = latestGeneration();
    if (!hit) {
      return res.json({ kind: "raw", source: "EIA-930 Hourly Electric Grid Monitor", warming_up: true, count: 0, respondents: [] });
    }
    res.set("Cache-Control", "public, max-age=1800");
    res.json({
      kind: "raw",
      predictive: false,
      source: "EIA-930 Hourly Electric Grid Monitor (public domain)",
      attribution: "EIA-930 Hourly Electric Grid Monitor",
      time: hit.at,
      count: hit.stats.length,
      note: "hourly net generation (MWh) by fuel type for US48 + major balancing authorities; `time` is when we polled, each respondent's latest_period is its newest data hour and can be many hours older; storage fuel types (BAT/OES/PS/UES) legitimately read negative during charging; no predictive claim — the operator-concentration fusion hypothesis this feeds stays ladder-locked until its own gate 1 (research/open_questions.md, CLAUDE.md FUSION HYPOTHESES (b))",
      respondents: hit.stats,
      poll: latestGenerationPoll(), // the last poll: newest hour, rows archived, any read-back (eia930CatchUp.ts)
    });
  });

  // EPA CAMD CEMS unit-level plant operations (RAW ground truth — data
  // census SECTION 3 item 1, "the standout"; gate-1 truth source for the
  // power-vertical satellite/imagery inference roots, not itself a
  // trading signal). v1 pilot scope: stateCode=TX. Quarterly cadence —
  // see the manifest/module docstring for why this is NOT daily/real-time
  // despite per-day granularity in each record.
  bootEpaCamdPoll();
  app.get("/api/data/plant-operations", (_req, res) => {
    const hit = latestEpaCamd();
    if (!hit) {
      return res.json({ kind: "raw", source: "EPA CAMD CEMS", warming_up: true, state: "TX", facilities: [] });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      predictive: false,
      source: "U.S. EPA Clean Air Markets Division (CAMD) — Continuous Emissions Monitoring, unit-level daily",
      attribution: "U.S. EPA Clean Air Markets Division (CAMD)",
      state: "TX",
      note: "Per-facility rollup (sum grossLoad MWh, sum operating hours) of the newest archived quarter — direct plant-utilization ground truth from EPA's own unit-level CEMS reporting. RAW, no predictive claim; any trading signal built from this stays gate-2-locked.",
      key_mode: epaCamdUsingDemoKey() ? "shared api.data.gov DEMO_KEY (rate-limited)" : "dedicated key",
      time: hit.at,
      year: hit.year,
      quarter: hit.quarter,
      unit_days: hit.rows.length,
      coverage: quarterCoverage(hit.rows, hit.year, hit.quarter),
      facilities: aggregateByFacility(hit.rows),
    });
  });

  // TX/ERCOT grid-stress reading — DESCRIPTIVE ONLY (GRID VISION A1 gate-2
  // FAIL path, research/grid_vision_products.md + experiments.md
  // 2026-07-07 v1.0.190). The v0 index was gate-2 tested against two
  // pre-stated outcome definitions and VOIDED on both (0/10 and insufficient
  // spot-validation hits respectively — see gate2_result.json). Per the
  // design's own locked FAIL path this ships as a labeled-non-predictive
  // descriptive surface, not a signal: no field here may be read as
  // predictive, tradable, or sellable. `predictive: false` on every
  // response, deliberately never omitted.
  // EPA Superfund NPL sites (RAW/FACTUAL hazard layer, public domain; first
  // Location Context Engine hazard layer, data-quality gated). Weekly refresh.
  bootSuperfundPoll();
  // Historical earthquakes M6+ since 1900 (RAW; USGS ComCat, public domain —
  // static compile through the data-quality gate; feeds the time machine.
  // The LIVE quakes layer covers the present separately).
  app.get("/api/data/quakehistory", (_req, res) => {
    res.set("Cache-Control", "public, max-age=86400");
    const d: any = LAZY_TABLES.quakeHistory.get();
    res.json({ kind: "raw", predictive: false, source: d.source,
               attribution: "USGS ANSS ComCat", count: d.count,
               min_year: d.min_year, max_year: d.max_year, quakes: d.quakes });
  });

  // EPA Clean Water Act chronic violators (RAW/FACTUAL; ECHO, public domain —
  // active NPDES facilities >8 of last 12 quarters in noncompliance. The
  // "factories' water quality" hazard layer; data-quality gated, weekly refresh).
  bootWaterViolatorsPoll();
  app.get("/api/data/waterviolators", (_req, res) => {
    const hit = latestWaterViolators();
    if (!hit) {
      return res.json({ kind: "raw", source: "EPA ECHO Clean Water Act compliance (public domain)",
                         predictive: false, warming_up: true, violators: [], error: waterViolatorsLastError() });
    }
    res.set("Cache-Control", "public, max-age=21600");
    res.json({
      kind: "raw", predictive: false,
      source: "EPA ECHO — Clean Water Act compliance records (public domain)",
      attribution: "U.S. EPA ECHO / NPDES",
      note: "Active facilities with more than 8 of the last 12 quarters in Clean Water Act "
        + "noncompliance, as published in EPA's own compliance records. FACTS about permits and "
        + "violations — NOT a water-safety claim about any location (that would require validation). "
        + "Every record passed the data-quality gate; failures are quarantined, see health.",
      time: hit.at,
      health: hit.health,
      violators: hit.violators,
    });
  });

  // Historical nuclear explosions 1945-1998 (RAW/FACTUAL; SIPRI/Johnston
  // archive catalog — static history, the test era ended in 1998). Time-
  // scrubbable on the client (year slider). Compiled through the data-quality
  // gate at build time; 24 unlocated tests (null-island coords) quarantined
  // and counted in the payload, never plotted at (0,0).
  app.get("/api/data/nucleartests", (_req, res) => {
    res.set("Cache-Control", "public, max-age=86400");
    const d: any = LAZY_TABLES.nuclearTests.get();
    res.json({
      kind: "raw", predictive: false,
      source: d.source,
      attribution: "SIPRI / Johnston archive nuclear explosions catalog",
      note: "Factual historical event records (date, country, site, yield, type) as catalogued — "
        + "locations are test sites, not radiation readings; no fallout/risk modeling is shown "
        + "(that would be a labeled model, not data). " + String(d._quarantined?.length || 0)
        + " unlocated tests are quarantined by the data-quality gate rather than plotted at (0,0).",
      count: d.count, quarantined: d._quarantined?.length || 0,
      tests: d.tests,
    });
  });

  // Ambient gamma radiation monitors (RAW; four national networks with clean
  // licenses — BfS Germany, Health Canada, STUK/FMI Finland, EPA RadNet US.
  // Observed station readings as published: no interpolation, no modeling,
  // no safety claims. EPA locations are city-approximate (RadNet publishes
  // city names only) and flagged approx per station; CPM-only stations are
  // served as CPM, never converted to dose. 3h server-side refresh.
  bootAmbientRadiationPoll();
  app.get("/api/data/radiation", (_req, res) => {
    const hit = latestAmbientRadiation();
    if (!hit) {
      return res.json({ kind: "raw", source: "BfS · Health Canada · STUK/FMI · EPA RadNet",
                         predictive: false, warming_up: true, stations: [] });
    }
    res.set("Cache-Control", "public, max-age=1800");
    res.json({
      kind: "raw", predictive: false,
      source: hit.health.source,
      attribution: "BfS (DL-DE-BY-2.0) · Health Canada (OGL-Canada) · STUK/FMI (CC BY 4.0) · EPA RadNet (public domain)",
      note: "Observed ambient gamma dose-rate readings from national monitor networks, displayed "
        + "as published — no interpolation, no modeling, no health claims. Typical natural "
        + "background is roughly 0.05-0.3 µSv/h and varies with geology and altitude. US (RadNet) "
        + "markers sit at city centroids (EPA publishes city names only) and say so; monitors that "
        + "publish only gamma count rates are shown in CPM — count rates are never converted to dose.",
      time: hit.at, networks: hit.networks,
      health: hit.health,
      stations: hit.stations,
    });
  });

  // Nuclear accidents & radiological incidents (RAW/FACTUAL; Wikidata CC0,
  // curated 2026-07-12 through a quality gate — see the datacore file's _doc.
  // Static history; INES levels only where Wikidata carries P2127, never
  // inferred. qid per event links provenance.)
  app.get("/api/data/nukeaccidents", (_req, res) => {
    res.set("Cache-Control", "public, max-age=86400");
    const d: any = datacoreNuclearAccidents;
    res.json({
      kind: "raw", predictive: false,
      source: d.source,
      attribution: "Wikidata (CC0 1.0)",
      note: "Factual records of nuclear accidents and radiological incidents as catalogued in "
        + "Wikidata — event, date, location, and the official INES severity level where one is "
        + "recorded (levels are never inferred; unrated events say so). Locations are event sites; "
        + "no radiation, damage, or risk modeling is shown.",
      count: d.count,
      events: d.events,
    });
  });

  // Nuclear fuel-cycle & production facilities (RAW/FACTUAL; Wikidata CC0,
  // curated — enrichment/reprocessing/waste/test-site/weapons-complex tiers;
  // power plants & reactors excluded, covered by the plant layers.)
  // Military installations — STATIC REFERENCE GEOGRAPHY (human-specced
  // 2026-07-17; seeded pattern, quarterly manual refresh via
  // scripts/military_installations_build.py). Officially published
  // installation locations only; NEVER correlated with the live aircraft/
  // vessel layers (no_cross_ties enforced in the artifact + registry + client).
  app.get("/api/data/military_installations", (_req, res) => {
    res.set("Cache-Control", "public, max-age=86400");
    const d: any = LAZY_TABLES.militaryInstallations.get();
    res.json({
      kind: "raw", predictive: false,
      source: "US DoD open data, OpenStreetMap contributors (ODbL), and cited government publications",
      attribution: d.provenance?.attribution,
      banner: d.provenance?.banner,
      no_cross_ties: true,
      count: d.count,
      installations: d.installations,
      provenance: d.provenance,
    });
  });

  // JODI World oil closing-stock levels (#/data/jodi-oil-stocks) — same
  // overlay pattern (RAW self-reported levels, not a spatial layer; static
  // archive, session-run monthly via scripts/jodi_oil.py, no live poll —
  // see server/jodiOil.ts). GATE 1 (data) PASSED, GATE 2 (signal) KILLED
  // 2026-08-06 — the view surfaces the passed RAW layer only, with the
  // kill status stated verbatim in its own `note` field, never a
  // predictive claim.
  app.get("/api/data/jodi-oil-stocks", (_req, res) => {
    res.set("Cache-Control", "public, max-age=86400");
    res.json(jodiOilStocksView());
  });

  // UN Comtrade USA bilateral goods-trade archive (RAW self-reported
  // levels, not a spatial layer; static archive, session-run via
  // scripts/un_comtrade_ingest.py, no live poll — see server/unComtrade.ts).
  // GATE 1 (data) PASSED 2026-09-07 against FRED/Census reference series;
  // GATE 2 (signal) not attempted — no predictive claim.
  app.get("/api/data/un-comtrade", (_req, res) => {
    res.set("Cache-Control", "public, max-age=86400");
    res.json(unComtradeView());
  });

  // STB EP724 weekly rail carload archive (RAW self-reported levels, not
  // a spatial layer; static archive, session-run via scripts/stb_rail.py,
  // no live poll — see server/railTraffic.ts). GATE 1 (data) PASSED
  // 2026-09-27 against FRED/BTS-AAR reference series; GATE 2 (signal) not
  // attempted — no predictive claim.
  app.get("/api/data/rail-traffic", (_req, res) => {
    res.set("Cache-Control", "public, max-age=86400");
    res.json(railTrafficView());
  });

  // GEM Methane Emitters Tracker (GMET) — dated satellite methane-plume
  // observations, RAW/FACTUAL (CarbonMapper/GHGSat-class detections as
  // catalogued by Global Energy Monitor, CC BY 4.0). STATIC reference
  // dataset (see server/gemMethane.ts) — re-ingested on GEM's ~2x/year
  // release cadence via scripts/gem_ingest.py, not a live poll.
  //
  // Each plume also carries nearestAsset (server/gemMethaneProximity.ts,
  // gate-2(a) of the GEM METHANE-PLUME × EXTRACTION-REGISTRY PROXIMITY
  // hypothesis, research/open_questions.md): the nearest GEM oil/gas-
  // extraction or coal-mine asset within MATCH_RADIUS_KM, or null when
  // nothing catalogued is that close. STILL RAW, NOT A SIGNAL — a
  // geometric proximity fact, not a claimed emissions attribution; gates
  // 2(a)/(b) shipped, 2(c) ran and FAILed (small, single-name-dominated
  // sample — data-availability-limited, not a clean kill), 2(d) is
  // unsourced. See datacore/signal_ladder.json's gem_methane_plume_proximity
  // entry for the full account.
  app.get("/api/data/methane-plumes", (_req, res) => {
    const hit = cachedGemMethaneProximity();
    // a "still loading" answer must not be kept for a day (same in the seven routes like it below)
    res.set("Cache-Control", hit ? "public, max-age=86400" : "no-cache");
    if (!hit) {
      return res.json({ kind: "raw", predictive: false,
                         source: "Global Energy Monitor — Methane Emitters Tracker (GMET)",
                         warming_up: true, count: 0, plumes: [] });
    }
    res.json({
      kind: "raw",
      predictive: false,
      source: "Global Energy Monitor — Methane Emitters Tracker (GMET), satellite plume detections "
        + "from CarbonMapper/GHGSat-class providers as catalogued by GEM",
      attribution: hit.plumeProvenance?.attribution,
      license: hit.plumeProvenance?.license,
      release: hit.plumeProvenance?.release,
      assetSource: "Global Energy Monitor — Oil & Gas Extraction Tracker + Global Coal Mine Tracker, "
        + "CC BY 4.0. nearestAsset is a geometric proximity match within "
        + MATCH_RADIUS_KM + "km, not a confirmed emissions attribution.",
      count: hit.plumes.length,
      matchedCount: hit.matchedCount,
      ambiguousCount: hit.ambiguousCount,
      plumes: hit.plumes,
    });
  });

  // Gate-2(b) of the same hypothesis (research/open_questions.md):
  // repeat-detection count/rate per catalogued GEM asset. Grouped from
  // unambiguous matches only (server/gemMethaneProximity.ts). STILL A
  // DESCRIPTIVE STAT, NOT A SIGNAL — gate 2(c) (a same-universe base
  // rate) and 2(d) (matching operators' own disclosed methane intensity)
  // are unbuilt; this only answers "which assets get flagged repeatedly."
  app.get("/api/data/methane-plumes/asset-stats", (_req, res) => {
    const hit = cachedGemMethaneProximity();
    if (!hit) {
      return res.json({ kind: "raw", predictive: false,
                         source: "Global Energy Monitor — Methane Emitters Tracker (GMET)",
                         warming_up: true, count: 0, assetStats: [] });
    }
    res.set("Cache-Control", "public, max-age=86400"); // a real answer only: a kept "warming" answer would hold the page for a day
    res.json({
      kind: "raw",
      predictive: false,
      source: "Global Energy Monitor — Methane Emitters Tracker (GMET) × Oil & Gas Extraction Tracker / "
        + "Global Coal Mine Tracker, CC BY 4.0",
      note: "Repeat satellite methane-plume detections grouped by nearest catalogued GEM asset (within "
        + MATCH_RADIUS_KM + "km, ambiguous matches excluded). A count/rate of repeat detections is NOT "
        + "an emissions signal on its own — no base rate or disclosed-intensity comparison exists yet "
        + "(gate 2(c)/(d), research/open_questions.md).",
      match_radius_km: MATCH_RADIUS_KM,
      count: hit.assetStats.length,
      assetStats: hit.assetStats,
    });
  });

  // GEM "Coal Mine Boundaries and Methane Sources" catalogued geometry —
  // mine boundary polygons, ventilation/degasification points, and other
  // mapped mine infrastructure, RAW/FACTUAL (server/gemCoalMineFeatures.ts).
  // STATIC reference dataset (same seeded pattern as methane-plumes above):
  // re-ingested on GEM's ~2x/year release cadence via scripts/gem_ingest.py,
  // not a live poll. Closes the wishlist-named "last unclaimed shipped-
  // data-no-map-layer gap" (2026-07-21) at the API-boundary layer — the
  // client map layer itself is a separate follow-up (same earthquakes/
  // buoys/GMET-plumes precedent).
  app.get("/api/data/coal-mine-features", (_req, res) => {
    const hit = cachedGemCoalMineFeatures();
    res.set("Cache-Control", hit ? "public, max-age=86400" : "no-cache");
    if (!hit) {
      return res.json({ kind: "raw", predictive: false,
                         source: "Global Energy Monitor — Coal Mine Boundaries and Methane Sources",
                         warming_up: true, count: 0, features: [] });
    }
    res.json({
      kind: "raw",
      predictive: false,
      source: "Global Energy Monitor — Coal Mine Boundaries and Methane Sources",
      attribution: "Global Energy Monitor",
      license: "CC BY 4.0",
      release: hit.buildVersion,
      note: "Mine boundary polygons, ventilation/degasification points, and other catalogued mine "
        + "infrastructure as researched and mapped by GEM. Locations/geometry as catalogued; no "
        + "activity, output, or emissions claims.",
      count: hit.features.length,
      features: hit.features,
    });
  });

  // GEM "Global Coal Terminals Tracker" — 521 port coal-handling
  // terminals worldwide, RAW/FACTUAL (server/gemCoalTerminals.ts). STATIC
  // reference dataset, same seeded pattern as coal-mine-features above:
  // re-ingested on GEM's ~2x/year release cadence via scripts/
  // gem_ingest.py, not a live poll. Closes the shipped-data-no-map-layer
  // gap for this GEM artifact (global_energy_monitor's own ladder note
  // named gas_pipelines/gas_finance as the still-unrouted half — this is
  // a separate, previously-unrouted registry it did not name).
  app.get("/api/data/coal-terminals", (_req, res) => {
    const hit = cachedGemCoalTerminals();
    res.set("Cache-Control", hit ? "public, max-age=86400" : "no-cache");
    if (!hit) {
      return res.json({ kind: "raw", predictive: false,
                         source: "Global Energy Monitor — Global Coal Terminals Tracker",
                         warming_up: true, count: 0, terminals: [] });
    }
    res.json({
      kind: "raw",
      predictive: false,
      source: "Global Energy Monitor — Global Coal Terminals Tracker",
      attribution: hit.attribution,
      license: hit.license,
      release: hit.release,
      note: "Port coal-handling terminals as catalogued by GEM: lifecycle status, terminal type "
        + "(imports/exports/domestic, or a mixed combination), product type, and stated capacity. "
        + "Locations/status as catalogued; no throughput, activity, or output claims.",
      count: hit.terminals.length,
      terminals: hit.terminals,
    });
  });

  // GEM "Global Iron Ore Mines Tracker" — 949 iron ore mines worldwide,
  // RAW/FACTUAL (server/gemIronOreMines.ts). STATIC reference dataset,
  // same seeded pattern as coal-terminals/coal-mine-features above:
  // re-ingested on GEM's ~2x/year release cadence via scripts/
  // gem_ingest.py, not a live poll. Closes one of the 3 "cheapest"
  // unrouted GEM-suite gaps the 2026-09-22 coal_terminals PRODUCT
  // session's own backlog survey named (chemicals/iron_steel_plants/
  // iron_ore_mines — research/open_questions.md's dated GEM-suite entry).
  app.get("/api/data/iron-ore-mines", (_req, res) => {
    const hit = cachedGemIronOreMines();
    res.set("Cache-Control", hit ? "public, max-age=86400" : "no-cache");
    if (!hit) {
      return res.json({ kind: "raw", predictive: false,
                         source: "Global Energy Monitor — Global Iron Ore Mines Tracker",
                         warming_up: true, count: 0, mines: [] });
    }
    res.json({
      kind: "raw",
      predictive: false,
      source: "Global Energy Monitor — Global Iron Ore Mines Tracker",
      attribution: hit.attribution,
      license: hit.license,
      release: hit.release,
      note: "Iron ore mines as catalogued by GEM: lifecycle operating status, and stated production "
        + "(2022-2024), design capacity, and reserve/resource tonnage. Locations/status/tonnage as "
        + "catalogued; no forecast, valuation, or trading signal.",
      count: hit.mines.length,
      mines: hit.mines,
    });
  });

  // GEM "Global Iron and Steel Tracker" — 1,293 iron and steel plants
  // worldwide, RAW/FACTUAL (server/gemIronSteelPlants.ts). STATIC
  // reference dataset, same seeded pattern as coal-terminals/iron-ore-
  // mines above: re-ingested on GEM's ~2x/year release cadence via
  // scripts/gem_ingest.py, not a live poll. Closes the second of the 3
  // "cheapest" unrouted GEM-suite gaps the 2026-09-22 coal_terminals
  // PRODUCT session's own backlog survey named (chemicals/
  // iron_steel_plants/iron_ore_mines).
  app.get("/api/data/iron-steel-plants", (_req, res) => {
    const hit = cachedGemIronSteelPlants();
    res.set("Cache-Control", hit ? "public, max-age=86400" : "no-cache");
    if (!hit) {
      return res.json({ kind: "raw", predictive: false,
                         source: "Global Energy Monitor — Global Iron and Steel Tracker",
                         warming_up: true, count: 0, plants: [] });
    }
    res.json({
      kind: "raw",
      predictive: false,
      source: "Global Energy Monitor — Global Iron and Steel Tracker",
      attribution: hit.attribution,
      license: hit.license,
      release: hit.release,
      note: "Iron and steel plants as catalogued by GEM: primary production technology (blast "
        + "furnace/basic oxygen, direct-reduced-iron, electric-arc, or induction furnace, as "
        + "stated), product category, and lifecycle dates. Each plant's `units` array carries "
        + "its individual furnaces (from GEM's companion steel-unit-level release, joined by "
        + "plant id): furnace type (EAF/BOF/induction/open-hearth), lifecycle status, current "
        + "capacity (ttpa), and dates — 1,210 of 1,293 plants carry at least one joined unit, "
        + "3,554 units total. Locations/technology as catalogued; no forecast, valuation, or "
        + "trading signal.",
      count: hit.plants.length,
      plants: hit.plants,
    });
  });

  // GEM "Global Chemicals Inventory" — 868 chemical plants worldwide,
  // RAW/FACTUAL (server/gemChemicals.ts). STATIC reference dataset, same
  // seeded pattern as coal-terminals/iron-ore-mines/iron-steel-plants
  // above: re-ingested on GEM's ~2x/year release cadence via scripts/
  // gem_ingest.py, not a live poll. Closes the last of the 3 "cheapest"
  // unrouted GEM-suite gaps the 2026-09-22 coal_terminals PRODUCT
  // session's own backlog survey named (chemicals/iron_steel_plants/
  // iron_ore_mines — research/open_questions.md's dated GEM-suite entry).
  app.get("/api/data/chemicals", (_req, res) => {
    const hit = cachedGemChemicals();
    res.set("Cache-Control", hit ? "public, max-age=86400" : "no-cache");
    if (!hit) {
      return res.json({ kind: "raw", predictive: false,
                         source: "Global Energy Monitor — Global Chemicals Inventory",
                         warming_up: true, count: 0, plants: [] });
    }
    res.json({
      kind: "raw",
      predictive: false,
      source: "Global Energy Monitor — Global Chemicals Inventory",
      attribution: hit.attribution,
      license: hit.license,
      release: hit.release,
      note: "Chemical plants as catalogued by GEM: catalogued primary/secondary products and "
        + "primary feedstock family (coal / natural gas / petroleum-liquid / NGL / low-carbon / "
        + "other, as stated). Locations/feedstock as catalogued; no output, valuation, or trading "
        + "signal.",
      count: hit.plants.length,
      plants: hit.plants,
    });
  });

  // GEM "Production-Consumption of Met Coal & Iron Ore by Steel Industry" —
  // the Iron & Steel Tracker's companion COUNTRY-LEVEL balance sheet
  // (server/gemSteelRawMaterials.ts), RAW/FACTUAL. Closes the "choropleth
  // candidate" half of the 2-item GEM-suite backlog research/
  // open_questions.md's 2026-09-24 entry left open (the other half,
  // oil_ngl_pipelines/gas_pipelines, needs geocoding this release doesn't
  // provide — a separate, harder pick). Genuinely different shape from
  // every point-layer GEM registry shipped so far: no per-row coordinates,
  // joined by country name onto the already-vendored Natural Earth 1:110m
  // admin0 boundaries instead (see gemSteelRawMaterials.ts's header for the
  // full name-join account). STATIC reference dataset, same ~2x/year
  // re-ingest cadence as the rest of the GEM family.
  app.get("/api/data/steel-raw-materials", (_req, res) => {
    const hit = cachedGemSteelRawMaterials();
    const geo = cachedSteelRawMaterialsGeoJSON();
    res.set("Cache-Control", hit && geo ? "public, max-age=86400" : "no-cache");
    if (!hit || !geo) {
      return res.json({ kind: "raw", predictive: false,
                         source: "Global Energy Monitor — Production-Consumption of Met Coal & Iron Ore by Steel Industry",
                         warming_up: true, count: 0, balances: [], geojson: null });
    }
    res.json({
      kind: "raw",
      predictive: false,
      source: "Global Energy Monitor — Production-Consumption of Met Coal & Iron Ore by Steel Industry",
      attribution: hit.attribution,
      license: hit.license,
      release: hit.release,
      note: "National met-coal/iron-ore mining and pig-iron/DRI production-consumption balance, as "
        + "catalogued by GEM, one row per country. A country-level ACCOUNTING STATISTIC, not a "
        + "forecast, valuation, or trading signal. Choropleth-filled by iron ore mined (ttpa); every "
        + "other catalogued figure (met coal mined/consumed, iron ore consumed by pig-iron vs. DRI "
        + "route, pig iron and DRI produced) is in the per-country detail. Countries with no polygon "
        + "at this boundary resolution (mostly micro-states/territories) still appear in `balances` "
        + "but not on the map fill; countries with a polygon but no GEM record render as 'no data', "
        + "never a false zero — a reported 0 (most countries mine no iron ore) is GEM's own figure.",
      count: hit.balances.length,
      balances: hit.balances,
      geojson: geo.geo,
      matched_countries: geo.matched,
      unmatched_countries: geo.unmatched,
    });
  });

  // GEM "Global LNG Carrier Tracker" — 1,143 LNG carriers worldwide,
  // AGGREGATED BY SHIPBUILDING YARD (server/gemLngCarriers.ts), RAW/
  // FACTUAL. STATIC reference dataset, same seeded pattern as coal-
  // terminals/iron-ore-mines/iron-steel-plants/chemicals above: re-ingested
  // on GEM's ~2x/year release cadence via scripts/gem_ingest.py, not a
  // live poll. HONESTY NOTE (the exact gap the 2026-09-22 GEM-suite backlog
  // survey flagged, research/open_questions.md): this release's only
  // per-carrier coordinate is where the ship was BUILT, not its current
  // position — a per-carrier point layer would misread as a vessel
  // tracker. This route instead serves one point per shipyard (32 total),
  // each carrying its built-there carrier counts by lifecycle status and
  // summed nameplate capacity — see gemLngCarriers.ts's own module comment
  // for the full live-verified reasoning (32 distinct yard coordinates
  // across 1,125 located carriers, one shipbuilder per coordinate).
  app.get("/api/data/lng-shipyards", (_req, res) => {
    const hit = cachedGemLngShipyards();
    res.set("Cache-Control", hit ? "public, max-age=86400" : "no-cache");
    if (!hit) {
      return res.json({ kind: "raw", predictive: false,
                         source: "Global Energy Monitor — Global LNG Carrier Tracker (by shipyard)",
                         warming_up: true, count: 0, shipyards: [] });
    }
    res.json({
      kind: "raw",
      predictive: false,
      source: "Global Energy Monitor — Global LNG Carrier Tracker (by shipyard)",
      attribution: hit.attribution,
      license: hit.license,
      release: hit.release,
      note: "LNG carrier SHIPBUILDING YARDS, not vessel positions — each point is where GEM's "
        + "tracked carriers were physically built, not where any vessel is today. Carrier counts "
        + "by lifecycle status (active / on order / proposed) and summed nameplate capacity as "
        + "catalogued; no output, valuation, or trading signal.",
      count: hit.shipyards.length,
      totalCarriers: hit.totalCarriers,
      shipyards: hit.shipyards,
    });
  });

  app.get("/api/data/nukefacilities", (_req, res) => {
    res.set("Cache-Control", "public, max-age=86400");
    const d: any = datacoreNuclearFacilities;
    res.json({
      kind: "raw", predictive: false,
      source: d.source,
      attribution: "Wikidata (CC0 1.0)",
      note: "Nuclear fuel-cycle and production facilities as catalogued in Wikidata — uranium "
        + "enrichment, reprocessing, waste repositories, test-site facilities and weapons-complex "
        + "sites. Power plants and reactors are excluded here (see the power-plant layers). "
        + "Locations as catalogued; no activity, output, or risk claims.",
      count: d.count,
      facilities: d.facilities,
    });
  });

  app.get("/api/data/superfund", (_req, res) => {
    const hit = latestSuperfund();
    if (!hit) {
      return res.json({ kind: "raw", source: "EPA Superfund NPL (SEMS), public domain",
                         predictive: false, warming_up: true, sites: [] });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "EPA Superfund National Priorities List (NPL) — SEMS, U.S. EPA (public domain)",
      attribution: "U.S. EPA Superfund (SEMS/NPL)",
      predictive: false,
      note: "Locations, status, and Hazard Ranking System (HRS) scores as published by EPA — "
        + "factual site records, NOT a risk claim about any specific property (that would be a "
        + "SIGNAL requiring validation). Every site passed the data-quality gate (valid coordinates, "
        + "name, known NPL status, HRS score 0–100); failures are quarantined, see health.",
      time: hit.at,
      health: hit.health,
      sites: hit.sites,
    });
  });

  // EPA UCMR 5 PFAS drinking-water detections (RAW/FACTUAL hazard layer,
  // public domain; Location Context Engine — research/location_context_engine.md.
  // Static artifact (server/pfas.ts + scripts/pfas_ucmr5.py); no boot poll —
  // EPA republishes the source file every few months, not on a live cadence.
  app.get("/api/data/pfas", (_req, res) => {
    const hit = latestPfas();
    res.set("Cache-Control", "public, max-age=86400");
    res.json({
      kind: "raw",
      source: hit.meta.source,
      attribution: hit.meta.attribution,
      predictive: false,
      note: "Detected PFAS concentrations at public water systems as published in EPA's UCMR 5 "
        + "national occurrence data, joined to EPA's own service-area boundary centroids for a "
        + "location (an approximation — see geocode_source). " + hit.meta.caveat,
      geocode_source: hit.meta.geocode_source,
      built_at: hit.meta.built_at,
      source_last_modified: hit.meta.source_last_modified,
      totals: hit.meta.totals,
      health: hit.health,
      systems: hit.systems,
    });
  });

  // NCI State Cancer Profiles county-level cancer incidence + mortality
  // (RAW/FACTUAL hazard layer, public domain; Location Context Engine —
  // research/location_context_engine.md hazard layer #5, the last one
  // queued on that file's list). Static artifact (server/cdcCancer.ts +
  // scripts/cdc_cancer_rates.py), no boot poll — NCI republishes on a
  // multi-year cadence. Response is a ready-to-render GeoJSON
  // FeatureCollection (one Feature per US county, geometry from Census
  // TIGER cartographic boundaries) — every feature carries has_data so an
  // NCI-uncovered county (Puerto Rico, a handful of boundary edge cases)
  // renders honestly instead of vanishing. COUNTY-LEVEL AGGREGATE ONLY —
  // see meta.caveat; never a per-address/point claim.
  app.get("/api/data/cancer-rates", (_req, res) => {
    const hit = latestCancerRates();
    res.set("Cache-Control", "public, max-age=86400");
    res.json({
      kind: "raw",
      source: hit.meta.source,
      attribution: hit.meta.attribution,
      predictive: false,
      caveat: hit.meta.caveat,
      built_at: hit.meta.built_at,
      gate1: hit.meta.gate1,
      county_count: hit.meta.county_count,
      health: hit.health,
      geojson: hit.geo,
    });
  });

  bootGridStressPoll();
  app.get("/api/data/grid-stress", (_req, res) => {
    if (!gridStressEnabled()) {
      return res.json({ kind: "descriptive", enabled: false, predictive: false,
                         reason: "EIA_API_KEY not set (free signup — see wishlist)", reading: null });
    }
    const hit = latestGridStress();
    if (!hit) {
      return res.json({ kind: "descriptive", source: "VoltradeAI derived composite (EIA-930 ERCOT + NOAA CPC)",
                         predictive: false, warming_up: true, reading: null });
    }
    res.set("Cache-Control", "public, max-age=1800");
    const regions = (hit.regions || []).map((r) => ({ ...r, label: REGION_LABEL[r.respondent] || r.respondent }));
    res.json({
      kind: "descriptive",
      source: "VoltradeAI derived (EIA-930 hourly demand/forecast for all major US balancing "
        + "authorities + region aggregates; NOAA CPC TX degree days for the ERCOT weather ingredient)",
      attribution: "EIA-930 Hourly Electric Grid Monitor; NOAA Climate Prediction Center",
      predictive: false,
      validation_status: "GATE 2 NOT PASSED (2026-07-07) — two outcome designs (forecast-exceedance, "
        + "pooled-peak) were voided on their own pre-stated spot-validation rules before any PASS/FAIL "
        + "lift comparison was trusted; see research/experiments.md and datacore/gridvision/gate2_result.json",
      note: "Descriptive-only reading for every US region: same-month demand percentile per balancing "
        + "authority/region aggregate (ERCOT additionally carries a NOAA weather-extremity ingredient — the "
        + "only region with a per-region degree-day join today). Day-ahead forecast strain is WITHHELD for "
        + "every region (each reading's strain_withheld says why: the archive keeps the first forecast "
        + "received, a partial sum for aggregates). The composite is a plain EQUAL-WEIGHTED mean of the "
        + "available validated ingredients (composite_ingredients), deliberately NOT the voided gate-2 "
        + "fitted weights, and needs two of them (composite_note says what is missing). Percentiles are "
        + "withheld (null) — shown as 'n/a — not enough history yet' — rather than guessed when fewer than "
        + "5 same-calendar-month peer days exist.",
      time: hit.at,
      history_depth_days: hit.history_depth_days,
      reading: hit.reading,   // ERCO, backward-compatible
      regions,                // all regions incl. ERCO (national overview)
    });
  });

  // OCC daily options volume by trade origin (RAW — DATACORE MAXIMUS
  // census #1, keyless, ARCHIVE-NOW: rolling 2-year source window).
  // Serves the poller's cached top-underlyings only (event-loop rule).
  bootOccPoll();
  app.get("/api/data/occ-volume", (_req, res) => {
    const hit = latestOcc();
    if (!hit) {
      return res.json({ kind: "raw", source: "OCC daily volume", warming_up: true, count: 0, top: [] });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "The Options Clearing Corporation (OCC) daily cleared volume",
      attribution: "The Options Clearing Corporation (OCC) daily volume",
      time: hit.at,
      report_date: hit.report_date,
      underlyings: hit.underlyings,
      count: hit.top.length,
      note: "top underlyings by cleared volume with customer/market-maker put-call splits (qty counts each clearing side; totals halved); source keeps only a rolling 2-year window — this archive is the durable copy; origin-split signals stay gate-locked until ladder validation",
      top: hit.top,
    });
  });

  // DTCC SBSDR equity total-return-swap dissemination (RAW — DATA CENSUS
  // #11, keyless, cumulative-from-2019, US-underlier-only volume-budget
  // scope). Status/count surface plus a bounded "largest notionals this
  // cycle" table (topRows, capped in dtccSwaps.ts — see its MEMORY LAW
  // comment) feeding the /data/dtcc-swaps client view shipped alongside
  // this route change.
  // [REPAIR] 2026-11-06: the pipeline's DTCC-IDS-* and DTCC-ARCHIVE-ERROR lines
  // went only to console.error (Railway logs no session can read): the sink was
  // never wired. Same audit_log row the fold hooks below write.
  setDtccIdsAuditSink((type, message) => {
    try {
      db.prepare("INSERT INTO audit_log (time, type, message) VALUES (?, ?, ?)").run(
        new Date().toISOString(), type, message.slice(0, 500)
      );
    } catch (e: unknown) {
      console.error("[datacore] dtccswaps audit row:", (e as Error)?.message || e);
    }
  });
  bootDtccSwapsPoll();
  app.get("/api/data/dtcc-swaps", (_req, res) => {
    const hit = latestDtcc();
    if (!hit) {
      return res.json({ kind: "raw", source: "DTCC SBSDR equity swaps", warming_up: true, top_rows: [] });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "DTCC Security-Based Swap Data Repository (SBSDR)",
      attribution: "DTCC SBSDR real-time public dissemination (SEC Reg SBSR)",
      time: hit.at,
      file_date: hit.fileDate,
      source_date: hit.sourceDate,
      us_underlier_rows_today: hit.usRows,
      new_rows_archived: hit.newRows,
      total_archived: hit.totalArchived,
      source_days: dtccSourceDaysSummary(),
      cap_marks: dtccCapMarksSummary(),
      notional_cap_usd: DTCC_NOTIONAL_CAP_USD,
      notional_mix: hit.notionalMix,
      top_rows: hit.topRows.map((r) => ({
        dissemination_id: r.disseminationId,
        action_type: r.actionType,
        event_timestamp: r.eventTimestamp,
        effective_date: r.effectiveDate,
        notional_amount: r.notionalAmountLeg1,
        notional_capped: r.notionalCappedLeg1 === true,
        notional_currency: r.notionalCurrencyLeg1,
        underlier_id: r.underlierId,
        underlier_id_source: r.underlierIdSource,
        underlier_name: r.underlierName,
      })),
      note: "equity total-return-swap dissemination events on US-CUSIP/ISIN underliers only (volume-budget scope decision, 2026-08-22); a notional at or above the source's dissemination cap is written by the source as 250,000,000+ (notional_capped true, notional_amount its floor); events archived before 2026-11-27 hold null for such a value: cap_marks counts the vendor days whose marked events have been read again and recorded by Dissemination Identifier, the days still owed, and the days that left the vendor's two-year window before the mark was read (on those a null is a blank or a capped value and the archive cannot say which); a field the source left blank is null, never a fabricated 0; top_rows ranks DOLLARS only: capped USD rows first, then USD rows by amount; rows in another currency are not ranked (no exchange rate is applied) and unmarked USD values above the cap are reporters' placeholders, both left out and counted in notional_mix; top_rows is drawn from the SOURCE file's most recent published day, not a running archive-wide ranking; positioning-clustering signal stays gate-2-locked: its test is pre-registered (2026-11-25, over the two years of dated files the source still serves) and has not been run",
    });
  });

  // Cboe VIX term structure (RAW — build-first pipeline, scheduled-routine
  // session 2026-08-07; census's original "cboe_daily_stats" target turned
  // out frozen/oversized, this is the live keyless replacement). Serves
  // the poller's cached latest day + a 30-day recent window.
  bootCboeVixPoll();
  // Edge P1 internal stream — no route, status via diag probe "squeeze_gex".
  // [REPAIR] 2026-11-06: SqueezeMetrics' file is read in memory, never stored;
  // the boot deletes the old squeeze_gex archive once and says so here.
  bootSqueezeGexPoll({
    audit: (type, message) => {
      try {
        db.prepare("INSERT INTO audit_log (time, type, message) VALUES (?, ?, ?)").run(
          new Date().toISOString(), type, message.slice(0, 500)
        );
      } catch (e: unknown) {
        console.error("[datacore] squeeze_gex audit row:", (e as Error)?.message || e);
      }
    },
  });
  app.get("/api/data/vix-term-structure", (_req, res) => {
    const hit = latestCboeVix();
    if (!hit) {
      return res.json({ kind: "raw", source: "Cboe volatility indices", warming_up: true, latest: null, recent: [] });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "Cboe Global Markets — VIX1D/VIX9D/VIX/VIX3M/VIX6M/VVIX daily close",
      attribution: "Cboe Global Markets volatility indices",
      time: hit.at,
      latest: hit.latest,
      recent: hit.recent,
      note: "term-structure levels and two derived ratios (vix/vix3m, vix9d/vix) shown as reference data; any predictive/regime claim stays gate-locked until ladder SIGNAL-layer validation — not wired into any trading decision today",
    });
  });

  // USDA NASS crop conditions (RAW — DATACORE MAXIMUS Phase 0b,
  // key-gated on NASS_API_KEY). Serves the poller's cached newest
  // week only (event-loop rule).
  bootCropConditionsPoll();
  app.get("/api/data/crop-conditions", (_req, res) => {
    if (!cropConditionsEnabled()) {
      return res.json({ kind: "raw", enabled: false, reason: "NASS_API_KEY not set (free signup — see wishlist)", count: 0, rows: [] });
    }
    const hit = latestConditions();
    if (!hit) {
      return res.json({ kind: "raw", source: "USDA NASS QuickStats", warming_up: true, count: 0, rows: [] });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "USDA NASS QuickStats — weekly crop condition ratings (US government data)",
      attribution: "USDA National Agricultural Statistics Service (QuickStats)",
      time: hit.at,
      latest_week: hit.latest_week,
      count: hit.rows.length,
      note: "national weekly CONDITION ratings for corn + soybeans (5 classes via short_desc, Monday releases in season); condition-delta signals stay gate-locked until ladder validation",
      rows: hit.rows,
    });
  });

  // USDA NASS crop conditions accumulated HISTORY (RAW — multi-week
  // companion to /api/data/crop-conditions above, which mirrors only the
  // latest poll cache). Same full-archive-scan shape as /api/data/
  // github-activity/history: conditionsUrl requests the WHOLE current year
  // on every call, so a given week's row can land in any day's file, not
  // a day window. No commodity param: both commodities pivoted to
  // {class: pct} per week — the shape a condition-DELTA gate-2 test needs
  // directly. ?commodity=CORN|SOYBEANS: that commodity's own raw weekly
  // rows (all 5 classes), read from lookupCropConditionHistory.
  app.get("/api/data/crop-conditions/history", (req, res) => {
    if (!cropConditionsEnabled()) {
      return res.json({ kind: "raw", enabled: false, reason: "NASS_API_KEY not set (free signup — see wishlist)", count: 0, rows: [] });
    }
    const weeks = Math.min(104, Math.max(1, parseInt(String(req.query.weeks || "52"), 10) || 52));
    const commodity = typeof req.query.commodity === "string" ? req.query.commodity.trim().toUpperCase() : "";
    try {
      if (commodity) {
        const rows = lookupCropConditionHistory(commodity, weeks);
        return res.json({
          kind: "raw",
          source: "USDA NASS QuickStats — weekly crop condition ratings (US government data)",
          commodity,
          weeks,
          count: rows.length,
          note: rows.length ? undefined : "no archived weeks for this commodity in the requested window yet",
          rows,
        });
      }
      res.json({
        kind: "raw",
        source: "USDA NASS QuickStats — weekly crop condition ratings (US government data)",
        weeks,
        trend: readConditionsAggregateHistory(weeks),
        note: "national weekly CONDITION ratings pivoted to {class: pct} per week for corn + soybeans; condition-delta signals stay gate-locked until ladder validation — pass ?commodity=CORN|SOYBEANS for that commodity's own raw weekly rows",
      });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message || "history read failed" });
    }
  });

  // NRC daily Power Reactor Status Reports (RAW — EDGE DOCTRINE axis (a),
  // keyless, no signup). Serves the poller's cached newest day only
  // (event-loop rule). GATE 1 (DATA) PASSED 2026-08-04 — see
  // scripts/nrc_gate1_registry_match.ts and datacore/manifests/
  // nrcreactorstatus.json; the outage-adjacent SIGNAL hypothesis stays
  // gate-2-locked (research/open_questions.md POWER-PLANT SIGNAL
  // HYPOTHESES).
  bootReactorStatusPoll();
  app.get("/api/data/nrc-reactor-status", (_req, res) => {
    const hit = latestReactorStatus();
    if (!hit) {
      return res.json({ kind: "raw", source: "U.S. NRC Power Reactor Status Reports", warming_up: true, count: 0, rows: [] });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "U.S. NRC Power Reactor Status Reports (public domain, US government data)",
      attribution: "U.S. Nuclear Regulatory Commission (NRC)",
      time: hit.at,
      date: hit.date,
      count: hit.rows.length,
      note: "daily percent-of-rated-thermal-power per operating unit (NRC unit granularity, not plant); outage-adjacent signals stay gate-locked until ladder validation",
      rows: hit.rows,
      // per-plant view (joined onto the WRI/HIFLD registry's lat/lon for
      // the /data map layer) — units grouped under their plant, status is
      // a DATA-DRIVEN bucket off today's mean reported power, not fuel
      // type or a predictive claim.
      plantCount: hit.plants.length,
      plants: hit.plants,
    });
  });

  // NHTSA complaints watchlist (RAW — BUILD ORDER 6 #4, keyless,
  // curated-seed pattern). Serves the sweep's cached per-vehicle
  // stats only (event-loop rule).
  bootComplaintsPoll();
  app.get("/api/data/vehicle-complaints", (_req, res) => {
    const hit = latestComplaintStats();
    if (!hit) {
      return res.json({ kind: "raw", source: "NHTSA Office of Defects Investigation", warming_up: true });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "NHTSA ODI complaints API (US government data)",
      attribution: "NHTSA Office of Defects Investigation",
      time: hit.at,
      count: hit.stats.length,
      note: "per-vehicle complaint stats over a CURATED ticker-mapped watchlist (not the full vehicle universe); complaint-velocity signals stay gate-locked until ladder validation",
      vehicles: hit.stats,
    });
  });

  // Wikipedia pageviews attention proxy (RAW — BUILD ORDER 5 #3, the
  // pytrends replacement). Curated 23-ticker seed, raw daily views only.
  // GATE 1 (DATA) passed 2026-08-18; GATE 2 (SIGNAL, volume channel)
  // passed 2026-09-04 (datacore/signal_ladder.json) — this endpoint stays
  // intentionally RAW-only regardless (RAW OVERLAYS vs SIGNALS rule): the
  // interpreted spike/z-score signal now lives at the dedicated gated
  // endpoint below, /api/data/wiki-attention-signal (server/
  // wikiAttentionSignal.ts), not here.
  bootAttentionPoll();
  app.get("/api/data/attention", (_req, res) => {
    const hit = latestAttention();
    if (!hit) {
      // last_cycle makes a never-filling cache diagnosable from prod
      // without log access (R7: warming persisted across clean deploys)
      return res.json({ kind: "raw", source: "Wikimedia pageviews API", warming_up: true,
                        last_cycle: lastAttentionCycle() });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "Wikimedia pageviews API (en.wikipedia, all-access, agent=user)",
      attribution: "Wikimedia pageviews API",
      time: hit.at,
      date: hit.day.date,
      seed_size: Object.keys(WIKI_ARTICLES).length,
      count: hit.day.tickers.length,
      note: "RAW daily user pageviews for a curated ticker->article seed (stated size above); ladder gate 1+2 (volume channel) have passed for this root, but this endpoint deliberately stays RAW-only — see /api/data/wiki-attention-signal for the interpreted signal",
      tickers: hit.day.tickers,
    });
  });

  // Wikipedia attention history (#/data/attention full view). Two modes,
  // same shape as short-volume/history: (1) no ticker — the market-wide
  // trend (seed-total views per archived day, bounded read straight off
  // the day archive — no separate persisted log needed at this seed size);
  // (2) ?ticker=X — that ticker's own pageview series from the archive.
  app.get("/api/data/attention/history", (req, res) => {
    const days = Math.min(90, Math.max(1, parseInt(String(req.query.days || "30"), 10) || 30));
    const ticker = typeof req.query.ticker === "string" ? req.query.ticker.trim() : "";
    try {
      if (ticker) {
        const series = lookupTickerHistory(ticker, days, undefined);
        return res.json({
          kind: "raw",
          source: "Wikimedia pageviews API (en.wikipedia, all-access, agent=user)",
          ticker: ticker.toUpperCase(),
          article: WIKI_ARTICLES[ticker.toUpperCase()] ?? null,
          days,
          count: series.length,
          note: series.length ? undefined
            : (WIKI_ARTICLES[ticker.toUpperCase()]
                ? "no rows for this ticker in the archived window yet"
                : "ticker not in the curated seed (research/open_questions.md BUILD ORDER 5 #3)"),
          series,
        });
      }
      res.json({
        kind: "raw",
        source: "Wikimedia pageviews API (en.wikipedia, all-access, agent=user)",
        days,
        today: latestAttention()?.day ?? null,
        trend: readAggregateHistory(days, undefined),
        note: "seed-total daily pageviews across the curated ticker->article panel (null on a day when a ticker is missing); pass ?ticker=TICKER for that ticker's own series",
      });
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "history read failed" });
    }
  });

  // WIKIMEDIA ATTENTION SIGNAL — the second root to reach the "gated-SIGNAL
  // /data surface" milestone gnss-integrity-signal established first
  // (datacore/signal_ladder.json's wikimedia_pageviews_attention entry:
  // GATE 2 (SIGNAL) PASS 2026-09-04 for the volume channel, small/mid-cap
  // group, net of a same-day-or-prior-day SEC 8-K news-free control).
  // Public, no diag token: reads this repo's own small local pageviews
  // archive (server/wikiAttention.ts) directly per request — unlike gnss's
  // multi-day AIS scan, this is cheap enough (~23 tickers x <=91 rows) that
  // no eager-poller cache is needed, same as /api/data/attention/history
  // above.
  app.get("/api/data/wiki-attention-signal", (_req, res) => {
    try {
      res.set("Cache-Control", "public, max-age=300");
      res.json(computeWikiAttentionSignal());
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message || "signal computation failed" });
    }
  });

  // FAA national airspace status (RAW — BUILD ORDER 5 #4, keyless).
  // Ground stops / GDPs / delays / closures; an empty list is a real
  // state (clear NAS), not an error.
  bootFaaPoll();
  // the pipeline-health history's hourly sample: one /api/health request over
  // loopback (server/pipelineHealthSampler.ts; ph-1, 2026-12-10). The bot's
  // handler writes the line; VOLTRADE_HEALTH_SAMPLER=0 turns this off.
  bootHealthSampler(httpServer);
  // the freshness row judges the change-written faastatus archive on this poller's heartbeat ([RULE-REVIEW] 2026-12-09)
  setHeartbeatSource("faastatus", () => faaPollHeartbeat());
  app.get("/api/data/airport-status", (_req, res) => {
    const hit = latestFaaStatus();
    if (!hit) {
      return res.json({ kind: "raw", source: "FAA National Airspace System Status", warming_up: true });
    }
    res.set("Cache-Control", "public, max-age=300");
    res.json({
      kind: "raw",
      source: "FAA National Airspace System Status (public domain)",
      attribution: "FAA National Airspace System Status",
      time: hit.at,
      update_time: hit.update_time,
      count: hit.events.length,
      note: "rolling snapshot (15-min poll); durations as published (human-readable); an empty events list means a clear NAS, not missing data",
      events: hit.events,
    });
  });

  // CBP land-border wait times (RAW — BUILD ORDER 5 #5, keyless).
  // Status strings are localized by CBP's serving region and passed
  // through verbatim; numeric fields are locale-independent.
  bootBorderWaitPoll();
  app.get("/api/data/border-waits", (_req, res) => {
    const hit = latestBorderWaits();
    if (!hit) {
      return res.json({ kind: "raw", source: "CBP Border Wait Times", warming_up: true });
    }
    res.set("Cache-Control", "public, max-age=900");
    res.json({
      kind: "raw",
      source: "CBP Border Wait Times (public domain)",
      attribution: "CBP Border Wait Times",
      time: hit.at,
      count: hit.obs.length,
      note: "hourly snapshot flattened per lane class (commercial standard/FAST + passenger standard); status strings as published (localized by CBP's serving region) — join on port_number; null delay = not published, never zero",
      waits: hit.obs,
    });
  });

  // FMCSA Out-of-Service orders (RAW — EDGE DOCTRINE #1, keyless,
  // probed live 2026-09-28). Small-carrier enforcement-action log;
  // no predictive claim, no ladder gating (RAW OVERLAYS vs SIGNALS).
  bootOosPoll();
  app.get("/api/data/fmcsa-oos", (_req, res) => {
    const hit = latestOosOrders();
    if (!hit) {
      return res.json({ kind: "raw", source: "FMCSA Out-of-Service Orders", warming_up: true });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "FMCSA Out-of-Service Orders (data.transportation.gov, public domain)",
      attribution: "FMCSA Out-of-Service Orders",
      time: hit.at,
      from_saved: hit.fromSaved || undefined,
      count: hit.obs.length,
      note: "trailing-45-day window of motor-carrier out-of-service orders, polled every 6h; status ACTIVE/INACTIVE/PENDING and rescind_date as published — an order whose rescind_date is added after it ages out of the window will not be re-observed (known v1 limitation)",
      orders: hit.obs,
    });
  });

  // US Drought Monitor weekly severity (RAW — BUILD ORDER 2 #5):
  // CONUS + ag-belt states, cumulative D0-D4 + published DSCI.
  // Attribution required by the source and carried in every payload.
  bootDroughtPoll();
  app.get("/api/data/drought", (_req, res) => {
    const hit = latestDrought();
    if (!hit) {
      return res.json({ kind: "raw", source: "U.S. Drought Monitor", warming_up: true, count: 0, drought: [] });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "U.S. Drought Monitor data services — free with credit",
      attribution: "U.S. Drought Monitor (NDMC/USDA/NOAA)",
      time: hit.at,
      count: hit.drought.length,
      note: "weekly cumulative D0-D4 area %; dsci is the USDM's own published index (DERIVED here from the percentages)",
      drought: hit.drought,
    });
  });

  // FDA binary events (RAW display — stream #5 of the DATA STREAM
  // EXPANSION order): openFDA approvals (backward-looking confirmations)
  // + Federal Register advisory-committee meeting notices (forward-
  // looking catalysts). PDUFA dates are legally unavailable free — the
  // manifest carries the full honesty note; adcom meeting dates carry a
  // parse-confidence label and are never guessed. Boots eagerly.
  bootFdaPoll();
  app.get("/api/data/fda-events", (_req, res) => {
    const hit = latestFdaEvents();
    if (!hit) {
      return res.json({ kind: "raw", source: "openFDA + Federal Register", warming_up: true, count: 0, events: [] });
    }
    res.set("Cache-Control", "public, max-age=300");
    const events = servedFdaEvents(hit.events);
    res.json({
      kind: "raw",
      source: "openFDA (drugsfda approvals) + Federal Register (FDA advisory-committee notices)",
      attribution: "openFDA (U.S. FDA); Federal Register (U.S. National Archives)",
      time: hit.at,
      count: events.length,
      more_approvals: hit.moreApprovals === true,
      note: "No PDUFA target dates — legally unavailable free (21 CFR 314.430); adcom dates carry parse confidence",
      events,
    });
  });

  // ClinicalTrials.gov catalyst-drift archive (RAW display — EDGE DOCTRINE
  // axis (a)): CHANGES in industry Phase 2/3 primary completion dates /
  // statuses, recorded by diffing daily snapshots (the registry serves only
  // the current value). Sponsor->ticker is an identity-only snapshot join; no signal is
  // claimed (gate 2 needs >= 52 weeks of accumulation). Boots eagerly.
  bootClinicalTrialsPoll();
  app.get("/api/data/clinical-trials", (_req, res) => {
    const hit = latestClinicalTrials();
    if (!hit) {
      return res.json({ kind: "raw", source: "ClinicalTrials.gov", warming_up: true, count: 0, events: [] });
    }
    res.set("Cache-Control", "public, max-age=300");
    res.json({
      kind: "raw",
      source: "ClinicalTrials.gov API v2 (industry-sponsored Phase 2/3, primary completion date within -60d..+365d)",
      attribution: "ClinicalTrials.gov (U.S. National Library of Medicine)",
      time: hit.at,
      from_saved: hit.fromSaved || undefined,
      tracked: hit.tracked,
      count: hit.events.length,
      note: "Change events from the last 14 days. Dates are sponsor self-reported; coarse=true means a month-only date. ticker/cik are set only where the sponsor's exact normalized name matches an SEC filer whose SIC is pharma/biotech (current-day snapshot map, identity only — not a signal); null otherwise.",
      events: annotateWithTicker(hit.events, loadSponsorIndex()),
    });
  });

  // App Store rank + review-velocity archiver (RAW display — EDGE
  // DOCTRINE axis (a), NEW DATA ROOTS #3): daily chart position + rating
  // count for a hand-verified 16-app watchlist across DUOL/BMBL/MTCH/
  // HOOD/COIN/RBLX-class consumer names. GATE 1 (DATA) only — no signal
  // claimed yet; the manifest carries the sober prior and the honest
  // gaps (no Android, no downloads/revenue, ordinal rank only). Boots
  // eagerly.
  bootAppStorePoll();
  app.get("/api/data/appstore-rankings", (_req, res) => {
    const hit = latestAppStoreRankings();
    if (!hit) {
      return res.json({ kind: "raw", source: "Apple App Store (marketingtools RSS + iTunes Lookup)", warming_up: true, count: 0, records: [] });
    }
    res.set("Cache-Control", "public, max-age=300");
    res.json({
      kind: "raw",
      source: "Apple marketingtools RSS top-free/top-grossing charts (US/GB/CA) + iTunes Lookup rating counts (US)",
      attribution: "Apple Inc.",
      time: hit.at,
      from_saved: hit.fromSaved || undefined,
      count: hit.records.length,
      note: "GATE 1 (DATA) only — no signal validated yet. Android excluded (ToS-blocked). rank:null means outside the top 100 that day, never a fabricated worst rank. A chart with no rows in `records` was not read.",
      records: hit.records,
    });
  });

  // App Store rankings history (#/data/appstore-rankings full view). Two
  // modes, same shape as attention/history: (1) no ticker — the
  // watchlist-wide trend (ranked-slot ratio + summed rating counts per
  // archived day); (2) ?ticker=X — that ticker's own rank+rating series
  // read directly from the day-archive.
  app.get("/api/data/appstore-rankings/history", (req, res) => {
    const days = Math.min(90, Math.max(1, parseInt(String(req.query.days || "30"), 10) || 30));
    const ticker = typeof req.query.ticker === "string" ? req.query.ticker.trim() : "";
    try {
      if (ticker) {
        const series = lookupAppStoreTickerHistory(ticker, days);
        return res.json({
          kind: "raw",
          source: "Apple marketingtools RSS top-free/top-grossing charts (US/GB/CA) + iTunes Lookup rating counts (US)",
          ticker: ticker.toUpperCase(),
          days,
          count: series.length,
          note: series.length ? undefined : "no archived rows for this ticker in the requested window yet",
          series,
        });
      }
      res.json({
        kind: "raw",
        source: "Apple marketingtools RSS top-free/top-grossing charts (US/GB/CA) + iTunes Lookup rating counts (US)",
        days,
        today: latestAppStoreRankings()?.at ?? null,
        trend: readAppStoreAggregateHistory(days),
        note: "watchlist-wide daily trend: ranked_slots/total_slots is the day's own fetched-row ratio (a dead storefront/chart cycle shrinks the denominator too, never fabricated); pass ?ticker=TICKER for that app's own rank+rating series",
      });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message || "history read failed" });
    }
  });

  // GitHub org engineering-momentum archiver (RAW display — EDGE DOCTRINE
  // axis (a), NEW DATA ROOTS #5, the last unbuilt item in that charter):
  // weekly merged-PR + commit counts for a 15-org hand-verified
  // develop-in-public watchlist (small-cap devtools through large-cap
  // controls). GATE 1 (DATA) only — no signal claimed yet; the manifest
  // carries the sober prior (public activity is a biased slice, real
  // signal only for names that genuinely build in public) and the honest
  // sampling caps on unique-actor counts. Boots eagerly.
  bootGithubActivityPoll();
  app.get("/api/data/github-activity", (_req, res) => {
    const hit = latestGithubActivity();
    if (!hit) {
      return res.json({ kind: "raw", source: "GitHub REST Search API", warming_up: true, count: 0, records: [] });
    }
    res.set("Cache-Control", "public, max-age=3600");
    res.json({
      kind: "raw",
      source: "GitHub REST Search API (search/issues, search/commits) — keyless",
      attribution: "GitHub, Inc. (public repository activity, aggregated)",
      time: hit.at,
      count: hit.records.length,
      note: "GATE 1 (DATA) only — no signal validated yet. mergedPRs excludes dependabot/renovate/github-actions bot PRs; commits is unfiltered; uniqueActorsSample is bot-filtered but capped at a 100-item page (actorSampleCapped:true means it undercounts).",
      records: hit.records,
    });
  });

  // GitHub org activity history (#/data/github-activity full view). Two
  // modes, same shape as cot/history (weeks-keyed rather than days-keyed,
  // matching this root's own weekly cadence): (1) no ticker — the
  // watchlist-wide per-week trend (org count reporting + summed merged-PR/
  // commit totals); (2) ?ticker=X — that org's own weekly series read
  // directly from the full archive scan (readArchivedGithubActivity).
  app.get("/api/data/github-activity/history", (req, res) => {
    const weeks = Math.min(90, Math.max(1, parseInt(String(req.query.weeks || "26"), 10) || 26));
    const ticker = typeof req.query.ticker === "string" ? req.query.ticker.trim() : "";
    try {
      if (ticker) {
        const series = lookupGithubOrgHistory(ticker, weeks);
        return res.json({
          kind: "raw",
          source: "GitHub REST Search API (search/issues, search/commits) — keyless",
          ticker: ticker.toUpperCase(),
          weeks,
          count: series.length,
          note: series.length ? undefined : "no archived weeks for this ticker in the requested window yet",
          series,
        });
      }
      res.json({
        kind: "raw",
        source: "GitHub REST Search API (search/issues, search/commits) — keyless",
        weeks,
        today: latestGithubActivity()?.at ?? null,
        trend: readGithubActivityAggregateHistory(weeks),
        note: "watchlist-wide per-week trend: orgs_reporting counts orgs with at least one non-null field that week; a total is null when any of the orgs_expected has no figure that week; pass ?ticker=TICKER for that org's own weekly series",
      });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message || "history read failed" });
    }
  });

  // USAspending federal contract awards (RAW display — stream #4 of the
  // DATA STREAM EXPANSION order; hypothesis + verified research filed in
  // open_questions BEFORE the build). Keyless, US-gov data; UEI only
  // (DUNS is D&B-proprietary and never stored). Ticker matches are
  // precision-first (cache -> exact name -> award-detail parent), and
  // unmatched rows carry tkr:null — consumers skip them, never guess.
  // HONESTY: rt is the event date; DoD publishes ~90 days late (the
  // manifest carries the full note). Boots eagerly.
  bootContractsPoll();
  app.get("/api/data/contracts", (_req, res) => {
    const hit = latestContracts();
    if (!hit) {
      return res.json({ kind: "raw", source: "USAspending.gov", warming_up: true, count: 0, contracts: [] });
    }
    res.set("Cache-Control", "public, max-age=300");
    const page = contractsForPage(hit.txns, 500);
    res.json({
      kind: "raw",
      source: "USAspending.gov, U.S. Department of the Treasury (contracts A-D, |amt| >= $25k)",
      attribution: "Source: USAspending.gov, U.S. Department of the Treasury",
      time: hit.at,
      count: hit.txns.length,
      note: "action dates are signature dates — DoD/USACE publish ~90 days late; rt is the as-seen date",
      listed_count: page.listedTotal,
      listed_sent: page.listedSent,
      contracts: page.contracts,
    });
  });

  // FRED macro series (RAW display — stream #3 of the DATA STREAM
  // EXPANSION build order; hypothesis filed BEFORE the build: this is the
  // REGIME INPUT feed, never a direct signal, never traded alone).
  // Key-gated: no-ops without FRED_API_KEY (set in Railway 2026-07-05).
  // LICENSING: the payload builder excludes license:"restricted" series
  // (CBOE VIX, ICE BofA, UMich) — third-party copyrighted data is archived
  // for internal regime use only and never reaches a product surface.
  // Point-in-time vintages live in the archive; this route shows current
  // published values with FRED attribution.
  bootFredPoll();
  app.get("/api/data/macro", (_req, res) => {
    if (!fredEnabled()) {
      return res.json({ kind: "raw", enabled: false, reason: "FRED_API_KEY not set", series: [] });
    }
    const payload = buildMacroPayload(latestFredSeries());
    if (!payload) {
      return res.json({ kind: "raw", source: "FRED API", warming_up: true, series: [] });
    }
    res.set("Cache-Control", "public, max-age=300");
    res.json(payload);
  });

  // Dark-ship RAW statistics — derived from OUR OWN AIS archive (shadow-fleet
  // directive 2026-07-04). Counts only: per-vessel claims are SIGNAL-class
  // and ladder-gated (validation plan in open_questions). 10-min cache — the
  // computation reads up to 72h of archive JSONL.
  // [REPAIR 2026-07-05] The scan used to run SYNCHRONOUSLY on the request
  // path — at current archive size it blocked the whole event loop 26-90s
  // (prod: 000/502 on cold hit; every other route starved meanwhile). Now:
  // async streaming scan on an eager 10-min poller; the route serves only
  // the cache and answers instantly, warming_up before the first pass.
  // CRASH-LOOP GUARD (2026-09-08 live-incident REPAIR, second PR on the same
  // incident — see server/crashSafeRefresh.ts's own header and
  // research/experiments.md this date): this refresh runs unconditionally
  // the instant it's registered below (i.e. at every process boot) and
  // again every 10 minutes, folding the full growing AIS archive. If that
  // fold's memory footprint OOM-kills the whole process before
  // `shadowCache` is set, the crash erases the only evidence an attempt was
  // made — the next boot retries the identical fold immediately, forever.
  // guardedRefresh durably records the attempt BEFORE the fold runs so a
  // crash still leaves that fact on disk, breaking the loop.
  const REFRESH_CRASH_COOLDOWN_MS = 6 * 3600_000; // 6h — matches portDwellCapture.ts's own guard
  // Last-known-good snapshot (server/derivedSnapshot.ts): a deploy that kills
  // the fold mid-run leaves the crash-guard cooling down for up to 6h — serve
  // the previous result (true age in generated_at) instead of warming_up.
  let shadowCache: { at: number; data: any } | null = loadSnapshot("shadowstats");
  let shadowRunning = false;
  const refreshShadowStats = async () => {
    if (shadowRunning) return;
    shadowRunning = true;
    try {
      const result = await guardedRefresh("shadowstats", REFRESH_CRASH_COOLDOWN_MS, async () => {
        const zones = (shadowZones as any).zones || [];
        const data = {
          kind: "raw",
          source: "Derived from our own AIS position archive (terrestrial coverage; began 2026-07-03)",
          zones: zones.map((z: any) => ({ id: z.id, name: z.name })),
          ...(await computeShadowStatsAsync(zones)),
        };
        shadowCache = { at: Date.now(), data };
        saveSnapshot("shadowstats", shadowCache);
      });
      if (!result.ran) console.warn(`[datacore] shadowstats refresh deferred: ${result.detail}`);
    } catch (e: any) {
      console.error("[datacore] shadowstats refresh:", e?.message || e);
    } finally {
      shadowRunning = false;
    }
  };
  refreshShadowStats();
  setInterval(() => { refreshShadowStats(); }, 10 * 60_000).unref?.();
  app.get("/api/data/shadowstats", (_req, res) => {
    if (!shadowCache) {
      return res.json({ kind: "raw", warming_up: true, note: "first archive scan in progress — retry shortly" });
    }
    res.set("Cache-Control", "public, max-age=300");
    res.json({ ...shadowCache.data, generated_at: new Date(shadowCache.at).toISOString() });
  });

  // ── /api/v1 — the DATA PRODUCT surface (throughput/API directive
  // 2026-07-04). Pre-revenue scaffolding: per-tier rate limits, metering
  // from day one, license marks on every response. No billing, no pricing
  // — the monetization readiness checklist (wishlist.md) gates the last
  // mile. Two key sources, both pre-revenue: env-seeded operator keys
  // (API_PRODUCT_KEYS, any tier) and self-serve preview keys issued to a
  // logged-in account (PLATFORM P3, always "dev" tier — see
  // apiKeyAccounts.ts). The self-serve store reuses auth.ts's own `db` so
  // preview keys live in the same users/sessions database, not a second file.
  const apiKeys = parseApiKeys();
  const apiKeyStore = createApiKeyStore(db);
  const apiLimiter = makeRateLimiter();
  const requireApiKey = (req: any, res: any): { key: string; tier: ApiTier } | null => {
    const key = String(req.headers["x-api-key"] || req.query.api_key || "");
    let info = apiKeys.get(key);
    if (!info) {
      const selfServe = apiKeyStore.resolveApiKeyForAuth(key);
      if (selfServe) info = { label: selfServe.label, tier: selfServe.tier };
    }
    if (!info) {
      res.status(401).json({ error: "invalid or missing API key", docs: "/developers", waitlist: true });
      return null;
    }
    const gate = apiLimiter.allow(key, info.tier);
    for (const [name, value] of Object.entries(rateLimitHeaders(gate, info.tier))) res.setHeader(name, value);
    if (!gate.ok) {
      res.status(429).json({ error: "rate limit", tier: info.tier, limit: gate.limitedBy, retry_after_sec: gate.retryAfterSec });
      try { meterUsage({ key, endpoint: req.path, status: 429, tier: info.tier }); } catch {}
      return null;
    }
    // a value that can't be read is a 400 that names it, not a silent default (server/v1Params.ts)
    const problem = v1QueryProblem(req.path, req.query);
    if (problem) {
      res.status(400).json({ error: problem, docs: "/developers" });
      meterUsage({ key, endpoint: req.path, status: 400, tier: info.tier });
      return null;
    }
    return { key, tier: info.tier };
  };
  const v1Envelope = (mark: keyof typeof LICENSE_MARKS, data: any, generatedAt?: number) => ({
    api_version: "v1",
    ...LICENSE_MARKS[mark],
    generated_at: new Date(generatedAt ?? Date.now()).toISOString(),
    disclaimer: "data as-is; not for safety-of-life use",
    data,
  });

  app.get("/api/v1/meta", (_req, res) => res.json(apiMeta())); // reference is public — docs, not data
  // The API rendered as LLM/agent tool definitions (Anthropic tool use /
  // OpenAI functions / MCP). Public like /meta — it's documentation, not
  // data; the tool calls themselves still require an x-api-key.
  // ?format=openai|mcp gives the same tools in the other two shapes.
  app.get("/api/v1/agent-tools", (req, res) => {
    const format = toolFormat(req.query.format);
    if (!format) return res.status(400).json({ error: `format must be ${TOOL_FORMATS.join(", ")}`, docs: "/developers" });
    res.json(format === "anthropic" ? agentToolSpec() : agentToolsAs(format));
  });
  // Standard-tooling counterpart to agent-tools: an OpenAPI 3.0 document
  // (Postman/Insomnia import, client codegen, Swagger UI). Public like meta/
  // agent-tools — it's documentation, not data; the calls themselves still
  // require an x-api-key.
  app.get("/api/v1/openapi.json", (_req, res) => res.json(openApiSpec()));

  // Waitlist capture (/developers) — email only, no billing, "coming soon".
  // The monetization tripwire stays untripped: no pricing enablement here.
  app.post("/api/waitlist", (req, res) => {
    const result = addToWaitlist(String(req.body?.email || ""), String(req.body?.source || "developers").slice(0, 40));
    if (result === "invalid") return res.status(400).json({ ok: false, error: "valid email required" });
    res.json({ ok: true, status: result });
  });

  // Who signed up + visit counters (server/siteReport.ts, page /admin).
  // Account and waitlist emails are served ONLY here, behind the owner
  // login; the diag token's "signups" probe gets the counts-only aggregate.
  app.get("/api/admin/site-report", requireOwner, (_req, res) => {
    res.set("Cache-Control", "no-store");
    try { res.json(liveSiteReport(db)); }
    catch (e) { res.status(500).json({ error: "site report unavailable", detail: e instanceof Error ? e.message : String(e) }); }
  });

  // ── Self-serve preview API key accounts (PLATFORM P3,
  // research/platform_program.md). Pre-revenue: every issued key is the
  // fixed "dev" tier — issuance is free during the preview regardless of
  // the account's trading-side plan. This replaces the waitlist-only path
  // above with instant self-serve access at the SAME preview limits;
  // nothing here bills or gates payment.
  app.get("/api/account/api-keys", requireAuth((req, res) => {
    try {
      res.json({
        keys: apiKeyStore.listApiKeys(req.user.id),
        max_keys: SELF_SERVE_MAX_KEYS,
        tier: SELF_SERVE_TIER,
        limits: apiMeta().limits[SELF_SERVE_TIER],
      });
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "failed to load API keys" });
    }
  }));

  app.post("/api/account/api-keys", requireAuth((req, res) => {
    try {
      const issued = apiKeyStore.createApiKey(req.user.id, String(req.body?.label || ""));
      res.json({
        ok: true, id: issued.id, label: issued.label, key: issued.rawKey,
        warning: "Save this key now — it will not be shown again.",
      });
    } catch (e: any) {
      res.status(400).json({ ok: false, error: e?.message || "failed to create API key" });
    }
  }));

  app.delete("/api/account/api-keys/:id", requireAuth((req, res) => {
    try {
      const ok = apiKeyStore.revokeApiKey(req.user.id, Number(req.params.id));
      if (!ok) return res.status(404).json({ ok: false, error: "key not found" });
      res.json({ ok: true });
    } catch (e: any) {
      res.status(500).json({ ok: false, error: e?.message || "failed to revoke API key" });
    }
  }));

  // PLATFORM P4 (usage & billing-history UI, research/platform_program.md):
  // trailing-days usage breakdown for one key. Reads the same apiusage
  // archive listApiKeys()'s usageToday already reads — no new metering,
  // no Stripe/billing changes; pre-revenue by design.
  app.get("/api/account/api-keys/:id/usage", requireAuth((req, res) => {
    try {
      const days = Number(req.query.days) || 14;
      const usage = apiKeyStore.keyUsageHistory(req.user.id, Number(req.params.id), days);
      if (!usage) return res.status(404).json({ error: "key not found" });
      res.json(usage);
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "failed to load usage history" });
    }
  }));

  app.get("/api/v1/tracks/:kind/:id", async (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    const asked = trackRequest(req.params.kind, req.params.id); // kind and id are checked before the archive is read
    if (!asked.ok) {
      res.status(400).json({ error: asked.error, docs: "/developers" });
      meterUsage({ key: auth.key, endpoint: "/api/v1/tracks", status: 400, tier: auth.tier });
      return;
    }
    const { kind, id } = asked;
    try {
      // PERF: streamed + cached — same freeze fix as /api/data/track above.
      const read = await recentTrackCached(kind, id);
      const mark = (`tracks/${kind}`) as keyof typeof LICENSE_MARKS;
      res.json(v1Envelope(mark, trackAnswer({
        id, kind, read, hours: trackHours(req.query.hours), nowMs: Date.now(),
        shiptype: kind === "vessels" ? vesselStatics.get(id)?.shiptype : null,
      })));
      meterUsage({ key: auth.key, endpoint: `/api/v1/tracks/${kind}`, status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "track read failed" });
      meterUsage({ key: auth.key, endpoint: `/api/v1/tracks/${kind}`, status: 500, tier: auth.tier });
    }
  });

  app.get("/api/v1/stats/portdwell", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      // [REPAIR 2026-07-05] was a per-request sync 168h scan (the
      // shadowstats event-loop defect) — serves the shared poller cache.
      if (!dwellCache) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/stats/portdwell", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("stats/portdwell", dwellCache.data, dwellCache.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/portdwell", status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/portdwell", status: 500, tier: auth.tier });
    }
  });

  app.get("/api/v1/stats/shadow", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      // [REPAIR 2026-07-05] same event-loop defect as /api/data/shadowstats:
      // this ran the synchronous 72h scan per request. Serves the shared
      // poller cache now; 503 + Retry-After while the first scan warms.
      if (!shadowCache) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/stats/shadow", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("stats/shadow", shadowCache.data, shadowCache.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/shadow", status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/shadow", status: 500, tier: auth.tier });
    }
  });

  app.get("/api/v1/stats/archive", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      res.json(v1Envelope("stats/archive", publicArchiveStats(archiveStats())));
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/archive", status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/archive", status: 500, tier: auth.tier });
    }
  });

  // Replay window manifest, keyed (World Replay Part B step 1, 2026-12-05):
  // the same answer the public /api/data/replay/window gives
  // (server/replayWindow.ts), behind the datacore API boundary. Archive
  // metadata only; the source URLs inside point at the existing reads.
  app.get("/api/v1/replay/window", async (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const out = await replayWindowAnswer(req.query as Record<string, unknown>);
      if (out.status !== 200) {
        res.status(out.status).json(out.body);
        meterUsage({ key: auth.key, endpoint: "/api/v1/replay/window", status: out.status, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("replay/window", out.body, Date.parse(out.body.generated_at)));
      meterUsage({ key: auth.key, endpoint: "/api/v1/replay/window", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: e instanceof Error ? e.message : "replay window manifest failed" });
      meterUsage({ key: auth.key, endpoint: "/api/v1/replay/window", status: 500, tier: auth.tier });
    }
  });

  // Disruption events, keyed (World Replay B3, 2026-12-06): the same answer
  // the public /api/data/disruptions gives (server/disruptionEvents.ts),
  // behind the datacore API boundary. RAW detections, not a signal.
  app.get("/api/v1/disruptions", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const out = disruptionsAnswer(req.query as Record<string, unknown>);
      if (out.status !== 200) {
        res.status(out.status).json(out.body);
        meterUsage({ key: auth.key, endpoint: "/api/v1/disruptions", status: out.status, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("disruptions", out.body, Date.parse(out.body.generated_at)));
      meterUsage({ key: auth.key, endpoint: "/api/v1/disruptions", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: e instanceof Error ? e.message : "disruption events read failed" });
      meterUsage({ key: auth.key, endpoint: "/api/v1/disruptions", status: 500, tier: auth.tier });
    }
  });

  // Port dwell analytics (RAW) — arrival/departure detection + dwell
  // distributions per imagery-verified port geofence, from OUR OWN AIS
  // archive (fusion directive 2026-07-04). Anomaly FLAGS are 3x-median,
  // suppressed on thin history; the dwell-anomaly SIGNAL stays ladder-gated.
  // 10-min cache — the computation reads up to 7d of archive JSONL.
  // [REPAIR 2026-07-05] same event-loop defect as shadowstats (fourth
  // site, heavier 168h window): sync scan per cache miss. Eager 10-min
  // poller now; the route serves only the cache.
  // CRASH-LOOP GUARD — same rationale and mechanism as refreshShadowStats
  // above (server/crashSafeRefresh.ts); this is the "heavier 168h window"
  // sibling the comment above already flags as the more expensive of the two.
  let dwellCache: { at: number; data: any } | null = loadSnapshot("portdwell");
  let dwellRunning = false;
  const refreshPortDwell = async () => {
    if (dwellRunning) return;
    dwellRunning = true;
    try {
      const result = await guardedRefresh("portdwell-dashboard", REFRESH_CRASH_COOLDOWN_MS, async () => {
        const ports = portsFromSites((datacoreSites as any).sites || []);
        const data = {
          kind: "raw",
          source: "Derived from our own AIS position archive (terrestrial coverage; began 2026-07-03)",
          ...(await computePortDwellAsync(ports)),
        };
        dwellCache = { at: Date.now(), data };
        saveSnapshot("portdwell", dwellCache);
      });
      if (!result.ran) console.warn(`[datacore] portdwell refresh deferred: ${result.detail}`);
    } catch (e: any) {
      console.error("[datacore] portdwell refresh:", e?.message || e);
    } finally {
      dwellRunning = false;
    }
  };
  refreshPortDwell();
  setInterval(() => { refreshPortDwell(); }, 10 * 60_000).unref?.();
  app.get("/api/data/portdwell", (_req, res) => {
    if (!dwellCache) {
      return res.json({ kind: "raw", warming_up: true, note: "first archive scan in progress — retry shortly" });
    }
    res.set("Cache-Control", "public, max-age=300");
    res.json({ ...dwellCache.data, generated_at: new Date(dwellCache.at).toISOString() });
  });
  // PORT CONGESTION upgrade (2026-12-16): ships waiting at anchor per port (server/portAnchorage.ts)
  registerPortAnchorage(app, portsFromSites((datacoreSites as any).sites || []), guardedRefresh);

  // GNSS INTEGRITY SIGNAL — the first root to reach the "gated-SIGNAL
  // /data surface" milestone (research/open_questions.md's
  // gnss_integrity_adsb entry, 2026-08-13 NEXT note (c); ladder gate 2
  // PASS, datacore/signal_ladder.json, re-confirmed and strengthened
  // 2026-08-15 at 4 accumulated days). Public, no diag token: only
  // aggregate band x origin counts and derived statistics ever leave this
  // route (server/gnssIntegritySignal.ts's own privacy contract, same as
  // the token-gated diag probe it's built on top of — no per-row lat/lon,
  // tail number, or callsign). Same 10-min eager-poller shape as
  // portdwell above — the computation reads archive JSONL, so it must
  // never run synchronously per-request.
  // Memory fix A2b (2026-11-03): the refresh goes through gnssIntegrityFold.ts's
  // managed entry — VOLTRADE_GNSS_FOLD=full | shadow (both folds run, the
  // full result is served, any difference is a FOLD-MISMATCH row below) |
  // incremental (only the open day is re-read each cycle; the unset default
  // since 2026-11-05, after 24 h+ of zero mismatches). Same payload in every
  // mode; gnssFoldStats() carries the comparison tally for /api/health.
  // A2 observability (2026-11-04): the shadow-fleet and port-dwell folds share
  // vesselArchiveFold's orchestrator, whose FOLD-MISMATCH lines went only to
  // console.error (Railway logs no session can read). Same audit_log row the
  // GNSS and graph folds write, so the 24 h zero-mismatch check before any
  // switch to `incremental` is readable from /api/diag/audit.
  setFoldMismatchHook((stream, diff) => {
    try {
      db.prepare("INSERT INTO audit_log (time, type, message) VALUES (?, ?, ?)").run(
        new Date().toISOString(), "FOLD-MISMATCH", `${stream}: ${diff.join("; ")}`.slice(0, 500)
      );
    } catch (e: unknown) {
      console.error("[datacore] fold mismatch audit row:", (e as Error)?.message || e);
    }
  });
  setGnssFoldAuditWriter((type, message) => {
    try {
      db.prepare("INSERT INTO audit_log (time, type, message) VALUES (?, ?, ?)").run(
        new Date().toISOString(), type, message.slice(0, 500)
      );
    } catch (e: unknown) {
      console.error("[datacore] gnss fold audit row:", (e as Error)?.message || e);
    }
  });
  let gnssSignalCache: { at: number; data: GnssIntegritySignalSummary } | null = null;
  let gnssSignalRunning = false;
  const refreshGnssIntegritySignal = async () => {
    if (gnssSignalRunning) return;
    gnssSignalRunning = true;
    try {
      gnssSignalCache = { at: Date.now(), data: await computeGnssIntegritySignalManaged(21, undefined, Date.now(), loadGnssIntegrityDailyArchive()) };
    } catch (e: unknown) {
      console.error("[datacore] gnss integrity signal refresh:", (e as Error)?.message || e);
    } finally {
      gnssSignalRunning = false;
    }
  };
  refreshGnssIntegritySignal();
  setInterval(() => { refreshGnssIntegritySignal(); }, 10 * 60_000).unref?.();
  app.get("/api/data/gnss-integrity-signal", (_req, res) => {
    if (!gnssSignalCache) {
      return res.json({ kind: "signal", warming_up: true, note: "first archive scan in progress — retry shortly" });
    }
    res.set("Cache-Control", "public, max-age=300");
    res.json(gnssSignalCache.data);
  });

  // Signals PRODUCT catalog (#/data/validated-signals; PLATFORM INTEGRATION
  // PROGRAM — the nav's "Signals" leaf, disabled as "soon" since 2026-07-11).
  // Pure composition in server/signalProducts.ts over the hand-compiled ladder
  // + the two live summaries the routes above/below already serve: the GNSS
  // poller cache and the per-request wiki board. No new computation, no new
  // poller, no token. A validated root with no wiring surfaces as `unwired`
  // (never hidden) and signalProducts.test.ts pins that list to [].
  // ONE payload for the public preview and the keyed /api/v1/signals mirror
  // below (same reader, same honesty: a thrown wiki board degrades to
  // "unavailable", a cold GNSS cache to "warming_up" — never a fabricated row).
  const signalProductsPayload = () => {
    const ladder = loadSignalLadder();
    let wiki: ReturnType<typeof computeWikiAttentionSignal> | null = null;
    try {
      wiki = computeWikiAttentionSignal();
    } catch (e: unknown) {
      console.error("[datacore] signal-products wiki board:", (e as Error)?.message || e);
    }
    return buildSignalProducts(ladder.roots, ladder.compiled, {
      gnss_integrity_adsb: gnssReading(gnssSignalCache?.data),
      wikimedia_pageviews_attention: wikiReading(wiki),
    });
  };
  app.get("/api/data/signal-products", (_req, res) => {
    try {
      res.set("Cache-Control", "public, max-age=300");
      res.json(signalProductsPayload());
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message || "signal catalog failed" });
    }
  });
  // Signals PRODUCT catalog, keyed (PLATFORM INTEGRATION PROGRAM — the
  // 2026-11-11 hub entry's NEXT (2)): the catalog an API customer or an agent
  // reads FIRST to learn which signals are validated and under what channel,
  // before calling the row's own v1 endpoint. Same payload as the preview
  // above under the standard envelope; metered like every keyed route. The
  // LICENSE_MARKS "signals" mark is the strictest posture among the rows;
  // each row's own `license` is authoritative (apiProduct.ts).
  app.get("/api/v1/signals", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const payload = signalProductsPayload();
      res.json(v1Envelope("signals", payload, Date.parse(payload.generated_at)));
      meterUsage({ key: auth.key, endpoint: "/api/v1/signals", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message || "signal catalog failed" });
      meterUsage({ key: auth.key, endpoint: "/api/v1/signals", status: 500, tier: auth.tier });
    }
  });

  // Everything Graph v1 (datacore/EVERYTHING_GRAPH.md, build step 2) — joins
  // Form 4 insiders, the entity_map operator->ticker table, and our own
  // port-dwell/AIS archive into one node/edge graph. RAW (asserts filed
  // relationships with provenance; no predictive claim). Eager-poller shape
  // (same as portdwell/shadowstats) lives in entityGraph.ts's
  // bootGraphPoll/cachedGraphSync now — the graph rebuild reads a 168h AIS
  // fold, so it must never run synchronously per-request (the exact
  // event-loop/OOM class those two routes were fixed for), and W5's
  // /api/data/dossier below shares this SAME cache rather than triggering
  // its own independent rebuild.
  // Memory fix A2b (2026-11-03): the poll runs buildGraphManaged —
  // VOLTRADE_GRAPH_POLL=full | shadow (default: both builds run, the full one
  // is served, any difference is a FOLD-MISMATCH row below) | incremental
  // (the 36 MB GEM ownership parse is kept as a distilled slice between
  // polls instead of being re-read every 15 min). graphPollStats() carries
  // the comparison tally for /api/health.
  setGraphPollAuditWriter((type, message) => {
    try {
      db.prepare("INSERT INTO audit_log (time, type, message) VALUES (?, ?, ?)").run(
        new Date().toISOString(), type, message.slice(0, 500)
      );
    } catch (e: unknown) {
      console.error("[datacore] graph poll audit row:", (e as Error)?.message || e);
    }
  });
  bootGraphPoll();
  app.get("/api/data/graph", (req, res) => {
    const graph = cachedGraphSync();
    if (!graph) {
      return res.json({ kind: "raw", warming_up: true, note: "first graph build in progress — retry shortly" });
    }
    res.set("Cache-Control", "public, max-age=300");
    const entity = typeof req.query.entity === "string" ? req.query.entity : null;
    if (!entity) {
      // No entity requested: counts only (the full graph is tens of
      // thousands of facility nodes — never dump it whole by default).
      return res.json({ kind: "raw", built_at: graph.built_at, counts: graph.counts, caveat: graph.caveat,
        note: "pass ?entity=<ticker|MMSI|CIK|facility id>&hops=1 for a neighborhood query" });
    }
    const id = resolveEntityId(graph, entity);
    if (!id) return res.status(404).json({ kind: "raw", error: `entity not found: ${entity}` });
    const hops = parseHops(req.query.hops);
    res.json({ kind: "raw", built_at: graph.built_at, entity: id, hops, caveat: graph.caveat, ...neighborhood(graph, id, hops) });
  });

  // Everything Graph v1 keyed mirror (research/open_questions.md MAP V2
  // ROADMAP R5, filed NEXT STEP) — same cachedGraphSync()/resolveEntityId/
  // neighborhood() logic as /api/data/graph above, wrapped in the v1
  // license-mark envelope + key auth + metering, per the established
  // stats/portdwell and stats/shadow precedent (503+Retry-After while the
  // graph is warming, never a synchronous rebuild per request).
  app.get("/api/v1/graph", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const graph = cachedGraphSync();
      if (!graph) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first graph build in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/graph", status: 503, tier: auth.tier });
        return;
      }
      const entity = typeof req.query.entity === "string" ? req.query.entity : null;
      if (!entity) {
        res.json(v1Envelope("graph", { counts: graph.counts, caveat: graph.caveat,
          note: "pass ?entity=<ticker|MMSI|CIK|facility id>&hops=1 for a neighborhood query" }, graph.built_at));
        meterUsage({ key: auth.key, endpoint: "/api/v1/graph", status: 200, tier: auth.tier });
        return;
      }
      const id = resolveEntityId(graph, entity);
      if (!id) {
        res.status(404).json({ error: `entity not found: ${entity}` });
        meterUsage({ key: auth.key, endpoint: "/api/v1/graph", status: 404, tier: auth.tier });
        return;
      }
      const hops = parseHops(req.query.hops);
      res.json(v1Envelope("graph", { entity: id, hops, caveat: graph.caveat, ...neighborhood(graph, id, hops) }, graph.built_at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/graph", status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/graph", status: 500, tier: auth.tier });
    }
  });

  // EPA CAMD plant-operations keyed mirror (SPINOUT-READY DATA LAYER
  // standing behavior — every RAW datacore stream belongs on the public
  // API boundary, not just internally at /api/data/*; this one was found
  // missing during a 2026-07-28 sweep of apiMeta()'s endpoint list against
  // datacore's live streams). Same latestEpaCamd()/aggregateByFacility()
  // read /api/data/plant-operations already uses — no new computation, no
  // new poller; public domain US-gov data (resell: "ok", the cleanest
  // license class on this API), same 503+Retry-After warming-up shape as
  // stats/portdwell and stats/shadow while the first quarter archives.
  app.get("/api/v1/stats/plant-operations", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestEpaCamd();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/stats/plant-operations", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("stats/plant-operations", {
        state: "TX",
        year: hit.year,
        quarter: hit.quarter,
        unit_days: hit.rows.length,
        key_mode: epaCamdUsingDemoKey() ? "shared api.data.gov DEMO_KEY (rate-limited)" : "dedicated key",
        facilities: aggregateByFacility(hit.rows),
      }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/plant-operations", status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/plant-operations", status: 500, tier: auth.tier });
    }
  });

  // SEC CNS fails-to-deliver keyed mirror (SPINOUT-READY DATA LAYER standing
  // behavior, same "shipped-data-no-v1-API" sweep that added plant-operations
  // above). Same latestFtd() read /api/data/ftd already uses — no new
  // computation, no new poller; public domain US-gov data (resell: "ok"),
  // same 503+Retry-After warming-up shape as the other cache-backed stats.
  app.get("/api/v1/stats/secftd", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestFtd();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/stats/secftd", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("stats/secftd", hit.summary, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/secftd", status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/secftd", status: 500, tier: auth.tier });
    }
  });

  // SEC MIDAS individual-security market-structure metrics keyed mirror
  // (same "shipped-data-no-v1-API" sweep as plant-operations/secftd above).
  // Reuses the latestMidas() cache /api/data/microstructure already uses —
  // no new computation, no new poller; public domain US-gov data (resell:
  // "ok"). RAW overlay: a candidate HFT-colonization filter, gate-2 signal
  // testing not yet attempted (research/open_questions.md).
  app.get("/api/v1/stats/midas", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestMidas();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/stats/midas", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("stats/midas", hit.summary, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/midas", status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/midas", status: 500, tier: auth.tier });
    }
  });

  // OCC daily options cleared volume keyed mirror (same "shipped-data-
  // no-v1-API" sweep as plant-operations/secftd/midas above). Reuses the
  // latestOcc() cache /api/data/occ-volume already uses — no new
  // computation, no new poller. UNLIKE the government-produced CAMD/FTD/
  // MIDAS streams, OCC's own terms require permission for raw bulk resale
  // (server/apiProduct.ts LICENSE_MARKS) — conditional, not ok. GATE 1
  // (DATA) passed 2026-08-03; GATE 2 (the customer put/call-skew
  // hypothesis) was KILLED — this mirror serves the RAW archive only, no
  // predictive claim.
  app.get("/api/v1/stats/occ-volume", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestOcc();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/stats/occ-volume", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("stats/occ-volume", {
        report_date: hit.report_date,
        underlyings: hit.underlyings,
        count: hit.top.length,
        top: hit.top,
      }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/occ-volume", status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/occ-volume", status: 500, tier: auth.tier });
    }
  });

  // SEC 8-K Item 2.02 earnings-language keyed mirror (same "shipped-data-
  // no-v1-API" sweep as plant-operations/secftd/midas above). Reuses the
  // latestEarnings8Ks() cache /api/data/earnings-language already uses — no
  // new computation, no new poller. UNLIKE the government-produced CAMD/
  // FTD/MIDAS streams, the Exhibit 99 press-release TEXT is issuer-authored
  // (not U.S. government work) — license mark is "conditional", not "ok"
  // (server/apiProduct.ts LICENSE_MARKS). RAW as-filed display: gate-2
  // signal testing is a preliminary, INCOMPLETE pilot only (research/
  // open_questions.md), not a validated trading signal.
  app.get("/api/v1/data/earnings-language", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestEarnings8Ks();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/earnings-language", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/earnings-language", { count: hit.filings.length, filings: hit.filings }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/earnings-language", status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/earnings-language", status: 500, tier: auth.tier });
    }
  });

  // SEC 8-K earnings-language accumulated filing-history keyed mirror — the
  // multi-day companion to /api/v1/data/earnings-language above (that
  // endpoint mirrors only the latest poll cache; this one mirrors
  // /api/data/earnings-language/history's accumulated archive, windowed by
  // from/to and paged by whole archive days since 2026-11-11). Reuses the
  // same page helper as the preview route — no new fetch, no new computation. Same underlying pipeline and license as
  // data/earnings-language (GATE 1 PASSED for extraction, GATE 2 an
  // encouraging but INCOMPLETE preliminary pilot only, not a validated
  // signal), so this reuses the "data/earnings-language" LICENSE_MARKS entry
  // rather than adding a new, duplicate one for the same filings under a
  // different window. Same shape as the insider-history / cot-history
  // companions this sweep already shipped.
  app.get("/api/v1/data/earnings-language-history", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      // Same windowed/paged reader as the RAW preview route (from/to/limit/
      // text, truncated + next cursor) — a keyed customer must never again
      // receive 4 days labelled 90.
      res.json(v1Envelope("data/earnings-language", earnings8kHistoryPage(req.query as Record<string, unknown>)));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/earnings-language-history", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/earnings-language-history", status: 500, tier: auth.tier });
    }
  });

  // App Store rank + rating-velocity keyed mirror (same "shipped-data-
  // no-v1-API" sweep as plant-operations/secftd/midas/earnings-language
  // above). Reuses the latestAppStoreRankings() cache /api/data/
  // appstore-rankings already uses — no new computation, no new poller.
  // LICENSE: same shape as earnings-language — the underlying Apple RSS/
  // Lookup feeds are public but CONDITIONAL on low-volume internal use
  // (research/open_questions.md NEW DATA ROOTS #3); a metered external
  // mirror is marked "conditional" resell rather than "ok", pending a
  // human read on whether a rate-limited mirror still counts as
  // low-volume. RAW display: GATE 2 (vs company-reported metrics) needs
  // ~90 days of archive history, not attempted yet.
  app.get("/api/v1/data/appstore-rankings", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestAppStoreRankings();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/appstore-rankings", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/appstore-rankings", { from_saved: hit.fromSaved || undefined, count: hit.records.length, records: hit.records }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/appstore-rankings", status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/appstore-rankings", status: 500, tier: auth.tier });
    }
  });

  // App Store rank + rating-velocity accumulated HISTORY keyed mirror — the
  // multi-day companion to /api/v1/data/appstore-rankings above (that
  // endpoint mirrors only the latest poll cache; this one mirrors
  // /api/data/appstore-rankings/history's up-to-90-day accumulated archive).
  // Reuses lookupAppStoreTickerHistory()/readAppStoreAggregateHistory()
  // directly — no new fetch, no new computation. Same GATE 1 PASS / GATE 2
  // NOT-ATTEMPTED status and the same conditional-resell posture as
  // data/appstore-rankings (not a separate root, not a separate license) —
  // same pattern as the earnings-language/insider/attention/cot -history
  // mirrors in this sweep.
  app.get("/api/v1/data/appstore-rankings-history", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    const days = Math.min(90, Math.max(1, parseInt(String(req.query.days || "30"), 10) || 30));
    const ticker = typeof req.query.ticker === "string" ? req.query.ticker.trim() : "";
    try {
      if (ticker) {
        const series = lookupAppStoreTickerHistory(ticker, days);
        res.json(v1Envelope("data/appstore-rankings", { ticker: ticker.toUpperCase(), days, count: series.length,
          note: series.length ? undefined : "no rows for this ticker in this window: it may not be one of the 16 apps we follow", series }));
      } else {
        res.json(v1Envelope("data/appstore-rankings", { days, trend: readAppStoreAggregateHistory(days) }));
      }
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/appstore-rankings-history", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/appstore-rankings-history", status: 500, tier: auth.tier });
    }
  });

  // GitHub org engineering-momentum keyed mirror (same "shipped-data-no-v1-
  // API" sweep as earnings-language/appstore-rankings above — this exact
  // gap was named as NEXT by the 2026-08-05 session that shipped this
  // root's /data UI). Reuses the latestGithubActivity() cache
  // /api/data/github-activity already uses — no new computation, no new
  // poller. LICENSE: GitHub REST/Search API's aggregated non-personal
  // metrics are CONDITIONAL accepted use (server/githubOrgActivity.ts
  // header, verified 2026-07-04) — a metered external mirror is marked
  // "conditional" like earnings-language/appstore-rankings, not "ok" like
  // the government-produced CAMD/FTD/MIDAS streams. RAW display: GATE 2
  // (commit/PR velocity vs forward returns) has not been attempted.
  app.get("/api/v1/data/github-activity", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestGithubActivity();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/github-activity", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/github-activity", { count: hit.records.length, records: hit.records }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/github-activity", status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/github-activity", status: 500, tier: auth.tier });
    }
  });

  // GitHub org engineering-momentum accumulated HISTORY keyed mirror — the
  // multi-week companion to /api/v1/data/github-activity above (that
  // endpoint mirrors only the latest poll cache; this one mirrors
  // /api/data/github-activity/history's own full-archive-scan weekly
  // series, weeks-keyed like cot-history rather than days-keyed). Reuses
  // lookupGithubOrgHistory()/readGithubActivityAggregateHistory() directly
  // — no new fetch, no new computation. Same GATE 1 PASS / GATE 2
  // NOT-ATTEMPTED status and the same conditional-resell posture as
  // data/github-activity (not a separate root, not a separate license).
  app.get("/api/v1/data/github-activity-history", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    const weeks = Math.min(90, Math.max(1, parseInt(String(req.query.weeks || "26"), 10) || 26));
    const ticker = typeof req.query.ticker === "string" ? req.query.ticker.trim() : "";
    try {
      if (ticker) {
        const series = lookupGithubOrgHistory(ticker, weeks);
        res.json(v1Envelope("data/github-activity", { ticker: ticker.toUpperCase(), weeks, count: series.length,
          note: series.length ? undefined : "no rows for this ticker in this window: it may not be one of the 15 companies we follow", series }));
      } else {
        res.json(v1Envelope("data/github-activity", { weeks, trend: readGithubActivityAggregateHistory(weeks) }));
      }
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/github-activity-history", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/github-activity-history", status: 500, tier: auth.tier });
    }
  });

  // USDA NASS crop conditions keyed mirror (same "shipped-data-no-v1-API"
  // sweep as earnings-language/appstore-rankings/github-activity above).
  // Reuses the latestConditions() cache /api/data/crop-conditions already
  // uses — no new computation, no new poller. UNLIKE those three, this
  // root is itself key-gated server-side (NASS_API_KEY) — a disabled
  // server surfaces that honestly as 503, not a confusing empty 200.
  app.get("/api/v1/data/crop-conditions", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      if (!cropConditionsEnabled()) {
        res.status(503).json({ error: "root disabled — NASS_API_KEY not configured server-side" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/crop-conditions", status: 503, tier: auth.tier });
        return;
      }
      const hit = latestConditions();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/crop-conditions", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/crop-conditions", { latest_week: hit.latest_week, count: hit.rows.length, rows: hit.rows }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/crop-conditions", status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/crop-conditions", status: 500, tier: auth.tier });
    }
  });

  // USDA NASS crop conditions accumulated HISTORY keyed mirror — the
  // multi-week companion to /api/v1/data/crop-conditions above (that
  // endpoint mirrors only the latest poll cache; this one mirrors
  // /api/data/crop-conditions/history's own full-archive-scan weekly
  // series). Reuses lookupCropConditionHistory()/readConditionsAggregateHistory()
  // directly — no new fetch, no new computation. Same GATE 1 PASS / GATE 2
  // NOT-ATTEMPTED status and the same public-domain-resell posture as
  // data/crop-conditions (not a separate root, not a separate license).
  // Like data/crop-conditions's own v1 mirror above (and UNLIKE github-
  // activity-history/appstore-rankings-history), this root is itself
  // key-gated server-side (NASS_API_KEY) — a disabled server surfaces
  // that honestly as 503, not a confusing empty 200.
  app.get("/api/v1/data/crop-conditions-history", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    if (!cropConditionsEnabled()) {
      res.status(503).json({ error: "root disabled — NASS_API_KEY not configured server-side" });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/crop-conditions-history", status: 503, tier: auth.tier });
      return;
    }
    const weeks = Math.min(104, Math.max(1, parseInt(String(req.query.weeks || "52"), 10) || 52));
    const commodity = typeof req.query.commodity === "string" ? req.query.commodity.trim().toUpperCase() : "";
    try {
      if (commodity) {
        const rows = lookupCropConditionHistory(commodity, weeks);
        res.json(v1Envelope("data/crop-conditions", { commodity, weeks, count: rows.length,
          note: rows.length ? undefined : "no ratings on file for this crop in this window: the USDA only rates crops during the growing season", rows }));
      } else {
        res.json(v1Envelope("data/crop-conditions", { weeks, trend: readConditionsAggregateHistory(weeks) }));
      }
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/crop-conditions-history", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/crop-conditions-history", status: 500, tier: auth.tier });
    }
  });

  // Cboe VIX term structure keyed mirror (same "shipped-data-no-v1-API"
  // sweep as plant-operations/secftd/midas/occ-volume/earnings-language/
  // appstore-rankings/github-activity/crop-conditions above). Reuses the
  // latestCboeVix() cache /api/data/vix-term-structure already uses — no
  // new computation, no new poller. UNLIKE the government-produced CAMD/
  // FTD/MIDAS/crop-conditions streams, Cboe's own informational-use terms
  // require permission for raw bulk resale (server/apiProduct.ts
  // LICENSE_MARKS) — conditional, not ok, same posture as OCC. GATE 1
  // (DATA) passed 2026-08-07 (exact match vs. FRED's independent VIXCLS
  // series); gate-2 signal testing not attempted — RAW/regime-feature
  // display only, no predictive claim.
  app.get("/api/v1/stats/vix-term-structure", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestCboeVix();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/stats/vix-term-structure", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("stats/vix-term-structure", { latest: hit.latest, recent: hit.recent }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/vix-term-structure", status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/vix-term-structure", status: 500, tier: auth.tier });
    }
  });

  // NRC daily Power Reactor Status Reports keyed mirror (same "shipped-
  // data-no-v1-API" sweep as plant-operations/secftd/midas/occ-volume/
  // earnings-language/appstore-rankings/github-activity/crop-conditions/
  // vix-term-structure above). Reuses the latestReactorStatus() cache
  // /api/data/nrc-reactor-status already uses — no new computation, no new
  // poller. Public-domain US federal data (same class as CAMD/FTD/MIDAS/
  // crop-conditions) — resell "ok", not "conditional" like the OCC/Cboe/
  // issuer-authored streams above. GATE 1 (DATA) passed 2026-08-04
  // (registry-match check); the outage-adjacent SIGNAL hypothesis stays
  // gate-2-locked — RAW display only, no predictive claim.
  app.get("/api/v1/stats/nrc-reactor-status", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestReactorStatus();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/stats/nrc-reactor-status", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("stats/nrc-reactor-status", {
        date: hit.date,
        count: hit.rows.length,
        rows: hit.rows,
        plantCount: hit.plants.length,
        plants: hit.plants,
      }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/nrc-reactor-status", status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/nrc-reactor-status", status: 500, tier: auth.tier });
    }
  });

  // SEC EDGAR 13F-HR institutional holdings keyed mirror (same "shipped-
  // data-no-v1-API" sweep as plant-operations/secftd/midas/occ-volume/
  // earnings-language/appstore-rankings/github-activity/crop-conditions/
  // vix-term-structure/nrc-reactor-status above). Reuses the
  // latest13FFilings() cache /api/data/filings13f already uses — no new
  // fetch, no new poller (boot13FPoll() already called earlier). RESPONSE
  // SHAPE DECISION (flagged unresolved by the 2026-08-10 VIX/NRC sessions'
  // own NEXT notes, made deliberately this session): returns FULL holdings
  // tables (up to the FOCUSED_MAX_HOLDINGS=250 per-filing cap the archive
  // itself already applies), NOT re-trimmed to the RAW route's top-25-by-
  // value UI display convention — a paying API consumer's value IS the
  // actual filed positions, and the 250 cap is already a deliberate
  // hypothesis-driven bound (mega-manager index-hugging tables archive as
  // holdingsOmitted summary records), not a display-bandwidth trim invented
  // for this endpoint. GATE 1 (DATA) passed via the parser's hand-checked
  // field extraction against two real filings (edgar13f.test.ts); GATE 2
  // (new-position clustering vs 60-90d forward returns) not attempted —
  // RAW display only. Filings are submitted by the reporting manager, not
  // SEC-authored — conditional resell like earnings-language, not ok like
  // the CAMD/FTD/MIDAS/crop-conditions/NRC government-produced streams.
  app.get("/api/v1/data/13f-holdings", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latest13FFilings();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/13f-holdings", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/13f-holdings", {
        count: hit.filings.length,
        focused_cap: FOCUSED_MAX_HOLDINGS,
        filings: hit.filings,
      }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/13f-holdings", status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/13f-holdings", status: 500, tier: auth.tier });
    }
  });

  // SEC EDGAR 13F-HR institutional holdings accumulated history keyed
  // mirror — the multi-day companion to /api/v1/data/13f-holdings above,
  // which mirrors only the latest poll cache, windowed by from/to and paged by
  // whole archive days since 2026-11-12). Reuses filings13fHistoryPage()/
  // latest13FFilings() directly — no new fetch, no new computation. Same
  // GATE 1 PASSED / GATE 2 NOT-ATTEMPTED status and the same conditional-
  // resell posture as data/13f-holdings, so this reuses that LICENSE_MARKS
  // entry rather than forking a duplicate one. RESPONSE SHAPE DECISION:
  // the RAW /data route's page trims holdings to the top 25 by value (a
  // display-bandwidth trim) — this route instead
  // passes topHoldings=FOCUSED_MAX_HOLDINGS so it stays consistent with
  // the base /api/v1/data/13f-holdings mirror's own deliberate "full
  // as-filed table, not the RAW route's 25-row UI trim" decision (see that
  // route's comment above): a paying API consumer should not see a
  // different holdings count for the same filing depending on which of the
  // two endpoints they call. Same shape as the insider-history/cot-history/
  // earnings-language-history/short-volume-history companions this sweep
  // already shipped; the days cap matches the RAW /api/data/filings13f/
  // history route's own 120-day bound (wider than those companions' 90d —
  // 13F's quarterly filing cadence means a 90-day window can otherwise
  // miss a manager's only filing entirely).
  app.get("/api/v1/data/13f-holdings-history", async (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      // Same windowed/paged reader as the RAW preview route (from/to/limit or
      // filed_from/filed_to, truncated + next cursor), holdings at
      // FOCUSED_MAX_HOLDINGS — a keyed customer must never again receive two
      // archive days labelled 120.
      res.json(v1Envelope("data/13f-holdings", {
        focused_cap: FOCUSED_MAX_HOLDINGS,
        ...(await filings13fHistory(req.query as Record<string, unknown>, FOCUSED_MAX_HOLDINGS)),
      }));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/13f-holdings-history", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/13f-holdings-history", status: 500, tier: auth.tier });
    }
  });

  // European macro cluster keyed mirror (same "shipped-data-no-v1-API"
  // sweep as plant-operations/secftd/midas/occ-volume/earnings-language/
  // appstore-rankings/github-activity/crop-conditions/vix-term-structure/
  // nrc-reactor-status/13f-holdings above — this exact gap was named as a
  // runner-up candidate by the 2026-08-15 finra_short_volume retest
  // session's own NEXT notes). Reuses the latestEuMacro() cache
  // /api/data/eu-macro already uses — no new computation, no new poller
  // (bootEuMacroPoll() already called earlier). REGIME INPUT feed only
  // (same framing as fredMacro, never a direct signal) — unlike that
  // cluster there is no restricted-license series to filter here, all 5
  // curated series are commercial-reuse-permitted-with-attribution per
  // euMacro.ts's own verified source-license workup, so the full snapshot
  // set is returned unfiltered. GATE 2 (does the term structure predict
  // forward returns) not attempted — RAW/regime-feature display only.
  app.get("/api/v1/stats/eu-macro", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestEuMacro();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/stats/eu-macro", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("stats/eu-macro", { count: hit.series.length, series: hit.series }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/eu-macro", status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/eu-macro", status: 500, tier: auth.tier });
    }
  });

  // FRED macro regime cluster keyed mirror — same "shipped-data-no-v1-API"
  // sweep as the eu-macro block above (this exact gap was this session's
  // own NEXT item (2): "FRED macro's own /api/v1 mirror is the same-shape
  // gap this session's pick fills for its European sibling"). Reuses
  // buildMacroPayload(latestFredSeries()) — the SAME function
  // /api/data/macro already calls — so the 3 third-party-copyrighted
  // series (VIXCLS/BAMLH0A0HYM2/UMCSENT) are excluded here exactly as they
  // are there; no new filtering logic. UNLIKE eu-macro, this root is
  // itself key-gated server-side (FRED_API_KEY) — same posture as the
  // crop-conditions/NASS mirror above, a disabled server surfaces that
  // honestly as 503, not a confusing empty 200. GATE 2 (does the term
  // structure predict forward returns) not attempted — RAW/regime-feature
  // display only, same framing as eu-macro.
  app.get("/api/v1/stats/fred-macro", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      if (!fredEnabled()) {
        res.status(503).json({ error: "root disabled — FRED_API_KEY not configured server-side" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/stats/fred-macro", status: 503, tier: auth.tier });
        return;
      }
      const payload = buildMacroPayload(latestFredSeries());
      if (!payload) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/stats/fred-macro", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("stats/fred-macro", { count: payload.series.length, series: payload.series }, payload.time));
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/fred-macro", status: 200, tier: auth.tier });
    } catch (e: any) {
      res.status(500).json({ error: e?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/stats/fred-macro", status: 500, tier: auth.tier });
    }
  });

  // ClinicalTrials.gov change-event keyed mirror (same "shipped-data-no-v1-API"
  // sweep). Reuses latestClinicalTrials() + the identity-only ticker annotate
  // /api/data/clinical-trials already uses — no new poller or computation.
  // Public-domain US federal data, resell ok. RAW: gate-2 is locked.
  app.get("/api/v1/data/clinical-trials", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestClinicalTrials();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/clinical-trials", status: 503, tier: auth.tier });
        return;
      }
      const events = annotateWithTicker(hit.events, loadSponsorIndex());
      res.json(v1Envelope("data/clinical-trials", { from_saved: hit.fromSaved || undefined, tracked: hit.tracked, count: events.length, events }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/clinical-trials", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/clinical-trials", status: 500, tier: auth.tier });
    }
  });

  // FDA binary-event calendar keyed mirror (same "shipped-data-no-v1-API"
  // sweep). Reuses latestFdaEvents() — the cache /api/data/fda-events
  // already serves; no new poller. Public-domain US federal data, resell ok.
  // RAW: gate 2 never attempted; no PDUFA dates (21 CFR 314.430).
  app.get("/api/v1/data/fda-events", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestFdaEvents();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first FDA poll in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/fda-events", status: 503, tier: auth.tier });
        return;
      }
      const events = servedFdaEvents(hit.events);
      res.json(v1Envelope("data/fda-events", { count: events.length, more_approvals: hit.moreApprovals === true, events }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/fda-events", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/fda-events", status: 500, tier: auth.tier });
    }
  });

  // Treasury auction results keyed mirror (same "shipped-data-no-v1-API"
  // sweep). Reuses latestAuctions() — the cache /api/data/treasury-auctions
  // already serves; no new poller. Public-domain US Treasury data, resell ok.
  // RAW: gate 2 never attempted; no tail metric (WI quotes are paid data).
  app.get("/api/v1/data/treasury-auctions", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestAuctions();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first Treasury auction poll in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/treasury-auctions", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/treasury-auctions", { count: hit.auctions.length, auctions: hit.auctions }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/treasury-auctions", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/treasury-auctions", status: 500, tier: auth.tier });
    }
  });

  // CBP border wait times keyed mirror (same sweep). Reuses
  // latestBorderWaits() — the cache /api/data/border-waits already serves;
  // no new poller. Public-domain CBP data, resell ok. RAW: gate 2 not tested.
  app.get("/api/v1/data/border-waits", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestBorderWaits();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first border-wait poll in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/border-waits", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/border-waits", { count: hit.obs.length, note: "hourly snapshot per lane class; status strings as published (localized by CBP's serving region), join on port_number; null delay = not published, never zero; raw, the freight-delay hypothesis is gate-locked and untested", waits: hit.obs }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/border-waits", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/border-waits", status: 500, tier: auth.tier });
    }
  });

  // FMCSA out-of-service orders keyed mirror (same sweep). Reuses
  // latestOosOrders() — the cache /api/data/fmcsa-oos already serves; no
  // new poller. Public-domain FMCSA data, resell ok. RAW: gate 2 not tested.
  app.get("/api/v1/data/fmcsa-oos", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestOosOrders();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first FMCSA out-of-service poll in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/fmcsa-oos", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/fmcsa-oos", { from_saved: hit.fromSaved || undefined, count: hit.obs.length, note: "trailing-45-day window, polled every 6h; status and rescind_date as published; an order rescinded after it ages out of the window is not re-observed; raw, the aggregate-volume hypothesis is gate-locked and untested", orders: hit.obs }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/fmcsa-oos", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/fmcsa-oos", status: 500, tier: auth.tier });
    }
  });

  // STB EP724 weekly rail carloads keyed mirror (same sweep). Reuses
  // railTrafficView() — static session-run archive, so no warming-up state.
  // Public-domain STB data, resell ok. GATE 1 passed, GATE 2 REJECTED
  // 2026-09-28; RAW levels only, no predictive claim.
  app.get("/api/v1/data/rail-traffic", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const v = railTrafficView();
      res.json(v1Envelope("data/rail-traffic", {
        latestWeek: v.latestWeek,
        priorWeek: v.priorWeek,
        weeksArchived: v.weeksArchived,
        railroadsReporting: v.railroadsReporting,
        systemLatestWeekCarloads: v.systemLatestWeekCarloads,
        systemIntermodalLatestWeekCarloads: v.systemIntermodalLatestWeekCarloads,
        systemNonIntermodalLatestWeekCarloads: v.systemNonIntermodalLatestWeekCarloads,
        archiveBuiltAt: v.archiveBuiltAt,
        note: "raw self-reported weekly carloads summed across 7 Class I railroads (interchange can double-count: an activity measure, not a national total); gate 1 passed, gate 2 rejected 2026-09-28, no predictive claim",
        commodities: v.commodities,
        railroads: v.railroads,
      }));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/rail-traffic", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/rail-traffic", status: 500, tier: auth.tier });
    }
  });

  // Treasury Daily Statement keyed mirror (same sweep). Reuses latestDts()
  // — the cache /api/data/dts already serves; no new poller. Public-domain
  // Treasury data, resell ok. RAW: gate 2 not tested.
  app.get("/api/v1/data/dts", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestDts();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first DTS poll in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/dts", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/dts", { record_date: hit.record_date, count: hit.rows.length, note: "daily TGA deposits/withdrawals by category, $ millions as published (~1-2 business-day lag); raw, the payroll-nowcast hypothesis is gate-locked and untested", lines: hit.rows }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/dts", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/dts", status: 500, tier: auth.tier });
    }
  });

  // CFTC Traders in Financial Futures keyed mirror (same sweep). Reuses
  // latestTff() — the cache /api/data/tff already serves; no new poller.
  // Public-domain CFTC data, resell ok. RAW: gate 2 was run and KILLED
  // (signal_ladder.json cftc_tff_positioning) — the tool text says so.
  app.get("/api/v1/data/tff", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestTff();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first TFF poll in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/tff", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/tff", { report_date: hit.report_date, count: hit.rows.length, note: "weekly financial-futures positioning by trader category (Tuesday as-of, Friday publish); futures-ONLY report; raw positioning, no predictive claim (gate 2 killed)", markets: hit.rows }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/tff", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/tff", status: 500, tier: auth.tier });
    }
  });

  // FDIC bank failures keyed mirror (same "shipped-data-no-v1-API" sweep as
  // fred-macro/eu-macro/nrc-reactor-status/crop-conditions above — one of
  // four gate1_pass roots the 2026-08-23 PRODUCT session survey found still
  // missing one; DTCC swaps/fleet-utilization/gnss-integrity-signal are the
  // other three, queued as their own PRs, see research/experiments.md).
  // Reuses the latestFailures() cache /api/data/bank-failures already uses
  // — no new computation, no new poller. Public-domain US federal data
  // (FDIC Bank Data API), resell ok — same class as crop-conditions/NRC/
  // eu-macro/fred-macro, unlike the OCC/Cboe/issuer-authored conditional
  // streams.
  app.get("/api/v1/data/bank-failures", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestFailures();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/bank-failures", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/bank-failures", { from_saved: hit.fromSaved || undefined, count: hit.failures.length, failures: hit.failures }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/bank-failures", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/bank-failures", status: 500, tier: auth.tier });
    }
  });

  // GNSS integrity signal keyed mirror — same "shipped-data-no-v1-API" sweep
  // as bank-failures/fred-macro/eu-macro/etc. above, but this is the FIRST
  // GATE 2 (SIGNAL)-passed root to get a v1 mirror rather than a still-
  // gate-1/gate-2-unattempted RAW stream (datacore/signal_ladder.json,
  // gnss_integrity_adsb, current_gate 2, status gate2_pass). Reuses the
  // existing gnssSignalCache the raw /api/data/gnss-integrity-signal route
  // already populates via its own 10-min poller — no new computation, no new
  // poller, same discipline as every other mirror in this sweep. Aircraft-
  // archive-derived, same ODbL share-alike lineage as tracks/aircraft — the
  // module's own LICENSE_NOTE additionally requires any SOLD surface to
  // derive from adsb.lol data alone (MONETIZATION TRIPWIRE condition on this
  // root); server/providerCompliance.ts enforces adsb.lol stays primary
  // while billing is inactive, unchanged by this endpoint.
  app.get("/api/v1/data/gnss-integrity-signal", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      if (!gnssSignalCache) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/gnss-integrity-signal", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/gnss-integrity-signal", gnssSignalCache.data, gnssSignalCache.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/gnss-integrity-signal", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/gnss-integrity-signal", status: 500, tier: auth.tier });
    }
  });

  // DTCC SBSDR equity swaps keyed mirror — same "shipped-data-no-v1-API"
  // sweep as bank-failures/gnss-integrity-signal above (session #14's own
  // queue named DTCC swaps and fleet-utilization as the two remaining gaps).
  // Reuses the existing latestDtcc() cache the raw /api/data/dtcc-swaps
  // route already populates via bootDtccSwapsPoll() above — no new
  // computation, no new poller. GATE 1 (DATA) PASSED (datacore/
  // signal_ladder.json, dtcc_sbsdr_equity_swaps, gate1_pass); the
  // large-notional-clustering SIGNAL hypothesis stays gate-2-locked. Not US
  // government work product (submitted by reporting swap participants) —
  // conditional resell, same posture as OCC/Cboe.
  app.get("/api/v1/data/dtcc-swaps", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestDtcc();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/dtcc-swaps", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/dtcc-swaps", {
        file_date: hit.fileDate,
        source_date: hit.sourceDate,
        us_underlier_rows_today: hit.usRows,
        new_rows_archived: hit.newRows,
        total_archived: hit.totalArchived,
        source_days: dtccSourceDaysSummary(),
        cap_marks: dtccCapMarksSummary(),
        notional_cap_usd: DTCC_NOTIONAL_CAP_USD,
        notional_mix: hit.notionalMix,
        top_rows: hit.topRows.map((r) => ({
          dissemination_id: r.disseminationId,
          action_type: r.actionType,
          event_timestamp: r.eventTimestamp,
          effective_date: r.effectiveDate,
          notional_amount: r.notionalAmountLeg1,
          notional_capped: r.notionalCappedLeg1 === true,
          notional_currency: r.notionalCurrencyLeg1,
          underlier_id: r.underlierId,
          underlier_id_source: r.underlierIdSource,
          underlier_name: r.underlierName,
        })),
      }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/dtcc-swaps", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/dtcc-swaps", status: 500, tier: auth.tier });
    }
  });

  // Corporate-fleet utilization keyed mirror — the last of the two
  // "shipped-data-no-v1-API" gaps session #14 named (DTCC swaps closed
  // above). Reads the same held series the RAW
  // /api/data/fleet-utilization route serves (built in the background by
  // aircraftArchiveWarm.ts) — no computation of its own. GATE 1 (join accuracy) PASSED 2026-07-05
  // (20/20 stratified hexes matched an independent adsbdb registration
  // exactly, experiments.md v1.0.120) — GATE 2 (utilization x earnings) not
  // attempted, so this stays descriptive, never a trading signal. Same
  // ODbL share-alike lineage as tracks/aircraft and gnss-integrity-signal
  // (both derived from the same adsb.lol-sourced position archive) — the
  // MONETIZATION TRIPWIRE condition on that lineage (a sold surface must
  // derive from adsb.lol alone) applies here unchanged.
  app.get("/api/v1/data/fleet-utilization", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const held = peekFleetSeries();
      if (!held) {
        sendWarming(res);
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/fleet-utilization", status: 503, tier: auth.tier });
        return;
      }
      const { series, as_of, coverage } = held;
      const top = topCount(req.query.top, 50, 200);
      const kept = servedOwners(series).slice(0, top);
      res.json(v1Envelope("data/fleet-utilization", {
        owners_total: series.length,
        count: kept.length,
        note: "owners are FAA registrants (trustee/leasing entities hide beneficial owners); airborne hours are LOWER BOUNDS under adaptive archive sampling; weeks without coverage are absent, not zero; single-airframe registrants excluded (top= caps at 200); `coverage` is the archive-wide coverage index per week and its breaks — weeks either side of a break do not compare",
        coverage,
        owners: kept,
      }, as_of ? Date.parse(as_of) : undefined));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/fleet-utilization", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/fleet-utilization", status: 500, tier: auth.tier });
    }
  });

  // SEC EDGAR Form 4 (insider transactions) keyed mirror — closes the
  // "shipped-data-no-v1-API" gap this sweep has repeatedly closed (see
  // DTCC-swaps/fleet-utilization above), the last one found by this
  // session's own audit against datacore/signal_ladder.json's gate1_pass
  // roots. Reuses the existing latestForm4Filings() cache the RAW
  // /api/data/insider route already populates via bootForm4Poll() above —
  // no new fetch, no new poller. GATE 1 (DATA) PASSED
  // (server/edgarForm4.test.ts, every field hand-checked against filed
  // XML). NOT a trading signal — the buy-clustering hypothesis this same
  // parser feeds was GATE 2 KILLED in both directions (datacore/
  // signal_ladder.json, sec_form4_insider_clustering). Filings are
  // submitted by the reporting insider/issuer, not SEC-authored —
  // conditional resell like earnings-language/13F-holdings.
  app.get("/api/v1/data/insider", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestForm4Filings();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first poll in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/insider", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/insider", {
        count: hit.filings.length,
        filings: hit.filings,
      }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/insider", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/insider", status: 500, tier: auth.tier });
    }
  });

  // SEC Form 4 accumulated filing-history keyed mirror — the multi-day
  // companion to /api/v1/data/insider above (that endpoint mirrors only the
  // latest poll cache; this one mirrors /api/data/insider/history's
  // accumulated archive, windowed by from/to and paged by whole archive
  // days since 2026-11-12). Reuses the same form4History() reader as the
  // preview route — no new fetch, no new computation. Same
  // underlying pipeline and license as data/insider (GATE 1 PASSED, GATE 2
  // KILLED in both directions on the buy-clustering hypothesis), so this
  // reuses the "data/insider" LICENSE_MARKS entry rather than adding a new,
  // duplicate one for the same filings under a different window.
  app.get("/api/v1/data/insider-history", async (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      // Same windowed/paged reader as the RAW preview route (from/to/limit or
      // filed_from/filed_to, truncated + next cursor) — a keyed customer must
      // never again receive five archive days labelled 90.
      res.json(v1Envelope("data/insider", await form4History(req.query as Record<string, unknown>)));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/insider-history", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/insider-history", status: 500, tier: auth.tier });
    }
  });

  // Wikimedia pageviews attention proxy keyed mirror — closes the last
  // "shipped-data-no-v1-API" gap found by session #25's own audit against
  // datacore/signal_ladder.json's gate1_pass roots (wikimedia_pageviews_attention).
  // Reuses the existing latestAttention() cache the RAW /api/data/attention
  // route already populates via bootAttentionPoll() above — no new fetch,
  // no new poller. GATE 1 (DATA) PASSED 2026-08-18; GATE 2 (spike leads
  // forward volume) PASSED 2026-09-04 for small/mid-cap names net of a
  // same-day-8-K control (see datacore/signal_ladder.json). This route
  // still serves RAW daily views only, no spike/z-score/signal claim — the
  // interpreted signal now has its own dedicated surface,
  // /api/data/wiki-attention-signal (server/wikiAttentionSignal.ts,
  // shipped this session); a v1 keyed mirror of THAT endpoint, matching
  // gnss-integrity-signal's own v1 mirror, is still a separate future
  // PRODUCT step, not implied by the ladder promotion.
  // Computed by Wikimedia itself from server logs, CC0 — freely resellable,
  // unlike the issuer-authored insider/13F/earnings-language mirrors above.
  app.get("/api/v1/data/attention", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestAttention();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first poll in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/attention", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/attention", {
        date: hit.day.date,
        seed_size: Object.keys(WIKI_ARTICLES).length,
        count: hit.day.tickers.length,
        note: "RAW daily user pageviews for a curated ticker->article seed; an attention PROXY — this endpoint deliberately stays RAW-only even though ladder gate 2 (volume channel) has passed, see /api/data/wiki-attention-signal for the interpreted signal",
        tickers: hit.day.tickers,
      }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/attention", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/attention", status: 500, tier: auth.tier });
    }
  });

  // Wikimedia attention accumulated history keyed mirror — the multi-day
  // companion to /api/v1/data/attention above (that endpoint mirrors only
  // the latest poll cache; this one mirrors /api/data/attention/history's
  // two modes). Reuses lookupTickerHistory()/readAggregateHistory()/
  // latestAttention() directly — no new fetch, no new computation. Same
  // GATE 1 PASSED / GATE 2 NOT-ATTEMPTED status and the same freely-
  // resellable posture as data/attention, so this reuses that
  // LICENSE_MARKS entry rather than forking a duplicate one. Same shape as
  // the insider-history/cot-history/short-volume-history companions this
  // sweep already shipped.
  app.get("/api/v1/data/attention-history", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    const days = Math.min(90, Math.max(1, parseInt(String(req.query.days || "30"), 10) || 30));
    const ticker = typeof req.query.ticker === "string" ? req.query.ticker.trim() : "";
    try {
      if (ticker) {
        const series = lookupTickerHistory(ticker, days, undefined);
        res.json(v1Envelope("data/attention", {
          ticker: ticker.toUpperCase(),
          article: WIKI_ARTICLES[ticker.toUpperCase()] ?? null,
          days,
          count: series.length,
          note: series.length ? undefined
            : (WIKI_ARTICLES[ticker.toUpperCase()]
                ? "no rows for this ticker in the archived window yet"
                : "ticker not in the curated seed"),
          series,
        }));
      } else {
        res.json(v1Envelope("data/attention", {
          days,
          today: latestAttention()?.day ?? null,
          trend: readAggregateHistory(days, undefined),
          note: "seed-total daily pageviews across the curated ticker->article panel (null on a day when a ticker is missing); pass ?ticker=TICKER for that ticker's own series",
        }));
      }
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/attention-history", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/attention-history", status: 500, tier: auth.tier });
    }
  });

  // Wikimedia attention SIGNAL keyed mirror — the SECOND gate2_pass root to
  // get a v1 mirror (after data/gnss-integrity-signal). Reuses
  // computeWikiAttentionSignal() directly, same as the RAW
  // /api/data/wiki-attention-signal route above — cheap/local/synchronous
  // (~23 tickers x <=91 rows), no eager-poller cache needed unlike gnss's
  // multi-day AIS scan, so there is no warming-up state to report.
  app.get("/api/v1/data/wiki-attention-signal", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const summary = computeWikiAttentionSignal();
      res.json(v1Envelope("data/wiki-attention-signal", summary, Date.parse(summary.generated_at)));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/wiki-attention-signal", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/wiki-attention-signal", status: 500, tier: auth.tier });
    }
  });

  // CFTC COT keyed mirror — closes a "gate1-passed, no /api/v1 mirror" gap
  // this sweep's own prior audits missed: they pattern-matched literally on
  // status "gate1_pass" and skipped roots whose ladder status had already
  // moved on to gate2_pending/gate2_fail even though gate 1 (DATA) stayed
  // passed (datacore/signal_ladder.json cftc_cot_positioning; same true gap
  // shape found this session for finra_short_volume/usaspending_contracts/
  // gem_methane_plume_proximity, left queued). Reuses the existing
  // latestCot() cache the RAW /api/data/cot route already populates — no
  // new fetch, no new poller, no new computation.
  app.get("/api/v1/data/cot", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestCot();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/cot", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/cot", {
        report_date: hit.report_date,
        count: hit.rows.length,
        note: "weekly positioning by trader category (Tuesday as-of, Friday publish); futures-ONLY report; GATE 2's first-pass screen killed the positioning-extreme mean-reversion hypothesis on GLD/CORN/SPY/QQQ/TLT/SLV, and its one nominal survivor (USO) fails the Bonferroni multi-comparison bar — RAW display only, not a trading signal",
        markets: hit.rows,
      }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/cot", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/cot", status: 500, tier: auth.tier });
    }
  });

  // CFTC COT accumulated weekly-archive keyed mirror — closes the same
  // "gate1-passed, no /history companion" gap the SEC Form 4 insider-history
  // mirror closed (v1.0.813): /api/v1/data/cot above only ever wraps the
  // latest poll (latestCot()); this wraps the RAW /api/data/cot/history
  // route's three modes (default trend, ?q= market search, ?code= one
  // market's multi-week series) verbatim, reusing readCotAggregateHistory/
  // lookupMarketHistory/searchCotMarkets directly — no new fetch, no new
  // computation. Same license mark as data/cot (not a separate root).
  app.get("/api/v1/data/cot-history", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    const weeks = Math.min(90, Math.max(1, parseInt(String(req.query.weeks || "26"), 10) || 26));
    const q = typeof req.query.q === "string" ? req.query.q.trim() : "";
    const code = typeof req.query.code === "string" ? req.query.code.trim() : "";
    try {
      let payload: Record<string, unknown>;
      if (code) {
        const series = lookupMarketHistory(code, weeks, undefined);
        payload = {
          code: code.toUpperCase(),
          weeks,
          count: series.length,
          note: series.length ? undefined : "no rows for this contract code in the archived window (typo, or the archive hasn't seen this market's report_date yet)",
          series,
        };
      } else if (q) {
        const matches = searchCotMarkets(q, undefined);
        payload = {
          query: q,
          matches,
          note: matches.length
            ? "matched against the newest archived week only; pass the returned code to ?code= for its multi-week series"
            : "no market in the newest archived week matches this name or code",
        };
      } else {
        payload = {
          weeks,
          today: latestCot(),
          trend: readCotAggregateHistory(weeks, undefined),
          note: "seed-wide total open interest + market count per archived week; pass ?q=NAME to search markets or ?code=CODE for one market's series",
        };
      }
      res.json(v1Envelope("data/cot", payload));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/cot-history", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/cot-history", status: 500, tier: auth.tier });
    }
  });

  // USAspending federal contract-award transactions keyed mirror — closes
  // the same "gate1-passed, no /api/v1 mirror" gap the COT mirror above
  // closed (this sweep's own audits named usaspending_contracts alongside
  // finra_short_volume/gem_methane_plume_proximity as the remaining gaps —
  // see the COT mirror's comment). Reuses the existing latestContracts()
  // cache the RAW /api/data/contracts route already populates — no new
  // fetch, no new poller, no new computation.
  app.get("/api/v1/data/contracts", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestContracts();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/contracts", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/contracts", {
        count: hit.txns.length,
        ...contractsPart(hit.txns),
        note: "contracts A-D, |Transaction Amount| >= $25,000; `contracts` holds the largest by size, at most 500 (`returned`), out of `total` held; action_date (ad) is the signature date, not the event date — rt (as-seen date) is the only honest event date, and DoD/USACE awards publish ~90 days late. GATE 2 (award/market-cap ratio predicts better small-cap forward returns) was REJECTED 2026-08-15 — RAW display only, not a trading signal. tkr:null rows are unmatched and must be skipped, never guessed.",
      }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/contracts", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/contracts", status: 500, tier: auth.tier });
    }
  });

  // FINRA Reg SHO daily short-sale volume keyed mirror — closes the last
  // remaining "gate1-passed, no /api/v1 mirror" gap this sweep's own audits
  // named alongside usaspending_contracts/gem_methane_plume_proximity (see
  // the COT/contracts mirrors' comments above; usaspending_contracts closed
  // 2026-08-26). Reuses the existing latestShortVol() cache the RAW
  // /api/data/short-volume route already populates — no new fetch, no new
  // poller, no new computation.
  app.get("/api/v1/data/short-volume", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestShortVol();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/short-volume", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/short-volume", {
        date: hit.summary.date,
        symbols: hit.summary.symbols,
        agg_short_ratio: hit.summary.agg_short_ratio,
        floor_total_vol: hit.summary.floor_total_vol,
        top_cap: hit.summary.top_cap,
        note: "daily short-marked EXECUTION volume (a flow proxy — NOT short interest); top_ratio floors total volume at " +
              `${hit.summary.floor_total_vol.toLocaleString()} shares and caps at ${hit.summary.top_cap} symbols. GATE 2 (short-ratio extremes predict reversals) FAILED/INCONCLUSIVE across two pre-registered tests on the same window — RAW display only, not a trading signal.`,
        top_ratio: hit.summary.top_ratio,
      }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/short-volume", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/short-volume", status: 500, tier: auth.tier });
    }
  });

  // FINRA Reg SHO short-volume accumulated history keyed mirror — the
  // multi-day companion to /api/v1/data/short-volume above (that endpoint
  // mirrors only the latest poll cache; this one mirrors /api/data/
  // short-volume/history's two modes). Reuses readSummaryHistory()/
  // lookupSymbolHistory()/latestShortVol() directly — no new fetch, no new
  // computation. Same GATE 1 PASSED / GATE 2 FAIL-INCONCLUSIVE status and
  // the same conditional-resell posture as data/short-volume, so this
  // reuses that LICENSE_MARKS entry rather than forking a duplicate one.
  // Same shape as the insider-history/cot-history/earnings-language-history
  // companions this sweep already shipped.
  app.get("/api/v1/data/short-volume-history", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    const days = Math.min(90, Math.max(1, parseInt(String(req.query.days || "30"), 10) || 30));
    const symbol = typeof req.query.symbol === "string" ? req.query.symbol.trim() : "";
    try {
      if (symbol) {
        const series = lookupSymbolHistory(symbol, days);
        res.json(v1Envelope("data/short-volume", {
          symbol: symbol.toUpperCase(),
          days,
          count: series.length,
          note: series.length ? undefined : "no rows for this symbol in the archived window (delisted, not yet listed, or a typo)",
          series,
        }));
      } else {
        res.json(v1Envelope("data/short-volume", {
          days,
          today: latestShortVol()?.summary ?? null,
          trend: readSummaryHistory(days),
          note: "market-wide agg_short_ratio trend; this log started accumulating 2026-07-06 — pass ?symbol=TICKER for that ticker's own daily ratio series (at most the last 90 trading days on file)",
        }));
      }
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/short-volume-history", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/short-volume-history", status: 500, tier: auth.tier });
    }
  });

  // FINRA Query API consolidated short interest + Reg SHO threshold list
  // keyed mirror — closes the newest "shipped-data-no-v1-mirror" gap this
  // sweep's audits track: /api/data/short-interest has been live since
  // v1.0.207 and just got its /data client view (v1.0.806,
  // finraShortInterest.tsx) but never a keyed API mirror. Reuses the
  // existing latestFinraSi() cache the RAW route already populates — no
  // new fetch, no new poller, no new computation. Distinct root from
  // /api/v1/data/short-volume above: SETTLEMENT POSITIONS (semi-monthly),
  // not daily EXECUTION flow — the note field says so explicitly so an
  // agent consuming both tools never conflates them.
  app.get("/api/v1/data/short-interest", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestFinraSi();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/short-interest", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/short-interest", {
        settlement_date: hit.si?.settlement_date ?? null,
        si_records: hit.si?.records ?? 0,
        si: hit.si,
        threshold: hit.threshold,
        note: "SHORT INTEREST (settlement positions, ~T+9 semi-monthly publish) — distinct from /api/v1/data/short-volume (daily execution flow). " +
              "Leaderboards floor ADV/position/previous-position (stated in si.adv_floor/si.position_floor) to keep near-zero-base percent-change artifacts out; " +
              "threshold list here is FINRA's OTC side only. RAW display only, no predictive claim; GATE 2 not attempted.",
      }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/short-interest", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/short-interest", status: 500, tier: auth.tier });
    }
  });

  // FINRA Query API ATS venue summaries keyed mirror — the second RAW
  // route the finra_query_cluster BUILT root backs (queued NEXT note,
  // v1.0.808 session): weekly + monthly per-symbol ATS/OTC leaderboards
  // + monthly per-venue block-trading ranks. Reuses the existing
  // latestFinraAts() cache the RAW /api/data/ats-summary route already
  // populates — no new fetch, no new poller, no new computation.
  // Distinct root from /api/v1/data/short-interest above: venue/
  // execution composition, not settlement positions.
  app.get("/api/v1/data/ats-summary", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = latestFinraAts();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/ats-summary", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/ats-summary", {
        weekly: hit.weekly,
        monthly: hit.monthly,
        blocks: hit.blocks,
        note: "ATS/OTC venue volume composition — distinct from /api/v1/data/short-interest (settlement positions) and " +
              "/api/v1/data/short-volume (daily execution flow). weekly/monthly rank only *_SMBL (per-symbol, cross-firm) rows " +
              "— composition on each summary states every row type mixed in the source partition. tiers_covered states exactly " +
              "which FINRA tiers fed the reading; a partial-tier reading is never implied complete. RAW display only, no predictive claim; GATE 2 not attempted.",
      }, hit.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/ats-summary", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/ats-summary", status: 500, tier: auth.tier });
    }
  });

  // GEM methane-plume x extraction-registry proximity keyed mirror — closes
  // the last remaining "gate1-passed, no /api/v1 mirror" gap this sweep's
  // own audits named (see the COT/contracts/short-volume mirrors' comments
  // above; usaspending_contracts and finra_short_volume both closed
  // 2026-08-26). Reuses the existing cachedGemMethaneProximity() cache the
  // RAW /api/data/methane-plumes route already populates — no new fetch, no
  // new poller, no new computation. gate2_fail per datacore/
  // signal_ladder.json (2(a)/(b) shipped, 2(c) ran and FAILed on a small
  // data-limited sample, 2(d) unsourced) — same RAW-display-only posture
  // the route's own comment above already states.
  app.get("/api/v1/data/methane-plumes", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = cachedGemMethaneProximity();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/methane-plumes", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/methane-plumes", {
        count: hit.plumes.length,
        matchedCount: hit.matchedCount,
        ambiguousCount: hit.ambiguousCount,
        note: "satellite methane-plume detections joined to the nearest catalogued GEM oil/gas-extraction or coal-mine "
          + `asset within ${MATCH_RADIUS_KM}km (null when nothing catalogued is that close). nearestAsset is a geometric `
          + "proximity fact, not a confirmed emissions attribution. GATE 2(a)/(b) (proximity join, repeat-detection rate) "
          + "shipped; GATE 2(c) (same-universe base rate) was run and FAILed at all 3 horizons, but on a small "
          + "single-name-dominated sample (N=32, data-availability-limited, not a clean kill); GATE 2(d) "
          + "(disclosed-intensity match) is unsourced — RAW display only, not a trading signal.",
        plumes: hit.plumes,
      }));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/methane-plumes", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/methane-plumes", status: 500, tier: auth.tier });
    }
  });

  // GEM Global Coal Terminals Tracker keyed mirror — closes the same
  // "shipped-data-no-v1-API" gap the coal_terminals PR's own filed NEXT(2)
  // named (research/experiments.md, 2026-09-22): the RAW /api/data/coal-
  // terminals route shipped with no /api/v1 mirror, same class of gap
  // dtcc-swaps/un-comtrade/gnss-integrity-signal already closed as their
  // own follow-up PRs. Reuses the existing cachedGemCoalTerminals() cache
  // the RAW route already populates — no new fetch, no new poller, no new
  // computation. Static reference dataset (re-ingested on GEM's ~2x/year
  // release cadence, not a live poll) so there is no warming_up cache-miss
  // state to model, same as the JODI/UN-Comtrade mirrors below. RAW
  // catalogued reference data, no predictive claim — global_energy_monitor
  // is a raw_only root (datacore/signal_ladder.json, current_gate 0).
  app.get("/api/v1/data/coal-terminals", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = cachedGemCoalTerminals();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/coal-terminals", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/coal-terminals", {
        count: hit.terminals.length,
        attribution: hit.attribution,
        license: hit.license,
        release: hit.release,
        note: "Port coal-handling terminals as catalogued by GEM: lifecycle status, terminal type "
          + "(imports/exports/domestic, or a mixed combination), product type, and stated capacity. "
          + "Locations/status as catalogued; no throughput, activity, or output claims.",
        terminals: hit.terminals,
      }));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/coal-terminals", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/coal-terminals", status: 500, tier: auth.tier });
    }
  });

  // GEM "Coal Mine Boundaries and Methane Sources" catalogued-geometry
  // keyed mirror — closes the same "shipped-data-no-v1-API" gap the
  // coal_terminals PR's own filed NEXT(1) named (research/experiments.md,
  // 2026-09-22 coal_terminals PRODUCT session's own NEXT: "coal-mine-
  // features (the sibling GEM raw overlay coal_terminals was itself
  // modeled on) also has no /api/v1 mirror yet"), same class of gap
  // dtcc-swaps/un-comtrade/gnss-integrity-signal/coal-terminals already
  // closed as their own follow-up PRs. Reuses the existing
  // cachedGemCoalMineFeatures() cache the RAW /api/data/coal-mine-features
  // route already populates — no new fetch, no new poller, no new
  // computation. Static reference dataset (re-ingested on GEM's ~2x/year
  // release cadence, not a live poll) so there is no warming_up cache-miss
  // state to model beyond the same null-cache 503 every sibling GEM
  // mirror already returns. RAW catalogued geometry, no predictive claim
  // — global_energy_monitor is a raw_only root (datacore/signal_ladder.json,
  // current_gate 0). attribution/license are hardcoded (not read off the
  // cache result) because CoalMineFeaturesResult carries no top-level
  // provenance object — same reasoning as the RAW /api/data/coal-mine-
  // features route above, which hardcodes the identical two strings.
  app.get("/api/v1/data/coal-mine-features", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = cachedGemCoalMineFeatures();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/coal-mine-features", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/coal-mine-features", {
        count: hit.features.length,
        attribution: "Global Energy Monitor",
        license: "CC BY 4.0",
        release: hit.buildVersion,
        note: "Mine boundary polygons, ventilation/degasification points, and other catalogued mine "
          + "infrastructure as researched and mapped by GEM. Locations/geometry as catalogued; no "
          + "activity, output, or emissions claims.",
        features: hit.features,
      }));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/coal-mine-features", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/coal-mine-features", status: 500, tier: auth.tier });
    }
  });

  // GEM "Global Iron Ore Mines Tracker" keyed mirror — closes the same
  // "shipped-data-no-v1-API" gap the iron_ore_mines PR's own filed NEXT(2)
  // named (research/experiments.md, 2026-09-23 iron_ore_mines PRODUCT
  // session), same class of gap coal-terminals/coal-mine-features already
  // closed as their own follow-up PRs. Reuses the existing
  // cachedGemIronOreMines() cache the RAW /api/data/iron-ore-mines route
  // already populates — no new fetch, no new poller, no new computation.
  // Static reference dataset (re-ingested on GEM's ~2x/year release cadence,
  // not a live poll) so there is no warming_up cache-miss state to model
  // beyond the same null-cache 503 every sibling GEM mirror already returns.
  // RAW catalogued reference data, no predictive claim — global_energy_
  // monitor is a raw_only root (datacore/signal_ladder.json, current_gate 0).
  app.get("/api/v1/data/iron-ore-mines", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = cachedGemIronOreMines();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/iron-ore-mines", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/iron-ore-mines", {
        count: hit.mines.length,
        attribution: hit.attribution,
        license: hit.license,
        release: hit.release,
        note: "Iron ore mines as catalogued by GEM: lifecycle operating status, and stated production "
          + "(2022-2024), design capacity, and reserve/resource tonnage. Locations/status/tonnage as "
          + "catalogued; no forecast, valuation, or trading signal.",
        mines: hit.mines,
      }));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/iron-ore-mines", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/iron-ore-mines", status: 500, tier: auth.tier });
    }
  });

  // GEM "Global Chemicals Inventory" keyed mirror — closes the last
  // "shipped-data-no-v1-API" gap named in the 2026-09-23 iron_ore_mines
  // PRODUCT session's own open_questions.md entry ("None of the three
  // newly-shipped registries has an /api/v1 keyed mirror yet either
  // ... a natural next follow-up PR for whichever registry a future
  // session picks, matching the established two-step route-then-mirror
  // precedent"). Reuses the existing cachedGemChemicals() cache the RAW
  // /api/data/chemicals route already populates — no new fetch, no new
  // poller, no new computation. Static reference dataset (re-ingested on
  // GEM's ~2x/year release cadence, not a live poll) so there is no
  // warming_up cache-miss state to model beyond the same null-cache 503
  // every sibling GEM mirror already returns. RAW catalogued reference
  // data, no predictive claim — global_energy_monitor is a raw_only root
  // (datacore/signal_ladder.json, current_gate 0).
  app.get("/api/v1/data/chemicals", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = cachedGemChemicals();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/chemicals", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/chemicals", {
        count: hit.plants.length,
        attribution: hit.attribution,
        license: hit.license,
        release: hit.release,
        note: "Chemical plants as catalogued by GEM: catalogued primary/secondary products and "
          + "primary feedstock family (coal / natural gas / petroleum-liquid / NGL / low-carbon / "
          + "other, as stated). Locations/feedstock as catalogued; no output, valuation, or trading "
          + "signal.",
        plants: hit.plants,
      }));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/chemicals", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/chemicals", status: 500, tier: auth.tier });
    }
  });

  // GEM "Global Iron and Steel Tracker" keyed mirror — the last of the 3
  // "cheapest" GEM-suite backlog registries (chemicals/iron_steel_plants/
  // iron_ore_mines) to get its /api/v1 mirror; chemicals and iron_ore_mines
  // above already closed theirs, iron_steel_plants was the one this backlog's
  // own filed NEXT named as the natural remaining pick (research/
  // experiments.md, 2026-09-24 chemicals-mirror PRODUCT session). Reuses the
  // existing cachedGemIronSteelPlants() cache the RAW /api/data/iron-steel-
  // plants route already populates — no new fetch, no new poller, no new
  // computation. Static reference dataset (re-ingested on GEM's ~2x/year
  // release cadence, not a live poll) so there is no warming_up cache-miss
  // state to model beyond the same null-cache 503 every sibling GEM mirror
  // already returns. RAW catalogued reference data, no predictive claim —
  // global_energy_monitor is a raw_only root (datacore/signal_ladder.json,
  // current_gate 0).
  app.get("/api/v1/data/iron-steel-plants", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = cachedGemIronSteelPlants();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/iron-steel-plants", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/iron-steel-plants", {
        count: hit.plants.length,
        attribution: hit.attribution,
        license: hit.license,
        release: hit.release,
        note: "Iron and steel plants as catalogued by GEM: primary production technology (blast "
          + "furnace/basic oxygen, direct-reduced-iron, electric-arc, or induction furnace, as "
          + "stated), product category, and lifecycle dates. Each plant's `units` array carries "
          + "its individual furnaces (from GEM's companion steel-unit-level release, joined by "
          + "plant id): furnace type (EAF/BOF/induction/open-hearth), lifecycle status, current "
          + "capacity (ttpa), and dates — 1,210 of 1,293 plants carry at least one joined unit, "
          + "3,554 units total. Locations/technology as catalogued; no forecast, valuation, or "
          + "trading signal.",
        plants: hit.plants,
      }));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/iron-steel-plants", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/iron-steel-plants", status: 500, tier: auth.tier });
    }
  });

  // GEM "Global LNG Carrier Tracker" (by shipyard) keyed mirror — closes the
  // last remaining "/api/v1 mirror" gap the 2026-09-24 lng-shipyards session's
  // own filed NEXT(2) named (research/experiments.md), matching the RAW-
  // route-then-mirror precedent every other GEM registry in this family
  // followed (coal-terminals/coal-mine-features/iron-ore-mines/chemicals/
  // iron-steel-plants). Reuses the existing cachedGemLngShipyards() cache the
  // RAW /api/data/lng-shipyards route already populates — no new fetch, no
  // new poller, no new aggregation. Static reference dataset (re-ingested on
  // GEM's ~2x/year release cadence, not a live poll), so there is no
  // warming_up cache-miss state to model beyond the same null-cache 503 every
  // sibling GEM mirror already returns. RAW catalogued reference data, no
  // predictive claim — global_energy_monitor is a raw_only root (datacore/
  // signal_ladder.json, current_gate 0). HONESTY NOTE carried through from
  // the RAW route: each row is a SHIPBUILDING YARD, not a vessel position —
  // the note field says so explicitly.
  app.get("/api/v1/data/lng-shipyards", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = cachedGemLngShipyards();
      if (!hit) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/lng-shipyards", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/lng-shipyards", {
        count: hit.shipyards.length,
        totalCarriers: hit.totalCarriers,
        attribution: hit.attribution,
        license: hit.license,
        release: hit.release,
        note: "LNG carrier SHIPBUILDING YARDS, not vessel positions — each point is where GEM's "
          + "tracked carriers were physically built, not where any vessel is today. Carrier counts "
          + "by lifecycle status (active / on order / proposed) and summed nameplate capacity as "
          + "catalogued; no output, valuation, or trading signal.",
        shipyards: hit.shipyards,
      }));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/lng-shipyards", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/lng-shipyards", status: 500, tier: auth.tier });
    }
  });

  // GEM "Production-Consumption of Met Coal & Iron Ore by Steel Industry"
  // keyed mirror — closes the last item on the GEM-suite "/api/v1 mirror"
  // backlog research/open_questions.md's 2026-09-24 entry named as the
  // natural next pick once steel_raw_materials shipped its RAW choropleth
  // route (chemicals/iron_steel_plants/iron_ore_mines/lng_shipyards mirrors
  // above already closed theirs). Reuses the existing
  // cachedGemSteelRawMaterials()/cachedSteelRawMaterialsGeoJSON() caches the
  // RAW /api/data/steel-raw-materials route already populates — no new
  // fetch, no new poller, no new join computation. Static reference dataset
  // (re-ingested on GEM's ~2x/year release cadence, not a live poll), so
  // there is no warming_up cache-miss state to model beyond the same
  // null-cache 503 every sibling GEM mirror already returns — checked on
  // both caches here since cachedSteelRawMaterialsGeoJSON() degrades to
  // null whenever the underlying balance-sheet load fails (its own degrade
  // contract, gemSteelRawMaterials.ts). RAW catalogued reference data, no
  // predictive claim — global_energy_monitor is a raw_only root
  // (datacore/signal_ladder.json, current_gate 0).
  // SHAPE NOTE carried through from the RAW route: this is the one GEM
  // mirror with no per-row coordinates — `balances` is a flat country-level
  // accounting sheet and `geojson`/`matched_countries`/`unmatched_countries`
  // carry the admin0-boundary choropleth join, field names matching the RAW
  // route exactly (not camelCased) so the two never disagree on shape.
  app.get("/api/v1/data/steel-raw-materials", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const hit = cachedGemSteelRawMaterials();
      const geo = cachedSteelRawMaterialsGeoJSON();
      if (!hit || !geo) {
        res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" });
        meterUsage({ key: auth.key, endpoint: "/api/v1/data/steel-raw-materials", status: 503, tier: auth.tier });
        return;
      }
      res.json(v1Envelope("data/steel-raw-materials", {
        count: hit.balances.length,
        attribution: hit.attribution,
        license: hit.license,
        release: hit.release,
        note: "National met-coal/iron-ore mining and pig-iron/DRI production-consumption balance, as "
          + "catalogued by GEM, one row per country. A country-level ACCOUNTING STATISTIC, not a "
          + "forecast, valuation, or trading signal. Countries with no polygon at this boundary "
          + "resolution (mostly micro-states/territories) still appear in `balances` but not on the "
          + "choropleth fill; countries with a polygon but no GEM record render as 'no data', never a "
          + "false zero — a reported 0 (most countries mine no iron ore) is GEM's own figure.",
        balances: hit.balances,
        geojson: geo.geo,
        matched_countries: geo.matched,
        unmatched_countries: geo.unmatched,
      }));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/steel-raw-materials", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/steel-raw-materials", status: 500, tier: auth.tier });
    }
  });

  // JODI World oil closing-stock levels keyed mirror — closes the same
  // "gate1-passed, no /api/v1 mirror" gap the COT/contracts/short-volume/
  // methane-plumes mirrors above closed (server/jodiOil.ts backs the RAW
  // /api/data/jodi-oil-stocks view this reuses verbatim). UNLIKE those four,
  // JODI's archive is a static, session-run file (scripts/jodi_oil.py,
  // monthly after JODI's ~19th release) rather than a live Railway poller,
  // so jodiOilStocksView() always has data once the file is checked in —
  // no warming_up cache-miss state to model. GATE 1 (DATA) passed
  // 2026-08-06 (reconciles against EIA within 1.2%); GATE 2 (SIGNAL) was
  // KILLED the same day (no pre-registered non-OECD stock-build comparison
  // cleared even an uncorrected 0.05 bar against BNO/USO forward returns) —
  // RAW self-reported closing-stock levels only, no predictive claim.
  app.get("/api/v1/data/jodi-oil-stocks", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const view = jodiOilStocksView();
      res.json(v1Envelope("data/jodi-oil-stocks", {
        product: view.product,
        archiveLatestPeriod: view.archiveLatestPeriod,
        seriesCount: view.seriesCount,
        countriesReporting: view.countriesReporting,
        note: view.note,
        rows: view.rows,
      }));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/jodi-oil-stocks", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/jodi-oil-stocks", status: 500, tier: auth.tier });
    }
  });

  // UN Comtrade bilateral goods-trade keyed mirror — closes the same
  // "gate1-passed, no /api/v1 mirror" gap the JODI mirror above closed
  // (server/unComtrade.ts backs the RAW /api/data/un-comtrade view this
  // reuses verbatim). Static, session-run archive (scripts/
  // un_comtrade_ingest.py) like JODI, not a live Railway poller — so
  // unComtradeView() always has data once the file is checked in, no
  // warming_up cache-miss state to model. GATE 1 (DATA) passed 2026-09-07
  // (every partner's CIF import value reconciles against FRED's
  // independent Census-Bureau customs-basis import series within a
  // stable, narrow offset band); GATE 2 (SIGNAL) not attempted — this
  // root was flagged too lagged for direct alpha, structural-thesis
  // input only. RAW self-reported trade levels only, no predictive claim.
  app.get("/api/v1/data/un-comtrade", (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const view = unComtradeView();
      res.json(v1Envelope("data/un-comtrade", {
        reporter: view.reporter,
        cmdCode: view.cmdCode,
        archiveLatestPeriod: view.archiveLatestPeriod,
        partnerCount: view.partnerCount,
        note: view.note,
        rows: view.rows,
      }));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/un-comtrade", status: 200, tier: auth.tier });
    } catch (e: unknown) {
      res.status(500).json({ error: (e as Error)?.message });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/un-comtrade", status: 500, tier: auth.tier });
    }
  });

  // US flight-restriction RECORD keyed mirror ((ab2), 2026-11-23). The same
  // bounded answer the public route /api/data/swim/notam/tfrs/history gives
  // (swimCapture.ts flightRestrictionHistoryAnswer): what appeared on and
  // left the FAA's public list, from our own 30-minute reads. No new read,
  // no new computation. The FAA's list is US government work (public
  // domain) and the record is our own compilation of it: resell ok. RAW:
  // no predictive claim, no ladder gate 2.
  app.get("/api/v1/data/flight-restrictions-history", async (req, res) => {
    const auth = requireApiKey(req, res);
    if (!auth) return;
    try {
      const body = await flightRestrictionHistoryAnswer(Date.now(), (req.query as Record<string, unknown>).days);
      res.json(v1Envelope("data/flight-restrictions-history", body, body.at));
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/flight-restrictions-history", status: 200, tier: auth.tier });
    } catch {
      res.status(500).json({ error: "the record could not be read" });
      meterUsage({ key: auth.key, endpoint: "/api/v1/data/flight-restrictions-history", status: 500, tier: auth.tier });
    }
  });

  // ENTITY DOSSIER v2 (ANALYST CONSOLE charter W5, research/console_charter.md)
  // — "click anything -> one panel": identity + cross-layer graph
  // neighborhood + related USAspending contracts (ticker-matched, the one
  // NEW join this route adds — see server/dossier.ts) + nearest strategic
  // sites + the LOCATION DOSSIER hazard cross-join (research/
  // location_context_engine.md's "layer of all layers" — nearby superfund
  // sites, EPA water violators, historical quakes, and nuclear tests, each
  // from its own already-cached layer, RAW/count-only), in one call. Pass
  // ?entity=<ticker|MMSI|CIK|facility id> for a graph-resolvable entity,
  // and/or ?lat=&lon= for point-anchored "nearest sites"/hazards (the only
  // signal available for entity kinds the graph doesn't model yet —
  // aircraft, fires, gauges, alerts, trains) and optional
  // ?radius_km= (default 50, capped at 200) for the hazard cross-join.
  // Neither entity nor lat/lon is required alone but at least one should be
  // passed for a non-empty result; an unresolvable entity or missing
  // coordinates degrades honestly (empty sections), never a 500. Same
  // warming_up honesty as /api/data/graph while the first graph build is
  // still in flight — hazard layers are served from their own independent
  // caches so they're available even before the graph finishes its first
  // build.
  app.get("/api/data/dossier", async (req, res) => {
    const entity = typeof req.query.entity === "string" ? req.query.entity : null;
    const lat = req.query.lat != null ? Number(req.query.lat) : null;
    const lon = req.query.lon != null ? Number(req.query.lon) : null;
    const hopsRaw = req.query.hops != null ? parseInt(String(req.query.hops), 10) : undefined;
    const radiusRaw = req.query.radius_km != null ? Number(req.query.radius_km) : undefined;
    const graph = cachedGraphSync();
    const anchorLat = lat != null && Number.isFinite(lat) ? lat : null;
    const anchorLon = lon != null && Number.isFinite(lon) ? lon : null;
    // FEMA flood-zone lookup is the one hazard source that isn't a pre-cached
    // bulk archive (it's a per-point spatial query against FEMA's own live
    // service, internally cached — see server/femaFlood.ts) so it's awaited
    // here rather than read synchronously like superfund/waterViolators;
    // buildDossier itself stays a pure/sync function over the resolved value.
    const floodZone = anchorLat != null && anchorLon != null ? await floodZoneAt(anchorLat, anchorLon) : null;
    // CDC/SEER county cancer-rate point-in-county lookup — same "per-point
    // spatial query against a free public service, internally cached" shape
    // as floodZone above (server/cdcCancer.ts's countyFipsAt), not a
    // pre-cached bulk archive; awaited here so buildDossier stays pure/sync.
    const cancerCounty = anchorLat != null && anchorLon != null ? await countyFipsAt(anchorLat, anchorLon) : null;
    res.set("Cache-Control", "public, max-age=300");
    const result = buildDossier(graph, {
      entity,
      lat: anchorLat,
      lon: anchorLon,
      hops: hopsRaw,
      radius_km: radiusRaw != null && Number.isFinite(radiusRaw) ? radiusRaw : undefined,
    }, {
      contracts: latestContracts()?.txns ?? null,
      superfund: latestSuperfund()?.sites ?? null,
      waterViolators: latestWaterViolators()?.violators ?? null,
      pfas: latestPfas().systems,
      quakes: (LAZY_TABLES.quakeHistory.get() as any).quakes ?? [],
      nuclearTests: (LAZY_TABLES.nuclearTests.get() as any).tests ?? [],
      floodZone,
      cancerCounty,
    });
    res.json(graph ? result : { ...result, warming_up: true, note: "first graph build in progress — nearest_sites/hazards still available, graph/contracts pending" });
  });

  // ── OpenWeatherMap global weather fields (Tier-1(b) global half) ─────────
  // Key stays server-side; tiles proxied + cached (free tier is 60 calls/min
  // — the shared cache bounds upstream to unique-tiles-per-TTL across all
  // visitors). Fresh-key honesty: OWM 401s until a new key activates (~2h),
  // classified "activating" with a retry note, never a hard error.
  const wxTileCache = makeTileCache<Buffer>(2000);
  let wxNegativeUntil = 0; // don't hammer OWM while the key activates
  let wxStatusCache: { at: number; data: any } | null = null;

  app.get("/api/data/weather/global/status", async (_req, res) => {
    if (wxStatusCache && Date.now() - wxStatusCache.at < 5 * 60_000) return res.json(wxStatusCache.data);
    const key = process.env.OPENWEATHERMAP_KEY || "";
    let http: number | null = null;
    if (key) {
      try {
        const r = await fetch(owmTileUrl("temp_new", 0, 0, 0, key));
        http = r.status;
      } catch { http = null; }
    }
    const status = classifyOwmStatus(http, !!key);
    const data = { status, note: owmStatusNote(status), attribution: "Weather data © OpenWeatherMap" };
    wxStatusCache = { at: Date.now(), data };
    res.json(data);
  });

  // Sampled weather grid (wind vectors + temperature labels). One shared
  // upstream burst per snapped-viewport bucket per 10-min TTL; minute guard
  // keeps the OWM free budget safe; stale beats spinner on guard trips.
  const wxGridCache = new Map<string, { at: number; data: any }>();
  let wxGridMinute = 0, wxGridMinuteCalls = 0;
  app.get("/api/data/weather/grid", async (req, res) => {
    const key = process.env.OPENWEATHERMAP_KEY || "";
    if (!key) return res.status(503).json({ status: "awaiting_key", note: owmStatusNote("awaiting_key") });
    const parts = String(req.query.bbox || "").split(",").map(Number);
    if (parts.length !== 4 || parts.some((v) => !Number.isFinite(v))) {
      return res.status(400).json({ error: "bbox=s,w,n,e required" });
    }
    const b = snapBbox(parts[0], parts[1], parts[2], parts[3]);
    const ck = bboxKey(b);
    const hit = wxGridCache.get(ck);
    if (hit && Date.now() - hit.at < GRID_TTL_MS) return res.json(hit.data);
    const minute = Math.floor(Date.now() / 60_000);
    if (minute !== wxGridMinute) { wxGridMinute = minute; wxGridMinuteCalls = 0; }
    const pts = gridPoints(b);
    if (wxGridMinuteCalls + pts.length > UPSTREAM_PER_MIN_GUARD) {
      if (hit) return res.json({ ...hit.data, stale: true }); // stale beats spinner
      return res.status(503).json({ status: "budget", note: "shared upstream budget exhausted this minute — retry shortly" });
    }
    wxGridMinuteCalls += pts.length;
    try {
      const samples: WeatherSample[] = [];
      const CONC = 8;
      for (let i = 0; i < pts.length; i += CONC) {
        const chunk = await Promise.all(pts.slice(i, i + CONC).map(async (p) => {
          try {
            const r = await fetch(owmPointUrl(p.la, p.lo, key));
            if (!r.ok) return null;
            return parseOwmPoint(p.la, p.lo, await r.json());
          } catch { return null; }
        }));
        for (const s of chunk) if (s) samples.push(s);
      }
      const data = {
        kind: "raw",
        source: "OpenWeatherMap current-weather point samples (Weather data © OpenWeatherMap)",
        note: `sampled grid — one observation per ~${spacingKm(b, pts.length)} km; arrows/labels never denser than the data`,
        spacing_km: spacingKm(b, pts.length),
        sampled: samples.length,
        points: samples,
      };
      if (wxGridCache.size > 200) wxGridCache.delete(wxGridCache.keys().next().value as string);
      wxGridCache.set(ck, { at: Date.now(), data });
      res.json(data);
    } catch (e: any) {
      res.status(502).json({ status: "error", note: e?.message || "grid fetch failed" });
    }
  });

  app.get("/api/data/wxtile/:layer/:z/:x/:y", async (req, res) => {
    const key = process.env.OPENWEATHERMAP_KEY || "";
    if (!key) return res.status(503).json({ status: "awaiting_key", note: owmStatusNote("awaiting_key") });
    const z = Number(req.params.z), x = Number(req.params.x), y = Number(req.params.y);
    const layer = req.params.layer;
    if (!validateWxTile(layer, z, x, y)) return res.status(400).json({ error: "bad tile request" });
    const ck = `${layer}/${z}/${x}/${y}`;
    const hit = wxTileCache.get(ck);
    if (hit) {
      res.setHeader("content-type", "image/png");
      res.setHeader("cache-control", "public, max-age=600");
      return res.end(hit);
    }
    if (Date.now() < wxNegativeUntil) {
      return res.status(503).json({ status: "activating", note: owmStatusNote("activating") });
    }
    try {
      const r = await fetch(owmTileUrl(layer as WxLayer, z, x, y, key));
      if (r.status === 401 || r.status === 403) {
        wxNegativeUntil = Date.now() + NEGATIVE_TTL_MS;
        wxStatusCache = null; // let the next status probe re-check
        return res.status(503).json({ status: "activating", note: owmStatusNote("activating") });
      }
      if (!r.ok) return res.status(502).json({ status: "error", note: owmStatusNote("error") });
      let buf = Buffer.from(await r.arrayBuffer());
      // v1.0.69: amplify the near-invisible 1.0-palette tiles once, here,
      // then cache the display-ready result (root cause in owmTiles.ts).
      try { buf = amplifyWeatherTile(buf, layer as WxLayer); } catch {}
      wxTileCache.set(ck, buf, TILE_TTL_MS);
      res.setHeader("content-type", "image/png");
      res.setHeader("cache-control", "public, max-age=600");
      res.end(buf);
    } catch {
      res.status(502).json({ status: "error", note: owmStatusNote("error") });
    }
  });

  // ── TAX ESTIMATOR ─────────────────────────────────────────────────────────
  // Account-aware capital-gains + income tax estimate. Takes a profile (filing
  // status, state rate, W-2/1099 income) + a list of realized trades and returns
  // a full breakdown (ST/LT, NIIT, state, wash sales, sheltered gains). Backed by
  // alphadesk's pure `tax_engine`. Payload is base64'd so the trade list passes
  // safely through argv. Estimate/education only — not tax advice.
  app.post("/api/tax/estimate", async (req, res) => {
    const body = req.body && typeof req.body === "object" ? req.body : {};
    const trades = Array.isArray(body.trades) ? body.trades : [];
    if (trades.length > 2000) {
      return res.status(400).json({ error: "Too many trades (max 2000)." });
    }
    const payload = Buffer.from(JSON.stringify(body)).toString("base64");
    const cwd = path.resolve(process.cwd(), "alphadesk");
    try {
      const { stdout } = await publicPython.run(null, () => execAsync(
        `python3 -m alphadesk taxes --payload "${payload}"`,
        { timeout: 30000, maxBuffer: 1024 * 1024 * 2, cwd }
      ));
      const out = stdout.trim();
      if (!out) return res.status(500).json({ error: "No output from tax engine." });
      return res.json(JSON.parse(out));
    } catch (err: any) {
      if (err instanceof PublicPythonBusy) return res.status(429).json({ error: err.message });
      console.error("[tax] estimate error:", err?.message || err);
      return res.status(500).json({ error: "Tax estimate failed." });
    }
  });

  // ── PRE-TRADE PLANNER ─────────────────────────────────────────────────────
  // Given a ticker + account value + risk-per-trade, fetches the live price and
  // realized vol and returns a sized trade plan: volatility-based stop, share
  // count, position value, and R-multiple targets. Backed by alphadesk's pure
  // `planner`. Plans only — it never places an order. Education, not advice.
  app.post("/api/plan", async (req, res) => {
    const body = req.body && typeof req.body === "object" ? req.body : {};
    const planned = normalizeSymbol(body.ticker);
    if (!planned) {
      return res.status(400).json({ error: "Invalid ticker symbol." });
    }
    const payload = Buffer.from(JSON.stringify({ ...body, ticker: toProviderSymbol(planned) })).toString("base64");
    const cwd = path.resolve(process.cwd(), "alphadesk");
    try {
      const { stdout } = await publicPython.run(null, () => execAsync(
        `python3 -m alphadesk plan --payload "${payload}"`,
        { timeout: 120000, maxBuffer: 1024 * 1024 * 2, cwd }
      ));
      const out = stdout.trim();
      if (!out) return res.status(500).json({ error: "No output from planner." });
      return res.json(JSON.parse(out));
    } catch (err: any) {
      if (err instanceof PublicPythonBusy) return res.status(429).json({ error: err.message });
      const said = engineSentence(err);
      if (said) return res.status(400).json({ error: said });
      console.error("[plan] error:", err?.message || err);
      return res.status(500).json({ error: "Trade plan failed." });
    }
  });

  // ── ETF BUILDER / ANALYZER ────────────────────────────────────────────────
  // Pulls ETF metadata (expense ratio, holdings, sector breakdown, active vs
  // passive heuristic, typical rebalance schedule) plus rich per-holding data
  // for the ETF Builder view. Backed by etf_analyzer.py which threads the
  // per-holding yfinance calls. Heavier than /api/analyze — give it 3min.
  app.get("/api/etf/:ticker", async (req, res) => {
    const asked = normalizeSymbol(req.params.ticker);
    const ticker = asked && toProviderSymbol(asked);

    if (!ticker) {
      return res.status(400).json({ error: "That isn't a symbol we can look up. Try one like AAPL, SPY or BRK.B." });
    }

    const scriptPath = path.resolve(process.cwd(), "etf_analyzer.py");

    try {
      const { stdout } = await publicPython.run(`etf ${ticker.toUpperCase()}`, () => execAsync(
        `python3 "${scriptPath}" "${ticker.toUpperCase()}"`,
        { timeout: 180000, maxBuffer: 1024 * 1024 * 4 }
      ), 5 * 60_000);

      const output = stdout.trim();
      if (!output) {
        return res.status(500).json({ error: "No output from ETF analyzer. Try again." });
      }

      const data = JSON.parse(output);
      return res.json(data);
    } catch (err: any) {
      if (err instanceof PublicPythonBusy) return res.status(429).json({ error: err.message });
      if (err.stdout) {
        try {
          const data = JSON.parse(err.stdout.trim());
          return res.status(400).json(data);
        } catch {}
      }
      return res.status(500).json({ error: "ETF analysis failed. Please check the ticker (must be an ETF, not a stock) and try again." });
    }
  });

  // ── DEBUG: raw Finnhub insider response ──────────────────────────────────
  // ALPHA AUDIT 2026-05-03 batch 5: diagnostic endpoint to figure out why
  // some tickers (e.g. NVDA) show empty insider data despite Finnhub
  // having Form 4 filings. Returns BOTH the raw API response and the
  // parsed result our production pipeline produces, so we can see whether
  // the issue is in the API (premium-gated, empty response) or in our
  // parser. Gated by DEBUG_ENABLED env var — should be 'true' on Railway
  // only while diagnosing, then unset.
  app.get("/api/debug/finnhub-insider/:ticker", async (req, res) => {
    if (process.env.DEBUG_ENABLED !== "true") {
      return res.status(403).json({
        error: "Debug endpoint disabled. Set DEBUG_ENABLED=true to enable.",
      });
    }

    const { ticker } = req.params;
    if (!ticker || !/^[A-Za-z.]{1,10}$/.test(ticker)) {
      return res.status(400).json({ error: "Invalid ticker symbol." });
    }

    const scriptPath = path.resolve(process.cwd(), "finnhub_data.py");

    try {
      const { stdout } = await execAsync(
        `python3 "${scriptPath}" "${ticker.toUpperCase()}" --raw insider`,
        { timeout: 30000, maxBuffer: 1024 * 1024 }
      );
      const output = stdout.trim();
      if (!output) {
        return res.status(500).json({ error: "No output from finnhub_data.py" });
      }
      const data = JSON.parse(output);
      return res.json(data);
    } catch (err: any) {
      if (err.stdout) {
        try {
          return res.status(400).json(JSON.parse(err.stdout.trim()));
        } catch {}
      }
      return res.status(500).json({
        error: "Debug fetch failed.",
        detail: String(err?.message || err).slice(0, 200),
      });
    }
  });

  // ── DEBUG: comprehensive ML pipeline diagnostics ──────────────────────────
  // ALPHA AUDIT 2026-05-04 batch 8: one-shot inspector for the full ML
  // process state. Returns environment (RSS, env vars, container memory),
  // filesystem state (model/feedback files), library versions, last
  // retrain status, and a static smoke test that walks through what a
  // retrain would do without actually retraining.
  //
  // Use case: ML retrain has been failing for 90+ hours with various
  // errors (NoneType, SIGKILL). Hitting this endpoint once gives us
  // every piece of state we need to diagnose without round-trips.
  //
  // Gated by DEBUG_ENABLED=true env var. Runs in a child process with
  // a 90-second timeout — the smoke test includes a tiny lightgbm fit
  // and a small bars fetch which can take 5-30s combined.
  app.get("/api/debug/ml-diagnostics", async (_req, res) => {
    if (process.env.DEBUG_ENABLED !== "true") {
      return res.status(403).json({
        error: "Debug endpoint disabled. Set DEBUG_ENABLED=true to enable.",
      });
    }

    const scriptPath = path.resolve(process.cwd(), "ml_diagnostics.py");

    try {
      const { stdout } = await execAsync(
        `python3 "${scriptPath}"`,
        { timeout: 90000, maxBuffer: 1024 * 1024 * 4 }
      );
      const output = stdout.trim();
      if (!output) {
        return res.status(500).json({ error: "No output from ml_diagnostics.py" });
      }
      const data = JSON.parse(output);
      return res.json(data);
    } catch (err: any) {
      // ml_diagnostics.py is designed to never raise — but if execAsync
      // itself fails (timeout, signal, etc.), surface the details so we
      // know what killed it. Mirror the fingerprint pattern from the
      // TIER3-ML-ERROR classifier.
      const _stderr = String(err?.stderr || "").slice(-400);
      const _stdout = String(err?.stdout || "").slice(-400);
      const _signal = err?.signal || "none";
      const _code = err?.code === undefined ? "?" : err.code;
      return res.status(500).json({
        error: "Diagnostics script failed at the process level.",
        process_state: {
          exit_code: _code,
          kill_signal: _signal,
          stderr_tail: _stderr,
          stdout_tail: _stdout,
        },
        hint:
          _signal === "SIGKILL"
            ? "Process was SIGKILL'd. With 8GB available this is likely the exec timeout (90s) firing — the diagnostics smoke test (lightgbm fit + bars fetch) ran longer than expected."
            : "See exit_code and stderr_tail for the cause.",
      });
    }
  });

  // ── System self-test (batch 11) ─────────────────────────────────────────────
  // ALPHA AUDIT 2026-05-06 batch 11: when you push new code, this endpoint
  // tells you whether each subsystem is wired up correctly. Verifies:
  //   - size-tier module produces expected values across equity tiers
  //   - get_adaptive_params overlays size-tier on top of regime correctly
  //   - size_portfolio uses tier max_positions (not hardcoded 8)
  //   - check_sector_correlation accepts the override kwarg
  //   - bot_engine top_10 includes the new factor breakdown / rank fields
  //   - tie-breaking refinement block is present in source
  //   - scan timings cache is reachable
  //
  // Returns 'overall: ok' if everything passes, 'degraded' if some warns,
  // 'broken' if any fails. Hit this after a deploy to confirm the new code
  // is actually running (vs the old version still cached).
  //
  // Owner only since 2026-12-27: it starts a Python process and names files.
  app.get("/api/bot/system-status", requireOwner, async (_req, res) => {
    const scriptPath = path.resolve(process.cwd(), "system_status.py");
    try {
      const { stdout } = await execAsync(
        `python3 "${scriptPath}"`,
        { timeout: 15000, maxBuffer: 1024 * 1024 * 2 }
      );
      const output = stdout.trim();
      if (!output) {
        return res.status(500).json({ error: "No output from system_status.py" });
      }
      return res.json(JSON.parse(output));
    } catch (err: any) {
      return res.status(500).json({
        error: "system-status script failed",
        detail: String(err?.message || err).slice(0, 200),
        stderr_tail: String(err?.stderr || "").slice(-300),
      });
    }
  });

  // ── Market snapshot (Polygon grouped daily) ───────────────────────────────
  app.get("/api/market-snapshot", async (req, res) => {
    const POLYGON_KEY = process.env.POLYGON_API_KEY || "";
    try {
      const yesterday = new Date(Date.now() - 86400000).toISOString().split('T')[0];
      const url = `https://api.polygon.io/v2/aggs/grouped/locale/us/market/stocks/${yesterday}?adjusted=true&apiKey=${POLYGON_KEY}`;
      const response = await fetch(url);
      const data: any = await response.json();

      if (!data.results) return res.json({ results: [] });

      const results = data.results
        .filter((r: any) => r.v > 50000 && r.c > 1 && r.T && !r.T.includes('.'))
        .map((r: any) => ({
          ticker: r.T,
          close: r.c,
          open: r.o,
          high: r.h,
          low: r.l,
          volume: r.v,
          change_pct: Number(((r.c - r.o) / r.o * 100).toFixed(2)),
          vwap: r.vw,
        }))
        .sort((a: any, b: any) => b.volume - a.volume)
        .slice(0, 500); // Cap to top 500 by volume to limit response size
      res.json({ results, date: yesterday, total: results.length });
    } catch (err) {
      console.error("[market-snapshot] Error:", err);
      res.status(500).json({ error: "Market snapshot failed" });
    }
  });

  // ── Polygon news ─────────────────────────────────────────────────────────────
  app.get("/api/news", async (req, res) => {
    const POLYGON_KEY = process.env.POLYGON_API_KEY || "";
    const wanted = req.query.ticker ? normalizeSymbol(req.query.ticker) : "";
    // Bug 32: validate ticker param
    if (wanted === null) return res.status(400).json({ error: "Invalid ticker" });
    const ticker = toProviderSymbol(wanted);
    try {
      const url = ticker
        ? `https://api.polygon.io/v2/reference/news?ticker=${encodeURIComponent(ticker)}&limit=20&apiKey=${POLYGON_KEY}`
        : `https://api.polygon.io/v2/reference/news?limit=20&apiKey=${POLYGON_KEY}`;
      const response = await fetch(url);
      const data = await response.json();
      res.json(data);
    } catch (err) {
      console.error("[news] Error:", err);
      res.status(500).json({ error: "News fetch failed" });
    }
  });

  // ── Alpaca Data Proxy (keeps API keys server-side) ──────────────────────────
  const ALPACA_KEY = process.env.ALPACA_KEY || "";
  const ALPACA_SECRET = process.env.ALPACA_SECRET || "";
  const alpacaHeaders = { "APCA-API-KEY-ID": ALPACA_KEY, "APCA-API-SECRET-KEY": ALPACA_SECRET };
  // 2026-07-20 [REPAIR]: feed selection + upstream-error detection live in
  // server/alpacaFeed.ts (with the regression test) — see that module for
  // why the sip default was a silent site-wide breakage.
  const ALPACA_DATA_FEED = resolveAlpacaFeed(process.env.ALPACA_DATA_FEED);

  // Market scanner data
  app.get("/api/market/scanner", async (_req, res) => {
    try {
      const [activeRes, moversRes] = await Promise.all([
        fetch("https://data.alpaca.markets/v1beta1/screener/stocks/most-actives?by=volume&top=100", { headers: alpacaHeaders }),
        fetch("https://data.alpaca.markets/v1beta1/screener/stocks/movers?top=50", { headers: alpacaHeaders }),
      ]);
      // each list is read on its own: one refusal (or an HTML error page) must not pass for "no movers today"
      const readList = async (r: Response): Promise<any> => {
        const body = await r.json().catch(() => null);
        const refused = body === null ? "no JSON" : alpacaErrorBody(r.status, body);
        if (refused) console.warn("[scanner] list not read:", refused);
        return refused ? null : body;
      };
      const active = await readList(activeRes);
      const movers = await readList(moversRes);
      const missing: string[] = [];
      if (!active) missing.push("active");
      if (!movers) missing.push("movers");

      const tickerSet = new Set<string>();
      (active?.most_actives || []).forEach((s: any) => tickerSet.add(s.symbol));
      (movers?.gainers || []).forEach((s: any) => tickerSet.add(s.symbol));
      (movers?.losers || []).forEach((s: any) => tickerSet.add(s.symbol));
      ["AAPL","MSFT","GOOGL","AMZN","TSLA","NVDA","META","AMD","NFLX","SPY","QQQ","DIS","BA","JPM","GS","V","MA","COIN","PLTR","SOFI"].forEach(t => tickerSet.add(t));

      const allTickers = Array.from(tickerSet).slice(0, 150);
      const stocks: any[] = [];
      const barTimes: unknown[] = [];
      let upstreamError: string | null = null;

      for (let i = 0; i < allTickers.length; i += 50) {
        const batch = allTickers.slice(i, i + 50).join(",");
        try {
          const snapRes = await fetch(`https://data.alpaca.markets/v2/stocks/snapshots?symbols=${batch}&feed=${ALPACA_DATA_FEED}`, { headers: alpacaHeaders });
          const snapData = await snapRes.json();
          const errMsg = alpacaErrorBody(snapRes.status, snapData);
          if (errMsg) { upstreamError = errMsg; continue; }
          for (const [ticker, snap] of Object.entries(snapData) as any) {
            const bar = snap.dailyBar || {};
            const prev = snap.prevDailyBar || {};
            const c = bar.c || 0;
            // no close for the day before is "not known", never a flat day
            const change = prev.c > 0 ? ((c - prev.c) / prev.c) * 100 : null;
            if (c > 1 && bar.v > 50000) {
              barTimes.push(bar.t);
              stocks.push({ ticker, close: c, open: bar.o || c, high: bar.h || c, low: bar.l || c, volume: bar.v || 0, vwap: bar.vw || c, change_pct: change === null ? null : Math.round(change * 100) / 100 });
            }
          }
        } catch (e) {
          upstreamError = e instanceof Error ? e.message : "price read failed";
        }
      }
      stocks.sort((a: any, b: any) => b.volume - a.volume);
      // Zero results WITH an upstream error is a dead feed, not an empty
      // market — tell the client so it can show a designed error state.
      if (stocks.length === 0 && upstreamError) {
        return res.status(502).json({ error: upstreamError, results: [], date: null });
      }
      if (upstreamError) missing.push("prices");
      res.json({ results: stocks, missing, feed: ALPACA_DATA_FEED, date: newestTradingDay(barTimes) });
    } catch (e: any) {
      res.status(500).json({ error: e.message });
    }
  });

  // Sector heatmap data
  app.get("/api/market/sectors", async (_req, res) => {
    try {
      const etfs = "XLK,XLF,XLE,XLV,XLI,XLC,XLY,XLP,XLU,XLRE,XLB";
      const snapRes = await fetch(`https://data.alpaca.markets/v2/stocks/snapshots?symbols=${etfs}&feed=${ALPACA_DATA_FEED}`, { headers: alpacaHeaders });
      const body = await snapRes.json();
      const errMsg = alpacaErrorBody(snapRes.status, body);
      if (errMsg) return res.status(502).json({ error: errMsg });
      res.json(body);
    } catch (e: any) {
      res.status(500).json({ error: e.message });
    }
  });

  // Stock snapshots (for watchlist prices)
  app.get("/api/market/snapshots", async (req, res) => {
    try {
      if (!req.query.symbols) return res.json({});
      // Bug 31: only well-formed symbols go upstream. A badly formed one is left
      // out, and so is one the provider refuses (marketSymbols.ts): it must not
      // cost the others their price.
      const symbols = parseSymbolList(req.query.symbols);
      if (symbols.length === 0) return res.status(400).json({ error: "None of those symbols can be looked up." });
      const readFeed = (feed: string) => loadSnapshots(symbols, (list) =>
        fetch(`https://data.alpaca.markets/v2/stocks/snapshots?symbols=${encodeURIComponent(list)}&feed=${feed}`, { headers: alpacaHeaders }));
      // 2026-11-12: under delayed_sip the IEX tape is read alongside, for real-time
      // display prices (alpacaFeed.ts mergeRealtimeTrades); its failure changes nothing.
      const [snap, rt] = await Promise.all([
        readFeed(ALPACA_DATA_FEED),
        ALPACA_DATA_FEED === "delayed_sip" ? readFeed(REALTIME_FEED).catch(() => null) : Promise.resolve(null),
      ]);
      if (snap.data === null) {
        console.error("[market-snapshots]", snap.error);
        return res.status(502).json({ error: "The price service did not answer. Try again in a moment." });
      }
      const body = snap.data;
      const rtBody = rt?.data ?? null;
      res.json(rtBody ? mergeRealtimeTrades(body, rtBody) : body);
    } catch (e: any) {
      res.status(500).json({ error: e.message });
    }
  });

  // News proxy
  app.get("/api/market/news", async (req, res) => {
    try {
      const asked = req.query.ticker;
      const ticker = asked ? normalizeSymbol(asked) : null;
      if (asked && !ticker) {
        return res.status(400).json({ error: "That is not a symbol we can look up. Use a form like AAPL or BRK.B.", results: [] });
      }
      const url = ticker
        ? `https://data.alpaca.markets/v1beta1/news?limit=20&sort=desc&symbols=${encodeURIComponent(toProviderSymbol(ticker))}`
        : `https://data.alpaca.markets/v1beta1/news?limit=20&sort=desc`;
      const newsRes = await fetch(url, { headers: alpacaHeaders });
      const json = await newsRes.json();
      // A refusal parses as a body with no stories: say so instead of "no news".
      const refusal = alpacaErrorBody(newsRes.status, json);
      if (refusal) {
        console.error("[market-news]", refusal);
        return res.status(502).json({ error: "The news service did not answer. Try again in a moment.", results: [] });
      }
      // Transform to standard format
      const results = (json.news || []).map((n: any) => ({
        id: n.id || "",
        title: n.headline || "",
        description: n.summary || "",
        published_utc: n.created_at || "",
        article_url: n.url || "",
        tickers: n.symbols || [],
        keywords: [],
        publisher: { name: n.source || "Unknown", favicon_url: "" },
      }));
      res.json({ results });
    } catch (e: any) {
      console.error("[market-news]", e);
      res.status(502).json({ error: "The news service did not answer. Try again in a moment.", results: [] });
    }
  });

  // ── Trading Activity Dashboard (landing page) ───────────────────────────

  /** Compute the current trading-day start: 4:00 AM ET today, or yesterday if before 4 AM ET */
  function getTradingDayStart(): string {
    const nowET = new Date(new Date().toLocaleString("en-US", { timeZone: "America/New_York" }));
    // If before 4 AM ET, use yesterday's 4 AM
    if (nowET.getHours() < 4) {
      nowET.setDate(nowET.getDate() - 1);
    }
    nowET.setHours(4, 0, 0, 0);
    // Convert back to UTC: build an ISO string in ET then let the offset handle it
    // We need the UTC equivalent of this ET time
    const etYear = nowET.getFullYear();
    const etMonth = String(nowET.getMonth() + 1).padStart(2, "0");
    const etDay = String(nowET.getDate()).padStart(2, "0");
    // Determine ET offset (EDT = -4, EST = -5)
    const jan = new Date(etYear, 0, 1);
    const jul = new Date(etYear, 6, 1);
    const stdOffset = Math.max(jan.getTimezoneOffset(), jul.getTimezoneOffset());
    const isDST = nowET.getTimezoneOffset() < stdOffset;
    // For server-side: compute UTC hour directly
    // 4 AM ET = 4 + offset hours UTC (EDT=+4, EST=+5)
    const utcHour = isDST ? 8 : 9; // 4AM EDT = 08:00 UTC, 4AM EST = 09:00 UTC
    return `${etYear}-${etMonth}-${etDay}T${String(utcHour).padStart(2, "0")}:00:00Z`;
  }

  // Today's filled orders with P/L enrichment
  app.get("/api/trades/today", requireOwner, async (req, res) => {
    try {
      const tradingDayStart = getTradingDayStart();

      // Fetch filled orders and current positions in parallel
      const [ordersResponse, positionsResponse] = await Promise.all([
        fetch(
          `${ALPACA_BASE_URL}/v2/orders?status=closed&after=${encodeURIComponent(tradingDayStart)}&limit=200&direction=desc`,
          { headers: alpacaHeaders }
        ),
        fetch(
          `${ALPACA_BASE_URL}/v2/positions`,
          { headers: alpacaHeaders }
        ),
      ]);

      if (!ordersResponse.ok) {
        const errText = await ordersResponse.text();
        return res.status(ordersResponse.status).json({ error: errText, trades: [] });
      }

      const orders: any[] = await ordersResponse.json();
      const filled = orders.filter((o: any) => o.status === "filled");

      // Build positions lookup: symbol -> { avg_entry_price, current_price, qty }
      const posMap: Record<string, { avgEntry: number; currentPrice: number; qty: number }> = {};
      if (positionsResponse.ok) {
        const positions: any[] = await positionsResponse.json();
        for (const p of positions) {
          posMap[p.symbol] = {
            avgEntry: parseFloat(p.avg_entry_price) || 0,
            currentPrice: parseFloat(p.current_price) || 0,
            qty: parseFloat(p.qty) || 0,
          };
        }
      }

      // Build a map of today's buy fills by symbol for entry price lookups
      const buysBySymbol: Record<string, number[]> = {};
      for (const o of [...filled].reverse()) {
        const side = (o.side || "").toLowerCase();
        if (side === "buy") {
          const sym = o.symbol || "";
          if (!buysBySymbol[sym]) buysBySymbol[sym] = [];
          buysBySymbol[sym].push(parseFloat(o.filled_avg_price) || 0);
        }
      }

      // Enrich each trade with entry/exit/P&L
      const enriched = filled.map((o: any) => {
        const sym = o.symbol || "";
        const side = (o.side || "").toLowerCase();
        const fillPrice = parseFloat(o.filled_avg_price) || 0;
        const qty = parseFloat(o.filled_qty || o.qty) || 0;
        const pos = posMap[sym];

        let entry_price: number | null = null;
        let exit_price: number | null = null;
        let pnl: number | null = null;
        let pnl_pct: number | null = null;

        if (side === "sell" || side === "sell_short") {
          // Sell: entry = position avg_entry or earlier buy price, exit = fill price
          exit_price = fillPrice;
          if (pos) {
            entry_price = pos.avgEntry;
          } else if (buysBySymbol[sym] && buysBySymbol[sym].length > 0) {
            entry_price = buysBySymbol[sym][0]; // earliest buy
          }
          if (entry_price && entry_price > 0) {
            pnl = (exit_price - entry_price) * qty;
            pnl_pct = ((exit_price - entry_price) / entry_price) * 100;
          }
        } else {
          // Buy: entry = fill price, exit = current price (unrealized) or null
          entry_price = fillPrice;
          if (pos && pos.currentPrice > 0) {
            exit_price = pos.currentPrice;
            pnl = (exit_price - entry_price) * qty;
            pnl_pct = entry_price > 0 ? ((exit_price - entry_price) / entry_price) * 100 : null;
          }
        }

        return {
          ...o,
          entry_price,
          exit_price,
          pnl: pnl !== null ? Math.round(pnl * 100) / 100 : null,
          pnl_pct: pnl_pct !== null ? Math.round(pnl_pct * 100) / 100 : null,
        };
      });

      res.json({ trades: enriched });
    } catch (e: any) {
      res.status(500).json({ error: e.message, trades: [] });
    }
  });

  // Open orders
  app.get("/api/orders/open", requireOwner, async (req, res) => {
    try {
      const response = await fetch(
        `${ALPACA_BASE_URL}/v2/orders?status=open&limit=200`,
        { headers: alpacaHeaders }
      );
      if (!response.ok) {
        const errText = await response.text();
        return res.status(response.status).json({ error: errText, orders: [] });
      }
      const orders: any[] = await response.json();
      res.json({ orders });
    } catch (e: any) {
      res.status(500).json({ error: e.message, orders: [] });
    }
  });

  // Open positions
  app.get("/api/positions", requireOwner, async (req, res) => {
    try {
      const response = await fetch(
        `${ALPACA_BASE_URL}/v2/positions`,
        { headers: alpacaHeaders }
      );
      if (!response.ok) {
        const errText = await response.text();
        return res.status(response.status).json({ error: errText, positions: [] });
      }
      const positions: any[] = await response.json();
      res.json({ positions });
    } catch (e: any) {
      res.status(500).json({ error: e.message, positions: [] });
    }
  });

  // ── Intraday Shorts Dashboard API (v1.0.27) ─────────────────────────────
  app.get("/api/shorts/dashboard", requireOwner, async (req, res) => {
    try {
      const { stdout } = await execAsync(
        `python3 -c "import sys; sys.path.insert(0,'.'); from intraday_shorts import get_dashboard_data; import json; print(json.dumps(get_dashboard_data()))"`,
        { timeout: 10000 }
      );
      const jsonStart = stdout.indexOf("{");
      if (jsonStart === -1) throw new Error("No JSON");
      res.json(JSON.parse(stdout.slice(jsonStart)));
    } catch (e: any) {
      res.json({
        enabled: true, total_trades: 0, open_trades: 0, win_rate: 0,
        avg_pnl_pct: 0, total_pnl_pct: 0, total_pnl_dollar: 0,
        recent_trades: [], strategy_status: "waiting_for_signals",
        error: e.message,
      });
    }
  });

  // ── Trade History (filled orders from Alpaca) ──────────────────────────
  app.get("/api/trades/history", requireOwner, async (req, res) => {
    try {
      const response = await fetch(
        `${ALPACA_BASE_URL}/v2/orders?status=filled&limit=50&direction=desc`,
        { headers: alpacaHeaders }
      );
      if (!response.ok) {
        const errText = await response.text();
        return res.status(response.status).json({ error: errText, trades: [] });
      }
      const orders: any[] = await response.json();

      // Also fetch market clock to know if we're in extended hours
      let marketOpen = false;
      try {
        const clockRes = await fetch(`${ALPACA_BASE_URL}/v2/clock`, { headers: alpacaHeaders });
        const clock = await clockRes.json();
        marketOpen = clock.is_open === true;
      } catch { /* ignore */ }

      // Group fills by symbol to pair buys with sells for round-trip P&L
      // Each order: symbol, side (buy/sell), filled_qty, filled_avg_price, filled_at
      interface TradeRecord {
        symbol: string;
        side: string;
        shares: number;
        entryPrice: number;
        exitPrice: number | null;
        pnl: number | null;
        pnlPct: number | null;
        filledAt: string;
      }

      const trades: TradeRecord[] = [];

      // Separate buys and sells per symbol
      const buyQueue: Map<string, Array<{ qty: number; price: number; filledAt: string }>> = new Map();

      // Process orders oldest first to match buys to sells
      const sorted = [...orders].reverse(); // oldest first
      for (const o of sorted) {
        const sym = o.symbol;
        const qty = parseFloat(o.filled_qty ?? "0");
        const price = parseFloat(o.filled_avg_price ?? "0");
        const filledAt = o.filled_at ?? o.updated_at ?? "";
        if (!qty || !price) continue;

        if (o.side === "buy") {
          if (!buyQueue.has(sym)) buyQueue.set(sym, []);
          buyQueue.get(sym)!.push({ qty, price, filledAt });
        } else if (o.side === "sell") {
          // Match against oldest buy
          const buys = buyQueue.get(sym) || [];
          const matchBuy = buys.shift();
          if (matchBuy) {
            const pnl = (price - matchBuy.price) * qty;
            const pnlPct = matchBuy.price > 0 ? ((price - matchBuy.price) / matchBuy.price) * 100 : 0;
            trades.push({
              symbol: sym,
              side: "SELL",
              shares: qty,
              entryPrice: matchBuy.price,
              exitPrice: price,
              pnl,
              pnlPct,
              filledAt,
            });
          } else {
            // No matching buy — record as standalone sell
            trades.push({
              symbol: sym,
              side: "SELL",
              shares: qty,
              entryPrice: price,
              exitPrice: price,
              pnl: 0,
              pnlPct: 0,
              filledAt,
            });
          }
        }
      }

      // Also include unmatched buys (still open or partial)
      // — skip those, they're open positions

      // Sort most-recent first
      trades.sort((a, b) => new Date(b.filledAt).getTime() - new Date(a.filledAt).getTime());

      res.json({ trades, marketOpen });
    } catch (e: any) {
      res.status(500).json({ error: e.message, trades: [] });
    }
  });

  // NOTE: /api/bot/performance is registered in bot.ts — removed duplicate here

// ── ML Model Status & Toggle ──────────────────────────────────────────────
  app.get("/api/ml/status", requireOwner, async (_req, res) => {
    try {
      const { exec } = await import("child_process");
      const { promisify } = await import("util");
      const execAsync = promisify(exec);
      const { stdout } = await execAsync("python3 ml_status.py", { timeout: 10000 });
      res.json(JSON.parse(stdout.trim()));
    } catch (err: any) {
      res.json({
        model_exists: false,
        enabled: false,
        error: err?.message?.slice(0, 200),
        contributes_to_cagr: false,
        note: "ML status check failed"
      });
    }
  });

  app.post("/api/ml/toggle", requireOwner, async (req, res) => {
    try {
      const enabled = !!(req.body?.enabled);
      const action = enabled ? "enable" : "disable";
      const { exec } = await import("child_process");
      const { promisify } = await import("util");
      const execAsync = promisify(exec);
      const { stdout } = await execAsync(`python3 ml_toggle.py ${action}`, { timeout: 5000 });
      res.json(JSON.parse(stdout.trim()));
    } catch (err: any) {
      res.status(500).json({ error: err?.message?.slice(0, 200) });
    }
  });

  app.post("/api/ml/retrain", requireOwner, async (req, res) => {
    try {
      res.json({ status: "started", message: "ML retrain started in background" });
      const { exec } = await import("child_process");
      const { promisify } = await import("util");
      const execAsync = promisify(exec);
      const { stdout } = await execAsync("python3 ml_retrain_safe.py", { timeout: 300000 });
      // Save result to persistent DATA_DIR so /api/ml/status can read it
      const result = JSON.parse(stdout.trim());
      const fs = await import("fs");
      const path = await import("path");
      const dataDir = process.env.DATA_DIR || (fs.existsSync("/data") ? "/data/voltrade" : "/tmp");
      fs.mkdirSync(dataDir, { recursive: true });
      fs.writeFileSync(path.join(dataDir, "ml_status.json"), JSON.stringify(result));
      // Also enable toggle automatically after successful retrain
      if (result.status === "ok" || result.status === "success" || result.steps?.includes("training_done")) {
        fs.writeFileSync(path.join(dataDir, "ml_toggle.json"), JSON.stringify({ enabled: true }));
      }
    } catch (err: any) {
      // Background — save error status
      try {
        const fs = await import("fs");
        const path = await import("path");
        const dataDir = process.env.DATA_DIR || (fs.existsSync("/data") ? "/data/voltrade" : "/tmp");
        fs.mkdirSync(dataDir, { recursive: true });
        const errMsg = (err?.message || String(err)).slice(0, 500);
        fs.writeFileSync(path.join(dataDir, "ml_status.json"), JSON.stringify({ status: "error", error: errMsg }));
      } catch {} 
    }
  });

  


  return httpServer;
}

