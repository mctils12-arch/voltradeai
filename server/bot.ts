import { Express } from "express";
import { killSwitchBannerLine, satelliteExposureBannerLine, minScoreBannerLine } from "./rulesBanner";
import { requireAuth, requireOwner } from "./auth";
import { execFile, type ExecOptions } from "child_process";
import path from "path";
import fs from "fs";
import WebSocket from "ws";
import { getDisplaySide } from "../shared/inverseEtfs";
import { positionLevels, OPTIONS_DEFINED_RISK_STRATEGIES } from "../shared/positionLevels";
import { evaluateDrawdown, evaluateDailyPnl } from "./drawdownGuard";
import {
  AUTO_RESUME, allPaperAlpacaUrls, autoResumeEligibility, autoResumeEnabled, classifyLatchReason, evaluateAutoResume, fillsWindowStartMs,
  parseKillSwitchRecord, summarizePythonSync, parseFills, parsePositions, type AutoResumeDecision, type AutoResumeNumbers,
} from "./killSwitchAutoResume";
import { sleeveLedger, realizedEvents, SLEEVE_FILLS_PAGE_SIZE, SLEEVE_FILLS_MAX_PAGES, SLEEVE_CACHE_MS, SLEEVE_COLD_WAIT_MS, type RealizedEvent } from "./sleeveLedger";
import { taxLedger, ratesFromQuery, type TaxRates } from "./taxLedger";
import { edgeLedger, brokerBlock, type EdgeLedger } from "./edgeLedger";
import { parseNonTradeActivities, activityLedger, reconcile } from "./accountActivities";
import { nextLiveness, loopDark, shouldSendLivenessReminder, parseLivenessFile, LIVENESS_REMINDER_INTERVAL_HOURS, type LivenessFile } from "./liveness";
import { resolveInflightRefreshes } from "./crashSafeRefresh";
import { scannerDegraded } from "./scannerHealth";
import { retrainStatusIsSuccess, retrainFailureDetail, retrainHonestDetail } from "./mlRetrainStatus";
import { claimDailyMaintenance, DAILY_MAINTENANCE_CHECK_MS, latestEtDate, etClock } from "./dailyMaintenance";
import {
  DAILY_LINE_CHECK_MS, DAILY_LINE_SINCE, DAILY_LINE_SPY_MAX_AGE_MS, FLOOR_VM_STATE_FILENAME, OPENING_DEFERRALS_FILENAME,
  appendOptionFillLedger, buildDailyLine, dailyLineBody, dailyLineDir, dailyLineDue, dailyLinePrecheck, lastLineDay, loadDailyLines,
  optionLedgerRow, optionWindowStart, parseCalendarSession, parseFloorConfig, parsePositionsLite, readDailyLines, readJsonFile,
  readOptionFillLedger, saveDailyLine, type DailyLineAttempt, type DailyLineGate, type DailyLineSession,
  // the close reading ([RULE-REVIEW] 2026-11-06): the account's equity at the close, for the line's account day
  DAILY_LINE_CLOSE_TICK_MS, closeReadingFor, closeReadingFrom, closeReadingWindow, readCloseReadings, saveCloseReading,
} from "./dailyLine";
import { OPENING_FIRST_FIRED_FILENAME } from "./openingCounterfactual";
import { execGroupKill, planPythonExec, ML_RETRAIN_TIMEOUT_MS } from "./pythonExec";
import { formatSizeBlocks } from "./sizeBlocks";
import { formatOptionsMgmt } from "./optionsMgmtAudit";
import { floorAuditRows } from "./floorAudit";
import {
  floorTracking, parseFloorTrackingConfig, FLOOR_TRACKING_MODE, FLOOR_TRACKING_ORDERS_LOOKBACK_DAYS,
  type FloorTrackingBars, type FloorTrackingConfig, type FloorTrackingInputs, type FloorTrackingReport,
} from "./floorTracking";
import { leg3AuditRows } from "./leg3Audit";
import { flowsBody, readFlows, flowsAuditMessage, FLOWS_REFRESH_CMD, FLOWS_REFRESH_TIMEOUT_MS } from "./flowsReport";
import { earningsRefreshAuditMessage, EARNINGS_HISTORY_REFRESH_CMD, EARNINGS_HISTORY_REFRESH_TIMEOUT_MS } from "./earningsHistory";
import { STREAM_SIGNAL, appendStreamSignal, detectStreamSignal, etSession, isRegularSessionMinute, pushRegularBar,
  streamSignalLogEnabled, type StreamHistory } from "./streamSignals";
import { haltStateFrom, haltAllows, haltMode, KILL_BLOCKED_ORDER_STATUS, type HaltState } from "./haltScope";
import { engineKillSnapshot, engineKillHealth, shouldAuditEngineKill, engineKillAuditLine, type EngineKillSnapshot } from "./engineKill";
import { KILL_ON_AUDIT, KILL_ON_NOTIFY, KILL_ON_EMAIL, DRAWDOWN_KILL_SUFFIX, DRAWDOWN_KILL_EMAIL_SUBJECT, KILL_PRETRADE_REASON } from "../shared/haltWords";
import { manualOrderValue, stockPriceFromLatestTrade, optionPriceFromQuote, isManualEntry, sizeCheckBlocker } from "./manualOrderCheck";
import { diagEnabled, checkDiagToken, positionsSummary, sanitizeDiag, orderRow, positionRow, accountRow, DIAG_PROBES, lotRow, optionBarsQuery, optionBarsUrl, OPTION_BARS_MAX_PAGES, daemonCensusArgs } from "./diag";
import { regimeEngineEnabled, regimeFlags, regimeDataDir, readRegimeState, readRegimeHistory, readRegimeSizing, regimeReportBody, regimeHealth, regimeTransitionAuditOnce, regimeTransitionKeyOfLine, regimeBudgetAudit } from "./regimeReport";
import { regimeCounterfactualBody } from "./regimeCounterfactual";
// REGIME-TRANSITION once per transition (KNOWN BROKEN #64): null = the audit log has not
// been read yet in this container; "" = read, no transition line on record.
let lastRegimeTransitionKey: string | null = null;
let lastRegimeStaleFallbacks = 0;   // REGIME ENGINE step 6: audit once per NEW stale-state sizing fallback
// ENGINE KILL VISIBILITY (2026-11-10, KNOWN BROKEN #49, server/engineKill.ts): the
// Python engine's kill latch as the LAST Tier-2 scan reported it. /api/health
// reads it beside Node's own latch; the two disagreeing (engine latched, Node
// off) is the state that hid a 3-trading-day entry halt. In-memory only: a
// restart reads "unknown" until the first scan reports.
let lastEngineKill: EngineKillSnapshot | null = null;
let lastEngineKillAuditAtMs = 0;
let lastRiskBudgetAuditKey = "";     // 2026-11-06 regime risk budget: one RISK-BUDGET line per (as_of, band, applied)
import { readArchiveDay, oldestRawHour, archiveDayFiles, archiveFileTimestampRanges, rowInBbox, archiveBaseDir } from "./datacoreArchive";
import { listChainDays, iv30ForDays, IV30_MAX_COMPUTE_PER_CALL } from "./chainIv";
import { cspEntryForDays, CSP_ENTRY_MAX_COMPUTE_PER_CALL } from "./chainCspEntry";
import { vsForDays, vsGate1Summary, VS_MAX_COMPUTE_PER_CALL } from "./chainVs";
import { paperLogReport } from "./optionsPaperLog";
import { cachedOptionsEntitlements, optionsFeedView, type FetchLike as OptionsEntitlementsFetch } from "./optionsEntitlements";
import { cachedBarsCoverage } from "./barsCoverage";
import { pricePanelStatus } from "./pricePanel";
import { brainBody, BRAIN_CACHE_MS, BRAIN_EVIDENCE_CMD, type EvidencePayload } from "./brain";
import { makeSignalsReader, SIGNALS_CMD, SIGNALS_EXEC_OPTS, SIGNALS_DAEMON_TIMEOUT_MS } from "./signals";
import { readFilingHistory } from "./edgarForm4";
import { DossierCache, parseDossierSymbol, dossierSubprocessCmd, insiderSummary, INSIDER_WINDOW_DAYS, TICKER_DOSSIER_TIMEOUT_MS } from "./tickerDossier";
import { walkforwardStatus } from "./walkforward";
import { edgeP2Status } from "./edgeP2";
import { PEAK_CATCHUP_DELAY_MS, PEAK_CATCHUP_MAX_ATTEMPTS, PEAK_CATCHUP_RETRY_MS, decidePeakCatchUp, peakCatchUpCmd, peakCatchUpFlag, peakCatchUpMarkerPath, readPeakCatchUpMarker, summarizePeakCatchUp, writePeakCatchUpMarker } from "./peakCatchUp";
import { lazyPricesStatus } from "./lazyPrices";
import { earningsQoqStatus } from "./earningsQoq";
import { filings13fClustersStatus } from "./filings13fClusters";
import { dtccTrsPanelStatus } from "./dtccTrsPanel";
import { dtccTrsGate2Status } from "./dtccTrsGate2";
import { archiveDayCounts } from "./archiveDayCounts";
import { r2ArchiveProbe, getR2ProbeSource } from "./r2ArchiveVerify";
import { vesselHistoryProbe } from "./vesselHistory";
import { githubGate2Status } from "./githubGate2";
import { form4CompletenessStatus } from "./edgarForm4Completeness";
import { filings13fCompletenessStatus } from "./edgar13fCompleteness";
import { xbrlFramesStatus } from "./xbrlFrames";
import { startLoopProfile, loopProfileStatus } from "./loopProfile";
import { edgarPollHealthStatus } from "./edgarPollHealth";
import { eventStudyStatus } from "./eventStudy";
import { forecastUniverse, ivMapFrom, forecastPayloadPath, forecastGenerateCmd, forecastScoreCmd, shouldAttemptGenerate, shouldScore, FORECAST_REPORT_CMD, FORECAST_JOB_TIMEOUT_MS, FORECAST_TIME_BUDGET_S, FORECAST_QUEUE_MAX_WAIT_MS, FORECAST_QUEUE_BUDGET_MS, type ForecastPayload, forecastDailyPayloadPath, forecastGenerateDailyCmd, vixFromCboe, dailyAuditKind, dailyWantsVixRefresh, type ForecastDailyPayload, type DailyGenerateResult } from "./forecast";
import { latestCboeVix, refreshCboeVix } from "./cboeVix";
import { aggregateSiteReport, liveSiteReport } from "./siteReport";
import { EMAIL_FROM } from "./emailSender";
import { observeFeedDeadAir } from "./feedDeadAir";
import { aeroChartHealth } from "./aeroCharts";
import { aircraftProvidersHealth } from "./providers/aircraft/health";
import { freshnessHealthBlock, liveFreshnessTable } from "./freshnessTable";
import { readGnssIntegrityWindow, type Bbox } from "./gnssIntegrityQuery";
import { loadGnssIntegrityDailyArchive } from "./gnssIntegrityDaily";
import { computePortDwellAsync, computePortDwellAsyncTimed, portsFromSites } from "./portDwell";
import { captureIfDue as captureNextPortDwellWeekIfDue, loadCapturedSnapshots } from "./portDwellCapture";
import { scanStormHistory } from "./spaceWeather";
import { githubActivityPollHealth } from "./githubOrgActivity";
import { aggregateMidasQuarterByTicker, MIDAS_MIN_DAYS_FOR_AGG } from "./secMidas";
import { foldVesselArchiveAsync, ShadowAggregator, type ShadowZone } from "./shadowFleet";
import { evaluateEnrichment } from "./shadowFleetGate1";
import { fetchHistoricalFailures } from "./fdicBanks";
import { eventStudy, type Bar as Gate2Bar } from "./fdicGate2";
import { benchmarkVsSpy, SPY_BENCH_CACHE_MS, SPY_BENCH_ADJUSTMENT, SPY_BENCH_BASIS, type DailyClose, type Benchmark } from "./spyBenchmark";
import { todayTile, type TodayTile } from "./todayTile";
// the tile between sessions ([REPAIR] 2026-11-06): its clock + daily-line inputs (todayFor below)
import { todayLineRecord, TODAY_CLOCK_LIVE_MS, TODAY_LINES_KEEP, TODAY_LINES_TTL_MS, type TileClock, type TodayLineRecord } from "./todayTile";
import { buildScoreboard, SCOREBOARD_CACHE_MS } from "./scoreboard";
import { afterTaxBenchmark, type AfterTaxBenchmark } from "./afterTaxBenchmark";
import { readTaxDecisions, taxBody, taxLimit, taxHoldOf, taxDeferLine, TaxDeferAudit, ltApproachingRows, taxRealizedSnapshot, writeTaxRealized, readHarvestReview, taxHarvestAuditRows, TAX_REALIZED_REFRESH_MS, type TaxBody, type LtApproachingRow } from "./taxAware";
import { afterTaxSeries } from "./afterTaxSeries";
import { isOptionPosition, reconstructPortfolioPnl, type PositionInput as ReconPositionInput } from "./reconstructPnl";
import shadowZonesData from "../datacore/shadow_zones.json";
import ofacSdnVessels from "../datacore/ofac_sdn_vessels.json";
import datacoreSites from "../datacore/sites/strategic_sites.json";
import { recordHealthSnapshot } from "./pipelineHealthHistory";
import * as net from "net";
import { getETHour, getOrderParams, OrderContext } from "./orderParams";
import { buildExitFillPayload, type ExitFillArgs } from "./exitFill";
import { runLadder, ladderConfigFromEnv, ladderQuoteFromAlpaca, BACKSTOP_LADDER_QUOTE_TIMEOUT_MS, type LadderQuote, type LadderSubmit } from "./limitLadder";
import { AUDIT_PREFIX_MAX, AUDIT_PRUNE_EVERY_INSERTS, countAuditLog, ensureAuditSchema, parseAuditPrefix, parseAuditSince, pruneAuditLog, queryAuditLog, type AuditRow } from "./auditRetention";
import { parseHistoryDay, readScanTimingHistory, scanTimingDataDirs } from "./scanTimingHistory";
import { chartBarsQueries } from "./alpacaFeed";
import { stockDates } from "./stockDates";
import { buildEntryFillPayload, confirmedEntryFill, isTerminalOrderStatus, syntheticSlippagePct, type AlpacaOrderFill, type EntryFillArgs } from "./entryFill";
import { planEtfOrder, etfMaxHoldExceeded, ETF_MAX_HOLD_DAYS } from "./etfSubstitution";
import { isEntryShadowed, entryShadowStatus, ShadowEntryBook, shadowEntryAuditLine, SHADOW_ORDER_STATUS, SHADOW_REPEAT_DECISION, type NodeShadowEntry, type EntrySleeve } from "./entryShadow";
import { appendDecisions, decisionsDir, decisionsQuery, entryDecision, exitDecision, readDecisions, skipDecision, tierDecision, type DecisionRow } from "./decisionJournal";
import { BACKFILL_AUDIT_LIMIT, BACKFILL_AUDIT_TYPES, BACKFILL_WINDOW_DAYS, DECISION_BACKFILL_DELAY_MS, DECISION_BACKFILL_MAX_ATTEMPTS, DECISION_BACKFILL_RETRY_MS, backfillAuditLine, backfillDone, buildBackfill, writeBackfill } from "./decisionBackfill";
import { ATTRIBUTION_CACHE_MS, ATTRIBUTION_MAX_DECISIONS, attributionDays, attributionReport, readSectorCache, type AttributionReport } from "./decisionAttribution";
import { appendInstrumentCounterfactuals, readInstrumentCounterfactuals } from "./instrumentCounterfactual";
import { aircraftProviderCompliance } from "./providerCompliance";
import { computeLagMs, lagExceedsThreshold, EVENTLOOP_LAG_CHECK_MS } from "./eventLoopLag";
import { cleanupOrphanedTempFiles, TMP_CLEANUP_INTERVAL_MS, TMP_CLEANUP_AUDIT_THRESHOLD } from "./tmpCleanup";
import { isSlowDbWrite, formatSlowWriteMessage } from "./dbWriteTiming";
import { tier2Disabled, tier3Disabled } from "./bisectionFlags";
import { shouldDispatchTierAction, tierDeferAuditMessage } from "./tierDispatchGate";
import { healthHttpCode, servingVerdict, withHealthDeadline } from "./healthGate";
import { beat, noteJobError, withJobBeat, evaluate as evaluateHeartbeats, heartbeatStore, healthJobsBlock, publicJobsView, type PublicJobsView, JOB_REGISTRY, zonedParts } from "./jobHeartbeat";
import { tier2ScanDecision, closedDayScansEnabled, closedDayAuditLine } from "./tier2SessionGate"; // closed-day gate 2026-11-15
import {
  TIER1_VIA_DAEMON_ENV, TIER1_SYNC_TIMEOUT_MS, RESEARCH_ANALYZE_TIMEOUT_MS, tier1ViaDaemon, researchViaDaemon,
  classifyRpc, rpcMayFallBack, posMonitorSyncLines, viaTransitionLine, type SyncVia, type AnalyzeTickerJson,
} from "./daemonRouting";
import { PyJobQueue, PyJobWaitTimeout, serializePyJobs } from "./pyJobQueue";
import { squeezeReport } from "./squeezeGex";
import { dealerGammaAuditRows, dealerGammaDataDir, dealerGammaProbeBody, readDealerGammaDecisions, readDealerGammaState } from "./dealerGamma";
import { marketHolidays, marketHalfDays } from "./optionsChainArchive";
import { createOrderGate } from "./brokerClockGate"; // BROKER CLOCK ORDER GATE 2026-11-05
import { clockStateFrom, parseClockReading, type ClockReading } from "./brokerClockGate"; // the Today tile's session (2026-11-06)
import { memoryCeiling, memoryPressure } from "./memoryCeiling";
import { heapDiagnostic, trackSet } from "./heapDiag"; // memory audit 2026-11-03 A0
import { registerBuiltinHeapGauges } from "./heapGauges";
import { installCrashHandlers, crashStats } from "./crashVisibility";
import { createExitRecorder, exitRecorderFile, setActiveRecorder, ALIVE_INTERVAL_MS } from "./exitRecorder";
import { createFatalReports, fatalReportDir, type ReportApi } from "./fatalReport";
import { version as pkgVersion } from "../package.json";
import { confirmCancelAfterDeleteError, shouldDispatchCsp, countUnfilledRestedCspSince, cspLadderStep, cspPriceLadderEnabled, CSP_PRICE_WALKS } from "./cspSweepCooldown";
import { followReplacements, hasOpenMlegOpeningOn, mlegOpeningLegs, openMlegUnderlyings } from "./mlegOpenOrders";
import { decideMorningQueueEntry } from "./morningQueueEntry";
import { ReserveBudget, parseReserveSnapshot, reserveAuditLine, fitTradeToReserve, parseRotationPlan, rotationPreflight, appendPositionMgmtLog, type ReserveFit, type RotationRow } from "./positionMgmt"; // position management 2026-11-06
import { planScaleIn, decideTranche, applyTrancheDecision, etfStopFromStock, loadScaleInState, saveScaleInState, scaleInStatePath, scaleInEnabled, SCALE_IN, type ScaleInPlan, type TrancheContext } from "./scaleIn"; // scale-in by thirds 2026-11-06
// PROCESS-GROUP KILL (2026-10-27, trading-engine audit D1): child_process.exec
// semantics (shell, env, maxBuffer, utf8, exec's error shape), but the child
// leads its own process group and a timeout/maxBuffer kill takes every
// descendant with it — a plain exec kill hit only `/bin/sh -c` and could
// leave the Python under it running as an orphan. server/pythonExec.ts.
const _execRaw = execGroupKill;
// Force-cap OpenBLAS/MKL threads for ALL child Python processes
// (Railway's container can't handle 32 threads per numpy import)
const _pyEnv = {
  ...process.env,
  OPENBLAS_NUM_THREADS: "2",
  MKL_NUM_THREADS: "2",
  OMP_NUM_THREADS: "2",
  NUMEXPR_MAX_THREADS: "2",
  VECLIB_MAXIMUM_THREADS: "2",
};
// Bump maxBuffer from 1MB (Node default) to 32MB. Full scans log many
// tickers to stdout; hitting 1MB caused exec to SIGKILL the child and throw
// "Command failed" with EMPTY stderr — making root causes impossible to
// diagnose. 32MB handles any realistic scan output comfortably.
const DEFAULT_MAX_BUFFER = 32 * 1024 * 1024;
// STDOUT TYPED AS STRING (T0.0/Q2, 2026-08-13). `opts` was `any`, which
// defeated overload resolution on promisify(exec): TypeScript could not tell
// the string signature from the Buffer one and fell back to Buffer, making
// every `stdout.trim()` downstream a type error. That was 42 of the 83-error
// `tsc --noEmit` baseline — 51% of the whole list from this single inference,
// drowning out the real bugs underneath it (research/tsc_baseline.md §2).
//
// Two changes, and neither is a cast. `opts: ExecOptions` removes the `any`
// that caused the ambiguity, and `encoding: "utf8"` states the encoding that
// was ALREADY in effect — node's `exec` defaults to utf8 and returns Buffer
// only when explicitly passed `encoding: 'buffer'` (or null). So the runtime
// behaviour is unchanged; the type now simply describes it.
//
// `encoding` sits AFTER the `...opts` spread deliberately, so it cannot be
// overridden into the Buffer branch that the 42 call sites would break on.
// Verified before writing this: no call site in this file — 2 direct
// `execAsync` callers, 44 `execPythonSerialized` callers — passes `encoding`
// at all, so this takes nothing away from anyone.
//
// A cast would have asserted the same conclusion while leaving the next reader
// unable to tell whether it had been checked. This way tsc proves it.
const execAsync = (cmd: string, opts?: ExecOptions) =>
  _execRaw(cmd, { env: _pyEnv, maxBuffer: DEFAULT_MAX_BUFFER, ...opts, encoding: "utf8" });

// ══════════════════════════════════════════════════════════════════════
// Python Daemon RPC client (OPTIMIZATION 2026-04-20)
// ══════════════════════════════════════════════════════════════════════
// Calls the long-running Python daemon over a Unix socket. Daemon keeps
// numpy/pandas/LightGBM resident in memory so each RPC call is ~3ms
// instead of the ~450ms subprocess startup cost. Safe — if daemon is off
// or unresponsive, callers fall back to the subprocess pattern.
//
// To disable: set env VOLTRADE_DAEMON_ENABLED=false
const DAEMON_SOCKET = process.env.VOLTRADE_DAEMON_SOCKET || "/tmp/voltrade_daemon.sock";
const DAEMON_ENABLED = process.env.VOLTRADE_DAEMON_ENABLED !== "false";
const DAEMON_TIMEOUT_MS = 30000;

async function pythonRpc(method: string, args: any = {}, timeoutMs?: number): Promise<any> {
  if (!DAEMON_ENABLED) {
    return { status: "error", error_message: "Daemon disabled via env" };
  }
  // Per-call timeout override — heavy methods like run_full_scan need more
  // than the default 30s (full scans run up to ~55s under the Python-side
  // SIGALRM cap). Caller passes timeoutMs; falls back to DAEMON_TIMEOUT_MS.
  const effectiveTimeout = timeoutMs && timeoutMs > 0 ? timeoutMs : DAEMON_TIMEOUT_MS;
  return new Promise((resolve) => {
    let buf = "";
    let settled = false;
    const done = (v: any) => { if (!settled) { settled = true; resolve(v); } };
    const client = net.createConnection(DAEMON_SOCKET);
    const timer = setTimeout(() => {
      try { client.destroy(); } catch {}
      done({ status: "error", error_message: "Daemon timeout" });
    }, effectiveTimeout);
    client.on("connect", () => {
      // A6 (2026-11-03): tell the daemon this call's own deadline so its
      // handler stops waiting — and frees its in-flight slot — when we do
      // (voltrade_daemon.py _effective_join_sec). Older daemons ignore the key.
      client.write(JSON.stringify({ method, args, timeout_sec: effectiveTimeout / 1000 }) + "\n");
    });
    client.on("data", (chunk) => {
      buf += chunk.toString();
      if (buf.includes("\n")) {
        clearTimeout(timer);
        try {
          done(JSON.parse(buf.split("\n")[0]));
        } catch (e: any) {
          done({ status: "error", error_message: `Parse: ${e.message}` });
        }
        try { client.destroy(); } catch {}
      }
    });
    client.on("error", (err) => {
      clearTimeout(timer);
      done({ status: "error", error_message: `Socket: ${err.message}` });
    });
  });
}

// pythonCall: try daemon first, fall back to subprocess.
// Same return shape regardless of which path was taken.
// Returns { success: boolean, result: any, via: "daemon"|"subprocess"|"none", error?: any }
// On subprocess failure the raw exec error (with .stderr/.stdout/.signal/.code)
// is attached as `error` so callers can preserve the existing diagnostic
// classification instead of getting only an error message string.
async function pythonCall(
  daemonMethod: string,
  daemonArgs: any,
  subprocessCmd: string,
  subprocessOpts: any = {},
  daemonTimeoutMs?: number
): Promise<{ success: boolean; result: any; via: string; error?: any }> {
  // DAEMON-DIAG 2026-04-23: explicit logging of daemon RPC outcomes
  // so we can see why fallthrough happens instead of silent subprocess.
  // Heavy scan methods (run_full_scan) are daemon-ONLY — subprocess
  // path OOMs at ~300MB cold-start on Railway's tight container cap.
  const HEAVY_DAEMON_ONLY = new Set([
    "run_full_scan", "scan_market", "manage_positions",
    // 2026-11-05: the kill-switch floor pass imports bot_engine too
    "floor_reduce_only",
  ]);
  if (DAEMON_ENABLED) {
    try {
      const r = await pythonRpc(daemonMethod, daemonArgs, daemonTimeoutMs);
      if (r.status === "ok") {
        return { success: true, result: r.result, via: "daemon" };
      }
      // Daemon responded but with non-ok status — log it
      console.warn(`[pythonCall] daemon ${daemonMethod} status=${r.status} ` +
        `error=${(r.error_message || "").slice(0, 200)}`);
      if (HEAVY_DAEMON_ONLY.has(daemonMethod)) {
        // Don't fall back to subprocess for heavy methods — will OOM
        return { success: false, result: { error: `daemon ${daemonMethod} failed: ${r.error_message}` }, via: "daemon-failed" };
      }
    } catch (rpcErr: any) {
      console.warn(`[pythonCall] daemon ${daemonMethod} threw: ${(rpcErr?.message || "").slice(0, 200)}`);
      if (HEAVY_DAEMON_ONLY.has(daemonMethod)) {
        return { success: false, result: { error: `daemon RPC threw: ${rpcErr?.message}` }, via: "daemon-error" };
      }
    }
  }
  // Subprocess fallback for LIGHT methods only (kill_switches, ml_status, etc.)
  try {
    const { stdout } = await execPythonSerialized(subprocessCmd, subprocessOpts);
    return { success: true, result: JSON.parse(stdout.trim()), via: "subprocess" };
  } catch (e: any) {
    return { success: false, result: { error: e.message }, via: "none", error: e };
  }
}

// REPAIR 2026-07-06 (R12-D2): record a FULL exit into trade_feedback so the
// matching open entry record gets a real outcome + pnl_pct (Bug #13's exit
// machinery in ml_model_v2.track_fill finally gets a caller). Mirrors the
// entry-side tmp-file + daemon-first pattern used at both entry sites.
// Recording only — runs strictly AFTER the (frozen) order POST succeeded.
function recordExitFill(payload: ReturnType<typeof buildExitFillPayload>) {
  try {
    const tmp = `/tmp/fill_x_${payload.ticker}_${Date.now()}.json`;
    fs.writeFileSync(tmp, JSON.stringify(payload));
    pythonCall(
      "track_fill", payload,
      `python3 -c "import json, os; from ml_model_v2 import track_fill; d=json.load(open('${tmp}')); os.remove('${tmp}'); track_fill(d)"`,
      { timeout: 5000 }
    ).then((r) => {
      if (r.via === "daemon") {
        try { fs.unlinkSync(tmp); } catch {}
      }
    }).catch(() => {});
  } catch (err: any) { console.error("[bot]", err?.message || err); }
}

// [RULE-REVIEW] 2026-10-27 (REAL BROKER FILLS, see entryFill.ts): the one
// writer of ENTRY feedback records. Callers pass a payload built from
// Alpaca's confirmed filled_avg_price/filled_qty, never a submit-time quote.
// Recording only — runs strictly AFTER the (frozen) order POST.
function recordEntryFill(payload: ReturnType<typeof buildEntryFillPayload>) {
  try {
    const tmp = `/tmp/fill_e_${String(payload.ticker)}_${Date.now()}.json`;
    fs.writeFileSync(tmp, JSON.stringify(payload));
    pythonCall(
      "track_fill", payload,
      `python3 -c "import json, os; from ml_model_v2 import track_fill; d=json.load(open('${tmp}')); os.remove('${tmp}'); track_fill(d)"`,
      { timeout: 5000 }
    ).then((r) => {
      if (r.via === "daemon") {
        try { fs.unlinkSync(tmp); } catch {}
      }
    }).catch(() => {});
  } catch (err: any) { console.error("[bot]", err?.message || err); }
}



// DECISION JOURNAL (2026-11-06, server/decisionJournal.ts): append decision
// rows. Never throws — the journal must never stand between a decision and
// its order. Calls inside syncMonitoredPositions' per-position loop are
// written `typeof journalDecisions === "function"`-guarded: test harnesses
// run that loop body standalone.
function journalDecisions(rows: ReadonlyArray<DecisionRow | null>): void {
  try {
    appendDecisions(decisionsDir(), rows);
    // INSTRUMENT COUNTERFACTUAL (2026-11-06): an entry's passed-over instrument, same moment (logging only)
    appendInstrumentCounterfactuals(decisionsDir(), rows);
  } catch (err) {
    console.error("[decision-journal]", err instanceof Error ? err.message : err);
  }
}

// ─── Python Subprocess Serialization (OOM fix) ─────────────────────────────
// At most 1 heavy Python subprocess at a time. Each Python invocation imports
// numpy/pandas/sklearn/lightgbm (~100-150MB). Concurrent subprocesses push the
// container past its memory limit. This mutex ensures sequential execution.
//
// LOCK SAFETY CONTRACT:
//   - Lock is ALWAYS released in finally{} even if execAsync throws/hangs
//   - Watchdog force-releases stale locks every 30s (was 60s)
//   - Stale threshold is hardTimeout + 10s grace (was fixed 120s)
//   - TRIVIAL_PYTHON commands bypass the mutex entirely
let pythonRunning = false;
let pythonLockedAt = 0;
let pythonLockHardTimeout = 90000;  // tracks the hardTimeout of current holder

// Lane + kill timer come from server/pythonExec.ts planPythonExec (tested).
// REPAIR 2026-10-27 (audit D1): the old text-only isTrivialPython() put any
// command <= 150 chars without a literal heavy import in the no-mutex lane and
// SIGKILLed it at 10 s, whatever timeout the caller asked for — the 26-char
// ML retrain asking 900 s died at 10 s. Now a caller asking for more than the
// 10 s trivial cap is never trivial, and the kill timer is the caller's own
// timeout bounded by the lane ceiling (mutex lane: 90 s, unchanged). Jobs
// that need longer than that use runLongPythonJob below, not this mutex.
async function execPythonSerialized(cmd: string, opts?: ExecOptions) {
  const plan = planPythonExec(cmd, opts?.timeout);
  const maxWait = plan.mutexWaitMs;
  const hardTimeout = plan.timeoutMs;

  // Trivial lane (short pings that asked for <= 10 s): no mutex.
  if (plan.lane === "trivial") {
    return execAsync(cmd, { ...opts, timeout: hardTimeout, killSignal: 'SIGKILL' });
  }

  const start = Date.now();
  while (pythonRunning) {
    // Eager stale-lock detection: if the current holder's hardTimeout + 10s grace
    // has elapsed, force-release. This is tighter than the old fixed 120s.
    const staleAfter = pythonLockHardTimeout + 10000;
    if (pythonLockedAt > 0 && Date.now() - pythonLockedAt > staleAfter) {
      console.error("[python-mutex] Force-releasing stale lock held for",
        Math.round((Date.now() - pythonLockedAt) / 1000),
        "seconds (stale threshold:", Math.round(staleAfter/1000), "s)");
      pythonRunning = false;
      pythonLockedAt = 0;
      pythonLockHardTimeout = 90000;
      break;
    }
    if (Date.now() - start > maxWait) {
      throw new Error("Python mutex timeout — another Python process is holding the lock");
    }
    await new Promise(r => setTimeout(r, 500));
  }
  pythonRunning = true;
  pythonLockedAt = Date.now();
  pythonLockHardTimeout = hardTimeout;
  try {
    return await execAsync(cmd, { ...opts, timeout: hardTimeout, killSignal: 'SIGKILL' });
  } finally {
    // CRITICAL: always release — even if execAsync throws, hangs, or the
    // SIGKILL fires before Node cleans up the child's stdio.
    pythonRunning = false;
    pythonLockedAt = 0;
    pythonLockHardTimeout = 90000;
  }
}

// ─── Python Mutex Watchdog ──────────────────────────────────────────────────
// Safety net: force-release stale Python locks every 30s (was 60s).
// Tighter interval catches stuck locks faster. Stale threshold scales to the
// lock holder's declared hardTimeout rather than a fixed 120s.
setInterval(() => {
  if (!pythonRunning || pythonLockedAt === 0) return;
  const heldMs = Date.now() - pythonLockedAt;
  const staleAfter = pythonLockHardTimeout + 10000;
  if (heldMs > staleAfter) {
    console.error("[python-mutex] Watchdog: force-releasing stale lock held for",
      Math.round(heldMs / 1000), "seconds (stale threshold:", Math.round(staleAfter/1000), "s)");
    pythonRunning = false;
    pythonLockedAt = 0;
    pythonLockHardTimeout = 90000;
  }
}, 30000);

// ─── Long-job lane (REPAIR 2026-10-27, trading-engine audit D1) ─────────────
// For Python jobs that legitimately need longer than the mutex lane's 90 s
// ceiling. Never takes the global Python mutex (a 20-minute holder would make
// every other mutex caller time out), single-flight per job key (a second
// trigger while one is running is skipped, not queued), explicit per-job
// budget, and the kill goes to the whole process group via execAsync. Callers
// do not await it on a scheduler path. Memory note: a long job may overlap one
// mutex-lane subprocess; the retrain's fast_mode is sized for that headroom
// (ml_model_v2._fetch_training_bars).
const longPythonJobsInFlight = new Set<string>();
trackSet("bot.longPythonJobsInFlight", longPythonJobsInFlight); // memory audit 2026-11-03 A0

// A6 (2026-11-03, memory audit; server/pyJobQueue.ts): at most ONE heavy Python
// subprocess at a time. startMlRetrain (around the long lane below) and the
// hourly forecast jobs take this queue, so the 04:00 / hourly retrain can no
// longer start beside another heavy job — two 250-600 MB interpreters beside
// the daemon in one cgroup. Tier 1 and the Tier-2 scans NEVER take it: they
// must not wait behind research. Every wait is audited (PY-JOB-QUEUED <name>
// waited_ms=<n>); a holder still there past its own kill budget + grace is
// force-released (PY-JOB-STALE). (The overnight research phases that also took
// it were removed 2026-11-06: the engine was unreachable — rule call "overnight
// research window off", decided keep-off.)
// VOLTRADE_SERIALIZE_PY_JOBS=0 runs every job directly, exactly as before.
const heavyPyJobs = new PyJobQueue(serializePyJobs(), {
  onWait: (name, waitedMs, behind) => audit("PY-JOB-QUEUED", `${name} waited_ms=${waitedMs} behind=${behind}`),
  onStaleRelease: (name, heldMs, budgetMs) =>
    audit("PY-JOB-STALE", `${name} held the heavy-job queue ${Math.round(heldMs / 1000)}s, past its ${Math.round(budgetMs / 1000)}s budget — released so the next job can run`),
});

async function runLongPythonJob(
  key: string, cmd: string, timeoutMs: number,
): Promise<{ skipped: true } | { skipped: false; stdout: string; stderr: string }> {
  if (longPythonJobsInFlight.has(key)) return { skipped: true };
  longPythonJobsInFlight.add(key);
  try {
    const { stdout, stderr } = await execAsync(cmd, { timeout: timeoutMs, killSignal: "SIGKILL" });
    return { skipped: false, stdout, stderr };
  } finally {
    longPythonJobsInFlight.delete(key);
  }
}

// The ML retrain, shared by Tier 3 (model > 24 h old) and the daily branch.
// Fire-and-forget: returns at once; the outcome (with elapsed seconds and the
// trigger) is audited as TIER3 / TIER3-ML-ERROR when the job ends.
// A6: a retrain is queued or running — a second trigger is skipped, not queued
// (the long lane's own single-flight check only sees a retrain that has started).
let mlRetrainPending = false;

function startMlRetrain(trigger: string): void {
  // A6 (2026-11-03): the retrain takes the heavy-job queue around the long lane,
  // so it never runs beside an overnight research phase. The start beat fires
  // when the job actually starts, not when it enters the queue, so the
  // ml_retrain heartbeat (maxRunMs 20 min) measures the run and not the wait.
  // A skip stays a one-shot finish beat (jobHeartbeat.applyBeat handles a
  // finish with no open run).
  let startedAt = Date.now();
  if (mlRetrainPending) {
    audit("TIER3", `ML retrain (${trigger}) not started — one is already running or queued`);
    beat("ml_retrain", "finish", "skipped", "already running or queued");
    return;
  }
  mlRetrainPending = true;
  void (async () => {
    try {
      // History: batch 8 (2026-05-04) asked execPythonSerialized for 900 s
      // here, but the "trivial" lane silently capped it at 10 s, so the
      // SIGKILLs it attributed to OOM were that cap. The budget is now
      // ML_RETRAIN_TIMEOUT_MS (server/pythonExec.ts: estimate + headroom)
      // and the audit line carries elapsed seconds so it can be tightened
      // from evidence.
      const { result: run, waitedMs } = await heavyPyJobs.run("ml-retrain", ML_RETRAIN_TIMEOUT_MS, async () => {
        startedAt = Date.now();
        beat("ml_retrain", "start");
        return runLongPythonJob("ml-retrain", "python3 ml_retrain_safe.py", ML_RETRAIN_TIMEOUT_MS);
      });
      const elapsedS = Math.round((Date.now() - startedAt) / 1000);
      if (run.skipped) {
        audit("TIER3", `ML retrain (${trigger}) not started — one is already running`);
        beat("ml_retrain", "finish", "skipped", "already running");
        return;
      }
      const queuedNote = waitedMs >= 1000 ? `, queued ${Math.round(waitedMs / 1000)}s` : "";
      const trainResult = JSON.parse(run.stdout.trim());
      // ALPHA AUDIT 2026-05-07 batch 12: when the retrain returns a
      // status that starts with "error:", append error_location and
      // traceback tail so we can actually diagnose the failure. The
      // Python wrapper at ml_model_v2._train_model_impl already
      // captures these fields — they were just being dropped on the
      // floor at the audit boundary. Production logs were stuck
      // showing "error: 'NoneType' object is not subscriptable"
      // every hour with no file/line.
      const _statusStr = String(trainResult.status || "");
      // REPAIR 2026-10-16 (cockpit audit S4): "insufficient_data",
      // "skipped", the wrapper's bare "error" and "fatal" all fell into
      // the else-branch below and were audited as "ML retrain complete"
      // although no model was written. Only "trained" is a success
      // (server/mlRetrainStatus.ts, tested).
      if (_statusStr.startsWith("error:") || _statusStr.startsWith("failed") || !retrainStatusIsSuccess(_statusStr)) {
        // KNOWN BROKEN #17 (open_questions.md, found 2026-07-09): several
        // _train_model_impl early returns use the plain shape
        // {"status": "failed", "reason": "..."} (no error_location/
        // traceback_tail — those only ever come from train_model()'s outer
        // exception wrapper) which collapsed this line to the content-free
        // "ML retrain failed: failed". `reason` carries the real cause
        // (e.g. "Could not fetch training bars") and was being dropped.
        const _reason = trainResult.reason ? ` — ${trainResult.reason}` : "";
        const _detailExtra = retrainFailureDetail(trainResult);
        const _extra = _detailExtra ? ` — ${_detailExtra}` : "";
        const _loc = trainResult.error_location ? ` @ ${trainResult.error_location}` : "";
        const _tbTail = trainResult.traceback_tail ? ` | tb: ${String(trainResult.traceback_tail).slice(-200).replace(/\n/g, " ")}` : "";
        audit("TIER3-ML-ERROR", `ML retrain failed (${trigger}, ${elapsedS}s${queuedNote}): ${_statusStr}${_reason}${_extra}${_loc}${_tbTail}`);
        beat("ml_retrain", "finish", "error", `${_statusStr}${_reason}${_loc}`);
      } else {
        // [RULE-REVIEW] 2026-11-06: the honest out-of-sample record (AUC vs 0.5,
        // accuracy vs always-majority, shadow copies -> candidate-days) beside
        // the accuracy; "" for a result without honest_cv (server/mlRetrainStatus.ts).
        const _honest = retrainHonestDetail(trainResult);
        audit("TIER3", `ML retrain complete (${trigger}, ${elapsedS}s${queuedNote}) — status: ${trainResult.status}, accuracy: ${trainResult.accuracy || 'N/A'}, features: ${trainResult.feature_count || 'N/A'}, samples: ${trainResult.samples || trainResult.sample_count || 'N/A'}${_honest ? ` — ${_honest}` : ""}`);
        beat("ml_retrain", "finish", "ok", `status ${trainResult.status}`);
      }
    } catch (trainErr: any) {
      // DIAGNOSTIC FIX 2026-04-22: previously logged only err.message
      // which produced useless entries like "Command failed: python3
      // ml_retrain_safe.py" with no signal/stderr/stdout context — so
      // OOM kills, import failures, and silent Python crashes all
      // looked identical. Mirror the Tier 2 scan classifier: grab
      // stderr (Python traceback), stdout tail (ml_retrain_safe.py
      // writes its JSON error payload here on caught exceptions),
      // exit code and kill signal.
      const _stderr = String(trainErr?.stderr || "");
      const _stdout = String(trainErr?.stdout || "");
      const _rawCode = trainErr?.code;
      const _code: string | number =
        _rawCode === undefined || _rawCode === null || _rawCode === "" ? "?" : _rawCode;
      const _signal = trainErr?.signal || "none";
      // Prefer stderr (Python traceback), fall back to stdout
      // (ml_retrain_safe prints structured JSON errors there).
      const _primary = _stderr.trim() ? _stderr : _stdout;
      const _tail = _primary.length > 500 ? "…" + _primary.slice(-500) : _primary;
      let _cls = "";
      if (trainErr?.killed) {
        // Our own kill timer (execGroupKill sets killed only when it killed).
        _cls = ` [exceeded the ${Math.round(ML_RETRAIN_TIMEOUT_MS / 1000)}s retrain budget — process group killed]`;
      } else if (_signal === "SIGKILL" && !_stderr.trim()) {
        _cls = " [likely OOM kill during import lightgbm/ml_model_v2]";
      } else if (_signal === "SIGTERM") {
        _cls = " [timed out or killed externally]";
      } else if (_rawCode === "ETIMEDOUT") {
        _cls = " [exec timeout exceeded]";
      }
      const _detail = _tail.trim() || String(trainErr?.message || trainErr);
      audit("TIER3-ML-ERROR", `ML retrain failed (${trigger}, ${Math.round((Date.now() - startedAt) / 1000)}s, code=${_code} signal=${_signal})${_cls}: ${_detail}`);
      beat("ml_retrain", "finish", "error", `code=${_code} signal=${_signal}${_cls}`);
    } finally {
      mlRetrainPending = false;
    }
  })();
}

// ─── Temp File Cleanup (OOM fix) ────────────────────────────────────────────
// Orphaned temp files from fire-and-forget Python subprocesses that timed out
// or failed. Clean up every 10 minutes; delete files older than 5 minutes.
// REPAIR 2026-07-12 (KNOWN BROKEN #18 follow-up): this used to run the scan
// with fs.readdirSync/statSync/unlinkSync directly on the event loop — a
// synchronous fs sweep on an exact 600000ms period matching the cadence
// observed between production EVENTLOOP-LAG stalls (59-75s!) and their
// coincident STREAM-DISCONNECT entries. Moved to server/tmpCleanup.ts's
// fs.promises implementation, which cannot block the event loop regardless
// of how many orphaned files have accumulated. TMP_CLEANUP_AUDIT_THRESHOLD
// diagnostic: an audit line only fires when the scan is anomalously large,
// so a future session can see whether a real backlog was driving this.
setInterval(() => {
  cleanupOrphanedTempFiles().then(({ scanned, deleted }) => {
    if (scanned >= TMP_CLEANUP_AUDIT_THRESHOLD) {
      audit("TMP-CLEANUP", `Scanned ${scanned} orphan-candidate temp files in /tmp, deleted ${deleted} — anomalously large (KNOWN BROKEN #18 diagnostic)`);
    }
  }).catch(() => {});
}, TMP_CLEANUP_INTERVAL_MS);

// ─── Alpaca Config ──────────────────────────────────────────────────────────
const ALPACA_BASE = "https://paper-api.alpaca.markets";
const ALPACA_KEY = process.env.ALPACA_KEY || "";
const ALPACA_SECRET = process.env.ALPACA_SECRET || "";
if (!ALPACA_KEY || !ALPACA_SECRET) console.warn("[WARN] ALPACA_KEY/ALPACA_SECRET not set — trading disabled");

// BROKER CLOCK ORDER GATE 2026-11-05 (human-directed; the human approved
// touching this frozen transmission path for the gate only — how orders are
// built and sent is unchanged). Every order submission passes
// orderGate.enforce() first (server/brokerClockGate.ts): while Alpaca's clock
// says the market is closed it throws "ORDER-BLOCKED: market closed …", so no
// order is queued for the next opening print; the one exception is an
// extended-hours SELL of a held long stock position inside a real extended
// session (default on; VOLTRADE_EXTENDED_HOURS_STOCK_EXITS=0 turns it off).
// Every caller already treats a throw here as a rejected order. Cancels are
// never gated; a position DELETE is, because Alpaca turns it into a market order.
function isGatedOrderRequest(path: string, method: unknown): boolean {
  const m = String(method || "GET").toUpperCase();
  if (m === "POST" || m === "PATCH") return /^\/v2\/orders(?:[/?]|$)/.test(path);
  return m === "DELETE" && /^\/v2\/positions(?:[/?]|$)/.test(path);
}

async function alpaca(path: string, opts: any = {}) {
  if (isGatedOrderRequest(path, opts.method)) await orderGate.enforce(path, String(opts.method), opts.body);
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 15000); // 15s timeout
  try {
    const r = await fetch(`${ALPACA_BASE}${path}`, {
      ...opts,
      signal: controller.signal,
      headers: {
        "APCA-API-KEY-ID": ALPACA_KEY,
        "APCA-API-SECRET-KEY": ALPACA_SECRET,
        "Content-Type": "application/json",
        ...opts.headers,
      },
    });
    if (!r.ok) {
      const body = await r.text().catch(() => "");
      throw new Error(`Alpaca ${r.status}: ${body || r.statusText}`);
    }
    return r.json();
  } finally {
    clearTimeout(timeout);
  }
}

// ─── Bot State ──────────────────────────────────────────────────────────────
// Phase 6: Security guardrails (absolute ceilings — dynamic sizing handles the real math)
const DAILY_LOSS_LIMIT = -3; // percent — hard circuit breaker
const MAX_POSITION_SIZE = 0.20; // Safety ceiling — real sizing from system_config.py (3-15%)
const MAX_TOTAL_EXPOSURE = 0.30; // 30% of equity for ACTIVE trades (excludes QQQ floor + third leg)
const MAX_POSITIONS = 8; // absolute ceiling (dynamic sizing uses portfolio heat)
// Single source of truth for the options (CSP) position cap — mirrors
// system_config.py's MAX_OPTIONS_POSITIONS (KNOWN BROKEN #3, 2026-07-11).
// Module-scope (not a per-function local) so every options-opening path
// in this file — the Tier-2 scanner path (executeTrades) AND the tier
// dispatcher (SELL_CSP) — enforces the identical cap; see the RACE FIX
// 2026-08-03 comment at the tier dispatcher for why two enforcement
// points need to agree on more than just this value.
const MAX_OPTIONS_POSITIONS = 6;
// Age window for executeTrades' gate relabel of shadow records; mirrors
// shadow_portfolio.NODE_GATE_RELABEL_MAX_AGE_S (deep_score logs the record
// during the scan, up to ~55s + the admission loop's per-candidate RPCs
// before the Node gates reach it).
const SHADOW_GATE_RELABEL_MAX_AGE_S = 1800;
const STOP_LOSS_PCT = 0.15; // Emergency backstop only — real stops from system_config.py (6% ATR-based)
const TAKE_PROFIT_PCT = 0.25; // Emergency ceiling — real TP from system_config.py (12% ATR-based)
// NOTE: These are EMERGENCY SAFETY NETS only. The real limits come from
// system_config.py's get_adaptive_params() which adapts by regime:
//   BULL: 95% max exposure, 15% position size, 12% TP, 6% SL
//   NEUTRAL: 95% (QQQ floor handles it), no active stock trades
//   CAUTION: 60% exposure, 10% position size
//   BEAR: 50% exposure (third leg only)
//   PANIC: 30% exposure
// The QQQ floor deploys 70-90% of equity — these safety nets MUST
// be above that or they block the core strategy.
// MAX_TOTAL_EXPOSURE here (0.30) is for ACTIVE satellite trades only
// (floor + legacy leg tickers excluded via FLOOR_AND_LEG_TICKERS below).
// system_config.py's 0.95 controls total portfolio including floor.

// Passive floor-basket + legacy leg tickers — managed by bot_engine.py's
// _manage_spy_floor()/_manage_defensive_floor() regime-driven rebalancing,
// not by the active-trade stop-loss/take-profit/scale-out/time-stop/heat-cap
// machinery below. MUST mirror bot_engine.py's FLOOR_AND_LEG_TICKERS
// (system_config.BASE_CONFIG's FLOOR_BASKET keys + FLOOR_TICKER +
// DEFENSIVE_FLOOR_TICKER, plus legacy SVXY) — update both together whenever
// FLOOR_BASKET changes.
// R-FIX 2026-07-17: this was hardcoded to {"QQQ","SVXY","SPY"} in three
// separate places here and never updated when FLOOR_BASKET (SMH/KWEB/VXUS)
// shipped 2026-04-22, nor for DEFENSIVE_FLOOR_TICKER (GLD) — syncMonitoredPositions
// was letting those into monitoredPositions, so checkPositionOnTick's WS-driven
// exit logic applied active TIME STOP/STOP LOSS checks to them, causing
// repeated erroneous round-trip sells on the passive floor basket (5x VXUS +
// 1x SMH in one live session). executeTrades' totalDeployed heat-cap also
// over-counted floor market value as active capital. See
// research/experiments.md 2026-07-17.
// 2026-11-05: + SSO, the 2x leg of the volatility-managed SPY floor
// (system_config FLOOR_MODE "vol_managed_spy", FLOOR_VM_LEVERED_TICKER).
// 2026-11-06: + BOXX, the T-bill fund holding the floor's idle cash
// (FLOOR_VM_CASH_TICKER): floor sleeve, no stops, no POS-KILL, not heat.
const FLOOR_AND_LEG_TICKERS = new Set(["QQQ", "SVXY", "SPY", "SMH", "KWEB", "VXUS", "GLD", "SSO", "BOXX"]);

// Defensive-floor candidates that were evaluated and rejected in favor of GLD
// (see system_config.py DEFENSIVE_FLOOR_TICKER comment: "TLT/VIXY/SH/SQQQ all
// decay") — used only by syncMonitoredPositions' TIME-EXIT staleness check, in
// case one is ever held again. Not part of FLOOR_AND_LEG_TICKERS itself.
const LEGACY_DEFENSIVE_CANDIDATE_TICKERS = new Set(["VTI", "IWM", "TLT", "IEF", "SCHP"]);

// OCC option symbol detector (e.g. XLK260424P00149000) — same shape check
// already used by /api/bot/bars/:ticker below. The equity market-data stream
// (wss://stream.data.alpaca.markets/v2/iex) only accepts stock symbols; a
// "subscribe"/"unsubscribe" message containing an option symbol makes Alpaca
// reject the WHOLE batched message with code=400 "invalid syntax" — silently
// dropping any legitimate equity tickers bundled in the same call. Used to
// keep option positions out of the WS bars subscription (they still get
// full position-monitor tracking — kill/warn/time-exit — just not a live
// bars stream, which doesn't exist for options on this feed anyway).
// (Since 2026-10-13 option positions are judged by an option-scaled POS-KILL
// backstop instead of the stock -25% stop — see isPosKillExemptOption below;
// POS-WARN still applies; since 2026-11-06 TIME-EXIT does not: it closes with a
// market order and has no opening-window rule, and options_manager.py owns
// option exits, its own 21-DTE time exit included.)
function isOptionSymbol(ticker: string): boolean {
  const t = String(ticker).toUpperCase();
  return t.length > 10 || /^[A-Z]+\d{6}[CP]\d{8}$/.test(t);
}

// DAILY LINE 2026-11-05 (human-directed; measurement only — server/
// dailyLine.ts): one OPTION FILL LEDGER row per option order this file sends,
// written AFTER the order POST returned, keyed by the id the broker answered
// with (option_fill_ledger.py writes the same row shape from the Python order
// paths). These paths hold no quote (market closes, the POS-KILL backstop,
// covered-call buy-backs), so bid/ask/mid are null and the daily line counts
// their fills as unattributed — the row still names the path. A stock symbol
// or an answer without an id writes nothing. Never throws, so it cannot turn
// a sent order into an error branch.
function ledgerOptionOrder(order: unknown, symbol: string, side: string, qty: number, source: string): void {
  try {
    if (!isOptionSymbol(symbol)) return;
    const id = order && typeof order === "object" ? (order as { id?: unknown }).id : undefined;
    if (typeof id !== "string" || !id) return;
    appendOptionFillLedger(dailyLineDir(process.env), optionLedgerRow(id, symbol, side, qty, source));
  } catch (e: unknown) {
    console.error("[option-fill-ledger]", source, e instanceof Error ? e.message : e);
  }
}

// POS-KILL SCOPE FIX 2026-10-13: the ITEM 13 per-position kill
// (syncMonitoredPositions, STOCK_KILL_LOSS_PCT) is a stock-style percent
// stop. For an option — above all a just-sold short put — Alpaca's
// unrealized_plpc is measured against the premium, so the bid/ask spread
// alone reads <= -25% the moment the order fills, and POS-KILL bought it back
// at market within seconds (live 2026-10-12: DRAM -54.7% / ~-$35 in 27s; also
// T, VZ, WMB, TXG), after which T1 re-sold it — a churn loop that pays the
// spread twice per cycle. options_manager.py is the designed owner of option
// exits (LOSS_LIMIT_MULTIPLIER=2x credit for sold, 50% for bought,
// MIN_HOLD_MINUTES gate, limit orders), so option positions are excluded from
// the stock rule. Detection: explicit asset_class OR the shared OCC-shape
// check, so a missing asset_class field never re-exposes an option.
function isPosKillExemptOption(symbol: string, assetClass?: string): boolean {
  return assetClass === "us_option" || isOptionSymbol(symbol);
}

// Per-position kill threshold: stocks keep the stock rule; options get the
// option backstop for their side (see the ITEM 13 block in
// syncMonitoredPositions for why options keep a backstop at all).
function posKillThresholdPct(isOption: boolean, side: "long" | "short", stockPct: number,
                             optionShortPct: number, optionLongPct: number): number {
  if (!isOption) return stockPct;
  return side === "short" ? optionShortPct : optionLongPct;
}

// POS-KILL MARK GUARD 2026-10-29 — live near-miss at 13:30:09Z (paper
// account, first seconds of the session): the kill branch in
// syncMonitoredPositions read GOOGL261127P00300000 — a LONG put that was
// actually UP +291% (~$3,680; positions-detail 40 min later: unrealized_plpc
// 2.91) — as "position down -100.0%" and submitted a market SELL of the
// hedge. Alpaca's /v2/positions row carried current_price 0 before the
// contract's first print of the day, so unrealized_plpc read -1: a data
// artifact, not a loss. Only Alpaca's rejection ("insufficient options
// buying power for cash-secured put" — the short 310P leg's buy-back had
// filled 6 s earlier and BP had not updated) stopped a $3.7k winning hedge
// from being sold at the open for pennies. The same tick correctly killed
// GOOGL261127C00355000 at -98.8% on a real $0.06 mark, so the guard below
// must never block a genuine near-worthless kill — it only refuses to act
// on a mark that does not exist, and asks for the breach twice.
interface PosKillBreach { firstSeenMs: number; pnlPct: number }

// A usable mark from an Alpaca /v2/positions row: a present, finite,
// POSITIVE current_price AND a present, finite unrealized_plpc. "0", "",
// null, undefined and NaN all fail — the near-miss row was current_price "0"
// / unrealized_plpc "-1", and a missing plpc reads as 0.0% through the
// loop's parseFloat(... || "0"), which is just as fictional.
function posKillHasValidMark(currentPriceRaw: unknown, plpcRaw: unknown): boolean {
  if (currentPriceRaw === undefined || currentPriceRaw === null || currentPriceRaw === "") return false;
  const price = Number(currentPriceRaw);
  if (!Number.isFinite(price) || price <= 0) return false;
  if (plpcRaw === undefined || plpcRaw === null || plpcRaw === "") return false;
  return Number.isFinite(Number(plpcRaw));
}

// Two-tick confirmation of a kill breach. The first valid-mark observation
// of a breach sets the ticker PENDING; a breach already pending from an
// earlier valid-mark tick is CONFIRMED; a valid-mark tick with no breach
// clears it. Ticks WITHOUT a valid mark never reach this function: an
// unknown mark is evidence of nothing, so it neither confirms nor clears.
// The map is in-memory only — a restart forgets every pending breach and
// the count starts again, so a real breach spanning a restart exits one
// tick (~30-45 s in market hours) later than it otherwise would. That delay
// is the whole price of this guard; the near-miss was the price of not
// having it.
function posKillObserveBreach(pending: Map<string, PosKillBreach>, symbol: string,
                              breached: boolean, pnlPct: number, nowMs: number): "clear" | "pending" | "confirmed" {
  if (!breached) {
    pending.delete(symbol);
    return "clear";
  }
  if (pending.has(symbol)) return "confirmed";
  pending.set(symbol, { firstSeenMs: nowMs, pnlPct });
  return "pending";
}

// POS-KILL OPTION HOURS 2026-11-04 ([REPAIR], research/experiments.md this
// date; options-bleed diagnosis bug 2). syncMonitoredPositions runs every
// minute around the clock, so an option's kill breach was observed — and
// confirmed — on pre-market / after-hours marks, when options do not trade:
// the confirmed kill then POSTed getOrderParams(current, 'stop_loss'), which
// outside regular hours is an extended_hours limit Alpaca rejects for options
// (125 POS-KILL-ERROR rows on 10-28/29), and a breach left pending at the
// close confirmed on the first tick of the next session, at the opening
// print. Now: while the clock says the market is CLOSED, an option position's
// breach is neither observed nor kept (the pending count resets), one
// POS-KILL-OPTION-OFFHOURS line per ticker per UTC day; stocks are unchanged.
// An unknown clock (read failed) counts as open, i.e. today's behaviour —
// a kill is never withheld by a clock outage. Thresholds unchanged.
const POS_KILL_CLOCK_TTL_MS = 60_000;
// BROKER CLOCK ORDER GATE 2026-11-05: the same cached read also keeps the
// clock body (next_open / next_close) for the order gate below — one reader
// for POS-KILL and every order path, not two.
let posKillClockCache: { at: number; isOpen: boolean | null; clock?: unknown } | null = null;
/** Alpaca /v2/clock is_open, cached 60 s; null when the read fails or is malformed. */
async function posKillReadMarketOpen(): Promise<boolean | null> {
  const now = Date.now();
  if (posKillClockCache && now - posKillClockCache.at < POS_KILL_CLOCK_TTL_MS) return posKillClockCache.isOpen;
  let isOpen: boolean | null = null;
  let body: unknown = null;
  try {
    const clock = await alpaca("/v2/clock");
    if (clock && typeof clock === "object" && typeof (clock as { is_open?: unknown }).is_open === "boolean") {
      isOpen = (clock as { is_open: boolean }).is_open;
      body = clock;
    }
  } catch (err) {
    console.warn(`[pos-kill] clock read failed — option kills judged as if open: ${err instanceof Error ? err.message : err}`);
  }
  posKillClockCache = { at: now, isOpen, clock: body };
  return isOpen;
}

// BROKER CLOCK ORDER GATE 2026-11-05: the gate alpaca() consults before every
// order submission (rule, clock policy and the extended-hours stock-exit
// exception documented in server/brokerClockGate.ts). It reads the clock
// through posKillReadMarketOpen's 60 s cache and the trading calendar through
// market_calendar.py (marketHolidays / marketHalfDays).
const orderGate = createOrderGate({
  readClock: async () => { await posKillReadMarketOpen(); return posKillClockCache; },
  audit: (type: string, message: string) => audit(type, message),
  getPosition: (symbol: string) => alpaca(`/v2/positions/${encodeURIComponent(symbol)}`),
  calendar: () => ({ holidays: marketHolidays(), halfDays: marketHalfDays() }),
  isOption: (symbol: string) => isOptionSymbol(symbol),
});

// OPENING WINDOW 2026-11-05: no option exit before 09:45 ET.
// options_manager.py OPENING_WINDOW_END_ET holds the single-leg and group
// closes; POS-KILL's option backstop waits with them.
// research/options_bleed_2026-11-04.md: 53 lots closed in the session's
// first 5 minutes lost $5,083, at a median fill of 1.41x fair value.
// True from 09:30 to 09:45 America/New_York. A formatting failure counts as
// outside the window, so a kill is never withheld by a broken clock.
function isOptionOpeningWindowET(now: Date): boolean {
  try {
    const parts = new Intl.DateTimeFormat("en-US", {
      timeZone: "America/New_York", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
    }).formatToParts(now);
    const h = Number(parts.find((p) => p.type === "hour")?.value);
    const m = Number(parts.find((p) => p.type === "minute")?.value);
    if (!Number.isFinite(h) || !Number.isFinite(m)) return false;
    const mins = h * 60 + m;
    return mins >= 9 * 60 + 30 && mins < 9 * 60 + 45;
  } catch {
    return false;
  }
}

// BACKSTOP LADDER 2026-11-05 ([RULE-REVIEW]; human-approved change to the
// frozen order path: "Option backstop/emergency exit: I approve changing this
// protected path. Replace market orders with a marketable-limit ladder ...").
// POS-KILL's option exit no longer posts one market order. It runs
// server/limitLadder.ts: a limit at the bid (sell) / ask (buy), re-priced
// every stepSeconds one tickStep further through the market, and ONE market
// order for any remainder only after hardTimeoutSeconds. Stocks keep
// getOrderParams(current, 'stop_loss'). The tunables and their
// VOLTRADE_BACKSTOP_LADDER_* env overrides live in limitLadder.ts; an invalid
// override keeps the default and is logged once here.
const { config: BACKSTOP_LADDER_CONFIG, rejected: backstopLadderEnvRejected } = ladderConfigFromEnv(process.env);
if (backstopLadderEnvRejected.length > 0) {
  console.warn(`[pos-kill] backstop ladder env override(s) ignored, defaults kept: ${backstopLadderEnvRejected.join(", ")}`);
}

/**
 * The option's latest bid/ask for the backstop ladder, or null (the ladder then
 * uses its last quote, else the position's mark). Same Alpaca options quote
 * endpoint and fields as bot_engine.py's convexity overlay (GET
 * /v1beta1/options/quotes/latest, bp/ap). Feed: ALPACA_OPTIONS_FEED when set
 * (the Python resolver's override), else "indicative", the feed this paper
 * account gets (OPRA is 403, KNOWN BROKEN #25). Indicative quotes are not
 * NBBO: a sell limit above the real bid rests and walks down; one at or below
 * it is marketable.
 */
async function posKillOptionQuote(occ: string): Promise<LadderQuote | null> {
  const feed = (process.env.ALPACA_OPTIONS_FEED || "").trim() || "indicative";
  const url = `https://data.alpaca.markets/v1beta1/options/quotes/latest?symbols=${encodeURIComponent(occ)}&feed=${encodeURIComponent(feed)}`;
  try {
    const r = await fetch(url, {
      headers: { "APCA-API-KEY-ID": ALPACA_KEY, "APCA-API-SECRET-KEY": ALPACA_SECRET },
      signal: AbortSignal.timeout(BACKSTOP_LADDER_QUOTE_TIMEOUT_MS),
    });
    if (!r.ok) {
      console.warn(`[pos-kill] option quote ${occ}: HTTP ${r.status} — the ladder uses its last quote or the mark`);
      return null;
    }
    const body = (await r.json()) as { quotes?: Record<string, unknown> } | null;
    return ladderQuoteFromAlpaca(body?.quotes?.[occ]);
  } catch (err) {
    console.warn(`[pos-kill] option quote ${occ} failed: ${err instanceof Error ? err.message : String(err)} — the ladder uses its last quote or the mark`);
    return null;
  }
}

/** The ladder's wait between steps and order reads (named so the POS-KILL harnesses can run it on a fake clock). */
function posKillLadderSleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// POS-KILL STRUCTURE HOLD 2026-11-02 ([RULE-REVIEW], human-directed "fix the
// condor close … make sure we don't have this issue again"). Live 10-28/29
// (research/experiments.md 2026-11-02): this per-leg kill read the two LONG
// WINGS of the GOOGL Nov-27 iron condor as "down −99.8 %" and retried their
// liquidation every minute pre-market (122 audit lines), bought the short
// 310P back on a "−309 %" reading at $27.60 while its 300P wing was itself
// submitted for a sell on a zero mark — and options_manager's own group
// rules were firing on the same legs in the same minutes (held_for_orders
// rejections). A leg of a DEFINED-RISK structure (shared/positionLevels
// OPTIONS_DEFINED_RISK_STRATEGIES, read from voltrade_options_state.json)
// is never killed on its own: a wing at −99 % is the structure working and
// a short at −150 % of its credit is the GROUP's loss, bounded by its wings
// and closed as a unit by options_manager (v1.0.1251 pursues that close
// until the legs are gone). Single legs and undefined-risk groups (short
// straddles) keep the per-leg backstop unchanged. Prior behaviour: every
// option leg judged alone (the 2026-10-13 scope fix). Rollback trigger: a
// defined-risk structure's realized loss exceeding its max loss (wing width
// × qty × 100 − net credit) by > 10 % while the manager could not act.
// The map is read once per sync, before the per-position loop, into
// posKillStructuresCurrent (so the loop body stays harness-runnable).
const POS_KILL_STRUCTURES_TTL_MS = 60_000;
let posKillStructuresCache: { at: number; legs: Map<string, string>; readError: string | null } | null = null;
/** symbol → strategy for every leg whose recorded strategy is defined-risk; pure. */
function posKillDefinedRiskLegs(raw: unknown, definedRisk: readonly string[] = OPTIONS_DEFINED_RISK_STRATEGIES): Map<string, string> {
  const legs = new Map<string, string>();
  if (!raw || typeof raw !== "object") return legs;
  for (const [symbol, st] of Object.entries(raw as Record<string, unknown>)) {
    const strategy = st && typeof st === "object" ? (st as Record<string, unknown>).strategy : undefined;
    if (typeof strategy === "string" && definedRisk.includes(strategy)) legs.set(symbol, strategy);
  }
  return legs;
}
function posKillOptionsStructures(nowMs: number = Date.now()): Map<string, string> {
  if (posKillStructuresCache && nowMs - posKillStructuresCache.at < POS_KILL_STRUCTURES_TTL_MS) return posKillStructuresCache.legs;
  let legs = new Map<string, string>();
  let readError: string | null = null;
  try {
    const dir = fs.existsSync("/data/voltrade") ? "/data/voltrade" : "/tmp";
    legs = posKillDefinedRiskLegs(JSON.parse(fs.readFileSync(`${dir}/voltrade_options_state.json`, "utf8")));
  } catch (err) {
    readError = err instanceof Error ? err.message : String(err); // no state file yet: no leg is a structure's
  }
  posKillStructuresCache = { at: nowMs, legs, readError };
  return legs;
}

// Shared by executeTrades() and the tier dispatcher's SELL_CSP gate so both
// options-opening paths count the same thing the same way (RACE FIX
// 2026-08-03 — see the tier dispatcher comment). Excludes QQQ convexity
// overlay puts, which are hedge positions, not scanner/CSP slot consumers.
function countOptionsPositions(positions: any[]): number {
  return Array.isArray(positions)
    ? positions.filter((p: any) => {
        if (p.asset_class !== "us_option") return false;
        const sym = p.symbol || "";
        if (sym.startsWith("QQQ") && sym.includes("P") && sym.length > 10) return false;
        return true;
      }).length
    : 0;
}

// CROSS-CYCLE RACE FIX (KNOWN BROKEN #30, 2026-08-13 — third recurrence of the
// options-slot cap being breached, structural fix proposed in wishlist.md,
// this is that fix, Option 1 "count open orders too"). Every SELL_CSP is
// submitted as an Alpaca DAY LIMIT order that returns "submitted" with no fill
// confirmation (options_execution.py submit_options_order) — a still-resting
// order is a real slot commitment (it can fill at any moment) but was
// invisible to both enforcement points because they only re-fetched FILLED
// positions via /v2/positions. Companion to countOptionsPositions(): only
// counts SELL (opening) single-leg option orders — a "buy" order closes an
// existing short position and frees a slot rather than consuming one, so it
// must never be counted here. Same QQQ-convexity-overlay exclusion as
// countOptionsPositions so the two stay conceptually paired; callers add
// this to countOptionsPositions()'s result to get the true live slot count.
// RESTING MULTI-LEG ORDERS (2026-11-06, server/mlegOpenOrders.ts): a multi-leg
// OPENING order (order_class "mleg", empty top-level side/symbol) counts each
// opening leg, as countOptionsPositions counts each leg once it fills. The
// callers read the open orders with nested=true so the legs are present.
function countOpenOptionsOpeningOrders(orders: Array<{ side?: string; symbol?: string; order_class?: string; legs?: unknown }>): number {
  // a slot leg: an option symbol that is not a QQQ convexity-overlay put
  const isSlotLeg = (sym: string) => isOptionSymbol(sym) && !(sym.startsWith("QQQ") && sym.includes("P") && sym.length > 10);
  return Array.isArray(orders)
    ? orders.reduce((n, o) => {
        const legs = mlegOpeningLegs(o);
        if (legs.length) return n + legs.filter((l) => isSlotLeg(String(l.symbol || ""))).length;
        if (o.side !== "sell") return n;
        const sym = o.symbol || "";
        return isSlotLeg(sym) ? n + 1 : n;
      }, 0)
    : 0;
}

// ─── ET Hour Helper + Order Params — extracted to ./orderParams (see top imports) for unit testing ──

const state = {
  active: true,  // Bot starts automatically — always on unless killed
  killSwitch: false,
  dailyPnL: 0,
  dailyLossLimit: DAILY_LOSS_LIMIT,
  positionSizeMultiplier: 1.0, // Legacy — diagnostics can still reduce this as emergency brake
  minScoreThreshold: 65,
  diagCycleCount: 0,
  consecutiveStopLosses: 0,
  circuitBreakerUntil: 0,  // epoch ms — paused until this time
  alpacaFailCount: 0,       // consecutive Alpaca ping failures
  morningQueueExecuted: false, // Track if we ran the morning queue today
  equityPeak: 0,              // High water mark for max drawdown kill switch
  // Kill switch triggers at -20% from peak. [RULE-REVIEW] 2026-11-05: was -10%
  // (prior value). Over the floor study's 1993-2026 sample, a -10% kill froze the
  // volatility-managed floor 37 times (15 since 2013) and cost growth; at -20% it
  // fires 5 times, only in real crashes. It now sits behind bot_engine's 18% DD
  // halt (entries stop, floor reduce-only), its layer order. Rollback: -10.
  maxDrawdownPct: -20,
};

// ─── SSE Clients ────────────────────────────────────────────────────────────
const sseClients: Set<any> = new Set();
trackSet("bot.sseClients", sseClients); // memory audit 2026-11-03 A0
registerBuiltinHeapGauges(); // dtcc.seenIds / entityGraph.graphCache / requestLog.ring (heapGauges.ts)

function broadcastSSE(data: any) {
  for (const client of sseClients) {
    try { client.write(`data: ${JSON.stringify(data)}\n\n`); } catch {}
  }
}

function audit(action: string, detail: string) {
  const entry = { time: new Date().toISOString(), type: action, action, detail, message: detail };
  // OOM fix: removed in-memory auditLog accumulation — always read from SQLite instead
  console.log(`[BOT] ${action}: ${detail}`);
  broadcastSSE(entry);
  // Persist to database (survives deploys)
  try { persistAudit(action, detail); } catch {}
}

// ─── Notifications ──────────────────────────────────────────────────────────
interface Notification {
  time: string;
  type: string;
  message: string;
  read: boolean;
}

const notifications: Notification[] = [];

function notify(type: string, message: string) {
  notifications.unshift({ time: new Date().toISOString(), type, message, read: false });
  if (notifications.length > 100) notifications.length = 100;
  console.log(`[NOTIFY] ${type}: ${message}`);
}

// ─── Performance / Learning Loop ────────────────────────────────────────────
interface TradeResult {
  ticker: string;
  side: string;
  entryPrice: number;
  exitPrice: number;
  pnl: number;
  pnlPct: number;
  strategy: string;
  score: number;
  rulesScore: number | null;  // Score before ML blend (for attribution)
  mlScore: number | null;     // ML-only score (for attribution)
  instrument: string;         // stock / etf / options
  entryFeatures: any;         // 52-feature snapshot at entry (for ML exit model)
  exitContext: any;           // Stop phase, R-multiple, ATR at exit
  holdingDays: number;
  timestamp: string;
}

const tradeResults: TradeResult[] = [];

// In-memory equity curve, newest row first (one {date, value, pnl} row per UTC day).
// RETENTION 2026-11-06: up to EQUITY_CURVE_MAX_ROWS rows, the OLDEST dropped first.
// Prior: 365 rows, and recordDailyEquity's trim removed the NEWEST row (unshift then
// shift), so from the 366th day (~2027-05-06 for this account) every new day was
// added and removed in the same call: the curve, the SPY benchmark, the scoreboard
// and the daily line would have frozen on that date. Ten years of rows is ~0.2 MB
// on disk and keeps the account's inception row for since-inception comparisons.
// UI FIX 2026-05-05 batch 9: equity curve was in-memory only. Every Railway
// redeploy wiped it, so the dashboard chart only ever showed "today" or
// at most 1-2 days of history. Now load from disk on startup, persist
// after each daily snapshot. Stays in /data/voltrade so it survives.
const EQUITY_CURVE_MAX_ROWS = 3660;
const EQUITY_CURVE_PATH = "/data/voltrade/voltrade_equity_curve.json";
const EQUITY_CURVE_FALLBACK = "/tmp/voltrade_equity_curve.json";
const equityCurve: Array<{ date: string; value: number; pnl: number }> = (() => {
  for (const p of [EQUITY_CURVE_PATH, EQUITY_CURVE_FALLBACK]) {
    try {
      if (fs.existsSync(p)) {
        const raw = fs.readFileSync(p, "utf8");
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          // Sanity-check shape — only keep records that look like equity points
          return parsed.filter((d: any) =>
            d && typeof d.date === "string" && typeof d.value === "number"
          ).slice(0, EQUITY_CURVE_MAX_ROWS);
        }
      }
    } catch (e: any) {
      console.error(`[equity-curve] could not load ${p}:`, e?.message || e);
    }
  }
  return [];
})();

function saveEquityCurve() {
  for (const p of [EQUITY_CURVE_PATH, EQUITY_CURVE_FALLBACK]) {
    try {
      // Make sure parent dir exists; ignore if already there
      const dir = p.substring(0, p.lastIndexOf("/"));
      try { fs.mkdirSync(dir, { recursive: true }); } catch {}
      fs.writeFileSync(p, JSON.stringify(equityCurve));
      return; // Stop on first successful write
    } catch (e: any) {
      // Try fallback path
      console.error(`[equity-curve] could not save to ${p}:`, e?.message || e);
    }
  }
}

// KNOWN BROKEN #7 FIX 2026-07-03 (human-approved): the max-drawdown kill
// switch's high-water mark (state.equityPeak) was in-memory only, so every
// deploy/restart re-based drawdown protection from current equity — frequent
// autonomous deploys silently defanged it. Persist the peak exactly like the
// equity curve above (volume path + /tmp fallback), restore on boot. The
// halt logic itself is untouched — this only preserves its input.
const EQUITY_PEAK_PATH = "/data/voltrade/voltrade_equity_peak.json";
const EQUITY_PEAK_FALLBACK = "/tmp/voltrade_equity_peak.json";

function loadEquityPeak(): number {
  for (const p of [EQUITY_PEAK_PATH, EQUITY_PEAK_FALLBACK]) {
    try {
      if (fs.existsSync(p)) {
        const parsed = JSON.parse(fs.readFileSync(p, "utf8"));
        const peak = parseFloat(parsed?.equityPeak);
        if (Number.isFinite(peak) && peak > 0) return peak;
      }
    } catch (e: any) {
      console.error(`[equity-peak] could not load ${p}:`, e?.message || e);
    }
  }
  return 0;
}

function saveEquityPeak() {
  for (const p of [EQUITY_PEAK_PATH, EQUITY_PEAK_FALLBACK]) {
    try {
      const dir = p.substring(0, p.lastIndexOf("/"));
      try { fs.mkdirSync(dir, { recursive: true }); } catch {}
      fs.writeFileSync(p, JSON.stringify({ equityPeak: state.equityPeak, savedAt: new Date().toISOString() }));
      return;
    } catch (e: any) {
      console.error(`[equity-peak] could not save to ${p}:`, e?.message || e);
    }
  }
}

// Restore the high-water mark on boot so restarts don't reset drawdown
// protection. If no file exists yet (first boot), the existing lazy seeding
// at the kill-switch sites behaves exactly as before.
state.equityPeak = loadEquityPeak();

// R16 2026-07-07: the kill-switch LATCH was memory-only — every deploy booted
// the bot ACTIVE, opening a live trading window until the next tier-1 equity
// read re-killed it (observed 2026-07-07 during the Alpaca account-state
// incident: ~50-minute window, $21.6k of buys, on an account whose state was
// in dispute). Persist the latch exactly like the peak above: restore on
// boot, save on every transition. The owner /api/bot/kill toggle remains the
// ONLY clear path — a deploy can no longer un-kill the bot.
const KILL_SWITCH_PATH = "/data/voltrade/voltrade_kill_switch.json";
const KILL_SWITCH_FALLBACK = "/tmp/voltrade_kill_switch.json";

// AUTO-RESUME (2026-09-28, human-directed — see server/killSwitchAutoResume.ts)
// needs WHY and WHEN the latch was set, not just whether: the reason/savedAt
// this file has always carried are now read back too, plus lastAutoResumeAt
// (anti-flap). Old files ({killSwitch} or {killSwitch, reason, savedAt}) still
// parse — the extra field is optional in both directions.
let killSwitchMeta: { reason: string | null; savedAtMs: number | null; lastAutoResumeAtMs: number | null } =
  { reason: null, savedAtMs: null, lastAutoResumeAtMs: null };

function loadKillSwitch(): boolean {
  for (const p of [KILL_SWITCH_PATH, KILL_SWITCH_FALLBACK]) {
    try {
      if (fs.existsSync(p)) {
        const rec = parseKillSwitchRecord(JSON.parse(fs.readFileSync(p, "utf8")));
        if (rec) {
          killSwitchMeta = { reason: rec.reason, savedAtMs: rec.savedAtMs, lastAutoResumeAtMs: rec.lastAutoResumeAtMs };
          return rec.killSwitch;
        }
      }
    } catch (e: any) {
      console.error(`[kill-switch] could not load ${p}:`, e?.message || e);
    }
  }
  return false;
}

function saveKillSwitch(reason: string, opts: { autoResume?: boolean } = {}) {
  const nowMs = Date.now();
  killSwitchMeta = {
    reason,
    savedAtMs: nowMs,
    lastAutoResumeAtMs: opts.autoResume ? nowMs : killSwitchMeta.lastAutoResumeAtMs,
  };
  const lastAutoResumeAt = killSwitchMeta.lastAutoResumeAtMs !== null
    ? new Date(killSwitchMeta.lastAutoResumeAtMs).toISOString() : undefined;
  for (const p of [KILL_SWITCH_PATH, KILL_SWITCH_FALLBACK]) {
    try {
      const dir = p.substring(0, p.lastIndexOf("/"));
      try { fs.mkdirSync(dir, { recursive: true }); } catch {}
      fs.writeFileSync(p, JSON.stringify({ killSwitch: state.killSwitch, reason, savedAt: new Date(nowMs).toISOString(), lastAutoResumeAt }));
      return;
    } catch (e: any) {
      console.error(`[kill-switch] could not save to ${p}:`, e?.message || e);
    }
  }
}

state.killSwitch = loadKillSwitch();
if (state.killSwitch) {
  console.log(`[kill-switch] restored ON from disk (reason: ${JSON.stringify(killSwitchMeta.reason)}) — bot boots halted; the owner /api/bot/kill toggle clears it, and a drawdown-kill latch on the PAPER account may auto-resume (server/killSwitchAutoResume.ts)`);
}

// Live auto-resume status, surfaced on /api/bot/status and /api/health
// (payload only — never the health HTTP code, see server/healthGate.ts).
interface AutoResumeStatus {
  eligible: boolean;
  latchReason: string | null;
  outcome: string;
  classification: string | null;
  basis: string | null;
  reason: string;
  consecutiveOk: number;
  required: number;
  lastEvaluation: string | null;
  nextCheck: string | null;
  numbers: AutoResumeNumbers | null;
  lastResume: { at: string; basis: string; priorPeak: number; newPeak: number } | null;
}
const autoResumeStatus: AutoResumeStatus = {
  eligible: false, latchReason: null, outcome: "NOT_EVALUATED", classification: null, basis: null,
  reason: "not evaluated yet (evaluates on tier-1 cycles while latched)", consecutiveOk: 0,
  required: AUTO_RESUME.CONSECUTIVE_OK_REQUIRED, lastEvaluation: null, nextCheck: null, numbers: null,
  lastResume: null,
};

// ─── LIVENESS ALARM (Amendment 2 runtime half, human-approved 2026-07-04) ──
// The loop paused/halted >2 market hours (or 24h wall-clock) degrades
// /api/health. Heartbeat persisted like equityPeak so deploys never reset
// the darkness clock; Railway's healthcheck polling drives the assessment,
// the 60s touch below keeps the stamp fresh regardless.
const LIVENESS_PATH = "/data/voltrade/voltrade_liveness.json";
const LIVENESS_FALLBACK = "/tmp/voltrade_liveness.json";

function loadLiveness(): LivenessFile | null {
  for (const p of [LIVENESS_PATH, LIVENESS_FALLBACK]) {
    try {
      if (fs.existsSync(p)) {
        // 2026-11-12: parsed by liveness.ts (also keeps the active run's two stamps)
        const parsed = parseLivenessFile(JSON.parse(fs.readFileSync(p, "utf8")));
        if (parsed) return parsed;
      }
    } catch (e: any) {
      console.error(`[liveness] could not load ${p}:`, e?.message || e);
    }
  }
  return null;
}

function saveLiveness(v: LivenessFile) {
  for (const p of [LIVENESS_PATH, LIVENESS_FALLBACK]) {
    try {
      const dir = p.substring(0, p.lastIndexOf("/"));
      try { fs.mkdirSync(dir, { recursive: true }); } catch {}
      fs.writeFileSync(p, JSON.stringify({ ...v, savedAt: new Date().toISOString() }));
      return;
    } catch (e: any) {
      console.error(`[liveness] could not save to ${p}:`, e?.message || e);
    }
  }
}

let livenessState: LivenessFile | null = loadLiveness();

// JOB HEARTBEATS (Phase 3 "no silent failures", 2026-10-27): every scheduled
// job's last runs vs its registered cadence (server/jobHeartbeat.ts). Read by
// the token-gated `heartbeats` diag probe (the external watchdog polls it)
// and, compact and informational only, by /api/health.
const PROCESS_BOOT_AT_MS = Date.now() - Math.round(process.uptime() * 1000);
function jobHeartbeatReport() {
  return evaluateHeartbeats(Date.now(), heartbeatStore().snapshot(), JOB_REGISTRY, {
    calendar: { holidays: marketHolidays(), halfDays: marketHalfDays() },
    bootAtMs: PROCESS_BOOT_AT_MS,
    env: process.env,
  });
}
/** The same report for an unauthenticated reader: the /data Pipeline health
 *  panel's "Scheduled jobs" section (no free text; jobHeartbeat.publicJobsView). */
export function publicJobsReport(): PublicJobsView {
  return publicJobsView(jobHeartbeatReport());
}

setInterval(() => {
  try {
    // active → fresh stamp (new object) → saved each minute; inactive →
    // same object back (or a one-time seed) → no disk churn while dark.
    const activeNow = state.active && !state.killSwitch;
    const next = nextLiveness(livenessState, activeNow, Date.now());
    if (next !== livenessState) { livenessState = next; saveLiveness(next); }
    // Re-escalation (found 2026-09-23, KNOWN BROKEN #42/#43): the trip
    // alert above (sendEmailAlert on the drawdown-kill itself) fires once.
    // Nothing previously re-notified while the loop stayed dark, and a
    // real incident went 13 days before a session caught that gap — this
    // closes it with a periodic reminder, gated so it can never fire more
    // than once per LIVENESS_REMINDER_INTERVAL_HOURS regardless of how
    // often this interval ticks.
    const lv = loopDark(livenessState, activeNow, Date.now());
    if (shouldSendLivenessReminder(lv.dark, livenessState?.lastReminderAt, Date.now())) {
      const withReminder: LivenessFile = { ...(livenessState as LivenessFile), lastReminderAt: Date.now() };
      livenessState = withReminder;
      saveLiveness(withReminder);
      sendEmailAlert(
        "Trading Loop Still Dark — Resume Decision Needed",
        `${lv.detail} Recurring reminder (every ${LIVENESS_REMINDER_INTERVAL_HOURS}h while dark) so a resume decision can't go silent for days at a time.`,
      );
    }
  } catch {}
}, 60_000);

// ─── Email Alerts (Resend) ────────────────────────────────────────────────────
const RESEND_KEY = process.env.RESEND_KEY || "";
const ALERT_EMAIL = process.env.ALERT_EMAIL || "mctils12@gmail.com";

async function sendEmailAlert(subject: string, body: string) {
  if (!RESEND_KEY) return;
  try {
    await fetch("https://api.resend.com/emails", {
      method: "POST",
      headers: { "Authorization": `Bearer ${RESEND_KEY}`, "Content-Type": "application/json" },
      body: JSON.stringify({
        from: EMAIL_FROM,
        to: [ALERT_EMAIL],
        subject: `[VolTradeAI] ${subject}`,
        html: `<div style="font-family:monospace;background:#0a0a0a;color:#00ffd5;padding:20px;border-radius:8px;">
          <h2 style="color:#ff4444;">${subject}</h2>
          <p>${body}</p>
          <p style="color:#666;margin-top:20px;">— VolTradeAI Automated Alert</p>
        </div>`,
      }),
    });
    audit("EMAIL", `Alert sent: ${subject}`);
  } catch (err: any) {
    console.error("[email-alert]", err?.message || err);
  }
}

// ─── Exit recorder (2026-11-18) ──────────────────────────────────────────────
// A killed process writes nothing. This one says "still here" every 10 s to a
// small file, so the NEXT boot can report when it was last alive and what it
// looked like (server/exitRecorder.ts; begun in registerBotRoutes).
const exitRecorder = createExitRecorder({
  file: exitRecorderFile(process.env),
  fs,
  now: () => Date.now(),
  audit: (action, detail) => audit(action, detail),
  sample: () => {
    const m = process.memoryUsage();
    return { heapUsedMB: Math.round(m.heapUsed / 1048576), rssMB: Math.round(m.rss / 1048576), cgroupUsageMB: memoryCeiling().cgroupUsageMB };
  },
  version: pkgVersion,
  pid: process.pid,
});
let exitRecorderServing = false;
// 2026-11-19: Node's own report of a fatal error (heap limit, failed allocation),
// written to the volume; the next boot posts a summary and deletes the raw file
// (server/fatalReport.ts).
const fatalReports = createFatalReports({ dir: fatalReportDir(process.env), fs, audit: (action, detail) => audit(action, detail) });
// server/index.ts marks "routes_registered" and "listening" through
// exitRecorder.ts markBootStage(): on 2026-11-18 seven boots died ~3 s after
// their "Server boot" row and nothing says how far they got.
setActiveRecorder(exitRecorder);

// ─── Graceful Shutdown ───────────────────────────────────────────────────────
async function gracefulShutdown(signal: string) {
  exitRecorder.end(signal);   // first: a shutdown cut short by SIGKILL is still a requested stop
  try {
    const resolved = resolveInflightRefreshes();
    if (resolved.length) audit("SHUTDOWN", `Resolved in-flight refresh markers (clean stop, not a crash): ${resolved.join(", ")}`);
  } catch (err) {
    console.error("[shutdown] resolveInflightRefreshes failed:", String(err));
  }
  audit("SHUTDOWN", `Received ${signal} — cancelling open orders and shutting down...`);
  try {
    await alpaca("/v2/orders", { method: "DELETE" }); // Cancel ALL open orders
    audit("SHUTDOWN", "All open orders cancelled");
  } catch (err: any) {
    audit("SHUTDOWN-ERROR", `Failed to cancel orders: ${err?.message}`);
  }
  persistAudit("SHUTDOWN", `Graceful shutdown on ${signal}`);
  process.exit(0);
}

process.on("SIGTERM", () => gracefulShutdown("SIGTERM"));
process.on("SIGINT", () => gracefulShutdown("SIGINT"));

// Strategy weights — start equal, adjusted by learning loop
const strategyWeights = {
  momentum: 0.25,
  mean_reversion: 0.20,
  vrp: 0.25,
  squeeze: 0.15,
  volume: 0.15,
};

async function trackClosedTrades() {
  try {
    const orders = await alpaca("/v2/orders?status=closed&limit=50");
    if (!Array.isArray(orders)) return;

    const knownIds = new Set(tradeResults.map(t => t.ticker + t.timestamp));

    for (const order of orders) {
      if (!order.filled_at) continue;
      const key = order.symbol + order.filled_at;
      if (knownIds.has(key)) continue;

      const entryPrice = parseFloat(order.filled_avg_price || 0);
      const exitPrice = parseFloat(order.filled_avg_price || 0); // simplified — same fill price

      // OOM fix: strip entryFeatures/exitContext from in-memory array — they're
      // only needed for ML feedback (written to file), not for the dashboard
      tradeResults.unshift({
        ticker: order.symbol,
        side: order.side,
        entryPrice,
        exitPrice,
        pnl: 0, // Will be updated when matched buy/sell pairs found
        pnlPct: 0,
        strategy: "auto",
        score: 0,
        rulesScore: null,  // Populated when trade originates from scan
        mlScore: null,     // Populated when trade originates from scan
        instrument: "stock",
        entryFeatures: null,
        exitContext: null,
        holdingDays: 0,
        timestamp: order.filled_at,
      });

      if (tradeResults.length > 200) tradeResults.length = 200;
    }

    // FIX 2026-04-20 (Bug #25 v2 — COMPLETE): Compute real pnl_pct by pairing
    // buys and sells on the same symbol. BOTH sides get backfilled (previously
    // only sells did). Also cross-reference scan-origin trades to recover
    // entry_features for ML training labels.
    try {
      const bySymbol: Record<string, { buys: any[]; sells: any[] }> = {};
      for (const t of tradeResults.slice(0, 100)) {
        const sym = t.ticker;
        if (!bySymbol[sym]) bySymbol[sym] = { buys: [], sells: [] };
        const sideLower = (t.side || "").toLowerCase();
        if (sideLower === "buy") bySymbol[sym].buys.push(t);
        else if (sideLower === "sell" || sideLower === "sell_short") bySymbol[sym].sells.push(t);
      }
      for (const sym of Object.keys(bySymbol)) {
        const { buys, sells } = bySymbol[sym];
        if (buys.length === 0 || sells.length === 0) continue;
        // Average entry from buys, average exit from sells
        const avgBuy = buys.reduce((s, b) => s + b.entryPrice, 0) / buys.length;
        const avgSell = sells.reduce((s, b) => s + b.exitPrice, 0) / sells.length;
        if (avgBuy > 0 && avgSell > 0) {
          const realPnlPct = ((avgSell - avgBuy) / avgBuy) * 100;
          const roundedPnl = Math.round(realPnlPct * 100) / 100;
          // Bug #25 completion 2026-04-20: backfill BOTH sides with real pnl
          // Previously only sells got pnl; buys stayed at 0 and couldn't be
          // used for ML training because they appeared as flat trades.
          for (const s of sells) {
            if (s.pnlPct === 0 || s.pnlPct === null) {
              s.pnlPct = roundedPnl;
              s.entryPrice = avgBuy;
              s.exitPrice = avgSell;
            }
          }
          for (const b of buys) {
            if (b.pnlPct === 0 || b.pnlPct === null) {
              b.pnlPct = roundedPnl;
              b.entryPrice = avgBuy;
              b.exitPrice = avgSell;
            }
          }
        }
      }
    } catch (pairErr: any) { /* non-critical */ }

    // Adjust strategy weights based on recent performance
    adjustStrategyWeights();
  } catch (e: any) {
    audit("LEARN-ERROR", `Track closed trades failed: ${e.message}`);
  }
}

let lastWeightAdjustLog = 0; // Throttle LEARN audit log — max once per 30 min
// Deployment timestamp — only trades AFTER this should influence weight adjustments.
// All pre-deploy trades ran on broken code (pre-27-bug-fix, pre-scale-out,
// pre-HEAT-CAP fix) and their outcomes reflect bugs, not strategy quality.
//
// REPAIR (research/open_questions.md KNOWN BROKEN — found via live
// /api/diag/audit this session): this used to be `new Date().toISOString()`,
// recomputed on every process boot. Railway redeploys on every merge to
// main — including merges with zero trading-logic relevance (a new
// /api/v1 data mirror, a docs fix) — multiple times per day. Each redeploy
// silently moved the "clean code" boundary to "right now," so
// adjustStrategyWeights() below was never actually learning from a stable
// post-fix sample — it was reacting to whatever handful of trades closed
// in the few hours since the last unrelated merge, live-verified this
// session: a 0% win rate over exactly 20 trades closed in the ~2 hours
// since the day's most recent deploy was driving real weight shifts
// (VRP toward its 40% cap, momentum toward its 15% floor) on pure
// small-sample noise, then resetting again at the next restart. This is a
// PRIORITY-2 (integrity of learning) defect: the boundary must reflect one
// deliberate historical cutover, not "since last boot." Persisted the same
// way EQUITY_CURVE_PATH survives redeploys above — set once, read back on
// every subsequent boot — so it only moves when a human deliberately
// clears the file for a real future cutover (e.g. after fixing another
// broad, outcome-corrupting bug).
const DEPLOY_TIMESTAMP_PATH = "/data/voltrade/voltrade_deploy_timestamp.json";
const DEPLOY_TIMESTAMP_FALLBACK = "/tmp/voltrade_deploy_timestamp.json";
function loadOrInitDeployTimestamp(paths: string[]): string {
  for (const p of paths) {
    try {
      if (fs.existsSync(p)) {
        const raw = fs.readFileSync(p, "utf8");
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed.deployTimestamp === "string") return parsed.deployTimestamp;
      }
    } catch (e) {
      console.error(`[deploy-timestamp] could not load ${p}:`, e instanceof Error ? e.message : e);
    }
  }
  // First boot ever (or every persisted copy was unreadable) — mint one now
  // and persist it so it survives every future restart.
  const now = new Date().toISOString();
  for (const p of paths) {
    try {
      const dir = p.substring(0, p.lastIndexOf("/"));
      fs.mkdirSync(dir, { recursive: true });
      fs.writeFileSync(p, JSON.stringify({ deployTimestamp: now }));
      return now;
    } catch (e) {
      console.error(`[deploy-timestamp] could not save to ${p}:`, e instanceof Error ? e.message : e);
    }
  }
  return now;
}
const DEPLOY_TIMESTAMP = loadOrInitDeployTimestamp([DEPLOY_TIMESTAMP_PATH, DEPLOY_TIMESTAMP_FALLBACK]);

function adjustStrategyWeights() {
  // Only learn from trades that closed AFTER this deployment (clean code)
  // Pre-deploy trades ran on broken code — their win/loss reflects bugs, not signals
  const recent = tradeResults
    .filter(t => t.timestamp && t.timestamp >= DEPLOY_TIMESTAMP)
    .slice(0, 20);
  if (recent.length < 5) return; // Need 5+ post-deploy trades before adjusting

  const winRate = recent.filter(t => t.pnl > 0).length / recent.length;
  if (winRate < 0.4) {
    // Adjust weights silently every cycle, but only LOG once per 30 minutes
    strategyWeights.vrp = Math.min(0.40, strategyWeights.vrp + 0.02);
    strategyWeights.momentum = Math.max(0.15, strategyWeights.momentum - 0.01);
    strategyWeights.volume = Math.max(0.10, strategyWeights.volume - 0.01);
    if (Date.now() - lastWeightAdjustLog > 1800000) { // 30 minutes
      audit("LEARN", `Win rate ${(winRate * 100).toFixed(0)}% (${recent.length} post-deploy trades) — shifting weight toward VRP/squeeze (momentum: ${(strategyWeights.momentum * 100).toFixed(0)}%, VRP: ${(strategyWeights.vrp * 100).toFixed(0)}%)`);
      lastWeightAdjustLog = Date.now();
    }
  } else if (winRate > 0.65) {
    strategyWeights.momentum = Math.min(0.30, strategyWeights.momentum + 0.01);
    if (Date.now() - lastWeightAdjustLog > 1800000) {
      audit("LEARN", `Win rate ${(winRate * 100).toFixed(0)}% (${recent.length} post-deploy trades) — restoring balanced weights (momentum: ${(strategyWeights.momentum * 100).toFixed(0)}%)`);
      lastWeightAdjustLog = Date.now();
    }
  }
}

function recordDailyEquity() {
  alpaca("/v2/account").then((acct: any) => {
    if (!acct || !acct.portfolio_value) return;
    const date = new Date().toISOString().split("T")[0];
    const value = parseFloat(acct.portfolio_value);
    const pnl = parseFloat(acct.equity) - parseFloat(acct.last_equity);

    // Only record once per day
    const last = equityCurve[0];
    if (last && last.date === date) {
      last.value = value;
      last.pnl = pnl;
    } else {
      equityCurve.unshift({ date, value, pnl });
      // Newest is at [0]: trim from the END (the oldest rows).
      if (equityCurve.length > EQUITY_CURVE_MAX_ROWS) equityCurve.length = EQUITY_CURVE_MAX_ROWS;
    }
    // UI FIX batch 9: persist after every update so we don't lose history
    // on the next redeploy.
    saveEquityCurve();
  }).catch(() => {});
}

// Phase 6: Pre-trade security check
async function checkTradeAllowed(portfolioValue: number, tradeValue: number): Promise<{ allowed: boolean; reason?: string }> {
  // 1. Kill switch check
  if (state.killSwitch) {
    return { allowed: false, reason: KILL_PRETRADE_REASON };
  }
  // 2. Daily loss limit check
  if (state.dailyPnL !== 0 && portfolioValue > 0) {
    const dailyPnLPct = (state.dailyPnL / portfolioValue) * 100;
    if (dailyPnLPct <= DAILY_LOSS_LIMIT) {
      return { allowed: false, reason: `Daily loss limit of ${DAILY_LOSS_LIMIT}% exceeded. Bot stopped for today.` };
    }
  }
  // 3. Position size check
  if (portfolioValue > 0 && tradeValue / portfolioValue > MAX_POSITION_SIZE) {
    return { allowed: false, reason: `Trade exceeds max position size of ${MAX_POSITION_SIZE * 100}% of portfolio.` };
  }
  // 4. Total exposure check (simplified)
  return { allowed: true };
}

// ─── Options order — LIVE execution via Alpaca (Level 3 approved) ────────────
async function placeOptionsOrder(
  ticker: string,
  optionType: "call" | "put",
  strike: number,
  expiry: string,
  side: "buy" | "sell",
  qty: number
) {
  // Alpaca options use OCC symbol format: AAPL260418C00250000
  const strikeStr = (strike * 1000).toFixed(0).padStart(8, "0");
  const dateStr = expiry.replace(/-/g, "").substring(2); // YYMMDD
  const typeChar = optionType === "call" ? "C" : "P";
  const occSymbol = `${ticker.toUpperCase()}${dateStr}${typeChar}${strikeStr}`;

  audit("OPTIONS", `${side.toUpperCase()} ${qty}x ${ticker} $${strike} ${optionType} exp:${expiry} [OCC: ${occSymbol}]`);

  try {
    const orderPayload = {
      symbol: occSymbol,
      qty: String(qty),
      side: side,
      type: "limit" as const,
      time_in_force: "day" as const,
      limit_price: "0",  // Will be set by Python execution path
    };

    // Use Python options_execution for smart pricing and submission
    const tradeData = {
      occ_symbol: occSymbol,
      ticker: ticker,
      option_type: optionType,
      strike: strike,
      expiry: expiry,
      side: side,
      qty: qty,
    };
    const optTmpPath = `/tmp/opt_order_${ticker}_${Date.now()}.json`;
    fs.writeFileSync(optTmpPath, JSON.stringify(tradeData));

    const { stdout, stderr } = await execPythonSerialized(
      `python3 -c "
import json, sys, os
sys.path.insert(0, '.')
from options_execution import submit_options_order
trade = json.load(open('${optTmpPath}'))
os.remove('${optTmpPath}')
result = submit_options_order(trade)
print(json.dumps(result))
"`,
      { timeout: 15000 }
    );

    const result = JSON.parse(stdout.trim());
    
    if (result.status === "submitted" || result.status === "filled") {
      audit("OPTIONS-EXEC", `FILLED: ${side.toUpperCase()} ${qty}x ${occSymbol} | order=${result.order_id || "?"}`);
      notify("trade", `OPTIONS: ${side.toUpperCase()} ${qty}x ${ticker} $${strike} ${optionType.toUpperCase()} (${expiry})`);
      return { status: result.status, occ_symbol: occSymbol, order_id: result.order_id, detail: result.detail };
    } else {
      audit("OPTIONS-ERROR", `Order rejected: ${result.detail || result.error || "unknown"}`);
      return { status: "error", occ_symbol: occSymbol, message: result.detail || "Order rejected" };
    }
  } catch (err: any) {
    const errMsg = err?.stderr?.slice(-200) || err?.message || "Unknown error";
    audit("OPTIONS-ERROR", `Execution failed: ${errMsg}`);
    return { status: "error", occ_symbol: occSymbol, message: errMsg };
  }
}

// ─── Routes ─────────────────────────────────────────────────────────────────
// ─── Persistent Audit Log (survives deploys) ────────────────────────────────
import { db } from "./auth";
// [RULE-REVIEW] 2026-10-27: table + (time) and (type, id) indexes; retention
// is time-based now — see server/auditRetention.ts for the window, the row
// cap and the disk estimate.
try {
  ensureAuditSchema(db);
} catch (err: any) {
  console.error("[audit] schema/index setup failed:", err?.message || err);
}
let auditInsertsSincePrune = 0;

// REPAIR 2026-07-13 (KNOWN BROKEN #18 follow-up, see server/dbWriteTiming.ts
// for the full evidence trail): `db` (from server/auth.ts, a FROZEN PATH —
// this call configures the already-exported connection from bot.ts instead
// of editing that file) defaulted to SQLite's rollback-journal mode on
// `/data`, the Railway persistent volume. WAL avoids a per-transaction
// journal-file create/fsync/delete cycle; `synchronous` is left at its FULL
// default so durability for auth.ts's users/sessions tables is unchanged.
try {
  const mode = db.pragma("journal_mode = WAL", { simple: true });
  audit("STARTUP", `SQLite journal_mode=${mode} (KNOWN BROKEN #18 follow-up)`);
} catch (err: any) {
  audit("STARTUP", `SQLite WAL pragma failed: ${String(err?.message || err).slice(0, 200)}`);
}

function persistAudit(type: string, message: string) {
  try {
    const insertStart = Date.now();
    db.prepare("INSERT INTO audit_log (time, type, message) VALUES (?, ?, ?)").run(
      new Date().toISOString(), type, message.slice(0, 500)
    );
    const insertMs = Date.now() - insertStart;

    // [RULE-REVIEW] 2026-10-27: was a per-insert "keep the newest 2000 rows"
    // delete (~3 market hours of history). Now a periodic prune to the
    // retention window / row cap (server/auditRetention.ts).
    let deleteMs = 0;
    auditInsertsSincePrune++;
    if (auditInsertsSincePrune >= AUDIT_PRUNE_EVERY_INSERTS) {
      auditInsertsSincePrune = 0;
      const deleteStart = Date.now();
      pruneAuditLog(db, Date.now());
      deleteMs = Date.now() - deleteStart;
    }

    // Guard on `type` to bound recursion to one level (the nested
    // audit("DB-SLOW-WRITE", ...) call below re-enters persistAudit with
    // type="DB-SLOW-WRITE", which this check refuses to re-trigger on).
    if (type !== "DB-SLOW-WRITE" && (isSlowDbWrite(insertMs) || isSlowDbWrite(deleteMs))) {
      audit("DB-SLOW-WRITE", formatSlowWriteMessage(insertMs, deleteMs));
    }
  } catch {}
}

function getPersistedAuditLog(limit = 100): AuditRow[] {
  try {
    return queryAuditLog(db, { limit });
  } catch { return []; }
}

function getAuditLogCount(): number {
  try {
    const row = db.prepare("SELECT COUNT(*) as cnt FROM audit_log").get() as any;
    return row?.cnt ?? 0;
  } catch { return 0; }
}

export function registerBotRoutes(app: Express) {
  // R13: every SIGTERM restart traced back (2026-07-06) to a Railway
  // redeploy, not a crash loop — 20/20 sampled restarts matched a merge
  // to main within ~2.5min. That correlation was done by hand against
  // git log; persist the version at boot so future audit queries
  // (?type=STARTUP) show it directly without re-deriving it.
  audit("STARTUP", `Server boot — code_version ${pkgVersion}, pid ${process.pid}`);
  // KNOWN BROKEN #41 (2026-09-16): until today this process had NO
  // unhandledRejection / uncaughtException handler, so a rejected promise
  // nobody awaited ended Node (run_with_daemon.sh execs it -> the container
  // dies -> Railway restarts) with the reason on a stderr no session can
  // read. Rejections are now audited (FATAL-REJECTION) and survived;
  // exceptions are audited (FATAL-EXCEPTION) and then exit(1). See
  // server/crashVisibility.ts; counts surface on /api/health `checks.process`.
  installCrashHandlers(process, { audit });
  // 2026-11-18: was the previous process killed? (UNCLEAN-EXIT / RESTART-BURST
  // rows; `checks.restarts` on /api/health.) An uncaught exception is already
  // recorded by the handler above, so it is marked as an end, not as a kill.
  // 2026-11-19: FATAL-REPORT first (server/fatalReport.ts), then UNCLEAN-EXIT.
  fatalReports.collect();
  fatalReports.enable(process.report as unknown as ReportApi | undefined);
  exitRecorder.begin();
  process.on("uncaughtException", () => exitRecorder.end("uncaught exception"));
  setInterval(() => exitRecorder.tick(), ALIVE_INTERVAL_MS).unref();

  // SSE for live bot audit log updates
  app.get("/api/bot/stream", requireOwner, (req, res) => {
    res.writeHead(200, {
      "Content-Type": "text/event-stream",
      "Cache-Control": "no-cache",
      "Connection": "keep-alive",
    });
    sseClients.add(res);
    req.on("close", () => sseClients.delete(res));
  });

  // Account info from Alpaca
  app.get("/api/bot/account", requireOwner, async (_req, res) => {
    try {
      const acct = await alpaca("/v2/account");
      const equity = parseFloat(acct.equity);
      const lastEquity = parseFloat(acct.last_equity);
      const dailyPnL = equity - lastEquity;
      // Update bot state with current daily P&L
      state.dailyPnL = dailyPnL;

      // ── Max Drawdown Kill Switch (validated reads only — 2026-07-07
      // incident: a garbage equity read killed the loop at market open
      // with the account at peak; see server/drawdownGuard.ts) ──
      const dd = evaluateDrawdown(acct.equity, state.equityPeak, state.maxDrawdownPct);
      if (!dd.valid) {
        audit("EQUITY-READ-INVALID", `account route: equity=${JSON.stringify(acct.equity)} — drawdown eval skipped (no kill, no peak update)`);
      } else {
        if (dd.newPeak !== state.equityPeak) { state.equityPeak = dd.newPeak; saveEquityPeak(); }
        if (dd.kill && !state.killSwitch) {
          state.killSwitch = true;
          saveKillSwitch("drawdown-kill (account route)");
          state.active = false;
          const msg = `MAX DRAWDOWN KILL SWITCH: Equity $${dd.equity!.toFixed(0)} is ${dd.drawdownPct!.toFixed(1)}% below peak $${state.equityPeak.toFixed(0)}. ${DRAWDOWN_KILL_SUFFIX}`;
          audit("DRAWDOWN-KILL", msg);
          notify("critical", msg);
          sendEmailAlert(DRAWDOWN_KILL_EMAIL_SUBJECT, msg);
          try { await alpaca("/v2/orders", { method: "DELETE" }); } catch {}
        }
      }

      res.json({
        accountNumber: acct.account_number,
        cash: parseFloat(acct.cash),
        portfolioValue: parseFloat(acct.portfolio_value),
        buyingPower: parseFloat(acct.buying_power),
        equity,
        lastEquity,
        dailyPnL,
        dailyPnLPct: ((equity - lastEquity) / lastEquity) * 100,
        status: acct.status,
        tradingBlocked: acct.trading_blocked,
        mode: "paper",
        // the Bot page's TODAY tile (B1, human-approved 2026-11-03; server/
        // todayTile.ts): this read against the prior close, in $ and %, beside
        // SPY's move on the same ET day and the difference — todayFor() lives
        // beside the SPY cache it reads
        today: todayFor(acct),
      });
    } catch (e: any) {
      res.status(500).json({ error: e.message });
    }
  });

  // Current positions from Alpaca
  // One body for the owner route AND the "book" diag probe (2026-11-02,
  // human-directed: sessions read the live Book): the broker's positions
  // enriched with the engine's exit levels (shared/positionLevels) and each
  // option's recorded strategy/setup. Throws on a broker failure; [] when
  // the broker's answer is not a list.
  async function positionsBody(): Promise<unknown[]> {
      const positions = await alpaca("/v2/positions");
      if (!Array.isArray(positions)) {
        console.error("[bot] /v2/positions returned non-array:", JSON.stringify(positions).slice(0, 200));
        return [];
      }

      // Load stop state and options state in parallel — these are enrichment data,
      // so failures must not prevent returning positions
      let stopState: any = {};
      let levelConfig: Record<string, unknown> = {};
      let optionsState: any = {};
      await Promise.all([
        (async () => {
          try {
            const { stdout: stopOut } = await execPythonSerialized(`python3 -c "
import json, os
try:
    from storage_config import DATA_DIR
except ImportError:
    DATA_DIR = '/data/voltrade' if os.path.isdir('/data') else '/tmp'
stop_path = os.path.join(DATA_DIR, 'voltrade_stop_state.json')
try:
    with open(stop_path) as f: data = json.load(f)
except Exception: data = {}
cfg = {}
try:
    from system_config import BASE_CONFIG as _bc
    cfg = {k: v for k, v in _bc.items() if k in ('OPTIONS_PROFIT_TAKING',)}
except Exception as _e:
    cfg = {'error': str(_e)}
print(json.dumps({'stop_state': data, 'config': cfg}))
"`, { timeout: 5000 });
            // The script also carries the one BASE_CONFIG setting the Book
            // reads, OPTIONS_PROFIT_TAKING (the option rows' profit-taking
            // switch); the direct-file fallback below has none → the default,
            // on. The stock ladder reads no config (2026-11-12, KNOWN BROKEN
            // #50a): its numbers are hard-coded in checkPositionOnTick, and
            // STOP_SCALAR_* / POSITION_HARD_STOP_* belong to manage_positions'
            // recommendations, which nothing executes.
            const parsed = JSON.parse(stopOut.trim() || "{}") as Record<string, unknown>;
            if (parsed && typeof parsed === "object" && "stop_state" in parsed) {
              stopState = (parsed.stop_state as Record<string, unknown>) || {};
              levelConfig = (parsed.config as Record<string, unknown>) || {};
            } else {
              stopState = parsed;
            }
          } catch (e: any) {
            console.error("[bot] Python stop state failed, trying direct file read:", e.message);
            try {
              const DATA_DIR = fs.existsSync('/data/voltrade') ? '/data/voltrade' : '/tmp';
              const stopPath = `${DATA_DIR}/voltrade_stop_state.json`;
              if (fs.existsSync(stopPath)) {
                stopState = JSON.parse(fs.readFileSync(stopPath, 'utf8'));
              }
            } catch (fsErr: any) {
              console.error("[bot] Direct file read also failed:", fsErr.message);
            }
          }
        })(),
        (async () => {
          try {
            const { stdout: optOut } = await execPythonSerialized(`python3 -c "
import json, os
try:
    from storage_config import DATA_DIR
except ImportError:
    DATA_DIR = '/data/voltrade' if os.path.isdir('/data') else '/tmp'
path = os.path.join(DATA_DIR, 'voltrade_options_state.json')
try:
    with open(path) as f: data = json.load(f)
except Exception: data = {}
print(json.dumps(data))
"`, { timeout: 5000 });
            optionsState = JSON.parse(optOut.trim() || "{}");
          } catch (e: any) {
            console.error("[bot] Python options state failed, trying direct file read:", e.message);
            try {
              const DATA_DIR = fs.existsSync('/data/voltrade') ? '/data/voltrade' : '/tmp';
              const optionsPath = `${DATA_DIR}/voltrade_options_state.json`;
              if (fs.existsSync(optionsPath)) {
                optionsState = JSON.parse(fs.readFileSync(optionsPath, 'utf8'));
              }
            } catch (fsErr: any) {
              console.error("[bot] Direct file read also failed:", fsErr.message);
            }
          }
        })(),
      ]);

      const mapped = (positions as any[]).map((p: any) => {
        const ss = stopState[p.symbol] || null;
        const entry = parseFloat(p.avg_entry_price);
        const current = parseFloat(p.current_price);
        const pnlPct = parseFloat(p.unrealized_plpc) * 100;
        // The exit ladder the engine executes for a stock (2026-11-12, KNOWN
        // BROKEN #50a): shared/positionLevels.ts over shared/stockExitLadder.ts,
        // the mirror of checkPositionOnTick + syncMonitoredPositions below
        // (and of live_exit_policy.py), with POS-KILL's -25% as the backstop.
        // Null until the first manage tick records a stop state. From
        // 2026-10-21 until then it followed manage_positions' formulas, which
        // Tier 1 never executes.
        const levels = positionLevels({ entry, current, qty: parseFloat(p.qty), pnlPct: Number.isFinite(pnlPct) ? pnlPct : null, stop: ss, nowMs: Date.now() });
        const phase = levels.phase;
        const stopPrice = levels.stopPrice;
        const tpPrice = levels.takeProfitPrice;

        // v1.0.33: Parse OCC symbol for options positions
        const isOption = (p.asset_class || "").toLowerCase().includes("option") || (p.symbol || "").length > 12;
        let optionMeta: any = null;
        if (isOption) {
          const sym = p.symbol || "";
          // OCC format: AAPL260418C00250000 = ticker + YYMMDD + C/P + 8-digit strike*1000
          const match = sym.match(/^([A-Z]+)(\d{6})([CP])(\d{8})$/);
          if (match) {
            const [, oTicker, dateStr, cp, strikeRaw] = match;
            const expiry = `20${dateStr.slice(0,2)}-${dateStr.slice(2,4)}-${dateStr.slice(4,6)}`;
            const strike = parseInt(strikeRaw, 10) / 1000;
            const optType = cp === "C" ? "CALL" : "PUT";
            // Look up strategy/setup from options state
            const os = optionsState[sym] || optionsState[oTicker] || {};
            // 2026-11-06 BOUGHT-OPTION PROFIT TAKING: the manager's peak and scale-out
            // record (a debit group's on every leg), so the Book's exit line can price the trail
            const ptRec = os.profit_taking || os.group_profit_taking || null;
            const ptCfg = levelConfig.OPTIONS_PROFIT_TAKING as { enabled?: unknown } | undefined;
            const peakRatio = Number(ptRec?.peak_ratio);
            optionMeta = {
              underlyingTicker: oTicker,
              expiry,
              strike,
              optionType: optType,
              strategy: os.strategy || os.options_strategy || null,
              setup: os.setup || null,
              daysToExpiry: Math.ceil((new Date(expiry).getTime() - Date.now()) / 86400000),
              profitTaking: {
                on: ptCfg && typeof ptCfg === "object" ? ptCfg.enabled !== false : true,
                peakRatio: Number.isFinite(peakRatio) && peakRatio > 0 ? peakRatio : null,
                scaleOut: ptRec?.blocked ? "blocked" : (typeof ptRec?.scale_out?.status === "string" ? ptRec.scale_out.status : null),
              },
            };
          }
        }

        const rawSide = parseFloat(p.qty) > 0 ? "long" : "short";
        return {
          ticker: p.symbol,
          qty: parseFloat(p.qty),
          side: getDisplaySide(p.symbol, rawSide),
          entryPrice: entry,
          currentPrice: current,
          marketValue: parseFloat(p.market_value),
          pnl: parseFloat(p.unrealized_pl),
          pnlPct: pnlPct,
          // 2026-10-22 (Book tape): today's move in the position's own price — Alpaca's
          // change_today is (current − previous close) / previous close, a fraction; null
          // when the broker row has none (the tape's number, not the position's result)
          dayPct: Number.isFinite(parseFloat(p.change_today)) ? parseFloat(p.change_today) * 100 : null,
          stopPrice: stopPrice !== null ? Math.round(stopPrice * 100) / 100 : null,
          takeProfitPrice: tpPrice !== null ? Math.round(tpPrice * 100) / 100 : null,
          phase: phase,
          rMultiple: levels.rMultiple ?? ss?.r_multiple ?? 0,
          highestPnl: levels.highestPnl ?? ss?.highest_pnl ?? 0,
          daysHeld: levels.daysHeld ?? ss?.days_held ?? 0,
          asset_class: p.asset_class || "us_equity",
          isOption,
          optionMeta,
          levels: isOption ? null : levels,
        };
      });
      return mapped;
  }
  app.get("/api/bot/positions", requireOwner, async (_req, res) => {
    try {
      res.json(await positionsBody());
    } catch (e: any) {
      console.error("[bot] /api/bot/positions error:", e.message);
      res.status(500).json({ error: e.message });
    }
  });

  // Candlestick bars for trade charts
  // Trade history from Alpaca
  app.get("/api/bot/history", requireOwner, async (_req, res) => {
    try {
      const orders = await alpaca("/v2/orders?status=closed&limit=50");
      if (!Array.isArray(orders)) return res.json([]);
      const mapped = (orders as any[]).map((o: any) => ({
        ticker: o.symbol,
        side: o.side,
        qty: parseFloat(o.filled_qty || o.qty),
        price: parseFloat(o.filled_avg_price || 0),
        status: o.status,
        submittedAt: o.submitted_at,
        filledAt: o.filled_at,
        type: o.type,
      }));
      res.json(mapped);
    } catch (e: any) {
      res.status(500).json({ error: e.message });
    }
  });

  // ── Performance endpoint ──────────────────────────────────────────────────
  // Removed: duplicate performance endpoint (empty handler shadowed real one)

  // ── Notifications endpoints ───────────────────────────────────────────────
  app.get("/api/bot/notifications", requireOwner, (_req, res) => {
    res.json(notifications);
  });

  app.post("/api/bot/notifications/read", requireOwner, (_req, res) => {
    notifications.forEach(n => (n.read = true));
    res.json({ ok: true });
  });

  // ── Health Check (for Railway and monitoring) ──────────────────────────────
  app.get("/api/health", async (_req, res) => {
    const checks: any = { timestamp: new Date().toISOString(), status: "ok", checks: {} };

    // Check 1: Node.js server is running (obviously)
    // uptime_s: a restart loop is invisible without it — prod cycled every
    // ~61s for 2+ hours on 2026-07-05 while every health probe read "ok"
    // (each probe hit a young-but-alive process). Low uptime on repeated
    // reads IS the restart-loop signal; the DAILY check must alarm on it.
    // heap/rss (OOM postmortem): the crash driver was heap exhaustion —
    // memory must be readable from outside so growth is seen BEFORE the cap.
    const mu = process.memoryUsage();
    checks.checks.server = {
      status: "ok",
      uptime_s: Math.round(process.uptime()),
      heap_used_mb: Math.round(mu.heapUsed / 1048576),
      rss_mb: Math.round(mu.rss / 1048576),
    };
    
    // Check 2: SQLite database
    try {
      db.prepare("SELECT 1").get();
      checks.checks.database = { status: "ok" };
    } catch (err: any) {
      checks.checks.database = { status: "error", detail: err?.message };
      checks.status = "degraded";
    }
    
    // Checks 3 and 4 are not serving checks: they may not hold the answer
    // (healthGate.ts HEALTH_CHECK_DEADLINE_MS, KNOWN BROKEN #67: a probe that
    // waited on the 15 s account read failed a deploy and took the site down).
    // Both start now and each gets the deadline; a late one reports "error".
    const healthAcctP = withHealthDeadline(alpaca("/v2/account"), "the Alpaca account read");
    const healthPythonP = withHealthDeadline(execPythonSerialized('python3 -c "print(\'ok\')"', { timeout: 5000 }), "the Python start");
    healthPythonP.catch(() => undefined); // awaited below; never an unhandled rejection while Check 3 is read first

    // Check 3: Alpaca API
    let healthAcctEquity: unknown = null;
    try {
      const acct = await healthAcctP;
      healthAcctEquity = acct.equity;
      checks.checks.alpaca = { status: "ok", account_status: acct.status };
    } catch (err: any) {
      checks.checks.alpaca = { status: "error", detail: err?.message };
      checks.status = "degraded";
    }
    
    // Check 4: Python engine
    try {
      const { stdout } = await healthPythonP;
      checks.checks.python = { status: stdout.trim() === "ok" ? "ok" : "error" };
    } catch (err: any) {
      checks.checks.python = { status: "error", detail: err?.message };
      checks.status = "degraded";
    }
    
    // Check 5: Bot state + LIVENESS ALARM (Amendment 2 runtime half): a
    // loop paused/halted >2 market hours (or 24h wall-clock) DEGRADES
    // overall health — this exact gap let the bot sit paused unflagged
    // while every routine read "all ok".
    const activeNow = state.active && !state.killSwitch;
    const nextLv = nextLiveness(livenessState, activeNow, Date.now());
    if (nextLv !== livenessState) { livenessState = nextLv; saveLiveness(nextLv); }
    const lv = loopDark(livenessState, activeNow, Date.now());
    // DEAD-METRIC FIX 2026-09-09: this used to read `state.lastEquity`, a
    // field that is declared nowhere on `state` (grepped the whole file —
    // zero assignments) and was therefore always `undefined`, making the
    // `||` fallback always take `String(state.equityPeak)` and this whole
    // expression always evaluate to exactly 0. Every session log going back
    // weeks that quoted `drawdownPct:"0.0"` as evidence of "no drawdown"
    // was reading a metric that could never have reported anything else —
    // not confirmation the account was healthy. Now reuses the SAME
    // validated-equity-read helper (drawdownGuard.ts's evaluateDrawdown,
    // built for exactly this "don't trust a raw account field blindly"
    // problem after the 2026-07-07 false-kill incident) against the
    // account snapshot Check 3 already fetched above, so this finally
    // reflects real current drawdown from peak instead of a hardcoded 0.
    const healthDd = evaluateDrawdown(healthAcctEquity, state.equityPeak, state.maxDrawdownPct);
    // ENGINE KILL VISIBILITY (2026-11-10, KNOWN BROKEN #49, server/engineKill.ts):
    // `status` above is NODE's latch only. The Python engine's own kill
    // (risk_kill_switch.check_kill_switches, every Tier-2 scan) suppresses
    // every entry while latched and used to be invisible here — found live
    // reading "active, -9.7%" through a 3-trading-day engine halt. Enum + age
    // only on this public payload (the reason and the peaks are on the
    // token-gated kill_state probe). DEGRADES `status` when the engine is
    // latched and Node is not; never reaches the HTTP code (healthGate.ts).
    const engineKillNow = engineKillHealth(lastEngineKill, state.killSwitch, Date.now());
    checks.checks.bot = {
      status: state.killSwitch ? "killed" : state.active ? "active" : "stopped",
      equityPeak: state.equityPeak,
      drawdownPct: healthDd.valid ? healthDd.drawdownPct!.toFixed(1) : "N/A",
      engineKill: engineKillNow,
      liveness: lv.dark
        ? { dark: true, marketHours: +lv.marketHours.toFixed(1), wallHours: +lv.wallHours.toFixed(1), detail: lv.detail }
        : { dark: false },
      // ENTRY SHADOW MODE (2026-10-28, server/entryShadow.ts): which sleeves'
      // entries are logged instead of ordered. Informational ONLY — never
      // flips `status`, never reaches the HTTP code (healthGate.ts unchanged).
      entry_shadow: entryShadowStatus(process.env),
      // Paper drawdown-kill auto-resume (server/killSwitchAutoResume.ts).
      // Informational ONLY: it never flips `status` and never reaches the
      // HTTP code (healthGate.ts SERVING_CHECKS stay server + database).
      // Public endpoint -> no dollar figures here; the owner-gated
      // /api/bot/status carries `numbers`.
      autoResume: {
        eligible: autoResumeStatus.eligible,
        // WHICH kind of latch is holding the loop dark (DRAWDOWN_KILL /
        // OWNER_MANUAL / UNKNOWN), enum only: the raw reason string can carry
        // dollar figures and stays on the owner-gated route. Added 2026-10-16
        // because two consecutive liveness alarms (10/15, 10/16) could not
        // name the trigger from the public payload.
        latchKind: state.killSwitch ? classifyLatchReason(killSwitchMeta.reason) : null,
        outcome: autoResumeStatus.outcome,
        classification: autoResumeStatus.classification,
        basis: autoResumeStatus.basis,
        reason: autoResumeStatus.reason,
        consecutiveOk: autoResumeStatus.consecutiveOk,
        required: autoResumeStatus.required,
        lastEvaluation: autoResumeStatus.lastEvaluation,
        nextCheck: autoResumeStatus.nextCheck,
        lastResume: autoResumeStatus.lastResume
          ? { at: autoResumeStatus.lastResume.at, basis: autoResumeStatus.lastResume.basis }
          : null,
      },
    };
    if (lv.dark) checks.status = "degraded";
    if (engineKillNow.degrade) checks.status = "degraded";

    // Check 5b: TIER-2 scan health (REPAIR 2026-07-06) — Check 5 above
    // catches the loop being paused/halted; it does NOT catch a loop that
    // reads "active" while its market-data scan has failed every cycle
    // for hours (found live: 10+ consecutive TIER2-BACKOFF failures over
    // ~1.5h, all "Could not fetch market data from Alpaca", while this
    // endpoint read clean the whole time). A scan that never succeeds
    // finds no new trade candidates — degraded in every sense that
    // matters even though the process itself is technically "active".
    // /api/health is UNAUTHENTICATED — status + a bare count only, same
    // sensitivity class as the existing bot/licensing checks; the free-text
    // failure reason (subprocess stderr tails, raw Alpaca error bodies) is
    // reserved for the token-gated /api/diag/scanner probe below.
    checks.checks.scanner = {
      status: scannerDegraded(tier2ConsecutiveFailures) ? "degraded" : "ok",
      consecutiveFailures: tier2ConsecutiveFailures,
    };
    if (scannerDegraded(tier2ConsecutiveFailures)) checks.status = "degraded";

    // Check 5c: FEED DEAD AIR (2026-08-12, AIS dead-air runbook). Checks 5
    // and 5b cover the TRADING loop going dark; nothing covered the INGEST
    // feeds going dark, and that blind spot cost ~6.6 days of global ship
    // positions. The AIS socket reconnected successfully every 60s the
    // whole time — dial ok, socket open, subscription accepted, zero
    // frames — so every connection-based signal read healthy while the
    // archive recorded nothing. Uptime was the wrong variable; throughput
    // is the right one. This measures the archive on disk (the one clock a
    // redial, a restart or a deploy cannot reset) and makes no claim about
    // WHY a feed went quiet — see feedDeadAir.ts.
    //
    // *** THIS CHECK MUST NEVER FLIP THE TOP-LEVEL `status`. *** Read this
    // before "fixing" the apparent inconsistency with checks 5/5b/6.
    // /api/health answers TWO different questions with one payload:
    //   - to a human/DAILY routine: "is anything wrong?"
    //   - to Railway: "should this container serve traffic?" — railway.json
    //     sets healthcheckPath=/api/health, and the handler below maps any
    //     non-"ok" top-level status to HTTP 503.
    // A dead INGEST feed does not mean the app cannot serve traffic. When
    // this check first shipped (v1.0.667) it did flip the top-level status,
    // and because the vessels feed is genuinely dead, every new container
    // answered Railway's probe with 503, failed its healthcheck, and never
    // took over — a monitoring signal took the whole site down (~15 min of
    // 502s, restartPolicy ALWAYS re-running it). A detector that can kill
    // the system it watches is worse than no detector.
    // The alarm stays LOUD without that power: `feeds.status`, `feeds.dead`
    // and `feeds.detail` are right here in the payload for any routine that
    // reads it, and the layer panel already reports a down feed to users.
    const feedAir = observeFeedDeadAir(Date.now());
    checks.checks.feeds = {
      status: feedAir.status,
      dead: feedAir.dead,
      feeds: feedAir.feeds,
      ...(feedAir.detail ? { detail: feedAir.detail } : {}),
      gates_top_level_status: false,
    };

    // Check 5d: JOB HEARTBEATS (Phase 3 "no silent failures", 2026-10-27).
    // INFORMATIONAL ONLY, like `feeds`: it never flips the top-level
    // `status` and never touches the HTTP code (healthGate.ts decides that
    // from server+database alone). Names + counts only on this
    // unauthenticated route; the per-job detail is behind the diag token
    // (/api/diag/heartbeats). A failure to evaluate is reported, not thrown.
    try {
      checks.checks.jobs = healthJobsBlock(jobHeartbeatReport());
    } catch (err: unknown) {
      checks.checks.jobs = { status: "unknown", detail: err instanceof Error ? err.message : String(err), gates_top_level_status: false };
    }

    // Check 5e: FAA CHART CYCLE (2026-12-05, Law V). The /data map's four FAA
    // chart layers served the 2026-09-03 edition for 37 days past its expiry
    // and nothing alarmed. Same contract as `feeds`/`jobs`: names, editions
    // and day counts only, never the top-level status or the HTTP code.
    try {
      checks.checks.charts = aeroChartHealth();
    } catch (err: unknown) {
      checks.checks.charts = { status: "unknown", detail: err instanceof Error ? err.message : String(err), gates_top_level_status: false };
    }

    // Check 5f: AIRCRAFT PROVIDERS (2026-12-06, provider registry). For the
    // enabled provider: used vs ceiling per minute and per day, its tier and
    // licence; for the others: why each is off. Same contract as `feeds`/
    // `jobs`/`charts`: never the top-level status or the HTTP code. Booleans
    // and counts only (the API key is never read here).
    try {
      checks.checks.aircraft_providers = aircraftProvidersHealth();
    } catch (err: unknown) {
      checks.checks.aircraft_providers = { status: "unknown", detail: err instanceof Error ? err.message : String(err), gates_top_level_status: false };
    }

    // Check 5g: FRESHNESS TABLE (2026-12-06, GridVision overhaul G.3). One
    // row per archive stream, FAA cycle source and scheduled job: newest
    // record, cadence, age, status (server/freshnessTable.ts). Same contract
    // as `feeds`/`jobs`/`charts`: informational, never the top-level status
    // or the HTTP code. Reads caches only.
    try {
      checks.checks.freshness = freshnessHealthBlock(liveFreshnessTable(publicJobsReport().jobs));
    } catch (err: unknown) {
      checks.checks.freshness = { status: "unknown", detail: err instanceof Error ? err.message : String(err), gates_top_level_status: false };
    }

    // Check 6: data-provider licensing (monetization tripwire, CLAUDE.md
    // KNOWN STATE 2026-07-03) — non-commercial providers must leave the
    // aircraft chain before billing activates; degrade health so the next
    // DAILY routine's health check sees a dashboard-only monetization flip.
    const licensing = aircraftProviderCompliance();
    if (licensing.status === "ok") {
      checks.checks.licensing = { status: "ok" };
    } else {
      checks.checks.licensing = { status: "warning", detail: licensing.detail };
      checks.status = "degraded";
    }
    
    // Check 7: REGIME ENGINE (2026-10-28, docs/regime/FINDINGS.md step 3) —
    // NON-GATING. "off" while VOLTRADE_REGIME_ENGINE is set to off (unset =
    // the system_config default, ON since 2026-10-28), "warning"
    // when the persisted state is older than 2 market days, the last update
    // failed, or the primary-flip alarm is set; never touches checks.status
    // and never a serving gate (healthGate.ts SERVING_CHECKS unchanged).
    try {
      checks.checks.regime = regimeHealth(readRegimeState(regimeDataDir(process.env)), new Date(), regimeEngineEnabled(process.env), readRegimeSizing(regimeDataDir(process.env)));
    } catch (err: unknown) {
      checks.checks.regime = { status: "warning", detail: `regime report unreadable: ${String((err as Error)?.message || err).slice(0, 120)}`, gates_top_level_status: false };
    }

    // KNOWN BROKEN #41 (2026-09-16): how many times this process would have
    // died silently before crashVisibility.ts, and the last reason — a
    // restart loop with a non-zero count here names its own cause.
    checks.checks.process = crashStats();
    // 2026-11-18: boots in the last 10 min / 24 h and processes that were
    // killed without a signal (exitRecorder.ts). Status only: never a serving
    // gate and never the top-level status.
    if (!exitRecorderServing) { exitRecorderServing = true; exitRecorder.stage("serving"); }
    checks.checks.restarts = exitRecorder.status();
    // 2026-11-19: fatal-error reports the previous process left (status only, never a gate)
    checks.checks.fatal_reports = fatalReports.status();

    // OOM fix: expose memory usage in health check for monitoring.
    // KNOWN BROKEN #41 (2026-09-16): ALSO expose the two walls — V8's heap
    // cap for this process and the container's cgroup limit/usage (Node +
    // daemon + children) — and which one is being approached. Three sessions
    // watched rss climb to ~990MB and the process vanish without being able
    // to say whether V8 or the cgroup killed it, because neither ceiling was
    // ever in the payload. Reads two sysfs files; never throws (nulls).
    const mem = process.memoryUsage();
    const heapUsedMB = Math.round(mem.heapUsed / 1048576);
    const ceiling = memoryCeiling();
    checks.checks.memory = {
      heapUsedMB,
      heapTotalMB: Math.round(mem.heapTotal / 1048576),
      rssMB: Math.round(mem.rss / 1048576),
      externalMB: Math.round(mem.external / 1048576),
      heapLimitMB: ceiling.heapLimitMB,
      cgroupLimitMB: ceiling.cgroupLimitMB,
      cgroupUsageMB: ceiling.cgroupUsageMB,
      cgroupHeadroomMB: ceiling.cgroupHeadroomMB,
      cgroupSource: ceiling.cgroupSource,
      pressure: memoryPressure(heapUsedMB, ceiling),
      // memory audit 2026-11-03 (A0): heap composition by V8 space + every
      // registered cache/dedup-set gauge (docs/memory_audit_2026-11-03.md).
      // Read-only; VOLTRADE_HEAP_DIAG=0 collapses it to {enabled:false}.
      detail: heapDiagnostic(),
    };

    // MAP V2 ROADMAP R6(c) PIPELINE-HEALTH dashboard time-series (2026-07-31):
    // no new poller — this handler already computes every check on a steady
    // external polling cadence (Railway + monitors), so recordHealthSnapshot
    // throttles itself to one disk write per window. Never let a history-
    // recording failure affect the health response itself.
    try { recordHealthSnapshot(checks); } catch {}

    // DEPLOY GATE (KNOWN BROKEN #41, 2026-09-16 — read server/healthGate.ts
    // before touching this): railway.json (FROZEN) probes this path and a
    // non-2xx answer REJECTS the new container. Until today any degraded
    // `status` became 503, so the LIVENESS ALARM — persisted on the volume,
    // correct, and loud — vetoed every deploy for five days while the site
    // sat at Railway's 502 fallback. The HTTP code now reflects only
    // server+database (can this container serve?); every alarm above still
    // sets `status: "degraded"` and is reported here, it just cannot veto
    // the deploy that would fix it. `serving` makes the split visible.
    checks.serving = servingVerdict(checks);
    const httpCode = healthHttpCode(checks);
    res.status(httpCode).json(checks);
  });

  // ── Performance Dashboard Data ────────────────────────────────────────────
  app.get("/api/bot/performance", requireOwner, async (_req, res) => {
    try {
      let perf: any = { totalTrades: 0, totalFills: 0, winRate: 0, avgGain: 0, avgLoss: 0, totalPnlPct: 0, profitFactor: 0, byStrategy: {}, recentTrades: [], realisticPnlPct: 0, avgSlippagePct: 0, totalSlippageCost: 0, slippageGapPct: 0, bestTrade: null, worstTrade: null };

      try {
        // Get trade history from fills
        const { stdout: fillsOut } = await execPythonSerialized(`python3 -c "
import json, os
try:
    from storage_config import TRADE_FEEDBACK_PATH
except ImportError:
    TRADE_FEEDBACK_PATH = '/tmp/voltrade_trade_feedback.json'
from ml_model_v2 import fills_slippage_stats, fills_slippage_basis

feedback_raw = []
if os.path.exists(TRADE_FEEDBACK_PATH):
    with open(TRADE_FEEDBACK_PATH) as f: feedback_raw = json.load(f)

# DASHBOARD-FIX 2026-05-03 (alpha audit batch 3): filter out backtest-seeded
# records before computing PERFORMANCE numbers. Seeded records exist purely
# to give the Kelly gate a real per-bucket prior on day one — they are NOT
# trades the bot actually placed. Including them in the dashboard would
# tell users 'you have 1326 trades, +700% PnL' as soon as the daemon
# auto-seeds, which is dramatically misleading. Seeded records have
# _seed: True set by seed_feedback_from_backtest.py.
seeded_count = sum(1 for t in feedback_raw if t.get('_seed'))
feedback = [t for t in feedback_raw if not t.get('_seed')]

# Filter out corrupt records: require non-empty ticker and a NUMERIC pnl_pct.
# [RULE-REVIEW] 2026-10-22: open entries (track_fill) and orphan exits carry
# pnl_pct None; 'None > 0' below raised TypeError, the catch fell back to the
# Alpaca today-only path (open positions counted as trades) and the KPI strip
# showed THAT — whenever a position was open the history never got measured.
# Same filter as diagnostics.py; pinned by test_performance_route_null_pnl.py.
feedback = [t for t in feedback if t.get('ticker', '').strip() and t.get('pnl_pct') is not None and not (t.get('pnl_pct', 0) == 0 and t.get('outcome') is None)]
# [RULE-REVIEW] 2026-10-29: what the number above is NOT. The filter drops every
# live record without a numeric pnl_pct — open entries (track_fill) and orphan
# exits (an exit fill no entry record matched) — and pnl_pct is the engine's
# trigger-price P&L, not the broker fill. Reported beside the number so the
# page can say so; the broker's own expectancy rides in this route's broker
# block (server/edgeLedger.ts). lastClosedAt: when the last COUNTED record
# closed (exit_time, else its fill time), compared on the yyyy-mm-ddThh:mm:ss
# prefix so naive and offset timestamps order together.
live_records = [t for t in feedback_raw if not t.get('_seed')]
orphan_exits = sum(1 for t in live_records if t.get('outcome') == 'orphan_exit')
open_entries = sum(1 for t in live_records if t.get('pnl_pct') is None and t.get('outcome') is None)
closed_times = [str(t.get('exit_time') or t.get('time_filled') or '') for t in feedback]
last_closed_at = max((s for s in closed_times if s), key=lambda s: s[:19], default=None)
# Win rate
wins = [t for t in feedback if t.get('pnl_pct', 0) > 0]
losses = [t for t in feedback if t.get('pnl_pct', 0) <= 0]
win_rate = len(wins) / len(feedback) * 100 if feedback else 0
avg_win = sum(t.get('pnl_pct', 0) for t in wins) / len(wins) if wins else 0
avg_loss = sum(t.get('pnl_pct', 0) for t in losses) / len(losses) if losses else 0
total_pnl = sum(t.get('pnl_pct', 0) for t in feedback)

# Profit factor
gross_profit = sum(t.get('pnl_pct', 0) for t in wins)
gross_loss = abs(sum(t.get('pnl_pct', 0) for t in losses))
profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf') if gross_profit > 0 else 0

# By strategy
by_strat = {}
for t in feedback:
    s = t.get('strategy', 'unknown')
    if s not in by_strat: by_strat[s] = {'wins': 0, 'losses': 0, 'total_pnl': 0}
    if t.get('pnl_pct', 0) > 0: by_strat[s]['wins'] += 1
    else: by_strat[s]['losses'] += 1
    by_strat[s]['total_pnl'] += t.get('pnl_pct', 0)

# Realistic P&L (slippage derived from entry-fill records themselves — see
# fills_slippage_stats in ml_model_v2.py: the old separate fills-tracker
# file has had no writer since a legacy module was retired; entry-fill
# slippage_pct/expected_price/qty have lived directly on trade_feedback
# records since v1.0.34)
_slip = fills_slippage_stats(feedback)
total_slippage_cost = _slip['total_slippage_cost']
avg_slippage_pct = _slip['avg_slippage_pct']
fills_count = _slip['count']

# Estimated realistic P&L = paper P&L minus slippage drag
realistic_total_pnl = total_pnl
if fills_count > 0:
    # Each trade has entry + exit slippage
    realistic_total_pnl = total_pnl - (avg_slippage_pct * 2 * len(feedback) / 100 * 100)

# Best / worst trades
best_trade = max(feedback, key=lambda t: t.get('pnl_pct', 0)) if feedback else None
worst_trade = min(feedback, key=lambda t: t.get('pnl_pct', 0)) if feedback else None

print(json.dumps({
    'totalTrades': len(feedback),
    'totalFills': fills_count,
    'seededTrades': seeded_count,
    'winRate': round(win_rate, 1),
    'avgGain': round(avg_win, 2),
    'avgLoss': round(avg_loss, 2),
    'totalPnlPct': round(total_pnl, 2),
    'profitFactor': round(profit_factor, 2) if profit_factor != float('inf') else 'inf',
    'byStrategy': by_strat,
    'recentTrades': feedback[-20:][::-1],
    'realisticPnlPct': round(realistic_total_pnl, 2),
    'avgSlippagePct': round(avg_slippage_pct, 4),
    'totalSlippageCost': round(total_slippage_cost, 2),
    'slippageBasis': fills_slippage_basis(feedback),
    'slippageGapPct': round(total_pnl - realistic_total_pnl, 2),
    'bestTrade': {'ticker': best_trade.get('ticker', ''), 'pnlPct': round(best_trade.get('pnl_pct', 0), 2)} if best_trade else None,
    'worstTrade': {'ticker': worst_trade.get('ticker', ''), 'pnlPct': round(worst_trade.get('pnl_pct', 0), 2)} if worst_trade else None,
    'lastClosedAt': last_closed_at,
    'excluded': {'orphanExits': orphan_exits, 'openEntries': open_entries},
    'basis': 'trigger price, not fill',
}))
"`, { timeout: 10000 });

        perf = JSON.parse(fillsOut.trim());
      } catch (pyErr: any) {
        console.error("[perf] Python execution failed, falling back to Alpaca:", pyErr?.message || pyErr);
      }

      // Fallback: if Python files yielded no trades, compute from Alpaca orders
      if (perf.totalTrades === 0) {
        try {
          // Compute trading-day start: 4 AM ET today (or yesterday if before 4 AM)
          const nowET = new Date(new Date().toLocaleString("en-US", { timeZone: "America/New_York" }));
          if (nowET.getHours() < 4) nowET.setDate(nowET.getDate() - 1);
          nowET.setHours(4, 0, 0, 0);
          const etYear = nowET.getFullYear();
          const etMonth = String(nowET.getMonth() + 1).padStart(2, "0");
          const etDay = String(nowET.getDate()).padStart(2, "0");
          const jan = new Date(etYear, 0, 1);
          const jul = new Date(etYear, 6, 1);
          const stdOffset = Math.max(jan.getTimezoneOffset(), jul.getTimezoneOffset());
          const isDST = nowET.getTimezoneOffset() < stdOffset;
          const utcHour = isDST ? 8 : 9;
          const tradingDayStart = `${etYear}-${etMonth}-${etDay}T${String(utcHour).padStart(2, "0")}:00:00Z`;

          const [alpacaOrders, alpacaPositions, alpacaAccount] = await Promise.all([
            alpaca(`/v2/orders?status=closed&after=${encodeURIComponent(tradingDayStart)}&limit=200&direction=desc`),
            alpaca("/v2/positions"),
            alpaca("/v2/account"),
          ]);

          const filled = (alpacaOrders as any[]).filter((o: any) => o.status === "filled");
          const posMap: Record<string, number> = {};
          for (const p of (alpacaPositions as any[])) {
            posMap[p.symbol] = parseFloat(p.avg_entry_price) || 0;
          }

          // Pair buys/sells by symbol to compute P/L
          // UI FIX 2026-05-05 batch 9: include filled_at timestamp so the
          // recent-trades panel shows real dates instead of dashes. Strategy
          // is harder — Alpaca doesn't store our strategy tag, but we can
          // backfill from in-memory tradeResults if we have it.
          const buysBySymbol: Record<string, Array<{ price: number; ts: string }>> = {};
          const trades: Array<{ ticker: string; side: string; pnl_pct: number; pnl: number; timestamp?: string; strategy?: string }> = [];

          // Build a strategy lookup from in-memory tradeResults: ticker → strategy
          // (most recent trade for that ticker wins). Only includes strategies
          // recorded by the scan loop, not generic "auto" fallbacks.
          const stratByTicker: Record<string, string> = {};
          for (const tr of tradeResults) {
            if (tr.strategy && tr.strategy !== "auto" && tr.ticker) {
              stratByTicker[tr.ticker] = tr.strategy;
            }
          }

          // Process chronologically (oldest first)
          for (const o of [...filled].reverse()) {
            const sym = o.symbol || "";
            const side = (o.side || "").toLowerCase();
            const fillPrice = parseFloat(o.filled_avg_price) || 0;
            const qty = parseFloat(o.filled_qty || o.qty) || 0;
            const filledAt = o.filled_at || o.created_at || "";

            if (side === "buy") {
              if (!buysBySymbol[sym]) buysBySymbol[sym] = [];
              buysBySymbol[sym].push({ price: fillPrice, ts: filledAt });
            } else if (side === "sell") {
              const buyEntry = (buysBySymbol[sym] && buysBySymbol[sym].length > 0)
                ? buysBySymbol[sym].shift()!
                : { price: posMap[sym] || 0, ts: "" };
              const entryPrice = buyEntry.price;
              if (entryPrice > 0) {
                const pnlDollar = (fillPrice - entryPrice) * qty;
                const pnlPct = ((fillPrice - entryPrice) / entryPrice) * 100;
                trades.push({
                  ticker: sym,
                  side: "sell",
                  pnl_pct: pnlPct,
                  pnl: pnlDollar,
                  timestamp: filledAt,                       // exit timestamp
                  strategy: stratByTicker[sym] || "stock",   // best-effort backfill
                });
              }
            }
          }

          // Include open positions as unrealized "trades"
          for (const pos of (alpacaPositions as any[])) {
            const sym = pos.symbol || "";
            const unrealizedPl = parseFloat(pos.unrealized_pl) || 0;
            const unrealizedPlPct = (parseFloat(pos.unrealized_plpc) || 0) * 100;
            const side = (pos.side || "long").toLowerCase();
            // UI FIX batch 9: even open positions get a marker so the date
            // column doesn't show "—". Use today's date since the position
            // is current.
            trades.push({
              ticker: sym,
              side,
              pnl_pct: unrealizedPlPct,
              pnl: unrealizedPl,
              timestamp: new Date().toISOString(),
              strategy: stratByTicker[sym] || "open_position",
            });
          }

          // Account-level daily P/L from Alpaca (most accurate headline number)
          const acct = alpacaAccount as any;
          const equity = parseFloat(acct?.equity) || 0;
          const lastEquity = parseFloat(acct?.last_equity) || 0;
          const accountPnlDollar = lastEquity > 0 ? equity - lastEquity : 0;
          const accountPnlPct = lastEquity > 0 ? ((equity - lastEquity) / lastEquity) * 100 : 0;

          const wins = trades.filter(t => t.pnl_pct > 0);
          const losses = trades.filter(t => t.pnl_pct <= 0);
          const winRate = trades.length > 0 ? (wins.length / trades.length) * 100 : 0;
          const avgGain = wins.length > 0 ? wins.reduce((s, t) => s + t.pnl_pct, 0) / wins.length : 0;
          const avgLoss = losses.length > 0 ? losses.reduce((s, t) => s + t.pnl_pct, 0) / losses.length : 0;
          const grossProfit = wins.reduce((s, t) => s + t.pnl_pct, 0);
          const grossLoss = Math.abs(losses.reduce((s, t) => s + t.pnl_pct, 0));
          const profitFactor = grossLoss > 0 ? grossProfit / grossLoss : (grossProfit > 0 ? Infinity : 0);

          const bestTrade = trades.length > 0 ? trades.reduce((a, b) => a.pnl_pct > b.pnl_pct ? a : b) : null;
          const worstTrade = trades.length > 0 ? trades.reduce((a, b) => a.pnl_pct < b.pnl_pct ? a : b) : null;

          perf = {
            totalTrades: trades.length,
            totalFills: filled.length,
            winRate: Math.round(winRate * 10) / 10,
            avgGain: Math.round(avgGain * 100) / 100,
            avgLoss: Math.round(avgLoss * 100) / 100,
            totalPnlPct: Math.round(accountPnlPct * 100) / 100,
            totalPnlDollar: Math.round(accountPnlDollar * 100) / 100,
            profitFactor: profitFactor === Infinity ? "inf" : Math.round(profitFactor * 100) / 100,
            byStrategy: {},
            recentTrades: trades.slice(-20).reverse().map(t => ({
              ticker: t.ticker,
              side: t.side,
              pnl_pct: Math.round(t.pnl_pct * 100) / 100,
              // UI FIX batch 9: include timestamp + strategy so the recent
              // trades panel shows real values instead of dashes.
              timestamp: t.timestamp || null,
              strategy: t.strategy || null,
            })),
            realisticPnlPct: Math.round(accountPnlPct * 100) / 100,
            avgSlippagePct: 0,
            totalSlippageCost: 0,
            slippageGapPct: 0,
            bestTrade: bestTrade ? { ticker: bestTrade.ticker, pnlPct: Math.round(bestTrade.pnl_pct * 100) / 100 } : null,
            worstTrade: worstTrade ? { ticker: worstTrade.ticker, pnlPct: Math.round(worstTrade.pnl_pct * 100) / 100 } : null,
          };
        } catch (alpacaErr: any) {
          console.error("[perf] Alpaca fallback failed:", alpacaErr?.message || alpacaErr);
        }
      }

      // Apply inverse ETF side mapping to recent trades
      if (Array.isArray(perf.recentTrades)) {
        for (const t of perf.recentTrades) {
          const ticker = t.ticker ?? t.symbol ?? "";
          const rawSide = t.side ?? t.direction ?? "long";
          t.side = getDisplaySide(ticker, rawSide);
        }
      }
      // BROKER EXPECTANCY ([RULE-REVIEW] 2026-10-29, server/edgeLedger.ts):
      // the same scorecard from Alpaca's fills — every priced close, all
      // sleeves — out of the ONE sleeve cache /api/bot/sleeves and the
      // sleeves diag probe share; never a second fetch here. A cold cache
      // answers broker: null with the reason (the route does not wait) and
      // asking warms it for the next poll, as the benchmark's after-tax leg does.
      if (!sleeveCache) void sleevesBody().catch((warmErr) => console.warn("[perf] sleeve ledger warm-up:", warmErr instanceof Error ? warmErr.message : warmErr));
      const brokerEdge = brokerBlock(sleeveCache ? { at: sleeveCache.at, edge: sleeveCache.edge } : null, Date.now(), sleeveError, SLEEVE_CACHE_MS);
      res.json({
        ...perf,
        ...brokerEdge,
        equityCurve,
        equityPeak: state.equityPeak,
        currentDrawdown: state.equityPeak > 0 ? ((equityCurve[0]?.value || 0) - state.equityPeak) / state.equityPeak * 100 : 0,
      });
    } catch (err: any) {
      res.json({ error: err?.message, totalTrades: 0, equityCurve });
    }
  });

  // The account vs buy-and-hold SPY — the GOAL's own yardstick
  // (server/spyBenchmark.ts; [RULE-REVIEW] 2026-10-20). SPY bars are PRICE
  // RETURN since 2026-11-05 ([RULE-REVIEW], human-ordered): split-adjusted, no
  // dividends, because the paper account is credited none (total return
  // before). Cached: the series moves once a day.
  let spyBenchCache: { at: number; from: string; bars: DailyClose[] } | null = null;
  // the SPY series every benchmark reader shares (one fetch, one cache): the
  // benchmark + its after-tax leg, the daily scoreboard, the TODAY tile
  // maxAgeMs: the daily line asks for a cache young enough that the day's bar is its final close.
  async function spyBenchBars(oldest: string, maxAgeMs: number = SPY_BENCH_CACHE_MS): Promise<NonNullable<typeof spyBenchCache>> {
    if (!spyBenchCache || Date.now() - spyBenchCache.at > maxAgeMs || spyBenchCache.from > oldest) {
      const from = new Date(Date.parse(`${oldest}T00:00:00Z`) - 7 * 86_400_000).toISOString().slice(0, 10);
      spyBenchCache = { at: Date.now(), from, bars: await fetchDailyBarsRange("SPY", from, new Date().toISOString(), SPY_BENCH_ADJUSTMENT) };
    }
    return spyBenchCache;
  }
  // The TODAY tile's body (B1, 2026-11-03; server/todayTile.ts) for the
  // account route: the account read it already made, the SPY bars already
  // cached here. The cache is READ, never awaited — the 10 s account poll
  // must not wait on an Alpaca bars fetch — so a cold or expired cache answers
  // SPY null with its reason and is warmed for the next poll; spyBenchBars
  // keeps its own SPY_BENCH_CACHE_MS cadence, so this adds no fetch the
  // benchmark route would not make. One warm-up in flight at a time.
  let spyWarming = false;
  // BETWEEN SESSIONS ([REPAIR] 2026-11-06, server/todayTile.ts): which session
  // the tile describes comes from the broker clock POS-KILL and the order gate
  // share (posKillClockCache, refreshed every minute by the position sync) —
  // READ, never awaited, extrapolated from its last good reading when the
  // newest read failed or is old, and the market calendar decides when there
  // is none; between sessions the prior close comes from that session's
  // stored daily line (re-read at most once a minute).
  let todayClockLastGood: ClockReading | null = null;
  function todayClock(nowMs: number): TileClock {
    const reading = posKillClockCache ? parseClockReading(posKillClockCache.clock, posKillClockCache.at) : null;
    if (reading) todayClockLastGood = reading;
    const live = reading && nowMs - reading.readAtMs <= TODAY_CLOCK_LIVE_MS ? reading : null;
    const st = clockStateFrom(live, todayClockLastGood, nowMs);
    return { state: st.state, source: st.source };
  }
  let todayLinesMemo: { at: number; lines: TodayLineRecord[] } | null = null;
  function todayLines(nowMs: number): TodayLineRecord[] {
    if (!todayLinesMemo || nowMs - todayLinesMemo.at > TODAY_LINES_TTL_MS) {
      const lines = loadDailyLines(dailyLineDir(process.env)).slice(-TODAY_LINES_KEEP).map(todayLineRecord).filter((l): l is TodayLineRecord => l !== null);
      todayLinesMemo = { at: nowMs, lines };
    }
    return todayLinesMemo.lines;
  }
  function todayFor(acct: { equity: unknown; last_equity: unknown }): TodayTile {
    const nowMs = Date.now();
    const body = todayTile({ equity: acct.equity, lastEquity: acct.last_equity, spyBars: spyBenchCache?.bars ?? null, spyFetchedAt: spyBenchCache?.at ?? null, nowMs,
      clock: todayClock(nowMs), calendar: { holidays: marketHolidays(), halfDays: marketHalfDays() }, lines: todayLines(nowMs) });
    if (!spyWarming && (!spyBenchCache || nowMs - spyBenchCache.at > SPY_BENCH_CACHE_MS)) {
      // the benchmark's own range when the curve exists; ten days otherwise (a fresh install still gets its SPY side)
      const oldest = equityCurve.length ? equityCurve[equityCurve.length - 1].date : new Date(nowMs - 10 * 86_400_000).toISOString().slice(0, 10);
      spyWarming = true;
      void spyBenchBars(oldest)
        .catch((warmErr) => console.warn("[today] SPY bars warm-up:", warmErr instanceof Error ? warmErr.message : warmErr))
        .finally(() => { spyWarming = false; });
    }
    return body;
  }
  // One body for the owner route AND the "benchmark" diag probe (2026-10-20),
  // so what a session reads can never drift from what the page shows.
  async function benchmarkBody(rates: Partial<TaxRates> = {}): Promise<Record<string, unknown>> {
    const oldest = equityCurve.length ? equityCurve[equityCurve.length - 1].date : null;
    try {
      if (!oldest) return { ...benchmarkVsSpy([], []), fetchedAt: null, afterTax: null };
      const spy = await spyBenchBars(oldest);
      const bench = benchmarkVsSpy(equityCurve, spy.bars);
      return { ...bench, fetchedAt: new Date(spy.at).toISOString(), adjustment: SPY_BENCH_ADJUSTMENT, basis: SPY_BENCH_BASIS, afterTax: afterTaxFor(bench, rates) };
    } catch (err) {
      return { ...benchmarkVsSpy([], []), fetchedAt: null, afterTax: null, error: String(err instanceof Error ? err.message : err).slice(0, 200) };
    }
  }
  // The same comparison AFTER TAX ([RULE-REVIEW] 2026-10-22, server/
  // afterTaxBenchmark.ts): both legs sold at the window's end — SPY's one
  // sale at its holding term, the account's ledger tax on the trades closed
  // in the benchmark's own window plus what selling its open positions would
  // add. Needs the sleeve cache (the realized events and the open P&L): null
  // until it has loaded, and asking for it warms that cache for the next poll.
  function afterTaxFor(bench: Benchmark, rates: Partial<TaxRates>): AfterTaxBenchmark | null {
    if (!bench.since) return null;
    if (!sleeveCache) { void sleevesBody().catch(() => {}); return null; }
    const start = equityCurve.find((p) => p.date === bench.since!.from)?.value;
    if (!(typeof start === "number" && start > 0)) return null;
    const { events, fills } = sleeveCache.taxInputs;
    const ledger = taxLedger(events, fills, { windowStartMs: Date.parse(`${bench.since.from}T00:00:00Z`), rates });
    const open = sleeveCache.body.unrealizedTotal;
    return afterTaxBenchmark(bench.since, ledger, { equityStart: start, openPnl: typeof open === "number" ? open : null });
  }
  app.get("/api/bot/benchmark", requireOwner, async (req, res) => {
    // ?st&lt&state&niit (fractions) recompute only the after-tax legs at those
    // rates; without them the route serves the one shared body (diag.test.ts
    // pins that the diag probe and this route never compute twice)
    const rates = ratesFromQuery(req.query as Record<string, unknown>);
    if (Object.keys(rates).length) return res.json(await benchmarkBody(rates));
    res.json(await benchmarkBody());
  });

  // The same comparison ONE ROW PER TRADING DAY (server/scoreboard.ts; human-
  // ordered 2026-10-28): the bot page's scoreboard. Same inputs as the
  // benchmark (this equity curve + the shared SPY cache); the computed body is
  // kept SCOREBOARD_CACHE_MS. cashFlows: the non-trade ledger's journals and
  // transfers since the curve's start (null until the sleeve cache has
  // loaded) — daily returns are NOT adjusted for them, the page says so.
  let scoreCache: { at: number; body: Record<string, unknown> } | null = null;
  async function scoreboardBody(): Promise<Record<string, unknown>> {
    if (scoreCache && Date.now() - scoreCache.at < SCOREBOARD_CACHE_MS) return scoreCache.body;
    const oldest = equityCurve.length ? equityCurve[equityCurve.length - 1].date : null;
    const today = new Date().toISOString().slice(0, 10);
    const sources = { equity: "bot equity curve (Alpaca account portfolio_value, daily snapshot after the close, UTC date)", spy: `SPY daily closes, ${SPY_BENCH_BASIS} (Alpaca bars, adjustment=${SPY_BENCH_ADJUSTMENT}, feed=iex)` };
    try {
      if (!oldest) return { ...buildScoreboard([], [], today), fetchedAt: null, sources, cashFlows: null, afterTax: null, afterTaxReason: "no equity curve yet" };
      const spy = await spyBenchBars(oldest);
      const groups = sleeveCache ? (sleeveCache.body.nonTrade as { groups?: Record<string, number> } | undefined)?.groups : undefined;
      if (!sleeveCache) void sleevesBody().catch(() => {});
      const cashFlows = groups ? { journals: groups.journals ?? 0, transfers: groups.transfers ?? 0, since: sleeveCache?.body.since ?? null } : null;
      // the same comparison AFTER TAX, one point per session (server/afterTaxSeries.ts, 2026-11-06): the bot
      // page's main chart; it needs the sleeve ledger's realized events, so it is null (with the reason) until
      // that cache has loaded — and such a body is not cached below, so the next poll fills it in
      const afterTax = sleeveCache ? afterTaxSeries(equityCurve, spy.bars, { events: sleeveCache.taxInputs.events, fills: sleeveCache.taxInputs.fills }) : null;
      const afterTaxReason = afterTax ? null : sleeveCache ? "fewer than two session points" : "sleeve ledger not loaded yet; the next poll fills it";
      const body = { ...buildScoreboard(equityCurve, spy.bars, today), fetchedAt: new Date(spy.at).toISOString(), computedAt: new Date().toISOString(), sources, cashFlows, afterTax, afterTaxReason };
      // a body without the ledger is not cached, so the caveat fills in on the next poll
      if (cashFlows) scoreCache = { at: Date.now(), body };
      return body;
    } catch (err) {
      return { ...buildScoreboard([], [], today), fetchedAt: null, sources, cashFlows: null, afterTax: null, afterTaxReason: "the scoreboard could not be computed", error: String(err instanceof Error ? err.message : err).slice(0, 200) };
    }
  }
  app.get("/api/bot/scoreboard", requireOwner, async (_req, res) => {
    res.json(await scoreboardBody());
  });

  // ── DAILY LINE for the owner ([PRODUCT] 2026-11-06): the lines the job
  // writes once per trading day after the close (server/dailyLine.ts; the job
  // is checkDailyLine below) for the Overview's daily-line card — the SAME
  // body the "daily_line" diag probe serves: dailyLineBody over readDailyLines,
  // the job's own reader, so nothing is recomputed. Read-only: one file on the
  // volume, no broker call; ?days=1..60 (default 10).
  function dailyLineBodyNow(days: unknown) {
    return dailyLineBody(readDailyLines(dailyLineDir(process.env)), days, dailyLineLastAttempt, Date.now(), { holidays: marketHolidays(), halfDays: marketHalfDays() });
  }
  app.get("/api/bot/daily-line", requireOwner, (req, res) => {
    try {
      res.json(dailyLineBodyNow(req.query.days));
    } catch (err) {
      res.status(500).json({ error: String(err instanceof Error ? err.message : err).slice(0, 200) });
    }
  });

  // ── REGIME ENGINE daily report (2026-10-28, docs/regime/FINDINGS.md step
  // 3). regime_engine.py (Python, behind VOLTRADE_REGIME_ENGINE) computes the
  // state once per scan and persists it under DATA_DIR; this route only READS
  // those files (server/regimeReport.ts) — the same body the diag probe
  // "regime" serves, plus each VOLTRADE_REGIME_* flag's effective value (env
  // when present, else the system_config default — all ON since 2026-10-28).
  function regimeBody(): Record<string, unknown> {
    const dir = regimeDataDir(process.env);
    return regimeReportBody(readRegimeState(dir), readRegimeHistory(dir), new Date(), regimeEngineEnabled(process.env), readRegimeSizing(dir), regimeFlags(process.env));
  }
  app.get("/api/bot/regime", requireOwner, (_req, res) => {
    res.json(regimeBody());
  });

  // ── INSTITUTIONAL FLOWS (2026-11-06, flows_model.py): the daily flow
  // ESTIMATE — broad-equity and per-sector buying/selling pressure with
  // plain-English drivers, the calendar window and the floor multiplier in
  // force. Read-only (server/flowsReport.ts); Tier 3 computes the file. The
  // diag probe "flows" serves the same body.
  app.get("/api/bot/flows", requireOwner, (_req, res) => {
    res.json(flowsBody(readFlows(regimeDataDir(process.env)), new Date()));
  });

  // ── BRAIN page (2026-10-29, human-asked: "what is being used at the moment
  // and what combinations could have produced better results ... the short
  // term is one thing but the long term is different"). server/brain.ts shapes
  // it: every input/rule/model/sleeve with a status derived NOW from the env +
  // system_config switches, short-term evidence (brain_evidence.py over the
  // shadow log: decision buckets vs SPY, source_validation, forward selection +
  // ablation), long-term evidence (the multi-year tests that exist, quoted
  // from their files) and the agreement flag. The Python evidence is cached
  // 10 min (it loads the shadow log and bootstraps); status is recomputed on
  // every request. Owner only, read-only, daemon-first + python3 -c fallback
  // (85 s: above the 10 s trivial cap, inside the 90 s mutex lane).
  let brainCache: { at: number; ev: EvidencePayload | null; via: string | null; error: string | null } | null = null;
  let brainInflight: Promise<void> | null = null;
  async function refreshBrainEvidence(): Promise<void> {
    const r = await pythonCall("brain_evidence", {}, BRAIN_EVIDENCE_CMD, { timeout: 85_000, maxBuffer: 8 * 1024 * 1024 }, 60_000);
    const ok = r.success && r.result && typeof r.result === "object" && !(r.result as Record<string, unknown>).error;
    if (ok) brainCache = { at: Date.now(), ev: r.result as EvidencePayload, via: r.via, error: null };
    else {
      const err = String((r.result as Record<string, unknown> | null)?.error ?? r.error ?? "brain_evidence failed").slice(0, 200);
      console.warn(`[brain] evidence call failed via ${r.via}: ${err}`);
      // keep the last good payload (stale beats empty); record the failure
      brainCache = { at: Date.now(), ev: brainCache?.ev ?? null, via: brainCache?.via ?? r.via, error: err };
    }
  }
  app.get("/api/bot/brain", requireOwner, async (_req, res) => {
    try {
      if (!brainCache || Date.now() - brainCache.at > BRAIN_CACHE_MS) {
        if (!brainInflight) brainInflight = refreshBrainEvidence().finally(() => { brainInflight = null; });
        await brainInflight;
      }
      const c = brainCache;
      const body = brainBody(c?.ev ?? null, process.env, new Date(), c?.via ?? null, c?.error ?? null);
      res.json({ ...body, evidence_cache_age_s: c ? Math.round((Date.now() - c.at) / 1000) : null });
    } catch (e: unknown) {
      res.status(500).json({ error: String(e instanceof Error ? e.message : e).slice(0, 200) });
    }
  });

  // ── Signal attribution (2026-11-06, [RULE-REVIEW] measurement; human spec
  // section 7): one row per stock-score signal — long-term walk-forward +
  // forward shadow-log test, a pre-registered verdict, what the served score
  // does with it, a plain-English reason (server/signals.ts,
  // signal_attribution.py). Same body for the owner route and the diag probe
  // "signals"; cached 10 min, daemon first, python3 -c fallback.
  const readSignals = makeSignalsReader(() =>
    pythonCall("signal_attribution", {}, SIGNALS_CMD, { ...SIGNALS_EXEC_OPTS }, SIGNALS_DAEMON_TIMEOUT_MS));
  app.get("/api/bot/signals", requireOwner, async (_req, res) => {
    try {
      res.json(await readSignals());
    } catch (e: unknown) {
      res.status(500).json({ error: String(e instanceof Error ? e.message : e).slice(0, 200) });
    }
  });

  // ── Look-up (2026-10-22, human-asked): what the bot thinks of ONE symbol
  // right now, through the scan's own path — lookup_ticker.py via the
  // daemon ("lookup_ticker", registered in voltrade_daemon.py) with the
  // python3 -c subprocess fallback. Owner only; one run per symbol per
  // minute (deep_score and the chain cost seconds); the symbol is letters
  // only before it reaches a command line; an OCC option code is looked up
  // by its underlying (the chain is part of the answer).
  const LOOKUP_CACHE_MS = 60_000;
  const lookupCache = new Map<string, { at: number; body: Record<string, unknown> }>();
  const lookupInflight = new Map<string, Promise<Record<string, unknown>>>();
  async function lookupBody(symbol: string, withChain: boolean): Promise<Record<string, unknown>> {
    const key = `${symbol}|${withChain ? 1 : 0}`;
    const hit = lookupCache.get(key);
    if (hit && Date.now() - hit.at < LOOKUP_CACHE_MS) return { ...hit.body, cached: true, cachedAgeS: Math.round((Date.now() - hit.at) / 1000) };
    let p = lookupInflight.get(key);
    if (!p) {
      p = (async () => {
        const r = await pythonCall(
          "lookup_ticker", { symbol, with_chain: withChain },
          `python3 -c "import json, sys; from lookup_ticker import lookup; print(json.dumps(lookup(sys.argv[1], sys.argv[2] == '1'), default=str))" ${symbol} ${withChain ? 1 : 0}`,
          { timeout: 120_000, maxBuffer: 4 * 1024 * 1024 }, 90_000,
        );
        const body: Record<string, unknown> = r.success && r.result && typeof r.result === "object"
          ? { ...(r.result as Record<string, unknown>), via: r.via }
          : { symbol, at: new Date().toISOString(), errors: { lookup: String((r.result as { error?: unknown } | null)?.error || "lookup failed").slice(0, 200) }, via: r.via };
        if (r.success) lookupCache.set(key, { at: Date.now(), body });
        return body;
      })().finally(() => lookupInflight.delete(key));
      lookupInflight.set(key, p);
    }
    return p;
  }
  app.get("/api/bot/lookup/:symbol", requireOwner, async (req, res) => {
    const raw = String(req.params.symbol || "").trim().toUpperCase();
    const m = /^([A-Z]{1,6})(\d{6}[CP]\d{8})?$/.exec(raw);
    if (!m) return res.status(400).json({ error: "a symbol is 1–6 letters, or an OCC option code" });
    const withChain = String(req.query.chain ?? "1") !== "0";
    try {
      res.json(await lookupBody(m[1], withChain));
    } catch (e: unknown) {
      res.status(500).json({ symbol: m[1], at: new Date().toISOString(), errors: { lookup: String(e instanceof Error ? e.message : e).slice(0, 200) } });
    }
  });

  // Look-up ledger (2026-10-24): every fresh look-up is recorded by
  // lookup_ticker.lookup() itself (so the RPC and subprocess paths both
  // record); the nightly job below fills +1d/+5d/+20d vs SPY, and this serves
  // the grouped report. Owner only, read-only, hand-picked sample — the
  // report carries its own caveat string.
  app.get("/api/bot/lookup-ledger", requireOwner, async (_req, res) => {
    try {
      const r = await pythonCall(
        "lookup_ledger_report", {},
        `python3 -c "import json; from lookup_ledger import report; print(json.dumps(report(), default=str))"`,
        { timeout: 30_000, maxBuffer: 2 * 1024 * 1024 }, 20_000,
      );
      if (!r.success || !r.result || typeof r.result !== "object") return res.status(502).json({ error: "ledger report failed" });
      res.json(r.result);
    } catch (e: unknown) {
      res.status(500).json({ error: String(e instanceof Error ? e.message : e).slice(0, 200) });
    }
  });

  // Ticker dossier (2026-10-29, human-asked; replaces the look-up's entry
  // point — the look-up itself is kept and folded into the dossier's stock
  // layer): market -> sector -> stock -> options -> events, calibrated range
  // bands, an honest direction section and a trade plan. ticker_dossier.py via
  // the daemon ("ticker_dossier") with the python3 -c fallback; Node adds the
  // Form 4 archive detail (server/tickerDossier.ts). Owner only, like the
  // look-up; 5-minute cache per symbol; letters only reach a command line.
  const tickerDossierCache = new DossierCache();
  app.get("/api/ticker-dossier/:symbol", requireOwner, async (req, res) => {
    const symbol = parseDossierSymbol(req.params.symbol);
    if (!symbol) return res.status(400).json({ error: "a symbol is 1–6 letters, or an OCC option code" });
    try {
      const body = await tickerDossierCache.get(symbol, async () => {
        const r = await pythonCall("ticker_dossier", { symbol }, dossierSubprocessCmd(symbol),
          { timeout: TICKER_DOSSIER_TIMEOUT_MS, maxBuffer: 8 * 1024 * 1024 }, 100_000);
        if (!r.success || !r.result || typeof r.result !== "object") {
          return { ok: false, body: { symbol, generated_at: new Date().toISOString(), errors: { dossier: String((r.result as { error?: unknown } | null)?.error || "dossier failed").slice(0, 200) }, via: r.via } };
        }
        const out: Record<string, unknown> = { ...(r.result as Record<string, unknown>), via: r.via };
        try {
          out.insiders = insiderSummary(readFilingHistory(INSIDER_WINDOW_DAYS, undefined, undefined, 4000), symbol, Date.now());
        } catch (e: unknown) {
          out.insiders = null;
          const errs = (out.errors && typeof out.errors === "object" ? out.errors : {}) as Record<string, string>;
          errs.insiders = String(e instanceof Error ? e.message : e).slice(0, 160);
          out.errors = errs;
        }
        return { ok: true, body: out };
      });
      res.json(body);
    } catch (e: unknown) {
      res.status(500).json({ symbol, generated_at: new Date().toISOString(), errors: { dossier: String(e instanceof Error ? e.message : e).slice(0, 200) } });
    }
  });

  // Weekly forecast screen (2026-10-27, SHADOW): this week's calls for SPY,
  // the open positions and the top scan candidates, their accuracy and their
  // calibration — forecast.report() over the append-only store. Owner only
  // (the calls name the open positions), read-only, daemon-first with the
  // python3 -c fallback.
  app.get("/api/forecast", requireOwner, async (_req, res) => {
    try {
      const r = await pythonCall("forecast_report", {}, FORECAST_REPORT_CMD, { timeout: 20_000, maxBuffer: 4 * 1024 * 1024 }, 15_000);
      if (!r.success || !r.result || typeof r.result !== "object") return res.status(502).json({ error: "forecast report failed" });
      res.json({ ...(r.result as Record<string, unknown>), via: r.via });
    } catch (e: unknown) {
      res.status(500).json({ error: String(e instanceof Error ? e.message : e).slice(0, 200) });
    }
  });

  // P&L by sleeve — options / floor / stocks — from Alpaca's complete fill
  // ledger (server/sleeveLedger.ts; [RULE-REVIEW] 2026-10-20), plus the
  // NON-TRADE cash flows (dividends, interest, fees, journals, option events;
  // server/accountActivities.ts) and the reconciliation of both to the equity
  // curve. One page walk of /v2/account/activities (EVERY type) since the
  // equity curve's first day: FILL rows feed the sleeve ledger, the rest the
  // activity ledger. Recomputed in the background at most every
  // SLEEVE_CACHE_MS so a poll never waits on dozens of pages.
  // taxInputs ([RULE-REVIEW] 2026-10-21, server/taxLedger.ts): the realized
  // events and fills the sleeve ledger walked, kept so the TAXABLE-account
  // view can be recomputed at the caller's rates without another fetch.
  // edge ([RULE-REVIEW] 2026-10-29, server/edgeLedger.ts): expectancy per
  // closed lot from the same walk — /api/bot/performance's `broker` block.
  let sleeveCache: { at: number; body: Record<string, unknown>; taxInputs: { events: RealizedEvent[]; fills: Parameters<typeof taxLedger>[1]; windowStartMs: number }; edge: EdgeLedger } | null = null;
  let sleeveError: string | null = null;
  let sleeveInflight: Promise<void> | null = null;
  async function refreshSleeves(): Promise<void> {
    try {
      const oldest = equityCurve.length ? equityCurve[equityCurve.length - 1].date : new Date().toISOString().slice(0, 10);
      // [RULE-REVIEW] 2026-10-20: the P&L window is EXACTLY the equity curve's
      // span — recordDailyEquity rewrites a day's point on every call, so the
      // oldest point holds that day's LAST value and the window opens at the
      // following UTC midnight (every fill on the snapshot day is already
      // inside equityStart). The WHOLE activity history is read, newest
      // first, so every lot held at the window start is priced at its real
      // fills — the +$4.7k reconciliation residual was the old "current
      // avg_entry_price as basis" approximation (research/experiments.md
      // ~21:50Z). Fills, realized events, months and non-trade cash are
      // COUNTED from the window start (sleeveLedger's windowStartMs); a page
      // cap now cuts the OLDEST rows (basis only), never the newest.
      const windowStartMs = Date.parse(`${oldest}T00:00:00Z`) + 86_400_000;
      const afterIso = new Date(windowStartMs).toISOString();
      const raw: unknown[] = [];
      let truncated = false;
      let token = "";
      for (let page = 0; ; page++) {
        if (page >= SLEEVE_FILLS_MAX_PAGES) { truncated = true; break; }
        const qs = `direction=desc&page_size=${SLEEVE_FILLS_PAGE_SIZE}` + (token ? `&page_token=${encodeURIComponent(token)}` : "");
        const batch: unknown = await alpaca(`/v2/account/activities?${qs}`);
        if (!Array.isArray(batch)) throw new Error("an activities page was not a list");
        raw.push(...batch);
        if (batch.length < SLEEVE_FILLS_PAGE_SIZE) break;
        const last: unknown = batch[batch.length - 1];
        const id = last && typeof last === "object" ? (last as { id?: unknown }).id : undefined;
        token = typeof id === "string" ? id : "";
        if (!token) { truncated = true; break; }
      }
      const fills = parseFills(raw.filter((r) => r && typeof r === "object" && (r as { activity_type?: unknown }).activity_type === "FILL"));
      const nta = parseNonTradeActivities(raw);
      const positions = parsePositions(await alpaca("/v2/positions"));
      if (!fills || !nta || !positions) throw new Error("fills, activities or positions unreadable");
      const ledger = sleeveLedger(fills.rows, positions, FLOOR_AND_LEG_TICKERS, windowStartMs);
      const nonTrade = activityLedger(nta.rows.filter((r) => r.t >= windowStartMs));
      const walked = realizedEvents(fills.rows, positions);
      const taxInputs = { events: walked.events, fills: fills.rows, windowStartMs };
      sleeveCache = {
        at: Date.now(),
        taxInputs,
        edge: edgeLedger(walked.events, walked.unpriced, FLOOR_AND_LEG_TICKERS, windowStartMs),
        body: {
          ...ledger, since: afterIso, truncated, malformedFills: fills.malformed,
          nonTrade, malformedActivities: nta.malformed,
          reconciliation: reconcile(equityCurve, ledger.realizedTotal, ledger.unrealizedTotal, nonTrade.total),
          fetchedAt: new Date().toISOString(),
        },
      };
      sleeveError = null;
      // TAX (2026-11-06, server/taxAware.ts): this calendar year's realized
      // gains for the Python harvest review (tax_filter.harvest_step reads it).
      const taxWriteErr = writeTaxRealized(regimeDataDir(process.env), taxRealizedSnapshot(walked.events, fills.rows, new Date()));
      if (taxWriteErr) console.warn("[tax] realized-gains snapshot not written:", taxWriteErr);
    } catch (err) {
      sleeveError = String(err instanceof Error ? err.message : err).slice(0, 200);
    }
  }
  // One body for the owner route AND the "sleeves" diag probe (2026-10-20).
  async function sleevesBody(rates: Partial<TaxRates> = {}): Promise<Record<string, unknown>> {
    if (!sleeveCache || Date.now() - sleeveCache.at > SLEEVE_CACHE_MS) {
      sleeveInflight ??= refreshSleeves().finally(() => { sleeveInflight = null; });
      if (!sleeveCache) await Promise.race([sleeveInflight, new Promise((r) => setTimeout(r, SLEEVE_COLD_WAIT_MS))]);
    }
    if (sleeveCache) {
      const { events, fills, windowStartMs } = sleeveCache.taxInputs;
      // the same trades in a TAXABLE account: terms, wash sales, an estimated
      // tax at the caller's rates (?st&lt&state&niit, fractions) — an ESTIMATE
      // the UI labels as such; the paper account pays no tax
      return { ...sleeveCache.body, tax: taxLedger(events, fills, { windowStartMs, rates }), stale: Date.now() - sleeveCache.at > SLEEVE_CACHE_MS, lastError: sleeveError, entry_shadow: entryShadowStatus(process.env) };
    }
    return sleeveError ? { error: sleeveError, entry_shadow: entryShadowStatus(process.env) } : { pending: true, entry_shadow: entryShadowStatus(process.env) };
  }
  app.get("/api/bot/sleeves", requireOwner, async (req, res) => {
    // ?st&lt&state&niit (fractions) recompute only the tax estimate at those
    // rates; without them the route serves the one shared body (diag.test.ts
    // pins that the diag probe and this route never compute twice)
    const rates = ratesFromQuery(req.query as Record<string, unknown>);
    if (Object.keys(rates).length) return res.json(await sleevesBody(rates));
    res.json(await sleevesBody());
  });

  // TAX-AWARE TRADING (2026-11-06, refocus spec §6; server/taxAware.ts): the
  // tax filter's decisions (tax_filter.py appends DATA_DIR/voltrade_tax_
  // decisions.jsonl) with the broker's live expectancy beside the sizer's
  // estimate (the sleeve cache, read — never awaited or refetched here). One
  // body for the owner route AND the "tax" diag probe.
  // ltApproaching (2026-11-06): open long lots within 45 days of their
  // long-term date — FIFO lots from the sleeve cache's fill history, priced by
  // the live positions (one /v2/positions read per minute at most), each with
  // the stop state's tax hold when the exit logic manages it.
  // cspCohort (2026-11-12, [RULE-REVIEW] measurement; server/cspPriorCohort.ts):
  // the pre-registered re-measure of the csp prior — the short-option lots
  // opened from 2026-11-06 in the sleeve cache's closed-lot walk (the list the
  // "lots" probe serves), read like `edge`, never awaited or refetched.
  let taxPositionsCache: { at: number; rows: NonNullable<ReturnType<typeof parsePositions>> } | null = null;
  async function taxRouteBody(limitQ?: unknown): Promise<TaxBody> {
    const read = readTaxDecisions(regimeDataDir(process.env), taxLimit(limitQ));
    const extraNotes: string[] = [];
    const hv = readHarvestReview(regimeDataDir(process.env));
    if (hv.error) extraNotes.push(`harvest review unreadable: ${hv.error}`);
    else if (!hv.review) extraNotes.push("harvest: no review written yet (tax_filter.harvest_step runs every scan)");
    else extraNotes.push(`harvest: review of ${hv.review.asOf}${hv.review.realizedWhy ? ` — ${hv.review.realizedWhy}` : ""}${hv.review.enabled === false ? " — harvesting is switched off (TAX_FILTER.HARVEST_ENABLED)" : ""}`);
    let ltApproaching: LtApproachingRow[] = [];
    if (!sleeveCache) {
      void sleevesBody().catch((warmErr) => console.warn("[tax] sleeve ledger warm-up:", warmErr instanceof Error ? warmErr.message : warmErr));
      extraNotes.push("ltApproaching: the fill history (sleeve ledger) is not loaded yet; the next poll fills it");
    } else {
      try {
        if (!taxPositionsCache || Date.now() - taxPositionsCache.at > 60_000) {
          const rows = parsePositions(await alpaca("/v2/positions"));
          if (rows) taxPositionsCache = { at: Date.now(), rows };
        }
        const now = new Date();
        if (taxPositionsCache) ltApproaching = ltApproachingRows(sleeveCache.taxInputs.fills, taxPositionsCache.rows, now,
          (t) => taxHoldOf({ tax_defer_until: monitoredPositions[t]?.taxDeferUntil, tax_defer_reason: monitoredPositions[t]?.taxDeferReason }, now));
      } catch (err) {
        extraNotes.push(`ltApproaching unavailable: ${String(err instanceof Error ? err.message : err).slice(0, 160)}`);
      }
    }
    return taxBody({ rows: read.rows, spyAssumption: read.spyAssumption, readError: read.error, edge: sleeveCache?.edge ?? null,
      lots: sleeveCache ? { events: sleeveCache.taxInputs.events, fetchedAtMs: sleeveCache.at } : null,
      ltApproaching, harvest: hv.review?.harvest ?? [], extraNotes });
  }
  app.get("/api/bot/tax", requireOwner, async (req, res) => {
    res.json(await taxRouteBody(req.query.limit));
  });

  // DECISION JOURNAL (2026-11-06, server/decisionJournal.ts): newest-first
  // entry / exit / skip decisions with the stages behind each — the Bot
  // page's per-pick cards. ?ticker matches the underlying or the ordered
  // symbol; ?limit 1..500 (default 50). Same rows as the "decisions" probe.
  app.get("/api/bot/decisions", requireOwner, (req, res) => {
    res.json(readDecisions(decisionsDir(), decisionsQuery(req.query as Record<string, unknown>)));
  });

  // ONE-TIME BACKFILL of the journal (server/decisionBackfill.ts) from the
  // sleeve ledger's lots + fills and the audit log, so the cards are not empty
  // on day one. Runs once the sleeve cache is warm; the backfill file's
  // existence is the marker (never rerun, never appended to). Read-only
  // except that one file: one /v2/positions GET, audit queries.
  async function runDecisionBackfill(attempt = 1): Promise<void> {
    const dir = decisionsDir();
    if (backfillDone(dir)) return;
    await sleevesBody();
    const positions = parsePositions(await alpaca("/v2/positions"));
    if (!sleeveCache || !positions) {
      if (attempt < DECISION_BACKFILL_MAX_ATTEMPTS) setTimeout(() => { void runDecisionBackfill(attempt + 1).catch(noteDecisionBackfillError); }, DECISION_BACKFILL_RETRY_MS).unref();
      return;
    }
    const since = new Date(Date.now() - BACKFILL_WINDOW_DAYS * 86_400_000).toISOString();
    const auditRows: AuditRow[] = [];
    for (const type of BACKFILL_AUDIT_TYPES) auditRows.push(...queryAuditLog(db, { limit: BACKFILL_AUDIT_LIMIT, type, since }));
    const built = buildBackfill({
      events: sleeveCache.taxInputs.events, fills: sleeveCache.taxInputs.fills, positions,
      audit: auditRows, floorTickers: FLOOR_AND_LEG_TICKERS, nowMs: Date.now(),
    });
    audit("DECISION-BACKFILL", backfillAuditLine(built, writeBackfill(dir, built.rows)));
  }
  function noteDecisionBackfillError(err: unknown): void {
    audit("DECISION-BACKFILL", `failed (measurement only, nothing traded): ${(err instanceof Error ? err.message : String(err)).slice(0, 200)}`);
  }
  setTimeout(() => { void runDecisionBackfill().catch(noteDecisionBackfillError); }, DECISION_BACKFILL_DELAY_MS).unref();

  // LOSS ATTRIBUTION (2026-11-06, server/decisionAttribution.ts): the window's
  // P&L by signal, sector, instrument, timing and execution, each bucket with
  // a plain-English reason — the Bot page's "why are we losing money" panel.
  // Inputs: the sleeve ledger's lots + fills (the same cache /api/bot/sleeves
  // reads), the open positions, the decision journal, and, for execution, the
  // window's orders (the daily line's own reader) against its option fill
  // ledger. ?days 1..365 (default 30); a window's body is recomputed at most
  // every ATTRIBUTION_CACHE_MS. Same body as the "attribution" diag probe.
  const attributionCache = new Map<number, { at: number; body: AttributionReport }>();
  async function attributionBody(daysRaw: unknown): Promise<AttributionReport | { pending: true; days: number; lastError: string | null }> {
    const days = attributionDays(daysRaw);
    const hit = attributionCache.get(days);
    if (hit && Date.now() - hit.at < ATTRIBUTION_CACHE_MS) return hit.body;
    await sleevesBody();
    const positions = parsePositions(await alpaca("/v2/positions"));
    if (!sleeveCache || !positions) return { pending: true, days, lastError: sleeveError ?? (positions ? null : "positions unreadable") };
    const nowMs = Date.now();
    let orders: unknown[] | null = null;
    let ordersError: string | null = null;
    try {
      orders = await dailyLineOrders(new Date(nowMs - days * 86_400_000).toISOString());
    } catch (err) {
      ordersError = (err instanceof Error ? err.message : String(err)).slice(0, 160);
    }
    const dir = decisionsDir();
    const body = attributionReport({
      nowMs, days, events: sleeveCache.taxInputs.events, fills: sleeveCache.taxInputs.fills, positions,
      decisions: readDecisions(dir, { limit: ATTRIBUTION_MAX_DECISIONS }), orders, ordersError,
      ledger: readOptionFillLedger(dailyLineDir(process.env)), floorTickers: FLOOR_AND_LEG_TICKERS, sectors: readSectorCache(dir),
      instrumentChoices: readInstrumentCounterfactuals(dir),
    });
    attributionCache.set(days, { at: nowMs, body });
    return body;
  }
  app.get("/api/bot/attribution", requireOwner, async (req, res) => {
    try {
      res.json(await attributionBody(req.query.days));
    } catch (err) {
      res.status(500).json({ error: (err instanceof Error ? err.message : String(err)).slice(0, 200) });
    }
  });

  // ── Trade History CSV Export ─────────────────────────────────────────────
  app.get("/api/bot/export-trades", requireOwner, async (_req, res) => {
    try {
      const { stdout } = await execPythonSerialized(`python3 -c "
import json, os, csv, io
try:
    from storage_config import TRADE_FEEDBACK_PATH
except ImportError:
    TRADE_FEEDBACK_PATH = '/tmp/voltrade_trade_feedback.json'

feedback = []
if os.path.exists(TRADE_FEEDBACK_PATH):
    with open(TRADE_FEEDBACK_PATH) as f: feedback = json.load(f)

out = io.StringIO()
w = csv.writer(out)
w.writerow(['Date', 'Ticker', 'Side', 'P&L %', 'Score', 'Strategy', 'Holding Days', 'Won'])
for t in feedback:
    w.writerow([
        t.get('timestamp', ''),
        t.get('ticker', ''),
        t.get('side', ''),
        round(t.get('pnl_pct', 0), 2),
        t.get('score', ''),
        t.get('strategy', ''),
        t.get('holding_days', ''),
        'Yes' if t.get('won') else 'No',
    ])
print(out.getvalue())
"`, { timeout: 10000 });
      res.setHeader("Content-Type", "text/csv");
      res.setHeader("Content-Disposition", `attachment; filename=voltrade_trades_${new Date().toISOString().slice(0,10)}.csv`);
      res.send(stdout);
    } catch (err: any) {
      res.status(500).json({ error: err?.message });
    }
  });

  // ── SAFETY LIMITS FOR THE OWNER ([PRODUCT] 2026-11-20, UI coverage batch A, third part): every limit that can block entries or
  // stop the bot, each beside the reading its own guard keeps. `node` is this loop's drawdown kill (the same fields
  // the `kill_state` probe serves); `engine` is safety_limits_view.py: the engine's kill switch and drawdown halt
  // measured from their own peaks against the SAME account equity, the day's worst loss and the losing streak from
  // the kill switch's own state file, and the limit constants. The older /api/monitoring/overview (removed 2026-11-25) took its
  // streak and day-loss figures from two files nothing writes (always 0). Read-only; nothing is reset here.
  // (ownerView / ownerViewError are declared in the block below; they are only called per request.)
  app.get("/api/bot/safety-limits", requireOwner, async (_req, res) => {
    try {
      res.json(await ownerView("limits", 30_000, async () => {
        let acctEq: number | null = null;
        try {
          const acct = await alpaca("/v2/account");
          const dd = evaluateDrawdown(acct?.equity, state.equityPeak, state.maxDrawdownPct);
          acctEq = dd.valid ? Number(acct.equity) : null;
        } catch { acctEq = null; }
        const eqArg = acctEq === null ? "None" : String(acctEq);
        const r = await pythonCall(
          "safety_limits",
          { equity: acctEq },
          `python3 -c "import json; from safety_limits_view import safety_limits; print(json.dumps(safety_limits(equity=${eqArg}), default=str))"`,
          { timeout: 20000 },
          20000,
        );
        return sanitizeDiag({
          via: r.via,
          node: {
            killSwitch: state.killSwitch,
            reason: state.killSwitch ? killSwitchMeta.reason : null,
            equityPeak: state.equityPeak,
            maxDrawdownPct: state.maxDrawdownPct,
            equity: acctEq,
            drawdownPct: acctEq !== null && state.equityPeak > 0 ? +((acctEq - state.equityPeak) / state.equityPeak * 100).toFixed(2) : null,
          },
          ...(r.success ? { engine: r.result } : { engine_error: String(r.result?.error || "safety_limits_view failed").slice(0, 300) }),
        });
      }));
    } catch (e: unknown) { ownerViewError(res, "/api/bot/safety-limits", e); }
  });

  // ── OWNER VIEWS OF THE EVIDENCE PROBES ([PRODUCT] 2026-11-20, UI coverage
  // batch A — CLAUDE.md UI INTEGRATION AND ONE ORDER PATH). Six reads the
  // sessions already had behind the diag token and the owner's page did not:
  // the closed-lot ledger, the order history (the price ladder's steps), the
  // base holding's tracking report, what each blocking rule prevented, what
  // the regime engine changed against the old rule, and which option quote
  // feed the account is entitled to. Each serves what its `/api/diag/<probe>`
  // case serves: floor tracking, the regime counterfactual and the feed call
  // the probe's own body function; lots, orders and the rule report repeat
  // the probe's few lines (those cases are source-pinned by diag.test.ts and
  // gateCounterfactuals.test.ts, so they stay as written) and
  // ownerEvidenceWiring.test.ts pins both copies to the same expressions.
  // Read-only; owner-gated like every bot route; nothing here places,
  // changes or cancels an order.
  const ownerViewMemo = new Map<string, { at: number; body: unknown }>();
  const ownerViewFlight = new Map<string, Promise<unknown>>();
  /** One computation per key per `ttlMs`, and one in flight at a time: the page polls, the broker is not asked twice. */
  async function ownerView<T>(key: string, ttlMs: number, fn: () => Promise<T>): Promise<T> {
    const hit = ownerViewMemo.get(key);
    if (hit && Date.now() - hit.at < ttlMs) return hit.body as T;
    const flying = ownerViewFlight.get(key);
    if (flying) return flying as Promise<T>;
    const run = fn().then((body) => { ownerViewMemo.set(key, { at: Date.now(), body }); return body; }).finally(() => { ownerViewFlight.delete(key); });
    ownerViewFlight.set(key, run);
    return run;
  }
  const ownerViewError = (res: { status: (code: number) => { json: (body: unknown) => unknown } }, what: string, e: unknown) => {
    const msg = String(e instanceof Error ? e.message : e).slice(0, 300);
    console.error(`[bot] ${what} error:`, msg);
    res.status(500).json({ error: msg });
  };
  // the sleeve ledger's closed lots, the NEWEST `limit`, oldest first (the `lots` probe's rows): the page asks for
  // the newest 200 and, for the CSV, the whole ledger; the ledger itself is the sleeve cache, never a second fetch
  app.get("/api/bot/lots", requireOwner, async (req, res) => {
    try {
      await sleevesBody();
      const events = sleeveCache?.taxInputs.events ?? [];
      const limit = Math.min(Math.max(parseInt(String(req.query.limit || "200"), 10) || 200, 1), 5000);
      const rows = events.slice(-limit).map((e) => sanitizeDiag(lotRow(e)));
      res.json({
        count: events.length, truncated: events.length > limit,
        since: sleeveCache ? new Date(sleeveCache.taxInputs.windowStartMs).toISOString() : null,
        fetchedAt: sleeveCache ? new Date(sleeveCache.at).toISOString() : null,
        pending: !sleeveCache, lastError: sleeveError, rows,
      });
    } catch (e: unknown) { ownerViewError(res, "/api/bot/lots", e); }
  });
  // Alpaca's orders, newest first, every status (the `orders` probe's rows through orderRow's whitelist); one
  // broker read per 30 s however many windows poll
  app.get("/api/bot/order-history", requireOwner, async (req, res) => {
    try {
      const limit = Math.min(Math.max(parseInt(String(req.query.limit || "60"), 10) || 60, 1), 200);
      res.json(await ownerView(`orders:${limit}`, 30_000, async () => {
        const orders = await alpaca(`/v2/orders?status=all&limit=${limit}&direction=desc`);
        const arr = Array.isArray(orders) ? orders : [];
        return sanitizeDiag({ count: arr.length, orders: arr.map(orderRow) });
      }));
    } catch (e: unknown) { ownerViewError(res, "/api/bot/order-history", e); }
  });
  // recomputed from the daily lines, the floor's orders and daily closes: once per 5 min is plenty for a daily report
  app.get("/api/bot/floor-tracking", requireOwner, async (_req, res) => {
    try { res.json(await ownerView("floor", 5 * 60_000, async () => sanitizeDiag({ ...(await floorTrackingBody()) }))); } catch (e: unknown) { ownerViewError(res, "/api/bot/floor-tracking", e); }
  });
  // what each blocking rule prevented (gate_counterfactuals_probe.py over the shadow log; daemon first, python3 -c
  // fallback, like the probe); aggregates only, kept 10 min
  app.get("/api/bot/rule-counterfactuals", requireOwner, async (_req, res) => {
    try {
      res.json(await ownerView("gates", 10 * 60_000, async () => {
        const r = await pythonCall(
          "gate_counterfactuals",
          {},
          `python3 -c "import json; from gate_counterfactuals_probe import gate_counterfactuals_report; print(json.dumps(gate_counterfactuals_report(), default=str))"`,
          { timeout: 60000 },
          45000,
        );
        return sanitizeDiag({
          via: r.via,
          ...(r.success ? r.result : { error: String(r.result?.error || "gate_counterfactuals_probe failed").slice(0, 300) }),
        });
      }));
    } catch (e: unknown) { ownerViewError(res, "/api/bot/rule-counterfactuals", e); }
  });
  app.get("/api/bot/regime-counterfactual", requireOwner, (req, res) => {
    try { res.json(sanitizeDiag({ ...regimeCounterfactualBody(regimeDataDir(process.env), new Date(), req.query.days) })); } catch (e: unknown) { ownerViewError(res, "/api/bot/regime-counterfactual", e); }
  });
  // which option quote feed the account may read (server/optionsEntitlements.ts: status and field-name booleans
  // only). The report makes one GET per vendor endpoint, so the page's copy is kept 6 h.
  app.get("/api/bot/options-feed", requireOwner, async (_req, res) => {
    try {
      res.json(await ownerView("optfeed", 6 * 3600_000, async () => sanitizeDiag(optionsFeedView(await cachedOptionsEntitlements({
        env: process.env, fetch: fetch as unknown as OptionsEntitlementsFetch, tradingBase: ALPACA_BASE, underlying: "SPY",
      }, { fresh: false })))));
    } catch (e: unknown) { ownerViewError(res, "/api/bot/options-feed", e); }
  });

  // ── Data Backup Endpoint (manual trigger or cron) ──────────────────────────
  app.post("/api/bot/backup", requireOwner, async (_req, res) => {
    try {
      const { stdout } = await execPythonSerialized(`python3 -c "
import json, os, shutil, time
try:
    from storage_config import DATA_DIR
except ImportError:
    DATA_DIR = '/tmp'

backup_dir = os.path.join(DATA_DIR, 'backups')
os.makedirs(backup_dir, exist_ok=True)

timestamp = time.strftime('%Y%m%d_%H%M%S')
backup_path = os.path.join(backup_dir, f'backup_{timestamp}')
os.makedirs(backup_path, exist_ok=True)

files_backed = []
for fname in os.listdir(DATA_DIR):
    fpath = os.path.join(DATA_DIR, fname)
    if os.path.isfile(fpath) and (fname.endswith('.json') or fname.endswith('.pkl') or fname.endswith('.db')):
        shutil.copy2(fpath, os.path.join(backup_path, fname))
        files_backed.append(fname)

# Keep only last 5 backups
all_backups = sorted([d for d in os.listdir(backup_dir) if d.startswith('backup_')])
while len(all_backups) > 5:
    old = all_backups.pop(0)
    shutil.rmtree(os.path.join(backup_dir, old), ignore_errors=True)

print(json.dumps({'backed_up': len(files_backed), 'files': files_backed, 'path': backup_path, 'total_backups': min(len(all_backups)+1, 5)}))
"`, { timeout: 30000 });
      const result = JSON.parse(stdout.trim());
      audit("BACKUP", `Data backed up: ${result.backed_up} files to ${result.path}`);
      res.json(result);
    } catch (err: any) {
      res.status(500).json({ error: err?.message });
    }
  });

  // ═════════════════════════════════════════════════════════════════
  // OBSERVABILITY — 2026-04-22
  // Read-only snapshot/health endpoints. Zero trading impact.
  // ═════════════════════════════════════════════════════════════════

  app.get("/api/system/snapshot", requireOwner, async (_req, res) => {
    const snapshot: any = {
      snapshot_version: "1.1",
      generated_at: new Date().toISOString(),
      git_head_expected: "5d2add3 or later",
      server: {
        uptime_seconds: Math.round(process.uptime()),
        node_version: process.version,
        memory_mb: Math.round(process.memoryUsage().rss / 1024 / 1024),
        heap_used_mb: Math.round(process.memoryUsage().heapUsed / 1024 / 1024),
        heap_total_mb: Math.round(process.memoryUsage().heapTotal / 1024 / 1024),
      },
      bot_state: {
        active: state.active,
        kill_switch: state.killSwitch,
        daily_pnl: state.dailyPnL,
        daily_loss_limit: state.dailyLossLimit,
        position_size_multiplier: state.positionSizeMultiplier,
        min_score_threshold: state.minScoreThreshold,
        max_drawdown_pct: state.maxDrawdownPct,
        equity_peak: state.equityPeak,
        consecutive_stop_losses: state.consecutiveStopLosses,
        circuit_breaker_until: state.circuitBreakerUntil,
      },
      daemon: { enabled: DAEMON_ENABLED, alive: false },
      audit_log: {
        total_entries: 0,
        recent_errors: [] as any[],
        recent_backoffs: 0,
        last_scan_success: null as string | null,
        last_scan_failure: null as string | null,
      },
      scan_stats: { success: 0, error: 0, sigkill: 0, last_24h: 0 },
      positions: { count: 0, deployment_pct: 0, by_ticker: {} as any },
      kill_switches: {},
      ml: {},
      config_files: {},
      stress_index: {},
      floor_state: {},
      tier_engine: {},
      probability_engine: {},
    };

    if (DAEMON_ENABLED) {
      try {
        const r = await pythonRpc("health", {});
        if (r.status === "ok") snapshot.daemon = { enabled: true, alive: true, ...r.result };
        else snapshot.daemon = { enabled: true, alive: false, reason: r.error_message };
      } catch (e: any) { snapshot.daemon = { enabled: true, alive: false, reason: e.message }; }
    }

    try {
      const persisted = getPersistedAuditLog(500);
      snapshot.audit_log.total_entries = getAuditLogCount();
      let lastSuccess = null, lastFailure = null;
      let backoffCount = 0;
      const cutoff24h = Date.now() - 86400000;
      let last24h = 0;
      for (const e of persisted) {
        const t = new Date(e.time).getTime();
        if (t > cutoff24h) last24h++;
        if (e.type === "TIER2-ERROR" || e.type === "TIER2-BACKOFF") {
          if (e.type === "TIER2-BACKOFF") backoffCount++;
          if (!lastFailure) lastFailure = e.time;
        }
        if (e.type === "TIER2" && typeof e.message === "string" && e.message.includes("complete")) {
          if (!lastSuccess) lastSuccess = e.time;
        }
      }
      snapshot.audit_log.recent_errors = persisted.filter((e: any) => e.type?.includes("ERROR")).slice(0, 10);
      snapshot.audit_log.recent_backoffs = backoffCount;
      snapshot.audit_log.last_scan_success = lastSuccess;
      snapshot.audit_log.last_scan_failure = lastFailure;
      snapshot.scan_stats.success = persisted.filter((e: any) => e.type === "TIER2" && e.message?.includes("complete")).length;
      snapshot.scan_stats.error = persisted.filter((e: any) => e.type === "TIER2-ERROR").length;
      snapshot.scan_stats.sigkill = persisted.filter((e: any) => e.message?.includes("SIGKILL")).length;
      snapshot.scan_stats.last_24h = last24h;
    } catch (e: any) { snapshot.audit_log.error = e.message; }

    try {
      const positions = await alpaca("/v2/positions");
      if (Array.isArray(positions)) {
        snapshot.positions.count = positions.length;
        let totalValue = 0;
        const byTicker: Record<string, number> = {};
        for (const p of positions) {
          const mv = Math.abs(parseFloat(p.market_value || "0"));
          totalValue += mv;
          byTicker[p.symbol || ""] = (byTicker[p.symbol || ""] || 0) + mv;
        }
        const acct = await alpaca("/v2/account");
        const equity = parseFloat(acct.equity || "0");
        snapshot.positions.deployment_pct = equity > 0 ? Math.round((totalValue / equity) * 10000) / 100 : 0;
        snapshot.positions.by_ticker = byTicker;
        snapshot.positions.equity = equity;
        snapshot.positions.cash = parseFloat(acct.cash || "0");
        snapshot.positions.buying_power = parseFloat(acct.buying_power || "0");
      }
    } catch (e: any) { snapshot.positions.error = e.message; }

    try {
      const mlCall = await pythonCall(
        "snapshot_python_state", {},
        `python3 -c "
import json, os
result = {}
try:
    from ml_model_v2 import FEEDBACK_PATH, MODEL_PATH, MIN_FEEDBACK_VERSION
    result['feedback_path'] = FEEDBACK_PATH
    result['model_path'] = MODEL_PATH
    result['min_feedback_version'] = MIN_FEEDBACK_VERSION
    if os.path.exists(FEEDBACK_PATH):
        with open(FEEDBACK_PATH) as f: fb = json.load(f)
        result['feedback_count'] = len(fb) if isinstance(fb, list) else 0
        # ALPHA AUDIT 2026-05-03 batch 3: distinguish seeded backtest records
        # from live records. Seeded records lack code_version + entry_features
        # so they don't pass ML training filters anyway, but counting them
        # together as 'feedback_count' obscures how much LIVE data exists.
        result['feedback_seeded_count'] = sum(1 for r in fb if r.get('_seed'))
        result['feedback_live_count'] = result['feedback_count'] - result['feedback_seeded_count']
        clean = [r for r in fb if r.get('pnl_pct') is not None and r.get('code_version')]
        result['feedback_clean_count'] = len(clean)
        with_fp = [r for r in fb if r.get('config_fingerprint')]
        result['feedback_with_fingerprint'] = len(with_fp)
    else:
        result['feedback_count'] = 0
        result['feedback_seeded_count'] = 0
        result['feedback_live_count'] = 0
    if os.path.exists(MODEL_PATH):
        import time
        result['model_age_hours'] = round((time.time() - os.path.getmtime(MODEL_PATH)) / 3600, 1)
    else:
        result['model_age_hours'] = None
except Exception as e:
    result['error'] = str(e)[:200]
try:
    from safety_limits_view import safety_limits
    result['kill_switches'] = safety_limits()
except Exception as e:
    result['kill_switches_error'] = str(e)[:200]
try:
    from system_config import BASE_CONFIG, get_adaptive_params
    from macro_data import get_macro_snapshot
    m = get_macro_snapshot()
    result['base_config'] = BASE_CONFIG
    result['current_adaptive_params'] = get_adaptive_params(
        vxx_ratio=float(m.get('vxx_ratio', 1.0)),
        spy_vs_ma50=float(m.get('spy_vs_ma50', 1.0)),
        account_equity=100000,
    )
    result['macro'] = {
        'regime': m.get('regime'),
        'vxx_ratio': m.get('vxx_ratio'),
        'spy_vs_ma50': m.get('spy_vs_ma50'),
        'vix': m.get('vix'),
        'data_quality': m.get('data_quality'),
    }
except Exception as e:
    result['config_error'] = str(e)[:200]
try:
    from stress_index import compute_stress_index
    result['stress_index'] = compute_stress_index()
except Exception as e:
    result['stress_index_error'] = str(e)[:200]
try:
    from probability_engine import compute_all_dimensions
    result['probability_engine'] = compute_all_dimensions()
except Exception as e:
    result['probability_engine_error'] = str(e)[:200]
try:
    from csp_universe import get_universe_snapshot
    result['csp_universe'] = get_universe_snapshot()
except Exception as e:
    result['csp_universe_error'] = str(e)[:200]
try:
    from storage_config import DATA_DIR as _DD
    floor_path = os.path.join(_DD, 'voltrade_floor_state.json')
    if os.path.exists(floor_path):
        with open(floor_path) as f: result['floor_state'] = json.load(f)
except Exception as e:
    result['floor_state_error'] = str(e)[:200]
try:
    from tiered_strategy import TIERS_ENABLED
    result['tiers_enabled'] = TIERS_ENABLED
except Exception as e:
    result['tiers_enabled_error'] = str(e)[:200]
print(json.dumps(result, default=str))
"`,
        { timeout: 20000 }
      );
      if (mlCall.success) {
        snapshot.ml = { status: "ok", ...mlCall.result };
        if (mlCall.result.kill_switches) snapshot.kill_switches = mlCall.result.kill_switches;
        if (mlCall.result.base_config) snapshot.config_files.base_config = mlCall.result.base_config;
        if (mlCall.result.current_adaptive_params) snapshot.config_files.current_adaptive = mlCall.result.current_adaptive_params;
        if (mlCall.result.macro) snapshot.config_files.macro = mlCall.result.macro;
        if (mlCall.result.stress_index) snapshot.stress_index = mlCall.result.stress_index;
        if (mlCall.result.probability_engine) snapshot.probability_engine = mlCall.result.probability_engine;
        if (mlCall.result.floor_state) snapshot.floor_state = mlCall.result.floor_state;
        if (mlCall.result.tiers_enabled) snapshot.tier_engine.tiers_enabled = mlCall.result.tiers_enabled;
      } else {
        snapshot.ml = { status: "failed", error: mlCall.result?.error };
      }
    } catch (e: any) { snapshot.ml = { status: "error", error: e.message }; }

    // TIMING-FILE-DIRECT 2026-04-23: read timing JSON from Node side
    // directly so it works even when the Python subprocess fails.
    try {
      const timingPaths = [
        "/data/voltrade/voltrade_scan_timings.json",
        "/tmp/voltrade_scan_timings.json"
      ];
      for (const tpath of timingPaths) {
        if (fs.existsSync(tpath)) {
          const raw = fs.readFileSync(tpath, "utf8");
          snapshot.last_scan_timings = JSON.parse(raw);
          break;
        }
      }
    } catch (e: any) {
      snapshot.last_scan_timings_error = e.message;
    }

    // DAEMON-TRACE 2026-04-23: read daemon dispatch trace file
    try {
      if (fs.existsSync("/tmp/voltrade_daemon_trace.json")) {
        const raw = fs.readFileSync("/tmp/voltrade_daemon_trace.json", "utf8");
        snapshot.daemon_trace = JSON.parse(raw);
      }
    } catch (e: any) {
      snapshot.daemon_trace_error = e.message;
    }

    const filename = `voltrade_snapshot_${new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19)}.json`;
    res.setHeader("Content-Type", "application/json");
    res.setHeader("Content-Disposition", `attachment; filename="${filename}"`);
    res.json(snapshot);
  });

  app.get("/api/system/health-check", requireOwner, async (_req, res) => {
    const issues: any[] = [];
    const warnings: any[] = [];
    const now = Date.now();
    try {
      const persisted = getPersistedAuditLog(200);
      const recentFailures = persisted.filter((e: any) =>
        e.type === "TIER2-ERROR" || e.type === "TIER2-BACKOFF"
      );
      const recentSuccess = persisted.find((e: any) =>
        e.type === "TIER2" && typeof e.message === "string" && e.message.includes("complete")
      );
      if (recentFailures.length >= 5) issues.push({ severity: "critical", category: "scan_failures", detail: `${recentFailures.length} scan errors/backoffs in recent history` });
      if (!recentSuccess) issues.push({ severity: "critical", category: "no_successful_scans", detail: "No TIER2 scan complete in last 200 audit entries" });
      else {
        const lastSuccessAge = (now - new Date(recentSuccess.time).getTime()) / 60000;
        if (lastSuccessAge > 60) warnings.push({ severity: "warning", category: "stale_scans", detail: `Last successful scan was ${Math.round(lastSuccessAge)} minutes ago` });
      }
      const rssMb = process.memoryUsage().rss / 1024 / 1024;
      if (rssMb > 450) issues.push({ severity: "critical", category: "memory_pressure", detail: `Node RSS at ${Math.round(rssMb)}MB` });
      else if (rssMb > 380) warnings.push({ severity: "warning", category: "memory_pressure", detail: `Node RSS at ${Math.round(rssMb)}MB` });
      if (DAEMON_ENABLED) {
        try {
          const d = await pythonRpc("health", {});
          if (d.status !== "ok") issues.push({ severity: "critical", category: "daemon_down", detail: `Daemon: ${d.error_message}` });
        } catch {
          issues.push({ severity: "critical", category: "daemon_down", detail: "Daemon RPC failed" });
        }
      }
    } catch (e: any) {
      issues.push({ severity: "error", category: "health_check_failed", detail: e.message });
    }
    res.json({
      timestamp: new Date().toISOString(),
      overall: issues.length > 0 ? "critical" : warnings.length > 0 ? "warning" : "healthy",
      issues_count: issues.length,
      warnings_count: warnings.length,
      issues, warnings,
    });
  });

  app.post("/api/system/verify-change", requireOwner, async (req, res) => {
    const expected = req.body?.changes || [];
    if (!Array.isArray(expected)) return res.status(400).json({ error: "Body must be {changes: string[]}" });
    const checks: any = { verified: [], missing: [], checked_at: new Date().toISOString() };
    try {
      const files = [
        "./bot_engine.py", "./options_scanner.py", "./ml_model_v2.py",
        "./server/bot.ts", "./tiered_strategy.py", "./risk_kill_switch.py",
        "./position_sizing.py", "./macro_data.py", "./system_config.py",
        "./alt_data.py", "./options_execution.py", "./stress_index.py",
        "./probability_engine.py",
      ];
      let haystack = "";
      for (const f of files) {
        try { haystack += fs.readFileSync(f, "utf8") + "\n"; } catch {}
      }
      for (const exp of expected) {
        if (typeof exp === "string" && haystack.includes(exp)) checks.verified.push(exp);
        else checks.missing.push(exp);
      }
    } catch (e: any) { checks.error = e.message; }
    res.json(checks);
  });

  // Bot status
  app.get("/api/bot/status", requireOwner, (_req, res) => {
    res.json({
      active: state.active,
      killSwitch: state.killSwitch,
      dailyLossLimit: state.dailyLossLimit,
      auditLogCount: getAuditLogCount(),
      mode: "paper",
      equityPeak: state.equityPeak,
      maxDrawdownPct: state.maxDrawdownPct,
      // the Node admission threshold a scanner trade must clear (audit "SKIP:
      // score < threshold"); the Bot page's Watch panel draws it (2026-10-21)
      minScoreThreshold: state.minScoreThreshold,
      // Paper-account drawdown-kill auto-resume (server/killSwitchAutoResume.ts)
      autoResume: autoResumeStatus,
      unreadNotifications: notifications.filter(n => !n.read).length,
      // Circuit breaker status
      circuitBreakerActive: state.circuitBreakerUntil > Date.now(),
      circuitBreakerUntil: state.circuitBreakerUntil > 0 ? new Date(state.circuitBreakerUntil).toISOString() : null,
      consecutiveStopLosses: state.consecutiveStopLosses,
      // Pro-level security controls from system_config.py
      maxPositionPct: 8,      // MAX_POSITION_PCT 0.08 — hard cap per position
      maxExposurePct: 95,     // MAX_TOTAL_EXPOSURE 0.95 — max portfolio invested (regime engine controls actual)
      // 2026-10-27 (audit D7/N21): was a hardcoded 5 from system_config's
      // DAILY_LOSS_LIMIT_PCT, a key nothing reads. The halts that actually
      // fire are Node DAILY_LOSS_LIMIT (-3%) and risk_kill_switch -0.03.
      dailyLossLimitPct: Math.abs(DAILY_LOSS_LIMIT),
      // ENTRY SHADOW MODE (2026-10-28, server/entryShadow.ts): which sleeves'
      // entries are logged instead of ordered + today's (ET) would-be entries
      // from the in-memory day book, newest first (SHADOW_ROWS_CAP), so the
      // Bot page can say why no new trades appear.
      entry_shadow: entryShadowStatus(process.env),
      shadow_entries_today: shadowEntryBook.today(),
    });
  });

  // The ONE activation path — the owner /api/bot/start route and the
  // paper-account kill auto-resume both go through it, so the auto-resume can
  // never skip a start precondition the owner path enforces. `source` only
  // labels the audit line ("" = the owner route, whose text is unchanged).
  // An explicit owner STOP is respected: auto-resume clears its own latch but
  // never re-activates a bot the owner stopped (ownerStopped is in-memory,
  // like state.active itself — a deploy boots active by design).
  let ownerStopped = false;
  // HALT SCOPE (2026-10-27, audit N15 — server/haltScope.ts): the one place
  // bot.ts reads its halt flags for a gating decision. A halt (kill latch,
  // circuit breaker, weekly-loss pause) blocks ENTRIES only; protective exits
  // keep running; only an explicit owner stop turns exits off.
  function currentHaltState(): HaltState {
    return haltStateFrom({
      ownerStopped,
      active: state.active,
      killSwitch: state.killSwitch,
      circuitBreakerUntil: state.circuitBreakerUntil,
      nowMs: Date.now(),
    });
  }
  function startBotActivity(source: string): { ok: true } | { ok: false; error: string } {
    if (state.killSwitch) return { ok: false, error: "Kill switch is ON. Disable it first." };
    if (source && ownerStopped) return { ok: false, error: "Bot was stopped by the owner (/api/bot/stop) — not re-activated automatically." };
    state.active = true;
    audit("START", source ? `Bot activated (${source})` : "Bot activated");
    notify("system", "Bot activated — scanning for opportunities");
    // Start real-time streaming feed
    setTimeout(() => startStreaming(), 2000);
    return { ok: true };
  }

  // Start bot
  app.post("/api/bot/start", requireOwner, (_req, res) => {
    const started = startBotActivity("");
    if (!started.ok) return res.status(400).json({ error: started.error });
    ownerStopped = false;
    res.json({ ok: true, active: true });
  });

  // Stop bot
  app.post("/api/bot/stop", requireOwner, (_req, res) => {
    ownerStopped = true;
    state.active = false;
    stopStreaming();
    audit("STOP", "Bot deactivated");
    notify("system", "Bot paused");
    res.json({ ok: true, active: false });
  });

  // Kill switch. SCOPE (rule call decided 2026-11-06, shared/haltWords.ts):
  // the owner toggle sets the same latch as the drawdown kill — new entries
  // are blocked, protective exits keep running and the floor may only reduce
  // (haltScope.ts; human decision 2026-11-05). /api/bot/stop is the full freeze.
  app.post("/api/bot/kill", requireOwner, async (_req, res) => {
    state.killSwitch = !state.killSwitch;
    saveKillSwitch(state.killSwitch ? "owner toggle ON" : "owner toggle OFF");
    if (state.killSwitch) {
      sendEmailAlert("Kill Switch Activated", KILL_ON_EMAIL);
      state.active = false;
      audit("KILL SWITCH ON", KILL_ON_AUDIT);
      notify("alert", KILL_ON_NOTIFY);
      try { await alpaca("/v2/orders", { method: "DELETE" }); } catch (err: any) { console.error("[bot]", err?.message || err); }
    } else {
      audit("KILL SWITCH OFF", "Trading can resume.");
      notify("system", "Kill switch deactivated — trading can resume");
    }
    res.json({ ok: true, killSwitch: state.killSwitch });
  });

  // Reset circuit breaker
  app.post("/api/bot/circuit-breaker/reset", requireOwner, async (_req, res) => {
    state.circuitBreakerUntil = 0;
    state.consecutiveStopLosses = 0;
    audit("CIRCUIT-BREAKER-RESET", "Manual reset by owner");
    notify("system", "Circuit breaker manually reset");
    res.json({ ok: true, circuitBreakerUntil: 0, consecutiveStopLosses: 0 });
  });

  // Audit log
  // OOM fix: always read from SQLite instead of in-memory array
  app.get("/api/bot/audit", requireOwner, (_req, res) => {
    const persisted = getPersistedAuditLog(100);
    res.json(persisted.map((e: any) => ({ time: e.time, action: e.type, type: e.type, detail: e.message, message: e.message })));
  });

  // Daily-bar fetch over an explicit [start, end] date range (distinct
  // from the /api/bars route above, which only serves the latest `limit`
  // bars) — needed by the "fdic_gate2" diag probe below to pull several
  // years of KRE history for the event study. Same host/feed/adjustment
  // choice as /api/bars (data.alpaca.markets, feed=iex — bars reject
  // delayed_sip, see that route's own 2026-07-20/27 comment).
  // `adjustment` "all" adds dividends (total return). The SPY benchmark passes
  // "split" since 2026-11-05 (SPY_BENCH_ADJUSTMENT): price return, like the
  // paper account, which is credited no dividends.
  async function fetchDailyBarsRange(symbol: string, startISO: string, endISO: string, adjustment: "split" | "all" = "split"): Promise<Gate2Bar[]> {
    const url = `https://data.alpaca.markets/v2/stocks/${symbol}/bars?timeframe=1Day&start=${startISO}&end=${endISO}&limit=10000&adjustment=${adjustment}&feed=iex`;
    const r = await fetch(url, {
      headers: { "APCA-API-KEY-ID": ALPACA_KEY, "APCA-API-SECRET-KEY": ALPACA_SECRET },
      signal: AbortSignal.timeout(30000) as any,
    });
    if (!r.ok) throw new Error(`alpaca bars ${symbol} -> ${r.status}: ${await r.text().catch(() => "")}`);
    const data = await r.json();
    return (data.bars || []).map((b: { t: string; c: number }) => ({ date: String(b.t).slice(0, 10), close: b.c }));
  }

  // ── FLOOR TRACKING ([RULE-REVIEW] measurement, 2026-11-12; server/floorTracking.ts) ──
  // The volatility-managed floor's watch list as one report: its realized
  // return against target exposure x SPY (per session and over the rolling 20
  // sessions), the pre-registered rollback trigger, turnover. READ ONLY and
  // nothing stored: system_config's FLOOR_* values (one short Python read), the
  // stored daily lines, the positions, the floor tickers' orders (a GET) and
  // daily closes. One body for the `floor_tracking` diag probe and for the
  // FLOOR-TRACKING audit row written after each daily line.
  const FLOOR_TRACKING_CFG_CMD = `python3 -c "import json,system_config as s;print(json.dumps({k:v for k,v in s.BASE_CONFIG.items() if k.startswith('FLOOR_')},default=str))"`;

  // Every order in `symbols` sent after `afterIso`, oldest first, every status; pages of 500, at most 10.
  async function floorTrackingOrders(symbols: readonly string[], afterIso: string): Promise<unknown[]> {
    const out: unknown[] = [];
    let after = afterIso;
    for (let page = 0; page < 10; page++) {
      const batch: unknown = await alpaca(`/v2/orders?status=all&symbols=${encodeURIComponent(symbols.join(","))}&after=${encodeURIComponent(after)}&limit=500&direction=asc`);
      if (!Array.isArray(batch)) throw new Error("an orders page was not a list");
      out.push(...batch);
      if (batch.length < 500) return out;
      const tail: unknown = batch[batch.length - 1];
      const next = tail && typeof tail === "object" ? String((tail as { submitted_at?: unknown }).submitted_at ?? "") : "";
      if (!next || next === after) throw new Error("orders paging stalled");
      after = next;
    }
    throw new Error("more than 5000 floor orders in the window");
  }

  async function floorTrackingBody(): Promise<FloorTrackingReport> {
    const why = (e: unknown) => String(e instanceof Error ? e.message : e).slice(0, 160);
    const errors: FloorTrackingInputs["errors"] = {};
    let cfg: FloorTrackingConfig | null = null;
    try {
      const { stdout } = await execPythonSerialized(FLOOR_TRACKING_CFG_CMD, { timeout: 10000 });
      const parsed = parseFloorTrackingConfig(JSON.parse(String(stdout).trim().split("\n").pop() || "{}"));
      cfg = parsed.cfg;
      if (parsed.error) errors.config = parsed.error;
    } catch (e: unknown) { errors.config = why(e); }
    const stored = readDailyLines(dailyLineDir(process.env));
    if (stored.error) errors.lines = stored.error;
    const inputs: FloorTrackingInputs = {
      nowMs: Date.now(), cfg, lines: stored.lines, bars: { base: null, levered: null, cash: null }, positions: null, orders: null,
      ordersFromMs: null, calendar: { holidays: marketHolidays(), halfDays: marketHalfDays() }, errors,
    };
    // the broker is read only when there is a volatility-managed floor and a stored line to measure
    if (!cfg || cfg.mode !== FLOOR_TRACKING_MODE || stored.error || !stored.lines.length) return floorTracking(inputs);
    const fromMs = Date.parse(`${stored.lines[0].day}T00:00:00Z`) - FLOOR_TRACKING_ORDERS_LOOKBACK_DAYS * 86_400_000;
    const fromDay = new Date(fromMs).toISOString().slice(0, 10);
    // SPY comes from the benchmark's own price-only series (one fetch, one cache, asked for over the benchmark's own
    // range so the two readers never refetch each other's window); any other ticker is read the same way
    const curveOldest = equityCurve.length ? equityCurve[equityCurve.length - 1].date : fromDay;
    const closesOf = async (ticker: string): Promise<FloorTrackingBars> => {
      if (ticker === "SPY") {
        const spy = await spyBenchBars(curveOldest < fromDay ? curveOldest : fromDay);
        return { bars: spy.bars, read_at_ms: spy.at };
      }
      const readAtMs = Date.now();
      return { bars: await fetchDailyBarsRange(ticker, fromDay, new Date().toISOString()), read_at_ms: readAtMs };
    };
    const tickers = [cfg.base, cfg.levered, ...(cfg.cash ? [cfg.cash] : [])];
    const [positions, orders, base, levered, cash] = await Promise.allSettled([
      alpaca("/v2/positions"), floorTrackingOrders(tickers, new Date(fromMs).toISOString()),
      closesOf(cfg.base), closesOf(cfg.levered), cfg.cash ? closesOf(cfg.cash) : Promise.resolve(null),
    ]);
    if (positions.status === "fulfilled") inputs.positions = parsePositionsLite(positions.value);
    else errors.positions = why(positions.reason);
    if (orders.status === "fulfilled") { inputs.orders = orders.value; inputs.ordersFromMs = fromMs; } else errors.orders = why(orders.reason);
    if (base.status === "fulfilled") inputs.bars.base = base.value; else errors.base_bars = why(base.reason);
    if (levered.status === "fulfilled") inputs.bars.levered = levered.value; else errors.levered_bars = why(levered.reason);
    if (cash.status === "fulfilled") inputs.bars.cash = cash.value; else errors.cash_bars = why(cash.reason);
    return floorTracking(inputs);
  }

  // The report's one line, in the audit log, once per daily line (checkDailyLine calls this after the line's own row).
  // Nothing when the floor is not the volatility-managed one; a read that failed is logged as such, never skipped.
  async function auditFloorTracking(): Promise<void> {
    try {
      const report = await floorTrackingBody();
      if (report.status !== "not_applicable") audit("FLOOR-TRACKING", report.message);
    } catch (e: unknown) {
      audit("FLOOR-TRACKING", `floor tracking unavailable: ${String(e instanceof Error ? e.message : e).slice(0, 300)}`);
    }
  }

  // ── Token-gated READ-ONLY diagnostics (wishlist option (d), human-
  // approved 2026-07-04). HARD WHITELIST: audit tail, ml status, daemon
  // health, positions SUMMARY (counts/exposure — never symbols). Closed
  // by default (no/short DIAG_TOKEN ⇒ 404); auth.ts untouched; every
  // response passes sanitizeDiag. Sessions send x-diag-token. ──
  app.get("/api/diag/:probe", async (req, res) => {
    if (!diagEnabled(process.env)) return res.status(404).json({ error: "not enabled" });
    const provided = String(req.headers["x-diag-token"] || req.query.token || "");
    if (!checkDiagToken(process.env, provided)) return res.status(401).json({ error: "unauthorized" });
    try {
      switch (req.params.probe) {
        case "audit": {
          // REPAIR 2026-07-06 (liveness): optional ?type= and ?limit= so
          // restart/incident PATTERNS are readable from outside — the fixed
          // 50-entry tail spans ~5 minutes of a chatty log and hid today's
          // recurring SIGTERM cycle. Same whitelist surface, same sanitize;
          // limit capped so the probe itself can't become a heap problem.
          // [RULE-REVIEW] 2026-10-27: optional ?since= (ISO date or
          // date-time, UTC) now that the log keeps 30 days; an invalid
          // value is a 400, not a silently unfiltered answer.
          const limit = Math.min(Math.max(parseInt(String(req.query.limit || "50"), 10) || 50, 1), 500);
          const typeFilter = String(req.query.type || "").trim();
          const sinceRaw = String(req.query.since || "").trim();
          const since = parseAuditSince(req.query.since);
          if (sinceRaw && !since) return res.status(400).json({ error: "since must be an ISO date or date-time" });
          // 2026-11-24 ((af2)): `total` is the count of ALL rows matching
          // the filters. `entries` never holds more than 200 (sanitizeDiag
          // cuts every array) whatever `limit` says, so without it a reader
          // counting rows cannot know the answer was cut. Optional ?prefix=
          // matches the start of the message exactly, so "scans started
          // since X" is one number instead of a page of rows.
          const prefix = parseAuditPrefix(req.query.prefix);
          if (req.query.prefix !== undefined && req.query.prefix !== "" && !prefix) {
            return res.status(400).json({ error: `prefix must be 1-${AUDIT_PREFIX_MAX} characters` });
          }
          const filter = { type: typeFilter || null, since, prefix };
          let entries: AuditRow[];
          let total: number | null;
          try {
            entries = queryAuditLog(db, { limit, ...filter });
          } catch { entries = []; }
          try { total = countAuditLog(db, filter); } catch { total = null; }
          return res.json(sanitizeDiag({
            probe: "audit",
            total,
            entries: entries.map((e: any) => ({ time: e.time, type: e.type, message: e.message })),
          }));
        }
        case "ml": {
          const { stdout } = await execPythonSerialized(
            `python3 -c "
import json, os, time
try:
    from storage_config import ML_MODEL_PATH, TRADE_FEEDBACK_PATH
except ImportError:
    ML_MODEL_PATH = '/tmp/voltrade_ml_model.pkl'; TRADE_FEEDBACK_PATH = '/tmp/voltrade_trade_feedback.json'
from ml_model_v2 import fills_slippage_stats, options_outcome_breakdown
from diagnostics import check_model_health
s = {'model_exists': os.path.exists(ML_MODEL_PATH)}
if s['model_exists']: s['model_age_hours'] = round((time.time() - os.path.getmtime(ML_MODEL_PATH)) / 3600, 1)
try:
    with open(TRADE_FEEDBACK_PATH) as f: _feedback = json.load(f)
except Exception:
    _feedback = []
s['feedback_count'] = len(_feedback)
s['fills_count'] = fills_slippage_stats(_feedback)['count']
# REPAIR 2026-07-06 (KNOWN BROKEN #3/#4 verification): feedback_count and
# fills_count above are computed over the RAW file (seeded backtest records
# + live records mixed) — cannot tell from them alone whether live trades
# are actually completing and recording fills. check_model_health() already
# does the exact seeded/corrupt filtering the dashboard perf endpoint uses
# (server/bot.ts ALPHA-AUDIT-2026-05-03 batch 3) — reuse it instead of
# re-deriving the filter here.
s['feedback_seeded_count'] = sum(1 for r in _feedback if isinstance(r, dict) and r.get('_seed'))
s['feedback_live_count'] = s['feedback_count'] - s['feedback_seeded_count']
_health = check_model_health()
s['retrain_needed'] = _health.get('retrain_needed', False)
s['retrain_overdue'] = _health.get('retrain_overdue', False)
s['live_performance'] = _health.get('performance', {})
# REPAIR 2026-07-06 pt.2: first live query (fills_count=0, feedback_live_count=500,
# live_performance.total_trades=0) is only possible if every live record has BOTH
# pnl_pct=None (excluded from total_trades) AND no expected_price/slippage_pct
# (excluded from fills_count) — track_fill() sets both of those on ENTRY creation
# unconditionally, so a normal entry record could not produce this combination.
# The one record shape that matches is track_fill()'s "orphan_exit" fallback
# (exit fill found no matching open entry -> logged with pnl_pct=None and no
# expected_price field at all). Breaking down by outcome (aggregate counts only,
# no ticker/price data) tells us directly whether that's what's happening instead
# of inferring it from two absences.
_outcomes = {}
for _r in _feedback:
    if not isinstance(_r, dict) or _r.get('_seed'):
        continue
    _k = _r.get('outcome') if _r.get('outcome') is not None else 'open'
    _outcomes[_k] = _outcomes.get(_k, 0) + 1
s['live_outcome_breakdown'] = _outcomes
# ADDED 2026-09-01 (KNOWN BROKEN #12(c) NEXT step (1)): SUBSET of the
# breakdown above, restricted to records attributable to the standalone
# single-leg options exit path via exit_reason (never ticker — the hard
# whitelist above still holds). See ml_model_v2.options_outcome_breakdown's
# own docstring for why exit_reason is a safe, already-recorded proxy.
s['live_options_outcome_breakdown'] = options_outcome_breakdown(_feedback)
# REPAIR 2026-07-06 pt.3: the pt.2 breakdown REFUTED the orphan_exit theory
# (500 live records, all bucketed 'open', zero orphan_exit) — but 'open' only
# says outcome-is-missing; it cannot say WHICH writer created the records.
# Four candidate writers each contradict one observed field: track_fill entry
# always stamps expected_price (fills_count would be >0); the seeder always
# stamps _seed; trackClosedTrades' feedback block filters pnlPct!==0/null
# before writing (total_trades would be >0); legacy ml_model.track_fill writes
# a different file. Shape aggregates (field-NAME signatures + code_version /
# session distributions + record time range — never tickers or prices) name
# the writer directly instead of a fifth round of inference-from-absences.
_sigs, _cvs, _sess = {}, {}, {}
_tmin = _tmax = None
_has_feat = _pnl_null = _pnl_zero = 0
for _r in _feedback:
    if not isinstance(_r, dict) or _r.get('_seed'):
        continue
    _sig = ','.join(sorted(_r.keys()))
    _sigs[_sig] = _sigs.get(_sig, 0) + 1
    _cv = str(_r.get('code_version'))
    _cvs[_cv] = _cvs.get(_cv, 0) + 1
    _sn = str(_r.get('session'))
    _sess[_sn] = _sess.get(_sn, 0) + 1
    if _r.get('entry_features'): _has_feat += 1
    if _r.get('pnl_pct') is None: _pnl_null += 1
    elif _r.get('pnl_pct') == 0: _pnl_zero += 1
    _t = str(_r.get('time_filled') or _r.get('timestamp') or '')[:10]
    if _t:
        _tmin = _t if _tmin is None or _t < _tmin else _tmin
        _tmax = _t if _tmax is None or _t > _tmax else _tmax
s['live_key_signatures'] = dict(sorted(_sigs.items(), key=lambda kv: -kv[1])[:5])
s['live_code_versions'] = _cvs
s['live_sessions'] = _sess
s['live_entry_features_count'] = _has_feat
s['live_pnl_null_count'] = _pnl_null
s['live_pnl_zero_count'] = _pnl_zero
s['live_record_date_range'] = [_tmin, _tmax]
print(json.dumps(s))
"`, { timeout: 15000 });
          return res.json(sanitizeDiag({ probe: "ml", ...JSON.parse(stdout.toString().trim() || "{}") }));
        }
        case "daemon": {
          if (!DAEMON_ENABLED) return res.json({ probe: "daemon", alive: false, reason: "disabled via env" });
          // 2026-11-18 (KNOWN BROKEN #55): ?census=1 asks the daemon which
          // names hold its Python objects (memory_census.py); &root=module.attr
          // descends one level. Names, types and counts only. The daemon
          // refuses it during a scan unless &force=1. Daemon only: a
          // subprocess would measure its own empty memory.
          if (String(req.query.census || "") === "1") {
            const args = daemonCensusArgs(req.query.root, req.query.force);
            if (!args) return res.status(400).json({ probe: "daemon", error: "root must be a dotted name" });
            try {
              const r = await pythonRpc("memory_census", args, 30000);
              return res.json(sanitizeDiag({ probe: "daemon", census: r.status === "ok" ? r.result : { error: String(r.error_message || "census failed").slice(0, 300) } }));
            } catch (e) {
              return res.json({ probe: "daemon", census: { error: sanitizeDiag(String((e as Error)?.message || e)) } });
            }
          }
          try {
            const r = await pythonRpc("health", {});
            return res.json(sanitizeDiag({ probe: "daemon", alive: r.status === "ok", ...(r.status === "ok" ? r.result : { reason: r.error_message }) }));
          } catch (e: any) {
            return res.json({ probe: "daemon", alive: false, reason: sanitizeDiag(String(e?.message || e)) });
          }
        }
        case "positions": {
          const positions = await alpaca("/v2/positions");
          return res.json(sanitizeDiag({ probe: "positions", ...positionsSummary(Array.isArray(positions) ? positions : []) }));
        }
        case "positions-detail": {
          // Whitelist widened 2026-07-07 (human-directed) — see diag.ts.
          const positions = await alpaca("/v2/positions");
          const arr = Array.isArray(positions) ? positions : [];
          return res.json(sanitizeDiag({
            probe: "positions-detail",
            ...positionsSummary(arr),
            positions: arr.map(positionRow),
          }));
        }
        case "book": {
          // ADDED 2026-11-02 (human-directed — see diag.ts): the SAME body
          // the owner's /api/bot/positions serves (positionsBody), so a
          // session reads the live Book — rows, the engine's exit levels,
          // each option's recorded strategy — with the diag token.
          return res.json(sanitizeDiag({ probe: "book", positions: await positionsBody() }));
        }
        case "lots": {
          // ADDED 2026-11-02 (human-directed — see diag.ts): the sleeve
          // ledger's closed-lot walk — exactly the RealizedEvent list the
          // sleeves / edge bodies are computed from, read from the same
          // cache sleevesBody() refreshes (never a second fetch). Rows are
          // sanitized one by one with an explicit `truncated` flag (the
          // archive-probe convention) instead of the blanket 200-item cap;
          // ?limit keeps the NEWEST rows, default and max 5000.
          await sleevesBody();
          const events = sleeveCache?.taxInputs.events ?? [];
          const limit = Math.min(Math.max(parseInt(String(req.query.limit || "5000"), 10) || 5000, 1), 5000);
          const rows = events.slice(-limit).map((e) => sanitizeDiag(lotRow(e)));
          return res.json({
            probe: "lots", count: events.length, truncated: events.length > limit,
            since: sleeveCache ? new Date(sleeveCache.taxInputs.windowStartMs).toISOString() : null,
            fetchedAt: sleeveCache ? new Date(sleeveCache.at).toISOString() : null,
            pending: !sleeveCache, lastError: sleeveError, rows,
          });
        }
        case "attribution": {
          // ADDED 2026-11-06 (see diag.ts): loss attribution — the SAME body as
          // the owner's /api/bot/attribution (one cache for both).
          return res.json(sanitizeDiag({ probe: "attribution", ...(await attributionBody(req.query.days)) }));
        }
        case "decisions": {
          // ADDED 2026-11-06 (see diag.ts): the decision journal — the SAME
          // rows as the owner's /api/bot/decisions, sanitized one by one,
          // ?limit capped at 200 (the sanitizer's array cap).
          const q = decisionsQuery(req.query as Record<string, unknown>);
          const rows = readDecisions(decisionsDir(), { ...q, limit: Math.min(q.limit ?? 50, 200) });
          return res.json({ probe: "decisions", count: rows.length, ticker: q.ticker, rows: rows.map((r) => sanitizeDiag(r)) });
        }
        case "option_bars": {
          // ADDED 2026-11-02 (human-directed — see diag.ts): bounded
          // passthrough of Alpaca's historical daily OPTION bars (market
          // data only; keys in headers; no account, order or position
          // field reachable from here) for the contracts a session studies.
          const q = optionBarsQuery(req.query as Record<string, unknown>);
          if (!q.ok) return res.status(400).json({ error: q.error });
          const headers = { "APCA-API-KEY-ID": ALPACA_KEY, "APCA-API-SECRET-KEY": ALPACA_SECRET };
          const bars: Record<string, Array<Record<string, unknown>>> = {};
          let token: string | undefined; let pages = 0; let truncated = false;
          for (;;) {
            const r = await fetch(optionBarsUrl(q.symbols, q.start, q.end, token), { headers });
            const raw: unknown = await r.json().catch(() => ({}));
            const data: Record<string, unknown> = raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
            if (!r.ok) return res.status(502).json({ error: `Alpaca option bars ${r.status}: ${typeof data.message === "string" ? data.message : "error"}` });
            const page: Record<string, unknown> = data.bars && typeof data.bars === "object" ? (data.bars as Record<string, unknown>) : {};
            for (const [sym, list] of Object.entries(page)) {
              (bars[sym] ??= []).push(...(Array.isArray(list) ? list : []).map((b: unknown) => {
                const bb: Record<string, unknown> = b && typeof b === "object" ? (b as Record<string, unknown>) : {};
                return sanitizeDiag({ t: String(bb.t ?? ""), o: Number(bb.o), h: Number(bb.h), l: Number(bb.l), c: Number(bb.c), v: Number(bb.v) });
              }));
            }
            token = typeof data.next_page_token === "string" && data.next_page_token ? data.next_page_token : undefined;
            if (!token) break;
            if (++pages >= OPTION_BARS_MAX_PAGES) { truncated = true; break; }
          }
          return res.json({ probe: "option_bars", symbols: q.symbols, start: q.start, end: q.end, truncated, bars });
        }
        case "benchmark": {
          // ADDED 2026-10-20: the account vs buy-and-hold SPY
          // (server/spyBenchmark.ts) — the SAME body the owner's
          // /api/bot/benchmark serves, so a session reads the GOAL's own
          // yardstick itself. Carries no symbol but SPY.
          return res.json(sanitizeDiag({ probe: "benchmark", ...(await benchmarkBody()) }));
        }
        case "daily_line": {
          // ADDED 2026-11-05 (human-directed daily line — server/dailyLine.ts):
          // the stored lines, newest first (?days=1..60, default 10), and the
          // job's last attempt. Read-only: one JSON file on the volume, no
          // broker call. Account values and option symbols (the 2026-07-07
          // widening authorizes symbols); no keys. 2026-11-06: the SAME body
          // as the owner's /api/bot/daily-line (dailyLineBodyNow), plus
          // today's schedule and the file's read error.
          return res.json(sanitizeDiag({ probe: "daily_line", ...dailyLineBodyNow(req.query.days) }));
        }
        case "regime": {
          // ADDED 2026-10-28 (regime engine program, step 3): the regime
          // engine's daily report — the SAME body as the owner's
          // /api/bot/regime (server/regimeReport.ts). Index-level only.
          return res.json(sanitizeDiag({ probe: "regime", ...regimeBody() }));
        }
        case "flows": {
          // ADDED 2026-11-06 (institutional flow model): the SAME body as the
          // owner's /api/bot/flows (server/flowsReport.ts). Index and sector
          // ETF readings only; no account values.
          return res.json(sanitizeDiag({ probe: "flows", ...flowsBody(readFlows(regimeDataDir(process.env)), new Date()) }));
        }
        case "regime_counterfactual": {
          // ADDED 2026-10-28 (regime engine live flip, human directive): per
          // day per kind aggregates of the legacy-vs-engine counterfactual
          // log (server/regimeCounterfactual.ts). Read-only; no tickers.
          return res.json(sanitizeDiag({ probe: "regime_counterfactual", ...regimeCounterfactualBody(regimeDataDir(process.env), new Date(), req.query.days) }));
        }
        case "tax": {
          // ADDED 2026-11-06 (refocus spec §6): the tax filter's decisions —
          // the SAME body as the owner's /api/bot/tax (server/taxAware.ts).
          return res.json(sanitizeDiag({ probe: "tax", ...(await taxRouteBody(req.query.limit)) }));
        }
        case "sleeves": {
          // ADDED 2026-10-20: P&L by sleeve (server/sleeveLedger.ts), the
          // SAME body as the owner's /api/bot/sleeves. Per-sleeve aggregates
          // plus the options sleeve by underlying ROOT (symbols are what
          // the 2026-07-07 widening authorizes), the non-trade cash ledger
          // by type / month and the equity reconciliation; no per-fill or
          // per-activity rows.
          return res.json(sanitizeDiag({ probe: "sleeves", ...(await sleevesBody()) }));
        }
        case "floor_tracking": {
          // ADDED 2026-11-12 ([RULE-REVIEW] measurement — see diag.ts and
          // server/floorTracking.ts): the volatility-managed floor's watch
          // list. Per session and over the rolling 20 sessions, its realized
          // return against target exposure x SPY; the pre-registered rollback
          // trigger, evaluated; orders and dollars traded. Recomputed on every
          // call from the stored daily lines, the floor tickers' orders, the
          // positions and daily closes; reads only, nothing stored. The same
          // body the FLOOR-TRACKING audit row summarizes. No query parameters.
          return res.json(sanitizeDiag({ probe: "floor_tracking", ...(await floorTrackingBody()) }));
        }
        case "account": {
          // ADDED 2026-09-10 (KNOWN BROKEN #42 support) — see diag.ts's
          // DIAG_PROBES comment for the full incident context. Reuses the
          // SAME validated-read guard the live DRAWDOWN-KILL switch acts
          // on (drawdownGuard.ts's evaluateDrawdown) so this probe's
          // drawdownPct/equityPeak fields can never silently disagree with
          // what actually triggers/would trigger the kill.
          const acct = await alpaca("/v2/account");
          const dd = evaluateDrawdown(acct?.equity, state.equityPeak, state.maxDrawdownPct);
          return res.json(sanitizeDiag({
            probe: "account",
            ...accountRow(acct),
            equityPeak: state.equityPeak,
            drawdownPct: dd.valid ? dd.drawdownPct : null,
            killSwitch: state.killSwitch,
          }));
        }
        case "equity_curve": {
          // ADDED 2026-09-10 (KNOWN BROKEN #42 support) — see diag.ts's
          // DIAG_PROBES comment. Read-only passthrough of the in-memory
          // equityCurve array (one {date, value, pnl} row/day, oldest-day
          // pruned past EQUITY_CURVE_MAX_ROWS entries — see recordDailyEquity()). Distinguishes
          // a gradual realized-loss trend from a single-read anomaly.
          const days = Math.min(Math.max(parseInt(String(req.query.days || "30"), 10) || 30, 1), 365);
          return res.json(sanitizeDiag({
            probe: "equity_curve",
            count: Math.min(equityCurve.length, days),
            days: equityCurve.slice(0, days),
          }));
        }
        case "reconstruct_pnl": {
          // ADDED 2026-09-22 (scheduled-routine session): unblocks KNOWN
          // BROKEN #42's own queued NEXT step (2) — "a /api/diag/
          // reconstruct_pnl live probe (auto-pulling current positions +
          // date ...) would remove the manual position-JSON step" the
          // 2026-09-10 incident needed scripts/reconstruct_position_pnl.py
          // (a local CLI script, human pastes a positions JSON by hand) to
          // answer. Pulls the account's CURRENT positions live (same
          // /v2/positions read "positions-detail" already exposes) and
          // reconstructs the requested day's equity-leg P&L from published
          // Alpaca daily closes — the SAME fetchDailyBarsRange helper
          // fdic_gate2 already uses, entirely independent of the account's
          // own equity/last_equity bookkeeping (the exact cross-check that
          // settled the 2026-09-09 incident). DELIBERATELY TYPESCRIPT, NOT
          // A scripts/*.py PROBE: this session's own KNOWN BROKEN #44
          // finding is that any diag probe invoking a scripts/*.py module
          // 500s in production (scripts/ is never COPYed into the
          // Dockerfile's production stage, fix pending human approval on a
          // FROZEN PATH) — reconstructPnl.ts ports the CLI script's logic
          // to Node instead of adding a fifth probe that would hit the same
          // trap. Option legs are detected and excluded (no free historical
          // options-quote source exists — research/wishlist.md), stated
          // honestly in the response, not hidden — same scope limitation
          // the original script already carried. `date` = required
          // YYYY-MM-DD trading day; optional `reported_pnl` for the
          // side-by-side gap readout the incident actually needed.
          const date = String(req.query.date || "").trim();
          if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) {
            return res.status(400).json({ error: "invalid date (expected YYYY-MM-DD)" });
          }
          let reportedPnl: number | null = null;
          if (req.query.reported_pnl !== undefined) {
            const n = parseFloat(String(req.query.reported_pnl));
            if (!Number.isFinite(n)) return res.status(400).json({ error: "invalid reported_pnl (expected a number)" });
            reportedPnl = n;
          }
          const positionsRaw = await alpaca("/v2/positions");
          const arr = Array.isArray(positionsRaw) ? positionsRaw : [];
          const start = new Date(date + "T00:00:00Z");
          start.setUTCDate(start.getUTCDate() - 15); // matches the Python script's own days_lookback=15
          const startISO = start.toISOString().slice(0, 10);
          const end = new Date(date + "T00:00:00Z");
          end.setUTCDate(end.getUTCDate() + 1); // inclusive of `date` regardless of Alpaca's end-exclusivity
          const endISO = end.toISOString().slice(0, 10);

          const inputs: ReconPositionInput[] = [];
          for (const p of arr) {
            const symbol = String(p?.symbol || "");
            const qty = parseFloat(p?.qty) || 0;
            const assetClass = String(p?.asset_class || "");
            if (isOptionPosition(symbol, assetClass)) {
              inputs.push({ symbol, qty, assetClass, bars: null }); // never fetched — no options bar source exists
              continue;
            }
            try {
              const bars = await fetchDailyBarsRange(symbol, startISO, endISO);
              inputs.push({ symbol, qty, assetClass, bars });
            } catch {
              inputs.push({ symbol, qty, assetClass, bars: null });
            }
          }
          const result = reconstructPortfolioPnl(inputs, date, reportedPnl);
          return res.json(sanitizeDiag({ probe: "reconstruct_pnl", ...result }));
        }
        case "orders": {
          // Whitelist widened 2026-07-07 (human-directed) — see diag.ts.
          const status = ["open", "closed", "all"].includes(String(req.query.status))
            ? String(req.query.status) : "all";
          const limit = Math.min(Math.max(parseInt(String(req.query.limit || "100"), 10) || 100, 1), 200);
          const after = String(req.query.after || "").trim();
          const qs = `status=${status}&limit=${limit}&direction=desc`
            + (after ? `&after=${encodeURIComponent(after)}` : "");
          const orders = await alpaca(`/v2/orders?${qs}`);
          const arr = Array.isArray(orders) ? orders : [];
          return res.json(sanitizeDiag({ probe: "orders", count: arr.length, orders: arr.map(orderRow) }));
        }
        case "scanner": {
          // REPAIR 2026-07-06: the free-text failure reason (subprocess
          // stderr tails, raw Alpaca error bodies) belongs behind the
          // token gate, not on public /api/health — see the "scanner"
          // check there for the bare status+count public surface.
          return res.json(sanitizeDiag({
            probe: "scanner",
            degraded: scannerDegraded(tier2ConsecutiveFailures),
            consecutiveFailures: tier2ConsecutiveFailures,
            lastFailureDetail: tier2LastFailureDetail,
            // REPAIR 2026-07-06 pt.2: deep_score's per-source enrichment
            // errors (macro/intel/alt/social/finnhub) — silent signal
            // degradation, distinct from the scan pass/fail fields above.
            dataSourceErrors: tier2LastDataSourceErrors,
          }));
        }
        case "timings": {
          // REPAIR 2026-07-18 (KNOWN BROKEN #18 recurrence investigation):
          // scan_market's daemon-thread path (bot_engine.py, TIMING-DISK
          // 2026-04-23) already persists per-phase wall-clock timings to
          // /data/voltrade/voltrade_scan_timings.json (or /tmp locally) on
          // every phase boundary — written incrementally, so it survives a
          // 300s daemon-timeout kill and shows exactly which phase a stuck
          // scan reached. Mirrors the read-only file lookup /api/system/
          // snapshot already does (TIMING-FILE-DIRECT 2026-04-23) but
          // without requiring the owner cookie, so a token-only session can
          // read it too.
          // 2026-11-24 (KNOWN BROKEN #60 recurrence, open_questions (al3)):
          // ?history=1 serves a DAY of scans from scan_timing_log.py's
          // one-line-per-scan record (the summary over every row, and the
          // newest rows with rows_total beside them); ?day=YYYY-MM-DD picks
          // the UTC day, default the newest held. Without ?history the
          // answer is the latest scan, as before.
          if (req.query.history !== undefined) {
            const dayRaw = String(req.query.day || "").trim();
            const day = parseHistoryDay(dayRaw);
            if (dayRaw && !day) {
              return res.status(400).json({ probe: "timings", error: "day must be YYYY-MM-DD" });
            }
            try {
              return res.json(sanitizeDiag({ probe: "timings", history: readScanTimingHistory(scanTimingDataDirs(), day) }));
            } catch (e) {
              return res.json({ probe: "timings", history: null, error: sanitizeDiag(String((e as Error)?.message || e)) });
            }
          }
          try {
            const timingPaths = [
              "/data/voltrade/voltrade_scan_timings.json",
              "/tmp/voltrade_scan_timings.json",
            ];
            for (const tpath of timingPaths) {
              if (fs.existsSync(tpath)) {
                const raw = fs.readFileSync(tpath, "utf8");
                return res.json(sanitizeDiag({ probe: "timings", found: true, ...JSON.parse(raw) }));
              }
            }
            return res.json({ probe: "timings", found: false });
          } catch (e: any) {
            return res.json({ probe: "timings", found: false, error: sanitizeDiag(String(e?.message || e)) });
          }
        }
        case "archive": {
          // ADDED 2026-07-26 (scheduled-routine PRODUCT session): generic,
          // read-only, one-day-per-call passthrough of a datacore archive
          // directory (see readArchiveDay in datacoreArchive.ts and the
          // DIAG_PROBES comment in diag.ts). Filed to unblock the
          // USAspending gate-2 statistical test, which needs the
          // multi-week historical archive — /api/data/contracts only
          // ever serves the in-memory recent-cache window, not history.
          //
          // Whitelist is "the directory already exists under
          // archiveBaseDir()" (stream regex blocks path traversal; a
          // directory only exists if some datacore writer already
          // created it) rather than a second hardcoded stream list —
          // every archived stream is either public/licensed source data
          // (see each stream's datacore/manifests/*.json) or already
          // displayed live on /data, so there is no additional secret
          // surface a new stream could introduce here.
          // CORRECTED 2026-10-13: not every dir under the archive base is
          // a datacore stream — `waitlist` (raw signup emails) and
          // `apiusage` (customer metering) live there too and WERE served
          // here. readArchiveDay now refuses datacoreArchive.ts's
          // PRIVATE_ARCHIVE_DIRS (404, same as a missing stream).
          //
          // Row cap diverges from the other probes' 200-item convention
          // (matching sanitizeDiag's blanket array truncation): archive
          // rows are federal/economic/tracking records with no secrets
          // by construction, and a real gate-2 sample needs more than
          // 200 rows/day, so this probe sanitizes PER ROW (still scrubs
          // key-like strings/hex/base64/emails, still truncates long
          // strings) rather than passing the whole `rows` array through
          // sanitizeDiag's 200-item cap — and reports an explicit
          // `truncated` flag instead of silently dropping rows past 200.
          const stream = String(req.query.stream || "").trim();
          const day = String(req.query.day || "").trim();
          if (!/^[a-z0-9_]+$/.test(stream)) {
            return res.status(400).json({ error: "invalid stream (expected [a-z0-9_]+)" });
          }
          if (!/^\d{4}-\d{2}-\d{2}$/.test(day)) {
            return res.status(400).json({ error: "invalid day (expected YYYY-MM-DD)" });
          }
          const limit = Math.min(Math.max(parseInt(String(req.query.limit || "1000"), 10) || 1000, 1), 5000);
          // ADDED 2026-08-21: optional bbox filter (same "lamin,lamax,lomin,lomax"
          // format as the gnss_integrity probe below), applied INLINE inside
          // readArchiveDay so a global-population single-file stream (e.g.
          // `fires` — NASA FIRMS is fetched world-wide) doesn't have its whole
          // `limit` row budget spent on rows outside the region a caller
          // actually wants before it ever reaches them — see readArchiveDay's
          // own comment in datacoreArchive.ts. Omitting bbox is the exact
          // pre-existing behavior (rowFilter undefined), zero risk to every
          // caller that doesn't pass one.
          let bbox: Bbox | undefined;
          const bboxParam = String(req.query.bbox || "").trim();
          if (bboxParam) {
            const parts = bboxParam.split(",").map(Number);
            if (parts.length !== 4 || parts.some((n) => !Number.isFinite(n))) {
              return res.status(400).json({ error: "invalid bbox (expected lamin,lamax,lomin,lomax)" });
            }
            bbox = { lamin: parts[0], lamax: parts[1], lomin: parts[2], lomax: parts[3] };
          }
          // ADDED 2026-09-02: rowInBbox also matches ROLLUP-summary rows
          // (vessels_tracks/aircraft_tracks/trains_tracks — a `bbox` array,
          // not top-level lat/lon; see its own comment in
          // datacoreArchive.ts). Point-stream behavior (fires, etc.) is
          // byte-identical to before — rowInBbox checks lat/lon first.
          const rowFilter = bbox ? (row: Record<string, unknown>) => rowInBbox(row, bbox!) : undefined;
          const result = await readArchiveDay(stream, day, undefined, limit, rowFilter);
          if (!result) return res.status(404).json({ error: "unknown stream (no archive directory on this instance)" });
          // ADDED 2026-09-01 (scheduled-routine session): KNOWN BROKEN #37's
          // own filed NEXT step (2) (research/open_questions.md, item 37,
          // 2026-08-27) — report each of this day's files' OWN embedded `t`
          // range next to its filename, so a filename/content mismatch (the
          // vessel archive's still-unexplained 2026-08-05/06 anomaly: zero
          // files reported for day=2026-08-06 by archiveDayFiles(), yet a
          // window read ending 2026-08-06T12:00 reported a 6-20x traffic
          // spike) becomes visible from THIS sandbox without Railway
          // volume/shell access, which item #37 named as the alternative
          // when volume access isn't available. Opt-in (`fileRanges=1`) and
          // computed SEPARATELY from `result` — never capped by `limit`,
          // since a truncated read could hide a later file's mismatch
          // entirely — so every existing caller that omits the param gets
          // the byte-identical pre-existing response.
          let fileRanges: Awaited<ReturnType<typeof archiveFileTimestampRanges>> | undefined;
          if (String(req.query.fileRanges || "") === "1") {
            fileRanges = await archiveFileTimestampRanges(archiveDayFiles(result.dir, day));
          }
          return res.json({
            probe: "archive", stream, day, bbox: bbox || null,
            files: result.files, count: result.rows.length, truncated: result.truncated,
            rows: result.rows.map((r) => sanitizeDiag(r)),
            ...(fileRanges ? { fileRanges } : {}),
          });
        }
        case "gnss_integrity": {
          // ADDED 2026-08-12 (scheduled-routine PRODUCT session): GNSS
          // integrity passthrough PHASE 3, the read/query path. Phase 1
          // (ground-truth validation) and Phase 2 (the archive writer)
          // shipped 2026-08-11 (v1.0.662) — every check since has had to
          // hand-derive band/origin counts from raw "archive" probe rows.
          // This probe runs the compiled aggregator (gnssIntegrityQuery.ts)
          // server-side instead, over N archived days, and returns ONLY
          // band x origin count cells (n_total/n_zero/distinct_airframes)
          // — no per-row lat/lon/tail data leaves this endpoint, a smaller
          // exposure than the "archive" probe already token-gates.
          // `days` = comma-separated YYYY-MM-DD, capped at 21 (three weeks)
          // to bound one call's read volume; `bbox` = "lamin,lamax,lomin,lomax"
          // (optional — omit to aggregate globally); `limit` = per-day row
          // cap passed through to readArchiveDay (readGnssIntegrityWindow's
          // default), capped at 50,000.
          const daysParam = String(req.query.days || "").trim();
          const days = daysParam.split(",").map((d) => d.trim()).filter(Boolean).slice(0, 21);
          if (!days.length || !days.every((d) => /^\d{4}-\d{2}-\d{2}$/.test(d))) {
            return res.status(400).json({ error: "invalid days (expected comma-separated YYYY-MM-DD, max 21)" });
          }
          let bbox: Bbox | undefined;
          const bboxParam = String(req.query.bbox || "").trim();
          if (bboxParam) {
            const parts = bboxParam.split(",").map(Number);
            if (parts.length !== 4 || parts.some((n) => !Number.isFinite(n))) {
              return res.status(400).json({ error: "invalid bbox (expected lamin,lamax,lomin,lomax)" });
            }
            bbox = { lamin: parts[0], lamax: parts[1], lomin: parts[2], lomax: parts[3] };
          }
          const limit = Math.min(Math.max(parseInt(String(req.query.limit || "20000"), 10) || 20000, 1), 50_000);
          const result = await readGnssIntegrityWindow(days, bbox, undefined, limit);
          return res.json(sanitizeDiag({
            probe: "gnss_integrity",
            days_requested: days, days_read: result.days_read, days_missing: result.days_missing,
            bbox: bbox || null,
            rows_scanned: result.rows_scanned, truncated: result.truncated,
            cells: result.cells,
          }));
        }
        case "shadow": {
          // ADDED 2026-08-03 (scheduled-routine session): read-only
          // passthrough of shadow_portfolio.get_shadow_stats() — see the
          // "shadow" entry in diag.ts's DIAG_PROBES for why (unblocks
          // KNOWN BROKEN #10 and #20's queued evidence checks). Mirrors
          // the "ml" probe's execPythonSerialized inline-script pattern;
          // get_shadow_stats() is already aggregate-only by construction
          // (counts/win-rates/labels, no ticker or price fields), so no
          // extra filtering is applied beyond the standard sanitizeDiag
          // pass every probe goes through.
          const { stdout } = await execPythonSerialized(
            `python3 -c "
import json
from shadow_portfolio import get_shadow_stats
print(json.dumps(get_shadow_stats()))
"`, { timeout: 15000 });
          return res.json(sanitizeDiag({ probe: "shadow", ...JSON.parse(stdout.toString().trim() || "{}") }));
        }
        case "ml_v3": {
          // ADDED 2026-10-27 — see the "ml_v3" entry in diag.ts's
          // DIAG_PROBES. Read-only passthrough of the v3 CANDIDATE model's
          // own files (ml_model_v3.py writes them; no Python is spawned):
          // the honest OOS evaluation report and the job state. Aggregate
          // metrics only — no ticker, no price.
          const v3Dir = fs.existsSync("/data/voltrade") ? "/data/voltrade/ml_v3" : "/tmp/ml_v3";
          const readJson = (name: string): unknown => {
            const p = `${v3Dir}/${name}`;
            return fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, "utf8")) : null;
          };
          try {
            return res.json(sanitizeDiag({ probe: "ml_v3", role: "shadow_candidate", promoted: false,
              job_state: readJson("job_state.json"), eval: readJson("ml_v3_eval.json") }));
          } catch (e: unknown) {
            return res.json({ probe: "ml_v3", error: sanitizeDiag(e instanceof Error ? e.message : String(e)) });
          }
        }
        case "shadow_bands": {
          // ADDED 2026-10-06 — see the "shadow_bands" entry in diag.ts's
          // DIAG_PROBES. Same execPythonSerialized pattern as "shadow";
          // aggregate-only by construction (shadow_band_report).
          const { stdout } = await execPythonSerialized(
            `python3 -c "
import json
from shadow_portfolio import get_shadow_band_report
print(json.dumps(get_shadow_band_report()))
"`, { timeout: 20000 });
          return res.json(sanitizeDiag({ probe: "shadow_bands", ...JSON.parse(stdout.toString().trim() || "{}") }));
        }
        case "shadow_bands_dedup": {
          // ADDED 2026-10-27 [RULE-REVIEW] — see diag.ts. The shadow_bands
          // tables for both rulers over one first-seen record per (ticker,
          // ET entry day), so min_n counts distinct events, not per-scan
          // copies. Aggregate-only (shadow_band_report_deduped).
          const { stdout } = await execPythonSerialized(
            `python3 -c "
import json
from shadow_portfolio import get_shadow_band_report_deduped
print(json.dumps(get_shadow_band_report_deduped()))
"`, { timeout: 20000 });
          return res.json(sanitizeDiag({ probe: "shadow_bands_dedup", ...JSON.parse(stdout.toString().trim() || "{}") }));
        }
        case "source_validation": {
          // ADDED 2026-10-27 [RESEARCH] — see diag.ts. Every data source
          // tested alone against forward outcomes on the deduped shadow log,
          // BH-corrected. Read-only, aggregate-only (source_validation.py at
          // the repo root: scripts/ is not in the production image).
          const { stdout } = await execPythonSerialized(
            `python3 -c "
import json
from source_validation import get_source_validation_report
print(json.dumps(get_source_validation_report()))
"`, { timeout: 20000 });
          return res.json(sanitizeDiag({ probe: "source_validation", ...JSON.parse(stdout.toString().trim() || "{}") }));
        }
        case "signals": {
          // ADDED 2026-11-06 — see diag.ts. The owner's /api/bot/signals body
          // (readSignals, server/signals.ts): aggregate-only attribution table.
          return res.json(sanitizeDiag({ probe: "signals", ...(await readSignals()) }));
        }
        case "portdwell_window": {
          // ADDED 2026-08-18 (scheduled-routine session): see the
          // "portdwell_window" entry in diag.ts's DIAG_PROBES for why —
          // unblocks the port_dwell_maritime_transit GATE 1 check that
          // has been "filed, not fixed" since 2026-08-04 because no
          // surface could return computePortDwellAsync's aggregated
          // per-port stats for an arbitrary HISTORICAL window (the live
          // /api/data/portdwell route only ever serves a rolling 7-day
          // snapshot). `end` = ISO date/time the window ends at (default
          // now); `hours` = window length ending there, capped at 2880
          // (120 days — a bound on the READ, not a claim about coverage:
          // see the honest `raw_vessel_archive_from`/`coverage_caveat`
          // fields below). Reuses computePortDwellAsync unchanged — this
          // probe adds no new aggregation logic, only a query surface
          // over the existing one.
          // CORRECTED 2026-08-19 (v1.0.744, GATE-1 finding): this comment
          // previously claimed 2880h "generously covers the archive's
          // full depth since it began 2026-07-03" — false.
          // RAW_RETENTION_DAYS was 7 (not 30) from 2026-07-03 until PR
          // #760 widened it to 30 on 2026-08-11; every day already
          // rolled into a coarse per-day summary under the OLD 7-day
          // rule stays rolled forever (widening retention cannot
          // un-delete raw hours already folded + unlinked). Raw vessel
          // data reliably exists only back to roughly 2026-08-04, not
          // 2026-07-03 — see `oldestRawHour` in datacoreArchive.ts.
          const endParam = String(req.query.end || "").trim();
          const endMs = endParam ? Date.parse(endParam) : Date.now();
          if (!Number.isFinite(endMs)) {
            return res.status(400).json({ error: "invalid end (expected an ISO date/time)" });
          }
          if (endMs > Date.now()) {
            return res.status(400).json({ error: "end cannot be in the future" });
          }
          const hours = Math.min(Math.max(parseInt(String(req.query.hours || "168"), 10) || 168, 1), 2880);
          const ports = portsFromSites((datacoreSites as any).sites || []);
          // TIMED variant (2026-09-06) — adds pointsScanned/elapsedMs to the
          // response so a session can see where time goes; the live
          // /api/data/portdwell route keeps calling the untimed
          // computePortDwellAsync above, unaffected. See
          // computePortDwellAsyncTimed's own header for why (this probe's
          // hours>=48 calls now regularly exceed the platform's proxy
          // timeout, and this is the measure-first step before touching
          // the shared, order-sensitive foldVesselArchiveAsync).
          const data = await computePortDwellAsyncTimed(ports, hours, undefined, endMs);
          const windowStartMs = endMs - hours * 3600_000;
          const rawFromMs = oldestRawHour("vessels");
          const coverageGap = rawFromMs != null && windowStartMs < rawFromMs;
          return res.json(sanitizeDiag({
            probe: "portdwell_window",
            window_end: new Date(endMs).toISOString(),
            window_hours_requested: hours,
            raw_vessel_archive_from: rawFromMs != null ? new Date(rawFromMs).toISOString() : null,
            coverage_caveat: coverageGap
              ? `requested window starts ${new Date(windowStartMs).toISOString()}, before the raw ` +
                `vessel archive's current earliest retained hour (${new Date(rawFromMs!).toISOString()}). ` +
                "data before that boundary was already rolled into coarse per-day summaries " +
                "(vessels_tracks/, ~50 points/day) under a shorter historical retention window " +
                "(7 days, 2026-07-03 to 2026-08-11) before RAW_RETENTION_DAYS widened to 30 on " +
                "2026-08-11 (PR #760) -- those summaries are not read by this probe (dwell-visit " +
                "detection needs raw per-fix cadence), so stats for the pre-boundary portion of the " +
                "window are UNDERCOUNTED, not necessarily zero-activity."
              : null,
            ...data,
          }));
        }
        case "midas_quarter": {
          // ADDED 2026-08-25 (scheduled-routine PRODUCT session): see the
          // "midas_quarter" entry in diag.ts's DIAG_PROBES for why — runs
          // aggregateMidasQuarterByTicker (secMidas.ts) server-side over an
          // already-archived quarter and returns only the per-ticker
          // quarter-summed ratios (McapRank<=2 Stock rows, >=
          // MIDAS_MIN_DAYS_FOR_AGG observed days), never a per-day row.
          // `period` = "YYYYqN" (e.g. "2026q2").
          const period = String(req.query.period || "").trim();
          if (!/^\d{4}q[1-4]$/.test(period)) {
            return res.status(400).json({ error: "invalid period (expected YYYYqN, e.g. 2026q2)" });
          }
          const rows = await aggregateMidasQuarterByTicker(period);
          if (rows === null) return res.status(404).json({ error: "unarchived period (no secmidas archive for this period on this instance)" });
          return res.json({
            probe: "midas_quarter", period,
            min_days_floor: MIDAS_MIN_DAYS_FOR_AGG,
            n_tickers: rows.length,
            rows: rows.map((r) => sanitizeDiag(r)),
          });
        }
        case "shadowfleet_gate1": {
          // ADDED 2026-09-01 (scheduled-routine PRODUCT session): unblocks
          // the shadow_fleet_maritime GATE 1 (DATA) case-control enrichment
          // test (research/open_questions.md "SHADOW-FLEET SIGNAL") — the
          // OFAC reference list and the statistics module
          // (shadowFleetGate1.ts's evaluateEnrichment) were built and unit-
          // tested 2026-08-29/30 but never run against the real archive (no
          // production volume access from that sandbox). Runs the whole
          // case-control test server-side over the BOUNDED-MEMORY online
          // fold (ShadowAggregator + foldVesselArchiveAsync — the same
          // OOM-repair path computeShadowStatsAsync uses, never the sync
          // materializing reader pair, which archiveFoldMemory.test.ts
          // forbids outside shadowFleet.ts/portDwell.ts for exactly the
          // reason its own 2026-07-05 OOM REPAIR comment states) —
          // candidates = ShadowAggregator's own gap/loiter MMSIs
          // restricted to the tanker population (AIS ship-type 80-89, from
          // the archive's own `st` field), controls = a seeded random
          // sample of that same tanker pool, reference = the committed
          // OFAC MMSI set — and returns ONLY the AGGREGATE Gate1Verdict
          // (counts, odds ratio, CI). No per-vessel MMSI, position, or
          // identity ever leaves this endpoint, same reduced-exposure
          // posture as every other probe here. UPDATED 2026-09-02: also
          // runs the identity-swap detector (name reuse + hull-swap
          // proximity) as its own independent case-control test — see the
          // `identity_swap` block below.
          const hours = Math.min(Math.max(parseInt(String(req.query.hours || "72"), 10) || 72, 1), 2880);
          const seed = Math.max(1, parseInt(String(req.query.seed || "1"), 10) || 1);
          const zones: ShadowZone[] = (shadowZonesData as any).zones || [];
          const agg = new ShadowAggregator(zones);
          await foldVesselArchiveAsync(hours, (mmsi, p) => agg.push(mmsi, p));
          const { gapMmsis, loiterMmsis, identitySwapMmsis, tankerPool } = agg.gate1Inputs();
          const tankerSet = new Set(tankerPool);
          const candidates = new Set<string>();
          for (const m of gapMmsis) if (tankerSet.has(m)) candidates.add(m);
          for (const m of loiterMmsis) if (tankerSet.has(m)) candidates.add(m);
          const ofacVessels = (ofacSdnVessels as any).vessels as Array<{ mmsi: string }>;
          const reference = new Set<string>(ofacVessels.map((v) => String(v.mmsi)));
          const verdict = evaluateEnrichment(candidates, reference, tankerPool, seed);
          // ADDED 2026-09-02 (scheduled-routine PRODUCT session): the
          // 2026-09-02 gap/loiter GATE 1 FAIL (research/open_questions.md)
          // explicitly excluded the identity-swap detector (name-reuse +
          // hull-swap proximity) from that verdict — it needed this same
          // bounded-memory reduction, which didn't exist yet. Tested here
          // as its OWN independent candidate set against the SAME tanker
          // pool/reference/seed, never merged into `candidates` above, per
          // that FAIL's own queued NEXT step ("gate-1-test it independently
          // ... before concluding the whole root is non-signal").
          const identitySwapCandidates = new Set<string>();
          for (const m of identitySwapMmsis) if (tankerSet.has(m)) identitySwapCandidates.add(m);
          const identitySwapVerdict = evaluateEnrichment(identitySwapCandidates, reference, tankerPool, seed);
          return res.json(sanitizeDiag({
            probe: "shadowfleet_gate1",
            window_hours: hours,
            n_tanker_pool: tankerPool.length,
            n_gap_candidates_total: gapMmsis.length,
            n_loiter_candidates_total: loiterMmsis.length,
            n_tanker_candidates: candidates.size,
            reference_list_fetched_at: (ofacSdnVessels as any).fetched_at,
            reference_list_size: reference.size,
            ...verdict,
            identity_swap: {
              n_identity_swap_candidates_total: identitySwapMmsis.length,
              n_tanker_candidates: identitySwapCandidates.size,
              ...identitySwapVerdict,
            },
          }));
        }
        case "fdic_gate2": {
          // ADDED 2026-09-03 (scheduled-routine PRODUCT session): unblocks
          // fdic_bank_failures GATE 2 (SIGNAL) — see fdicBanks.ts's own
          // docstring ("gate 2 = failure events vs forward KRE / regional-
          // bank returns") and diag.ts's DIAG_PROBES entry for full context.
          // `since` = earliest FAILDATE to include (default 2022-01-01,
          // ahead of the 2023 regional-bank crisis wave); `horizons` = CSV
          // trading-day windows (default "5,10,20", matching
          // shadow_portfolio.py's own 5/10/20-day forward-return
          // convention). Fetches failure dates live from FDIC's own API
          // (not the local day-limited archive — full history is already
          // public) and KRE daily bars live from Alpaca (this instance's
          // own credentials), then runs eventStudy() per horizon and
          // returns ONLY the aggregate verdicts — no raw bar series and no
          // per-failure detail beyond the dates already public at
          // api.fdic.gov leaves this endpoint.
          const since = String(req.query.since || "2022-01-01").trim();
          if (!/^\d{4}-\d{2}-\d{2}$/.test(since)) {
            return res.status(400).json({ error: "invalid since (expected YYYY-MM-DD)" });
          }
          const horizons = String(req.query.horizons || "5,10,20")
            .split(",").map((s) => parseInt(s.trim(), 10)).filter((n) => Number.isFinite(n) && n > 0 && n <= 60);
          if (!horizons.length) {
            return res.status(400).json({ error: "invalid horizons (expected a CSV list of 1-60, e.g. 5,10,20)" });
          }
          const seed = Math.max(1, parseInt(String(req.query.seed || "1"), 10) || 1);
          const failures = await fetchHistoricalFailures(since);
          const eventDates = failures.map((f) => f.fail_date);
          // Bar window needs to run a bit past `now` is impossible (no
          // future bars exist yet); the max horizon just means the most
          // recent events near the series end score `insufficient_n`-style
          // nulls in forwardReturn rather than a hard failure — eventStudy
          // already handles that per-event, not per-request.
          const bars = await fetchDailyBarsRange("KRE", since, new Date().toISOString().slice(0, 10));
          const results = horizons.map((h) => eventStudy(bars, eventDates, h, seed));
          return res.json(sanitizeDiag({
            probe: "fdic_gate2",
            since,
            n_failure_events_fetched: failures.length,
            n_kre_bars: bars.length,
            results,
          }));
        }
        case "portdwell_weekly_captured": {
          // ADDED 2026-09-07 (scheduled-routine PRODUCT session): read-only
          // passthrough of portDwellCapture.ts's own durable weekly-snapshot
          // state — see that module's header and diag.ts's DIAG_PROBES entry
          // for the full "why". No live fold: this just reads a small JSON
          // file the Tier 3 in-process capture job already maintains.
          return res.json(sanitizeDiag({
            probe: "portdwell_weekly_captured",
            weeks: loadCapturedSnapshots(),
          }));
        }
        case "spaceweather_storm": {
          // ADDED 2026-09-08 (scheduled-routine PRODUCT session): see the
          // "spaceweather_storm" entry in diag.ts's DIAG_PROBES for why —
          // a local-file scan (spaceWeather.ts's own JSONL archive), never
          // a network call. `minG` optional, default 2 (NOAA's G2
          // "moderate storm" threshold, matching the gate-1 note's own
          // wording); clamped to NOAA's real 0..5 G-scale range.
          const minG = Math.min(5, Math.max(0, parseInt(String(req.query.minG || "2"), 10) || 0));
          return res.json(sanitizeDiag({
            probe: "spaceweather_storm",
            minG,
            ...scanStormHistory(undefined, minG),
          }));
        }
        case "github_activity_poll_health": {
          // ADDED 2026-09-08 (scheduled-routine PRODUCT session): see the
          // "github_activity_poll_health" entry in diag.ts's DIAG_PROBES
          // for why — a read-only passthrough of githubOrgActivity.ts's
          // own in-memory poll-health state, no live fetch.
          return res.json(sanitizeDiag({
            probe: "github_activity_poll_health",
            health: githubActivityPollHealth(),
          }));
        }
        case "insider_cusum_gate2": {
          // ADDED 2026-09-21 (scheduled-routine session): see the
          // "insider_cusum_gate2" entry in diag.ts's DIAG_PROBES for why —
          // runs insider_cusum_probe.py's pre-registered GATE 2
          // test server-side, over the real SEC Form 4 archive this
          // instance's own Tier 3 loop maintains. No query parameters by
          // design (see diag.ts) — always the probe's own pre-registered
          // defaults, never caller-tunable.
          // KNOWN BROKEN #44 (2026-11-06): the module and its by-path loader
          // chain live at the repo root. The image copies root *.py and never
          // scripts/, so importing it through a scripts/ path entry failed
          // live with ModuleNotFoundError (test_production_image_imports.py).
          const { stdout } = await execPythonSerialized(`python3 -c "
import json
import insider_cusum_probe
print(json.dumps(insider_cusum_probe.run_probe()))
"`, { timeout: 60000 });
          return res.json(sanitizeDiag({ probe: "insider_cusum_gate2", ...JSON.parse(stdout.toString().trim() || "{}") }));
        }
        case "gnss_integrity_daily": {
          // ADDED 2026-09-26 (scheduled-routine PRODUCT session): see the
          // "gnss_integrity_daily" entry in diag.ts's DIAG_PROBES for why —
          // read-only passthrough of gnssIntegrityDaily.ts's own permanent
          // daily archive (loadGnssIntegrityDailyArchive), which that
          // module's own 2026-09-22 header explicitly deferred to this
          // follow-up session. No query parameters (the read target is the
          // one fixed archive file, nothing to select) — always returns
          // every accumulated day's already-aggregate band x origin cells,
          // plus a depth summary so a future correlation-probe session can
          // check real accumulated days without guessing from the calendar.
          const days = loadGnssIntegrityDailyArchive();
          const dayKeys = Object.keys(days).sort();
          return res.json(sanitizeDiag({
            probe: "gnss_integrity_daily",
            day_count: dayKeys.length,
            earliest_day: dayKeys[0] || null,
            latest_day: dayKeys[dayKeys.length - 1] || null,
            days,
          }));
        }
        case "signups": {
          // ADDED 2026-10-13 (human-directed: "get back to me on who's
          // visit[ed] and signed up"): see the "signups" entry in diag.ts's
          // DIAG_PROBES. Counts only: aggregateSiteReport() drops every
          // email before this response exists; the per-person report is
          // owner-login-only (/api/admin/site-report).
          return res.json(sanitizeDiag({ probe: "signups", ...aggregateSiteReport(liveSiteReport(db)) }));
        }
        case "chain_iv30": {
          // ADDED 2026-10-20 (research test 2 step 1, [RULE-REVIEW]): per
          // underlying per day, the ATM 30-day implied vol DERIVED from the
          // options chain archive (server/chainIv.ts — delta-ATM, total-
          // variance interpolation, "nearest" fallback, null otherwise; the
          // method is in that module's header). The archive's own rows are
          // 30k/day and the "archive" probe caps at 5,000, so the derivation
          // runs here. ?from=&to= (YYYY-MM-DD, default: every archived day),
          // ?u=SPY,QQQ (optional underlying filter), ?max= uncached days to
          // compute this call (default IV30_MAX_COMPUTE_PER_CALL; the rest
          // come back in `pending` — call again). Rows sanitized PER ROW
          // like the archive probe (an underlying's series is longer than
          // sanitizeDiag's 200-item array cap); no quotes, no contracts.
          const fromQ = String(req.query.from || "").trim(), toQ = String(req.query.to || "").trim();
          for (const q of [fromQ, toQ]) if (q && !/^\d{4}-\d{2}-\d{2}$/.test(q)) return res.status(400).json({ error: "invalid from/to (expected YYYY-MM-DD)" });
          const uFilter = new Set(String(req.query.u || "").split(",").map((x) => x.trim().toUpperCase()).filter(Boolean));
          const max = Math.min(Math.max(parseInt(String(req.query.max || ""), 10) || IV30_MAX_COMPUTE_PER_CALL, 1), 60);
          const days = listChainDays().filter((d) => (!fromQ || d >= fromQ) && (!toQ || d <= toQ));
          const r = await iv30ForDays(days, undefined, Date.now(), max);
          const rows = uFilter.size ? r.rows.filter((x) => uFilter.has(x.u)) : r.rows;
          return res.json({
            ...sanitizeDiag({ probe: "chain_iv30", from: days[0] || null, to: days[days.length - 1] || null, days: days.length,
              computed: r.computed.length, cached: r.cached.length, pending: r.pending, count: rows.length, feed: "indicative" }),
            rows: rows.map((x) => sanitizeDiag(x)),
          });
        }
        case "chain_csp_entry": {
          // ADDED 2026-10-26 (research test 2 gate 3, [RULE-REVIEW]): per
          // underlying per archived day, the cash-secured put
          // options_execution._select_sell_put would have sold, with its
          // archived bid/ask/iv/delta/oi (server/chainCspEntry.ts — the
          // selection rules are in that module's header and pinned to the
          // Python constants by its tests). The archive cannot mark the same
          // contract daily for single names (rotating candidate list), so the
          // forward marking is scripts/csp_manager_rule_sim.py's job — this is
          // the entry half. Same query shape as chain_iv30: ?from=&to=&u=&max=.
          const fromQ = String(req.query.from || "").trim(), toQ = String(req.query.to || "").trim();
          for (const q of [fromQ, toQ]) if (q && !/^\d{4}-\d{2}-\d{2}$/.test(q)) return res.status(400).json({ error: "invalid from/to (expected YYYY-MM-DD)" });
          const uFilter = new Set(String(req.query.u || "").split(",").map((x) => x.trim().toUpperCase()).filter(Boolean));
          const max = Math.min(Math.max(parseInt(String(req.query.max || ""), 10) || CSP_ENTRY_MAX_COMPUTE_PER_CALL, 1), 60);
          const days = listChainDays().filter((d) => (!fromQ || d >= fromQ) && (!toQ || d <= toQ));
          const r = await cspEntryForDays(days, undefined, Date.now(), max);
          const rows = uFilter.size ? r.rows.filter((x) => uFilter.has(x.u)) : r.rows;
          return res.json({
            ...sanitizeDiag({ probe: "chain_csp_entry", from: days[0] || null, to: days[days.length - 1] || null, days: days.length,
              computed: r.computed.length, cached: r.cached.length, pending: r.pending, count: rows.length, feed: "indicative" }),
            rows: rows.map((x) => sanitizeDiag(x)),
          });
        }
        case "chain_vs": {
          // ADDED 2026-10-30 (Edge P3 shadow stream, [PIPELINE]): per
          // underlying per archived day, the call-minus-put implied-vol spread
          // (server/chainVs.ts; definition in its header and in
          // research/edge_preregistration.md P3) plus the pre-registered
          // gate-1 summary (cross-sectional sd per day vs the dataset-kill
          // bar). Same query shape as chain_iv30: ?from=&to=&u=&max=. The
          // summary is over ALL underlyings for the window, not the ?u= filter.
          const fromQ = String(req.query.from || "").trim(), toQ = String(req.query.to || "").trim();
          for (const q of [fromQ, toQ]) if (q && !/^\d{4}-\d{2}-\d{2}$/.test(q)) return res.status(400).json({ error: "invalid from/to (expected YYYY-MM-DD)" });
          const uFilter = new Set(String(req.query.u || "").split(",").map((x) => x.trim().toUpperCase()).filter(Boolean));
          const max = Math.min(Math.max(parseInt(String(req.query.max || ""), 10) || VS_MAX_COMPUTE_PER_CALL, 1), 60);
          const days = listChainDays().filter((d) => (!fromQ || d >= fromQ) && (!toQ || d <= toQ));
          const r = await vsForDays(days, undefined, Date.now(), max);
          const rows = uFilter.size ? r.rows.filter((x) => uFilter.has(x.u)) : r.rows;
          return res.json({
            ...sanitizeDiag({ probe: "chain_vs", from: days[0] || null, to: days[days.length - 1] || null, days: days.length,
              computed: r.computed.length, cached: r.cached.length, pending: r.pending, count: rows.length, feed: "indicative" }),
            gate1: sanitizeDiag(vsGate1Summary(r.rows)),
            rows: rows.map((x) => sanitizeDiag(x)),
          });
        }
        case "options_paper_log": {
          // ADDED 2026-12-27: the log-only sold-put test (server/optionsPaperLog.ts).
          // Read-only over its one JSON file. ?rows=1 adds the logged puts.
          const { log, ...head } = paperLogReport(String(req.query.rows || "") === "1");
          return res.json({ ...sanitizeDiag({ probe: "options_paper_log", ...head }), ...(log ? { log: log.map((r) => sanitizeDiag(r)) } : {}) });
        }
        case "options_entitlements": {
          // ADDED 2026-10-27 (Phase 6 part A, [PIPELINE]): one minimal READ-ONLY
          // GET per Alpaca/Polygon options endpoint (contracts, snapshots opra vs
          // indicative, historical trades/bars/quotes, Polygon snapshot OI) with
          // this instance's own keys — see server/optionsEntitlements.ts. Only
          // HTTP status, a verdict and field-name presence booleans leave; no
          // prices, symbols, URLs or keys. Cached 10 min (Polygon Basic is
          // 5 calls/min); ?fresh=1 bypasses, ?u= picks the underlying (default SPY).
          const report = await cachedOptionsEntitlements({
            env: process.env, fetch: fetch as unknown as OptionsEntitlementsFetch,
            tradingBase: ALPACA_BASE, underlying: String(req.query.u || "SPY"),
          }, { fresh: String(req.query.fresh || "") === "1" });
          return res.json(sanitizeDiag(report));
        }
        case "kill_state": {
          // ADDED 2026-11-10 (KNOWN BROKEN #49): READ-ONLY view of every
          // drawdown latch on both sides — Node's (state.killSwitch, its
          // re-baselined equityPeak and threshold) and the Python engine's
          // three persisted peaks (kill_state_probe.py: risk_kill_switch's
          // state + kill history, the shared tiered peak, bot_engine's DD
          // halt), each with the equity level its peak implies for the -20%
          // trip and the 95% resume gate. Same account-equity read the
          // `account` probe makes, so every drawdown is from one number.
          // Nothing is written; no mechanism or threshold is touched.
          let acctEq: number | null = null;
          try {
            const acct = await alpaca("/v2/account");
            const dd = evaluateDrawdown(acct?.equity, state.equityPeak, state.maxDrawdownPct);
            acctEq = dd.valid ? Number(acct.equity) : null;
          } catch { acctEq = null; }
          const eqArg = acctEq === null ? "None" : String(acctEq);
          const r = await pythonCall(
            "kill_state",
            { equity: acctEq },
            `python3 -c "import json; from kill_state_probe import kill_state_report; print(json.dumps(kill_state_report(equity=${eqArg}), default=str))"`,
            { timeout: 20000 },
            20000,
          );
          return res.json(sanitizeDiag({
            probe: "kill_state",
            node: {
              killSwitch: state.killSwitch,
              reason: state.killSwitch ? killSwitchMeta.reason : null,
              equityPeak: state.equityPeak,
              maxDrawdownPct: state.maxDrawdownPct,
              equity: acctEq,
              drawdownPct: acctEq !== null && state.equityPeak > 0 ? +((acctEq - state.equityPeak) / state.equityPeak * 100).toFixed(2) : null,
            },
            engine_last_scan: lastEngineKill,
            engine_health: engineKillHealth(lastEngineKill, state.killSwitch, Date.now()),
            python: r.success ? r.result : { error: String(r.result?.error || "kill_state_probe failed").slice(0, 300), via: r.via },
          }));
        }
        case "gate_counterfactuals": {
          // ADDED 2026-11-12 ([RULE-REVIEW] measurement): READ-ONLY report of
          // what the tier engine's gates blocked or cut and what those dollars
          // would have made (gate_counterfactuals_probe.py over the shadow
          // log): per gate and tier, rows, name-days, the +5/+10/+20d outcome
          // distribution, the same-period base rate of `taken` candidates and
          // a dollar prevention-P&L ESTIMATE. Daemon first (the shadow log is
          // usually cached there), python3 -c fallback. Aggregates only;
          // nothing is written; no gate, threshold or size is touched.
          const r = await pythonCall(
            "gate_counterfactuals",
            {},
            `python3 -c "import json; from gate_counterfactuals_probe import gate_counterfactuals_report; print(json.dumps(gate_counterfactuals_report(), default=str))"`,
            { timeout: 60000 },
            45000,
          );
          return res.json(sanitizeDiag({
            probe: "gate_counterfactuals",
            via: r.via,
            ...(r.success ? r.result : { error: String(r.result?.error || "gate_counterfactuals_probe failed").slice(0, 300) }),
          }));
        }
        case "volume": {
          // ADDED 2026-11-09: read-only per-directory byte breakdown (see volumeUsage.ts).
          const { volumeUsage } = await import("./volumeUsage");
          const root = process.env.DATA_DIR || (fs.existsSync("/data") ? "/data" : "/tmp");
          return res.json(sanitizeDiag({ probe: "volume", ...volumeUsage(root) }));
        }
        case "bars_coverage": {
          // ADDED 2026-10-28 ([PIPELINE], human order "check whether Alpaca's
          // free bars include delisted tickers since 2010"): READ-ONLY GETs of
          // daily stock bars (sip + iex, adjustment=all, start 2010-01-01) for
          // SPY/AAPL/IWM, 17 known delisted/renamed/reused tickers (default vs
          // dated vs disabled `asof` mapping) and a control, plus /v2/assets
          // inactive/active COUNTS — see server/barsCoverage.ts. Only counts,
          // first/last bar dates and closes, HTTP status and verdict tokens
          // leave; no URL, body, vendor message or key. Self-paced (<= 4 in
          // flight, 200 ms spacing, 18 s budget, ~61 calls), cached 6 h;
          // ?fresh=1 bypasses.
          const report = await cachedBarsCoverage({
            env: process.env, fetch: fetch as unknown as OptionsEntitlementsFetch, tradingBase: ALPACA_BASE,
          }, { fresh: String(req.query.fresh || "") === "1" });
          return res.json(sanitizeDiag(report));
        }
        case "price_panel": {
          // ADDED 2026-10-28: read-only status of the nightly price-panel build
          // (server/pricePanel.ts pricePanelStatus) — manifests only, no bars,
          // no network call, no query parameters.
          return res.json(sanitizeDiag(pricePanelStatus()));
        }
        case "walkforward": {
          // ADDED 2026-10-29 ([RULE-REVIEW] measurement): read-only status of
          // the weekly long-term walk-forward (server/walkforward.ts) — the
          // result files' headline fields only; no network, no Python, no
          // query parameters.
          return res.json(sanitizeDiag(walkforwardStatus()));
        }
        case "edge_p2": {
          // ADDED 2026-10-31 ([PIPELINE]): read-only status of the weekly gate-2
          // test of pre-registration P2 (server/edgeP2.ts) — headline fields only.
          return res.json(sanitizeDiag(edgeP2Status()));
        }
        case "lazy_prices": {
          // ADDED 2026-11-10 ([PIPELINE]): read-only status of the weekly gate-2
          // test of the Lazy Prices root (server/lazyPrices.ts) — headline fields only.
          return res.json(sanitizeDiag(lazyPricesStatus()));
        }
        case "earnings_qoq": {
          // ADDED 2026-11-11 ([PIPELINE]): read-only status of the weekly gate-2
          // test of the 8-K QoQ language-delta feature (server/earningsQoq.ts) —
          // headline fields only.
          return res.json(sanitizeDiag(earningsQoqStatus()));
        }
        case "filings13f_clusters": {
          // ADDED 2026-11-22 ([PIPELINE]): read-only status of the nightly 13F
          // new-position cluster detector (server/filings13fClusters.ts) — a
          // count of as-filed records; no price, no return.
          return res.json(sanitizeDiag(filings13fClustersStatus()));
        }
        case "dtcc_trs_panel": {
          // ADDED 2026-11-26 ([PIPELINE]): read-only status of the nightly DTCC
          // equity-swap panel job (server/dtccTrsPanel.ts) — counts, dates and
          // security-type names; no CUSIP, no price, no return.
          return res.json(sanitizeDiag(dtccTrsPanelStatus()));
        }
        case "dtcc_trs_gate2": {
          // ADDED 2026-11-27 ([PIPELINE], (as2) step 2): read-only status of the
          // weekly registered gate-2 test of the DTCC equity-swap root
          // (server/dtccTrsGate2.ts) — looks of record and derived counts and
          // statistics; no CUSIP, no ticker, no price.
          return res.json(sanitizeDiag(dtccTrsGate2Status()));
        }
        case "archive_day_counts": {
          // ADDED 2026-11-26 ([PIPELINE], (av2)): what the day files of the
          // archives KNOWN BROKEN #62 exposed hold (server/archiveDayCounts.ts)
          // — counts, days and public group codes; read-only, one file at a time.
          const q = req.query as Record<string, unknown>;
          return res.json(sanitizeDiag(await archiveDayCounts({ stream: q.stream, day: q.day, to: q.to, days: q.days, scan: q.scan })));
        }
        case "r2_archive": {
          // ADDED 2026-12-06 (owner addendum: "confirm uploads to voltrade-archive
          // are actually landing" before any storage-rule change): LISTs and reads
          // R2 itself and compares it with the offload and permanent-tier ledgers
          // (server/r2ArchiveVerify.ts). ?prefix= (archive/ or permanent/) or
          // ?key= (at most 5). Read-only; the bucket NAME only, never a credential.
          const q = req.query as Record<string, unknown>;
          return res.json(sanitizeDiag(await r2ArchiveProbe({ prefix: q.prefix, key: q.key })));
        }
        case "vessel_history": {
          // ADDED 2026-12-08 (Part 3 item 6 / sc-3): permanent vessel summaries by MMSI
          // (server/vesselHistory.ts) — bounded (5 MMSIs x 60 days), read-only, one day at a time.
          const q = req.query as Record<string, unknown>;
          return res.json(sanitizeDiag(await vesselHistoryProbe({ mmsi: q.mmsi, from: q.from, to: q.to, points: q.points },
            { baseDir: archiveBaseDir(), client: getR2ProbeSource()?.client ?? null })));
        }
        case "github_gate2": {
          // ADDED 2026-11-12 ([PIPELINE]): read-only status of the weekly
          // in-process gate-2 test of github_org_engineering_momentum
          // (server/githubGate2.ts) — headline fields only.
          return res.json(sanitizeDiag(githubGate2Status()));
        }
        case "form4_completeness": {
          // ADDED 2026-11-17 ([PIPELINE]): read-only status of the nightly Form 4
          // archive completeness pass (server/edgarForm4Completeness.ts) — counts only.
          return res.json(sanitizeDiag(form4CompletenessStatus()));
        }
        case "loop_profile": {
          // ADDED 2026-11-21 ([REPAIR], measurement only — server/loopProfile.ts):
          // what was on the stack while the event loop was blocked. A plain
          // read answers the state and the last result; ?start=1 (optional
          // &seconds= 2-900, &sample_ms= 2-100) starts one bounded run of
          // V8's sampling profiler. VOLTRADE_LOOP_PROFILE=off refuses starts.
          if (String(req.query.start || "") === "1") {
            const r = startLoopProfile({ seconds: req.query.seconds, sampleMs: req.query.sample_ms });
            const st = loopProfileStatus();
            if (r.started) audit("LOOP-PROFILE", `CPU profile of the event loop started: ${st.seconds} s, one sample every ${st.sample_ms} ms, until ${st.ends_at} (read /api/diag/loop_profile after that)`);
            return res.json(sanitizeDiag({ probe: "loop_profile", started: r.started, reason: r.reason, ...st }));
          }
          return res.json(sanitizeDiag({ probe: "loop_profile", ...loopProfileStatus() }));
        }
        case "xbrl_frames": {
          // The nightly SEC XBRL fundamentals read: its markers, the last
          // night's per-frame counts and errors, free space. Read-only.
          return res.json(sanitizeDiag(xbrlFramesStatus()));
        }
        case "filings13f_completeness": {
          // ADDED 2026-11-19 ([PIPELINE]): read-only status of the nightly 13F
          // archive completeness pass (server/edgar13fCompleteness.ts) — counts only.
          return res.json(sanitizeDiag(filings13fCompletenessStatus()));
        }
        case "edgar_poll": {
          // ADDED 2026-11-17 ([PIPELINE]): read-only health of the Form 4, 13F
          // and 8-K pollers (server/edgarPollHealth.ts) — counters and times only.
          return res.json(sanitizeDiag(edgarPollHealthStatus()));
        }
        case "event_study": {
          // ADDED 2026-11-06 ([RESEARCH]): read-only status of the weekly re-run of
          // the pre-registered event-reaction study on the delisting-inclusive
          // panel (server/eventStudy.ts) — aggregates only, no network/Python.
          return res.json(sanitizeDiag(eventStudyStatus()));
        }
        case "heartbeats": {
          // ADDED 2026-10-27 (Phase 3 "no silent failures"): every scheduled
          // job's last start/finish/status vs its registered cadence, grace and
          // window (server/jobHeartbeat.ts JOB_REGISTRY), the overall verdict
          // and the failing jobs. Read-only (one JSON file on the volume); the
          // external watchdog routine polls this. No query parameters.
          const hb = jobHeartbeatReport();
          return res.json(sanitizeDiag({ probe: "heartbeats", ...hb, persistError: heartbeatStore().lastWriteError() }));
        }
        case "squeeze_gex": {
          // ADDED 2026-10-29 (Edge P1 shadow stream); since 2026-11-06 a STATUS
          // of the in-memory read of SqueezeMetrics' file (nothing of it is
          // stored) — see server/squeezeGex.ts. Read-only.
          return res.json(sanitizeDiag(squeezeReport()));
        }
        case "gamma": {
          // ADDED 2026-11-06 (Edge P1 short-premium filter): dealer_gamma.py's
          // last state + recent skips — see server/dealerGamma.ts. Read-only.
          const dgDir = dealerGammaDataDir();
          return res.json(sanitizeDiag(dealerGammaProbeBody(readDealerGammaState(dgDir), readDealerGammaDecisions(dgDir), squeezeReport())));
        }
        default:
          return res.status(404).json({ error: "unknown probe", probes: DIAG_PROBES });
      }
    } catch (e: any) {
      const msg = String(e?.message || e);
      // FOUND 2026-09-22 (scheduled-routine session), KNOWN BROKEN #44:
      // Dockerfile (FROZEN PATH) only COPYs *.py / strategies/ / alphadesk/
      // into the runtime image — scripts/ is never shipped, so ANY diag
      // probe that imports a scripts/*.py module (insider_cusum_gate2 is
      // the first, but not necessarily the last) fails here with a raw
      // ModuleNotFoundError traceback that gives no hint why. Confirmed,
      // not guessed: only surfaces this note when the missing module name
      // really does exist under scripts/ but not at repo root, so this
      // can't misfire on an unrelated import error. Full root-cause and
      // the proposed one-line Dockerfile fix are in research/wishlist.md
      // (human approval needed — Dockerfile is FROZEN PATHS).
      const missing = /ModuleNotFoundError: No module named '([\w.]+)'/.exec(msg)?.[1];
      if (missing && !fs.existsSync(`${missing}.py`) && fs.existsSync(`scripts/${missing}.py`)) {
        return res.status(500).json({
          error: sanitizeDiag(msg),
          known_broken: "scripts/ is not copied into the production Docker image (Dockerfile is FROZEN PATHS) — " +
            `'${missing}' lives under scripts/, which this runtime never receives. See KNOWN BROKEN #44, ` +
            "research/open_questions.md and the Dockerfile proposal in research/wishlist.md.",
        });
      }
      return res.status(500).json({ error: sanitizeDiag(msg) });
    }
  });

  /** The instrument's last price for the manual order's size check: a stock's latest trade (IEX, the feed this
   *  account's data plan serves), an option's quoted mid per share. null when the broker has none: the caller refuses. */
  async function manualOrderPrice(symbol: string): Promise<number | null> {
    if (isOptionSymbol(symbol)) return optionPriceFromQuote(await posKillOptionQuote(symbol));
    try {
      const r = await fetch(`https://data.alpaca.markets/v2/stocks/${encodeURIComponent(symbol)}/trades/latest?feed=iex`, {
        headers: { "APCA-API-KEY-ID": ALPACA_KEY, "APCA-API-SECRET-KEY": ALPACA_SECRET },
        signal: AbortSignal.timeout(8000),
      });
      if (!r.ok) { console.warn(`[bot] manual order price ${symbol}: HTTP ${r.status}`); return null; }
      return stockPriceFromLatestTrade(await r.json());
    } catch (err) {
      console.warn(`[bot] manual order price ${symbol} failed: ${err instanceof Error ? err.message : String(err)}`);
      return null;
    }
  }

  // Place a trade (manual or from bot signals)
  app.post("/api/bot/trade", requireOwner, async (req, res) => {
    if (state.killSwitch) return res.status(400).json({ error: "Kill switch is ON" });
    const { ticker, side, qty, type = "market" } = req.body || {};
    if (!ticker || !side || !qty) return res.status(400).json({ error: "ticker, side, qty required" });

    // ENTRY CHECKS before a manual BUY ([REPAIR] 2026-11-25, server/manualOrderCheck.ts): the order is valued at
    // quantity x the instrument's OWN last price (it was quantity x account equity / 100, a "rough estimate" that
    // priced every share at about $876), and a buy whose price or account reading is missing is refused (it used to
    // be sent unchecked). A sell on this route can only reduce a held long (the no-shorting rule below), so the
    // position-size and daily-loss entry rules are not applied to it: they used to refuse exits.
    if (isManualEntry(side)) {
      const sym = String(ticker).toUpperCase();
      let portfolioValue: number = NaN;
      let orderValue: number | null = null;
      try {
        const acct = await alpaca("/v2/account");
        portfolioValue = parseFloat(acct.portfolio_value);
        orderValue = manualOrderValue(qty, await manualOrderPrice(sym), isOptionSymbol(sym));
      } catch (err: any) { console.error("[bot] manual order size check:", err?.message || err); }
      const blocker = sizeCheckBlocker(sym, portfolioValue, orderValue);
      if (blocker) {
        audit("BLOCKED", `Manual BUY ${qty} ${sym} not sent: ${blocker}`);
        return res.status(400).json({ error: blocker });
      }
      const check = await checkTradeAllowed(portfolioValue, orderValue as number);
      if (!check.allowed) {
        audit("BLOCKED", `Trade rejected: ${check.reason}`);
        return res.status(400).json({ error: check.reason });
      }
    }

    try {
      // ══ HARD BLOCK: No stock shorting via manual API (PR #53) ══════════
      let orderSide = side;
      if (side === "short" || side === "sell") {
        // Check if this is a close (user holds a long position) or a new short
        try {
          const posCheck = await alpaca(`/v2/positions/${ticker.toUpperCase()}`);
          if (posCheck && posCheck.side === "long") {
            orderSide = "sell"; // Closing a long position — allowed
          } else {
            return res.status(400).json({ error: "Stock shorting is disabled. Use options for bearish plays." });
          }
        } catch {
          // No existing position — this would be a short sale. Block it.
          return res.status(400).json({ error: "Stock shorting is disabled. Use options for bearish plays." });
        }
      }
      const order = await alpaca("/v2/orders", {
        method: "POST",
        body: JSON.stringify({
          symbol: ticker.toUpperCase(),
          qty: String(qty),
          side: orderSide,
          type,
          time_in_force: "day",
        }),
      });
      // DAILY LINE 2026-11-05: fill-ledger row after the POST (options only; never throws)
      ledgerOptionOrder(order, ticker.toUpperCase(), orderSide, Number(qty) || 0, "bot.ts:/api/bot/trade");
      audit("TRADE", `${side.toUpperCase()} ${qty} ${ticker} @ ${type}`);
      notify("trade", `${side.toUpperCase()} ${qty} ${ticker} @ ${type}`);
      // STALE-ORDER-SWEEP FIX (KNOWN BROKEN #32 continuation, manual API
      // route): a `type` other than "market" (e.g. a caller-specified
      // "limit") can rest unfilled — register it so sweepStaleOrders()
      // (tier1Reflex, every ~45s) can free it, matching every other
      // order-submission site's fix. A market order fills immediately and
      // gains nothing from tracking, so it's skipped like the file's other
      // market-order-only sites (TIME-EXIT, CC-UNWIND).
      if (order?.id && type !== "market") {
        openOrders.push({
          orderId: order.id,
          ticker: ticker.toUpperCase(),
          score: 0,
          placedAt: Date.now(),
          side: orderSide,
          qty: Number(qty) || 0,
          limitPrice: Number(order.limit_price) || 0,
          isExit: orderSide === "sell",
        });
      }
      res.json(order);
    } catch (e: any) {
      res.status(500).json({ error: e.message });
    }
  });

  // Close a position
  app.post("/api/bot/close", requireOwner, async (req, res) => {
    const { ticker } = req.body || {};
    if (!ticker) return res.status(400).json({ error: "ticker required" });
    try {
      await alpaca(`/v2/positions/${String(ticker).toUpperCase()}`, { method: "DELETE" });
      removePositionFromMonitor(String(ticker).toUpperCase());
      audit("CLOSE", `Closed position in ${ticker}`);
      notify("trade", `Position closed: ${ticker}`);
      res.json({ ok: true });
    } catch (e: any) {
      res.status(500).json({ error: e.message });
    }
  });

  // ── Chart data from Alpaca ──────────────────────────────────────────────────
  app.get("/api/bot/bars/:ticker", requireOwner, async (req, res) => {
    const { ticker } = req.params;

    // Detect OCC option symbols (e.g., XLK260424P00149000) and return empty bars
    const tickerStr = String(ticker).toUpperCase();
    if (isOptionSymbol(tickerStr)) {
      return res.json({ bars: [], ticker: tickerStr, timeframe: "1Day", isOptionSymbol: true });
    }

    const timeframe = (String(req.query.timeframe || "1Day")) || "1Day";
    const limit = parseInt(String(req.query.limit || "200")) || 200;

    // Map timeframe to Alpaca format
    const tfMap: Record<string, string> = {
      "1Min": "1Min", "5Min": "5Min", "15Min": "15Min", "1Hour": "1Hour",
      "1Day": "1Day", "1Week": "1Week",
    };
    const tf = tfMap[timeframe] || "1Day";

    try {
      // 2026-07-20/27 [REPAIR]: the sip feed param is rejected by this
      // account's data subscription. BARS specifically also reject
      // delayed_sip — HTTP 400 "invalid feed: delayed_sip" (live evidence
      // 2026-07-18, compiled in alpaca_feed.py bars_feed(): delayed_sip is
      // a real-time-tape delay concept, not a bars-endpoint feed value).
      // iex is the always-accepted value for bars, per that precedent.
      // A chart that names its first day tries the consolidated tape first (chartBarsQueries).
      let r!: Awaited<ReturnType<typeof fetch>>;
      let data!: Awaited<ReturnType<Response["json"]>>;
      for (const query of chartBarsQueries(tf, limit, req.query.start, Date.now(), process.env.ALPACA_DATA_FEED)) {
        r = await fetch(`https://data.alpaca.markets/v2/stocks/${tickerStr}/bars?${query}`, {
          headers: {
            "APCA-API-KEY-ID": ALPACA_KEY,
            "APCA-API-SECRET-KEY": ALPACA_SECRET,
          },
        });
        data = await r.json();
        if (r.ok) break;
      }
      // 2026-10-21: an Alpaca error used to come back as `{bars: []}` — an
      // empty chart with no explanation. The chart now shows the message.
      if (!r.ok) {
        const msg = data && typeof data === "object" && typeof data.message === "string" ? data.message : `HTTP ${r.status}`;
        return res.status(502).json({ error: `Alpaca bars ${r.status}: ${msg}`, ticker: String(ticker).toUpperCase(), timeframe: tf });
      }
      const bars = (data.bars || []).map((b: any) => ({
        time: Math.floor(new Date(b.t).getTime() / 1000),
        open: b.o,
        high: b.h,
        low: b.l,
        close: b.c,
        volume: b.v,
      }));
      res.json({ bars, ticker: String(ticker).toUpperCase(), timeframe: tf });
    } catch (e: any) {
      res.status(500).json({ error: e.message });
    }
  });

  // Report and dividend days for the stock page's chart (stockDates.ts). Display only.
  app.get("/api/bot/chart-dates/:ticker", requireOwner, async (req, res) => {
    const sym = String(req.params.ticker).toUpperCase();
    if (!/^[A-Z][A-Z0-9.]{0,7}$/.test(sym)) return res.status(400).json({ error: "not a stock symbol" });
    res.json(await stockDates(sym, { "APCA-API-KEY-ID": ALPACA_KEY, "APCA-API-SECRET-KEY": ALPACA_SECRET }));
  });

  // ── Daemon health (OPT 2026-04-20) ─────────────────────────────────────────
  // Returns { alive, rss_mb, uptime_seconds } if daemon is running, or
  // { alive: false, reason: "..." } if down. Useful for monitoring.
  app.get("/api/daemon/health", requireOwner, async (_req, res) => {
    if (!DAEMON_ENABLED) {
      return res.json({ alive: false, reason: "Daemon disabled via env" });
    }
    try {
      const r = await pythonRpc("health", {});
      if (r.status === "ok") {
        res.json({ alive: true, ...r.result });
      } else {
        res.json({ alive: false, reason: r.error_message || "unknown" });
      }
    } catch (e: any) {
      res.json({ alive: false, reason: e.message });
    }
  });

  // (2026-11-25, owner: "if the old monitoring routes dont work get rid of them") /api/monitoring/overview,
  // /tier-pnl and /drawdown are REMOVED. No page read them, and what they reported was wrong or unreadable: the
  // overview's losing streak and day loss came from two files nothing writes (always 0), tier-pnl added per-trade
  // percentages whatever each trade's size, drawdown measured from one peak with -20 written in. The page reads the
  // real figures through /api/bot/safety-limits, /api/bot/status, /api/ml/status and the sleeve ledger.
  // Cache inventory — for operational visibility
  app.get("/api/monitoring/caches", requireOwner, async (_req, res) => {
    try {
      const cacheCall = await pythonCall(
        "cache_inventory", {},
        `python3 -c "
import os, json, glob
result = []
for pattern in ['/tmp/voltrade_*.json', '/tmp/voltrade_alt_cache/*.json']:
    for f in glob.glob(pattern):
        try:
            size = os.path.getsize(f)
            age = (os.path.getmtime(f))
            result.append({'path': f, 'size_kb': round(size/1024, 1)})
        except: pass
result.sort(key=lambda x: -x['size_kb'])
print(json.dumps(result[:20]))
"`,
        { timeout: 5000 }
      );
      res.json({ caches: cacheCall.success ? cacheCall.result : [] });
    } catch (e: any) {
      res.status(500).json({ error: e?.message?.slice(0, 200) });
    }
  });

  // ── Market status ───────────────────────────────────────────────────────────
  app.get("/api/bot/market-status", async (_req, res) => {
    try {
      const clock = await alpaca("/v2/clock");
      res.json({
        isOpen: clock.is_open,
        nextOpen: clock.next_open,
        nextClose: clock.next_close,
        timestamp: clock.timestamp,
      });
    } catch (e: any) {
      res.status(500).json({ error: e.message });
    }
  });

  // ── AI Signals ────────────────────────────────────────────────────────────
  const signals: Array<{
    ticker: string; action: string; reason: string;
    confidence: number; timestamp: string; type: string;
    // Ranked-pick extras (set by the Tier-2 ranking path; typing only).
    rank?: number; factors?: unknown; factor_strength?: unknown;
    sector_clash?: unknown; sector?: string; tiebreak_score?: unknown;
  }> = [];

  // A6 (2026-11-03, server/daemonRouting.ts): the one per-ticker analysis
  // call. `python3 analyze.py <T> --mode=scan` runs analyze_ticker() in a
  // fresh interpreter (numpy/pandas/scipy/yfinance imported per ticker); the
  // daemon's "analyze_ticker" route runs analyze.analyze_ticker_rpc — the same
  // function that CLI prints — in the resident process. The fresh interpreter
  // runs only when the daemon never ran the call (socket down / busy / route
  // missing) or VOLTRADE_RESEARCH_VIA_DAEMON=0; never after a daemon timeout
  // or in-method error (the same no-second-run rule as the Tier-1 sync). Same
  // 30 s budget on both paths. null = the subprocess printed nothing.
  async function analyzeTickerJson(ticker: string): Promise<AnalyzeTickerJson | null> {
    if (researchViaDaemon()) {
      const rpc = classifyRpc(await pythonRpc("analyze_ticker", { symbol: ticker }, RESEARCH_ANALYZE_TIMEOUT_MS));
      if (rpc.kind === "ok") return (rpc.result ?? null) as AnalyzeTickerJson | null;
      if (!rpcMayFallBack(rpc)) throw new Error(`daemon analyze_ticker ${ticker} ${rpc.kind}: ${rpc.message}`);
    }
    const { stdout } = await execPythonSerialized(
      `python3 "${path.resolve("analyze.py")}" "${ticker}" --mode=scan`,
      { timeout: RESEARCH_ANALYZE_TIMEOUT_MS },
    );
    return stdout.trim() ? (JSON.parse(stdout.trim()) as AnalyzeTickerJson) : null;
  }

  // Generate signals for a list of tickers
  async function generateSignals(tickers: string[]) {
    for (const ticker of tickers) {
      try {
        const raw = await analyzeTickerJson(ticker);
        if (!raw) continue;

        // Score the signal
        const vrp = raw.vrp ?? 0;
        const rec = raw.recommendation;
        const edge = raw.edge_factors;

        let action = "HOLD";
        let reason = "";
        let confidence = 50;
        let type = "neutral";

        // VRP signal
        if (vrp > 5) {
          action = "SELL OPTIONS";
          reason = `IV is ${vrp.toFixed(1)}% above realized vol — options are overpriced. Sell premium.`;
          confidence = Math.min(90, 50 + vrp * 3);
          type = "sell";
        } else if (vrp < -3) {
          action = "BUY OPTIONS";
          reason = `IV is ${Math.abs(vrp).toFixed(1)}% below realized vol — options are cheap. Buy for upside.`;
          confidence = Math.min(85, 50 + Math.abs(vrp) * 3);
          type = "buy";
        }

        // Override with recommendation if available
        if (rec?.action && rec.action !== "WAIT") {
          action = rec.action;
          reason = rec.reasoning || reason;
          confidence = rec.signal?.includes("🚀") ? 80 : rec.signal?.includes("⚠️") ? 40 : 60;
          type = rec.action.toLowerCase().includes("buy") ? "buy" : rec.action.toLowerCase().includes("sell") ? "sell" : "neutral";
        }

        // Squeeze boost
        if ((edge?.squeeze_score ?? 0) > 70) {
          reason += ` | SQUEEZE ALERT: ${edge?.squeeze_desc}`;
          confidence = Math.min(95, confidence + 15);
        }

        if (action !== "HOLD" && confidence > 45) {
          // Remove old signal for this ticker
          const idx = signals.findIndex(s => s.ticker === ticker);
          if (idx >= 0) signals.splice(idx, 1);

          signals.unshift({
            ticker,
            action,
            reason,
            confidence: Math.round(confidence),
            timestamp: new Date().toISOString(),
            type,
          });

          // Keep max 20 signals
          if (signals.length > 20) signals.length = 20;

          audit("SIGNAL", `${action} ${ticker} (${Math.round(confidence)}% confidence)`);
        }
      } catch (err: any) { console.error("[bot]", err?.message || err); }
    }
  }

  // Signals endpoint — RETIRED 2026-11-06: GET /api/bot/signals now serves the
  // signal attribution table (registered above, server/signals.ts). This
  // handler returned the in-memory per-ticker `signals` list; no client, script
  // or test read it (grep of client/, scripts/, server/), and the earlier
  // registration already won every request (Express matches the first route).

  // Manual signal refresh
  app.post("/api/bot/refresh-signals", requireOwner, async (_req, res) => {
    const topTickers = ["SPY", "QQQ", "AAPL", "TSLA", "NVDA", "MSFT", "AMZN", "META", "AMD", "GOOGL"];
    audit("REFRESH", "Generating fresh signals for top 10 tickers...");
    await generateSignals(topTickers);
    res.json({ ok: true, count: signals.length });
  });

  // ── Backtesting ───────────────────────────────────────────────────────────
  app.post("/api/bot/backtest", requireOwner, async (req, res) => {
    const { ticker = "SPY", strategy = "all", years = 3 } = req.body || {};
    const scriptPath = path.resolve("backtest.py");

    try {
      audit("BACKTEST", `Running ${strategy} on ${ticker} (${years}yr)`);
      const { stdout } = await execPythonSerialized(
        `python3 "${scriptPath}" "${ticker}" "${strategy}" "${years}"`,
        { timeout: 120000 }
      );
      const result = JSON.parse(stdout.trim());
      audit("BACKTEST", `Complete — ${result.results?.length || 0} strategies tested`);
      res.json(result);
    } catch (e: any) {
      res.status(500).json({ error: e.message });
    }
  });

  // ── Smart Execution Engine ──────────────────────────────────────────────────

  // Morning queue: trades discovered after-hours, executed at 9:30am market open
  interface QueuedTrade {
    ticker: string;
    side: string;
    shares: number;
    price: number;
    score: number;
    reasons: string[];
    trade_type: string;
    recommendation?: string;
    rec_reasoning?: string;
    position_value: number;
    queuedAt: string;
    vrp?: number;
    // Carried through from the Python scan result's trade dict via spread.
    volume?: number;
    instrument?: string;
    stop_loss?: number; // the sizing stop — a scale-in plan's thesis stop (2026-11-06)
  }
  const morningQueue: QueuedTrade[] = [];

  // Track open orders so we can sweep stale ones
  interface TrackedOrder {
    orderId: string;
    ticker: string;
    score: number;
    placedAt: number; // epoch ms
    side: string;
    qty: number;
    limitPrice: number;
    // STALE-ORDER-SWEEP FIX (KNOWN BROKEN #32, exit-side half): exit orders
    // (scale-out/stop-loss/take-profit/time-stop) are pushed here too so
    // sweepStaleOrders() can free a resting exit limit that never fills —
    // but replaceIfBetter() exists only to cancel a weak ENTRY to make room
    // for a better one, and every exit is pushed with score: 0 (no natural
    // score in scope), which would make it look like the "weakest" entry to
    // sacrifice for buying power that cancelling a SELL order never actually
    // frees. isExit marks these so replaceIfBetter can exclude them.
    isExit?: boolean;
    // KNOWN BROKEN #35 (half two, fill-recording contract): everything
    // buildExitFillPayload() needs EXCEPT fillPrice/qty, which are only
    // known once Alpaca confirms a real fill — see sweepStaleOrders()'s
    // resolvePendingExitFill(). Recording at submit time (the pre-fix
    // behavior) wrote a synthetic-price ML feedback record even for a
    // resting extended-hours limit that never filled, or one that filled
    // at a different price than the WS `current` snapshot used as
    // fillPrice — on exactly the worst-drawdown trades (POS-KILL)
    // specifically. Absent on non-exit orders and anything not yet
    // migrated to this contract.
    pendingExitFill?: Omit<ExitFillArgs, "fillPrice" | "qty">;
    // [RULE-REVIEW] 2026-10-27 (REAL BROKER FILLS): the entry-side twin of
    // pendingExitFill. Everything buildEntryFillPayload() needs except the
    // broker-confirmed fillPrice/qty; resolvePendingEntryFill() records the
    // entry once Alpaca reports a fill. A resting limit that is later
    // cancelled unfilled therefore writes no phantom entry record.
    pendingEntryFill?: Omit<EntryFillArgs, "fillPrice" | "qty">;
    // CSP SWEEP/RESUBMIT LOOP FIX 2026-10-13: set only by the tier
    // dispatcher's SELL_CSP branch — the underlying whose cash-secured put
    // this order opens. When sweepStaleOrders() confirms the cancel it
    // records this underlying in sweptCspAt so the dispatcher stops
    // re-submitting the same non-marketable limit every scan.
    cspUnderlying?: string;
    // RESTING MULTI-LEG ORDERS (2026-11-06): a multi-leg entry (an mleg order:
    // one id for the whole structure; `ticker` is its underlying). The mid-first
    // ladder re-prices it by replace, so the sweep follows replaced_by to the
    // order working now before it cancels or drops it.
    mleg?: boolean;
  }
  const openOrders: TrackedOrder[] = [];

  // ENTRY SHADOW MODE (2026-10-28, server/entryShadow.ts + entry_shadow.py):
  // sleeve+ticker pairs shadow-entered today (emulates "already holding" and
  // rate-limits the SHADOW-ENTRY audit line to one per ticker per day).
  const shadowEntryBook = new ShadowEntryBook();
  function noteShadowEntry(e: NodeShadowEntry, sink: NodeShadowEntry[] | null): void {
    if (sink) sink.push(e);
    if (shadowEntryBook.add(e.sleeve, e.ticker, Date.now(), e)) audit("SHADOW-ENTRY", shadowEntryAuditLine(e));
  }
  // One shadow-log write per loop for the would-be stock/ETF entries Node
  // gated (options opens are recorded by the Python gate they pass through).
  // Measurement only: no order is placed either way, and a failure is audited.
  async function flushShadowEntries(entries: NodeShadowEntry[], where: string): Promise<void> {
    if (entries.length === 0) return;
    const shadowTmpPath = `/tmp/entry_shadow_${Date.now()}.json`;
    try {
      fs.writeFileSync(shadowTmpPath, JSON.stringify({ entries }));
      const logged = await pythonCall(
        "entry_shadow_record",
        { entries },
        `python3 -c "import json, sys; sys.path.insert(0, '.'); from entry_shadow import record_node_entries; d = json.load(open('${shadowTmpPath}')); print(json.dumps(record_node_entries(d['entries'])))"`,
        { timeout: 20000 }
      );
      if (!logged.success || logged.result?.error) {
        audit("SHADOW-ENTRY", `${where}: ${entries.length} would-be entr${entries.length === 1 ? "y" : "ies"} not recorded (no order placed either way): ${String(logged.result?.error || "failed").slice(0, 120)}`);
      }
    } catch (shadowErr) {
      audit("SHADOW-ENTRY", `${where}: shadow record failed (no order placed either way): ${(shadowErr instanceof Error ? shadowErr.message : String(shadowErr)).slice(0, 120)}`);
    } finally {
      try { fs.unlinkSync(shadowTmpPath); } catch (unlinkErr) { console.warn(`[entry-shadow] temp file not removed: ${shadowTmpPath}`); }
    }
  }

  // ── Per-Ticker Order Attempt Counter (Fix 2026-04-10, relaxed 2026-04-13) ─
  // Originally set to 3 to prevent the ELAB retry-loop bug (10 canceled orders
  // per scan cycle). Raised to 10 because the hard cap of 3 was blocking
  // legitimate re-entries throughout the day — other protections (spread filter,
  // limit orders, stale-order sweeper, stop cooldowns, circuit breakers) now
  // prevent the original churn problem. The counter resets daily at 4am ET.
  // NOTE: This only gates new ENTRY orders. Exits (stops, TP, time stops) use
  // the WebSocket handler and are never blocked by this counter.
  const MAX_ORDER_ATTEMPTS_PER_TICKER = 10;
  let orderAttemptCounts: Record<string, number> = {};

  // ── Stale Order Sweeper ──────────────────────────────────────────────────
  const STALE_ORDER_MINUTES = 12; // cancel unfilled limits after 12 minutes
  // CSP SWEEP/RESUBMIT LOOP FIX 2026-10-13: after sweepStaleOrders() cancels
  // an unfilled SELL_CSP limit, the tier dispatcher skips that underlying for
  // this long. Reason: live 2026-10-12 the dispatcher re-submitted the same
  // non-marketable limit on the same underlying every scan (51 canceled
  // orders in a day) — a submit/cancel loop that never settles and churns an
  // options slot. Expected effect: at most one CSP attempt per underlying per
  // hour once a limit has proven non-marketable; no change to fills that do
  // happen. Reset daily alongside orderAttemptCounts.
  const SWEPT_CSP_COOLDOWN_MINUTES = 60;
  let sweptCspAt: Record<string, number> = {};

  // KNOWN BROKEN #35 (half two, MEASUREMENT INTEGRITY — fill-recording
  // contract): resolve a tracked exit order's real outcome from Alpaca
  // before the caller drops it from openOrders, and record the ML feedback
  // fill ONLY on a confirmed "filled" status, at the CONFIRMED
  // filled_avg_price/filled_qty — never at the WS `current` price snapshot
  // taken at submit time. Returns true once the order's fate is known
  // (recorded-if-filled, or genuinely not filled — either way safe to drop
  // from openOrders); returns false only when the status query itself
  // failed, so the caller can leave the entry tracked for the next sweep
  // instead of silently losing the fill.
  // [RULE-REVIEW] 2026-10-27 (REAL BROKER FILLS): resolve a tracked ENTRY
  // order. Records the entry feedback record at Alpaca's confirmed
  // filled_avg_price/filled_qty once the order is terminal (a partial fill
  // that was then cancelled records its filled part). Returns false while
  // the order can still fill or the status query failed, so the caller keeps
  // it tracked; true once its fate is known (recorded, or nothing filled).
  async function resolvePendingEntryFill(tracked: TrackedOrder): Promise<boolean> {
    if (!tracked.pendingEntryFill) return true;
    try {
      const final = await alpaca(`/v2/orders/${tracked.orderId}`);
      if (!isTerminalOrderStatus(final?.status)) return false;
      const fill = confirmedEntryFill(final);
      if (fill) {
        recordEntryFill(buildEntryFillPayload({
          ...tracked.pendingEntryFill,
          qty: fill.qty,
          fillPrice: fill.price,
          orderStatus: String(final.status),
        }));
      }
      return true;
    } catch {
      return false;
    }
  }

  // Record an entry now if Alpaca already reports it terminal (filled, or a
  // partial fill then cancelled), else attach the payload to the tracked
  // order so the sweep records it at the real fill. `order` is whatever
  // order object the caller already holds (POST response or status GET).
  function settleEntryFill(orderId: string, order: AlpacaOrderFill | null, args: Omit<EntryFillArgs, "fillPrice" | "qty">) {
    const status = String(order?.status || "");
    if (isTerminalOrderStatus(status)) {
      const fill = confirmedEntryFill(order);
      if (fill) {
        recordEntryFill(buildEntryFillPayload({ ...args, qty: fill.qty, fillPrice: fill.price, orderStatus: status }));
      }
      return;
    }
    const tracked = openOrders.find(o => o.orderId === orderId);
    if (tracked) {
      tracked.pendingEntryFill = args;
      return;
    }
    audit("FILL-TRACK-WARN", `${args.ticker}: order ${orderId} is not tracked — its entry fill cannot be recorded`);
  }

  async function resolvePendingExitFill(tracked: TrackedOrder): Promise<boolean> {
    if (!tracked.pendingExitFill) return true;
    try {
      const final = await alpaca(`/v2/orders/${tracked.orderId}`);
      if (final?.status === "filled") {
        recordExitFill(buildExitFillPayload({
          ...tracked.pendingExitFill,
          qty: Number(final.filled_qty) || tracked.qty,
          fillPrice: Number(final.filled_avg_price) || tracked.limitPrice,
        }));
      }
      // Any other terminal status (canceled/expired/rejected) — no fill
      // happened, nothing to record.
      return true;
    } catch {
      return false;
    }
  }

  // RESTING MULTI-LEG ORDERS (2026-11-06): the mid-first ladder re-prices an
  // mleg entry by replace (a new order id per step), so the sweep acts on the
  // order working now. True when the tracked id moved; a failed read keeps it.
  async function followMlegOrder(tracked: TrackedOrder): Promise<boolean> {
    try {
      const current = await followReplacements(tracked.orderId, (id) => alpaca(`/v2/orders/${id}`));
      if (current === tracked.orderId) return false;
      tracked.orderId = current;
      return true;
    } catch (err: unknown) {
      console.warn(`[sweep] mleg order ${tracked.orderId}: replacement not followed this pass: ${err instanceof Error ? err.message : String(err)}`);
      return false;
    }
  }

  async function sweepStaleOrders() {
    if (openOrders.length === 0) return;

    const now = Date.now();
    const staleThreshold = STALE_ORDER_MINUTES * 60 * 1000;
    const toCancel: TrackedOrder[] = [];

    for (const tracked of openOrders) {
      if (now - tracked.placedAt > staleThreshold) {
        toCancel.push(tracked);
      }
    }

    for (const stale of toCancel) {
      try {
        if (stale.mleg) await followMlegOrder(stale);   // cancel the ladder's current order, not a replaced one
        await alpaca(`/v2/orders/${stale.orderId}`, { method: "DELETE" });
        audit("SWEEP", `Cancelled stale order: ${stale.side.toUpperCase()} ${stale.qty} ${stale.ticker} (unfilled for ${STALE_ORDER_MINUTES}+ min, score ${stale.score}) — buying power freed`);
        if (stale.cspUnderlying) sweptCspAt[stale.cspUnderlying] = Date.now();
        // A partly filled entry keeps its filled shares: record them before
        // the order is dropped (REAL BROKER FILLS, 2026-10-27).
        if (!(await resolvePendingEntryFill(stale))) continue;
        // Remove from tracked list
        const idx = openOrders.findIndex(o => o.orderId === stale.orderId);
        if (idx >= 0) openOrders.splice(idx, 1);
        // Clear pendingExit so the position can be re-evaluated for exit
        if (monitoredPositions[stale.ticker]) {
          monitoredPositions[stale.ticker].pendingExit = false;
        }
      } catch (e: any) {
        // CSP SWEEP/RESUBMIT LOOP FIX 2026-10-13: Alpaca answers a successful
        // DELETE with 204 No Content, and alpaca() calls r.json() on every
        // 2xx — so the throw lands HERE after the cancel already succeeded,
        // and the SWEEP audit above never ran (live 2026-10-12: 0 SWEEP lines
        // vs 51 canceled orders). alpaca()'s request path is shared with order
        // POSTs and is left untouched; instead confirm the probable success
        // with a read-only status GET and write the audit on canceled.
        const cancel = await confirmCancelAfterDeleteError(e, () => alpaca(`/v2/orders/${stale.orderId}`));
        if (cancel.confirmed) {
          audit("SWEEP", `Cancelled stale order: ${stale.side.toUpperCase()} ${stale.qty} ${stale.ticker} (unfilled for ${STALE_ORDER_MINUTES}+ min, score ${stale.score}, status ${cancel.status}) — buying power freed`);
          if (stale.cspUnderlying) sweptCspAt[stale.cspUnderlying] = Date.now();
        }
        // Order may have already filled or been cancelled — resolve which
        // (KNOWN BROKEN #35 half two) before dropping it, so a real fill on
        // a just-cancelled-in-race order isn't silently lost.
        const resolved = await resolvePendingExitFill(stale);
        if (!resolved) continue; // status unknown this cycle — retry next sweep
        if (!(await resolvePendingEntryFill(stale))) continue;
        const idx = openOrders.findIndex(o => o.orderId === stale.orderId);
        if (idx >= 0) openOrders.splice(idx, 1);
        // Also clear pendingExit — if the order filled, the next sync will remove
        // the position entirely; if cancelled, we want to allow re-evaluation
        if (monitoredPositions[stale.ticker]) {
          monitoredPositions[stale.ticker].pendingExit = false;
        }
      }
    }

    // Also sync with Alpaca — remove tracked orders that Alpaca says are filled/cancelled
    try {
      const alpacaOrders = await alpaca("/v2/orders?status=open");
      const alpacaIds = new Set((alpacaOrders as any[]).map((o: any) => o.id));
      for (let i = openOrders.length - 1; i >= 0; i--) {
        const tracked = openOrders[i];
        if (alpacaIds.has(tracked.orderId)) continue;
        // a re-priced (replaced) mleg entry is still working under its new id: keep it tracked
        if (tracked.mleg && (await followMlegOrder(tracked)) && alpacaIds.has(tracked.orderId)) continue;
        // REAL BROKER FILLS (2026-10-27): an entry is recorded at its
        // confirmed fill before the order is dropped.
        if (!(await resolvePendingEntryFill(tracked))) continue;
        // KNOWN BROKEN #35 half two: confirm fill/no-fill before dropping.
        const resolved = await resolvePendingExitFill(tracked);
        if (resolved) openOrders.splice(i, 1); // Filled or cancelled externally
        // else: status unknown this cycle — leave tracked, retry next sweep
      }
    } catch (err: any) { console.error("[bot]", err?.message || err); }
  }

  // ── Score-Based Order Replacement ──────────────────────────────────────────
  async function replaceIfBetter(newTrade: any): Promise<boolean> {
    // Find the lowest-score open order — ENTRY orders only. Exit orders
    // (scale-out/stop-loss/take-profit/time-stop) are tracked in this same
    // list for sweepStaleOrders' benefit but are pushed with score: 0, which
    // would otherwise always look like the weakest entry; cancelling a SELL
    // exit order doesn't free the buying power a BUY entry needs anyway, and
    // it would strip a position's only protective order. See TrackedOrder.isExit.
    const entryOrders = openOrders.filter(o => !o.isExit);
    if (entryOrders.length === 0) return false;

    const weakest = entryOrders.reduce((a, b) => a.score < b.score ? a : b);

    // Only replace if new trade is significantly better (10+ points)
    if (newTrade.score <= weakest.score + 10) return false;

    try {
      await alpaca(`/v2/orders/${weakest.orderId}`, { method: "DELETE" });
      audit("REPLACE", `Cancelled ${weakest.ticker} (score ${weakest.score}) → replacing with ${newTrade.ticker} (score ${newTrade.score})`);
      const idx = openOrders.findIndex(o => o.orderId === weakest.orderId);
      if (idx >= 0) openOrders.splice(idx, 1);
      return true;
    } catch {
      return false;
    }
  }

  // ── Drawdown Kill Switch (Tier 1) ───────────────────────────────────────
  // REPAIR 2026-09-09 (KNOWN BROKEN #42 follow-up, live incident): this
  // block used to live ONLY inside executeMorningQueue(), which itself
  // only runs on the first market-open Tier-1 cycle of the day AND only
  // when morningQueue.length > 0 — so on any day with an empty morning
  // queue (or after that once-daily gate was already consumed), this
  // -10%-from-peak check never ran again for the rest of the day, despite
  // its own comment claiming "every Tier 1 cycle" and drawdownGuard.ts's
  // docs calling it "the live Tier-1 kill switch". Live evidence this
  // session: production equity sat at -17.9% below peak (equityPeak
  // $110,727.04, equity ~$90,800) for an extended period with ZERO
  // DRAWDOWN-KILL and ZERO EQUITY-READ-INVALID audit lines — the check
  // was simply never reached, even though it was already ~8 points past
  // its own -10% threshold. Extracted so tier1Reflex() can call it
  // unconditionally on every cycle, matching the mechanism's documented
  // intent. Behavior of the check itself is UNCHANGED — same
  // evaluateDrawdown() validated read, same -10% threshold, same
  // liquidate-on-kill mercy rule at -25%; only WHEN it runs changed.
  async function checkDrawdownKillSwitch(): Promise<{ equity: number; killed: boolean }> {
    const acct = await alpaca("/v2/account");

    // Max drawdown check on every Tier 1 cycle — VALIDATED reads only
    // (2026-07-07 incident: the old `parseFloat(acct.equity || "100000")`
    // let a garbage "0" through — computing as -100% — and fabricated
    // equity when the field was absent; see server/drawdownGuard.ts)
    const t1dd = evaluateDrawdown(acct.equity, state.equityPeak, state.maxDrawdownPct);
    if (!t1dd.valid) {
      audit("EQUITY-READ-INVALID", `tier1: equity=${JSON.stringify(acct.equity)} — drawdown eval skipped (no kill, no peak update)`);
    }
    const equity = t1dd.valid ? t1dd.equity! : state.equityPeak;
    if (t1dd.valid && t1dd.newPeak !== state.equityPeak) { state.equityPeak = t1dd.newPeak; saveEquityPeak(); }
    const t1Drawdown = t1dd.drawdownPct ?? 0;
    if (t1dd.valid && t1dd.kill && !state.killSwitch) {
      state.killSwitch = true;
      saveKillSwitch("drawdown-kill (tier1)");
      state.active = false;
      const msg = `MAX DRAWDOWN KILL SWITCH: Equity $${equity.toFixed(0)} is ${t1Drawdown.toFixed(1)}% below peak $${state.equityPeak.toFixed(0)}. ${DRAWDOWN_KILL_SUFFIX}`;
      audit("DRAWDOWN-KILL", msg);
      sendEmailAlert(DRAWDOWN_KILL_EMAIL_SUBJECT, msg);
      try { await alpaca("/v2/orders", { method: "DELETE" }); } catch {}

      // ═══════════════════════════════════════════════════════════════
      // ITEM 15 FIX 2026-04-20: Liquidate-all on deep drawdown
      // If user opted in via env var VOLTRADE_LIQUIDATE_ON_KILL=true AND
      // drawdown is at -25% or worse, force-close all positions rather
      // than just blocking new trades. Mercy rule for catastrophic losses.
      // ═══════════════════════════════════════════════════════════════
      if (process.env.VOLTRADE_LIQUIDATE_ON_KILL === "true" && t1Drawdown <= -25.0) {
        audit("LIQUIDATE-ALL", `Drawdown ${t1Drawdown.toFixed(1)}% <= -25% + VOLTRADE_LIQUIDATE_ON_KILL=true — closing all positions`);
        try {
          const allPositions = await alpaca("/v2/positions");
          if (Array.isArray(allPositions)) {
            for (const pos of allPositions) {
              try {
                const psym = pos.symbol || "";
                const pqty = Math.abs(parseInt(pos.qty || "0"));
                const pside = pos.side === "long" ? "sell" : "buy";
                if (pqty > 0) {
                  await alpaca("/v2/orders", {
                    method: "POST",
                    body: JSON.stringify({
                      symbol: psym, qty: String(pqty), side: pside,
                      type: "market", time_in_force: "day",
                    }),
                  });
                  audit("LIQUIDATE", `Closing ${psym} qty=${pqty} side=${pside}`);
                }
              } catch (closeErr: any) {
                audit("LIQUIDATE-ERROR", `${pos.symbol}: ${closeErr?.message?.slice(0, 100)}`);
              }
            }
          }
          sendEmailAlert("ALL POSITIONS LIQUIDATED", `Drawdown hit -25%, all positions closed per VOLTRADE_LIQUIDATE_ON_KILL=true`);
        } catch (liqErr: any) {
          audit("LIQUIDATE-FAIL", `Could not fetch positions: ${liqErr?.message?.slice(0, 100)}`);
        }
      }
      return { equity, killed: true };
    }
    return { equity, killed: false };
  }

  // ── Morning Queue Execution ────────────────────────────────────────────────
  // `equity` is the validated read checkDrawdownKillSwitch() already took
  // this same Tier-1 cycle — passed in rather than re-fetched so this
  // function does not need its own /v2/account call.
  async function executeMorningQueue(equity: number) {
    if (morningQueue.length === 0) return;
    // Safety net: checkDrawdownKillSwitch() already ran this cycle before
    // tier1Reflex calls this function, so state.killSwitch is current.
    if (state.killSwitch) return;

    // Filter out stale orders (queued more than 16 hours ago)
    const now = Date.now();
    const freshQueue = morningQueue.filter((t: any) => {
      const queuedTime = t.queuedAt ? new Date(t.queuedAt).getTime() : 0;
      const ageHours = (now - queuedTime) / 3600000;
      if (ageHours > 16) {
        audit("MORNING-STALE", `${t.ticker}: skipped — queued ${ageHours.toFixed(0)}h ago (max 16h)`);
        return false;
      }
      return true;
    });
    if (freshQueue.length < morningQueue.length) {
      audit("MORNING", `Dropped ${morningQueue.length - freshQueue.length} stale orders from queue`);
    }
    morningQueue.length = 0;
    morningQueue.push(...freshQueue);
    audit("MORNING", `Executing ${morningQueue.length} queued trades from the pre-market scans...`);

    // Sort by score descending — best picks first
    morningQueue.sort((a, b) => b.score - a.score);

    let slotsUsed = 0;
    const mqShadowEntries: NodeShadowEntry[] = [];

    try {
      const positions = await alpaca("/v2/positions");
      slotsUsed = Array.isArray(positions) ? positions.length : 0;
    } catch (err: any) { console.error("[bot]", err?.message || err); }
    // CASH RESERVE 2026-11-06: queued entries spend from the room above the reserve too.
    const mqPositions = await alpaca("/v2/positions").catch(() => []);
    const mqOrders = await alpaca("/v2/orders?status=open&nested=true").catch(() => []);   // nested: a resting mleg order's legs (its collateral)
    const mqReserve = await fetchReserveBudget(Array.isArray(mqPositions) ? mqPositions : [],
      Array.isArray(mqOrders) ? mqOrders : [], equity, "morning queue");

    // Track sectors of current positions for correlation check
    const positionSectors: Record<string, number> = {};
    try {
      const currentPos = await alpaca("/v2/positions");
      if (Array.isArray(currentPos)) {
        for (const p of currentPos) {
          // Simple sector mapping by first letter of symbol — will be refined by bot_engine
          const sym = p.symbol || "";
          positionSectors[sym] = 1;
        }
      }
    } catch (err: any) { console.error("[bot]", err?.message || err); }

    for (const trade of morningQueue) {
      if (state.killSwitch) break;
      if (slotsUsed >= MAX_POSITIONS) {
        audit("MORNING", `Max positions (${MAX_POSITIONS}) reached — skipping remaining queue`);
        break;
      }
      if (trade.position_value > equity * MAX_POSITION_SIZE * state.positionSizeMultiplier) {
        audit("MORNING-BLOCKED", `${trade.ticker}: Position too large`);
        continue;
      }

      // ══ ENTRY DECISION (audit §6.8 N2, 2026-10-27; replaces the PR #53
      // inline block) ══ An options-intended entry (trade_type "options", or
      // a bearish use_options setup) is dropped — the morning queue has no
      // options path, and the old block let an options-typed SELL through to
      // the stock order body as a naked short. Stock sell/short keeps PR
      // #53's convert-to-BUY; the submitted and monitored sides come from
      // the verdict. Decided before the gap check so a dropped entry costs
      // no snapshot fetch.
      const mqVerdict = decideMorningQueueEntry(trade);
      if (!mqVerdict.submit) {
        audit(mqVerdict.auditTag, mqVerdict.reason);
        continue;
      }
      if (mqVerdict.convertedFrom) {
        audit("SHORT-BLOCKED", `${trade.ticker}: side='${mqVerdict.convertedFrom}' blocked in morning queue — stock shorting disabled. Converting to BUY.`);
      }
      trade.side = mqVerdict.side;

      // ── Pre-market price check: verify price hasn't gapped more than 5% ──
      try {
        const { stdout: priceCheck } = await execPythonSerialized(
          // 2026-07-20 [REPAIR]: the sip feed param returned {message:...} on this
          // subscription, so this parsed 0 and the 5% overnight-gap guard
          // silently never fired. delayed_sip restores a real price (15-min
          // delayed — fine for detecting an overnight gap).
          `python3 -c "import requests,json,os; r=requests.get('https://data.alpaca.markets/v2/stocks/${trade.ticker}/snapshot?feed=delayed_sip', headers={'APCA-API-KEY-ID':os.environ.get('ALPACA_KEY',''),'APCA-API-SECRET-KEY':os.environ.get('ALPACA_SECRET','')}, timeout=5); d=r.json(); print(d.get('dailyBar',{}).get('c',0) or d.get('latestTrade',{}).get('p',0))"` ,
          { timeout: 8000 }
        );
        const currentPrice = parseFloat(priceCheck.trim());
        if (currentPrice > 0 && trade.price > 0) {
          const gapPct = Math.abs((currentPrice - trade.price) / trade.price) * 100;
          if (gapPct > 5) {
            audit("MORNING-GAP", `${trade.ticker}: Price gapped ${gapPct.toFixed(1)}% overnight (was $${trade.price}, now $${currentPrice}) — skipping to avoid bad fill`);
            continue;
          }
          // Update share count based on current price
          if (gapPct > 2) {
            trade.shares = Math.floor(trade.position_value / currentPrice);
            audit("MORNING-ADJUST", `${trade.ticker}: Price moved ${gapPct.toFixed(1)}%, adjusted qty to ${trade.shares} shares`);
          }
        }
      } catch (err: any) { console.error("[bot]", err?.message || err); }

      // CASH RESERVE 2026-11-06: fitted to the room above the regime's cash
      // reserve first (a trim lowers trade.shares; the qty guard below still runs).
      const mqFit = mqReserve.fitShares(Number(trade.price) || 0, Math.floor(trade.shares));
      noteReserve(String(trade.ticker), mqFit, mqReserve, "morning queue", Math.floor(trade.shares) * (Number(trade.price) || 0));
      if (mqFit.action === "block") continue;
      if (mqFit.action === "trim") trade.shares = mqFit.qty;
      mqReserve.spend(mqFit.value);

      // ALPHA AUDIT 2026-05-04 batch 5: guard against qty=0 orders.
      // When trade.position_value is small (e.g. $50) and currentPrice is
      // high (e.g. QQQ at $500+), Math.floor produces 0 shares. Submitting
      // qty:0 to Alpaca returns 422 "qty must be > 0" and trashes the
      // morning queue. This morning at 13:30:28Z we hit:
      //   MORNING-ERROR — Failed: QQQ — Alpaca 422: {"code":40010001,
      //                  "message":"qty must be > 0"}
      // Skip the trade gracefully instead of attempting an invalid order.
      const _qtyToSubmit = Math.floor(trade.shares);
      if (_qtyToSubmit < 1) {
        audit("MORNING-SKIP",
          `${trade.ticker}: skipped — computed qty=${_qtyToSubmit} ` +
          `(position_value=$${trade.position_value?.toFixed(2) ?? "?"}, ` +
          `price=$${trade.price?.toFixed(2) ?? "?"}). ` +
          `Position too small to buy a single share.`);
        continue;
      }

      // ENTRY SHADOW MODE (2026-10-28): a queued stock entry is logged, not
      // ordered, while the stocks sleeve is shadowed (gate before the POST).
      if (isEntryShadowed("stocks")) {
        noteShadowEntry({
          sleeve: "stocks", ticker: trade.ticker, source: "executeMorningQueue", side: mqVerdict.side,
          qty: _qtyToSubmit, price: trade.price || 0, notional: _qtyToSubmit * (trade.price || 0),
          score: trade.score || 0, relabel: false,
        }, mqShadowEntries);
        slotsUsed++;
        continue;
      }

      // KILL LATCH (2026-11-12, KNOWN BROKEN #51 residual): the loop-top check ran before this
      // trade's awaits (positions, the Python price check); re-read right before
      // the order, with the loop-top check's handling.
      if (state.killSwitch) break;

      // SCALE-IN BY THIRDS 2026-11-06 (server/scaleIn.ts): the first third now;
      // executeScaleInTranches places the other two when their conditions hold.
      const mqScaleIn = planScaleIn({ ticker: trade.ticker, qty: _qtyToSubmit, price: Number(trade.price) || 0,
        stopPrice: Number(trade.stop_loss) || 0, equity, score: trade.score, regime: lastScanResult?.cash_reserve?.regime ?? null,
        nowMs: Date.now(), etDate: etClock(Date.now()).etDate });
      const mqOrderQty = mqScaleIn.firstQty;

      try {
        const order = await alpaca("/v2/orders", {
          method: "POST",
          body: JSON.stringify({
            symbol: trade.ticker,
            qty: String(mqOrderQty),
            side: mqVerdict.side,
            ...getOrderParams(trade.price || 0), // Market during regular hours, limit during extended
          }),
        });
        registerScaleIn(mqScaleIn.plan, order?.id || null, mqScaleIn.reason);

        audit("MORNING-TRADE", `MARKET ${(trade.side || "BUY").toUpperCase()} ${mqOrderQty} ${trade.ticker} @ market | Score: ${trade.score} | Queued by a pre-market scan`);
        notify("trade", `Morning queue: ${(trade.side || "BUY").toUpperCase()} ${mqOrderQty} ${trade.ticker} (score: ${trade.score})`);

        // STALE-ORDER-SWEEP FIX (KNOWN BROKEN #32 continuation, morning-
        // queue): getOrderParams' 'new_entry' default is ALWAYS a DAY limit
        // order (never market, in or out of regular hours — see
        // orderParams.ts) — register it so sweepStaleOrders() (tier1Reflex,
        // every ~45s) can free it if it never fills, matching every other
        // entry-side fix already shipped for this item.
        if (order?.id) {
          openOrders.push({
            orderId: order.id,
            ticker: trade.ticker,
            score: trade.score || 0,
            placedAt: Date.now(),
            side: mqVerdict.side,
            qty: mqOrderQty,
            limitPrice: Number(order.limit_price) || 0,
          });
        }

        // [RULE-REVIEW] 2026-10-27 (REAL BROKER FILLS, entryFill.ts): this
        // path used to record trade.price x a random 0.05-0.25% as the fill
        // and never read Alpaca's fill. The entry record now waits for the
        // confirmed filled_avg_price/filled_qty (resolved by the sweep). The
        // prior haircut on the queued quote is kept as synthetic_fill_price.
        if (order?.id) {
          const mVol = trade.volume || 1000000;
          settleEntryFill(order.id, order, {
            ticker: trade.ticker, side: trade.side || "buy",  // side already normalized above (short blocked)
            expectedPrice: trade.price, qtyRequested: mqOrderQty,
            syntheticSlippagePct: syntheticSlippagePct(mVol, "morning_queue"), syntheticBase: "expected",
            orderId: order.id,
            session: "morning_queue", volume: mVol, score: trade.score,
            instrument: trade.instrument || "stock",
            codeVersion: pkgVersion,
          });
        }

        slotsUsed++;
        // Auto-subscribe for real-time exit monitoring
        addPositionToMonitor(trade.ticker, mqVerdict.monitorSide, trade.price || 0, mqOrderQty);  // side from the verdict (N2)
      } catch (e: any) {
        audit("MORNING-ERROR", `Failed: ${trade.ticker} — ${e.message}`);
      }

      await new Promise(r => setTimeout(r, 500));
    }

    await flushShadowEntries(mqShadowEntries, "morning queue");

    // Clear the queue
    morningQueue.length = 0;
    audit("MORNING", "Queue cleared.");
  }

  // ── Three-Tier Engine ────────────────────────────────────────────────────

  let lastScanResult: any = null;
  let _shadowBackfilledToday = false;
  let _lookupLedgerFilledToday = false;
  let _dossierLedgerScoredToday = false;
  let _instrumentCfFilledToday = false;
  // A6: which path ran the last Tier-1 stop-state sync (TIER1-SYNC lines on change only).
  let tier1SyncVia: SyncVia | null = null;

  // ── Tier 1: Reflex — order management, morning queue (45s) ─────────────────
  // NOTE: Position monitoring (stops, trailing stops, take-profits) has been
  // moved to the WebSocket handler for real-time, event-driven exits.
  // Tier 1 only handles: stale orders, morning queue, trade tracking, and
  // syncing the position monitor's stop state.

  // Tier 1 steps 1-3: the protective half of the reflex (stale-order sweep,
  // stop-state refresh, position sync incl. TIME-EXIT / POS-KILL). Shared by
  // tier1Reflex (normal operation) and tier1HaltedExits (a halt is active:
  // audit N15 — server/haltScope.ts). Places no entry orders.
  async function tier1ProtectiveSync() {
    // 1. Sweep stale orders
    await sweepStaleOrders();

    // 2. Sync position monitor stop state from bot_engine (refreshes ATR/phases)
    //    This keeps the WS monitor's levels accurate without blocking exits.
    //    A6 (2026-11-03, server/daemonRouting.ts): daemon RPC first — bot_engine
    //    is resident there, and scan_market's step 7 already runs this same
    //    manage_positions() in-daemon every Tier-2 cycle — so the fresh
    //    interpreter below (a full bot_engine import every 45 s) runs only when
    //    the daemon never ran the call (socket down / disabled / busy / route
    //    missing) or VOLTRADE_TIER1_VIA_DAEMON=0. Same 15 s budget on both
    //    paths. A daemon timeout or in-method error does NOT fall back: the
    //    dispatch thread cannot be killed, so a second concurrent
    //    manage_positions() would race it on voltrade_stop_state.json.
    try {
      const tier1SyncCmd = `python3 -c "
from bot_engine import manage_positions
import json
result = manage_positions()
print(json.dumps(result))
"`;
      let mgmt: unknown;
      let via: SyncVia = "subprocess";
      let fallbackReason: string | undefined;
      const rpc = tier1ViaDaemon() ? classifyRpc(await pythonRpc("manage_positions", {}, TIER1_SYNC_TIMEOUT_MS)) : null;
      if (rpc?.kind === "ok") {
        mgmt = rpc.result;
        via = "daemon";
      } else {
        if (rpc && !rpcMayFallBack(rpc)) throw new Error(`daemon manage_positions ${rpc.kind}: ${rpc.message}`);
        fallbackReason = rpc ? `${rpc.kind}: ${rpc.message}` : `${TIER1_VIA_DAEMON_ENV}=0`;
        const { stdout } = await execPythonSerialized(tier1SyncCmd, { timeout: TIER1_SYNC_TIMEOUT_MS });
        mgmt = JSON.parse(stdout.trim());
      }
      const viaLine = viaTransitionLine(tier1SyncVia, via, fallbackReason);
      tier1SyncVia = via;
      if (viaLine) audit("TIER1-SYNC", viaLine);
      // Bot_engine may still compute actions — but we do NOT execute them here.
      // The WS handler fires exits in real-time. We only use this to refresh
      // the on-disk stop_state.json which syncMonitoredPositions() reads.
      // Log if bot_engine found something the WS monitor should have caught
      for (const line of posMonitorSyncLines(mgmt, (ticker) => Boolean(monitoredPositions[ticker]))) {
        audit("POS-MONITOR-SYNC", line);
      }
    } catch (err: any) {
      console.error("[tier1-sync]", err?.message || err);
      noteJobError("tier1_reflex", `stop-state sync: ${err?.message || err}`);
    }

    // 3. Refresh monitored positions from Alpaca + stop state
    await syncMonitoredPositions();
  }

  // Tier 1 while a halt blocks entries (kill latch, circuit breaker,
  // weekly-loss pause): the drawdown check (unless the kill is already
  // latched — then the auto-resume tick owns it), the protective sync above
  // and the closed-trade tracker. NEVER the morning queue (an entry path).
  let tier1HaltedRunning = false;
  async function tier1HaltedExits(gate: HaltState) {
    if (tier1HaltedRunning) return;
    tier1HaltedRunning = true;
    try {
      if (haltAllows(gate, "ddCheck")) {
        try {
          await checkDrawdownKillSwitch();
        } catch (err) {
          console.error("[tier1-halted-drawdown]", err instanceof Error ? err.message : err);
          noteJobError("tier1_reflex", `halted drawdown check: ${err instanceof Error ? err.message : err}`);
        }
      }
      await tier1ProtectiveSync();
      await trackClosedTrades();
    } catch (err) {
      console.error("[tier1-halted]", err instanceof Error ? err.message : err);
    } finally {
      tier1HaltedRunning = false;
    }
  }

  async function tier1Reflex() {
    try {
      // 0. Drawdown kill switch — must run on EVERY Tier 1 cycle (2026-09-09
      // REPAIR, see checkDrawdownKillSwitch's own comment for the live
      // incident this closes). Own try/catch so a transient Alpaca hiccup
      // here doesn't also skip the stale-order sweep / position sync below,
      // matching this function's existing per-step isolation (step 2 below
      // has the same pattern).
      let t1Equity = state.equityPeak;
      try {
        const dd = await checkDrawdownKillSwitch();
        t1Equity = dd.equity;
      } catch (err) {
        console.error("[tier1-drawdown]", err instanceof Error ? err.message : err);
        noteJobError("tier1_reflex", `drawdown check: ${err instanceof Error ? err.message : err}`);
      }

      // 1-3. Sweep stale orders, refresh stop state, sync monitored positions
      await tier1ProtectiveSync();

      // 4. Execute morning queue on first market-open cycle
      const clockT1 = await alpaca("/v2/clock");
      if (clockT1.is_open && !state.morningQueueExecuted && morningQueue.length > 0) {
        await executeMorningQueue(t1Equity);
        state.morningQueueExecuted = true;
      }

      // 5. Track closed trades for learning
      await trackClosedTrades();

    } catch (err: any) {
      console.error("[tier1]", err?.message || err);
      noteJobError("tier1_reflex", err?.message || err);
    }
  }

  // Once per day, backfill shadow portfolio outcomes.
  // Runs a handful of Alpaca batch calls (token-bucketed to stay within
  // 200/min) — see shadow_portfolio.py's 2026-08-07 window-batching REPAIR
  // for why this can now process far more than 500 jobs/night safely.
  //
  // REPAIR 2026-08-07 (KNOWN BROKEN #10/#20 follow-up): raised 500 -> 3000.
  // shadow_portfolio.backfill_outcomes() previously fetched Alpaca bars one
  // HTTP call PER UNIQUE TICKER even though _fetch_historical_bars_batch
  // supports up to 50 tickers/call — ticker count, not the 180/min token
  // bucket, was the real throughput ceiling. That PR regrouped fetches by
  // shared date window instead (same label output, fewer calls), and this
  // archive-order backlog (~13k records, oldest processed first) meant
  // decision buckets that started existing later in time — e.g.
  // rejected_masterkill, first logged 2026-07-11 — wouldn't be reached for
  // months at the old 500-jobs/night rate. Kept well under the 120s
  // subprocess timeout given the batching fix's reduced call count.
  //
  // REPAIR 2026-08-05 (KNOWN BROKEN #10/#20 root cause): this was previously
  // inlined inside tier1Reflex(), gated behind `nowHour === 22` — but the
  // TIER 1 setInterval that calls tier1Reflex() returns early whenever
  // `!clock.is_open` (market-hours-only), and NYSE regular hours end by
  // 21:00 UTC even in EST (20:00 UTC in EDT). 22:00 UTC is therefore NEVER
  // inside market hours, so the nowHour===22 branch — and the nowHour===0
  // reset alongside it — were unreachable dead code since inception. This
  // is why /api/diag/shadow showed 12,048 records with zero outcomes
  // labeled at any horizon despite the job "running nightly per its own
  // schedule": it never actually ran. Moved to its own unconditional
  // interval (below) with no market-hours or kill-switch gate — this is a
  // read/write analytics job over already-closed shadow candidates, not a
  // trading action, so it has no reason to depend on trading state.
  async function checkShadowBackfill() {
    const nowHour = new Date().getUTCHours();
    if (nowHour === 22 && !_shadowBackfilledToday) {  // 10pm UTC = 5pm EST
      beat("shadow_backfill", "start");
      try {
        const result = await execPythonSerialized(
          `python3 -c "from shadow_portfolio import backfill_outcomes; import json; print(json.dumps(backfill_outcomes(3000)))"`,
          { timeout: 120000 }  // 2 min cap
        );
        console.log("[SHADOW] Backfill result:", result.stdout);
        _shadowBackfilledToday = true;
        // REPAIR 2026-08-04: this ran silently (console-only) since
        // inception — /api/diag/shadow showed 12,048 records spanning
        // 2026-04-20 to present with ZERO outcomes labeled at any of
        // +5d/+10d/+20d, and there was no way to tell whether the job
        // was erroring, running with 0 updates, or not running at all.
        // Route the stats dict {updated, already_filled, missing_price,
        // skipped, total_records} through the persisted audit log so
        // that question is answerable without a code deploy.
        try {
          const stats = JSON.parse(result.stdout.trim());
          audit("SHADOW-BACKFILL", JSON.stringify(stats));
          beat("shadow_backfill", "finish", "ok");
        } catch (parseErr: any) {
          audit("SHADOW-BACKFILL-ERROR", `unparseable stdout: ${String(result.stdout).slice(0, 300)}`);
          beat("shadow_backfill", "finish", "error", "unparseable stdout");
        }
      } catch (e: any) {
        console.error("[SHADOW] Backfill failed:", e);
        audit("SHADOW-BACKFILL-ERROR", String(e?.message || e).slice(0, 500));
        beat("shadow_backfill", "finish", "error", String(e?.message || e));
      }
    }
    // Look-up ledger outcomes ride the same nightly slot (its own try: a
    // shadow failure must not skip it, and it must not flip the shadow flag).
    if (nowHour === 22 && !_lookupLedgerFilledToday) {
      _lookupLedgerFilledToday = true;
      beat("lookup_ledger_backfill", "start");
      try {
        const lr = await execPythonSerialized(
          `python3 -c "from lookup_ledger import backfill; import json; print(json.dumps(backfill(60)))"`,
          { timeout: 60000 }
        );
        audit("LOOKUP-LEDGER-BACKFILL", String(lr.stdout).trim().slice(0, 300));
        beat("lookup_ledger_backfill", "finish", "ok");
      } catch (e: unknown) {
        audit("LOOKUP-LEDGER-BACKFILL-ERROR", String(e instanceof Error ? e.message : e).slice(0, 300));
        beat("lookup_ledger_backfill", "finish", "error", e instanceof Error ? e.message : String(e));
      }
    }
    // Ticker dossier calibration ledger (2026-10-29): every served range band
    // and trade plan is scored once its horizon passes — same slot, own flag,
    // own try, so neither neighbour can skip it.
    if (nowHour === 22 && !_dossierLedgerScoredToday) {
      _dossierLedgerScoredToday = true;
      beat("dossier_ledger_score", "start");
      try {
        const dr = await execPythonSerialized(
          `python3 -c "from ticker_dossier import score_ledger; import json; print(json.dumps(score_ledger()))"`,
          { timeout: 90000 }
        );
        audit("DOSSIER-LEDGER-SCORE", String(dr.stdout).trim().slice(0, 300));
        beat("dossier_ledger_score", "finish", "ok");
      } catch (e: unknown) {
        audit("DOSSIER-LEDGER-SCORE-ERROR", String(e instanceof Error ? e.message : e).slice(0, 300));
        beat("dossier_ledger_score", "finish", "error", e instanceof Error ? e.message : String(e));
      }
    }
    // Instrument counterfactual (2026-11-06, instrument_counterfactual.py): each
    // entry's passed-over instrument priced at +1/+5/+20 trading days — same
    // slot, own flag, own try.
    if (nowHour === 22 && !_instrumentCfFilledToday) {
      _instrumentCfFilledToday = true;
      beat("instrument_cf_backfill", "start");
      try {
        const cr = await execPythonSerialized(
          `python3 -c "from instrument_counterfactual import backfill; import json; print(json.dumps(backfill(40)))"`,
          { timeout: 90000 }
        );
        audit("INSTRUMENT-CF-BACKFILL", String(cr.stdout).trim().slice(0, 300));
        beat("instrument_cf_backfill", "finish", "ok");
      } catch (e: unknown) {
        audit("INSTRUMENT-CF-BACKFILL-ERROR", String(e instanceof Error ? e.message : e).slice(0, 300));
        beat("instrument_cf_backfill", "finish", "error", e instanceof Error ? e.message : String(e));
      }
    }
    if (nowHour === 0) {
      _shadowBackfilledToday = false;  // reset at midnight UTC
      _lookupLedgerFilledToday = false;
      _dossierLedgerScoredToday = false;
      _instrumentCfFilledToday = false;
    }
  }

  // [RULE-REVIEW] 2026-10-14 — the EXIT-ALIGNED shadow ruler's nightly job
  // (shadow_portfolio.backfill_exit_aligned: labels each shadow record under
  // the live checkPositionOnTick exit policy, stored ALONGSIDE the old
  // +2%/-4% outcomes, which it never touches). Deliberately its own function
  // and its own flag so checkShadowBackfill() above stays byte-identical.
  //
  // THE CAP THAT ACTUALLY APPLIES (corrected 2026-10-15). execPythonSerialized
  // hands any command isTrivialPython() calls trivial (<= 150 chars and no
  // numpy/pandas/... import) straight to execAsync with
  // Math.min(hardTimeout, 10000) + SIGKILL: no mutex, killed at 10s. The first
  // version's 132-char command fell into that branch, so every run would have
  // been killed at 10s before its single end-of-run save, forever. This command
  // is DELIBERATELY longer than 150 chars (explicit keyword arguments): the job
  // loads and merge-saves the whole ~45MB shadow log (~130-270MB RSS), so it IS
  // a heavy Python process and belongs behind the mutex, where the hard kill is
  // min(timeout, 90000) = 90000ms. server/shadowBackfillExitAligned.test.ts
  // runs bot.ts's own isTrivialPython + execPythonSerialized on this exact
  // string and derives the cap from what they do, so shortening it fails CI.
  // Python sizes itself to that cap: time_budget_s=60 of wall time (no Alpaca
  // request starts unless it fits) + one merge-save (XA_SAVE_RESERVE_S=15) =
  // 75s < 90s, and it checkpoints every 5 windows / 20s, so even a kill keeps
  // the work finished before it.
  //
  // UPDATE 2026-10-27 (audit D1): classification is now server/pythonExec.ts
  // planPythonExec — a caller asking for more than 10 s is never "trivial",
  // so the old job's command (asks 120 s) now also runs behind the mutex
  // with a 90 s kill; the mutex serializes the two jobs as well as the gate.
  //
  // Not via the daemon RPC (the route is registered per READ BEFORE WRITE #4,
  // and deliberately unused here): a daemon dispatch thread cannot be killed,
  // so an RPC timeout has no hard cap behind it, and pythonCall's subprocess
  // fallback would then start a SECOND concurrent run (two 180/min token
  // buckets); and the daemon's self-kill watchdog reads ru_maxrss, the
  // lifetime PEAK, so loading the log there would permanently raise its
  // recorded peak toward the 1GB self-kill.
  //
  // SEQUENTIAL, never concurrent, with the old job: each Python subprocess
  // builds its own 180/min Alpaca token bucket, so two backfills at once
  // could exceed the 200/min quota between them. The mutex does NOT serialize
  // the two (the old job's command is trivial: no mutex, SIGKILL at 10s); the
  // gate below does. It waits until the old job has succeeded today
  // (_shadowBackfilledToday), or until 23:00 UTC if the old one keeps failing
  // (the old job only starts inside hour 22 and is killed within 10s, so by
  // 23:00 it cannot still be running).
  //
  // At most SHADOW_XA_MAX_ATTEMPTS_PER_NIGHT attempts per UTC day, each failure
  // audited: a deterministic failure is not re-run every 5 minutes for two
  // hours (~24 identical SHADOW-BACKFILL-XA-ERROR rows a night).
  let _shadowXaBackfilledToday = false;
  let _shadowXaAttemptsToday = 0;
  const SHADOW_XA_MAX_ATTEMPTS_PER_NIGHT = 3;
  async function checkShadowBackfillExitAligned() {
    const nowHour = new Date().getUTCHours();
    const oldRulerDone = _shadowBackfilledToday;
    if (((nowHour === 22 && oldRulerDone) || nowHour === 23) && !_shadowXaBackfilledToday
        && _shadowXaAttemptsToday < SHADOW_XA_MAX_ATTEMPTS_PER_NIGHT) {
      _shadowXaAttemptsToday += 1;
      beat("shadow_backfill_exit_aligned", "start");
      try {
        const result = await execPythonSerialized(
          `python3 -c "import json; from shadow_portfolio import backfill_exit_aligned; print(json.dumps(backfill_exit_aligned(max_records=3000, max_windows=40, time_budget_s=60)))"`,
          { timeout: 90000 }
        );
        _shadowXaBackfilledToday = true;
        try {
          const stats = JSON.parse(String(result.stdout).trim());
          audit("SHADOW-BACKFILL-XA", JSON.stringify(stats));
          beat("shadow_backfill_exit_aligned", "finish", "ok");
        } catch (parseErr: unknown) {
          audit("SHADOW-BACKFILL-XA-ERROR", `unparseable stdout: ${String(result.stdout).slice(0, 300)} (${String(parseErr).slice(0, 100)})`);
          beat("shadow_backfill_exit_aligned", "finish", "error", "unparseable stdout");
        }
      } catch (e: unknown) {
        audit("SHADOW-BACKFILL-XA-ERROR", `attempt ${_shadowXaAttemptsToday}/${SHADOW_XA_MAX_ATTEMPTS_PER_NIGHT}: ` +
          String(e instanceof Error ? e.message : e).slice(0, 500));
        beat("shadow_backfill_exit_aligned", "finish", "error", `attempt ${_shadowXaAttemptsToday}/${SHADOW_XA_MAX_ATTEMPTS_PER_NIGHT}: ${e instanceof Error ? e.message : String(e)}`);
      }
    }
    if (nowHour === 0) {
      _shadowXaBackfilledToday = false;  // reset at midnight UTC
      _shadowXaAttemptsToday = 0;
    }
  }

  // ── v3 CANDIDATE model job (SHADOW ONLY; 2026-10-27 human Phase 4) ───────
  // ml_model_v3.run_job() refits and honestly re-evaluates the v3 candidate
  // weekly (system_config ML_V3_RETRAIN_DAYS). It is STAGED and checkpointed
  // (fetch -> build -> cv fold by fold -> final), each call doing at most
  // time_budget_s=60 of work, because execPythonSerialized SIGKILLs at 90s.
  // The command imports numpy, so isTrivialPython() is false: it holds the
  // Python mutex and gets the 90s cap, not the 10s trivial cap. Runs 03-04
  // UTC (23:00-00:59 ET; after the 22-23 UTC shadow backfills, market
  // closed), at most ML_V3_MAX_ATTEMPTS_PER_NIGHT calls, until a call
  // reports done. Nothing it writes is read by scoring: the live blend keeps
  // ml_model_v2 until a promotion decision.
  let _mlV3DoneToday = false;
  let _mlV3AttemptsToday = 0;
  const ML_V3_MAX_ATTEMPTS_PER_NIGHT = 20;
  async function checkMlV3CandidateJob() {
    const nowHour = new Date().getUTCHours();
    if ((nowHour === 3 || nowHour === 4) && !_mlV3DoneToday
        && _mlV3AttemptsToday < ML_V3_MAX_ATTEMPTS_PER_NIGHT) {
      _mlV3AttemptsToday += 1;
      try {
        const result = await execPythonSerialized(
          `python3 -c "import numpy, json; from ml_model_v3 import run_job; print(json.dumps(run_job(time_budget_s=60), default=str))"`,
          { timeout: 90000 }
        );
        const out = JSON.parse(String(result.stdout).trim().split("\n").pop() || "{}");
        if (out.done) _mlV3DoneToday = true;
        audit(out.error ? "ML-V3-JOB-ERROR" : "ML-V3-JOB", JSON.stringify(out).slice(0, 500));
      } catch (e: unknown) {
        audit("ML-V3-JOB-ERROR", `attempt ${_mlV3AttemptsToday}/${ML_V3_MAX_ATTEMPTS_PER_NIGHT}: ` +
          String(e instanceof Error ? e.message : e).slice(0, 500));
      }
    }
    if (nowHour === 0) {
      _mlV3DoneToday = false;  // reset at midnight UTC
      _mlV3AttemptsToday = 0;
    }
  }

  // Weekly forecast screen (2026-10-27, SHADOW — forecast.py, server/
  // forecast.ts). Display + track only: nothing here feeds a trade. Like the
  // shadow backfills it runs on its own unconditional poll, not inside Tier 3
  // (Tier 3 needs state.active, and a latched kill switch must not blank the
  // page's weekly calls). Generate: at most hourly; forecast.py returns
  // "skipped" without any network call while this week's batch exists, so in
  // practice one batch lands at the first poll after Friday's close (or the
  // first run of a week, flagged late). Score: once per UTC day after 22:00.
  // Both run as subprocesses behind execPythonSerialized's 90 s hard kill
  // (their commands are pinned above the trivial-command cutoff).
  // DAILY HORIZON (Part C, 2026-11-04): in the same hourly slot, after the
  // weekly attempt, its own subprocess (own 60 s budget) with the same
  // universe plus the Cboe VIX close (server/cboeVix.ts) — generate_daily
  // waits for the d0 VIX close and the options capture, makes the pre-open
  // batch, adds intraday names, refreshes the display-only live band. The
  // daily calls are scored by the same once-a-day score_matured run.
  let _forecastLastGenAttempt: number | null = null;
  let _forecastLastScoredDay: string | null = null;
  let _forecastRunning = false;
  let _forecastIv: { day: string; rows: Array<{ u: string; iv30: number | null }> } | null = null;
  async function checkForecasts() {
    /** One hourly forecast run: the weekly screen, then the daily horizon on
     *  the same universe (its own subprocess and budget). Errors are audited
     *  here; checkForecasts runs this inside the heavy-job queue. */
    async function generateForecasts(now: number): Promise<void> {
      const tmp = forecastPayloadPath(now);
      let payload: ForecastPayload | null = null;
      try {
        const positions = await alpaca("/v2/positions");
        if (!Array.isArray(positions)) throw new Error("positions unreadable — retrying next hour");
        const top = Array.isArray(lastScanResult?.top_10) ? lastScanResult.top_10 : [];
        const tickers = forecastUniverse(positions, top);
        // chain IV30 for the newest archived day, derived once per day (chainIv.ts)
        const days = listChainDays();
        const ivDay = days.length ? days[days.length - 1] : null;
        if (ivDay && _forecastIv?.day !== ivDay) _forecastIv = { day: ivDay, rows: (await iv30ForDays([ivDay], undefined, now, 1)).rows };
        payload = {
          tickers, iv: ivDay && _forecastIv ? ivMapFrom(_forecastIv.rows, tickers.map((t) => t.symbol)) : {}, iv_day: ivDay,
          candidates_available: top.length > 0, candidates_scan_at: lastScanResult?.timestamp ? String(lastScanResult.timestamp) : null,
          time_budget_s: FORECAST_TIME_BUDGET_S,
        };
        fs.writeFileSync(tmp, JSON.stringify(payload));
        const r = await execPythonSerialized(forecastGenerateCmd(tmp), { timeout: FORECAST_JOB_TIMEOUT_MS });
        const out = String(r.stdout).trim();
        const parsed: { status?: string } = JSON.parse(out);
        if (parsed.status !== "skipped") audit(parsed.status === "ok" ? "FORECAST-GENERATE" : "FORECAST-GENERATE-ERROR", out.slice(0, 300));
      } catch (e: unknown) {
        fs.rmSync(tmp, { force: true });
        audit("FORECAST-GENERATE-ERROR", String(e instanceof Error ? e.message : e).slice(0, 300));
      }
      // the daily horizon: same universe, its own subprocess and budget
      if (payload) {
        const tmpD = forecastDailyPayloadPath(now);
        try {
          const daily: ForecastDailyPayload = { ...payload, vix: vixFromCboe(latestCboeVix()?.latest) };
          fs.writeFileSync(tmpD, JSON.stringify(daily));
          const r = await execPythonSerialized(forecastGenerateDailyCmd(tmpD), { timeout: FORECAST_JOB_TIMEOUT_MS });
          const out = String(r.stdout).trim();
          const parsed: DailyGenerateResult = JSON.parse(out);
          const kind = dailyAuditKind(parsed);
          if (kind) audit(kind, out.slice(0, 300));
          if (dailyWantsVixRefresh(parsed)) refreshCboeVix().catch((e) => console.error("[FORECAST] cboe vix refresh:", e?.message || e));
        } catch (e: unknown) {
          fs.rmSync(tmpD, { force: true });
          audit("FORECAST-DAILY-ERROR", String(e instanceof Error ? e.message : e).slice(0, 300));
        }
      }
    }

    if (_forecastRunning) return;
    _forecastRunning = true;
    try {
      const now = Date.now();
      if (shouldAttemptGenerate(now, _forecastLastGenAttempt)) {
        const priorAttempt = _forecastLastGenAttempt;
        _forecastLastGenAttempt = now;
        // A6 heavy-job queue (2026-11-05): never beside the ML retrain; a run
        // that cannot start in FORECAST_QUEUE_MAX_WAIT_MS retries next poll.
        try {
          await heavyPyJobs.run("forecast-generate", FORECAST_QUEUE_BUDGET_MS, () => generateForecasts(now), { maxWaitMs: FORECAST_QUEUE_MAX_WAIT_MS });
        } catch (e: unknown) {
          if (!(e instanceof PyJobWaitTimeout)) throw e;
          _forecastLastGenAttempt = priorAttempt;
          audit("PY-JOB-SKIPPED", `forecast-generate deferred to the next poll: waited ${Math.round(e.waitedMs / 1000)}s behind ${e.behind}`);
        }
      }
      if (shouldScore(now, _forecastLastScoredDay)) {
        const scoreDay = new Date(now).toISOString().slice(0, 10);
        try {
          await heavyPyJobs.run("forecast-score", FORECAST_QUEUE_BUDGET_MS, async () => {
            _forecastLastScoredDay = scoreDay;
            try {
              const r = await execPythonSerialized(forecastScoreCmd(), { timeout: FORECAST_JOB_TIMEOUT_MS });
              audit("FORECAST-SCORE", String(r.stdout).trim().slice(0, 300));
            } catch (e: unknown) {
              audit("FORECAST-SCORE-ERROR", String(e instanceof Error ? e.message : e).slice(0, 300));
            }
          }, { maxWaitMs: FORECAST_QUEUE_MAX_WAIT_MS });
        } catch (e: unknown) {
          if (!(e instanceof PyJobWaitTimeout)) throw e;
          audit("PY-JOB-SKIPPED", `forecast-score deferred to the next poll: waited ${Math.round(e.waitedMs / 1000)}s behind ${e.behind}`);
        }
      }
    } finally {
      _forecastRunning = false;
    }
  }

  // ── Tier 2: Intelligence — find and execute trades (5 min) ────────────────

  // Set by tier2Intelligence when the Python scan subprocess returns an error
  // or throws (e.g., "RuntimeError: can't start new thread"). The scheduler
  // reads this to apply an exponential back-off after repeated failures.
  let tier2LastScanFailed = false;
  // REPAIR 2026-07-06: the reason for the most recent failure, surfaced via
  // the token-gated /api/diag/scanner probe (never the public /api/health —
  // see that check's comment) once failures persist — a scan that fails
  // every cycle for hours previously left zero trace beyond a generic
  // "Could not fetch market data from Alpaca" repeated in the audit log
  // with no root cause. Cleared on any successful scan.
  let tier2LastFailureDetail: string | null = null;
  // REPAIR 2026-07-06 pt.2: deep_score's per-source enrichment-fetch errors
  // (macro/intel/alt/social/finnhub) from the most recent successful scan —
  // these degrade signal richness silently, not a scan failure, so they
  // ride alongside tier2LastFailureDetail on the same token-gated probe
  // rather than the pass/fail tier2LastScanFailed flag.
  let tier2LastDataSourceErrors: Record<string, string> = {};

  async function tier2Intelligence(isMarketOpen: boolean, etHour: number) {
    tier2LastScanFailed = false;
    tier2LastFailureDetail = null;
    audit("TIER2", "Starting intelligence scan...");

    // 1. Alpaca health check
    try {
      const pingRes = await alpaca("/v2/account");
      if (!pingRes.equity) {
        audit("TIER2", "Alpaca not responding — skipping cycle");
        state.alpacaFailCount = (state.alpacaFailCount || 0) + 1;
        return;
      }
      state.alpacaFailCount = 0;
    } catch (err: any) {
      state.alpacaFailCount = (state.alpacaFailCount || 0) + 1;
      audit("TIER2-FAIL", `Alpaca down (${state.alpacaFailCount} consecutive)`);
      return;
    }

    // 2. Diagnostic check (every 5th Tier 2 cycle)
    state.diagCycleCount++;
    if (state.diagCycleCount % 5 === 0) {
      try {
        const { stdout: diagOut } = await execPythonSerialized(`python3 -c "
from diagnostics import get_auto_fix_params
import json
print(json.dumps(get_auto_fix_params(server_uptime_s=${Math.round(process.uptime())}, tier2_ran_since_boot=${tier2CompletedSinceBoot ? "True" : "False"})))
"`, { timeout: 15000 });
        const diagParams = JSON.parse(diagOut.trim());
        state.positionSizeMultiplier = diagParams.position_size_multiplier || 1.0;
        state.minScoreThreshold = diagParams.min_score_threshold || 65;
        if (diagParams.problems_summary && diagParams.problems_summary !== "All systems healthy") {
          audit("DIAGNOSTIC", diagParams.problems_summary);
        }
        if (diagParams.should_pause) {
          audit("DIAGNOSTIC-PAUSE", "Critical issues — pausing");
          return;
        }
      } catch (err: any) {
        console.error("[tier2-diag]", err?.message || err);
      }
    }

    // 3. Run bot_engine scan (quick scan + deep analyze top 20)
    // 2026-11-06: the Tier-0 stream-signal queue read here is gone. It was
    // cleared unread (run_full_scan takes no tickers) while its STREAM-PRIORITY
    // row said "processing first". Stream signals are now a measured signal
    // (server/streamSignals.ts), not a trade input.

    try {
      const enginePath = require("path").resolve(process.cwd(), "bot_engine.py");

      // DAEMON ROUTING 2026-04-22: Route through voltrade_daemon when alive
      // (daemon holds numpy/pandas/lightgbm/ml_model_v2 resident, so scan
      // runs in-process without the ~300 MB subprocess cold-start that was
      // getting SIGKILLed by Railway's cgroup OOM killer). Falls back to
      // spawning `python3 bot_engine.py full` if the daemon is down, disabled,
      // or returns a non-ok status.
      //
      // Daemon timeout: 90s (bot_engine.scan_market caps itself at 55s via
      // SIGALRM in main thread; in daemon worker thread it relies on this
      // outer bound). Subprocess timeout unchanged at 300s.
      // DAEMON-TIMEOUT-DIAG 2026-04-23: bump daemon timeout to 300s
      // temporarily so we can see full scan completion time in logs.
      // Previous 90s (or 60s if middleware overrode) was too tight.
      const callResult = await pythonCall(
        "run_full_scan",
        {},
        `python3 -W ignore "${enginePath}" full`,
        { timeout: 300000 },
        300000
      );

      if (!callResult.success) {
        tier2LastScanFailed = true;
        // If subprocess fallback ran and failed, rethrow its raw error object
        // so the existing catch block below can extract stderr/stdout/signal/
        // code and classify (SIGKILL/OOM/timeout/buffer) the same way it did
        // when scans went straight to execPythonSerialized. Otherwise surface
        // whatever error string we have.
        if (callResult.error) throw callResult.error;
        // DAEMON-TIMEOUT-VISIBILITY 2026-07-10: this branch covers
        // via==="daemon-failed"/"daemon-error" — a Unix-socket RPC outcome,
        // not a spawned subprocess. err.stderr/stdout/code/signal (what the
        // catch block below classifies on) are all meaningless here, which
        // is exactly why prior TIER2-ERROR audit lines for daemon timeouts
        // read as content-free "code=? signal=none" with a Node-process
        // memory snapshot that has nothing to do with the daemon. Tag the
        // error so the catch block can branch to a daemon health probe
        // instead.
        const e = new Error(callResult.result?.error || "scan call failed (no daemon, no subprocess)");
        (e as any).daemonFailure = true;
        throw e;
      }

      // Daemon path returns the parsed dict directly; subprocess path also
      // returns a parsed dict (pythonCall does JSON.parse on stdout).
      const result = callResult.result;

      if (!result || result.error) {
        tier2LastScanFailed = true;
        tier2LastFailureDetail = result?.debug_detail ? String(result.debug_detail).slice(0, 300) : null;
        const detailSuffix = tier2LastFailureDetail ? ` — ${tier2LastFailureDetail}` : "";
        audit("TIER2", `Scan returned error: ${result?.error || "unknown"}${detailSuffix} (via ${callResult.via})`);
        return;
      }

      audit("TIER2", `Scanned ${result.scanned || 0} stocks, ${(result.new_trades || []).length} trade candidates (via ${callResult.via})`);
      // REPAIR 2026-10-16 (cockpit audit S5 B13): candidates the sizing
      // engine refused (Kelly <= 0 for the bucket, halted asset, qty 0)
      // used to vanish without a trace — the scan said "2 trade
      // candidates" and nothing explained why none was placed.
      for (const line of formatSizeBlocks(result.sizing_blocks)) {
        audit("SIZE-BLOCK", line);
      }
      // REPAIR 2026-10-20: the options manager's closes/rolls were returned
      // here and never read — every options exit was invisible
      // (server/optionsMgmtAudit.ts).
      for (const row of formatOptionsMgmt(result.options_management)) audit(row.type, row.message);
      // 2026-11-05: the floor's trades (scan_market's spy_floor) were never
      // audited either (server/floorAudit.ts).
      for (const row of floorAuditRows(result.spy_floor, "scan")) audit(row.type, row.message);
      // 2026-11-06 (rule call: SVXY stop / cooldown kept): the SVXY third leg's
      // buys, exits, cooldown-blocked buys and errors (server/leg3Audit.ts).
      for (const row of leg3AuditRows(result.third_leg)) audit(row.type, row.message);
      // 2026-11-06 Edge P1 dealer-gamma filter: each new short-premium skip /
      // would-skip Python logged this scan (server/dealerGamma.ts).
      for (const row of dealerGammaAuditRows(result.dealer_gamma)) audit(row.type, row.message);
      // 2026-11-06: tax-loss harvest swaps the scan made (tax_filter.harvest_step; server/taxAware.ts)
      for (const row of taxHarvestAuditRows(result.tax_harvest)) audit(row.type, row.message);

      // REPAIR 2026-09-09: bot_engine.py's scan_market() has its own
      // portfolio-level DD halt (update_equity_peak/is_trading_halted,
      // bot_engine.py:564-654, DRAWDOWN_HALT_PCT=18% by default) that
      // returns early with {halted, halt_reason, peak_equity,
      // current_equity, dd_pct} instead of running the scan at all — but
      // bot.ts never read those fields, so a halt firing here was
      // byte-for-byte indistinguishable in the audit trail from "scanned
      // normally, found nothing" (both produce "Scanned 0 stocks, 0 trade
      // candidates" via the line above). This is the same visibility gap
      // KNOWN BROKEN #3 already found and closed for the tier engine's own
      // separate master_kill_switch (the TIER-KILL audit line below) —
      // this closes the same gap for scan_market's own DD halt, which had
      // never gotten the same treatment. Audit-only: does not change
      // whether the halt fires or when it resumes.
      if (result.halted) {
        audit("DD-HALT", `Tier2 scan blocked: ${result.halt_reason || "portfolio drawdown halt active"} (equity=${result.current_equity}, peak=${result.peak_equity}, dd_pct=${result.dd_pct})`);
      }
      // 2026-10-06: a halt released as a BAD-DATA trip (re-read drawdown far
      // below the trip — bot_engine.update_equity_peak confirmation check)
      // must be as visible as the trip itself was.
      if (result.dd_event && result.dd_event.kind === "anomaly_release") {
        const e = result.dd_event;
        audit("DD-HALT", `RELEASED as bad-data trip — re-read equity=${e.confirm_equity} dd_pct=${e.confirm_dd_pct} vs trip "${e.trip_reason}" (trip equity=${e.trip_equity}, peak=${e.peak_equity})`);
      }

      // [RULE-REVIEW] 2026-10-26: scan_market's own gate relabels (one batch
      // per scan) — audited here so a silently failing wiring is visible.
      if (result.shadow_gate_relabels && result.shadow_gate_relabels.received > 0) {
        const g = result.shadow_gate_relabels;
        audit("SHADOW-GATES", `scan: ${g.received} gate rejection(s) ${JSON.stringify(g.by_decision || {})} → relabelled ${g.updated}, skipped ${g.skipped}${g.saved ? "" : " (not saved)"}`);
      }
      // ENTRY SHADOW MODE (2026-10-28): would-be entries Python logged instead
      // of ordering this scan (third leg SVXY, convexity puts, roll opens) —
      // one audit line per NEW sleeve+ticker per day.
      for (const e of (Array.isArray(result.entry_shadow?.entries) ? result.entry_shadow.entries : [])) {
        if (!e || !e.new || !e.ticker || (e.sleeve !== "stocks" && e.sleeve !== "options")) continue;
        if (shadowEntryBook.add(e.sleeve, String(e.ticker), Date.now(), { source: e.source || "bot_engine", side: e.side, notional: e.notional, instrument: e.instrument })) {
          audit("SHADOW-ENTRY", `${e.sleeve}: ${e.ticker} via ${e.source || "bot_engine"} — logged, no order (VOLTRADE_SHADOW_ENTRIES)`);
        }
      }
      tier2LastDataSourceErrors = (result.data_source_errors && typeof result.data_source_errors === "object")
        ? result.data_source_errors : {};

      lastScanResult = result;

      // Auto-generate signals from scan results
      const topPicks = result.top_10 || [];
      for (const pick of topPicks) {
        if (pick.score >= 60) {
          const existing = signals.findIndex((s: any) => s.ticker === pick.ticker);
          if (existing >= 0) signals.splice(existing, 1);
          const side = pick.side || "buy";
          const actionLabel = pick.action_label || (pick.score >= 75 ? "STRONG BUY" : pick.score >= 65 ? "BUY" : "WATCH");
          // ALPHA AUDIT 2026-05-06 batch 11: pass through enriched fields so
          // the UI can show rank #1/#2/#3, per-factor breakdown, and sector
          // clash warnings. Lets the user verify the ranking is real, not
          // noise.
          signals.unshift({
            ticker: pick.ticker,
            action: actionLabel,
            reason: (pick.reasons || []).join(" | ") || `Score: ${pick.score}/100`,
            confidence: Math.min(95, pick.score),
            timestamp: new Date().toISOString(),
            type: side === "short" ? "sell" : side === "sell" ? "sell" : "buy",
            rank: pick.rank,
            factors: pick.factors,
            factor_strength: pick.factor_strength,
            sector_clash: pick.sector_clash,
            sector: pick.sector,
            tiebreak_score: pick.tiebreak_score,
          });
        }
      }
      // Add signals from new trades
      for (const trade of (result.new_trades || [])) {
        const existing = signals.findIndex((s: any) => s.ticker === trade.ticker);
        if (existing >= 0) signals.splice(existing, 1);
        const side = trade.side || "buy";
        signals.unshift({
          ticker: trade.ticker,
          action: `${trade.action || "BUY"} ${trade.shares} shares`,
          reason: (trade.reasons || []).join(" | ") || trade.rec_reasoning || `Score: ${trade.score}`,
          confidence: Math.min(95, trade.score),
          timestamp: new Date().toISOString(),
          type: side === "short" ? "sell" : "buy",
        });
      }
      // Add close signals
      for (const action of (result.position_actions || [])) {
        signals.unshift({
          ticker: action.ticker,
          action: "CLOSE",
          reason: action.reason,
          confidence: 90,
          timestamp: new Date().toISOString(),
          type: action.type === "take_profit" ? "sell" : "stop",
        });
      }

      // ITEM 20 FIX 2026-04-21: Surface tier-engine trades in signals panel
      // Previously, only score-based picks (>= 60) and stock trades flowed into
      // `signals`. Tier 1 CSP core, Tier 2 leveraged CSP, Tier 3 trend longs,
      // and Tier 4 tail hedges deployed silently — making the UI appear idle
      // even when the bot was actively trading. Now every tier action shows up.
      for (const action of (result.tier_actions || [])) {
        const existing = signals.findIndex((s: any) => s.ticker === action.ticker);
        if (existing >= 0) signals.splice(existing, 1);
        const tierLabel = action.tier ? `T${action.tier}` : "TIER";
        const actionLabel = (action.action || "DEPLOY").toUpperCase();
        signals.unshift({
          ticker: action.ticker,
          action: `${tierLabel}: ${actionLabel}`,
          reason: action.reason || action.strategy || `${tierLabel} tier engine action`,
          confidence: Math.min(95, Math.max(60, action.confidence || action.score || 75)),
          timestamp: new Date().toISOString(),
          type: action.side === "sell" || action.side === "short" || actionLabel.includes("SELL") || actionLabel.includes("SHORT") || actionLabel.includes("CSP") ? "sell" : "buy",
        });
      }

      if (signals.length > 30) signals.length = 30;
      // OOM fix: expire stale signals older than 1 hour
      const signalCutoff = Date.now() - 3600000;
      for (let i = signals.length - 1; i >= 0; i--) {
        if (new Date(signals[i].timestamp).getTime() < signalCutoff) signals.splice(i, 1);
      }

      // 4. Check daily/weekly limits
      const acct = await alpaca("/v2/account");
      const equity = parseFloat(acct.equity || "100000");
      // LIVE-CAPITAL CAP 2026-07-31: real uncommitted cash, threaded into the
      // Tier 1/2 SELL_CSP dispatch below so options_execution's CSP budget
      // check can cap itself against actual account capacity instead of a
      // pure equity percentage. See options_execution.py's cash_available
      // comment for the full evidence trail (repeated T2-FAIL "insufficient
      // options buying power" rejections on the same ticker every cycle).
      // WRONG-FIELD BUG FOUND + FIXED 2026-08-06 (RECURRENCE — the 2026-07-31
      // fix above did not actually resolve the symptom it was written for):
      // this used acct.cash, but Alpaca's own live rejections name a DIFFERENT
      // account field — "insufficient options buying power for cash-secured
      // put" (verified live 2026-08-06, DRAM/VZ, /api/diag/audit — same
      // symptom class the 07-31 fix targeted, still recurring 6 days later).
      // Alpaca's account object carries a dedicated `options_buying_power`
      // field (confirmed via Alpaca API docs, distinct from `cash` and from
      // `buying_power`'s equity-margin figure) that already accounts for
      // collateral committed to open short-option positions the way `cash`
      // does not — so this internal affordability pre-check could pass on
      // capital Alpaca's real order-submission check would reject,
      // submitting a doomed order every cycle. Prefer options_buying_power;
      // fall back to cash only when the account response omits the field
      // (e.g. an account not options-approved, or a test double).
      const optionsBp = parseFloat(acct.options_buying_power);
      const cashAvailable = Number.isFinite(optionsBp) ? optionsBp : parseFloat(acct.cash || "0");
      // VALIDATED-READ GUARD 2026-09-09: this used raw `parseFloat(x || "100000")`
      // on both fields — the exact anti-pattern drawdownGuard.ts's own docstring
      // names as the cause of the 2026-07-07 false-kill incident ("a transient
      // zero/garbage equity value computes as ~-100% and kills the loop... One
      // site even fabricated parseFloat(acct.equity || "100000")"), left
      // unguarded here when that fix was scoped to evaluateDrawdown's own three
      // call sites. Found live 2026-09-09: this check fired 36+ times over 3+
      // hours pre-market reporting a -11.5%..-11.8% "daily loss" with no
      // supporting evidence in open positions (total unrealized P&L ~-$176
      // across 7 positions) or in Sept 8's fills (all small round-trip
      // GLD/QQQ/single-contract-option trades) — see research/open_questions.md
      // for the live incident this couldn't be fully root-caused without direct
      // Alpaca account access. This guard only rejects the same class of
      // "impossible for a funded account" reads evaluateDrawdown already
      // rejects (non-finite or <= 0) — it does NOT second-guess an ambiguous
      // but syntactically valid last_equity value, per RULE REVIEW: loosening
      // what counts as a valid halt trigger is a threshold change that needs
      // its own evidence, not bundled into a bug fix.
      // Validated against the RAW account fields, not `equity` above — that
      // variable already launders a missing/garbage acct.equity into the
      // fallback "100000" (needed for its other downstream uses, e.g.
      // executeTrades' sizing), which would defeat this guard by construction
      // if it validated the post-fallback value instead.
      const pnlEval = evaluateDailyPnl(acct.equity, acct.last_equity);
      if (!pnlEval.valid) {
        audit("EQUITY-READ-INVALID", `tier2 daily-loss check: equity=${JSON.stringify(acct.equity)} last_equity=${JSON.stringify(acct.last_equity)} — daily-loss check skipped this cycle`);
      } else {
        const dailyPnlPct = pnlEval.dailyPnlPct!;

        if (dailyPnlPct <= -3) {
          audit("TIER2-LIMIT", `Daily loss limit: ${dailyPnlPct.toFixed(1)}% (equity=${acct.equity}, last_equity=${acct.last_equity}, equityPeak=${state.equityPeak.toFixed(2)})`);
          notify("alert", `Daily loss: ${dailyPnlPct.toFixed(1)}%. Trading halted.`);
          return;
        }
      }

      // Weekly loss check
      try {
        const { stdout: weeklyOut } = await execPythonSerialized(`python3 -c "
from diagnostics import check_weekly_loss
import json
history = [{'date': '${new Date().toISOString().split('T')[0]}', 'equity': ${equity}}]
print(json.dumps(check_weekly_loss(history)))
"`, { timeout: 5000 });
        const weeklyResult = JSON.parse(weeklyOut.trim());
        if (weeklyResult.action === "pause") {
          audit("WEEKLY-LIMIT", weeklyResult.reason);
          notify("alert", weeklyResult.reason);
          state.active = false;
          return;
        } else if (weeklyResult.action === "reduce") {
          audit("WEEKLY-WARNING", weeklyResult.reason);
          state.positionSizeMultiplier = Math.min(state.positionSizeMultiplier, 0.5);
        }
      } catch (err: any) { console.error("[tier2-weekly]", err?.message || err); }

      // 5. Execute trades or queue for morning
      // Cover intraday shorts at 3:50 PM (before 4 PM close)
      const etForShorts = getETHour();
      if (isMarketOpen && etForShorts >= 15.83) { // 3:50 PM ET
        try {
          const { stdout: shortsOut } = await execPythonSerialized(
            'python3 -c "from intraday_shorts import close_open_shorts; import json; print(json.dumps(close_open_shorts()))"',
            { timeout: 30000 }
          );
          const shortsResult = JSON.parse(shortsOut.trim());
          if (shortsResult.count > 0) {
            audit("SHORTS", `Covered ${shortsResult.count} intraday shorts at EOD`);
          }
        } catch (err: any) {
          audit("SHORTS-ERROR", `EOD cover failed: ${err?.message?.slice(0, 100)}`);
        }
      }

      if (isMarketOpen) {
        // DECISION JOURNAL (2026-11-06): the scan's regime risk budget (result.risk_budget,
        // regime_engine.risk_budget_view) rides each trade and tier action into its journal row.
        for (const t of [...(result.new_trades || []), ...(result.tier_actions || [])]) if (t && typeof t === "object" && !("risk_budget" in t)) t.risk_budget = result.risk_budget ?? null;
        await executeTrades(result.new_trades || [], equity);
        // CAPITAL ROTATION 2026-11-06: this scan's planned swaps (position_mgmt.plan_rotations).
        await runUpgradeCandidates(parseRotationPlan(result.rotation_plan));
        // SCALE-IN BY THIRDS 2026-11-06: due second/third tranches (server/scaleIn.ts).
        await executeScaleInTranches(equity);
      } else {
        // Queue for morning
        for (const trade of (result.new_trades || []).slice(0, MAX_POSITIONS)) {
          if (!morningQueue.some((q: any) => q.ticker === trade.ticker)) {
            morningQueue.push({ ...trade, queuedAt: new Date().toISOString() });
            audit("QUEUE", `${trade.ticker} queued for market open (score ${trade.score})`);
          }
        }
      }

      // ──────────────────────────────────────────────────────────────────────
      // TIER DISPATCHER — routes tier_actions to the right execution path
      // ──────────────────────────────────────────────────────────────────────
      if (result.tier_actions && result.tier_actions.length > 0) {
        audit("TIERS", `${result.tier_actions.length} tier actions: ${JSON.stringify(result.tier_stats || {})}`);

        // RACE FIX 2026-08-03: result.tier_actions was computed by Python's
        // run_tiers() (tiered_strategy.py's tier1_csp_core) against a
        // positions snapshot taken BEFORE executeTrades() ran a few lines
        // above — executeTrades can itself fill options positions via the
        // Tier-2 scanner path in this same cycle. Dispatching SELL_CSP
        // against that now-stale slots_available let a 7th options position
        // through the documented 6-slot cap (live evidence: OPTIONS-SLOT-FULL
        // audit lines reading "(7/6)"; /api/diag/positions-detail confirmed
        // 7 real us_option positions held, one over MAX_OPTIONS_POSITIONS).
        // Re-fetch positions HERE — after executeTrades has already run —
        // and re-enforce the same cap immediately before dispatch, mirroring
        // executeTrades' own optionsSlotsUsed/countOptionsPositions pattern
        // so both options-opening paths agree on live state, not a stale
        // pre-cycle snapshot. Mechanical fix closing a TOCTOU race between
        // two independent enforcement points; the cap VALUE (6) is
        // unchanged, so no RULE REVIEW threshold gate applies.
        const freshPositionsForTiers = await alpaca("/v2/positions").catch(() => []);
        // CROSS-CYCLE RACE FIX 2026-08-15 (KNOWN BROKEN #30, third recurrence,
        // wishlist.md Option 1): /v2/positions alone only reflects FILLED
        // orders, so a SELL_CSP submitted last cycle and still resting
        // unfilled on the book is invisible here — add still-open sell-side
        // option orders so a slot already committed (but not yet filled) is
        // counted before this cycle dispatches another SELL_CSP into it.
        // nested=true (2026-11-06): a resting multi-leg order carries its legs, so its
        // opening legs count too (countOpenOptionsOpeningOrders, server/mlegOpenOrders.ts).
        const freshOpenOrdersForTiers = await alpaca("/v2/orders?status=open&nested=true").catch(() => []);
        // KB #46: restart-proof CSP brake reads the BROKER's closed orders (read-only GET).
        // PRICE LADDER 2026-11-19: the window now reaches back over the whole session (7 h, was
        // cooldown + stale = 72 min) so today's declined attempts on an underlying can be counted.
        const cspLadderSinceMs = Date.now() - 7 * 3600_000;
        const cspClosedSince = new Date(cspLadderSinceMs).toISOString();
        const cspLadderOn = cspPriceLadderEnabled(process.env);
        const recentClosedOrdersForCsp = await alpaca(`/v2/orders?status=closed&after=${encodeURIComponent(cspClosedSince)}&direction=desc&limit=500`).catch(() => []);
        let tierOptionsSlotsUsed = countOptionsPositions(
          Array.isArray(freshPositionsForTiers) ? freshPositionsForTiers : []
        ) + countOpenOptionsOpeningOrders(
          Array.isArray(freshOpenOrdersForTiers) ? freshOpenOrdersForTiers : []
        );

        // CSP-CASH-RACE FIX 2026-08-13: same TOCTOU class as the slot-cap fix
        // directly above, on the DOLLAR budget instead of the position-count
        // budget. `cashAvailable` (captured once, before executeTrades() ran)
        // was being reused unchanged for every SELL_CSP in this loop — live
        // evidence: /api/diag/audit?type=T2-FAIL showed the SAME two tickers
        // (TLT, CRWV) rejected by Alpaca seconds apart, repeatedly across
        // 24h+, with "Alpaca rejected: insufficient options buying power"
        // (our own pre-submission cash_available check passing, then
        // Alpaca's real-time check failing) making up 47/100 recent T2-FAIL
        // entries — the 2026-07-29/07-31 cash_available fix closes the
        // "no live-capital check at all" gap but not this one: a stale,
        // never-decremented snapshot lets every SELL_CSP in a batch pass the
        // same too-generous budget. Re-fetch cash fresh here (mirroring
        // freshPositionsForTiers) and decrement the local running total by
        // each successful order's actual collateral requirement, so a
        // second SELL_CSP in the same batch is checked against what's
        // genuinely left, not what was left before executeTrades and any
        // earlier CSPs in this very loop.
        // WRONG-FIELD BUG FOUND + FIXED 2026-08-21 (same class as the fix
        // above `cashAvailable`, reintroduced here by the 2026-08-13
        // CSP-CASH-RACE fix's own fresh refetch): this is the actual value
        // threaded into the SELL_CSP dispatch payload's `cash` field (see
        // `cspPayload` below) — `cashAvailable` itself is only the fallback
        // used when this fresh fetch fails. Reading `.cash` here silently
        // undid the options_buying_power fix on the path that matters live.
        const freshAcctForTiers = await alpaca("/v2/account").catch(() => null);
        const freshOptionsBp = freshAcctForTiers ? parseFloat(freshAcctForTiers.options_buying_power) : NaN;
        let tierCashAvailable = freshAcctForTiers
          ? (Number.isFinite(freshOptionsBp) ? freshOptionsBp : parseFloat(freshAcctForTiers.cash || "0"))
          : cashAvailable;

        // OFF-HOURS DEFER FIX 2026-10-13: the Tier-2 window (04:00-20:00 ET,
        // weekday-blind getETHour) runs this dispatcher with the market
        // closed, and nothing here checked isMarketOpen — opening SELL_CSP
        // (options: regular hours only) and Tier-3 BUY orders rested at stale
        // off-hours prices until a deploy's cancel-all or a fill at the open
        // into POS-KILL. Defer (do NOT queue) every order-placing tier action
        // while closed; the next in-hours scan recomputes against live quotes.
        // One audit line per scan, after the loop — never per action.
        let tierActionsDeferred = 0;
        // [RULE-REVIEW] 2026-10-26: a SELL_CSP the gates below drop never had
        // a shadow record (tier1_csp_core proposes it; deep_score never sees
        // it), so it is LOGGED rather than relabelled — one
        // tiered_strategy.log_csp_gate_shadow call after the loop. Measurement
        // only; the market-closed deferral is not a rule and is not noted.
        type TierAction = { ticker?: string; action?: string; metadata?: unknown };
        const cspGateRejections: Array<{ ticker: string; decision: string; reason: string; metadata: unknown }> = [];
        const noteCspGate = (a: TierAction | null | undefined, decision: string, reason: string) => {
          if (a && a.ticker && a.action === "SELL_CSP") {
            cspGateRejections.push({ ticker: String(a.ticker), decision, reason: String(reason).slice(0, 200), metadata: a.metadata ?? {} });
          }
        };
        // ENTRY SHADOW MODE (2026-10-28): Tier-3 BUYs the stocks gate logs
        // instead of ordering (SELL_CSP / BUY_PUT are recorded by their
        // Python gate); one shadow-log write after the loop.
        const tierShadowEntries: NodeShadowEntry[] = [];
        // CASH RESERVE 2026-11-06: this batch's SELL_CSP collateral is also capped by
        // the room above the regime's cash reserve (both decrement per CSP below).
        const tierReserve = await fetchReserveBudget(Array.isArray(freshPositionsForTiers) ? freshPositionsForTiers : [],
          Array.isArray(freshOpenOrdersForTiers) ? freshOpenOrdersForTiers : [], equity, "tier dispatcher");
        if (tierReserve.active && tierReserve.remaining < tierCashAvailable) {
          noteReserve("SELL_CSP", { action: "trim", qty: 0, value: tierReserve.remaining, reason: `collateral capped at $${Math.round(tierReserve.remaining)} (the room above the cash reserve) instead of $${Math.round(tierCashAvailable)} of options buying power` }, tierReserve, "tier dispatcher", tierCashAvailable);
          tierCashAvailable = tierReserve.remaining;
        }
        const tierDecisionRows: Array<DecisionRow | null> = [];   // DECISION JOURNAL (2026-11-06)
        for (const action of result.tier_actions) {
          if (state.killSwitch) {
            for (const rest of result.tier_actions.slice(result.tier_actions.indexOf(action))) {
              noteCspGate(rest, "rejected_killswitch", "Node kill switch on — dispatcher ended");
            }
            break;
          }
          if (!shouldDispatchTierAction(action, { isMarketOpen })) {
            tierActionsDeferred++;
            continue;
          }
          if (action.action === "SELL_CSP" && tierOptionsSlotsUsed >= MAX_OPTIONS_POSITIONS) {
            audit("OPTIONS-SLOT-FULL", `${action.ticker}: tier dispatcher skipped SELL_CSP — options slots full (${tierOptionsSlotsUsed}/${MAX_OPTIONS_POSITIONS})`);
            noteCspGate(action, "rejected_options_slots", `options slots full (${tierOptionsSlotsUsed}/${MAX_OPTIONS_POSITIONS})`);
            continue;
          }
          // CSP SWEEP/RESUBMIT LOOP FIX 2026-10-13: don't re-submit a CSP on an
          // underlying whose limit was just swept as non-marketable, nor on one
          // that already has a resting sell-to-open option order — either way
          // the new order only restarts the submit/cancel loop.
          // PRICE LADDER 2026-11-19 (server/cspSweepCooldown.ts): how many of today's put limits
          // on this underlying the market declined decides the next price and the wait before it.
          let cspLadder = cspLadderStep(0, cspLadderOn, SWEPT_CSP_COOLDOWN_MINUTES);
          if (action.action === "SELL_CSP") {
            cspLadder = cspLadderStep(
              countUnfilledRestedCspSince(Array.isArray(recentClosedOrdersForCsp) ? recentClosedOrdersForCsp : [],
                String(action.ticker), cspLadderSinceMs, STALE_ORDER_MINUTES),
              cspLadderOn, SWEPT_CSP_COOLDOWN_MINUTES);
            if (cspLadder.exhausted) {
              audit("CSP-SKIP", `${action.ticker}: tier dispatcher skipped SELL_CSP — ${cspLadder.step} put limits rested unfilled today (the last at the bid); no further attempt until tomorrow`);
              noteCspGate(action, "rejected_csp_resubmit", `${cspLadder.step} put limits rested unfilled today, the last at the bid`);
              continue;
            }
            const cspGate = shouldDispatchCsp(action.ticker, {
              now: Date.now(),
              sweptAt: sweptCspAt[String(action.ticker).toUpperCase()],
              openOrders: Array.isArray(freshOpenOrdersForTiers) ? freshOpenOrdersForTiers : [],
              openStructureUnderlyings: openMlegUnderlyings(freshOpenOrdersForTiers),
              cooldownMinutes: cspLadder.cooldownMinutes,
              closedOrders: Array.isArray(recentClosedOrdersForCsp) ? recentClosedOrdersForCsp : [],
              staleMinutes: STALE_ORDER_MINUTES,
            });
            if (!cspGate.dispatch) {
              audit("CSP-SKIP", `${action.ticker}: tier dispatcher skipped SELL_CSP — ${cspGate.detail}`);
              noteCspGate(action, "rejected_csp_resubmit", String(cspGate.detail || "swept or resting order"));
              continue;
            }
          }
          // ENTRY SHADOW MODE (2026-10-28): an entry already shadow-logged
          // today is not re-dispatched — emulates the open position.
          const tierSleeve: EntrySleeve | null = action.action === "BUY" ? "stocks"
            : (action.action === "SELL_CSP" || action.action === "BUY_PUT") ? "options" : null;
          if (tierSleeve && isEntryShadowed(tierSleeve) && shadowEntryBook.has(tierSleeve, String(action.ticker))) {
            continue;
          }
          try {
            // ── TIER 1/2: SELL CSP ────────────────────────────────────────────
            // CSPs are options trades — use the Python options_execution path
            // via placeOptionsOrder. The Python side picks the actual contract
            // based on metadata (target_dte, target_delta).
            if (action.action === "SELL_CSP") {
              // Delegate to Python options_execution which handles strike/expiry
              // selection based on target_delta and target_dte_min/max in metadata.
              // [REPAIR] 2026-10-27 (audit §6.8 N8): size_pct and metadata were
              // in this payload but never handed to select_contract, so tier
              // sizing (T1 stress/DD scalars, T2 leverage) never reached
              // execution. Now passed; select_contract caps at MAX_OPTIONS_PCT.
              // CASH RESERVE 2026-11-06: no room above the reserve -> skipped (shadow-logged).
              const cspFit: ReserveFit = tierReserve.fitOpen();
              if (cspFit.action === "block") {
                noteReserve(String(action.ticker), cspFit, tierReserve, "tier dispatcher", tierCashAvailable);
                noteCspGate(action, "rejected_cash_reserve", cspFit.reason);
                continue;
              }
              const cspPayload = {
                ticker: action.ticker,
                strategy: "sell_cash_secured_put",  // matches options_execution.select_contract
                price: 0,  // Python will fetch current price
                equity: equity,
                cash: tierCashAvailable,
                size_pct: action.size_pct,
                metadata: action.metadata,
              };
              // PRICE LADDER 2026-11-19: a first attempt sends no walk (the selector's own 30%)
              if (cspLadder.step > 0 && cspLadder.walk != null) {
                cspPayload.metadata = { ...(action.metadata ?? {}), price_walk: cspLadder.walk, price_step: cspLadder.step };
                audit("CSP-LADDER", `${action.ticker}: put attempt ${cspLadder.step + 1} of ${CSP_PRICE_WALKS.length} today — ${cspLadder.step} earlier limit(s) rested unfilled, so this one asks ${Math.round(cspLadder.walk * 100)}% of the way from mid to the bid${cspLadder.walk >= 1 ? " (the bid)" : ""}`);
              }
              const cspTmpPath = `/tmp/tier_csp_${action.ticker}_${Date.now()}.json`;
              fs.writeFileSync(cspTmpPath, JSON.stringify(cspPayload));
              try {
                const { stdout } = await execPythonSerialized(
                  `python3 -c "
import json, sys; sys.path.insert(0, '.')
from options_execution import select_contract, submit_options_order
data = json.load(open('${cspTmpPath}'))
import os; os.remove('${cspTmpPath}')
contract = select_contract(data['ticker'], data['strategy'], data['price'], data['equity'], cash_available=data.get('cash'), size_pct=data.get('size_pct'), metadata=data.get('metadata'))
if contract.get('error'):
    _err = contract['error']
    # CSP CAPITAL ALLOCATION counterfactual logging (open_questions.md,
    # filed 2026-07-28/2026-08-06): before this, a capital-starved CSP
    # candidate left zero trace beyond a T-FAIL audit line — no way to
    # ever answer 'would reserving a cash sleeve have helped' with
    # evidence, per CLAUDE.md's COUNTERFACTUAL LOGGING mandate. Only the
    # two _select_sell_put error messages that mean capital-insufficient
    # (not a data/liquidity failure) carry 'budget' or 'capital'.
    if 'budget' in _err or 'capital' in _err:
        try:
            import shadow_portfolio
            _meta = data.get('metadata') or {}
            shadow_portfolio.log_candidate(
                ticker=data['ticker'], features={}, score=0.0,
                decision='rejected_capital', decision_reason=_err,
                entry_price=contract.get('price', 0.0),
                vxx_ratio=_meta.get('vxx_ratio', 1.0),
                regime_label=_meta.get('regime_label', 'unknown'),
            )
        except Exception:
            pass
    print(json.dumps({'status': 'error', 'reason': _err}))
else:
    # ENTRY SHADOW MODE (2026-10-28, entry_shadow.py): the open is logged, not submitted.
    import entry_shadow, kill_latch
    if entry_shadow.is_shadowed('options'):
        result = entry_shadow.shadow_option_open(contract, data['ticker'], data['price'], source='tier_dispatcher.SELL_CSP', strategy=data['strategy'])
    else:
        try:
            # KILL LATCH 2026-11-12 (KNOWN BROKEN #51): Node's latch is re-read AT the order
            kill_latch.check_opening_allowed(contract.get('occ_symbol') or data['ticker'], 'tier SELL_CSP open')
            result = submit_options_order(contract)
        except kill_latch.EntryBlocked as _kb:
            result = kill_latch.blocked_order(_kb)
    result['cash_required'] = contract.get('cash_required', 0)
    # [RULE-REVIEW] 2026-10-27 (ORPHAN EXITS): this branch never registered
    # the entry, so every later close of a tier CSP was an orphan_exit.
    # Recording only (a pending marker resolved on the confirmed fill).
    if result.get('status') in ('submitted', 'filled', 'pending_new', 'accepted'):
        try:
            from options_manager import register_pending_entry_feedback
            register_pending_entry_feedback(contract.get('occ_symbol', ''), data['ticker'], contract.get('side', 'sell'))
        except Exception as _pe:
            print(f'pending entry marker failed: {_pe}', file=sys.stderr)
    print(json.dumps(result))
"`,
                  { timeout: 30000 }
                );
                const r = JSON.parse(stdout.trim());
                tierDecisionRows.push(tierDecision(action, r));
                if (r.status === SHADOW_ORDER_STATUS) {
                  // Shadowed open: the slot and cash it WOULD have used are
                  // consumed in this loop so the rest of the batch sees the
                  // book live would have seen; nothing rests at the broker.
                  noteShadowEntry({
                    sleeve: "options", ticker: String(action.ticker), source: "tier_dispatcher.SELL_CSP", side: r.side || "sell",
                    qty: Number(r.qty) || 1, price: 0, notional: parseFloat(r.cash_required) || 0, score: 0,
                    instrument: r.occ_symbol || String(action.ticker),
                  }, null);
                  tierOptionsSlotsUsed++;
                  tierCashAvailable -= (parseFloat(r.cash_required) || 0);
                  tierReserve.spend(parseFloat(r.cash_required) || 0);
                } else if (r.status === "submitted" || r.status === "filled") {
                  audit("T" + action.tier, `SELL_CSP ${action.ticker} | ${action.reason}`);
                  tierOptionsSlotsUsed++;
                  tierCashAvailable -= (parseFloat(r.cash_required) || 0);
                  tierReserve.spend(parseFloat(r.cash_required) || 0);
                  // STALE-ORDER-SWEEP FIX 2026-08-22: options entries were never
                  // registered in `openOrders`, so sweepStaleOrders() (tier1Reflex,
                  // every ~45s) had nothing to cancel — a resting DAY limit CSP
                  // that never fills squatted a MAX_OPTIONS_POSITIONS slot for
                  // hours (live evidence: NU/XLP puts still "accepted" 2+ hours
                  // after submission, both counted by countOpenOptionsOpeningOrders
                  // into a real 6/6 OPTIONS-SLOT-FULL block on TLT/IBIT/CSX all
                  // afternoon). This is the same dead-mechanism class for every
                  // other order-submission site in this file — see the new KNOWN
                  // BROKEN entry filed this session for the rest.
                  if (r.order_id) {
                    openOrders.push({
                      orderId: r.order_id,
                      ticker: action.ticker,
                      score: 0,
                      placedAt: Date.now(),
                      side: r.side || "sell",
                      qty: Number(r.qty) || 1,
                      limitPrice: Number(r.limit_price) || 0,
                      cspUnderlying: String(action.ticker).toUpperCase(),
                    });
                  }
                } else if (r.status === KILL_BLOCKED_ORDER_STATUS) {
                  // KILL LATCH 2026-11-12 (KNOWN BROKEN #51): the Python open read Node's latch
                  // at the order and sent nothing (not a failure: the latch is on).
                  audit("KILL-SWITCH", `SELL_CSP ${action.ticker} not sent — ${String(r.detail || "Node kill latch set").slice(0, 160)}`);
                  noteCspGate(action, "rejected_killswitch", String(r.detail || "Node kill switch on — read at the order"));
                } else {
                  audit("T" + action.tier + "-FAIL", `${action.ticker}: ${r.reason || r.detail || 'unknown'}`);
                }
              } catch (e: any) {
                audit("T" + action.tier + "-ERR", `${action.ticker}: ${e?.message?.slice(0,120)}`);
              }
            }

            // ── TIER 3: BUY SPY/QQQ at 2x ───────────────────────────────────────
            // Stock/ETF — use direct alpaca() call
            else if (action.action === "BUY") {
              const acctT3 = await alpaca("/v2/account");
              const buyingPower = parseFloat(acctT3.buying_power || "0");
              const targetDollars = equity * action.size_pct;

              // Fetch current price to compute shares
              const snap = await alpaca(`/v2/stocks/${action.ticker}/snapshot`).catch(() => null);
              const currentPrice = parseFloat(snap?.latestTrade?.p || snap?.dailyBar?.c || 0);
              if (currentPrice > 0 && targetDollars <= buyingPower) {
                const shares = Math.floor(targetDollars / currentPrice);
                if (shares > 0 && isEntryShadowed("stocks")) {
                  // ENTRY SHADOW MODE (2026-10-28): logged, not ordered.
                  noteShadowEntry({
                    sleeve: "stocks", ticker: String(action.ticker), source: "tier_dispatcher.T3_BUY", side: "buy",
                    qty: shares, price: currentPrice, notional: shares * currentPrice, score: 0,
                  }, tierShadowEntries);
                  tierDecisionRows.push(tierDecision(action, { status: SHADOW_ORDER_STATUS }, { qty: shares, price: currentPrice }));
                } else if (shares > 0) {
                  // KILL LATCH (2026-11-12, KNOWN BROKEN #51 residual): the account and
                  // snapshot reads above came after the dispatcher's loop-top check.
                  if (state.killSwitch) {
                    for (const rest of result.tier_actions.slice(result.tier_actions.indexOf(action))) {
                      noteCspGate(rest, "rejected_killswitch", "Node kill switch on — dispatcher ended");
                    }
                    break;
                  }
                  const orderParams = getOrderParams(currentPrice);
                  try {
                    const t3OrderResult = await alpaca("/v2/orders", {
                      method: "POST",
                      body: JSON.stringify({
                        symbol: action.ticker,
                        qty: String(shares),
                        side: "buy",
                        ...orderParams,
                      }),
                    });
                    audit("T3", `BUY ${shares} ${action.ticker} @ ~$${currentPrice.toFixed(2)} | ${action.reason}`);
                    tierDecisionRows.push(tierDecision(action, { status: t3OrderResult?.status || "submitted", order_id: t3OrderResult?.id }, { qty: shares, price: currentPrice }));
                    // STALE-ORDER-SWEEP FIX (KNOWN BROKEN #32 continuation,
                    // Tier 3 BUY): getOrderParams' 'new_entry' default is
                    // ALWAYS a DAY limit order (never market — orderParams.ts)
                    // — register it so sweepStaleOrders() (tier1Reflex, every
                    // ~45s) can free it if it never fills, matching every
                    // other entry-side fix already shipped for this item.
                    if (t3OrderResult?.id) {
                      openOrders.push({
                        orderId: t3OrderResult.id,
                        ticker: action.ticker,
                        score: 0,
                        placedAt: Date.now(),
                        side: "buy",
                        qty: shares,
                        limitPrice: Number(orderParams.limit_price) || 0,
                      });
                    }
                  } catch (e: any) {
                    audit("T3-FAIL", `${action.ticker}: ${e?.message?.slice(0,120)}`);
                    tierDecisionRows.push(tierDecision(action, { status: "error", reason: String(e?.message || "order failed").slice(0, 160) }, { qty: shares, price: currentPrice }));
                  }
                }
              } else {
                audit("T3-SKIP", `${action.ticker}: insufficient BP or no price`);
                tierDecisionRows.push(tierDecision(action, { status: "error", reason: "insufficient buying power or no price" }, null));
              }
            }

            // ── TIER 4: BUY OTM SPY PUT (tail hedge) ───────────────────────────
            else if (action.action === "BUY_PUT") {
              // Tail hedge — same options execution path as CSP, different strategy
              const hedgePayload = {
                ticker: action.ticker,
                strategy: "buy_put",  // tail hedge = long OTM put; matches options_execution.select_contract
                price: 0,
                equity: equity,
                size_pct: action.size_pct,
                metadata: action.metadata,
              };
              const hedgeTmpPath = `/tmp/tier_hedge_${action.ticker}_${Date.now()}.json`;
              fs.writeFileSync(hedgeTmpPath, JSON.stringify(hedgePayload));
              try {
                const { stdout } = await execPythonSerialized(
                  `python3 -c "
import json, sys; sys.path.insert(0, '.')
from options_execution import select_contract, submit_options_order
data = json.load(open('${hedgeTmpPath}'))
import os; os.remove('${hedgeTmpPath}')
contract = select_contract(data['ticker'], data['strategy'], data['price'], data['equity'], size_pct=data.get('size_pct'), metadata=data.get('metadata'))
if contract.get('error'):
    print(json.dumps({'status': 'error', 'reason': contract['error']}))
else:
    # ENTRY SHADOW MODE (2026-10-28, entry_shadow.py): the open is logged, not submitted.
    import entry_shadow, kill_latch
    if entry_shadow.is_shadowed('options'):
        result = entry_shadow.shadow_option_open(contract, data['ticker'], data['price'], source='tier_dispatcher.BUY_PUT', strategy=data['strategy'])
    else:
        try:
            # KILL LATCH 2026-11-12 (KNOWN BROKEN #51): Node's latch is re-read AT the order
            kill_latch.check_opening_allowed(contract.get('occ_symbol') or data['ticker'], 'tier BUY_PUT open')
            result = submit_options_order(contract)
        except kill_latch.EntryBlocked as _kb:
            result = kill_latch.blocked_order(_kb)
    # [RULE-REVIEW] 2026-10-27 (ORPHAN EXITS): see the SELL_CSP branch.
    if result.get('status') in ('submitted', 'filled', 'pending_new', 'accepted'):
        try:
            from options_manager import register_pending_entry_feedback
            register_pending_entry_feedback(contract.get('occ_symbol', ''), data['ticker'], contract.get('side', 'buy'))
        except Exception as _pe:
            print(f'pending entry marker failed: {_pe}', file=sys.stderr)
    print(json.dumps(result))
"`,
                  { timeout: 30000 }
                );
                const r = JSON.parse(stdout.trim());
                tierDecisionRows.push(tierDecision(action, r));
                if (r.status === SHADOW_ORDER_STATUS) {
                  noteShadowEntry({
                    sleeve: "options", ticker: String(action.ticker), source: "tier_dispatcher.BUY_PUT", side: r.side || "buy",
                    qty: Number(r.qty) || 1, price: 0, notional: 0, score: 0, instrument: r.occ_symbol || String(action.ticker),
                  }, null);
                } else if (r.status === "submitted" || r.status === "filled") {
                  audit("T4", `BUY_PUT ${action.ticker} hedge | ${action.reason}`);
                  // STALE-ORDER-SWEEP FIX 2026-08-22: same gap as the SELL_CSP
                  // branch above — register the resting DAY limit order so
                  // sweepStaleOrders() can actually cancel it if it never fills.
                  if (r.order_id) {
                    openOrders.push({
                      orderId: r.order_id,
                      ticker: action.ticker,
                      score: 0,
                      placedAt: Date.now(),
                      side: r.side || "buy",
                      qty: Number(r.qty) || 1,
                      limitPrice: Number(r.limit_price) || 0,
                    });
                  }
                } else if (r.status === KILL_BLOCKED_ORDER_STATUS) {
                  // KILL LATCH 2026-11-12 (KNOWN BROKEN #51): see the SELL_CSP branch.
                  audit("KILL-SWITCH", `BUY_PUT ${action.ticker} not sent — ${String(r.detail || "Node kill latch set").slice(0, 160)}`);
                } else {
                  audit("T4-FAIL", `${action.ticker}: ${r.reason || r.detail || 'unknown'}`);
                }
              } catch (e: any) {
                audit("T4-ERR", `${action.ticker}: ${e?.message?.slice(0,120)}`);
              }
            }
          } catch (e: any) {
            audit("TIER-DISPATCH-ERR", `T${action.tier} ${action.ticker}: ${e?.message?.slice(0,120)}`);
          }
        }
        await flushShadowEntries(tierShadowEntries, "tier dispatcher");
        journalDecisions(tierDecisionRows);
        // One shadow-log call per dispatcher loop (see cspGateRejections above).
        if (cspGateRejections.length > 0) {
          const cspGateTmpPath = `/tmp/csp_gate_shadow_${Date.now()}.json`;
          try {
            fs.writeFileSync(cspGateTmpPath, JSON.stringify({ rejections: cspGateRejections }));
            const logged = await pythonCall(
              "csp_gate_shadow",
              { rejections: cspGateRejections },
              `python3 -c "import json, sys; sys.path.insert(0, '.'); from tiered_strategy import log_csp_gate_shadow; d = json.load(open('${cspGateTmpPath}')); print(json.dumps(log_csp_gate_shadow(d['rejections'])))"`,
              { timeout: 20000 }
            );
            const counts: Record<string, number> = {};
            for (const g of cspGateRejections) counts[g.decision] = (counts[g.decision] || 0) + 1;
            audit("SHADOW-GATES", `csp: ${cspGateRejections.length} gate rejection(s) ${JSON.stringify(counts)} → shadow log via ${logged.via}: ${logged.success ? JSON.stringify(logged.result) : String(logged.result?.error || "failed").slice(0, 120)}`);
          } catch (cspGateErr) {
            audit("SHADOW-GATES", `csp: shadow log failed (measurement only, dispatcher unaffected): ${(cspGateErr instanceof Error ? cspGateErr.message : String(cspGateErr)).slice(0, 120)}`);
          } finally {
            try { fs.unlinkSync(cspGateTmpPath); } catch (unlinkErr) { console.warn(`[shadow-gates] temp file not removed: ${cspGateTmpPath}`); }
          }
        }
        if (tierActionsDeferred > 0) {
          audit("TIER-DEFER", tierDeferAuditMessage(tierActionsDeferred));
        }
      }

      // Surface kill-switch warnings
      if (result.kill_status) {
        if (result.kill_status.killed) {
          audit("KILL-SWITCH", `FIRED: ${result.kill_status.kill_reason}`);
        }
        for (const warning of (result.kill_status.warnings || [])) {
          audit("KILL-WARN", warning);
        }
      }
      // ENGINE KILL VISIBILITY (KNOWN BROKEN #49): remember what the engine
      // reported so /api/health can compare it with Node's latch, and say so
      // ONCE AN HOUR (not once a scan — FIRED above already does that) while
      // the engine refuses every entry and Node still reads active.
      lastEngineKill = engineKillSnapshot(result, Date.now());
      if (lastEngineKill) {
        const ekHealth = engineKillHealth(lastEngineKill, state.killSwitch, Date.now());
        if (shouldAuditEngineKill(ekHealth, lastEngineKillAuditAtMs, Date.now())) {
          lastEngineKillAuditAtMs = Date.now();
          audit("ENGINE-KILL-LATCHED", engineKillAuditLine(lastEngineKill, ekHealth));
        }
      }

      // Surface the tier engine's OWN internal kill switch (tiered_strategy.py
      // master_kill_switch — distinct from kill_status above). Without this,
      // tier_actions silently staying empty is indistinguishable from "no
      // eligible CSP candidates today" (see the tier_kill_status field added
      // in bot_engine.py's scan_market return, 2026-07-11).
      if (result.tier_kill_status?.killed) {
        audit("TIER-KILL", `Tier engine blocked: ${result.tier_kill_status.kill_reason}`);
      }
      // 2026-11-20 (tier_macro_guard.py): the scan had no VXX reading of its own
      // and the tier engine used the last real one. A scan with none at all is the
      // TIER-KILL row above. Counting these rows is how the guard is judged.
      if (result.tier_macro?.source === "held") {
        audit("TIER-MACRO", String(result.tier_macro.reason || "held VXX reading").slice(0, 200));
      }

      // REGIME ENGINE (2026-10-28, docs/regime/FINDINGS.md step 3): the scan
      // carries the engine's state when VOLTRADE_REGIME_ENGINE is on. One
      // audit line per composite transition and one when an update failed
      // (a stale state must be loud, never silent). Shadow — nothing acts.
      // REPAIR 2026-11-27 (KNOWN BROKEN #64): the engine persists `transition`
      // with its state and returns that state on every scan until the bar date
      // advances, so auditing whenever the field was set wrote one transition
      // once a scan (177 rows in 44 h for CALM_BULL -> CRISIS of 2026-11-25).
      // The last transition audited is read back from the audit log once per
      // container, so a restart does not write it again either.
      if (result.regime?.transition?.to) {
        if (lastRegimeTransitionKey === null) {
          try {
            lastRegimeTransitionKey = regimeTransitionKeyOfLine(
              queryAuditLog(db, { limit: 1, type: "REGIME-TRANSITION" })[0]?.message) ?? "";
          } catch { lastRegimeTransitionKey = ""; }
        }
        const regimeTransition = regimeTransitionAuditOnce(result.regime, lastRegimeTransitionKey);
        if (regimeTransition) {
          audit("REGIME-TRANSITION", regimeTransition.line);
          lastRegimeTransitionKey = regimeTransition.key;
        }
      }
      if (result.regime?.error) audit("REGIME-STALE", `regime engine update failed: ${String(result.regime.error).slice(0, 160)}`);
      // step 6: a sizer that fell back to 1.0 on a stale state (counted by regime_engine,
      // reset daily) is audited once per new occurrence — never silently.
      const staleFallbacks = Number(result.regime_sizing?.stale_fallbacks ?? 0);
      if (staleFallbacks > lastRegimeStaleFallbacks) {
        audit("REGIME-STALE", `sizing fell back to 1.0 on a stale regime state (${staleFallbacks} today; state as_of ${result.regime?.as_of ?? "?"})`);
      }
      lastRegimeStaleFallbacks = staleFallbacks;
      // 2026-11-06 regime risk budget: the budget the tier engine's satellite headroom used and
      // the drivers that cut it, once per (as_of, band, applied).
      const riskBudgetAudit = regimeBudgetAudit(result.risk_budget, lastRiskBudgetAuditKey);
      if (riskBudgetAudit) {
        audit("RISK-BUDGET", riskBudgetAudit.line);
        lastRiskBudgetAuditKey = riskBudgetAudit.key;
      }

    } catch (err: any) {
      tier2LastScanFailed = true;
      console.error("[tier2-scan]", err?.message || err);

      if (err?.daemonFailure) {
        // DAEMON-TIMEOUT-VISIBILITY 2026-07-10: this failure came from the
        // Unix-socket RPC path (run_full_scan is HEAVY_DAEMON_ONLY, never
        // falls back to subprocess), so err.stderr/stdout/code/signal below
        // are all undefined and the classification logic they feed produces
        // the content-free "code=? signal=none" line seen recurring in the
        // audit log 2026-07-10 (18:22-19:57, 7x in ~90min) — plus a Node
        // process memory snapshot that describes the wrong process (bot.ts,
        // not the daemon). Probe the daemon's own health instead so the
        // audit trail can actually distinguish "daemon genuinely hung on a
        // slow scan" from "daemon piling up abandoned dispatch threads"
        // (voltrade_daemon.py's REQUEST_TIMEOUT_SEC join() abandons the
        // worker thread rather than killing it — active_dispatches surfaces
        // that pileup if it's happening). Short 5s timeout: if the daemon
        // is saturated enough to not even answer a trivial health call,
        // that itself is the finding.
        let daemonState = "";
        try {
          const h = await pythonRpc("health", {}, 5000);
          // BUGFIX 2026-07-11: pythonRpc's raw return is the RPC envelope
          // {status, result} (voltrade_daemon.py's dispatch() at "return
          // {status: ok, result: result}") — _health()'s own fields (uptime,
          // rss, the dispatch counter) live one level down, not on the
          // envelope itself. Reading the "alive" field off the top-level
          // envelope (the bug this replaces) was always undefined/falsy for
          // every successful health call, so this branch has logged
          // "non-alive: {full envelope}" for every single TIER2-ERROR
          // daemon-timeout entry since v1.0.266 shipped — the dispatch-count
          // evidence KNOWN BROKEN #18 needs to confirm or refute the
          // zombie-thread-pileup theory was never actually captured.
          const hr = h && h.status === "ok" ? h.result : null;
          // DAEMON-TIMEOUT-VISIBILITY 2026-07-20 (KNOWN BROKEN #18 continuation):
          // active_dispatches alone can't distinguish healthy 2x concurrency from
          // a self-perpetuating cascade — an abandoned run_full_scan zombie thread
          // from the PRIOR timed-out cycle still running and competing for the
          // shared alpaca_throttle bucket with a fresh run_full_scan that just
          // started would also read active_dispatches=2. voltrade_daemon.py now
          // tracks method name + elapsed time per active dispatch; surface it here
          // so the next TIER2-ERROR occurrence's audit line answers "what, and for
          // how long" directly instead of needing a live diag/health poll.
          const dispatchDetail = Array.isArray(hr?.active_dispatch_detail) && hr.active_dispatch_detail.length > 0
            ? ` [${hr.active_dispatch_detail.map((d: any) => `${d.method}:${d.elapsed_sec}s`).join(", ")}]`
            : "";
          // DAEMON-TIMEOUT-VISIBILITY 2026-07-21 (KNOWN BROKEN #18 continuation):
          // the item's own prior NEXT STEP asked for csp_layer2_prefetch's
          // cache_hit/budget_exceeded correlated with a live TIER2-ERROR, but
          // two sessions' live stakeouts (polling /api/diag/timings, which
          // only reflects a scan that already returned) both missed the
          // window. voltrade_daemon.py's health() now reads csp_universe's
          // module-level stats directly (live, even mid-hang), so the
          // correlation lands in the audit line itself the next time this
          // fires — no stakeout required.
          const l2 = hr?.layer2_prefetch;
          const layer2Detail = l2 && Object.keys(l2).length > 0
            ? ` layer2_prefetch={cache_hit=${l2.cache_hit} completed=${l2.completed}/${l2.total} elapsed=${l2.elapsed_sec}s budget_exceeded=${l2.budget_exceeded} age=${l2.age_sec}s}`
            : "";
          // DAEMON-TIMEOUT-VISIBILITY 2026-07-27 (KNOWN BROKEN #18 continuation):
          // every tier_engine_start-stuck occurrence checked this session (11/11
          // since v1.0.503's on_phase instrumentation shipped) read layer2_prefetch
          // cache_hit=true (Layer 2 fast) — Layer 2 was never the explanation for
          // THESE occurrences. Layer 1 (csp_universe._layer1_hard_gates) has its
          // own independent 15-min cache and its cache-miss path (full-universe
          // live snapshot fetch + account-equity fetch) has never been visible
          // here — surface it the same way so the next occurrence can show
          // whether Layer 1, not Layer 2, is what's still running.
          const l1 = hr?.layer1_stats;
          const layer1Detail = l1 && Object.keys(l1).length > 0
            ? ` layer1_stats={cache_hit=${l1.cache_hit} universe_size=${l1.universe_size} elapsed=${l1.elapsed_sec}s age=${l1.age_sec}s}`
            : "";
          // DAEMON-TIMEOUT-VISIBILITY 2026-07-28 (KNOWN BROKEN #18 continuation):
          // live occurrences today show step6_trade_loop_and_options (the options
          // scanner) as the preamble's slowest phase at 233-240s — RECURRING
          // despite v1.0.503's fix for this exact phase. Root cause found this
          // session: Setup 7 (options_scanner.py) calls vol_surface.get_surface_score()
          // for every high_iv/anchor candidate, and THAT function's own spot/chain/
          // bars fetches are not gated by alpaca_throttle — a cost none of this
          // item's prior sessions' models accounted for. Surfacing it the same way
          // so the next occurrence's audit line shows the call count and cumulative
          // elapsed time directly.
          const ss = hr?.surface_score_stats;
          const surfaceDetail = ss && Object.keys(ss).length > 0
            ? ` surface_score_stats={calls=${ss.calls} cache_misses=${ss.cache_misses} cumulative_elapsed=${ss.cumulative_elapsed_sec}s skipped_budget=${ss.skipped_budget ?? 0} age=${ss.age_sec}s}`
            : "";
          // DAEMON-TIMEOUT-VISIBILITY 2026-07-22 (KNOWN BROKEN #18 continuation):
          // layer2_prefetch only answers "was it Layer 2" — the storm's third
          // named mechanism (deep_score's ThreadPoolExecutor shutdown hazard,
          // v1.0.468) shipped and the storm continued unchanged through today's
          // full session (13 fresh TIER2-ERROR occurrences 13:37-19:55Z, same
          // active_dispatches=2/300s signature, all with high layer2_prefetch
          // age — Layer 2 stays refuted). Rather than guess a fourth specific
          // mechanism, read bot_engine.py's own TIMING-DISK file (2026-04-23;
          // already used by /api/diag/timings and /api/system/snapshot) HERE,
          // at the instant the timeout is caught — it is written progressively,
          // phase-by-phase, straight to shared disk (not returned via RPC), so
          // if the stuck run_full_scan dispatch is still mid-flight this read
          // lands on ITS OWN last-completed phase and elapsed time, generalizing
          // the "which phase" question to the whole pipeline instead of only
          // Layer 2 — closing the exact gap the 2026-07-21 session hit trying
          // to live-poll /api/diag/timings from a separate stakeout window
          // (which missed every occurrence because a fresh scan can overwrite
          // the file before a human-timed poll lands). No live stakeout
          // required going forward; the next occurrence's audit line carries it.
          let scanTimingsDetail = "";
          try {
            const timingPaths = ["/data/voltrade/voltrade_scan_timings.json", "/tmp/voltrade_scan_timings.json"];
            for (const tpath of timingPaths) {
              if (fs.existsSync(tpath)) {
                const st = JSON.parse(fs.readFileSync(tpath, "utf8"));
                const nowSec = Date.now() / 1000;
                const lastPhase = st.last_phase_completed ?? (Array.isArray(st.phases) && st.phases.length > 0 ? st.phases[st.phases.length - 1]?.phase : null) ?? "none";
                const anchor = st.last_phase_at ?? st.scan_started;
                const ageSec = typeof anchor === "number" ? Math.round((nowSec - anchor) * 10) / 10 : null;
                // DAEMON-TIMEOUT-VISIBILITY 2026-07-27 #2 (KNOWN BROKEN #18
                // continuation): last_phase+age only says WHERE the kill
                // landed, not why it took 300s to get there. Today's busy-hours
                // occurrences all show last_phase=tier_engine_start with a
                // small age (~20-40s) — i.e. tier1 itself only ran briefly
                // before the outer daemon timeout fired, so the PREAMBLE
                // (universe_load..step10b_defensive_floor) must already have
                // consumed the other ~260-280s. st.phases is written
                // progressively (survives the kill) and already holds each
                // preamble phase's own duration_sec — surface the preamble
                // total and its single slowest phase directly here instead of
                // requiring a future session to catch a live in-progress scan
                // (the last two sessions' stakeouts both missed the window).
                let preambleDetail = "";
                const phases = Array.isArray(st.phases)
                  ? st.phases.filter((p: any) => typeof p?.duration_sec === "number")
                  : [];
                if (phases.length > 0) {
                  const preamblePhases = phases.filter((p: any) => !String(p.phase).startsWith("tier_engine"));
                  const preambleTotal = Math.round(
                    preamblePhases.reduce((sum: number, p: any) => sum + p.duration_sec, 0) * 100
                  ) / 100;
                  const slowest = phases.reduce(
                    (max: any, p: any) => (p.duration_sec > (max?.duration_sec ?? -1) ? p : max),
                    null
                  );
                  preambleDetail = ` preamble={total=${preambleTotal}s slowest=${slowest?.phase}:${slowest?.duration_sec}s}`;
                }
                scanTimingsDetail = ` scan_timings={status=${st.status ?? "?"} last_phase=${lastPhase} age=${ageSec ?? "?"}s}${preambleDetail}`;
                break;
              }
            }
          } catch (timingErr: any) {
            scanTimingsDetail = ` scan_timings={read_error=${String(timingErr?.message || timingErr).slice(0, 80)}}`;
          }
          daemonState = hr && hr.alive
            ? `daemon rss=${hr.rss_mb}MB active_dispatches=${hr.active_dispatches ?? "?"}${dispatchDetail} uptime=${hr.uptime_seconds}s${layer2Detail}${layer1Detail}${surfaceDetail}${scanTimingsDetail}`
            : `daemon health returned non-alive: ${JSON.stringify(h).slice(0, 150)}`;
        } catch (healthErr: any) {
          daemonState = `daemon health probe itself failed: ${String(healthErr?.message || healthErr).slice(0, 120)}`;
        }
        const msg = String(err?.message || err);
        tier2LastFailureDetail = `${msg} — ${daemonState}`.slice(0, 300);
        audit("TIER2-ERROR", `Scan failed via daemon: ${msg} — ${daemonState}`);
      } else {
        // Gather everything useful: stderr, stdout tail (in case Python wrote
        // the error there), exit code, kill signal, and current memory. Without
        // these, OOM kills and buffer overruns both show as "Command failed"
        // with no context.
        const stderr = String(err?.stderr || "");
        const stdout = String(err?.stdout || "");
        // Node's child_process.exec overloads err.code: numeric exit status for
        // non-zero exits, string error name for spawn/buffer failures (e.g.
        // ERR_CHILD_PROCESS_STDIO_MAXBUFFER), and null when the child was killed
        // by a signal. Normalize so the activity log never prints "code=null"
        // or "code=undefined", which look like bugs to operators.
        const rawCode = err?.code;
        const code: string | number =
          rawCode === undefined || rawCode === null || rawCode === "" ? "?" : rawCode;
        const signal = err?.signal || "none";
        const msg = String(err?.message || err);

        // Prefer stderr (where Python tracebacks live), fall back to stdout tail
        const primary = stderr.trim() ? stderr : stdout;
        const tail = primary.length > 800 ? '…' + primary.slice(-800) : primary;

        // Memory snapshot — helps correlate OOM kills
        const mem = process.memoryUsage();
        const memStr = `rss=${Math.round(mem.rss/1024/1024)}MB heap=${Math.round(mem.heapUsed/1024/1024)}/${Math.round(mem.heapTotal/1024/1024)}MB`;

        // Classify: SIGKILL+empty-stderr is almost always OOM or buffer overflow.
        // Compare against rawCode (not the "?" placeholder) so classification
        // still fires when the exec error arrives as a string code.
        let classification = "";
        if (signal === "SIGKILL" && !stderr.trim()) {
          classification = " [likely OOM kill or maxBuffer exceeded]";
        } else if (rawCode === "ERR_CHILD_PROCESS_STDIO_MAXBUFFER") {
          classification = " [stdout buffer exceeded — raise DEFAULT_MAX_BUFFER]";
        } else if (signal === "SIGTERM") {
          classification = " [timed out or killed externally]";
        } else if (rawCode === "ETIMEDOUT") {
          classification = " [exec timeout exceeded]";
        } else if (rawCode === "ENOENT") {
          classification = " [python3 not found on PATH]";
        }

        const detail = tail.trim() || msg;
        tier2LastFailureDetail = `code=${code} signal=${signal}${classification}: ${detail}`.slice(0, 300);
        audit("TIER2-ERROR", `Scan failed (code=${code} signal=${signal} ${memStr})${classification}: ${detail}`);
      }
    }
    // REMOVED 2026-11-06 (rule call "overnight research window off", decided
    // keep-off): the 20:00-04:00 ET overnight research engine called from here
    // was unreachable from the scheduler (scheduleTier2 only calls this inside
    // 04:00-20:00 ET or while the market is open; only a manual owner POST to
    // /api/bot/run-now at night, which no page sends, could reach it), so its
    // heartbeat read "missing" every night.
    // Its one trading output — next-day extreme-mover setups queued at fixed
    // scores 72/68/65 — was never validated. See research/experiments.md.
  }

  // ── CASH RESERVE 2026-11-06 (position_mgmt.py, server/positionMgmt.ts) ────
  // The room above the regime's cash reserve for new satellite capital, from
  // the caller's fresh positions + open orders. Python computes it (daemon
  // route cash_reserve_snapshot, python3 -c fallback); the regime is the last
  // scan's label. Unreadable -> an inactive budget that gates nothing (the
  // fail-open rule of every pre-trade check here), audited.
  async function fetchReserveBudget(positions: unknown[], openOrders: unknown[], equity: number, where: string): Promise<ReserveBudget> {
    const args = { equity, positions, open_orders: openOrders, regime: lastScanResult?.cash_reserve?.regime || null };
    const tmp = `/tmp/cash_reserve_${Date.now()}_${Math.random().toString(36).slice(2, 8)}.json`;
    try {
      fs.writeFileSync(tmp, JSON.stringify(args));
      const call = await pythonCall("cash_reserve_snapshot", args,
        `python3 -c "import json; from position_mgmt import snapshot_rpc; d = json.load(open('${tmp}')); print(json.dumps(snapshot_rpc(**d)))"`,
        { timeout: 20000 });
      const snap = call.success ? parseReserveSnapshot(call.result) : null;
      if (!snap) audit("CASH-RESERVE-ERROR", `${where}: reserve snapshot unavailable (via ${call.via}) — entries not reserve-gated this pass`);
      return new ReserveBudget(snap, equity);
    } catch (e: unknown) {
      audit("CASH-RESERVE-ERROR", `${where}: ${e instanceof Error ? e.message : String(e)}`.slice(0, 220));
      return new ReserveBudget(null, equity);
    } finally {
      try { fs.unlinkSync(tmp); } catch (unlinkErr) { console.warn(`[cash-reserve] temp file not removed: ${tmp}`); }
    }
  }
  // One CASH-RESERVE audit line + a position-management log row per trim/block (6 h dedup per ticker).
  function noteReserve(ticker: string, fit: ReserveFit, budget: ReserveBudget, where: string, wantedValue: number): void {
    if (fit.action === "allow") return;
    const line = reserveAuditLine(ticker, fit, budget.snapshot);
    if (appendPositionMgmtLog({ kind: "cash_reserve", action: fit.action, ticker, summary: line, source: where,
      wanted_value: Math.round(wantedValue * 100) / 100, allowed_value: Math.round(fit.value * 100) / 100,
      regime: budget.snapshot?.regime ?? null, reserve_pct: budget.snapshot?.reservePct ?? null },
      { dedupKey: `${where}|${ticker}|${fit.action}`, dedupMs: 6 * 3600_000 })) audit("CASH-RESERVE", line);
  }

  // ── Tier 2 trade execution helper ─────────────────────────────────────────

  async function executeTrades(trades: any[], equity: number) {
    const positions = await alpaca("/v2/positions").catch(() => []);
    const held = Array.isArray(positions) ? positions.map((p: any) => p.symbol) : [];
    // Count stock and options positions separately
    // Exclude floor + third-leg positions from active trading heat check
    // (FLOOR_AND_LEG_TICKERS, module scope).
    const stockPositions = Array.isArray(positions)
      ? positions.filter((p: any) => (p.asset_class || "us_equity") === "us_equity").length
      : held.length;
    // BUG FIX 2026-07-29: was hardcoded to 3, a stale local constant that
    // predates system_config.py's dedicated MAX_OPTIONS_POSITIONS key
    // (added 2026-07-11, KNOWN BROKEN #3 fix). Now reads the module-scope
    // MAX_OPTIONS_POSITIONS (hoisted 2026-08-03 so this path and the tier
    // dispatcher's SELL_CSP gate can never drift from each other again —
    // see countOptionsPositions() and the RACE FIX comment at the tier
    // dispatcher).
    const optionsPositions = countOptionsPositions(positions);
    // CROSS-CYCLE RACE FIX 2026-08-15 (KNOWN BROKEN #30, third recurrence,
    // wishlist.md Option 1): mirrors the tier dispatcher's identical fix —
    // a still-resting SELL_CSP limit order from a prior cycle (or from the
    // tier dispatcher earlier in THIS cycle) is a real slot commitment not
    // yet reflected in /v2/positions. Count it here too so both
    // options-opening paths agree on live state, not just filled state.
    // nested=true (2026-11-06): a resting multi-leg order carries its legs, so its
    // opening legs count as slots and its collateral reaches the cash reserve below.
    const openOptionsOrdersForExec = await alpaca("/v2/orders?status=open&nested=true").catch(() => []);
    const optionsOrdersPending = countOpenOptionsOpeningOrders(
      Array.isArray(openOptionsOrdersForExec) ? openOptionsOrdersForExec : []
    );
    let slotsUsed = stockPositions;  // Only count stocks against MAX_POSITIONS
    let optionsSlotsUsed = optionsPositions + optionsOrdersPending;
    let totalDeployed = Array.isArray(positions)
      ? positions.reduce((sum: number, p: any) => {
          if (FLOOR_AND_LEG_TICKERS.has(p.symbol)) return sum; // Don't count floor/leg positions
          return sum + Math.abs(parseFloat(p.market_value || "0"));
        }, 0)
      : 0;
    const pendingOrderIds: Array<{orderId: string; trade: any; side: string; qty: number}> = [];
    // CASH RESERVE 2026-11-06: every entry below spends from the room above the
    // regime's cash reserve (fetchReserveBudget); trims/blocks are audited.
    const reserve = await fetchReserveBudget(Array.isArray(positions) ? positions : [],
      Array.isArray(openOptionsOrdersForExec) ? openOptionsOrdersForExec : [], equity, "executeTrades");
    // ENTRY SHADOW MODE (2026-10-28): would-be stock/ETF entries gated below
    // (one shadow-log write after the loop; options opens are recorded by the
    // Python gate in select_contract's caller / evaluate_and_execute).
    const shadowEntries: NodeShadowEntry[] = [];

    // [RULE-REVIEW] 2026-10-26: every gate below that drops a candidate
    // notes it here, and ONE RPC after the loop relabels the candidate's
    // shadow record (logged "taken" by deep_score) with the real reason it
    // was never ordered — the same correction scan_market already makes for
    // its own sector/spread/sizing filters. Measurement only: no gate's
    // behaviour changes. Bucket names must not collide with the Python-side
    // ones (rejected_heat is the SECTOR block, so HEAT-CAP is
    // rejected_exposure_cap). A `break` drops every later trade too, so the
    // remainder is labelled with the break's own reason.
    const gateRejections: Array<{ ticker: string; decision: string; reason: string }> = [];
    // DECISION JOURNAL (2026-11-06, server/decisionJournal.ts): every entry
    // and gate refusal below, appended in one write after the loop.
    const decisionRows: Array<DecisionRow | null> = [];
    type GateTrade = { ticker?: string; _consumed?: boolean };
    const noteGate = (t: GateTrade | null | undefined, decision: string, reason: string) => {
      if (t && t.ticker && !t._consumed) {
        gateRejections.push({ ticker: String(t.ticker), decision, reason: String(reason).slice(0, 200) });
        if (decision !== "rejected_held") decisionRows.push(skipDecision(t, decision, reason));
      }
    };
    const noteRemaining = (from: GateTrade, decision: string, reason: string) => {
      const start = trades.indexOf(from);
      for (const t of trades.slice(start < 0 ? 0 : start)) {
        noteGate(t, held.includes(t.ticker) ? "rejected_held" : decision,
          held.includes(t.ticker) ? "already holding" : reason);
      }
    };

    for (const trade of trades) {
      if (state.killSwitch) {
        noteRemaining(trade, "rejected_killswitch", "Node kill switch on — loop ended");
        break;
      }
      const isOptionsTrade = trade.trade_type === "options" || (trade.use_options && trade.options_strategy !== "stock");
      // Options have separate slot limit from stocks
      if (isOptionsTrade) {
        if (optionsSlotsUsed >= MAX_OPTIONS_POSITIONS) {
          audit("OPTIONS-SLOT-FULL", `${trade.ticker}: options slots full (${optionsSlotsUsed}/${MAX_OPTIONS_POSITIONS})`);
          noteGate(trade, "rejected_options_slots", `options slots full (${optionsSlotsUsed}/${MAX_OPTIONS_POSITIONS})`);
          continue;  // Skip this options trade, but continue checking remaining trades
        }
      } else {
        if (slotsUsed >= MAX_POSITIONS) {
          noteRemaining(trade, "rejected_stock_slots", `stock slots full (${slotsUsed}/${MAX_POSITIONS}) — loop ended, later options trades dropped too`);
          break;  // Stock slots full
        }
      }
      if (trade.score < state.minScoreThreshold) {
        audit("SKIP", `${trade.ticker}: score ${trade.score} < threshold ${state.minScoreThreshold}`);
        noteGate(trade, "rejected_node_score", `score ${trade.score} < Node threshold ${state.minScoreThreshold}`);
        continue;
      }
      if (held.includes(trade.ticker)) { noteGate(trade, "rejected_held", "already holding"); continue; }
      if ((trade as any)._consumed) continue;
      // ENTRY SHADOW MODE: a candidate already shadow-entered today is treated
      // like a held one (no re-evaluation, no second record) — its deep_score
      // record is relabelled shadow_mode_repeat instead of staying "taken".
      const tradeSleeve: EntrySleeve = isOptionsTrade ? "options" : "stocks";
      if (isEntryShadowed(tradeSleeve) && shadowEntryBook.has(tradeSleeve, trade.ticker)) {
        noteGate(trade, SHADOW_REPEAT_DECISION, `shadow entry already logged today (${tradeSleeve}) — emulates an open position`);
        continue;
      }
      // Skip tickers blocked after 3 same-ticker stops today
      if (Array.isArray((state as any).dailyBlockedTickers) && (state as any).dailyBlockedTickers.includes(trade.ticker)) {
        audit("SKIP", `${trade.ticker}: blocked for today after repeated stop-losses`);
        noteGate(trade, "rejected_daily_block", "blocked for today after repeated stop-losses");
        continue;
      }

      // Dynamic sizing: trust position_sizing.py output but enforce absolute ceiling
      const effectiveCeiling = MAX_POSITION_SIZE * state.positionSizeMultiplier;
      if (trade.position_value > equity * effectiveCeiling) {
        audit("SIZE-CAP", `${trade.ticker}: $${trade.position_value} exceeds ceiling ${(effectiveCeiling * 100).toFixed(1)}%`);
        noteGate(trade, "rejected_size_cap", `$${trade.position_value} exceeds ceiling ${(effectiveCeiling * 100).toFixed(1)}%`);
        continue;
      }

      // Portfolio heat check — total deployed capital
      if (totalDeployed + trade.position_value > equity * MAX_TOTAL_EXPOSURE) {
        audit("HEAT-CAP", `${trade.ticker}: total exposure would exceed ${(MAX_TOTAL_EXPOSURE * 100)}%`);
        noteRemaining(trade, "rejected_exposure_cap", `total exposure would exceed ${(MAX_TOTAL_EXPOSURE * 100)}% — loop ended`);
        break;
      }

      // ══════════════════════════════════════════════════════════════
      // ITEM 14 FIX 2026-04-20: Pre-trade correlation check
      // Before adding a new position, check if it would over-concentrate
      // the book by sector. Prevents tech sell-offs from killing the book
      // when 10+ positions are all tech. Uses risk_kill_switch.check_correlation_pre_trade.
      // ══════════════════════════════════════════════════════════════
      try {
        const corrCall = await pythonCall(
          "check_correlation_pre_trade",
          { new_ticker: trade.ticker, positions: Array.isArray(positions) ? positions : [], max_sector_pct: 0.40 },
          `python3 -c "import json, sys; sys.path.insert(0, '.'); from risk_kill_switch import check_correlation_pre_trade; pos = ${JSON.stringify(Array.isArray(positions) ? positions : [])}; r = check_correlation_pre_trade('${trade.ticker}', pos, 0.40); print(json.dumps(r))"`,
          { timeout: 5000 }
        );
        if (corrCall.success && corrCall.result && corrCall.result.allowed === false) {
          audit("CORR-CAP", `${trade.ticker}: ${corrCall.result.reason}`);
          noteGate(trade, "rejected_corr_cap", String(corrCall.result.reason || "sector over-concentrated"));
          continue;  // Skip this trade — sector over-concentrated
        }
      } catch (corrErr: any) {
        // Fail-open — don't block trades on our bug
      }

      // Exchange halt check (via position_sizing.py)
      // OPT 2026-04-20: daemon first, subprocess fallback
      try {
        const haltCall = await pythonCall(
          "check_halt", { ticker: trade.ticker },
          `python3 -c "from position_sizing import check_halt_status; import json; print(json.dumps(check_halt_status('${trade.ticker}')))"`,
          { timeout: 8000 }
        );
        const haltResult = haltCall.success ? haltCall.result : { halted: false };
        if (haltResult.halted) {
          audit("HALT-SKIP", `${trade.ticker}: stock is halted (status: ${haltResult.status})`);
          noteGate(trade, "rejected_stock_halted", `stock is halted (status: ${haltResult.status})`);
          continue;
        }
      } catch (err: any) {
        audit("HALT-CHECK-WARN", `${trade.ticker}: halt check failed, proceeding`);
      }

      // Max retry check — stop re-submitting orders for tickers that keep failing
      // (Fix 2026-04-10: ELAB had 10 canceled orders from this retry loop)
      const priorAttempts = orderAttemptCounts[trade.ticker] || 0;
      if (priorAttempts >= MAX_ORDER_ATTEMPTS_PER_TICKER) {
        audit("MAX-RETRY", `${trade.ticker}: skipped — already attempted ${priorAttempts} times today (max ${MAX_ORDER_ATTEMPTS_PER_TICKER})`);
        noteGate(trade, "rejected_max_retry", `already attempted ${priorAttempts} times today (max ${MAX_ORDER_ATTEMPTS_PER_TICKER})`);
        continue;
      }

      // Duplicate order check — skip if we already have a pending order for this ticker.
      // 2026-11-06: an options trade also skips an underlying with a resting multi-leg
      // opening order (its top-level symbol is empty; the legs, read with nested=true,
      // name the underlying), so a second structure never stacks on a resting one.
      try {
        const openOrders = await alpaca("/v2/orders?status=open&nested=true");
        const restingStructure = isOptionsTrade && hasOpenMlegOpeningOn(openOrders, trade.ticker);
        if (Array.isArray(openOrders) && (openOrders.some((o: any) => o.symbol === trade.ticker) || restingStructure)) {
          const dupWhy = restingStructure ? "a multi-leg opening order on it is already resting" : "already have a pending order";
          audit("DUP-SKIP", `${trade.ticker}: ${dupWhy}`);
          noteGate(trade, "rejected_dup_order", dupWhy);
          continue;
        }
      } catch (err: any) { /* proceed if check fails */ }

      // Buying power check
      const acctCheck = await alpaca("/v2/account");
      const bp = parseFloat(acctCheck.buying_power || "0");
      if (trade.position_value > bp) {
        const replaced = await replaceIfBetter(trade);
        if (!replaced) {
          noteGate(trade, "rejected_buying_power", `$${trade.position_value} > buying power $${bp.toFixed(0)}, no weaker entry to replace`);
          continue;
        }
        await new Promise(r => setTimeout(r, 1000));
      }

      // CASH RESERVE 2026-11-06 (positionMgmt.fitTradeToReserve): the last gate
      // before an order — the entry fits the room above the reserve, is cut to
      // it, or is skipped (rejected_cash_reserve; later, smaller trades still run).
      const wantedValue = Number(trade.etf_position_value || trade.position_value) || 0;
      const reserveFit = fitTradeToReserve(reserve, trade, isOptionsTrade);
      noteReserve(String(trade.ticker), reserveFit, reserve, "executeTrades", wantedValue);
      if (reserveFit.action === "block") {
        noteGate(trade, "rejected_cash_reserve", reserveFit.reason);
        continue;
      }

      // Track order attempt count per ticker (Fix 2026-04-10)
      orderAttemptCounts[trade.ticker] = (orderAttemptCounts[trade.ticker] || 0) + 1;

      try {
        // ── INSTRUMENT SCORE DEBUG LOG ──
        const iScores = (trade as any).instrument_scores || {};
        const sScore  = iScores.stock?.score   ?? "N/A";
        const eScore  = iScores.etf?.score     ?? "N/A";
        const oScore  = iScores.options?.score ?? "N/A";
        audit("INSTRUMENT", `${trade.ticker} → ${(trade.instrument || 'stock').toUpperCase()} chosen | scores: stock=${sScore} etf=${eScore} options=${oScore} | ${(trade.instrument_reasoning || '').slice(0, 120)}`);

        // ── ETF execution (instrument selector chose 2x leveraged ETF) ──
        // [REPAIR] 2026-10-27 (audit §6.8 N6): qty and price come from the
        // scan's ETF plan (dollar-sized, priced off the ETF's own ask) — see
        // etfSubstitution.ts. No plan → trade the stock (existing fallback).
        if (trade.instrument === "etf" && trade.instrument_ticker && trade.instrument_ticker !== trade.ticker) {
          const etfPlan = planEtfOrder(trade);
          if (!etfPlan.ok) {
            audit("ETF-FALLBACK", `${trade.instrument_ticker}: ${etfPlan.reason} — falling back to stock`);
          } else {
          const etfTicker = etfPlan.symbol;
          let etfShares = etfPlan.qty;
          const etfPrice = etfPlan.price;
          if (isEntryShadowed("stocks")) {
            // ENTRY SHADOW MODE (2026-10-28): logged, not ordered (gate before the POST).
            noteShadowEntry({
              sleeve: "stocks", ticker: trade.ticker, source: "executeTrades.etf", side: "buy", qty: etfShares,
              price: trade.price || 0, notional: etfPlan.value, score: trade.score || 0,
              instrument: etfTicker, instrument_price: etfPrice, relabel: true,
            }, shadowEntries);
            decisionRows.push(entryDecision(trade, { instrument: "etf", chosen: trade.instrument_strategy || "buy_etf", side: "buy", symbol: etfTicker, qty: etfShares, price: etfPrice, notional: etfPlan.value, status: "shadowed", mode: "shadow", source: "bot.ts executeTrades.etf", equity }));
            slotsUsed++;
            totalDeployed += etfPlan.value;
            continue;
          }
          // KILL LATCH (2026-11-12, KNOWN BROKEN #51 residual): re-read right before the
          // ETF order too: this trade has awaited Python and the broker since the
          // loop-top check. The same handling as that check.
          if (state.killSwitch) {
            noteRemaining(trade, "rejected_killswitch", "Node kill switch on — read before the ETF order, loop ended");
            break;
          }
          // SCALE-IN BY THIRDS 2026-11-06: the ETF's own first third now; its thesis
          // stop is estimated from the stock's (scaleIn.etfStopFromStock).
          const etfScaleIn = planScaleIn({ ticker: etfTicker, underlying: trade.ticker, instrument: "etf", qty: etfShares,
            price: etfPrice, stopPrice: etfStopFromStock(Number(trade.price) || 0, Number(trade.stop_loss) || 0, etfPrice),
            equity, score: trade.score, regime: lastScanResult?.cash_reserve?.regime ?? null,
            nowMs: Date.now(), etDate: etClock(Date.now()).etDate });
          etfShares = etfScaleIn.firstQty;
          try {
            const etfOrderParams = getOrderParams(etfPrice);
            const etfOrderResult = await alpaca("/v2/orders", {
              method: "POST",
              body: JSON.stringify({
                symbol: etfTicker, qty: String(etfShares), side: "buy",  // Always buy (short blocked)
                ...etfOrderParams,
              }),
            });
            registerScaleIn(etfScaleIn.plan, etfOrderResult?.id || null, etfScaleIn.reason);
            audit("ETF-TRADE", `${trade.side?.toUpperCase() || 'BUY'} ${etfShares} ${etfTicker} @ ~$${etfPrice.toFixed(2)} ($${etfPlan.value.toFixed(0)}, leveraged ETF for ${trade.ticker}, sizing=${trade.etf_sizing_source || "?"}) | Score: ${trade.score} | ${trade.instrument_reasoning?.slice(0, 120)}`);
            notify("trade", `ETF: ${etfShares} ${etfTicker} (leveraged ${trade.ticker})`);
            decisionRows.push(entryDecision(trade, { instrument: "etf", chosen: trade.instrument_strategy || "buy_etf", side: "buy", symbol: etfTicker, qty: etfShares, price: etfPrice, notional: etfPlan.value, status: String(etfOrderResult?.status || "submitted"), orderId: etfOrderResult?.id ?? null, mode: "live", source: "bot.ts executeTrades.etf", equity }));
            slotsUsed++;
            totalDeployed += etfPlan.value;
            // STALE-ORDER-SWEEP FIX (KNOWN BROKEN #32 continuation): this ETF
            // entry is always a DAY limit order (getOrderParams' 'new_entry'
            // context never returns a market order) — register it so
            // sweepStaleOrders() (tier1Reflex, every ~45s) can free it if it
            // never fills, matching the options-entry fix already shipped.
            if (etfOrderResult?.id) {
              openOrders.push({
                orderId: etfOrderResult.id,
                ticker: etfTicker,
                score: trade.score || 0,
                placedAt: Date.now(),
                side: "buy",
                qty: etfShares,
                limitPrice: Number(etfOrderParams.limit_price) || 0,
              });
            }
            // REPAIR 2026-07-31 (KNOWN BROKEN #12(c) contributor): this branch
            // monitored the position for WS exit but never wrote a track_fill
            // entry record, so its eventual exit always found no match and
            // became a permanent orphan_exit — see entryFill.ts for the full
            // trace. Record the entry the same way the regular/morning-queue
            // stock paths already do.
            // [RULE-REVIEW] 2026-10-27 (REAL BROKER FILLS): the ETF entry
            // used to be recorded at trade.price, which is the UNDERLYING's
            // price, not the leveraged ETF's. It now waits for the confirmed
            // ETF fill. expectedPrice = the ETF's own quote from the N6 sizing
            // plan (etfPlan.price), so slippage is measured against the
            // instrument actually traded.
            if (etfOrderResult?.id) {
              settleEntryFill(etfOrderResult.id, etfOrderResult, {
                ticker: etfTicker, side: "buy", expectedPrice: etfPrice, qtyRequested: etfShares,
                orderId: etfOrderResult.id,
                session: "regular", volume: trade.volume, score: trade.score,
                instrument: "etf", codeVersion: pkgVersion,
              });
            }
            addPositionToMonitor(etfTicker, trade.side === "short" ? "short" : "long", etfPrice, etfShares);
            continue;
          } catch (etfErr: any) {
            audit("ETF-FALLBACK", `${etfTicker} order failed: ${etfErr?.message?.slice(0, 100)} — falling back to stock`);
            // Fall through to stock/options execution
          }
          } // end else (planEtfOrder ok)
        }

        // ── Options vs Stock execution ──
        if (trade.use_options && trade.options_strategy !== "stock") {
          try {
            let optExec: any;

            if (trade.trade_type === "options" && trade.regime_at_entry === "OPTIONS_SCANNER") {
              // ── SCANNER PATH: Direct to select_contract + submit ──
              // Scanner already found the setup. Bypass should_use_options() which would
              // re-evaluate with incomplete data (no vrp/rsi) and potentially reject.
              const scannerPayload = {
                ticker: trade.ticker, strategy: trade.options_strategy || trade.instrument_strategy,
                price: trade.price, equity, setup: trade.setup || "",
                cash: reserve.active ? reserve.remaining : null, // CASH RESERVE 2026-11-06: a CSP's collateral cap
              };
              const scanTmpPath = `/tmp/opt_scan_${trade.ticker}_${Date.now()}.json`;
              fs.writeFileSync(scanTmpPath, JSON.stringify(scannerPayload));
              const { stdout: scanResult } = await execPythonSerialized(
                `python3 -c "
import json, sys; sys.path.insert(0, '.')
from options_execution import select_contract, submit_options_order
data = json.load(open('${scanTmpPath}'))
contract = select_contract(data['ticker'], data['strategy'], data['price'], data['equity'], cash_available=data.get('cash'))
if contract.get('error'):
    print(json.dumps({'instrument':'stock','order':None,'contract':None,'reasoning':contract['error']}))
else:
    # ENTRY SHADOW MODE (2026-10-28, entry_shadow.py): the open is logged, not submitted.
    import entry_shadow, kill_latch
    if entry_shadow.is_shadowed('options'):
        order = entry_shadow.shadow_option_open(contract, data['ticker'], data['price'], source='executeTrades.options_scanner', strategy=data['strategy'], reason='scanner setup ' + str(data.get('setup','')))
    else:
        try:
            # KILL LATCH 2026-11-12 (KNOWN BROKEN #51): Node's latch is re-read AT the order
            kill_latch.check_opening_allowed(contract.get('occ_symbol') or data['ticker'], 'scanner-direct option open')
            order = submit_options_order(contract)
        except kill_latch.EntryBlocked as _kb:
            order = kill_latch.blocked_order(_kb)
    _legs = []
    if order.get('status') in ('submitted','filled','pending_new','accepted','new'):
        # P0-9 FIX: every leg is registered (options_manager.register_options_entry,
        # by keyword) under the trade's strategy so the manager can group it.
        # 2026-11-06 [REPAIR]: the legs are walked by options_execution.register_contract_entry,
        # the same walk evaluate_and_execute uses (CONTRACT_LEG_KEYS, each leg on its own
        # side). This script's own key list had no short_leg / long_leg, so a scanner
        # bull_put_credit_spread registered neither leg, and it put every condor leg on
        # the contract's side ('buy'). The opening order id keeps a resting multi-leg
        # entry's state until that order resolves (options_manager RESTING MULTI-LEG
        # ENTRIES); 'new' is an accepted order too.
        try:
            from options_execution import register_contract_entry
            _legs = register_contract_entry(contract, data.get('strategy',''), data.get('ticker',''), data.get('setup',''),
                                            order_id=order.get('order_id',''))
        except Exception as _e:
            print(f'scanner-direct leg registration failed: {_e}', file=sys.stderr)
        # v1.0.33: Save options state for dashboard display (setup, strategy, expiry)
        # REPAIR 2026-10-20: MERGED into each key, never rewritten — the old
        # rewrite deleted the entry_timestamp/max_loss register_options_entry
        # just recorded above (iron condors closed minutes after opening).
        try:
            from options_manager import merge_options_meta
            # P0-9 FIX: every registered leg, not just call/put.
            merge_options_meta(_legs,
                               {'strategy': data.get('strategy',''), 'setup': data.get('setup',''), 'ticker': data.get('ticker','')})
            merge_options_meta([data.get('ticker','')], {'strategy': data.get('strategy',''), 'setup': data.get('setup',''), 'options_strategy': data.get('strategy','')})
        except: pass
    print(json.dumps({'instrument':'options','strategy':data['strategy'],'contract':contract,'order':order,'reasoning':'Scanner direct execution','legs':_legs}))
"`,
                { timeout: 30000 }
              );
              try { fs.unlinkSync(scanTmpPath); } catch (_) {}
              optExec = JSON.parse(scanResult.trim());
              audit("OPTIONS-SCANNER-EXEC", `${trade.ticker} | strategy=${trade.options_strategy} | setup=${trade.setup || '?'} | result=${optExec.order?.status || 'no_order'}`);

            } else {
              // ── STOCK→OPTIONS PATH: Full evaluate_and_execute pipeline ──
              const optionsPayload = {
                trade: { ticker: trade.ticker, price: trade.price, deep_score: trade.score, vrp: trade.vrp || 0, side: trade.side || "buy", action_label: trade.action || "BUY", rsi: trade.rsi || 50, ewma_rv: trade.ewma_rv || 2, garch_rv: trade.garch_rv || 2 },
                equity, positions: Array.isArray(positions) ? positions : [],
              };
              const tmpPath = `/tmp/opt_${trade.ticker}_${Date.now()}.json`;
              fs.writeFileSync(tmpPath, JSON.stringify(optionsPayload));
              // OPT 2026-04-20 (Bug #25 continuation): daemon first, subprocess fallback.
              // evaluate_and_execute is called once per options-candidate trade — hot path.
              const evalCall = await pythonCall(
                "evaluate_and_execute",
                { trade: optionsPayload.trade, equity: optionsPayload.equity, positions: optionsPayload.positions },
                `python3 -c "import json; from options_execution import evaluate_and_execute; d=json.load(open('${tmpPath}')); print(json.dumps(evaluate_and_execute(d['trade'], d['equity'], d['positions'])))"`,
                { timeout: 30000 }
              );
              try { fs.unlinkSync(tmpPath); } catch (_) {}
              if (evalCall.success) {
                optExec = evalCall.result;
              } else {
                optExec = { instrument: "stock", order: null, reasoning: "evaluate_and_execute failed" };
              }
            }

            if (optExec.instrument === "options" && optExec.order?.status === SHADOW_ORDER_STATUS) {
              // ENTRY SHADOW MODE (2026-10-28): the Python options gate logged
              // the would-be open and placed nothing — never fall back to a
              // stock buy for it. Slot/heat consumed as live would have.
              noteShadowEntry({
                sleeve: "options", ticker: trade.ticker,
                source: trade.regime_at_entry === "OPTIONS_SCANNER" ? "executeTrades.options_scanner" : "executeTrades.evaluate_and_execute",
                side: optExec.contract?.side || trade.side || "sell", qty: Number(optExec.order?.qty) || 1, price: trade.price || 0,
                notional: Number(optExec.contract?.cash_required || optExec.contract?.max_cost || trade.position_value) || 0,
                score: trade.score || 0, instrument: optExec.order?.occ_symbol || trade.ticker,
              }, null);
              decisionRows.push(entryDecision(trade, { instrument: "option", chosen: String(trade.options_strategy || optExec.strategy || ""), side: String(optExec.contract?.side || trade.side || "sell"), symbol: String(optExec.order?.occ_symbol || optExec.contract?.occ_symbol || trade.ticker), qty: Number(optExec.order?.qty) || 1, price: Number(optExec.order?.limit_price ?? optExec.contract?.limit_price) || null, notional: Number(optExec.contract?.cash_required || optExec.contract?.max_cost) || null, status: "shadowed", mode: "shadow", source: "bot.ts executeTrades.options", equity, contract: optExec.contract }));
              optionsSlotsUsed++;
              totalDeployed += optExec.contract?.max_cost || trade.position_value;
              reserve.spend(Number(optExec.contract?.cash_required || optExec.contract?.max_cost || trade.position_value) || 0);
              continue;
            }
            if (optExec.instrument === "options" && optExec.order?.status === KILL_BLOCKED_ORDER_STATUS) {
              // KILL LATCH 2026-11-12 (KNOWN BROKEN #51): the Python open read Node's latch at
              // the order and sent nothing. Never fall back to a stock buy for it (an "error"
              // status would): the latch is on, so the batch ends here like the loop-top check.
              audit("KILL-SWITCH", `${trade.ticker}: option open not sent — ${String(optExec.order?.detail || "Node kill latch set").slice(0, 160)}`);
              noteRemaining(trade, "rejected_killswitch", "Node kill switch on — read at the order, loop ended");
              break;
            }
            // 2026-11-06: "new" (Alpaca's status for an accepted, routed order) is an accepted entry too;
            // the Python entry paths register it since the resting multi-leg fix.
            if (optExec.instrument === "options" && (["submitted", "filled", "pending_new", "accepted"].includes(optExec.order?.status) || optExec.order?.status === "new")) {
              // RESTING MULTI-LEG ORDERS (2026-11-06): a multi-leg entry (more than one leg
              // registered) is one mleg order that can rest; the sweep cancels it after
              // STALE_ORDER_MINUTES like any entry limit, following the mid-first ladder's replaces.
              const entryLegs: unknown[] = Array.isArray(optExec.legs) ? optExec.legs : [];
              if (entryLegs.length > 1 && optExec.order?.order_id) {
                openOrders.push({
                  orderId: String(optExec.order.order_id),
                  ticker: trade.ticker,
                  score: trade.score || 0,
                  placedAt: Date.now(),
                  side: "mleg",
                  qty: Number(optExec.order?.qty ?? optExec.contract?.qty) || 1,
                  limitPrice: Number(optExec.contract?.limit_price ?? optExec.contract?.net_credit ?? optExec.contract?.net_debit) || 0,
                  mleg: true,
                });
              }
              audit("OPTIONS-TRADE", `${(trade.options_strategy || '').toUpperCase()} ${trade.ticker} | ${optExec.contract?.occ_symbol || ''} | ${(optExec.reasoning || '').slice(0, 120)}`);
              notify("trade", `OPTIONS: ${trade.options_strategy} on ${trade.ticker} (edge: ${(trade.options_edge_pct || 0).toFixed?.(1) || '?'}%)`);
              decisionRows.push(entryDecision(trade, { instrument: "option", chosen: String(trade.options_strategy || optExec.strategy || ""), side: String(optExec.contract?.side || optExec.order?.side || trade.side || "buy"), symbol: String(optExec.order?.occ_symbol || optExec.contract?.occ_symbol || trade.ticker), qty: Number(optExec.order?.qty ?? optExec.contract?.qty) || 1, price: Number(optExec.order?.limit_price ?? optExec.contract?.limit_price) || null, notional: Number(optExec.contract?.cash_required || optExec.contract?.max_cost) || null, status: String(optExec.order?.status), orderId: optExec.order?.order_id ?? null, mode: "live", source: "bot.ts executeTrades.options", equity, contract: optExec.contract }));
              optionsSlotsUsed++;
              totalDeployed += optExec.contract?.max_cost || trade.position_value;
              reserve.spend(Number(optExec.contract?.cash_required || optExec.contract?.max_cost || trade.position_value) || 0);
              // Options positions use the OCC symbol but monitor via underlying ticker
              addPositionToMonitor(trade.ticker, trade.side === "short" ? "short" : "long", trade.price || 0, trade.shares || 1);
              continue; // Skip stock execution
            } else if (optExec.instrument === "options" && optExec.order?.status === "error") {
              audit("OPTIONS-FALLBACK", `${trade.ticker}: ${(optExec.order.detail || '').slice(0, 150)} — falling back to stock`);
              // Fall through to stock execution
            } else {
              // Options engine said stock is better or scanner contract selection failed
              audit("OPTIONS-SKIP", `${trade.ticker}: ${(optExec.reasoning || '').slice(0, 100)}`);
              if (trade.trade_type === "options") { // Pure options trade — no stock fallback
                noteGate(trade, "rejected_options_nocontract", String(optExec.reasoning || "options engine declined"));
                continue;
              }
            }
          } catch (optErr: any) {
            audit("OPTIONS-ERROR", `${trade.ticker}: ${(optErr?.message || '').slice(0, 100)} — falling back to stock`);
            if (trade.trade_type === "options") { // Pure options trade — no stock fallback
              noteGate(trade, "rejected_options_error", String(optErr?.message || "options engine error"));
              continue;
            }
          }
        }

        // ── Stock execution (default or fallback from options) ──
        if (state.killSwitch) {
          // KILL LATCH 2026-11-12 (KNOWN BROKEN #51): the latch may have tripped during the
          // options step above (a Python call of up to 30 s) — re-read it at the order, not
          // only at the loop top, before the stock POST below.
          noteRemaining(trade, "rejected_killswitch", "Node kill switch on — read before the stock order, loop ended");
          break;
        }
        let qty = Math.floor(trade.shares);
        if (qty <= 0) continue;

        // ══ HARD BLOCK: No stock shorting (PR #52 + PR #53) ══════════════
        // Stock shorts destroyed value (-$419K backtest). All bearish plays
        // route through options. This is the final safety net — if ANY code
        // path produces side="sell" or side="short" for a stock, block it.
        if (trade.side === "short" || trade.side === "sell") {
          audit("SHORT-BLOCKED", `${trade.ticker}: side='${trade.side}' blocked — stock shorting disabled. Converting to BUY.`);
          trade.side = "buy";
          trade.action_label = "BUY";
        }
        const side = trade.side || "buy";

        if (isEntryShadowed("stocks")) {
          // ENTRY SHADOW MODE (2026-10-28): logged, not ordered (gate before the POST).
          noteShadowEntry({
            sleeve: "stocks", ticker: trade.ticker, source: "executeTrades.stock", side, qty,
            price: trade.price || 0, notional: trade.position_value || qty * (trade.price || 0),
            score: trade.score || 0, relabel: true,
          }, shadowEntries);
          decisionRows.push(entryDecision(trade, { instrument: "stock", chosen: "buy_stock", side, symbol: trade.ticker, qty, price: trade.price || null, notional: trade.position_value || null, status: "shadowed", mode: "shadow", source: "bot.ts executeTrades.stock", equity }));
          slotsUsed++;
          totalDeployed += trade.position_value;
          continue;
        }

        // SCALE-IN BY THIRDS 2026-11-06 (server/scaleIn.ts): only the first third
        // is bought now; executeScaleInTranches places the other two when their
        // conditions hold (the reserve above already set aside the whole entry).
        const scaleIn = planScaleIn({ ticker: trade.ticker, qty, price: Number(trade.price) || 0,
          stopPrice: Number(trade.stop_loss) || 0, equity, score: trade.score, regime: lastScanResult?.cash_reserve?.regime ?? null,
          nowMs: Date.now(), etDate: etClock(Date.now()).etDate });
        qty = scaleIn.firstQty;

        const orderParams = getOrderParams(trade.price || 0);
        const orderResult = await alpaca("/v2/orders", {
          method: "POST",
          body: JSON.stringify({
            symbol: trade.ticker, qty: String(qty), side, ...orderParams,
          }),
        });
        const orderId = orderResult?.id || null;
        registerScaleIn(scaleIn.plan, orderId, scaleIn.reason);

        // Log with sizing details
        const sizingInfo = trade.sizing_reasoning ? ` | Sizing: ${trade.sizing_reasoning.slice(0, 150)}` : "";
        const scoreAttrib = trade.rules_score != null ? ` | Rules: ${trade.rules_score} ML: ${trade.ml_score_raw ?? 'N/A'} Blend: ${trade.score}` : "";
        audit("TRADE", `${orderParams.type.toUpperCase()} ${side.toUpperCase()} ${qty} ${trade.ticker} @ ~$${trade.price} | Score: ${trade.score}${scoreAttrib} | $${trade.position_value} (${((trade.position_value / equity) * 100).toFixed(1)}%)${sizingInfo}`);
        notify("trade", `${side.toUpperCase()} ${qty} ${trade.ticker} @ $${trade.price} (${((trade.position_value / equity) * 100).toFixed(1)}% of portfolio)`);
        decisionRows.push(entryDecision(trade, { instrument: "stock", chosen: "buy_stock", side, symbol: trade.ticker, qty, price: trade.price || null, notional: trade.position_value || null, status: String(orderResult?.status || "submitted"), orderId, mode: "live", source: "bot.ts executeTrades.stock", equity }));
        slotsUsed++;
        totalDeployed += trade.position_value;
        addPositionToMonitor(trade.ticker, "long", trade.price || 0, qty);  // Always long (short blocked)

        // Collect order for batch confirmation
        if (orderId) {
          pendingOrderIds.push({ orderId, trade, side, qty });
        }

        // STALE-ORDER-SWEEP FIX (KNOWN BROKEN #32 continuation, 2026-08-22
        // partial fix shipped the options-entry half only): this is
        // executeTrades' main stock entry path — the highest daily order
        // volume of any submission site in this file — and getOrderParams'
        // 'new_entry' context is always a DAY limit order, never a market
        // order, so an unfilled entry can rest indefinitely with nothing to
        // free it early. Register it the same way the SELL_CSP/BUY_PUT tier
        // dispatch branches already do so sweepStaleOrders() has something
        // to act on here too.
        if (orderId) {
          openOrders.push({
            orderId,
            ticker: trade.ticker,
            score: trade.score || 0,
            placedAt: Date.now(),
            side,
            qty,
            limitPrice: Number(orderParams.limit_price) || 0,
          });
        }

      } catch (err: any) {
        audit("TRADE-ERROR", `${trade.ticker}: ${err?.message}`);
      }

      await new Promise(r => setTimeout(r, 500));
    }

    await flushShadowEntries(shadowEntries, "executeTrades");
    journalDecisions(decisionRows);

    // One relabel call per admission loop (see gateRejections above).
    if (gateRejections.length > 0) {
      const gateTmpPath = `/tmp/shadow_gates_${Date.now()}.json`;
      try {
        fs.writeFileSync(gateTmpPath, JSON.stringify({ updates: gateRejections }));
        const relabel = await pythonCall(
          "shadow_update_decisions",
          { updates: gateRejections, max_age_seconds: SHADOW_GATE_RELABEL_MAX_AGE_S },
          `python3 -c "import json; from shadow_portfolio import update_decisions_batch; d = json.load(open('${gateTmpPath}')); print(json.dumps(update_decisions_batch(d['updates'], ${SHADOW_GATE_RELABEL_MAX_AGE_S})))"`,
          { timeout: 20000 }
        );
        const counts: Record<string, number> = {};
        for (const g of gateRejections) counts[g.decision] = (counts[g.decision] || 0) + 1;
        audit("SHADOW-GATES", `${gateRejections.length} gate rejection(s) ${JSON.stringify(counts)} → shadow relabel via ${relabel.via}: ${relabel.success ? JSON.stringify(relabel.result) : String(relabel.result?.error || "failed").slice(0, 120)}`);
      } catch (gateErr) {
        audit("SHADOW-GATES", `relabel failed (measurement only, loop unaffected): ${(gateErr instanceof Error ? gateErr.message : String(gateErr)).slice(0, 120)}`);
      } finally {
        try { fs.unlinkSync(gateTmpPath); } catch (unlinkErr) { console.warn(`[shadow-gates] temp file not removed: ${gateTmpPath}`); }
      }
    }

    // ── Batch fill confirmation (one 2s wait, then check all orders) ──
    if (pendingOrderIds.length > 0) {
      await new Promise(r => setTimeout(r, 2000)); // Single 2-second wait for all fills

      for (const pending of pendingOrderIds) {
        // [RULE-REVIEW] 2026-10-27 (REAL BROKER FILLS, entryFill.ts): the
        // entry record carries Alpaca's filled_avg_price/filled_qty. The
        // prior random haircut (applied to the broker fill on this path) is
        // kept only as synthetic_fill_price. An order still working at this
        // 2 s check, or whose status query fails, is recorded later by the
        // sweep at its real fill; one that ends unfilled records nothing.
        const entryVol = pending.trade.volume || 1000000;
        const entryArgs: Omit<EntryFillArgs, "fillPrice" | "qty"> = {
          ticker: pending.trade.ticker, side: pending.side,
          expectedPrice: pending.trade.price, qtyRequested: pending.qty,
          syntheticSlippagePct: syntheticSlippagePct(entryVol, "regular"), syntheticBase: "fill",
          orderId: pending.orderId,
          session: "regular", volume: entryVol, score: pending.trade.score,
          instrument: pending.trade.instrument || "stock",
          entryFeatures: pending.trade.entry_features || null,
          codeVersion: pkgVersion,
        };
        try {
          const orderStatus = await alpaca(`/v2/orders/${pending.orderId}`);
          const filledQty = parseInt(orderStatus?.filled_qty || "0");
          const requestedQty = pending.qty;
          const filledAvgPrice = parseFloat(orderStatus?.filled_avg_price || String(pending.trade.price));
          const status = orderStatus?.status || "unknown";
          const isPartial = filledQty > 0 && filledQty < requestedQty;

          if (isPartial) {
            audit("PARTIAL-FILL", `${pending.trade.ticker}: filled ${filledQty}/${requestedQty} shares @ $${filledAvgPrice} (${status})`);
          } else if (status === "rejected" || status === "canceled") {
            audit("ORDER-REJECTED", `${pending.trade.ticker}: order ${status} — ${orderStatus?.reject_reason || 'unknown reason'}`);
          }

          settleEntryFill(pending.orderId, orderStatus, entryArgs);
        } catch (cfErr: any) {
          // Status check failed: attach to the tracked order so the sweep
          // records the confirmed fill later.
          settleEntryFill(pending.orderId, null, entryArgs);
          audit("FILL-CHECK-WARN", `${pending.trade.ticker}: could not confirm fill — deferred to the stale-order sweep`);
        }
      }
    }
  }

  // ── Tier 3: Strategic — ML retrain, macro, manipulation scan (1h) ─────────

  async function tier3Strategic() {
    audit("TIER3", "Starting strategic scan...");

    // 0. TAX (2026-11-06, server/taxAware.ts): every sleeve-ledger refresh writes
    //    this year's realized gains for the harvest review; refresh it when it is
    //    older than TAX_REALIZED_REFRESH_MS so the review never runs blind.
    if (!sleeveCache || Date.now() - sleeveCache.at > TAX_REALIZED_REFRESH_MS) {
      void sleevesBody().catch((e) => console.warn("[tier3-tax] sleeve ledger refresh:", e instanceof Error ? e.message : e));
    }

    // 1. ML model retrain (if needed)
    try {
      const { stdout: modelCheck } = await execPythonSerialized(`python3 -c "
import os, time, json
from storage_config import ML_MODEL_PATH as path
if not os.path.exists(path) or (time.time() - os.path.getmtime(path)) > 86400:
    print(json.dumps({'needs_retrain': True}))
else:
    age_h = (time.time() - os.path.getmtime(path)) / 3600
    print(json.dumps({'needs_retrain': False, 'age_hours': round(age_h, 1)}))
"`, { timeout: 5000 });
      const modelStatus = JSON.parse(modelCheck.trim());
      if (modelStatus.needs_retrain) {
        audit("TIER3", "ML model stale or missing — triggering retrain...");
        // REPAIR 2026-10-27 (audit D1): the retrain used to run here through
        // execPythonSerialized, where its 26-char command was "trivial" and
        // SIGKILLed at 10 s (live: TIER3-ML-ERROR "(code=? signal=SIGKILL)").
        // It now runs in the long-job lane with an explicit budget
        // (ML_RETRAIN_TIMEOUT_MS), not awaited, so Tier 3 and the scan loop
        // are never held for the length of a retrain; startMlRetrain audits
        // the outcome when the job ends.
        startMlRetrain("tier3: model stale or missing");
      } else {
        audit("TIER3", `ML model fresh (${modelStatus.age_hours}h old) — skipping retrain`);
      }
    } catch (err: any) { console.error("[tier3-ml]", err?.message || err); noteJobError("tier3_strategic", `ml retrain check: ${err?.message || err}`); }

    // 2. Manipulation detection scan
    try {
      const { stdout: manipOut } = await execPythonSerialized(`python3 -c "
from manipulation_detect import scan_for_manipulation
import json
print(json.dumps(scan_for_manipulation()))
"`, { timeout: 30000 });
      const manipResult = JSON.parse(manipOut.trim());
      if (manipResult.alerts && manipResult.alerts.length > 0) {
        for (const alert of manipResult.alerts.slice(0, 5)) {
          audit('MANIPULATION', alert.message || JSON.stringify(alert));
        }
      }
    } catch (err: any) {
      // R18 (KNOWN BROKEN #14, PR #327 follow-up): this catch previously
      // only console.error'd, leaving zero trail in the persisted audit
      // log whenever the scan failed — invisible from outside the
      // container. Mirror the ML-retrain catch block's audit-with-cause
      // pattern (same stdout-corruption failure class) so a future
      // manipulation-scan failure of any kind surfaces in the audit log.
      const _stderr = String(err?.stderr || "");
      const _stdout = String(err?.stdout || "");
      const _rawCode = err?.code;
      const _code: string | number =
        _rawCode === undefined || _rawCode === null || _rawCode === "" ? "?" : _rawCode;
      const _signal = err?.signal || "none";
      const _primary = _stderr.trim() ? _stderr : _stdout;
      const _tail = _primary.length > 500 ? "…" + _primary.slice(-500) : _primary;
      const _detail = _tail.trim() || String(err?.message || err);
      audit("TIER3-MANIP-ERROR", `Manipulation scan failed (code=${_code} signal=${_signal}): ${_detail}`);
      console.error("[tier3-manip]", err?.message || err);
      noteJobError("tier3_strategic", `manipulation scan: ${_detail}`);
    }

    // 3. Run full diagnostics
    try {
      const { stdout: diagFull } = await execPythonSerialized(`python3 -c "
from diagnostics import run_diagnostics
import json
print(json.dumps(run_diagnostics(server_uptime_s=${Math.round(process.uptime())}, tier2_ran_since_boot=${tier2CompletedSinceBoot ? "True" : "False"})))
"`, { timeout: 15000 });
      const diagReport = JSON.parse(diagFull.trim());
      if (diagReport.overall_status !== "healthy") {
        // R-DIAG (KNOWN BROKEN follow-up, research/experiments.md 2026-07-05/
        // 2026-07-06): this audit line used to report only the problem COUNT,
        // never WHICH system or WHAT the message was — "1 issues" recurred in
        // the audit log for a month with no session able to tell what it
        // actually was without re-running diagnostics.py by hand. diagReport
        // already carries system/severity/message per problem; just log it.
        const detail = (diagReport.problems || [])
          .map((p: any) => `[${String(p.severity || "?").toUpperCase()}] ${p.system || "?"}: ${p.message || ""}`)
          .join(" | ");
        // node_uptime_s (open_questions.md KNOWN BROKEN #29, stale-PR-backlog
        // revival of #767): the "Multiple API sources down" api-down problem
        // checks /tmp cache file existence (diagnostics.py), which is
        // intentionally ephemeral-on-redeploy per storage_config.py's own
        // docstring — a fresh boot has empty caches by design, not a real
        // API outage, and a burst of redeploys was found live to correlate
        // with a burst of this exact warning (2026-08-11). v1.0.675 later
        // replaced the grace-period CLOCK check with a tier2_ran_since_boot
        // BOOLEAN for the auto-fix decision itself (a more robust fix than
        // this PR's raw-uptime approach), but that value is not surfaced in
        // this audit line's TEXT — a human/session skimming the persisted
        // audit log still cannot tell "just booted" from "long-running but
        // still degraded" without separately reconstructing deploy
        // timestamps from git log. Surfacing both here closes that gap.
        audit("TIER3-DIAG", `System health: ${diagReport.overall_status} — ${diagReport.problems?.length || 0} issues (node_uptime_s=${Math.round(process.uptime())}, tier2_ran_since_boot=${tier2CompletedSinceBoot}): ${detail}`);
      }
    } catch (err: any) { console.error("[tier3-diag]", err?.message || err); noteJobError("tier3_strategic", `diagnostics: ${err?.message || err}`); }

    // 4. Record daily equity
    recordDailyEquity();

    // 5. CFTC Commitments of Traders archive update (EDGE DOCTRINE #1
    // free-data pipeline). COT only publishes weekly — cftc_cot.py
    // self-guards to hit the network at most once per ~20h, so this
    // hourly call is a cheap file-mtime check on 23 of 24 invocations.
    // DATA-LADDER GATE 1 ONLY: archives validated positioning, feeds
    // nothing into scoring yet (see research/open_questions.md).
    try {
      const { stdout: cotOut } = await execPythonSerialized(`python3 -c "
from cftc_cot import run_daily_update
import json
print(json.dumps(run_daily_update()))
"`, { timeout: 45000 });
      const cotResult = JSON.parse(cotOut.trim());
      if (cotResult.status === "done") {
        const errored = Object.entries(cotResult.symbols || {}).filter(([, v]: [string, any]) => v.status === "error");
        if (errored.length > 0) {
          audit("TIER3-COT", `COT update: ${errored.length} symbol(s) failed — ${errored.map(([s]) => s).join(", ")}`);
        }
      }
    } catch (err: any) { console.error("[tier3-cot]", err?.message || err); noteJobError("tier3_strategic", `COT: ${err?.message || err}`); }

    // 6. SEC bulk-historical Form 3/4/5 insider-transaction archive update
    // (EDGE DOCTRINE #1 free-data pipeline; DATA-LADDER GATE 1 ONLY — see
    // sec_form4_bulk.py / research/open_questions.md's "Insider Form 4
    // clustering as a signal"). Quarterly-cadence dataset, so this hourly
    // call self-guards to hit the network at most once per ~12h and
    // downloads at most one quarter per invocation during backfill.
    try {
      const { stdout: form4Out } = await execPythonSerialized(`python3 -c "
from sec_form4_bulk import run_update
import json
print(json.dumps(run_update()))
"`, { timeout: 120000 });
      const form4Result = JSON.parse(form4Out.trim());
      if (form4Result.status === "error") {
        audit("TIER3-FORM4BULK", `Form4 bulk update failed: ${form4Result.reason}`);
      } else {
        const errored = Object.entries(form4Result.results || {}).filter(([, v]: [string, any]) => v.status === "error");
        if (errored.length > 0) {
          audit("TIER3-FORM4BULK", `Form4 bulk update: ${errored.length} quarter(s) failed — ${errored.map(([q]) => q).join(", ")}`);
        }
      }
    } catch (err: any) { console.error("[tier3-form4bulk]", err?.message || err); noteJobError("tier3_strategic", `Form 4 bulk: ${err?.message || err}`); }

    // 7. Port-dwell weekly-snapshot IN-PROCESS capture (2026-09-07 PRODUCT
    // session; see server/portDwellCapture.ts's own header + research/
    // experiments.md this date for the full account). Two 2026-09-06
    // sessions measured that fetching this same 168h fold over HTTP
    // (`portdwell_window`) reliably exceeds Railway's edge-proxy response
    // timeout as the archive has grown, and confirmed the bottleneck is
    // CPU-bound (flat ~11.7-17.1us/point, does not amortize with a bigger
    // window) — not something a retry or a shorter timeout fixes. Running
    // the identical fold IN-PROCESS on this Tier-3 clock instead of over
    // HTTP removes the proxy from the path entirely. Bounded to at most
    // ONE 168h fold per invocation (captureIfDue only ever attempts the
    // single oldest not-yet-resolved week — see that function's own
    // header), so a tick with nothing new due costs a couple of small
    // JSON reads, and only the rare tick that finds real work pays for a
    // fold.
    try {
      const portDwellPorts = portsFromSites((datacoreSites as any).sites || []);
      const rawVesselFromMs = oldestRawHour("vessels");
      const captureResult = await captureNextPortDwellWeekIfDue(portDwellPorts, rawVesselFromMs, Date.now());
      if (captureResult.action === "captured") {
        audit("TIER3-PORTDWELL", `Weekly snapshot captured: week ${captureResult.week_index}`);
      } else if (captureResult.action === "skipped_degenerate") {
        audit("TIER3-PORTDWELL", `Week ${captureResult.week_index} skipped (degenerate all-zero read)${captureResult.detail ? `: ${captureResult.detail}` : ""}`);
      } else if (captureResult.action === "deferred_cooldown") {
        // KNOWN BROKEN / 2026-09-08 live incident: an unresolved prior attempt
        // on this week means the process likely crashed mid-fold last time —
        // never silent (RENDERING & MOTION LAW Law V's spirit applies beyond
        // rendering: a degraded/backed-off path must say so loudly).
        audit("TIER3-PORTDWELL", `Week ${captureResult.week_index} deferred — cooling down after a suspected crash on the prior attempt${captureResult.detail ? `: ${captureResult.detail}` : ""}`);
      }
    } catch (err: unknown) { console.error("[tier3-portdwell]", err instanceof Error ? err.message : err); noteJobError("tier3_strategic", `port dwell: ${err instanceof Error ? err.message : err}`); }

    // 8. INSTITUTIONAL FLOWS (2026-11-06, flows_model.py): the daily flow
    // ESTIMATE the floor and the satellite sizer read. Self-guarded: it
    // recomputes only once a new session has completed since the cached one
    // (23 of 24 hourly calls are one file read). Every new estimate is one
    // FLOWS audit row; a failure keeps the last good file and is audited.
    try {
      const { stdout: flowsOut } = await execPythonSerialized(FLOWS_REFRESH_CMD, { timeout: FLOWS_REFRESH_TIMEOUT_MS });
      const flowsResult: unknown = JSON.parse(flowsOut.trim());
      const row = flowsAuditMessage(flowsResult, flowsBody(readFlows(regimeDataDir(process.env)), new Date()));
      if (row) audit(row.type, row.message);
    } catch (err: unknown) {
      const why = err instanceof Error ? err.message : String(err);
      console.error("[tier3-flows]", why);
      noteJobError("tier3_strategic", `flows: ${why.slice(0, 200)}`);
    }

    // 9. EARNINGS HISTORY (2026-11-06, earnings_history.py; refocus spec §3
    // step 5 "beats last 3 quarters", §7 "log every signal"): Finnhub's EPS
    // actual vs estimate for the names deep_score asked about in the last 24 h,
    // paced under the free tier's 60 calls/min, into the 12 h cache deep_score
    // reads with no network. LOGGING ONLY. At most one audit row per run
    // (server/earningsHistory.ts); an idle run writes nothing.
    try {
      const { stdout: earnOut } = await execPythonSerialized(EARNINGS_HISTORY_REFRESH_CMD, { timeout: EARNINGS_HISTORY_REFRESH_TIMEOUT_MS });
      const earnRow = earningsRefreshAuditMessage(JSON.parse(earnOut.trim()));
      if (earnRow) audit(earnRow.type, earnRow.message);
    } catch (err: unknown) {
      const why = err instanceof Error ? err.message : String(err);
      console.error("[tier3-earnings]", why);
      noteJobError("tier3_strategic", `earnings history: ${why.slice(0, 200)}`);
    }

    audit("TIER3", "Strategic scan complete");
  }

  // ── CAPITAL ROTATION (revived 2026-11-06, refocus spec section 4) ─────────
  // This function had no caller (dead code). position_mgmt.plan_rotations
  // (Python, every scan) now decides WHICH held stock/ETF satellite to swap
  // for WHICH candidate the cash reserve starved: after-tax expected value net
  // of trading costs, never the floor, options, a covered-call stock or a
  // position under its minimum hold — and it logs every rejected pair. This
  // places a planned swap with the same calls the function always used (the
  // position DELETE, Alpaca's own close, then one entry order built by
  // getOrderParams), after re-checking it against the live book
  // (positionMgmt.rotationPreflight). One swap per scan, each one logged.
  async function runUpgradeCandidates(rotations: RotationRow[]) {
    if (rotations.length === 0) return;
    const livePositions = await alpaca("/v2/positions").catch(() => []);
    const liveOrders = await alpaca("/v2/orders?status=open").catch(() => []);
    for (const rot of rotations) {
      if (state.killSwitch || !haltAllows(currentHaltState(), "entry")) break;
      const pre = rotationPreflight(rot, {
        positions: Array.isArray(livePositions) ? livePositions : [],
        openOrders: Array.isArray(liveOrders) ? liveOrders : [],
        floorTickers: FLOOR_AND_LEG_TICKERS,
        monitored: monitoredPositions[rot.sell.ticker],
        exiting: exitingTickers.has(rot.sell.ticker),
        etHour: getETHour(),
        marketOpen: true, // called only from tier2Intelligence's market-open branch
      });
      const skipReason = !pre.ok ? pre.reason : isEntryShadowed("stocks") ? "stock entries are in shadow mode (VOLTRADE_SHADOW_ENTRIES)" : "";
      if (skipReason) {
        if (appendPositionMgmtLog({ kind: "rotation", action: "skipped", ticker: rot.sell.ticker, summary: `Planned swap of ${rot.sell.ticker} for ${rot.buy.ticker} not placed: ${skipReason}.`, sell: rot.sell.ticker, buy: rot.buy.ticker },
          { dedupKey: `rot-skip|${rot.sell.ticker}|${rot.buy.ticker}|${skipReason}`, dedupMs: 3600_000 })) {
          audit("ROTATE-SKIP", `${rot.sell.ticker} → ${rot.buy.ticker}: ${skipReason}`);
        }
        continue;
      }
      const candidate = { ticker: rot.sell.ticker, market_value: pre.buyValue };
      const betterPick = { ticker: rot.buy.ticker, price: rot.buy.price, score: rot.buy.score };
      let swapPlaced = false;
      { // the function's original sell/buy transmission block (calls unchanged; bookkeeping added)
        try {
          const closeOrder = await alpaca(`/v2/positions/${candidate.ticker}`, { method: "DELETE" });
          const soldEntryDate = monitoredPositions[candidate.ticker]?.entryDate;
          removePositionFromMonitor(candidate.ticker);
          audit("ROTATE", rot.summary.slice(0, 480));
          notify("upgrade", `Rotated: sold ${candidate.ticker} → buying ${betterPick.ticker}`);
          // REAL BROKER FILLS: the sale's outcome is recorded at its confirmed fill
          // by the sweep (resolvePendingExitFill), like every other exit.
          if (closeOrder?.id) {
            openOrders.push({
              orderId: closeOrder.id, ticker: candidate.ticker, score: 0, placedAt: Date.now(),
              side: "sell", qty: pre.sellQty, limitPrice: 0, isExit: true,
              pendingExitFill: { ticker: candidate.ticker, exitSide: "sell", pnlPct: pre.pnlPct, exitReason: "rotation", entryDate: soldEntryDate, codeVersion: pkgVersion },
            });
          }
          await new Promise(r => setTimeout(r, 1000));
          const upgradeQty = Math.floor(candidate.market_value / betterPick.price);
          // KILL LATCH (2026-11-12, KNOWN BROKEN #51 residual): the sale above is an
          // exit and stands; the buy is an entry, re-checked after the sale and the wait.
          const buyHalted = state.killSwitch || !haltAllows(currentHaltState(), "entry");
          if (buyHalted) audit("ROTATE-BUY-HALTED", `${betterPick.ticker}: not bought — entries halted after ${candidate.ticker} was sold`);
          if (upgradeQty > 0 && !buyHalted) {
            const upgradeOrderParams = getOrderParams(betterPick.price || 0);
            const upgradeOrderResult = await alpaca("/v2/orders", {
              method: "POST",
              body: JSON.stringify({ symbol: betterPick.ticker, qty: String(upgradeQty), side: "buy", ...upgradeOrderParams }),  // Always buy (short blocked)
            });
            addPositionToMonitor(betterPick.ticker, "long", betterPick.price || 0, upgradeQty);  // Always long (short blocked)

            // STALE-ORDER-SWEEP FIX (KNOWN BROKEN #33): this branch's order
            // response was previously discarded entirely. getOrderParams'
            // 'new_entry' default (orderParams.ts) is ALWAYS a DAY limit
            // order, in and out of regular hours, so an unfilled upgrade-buy
            // could rest indefinitely with nothing to sweep it — same root
            // cause class as the sites KNOWN BROKEN #32 fixed. Registering it
            // the same way the T3 BUY dispatcher does (no isExit tag — this
            // is an ENTRY, not an exit).
            if (upgradeOrderResult?.id) {
              openOrders.push({
                orderId: upgradeOrderResult.id,
                ticker: betterPick.ticker,
                score: betterPick.score || 0,
                placedAt: Date.now(),
                side: "buy",
                qty: upgradeQty,
                limitPrice: Number(upgradeOrderParams.limit_price) || 0,
              });
              // REAL BROKER FILLS (entryFill.ts): the new position's entry record waits for its fill.
              settleEntryFill(upgradeOrderResult.id, upgradeOrderResult, {
                ticker: betterPick.ticker, side: "buy", expectedPrice: betterPick.price, qtyRequested: upgradeQty,
                orderId: upgradeOrderResult.id, session: "regular", score: betterPick.score,
                instrument: rot.buy.instrument, codeVersion: pkgVersion,
              });
            }
          }
          appendPositionMgmtLog({ kind: "rotation", action: "rotate", ticker: candidate.ticker, summary: rot.summary,
            sell: candidate.ticker, buy: betterPick.ticker, buy_qty: buyHalted ? 0 : upgradeQty, sell_value: pre.sellValue,
            gain_pct: rot.gainPct, ev_hold_pct: rot.evHoldPct, ev_candidate_pct: rot.evCandidatePct,
            tax_now: rot.taxNow, cost_dollars: rot.costDollars });
          swapPlaced = true;
        } catch (e: any) { audit("UPGRADE-ERROR", `Failed to upgrade: ${e.message}`); }
      }
      if (!swapPlaced) {
        appendPositionMgmtLog({ kind: "rotation", action: "failed", ticker: candidate.ticker,
          summary: `Swap of ${candidate.ticker} for ${betterPick.ticker} did not complete (the UPGRADE-ERROR audit line has the broker's reason).`,
          sell: candidate.ticker, buy: betterPick.ticker });
      }
      break; // one swap per scan (ROTATION_MAX_PER_SCAN): each one stays attributable
    }
  }

  // ── SCALE-IN BY THIRDS 2026-11-06 (server/scaleIn.ts) ────────────────────
  // registerScaleIn: an entry's plan for its other two thirds, kept once its
  // first-third order is accepted (no order id = nothing to scale into).
  function registerScaleIn(plan: ScaleInPlan | null, orderId: string | null, why: string): void {
    if (!plan || !orderId) return;
    const file = scaleInStatePath();
    const st = loadScaleInState(file);
    plan.tranches[0].orderId = orderId;
    st.plans[plan.ticker] = plan;
    try {
      saveScaleInState(file, st);
    } catch (e: unknown) {
      audit("SCALE-IN-ERROR", `${plan.ticker}: plan not saved, the entry stays at its first third (${e instanceof Error ? e.message : String(e)})`.slice(0, 220));
      return;
    }
    audit("SCALE-IN", `${plan.ticker}: ${why}`);
    appendPositionMgmtLog({ kind: "scale_in", action: "plan", ticker: plan.ticker, summary: `${plan.ticker}: ${why}.`,
      planned_qty: plan.planned_qty, tranche_qty: plan.tranches.map((t) => t.qty), ref_price: plan.ref_price,
      stop_price: plan.stop_price, instrument: plan.instrument, underlying: plan.underlying });
  }

  // executeScaleInTranches: every in-hours scan, each active plan is judged
  // (scaleIn.decideTranche): a due tranche is placed with the same order call
  // and entry gates as executeTrades (kill switch / halts, shadow mode, the cash
  // reserve — the tranche spends its own reservation — and one working order per
  // symbol); a broken thesis cancels the rest. Every placement and cancellation
  // is audited (SCALE-IN / SCALE-IN-CANCEL) and logged. Tranche fills are not
  // new ML entry records: the position's entry record is its first third's.
  async function executeScaleInTranches(equity: number) {
    if (!scaleInEnabled(process.env)) return;
    const file = scaleInStatePath();
    const st = loadScaleInState(file);
    const active = Object.values(st.plans).filter((p) => p.status === "active");
    if (active.length === 0) return;
    const livePositions = await alpaca("/v2/positions").catch(() => null);
    const liveOrders = await alpaca("/v2/orders?status=open&nested=true").catch(() => null);   // nested: a resting mleg order's legs (its collateral)
    if (!Array.isArray(livePositions) || !Array.isArray(liveOrders)) return; // no live book, no judgement
    const regime = String(lastScanResult?.cash_reserve?.regime || "NEUTRAL");
    const nowMs = Date.now();
    const { etDate, etHour } = etClock(nowMs);
    const inWindow = etHour >= SCALE_IN.WINDOW_ET[0] && etHour < SCALE_IN.WINDOW_ET[1];
    let budget: ReserveBudget | null = null;
    for (const plan of active) {
      const held = livePositions.find((p: { symbol?: string; side?: string }) => String(p.symbol).toUpperCase() === plan.ticker && String(p.side || "long") === "long");
      const ctx: TrancheContext = {
        held: held ? { qty: Math.abs(Number(held.qty) || 0), price: Number(held.current_price) || 0 } : null,
        orderWorking: liveOrders.some((o: { symbol?: string }) => String(o.symbol).toUpperCase() === plan.ticker),
        scalesCompleted: monitoredPositions[plan.ticker]?.scalesCompleted ?? 0,
        regime, etDate, nowMs,
      };
      const d = decideTranche(plan, ctx);
      if (d.action === "cancel" || d.action === "complete") {
        applyTrancheDecision(plan, d, ctx);
        if (d.action === "cancel") audit("SCALE-IN-CANCEL", `${plan.ticker}: remaining tranches cancelled — ${d.reason}`);
        appendPositionMgmtLog({ kind: "scale_in", action: d.action, ticker: plan.ticker, summary: `${plan.ticker}: ${d.action === "cancel" ? "remaining tranches cancelled" : "scale-in complete"} — ${d.reason}.` });
        continue;
      }
      if (d.action !== "buy") { applyTrancheDecision(plan, d, ctx); continue; }
      if (!inWindow) continue;
      if (state.killSwitch || !haltAllows(currentHaltState(), "entry")) break;
      const price = ctx.held ? ctx.held.price : 0;
      if (isEntryShadowed("stocks")) {
        if (appendPositionMgmtLog({ kind: "scale_in", action: "skipped", ticker: plan.ticker, summary: `${plan.ticker}: tranche ${d.tranche.n} due (${d.reason}) but stock entries are in shadow mode.` },
          { dedupKey: `scale-in-shadow|${plan.ticker}|${d.tranche.n}`, dedupMs: 6 * 3600_000 })) audit("SCALE-IN", `${plan.ticker}: tranche ${d.tranche.n} not placed — stock entries are in shadow mode`);
        continue;
      }
      budget = budget ?? await fetchReserveBudget(livePositions, liveOrders, equity, "scale-in");
      budget.release(d.tranche.qty * plan.ref_price); // the snapshot counted this tranche as pending
      const fit = budget.fitShares(price, d.tranche.qty);
      noteReserve(plan.ticker, fit, budget, "scale-in", d.tranche.qty * price);
      if (fit.action === "block") { budget.spend(d.tranche.qty * plan.ref_price); continue; } // waits for room
      const trancheQty = fit.action === "trim" ? fit.qty : d.tranche.qty;
      // KILL LATCH (2026-11-12, KNOWN BROKEN #51 residual): the reserve read above can
      // await the broker after the loop-top check; re-read right before the order.
      if (state.killSwitch || !haltAllows(currentHaltState(), "entry")) break;
      try {
        const trancheParams = getOrderParams(price);
        const trancheOrder = await alpaca("/v2/orders", {
          method: "POST",
          body: JSON.stringify({ symbol: plan.ticker, qty: String(trancheQty), side: "buy", ...trancheParams }),
        });
        budget.spend(trancheQty * price);
        applyTrancheDecision(plan, d, ctx, { qty: trancheQty, price, orderId: trancheOrder?.id ?? null });
        if (trancheOrder?.id) {
          openOrders.push({ orderId: trancheOrder.id, ticker: plan.ticker, score: plan.score || 0, placedAt: Date.now(),
            side: "buy", qty: trancheQty, limitPrice: Number(trancheParams.limit_price) || 0 });
        }
        audit("SCALE-IN", `${plan.ticker}: tranche ${d.tranche.n}/3 — ${trancheParams.type.toUpperCase()} BUY ${trancheQty} @ ~$${price.toFixed(2)} — ${d.reason}`);
        appendPositionMgmtLog({ kind: "scale_in", action: "tranche", ticker: plan.ticker, summary: `${plan.ticker}: bought tranche ${d.tranche.n} of 3 (${trancheQty} shares) — ${d.reason}.`,
          tranche: d.tranche.n, qty: trancheQty, price, order_id: trancheOrder?.id ?? null, ref_price: plan.ref_price });
      } catch (e: unknown) {
        audit("SCALE-IN-ERROR", `${plan.ticker}: tranche ${d.tranche.n} order failed — ${e instanceof Error ? e.message : String(e)}`.slice(0, 220));
      }
    }
    try {
      saveScaleInState(file, st);
    } catch (e: unknown) {
      audit("SCALE-IN-ERROR", `scale-in state not saved: ${e instanceof Error ? e.message : String(e)}`.slice(0, 220));
    }
  }

  // ── Daily maintenance: the once-a-day "4am branch" ─────────────────────────
  // REPAIR 2026-10-27 (trading-engine audit D2). Previously nested in
  // runOvernightResearch behind gates that never pass together, so it never
  // ran. Now driven by its own unconditional interval (below, next to the
  // shadow backfill polls) through shouldRunDailyMaintenance(): once per ET
  // calendar day inside [04:00, 09:30) ET, the claim persisted BEFORE the
  // work so a deploy mid-window neither repeats nor skips it. No market-hours
  // or kill-switch gate: these are bookkeeping resets, a model refresh and a
  // backup, not trading actions (the original branch was gated only by
  // accident of where it lived).
  let dailyMaintenanceRunning = false;
  let dailyMaintenanceLastRunEtDateMem: string | null = null;

  async function checkDailyMaintenance() {
    if (dailyMaintenanceRunning) return;
    // Decide + persist the claim (before any work) in one tested step.
    const { decision, persistedTo } = claimDailyMaintenance(Date.now(), dailyMaintenanceLastRunEtDateMem);
    if (!decision.run) return;
    dailyMaintenanceRunning = true;
    dailyMaintenanceLastRunEtDateMem = decision.etDate;
    try {
      if (!persistedTo) {
        audit("DAILY-MAINT-WARN", `could not persist the ${decision.etDate} run claim to any state path — a restart later in today's window would repeat the daily branch`);
      }
      await runDailyMaintenance(decision.etDate);
    } finally {
      dailyMaintenanceRunning = false;
    }
  }

  async function runDailyMaintenance(etDate: string) {
    beat("daily_reset", "start");
    try {
      // Clear daily blocked tickers, stop counters, and order attempt counts for new trading day
      (state as any).dailyBlockedTickers = [];
      state.consecutiveStopLosses = 0;
      (state as any).recentStopTickers = [];
      (state as any).lastStopTimes = {};
      state.morningQueueExecuted = false;
      // OOM fix: reassign instead of for...delete (V8 keeps hidden class slots with delete)
      orderAttemptCounts = {};
      sweptCspAt = {};
      audit("SYSTEM", `Daily reset (${etDate} ET): blocked tickers cleared, counters reset for new trading day`);
      audit("RETRAIN", "Daily ML retrain started in the long-job lane — outcome audited as TIER3 / TIER3-ML-ERROR when it finishes");
      // Not awaited: the backup below runs alongside; single-flight with the
      // Tier-3 trigger (a retrain already running is not started twice).
      startMlRetrain("daily 4am");

      // Nightly auto-backup at 4am alongside retrain
      try {
        const { stdout: backupOut } = await execPythonSerialized(`python3 -c "
import json, os, shutil, time
try:
    from storage_config import DATA_DIR
except ImportError:
    DATA_DIR = '/tmp'
backup_dir = os.path.join(DATA_DIR, 'backups')
os.makedirs(backup_dir, exist_ok=True)
timestamp = time.strftime('%Y%m%d_%H%M%S')
backup_path = os.path.join(backup_dir, f'backup_{timestamp}')
os.makedirs(backup_path, exist_ok=True)
count = 0
for fname in os.listdir(DATA_DIR):
    fpath = os.path.join(DATA_DIR, fname)
    if os.path.isfile(fpath) and (fname.endswith('.json') or fname.endswith('.pkl') or fname.endswith('.db')):
        shutil.copy2(fpath, os.path.join(backup_path, fname))
        count += 1
all_b = sorted([d for d in os.listdir(backup_dir) if d.startswith('backup_')])
while len(all_b) > 5:
    shutil.rmtree(os.path.join(backup_dir, all_b.pop(0)), ignore_errors=True)
print(json.dumps({'files': count}))
"`, { timeout: 30000 });
        const bk = JSON.parse(backupOut.trim());
        audit("BACKUP", `Nightly auto-backup: ${bk.files} files saved (local)`);

        // Off-site backup DISABLED 2026-10-27 (master plan): backup_to_github.py pushes every
        // /data JSON + model file to the data-backup branch of mctils12-arch/voltradeai, which
        // is a PUBLIC repository. This branch was unreachable before the scheduler fix, so the
        // push had not run since 2026-04-05; reviving it would publish account/fill/state data.
        // Local backups above are kept. Re-enable only with a private destination (human call).
        audit("BACKUP", "Off-site backup disabled: destination repo is public (local copies kept)");
      } catch (err: any) {
        audit("BACKUP-ERROR", `Nightly backup failed: ${err?.message || err}`);
        noteJobError("daily_reset", `nightly backup: ${err?.message || err}`);
      }
      beat("daily_reset", "finish", "ok");
    } catch (e: unknown) {
      audit("DAILY-MAINT-ERROR", `${etDate}: ${String(e instanceof Error ? e.message : e).slice(0, 300)}`);
      beat("daily_reset", "finish", "error", String(e instanceof Error ? e.message : e));
    }
  }

  // ── DAILY LINE (2026-11-05, human-directed; measurement only) ─────────────
  // "Add a daily line to the logs/report: account vs SPY (same-basis), floor
  // exposure (x SPY), option P&L split into fills/slippage vs direction, and
  // number of option exits blocked by the 9:30–9:45 window." The numbers are
  // server/dailyLine.ts's; this is the I/O. Once per trading day: the first
  // DAILY_LINE_CHECK_MS tick at/after the broker calendar's close + 20 min,
  // until ET midnight. The line is SAVED (DATA_DIR/voltrade_daily_line.json,
  // newest DAILY_LINE_KEEP) BEFORE its one "DAILY-LINE" audit row, and the newest saved
  // day is the claim, so a restart neither writes a day twice nor skips it.
  // Until the close + 90 min a line waits for every input (the cheap reads
  // first, so a missing one never costs the full fill walk); after that it is
  // written partial, its missing inputs named. Every input is a READ.
  let dailyLineRunning = false;
  let dailyLineWrittenMem: string | null = null;
  let dailyLineSessionCache: { day: string; session: DailyLineSession | null } | null = null;
  let dailyLineLastAttempt: DailyLineAttempt | null = null;
  let dailyLineNotedDay: string | null = null; // one DAILY-LINE-WAIT / -ERROR audit row per day

  async function dailyLineSessionFor(day: string): Promise<DailyLineSession | null | undefined> {
    if (dailyLineSessionCache?.day === day) return dailyLineSessionCache.session;
    try {
      const session = parseCalendarSession(await alpaca(`/v2/calendar?start=${day}&end=${day}`), day);
      dailyLineSessionCache = { day, session };
      return session;
    } catch (e: unknown) {
      console.warn("[daily-line] broker calendar unreadable — retrying next tick:", e instanceof Error ? e.message : e);
      return undefined;
    }
  }

  // FLOOR_MODE and the floor's tickers come from Python's system_config — the
  // one source — through bot_engine's own _floor_owned_tickers /
  // _floor_vm_legacy_tickers, so a mode switch (the rollback is one setting)
  // or a ticker change needs no edit here (FLOOR_AND_LEG_TICKERS is a mirror
  // of the union, not of the active mode). The LAST stdout line is the JSON.
  const DAILY_LINE_FLOOR_CFG_CMD = `python3 -c "
import json
try:
    from system_config import BASE_CONFIG as c
    import bot_engine as be
    out = {'mode': c.get('FLOOR_MODE', 'basket'), 'base': c.get('FLOOR_VM_TICKER', 'SPY'), 'levered': c.get('FLOOR_VM_LEVERED_TICKER', 'SSO'), 'owned': sorted(be._floor_owned_tickers(c)), 'legacy': sorted(be._floor_vm_legacy_tickers(c))}
except Exception as e:
    out = {'error': str(e)[:200]}
print(json.dumps(out))
"`;

  async function dailyLineFloorConfig(): Promise<{ cfg: ReturnType<typeof parseFloorConfig>; error: string | null }> {
    try {
      const { stdout } = await execPythonSerialized(DAILY_LINE_FLOOR_CFG_CMD, { timeout: 30000 });
      const raw: unknown = JSON.parse(String(stdout).trim().split("\n").pop() || "{}");
      const cfg = parseFloorConfig(raw);
      const err = raw && typeof raw === "object" ? (raw as { error?: unknown }).error : undefined;
      return { cfg, error: cfg ? null : String(err ?? "no FLOOR_MODE in the answer") };
    } catch (e: unknown) {
      return { cfg: null, error: String(e instanceof Error ? e.message : e).slice(0, 160) };
    }
  }

  // Every order submitted after `afterIso`, oldest first, nested (an mleg
  // parent carries its legs); pages of 500, at most 10.
  async function dailyLineOrders(afterIso: string): Promise<unknown[]> {
    const out: unknown[] = [];
    let after = afterIso;
    for (let page = 0; page < 10; page++) {
      const batch: unknown = await alpaca(`/v2/orders?status=all&after=${encodeURIComponent(after)}&limit=500&direction=asc&nested=true`);
      if (!Array.isArray(batch)) throw new Error("an orders page was not a list");
      out.push(...batch);
      if (batch.length < 500) return out;
      const tail: unknown = batch[batch.length - 1];
      const next = tail && typeof tail === "object" ? String((tail as { submitted_at?: unknown }).submitted_at ?? "") : "";
      if (!next || next === after) throw new Error("orders paging stalled");
      after = next;
    }
    throw new Error("more than 5000 orders in the window");
  }

  async function computeDailyLine(gate: DailyLineGate, session: DailyLineSession, dir: string, stored: ReturnType<typeof loadDailyLines>): Promise<{ line: ReturnType<typeof buildDailyLine> | null; missing: string[] }> {
    const missing: string[] = [];
    const why = (e: unknown) => String(e instanceof Error ? e.message : e).slice(0, 160);
    const startMs = Date.now();
    // phase 1 — the cheap reads
    let account: { equity: unknown; lastEquity: unknown; balanceAsof: unknown } | null = null;
    try {
      const raw: unknown = await alpaca("/v2/account");
      const a = raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
      // balance_asof: Alpaca's date for last_equity — the close check's proof of which session's close it is
      account = { equity: a.equity, lastEquity: a.last_equity, balanceAsof: a.balance_asof };
    } catch (e: unknown) { missing.push(`account: ${why(e)}`); }
    let positions: ReturnType<typeof parsePositionsLite> = null;
    try {
      positions = parsePositionsLite(await alpaca("/v2/positions"));
      if (!positions) missing.push("positions: the answer was not a list");
    } catch (e: unknown) { missing.push(`positions: ${why(e)}`); }
    let spyBars: DailyClose[] | null = null;
    try {
      // the benchmark's own SPY series (one fetch, one cache: spyBenchmark.test.ts's ratchet), price
      // only like the account; no older than DAILY_LINE_SPY_MAX_AGE_MS, so with the line due from the
      // close + 20 min the day's bar is its final close, never an intraday one cached before the bell
      spyBars = (await spyBenchBars(DAILY_LINE_SINCE, DAILY_LINE_SPY_MAX_AGE_MS)).bars;
      const lastBar = spyBars.length ? spyBars[spyBars.length - 1].date : null;
      if (lastBar !== gate.day) missing.push(`spy bars: no ${gate.day} bar yet (last ${lastBar ?? "none"})`);
    } catch (e: unknown) { missing.push(`spy bars: ${why(e)}`); }
    const floor = await dailyLineFloorConfig();
    if (!floor.cfg) missing.push(`floor mode: ${floor.error}`);
    if (missing.length && !gate.partialOk) return { line: null, missing };
    // phase 2 — the option window: it opens at the previous line (whose
    // unrealized P&L is its start); a FRESH closed-lot walk (the cached one
    // can predate the last fills); the window's orders from a day earlier (an
    // order queued the evening before fills at the open)
    const win = optionWindowStart(stored.filter((l) => l.day < gate.day).pop() ?? null, gate.day, startMs);
    const walkFrom = Date.now();
    if (sleeveInflight) await sleeveInflight;
    sleeveInflight = refreshSleeves().finally(() => { sleeveInflight = null; });
    await sleeveInflight;
    const events = sleeveCache && sleeveCache.at >= walkFrom ? sleeveCache.taxInputs.events : null;
    if (!events) missing.push(`sleeve walk: ${sleeveError ?? "not refreshed"}`);
    let orders: unknown[] | null = null;
    try {
      orders = await dailyLineOrders(new Date(win.fromMs - 86_400_000).toISOString());
    } catch (e: unknown) { missing.push(`orders: ${why(e)}`); }
    let posKillRows: Array<{ time: string; message: string }> | null = null;
    try {
      posKillRows = queryAuditLog(db, { limit: 500, type: "POS-KILL-OPTION-OPENING", since: new Date(startMs - 2 * 86_400_000).toISOString() })
        .map((r) => ({ time: String(r.time), message: String(r.message) }));
    } catch (e: unknown) { missing.push(`audit log: ${why(e)}`); }
    if (missing.length && !gate.partialOk) return { line: null, missing };
    // the account's day ends at the close reading (captureCloseEquity) when it is this session's close; without one
    // the line falls back to the equity read above, labelled — never a reason to wait (the bell has passed)
    const line = buildDailyLine({
      day: gate.day, nowMs: Date.now(), session, account, close: closeReadingFor(readCloseReadings(dir), gate.day), positions, spyBars, curve: equityCurve,
      floorCfg: floor.cfg, vmState: readJsonFile(path.join(dir, FLOOR_VM_STATE_FILENAME)),
      prev: win.prev, windowFromMs: win.fromMs, events, orders,
      ledger: readOptionFillLedger(dir), deferrals: readJsonFile(path.join(dir, OPENING_DEFERRALS_FILENAME)),
      firstFired: readJsonFile(path.join(dir, OPENING_FIRST_FIRED_FILENAME)),
      posKillRows, missing,
    });
    return { line, missing };
  }

  async function checkDailyLine(): Promise<void> {
    if (dailyLineRunning) return;
    const pre = dailyLinePrecheck(Date.now(), dailyLineWrittenMem);
    if (!pre.due) return;
    const dir = dailyLineDir(process.env);
    const stored = loadDailyLines(dir);
    const written = latestEtDate(dailyLineWrittenMem, lastLineDay(stored));
    if (written === pre.day) { dailyLineWrittenMem = written; return; }
    dailyLineRunning = true;
    const note = (status: "written" | "waiting" | "error", detail: string | null) => {
      dailyLineLastAttempt = { at: new Date().toISOString(), day: pre.day, status, detail };
    };
    try {
      const session = await dailyLineSessionFor(pre.day);
      if (session === undefined) return;
      const gate = dailyLineDue(Date.now(), session, written);
      if (!gate.due || !session) return;
      const { line, missing } = await computeDailyLine(gate, session, dir, stored);
      if (!line) {
        note("waiting", missing.join("; "));
        if (dailyLineNotedDay !== gate.day) {
          dailyLineNotedDay = gate.day;
          audit("DAILY-LINE-WAIT", `${gate.day}: inputs unreadable (${missing.join("; ").slice(0, 300)}) — retrying every ${DAILY_LINE_CHECK_MS / 60_000} min; a partial line is written from the close + 90 min`);
        }
        return;
      }
      const savedTo = saveDailyLine(dir, line);
      dailyLineWrittenMem = line.day;
      audit("DAILY-LINE", line.message);
      if (!savedTo) audit("DAILY-LINE-WARN", `${line.day}: the line could not be saved to ${dir} — a restart today would write it again`);
      note("written", savedTo ? null : "not persisted");
      void auditFloorTracking(); // [RULE-REVIEW] 2026-11-12: the floor's tracking and rollback trigger, once per line (reads only)
    } catch (e: unknown) {
      const msg = String(e instanceof Error ? e.message : e).slice(0, 300);
      note("error", msg);
      if (dailyLineNotedDay !== pre.day) {
        dailyLineNotedDay = pre.day;
        audit("DAILY-LINE-ERROR", `${pre.day}: ${msg} — retrying every ${DAILY_LINE_CHECK_MS / 60_000} min`);
      }
    } finally {
      dailyLineRunning = false;
    }
  }

  // ── DAILY LINE: the account's equity AT THE CLOSE ([RULE-REVIEW] 2026-11-06) ──
  // The line's own account read comes from the close + 20 min (hours later after a restart or a deploy), so it carries
  // after-hours marks while SPY's side is close to close (2026-11-05: −4.07 % read at 20:12 ET vs Alpaca's close to
  // close −3.99 %). This reads /v2/account every DAILY_LINE_CLOSE_TICK_MS in the last minute before the session's close
  // (the NYSE calendar: closeReadingWindow) and keeps the LAST read before the bell, persisted, for the line
  // (server/dailyLine.ts section 1a). Its own timer, independent of trading state: Tier 1's account read stops while
  // the kill switch is latched or a halt is on (all afternoon on 2026-11-05). A READ only; a failed read is retried on
  // the next tick, and a day with no reading leaves the line on the equity read when written, labelled.
  let closeReadingRunning = false;
  async function captureCloseEquity(): Promise<void> {
    if (closeReadingRunning) return;
    const sentMs = Date.now();
    const win = closeReadingWindow(sentMs, { holidays: marketHolidays(), halfDays: marketHalfDays() });
    if (!win) return;
    closeReadingRunning = true;
    try {
      const raw: unknown = await alpaca("/v2/account");
      const dir = dailyLineDir(process.env);
      const reading = closeReadingFrom(raw, win.day, sentMs, closeReadingFor(readCloseReadings(dir), win.day));
      if (!reading) console.warn(`[daily-line] close reading ${win.day}: the account answer had no positive equity — retrying next tick`);
      else saveCloseReading(dir, reading);
    } catch (e: unknown) {
      console.warn(`[daily-line] close reading ${win.day} failed — retrying next tick until the close:`, e instanceof Error ? e.message : e);
    } finally {
      closeReadingRunning = false;
    }
  }

  // ── TIER 0: Real-Time Streaming ──────────────────────────────────────────────
  // WebSocket connection to Alpaca SIP feed — receives 1-minute bar updates the
  // instant each bar closes. Detects volume spikes and breakouts in real-time,
  // BEFORE they appear on the polling-based most-actives list (which lags 2-15 min).

  const STREAM_TICKERS = [
    "NVDA","AMD","META","MSFT","AAPL","GOOGL","AMZN","AVGO","TSLA","PLTR",
    "COIN","MSTR","HOOD","SOFI","AFRM","UPST","SQ","CRWD","NET","DDOG",
    "MDB","SNOW","PANW","ZS","ARM","SMCI","SHOP","PINS","SNAP","NFLX",
    "JPM","GS","V","MA","UNH","LLY","WMT","COST","XOM","CVX",
    "SPY","QQQ","IWM",
  ];

  // 2026-11-06: one within-day, regular-session history per ticker (server/streamSignals.ts)
  const streamHistory: Record<string, StreamHistory> = {};
  const streamLastSignal: Record<string, number>     = {};
  let   streamWs: WebSocket | null = null;
  // RECONNECT CHAIN FIX 2026-11-05: the one pending reconnect (see startStreaming)
  let   streamReconnectTimer: ReturnType<typeof setTimeout> | null = null;
  let   streamConnected = false;

  // ── WebSocket-Driven Position Monitor ──────────────────────────────────────
  // Tracks open positions with their stop/target levels. When a price tick
  // arrives for an owned stock, immediately evaluate exits — no waiting for
  // the scanner cycle.
  interface MonitoredPosition {
    ticker: string;
    side: 'long' | 'short';
    entryPrice: number;
    qty: number;
    phase: number;
    initialRiskPct: number;
    highestPnl: number;
    currentStopPct: number;
    tpPct: number;
    entryDate: string;
    lastCheckedPrice: number;
    // Scale-out tracking
    originalQty: number;       // Original position size at entry
    remainingQty: number;      // Shares still held (decreases with each scale-out)
    scalesCompleted: number;   // 0, 1, or 2 (of 3 thirds)
    breakevenActive: boolean;  // True after first scale-out — stop can't go below entry
    // Regime-aware exits
    regime: string;            // Current market regime (BULL, NEUTRAL, CAUTION, BEAR, PANIC)
    // ATR-based trailing (Phase 4 fix)
    atrPct: number;            // Current ATR as % of price
    highestPrice: number;      // Highest price reached (for ATR trailing from price, not P&L)
    pendingExit?: boolean;     // True when exit order placed but not yet filled
    // Options position tracking
    positionType?: 'stock' | 'credit_spread' | 'iron_condor' | 'covered_call' | 'csp';
    creditReceived?: number;    // For credit strategies
    maxLoss?: number;           // For defined-risk strategies
    legSymbols?: string[];      // OCC symbols of all legs
    strategyLabel?: string;     // Display label
    // TAX HOLD (2026-11-06, server/taxAware.ts): Python's verdict from the stop state
    taxDeferUntil?: string | null;
    taxDeferReason?: string | null;
  }

  const monitoredPositions: Record<string, MonitoredPosition> = {};
  let positionMonitorInitialized = false;
  // Tracks tickers we've subscribed to for position monitoring (not in STREAM_TICKERS)
  const positionSubscribedTickers: Set<string> = new Set();
  // POS-KILL MARK GUARD 2026-10-29 (see posKillHasValidMark / posKillObserveBreach):
  // kill breaches awaiting their confirming tick, and the UTC day each ticker
  // last got its POS-KILL-NOMARK line. Both in-memory only — nothing here
  // survives a restart, by design (a restart simply restarts the count).
  const posKillPendingBreach: Map<string, PosKillBreach> = new Map();
  const posKillNoMarkAuditDay: Map<string, string> = new Map();
  // TAX HOLD 2026-11-06: one TAX-DEFER audit row per ticker / exit kind / day
  const taxDeferAudit = new TaxDeferAudit();
  // POS-KILL STRUCTURE HOLD 2026-11-02: once-per-day audit bookkeeping and the current sync's structure legs
  const posKillStructureHoldDay: Map<string, string> = new Map();
  let posKillStructuresCurrent: Map<string, string> = new Map();
  // POS-KILL OPTION HOURS 2026-11-04: the market-open reading for the current sync (null = unknown)
  let posKillMarketOpenCurrent: boolean | null = null;
  // OPENING WINDOW 2026-11-05: true while the market is open and it is 09:30-09:45 ET (current sync)
  let posKillOptionOpeningWindowCurrent = false;
  // BROKER CLOCK ORDER GATE 2026-11-05 (current sync): the order gate refuses
  // orders now (the clock says closed), and whether it would still pass a sell
  // of a held long stock (an extended-hours exit inside a real extended session)
  let posKillOrdersClosedCurrent = false;
  let posKillLongStockExitOpenCurrent = true;
  // BACKSTOP LADDER 2026-11-05: options whose kill ladder is still running ->
  // its start time (ms). Between one step's cancel and the next step's order
  // neither openOrders nor the broker shows an open order, so the kill branch
  // checks this map by name. In-memory: a restart forgets it, and the broker
  // open-order guard covers any order a ladder left working.
  const posKillLadderInFlight: Map<string, number> = new Map();

  /**
   * POS-KILL's option exit (BACKSTOP LADDER 2026-11-05): runLadder for one
   * option position, through the unchanged alpaca() transport. Every order the
   * ladder sends is registered in openOrders the way the single kill order
   * was: isExit, plus the pendingExitFill the sweeper records once Alpaca
   * reports that order filled (KNOWN BROKEN #34/#35). Every step and the
   * outcome are audited (POS-KILL-LADDER; POS-KILL-ERROR when it stops early).
   * Resolves once the first step has an outcome (its order is out, rejected
   * or skipped) or the ladder has ended; the rest runs detached, so the sync
   * loop waits for one quote read and one POST, as it waited for one POST
   * before. Never rejects.
   */
  async function posKillStartOptionLadder(ticker: string, closeSide: "buy" | "sell", qty: number,
                                          mark: number, pnlPct: number): Promise<void> {
    if (posKillLadderInFlight.has(ticker)) {
      audit("POS-KILL-SKIP", `${ticker}: its backstop limit ladder is already running — not starting another`);
      return;
    }
    posKillLadderInFlight.set(ticker, Date.now());
    let firstOrderOut: () => void = () => undefined;
    const firstOrder = new Promise<void>((resolve) => { firstOrderOut = resolve; });
    const send = async (order: Record<string, string>): Promise<LadderSubmit> => {
      try {
        const placed = await alpaca("/v2/orders", {
          method: "POST",
          body: JSON.stringify({ symbol: ticker, side: closeSide, time_in_force: "day", ...order }),
        });
        // DAILY LINE 2026-11-06: every ladder order (each limit step and the
        // final market order) is one fill-ledger row after its POST returned,
        // keyed by the id the broker answered with. No quote is held here, so
        // the row names the path and the daily line counts the fill as
        // unattributed rather than guessing a mid. Never throws (typeof guard:
        // this function also runs standalone in the test harnesses).
        if (typeof ledgerOptionOrder === "function") ledgerOptionOrder(placed, ticker, closeSide, Number(order.qty) || 0, "bot.ts:POS-KILL ladder");
        return { ok: true, order: placed };
      } catch (err) {
        const error = err instanceof Error ? err.message : String(err);
        // alpaca() throws "Alpaca <status>: <body>" on a non-2xx. A 4xx means
        // the order was refused; anything else (a timeout, a 5xx) is an
        // unknown outcome, and the ladder stops rather than risk a second order.
        return { ok: false, rejected: /^Alpaca 4\d\d\b/.test(error), error };
      }
    };
    notify("alert", `POSITION KILL: ${ticker} at ${pnlPct.toFixed(1)}% — closing with a limit ladder (market order after ${BACKSTOP_LADDER_CONFIG.hardTimeoutSeconds}s unfilled)`);
    void runLadder({
      submitLimit: (q, price) => send({ qty: String(q), type: "limit", limit_price: price.toFixed(2) }),
      submitMarket: (q) => send({ qty: String(q), type: "market" }),
      cancel: (id) => alpaca(`/v2/orders/${id}`, { method: "DELETE" }),
      getOrder: (id) => alpaca(`/v2/orders/${id}`),
      getQuote: () => posKillOptionQuote(ticker),
      // The live position, read before every order after the first: a sell
      // for a long that someone else already closed could OPEN a short option.
      getPositionQty: async () => {
        try {
          const live = await alpaca(`/v2/positions/${ticker}`);
          const q = Number((live as { qty?: unknown } | null)?.qty);
          if (!Number.isFinite(q)) return null;
          return closeSide === "sell" ? Math.max(0, q) : Math.max(0, -q);
        } catch (err) {
          // Alpaca answers 404 once the position no longer exists; any other failure is unknown.
          return /^Alpaca 404\b/.test(err instanceof Error ? err.message : String(err)) ? 0 : null;
        }
      },
      now: () => Date.now(),
      sleep: posKillLadderSleep,
      onEvent: (e) => {
        audit("POS-KILL-LADDER", `${ticker}: ${e.line}`);
        if (e.type === "submitted") {
          openOrders.push({
            orderId: e.order.id,
            ticker,
            score: 0,
            placedAt: Date.now(),
            side: closeSide,
            qty: e.order.qty,
            limitPrice: e.order.price ?? 0,
            isExit: true,
            pendingExitFill: { ticker, exitSide: closeSide, pnlPct, exitReason: "position_kill", codeVersion: pkgVersion },
          });
        }
        // The first step has an outcome (an order out, a rejection, a skipped
        // step): the kill tick moves on, the ladder continues detached.
        firstOrderOut();
      },
    }, { side: closeSide, qty, fallbackPrice: mark }, BACKSTOP_LADDER_CONFIG)
      .then((result) => {
        if (result.status === "error") {
          audit("POS-KILL-ERROR", `${ticker}: backstop ladder stopped — ${result.summary}`);
          notify("alert", `POSITION KILL: ${ticker} backstop ladder stopped — ${result.reason}`);
        } else {
          audit("POS-KILL-LADDER", `${ticker}: ${result.summary}`);
        }
      })
      .catch((err) => {
        audit("POS-KILL-ERROR", `${ticker}: backstop ladder failed — ${err instanceof Error ? err.message : String(err)}`);
      })
      .finally(() => {
        posKillLadderInFlight.delete(ticker);
        firstOrderOut();
      });
    await firstOrder;
  }

  /**
   * Load positions + stop state from Alpaca + disk, build the monitoredPositions map.
   * Called on startup and periodically to stay in sync.
   */
  async function syncMonitoredPositions() {
    try {
      const positions = await alpaca("/v2/positions");
      if (!Array.isArray(positions)) return;

      // Load stop state from disk (same file bot_engine writes)
      let stopState: Record<string, any> = {};
      try {
        const { stdout } = await execPythonSerialized(`python3 -c "
import json, os
DATA_DIR = '/data/voltrade' if os.path.isdir('/data') else '/tmp'
p = os.path.join(DATA_DIR, 'voltrade_stop_state.json')
try:
    with open(p) as f: print(json.dumps(json.load(f)))
except: print('{}')
"`, { timeout: 5000 });
        stopState = JSON.parse(stdout.trim());
      } catch (_) {}

      const activeTickers = new Set<string>();
      // POS-KILL STRUCTURE HOLD 2026-11-02: legs of a defined-risk structure, read once per sync
      posKillStructuresCurrent = posKillOptionsStructures();
      // POS-KILL OPTION HOURS 2026-11-04: the clock, read once per sync (cached 60 s)
      posKillMarketOpenCurrent = await posKillReadMarketOpen();
      posKillOptionOpeningWindowCurrent = posKillMarketOpenCurrent !== false && isOptionOpeningWindowET(new Date());
      // BROKER CLOCK ORDER GATE 2026-11-05: what alpaca()'s gate would do with an exit now (same cached clock).
      // While closed, a stock kill passes only as the extended-hours limit getOrderParams builds
      // outside 09:30-16:00 (on a half day at 13:00-16:00 it still builds a market stop: held).
      const posKillGate = await orderGate.snapshot();
      posKillOrdersClosedCurrent = posKillGate.state === "closed";
      posKillLongStockExitOpenCurrent = posKillGate.longStockExitOpen
        && (!posKillOrdersClosedCurrent || getOrderParams(1, "stop_loss").extended_hours === true);

      for (const pos of positions) {
        const ticker = pos.symbol || "";
        if (FLOOR_AND_LEG_TICKERS.has(ticker)) continue;

        activeTickers.add(ticker);
        const current = parseFloat(pos.current_price || "0");
        const entry = parseFloat(pos.avg_entry_price || String(current));
        const pnlPct = parseFloat(pos.unrealized_plpc || "0") * 100;
        const qty = Math.abs(parseInt(pos.qty || "0"));
        const side = pos.side === "short" ? "short" as const : "long" as const;
        // POS-KILL MARK GUARD 2026-10-29: without a usable mark, `pnlPct` is
        // fiction (-100% for a long whose contract has not printed yet, 0.0%
        // for a missing plpc). Shared by the TIME-EXIT band test and the kill
        // decision below — neither may close a position on a number Alpaca
        // did not actually have.
        const hasMark = posKillHasValidMark(pos.current_price, pos.unrealized_plpc);
        // BROKER CLOCK ORDER GATE 2026-11-05: true while the order gate refuses
        // orders (the clock says closed). (typeof guard: the loop body runs
        // standalone in the test harnesses.)
        const ordersClosedNow = (typeof posKillOrdersClosedCurrent !== "undefined" ? posKillOrdersClosedCurrent : false) === true;

        // ══════════════════════════════════════════════════════════════
        // TIME-EXIT 2026-04-22: close positions older than 14 days with
        // pnl in [-5%, +2%]. Stale + not working = opportunity cost.
        // Skips ETF floor holdings.
        // ══════════════════════════════════════════════════════════════
        try {
          // Positions in FLOOR_AND_LEG_TICKERS already `continue`d above and
          // never reach this loop body — LEGACY_DEFENSIVE_CANDIDATE_TICKERS
          // additionally exempts defensive-floor candidates (VTI/IWM/TLT/
          // IEF/SCHP) that were evaluated and rejected in favor of GLD
          // (system_config.py DEFENSIVE_FLOOR_TICKER) but are kept here in
          // case one is ever held again.
          //
          // OPTIONS EXEMPT 2026-11-06: an option position is never time-exited
          // here. This close is a MARKET order with no 09:30-09:45 opening-window
          // rule (a market order on an option is the widest fill there is), and
          // options_manager.py owns option exits: its 21-DTE time exit, profit
          // targets, stops, the earnings close and the mid-first ladder. Prior:
          // options older than 14 days with P&L in [-5%, +2%] were closed here.
          if (!LEGACY_DEFENSIVE_CANDIDATE_TICKERS.has(ticker) && !isPosKillExemptOption(ticker, pos.asset_class)) {
            const entryTime = pos.created_at || pos.submitted_at;
            // BROKER CLOCK ORDER GATE 2026-11-05: TIME-EXIT is a market order,
            // which the gate refuses while the clock says closed — judged
            // again every sync and sent once the market is open.
            if (entryTime && !ordersClosedNow) {
              const ageDays = (Date.now() - new Date(entryTime).getTime()) / (1000 * 60 * 60 * 24);
              if (hasMark && ageDays > 14 && pnlPct >= -5.0 && pnlPct <= 2.0) {
                audit("TIME-EXIT", `${ticker}: ${Math.round(ageDays)}d old, pnl ${pnlPct.toFixed(1)}% — closing stale`);
                if (typeof journalDecisions === "function") journalDecisions([exitDecision({ ticker, exitType: "time_exit", reason: `${Math.round(ageDays)} days old with P&L ${pnlPct.toFixed(1)}% (inside -5%..+2%)`, side: side === "long" ? "sell" : "buy", qty, price: hasMark ? current : null, pnlPct, entryDate: entryTime, source: "bot.ts TIME-EXIT" })]);
                try {
                  const closeSide = side === "long" ? "sell" : "buy";
                  await alpaca("/v2/orders", {
                    method: "POST",
                    body: JSON.stringify({
                      symbol: ticker, qty: String(qty), side: closeSide,
                      type: "market", time_in_force: "day",
                    }),
                  });
                  continue;
                } catch (e: any) {
                  audit("TIME-EXIT-ERROR", `${ticker}: ${e?.message?.slice(0, 80)}`);
                }
              }
            }
          }
        } catch { /* non-critical */ }

        // ══════════════════════════════════════════════════════════════
        // ITEM 13 FIX 2026-04-20: Per-position risk kill
        // If this position has lost more than 25%, liquidate immediately.
        // Catches runaway single-name losses faster than portfolio DD kill.
        // ══════════════════════════════════════════════════════════════
        const STOCK_KILL_LOSS_PCT = -25.0;     // -25% per stock position
        const POSITION_WARN_LOSS_PCT = -15.0;  // -15% warn threshold
        // POS-KILL SCOPE FIX 2026-10-13 (see isPosKillExemptOption): option
        // positions are NOT judged by the stock -25% stop — options_manager.py
        // owns their normal exits (2x-credit stop for sold, 50% for bought,
        // MIN_HOLD_MINUTES, limit orders). Prior value: POSITION_KILL_LOSS_PCT
        // was -25.0 for every position, options included. But options_manager
        // only runs inside scan_market, which returns early while the
        // portfolio DD halt is active — so options KEEP a kill backstop at
        // option-scaled thresholds, past options_manager's own stops (it
        // normally acts first) and far past the bid/ask-spread noise on a
        // fresh sale (live worst: -54.7%). An option between the stock
        // threshold and its backstop gets one POS-KILL-OPTION-HOLD audit line
        // per position per UTC day (this loop runs every ~45s). The backstop
        // covers the Python portfolio DD halt while this Node loop is running;
        // it does not act while the Node drawdown kill has stopped the loop.
        const OPTION_SHORT_KILL_LOSS_PCT = -150.0; // sold option: mark >= 2.5x the credit
        const OPTION_LONG_KILL_LOSS_PCT = -75.0;   // bought option: lost 75% of premium
        const isOptionPos = isPosKillExemptOption(ticker, pos.asset_class);
        // POS-KILL STRUCTURE HOLD 2026-11-02: a leg of a defined-risk multi-leg
        // strategy is the group's to manage — see the hold inside the kill
        // branch. (typeof guard: the loop body runs standalone in the test harnesses.)
        const structureStrategy: string | null = isOptionPos && typeof posKillStructuresCurrent !== "undefined" ? (posKillStructuresCurrent.get(ticker) ?? null) : null;
        // This position's kill threshold: STOCK_KILL_LOSS_PCT for a stock,
        // the side's option backstop for an option.
        const POSITION_KILL_LOSS_PCT = posKillThresholdPct(isOptionPos, side, STOCK_KILL_LOSS_PCT,
          OPTION_SHORT_KILL_LOSS_PCT, OPTION_LONG_KILL_LOSS_PCT);
        // POS-KILL MARK GUARD 2026-10-29: the kill decision for this tick.
        // "nomark" — Alpaca gave no usable mark, nothing is decided (and the
        // pending map is left exactly as it was); otherwise the breach is
        // observed against the previous valid-mark tick: "clear" (no breach,
        // any pending breach forgotten), "pending" (first observation),
        // "confirmed" (second consecutive valid-mark observation — the only
        // value that may reach the liquidation POST below). Threshold
        // unchanged; only WHEN the exit fires changes.
        // POS-KILL OPTION HOURS 2026-11-04: outside regular hours an option's
        // breach is never kept — the pending count is cleared before and after
        // the observation — so a kill needs two valid-mark ticks while the
        // market is open, and the off-hours gate in the kill branch below
        // leaves before any order. (typeof guard: the loop body runs
        // standalone in the test harnesses.)
        const optionOffHours = isOptionPos
          && (typeof posKillMarketOpenCurrent !== "undefined" ? posKillMarketOpenCurrent : null) === false;
        // OPENING WINDOW 2026-11-05: same treatment as off-hours, 09:30-09:45 ET
        const optionOpeningWindow = isOptionPos && !optionOffHours
          && (typeof posKillOptionOpeningWindowCurrent !== "undefined" ? posKillOptionOpeningWindowCurrent : false) === true;
        if (optionOffHours || optionOpeningWindow) posKillPendingBreach.delete(ticker);
        const breach: "nomark" | "clear" | "pending" | "confirmed" = hasMark
          ? posKillObserveBreach(posKillPendingBreach, ticker, pnlPct <= POSITION_KILL_LOSS_PCT, pnlPct, Date.now())
          : "nomark";
        if (optionOffHours || optionOpeningWindow) posKillPendingBreach.delete(ticker);
        if (isOptionPos && pnlPct <= STOCK_KILL_LOSS_PCT && pnlPct > POSITION_KILL_LOSS_PCT) {
          const skipDay = new Date().toISOString().split("T")[0];
          const skipLog: Record<string, string> = (state as any)._posKillOptionSkipDay || ((state as any)._posKillOptionSkipDay = {});
          if (skipLog[ticker] !== skipDay) {
            for (const k of Object.keys(skipLog)) if (skipLog[k] !== skipDay) delete skipLog[k];
            skipLog[ticker] = skipDay;
            audit("POS-KILL-OPTION-HOLD", `${ticker}: option down ${pnlPct.toFixed(1)}% vs premium — under the stock ${STOCK_KILL_LOSS_PCT}% rule but above the option backstop ${POSITION_KILL_LOSS_PCT}%; exits owned by options_manager`);
          }
        }
        if (pnlPct <= POSITION_KILL_LOSS_PCT) {
          const closeSide = side === "long" ? "sell" : "buy";

          // ── STRUCTURE HOLD (2026-11-02, see posKillOptionsStructures) ─────
          // A leg of a defined-risk multi-leg strategy leaves the branch here:
          // options_manager closes the group as a unit (v1.0.1251 pursues that
          // close until the legs are gone). One POS-KILL-STRUCTURE-HOLD line
          // per ticker per UTC day; the position stays held, next tick re-decides.
          if (structureStrategy) {
            const holdDay = new Date().toISOString().split("T")[0];
            if (posKillStructureHoldDay.get(ticker) !== holdDay) {
              for (const k of Array.from(posKillStructureHoldDay.keys())) {
                if (posKillStructureHoldDay.get(k) !== holdDay) posKillStructureHoldDay.delete(k);
              }
              posKillStructureHoldDay.set(ticker, holdDay);
              audit("POS-KILL-STRUCTURE-HOLD", `${ticker}: ${structureStrategy} leg down ${pnlPct.toFixed(1)}% vs its premium — a defined-risk structure's leg is never killed on its own; options_manager closes the group as a unit`);
            }
            continue;
          }

          // ── MARK GUARD + TWO-TICK CONFIRMATION (near-miss 2026-10-29) ───
          // Runs BEFORE the duplicate guard and the POST: a breach read off a
          // zero/missing mark is never acted on (one POS-KILL-NOMARK line per
          // ticker per UTC day, this loop runs every ~45 s), and a breach on a
          // valid mark is acted on only once the previous valid-mark tick saw
          // it too. Both paths `continue` like every other exit from this
          // branch — the position stays held, its monitor entry from the
          // previous tick stays in place, and the next tick re-decides.
          if (optionOffHours) {
            const offDay = new Date().toISOString().split("T")[0];
            const offLog: Record<string, string> = (state as any)._posKillOffHoursDay || ((state as any)._posKillOffHoursDay = {});
            if (offLog[ticker] !== offDay) {
              for (const k of Object.keys(offLog)) if (offLog[k] !== offDay) delete offLog[k];
              offLog[ticker] = offDay;
              audit("POS-KILL-OPTION-OFFHOURS", `${ticker}: option down ${pnlPct.toFixed(1)}% (threshold: ${POSITION_KILL_LOSS_PCT}%) while the market is closed — options do not trade now; the breach is judged only on regular-hours ticks`);
            }
            continue;
          }
          if (optionOpeningWindow) {
            const owDay = new Date().toISOString().split("T")[0];
            const owLog: Record<string, string> = (state as any)._posKillOpeningWindowDay || ((state as any)._posKillOpeningWindowDay = {});
            if (owLog[ticker] !== owDay) {
              for (const k of Object.keys(owLog)) if (owLog[k] !== owDay) delete owLog[k];
              owLog[ticker] = owDay;
              audit("POS-KILL-OPTION-OPENING", `${ticker}: option down ${pnlPct.toFixed(1)}% (threshold: ${POSITION_KILL_LOSS_PCT}%) in the opening window — no option exit before 09:45 ET (the widest spreads of the day); judged again on two ticks after 09:45`);
            }
            continue;
          }
          // BROKER CLOCK ORDER GATE 2026-11-05: while the clock says closed the
          // order gate refuses a stock kill unless it is a sell of a held long
          // position inside a real extended session (the extended-hours limit
          // getOrderParams builds). Held instead of sending an order the gate
          // would refuse: no POS-KILL line (the client shows those as exits),
          // one POS-KILL-STOCK-CLOSED line per ticker per UTC day. The breach
          // observation above is unchanged, so the first tick the gate allows
          // (an extended session, or the open) sends the kill.
          const stockKillRefused = !isOptionPos && ordersClosedNow
            && !(side === "long" && (typeof posKillLongStockExitOpenCurrent !== "undefined" ? posKillLongStockExitOpenCurrent : true) === true);
          if (stockKillRefused) {
            const scDay = new Date().toISOString().split("T")[0];
            const scLog: Record<string, string> = (state as any)._posKillStockClosedDay || ((state as any)._posKillStockClosedDay = {});
            if (scLog[ticker] !== scDay) {
              for (const k of Object.keys(scLog)) if (scLog[k] !== scDay) delete scLog[k];
              scLog[ticker] = scDay;
              audit("POS-KILL-STOCK-CLOSED", `${ticker}: ${side} stock down ${pnlPct.toFixed(1)}% (threshold: ${POSITION_KILL_LOSS_PCT}%) while the market is closed — the order gate refuses this kill now (no extended session for it); it is sent on the first tick the gate allows`);
            }
            continue;
          }
          if (breach === "nomark") {
            const noMarkDay = new Date().toISOString().split("T")[0];
            if (posKillNoMarkAuditDay.get(ticker) !== noMarkDay) {
              for (const k of Array.from(posKillNoMarkAuditDay.keys())) {
                if (posKillNoMarkAuditDay.get(k) !== noMarkDay) posKillNoMarkAuditDay.delete(k);
              }
              posKillNoMarkAuditDay.set(ticker, noMarkDay);
              audit("POS-KILL-NOMARK", `${ticker}: no valid mark from Alpaca (current_price=${pos.current_price ?? "missing"}, plpc=${pos.unrealized_plpc ?? "missing"}) — kill deferred`);
            }
            continue;
          }
          if (breach === "pending") {
            audit("POS-KILL-PENDING", `${ticker}: position down ${pnlPct.toFixed(1)}% (threshold: ${POSITION_KILL_LOSS_PCT}%) — confirming on the next tick`);
            continue;
          }
          // breach === "confirmed" from here on.

          // ── DUPLICATE LIQUIDATION GUARD (KNOWN BROKEN #35) ──────────────
          // syncMonitoredPositions() runs from three sites including
          // tier1Reflex (~45s). Unlike checkPositionOnTick()'s exit path,
          // this branch had no open-order pre-check, so a position sitting
          // below -25% during extended hours — where getOrderParams returns
          // a RESTING extended_hours limit, not a market order — got a fresh
          // liquidation order submitted on every single sync until one
          // filled. #34's sweeper registration bounds the pile-up at ~12
          // minutes' worth; it does not prevent it. Two layers, mirroring
          // the scale-out DUPLICATE SELL ORDER GUARD below: the in-memory
          // list is free but empty after a restart (it is only ever pruned
          // against Alpaca, never repopulated), so the authoritative broker
          // query backs it up — POS-KILL is rare enough that the extra call
          // costs nothing.
          const trackedExit = openOrders.find(o => o.ticker === ticker && o.side === closeSide);
          if (trackedExit) {
            audit("POS-KILL-SKIP", `${ticker}: down ${pnlPct.toFixed(1)}% but a ${closeSide} order is already in flight (id=${trackedExit.orderId}) — not resubmitting`);
            continue;
          }
          // BACKSTOP LADDER 2026-11-05: between a ladder step's cancel and its
          // next order neither the list above nor the broker shows an open
          // order, so a ladder still working this option is checked by name.
          // (typeof guard: this loop body runs standalone in the test harnesses)
          const ladderSince = typeof posKillLadderInFlight !== "undefined" ? posKillLadderInFlight.get(ticker) : undefined;
          if (ladderSince !== undefined) {
            audit("POS-KILL-SKIP", `${ticker}: down ${pnlPct.toFixed(1)}% but its backstop limit ladder is still working (started ${Math.round((Date.now() - ladderSince) / 1000)}s ago) — not resubmitting`);
            continue;
          }
          let brokerExitOpen = 0;
          try {
            const existingResp = await alpaca(`/v2/orders?status=open&symbols=${ticker}&side=${closeSide}`);
            const existingOrders = JSON.parse(typeof existingResp === 'string' ? existingResp : JSON.stringify(existingResp));
            if (Array.isArray(existingOrders)) brokerExitOpen = existingOrders.length;
          } catch (_) {
            // Broker check failed — fall through on the in-memory guard alone
            // rather than leaving a -25% position unliquidated.
          }
          if (brokerExitOpen > 0) {
            audit("POS-KILL-SKIP", `${ticker}: down ${pnlPct.toFixed(1)}% but ${brokerExitOpen} open ${closeSide} order(s) already exist on Alpaca — not resubmitting`);
            continue;
          }

          audit("POS-KILL", `${ticker}: position down ${pnlPct.toFixed(1)}% — forcing liquidation (threshold: ${POSITION_KILL_LOSS_PCT}%)`);
          if (typeof journalDecisions === "function") journalDecisions([exitDecision({ ticker, exitType: "position_kill", reason: `down ${pnlPct.toFixed(1)}% against the ${POSITION_KILL_LOSS_PCT}% backstop${isOptionPos ? "; worked as a marketable-limit ladder" : ""}`, side: closeSide, qty, price: current, pnlPct, source: "bot.ts POS-KILL", instrument: isOptionPos ? "option" : "stock" })]);
          // ── BACKSTOP LADDER (2026-11-05, human-approved frozen-path change) ──
          // An option is not sent a market order here. posKillStartOptionLadder
          // works a marketable limit (the bid for a sell, the ask for a buy),
          // concedes one tick per step, and only after the hard timeout sends
          // one market order for the remainder. It returns once the first step
          // has an outcome; the rest runs detached, so this loop is not held for
          // minutes. `current` (the mark the guard above validated) is its price
          // when no quote is available. Stocks keep the single order below.
          if (isOptionPos) {
            await posKillStartOptionLadder(ticker, closeSide, qty, current, pnlPct);
            continue;
          }
          try {
            const orderParams = getOrderParams(current, 'stop_loss');
            const killOrderResult = await alpaca("/v2/orders", {
              method: "POST",
              body: JSON.stringify({
                symbol: ticker, qty: String(qty), side: closeSide,
                ...orderParams,
              }),
            });

            // STALE-ORDER-SWEEP FIX (KNOWN BROKEN #34): this standalone
            // forced-liquidation branch is NOT the checkPositionOnTick exit
            // path #32 fixed, and never registered its own submission. Per
            // orderParams.ts, 'stop_loss' is a market order during regular
            // hours (fills immediately, pruned by the sweeper's own Alpaca
            // reconciliation on the next pass) but a resting extended_hours
            // limit outside them — so a -25% position killed pre-market or
            // after-hours could leave an unfilled order nothing would ever
            // cancel, on exactly the order where a stuck fill matters most.
            if (killOrderResult?.id) {
              openOrders.push({
                orderId: killOrderResult.id,
                ticker,
                score: 0,
                placedAt: Date.now(),
                side: closeSide,
                qty,
                limitPrice: Number(orderParams.limit_price) || 0,
                isExit: true,
                // REPAIR 2026-07-06 (R12-D2): a forced liquidation is a full
                // exit — record the outcome so the ML loop learns from the
                // worst trades too, not only the graceful ones. KNOWN BROKEN
                // #35 (half two, 2026-08-24): recording used to happen right
                // here at submit time, with `current` as the fill price —
                // for the resting extended-hours limit case, this order may
                // not have filled yet (or at all), so that was a synthetic
                // price on exactly the worst-drawdown trades the ML loop
                // should be learning from most honestly. Deferred to
                // sweepStaleOrders()'s resolvePendingExitFill(), which
                // records only once Alpaca confirms status:"filled", at the
                // confirmed filled_avg_price/filled_qty.
                pendingExitFill: {
                  ticker, exitSide: closeSide, pnlPct,
                  exitReason: "position_kill", codeVersion: pkgVersion,
                },
              });
            } else {
              audit("POS-KILL-WARN", `${ticker}: liquidation order returned no id — cannot track for ML fill recording`);
            }
            notify("alert", `POSITION KILL: ${ticker} at ${pnlPct.toFixed(1)}% — liquidated`);
            continue; // Skip the rest of the loop for this position
          } catch (killErr: any) {
            audit("POS-KILL-ERROR", `${ticker}: failed to liquidate — ${killErr?.message?.slice(0, 120)}`);
          }
        } else if (pnlPct <= POSITION_WARN_LOSS_PCT) {
          // Don't spam — only audit the first warn per position per hour
          const warnKey = `${ticker}_warn`;
          const lastWarn = (state as any)._lastPositionWarn?.[warnKey] || 0;
          if (Date.now() - lastWarn > 3600000) {
            audit("POS-WARN", `${ticker}: down ${pnlPct.toFixed(1)}% (warn threshold ${POSITION_WARN_LOSS_PCT}%)`);
            if (!(state as any)._lastPositionWarn) (state as any)._lastPositionWarn = {};
            (state as any)._lastPositionWarn[warnKey] = Date.now();
          }
        }

        // Read stop state for this ticker
        const ps = stopState[ticker] || {};
        const atrPct = ps.current_stop_pct ? ps.current_stop_pct : 2.0;
        const initialRiskPct = ps.initial_risk_pct || atrPct * 2.0;
        const highestPnl = Math.max(ps.highest_pnl || 0, pnlPct);
        const peakR = initialRiskPct > 0 ? highestPnl / initialRiskPct : 0;
        const phase = ps.phase || (peakR >= 3 ? 4 : peakR >= 2 ? 3 : peakR >= 1 ? 2 : 1);

        // Compute stop and TP levels (regime-aware, ATR-based Phase 4)
        const posRegime = ps.regime || "NEUTRAL";
        const posIsBullish = posRegime === "BULL" || posRegime === "NEUTRAL_BULL";
        const posIsBearish = posRegime === "BEAR" || posRegime === "PANIC" || posRegime === "CAUTION";
        const posTrailMult = posIsBullish ? 3.0 : (posIsBearish ? 1.5 : 2.0);

        let stopPct: number;
        if (peakR >= 3) stopPct = atrPct * posTrailMult;  // Phase 4: ATR-based, not 50%-of-peak
        else if (peakR >= 2) stopPct = Math.max(1.0, atrPct * 1.0);
        else if (peakR >= 1) stopPct = Math.max(1.5, atrPct * 1.5);
        else stopPct = Math.max(1.5, Math.min(atrPct * 2.0, 8.0));

        const tpPct = phase < 3 ? Math.max(4.0, Math.min(atrPct * 3.0, 15.0)) : 999;

        // Scale-out state from stop_state.json (persisted across restarts)
        // IMPORTANT: If the position already exists in memory, preserve the
        // in-memory values using Math.max — they may be more recent than the
        // file if a Python persist failed (e.g., mutex timeout).
        const existingPos = monitoredPositions[ticker];
        const originalQty = ps.original_qty || qty;
        const scalesCompleted = existingPos
          ? Math.max(existingPos.scalesCompleted, ps.scales_completed || 0)
          : (ps.scales_completed || 0);
        // REPAIR 2026-08-04: remainingQty tracks shares still owed an exit and
        // can never legitimately exceed the broker's live qty for this
        // ticker — but nothing ever deletes a closed ticker's entry from
        // voltrade_stop_state.json, so re-trading the same ticker later
        // inherits the PRIOR position's stale remaining_qty. Live evidence:
        // AXTI's stale remaining_qty=12 made every WS exit request 12 shares
        // when only 5 were actually held (12 already sold), failing with a
        // 403 every ~60s sync cycle for 1h45m+ (audit type WS-EXIT-ERROR)
        // instead of ever closing the position. Capping against the live
        // `qty` here lets a stale value self-heal on the very next sync
        // instead of retrying a doomed order forever.
        const rawRemainingQty = existingPos
          ? Math.min(existingPos.remainingQty, ps.remaining_qty || qty)
          : (ps.remaining_qty || qty);
        const remainingQty = Math.min(rawRemainingQty, qty);
        if (rawRemainingQty > qty) {
          audit("POS-QTY-CORRECTED", `${ticker}: tracked remainingQty ${rawRemainingQty} exceeded live qty ${qty} — corrected to prevent oversized exit orders`);
        }
        const breakevenActive = existingPos
          ? (existingPos.breakevenActive || ps.breakeven_active || false)
          : (ps.breakeven_active || false);
        const regime = ps.regime || "NEUTRAL";
        const highestPrice = Math.max(ps.highest_price || current, current);
        // SCALE-IN / SCALE-OUT 2026-11-06: before the first scale-out the whole
        // live position IS the position — a filled scale-in tranche (or a late
        // partial entry fill) grows it, and the thirds and the final exit must
        // count those shares (the persisted/in-memory min above would pin them at
        // the first fill and leave the added shares unsold). After a scale-out
        // the values above apply unchanged.
        const preScaleOut = scalesCompleted === 0;

        monitoredPositions[ticker] = {
          ticker, side, entryPrice: entry, qty, phase,
          initialRiskPct, highestPnl, currentStopPct: stopPct, tpPct,
          entryDate: ps.entry_date || new Date().toISOString().split("T")[0],
          lastCheckedPrice: current,
          originalQty: preScaleOut ? qty : originalQty,
          remainingQty: preScaleOut ? qty : remainingQty,
          scalesCompleted, breakevenActive,
          regime, atrPct: atrPct, highestPrice,
          taxDeferUntil: ps.tax_defer_until || null, taxDeferReason: ps.tax_defer_reason || null,
        };
        // Preserve pendingExit flag from in-memory state — prevents re-triggering
        // exit logic while a limit sell order is still open and unfilled.
        // SCALE-OUT FIX 2026-11-06: only while an exit order for this ticker is
        // still tracked. Once the sweep has resolved it (filled or cancelled), a
        // position that is STILL held has shares no exit covers (an exit sized
        // before a tranche filled, a swept scale-out) — they are re-evaluated
        // instead of sitting under pendingExit until the next restart.
        // (typeof guard: the loop body runs standalone in the test harnesses)
        const exitStillWorking = typeof openOrders === "undefined"
          || openOrders.some((o) => o.ticker === ticker && o.isExit === true);
        if (existingPos?.pendingExit && exitStillWorking) {
          monitoredPositions[ticker].pendingExit = true;
        }
      }

      // Remove positions that are no longer held (order filled or closed externally)
      for (const ticker of Object.keys(monitoredPositions)) {
        if (!activeTickers.has(ticker)) {
          removePositionFromMonitor(ticker);
        }
      }
      // POS-KILL MARK GUARD 2026-10-29: a breach pending on a position that
      // is gone (killed, stopped, closed externally) must not pre-confirm a
      // kill on a later re-entry in the same symbol.
      for (const ticker of Array.from(posKillPendingBreach.keys())) {
        if (!activeTickers.has(ticker)) posKillPendingBreach.delete(ticker);
      }

      // Auto-subscribe to position tickers not already in STREAM_TICKERS
      const streamSet = new Set(STREAM_TICKERS);
      const toSubscribe: string[] = [];
      Array.from(activeTickers).forEach((ticker) => {
        if (!streamSet.has(ticker) && !positionSubscribedTickers.has(ticker) && !isOptionSymbol(ticker)) {
          toSubscribe.push(ticker);
          positionSubscribedTickers.add(ticker);
        }
      });
      if (toSubscribe.length > 0 && streamWs && streamConnected) {
        try {
          streamWs.send(JSON.stringify({ action: "subscribe", bars: toSubscribe }));
          audit("POS-MONITOR", `Subscribed to ${toSubscribe.join(", ")} for real-time exit monitoring`);
        } catch (_) {}
      }

      if (!positionMonitorInitialized) {
        const count = Object.keys(monitoredPositions).length;
        if (count > 0) audit("POS-MONITOR", `Initialized — tracking ${count} positions via WebSocket`);
        positionMonitorInitialized = true;
      }
    } catch (err: any) {
      console.error("[pos-monitor-sync]", err?.message || err);
    }
  }

  /**
   * Called when a new position is opened. Adds it to monitoring and subscribes to its ticker.
   */
  function addPositionToMonitor(ticker: string, side: 'long' | 'short', entryPrice: number, qty: number) {
    const defaultRiskPct = 4.0; // 2x ATR estimate — will be refined on next sync
    monitoredPositions[ticker] = {
      ticker, side, entryPrice, qty, phase: 1,
      initialRiskPct: defaultRiskPct,
      highestPnl: 0,
      currentStopPct: defaultRiskPct,
      tpPct: Math.max(4.0, defaultRiskPct * 1.5),
      entryDate: new Date().toISOString().split("T")[0],
      lastCheckedPrice: entryPrice,
      originalQty: qty,
      remainingQty: qty,
      scalesCompleted: 0,
      breakevenActive: false,
      regime: "NEUTRAL",  // Refined on next sync from bot_engine
      atrPct: defaultRiskPct / 2.0,
      highestPrice: entryPrice,
    };
    // Subscribe to WebSocket if not already streaming (equity symbols only —
    // the v2/iex bars stream rejects option symbols, see isOptionSymbol above)
    const streamSet = new Set(STREAM_TICKERS);
    if (!streamSet.has(ticker) && !positionSubscribedTickers.has(ticker) && !isOptionSymbol(ticker)) {
      positionSubscribedTickers.add(ticker);
      if (streamWs && streamConnected) {
        try {
          streamWs.send(JSON.stringify({ action: "subscribe", bars: [ticker] }));
          audit("POS-MONITOR", `Auto-subscribed ${ticker} for exit monitoring`);
        } catch (_) {}
      }
    }
  }

  /**
   * Called when a position is closed. Removes from monitoring and unsubscribes.
   */
  function removePositionFromMonitor(ticker: string) {
    delete monitoredPositions[ticker];
    // OOM fix: clean up stream data for non-base tickers to prevent unbounded growth
    if (!STREAM_TICKERS.includes(ticker)) {
      delete streamHistory[ticker];
      delete streamLastSignal[ticker];
    }
    if (positionSubscribedTickers.has(ticker)) {
      positionSubscribedTickers.delete(ticker);
      if (streamWs && streamConnected) {
        try { streamWs.send(JSON.stringify({ action: "unsubscribe", bars: [ticker] })); } catch (_) {}
      }
    }
  }

  // Track tickers currently being exited to prevent duplicate exit attempts
  const exitingTickers: Set<string> = new Set();

  /**
   * Core position check — called from WebSocket on every price tick for an owned stock.
   * Implements:
   *   - Scale-out in thirds (1/3 at 1R, 1/3 at 2-3R depending on regime, trail last 1/3)
   *   - Breakeven stop after first scale-out
   *   - Regime-aware exit targets (wider in BULL, tighter in BEAR/PANIC)
   *   - ATR-based Phase 4 trailing (replaces broken 50%-of-peak)
   */
  async function checkPositionOnTick(ticker: string, currentPrice: number) {
    const pos = monitoredPositions[ticker];
    if (!pos || exitingTickers.has(ticker)) return;
    if (pos.pendingExit) return; // Exit order already placed, waiting for fill
    // Protective exits run through every halt (audit N15, server/haltScope.ts);
    // only an owner stop turns them off.
    if (!haltAllows(currentHaltState(), "exit")) return;

    // Skip stock exit logic for options positions — options_manager.py handles those
    if (pos.positionType && pos.positionType !== 'stock') {
      return;
    }

    const entry = pos.entryPrice;
    if (entry <= 0 || currentPrice <= 0) return;

    // Calculate current P&L %
    const pnlPct = pos.side === 'long'
      ? ((currentPrice - entry) / entry) * 100
      : ((entry - currentPrice) / entry) * 100;

    // Update high water marks
    pos.highestPnl = Math.max(pos.highestPnl, pnlPct);
    pos.highestPrice = Math.max(pos.highestPrice || currentPrice, currentPrice);
    pos.lastCheckedPrice = currentPrice;

    // Recalculate R-multiple and phase
    const rMultiple = pos.initialRiskPct > 0 ? pnlPct / pos.initialRiskPct : 0;
    const peakR = pos.initialRiskPct > 0 ? pos.highestPnl / pos.initialRiskPct : 0;

    if (peakR >= 3 && pos.phase < 4) pos.phase = 4;
    else if (peakR >= 2 && pos.phase < 3) pos.phase = 3;
    else if (peakR >= 1 && pos.phase < 2) pos.phase = 2;

    // ── Regime-aware thresholds ──────────────────────────────────────────────
    const regime = pos.regime || "NEUTRAL";
    const isBullish = regime === "BULL" || regime === "NEUTRAL_BULL";
    const isBearish = regime === "BEAR" || regime === "PANIC" || regime === "CAUTION";

    // Scale-out R thresholds adapt to regime
    const scaleOut1R = 1.0;  // Always scale first third at 1R
    const scaleOut2R = isBullish ? 3.0 : (isBearish ? 1.5 : 2.0);

    // Trailing stop ATR multiplier adapts to regime
    const trailAtrMult = isBullish ? 3.0 : (isBearish ? 1.5 : 2.0);

    const atr = pos.atrPct || 2.0;

    // ── SCALE-OUT CHECK (before stop/TP logic) ──────────────────────────────
    // Scale out 1/3 at each threshold. Only if we haven't already scaled at this level.
    let shouldScaleOut = false;
    let scaleOutLabel = '';
    let scaleOutQty = 0;

    if (pos.scalesCompleted < 2 && pos.remainingQty > 1) {
      const thirdQty = Math.floor(pos.originalQty / 3);

      if (pos.scalesCompleted === 0 && rMultiple >= scaleOut1R && thirdQty >= 1) {
        // First scale-out: sell 1/3 at 1R
        shouldScaleOut = true;
        scaleOutQty = thirdQty;
        scaleOutLabel = `SCALE-OUT 1/3 at +${pnlPct.toFixed(1)}% (${rMultiple.toFixed(1)}R)`;
      } else if (pos.scalesCompleted === 1 && rMultiple >= scaleOut2R && thirdQty >= 1) {
        // Second scale-out: sell another 1/3 at 2-3R (regime-dependent)
        scaleOutQty = thirdQty;
        shouldScaleOut = true;
        scaleOutLabel = `SCALE-OUT 2/3 at +${pnlPct.toFixed(1)}% (${rMultiple.toFixed(1)}R)`;
      }
    }

    // ── TAX HOLD (2026-11-06, server/taxAware.ts) ───────────────────────────
    // Inside 45 days of its long-term date a winner's PROFIT-TAKING exits wait
    // while Python's tax saving beats the expected give-back (the stop state's
    // tax_defer_until). Stops, trailing/breakeven stops and risk exits run.
    const taxHold = taxHoldOf({ tax_defer_until: pos.taxDeferUntil, tax_defer_reason: pos.taxDeferReason }, new Date());
    if (shouldScaleOut && taxHold) {
      if (taxDeferAudit.due(ticker, "scale_out")) audit("TAX-DEFER", taxDeferLine(ticker, "scale-out", taxHold));
      shouldScaleOut = false;
    }

    // ── DUPLICATE SELL ORDER GUARD ──────────────────────────────────────────
    // Primary defense: if there's already an open sell order for this ticker
    // (from a prior scale-out whose persist failed), skip to avoid duplicates.
    if (shouldScaleOut) {
      const exitSide = pos.side === 'long' ? 'sell' : 'buy';
      const existingSellOrder = openOrders.find(o => o.ticker === ticker && o.side === exitSide);
      if (existingSellOrder) {
        audit("WS-SCALE-OUT", `${ticker}: skipping — existing open ${exitSide} order found (id=${existingSellOrder.orderId})`);
        shouldScaleOut = false;
      }
    }
    if (shouldScaleOut) {
      // Double-check against Alpaca API in case local tracking missed something
      try {
        const exitSide = pos.side === 'long' ? 'sell' : 'buy';
        const existingOrders = await alpaca(`/v2/orders?status=open&symbols=${ticker}&side=${exitSide}`);
        const parsed = JSON.parse(typeof existingOrders === 'string' ? existingOrders : JSON.stringify(existingOrders));
        if (Array.isArray(parsed) && parsed.length > 0) {
          audit("WS-SCALE-OUT", `${ticker}: skipping duplicate — ${parsed.length} open ${exitSide} orders already exist on Alpaca`);
          shouldScaleOut = false;
        }
      } catch (_) {
        // If API check fails, proceed with local guard only (already checked above)
      }
    }

    if (shouldScaleOut) {
      exitingTickers.add(ticker);

      // ── COVERED CALL CHECK on scale-out ──────────────────────────────────
      // If scaling out would drop us below 100 shares, buy back any short calls first
      // to prevent becoming under-covered (partial naked exposure).
      const sharesAfterScale = pos.remainingQty - scaleOutQty;
      if (sharesAfterScale < 100) {
        try {
          const scalePositions = await alpaca("/v2/positions");
          const scaleAllPos = Array.isArray(scalePositions) ? scalePositions : JSON.parse(typeof scalePositions === 'string' ? scalePositions : '[]');
          const scaleCalls = scaleAllPos.filter((p: any) =>
            p.asset_class === "us_option"
            && p.symbol.startsWith(ticker)
            && parseInt(p.qty) < 0
            && p.symbol.slice(ticker.length).includes("C")
          );
          for (const sc of scaleCalls) {
            const buyBackQty = Math.abs(parseInt(sc.qty));
            audit("CC-UNWIND", `${ticker}: Scale-out would leave ${sharesAfterScale} shares — buying back ${buyBackQty}x ${sc.symbol}`);
            try {
              const ccScaleOrder = await alpaca("/v2/orders", {
                method: "POST",
                body: JSON.stringify({
                  symbol: sc.symbol,
                  qty: String(buyBackQty),
                  side: "buy",
                  type: "market",
                  time_in_force: "day",
                }),
              });
              // DAILY LINE 2026-11-05: fill-ledger row after the POST (never throws)
              ledgerOptionOrder(ccScaleOrder, sc.symbol, "buy", buyBackQty, "bot.ts:CC-UNWIND scale-out");
              audit("CC-UNWIND", `${ticker}: Buy-back order placed for ${sc.symbol}`);
            } catch (unwindErr: any) {
              audit("CC-UNWIND-ERROR", `${ticker}: Failed to buy back ${sc.symbol} on scale-out: ${unwindErr?.message}`);
              notify("system", `CRITICAL: Could not buy back covered call ${sc.symbol} — scale-out BLOCKED`);
              exitingTickers.delete(ticker);
              return;
            }
          }
        } catch (_) {
          audit("CC-UNWIND-WARN", `${ticker}: Could not check for open calls on scale-out`);
        }
      }

      try {
        const exitSide = pos.side === 'long' ? 'sell' : 'buy';
        const orderParams = getOrderParams(currentPrice, 'take_profit');

        const scaleOrderResult = await alpaca("/v2/orders", {
          method: "POST",
          body: JSON.stringify({
            symbol: ticker,
            qty: String(scaleOutQty),
            side: exitSide,
            ...orderParams,
          }),
        });

        // STALE-ORDER-SWEEP FIX (KNOWN BROKEN #32 continuation, exit-side
        // half): this scale-out order is what the DUPLICATE SELL ORDER
        // GUARD above (line ~5681) reads openOrders to detect — a guard that
        // has been silently dead since this branch never registered its own
        // submission. Registering it closes the exact race the guard exists
        // for (two ticks firing this branch for the same ticker before
        // scalesCompleted++ below has run) and lets sweepStaleOrders() free
        // the slot if the limit order never fills.
        if (scaleOrderResult?.id) {
          openOrders.push({
            orderId: scaleOrderResult.id,
            ticker,
            score: 0,
            placedAt: Date.now(),
            side: exitSide,
            qty: scaleOutQty,
            limitPrice: Number(orderParams.limit_price) || 0,
            isExit: true,
          });
        }

        pos.scalesCompleted++;
        pos.remainingQty -= scaleOutQty;
        pos.qty = pos.remainingQty;

        // After first scale-out: activate breakeven stop
        if (pos.scalesCompleted === 1) {
          pos.breakevenActive = true;
        }

        audit("WS-SCALE-OUT", `${scaleOutLabel} | ${orderParams.type.toUpperCase()} ${exitSide} ${scaleOutQty} of ${pos.originalQty} ${ticker} @ $${currentPrice.toFixed(2)} (${pos.remainingQty} remaining)`);
        journalDecisions([exitDecision({ ticker, exitType: "scale_out", reason: `${scaleOutLabel} (${pos.remainingQty} of ${pos.originalQty} left)`, side: exitSide, qty: scaleOutQty, price: currentPrice, pnlPct, partial: true, entryDate: pos.entryDate, orderId: scaleOrderResult?.id ?? null, status: String(scaleOrderResult?.status || "submitted"), source: "bot.ts WS scale-out" })]);
        notify("exit", `Scale-out ${ticker}: ${scaleOutLabel}`);

        // Persist scale-out state to stop_state.json
        let pythonPersistOk = false;
        try {
          await execPythonSerialized(`python3 -c "
import json, os
DATA_DIR = '/data/voltrade' if os.path.isdir('/data') else '/tmp'
p = os.path.join(DATA_DIR, 'voltrade_stop_state.json')
try:
    with open(p) as f: ss = json.load(f)
except: ss = {}
if '${ticker}' in ss:
    ss['${ticker}']['scales_completed'] = ${pos.scalesCompleted}
    ss['${ticker}']['remaining_qty'] = ${pos.remainingQty}
    ss['${ticker}']['original_qty'] = ${pos.originalQty}
    ss['${ticker}']['breakeven_active'] = ${pos.breakevenActive ? 'True' : 'False'}
    with open(p, 'w') as f: json.dump(ss, f)
"`, { timeout: 5000 });
          pythonPersistOk = true;
        } catch (persistErr: any) {
          audit("WS-SCALE-OUT-WARN", `${ticker}: Python persist failed (${persistErr?.message?.slice(0, 80)}), using Node.js fallback`);
        }

        // Fallback: persist directly from Node.js if Python mutex is stuck
        if (!pythonPersistOk) {
          try {
            const DATA_DIR = fs.existsSync('/data') ? '/data/voltrade' : '/tmp';
            const statePath = path.join(DATA_DIR, 'voltrade_stop_state.json');
            const state = JSON.parse(fs.readFileSync(statePath, 'utf-8'));
            if (state[ticker]) {
              state[ticker].scales_completed = pos.scalesCompleted;
              state[ticker].remaining_qty = pos.remainingQty;
              state[ticker].original_qty = pos.originalQty;
              state[ticker].breakeven_active = pos.breakevenActive;
              fs.writeFileSync(statePath, JSON.stringify(state));
              audit("WS-SCALE-OUT", `${ticker}: scale-out state persisted via Node.js fallback`);
            }
          } catch (_) {}
        }

      } catch (err: any) {
        audit("WS-SCALE-OUT-ERROR", `${ticker}: ${err?.message?.slice(0, 150)}`);
      } finally {
        exitingTickers.delete(ticker);
      }
      return; // Don't evaluate full exit on the same tick as a scale-out
    }

    // ── STOP LEVEL CALCULATION ──────────────────────────────────────────────
    // Phase 4 fix: ATR-based trailing from highest PRICE, not 50% of peak P&L
    let stopPct: number;
    if (pos.phase >= 4) {
      // Trail at 2-3× ATR below the highest price reached (regime-aware)
      const trailFromHigh = atr * trailAtrMult;
      stopPct = trailFromHigh;
    } else if (pos.phase >= 3) {
      stopPct = Math.max(1.0, atr * 1.0);
    } else if (pos.phase >= 2) {
      stopPct = Math.max(1.5, atr * 1.5);
    } else {
      stopPct = pos.currentStopPct;
    }

    // Breakeven override: after first scale-out, stop can't be below entry
    // For phases 2+, this means drawdown from peak can't exceed the peak P&L itself
    // (i.e., P&L can't go negative)
    const breakevenFloor = pos.breakevenActive;

    // ── STOP TRIGGER CHECK ──────────────────────────────────────────────────
    let shouldStop = false;
    let stopType: 'stop_loss' | 'trailing_stop' = 'stop_loss';
    let stopReason = '';

    if (pos.phase >= 2) {
      if (pos.phase >= 4) {
        // Phase 4: ATR-based trailing from highest PRICE
        const drawdownFromHighPrice = ((pos.highestPrice - currentPrice) / pos.highestPrice) * 100;
        if (drawdownFromHighPrice >= stopPct) {
          shouldStop = true;
          stopType = 'trailing_stop';
          stopReason = `WS TRAILING STOP Phase 4: price $${currentPrice.toFixed(2)} dropped ${drawdownFromHighPrice.toFixed(1)}% from high $${pos.highestPrice.toFixed(2)} (${trailAtrMult.toFixed(0)}×ATR trail, regime=${regime})`;
        }
      } else {
        // Phase 2-3: trailing from peak P&L
        const drawdownFromPeak = pos.highestPnl - pnlPct;
        if (drawdownFromPeak >= stopPct) {
          shouldStop = true;
          stopType = 'trailing_stop';
          stopReason = `WS TRAILING STOP Phase ${pos.phase}: P&L ${pnlPct.toFixed(1)}% dropped ${drawdownFromPeak.toFixed(1)}% from peak ${pos.highestPnl.toFixed(1)}%`;
        }
      }

      // Breakeven enforcement: if active, stop triggers if P&L goes below 0
      if (!shouldStop && breakevenFloor && pnlPct < 0) {
        shouldStop = true;
        stopType = 'trailing_stop';
        stopReason = `WS BREAKEVEN STOP: P&L ${pnlPct.toFixed(1)}% dropped below entry after scale-out (breakeven active)`;
      }
    } else {
      if (pnlPct <= -stopPct) {
        shouldStop = true;
        stopType = 'stop_loss';
        stopReason = `WS STOP LOSS: ${pnlPct.toFixed(1)}% loss hit Phase 1 stop at -${stopPct.toFixed(1)}%`;
      }
    }

    // Check take-profit (only for remaining position, only in early phases before all scale-outs done)
    let shouldTP = false;
    if (!shouldStop && pnlPct >= pos.tpPct && pos.phase < 3 && pos.scalesCompleted >= 2) {
      // TP only fires for the last third after both scale-outs are done
      shouldTP = true;
    }

    // Time stop check (only if no other exit triggered)
    let shouldTimeStop = false;
    if (!shouldStop && !shouldTP) {
      try {
        const daysHeld = Math.floor((Date.now() - new Date(pos.entryDate).getTime()) / 86400000);
        if (daysHeld >= 7 && Math.abs(pnlPct) < 2.0) {
          shouldTimeStop = true;
        }
      } catch (_) {}
    }

    if (!shouldStop && (shouldTP || shouldTimeStop) && taxHold) {
      const heldKind = shouldTP ? "take_profit" : "time_stop";
      if (taxDeferAudit.due(ticker, heldKind)) audit("TAX-DEFER", taxDeferLine(ticker, shouldTP ? "take-profit" : "time stop", taxHold));
      shouldTP = false;
      shouldTimeStop = false;
    }

    // ETF max hold (audit §6.8 N6, 2026-10-27): a leveraged substitute ETF
    // held past ETF_MAX_HOLD_DAYS exits regardless of P&L (etfSubstitution.ts).
    let shouldEtfMaxHold = false;
    let etfDaysHeld = 0;
    if (!shouldStop && !shouldTP && !shouldTimeStop) {
      const mh = etfMaxHoldExceeded(ticker, pos.entryDate, Date.now());
      shouldEtfMaxHold = mh.exceeded;
      etfDaysHeld = mh.daysHeld;
    }

    if (!shouldStop && !shouldTP && !shouldTimeStop && !shouldEtfMaxHold) return;

    // ── FIRE EXIT ORDER (remaining position) ─────────────────────────────────
    exitingTickers.add(ticker);

    // ── COVERED CALL UNWIND: Buy back any short calls before selling stock ──
    // If we sell stock while holding a short call, it becomes naked (unlimited risk).
    try {
      const positionsResp = await alpaca("/v2/positions");
      const allPositions = Array.isArray(positionsResp) ? positionsResp : JSON.parse(typeof positionsResp === 'string' ? positionsResp : '[]');
      const shortCalls = allPositions.filter((p: any) =>
        p.asset_class === "us_option"
        && p.symbol.startsWith(ticker)
        && parseInt(p.qty) < 0
        && p.symbol.slice(ticker.length).includes("C")
      );

      for (const sc of shortCalls) {
        const buyBackQty = Math.abs(parseInt(sc.qty));
        audit("CC-UNWIND", `${ticker}: Buying back ${buyBackQty}x ${sc.symbol} before stock exit`);
        try {
          const ccExitOrder = await alpaca("/v2/orders", {
            method: "POST",
            body: JSON.stringify({
              symbol: sc.symbol,
              qty: String(buyBackQty),
              side: "buy",
              type: "market",
              time_in_force: "day",
            }),
          });
          // DAILY LINE 2026-11-05: fill-ledger row after the POST (never throws)
          ledgerOptionOrder(ccExitOrder, sc.symbol, "buy", buyBackQty, "bot.ts:CC-UNWIND stock exit");
          audit("CC-UNWIND", `${ticker}: Buy-back order placed for ${sc.symbol}`);
        } catch (unwindErr: any) {
          audit("CC-UNWIND-ERROR", `${ticker}: Failed to buy back ${sc.symbol}: ${unwindErr?.message}`);
          // DON'T proceed with stock sale if we can't close the call — that leaves us naked
          notify("system", `CRITICAL: Could not buy back covered call ${sc.symbol} — stock exit BLOCKED`);
          exitingTickers.delete(ticker);
          return;
        }
      }
    } catch (posErr: any) {
      // If we can't check positions, log but proceed (better to exit than hold)
      audit("CC-UNWIND-WARN", `${ticker}: Could not check for open calls: ${posErr?.message}`);
    }

    // Check for existing open sell orders on this ticker before placing exit
    try {
      const exitSideCheck = pos.side === 'long' ? 'sell' : 'buy';
      const existingResp = await alpaca(`/v2/orders?status=open&symbols=${ticker}&side=${exitSideCheck}`);
      const existingOrders = JSON.parse(typeof existingResp === 'string' ? existingResp : JSON.stringify(existingResp));
      if (Array.isArray(existingOrders) && existingOrders.length > 0) {
        const totalHeld = existingOrders.reduce((sum: number, o: any) => sum + Number(o.qty || 0), 0);
        audit("WS-EXIT", `${ticker}: skipping — ${existingOrders.length} open ${exitSideCheck} orders already exist (${totalHeld} shares held)`);
        exitingTickers.delete(ticker);
        return;
      }
    } catch (_) {
      // If the check fails, proceed cautiously
    }

    try {
      const exitSide = pos.side === 'long' ? 'sell' : 'buy';
      const exitQty = pos.remainingQty;
      const exitType = shouldStop ? stopType : (shouldTP ? 'take_profit' : (shouldTimeStop ? 'time_stop' : 'etf_max_hold'));
      const exitContext: OrderContext = shouldStop ? stopType : (shouldTP ? 'take_profit' : 'stop_loss');
      const orderParams = getOrderParams(currentPrice, exitContext);

      // Submit sell/cover order for remaining shares
      const orderResult = await alpaca("/v2/orders", {
        method: "POST",
        body: JSON.stringify({
          symbol: ticker,
          qty: String(exitQty),
          side: exitSide,
          ...orderParams,
        }),
      });

      // STALE-ORDER-SWEEP FIX (KNOWN BROKEN #32 continuation, exit-side
      // half): the duplicate-order check above (line ~5943) already asked
      // Alpaca directly, but registering here too lets sweepStaleOrders()
      // (tier1Reflex, ~45s) free this slot if the stop/TP/time-stop limit
      // order never fills, matching every other exit/entry submission site.
      if (orderResult?.id) {
        openOrders.push({
          orderId: orderResult.id,
          ticker,
          score: 0,
          placedAt: Date.now(),
          side: exitSide,
          qty: exitQty,
          limitPrice: Number(orderParams.limit_price) || 0,
          isExit: true,
          // REPAIR 2026-07-06 (R12-D2): close the ML feedback entry record
          // with the bot's own P&L accounting. Full exits only — scale-outs
          // leave the position (and its record) open by design. KNOWN
          // BROKEN #35 (half two, 2026-08-24): recording used to happen
          // right here at submit time with `currentPrice` as the fill
          // price — for a resting stop/TP/time-stop limit this order may
          // not have filled yet (or at all), so that was a synthetic price
          // written unconditionally on every exit. Deferred to
          // sweepStaleOrders()'s resolvePendingExitFill(), which records
          // only once Alpaca confirms status:"filled", at the confirmed
          // filled_avg_price/filled_qty.
          pendingExitFill: {
            ticker, exitSide, pnlPct, exitReason: exitType,
            entryDate: pos.entryDate, codeVersion: pkgVersion,
          },
        });
      } else {
        audit("WS-EXIT-WARN", `${ticker}: exit order returned no id — cannot track for ML fill recording`);
      }

      const scaleNote = pos.scalesCompleted > 0 ? ` (final ${exitQty}/${pos.originalQty} shares, ${pos.scalesCompleted} prior scale-outs)` : '';
      const reason = shouldStop ? stopReason + scaleNote
        : shouldTP ? `WS TAKE PROFIT: +${pnlPct.toFixed(1)}% hit target +${pos.tpPct.toFixed(1)}% (Phase ${pos.phase})${scaleNote}`
        : shouldTimeStop ? `WS TIME STOP: held since ${pos.entryDate}, P&L only ${pnlPct.toFixed(1)}%${scaleNote}`
        : `WS ETF MAX HOLD: leveraged ETF held ${etfDaysHeld}d since ${pos.entryDate} > ${ETF_MAX_HOLD_DAYS}d limit, P&L ${pnlPct.toFixed(1)}%${scaleNote}`;

      audit("WS-EXIT", `${reason} | ${orderParams.type.toUpperCase()} ${exitSide} ${exitQty} ${ticker} @ $${currentPrice.toFixed(2)}`);
      journalDecisions([exitDecision({ ticker, exitType, reason, side: exitSide, qty: exitQty, price: currentPrice, pnlPct, entryDate: pos.entryDate, orderId: orderResult?.id ?? null, status: String(orderResult?.status || "submitted"), source: "bot.ts WS exit" })]);
      notify("exit", `WS exit ${ticker}: ${reason}`);

      // Write stop-loss cooldown
      if (exitType === 'stop_loss' || exitType === 'trailing_stop') {
        try {
          await execPythonSerialized(`python3 -c "
import json, os, time
DATA_DIR = '/data/voltrade' if os.path.isdir('/data') else '/tmp'
cd_path = os.path.join(DATA_DIR, 'voltrade_stop_cooldown.json')
try:
    with open(cd_path) as f: cd = json.load(f)
except: cd = {}
cd['${ticker}'] = time.time()
cd = {k: v for k, v in cd.items() if time.time() - v < 86400}
with open(cd_path, 'w') as f: json.dump(cd, f)
"`, { timeout: 5000 });
        } catch (_) {}

        // Circuit breaker logic — dedup same ticker within 5 min to prevent
        // duplicate exit attempts from inflating the stop counter
        if (!(state as any).lastStopTimes) (state as any).lastStopTimes = {};
        const lastStopTime = (state as any).lastStopTimes[ticker] || 0;
        if (Date.now() - lastStopTime < 300000) {
          audit("WS-EXIT", `${ticker}: skipping circuit breaker increment — same ticker stopped ${Math.round((Date.now() - lastStopTime) / 1000)}s ago`);
        } else {
          // Options exits don't trigger stock circuit breaker
          if (!pos.positionType || pos.positionType === 'stock') {
            state.consecutiveStopLosses++;
          }
        }
        (state as any).lastStopTimes[ticker] = Date.now();
        if (!Array.isArray((state as any).recentStopTickers)) (state as any).recentStopTickers = [];
        (state as any).recentStopTickers.push(ticker);
        if ((state as any).recentStopTickers.length > 5) (state as any).recentStopTickers.shift();

        if (state.consecutiveStopLosses >= 3) {
          const recentTickers: string[] = (state as any).recentStopTickers || [];
          const uniqueTickers = new Set(recentTickers.slice(-3)).size;
          const dailyLossHit = state.dailyPnL / (state.equityPeak || 100000) * 100 <= -5;

          if (dailyLossHit) {
            const msUntilClose = (() => {
              const now = new Date();
              const close = new Date(now); close.setHours(20, 0, 0, 0);
              return Math.max(close.getTime() - now.getTime(), 3600000);
            })();
            state.circuitBreakerUntil = Date.now() + msUntilClose;
            sendEmailAlert("Circuit Breaker — Day Halted", `3 stops + down ${(state.dailyPnL / (state.equityPeak || 100000) * 100).toFixed(1)}% today. Trading paused for rest of day.`);
            audit("CIRCUIT-BREAKER", `3 stops + -5%+ day loss — paused rest of day`);
          } else if (uniqueTickers >= 2) {
            state.circuitBreakerUntil = Date.now() + 3600000;
            sendEmailAlert("Circuit Breaker Triggered", `3 stops across ${uniqueTickers} different tickers — market conditions unfavorable. Paused 1 hour.`);
            audit("CIRCUIT-BREAKER", `3 stops on ${Array.from(new Set(recentTickers.slice(-3))).join(", ")} — broad market issue, paused 1 hour`);
          } else {
            const blockedTicker = recentTickers[recentTickers.length - 1];
            if (!Array.isArray((state as any).dailyBlockedTickers)) (state as any).dailyBlockedTickers = [];
            (state as any).dailyBlockedTickers.push(blockedTicker);
            // OOM fix: cap dailyBlockedTickers to prevent unbounded growth
            if ((state as any).dailyBlockedTickers.length > 20) (state as any).dailyBlockedTickers.length = 20;
            state.consecutiveStopLosses = 0;
            audit("TICKER-BLOCKED", `${blockedTicker}: 3 stops on same ticker — blocked for today`);
          }
        }
      } else if (exitType === 'take_profit') {
        state.consecutiveStopLosses = 0;
      }

      // Mark as pending exit — don't remove from monitoring until the order fills.
      // This prevents the position from being re-discovered on the next sync and
      // triggering a duplicate exit order (which fails with 403 insufficient qty).
      pos.pendingExit = true;

    } catch (err: any) {
      audit("WS-EXIT-ERROR", `${ticker}: ${err?.message?.slice(0, 150)}`);
    } finally {
      exitingTickers.delete(ticker);
    }
  }

  // Sync monitored positions every 60 seconds to stay aligned with Alpaca + stop state
  // Exit-gated, not entry-gated (audit N15): POS-KILL / TIME-EXIT live in the
  // sync, so it keeps running through a halt.
  setInterval(async () => {
    if (!haltAllows(currentHaltState(), "exit")) beat("position_sync", "finish", "skipped", "owner stopped the bot");
    if (!haltAllows(currentHaltState(), "exit")) return;
    // job heartbeat: withJobBeat records start/finish ("error" + message on a throw)
    try { await withJobBeat("position_sync", async () => { await syncMonitoredPositions(); }); } catch (_) {}
  }, 60000);

  function startStreaming() {
    // RECONNECT CHAIN FIX 2026-11-05 (live: 200 STREAM rows in 11 minutes and
    // Alpaca's 406 "connection limit exceeded", the feed down most of the time).
    // Every socket's close handler scheduled a reconnect, including a socket
    // this function had just replaced. So each extra start (an owner toggle,
    // boot) began a chain: the replaced socket's close restarted the stream 10 s
    // later, closing the healthy socket, whose close restarted it again, forever,
    // while Alpaca refused the overlapping second connection. Now a replaced or
    // stopped socket is detached BEFORE it is closed, its handlers ignore it,
    // and there is at most one pending reconnect.
    if (streamReconnectTimer) { clearTimeout(streamReconnectTimer); streamReconnectTimer = null; }
    const prevWs = streamWs;
    streamWs = null;
    streamConnected = false;
    if (prevWs) { try { prevWs.close(); } catch (_) {} }

    // REPAIR 2026-07-09 (R19): this was hardcoded to /v2/sip — the same
    // paid-entitlement tier whose 2026-07-06 rejection (wishlist.md #9)
    // required alpaca_feed.py's data_feed() resolver for every REST call
    // site. That fix never reached this file (TypeScript, outside the
    // Python-only ratchet in test_alpaca_feed.py's TestNoHardcodedFeeds),
    // so this stream kept connecting to /v2/sip regardless of entitlement
    // status. Unlike REST candidate-discovery (which needs SIP's true
    // consolidated volume — alpaca_feed.py deliberately rejects iex there),
    // this stream is consumed ONLY by checkPositionOnTick's `close` price
    // for real-time stop-loss/take-profit/trailing-stop triggers — volume
    // undercount doesn't apply. /v2/iex requires no special entitlement and
    // is never rejected, so it removes this path's dependency on SIP status
    // entirely rather than replicating the REST probe/downgrade machinery.
    const ws = new WebSocket("wss://stream.data.alpaca.markets/v2/iex");
    streamWs = ws;

    ws.on("open", () => {
      ws.send(JSON.stringify({ action: "auth", key: ALPACA_KEY, secret: ALPACA_SECRET }));
    });

    ws.on("message", async (raw: Buffer) => {
      if (streamWs !== ws) return; // a replaced socket's late frames are ignored
      try {
        const msgs = JSON.parse(raw.toString());
        const items = Array.isArray(msgs) ? msgs : [msgs];

        for (const item of items) {
          if (!item || typeof item !== "object") continue;

          // Auth success — subscribe to 1-min bars
          if (item.T === "success" && item.msg === "authenticated") {
            ws.send(JSON.stringify({ action: "subscribe", bars: STREAM_TICKERS }));
          }
          if (item.T === "subscription") {
            streamConnected = true;
            audit("STREAM", `Real-time feed live — ${(item.bars || []).length} tickers`);
            // Initialize position monitor — sync positions and auto-subscribe owned tickers
            syncMonitoredPositions().catch(() => {});
          }
          // REPAIR 2026-07-09 (R19): Alpaca reports auth/subscribe rejection
          // as a {"T":"error",...} frame, not a socket close — this was
          // previously unhandled by any branch here, so a rejection (e.g.
          // an entitlement problem) left checkPositionOnTick silently
          // starved of bars with zero audit trail (exactly how the /v2/sip
          // hardcoding above went undetected for days: zero "Real-time feed
          // live", zero WS-EXIT, zero error, ever, across 22+ hours of live
          // trading and 19 restarts, verified via /api/diag/audit).
          if (item.T === "error") {
            audit("STREAM-ERROR", `Alpaca stream error code=${item.code ?? "?"} msg=${String(item.msg || "").slice(0, 150)}`);
          }

          // 1-minute bar received — position check + signal detection
          if (item.T === "b" && item.S && item.v > 0 && item.c > 0) {
            const ticker = item.S as string;
            const volume = item.v as number;
            const close  = item.c as number;
            const open_  = item.o as number;

            // ── Position monitor: check exits on every tick for owned stocks ──
            if (monitoredPositions[ticker]) {
              checkPositionOnTick(ticker, close).catch((err: any) => {
                console.error(`[ws-pos-check] ${ticker}:`, err?.message || err);
              });
            }

            // ── Tier-0 stream signal (2026-11-06): measured, never traded ──
            // Regular-session bars only, in a within-day history, so the
            // opening auction is not compared with thin pre-market bars.
            // Each flag is logged with its price for the gate-2 test
            // (scripts/stream_signal_gate2.py). See server/streamSignals.ts.
            const sess = etSession(String(item.t || ""));
            if (!sess || !isRegularSessionMinute(sess.minute)) continue;
            const hist = pushRegularBar(streamHistory[ticker], sess.day, volume, close);
            streamHistory[ticker] = hist;
            const sig = detectStreamSignal(hist, open_, close);
            if (!sig) continue;
            if (Date.now() - (streamLastSignal[ticker] || 0) < STREAM_SIGNAL.COOLDOWN_MS) continue;
            // unchanged: no flag while entries are halted (server/haltScope.test.ts)
            if (!haltAllows(currentHaltState(), "entry")) continue;
            streamLastSignal[ticker] = Date.now();
            const logged = streamSignalLogEnabled() && appendStreamSignal({
              bar_start: String(item.t), logged_at: new Date().toISOString(), et_day: sess.day, et_minute: sess.minute,
              ticker, price: close, open: open_, volume, avg_volume: Math.round(sig.avgVolume),
              vol_ratio: Number(sig.volRatio.toFixed(2)), bar_pct: Number(sig.barPct.toFixed(3)),
              mom5_pct: Number(sig.mom5Pct.toFixed(3)), direction: sig.direction,
            });
            audit("STREAM-SIGNAL", `${ticker}: ${sig.volRatio.toFixed(1)}x vol, ${sig.barPct > 0 ? "+" : ""}${sig.barPct.toFixed(2)}% bar (${sig.direction}) at ${close} — ${logged ? "logged for its gate-2 test" : "NOT logged (log off or write failed)"}; not traded`);
          }
        }
      } catch (_) {}
    });

    ws.on("error", (err: Error) => {
      // the listener always stays attached (an unhandled 'error' event would
      // exit the process); only the current socket's errors are audited
      if (streamWs !== ws) return;
      audit("STREAM-ERROR", err.message.slice(0, 100));
    });

    ws.on("close", () => {
      // replaced or stopped on purpose: no reconnect, no DISCONNECT row
      if (streamWs !== ws) return;
      // REPAIR 2026-07-09 (R19): this reconnect loop was completely silent —
      // no audit trail distinguished "briefly blipped" from "has never once
      // subscribed successfully." Logging the wasConnected flag makes a
      // stuck reconnect loop (the /v2/sip failure mode this PR fixes)
      // visible on the very next occurrence instead of requiring a live
      // WS trace to notice.
      const wasConnected = streamConnected;
      streamConnected = false;
      audit("STREAM-DISCONNECT", wasConnected
        ? "Feed disconnected — reconnecting in 10s"
        : "Feed closed before ever reaching subscribed state — reconnecting in 10s");
      // Auto-reconnect after 10 seconds unless the owner stopped the bot — the
      // feed drives the WS stops, which keep running through a halt (N15)
      if (streamReconnectTimer) clearTimeout(streamReconnectTimer);
      streamReconnectTimer = setTimeout(() => { if (haltAllows(currentHaltState(), "exit")) startStreaming(); }, 10000);
    });
  }

  function stopStreaming() {
    if (streamReconnectTimer) { clearTimeout(streamReconnectTimer); streamReconnectTimer = null; }
    const prevWs = streamWs;
    streamWs = null; // detached first, so its close handler does not reconnect
    streamConnected = false;
    if (prevWs) { try { prevWs.close(); } catch (_) {} }
  }

  // PYTHON DAEMON LIVENESS (JOB HEARTBEAT, Phase 3 "no silent failures",
  // 2026-10-27): nothing polled the daemon on a schedule — a dead daemon was
  // only visible as subprocess fallbacks and slower scans. One health RPC
  // every 5 minutes (read-only, the same call /api/diag/daemon makes) beats
  // "daemon_liveness" ok / error so the external watchdog sees it.
  setInterval(() => {
    if (!DAEMON_ENABLED) { beat("daemon_liveness", "finish", "skipped", "VOLTRADE_DAEMON_ENABLED=false"); return; }
    withJobBeat("daemon_liveness", async () => {
      const r = await pythonRpc("health", {}, 10000);
      if (r?.status !== "ok") throw new Error(`daemon health not ok: ${String(r?.error_message ?? r?.status ?? "no status").slice(0, 150)}`);
    }).catch((e: unknown) => console.error("[daemon-liveness]", e instanceof Error ? e.message : e));
  }, 5 * 60 * 1000);

  // EVENT-LOOP LAG MONITOR (REPAIR 2026-07-12, KNOWN BROKEN #18 follow-up —
  // see server/eventLoopLag.ts header for the full correlation this tests:
  // both 2026-07-12 TIER2-ERROR daemon-timeout entries landed within
  // 17-35ms of a STREAM-DISCONNECT entry, closer than two independent
  // ~300s/~600s timers should coincidentally land. A shared cause — the
  // event loop stalling long enough to delay both an elapsed setTimeout and
  // a queued WS 'close' event until it catches up — is untested until now.
  let eventLoopLagLastTick = Date.now();
  setInterval(() => {
    const now = Date.now();
    const lag = computeLagMs(EVENTLOOP_LAG_CHECK_MS, now - eventLoopLagLastTick);
    eventLoopLagLastTick = now;
    if (lagExceedsThreshold(lag)) {
      audit("EVENTLOOP-LAG", `Node event loop stalled ~${lag}ms past its ${EVENTLOOP_LAG_CHECK_MS}ms tick — check for a coincident TIER2-ERROR/STREAM-DISCONNECT (KNOWN BROKEN #18)`);
    }
  }, EVENTLOOP_LAG_CHECK_MS);

  // Shadow-portfolio nightly backfill check — unconditional (no market-hours
  // or kill-switch gate; see checkShadowBackfill()'s comment for why this
  // must NOT live inside the market-hours-gated Tier 1 interval below).
  // 5-minute poll is plenty granular for an hour-boundary check.
  setInterval(() => { checkShadowBackfill().catch((e) => console.error("[SHADOW]", e?.message || e)); }, 5 * 60 * 1000);
  // Exit-aligned shadow ruler: same unconditional 5-minute poll, its own job
  // (sequenced after the old one inside checkShadowBackfillExitAligned).
  setInterval(() => { checkShadowBackfillExitAligned().catch((e) => console.error("[SHADOW-XA]", e?.message || e)); }, 5 * 60 * 1000);
  // Daily maintenance (the once-a-day "4am branch": resets, retrain, backup) —
  // same unconditional poll pattern; shouldRunDailyMaintenance() decides, and
  // the persisted claim makes it once per ET day across restarts. The boot
  // check catches a process that starts inside the window.
  setInterval(() => { checkDailyMaintenance().catch((e) => console.error("[DAILY-MAINT]", e?.message || e)); }, DAILY_MAINTENANCE_CHECK_MS);

  // ONE-TIME SHARED-PEAK CATCH-UP (2026-11-11, KNOWN BROKEN #49 — the human's
  // pick of wishlist option (a); server/peakCatchUp.ts): the Python engine's
  // -20% kill measured from the pre-re-baseline high and latched on 11-06 at
  // a -10.6% drawdown from Node's re-baselined peak. Once per volume (marker),
  // paper only, never while Node's own kill is latched: write the shared peak
  // down to Node's equityPeak and clear a Portfolio-DD engine latch through
  // risk_kill_switch's own reset. VOLTRADE_PEAK_CATCHUP=0 disables.
  let peakCatchUpAttempts = 0;
  const runPeakCatchUp = async (): Promise<boolean> => {
    peakCatchUpAttempts++;
    try {
      const markerPath = peakCatchUpMarkerPath(process.env);
      let equity: number | null = null;
      try {
        const acct = (await alpaca("/v2/account")) as { equity?: unknown } | null;
        const e = parseFloat(String(acct?.equity ?? ""));
        equity = Number.isFinite(e) && e > 0 ? e : null;
      } catch (e: unknown) {
        console.error("[peak-catch-up] account read:", e instanceof Error ? e.message : e);
      }
      const d = decidePeakCatchUp({
        enabled: peakCatchUpFlag(process.env).on,
        paper: allPaperAlpacaUrls([ALPACA_BASE, process.env.ALPACA_BASE_URL || ALPACA_BASE]),
        marker: readPeakCatchUpMarker(markerPath) !== null,
        nodeKillSwitch: state.killSwitch, nodePeak: state.equityPeak, equity,
      });
      if (!d.run) { console.log(`[peak-catch-up] not run: ${d.reason}`); return !d.retry; }
      const target = state.equityPeak;
      const py = await pythonCall(
        "paper_resume_catch_up", { target_peak: Number(target.toFixed(2)), equity: Number((equity as number).toFixed(2)) },
        peakCatchUpCmd(target, equity as number), { timeout: 60000 },
      );
      const s = summarizePeakCatchUp(py.success, py.result, py.via);
      audit(s.ok ? "PEAK-CATCH-UP" : "PEAK-CATCH-UP-FAILED", `ONE-TIME shared-peak catch-up (KNOWN BROKEN #49, option (a)), attempt ${peakCatchUpAttempts}: ${s.line}`);
      if (s.ok) {
        writePeakCatchUpMarker(markerPath, { at: new Date().toISOString(), nodePeak: target, equity, report: py.result });
        notify("alert", `Engine kill aligned with Node's peak: ${s.line}`);
      }
      return s.ok;
    } catch (e: unknown) {
      audit("PEAK-CATCH-UP-FAILED", `attempt ${peakCatchUpAttempts}: ${e instanceof Error ? e.message : String(e)}`);
      return false;
    }
  };
  const peakCatchUpLoop = async () => {
    const done = await runPeakCatchUp();
    if (!done && peakCatchUpAttempts < PEAK_CATCHUP_MAX_ATTEMPTS) setTimeout(() => { void peakCatchUpLoop(); }, PEAK_CATCHUP_RETRY_MS);
  };
  setTimeout(() => { void peakCatchUpLoop(); }, PEAK_CATCHUP_DELAY_MS);
  setTimeout(() => { checkDailyMaintenance().catch((e) => console.error("[DAILY-MAINT]", e?.message || e)); }, 60_000);
  // Daily line (2026-11-05, measurement only): same unconditional poll;
  // dailyLineDue() decides and the saved line makes it once per ET day across
  // restarts. The boot check catches a process that starts after the close.
  setInterval(() => { checkDailyLine().catch((e: unknown) => console.error("[DAILY-LINE]", e instanceof Error ? e.message : e)); }, DAILY_LINE_CHECK_MS);
  setTimeout(() => { checkDailyLine().catch((e: unknown) => console.error("[DAILY-LINE]", e instanceof Error ? e.message : e)); }, 90_000);
  // ...and its close reading ([RULE-REVIEW] 2026-11-06): a 10 s tick that only reads the account inside the last
  // minute before the session's close (closeReadingWindow decides; outside it the tick is a clock comparison).
  setInterval(() => { captureCloseEquity().catch((e: unknown) => console.error("[DAILY-LINE-CLOSE]", e instanceof Error ? e.message : e)); }, DAILY_LINE_CLOSE_TICK_MS);
  // v3 candidate model job (shadow only): same unconditional 5-minute poll.
  setInterval(() => { checkMlV3CandidateJob().catch((e) => console.error("[ML-V3]", e?.message || e)); }, 5 * 60 * 1000);
  // Forecast screen (weekly + daily, SHADOW): same unconditional poll
  // pattern; the first check 2 minutes after boot so a fresh deploy's page is
  // not empty.
  setInterval(() => { checkForecasts().catch((e) => console.error("[FORECAST]", e?.message || e)); }, 15 * 60 * 1000);
  setTimeout(() => { checkForecasts().catch((e) => console.error("[FORECAST]", e?.message || e)); }, 2 * 60 * 1000);

  // ── Three-Tier Engine Intervals ─────────────────────────────────────────────
  let tier2Running = false;
  let tier3Running = false;
  // Cooldown after Tier 2 scan failures — prevents rapid-fire retries when
  // Python subprocess returns errors like "RuntimeError: can't start new thread".
  // Cleared on successful scan. Grows with consecutive failures (60s → 120s → 240s,
  // capped at 600s) so a thread-exhaustion crash loop can't hammer the daemon.
  let tier2ConsecutiveFailures = 0;
  // KNOWN BROKEN #29 (2026-08-12, v1.0.667 recurrence fix, live-disproven same
  // day): diagnostics.py's API-down check reads caches that ONLY a completed
  // Tier 2 scan writes. A flat post-restart uptime clock is wrong because
  // scheduleTier2()'s isAnyWindow gate below can leave Tier 2 dark for up to
  // ~8 hours (8pm-4am ET) — this flag reports the real, unbounded-by-a-clock
  // fact ("has Tier 2 had its one chance yet") instead of guessing a duration.
  let tier2CompletedSinceBoot = false;

  // KNOWN BROKEN #41 bisection kill-switches (see server/bisectionFlags.ts).
  // Both default OFF (env unset in production today) — this changes nothing
  // unless a human sets VOLTRADE_DISABLE_TIER2/3=1 in Railway. Logged once
  // each, not on every timer tick, so a bisection run doesn't spam the audit
  // log for however many hours it's left on.
  const TIER2_DISABLED = tier2Disabled();
  const TIER3_DISABLED = tier3Disabled();
  let tier2DisabledLogged = false;
  let tier3DisabledLogged = false;

  // ── KILL-SWITCH AUTO-RESUME (PAPER account only) ─────────────────────────
  // Human-directed 2026-09-28 (KNOWN BROKEN #42/#43 — the 2026-09-10 latch on
  // a ~-18% reading positions/fills could not explain; human sovereignty over
  // R16's "only the owner toggle clears it"). While the drawdown kill is
  // latched, each tier-1 tick evaluates server/killSwitchAutoResume.ts INSTEAD
  // of tier1Reflex (which never runs while killed). UNCHANGED: the trip
  // (evaluateDrawdown at state.maxDrawdownPct: -10% until 2026-11-05, -20% since), the order cancel, the -25% liquidate-on-kill
  // mercy rule, the owner toggle. An owner-set (or unknown-reason) latch is
  // never auto-cleared; a non-paper process never auto-resumes.
  let autoResumeRunning = false;
  let autoResumeLatchKey = "";
  let autoResumeFirstObservedAtMs = 0;
  let autoResumeLastAuditKey = "";

  async function readOrNull<T>(label: string, fn: () => Promise<T>): Promise<T | null> {
    try {
      return await fn();
    } catch (err) {
      console.error(`[auto-resume] ${label} read failed:`, err instanceof Error ? err.message : err);
      return null;
    }
  }

  // Bounded, paged FILL-activity read for the reconciliation window. null =
  // a page was not an array (garbage read, never "no fills"); truncated =
  // the page cap was hit, which makes the reconciliation incomplete.
  async function fetchFillsWindow(afterMs: number): Promise<{ rows: unknown[]; truncated: boolean } | null> {
    const afterIso = new Date(afterMs).toISOString();
    const rows: unknown[] = [];
    let pageToken = "";
    for (let page = 0; page < AUTO_RESUME.FILLS_MAX_PAGES; page++) {
      const qs = `after=${encodeURIComponent(afterIso)}&direction=asc&page_size=${AUTO_RESUME.FILLS_PAGE_SIZE}`
        + (pageToken ? `&page_token=${encodeURIComponent(pageToken)}` : "");
      const batch: unknown = await alpaca(`/v2/account/activities/FILL?${qs}`);
      if (!Array.isArray(batch)) return null;
      rows.push(...batch);
      if (batch.length < AUTO_RESUME.FILLS_PAGE_SIZE) return { rows, truncated: false };
      const last: unknown = batch[batch.length - 1];
      const lastId = last && typeof last === "object" ? (last as { id?: unknown }).id : undefined;
      pageToken = typeof lastId === "string" ? lastId : "";
      if (!pageToken) return { rows, truncated: true };
    }
    return { rows, truncated: true };
  }

  function recordAutoResume(d: AutoResumeDecision, nowMs: number, nextCheck: string | null) {
    autoResumeStatus.eligible = d.eligible;
    autoResumeStatus.latchReason = killSwitchMeta.reason;
    autoResumeStatus.outcome = d.outcome;
    autoResumeStatus.classification = d.classification;
    autoResumeStatus.basis = d.basis;
    autoResumeStatus.reason = d.reason;
    autoResumeStatus.consecutiveOk = d.consecutiveOk;
    autoResumeStatus.lastEvaluation = new Date(nowMs).toISOString();
    autoResumeStatus.nextCheck = nextCheck;
    autoResumeStatus.numbers = d.numbers;
    // Audit on CHANGE only (a 45s cadence must not flood the audit log).
    const key = `${d.outcome}|${d.eligible}|${d.classification}|${d.basis}|${d.conditionOk}`;
    if (key !== autoResumeLastAuditKey) {
      autoResumeLastAuditKey = key;
      audit("KILL-AUTO-RESUME-EVAL", `${d.outcome}${d.classification ? ` ${d.classification}` : ""}${d.basis ? ` basis=${d.basis}` : ""} (${d.consecutiveOk}/${AUTO_RESUME.CONSECUTIVE_OK_REQUIRED}): ${d.reason}`);
    }
  }

  async function killSwitchAutoResumeTick(): Promise<void> {
    if (autoResumeRunning) return;
    autoResumeRunning = true;
    try {
      const nowMs = Date.now();
      // The streak and the first-seen anchor belong to ONE latch: a new trip
      // (new reason/savedAt) starts from zero.
      const latchKey = `${killSwitchMeta.reason}|${killSwitchMeta.savedAtMs}`;
      if (latchKey !== autoResumeLatchKey) {
        autoResumeLatchKey = latchKey;
        autoResumeFirstObservedAtMs = nowMs;
        autoResumeStatus.consecutiveOk = 0;
      }
      const common = {
        nowMs,
        enabled: autoResumeEnabled(process.env), // VOLTRADE_KILL_AUTO_RESUME=off -> owner-only clear
        // every EFFECTIVE base URL: this file's (hardcoded) and the env one
        // bot_engine.py / routes.ts trade through (their default is paper)
        paper: allPaperAlpacaUrls([ALPACA_BASE, process.env.ALPACA_BASE_URL || ALPACA_BASE]),
        killSwitch: state.killSwitch,
        latchReason: killSwitchMeta.reason,
        latchedAtMs: killSwitchMeta.savedAtMs,
        firstObservedAtMs: autoResumeFirstObservedAtMs,
        lastAutoResumeAtMs: killSwitchMeta.lastAutoResumeAtMs,
        equityPeak: state.equityPeak,
        maxDrawdownPct: state.maxDrawdownPct,
      };
      const prev = { consecutiveOk: autoResumeStatus.consecutiveOk };
      const noReads = { account: null, positions: null, fills: null };
      if (!autoResumeEligibility(common).eligible) {
        // owner/unknown latch or non-paper: no broker reads at all
        recordAutoResume(evaluateAutoResume({ ...common, marketOpen: null, ...noReads }, prev), nowMs, null);
        return;
      }
      const clock: unknown = await readOrNull("clock", () => alpaca("/v2/clock"));
      const clk = (clock && typeof clock === "object" ? clock : {}) as { is_open?: unknown; next_open?: unknown };
      const marketOpen = typeof clk.is_open === "boolean" ? clk.is_open : null;
      if (marketOpen !== true) {
        const nextOpen = marketOpen === false && typeof clk.next_open === "string" ? clk.next_open : new Date(nowMs + 45_000).toISOString();
        recordAutoResume(evaluateAutoResume({ ...common, marketOpen, ...noReads }, prev), nowMs, nextOpen);
        return;
      }
      const latchedAtMs = killSwitchMeta.savedAtMs ?? autoResumeFirstObservedAtMs;
      const account: unknown = await readOrNull("account", () => alpaca("/v2/account"));
      const positions: unknown = await readOrNull("positions", () => alpaca("/v2/positions"));
      const fills = await readOrNull("fills", () => fetchFillsWindow(fillsWindowStartMs(latchedAtMs)));
      const d = evaluateAutoResume({ ...common, marketOpen: true, account, positions, fills }, prev);
      recordAutoResume(d, nowMs, new Date(nowMs + 45_000).toISOString());
      if (d.resume) await performKillSwitchAutoResume(d);
    } catch (err) {
      console.error("[auto-resume]", err instanceof Error ? err.message : err);
    } finally {
      autoResumeRunning = false;
    }
  }

  async function performKillSwitchAutoResume(d: AutoResumeDecision): Promise<void> {
    const n = d.numbers;
    const basis = d.basis;
    if (!n || !basis) return;
    const latchReason = killSwitchMeta.reason;
    const latchedAtIso = killSwitchMeta.savedAtMs !== null ? new Date(killSwitchMeta.savedAtMs).toISOString() : "unknown";
    const stillEligible = () => autoResumeEligibility({
      enabled: autoResumeEnabled(process.env),
      paper: allPaperAlpacaUrls([ALPACA_BASE, process.env.ALPACA_BASE_URL || ALPACA_BASE]),
      killSwitch: state.killSwitch, latchReason: killSwitchMeta.reason,
    }).eligible && killSwitchMeta.reason === latchReason;
    if (!stillEligible()) return; // the owner acted mid-tick — their action wins

    // Python-side halts FIRST, so the loop never restarts into a stale
    // bot_engine DD halt / risk_kill_switch kill (existing functions only —
    // see paper_resume_sync.py). Report-only on RECOVERED (the peak is real).
    const pyEquity = (d.rebaselinePeakTo ?? n.equity).toFixed(2);
    const pyApply = d.rebaselinePeakTo !== null;
    const py = await pythonCall(
      "paper_resume_sync",
      { equity: Number(pyEquity), basis, apply: pyApply },
      `python3 -c "import json; from paper_resume_sync import rebaseline_python_halts; print(json.dumps(rebaseline_python_halts(equity=${pyEquity}, basis='${basis}', apply=${pyApply ? "True" : "False"})))"`,
      { timeout: 60000 },
    );
    const pyResult: unknown = py.result;
    const pyLine = summarizePythonSync(py.success, pyResult, py.via);
    if (!stillEligible()) return;

    const priorPeak = state.equityPeak;
    let peakLine: string;
    if (d.rebaselinePeakTo !== null) {
      state.equityPeak = d.rebaselinePeakTo; saveEquityPeak();
      peakLine = `equityPeak RE-BASELINED $${priorPeak.toFixed(2)} -> $${state.equityPeak.toFixed(2)} (prior peak logged here; the ${state.maxDrawdownPct}% kill stays armed from the new baseline)`;
    } else {
      peakLine = `equityPeak kept at $${priorPeak.toFixed(2)} (real peak — account is back above the resume line)`;
    }
    state.killSwitch = false;
    saveKillSwitch(`auto-resume: ${basis}`, { autoResume: true });

    const label = basis === "PAPER_REBASE" ? "paper re-baseline after real loss"
      : basis === "DATA_ANOMALY" ? "data anomaly: drop not explained by positions/fills"
      : "recovered above the kill threshold";
    const ratio = n.explainedRatio === null ? "n/a" : `${(n.explainedRatio * 100).toFixed(1)}%`;
    const msg =
      `KILL SWITCH AUTO-RESUME [paper account] (${label}): latch ${JSON.stringify(latchReason)} set ${latchedAtIso} ` +
      `cleared after ${d.consecutiveOk} consecutive tier-1 evaluations. equity $${n.equity.toFixed(2)}, ` +
      `drawdown ${n.drawdownPct.toFixed(2)}% vs peak $${n.peak.toFixed(2)} (resume line ${n.resumeAbovePct}%), ` +
      `reported drop $${n.reportedDrop.toFixed(2)}, explained $${n.explainedLoss.toFixed(2)} ` +
      `(unrealized $${n.unrealizedPl.toFixed(2)} + realized $${n.realizedPl.toFixed(2)}; ${ratio} of the drop), ` +
      `latched ${n.latchedMinutes} min / ${n.marketHoursSinceLatch} market h. ${peakLine}. ${pyLine}. Why: ${d.reason}`;
    audit("KILL SWITCH AUTO-RESUME", msg);
    notify("alert", msg);
    sendEmailAlert(`Kill Switch Auto-Resumed (paper) — ${label}`, msg);

    autoResumeStatus.lastResume = { at: new Date().toISOString(), basis, priorPeak, newPeak: state.equityPeak };
    autoResumeStatus.outcome = "RESUMED";
    autoResumeStatus.consecutiveOk = 0;
    autoResumeStatus.nextCheck = null;
    autoResumeStatus.reason = `resumed (${label})`;

    // Same activation path as the owner /api/bot/start route.
    const started = startBotActivity("kill-switch auto-resume");
    if (!started.ok) audit("KILL SWITCH AUTO-RESUME", `latch cleared but the bot was NOT re-activated: ${started.error}`);
  }

  // TIER 1: Reflex (every 45 seconds) — positions, stops, order execution
  // JOB HEARTBEAT (Phase 3 "no silent failures", 2026-10-27): every tick
  // beats start + finish (server/jobHeartbeat.ts). The finish says what the
  // tick did: "ok" when tier1Reflex ran, "skipped" + why when gated, "error"
  // when a step noted one (noteJobError in the swallowing catches).
  setInterval(async () => {
    beat("tier1_reflex", "start");
    let t1Ran = false;
    let t1MarketClosed = false;
    try {
    // HALT SCOPE (2026-10-27, audit N15): a halt blocks ENTRIES only. While
    // one is active (kill latch, circuit breaker, weekly-loss pause) the
    // protective half of Tier 1 still runs — stops, POS-KILL, the stop-state
    // refresh and, unless the kill is already latched, the -10% drawdown
    // check itself (it used to go dark under the circuit breaker).
    const t1Gate = currentHaltState();
    const t1ExitsOnly = haltMode(t1Gate) === "exits_only";
    if (t1ExitsOnly) {
      try {
        const clock = await alpaca("/v2/clock");
        if (clock.is_open) await tier1HaltedExits(t1Gate);
      } catch (err) {
        console.error("[tier1-halted]", err instanceof Error ? err.message : err);
        noteJobError("tier1_reflex", `halted exits: ${err instanceof Error ? err.message : err}`);
      }
    }
    // While the kill is latched this tick evaluates the paper auto-resume
    // instead (tier1Reflex never runs while killed — unchanged below).
    if (state.killSwitch) { await killSwitchAutoResumeTick(); return; }
    if (t1ExitsOnly) return;
    if (!state.active || state.killSwitch) return;
    if (state.circuitBreakerUntil > Date.now()) return;

    try {
      const clock = await alpaca("/v2/clock");
      if (!clock.is_open) { t1MarketClosed = true; return; } // Only during market hours
      t1Ran = true;
      await tier1Reflex();
    } catch (err: any) {
      console.error("[tier1]", err?.message || err);
      noteJobError("tier1_reflex", `tick: ${err?.message || err}`);
    }
    } finally {
      const t1Why = t1Ran ? null
        : state.killSwitch ? "kill switch latched (auto-resume evaluation ran)"
        : t1MarketClosed ? "market closed"
        : !state.active ? "bot inactive"
        : "halt active (protective exits only) or circuit breaker";
      beat("tier1_reflex", "finish", t1Why ? "skipped" : "ok", t1Why ?? undefined);
    }
  }, 45000);

  // TIER 2: Intelligence (adaptive interval based on market time)
  function getTier2Interval(): number {
    const etTime = getETHour();

    // Market open rush (9:30-10:30 ET): scan every 1 minute (matches system_config TIER2_OPEN_MS)
    if (etTime >= 9.5 && etTime < 10.5) return 60000;
    // Mid-morning (10:30-12 ET): every 3 minutes (matches system_config TIER2_MIDMORNING_MS)
    if (etTime >= 10.5 && etTime < 12) return 180000;
    // Quiet midday (12-2pm ET): every 7 minutes — deeper analysis window (matches system_config TIER2_MIDDAY_MS)
    if (etTime >= 12 && etTime < 14) return 420000;
    // Power hour (2-4pm ET): every 2 minutes (matches system_config TIER2_POWER_HOUR_MS)
    if (etTime >= 14 && etTime < 16) return 120000;
    // After hours (4-8pm ET): every 15 minutes — research only
    if (etTime >= 16 && etTime < 20) return 900000;
    // Pre-market (4-9:30am ET): every 5 minutes (matches system_config TIER2_PREMARKET_MS)
    if (etTime >= 4 && etTime < 9.5) return 300000;
    // Overnight: every 30 minutes
    return 1800000;
  }

  // BUG FIX 2026-05-06 batch 10: scheduleTier2 spawned PARALLEL timer chains
  // when its callsites raced with the tier2Running lock. Each defer-on-lock
  // (line "if (tier2Running) { setTimeout(scheduleTier2, ...); return; }")
  // started a NEW chain, while the in-progress scan ALSO scheduled a new
  // chain when it finished. Result: after enough lock contention there were
  // 5-10 chains all firing every 3 minutes, staggered so scans actually ran
  // every 15-30 seconds. Audit log showed scans firing constantly with
  // "interval: 3min" labels.
  //
  // Fix: track whether a tier2 timer is already armed. Refuse to arm a
  // second one. Anywhere we reschedule, go through this single helper.
  let tier2TimerArmed = false;
  function armTier2Timer(delayMs: number) {
    if (tier2TimerArmed) return; // a chain is already pending
    tier2TimerArmed = true;
    setTimeout(() => {
      tier2TimerArmed = false;
      scheduleTier2().catch(() => {});
    }, delayMs);
  }

  // HALT SCOPE (2026-10-27, audit N15 — server/haltScope.ts): while a halt
  // blocks entries (kill latch, circuit breaker, weekly-loss pause) the full
  // scan stays off — it places entries, floors, the third leg and the
  // convexity overlay — but the options manager's protective exits (DTE,
  // profit target, loss limit, gamma, assignment, strategy-group exits) keep
  // running. Rolls are disabled (allow_rolls=false): a roll's sell-to-open
  // half is a new entry, so each roll point takes its existing close branch.
  // Regular hours only: options_manager posts DAY limit orders. equity is not
  // passed — manage_options_positions only uses it for rolls.
  async function tier2HaltedExits(): Promise<void> {
    tier2Running = true;
    try {
      const clock = await alpaca("/v2/clock");
      if (!clock.is_open) return;
      const r = await pythonCall(
        "manage_options_exits",
        { allow_rolls: false },
        `python3 -c "import json; from options_manager import manage_options_positions; print(json.dumps(manage_options_positions(allow_rolls=False), default=str))"`,
        { timeout: 90000 },
        90000,
      );
      if (!r.success) {
        audit("OPTIONS-MGMT-ERROR", `halted exits-only pass failed (via ${r.via}): ${String(r.result?.error || "unknown").slice(0, 200)}`);
      } else {
        for (const row of formatOptionsMgmt(r.result)) audit(row.type, row.message);
      }
      // KILL-SWITCH FLOOR (human decision 2026-11-05): while the -20% kill
      // switch is tripped the floor may only REDUCE exposure (SSO, then SPY,
      // then legacy floor tickers; never a buy, never added leverage), and
      // every action is audited. Other exits-only states (circuit breaker,
      // paused) leave the floor where it is, as before.
      if (state.killSwitch) await killSwitchFloorReduce();
    } catch (err) {
      console.error("[tier2-halted]", err instanceof Error ? err.message : err);
    } finally {
      tier2Running = false;
    }
  }

  let killFloorIdleDay = "";
  async function killSwitchFloorReduce(): Promise<void> {
    const r = await pythonCall(
      "floor_reduce_only",
      {},
      `python3 -c "import json; from bot_engine import floor_reduce_only_pass; print(json.dumps(floor_reduce_only_pass(), default=str))"`,
      { timeout: 90000 },
      90000,
    );
    if (!r.success) {
      audit("FLOOR-KILL-REDUCE-ERROR", `kill-switch floor pass failed (via ${r.via}): ${String(r.result?.error || "unknown").slice(0, 200)}`);
      return;
    }
    const today = new Date().toISOString().slice(0, 10);
    const rows = floorAuditRows(r.result, "kill", killFloorIdleDay === today);
    for (const row of rows) audit(row.type, row.message);
    if (rows.length) killFloorIdleDay = today;
  }

  let tier2ClosedDayAudited = ""; // ET date of the last closed-day audit line (one per day)
  async function scheduleTier2() {
    if (TIER2_DISABLED) {
      if (!tier2DisabledLogged) {
        tier2DisabledLogged = true;
        audit("TIER2-DISABLED", "Tier 2 scan loop disabled via VOLTRADE_DISABLE_TIER2 (KNOWN BROKEN #41 crash-loop bisection) — no further scans or timers until unset and redeployed");
      }
      return; // deliberately do not re-arm: the whole Tier 2 timer chain stops
    }
    // JOB HEARTBEAT (Phase 3): a gated tick beats "skipped" + why; a scan beats
    // start, and its finish (in the finally below) is "error" whenever the
    // back-off counter counts it as a failure.
    if (tier2Running) {
      beat("tier2_scan", "finish", "skipped", "previous scan still running");
      armTier2Timer(getTier2Interval());
      return;
    }
    // A halt blocks the scan (entries) but not the options exits (audit N15).
    const t2Mode = haltMode(currentHaltState());
    if (t2Mode === "exits_only") {
      beat("tier2_scan", "finish", "skipped", "halt active: the options exits-only pass ran instead of the scan");
      await tier2HaltedExits();
      armTier2Timer(getTier2Interval());
      return;
    }
    if (t2Mode !== "full") {
      beat("tier2_scan", "finish", "skipped", "bot stopped by the owner");
      armTier2Timer(getTier2Interval());
      return;
    }

    let hitMutexTimeout = false;
    let schedulerThrew = false;
    let t2Started = false;
    try {
      const clock = await alpaca("/v2/clock");
      const etH = getETHour();
      // CLOSED-DAY GATE (2026-11-15, server/tier2SessionGate.ts): the window
      // used to be `clock.is_open || 04:00 <= ET hour < 20:00` with no
      // trading-day test, so the research cadence ran ~270 full scans on every
      // weekend day and holiday. On a day with no session one scan per
      // container is kept (lastScanResult is in-memory); the rest are skipped.
      const t2EtDate = zonedParts(Date.now(), "America/New_York").date;
      const t2Gate = tier2ScanDecision({
        clockIsOpen: !!clock.is_open, etHour: etH, etDate: t2EtDate,
        calendar: { holidays: marketHolidays(), halfDays: marketHalfDays() },
        hasScanResult: lastScanResult != null, closedDayScans: closedDayScansEnabled(),
      });
      if (!t2Gate.scan) {
        beat("tier2_scan", "finish", "skipped", t2Gate.why ?? undefined);
        if (t2Gate.closedDay && tier2ClosedDayAudited !== t2EtDate) {
          tier2ClosedDayAudited = t2EtDate;
          audit("TIER2", closedDayAuditLine(t2EtDate, lastScanResult?.timestamp ? String(lastScanResult.timestamp) : null));
        }
        armTier2Timer(getTier2Interval());
        return;
      }

      beat("tier2_scan", "start");
      t2Started = true;
      tier2Running = true;
      const interval = getTier2Interval();
      audit("TIER2", `Starting scan (interval: ${Math.round(interval / 60000)}min based on market time)`);
      await tier2Intelligence(clock.is_open, etH);
      tier2CompletedSinceBoot = true;
    } catch (err: any) {
      schedulerThrew = true;
      const msg = String(err?.message || err);
      hitMutexTimeout = msg.includes("mutex timeout");
      if (!hitMutexTimeout) {
        console.error("[tier2]", msg);
        audit("TIER2-ERROR", msg.slice(0, 200));
      } else {
        console.error("[tier2] mutex timeout — backing off 60s");
      }
    } finally {
      tier2Running = false;
      // Track consecutive failures for back-off. Anything that reached the scan
      // and errored (scheduler throw, Python scan JSON error, subprocess crash)
      // contributes; a clean run resets the counter.
      const failed = schedulerThrew || tier2LastScanFailed;
      if (t2Started) {
        beat("tier2_scan", "finish", failed ? "error" : "ok", failed ? (tier2LastFailureDetail || (schedulerThrew ? "scheduler threw (see TIER2-ERROR audit)" : "scan failed")) : undefined);
      } else if (schedulerThrew) {
        beat("tier2_scan", "finish", "error", "clock read failed before the scan started");
      }
      if (failed) {
        tier2ConsecutiveFailures += 1;
      } else {
        tier2ConsecutiveFailures = 0;
      }

      let delay: number;
      if (hitMutexTimeout) {
        delay = Math.max(60000, getTier2Interval());
      } else if (failed) {
        // Exponential back-off after scan failure: 60s, 120s, 240s, 480s,
        // capped at 600s. Prevents a rapid-fire retry loop when Python can't
        // spawn new threads or the container is OOM-thrashing. Always at least
        // as long as the normal cadence so we never scan *more* often on failure.
        const n = Math.min(tier2ConsecutiveFailures, 5);
        const backoff = Math.min(600000, 60000 * Math.pow(2, n - 1));
        delay = Math.max(backoff, getTier2Interval());
        audit("TIER2-BACKOFF", `failure #${tier2ConsecutiveFailures}, next scan in ${Math.round(delay/1000)}s`);
      } else {
        delay = getTier2Interval();
      }
      armTier2Timer(delay);
    }
  }

  // Start Tier 2 with adaptive scheduling
  armTier2Timer(10000); // First run after 10 seconds

  // TIER 3: Strategic (every 1 hour) — ML retrain, macro, manipulation scan
  setInterval(async () => {
    if (TIER3_DISABLED) {
      if (!tier3DisabledLogged) {
        tier3DisabledLogged = true;
        audit("TIER3-DISABLED", "Tier 3 strategic loop disabled via VOLTRADE_DISABLE_TIER3 (KNOWN BROKEN #41 crash-loop bisection) — no further runs until unset and redeployed");
      }
      return;
    }
    if (!state.active || tier3Running) {
      beat("tier3_strategic", "finish", "skipped", !state.active ? "bot inactive" : "previous run still running");
      return;
    }

    try {
      tier3Running = true;
      await withJobBeat("tier3_strategic", tier3Strategic);
    } catch (err: any) {
      console.error("[tier3]", err?.message || err);
      audit("TIER3-ERROR", String(err?.message || err).slice(0, 200));
    } finally {
      tier3Running = false;
    }
  }, 3600000); // 1 hour

  // Run Tier 3 once on startup after a delay (Tier 2 is handled by scheduleTier2).
  // This startup run is also the one that triggers the port-dwell weekly fold
  // (KNOWN BROKEN #41's original suspect) — gating it here means the
  // bisection covers that path too, not just the hourly interval.
  if (TIER3_DISABLED) {
    if (!tier3DisabledLogged) {
      tier3DisabledLogged = true;
      audit("TIER3-DISABLED", "Startup Tier 3 run skipped via VOLTRADE_DISABLE_TIER3 (KNOWN BROKEN #41 crash-loop bisection)");
    }
  } else {
    setTimeout(() => { withJobBeat("tier3_strategic", tier3Strategic).catch(() => {}); }, 30000);
  }

  // Route: Get last scan result
  app.get("/api/bot/last-scan", requireOwner, (_req, res) => {
    res.json(lastScanResult || { message: "No scan run yet. Activate the bot to start." });
  });

  // Route: Market calendar — holidays and early closes
  app.get("/api/bot/calendar", requireOwner, async (_req, res) => {
    try {
      const today = new Date().toISOString().split("T")[0];
      const future = new Date(Date.now() + 30 * 86400000).toISOString().split("T")[0];
      const cal = await alpaca(`/v2/calendar?start=${today}&end=${future}`);

      const tradingDays = new Set((cal as any[]).map((d: any) => d.date));

      const holidays: Array<{date: string; name: string}> = [];
      const earlyCloses: Array<{date: string; close: string}> = [];

      // ALPHA AUDIT 2026-05-04 batch 6: holiday name lookup updated for 2026.
      // Previous values were 2025 dates (MLK Jan 20, Presidents Feb 17,
      // Memorial May 26, Labor Sep 1, etc.) which never matched in 2026 —
      // so detected holidays from Alpaca's calendar fell through to the
      // default "Market Holiday" name. The DATES themselves come from
      // Alpaca's /v2/calendar so trading-day detection was correct; just
      // the human-readable name was generic.
      const holidayNames: Record<string, string> = {
        "01-01": "New Year's Day",
        "01-19": "Martin Luther King Jr. Day",     // 2026: 3rd Monday of January
        "02-16": "Presidents' Day",                // 2026: 3rd Monday of February
        "04-03": "Good Friday",                    // 2026: April 3
        "05-25": "Memorial Day",                   // 2026: last Monday of May
        "06-19": "Juneteenth",                     // Fixed date
        "07-03": "Independence Day (observed)",    // 2026: July 4 = Saturday → observed Friday
        "07-04": "Independence Day",               // Fixed (in case observed differently)
        "09-07": "Labor Day",                      // 2026: 1st Monday of September
        "11-26": "Thanksgiving Day",               // 2026: 4th Thursday of November
        "12-25": "Christmas Day",
      };

      for (let i = 0; i < 30; i++) {
        const d = new Date(Date.now() + i * 86400000);
        const dayOfWeek = d.getDay();
        if (dayOfWeek === 0 || dayOfWeek === 6) continue;
        const dateStr = d.toISOString().split("T")[0];
        if (!tradingDays.has(dateStr)) {
          const mmdd = dateStr.substring(5);
          holidays.push({
            date: dateStr,
            name: holidayNames[mmdd] || "Market Holiday",
          });
        }
      }

      for (const day of (cal as any[])) {
        if (day.close && day.close < "16:00") {
          earlyCloses.push({ date: day.date, close: day.close });
        }
      }

      const tomorrow = new Date(Date.now() + 86400000);
      const tomorrowStr = tomorrow.toISOString().split("T")[0];
      const tomorrowDay = tomorrow.getDay();
      let tomorrowStatus = "open";
      let tomorrowNote = "";

      if (tomorrowDay === 0 || tomorrowDay === 6) {
        tomorrowStatus = "weekend";
        tomorrowNote = "Market is closed — it's the weekend.";
      } else if (!tradingDays.has(tomorrowStr)) {
        tomorrowStatus = "holiday";
        const mmdd = tomorrowStr.substring(5);
        tomorrowNote = `Market is closed tomorrow for ${holidayNames[mmdd] || "a market holiday"}.`;
      } else {
        const tomorrowCal = (cal as any[]).find((d: any) => d.date === tomorrowStr);
        if (tomorrowCal?.close && tomorrowCal.close < "16:00") {
          tomorrowStatus = "early_close";
          tomorrowNote = `Market closes early tomorrow at ${tomorrowCal.close} ET.`;
        } else {
          tomorrowNote = "Market is open tomorrow, regular hours.";
        }
      }

      res.json({
        tomorrow: { status: tomorrowStatus, note: tomorrowNote, date: tomorrowStr },
        holidays,
        earlyCloses,
        tradingDaysNext30: tradingDays.size,
      });
    } catch (e: any) {
      res.status(500).json({ error: e.message });
    }
  });

  // Auto-start: log all rules and begin
  setTimeout(() => {
    // ── FEEDBACK CLEANUP: Wipe pre-fix trade data on boot ─────────────────
    // All trades before v1.0.33 ran on broken code (27+ bugs, no scale-out,
    // no WebSocket stops, HEAT-CAP blocking all trades, GLD flooding, etc.).
    // Their outcomes reflect code bugs, not strategy quality.
    // The ML filter in ml_model_v2.py also skips them, but cleaning the file
    // prevents accumulating dead weight and speeds up future loads.
    try {
      execPythonSerialized(`python3 -c "
import json, os
try:
    from storage_config import TRADE_FEEDBACK_PATH
except ImportError:
    DATA_DIR = '/data/voltrade' if os.path.isdir('/data') else '/tmp'
    TRADE_FEEDBACK_PATH = os.path.join(DATA_DIR, 'voltrade_trade_feedback.json')
if os.path.exists(TRADE_FEEDBACK_PATH):
    with open(TRADE_FEEDBACK_PATH) as f:
        raw = json.load(f)
    # REPAIR 2026-07-06 (R12-D4): filter extracted to feedback_boot_cleanup.py
    # (unit-tested). Fixes: seeds no longer wiped every deploy; version compare
    # numeric (the old '1.0.153' < '1.0.34' string trap); the April-2026
    # pre-Bug-25b fossils (code_version 1.0.33, pnl 0) finally removed.
    from feedback_boot_cleanup import clean_feedback
    valid, removed = clean_feedback(raw)
    if removed > 0:
        with open(TRADE_FEEDBACK_PATH, 'w') as f:
            json.dump(valid, f)
        print(f'FEEDBACK CLEANUP: removed {removed} untrusted-era records, kept {len(valid)}')
    else:
        print(f'FEEDBACK: {len(raw)} trades, all clean')
"`, { timeout: 5000 }).then((r: any) => {
        if (r.stdout?.trim()) audit("SYSTEM", r.stdout.trim());
      }).catch(() => {});
    } catch (_) {}

    audit("SYSTEM", "=== VolTradeAI Bot v2.0 Initialized ===");
    exitRecorder.stage("bot_initialized");
    audit("SYSTEM", `Mode: PAPER TRADING (Alpaca)`);
    audit("RULES", `Scan interval: 45 seconds during trading hours`);
    audit("RULES", `Max positions: ${MAX_POSITIONS} ceiling (dynamic sizing uses portfolio heat)`);
    audit("RULES", `Position sizing: DYNAMIC — Kelly Criterion × volatility × confidence × VIX × earnings × liquidity × time`);
    audit("RULES", `Position range: 1-${MAX_POSITION_SIZE * 100}% per trade (sized by conviction + risk)`);
    audit("RULES", satelliteExposureBannerLine(MAX_TOTAL_EXPOSURE));
    audit("RULES", `Stop loss: ATR-based (1.5-8% dynamic) | Emergency backstop: ${STOP_LOSS_PCT * 100}%`);
    audit("RULES", `Take profit: ATR-based (4-15% dynamic) | Ceiling: ${TAKE_PROFIT_PCT * 100}%`);
    audit("RULES", `Earnings proximity: auto-reduces position size near earnings dates`);
    audit("RULES", `Exchange halt check: blocks orders on halted stocks`);
    audit("RULES", `Daily loss limit: ${DAILY_LOSS_LIMIT}% — all trading halts if hit`);
    audit("RULES", killSwitchBannerLine(state.killSwitch, killSwitchMeta.reason, state.maxDrawdownPct));
    audit("RULES", `Options: Regular hours only (9:30am-4pm ET)`);
    audit("RULES", `Stocks: Extended hours OK (4am-8pm ET, limit orders only)`);
    audit("RULES", `Extended hours: No fractional shares, no market orders, no short selling`);
    audit("RULES", `PDT: If account < $25K, max 3 day trades per 5 business days`);
    audit("RULES", minScoreBannerLine(state.minScoreThreshold));
    audit("RULES", `Minimum stock price: $5 | Minimum volume: 500K daily`);
    audit("RULES", `Strategy scoring: Momentum 25%, VRP 25%, MeanRev 20%, Squeeze 15%, Volume 15%`);
    audit("RULES", `Correlation check: Max ${2} stocks per sector`);
    audit("RULES", `Sell/Short: Negative momentum + bearish sentiment → SHORT | High VRP → SELL OPTIONS`);
    audit("EXECUTION", `Smart Execution: Extended hours → queue for morning, no chasing thin liquidity`);
    audit("EXECUTION", `Smart Execution: Regular hours → market orders for instant fill`);
    audit("EXECUTION", `Smart Execution: Stale order sweeper — cancel unfilled limits after ${STALE_ORDER_MINUTES} min`);
    audit("EXECUTION", `Smart Execution: Score-based replacement — better picks replace weaker unfilled orders`);
    audit("EXECUTION", `Smart Execution: Morning queue — pre-market scan entries executed at the 9:30am market open`);
    audit("SCHEDULE", `4am-9:30am ET: Pre-market research → queue for market open`);
    audit("SCHEDULE", `9:30am-4pm ET: Full trading (market orders + options)`);
    audit("SCHEDULE", `4pm-8pm ET: After-hours research → queue for next open`);

    alpaca("/v2/clock").then((clock: any) => {
      const etH3 = getETHour();
      const canTrade = clock.is_open || (etH3 >= 4 && etH3 < 20);

      // Always start real-time streaming (works during and after market hours)
      setTimeout(() => startStreaming(), 3000);
      audit("STREAM", "Real-time WebSocket feed starting...");

      if (canTrade) {
        audit("SYSTEM", "Market is in a trading window. Tier 2 scan starting...");
        // Tier 2/3 startup timeouts already scheduled above
      } else {
        const nextOpen = clock.next_open ? new Date(clock.next_open).toLocaleString("en-US", { timeZone: "America/New_York" }) : "unknown";
        audit("SYSTEM", `Market is closed. No trading until next session. Next open: ${nextOpen} ET`);
        audit("SYSTEM", "Bot is idle. Will auto-scan when market opens.");
      }
    }).catch(() => {
      audit("SYSTEM", "Could not check market status. Will retry on next cycle.");
    });
  }, 5000);

  // Route: Force immediate scan (respects the concurrency lock)
  app.post("/api/bot/run-now", requireOwner, async (_req, res) => {
    if (tier2Running) return res.json({ message: "Tier 2 scan already running..." });
    tier2Running = true;  // Lock BEFORE responding to prevent double-triggers
    res.json({ message: "Tier 2 intelligence scan starting..." });
    alpaca("/v2/clock").then(async (clock: any) => {
      const etH = getETHour();
      try { await tier2Intelligence(clock.is_open, etH); tier2CompletedSinceBoot = true; } finally { tier2Running = false; }
    }).catch(async () => {
      try { await tier2Intelligence(false, getETHour()); tier2CompletedSinceBoot = true; } finally { tier2Running = false; }
    });
  });

  // ── Self-Diagnostic Status ───────────────────────────────────────
  app.get("/api/bot/diagnostics", requireOwner, async (_req, res) => {
    try {
      const { stdout } = await execPythonSerialized(`python3 -c "
from diagnostics import run_diagnostics, get_auto_fix_params
import json
uptime = ${Math.round(process.uptime())}
tier2_ran = ${tier2CompletedSinceBoot ? "True" : "False"}
report = run_diagnostics(server_uptime_s=uptime, tier2_ran_since_boot=tier2_ran)
params = get_auto_fix_params(server_uptime_s=uptime, tier2_ran_since_boot=tier2_ran)
print(json.dumps({'report': report, 'auto_fix': params}))
"`, { timeout: 15000 });
      res.json(JSON.parse(stdout.trim()));
    } catch (e: any) {
      res.json({ error: e.message });
    }
  });


  // ── ML Model Status ───────────────────────────────────────────────────────
  // PRODUCT 2026-10-16 (bot page v2, research/bot_cockpit_design_brief_v2.md
  // §4): what the model is doing, from persisted fields only (ml_insight.py).
  // Owner-gated like every bot route. The band report walks the whole
  // shadow log (~20 s cold), so the result is cached for INSIGHT_CACHE_MS
  // and the page polls it slowly; ?bands=0 skips the report.
  const INSIGHT_CACHE_MS = 120_000;
  let insightCache: { at: number; bands: boolean; body: unknown } | null = null;
  app.get("/api/bot/insight", requireOwner, async (req, res) => {
    const wantBands = String(req.query.bands ?? "1") !== "0";
    try {
      if (insightCache && Date.now() - insightCache.at < INSIGHT_CACHE_MS && insightCache.bands === wantBands) {
        return res.json(insightCache.body);
      }
      const { stdout } = await execPythonSerialized(
        `python3 -c "
import json
from ml_insight import ml_insight
print(json.dumps(ml_insight(include_bands=${wantBands ? "True" : "False"}), default=str))
"`, { timeout: wantBands ? 40000 : 15000 });
      const body = JSON.parse(stdout.toString().trim() || "{}");
      insightCache = { at: Date.now(), bands: wantBands, body };
      res.json(body);
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      res.status(503).json({ error: msg.slice(0, 300), stale: insightCache?.body ?? null });
    }
  });

  app.get("/api/bot/ml-status", requireOwner, async (_req, res) => {
    try {
      const { stdout } = await execPythonSerialized(
        `python3 -c "
import json, os, time
try:
    from storage_config import ML_MODEL_PATH, TRADE_FEEDBACK_PATH, WEIGHTS_PATH
except ImportError:
    ML_MODEL_PATH = '/tmp/voltrade_ml_model.pkl'
    TRADE_FEEDBACK_PATH = '/tmp/voltrade_trade_feedback.json'
    WEIGHTS_PATH = '/tmp/voltrade_weights.json'
from ml_model_v2 import fills_slippage_stats
status = {'model_exists': os.path.exists(ML_MODEL_PATH), 'retrain_schedule': 'Daily at 4am ET', 'retrain_threshold_hours': 24}
if status['model_exists']:
    status['model_age_hours'] = round((time.time() - os.path.getmtime(ML_MODEL_PATH)) / 3600, 1)
    status['needs_retrain'] = status['model_age_hours'] > 24
if os.path.exists(TRADE_FEEDBACK_PATH):
    with open(TRADE_FEEDBACK_PATH) as f:
        _feedback = json.load(f)
    status['total_fills'] = fills_slippage_stats(_feedback)['count']
else:
    status['total_fills'] = 0
if os.path.exists(WEIGHTS_PATH):
    with open(WEIGHTS_PATH) as f:
        status['learned_weights'] = json.load(f)
print(json.dumps(status))
"`, { timeout: 10000 }
      );
      res.json(JSON.parse(stdout.trim()));
    } catch (e: any) {
      res.json({ error: e.message });
    }
  });

}
