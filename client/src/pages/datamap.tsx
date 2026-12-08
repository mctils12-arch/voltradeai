import { lazy, memo, Suspense, useCallback, useEffect, useMemo, useReducer, useRef, useState, useSyncExternalStore } from "react";
import { Layers as LayersIcon, Info, X, Minus, Flag, Plane, Ship, MapPin, Satellite, FileText, Zap, TrainFront, Maximize2, Minimize2, Mountain, CloudRain, Thermometer, Wind, Flame, TrendingUp, Share2, Database as DatabaseIcon, Globe as GlobeIcon, Map as FlatMapIcon, MessageSquareText, Moon, CloudFog, Leaf, Droplets, Droplet, Factory, ChevronLeft, ChevronRight, Clock, ThermometerSun, Activity, Waves, Eye, Scale, Anchor, TreePine, Gauge, Shield, Orbit, Sparkles, Cloud, Waypoints, Grid3x3, Tag, SunMedium, Lock, LockOpen, ZoomIn, ZoomOut, TowerControl, Ban, Milestone, Landmark, Radar, FlaskConical, Smartphone, GitBranch, Euro, Percent, Plug, TrendingDown, Banknote, Pill, Car, Building2, Megaphone, Repeat, Handshake, ArrowLeftRight, Gem, Truck } from "lucide-react";
// Static CSS import: without maplibre's stylesheet loaded BEFORE the map
// constructs, maplibre mis-measures the container (300px fallback canvas) and
// its controls render unpositioned. The JS stays dynamically imported below.
import "maplibre-gl/dist/maplibre-gl.css";
import { applyWheelZoomRate, baseMapMotionOptions, baseRasterPaint, IMAGERY_PIN_MAXZOOM, RASTER_FADE_MS } from "@/render/mapBaseConfig";
import { FreshnessTracker, needsReconcile } from "@/render/freshness";
import {
  registerIcons, classifyAircraft, classifyVessel, velocityEndpoint, iconDataURL,
  AIRCRAFT_ICON, VESSEL_ICON, SITE_ICON, AIRCRAFT_CLASS_LABEL, VESSEL_CLASS_LABEL,
  POWER_FUEL_ICON, POWER_FUEL_COLOR, POWER_FUEL_LABEL, FIRE_CONFIDENCE_COLOR,
  EIA_FUEL_TO_CANON, EIA_FUEL_LABEL, quakeMagnitudeColor, volcanoAlertColor,
  camdUtilizationPct, camdUtilizationColor, nrcReactorStatusColor,
  classifyNukeTest, NUKE_CLASS_ICON, NUKE_CLASS_LABEL, NUKE_COUNTRY_COLOR,
  radiationBandColor, RADIATION_BANDS, RADIATION_CPM_COLOR, inesColor, NUKE_FACILITY_COLOR,
  PFAS_COUNT_BANDS, METHANE_MATCH_COLOR, METHANE_MATCH_LABEL, type MethaneMatchKind,
  COAL_CATEGORY_ICON, COAL_CATEGORY_LABEL, coalGradeColor, COAL_GRADE_COLOR, COAL_GRADE_UNKNOWN_COLOR,
  COAL_TERMINAL_TYPE_ICON, COAL_TERMINAL_TYPE_LABEL, coalTerminalStatusColor,
  IRON_ORE_STATUS_LABEL, ironOreStatusColor,
  IRON_STEEL_TECH_LABEL, ironSteelTechColor, summarizeFurnaceUnits,
  CHEMICAL_FEEDSTOCK_LABEL, chemicalFeedstockColor,
  LNG_SHIPYARD_COUNTRY_LABEL, lngShipyardCountryTier, LNG_SHIPYARD_COUNTRY_COLOR,
} from "@/lib/mapIcons";
import { decodePurpose, decodeType, testingAgency, yieldContext, blastRadiusKm, decodeSite, siteLocationNote, siteHostCountry, testedAtHome } from "@/lib/nukeCodes";
import { AIRPORT_COORDS, faaEventColor, faaEventLabel, faaCardStats, type FaaEventType } from "@/lib/faaAirports";
import { parseRestrictionHistory, historyHeadWords, historyRows, HISTORY_FOOT, RESTRICTION_HISTORY_URL, RESTRICTION_HISTORY_REFRESH_MS, type RestrictionHistoryView } from "@/lib/air/restrictionHistory";
import { parseFlightRestrictions, drawRestrictions, removeRestrictions, RESTRICTION_CLICK_LAYERS, restrictionCard, statusWords as flightRestrictionStatus, RESTRICTION_KIND_COLOR, RESTRICTION_KIND_LABEL, RESTRICTION_KIND_ORDER, FLIGHT_RESTRICTIONS_REFRESH_MS, type FlightRestriction, type FaaListView } from "@/lib/air/flightRestrictions";
import { BORDER_CROSSING_COORDS, borderDelayColor, borderDelayLabel, borderLaneLabel, type BorderCrossingCoord } from "@/lib/cbpBorderCrossings";
import FilingsView from "./filings";
import EarningsView from "./earnings";
import ShortVolView from "./shortvol";
import AttentionView from "./attention";
import CotView from "./cot";
import GraphView from "./graph";
import StreamsView from "./streams";
import QualityDashboardView from "./qualityDashboard";
import { fireSatelliteName, firesEmptyNote, firesSourceNote } from "@/lib/fireSource";
import SignalLadderView from "./signalLadder";
import ValidatedSignalsView from "./validatedSignals";
import PipelineHealthDashboardView from "./pipelineHealthDashboard";
import GridStressView from "./gridstress";
import MethaneHotspotsView from "./methaneHotspots";
import AtsSummaryView from "./atsSummary";
import FinraShortInterestView from "./finraShortInterest";
import MidasView from "./midas";
import CropConditionsView from "./cropConditions";
import DroughtMonitorView from "./droughtMonitor";
import FiresNearFacilitiesView from "./firesNearFacilities";
import AirQualityView from "./airQuality";
import PortImportsView from "./portImports";
import PlantsUnderAlertsView from "./plantsUnderAlerts";
import RailTrafficView from "./railTraffic";
import FacilityEventsView from "./facilityEvents";
import AppStoreRankingsView from "./appStoreRankings";
import GithubOrgActivityView from "./githubOrgActivity";
import VixTermStructureView from "./vixTermStructure";
import JodiOilStocksView from "./jodiOilStocks";
import UnComtradeView from "./unComtrade";
import DtccSwapsView from "./dtccSwaps";
import FmcsaOosView from "./fmcsaOutOfService";
import XbrlFundamentalsView from "./xbrlFundamentals";
import EuMacroView from "./euMacro";
import Institutional13FView from "./edgar13f";
import FredMacroView from "./fredMacro";
import NrcReactorStatusView from "./nrcReactorStatus";
import PlantOperationsView from "./plantOperations";
import GnssIntegritySignalView from "./gnssIntegritySignal";
import WikiAttentionSignalView from "./wikiAttentionSignal";
import EuPowerView from "./euPower";
import SecFtdView from "./secFtd";
import FleetUtilizationView from "./fleetUtilization";
import GridDemandView from "./gridDemand";
import GridGenerationView from "./gridGeneration";
import OccVolumeView from "./occVolume";
import TffView from "./tff";
import TreasuryAuctionsView from "./treasuryAuctions";
import TreasuryDtsView from "./treasuryDts";
import FdaEventsView from "./fdaEvents";
import ClinicalTrialsView from "./clinicalTrials";
import VehicleComplaintsView from "./vehicleComplaints";
import BankFailuresView from "./bankFailures";
import UsaspendingContractsView from "./usaspendingContracts";
import PortDwellView from "./portDwell";
// W6 ANALYST pane (console charter): lazy chunk — a closed pane loads no
// analyst code at all (zero-cost-when-off spirit) and never polls.
const AnalystPane = lazy(() => import("@/components/AnalystPane"));
import type { AnalystMapCommand } from "@/components/AnalystPane";
// W3 TIME SCRUBBER (console charter): lazy chunk, same zero-cost-when-off
// spirit — a closed panel loads no code and issues no requests.
const TimeScrubber = lazy(() => import("@/components/TimeScrubber"));
// OPEN REPLAY: cards and the search sheet open the Time Machine on a range (lib/replay/openReplay)
import { subscribeOpenReplay, openReplay } from "@/lib/replay/openReplay";
import { summarizeCardTrack, flightReplayAsk, type CardFlightSummary } from "@/lib/replay/flightReplay";
import { mmsiFlag } from "@/lib/mmsiFlag";
import { skyForRenderer } from "@/lib/globeAtmosphere";
import { classifyDevice, govInit, govStep, median, setOverloaded, isOverloaded, overloadFromState, isFragileGpu } from "@/lib/deviceTier";
import { MapScaleReadout } from "@/components/MapScaleReadout";
import {
  OCEAN_BASEMAP_SOURCE_ID, OCEAN_BASEMAP_LAYER_ID,
  oceanBasemapSource, oceanBasemapFallbackSource, oceanBasemapLayer,
} from "@/lib/oceanBasemap";
// ORBITAL program O2 (research/orbital_program.md): live satellites on the
// globe. GP elements are client-fetched from CelesTrak (the browser is NOT
// firewalled from CelesTrak the way Railway is — charter DATA-PATH SPLIT),
// SGP4 runs off-thread in a Web Worker, and the population draws as
// GPU-instanced points. REAL positions only — SGP4 near-earth + SDP4 deep space
// and are skipped + COUNTED, never fabricated.
import { SatLayer, tickAnchorFromEpoch, tickAnchorFromSimEpoch } from "@/lib/orbital/satLayer";
import { fetchGp, fetchSatcat, parseGp, parseSatcat, type GpRecord, type SatcatRecord } from "@/lib/orbital/tle";
import { idbGetCatalog, idbSetCatalog, catalogPlan, staleCatalogNote } from "@/lib/orbital/gpCache";
// ORBITAL O5-2b (human directive: the 3D rendering shows ON THE WORLD MAP,
// not a side viewer): the followed satellite resolves to a lit, tumbling
// class-representative form drawn at its live position on the globe.
import MapNavCluster from "@/components/MapNavCluster";
import { RailMenu } from "@/components/RailMenu";
import { SatModelLayer } from "@/lib/orbital/modelLayer";
import { ArcLayer } from "@/lib/orbital/arcLayer";
// FLIGHT TRACK 3D (design_handoff_flight_track_3d, human-approved,
// installed 2026-07-20) — REPLACES the ArcLayer arcs+walls track render:
// ground trace draped on terrain, THE CURTAIN (40m below-terrain drape,
// 34% alpha, double-sided, depth-test-no-write), altitude line on the
// teal→blue→violet ramp, and the selected-flight marker/drop-line/tag.
import { FlightTrackLayer, FT_MAX_FEATURES, TRACK_ESTIMATED_ALPHA, type TrackGeomInput } from "@/lib/air/flightTrackLayer";
import { holdGroundZ, resolveGroundDisplayZ } from "@/lib/air/groundDatum";
import {
  buildTrackSamples, trimToCurrentFlight, trimToCurrentFlightWithAirborne, sampleAt as trackSampleAt, headingAt as trackHeadingAt,
  CURTAIN_BELOW_TERRAIN_M, decimateForCap, distMeters, remapIndices, type TrackSample,
} from "@/lib/air/trackModel";
import FlightProfilePanel, { type FlightClock } from "@/components/FlightProfilePanel";
import { usePlannedRoute } from "@/components/PlannedRoute";
import { usePlanChanges } from "@/components/PlanChanges";
import { useAirportTraffic } from "@/components/AirportTraffic";
import { useRunwayStatus } from "@/components/RunwayStatus";
import { useFlightProcedures } from "@/components/FlightProcedures";
import { sampleOrbitArc, ARC_GAP } from "@/lib/orbital/orbitArc";
import { selectMiniSats, formsFromSatcat, MINI_MAX_CAM_KM } from "@/lib/orbital/miniSelect";
import type { FormKind } from "@/lib/orbital/model3d";
import { raanColor } from "@/lib/orbital/orbitArc";
import { groupMask, maskCount, applyGroupSentinel, applyFollowSolo, spreadIndices, SAT_GROUPS, collapseStationComplexes, isStationComplex } from "@/lib/orbital/satFind";
import { readSatAt } from "@/lib/orbital/satBuffer";
import { mercatorToSphere } from "@/lib/orbital/occlusion";
import { nightPolygon } from "@/lib/celestial/ephemeris";
import { SatFinder } from "@/components/SatFinder";
import { classFormNamed, formLabel } from "@/lib/orbital/model3d";
import { loadRealModel, realModelLabel } from "@/lib/orbital/realMesh";
import { AIRLINE_PRESETS, applyAirlineFilter } from "@/lib/air/airFilter";
// EARTH TWIN E4-1 (identity before models): SATCAT metadata + the curated
// operator→ticker map turn a clicked point into "small payload, CubeSat-class
// size, owned by X, launched Y" — formatting lives in lib/orbital/identity
// (pure, tested); resolveOperator stays conservative (null = honest unmapped).
import { satelliteIdentityLines, nameStemForOperator, buildNoradIndex } from "@/lib/orbital/identity";
// ORBITAL O5 slice 1 (human directive: click a satellite → it remains in
// focus): pure follow math + the focus-ring geometry live in lib/orbital/
// follow; this file owns the camera easing and the stop conditions.
import { followTarget } from "@/lib/orbital/follow";
// EARTH TWIN E3 (true-altitude aircraft): 3D heading-oriented silhouettes at
// real baro altitude take over from the 2D icons at AIR_3D_MIN_ZOOM.
import { AirLayer, buildAircraftInstances, pickNearestAircraft, pickNearestAircraftScreen, pickNearestAircraftScreenMercator, AIR_3D_MIN_ZOOM, shapeForCategory, climbRatio } from "@/lib/air/airLayer";
// DEAD-RECKONING GLIDE (2026-07-18 "planes stopped moving"): between-poll
// extrapolation along the BROADCAST track/speed, capped then frozen — the
// satellite SMOOTH SKY honesty model applied to the 15s aircraft poll.
import { MAX_AIR_GLIDE_SEC, AIR_GLIDE_2D_MIN_ZOOM, AIR_GLIDE_STEP_MS, glideDegPerSec, shouldGlidePerFrame } from "@/lib/air/airGlide";
import { createPlaneMotion, retargetPlaneMotion, stepPlaneMotion, planeMotionNote, selectedPlaneCadenceMs, feedRowAgeMs, feedRowFixTimeSec, motionFixFromRow, type PlaneMotion, type MotionFix } from "@/lib/air/planeMotion";
import { frameCore, PRIORITY } from "@/render/frameCore";
import { bump as bumpPerf } from "@/render/perfMetrics";
import { SOURCE_WRITE_METRIC } from "@/lib/sourceWrite";
import { createAircraftFeed, feedFixTimeSec, STALE_ALT_COLOR, STALE_BAND_COLORS } from "@/lib/air/globalFeed";
// SESSION BREADCRUMBS (2026-07-18 "the data is cut off"): while a plane's
// card is open, each live poll appends its REAL fix so the 3D trail +
// altitude curtain reach the plane's CURRENT position instead of ending at
// the last archived sample (1-5 min behind at cruise).
import { pushCrumb, mergeTrackWithCrumbs, type Crumb, type TrackPoint } from "@/lib/air/breadcrumbs";
import { typeInfo, countryFromIcao24, countryFromRegistration } from "@/lib/air/planeIdentity";
import {
  LUNAR_SITES, APOLLO_SITE_IDS, APOLLO_IMAGERY_NOTE, NON_APOLLO_IMAGERY_NOTE,
  LUNAR_SIDE_NOTE, LUNAR_COVERAGE_NOTE, lrocFeaturedUrl,
} from "@/lib/celestial/lunarMissions";
import { KIND_LABEL, OUTCOME_LABEL, siteGlyphDataURL, LEGEND_KINDS, countryColor } from "@/lib/celestial/lunarSymbols";
// the pref keeps its original storage key (vt.celestial.apolloSites) — renaming
// it would silently re-enable the layer for everyone who turned it off
import {
  getApolloSitesPref, setApolloSitesPref, subscribeApolloSitesPref,
} from "@/lib/celestial/apolloSites";
import { computeTzCrossings, type TzCrossing } from "@/lib/air/tzCrossings";
import { meteorSeverity, meteorIconSize, meteorStreak, compassPoint, meteorCoverageLinks, meteorCoverageVerdict, siteLocalTime, fmtBlastAlt, fmtEntrySpeed } from "@/lib/meteors";
import { startLayerKeeper, type KeeperMapLike } from "@/lib/layerKeeper";
import { PLAN_LAYER_ID } from "@/lib/air/planRouteController";
import { getWatchlist, watchPlane, unwatchPlane, isWatched, subscribeWatchlist } from "@/lib/air/watchlist";
import { startSelectedFastLane } from "@/lib/air/selectedFastLane";
import { intentStatusParts, type IntentViewWire } from "@/lib/air/intentStatus";
import { IntentStatusRow } from "@/components/IntentStatus";
import { cumulativeAlongM, currentDeviceTier, GROUND_TOL_M, lerpPoints, refineForGround, subdivisionCount, trackBudget } from "@/lib/air/terrainFollow";
import { aircraftFreshnessClause, decideWatchedOpen, fetchWatchedSources, fmtAgeShort, type WatchedRow } from "@/lib/air/watchedLookup";
import { SIGNAL_MARK, TRACKED_SIGNAL_REFRESH_MS, decidePlaneFind, fetchPlaneFind, findPendingNote, heardSentence, planeSignal, publishTrackedSignals, refreshTrackedSignals, subscribeTrackedSignals, trackedChipText, trackedSignalFor, type TrackedSignalRow } from "@/lib/air/planeFind";
import type { SatcatWorkerOutbound } from "@/lib/orbital/satcatWorker";
import type { GpWorkerOutbound } from "@/lib/orbital/gpWorker";
import { resolveOperator } from "@/lib/orbital/entityJoin";
import type { SatWorkerOutbound } from "@/lib/orbital/satWorker";
import { pickNearestSatellite, pickNearestSatelliteScreen, pickNearestSatelliteScreenMercator, pixelToleranceToMercUnits } from "@/lib/orbital/pick";
import {
  GRID_MASTER_IDS, allGridsOn, setAllGrids,
  isUsStateGridId, gridGroupState, countGridGroupOn, toggleGridGroup,
} from "@/lib/gridMaster";
import { lonLatToMercator } from "@/lib/orbital/satBuffer";
import { epochAgeDays, propagate } from "@/lib/orbital/propagate";
import { readTerrainExag, TERRAIN_EXAG_KEY, TERRAIN_EXAG_MIN, TERRAIN_EXAG_MAX, TERRAIN_EXAG_DEFAULT } from "@/lib/terrainExag";
import { bootMapView, CAMERA_SAMPLE_MS, layersToSave, MAP_VIEW_KEY, MapViewWriter, onPageLeave, readCamera, readMapView, reconcileLayers } from "@/lib/mapViewMemory";
import { apsidesKm, orbitalSpeedKmh, periodMinutes } from "@/lib/orbital/satDerived";
import { siteCoverageReport, coverageQueryAllowed } from "@/lib/orbital/siteQuery";
import { STARLINK_MIN_ELEV_DEG } from "@/lib/orbital/geometry";
// EARTH TWIN A1 (E0-2, research/earth_twin_program.md): camera-altitude LOD
// envelopes — the registry (layers.json v2 `lod` block) declares at which
// camera altitudes a layer exists; the LOD director math lives in @/lib/lod
// (pure, tested). orbital_sats is the first consumer: the population fades
// out near the ground and pauses its worker (zero cost), returning on zoom
// out — a render choice, always reversible, surfaced on-panel, never silent.
import { cameraAltitudeKmFromMap, zoomForCameraAltitudeKm, lodOpacity, metersPerPixel, type LodEnvelope } from "@/lib/lod";
// EARTH TWIN E2-1 ("drain the ocean" v1): the bathymetry depth palette — one
// source of truth shared by the map's color-relief ramp and the legend chips.
import { BATHYMETRY_STOPS, bathymetryColorRelief } from "@/lib/bathymetry";
// Celestial v2 B1 (2026-07-18): the map↔space seam's shared zoom math —
// statically importable (tiny, pure) while the space frame itself stays a
// lazy chunk; spaceFrame re-exports these same names for its tests.
import { ZOOM_BUTTON_DELTAY, wheelDeltaForFactor, SEAM_ENTRY_DELTAY } from "@/lib/celestial/zoomSeam";
import { bootBegin, mark as bbMark, bootComplete, shouldRunSafe, lastCrashReport, resetAll, heartbeat, closeCleanly, armBoot } from "@/lib/blackbox";
import { watchBootMarker } from "@/lib/bootWatch";
// Celestial v2 B2 (2026-07-18): user-controlled scale for the space view —
// pure mapping + persisted preference store (localStorage, the units.ts
// pattern), statically importable for the LAYERS-panel CELESTIAL section
// while the space frame stays a lazy chunk (same split as zoomSeam above).
// The layout may compress; the numbers never lie.
import {
  getCelestialScale, setCelestialScale, subscribeCelestialScale,
  sizeSliderToMult, multToSizeSlider, isTrueScale,
  SCALE_PRESET_TRUE, SCALE_PRESET_VISIBLE, SUN_SIZE_MULT_CAP,
} from "@/lib/celestial/scaleModel";
// Celestial v2 B3 (2026-07-18): ONE SIMULATION CLOCK for the whole
// celestial system — planet/moon positions, rotations, the terminator,
// moon phase and the SATELLITE PROPAGATION EPOCH all derive their instant
// from it. At 1× real time simNow() IS Date.now() bit-exactly (the store
// guarantees the identity), so every consumer below takes its pre-B3 code
// path there — zero behavior change until the user warps time. When
// simulated ≠ real, an always-visible amber chip says so (honesty
// machinery, the vt-time-axis-badge pattern).
import {
  SIM_RATES, getSimClock, setSimRate, resetSimClock, subscribeSimClock,
  simNow, simNowMs, isRealtime, simOffsetMs, simRateLabel, fmtSimOffset,
} from "@/lib/celestial/simClock";
// B3 orbit-ellipse paths preference (persisted; the frame samples/caches
// the polylines — this is just the toggle store, statically importable).
import { getOrbitPathsPref, setOrbitPathsPref, subscribeOrbitPathsPref } from "@/lib/celestial/orbitPath";
// SPACE VIEW VISUAL UPGRADE (2026-07-18): scene-toggle preference stores +
// the license credit strings (import-light — manifest/prefs only; textures
// and the render machinery live in the lazy space-frame chunk and load
// NOTHING until the frame mounts).
import {
  getMilkyWayPref, setMilkyWayPref, subscribeMilkyWayPref,
  getEclipticGridPref, setEclipticGridPref, subscribeEclipticGridPref,
  getLockHorizonPref, setLockHorizonPref, subscribeLockHorizonPref,
  getMotionTrailsPref, setMotionTrailsPref, subscribeMotionTrailsPref,
  getBodyLabelsPref, setBodyLabelsPref, subscribeBodyLabelsPref,
  // B6 realistic (sun-driven) lighting — the pref and the frame's
  // setRealisticLighting have existed since the B6 universal-lighting pass,
  // but no panel row ever drove them (2026-08-13 report: "this doesn't work
  // on the moon... it only works on the earth" — the user was toggling the
  // unrelated Earth-map `daynight` geojson layer). The pref already shades
  // EVERY body (moon patch, planets, rings); this import is the missing wire.
  getRealisticLightingPref, setRealisticLightingPref, subscribeRealisticLightingPref,
  SPACE_IMAGERY_CREDIT,
} from "@/lib/celestial/spaceAssets";
// Celestial v2 §6 long-task watchdog (2026-07-18): dev-only main-thread
// block logging — a recurrence of the v1.0.396 freeze surfaces in the
// console, never silently as Chrome's kill dialog. Prod-inert (?lt arms it).
import { startLongTaskWatchdog, longTaskWatchdogArmed } from "@/lib/longTasks";
// PERF session #2 (user-reported lag/freezes): pure, tested guards for the
// live-points tick pipeline — vector-build gating below visibility,
// count quantization so the render bail engages, redundant-refetch skip.
import { shouldBuildVectors, quantizeLiveCount, fetchFootprint, needsRefetch, liveWriteHoldMs, shouldWriteLivePoints, heldWriteIsDue, AIR_MAX_GROUND_SPEED_MPS, type FetchFootprint, type LiveWriteMark } from "@/lib/livePoints";
// EARTH TWIN E1: the global time axis — the Time Machine publishes, the
// dated GIBS layers subscribe (one scrubber moves the whole world).
import { getTimeAxis, subscribeTimeAxis, gibsDateForAxis, setTimeAxis, formatAxisInstant } from "@/lib/timeAxis";
// Reliability (BUG 1): single-shot layers (sites, powerplants, boundaries,
// orbital_sats) had no fetch timeout and no retry — one stalled/failed request
// left them spinning or dead until a manual toggle. runResilientLoad adds a hard
// timeout + auto-retry backoff so a transient blip self-heals.
import { runResilientLoad } from "@/lib/resilientLoad";
import { fetchLayerRegistry, VERSION_RECHECK_AWAY_MS } from "@/lib/layerRegistry";
import { LIVE_FETCH_TIMEOUT_MS, onTabResume, pollWhenVisible, timeoutSignal } from "@/lib/tabResume";
// when a live poll may ask again after a failure, a Retry-After or a partial answer
import { createPollBackoff, mayAskForNewView, mayPollNow, nextPollDelayMs, outcomeOfAnswer, partialProgressNote, PollHttpError, retryAfterInForce, retryAfterMs, sinceForView, type PollOutcome } from "@/lib/pollBackoff";
// worldview_globe.md Phase G2: shared NASA GIBS raster-layer factory. G2a
// (night lights) is the first consumer; G2b-h reuse this same helper.
import { gibsTileUrl, gibsDefaultDate, gibsStepDate, gibsIsLatestAvailable, gibsLatestScanTime, GIBS_NIGHTLIGHTS, GIBS_VEGETATION } from "@/lib/gibs";
import { useGibsDateClamp } from "@/lib/gibsLatest";
import { CAPTURE_SAMPLE_MS, captureKey, captureTitle, DAILY_TRUECOLOR_ATTRIB, DAILY_TRUECOLOR_MAXZOOM, dailyImageryLabel, dailyTrueColorTiles, drawnEsriZoom, ESRI_IMAGERY_TILES, esriIdentifyUrl, pickEsriCapture, SettleGate } from "@/lib/baseImagery";
import { attachImageryZoomLimit, imageryZoomStop } from "@/render/imageryZoomLimit";
import { attachMapPerfHud } from "@/render/mapPerfHud";
import { perfEnabledFromHost } from "@/render/perfHud";
// Reliability (BUG 4): six hand-rolled layers stacked click/hover listeners
// across toggle cycles. attachLayerInteractions binds them with named handlers
// and returns a detach() the effect cleanup calls — no more stacking.
import { attachLayerInteractions } from "@/lib/mapInteractions";
import { formatPortDetail } from "@/lib/portDetail";
import { addPipelineLayer, removePipelineLayer, pipelineDetail, pipelineStatusNote, PIPELINE_LAYER_ID, PIPELINE_TILES, PIPELINE_TILES_ARE_CONTRACT, pipeSubstanceLegendRows, pipeStatusLegendRows, type PipeProps } from "@/lib/pipelines";
import { addPlatformLayer, removePlatformLayer, platformDetail, platformStatusNote, PLATFORM_LAYER_ID, PLATFORM_KIND_ORDER, PLATFORM_KIND_ICON, PLATFORM_KIND_LABEL, PLATFORM_STATUS_ORDER, PLATFORM_STATUS_COLOR, PLATFORM_STATUS_ICON, PLATFORM_STATUS_LABEL, PLATFORM_NOT_SHOWN_NOTE, type PlatformProps } from "@/lib/offshorePlatforms";
import { addFaultLayer, faultDetail, faultStatusNote, FAULT_LAYER_ID, FAULT_ICON, FAULT_COLOR_OPEN, FAULT_COLOR_CLOSED, FAULT_LEGEND_OPEN, FAULT_LEGEND_CLOSED, FAULT_DETECTION_NOTE, type FaultDoc } from "@/lib/cableFaults";
import { addCableLayers, addCableApproxLayer, CABLE_APPROX_LAYER_ID, CABLE_APPROX_LABEL, removeCableLayers, cableDetail, cableStatusNote, CABLE_LAYER_IDS, CABLE_END_LAYER_ID, CABLE_END_ICON, CABLE_END_COLOR, CABLE_END_LABEL, CABLE_TYPE_ORDER, CABLE_TYPE_COLOR, CABLE_TYPE_LABEL, CABLE_COVERAGE_NOTE, type CableDoc, type CableProps } from "@/lib/submarineCables";
import { withDatasetAge } from "@/lib/datasetAge";
import { fmtKm, fmtMetersSmall, fmtMetersPerSec, fmtKmh, fmtCelsius, fmtMeters, getUnits, setUnits, subscribeUnits, splitUnit } from "@/lib/units";
import { applyPanelPos, applyPanelScale, clampScale, clearPanelPos, getPanelPrefs, legendNoteIsCut, nestedScrollConsumes, panelDragProps, savePanelPrefs, stepPanelScale } from "@/lib/panelLayout";
import { installDrapeOrderGuard } from "@/lib/drapeOrder";
import { tilePath } from "@/lib/tilePath";
import { installTerrainBakeKeeper, type TerrainBakeKeeper } from "@/lib/terrainBakeKeeper";
type BakeKeeperSeam = { __vtBakeKeeper?: TerrainBakeKeeper };
import {
  AERO_LAYER_ID, AERO_NOT_FOR_NAV, AERO_OPACITY_MIN, AERO_SOURCE_ID, AERO_UNDER_LAYER_ID, AERO_UNDER_SOURCE_ID, aeroBadge, aeroPaint,
  aeroSourceSpec, aeroUnderlayFor, aeroViewReducer, beforeIdAbove,
  mergeAeroMeta, readAeroViewPref, writeAeroViewPref, type AeroViewId,
} from "@/lib/aeroCharts";
import { groundElevationPeek, groundElevationSync, prefetchElevation } from "@/lib/elevation";
// EARTH TWIN E2 v2 wiring (research/earth_twin_program.md RESUME STATE
// 2026-07-16): GEBCO TID measured-vs-predicted seafloor confidence — the
// decode table, color expression, and legend all derive from the SAME
// datacore/gebco/tid_decode.json (one source of truth, see the module's
// own header for the render caveat on cross-group interpolation).
import { SEAFLOOR_V2_REGIONS, tidConfidenceColorRelief, tidConfidenceLegend, GEBCO_ATTRIBUTION, GEBCO_NOT_FOR_NAVIGATION } from "@/lib/seafloorV2";

// Satellite GP element cache (live-tracking stability). CelesTrak's `active`
// group is ~16k objects (~2.4 MB as CSV — see fetchGp) and CelesTrak
// RATE-LIMITS repeated pulls, so re-fetching on every Satellites toggle failed
// into a "retrying" loop. Elements change only ~every 2h, so cache them for the
// session and reuse on toggle — one fetch per page load, instant re-enable, no
// rate-limit. Module-scoped so it survives the effect's mount/unmount cycles
// (lost only on a full page reload).
let orbitalGpCache: { at: number; gp: GpRecord[] } | null = null;
const ORBITAL_GP_TTL_MS = 2 * 60 * 60_000; // 2h — CelesTrak's GP refresh cadence
// EARTH TWIN A1: fallback camera-altitude envelope for orbital_sats when the
// registry entry predates v2 (mid-deploy older registry). The registry's own
// `lod` block is the source of truth and overrides this.
const ORBITAL_LOD_FALLBACK = { camMinKm: 100, fadeBandKm: 150 };
// Celestial v2 B1 §1 ("existing layers fade by relevance ... rather than
// popping"): the live surface-traffic symbol layers still draw full-size
// point sprites at the globe's zoom floor, where a plane icon spans whole
// countries. Same LOD-envelope pattern as orbital_sats (lib/lod.ts), upper
// bound: fade starts ~40,000 km camera altitude (zoom ≈1 at 900px — every
// normal working zoom is untouched, incl. the z3.6 default) and completes
// by ~80,000 km (≈ the zoom-0 whole-globe view), so by the time the seam
// CSS-shrinks the map into space the sprites are already gone — no pop at
// any point on the way out. Registry `lod` blocks (layers.json v2) override
// per layer when present; a null camera altitude fails OPEN (lib/lod.ts).
const MARKER_LOD_FALLBACK = { camMaxKm: 80_000, fadeBandKm: 40_000 };
const MARKER_LOD_NOTE = "hidden at this camera altitude (LOD) — zoom in";
/** Continent-zoom (< 4.5) aircraft icon thinning: the fraction of planes the
 *  low-zoom symbol layer keeps (rank-filtered). Shared by the layer setup and
 *  the tracked-plane icon hide filter. */
const AIR_LOW_ZOOM_KEEP = 0.35;

/** layer-id → {styleLayers, base icon-opacity} for the fade-by-relevance pass. */
const MARKER_LOD_TARGETS: Record<string, { styleLayers: string[]; baseOpacity: number }> = {
  aircraft: { styleLayers: ["aircraft-sym", "aircraft-sym-lo"], baseOpacity: 0.95 },
  vessels: { styleLayers: ["vessels-sym"], baseOpacity: 0.95 },
  trains: { styleLayers: ["trains-icons"], baseOpacity: 1 },
};
// EARTH TWIN E4-1: SATCAT identity catalog — module cache mirroring
// orbitalGpCache (survives effect unmounts; one download per day at most —
// catalog metadata changes slowly and CelesTrak rate-limits). Fetched in the
// BACKGROUND when the satellites layer enables, never blocking the layer;
// a click before it lands gets an honest "still downloading" line.
// E4-2 (perf): the ~6 MB CSV parse measured ~300 ms main-thread block on
// desktop (~1 s mobile) — fetch+parse now run in a one-shot worker
// (satcatWorker.ts) and the lookup index builds in frame-sized chunks
// (buildNoradIndex); the direct fetch remains only as a degrade-safe
// fallback if Worker construction itself fails.
let satcatByNorad: Map<number, SatcatRecord> | null = null;
let satcatFetchedAt = 0;
let satcatState: "loading" | "ready" | "error" = "error";
let satcatInflight: Promise<void> | null = null;
const SATCAT_TTL_MS = 24 * 60 * 60_000;
// SYMBOLS NOT DOTS (human-directed 2026-07-15): shape code per catalogued
// object type — a dot now MEANS "not yet identified". Index-aligned to gp.
function shapeCodesFromSatcat(gp: GpRecord[], byNorad: Map<number, SatcatRecord>): Float32Array {
  const codes = new Float32Array(gp.length); // default 0 = dot
  for (let i = 0; i < gp.length; i++) {
    const t = byNorad.get(gp[i].noradId)?.objectType;
    codes[i] = t === "PAYLOAD" ? 1 : t === "ROCKET BODY" ? 2 : t === "DEBRIS" ? 3 : 0;
  }
  return codes;
}
// PERF (SCALE queue item 3): GP fetch+parse off the main thread — the 6.6MB
// res.json() + parseGp of ~16k records froze the map 150-500ms at satellite
// enable. Same worker shape as SATCAT below; the resilient-load's abort
// signal terminates the worker (timeout semantics preserved); Worker
// construction failure falls back to the main-thread path (degrade, never
// break).
// Honest stale-catalog banner (gpCache last-good fallback) — read by the
// orbital status publisher; null = catalog is fresh.
const orbitalStaleNoteRef = { current: null as string | null };
function fetchGpOffThread(group: string, signal?: AbortSignal): Promise<GpRecord[]> {
  return new Promise((resolve, reject) => {
    let worker: Worker;
    try {
      worker = new Worker(
        new URL("../lib/orbital/gpWorker.ts", import.meta.url),
        { type: "module" },
      );
    } catch {
      fetchGp(group, signal ? ((url: string) => fetch(url, { signal }) as any) : undefined).then(resolve, reject);
      return;
    }
    const done = (fn: () => void) => { try { worker.terminate(); } catch {} fn(); };
    const onAbort = () => done(() => reject(new DOMException("aborted", "AbortError")));
    signal?.addEventListener("abort", onAbort, { once: true });
    worker.onmessage = (ev: MessageEvent<GpWorkerOutbound>) => {
      signal?.removeEventListener("abort", onAbort);
      const m = ev.data;
      if (m.type === "rows") done(() => resolve(m.rows));
      else done(() => reject(new Error(m.message)));
    };
    worker.onerror = () => {
      signal?.removeEventListener("abort", onAbort);
      done(() => reject(new Error("GP worker failed")));
    };
    worker.postMessage({ type: "fetch", group });
  });
}

function fetchSatcatRowsOffThread(): Promise<SatcatRecord[]> {
  return new Promise((resolve, reject) => {
    let worker: Worker;
    try {
      worker = new Worker(
        new URL("../lib/orbital/satcatWorker.ts", import.meta.url),
        { type: "module" },
      );
    } catch (e) {
      // No Worker support / bundler edge: fall back to the main-thread path
      // (slower but functional — degrade, never break).
      fetchSatcat().then(resolve, reject);
      return;
    }
    const done = (fn: () => void) => { try { worker.terminate(); } catch {} fn(); };
    worker.onmessage = (ev: MessageEvent<SatcatWorkerOutbound>) => {
      const m = ev.data;
      if (m.type === "rows") done(() => resolve(m.rows));
      else done(() => reject(new Error(m.message)));
    };
    worker.onerror = () => done(() => reject(new Error("satcat worker failed")));
    worker.postMessage({ type: "fetch" });
  });
}
function ensureSatcat(): Promise<void> {
  if (satcatByNorad && Date.now() - satcatFetchedAt < SATCAT_TTL_MS) return Promise.resolve();
  if (satcatInflight) return satcatInflight;
  satcatState = "loading";
  satcatInflight = (async () => {
      // persistent-cache-first (same politeness policy as the GP catalog —
      // lib/orbital/gpCache.ts): a fresh cached SATCAT costs zero network.
      const persisted = await idbGetCatalog<SatcatRecord[]>("satcat");
      if (persisted && persisted.data.length && catalogPlan(Date.now(), persisted.at, SATCAT_TTL_MS) === "use-cached") {
        return persisted.data;
      }
      try {
        const rows = await fetchSatcatRowsOffThread();
        if (rows.length) void idbSetCatalog("satcat", rows);
        return rows;
      } catch (e) {
        try {
          const r = await fetch("/api/data/orbital/satcat");
          if (r.ok) {
            const rows = parseSatcat(await r.text());
            if (rows.length) { void idbSetCatalog("satcat", rows); return rows; }
          }
        } catch { /* fall through */ }
        if (persisted && persisted.data.length) return persisted.data; // last-good, aged, real
        throw e;
      }
    })()
    .then(async (rows) => {
      // An HTTP error page (CelesTrak 403/5xx) parses to [] — NEVER cache
      // that as "ready" or identity stays dead for the whole TTL (review
      // finding, session #1). Empty = failure; the old cache (if any) keeps
      // serving clicks.
      if (!rows.length) throw new Error("empty SATCAT response");
      satcatByNorad = await buildNoradIndex(rows); // chunked — never blocks a frame
      satcatFetchedAt = Date.now();
      satcatState = "ready";
    })
    .catch(() => { satcatState = satcatByNorad ? "ready" : "error"; }) // honest absent; stale-but-real cache still counts
    .finally(() => { satcatInflight = null; });
  return satcatInflight;
}
// Baked-in build version — compared against the registry's server_version
// to detect open-tab skew (old bundle + fresh registry = layer rows the
// bundle has no wiring for; the 2026-07-04 production toggle desync).
// Baked into index.html by the build, not into this chunk: importing it from
// package.json renamed the 2.1 MB entry chunk on every deploy
// (lib/clientVersion.ts).
import { CLIENT_VERSION, isVersionSkew } from "@/lib/clientVersion";

/**
 * /data — the data-intelligence map (v2).
 *
 * DESIGN.md-governed: full-viewport at every width, collapsible controls,
 * alive on first load, designed error/stale/partial-coverage states, theme
 * tokens only, PERFORMANCE BUDGET (WebGL symbol layers — no per-marker DOM;
 * smooth at 10k+ features; stale-with-timestamp beats spinner).
 * Verified by `npm run visual` (layout + perf checks) at 390/768/1440.
 *
 * SPINOUT-READY rules: overlay data flows only through /api/data/* (base
 * imagery tiles are the documented scoped exception). RAW vs SIGNAL labels.
 */

interface LayerMeta {
  id: string;
  name: string;
  kind: "raw" | "signal";
  status: "live" | "awaiting_key" | "planned" | "down";
  source: string;
  description: string;
  // registry-native panel placement + cost budget (GIP Part 4 UI SCALABILITY
  // item, BUILD ORDER 4 #2): optional so the visual-harness fixture (and any
  // older cached registry mid-deploy) keeps working via the LAYER_GROUP/
  // "light" fallbacks below — additive fields, no breaking migration.
  group?: string;
  costTier?: "light" | "moderate" | "heavy";
  // Phase 5 per-layer freshness chip (server/layerFreshness.ts): present
  // only for the layers this session could honestly join to one archived
  // stream's health — absent, never fabricated, for everything else
  // (static reference data, derived joins, unmapped layers).
  freshness?: {
    stream: string;
    health: "live" | "recent" | "stale" | "no-data";
    age_hours: number | null;
    health_note: string;
  };
  // FAA chart base views (server/aeroCharts.ts): present on the imagery row
  // only — per-chart edition/effective/expiry for the freshness badge.
  aeroCharts?: unknown;
}

type RuntimeStatus = "off" | "loading" | "active" | "error" | "awaiting_key";

/** One stat chip / details fact (satellite-UX design 2026-07-18 §1). */
interface DetailKV { label: string; value: string }
/** Card action button — always visible without scrolling (design 1a/1f/1g). */
interface DetailAction { label: string; primary?: boolean; run: () => void }

interface Detail {
  kind: "site" | "aircraft" | "vessel" | "powerplant" | "substation" | "transmission" | "train" | "fire" | "gauge" | "alert" | "satellite" | "coverage" | "quake" | "volcano" | "buoy" | "place" | "superfund" | "nuketest" | "waterviolator" | "pfas" | "radiation" | "nukeaccident" | "nukefacility" | "port" | "celestial" | "military_installation" | "methaneplume" | "camdplant" | "faaairport" | "flightrestriction" | "borderwait" | "coalminefeature" | "coalterminal" | "ironoremine" | "ironsteelplant" | "chemicalplant" | "lngshipyard" | "steelrawmaterials" | "spaceweather" | "nrcreactor" | "cancercounty" | "meteor" | "cable" | "platform" | "pipeline";
  title: string;
  subtitle: string;
  body: string;
  /** Compact vitals — ONE row of ≤4 chips always visible under the header
   *  (design 1a: ALT · SPEED · INCL · PERIOD). Values pre-formatted through
   *  lib/units.ts where a unit applies. Cards WITHOUT stats default their
   *  Details open (content still scrolls INSIDE the card, capped ~60vh). */
  stats?: DetailKV[];
  /** Structured key/value grid at the top of the Details expander
   *  (design 1b: apogee/perigee/RAAN/… for satellites). */
  facts?: DetailKV[];
  /** Small mono source tag right of the action row (SGP4 / ADS-B / EIA…). */
  sourceTag?: string;
  /** Action buttons (Inspect etc.) rendered in the always-visible row. */
  actions?: DetailAction[];
  /** Optional external source link shown in the card footer (e.g. the
   *  military-installations source_url — its citable provenance). */
  sourceUrl?: string;
  trailId?: string;      // archive id for the trail (aircraft icao24 / mmsi)
  trailKind?: "aircraft" | "vessels" | "trains";
  trailNote?: string;
  /** "Replay this flight" (2026-12-08): the flight the card's own track read
   *  returned (lib/replay/flightReplay), for the aircraft id it was read for */
  trailFlight?: CardFlightSummary & { id: string };
  /** Epoch seconds of the newest archived position — drives the freshness
   *  chip so trail gaps (coverage/sampling) are distinguishable from a
   *  stale feed ([REPAIR 2026-07-05]: trails were a static snapshot). */
  trailLastT?: number;
  /** ARCHIVE aircraft card (watched plane with no fresh fix): the subtitle's
   *  freshness clause is DERIVED at render from max(trailLastT, this seed) —
   *  "broadcasting now" / "last seen 7m ago" — never a click-time constant
   *  (2026-09-30: it kept saying "not currently broadcasting" while live
   *  values filled the card). Epoch seconds; 0 = never seen. */
  freshSeedSec?: number;
  /** FAA-registry identity line (entity spine, exact Mode S hex match) —
   *  arrives async after the card opens; absent for non-US hexes. */
  owner?: string;
  /** DATACORE MAXIMUS Phase 3b: latest cloud-free Sentinel-2 chip for a
   *  strategic site (RAW overlay — a photo, not a signal; no ladder gate).
   *  Arrives inline with the /api/data/sites response (server/siteImagery.ts),
   *  never fabricated — a site scripts/cdse_site_chips.py hasn't pulled yet
   *  simply has no `imagery` on its record. */
  imagery?: {
    file: string; scene: string; date: string; cloud_pct: number | null;
    attribution: string;
  };
  /** Everything Graph R1: 7-day cross-stream events + own-archive traffic
   *  density near a strategic site — arrives async after the card opens. */
  timeline?: {
    events: Array<{ t: string; kind: string; label: string; severity?: string | null; value?: number | null }>;
    density: Record<string, { a: number; v: number }>;
  };
  /** External profile/photo pages — LINK OUT only, never embedded
   *  (third-party photo copyright). */
  links?: { label: string; href: string }[];
  /** ENTITY DOSSIER v2 (ANALYST CONSOLE W5) match key — NOT trailId/title
   *  (those are reused by other async enrichments above); a fresh key per
   *  click means a rapid re-click can never let a stale dossier response
   *  land on the wrong card. */
  dossierKey?: string;
  dossier?: DossierPayload;
  /** The (entityId, lat, lon) fetchDossier was last called with for this
   *  card — stashed so the radius toggle can re-fetch the SAME anchor at
   *  a new radius_km without every one of fetchDossier's ~14 call sites
   *  needing to thread a mutable radius through their own click handlers. */
  dossierAnchor?: { entityId: string | null; lat: number; lon: number };
}

/** Mirrors server/dossier.ts's DossierResult (loosely typed — this is a
 *  display payload, not a contract either side needs to enforce). */
interface DossierPayload {
  identity: { id: string; type: string; label: string; attrs: Record<string, any> } | null;
  graph: {
    nodes: Array<{ id: string; type: string; label: string; attrs: Record<string, any> }>;
    edges: Array<{ type: string; from: string; to: string; confidence: string; attrs: Record<string, any> }>;
  } | null;
  contracts: Array<{ r: string | null; tkr: string | null; amt: number; ag: string | null; rt: string }>;
  contracts_capped: boolean;
  nearest_sites: Array<{ id: string; name: string; category: string; km: number }>;
  hazards: {
    radius_km: number;
    superfund: DossierHazardSection;
    water_violators: DossierHazardSection;
    pfas: DossierHazardSection;
    quakes: DossierHazardSection;
    nuclear_tests: DossierHazardSection;
    flood_zone: DossierFloodZone;
    cancer_county: DossierCancerCounty;
  } | null;
}

/** Mirrors server/dossier.ts's HazardSection. */
interface DossierHazardSection {
  total_within: number;
  capped: boolean;
  ready: boolean;
  hits: Array<{ id: string; label: string; km: number; detail: Record<string, any> }>;
}

/** Mirrors server/femaFlood.ts's FloodZoneResult — a point-in-polygon
 *  lookup AT the anchor, not a radius list (see DossierHazardSection
 *  above for the "N nearby" shape this is deliberately NOT). */
interface DossierFloodZone {
  zone: string | null;
  subtype: string | null;
  sfha: boolean | null;
  base_flood_elevation_ft: number | null;
  meaning: string | null;
  source_citation: string | null;
  ready: boolean;
}

/** Mirrors server/cdcCancer.ts's CountyLookupResult — "which county is
 *  this point IN, and what does NCI's published data say about that whole
 *  county" — a point-in-county lookup at the anchor, same shape family as
 *  DossierFloodZone above. rate is null either when the county genuinely
 *  has no NCI record (suppressed, or outside NCI's coverage e.g. Puerto
 *  Rico) or when the lookup hasn't resolved — `ready` disambiguates. */
interface DossierCancerCounty {
  fips: string | null;
  county_name: string | null;
  state_code: string | null;
  rate: {
    incidence_rate: number | null;
    incidence_trend: string | null;
    incidence_suppressed: boolean;
    mortality_rate: number | null;
    mortality_trend: string | null;
    mortality_suppressed: boolean;
  } | null;
  ready: boolean;
}

/** Law V: the weather chain's own freshness clock. Module-level so it
 *  survives effect re-runs — an age that resets whenever React re-runs the
 *  effect is not an age, it is a render counter. */
const wxFreshness = new FreshnessTracker("weather");

// a missing tile is a 404, never Esri's "Map data not yet available" (lib/baseImagery)
const IMAGERY_TILES = ESRI_IMAGERY_TILES;
const IMAGERY_ATTRIB = "© Esri, Maxar, Earthstar Geographics";

// ── W1 GLOBE MODE (ANALYST CONSOLE charter, 2026-07-07) ──
// MapLibre v5 native globe projection is the default view; the library
// itself interpolates globe→mercator as you zoom in, so close-in work is
// unaffected. The choice is a lasting preference (localStorage, unlike the
// per-session fullscreen flag). Read by both the map bootstrap (initial
// style) and the toggle state so the two can never disagree.
// WebGL creation failure / Chrome context-loss block (2026-07-22): shown
// instead of the raw maplibre error JSON when the browser can't (or won't)
// give the page a WebGL context — the actionable path is a full reload
// and/or enabling hardware acceleration.
/** GL-LOSS DIAGNOSTICS (2026-07-28). Context loss has now been "fixed" three
 *  times on this subsystem (v1.0.467 terrain x animation overload, v1.0.475 the
 *  exag=3.0 cascade, and a live report at the Moon on v1.0.536) and each fix was
 *  reasoned from a mechanism nobody could observe at the moment of failure — the
 *  sandbox runs SwiftShader, so a real-GPU loss cannot be reproduced here at all.
 *  RECURRENCE ESCALATES says stop patching and root-cause; a root cause needs
 *  evidence, and evidence needs to survive the crash. This records what was
 *  actually resident when the context died: where the camera was, whether the
 *  DEM/drape was still live, how many canvases and of what size, and the heap.
 *  Kept to cheap, already-computed values wrapped individually in try/catch so
 *  the recorder can never itself throw inside a crash handler. */
// ── BOOT RECORDER (2026-07-30) ────────────────────────────────────────────────
// Runs at module scope so it is armed before any map or GL work begins. See
// lib/blackbox.ts for why this is inverted (observe whether the PREVIOUS boot
// got healthy, rather than trying to observe a crash that runs no code).
const BOOT_STARTED_AT = Date.now();
const BOOT_STORE: import("@/lib/blackbox").Storage = (() => {
  try {
    const ls = window.localStorage;
    ls.getItem("vt-probe");
    return ls;
  } catch {
    const m = new Map<string, string>();   // private mode / storage blocked
    return { getItem: (k) => m.get(k) ?? null, setItem: (k, v) => void m.set(k, v), removeItem: (k) => void m.delete(k) };
  }
})();
const BOOT_QS = (() => { try { return new URLSearchParams(window.location.search); } catch { return new URLSearchParams(); } })();
if (BOOT_QS.get("reset") === "1") {
  // escape hatch: /app?reset=1#/data wipes persisted view state
  resetAll(BOOT_STORE, ["vt-map-globe", "vt-terrain-exag", "vt-map-preset", "vt-map-fs", "vt-field-opacity", MAP_VIEW_KEY]);
}
const BOOT_REPORT = bootBegin(BOOT_STORE, BOOT_STARTED_AT,
  `${BOOT_STARTED_AT.toString(36)}-${Math.random().toString(36).slice(2, 7)}`);
/** Reduced configuration: the previous boot died before becoming healthy, so the
 *  persisted configuration is not trusted this time. ?safe=1 forces it. */
const BOOT_SAFE = shouldRunSafe(BOOT_REPORT) || BOOT_QS.get("safe") === "1" || BOOT_QS.get("reset") === "1";
let BOOT_LAST_STEP = "module-eval";
function bmark(step: string, extra: Record<string, unknown> = {}): void {
  BOOT_LAST_STEP = step;
  bbMark(BOOT_STORE, BOOT_STARTED_AT, Date.now(), step, extra);
}
bmark("module-eval", { safe: BOOT_SAFE, prevCrashed: BOOT_REPORT.prevCrashed, streak: BOOT_REPORT.consecutive });
if (BOOT_REPORT.prevCrashed || BOOT_REPORT.prevEndedAbruptly) {
  // SILENT capture (human directive 2026-08-08: no startup popup). The full
  // report — formerly behind the popup's copy button — goes to the console
  // AND localStorage so it stays one paste away when someone asks for it;
  // recovery behavior (safe mode) is unchanged, just quiet.
  const payload = JSON.stringify({
    report: lastCrashReport(BOOT_STORE),
    boot: {
      prevCrashed: BOOT_REPORT.prevCrashed,
      prevEndedAbruptly: BOOT_REPORT.prevEndedAbruptly,
      prevAliveMs: BOOT_REPORT.prevAliveMs,
      prevSurvivedMs: BOOT_REPORT.prevSurvivedMs,
      prevTrail: BOOT_REPORT.prevTrail,
    },
    glLosses: (() => { try { return JSON.parse(window.localStorage.getItem("vt-gl-loss-log") ?? "[]"); } catch { return []; } })(), // = GL_LOSS_LOG_KEY (declared below — TDZ)
    safeMode: BOOT_SAFE, streak: BOOT_REPORT.consecutive, ua: navigator.userAgent,
  }, null, 1);
  try { window.localStorage.setItem("vt-last-crash-payload", payload); } catch { /* console below */ }
  // eslint-disable-next-line no-console
  console.error("[VT CRASH REPORT]", payload);
}

// WHO DISARMS THE MARKER (2026-11-19). This module is evaluated on EVERY page
// of the site (App → pages/home → here), so bootBegin above arms the marker on
// the landing page, on pricing and on the AI Engine page too — but until this
// date only the mounted map disarmed it. A visit that never opened the map left
// it armed, and the next visit started the map in reduced mode, told that "the
// last visit ended during startup" (measured on production for all three
// pages). The marker is a statement about a MAP start:
//  · the page — whatever it shows — is watched by lib/bootWatch.ts: a graceful
//    leave is not a crash, and a page that is hidden, or has lived the whole
//    start-up window, with no map mounted stands down;
//  · the map arms the marker again when it mounts (BOOT HEALTH effect in
//    DataMapPage) and leaves nothing behind when it unmounts.
/** Wall-clock start-up window: a map start that survives it is healthy; a page
 *  that survives it with no map mounted stands down. */
const BOOT_HEALTHY_MS = 20_000;
let BOOT_MAP_MOUNTED = false;
if (typeof window !== "undefined" && typeof document !== "undefined") {
  watchBootMarker({ store: BOOT_STORE, mapMounted: () => BOOT_MAP_MOUNTED, windowMs: BOOT_HEALTHY_MS, win: window, doc: document });
}

const GL_LOSS_LOG_KEY = "vt-gl-loss-log";

/** GPU identity, read ONCE at boot from a throwaway context. It cannot be read
 *  during a loss (the context is gone, and creating one mid-crash risks making
 *  things worse), yet it is the field that decides between "integrated GPU out
 *  of its share" and "driver reset" — so it is captured up front and cached. */
let gpuInfo: string | null = null;
/** Read the GPU identity EAGERLY at module load (not just at crash time): a
 *  dead GPU process reports "no-webgl" and the identity is lost forever —
 *  losses #4/#6 in the 2026-07-31 field reports carry no GPU name for exactly
 *  this reason. One throwaway context at boot, immediately released. */
let INTEGRATED_GPU = false;
function readGpuInfo(): string | null {
  if (gpuInfo !== null) return gpuInfo;
  try {
    const c = document.createElement("canvas");
    const gl = (c.getContext("webgl2") || c.getContext("webgl")) as WebGLRenderingContext | null;
    if (!gl) return (gpuInfo = "no-webgl");
    const dbg = gl.getExtension("WEBGL_debug_renderer_info");
    gpuInfo = dbg
      ? `${gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL)} | ${gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)}`
      : `${gl.getParameter(gl.VENDOR)} | ${gl.getParameter(gl.RENDERER)}`;
    try { gl.getExtension("WEBGL_lose_context")?.loseContext(); } catch {}   // free it immediately
  } catch { gpuInfo = "unavailable"; }
  return gpuInfo;
}
try {
  // Classification + the 2026-08-05 no-webgl fail-safe live in
  // deviceTier.isFragileGpu (ratchet-tested there): an affirmative
  // dead-GPU boot probe means the machine is IN the fragile state the
  // shared-memory mitigations exist for — it must get them, not silently
  // lose them (the 2026-08-05 field payload's Iris Xe machine booted
  // exactly that way, and the tile-cache mitigation stayed off).
  INTEGRATED_GPU = isFragileGpu(readGpuInfo() ?? "");
} catch { /* stays false */ }

/** Rolling frame-interval recorder. THE decisive field for this investigation:
 *  Windows resets the GPU (TDR) when a single draw exceeds ~2s, which kills every
 *  context on the page. That failure mode is about ONE LONG FRAME, not memory —
 *  and the evidence so far (terrain off, 238MB heap of a 4396MB limit, 16GiB
 *  machine) has refuted every memory explanation. If the last frames before a
 *  loss are hundreds of ms or worse, it is a stall/TDR; if they are ~16ms right
 *  up to the loss, the cause is elsewhere and this rules TDR out. Either way the
 *  next occurrence answers the question instead of raising it. */
const frameLog: number[] = [];
let frameLast = 0, frameRaf = 0;
function startFrameRecorder(): void {
  if (frameRaf) return;
  const tick = (t: number) => {
    if (frameLast) { frameLog.push(Math.round(t - frameLast)); if (frameLog.length > 240) frameLog.shift(); }
    frameLast = t;
    frameRaf = requestAnimationFrame(tick);
  };
  frameRaf = requestAnimationFrame(tick);
}
function stopFrameRecorder(): void {
  if (frameRaf) { cancelAnimationFrame(frameRaf); frameRaf = 0; }
  frameLast = 0;
}
function frameStats(): Record<string, unknown> {
  const recent = frameLog.slice(-90);
  if (!recent.length) return { frames: 0 };
  const sorted = [...recent].sort((a, b) => a - b);
  return {
    frames: recent.length,
    medianMs: sorted[sorted.length >> 1],
    p95Ms: sorted[Math.floor(sorted.length * 0.95)],
    maxMs: sorted[sorted.length - 1],
    last8Ms: frameLog.slice(-8),          // the run-up to the loss, verbatim
    over250ms: recent.filter((d) => d > 250).length,
    over1000ms: recent.filter((d) => d > 1000).length,
  };
}

export function captureGlSnapshot(reason: string, extra: Record<string, unknown> = {}): Record<string, unknown> {
  const g = <T,>(fn: () => T): T | null => { try { return fn(); } catch { return null; } };
  const snap: Record<string, unknown> = {
    reason,
    at: new Date().toISOString(),
    sinceLoadMs: Math.round(g(() => performance.now()) ?? 0),
    ...extra,
    gpu: g(() => readGpuInfo()),
    integrated: g(() => INTEGRATED_GPU),
    tileCacheLevels: g(() => (INTEGRATED_GPU ? 5 : 8)),
    // how long the IN-FLIGHT frame had been running when the context died.
    // last8Ms only holds COMPLETED frames — a device hang's fatal frame never
    // completes, so it is invisible there (loss #6: last completed 953ms, then
    // death). This field is the direct test of the device-hang hypothesis.
    fatalFrameMs: g(() => (frameLast ? Math.round(performance.now() - frameLast) : null)),
    frames: g(() => frameStats()),
    // how many live WebGL contexts share this page's GPU budget
    glContexts: g(() => [...document.querySelectorAll("canvas")]
      .filter((c) => {
        try { return !!((c as HTMLCanvasElement).getContext("webgl2", { failIfMajorPerformanceCaveat: false })
          || (c as HTMLCanvasElement).getContext("webgl")); } catch { return false; }
      }).length),
    lossOrdinal: g(() => {
      try { return (JSON.parse(window.localStorage.getItem(GL_LOSS_LOG_KEY) ?? "[]") as unknown[]).length + 1; }
      catch { return null; }
    }),
    dpr: g(() => window.devicePixelRatio),
    viewport: g(() => `${window.innerWidth}x${window.innerHeight}`),
    // every canvas and its BACKING-STORE size — the real GPU/tile-memory bill,
    // and the one number that distinguishes "too many surfaces" from "one huge one"
    canvases: g(() => [...document.querySelectorAll("canvas")]
      .map((c) => `${(c as HTMLCanvasElement).width}x${(c as HTMLCanvasElement).height}`)),
    heapMB: g(() => Math.round(((performance as any).memory?.usedJSHeapSize ?? 0) / 1e6)) || null,
    heapLimitMB: g(() => Math.round(((performance as any).memory?.jsHeapSizeLimit ?? 0) / 1e6)) || null,
    deviceMemoryGiB: g(() => (navigator as any).deviceMemory ?? null),
    cores: g(() => navigator.hardwareConcurrency ?? null),
    ua: g(() => navigator.userAgent),
  };
  try {
    const prev = JSON.parse(window.localStorage.getItem(GL_LOSS_LOG_KEY) ?? "[]") as unknown[];
    window.localStorage.setItem(GL_LOSS_LOG_KEY, JSON.stringify([...prev, snap].slice(-5)));
  } catch { /* storage full or blocked — the console copy below still stands */ }
  // eslint-disable-next-line no-console
  console.error("[VT GL-LOSS]", JSON.stringify(snap));
  return snap;
}

const WEBGL_BLOCKED_MSG =
  "The browser blocked 3D graphics for this page (usually after a graphics driver hiccup, or because hardware acceleration is off). Reload the page to recover; if it keeps happening, enable hardware acceleration in your browser settings (chrome://settings → System) and check chrome://gpu.";
const GLOBE_PREF_KEY = "vt-map-globe";
const readGlobePref = (): boolean => {
  try {
    const v = window.localStorage.getItem(GLOBE_PREF_KEY);
    if (v === "1") return true;
    if (v === "0") return false;
  } catch {}
  return true; // charter default: the cinematic globe
};

// Harness kill switch (v2.4 ZERO-COST-WHEN-OFF assertion): with
// vt-layers-all-off set, only the base imagery mounts — the harness then
// asserts NO layer-data API calls fire and measures interactive time.
const HIST_MIN_YEAR = 1900;
const HIST_MAX_YEAR = 2026;
// LOCATION DOSSIER radius toggle (research/location_context_engine.md's
// "radius_km client toggle still not built" gap, filed across the
// 2026-07-12/13/15 entries) — mirrors server/dossier.ts's own
// HAZARD_RADIUS_KM_DEFAULT (50) and HAZARD_RADIUS_KM_MAX (200); presets
// only, no free-form input, since the server clamps to [1, 200] anyway.
// Trip-quality chip prefixes (server classifier: aircraftTrips.ts QC-1).
// [repair 2026-08-11] the chip rendered a bare "⚠" for everything the
// classifier did not call "complete", so a 26-minute cruise-altitude
// coverage pass looked like a broken 26-minute FLIGHT (human: "so many logs
// but they dont follow the rules a flight"). The classifier was right all
// along — this says what it decided, in words. "complete" gets no prefix.
const TRIP_QUALITY_LABEL: Record<string, string> = {
  taxi_only: "TAXI ONLY · ",
  partial_start: "PARTIAL (joined mid-air) · ",
  partial_both: "PASS-THROUGH (no takeoff/landing seen) · ",
  signal_lost_airborne: "SIGNAL LOST AIRBORNE · ",
};

const HAZARD_RADIUS_PRESETS_KM = [10, 25, 50, 100, 200];
const HAZARD_RADIUS_KM_DEFAULT = 50;
const ALL_OFF = typeof window !== "undefined" && window.sessionStorage?.getItem("vt-layers-all-off") === "1";
// The opening layer set (brief A1, 2026-12-05): the layers this browser had on
// last time, else the first-visit defaults (aircraft, ships, satellite imagery,
// borders) — lib/mapViewMemory.ts. Under ALL_OFF only the imagery mounts and
// nothing is restored or saved. Was a fixed 14-layer DEFAULT_ON on every visit.

// Layer panel v2 (2026-07-04): with 7+ layers the flat list stopped scaling —
// collapsible groups keep the panel scannable as layers keep arriving.
// ORDER IS THE PANEL'S ORDER (GridVision Workstream C item 2, 2026-12-06): the
// layer groups come first, starting with Live tracking and Base; the page
// launchers follow in one collapsed "Dashboards & data" group at the bottom.
const PANEL_GROUPS = [
  { id: "live", label: "Live tracking" },
  { id: "base", label: "Base" },
  { id: "facilities", label: "Facilities" },
  { id: "hazards", label: "Hazards & environment" },
  { id: "grid", label: "Power grid — US (by state)" },
  { id: "grid_ca", label: "Power grid — Canada (by province)" },
  { id: "grid_sa", label: "Power grid — South America (by country)" },
  { id: "grid_eu", label: "Power grid — Europe (by country)" },
  { id: "grid_as", label: "Power grid — Asia (by country)" },
  { id: "environmental", label: "Environmental" },
  { id: "filings", label: "Filings & flows" },
  { id: "graph", label: "Everything Graph" },
  { id: "signals", label: "Signals — coming soon" },
] as const;
// SMAP L4 root-zone soil moisture lands ~6 days behind real time; default the
// scrubber a conservative 7 days back so it never opens on a guaranteed-blank
// tile (verified live 2026-07-08: 07-01 and 07-02 both carry data, 07-07 does
// not). Passed to gibsDefaultDate/gibsIsLatestAvailable as latencyDays.
const SOIL_LATENCY_DAYS = 7;
const LAYER_GROUP: Record<string, string> = {
  imagery: "base", terrain: "base", seafloor: "base", seafloor_confidence: "base", daynight: "base", weather: "base",
  weather_temp: "base", weather_wind: "base", boundaries: "base", boundaries_admin1: "base", places: "base",
  // [REPAIR 2026-08-12] timezones shipped #774 with wiring + registry entry
  // but no LAYER_GROUP entry — the R15 defect exactly (permanent "reload to
  // enable", dead toggle; found when the human asked where the toggle was).
  // The layersWiring ratchet catches this but CI never runs test:node —
  // proposal filed in wishlist.md (workflows are frozen).
  timezones: "base",
  celestial_paths: "base",
  aircraft: "live", vessels: "live", trains: "live", flight_restrictions: "live",
  sites: "facilities", powerplants: "facilities", nukefacilities: "facilities", military_installations: "facilities",
  plant_operations: "facilities", nrc_reactor_status: "facilities", faa_airports: "facilities", border_waits: "facilities",
  coal_terminals: "facilities",
  iron_ore_mines: "facilities",
  iron_steel_plants: "facilities",
  chemicals: "facilities",
  lng_shipyards: "facilities",
  steel_raw_materials: "facilities",
  coal_mine_features: "environmental",
  superfund: "hazards", nucleartests: "hazards", quakehistory: "hazards", waterviolators: "hazards",
  radiation: "hazards", nukeaccidents: "hazards", floodzones: "hazards", pfas: "hazards", cancerrates: "hazards",
  fires: "environmental", surfacewater: "environmental", forest: "environmental",
  nightlights: "environmental",
  methane_plumes: "environmental",
  aerosol: "environmental",
  vegetation: "environmental",
  soilmoisture: "environmental",
  no2: "environmental",
  so2: "environmental",
  firetemp: "environmental",
  floods: "environmental",
  rivergauges: "environmental",
  alerts: "environmental",
  spaceweather: "environmental", meteors: "environmental",
  earthquakes: "environmental",
  volcanoes: "environmental",
  buoys: "environmental",
  biomass: "environmental",
  insider: "filings", earnings: "filings", shortvol: "filings", attention: "filings", cot: "filings", shadowstats: "filings", portdwell: "filings",
  ats_summary: "filings", midas: "filings", secftd: "filings", tff: "filings", treasury_auctions: "filings", treasury_dts: "filings", fda_events: "filings", clinical_trials: "filings", vehicle_complaints: "filings", bank_failures: "filings", fleet_utilization: "filings", occ_volume: "filings", contracts: "filings",
  graph: "graph",
  grid_demand: "facilities",
  grid_generation: "facilities",
  powergrid: "facilities",
  powergrid_hifld: "facilities", powergrid_hifld_sub: "facilities", powergrid_hifld_plants: "facilities",
  submarine_cables: "facilities",
  pipelines: "facilities",
  offshore_platforms: "facilities",
  powergrid_al: "grid", powergrid_ak: "grid", powergrid_az: "grid", powergrid_ar: "grid", powergrid_ca: "grid", powergrid_co: "grid",
  powergrid_ct: "grid", powergrid_de: "grid", powergrid_dc: "grid", powergrid_fl: "grid", powergrid_ga: "grid", powergrid_hi: "grid",
  powergrid_id: "grid", powergrid_il: "grid", powergrid_in: "grid", powergrid_ia: "grid", powergrid_ks: "grid", powergrid_ky: "grid",
  powergrid_la: "grid", powergrid_me: "grid", powergrid_md: "grid", powergrid_ma: "grid", powergrid_mi: "grid", powergrid_mn: "grid",
  powergrid_ms: "grid", powergrid_mo: "grid", powergrid_mt: "grid", powergrid_ne: "grid", powergrid_nv: "grid", powergrid_nh: "grid",
  powergrid_nj: "grid", powergrid_nm: "grid", powergrid_ny: "grid", powergrid_nc: "grid", powergrid_nd: "grid", powergrid_oh: "grid",
  powergrid_ok: "grid", powergrid_or: "grid", powergrid_pa: "grid", powergrid_ri: "grid", powergrid_sc: "grid", powergrid_sd: "grid",
  powergrid_tn: "grid", powergrid_tx: "grid", powergrid_ut: "grid", powergrid_vt: "grid", powergrid_va: "grid", powergrid_wa: "grid",
  powergrid_wv: "grid", powergrid_wi: "grid", powergrid_wy: "grid",
  powergrid_canada: "facilities",
  powergrid_ca_ab: "grid_ca", powergrid_ca_bc: "grid_ca", powergrid_ca_mb: "grid_ca",
  powergrid_ca_nb: "grid_ca", powergrid_ca_nl: "grid_ca", powergrid_ca_nt: "grid_ca",
  powergrid_ca_ns: "grid_ca", powergrid_ca_nu: "grid_ca", powergrid_ca_on: "grid_ca",
  powergrid_ca_pe: "grid_ca", powergrid_ca_qc: "grid_ca", powergrid_ca_sk: "grid_ca",
  powergrid_ca_yt: "grid_ca",
  powergrid_southamerica: "facilities",
  powergrid_europe: "facilities",
  powergrid_asia: "facilities",
  powergrid_as_af: "grid_as", powergrid_as_am: "grid_as", powergrid_as_az: "grid_as",
  powergrid_as_bd: "grid_as", powergrid_as_bt: "grid_as", powergrid_as_kh: "grid_as",
  powergrid_as_cn: "grid_as", powergrid_as_gcc: "grid_as", powergrid_as_in: "grid_as",
  powergrid_as_id: "grid_as", powergrid_as_ir: "grid_as", powergrid_as_iq: "grid_as",
  powergrid_as_il: "grid_as", powergrid_as_jp: "grid_as", powergrid_as_jo: "grid_as",
  powergrid_as_kz: "grid_as", powergrid_as_kg: "grid_as", powergrid_as_la: "grid_as",
  powergrid_as_lb: "grid_as", powergrid_as_my: "grid_as", powergrid_as_mv: "grid_as",
  powergrid_as_mn: "grid_as", powergrid_as_mm: "grid_as", powergrid_as_np: "grid_as",
  powergrid_as_kp: "grid_as", powergrid_as_pk: "grid_as", powergrid_as_ph: "grid_as",
  powergrid_as_ru: "grid_as", powergrid_as_kr: "grid_as", powergrid_as_lk: "grid_as",
  powergrid_as_sy: "grid_as", powergrid_as_tw: "grid_as", powergrid_as_tj: "grid_as",
  powergrid_as_th: "grid_as", powergrid_as_tm: "grid_as", powergrid_as_uz: "grid_as",
  powergrid_as_vn: "grid_as", powergrid_as_ye: "grid_as",
  powergrid_eu_al: "grid_eu", powergrid_eu_ad: "grid_eu", powergrid_eu_at: "grid_eu",
  powergrid_eu_by: "grid_eu", powergrid_eu_be: "grid_eu", powergrid_eu_ba: "grid_eu",
  powergrid_eu_bg: "grid_eu", powergrid_eu_hr: "grid_eu", powergrid_eu_cy: "grid_eu",
  powergrid_eu_cz: "grid_eu", powergrid_eu_dk: "grid_eu", powergrid_eu_ee: "grid_eu",
  powergrid_eu_fo: "grid_eu", powergrid_eu_fi: "grid_eu", powergrid_eu_fr: "grid_eu",
  powergrid_eu_ge: "grid_eu", powergrid_eu_de: "grid_eu", powergrid_eu_gb: "grid_eu",
  powergrid_eu_gr: "grid_eu", powergrid_eu_gg: "grid_eu", powergrid_eu_hu: "grid_eu",
  powergrid_eu_is: "grid_eu", powergrid_eu_ie: "grid_eu", powergrid_eu_im: "grid_eu",
  powergrid_eu_it: "grid_eu", powergrid_eu_xk: "grid_eu", powergrid_eu_lv: "grid_eu",
  powergrid_eu_li: "grid_eu", powergrid_eu_lt: "grid_eu", powergrid_eu_lu: "grid_eu",
  powergrid_eu_mt: "grid_eu", powergrid_eu_md: "grid_eu", powergrid_eu_mc: "grid_eu",
  powergrid_eu_me: "grid_eu", powergrid_eu_nl: "grid_eu", powergrid_eu_mk: "grid_eu",
  powergrid_eu_no: "grid_eu", powergrid_eu_pl: "grid_eu", powergrid_eu_pt: "grid_eu",
  powergrid_eu_ro: "grid_eu", powergrid_eu_rs: "grid_eu", powergrid_eu_sk: "grid_eu",
  powergrid_eu_si: "grid_eu", powergrid_eu_es: "grid_eu", powergrid_eu_se: "grid_eu",
  powergrid_eu_ch: "grid_eu", powergrid_eu_tr: "grid_eu", powergrid_eu_ua: "grid_eu",
  powergrid_sa_ar: "grid_sa", powergrid_sa_bo: "grid_sa", powergrid_sa_br: "grid_sa",
  powergrid_sa_cl: "grid_sa", powergrid_sa_co: "grid_sa", powergrid_sa_ec: "grid_sa",
  powergrid_sa_gf: "grid_sa", powergrid_sa_gy: "grid_sa", powergrid_sa_py: "grid_sa",
  powergrid_sa_pe: "grid_sa", powergrid_sa_sr: "grid_sa", powergrid_sa_uy: "grid_sa",
  powergrid_sa_ve: "grid_sa",
  orbital_sats: "live",
};

// Military-installations operator-nation palette (human directive: colour by
// operator nation, ONE MUTED reference palette — NO red / threat styling,
// this is reference geography not a threat board). Named nations get a fixed
// muted hue; everything else hashes into the same muted ramp so the map reads
// as an atlas, never an ops board. Unattributed (offshore/unresolved) = grey.
const MILITARY_NATION_PALETTE: Record<string, string> = {
  "United States of America": "#6f8fb0", // muted steel blue
  "China": "#9a8bb0",                    // muted mauve
  "Russia": "#8a9aa8",                   // muted slate
  "United Kingdom": "#7fa08f",           // muted sage
  "Taiwan": "#b0a074",                   // muted ochre
  "India": "#a68f7a",                    // muted tan
  "France": "#7d94ad",                   // muted blue-grey
  "Germany": "#8fa9a0",                  // muted teal-grey
  "Japan": "#a89bab",                    // muted lilac-grey
};
const MILITARY_NATION_RAMP = ["#8a94a0", "#8f9c88", "#9a8f9c", "#94a0a6", "#a09488", "#889aa0", "#9c9488"];
function militaryNationTint(nation?: string | null): string {
  if (!nation) return "#7c8794"; // unattributed — neutral grey
  if (MILITARY_NATION_PALETTE[nation]) return MILITARY_NATION_PALETTE[nation];
  let h = 0;
  for (let i = 0; i < nation.length; i++) h = (h * 31 + nation.charCodeAt(i)) & 0xffff;
  return MILITARY_NATION_RAMP[h % MILITARY_NATION_RAMP.length];
}

// County cancer-rate choropleth (research/location_context_engine.md hazard
// layer #5) — a sequential ramp (light->dark, standard epidemiology
// cartography convention) on age-adjusted incidence rate per 100,000. Fixed
// round-number bands (not data-quantile bins) so the legend reads the same
// across rebuilds. "No data" (has_data:false, or a suppressed county) is a
// distinct neutral slate, never folded into the lightest "low rate" band —
// a missing reading must never look like a good reading.
const CANCER_RATE_NO_DATA = "#334155";
const CANCER_RATE_STOPS: Array<[number, string]> = [
  [0, "#ffffb2"], [350, "#fed976"], [425, "#feb24c"], [475, "#fd8d3c"], [525, "#f03b20"], [600, "#bd0026"],
];
function cancerRateColor(rate: number | null | undefined): string {
  if (rate == null) return CANCER_RATE_NO_DATA;
  let color = CANCER_RATE_STOPS[0][1];
  for (const [stop, c] of CANCER_RATE_STOPS) { if (rate >= stop) color = c; else break; }
  return color;
}

// GEM steel raw-materials country choropleth (server/gemSteelRawMaterials.ts)
// — a sequential green ramp (deliberately NOT the red/orange hazard palette
// above: this is a production-volume statistic, not a danger reading) on
// iron ore mined (ttpa). Three distinct states, never conflated (same
// no-data-must-never-look-like-a-good-reading rule as the cancer choropleth
// above): NO DATA (has_data:false — no GEM record for this country) vs. a
// reported ZERO (has_data:true, most countries genuinely mine no iron ore —
// a real fact) vs. the positive-value ramp.
const STEEL_RAW_NO_DATA = "#334155";
const STEEL_RAW_ZERO = "#1c2b31";
const STEEL_RAW_STOPS: Array<[number, string]> = [
  [0, "#e3f5ec"], [1000, "#a9dfc4"], [10000, "#67c297"], [50000, "#289566"], [200000, "#0b5c3f"],
];

// GRID VISION national rollout — one OSM-derived PMTiles per state (built by
// scripts/build_power_tiles.sh, committed under client/public/tiles/). The
// `powergrid` master toggle shows ALL available states; each `powergrid_<code>`
// toggles one. Add a row here + a layers.json entry + drop the .pmtiles in to
// light up a new state. Provenance = osm-verified (raw OSM); ML-detected towers
// layer on top later as a separate provenance tier.
const POWER_STATES = [
  { code: "al", name: "Alabama", file: "power_al.pmtiles" },
  { code: "ak", name: "Alaska", file: "power_ak.pmtiles" },
  { code: "az", name: "Arizona", file: "power_az.pmtiles" },
  { code: "ar", name: "Arkansas", file: "power_ar.pmtiles" },
  { code: "ca", name: "California", file: "power_ca.pmtiles" },
  { code: "co", name: "Colorado", file: "power_co.pmtiles" },
  { code: "ct", name: "Connecticut", file: "power_ct.pmtiles" },
  { code: "de", name: "Delaware", file: "power_de.pmtiles" },
  { code: "dc", name: "District of Columbia", file: "power_dc.pmtiles" },
  { code: "fl", name: "Florida", file: "power_fl.pmtiles" },
  { code: "ga", name: "Georgia", file: "power_ga.pmtiles" },
  { code: "hi", name: "Hawaii", file: "power_hi.pmtiles" },
  { code: "id", name: "Idaho", file: "power_id.pmtiles" },
  { code: "il", name: "Illinois", file: "power_il.pmtiles" },
  { code: "in", name: "Indiana", file: "power_in.pmtiles" },
  { code: "ia", name: "Iowa", file: "power_ia.pmtiles" },
  { code: "ks", name: "Kansas", file: "power_ks.pmtiles" },
  { code: "ky", name: "Kentucky", file: "power_ky.pmtiles" },
  { code: "la", name: "Louisiana", file: "power_la.pmtiles" },
  { code: "me", name: "Maine", file: "power_me.pmtiles" },
  { code: "md", name: "Maryland", file: "power_md.pmtiles" },
  { code: "ma", name: "Massachusetts", file: "power_ma.pmtiles" },
  { code: "mi", name: "Michigan", file: "power_mi.pmtiles" },
  { code: "mn", name: "Minnesota", file: "power_mn.pmtiles" },
  { code: "ms", name: "Mississippi", file: "power_ms.pmtiles" },
  { code: "mo", name: "Missouri", file: "power_mo.pmtiles" },
  { code: "mt", name: "Montana", file: "power_mt.pmtiles" },
  { code: "ne", name: "Nebraska", file: "power_ne.pmtiles" },
  { code: "nv", name: "Nevada", file: "power_nv.pmtiles" },
  { code: "nh", name: "New Hampshire", file: "power_nh.pmtiles" },
  { code: "nj", name: "New Jersey", file: "power_nj.pmtiles" },
  { code: "nm", name: "New Mexico", file: "power_nm.pmtiles" },
  { code: "ny", name: "New York", file: "power_ny.pmtiles" },
  { code: "nc", name: "North Carolina", file: "power_nc.pmtiles" },
  { code: "nd", name: "North Dakota", file: "power_nd.pmtiles" },
  { code: "oh", name: "Ohio", file: "power_oh.pmtiles" },
  { code: "ok", name: "Oklahoma", file: "power_ok.pmtiles" },
  { code: "or", name: "Oregon", file: "power_or.pmtiles" },
  { code: "pa", name: "Pennsylvania", file: "power_pa.pmtiles" },
  { code: "ri", name: "Rhode Island", file: "power_ri.pmtiles" },
  { code: "sc", name: "South Carolina", file: "power_sc.pmtiles" },
  { code: "sd", name: "South Dakota", file: "power_sd.pmtiles" },
  { code: "tn", name: "Tennessee", file: "power_tn.pmtiles" },
  { code: "tx", name: "Texas", file: "power_tx.pmtiles" },
  { code: "ut", name: "Utah", file: "power_ut.pmtiles" },
  { code: "vt", name: "Vermont", file: "power_vt.pmtiles" },
  { code: "va", name: "Virginia", file: "power_va.pmtiles" },
  { code: "wa", name: "Washington", file: "power_wa.pmtiles" },
  { code: "wv", name: "West Virginia", file: "power_wv.pmtiles" },
  { code: "wi", name: "Wisconsin", file: "power_wi.pmtiles" },
  { code: "wy", name: "Wyoming", file: "power_wy.pmtiles" },
] as const;
// Canada — OSM community power grid per province/territory (ODbL). Codes are
// prefixed "ca_" so they never collide with US state codes (US California is
// already "ca" / power_ca.pmtiles). Same voltage-classed rendering as the
// US states; national roll-up served from power_canada.pmtiles.
const CANADA_PROVINCES = [
  { code: "ca_ab", name: "Alberta", file: "power_ca_ab.pmtiles" },
  { code: "ca_bc", name: "British Columbia", file: "power_ca_bc.pmtiles" },
  { code: "ca_mb", name: "Manitoba", file: "power_ca_mb.pmtiles" },
  { code: "ca_nb", name: "New Brunswick", file: "power_ca_nb.pmtiles" },
  { code: "ca_nl", name: "Newfoundland and Labrador", file: "power_ca_nl.pmtiles" },
  { code: "ca_nt", name: "Northwest Territories", file: "power_ca_nt.pmtiles" },
  { code: "ca_ns", name: "Nova Scotia", file: "power_ca_ns.pmtiles" },
  { code: "ca_nu", name: "Nunavut", file: "power_ca_nu.pmtiles" },
  { code: "ca_on", name: "Ontario", file: "power_ca_on.pmtiles" },
  { code: "ca_pe", name: "Prince Edward Island", file: "power_ca_pe.pmtiles" },
  { code: "ca_qc", name: "Quebec", file: "power_ca_qc.pmtiles" },
  { code: "ca_sk", name: "Saskatchewan", file: "power_ca_sk.pmtiles" },
  { code: "ca_yt", name: "Yukon", file: "power_ca_yt.pmtiles" },
] as const;
// South America — OSM community power grid per country (ODbL). Codes are
// prefixed "sa_" (same collision-avoidance scheme as Canada's "ca_").
// French Guiana ships from Geofabrik's europe/france/guyane extract but is
// geographically South American, so it lives here. Continental roll-up
// served from power_southamerica.pmtiles. COVERAGE HONESTY: OSM density
// varies sharply by country here (see the per-country gap stats in
// research/experiments.md) — sparse rendering means sparse MAPPING, not a
// sparse grid; per-country descriptions carry the caveat.
const SA_COUNTRIES = [
  { code: "sa_ar", name: "Argentina", file: "power_sa_ar.pmtiles" },
  { code: "sa_bo", name: "Bolivia", file: "power_sa_bo.pmtiles" },
  { code: "sa_br", name: "Brazil", file: "power_sa_br.pmtiles" },
  { code: "sa_cl", name: "Chile", file: "power_sa_cl.pmtiles" },
  { code: "sa_co", name: "Colombia", file: "power_sa_co.pmtiles" },
  { code: "sa_ec", name: "Ecuador", file: "power_sa_ec.pmtiles" },
  { code: "sa_gf", name: "French Guiana", file: "power_sa_gf.pmtiles" },
  { code: "sa_gy", name: "Guyana", file: "power_sa_gy.pmtiles" },
  { code: "sa_py", name: "Paraguay", file: "power_sa_py.pmtiles" },
  { code: "sa_pe", name: "Peru", file: "power_sa_pe.pmtiles" },
  { code: "sa_sr", name: "Suriname", file: "power_sa_sr.pmtiles" },
  { code: "sa_uy", name: "Uruguay", file: "power_sa_uy.pmtiles" },
  { code: "sa_ve", name: "Venezuela", file: "power_sa_ve.pmtiles" },
] as const;
// Europe — OSM community power grid per Geofabrik extract (ODbL), "eu_"
// prefixed codes (same scheme as ca_/sa_). Two extracts are multi-territory
// (Ireland & Northern Ireland; Guernsey & Jersey) — named honestly as such.
// Russia is excluded from this wave (own top-level extract, spans two
// continents — a later wave). Continental roll-up: power_europe.pmtiles.
const EU_COUNTRIES = [
  { code: "eu_al", name: "Albania", file: "power_eu_al.pmtiles" },
  { code: "eu_ad", name: "Andorra", file: "power_eu_ad.pmtiles" },
  { code: "eu_at", name: "Austria", file: "power_eu_at.pmtiles" },
  { code: "eu_by", name: "Belarus", file: "power_eu_by.pmtiles" },
  { code: "eu_be", name: "Belgium", file: "power_eu_be.pmtiles" },
  { code: "eu_ba", name: "Bosnia and Herzegovina", file: "power_eu_ba.pmtiles" },
  { code: "eu_bg", name: "Bulgaria", file: "power_eu_bg.pmtiles" },
  { code: "eu_hr", name: "Croatia", file: "power_eu_hr.pmtiles" },
  { code: "eu_cy", name: "Cyprus", file: "power_eu_cy.pmtiles" },
  { code: "eu_cz", name: "Czechia", file: "power_eu_cz.pmtiles" },
  { code: "eu_dk", name: "Denmark", file: "power_eu_dk.pmtiles" },
  { code: "eu_ee", name: "Estonia", file: "power_eu_ee.pmtiles" },
  { code: "eu_fo", name: "Faroe Islands", file: "power_eu_fo.pmtiles" },
  { code: "eu_fi", name: "Finland", file: "power_eu_fi.pmtiles" },
  { code: "eu_fr", name: "France", file: "power_eu_fr.pmtiles" },
  { code: "eu_ge", name: "Georgia", file: "power_eu_ge.pmtiles" },
  { code: "eu_de", name: "Germany", file: "power_eu_de.pmtiles" },
  { code: "eu_gb", name: "Great Britain", file: "power_eu_gb.pmtiles" },
  { code: "eu_gr", name: "Greece", file: "power_eu_gr.pmtiles" },
  { code: "eu_gg", name: "Guernsey & Jersey", file: "power_eu_gg.pmtiles" },
  { code: "eu_hu", name: "Hungary", file: "power_eu_hu.pmtiles" },
  { code: "eu_is", name: "Iceland", file: "power_eu_is.pmtiles" },
  { code: "eu_ie", name: "Ireland & Northern Ireland", file: "power_eu_ie.pmtiles" },
  { code: "eu_im", name: "Isle of Man", file: "power_eu_im.pmtiles" },
  { code: "eu_it", name: "Italy", file: "power_eu_it.pmtiles" },
  { code: "eu_xk", name: "Kosovo", file: "power_eu_xk.pmtiles" },
  { code: "eu_lv", name: "Latvia", file: "power_eu_lv.pmtiles" },
  { code: "eu_li", name: "Liechtenstein", file: "power_eu_li.pmtiles" },
  { code: "eu_lt", name: "Lithuania", file: "power_eu_lt.pmtiles" },
  { code: "eu_lu", name: "Luxembourg", file: "power_eu_lu.pmtiles" },
  { code: "eu_mt", name: "Malta", file: "power_eu_mt.pmtiles" },
  { code: "eu_md", name: "Moldova", file: "power_eu_md.pmtiles" },
  { code: "eu_mc", name: "Monaco", file: "power_eu_mc.pmtiles" },
  { code: "eu_me", name: "Montenegro", file: "power_eu_me.pmtiles" },
  { code: "eu_nl", name: "Netherlands", file: "power_eu_nl.pmtiles" },
  { code: "eu_mk", name: "North Macedonia", file: "power_eu_mk.pmtiles" },
  { code: "eu_no", name: "Norway", file: "power_eu_no.pmtiles" },
  { code: "eu_pl", name: "Poland", file: "power_eu_pl.pmtiles" },
  { code: "eu_pt", name: "Portugal", file: "power_eu_pt.pmtiles" },
  { code: "eu_ro", name: "Romania", file: "power_eu_ro.pmtiles" },
  { code: "eu_rs", name: "Serbia", file: "power_eu_rs.pmtiles" },
  { code: "eu_sk", name: "Slovakia", file: "power_eu_sk.pmtiles" },
  { code: "eu_si", name: "Slovenia", file: "power_eu_si.pmtiles" },
  { code: "eu_es", name: "Spain", file: "power_eu_es.pmtiles" },
  { code: "eu_se", name: "Sweden", file: "power_eu_se.pmtiles" },
  { code: "eu_ch", name: "Switzerland", file: "power_eu_ch.pmtiles" },
  { code: "eu_tr", name: "Turkey", file: "power_eu_tr.pmtiles" },
  { code: "eu_ua", name: "Ukraine", file: "power_eu_ua.pmtiles" },
] as const;
// Asia — OSM community power grid per Geofabrik extract (ODbL), "as_"
// prefixed codes. Russia lives in this group (its extract spans both
// continents — stated in the layer description). Three extracts are
// multi-territory (GCC; Israel & Palestine; Malaysia·Singapore·Brunei) —
// named honestly as such. FIRST R2-SERVED CONTINENT: these tiles are NOT
// committed to the repo (Asia broke the 100MB/file + repo-size ceiling);
// they stream from the R2 bucket through the same-origin /tiles-r2/ proxy
// (server/routes.ts) — see tilePath() below.
const AS_COUNTRIES = [
  { code: "as_af", name: "Afghanistan", file: "power_as_af.pmtiles" },
  { code: "as_am", name: "Armenia", file: "power_as_am.pmtiles" },
  { code: "as_az", name: "Azerbaijan", file: "power_as_az.pmtiles" },
  { code: "as_bd", name: "Bangladesh", file: "power_as_bd.pmtiles" },
  { code: "as_bt", name: "Bhutan", file: "power_as_bt.pmtiles" },
  { code: "as_kh", name: "Cambodia", file: "power_as_kh.pmtiles" },
  { code: "as_cn", name: "China", file: "power_as_cn.pmtiles" },
  { code: "as_gcc", name: "Gulf States (GCC)", file: "power_as_gcc.pmtiles" },
  { code: "as_in", name: "India", file: "power_as_in.pmtiles" },
  { code: "as_id", name: "Indonesia", file: "power_as_id.pmtiles" },
  { code: "as_ir", name: "Iran", file: "power_as_ir.pmtiles" },
  { code: "as_iq", name: "Iraq", file: "power_as_iq.pmtiles" },
  { code: "as_il", name: "Israel & Palestine", file: "power_as_il.pmtiles" },
  { code: "as_jp", name: "Japan", file: "power_as_jp.pmtiles" },
  { code: "as_jo", name: "Jordan", file: "power_as_jo.pmtiles" },
  { code: "as_kz", name: "Kazakhstan", file: "power_as_kz.pmtiles" },
  { code: "as_kg", name: "Kyrgyzstan", file: "power_as_kg.pmtiles" },
  { code: "as_la", name: "Laos", file: "power_as_la.pmtiles" },
  { code: "as_lb", name: "Lebanon", file: "power_as_lb.pmtiles" },
  { code: "as_my", name: "Malaysia · Singapore · Brunei", file: "power_as_my.pmtiles" },
  { code: "as_mv", name: "Maldives", file: "power_as_mv.pmtiles" },
  { code: "as_mn", name: "Mongolia", file: "power_as_mn.pmtiles" },
  { code: "as_mm", name: "Myanmar", file: "power_as_mm.pmtiles" },
  { code: "as_np", name: "Nepal", file: "power_as_np.pmtiles" },
  { code: "as_kp", name: "North Korea", file: "power_as_kp.pmtiles" },
  { code: "as_pk", name: "Pakistan", file: "power_as_pk.pmtiles" },
  { code: "as_ph", name: "Philippines", file: "power_as_ph.pmtiles" },
  { code: "as_ru", name: "Russia", file: "power_as_ru.pmtiles" },
  { code: "as_kr", name: "South Korea", file: "power_as_kr.pmtiles" },
  { code: "as_lk", name: "Sri Lanka", file: "power_as_lk.pmtiles" },
  { code: "as_sy", name: "Syria", file: "power_as_sy.pmtiles" },
  { code: "as_tw", name: "Taiwan", file: "power_as_tw.pmtiles" },
  { code: "as_tj", name: "Tajikistan", file: "power_as_tj.pmtiles" },
  { code: "as_th", name: "Thailand", file: "power_as_th.pmtiles" },
  { code: "as_tm", name: "Turkmenistan", file: "power_as_tm.pmtiles" },
  { code: "as_uz", name: "Uzbekistan", file: "power_as_uz.pmtiles" },
  { code: "as_vn", name: "Vietnam", file: "power_as_vn.pmtiles" },
  { code: "as_ye", name: "Yemen", file: "power_as_ye.pmtiles" },
] as const;
// ALL power-grid tiles serve from R2 through the same-origin proxy
// (server/routes.ts /tiles-r2/) — 2026-07-31 migration: every repo copy was
// verified byte-identical in the bucket before removal (~830MB off the repo
// and Docker image). Non-power tiles (places, seafloor) are small and
// page-critical, so they stay committed and repo-served. When the bucket
// CORS policy is set, this can switch to the direct r2.dev URL in one line.
// The rule itself is lib/tilePath.ts (2026-12-08), so no source can miss it.
// [REPAIR R15 2026-07-07] LAYER_GROUP doubles as the CLIENT-WIRED
// declaration: the panel marks any live registry id missing from it
// "reload to enable" (the honest mid-deploy state) — so an id that IS
// wired but missing here renders PERMANENTLY un-enableable (powergrid
// shipped v1.0.166 with wiring but no entry; stuck for a day). The
// wiring ratchet (server/layersWiring.test.ts) now fails CI whenever a
// non-signal/non-planned registry layer is absent from this map.
// registry-native grouping (BUILD ORDER 4 #2): datacore/layers.json now
// carries `group` per layer directly — a future pipeline can slot a new
// layer into a panel group by editing the registry alone, no datamap.tsx
// code change required. LAYER_GROUP above stays as the fallback for the
// visual-harness fixture and any registry response from an older deploy
// mid-rollout that predates the field.
const groupOf = (l: LayerMeta): string =>
  l.group || (l.kind === "signal" || l.status === "planned" ? "signals" : LAYER_GROUP[l.id] || "live");

// per-layer relative client cost (network + render), registry-native
// (BUILD ORDER 4 #2 cost-budget item). Unlabeled layers (fixture, stale
// registry) default to "light" — never overclaims load.
const COST_WEIGHT: Record<string, number> = { light: 1, moderate: 2, heavy: 4 };
const costWeightOf = (l: LayerMeta): number => COST_WEIGHT[l.costTier || "light"] ?? 1;

// Phase 5 per-layer freshness chip label: human age off the raw age_hours
// the server already computed (server/streamsInventory.ts) — never a
// re-derived "how stale" judgment, just a compact unit conversion.
function freshnessLabel(f: NonNullable<LayerMeta["freshness"]>): string {
  if (f.health === "no-data") return "no archive yet";
  if (f.age_hours == null) return f.health;
  const h = f.age_hours;
  if (h < 1) return `data ${Math.round(h * 60)}m old`;
  if (h < 48) return `data ${h.toFixed(1)}h old`;
  return `data ${(h / 24).toFixed(1)}d old`;
}
// groups shown expanded by default; any group id NOT in this set (including
// every group a future registry update introduces) defaults COLLAPSED —
// inverted from the old hardcoded collapsed-list so growth is safe by
// construction instead of by remembering to update a second list.
const OPEN_GROUPS_BY_DEFAULT = new Set(["base", "live"]);
/** How many page launchers the "Dashboards & data" group holds — shown on its
 *  head while it is closed. Pinned to the launcher list by
 *  layersPanelOrder.test.ts: add a launcher, raise this. */
const DASHBOARD_PAGE_COUNT = 27;
// per-group DOM row cap (BUILD ORDER 4 #2 panel-scale item): an open group
// renders at most this many rows before collapsing the rest behind a
// "show all" control — bounds panel DOM cost per group regardless of how
// large the registry grows, without needing a windowed-scroll virtualizer.
// Verified against today's registry: no group exceeds this (zero visual
// change); see scripts/visual_check.mjs's layer-scale battery for the
// measured behavior at 50/100/200 synthetic layers.
const GROUP_ROW_CAP = 12;

// altitude → tint for aircraft icons (SDF icon-color)
const ALT_COLOR: any = ["case",
  ["get", "ground"], "#6680a0",
  ["<", ["coalesce", ["get", "alt"], 99999], 3000], "#fbb24c",
  "#4d9fff"];

const VESSEL_COLOR: Record<string, string> = {
  tanker: "#fbb24c", cargo: "#4ade80", passenger: "#c084fc",
  fishing: "#7cc4ff", tug: "#b3c2d8", other: "#4ade80",
};


// Legend entry that renders THE ACTUAL registry shape the map draws
// (iconDataURL rasterizes the same ImageData registerIcons feeds maplibre).
// data-vt-icon is the parity hook the harness checks in both directions.
// Debug fps readout (sprint W2 2026-07-17): rAF cadence over 1s windows —
// measures the page's real achievable frame rate including main-thread jank.
// Rendered ONLY behind the debug flag (?fps=1 or localStorage vt-fps=1), so
// the rAF loop never runs for normal users (zero-cost-when-off).
function FpsChip() {
  const [fps, setFps] = useState(0);
  useEffect(() => {
    let frames = 0, last = performance.now(), raf = 0;
    const loop = (t: number) => {
      frames++;
      if (t - last >= 1000) { setFps(Math.round((frames * 1000) / (t - last))); frames = 0; last = t; }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);
  return <div className="vt-fps-chip" aria-label="Frames per second (debug)">{fps} fps</div>;
}

/** FLIGHT-RESTRICTION HISTORY ([PRODUCT] 2026-11-22, open_questions (y2)):
 *  what appeared on and left the FAA's public list, from the server's own
 *  record of it (GET /api/data/swim/notam/tfrs/history). Sits inside the
 *  Flight restrictions layer row while the layer is on, like the tracked
 *  planes block inside the aircraft row. RAW: two reads and the FAA's words
 *  per line; every sentence is lib/air/restrictionHistory.ts. One abortable
 *  request, repeated every 5 minutes while the tab is visible; a failed read
 *  keeps the list it had and says so. Not a map layer: no map event. */
function RestrictionHistoryPanel() {
  const [view, setView] = useState<RestrictionHistoryView | null>(null);
  const [state, setState] = useState<"loading" | "ok" | "error">("loading");
  useEffect(() => {
    let ctl: AbortController | null = null;
    let stop = false;
    const load = async () => {
      ctl?.abort();
      const mine = (ctl = new AbortController());
      try {
        const r = await fetch(RESTRICTION_HISTORY_URL, { signal: mine.signal });
        if (!r.ok) throw new Error(String(r.status));
        const v = parseRestrictionHistory(await r.json());
        if (stop || mine.signal.aborted) return;
        if (!v) throw new Error("shape");
        setView(v);
        setState("ok");
      } catch {
        if (stop || mine.signal.aborted) return;
        setState("error");
      }
    };
    void load();
    const off = pollWhenVisible(load, RESTRICTION_HISTORY_REFRESH_MS);
    return () => { stop = true; ctl?.abort(); off(); };
  }, []);
  const now = Date.now();
  const list = view ? historyRows(view, now) : null;
  return (
    <div className="vt-field-controls vt-restriction-history" role="group" aria-label="Flight restrictions: recently appeared and left" data-testid="restriction-history" data-state={state}>
      {!view && state === "loading" && <span className="vt-hist-skel vt-restriction-history-skel" role="status" aria-label="Reading the record of the FAA's list" />}
      {!view && state === "error" && <span className="vt-legend-note">The record of the FAA's list could not be read; trying again in 5 minutes.</span>}
      {view && list && (
        <>
          <span className="vt-legend-note" data-testid="restriction-history-head">{historyHeadWords(view, now)}</span>
          {list.rows.length > 0 && (
            <ul className="vt-restriction-history-list">
              {list.rows.map((r) => (
                <li key={r.key} data-kind={r.mark === "+" ? "listed" : "left"}>
                  <b aria-hidden>{r.mark}</b>
                  <span><strong>{r.head}</strong> {r.body}</span>
                </li>
              ))}
            </ul>
          )}
          {list.more > 0 && <span className="vt-legend-note">{list.more} earlier change{list.more === 1 ? "" : "s"} in this window not shown here.</span>}
          {list.rows.length > 0 && <span className="vt-legend-note">{HISTORY_FOOT}</span>}
          {state === "error" && <span className="vt-legend-note">The last read failed; this is the answer before it. Trying again in 5 minutes.</span>}
        </>
      )}
    </div>
  );
}

/** NONSTOP TRACKED PLANES (human directive 2026-08-08: "something in the
 *  layers to search for planes and track all the data... nonstop when there
 *  signal pops up"): the server polls these tail numbers 24/7 and archives
 *  every fix — no viewer required. This panel block (inside the aircraft
 *  layer row) manages that server registry: add a tail, see last-signal
 *  freshness honestly, open a plane via the parent's watched-plane path. */
function TrackedPlanesPanel({ onOpen }: {
  onOpen: (p: { hex: string; reg?: string | null; callsign?: string | null; type?: string | null }) => void;
}) {
  const [reg, setReg] = useState("");
  const [rows, setRows] = useState<Array<TrackedSignalRow & { reg: string; last_pos?: { la: number; lo: number; al: number | null } | null }>>([]);
  const [cap, setCap] = useState(20);
  const [err, setErr] = useState<string | null>(null);
  const load = async () => {
    try {
      const r = await fetch("/api/data/aircraft/tracked");
      if (!r.ok) throw new Error(String(r.status));
      const d = await r.json();
      setRows(d.planes || []);
      // the legend's watchlist chips read the same rows (one poll, two readers)
      publishTrackedSignals(d.planes || []);
      setCap(d.cap ?? 20);
      setErr(null);
    } catch { setErr("tracked list unavailable"); }
  };
  useEffect(() => {
    void load();
    // hidden-tab gate (2026-09-30 page-aware audit: the ONLY /data request
    // still firing in a background tab) — skip while hidden, refresh on return
    const t = window.setInterval(() => { if (!document.hidden) void load(); }, 30_000);
    // tab return, wake from sleep, network back (lib/tabResume.ts)
    const offResume = onTabResume(() => { if (!document.hidden) void load(); });
    return () => { window.clearInterval(t); offResume(); };
  }, []);
  const add = async () => {
    const q = reg.trim();
    if (!q) return;
    try {
      const r = await fetch(`/api/data/aircraft/tracked/${encodeURIComponent(q)}`, { method: "POST" });
      const d = await r.json();
      if (!r.ok) { setErr(d?.error || "add failed"); return; }
      setReg("");
      setErr(null);
      setRows(d.planes || []);
    } catch { setErr("add failed — network"); }
  };
  const remove = async (tail: string) => {
    try {
      const r = await fetch(`/api/data/aircraft/tracked/${encodeURIComponent(tail)}`, { method: "DELETE" });
      const d = await r.json();
      if (r.ok) setRows(d.planes || []);
    } catch { /* next 30s refresh corrects */ }
  };
  return (
    <div className="vt-field-controls" role="group" aria-label="Nonstop tracked planes" data-testid="tracked-planes">
      <span className="vt-legend-note">
        Track planes 24/7 by tail number — the server records every broadcast fix
        whenever the signal is up, even with nobody watching ({rows.length}/{cap}):
      </span>
      <div style={{ display: "flex", gap: 4, width: "100%" }}>
        <input
          className="vt-filter-input" style={{ flex: 1 }}
          placeholder="Tail number, e.g. N123AB"
          aria-label="Add tail number to nonstop tracking"
          value={reg}
          onChange={(e) => setReg(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter") void add(); }}
        />
        <button className="vt-satfinder-chip" onClick={() => void add()}>+ Track</button>
      </div>
      {err && <span className="vt-legend-note">{err}</span>}
      {rows.length > 0 && (
        <span className="vt-legend-note">● position under 2 min old · ◐ transponder heard, no position yet · ○ no signal now</span>
      )}
      {rows.map((p) => (
        <span key={p.reg} style={{ display: "inline-flex", alignItems: "center", gap: 2 }}>
          <button
            className={`vt-satfinder-chip${planeSignal(p, Date.now()) === "live" ? " vt-satfinder-chip-on" : ""}`}
            data-signal={planeSignal(p, Date.now())}
            disabled={!p.hex}
            title={!p.hex ? "no signal seen yet since tracking began"
              : planeSignal(p, Date.now()) === "heard" && p.heard
                ? heardSentence(p.reg, p.heard, Date.now(), null)
                : "open — flies to it if broadcasting, archive card if dark"}
            onClick={() => { if (p.hex) onOpen({ hex: String(p.hex).toLowerCase(), reg: p.reg }); }}>
            {trackedChipText(p, Date.now())}
          </button>
          <button aria-label={`stop tracking ${p.reg}`} className="vt-satfinder-chip"
                  style={{ padding: "0 6px" }} onClick={() => void remove(p.reg)}>✕</button>
        </span>
      ))}
    </div>
  );
}

function LegendIcon({ icon, color, label }: { icon: string; color: string; label: string }) {
  return (
    <span className="vt-legend-item" data-vt-icon={icon}>
      <img src={iconDataURL(icon, color)} width={15} height={15} alt="" aria-hidden />
      {label}
    </span>
  );
}

// LEGEND v3 (legend directive 2026-07-04): symbol entries render the SAME
// registry shapes the map draws (iconDataURL — one shared icon source;
// DESIGN.md legend rule). Sections mirror the panel groups, entries appear
// ONLY while their layer is on, and the block collapses as one unit so it
// never fights the panel for space. Color-only chips are color MEANINGS
// (altitude tints, raster ramps), not symbols — chips by design.
//
// React memo boundary (SCALE program S1(d), queued since 2026-07-15): this
// section depends only on layer-toggle/date/sat-selector state, never on
// live position ticks (aircraft/vessel/satellite WebSocket updates repaint
// the map every second-ish but never touch these props) — wrapped in
// React.memo so those high-frequency parent re-renders no longer force this
// ~330-line JSX tree to re-diff. All props below are either primitive state,
// stable useCallback/useState-setter identities, or stable ref objects, so
// memo's default shallow comparison is correct without a custom comparator.
interface LegendPanelProps {
  /** FAA chart base view in use (null = satellite) — primitives, memo-safe */
  aeroLegendTitle: string | null;
  aeroLegendEdition: string | null;
  legendOpen: boolean;
  setLegendOpen: React.Dispatch<React.SetStateAction<boolean>>;
  enabled: Record<string, boolean>;
  airFilter: string | null;
  setAirFilter: React.Dispatch<React.SetStateAction<string | null>>;
  nightlightsDate: string;
  aerosolDate: string;
  vegetationDate: string;
  soilmoistureDate: string;
  no2Date: string;
  so2Date: string;
  floodsDate: string;
  firetempScanTime: string | null;
  tempUnitF: boolean;
  windArrows: boolean;
  orbitalGpRef: React.RefObject<GpRecord[] | null>;
  gpVersion: number;
  satGroup: string | null;
  satGroupCount: number | null;
  satGroupOrbits: boolean;
  satArcInfo: { shown: number; total: number } | null;
  applySatGroup: (key: string | null) => void;
  setSatGroupOrbits: React.Dispatch<React.SetStateAction<boolean>>;
  /** parent's findSat — ends the old focus/card, clears an excluding group
   *  filter, then focuses (one path for search hits + group members). */
  onFindSat: (index: number) => void;
  seafloorConfShares: Record<string, Record<string, number>>;
  /** plane-tracking T3 (2026-08-08): watchlist mutation tick (memo must
   *  re-render on store changes), snapshot search, and watched-plane open.
   *  Both callbacks are ref-backed useCallback([]) in the parent — stable
   *  identities per the memo contract. onFindPlane returns a miss note or
   *  null on success; on a viewport miss it asks the server for the plane
   *  anywhere and reports the answer through setNote (2026-11-12). */
  wlTick: number;
  onFindPlane: (q: string, setNote: (note: string | null) => void) => string | null;
  onOpenWatched: (p: { hex: string; reg?: string | null; callsign?: string | null; type?: string | null }) => void;
}

const LegendPanel = memo(function LegendPanel({
  aeroLegendTitle, aeroLegendEdition,
  legendOpen, setLegendOpen, enabled, airFilter, setAirFilter,
  nightlightsDate, aerosolDate, vegetationDate, soilmoistureDate, no2Date,
  so2Date,
  floodsDate,
  firetempScanTime, tempUnitF, windArrows, orbitalGpRef, gpVersion,
  satGroup, satGroupCount, satGroupOrbits, satArcInfo, applySatGroup,
  setSatGroupOrbits, onFindSat,
  seafloorConfShares,
  wlTick, onFindPlane, onOpenWatched,
}: LegendPanelProps) {
  // plane search feedback is legend-local state (memo-safe)
  const [airSearchMiss, setAirSearchMiss] = useState<string | null>(null);
  // watchlist chip marks re-render when the tracked registry's rows refresh.
  // The tracked-planes panel publishes them from its own poll; when it is
  // closed (a phone's layers sheet) this asks instead — refreshTrackedSignals
  // only fetches when nothing was published in the last poll interval.
  const [, setSignalTick] = useState(0);
  useEffect(() => subscribeTrackedSignals(() => setSignalTick((n) => n + 1)), []);
  const airOn = !!enabled.aircraft;
  const hasWatch = getWatchlist().length > 0;
  useEffect(() => {
    if (!airOn || !legendOpen || !hasWatch) return;
    const ac = new AbortController();
    const refresh = () => { if (!document.hidden) void refreshTrackedSignals({ signal: ac.signal }); };
    refresh();
    const t = window.setInterval(refresh, TRACKED_SIGNAL_REFRESH_MS / 4);
    return () => { window.clearInterval(t); ac.abort(); };
  }, [airOn, legendOpen, hasWatch, wlTick]);
  // PHONE (2026-11-26): the stylesheet cuts a legend note at two lines under
  // 640 px. Mark the notes that are actually cut (only those show the expand
  // cue and open on tap); at desktop widths nothing is cut and nothing is
  // marked. Runs after each legend render, which is where notes come and go.
  const bodyRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    const body = bodyRef.current;
    if (!body) return;
    for (const n of Array.from(body.querySelectorAll<HTMLElement>(".vt-legend-note"))) {
      if (n.classList.contains("vt-note-open")) continue;
      n.classList.toggle("vt-note-long", legendNoteIsCut(n.scrollHeight, n.clientHeight));
    }
  });
  const onNoteTap = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    const n = (e.target as Element | null)?.closest?.(".vt-legend-note.vt-note-long");
    if (n) n.classList.toggle("vt-note-open");
  }, []);
  return (
    <div className="vt-legend" data-vt-legend>
      <button className="vt-legend-head" aria-expanded={legendOpen}
              onClick={() => setLegendOpen((v) => !v)}>
        <span className={`vt-layer-group-chev${legendOpen ? "" : " closed"}`}>▾</span>
        <span>Legend</span>
      </button>
      {legendOpen && (
        <div className="vt-legend-body" ref={bodyRef} onClick={onNoteTap}>
          {aeroLegendTitle && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">Base chart</div>
              <div className="vt-legend-items">
                <span className="vt-legend-chip">FAA {aeroLegendTitle}</span>
                {/* a raster chart carries its OWN symbology — re-drawing the
                    FAA's key from memory here would be a fabricated legend;
                    the authoritative key is the FAA Chart User's Guide */}
                <span className="vt-legend-note">symbols, airspace tints and airways are the FAA's own chart symbology — key: FAA Aeronautical Chart User's Guide · {aeroLegendEdition} · not for navigation</span>
              </div>
            </div>
          )}
          {(enabled.aircraft || enabled.vessels || enabled.trains || enabled.flight_restrictions) && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">Live Tracking</div>
              <div className="vt-legend-items">
                {enabled.aircraft && (
                  <>
                    <LegendIcon icon={AIRCRAFT_ICON.jet} color="#4d9fff" label="Jet" />
                    <LegendIcon icon={AIRCRAFT_ICON.turboprop} color="#4d9fff" label="Turboprop / Piston" />
                    <LegendIcon icon={AIRCRAFT_ICON.helicopter} color="#4d9fff" label="Helicopter" />
                    <LegendIcon icon={AIRCRAFT_ICON.unknown} color="#4d9fff" label="Unclassified Aircraft" />
                    <span className="vt-legend-chip"><i style={{ background: "#4d9fff" }} /> Cruise</span>
                    <span className="vt-legend-chip"><i style={{ background: "#fbb24c" }} /> Low Altitude</span>
                    <span className="vt-legend-chip"><i style={{ background: "#6680a0" }} /> On Ground</span>
                    <span className="vt-legend-chip"><i style={{ background: STALE_BAND_COLORS.cruise }} /> Dimmed: position &gt;2 min old (zoomed-out worldwide feed)</span>
                    {/* flight-track ramp chips (legend rule: color-only
                        encodings get chips) — track colors are RELATIVE to
                        the selected flight's own altitude range */}
                    <span className="vt-legend-chip"><i style={{ background: "#38d1c1" }} /> Track: low (this flight)</span>
                    <span className="vt-legend-chip"><i style={{ background: "#4da3ff" }} /> Track: mid</span>
                    <span className="vt-legend-chip"><i style={{ background: "#a06bff" }} /> Track: high</span>
                    <span className="vt-legend-chip"><i style={{ background: "#1e5fd6" }} /> Ground trace</span>
                    <span className="vt-legend-chip"><i style={{ background: "#8fd0ff", opacity: TRACK_ESTIMATED_ALPHA }} /> Faded plane + last stretch: estimated position (no fix for 30 s+)</span>
                    <span className="vt-legend-note">zoom in (z8+): planes become 3D silhouettes at their real altitude, with a drop-line to the ground — shape = broadcast aircraft class (light / airliner / heavy / fast / rotor), color = altitude band; tilt the map to see them fly above the terrain. Click a plane: its archived track draws in 3D — an altitude line and translucent curtain colored teal→blue→violet across that flight's own recorded altitude range, plus a ground trace draped on the terrain; the bottom ALTITUDE/TIME panel replays the same track (gaps where altitude wasn't broadcast)</span>
                    {/* O6-4: operator filter — broadcast callsign prefixes (ICAO
                        telephony codes), one airline's sky at a time */}
                    <div className="vt-satfinder-groups vt-legend-airlines" style={{ width: "100%", marginTop: 4 }}>
                      {AIRLINE_PRESETS.map((p) => (
                        <button key={p.key}
                                className={`vt-satfinder-chip${airFilter === p.prefix ? " vt-satfinder-chip-on" : ""}`}
                                onClick={() => setAirFilter(airFilter === p.prefix ? null : p.prefix)}>
                          {p.label}
                        </button>
                      ))}
                    </div>
                    {airFilter && (
                      <span className="vt-legend-note">showing only callsigns {airFilter}* (broadcast flight IDs — the operator's ICAO code; charters/GA under other callsigns won't match)</span>
                    )}
                    {/* plane-tracking T3 (2026-08-08): find a plane by tail
                        number / callsign / hex / type over the CURRENT
                        snapshot, and the persistent watchlist. Parent handles
                        the map/card actions via ref-backed stable callbacks.
                        2026-11-12: a viewport miss asks the server for the
                        plane anywhere (live / heard / last seen / unknown). */}
                    <input
                      className="vt-filter-input"
                      style={{ width: "100%", marginTop: 6 }}
                      placeholder="Find plane: tail number, callsign, hex or type…"
                      aria-label="Find plane"
                      onKeyDown={(e) => {
                        if (e.key !== "Enter") return;
                        const q = (e.target as HTMLInputElement).value.trim();
                        if (!q) return;
                        setAirSearchMiss(onFindPlane(q, setAirSearchMiss));
                      }}
                    />
                    {airSearchMiss && <span className="vt-legend-note" role="status" data-testid="plane-find-note">{airSearchMiss}</span>}
                    {(() => {
                      void wlTick;
                      const wl = getWatchlist();
                      if (!wl.length) return null;
                      return (
                        <div className="vt-satfinder-groups" style={{ width: "100%", marginTop: 4 }} data-testid="plane-watchlist">
                          <span className="vt-legend-note">Watchlist ({wl.length}) — ● broadcasting now, ◐ transponder heard (no position yet), ○ archive only; marked for 24/7-tracked tails, tap any to check:</span>
                          {wl.map((p) => {
                            const label = p.reg || p.callsign || p.hex;
                            // known only for tails on the 24/7 tracked list — no mark otherwise
                            const signal = trackedSignalFor(p.hex, Date.now());
                            return (
                              <span key={p.hex} style={{ display: "inline-flex", alignItems: "center", gap: 2 }}>
                                <button
                                  className="vt-satfinder-chip"
                                  data-signal={signal ?? undefined}
                                  title={signal === "heard"
                                    ? "transponder heard, no position yet — tap for details"
                                    : "tap to fly to it if broadcasting, or open its archived trips"}
                                  onClick={() => onOpenWatched(p)}>
                                  {signal ? `${SIGNAL_MARK[signal]} ${label}` : label}
                                </button>
                                <button aria-label={`remove ${label} from watchlist`}
                                        className="vt-satfinder-chip" style={{ padding: "0 6px" }}
                                        onClick={() => unwatchPlane(p.hex)}>✕</button>
                              </span>
                            );
                          })}
                        </div>
                      );
                    })()}
                  </>
                )}
                {enabled.timezones && (
                  <>
                    <span className="vt-legend-chip"><i style={{ background: "rgba(167,139,250,0.9)" }} /> Time zone border</span>
                    <span className="vt-legend-chip"><i style={{ background: "rgba(251,178,76,0.9)" }} /> Date line / ocean zones</span>
                    <span className="vt-legend-note">clocks change where these lines cross — merged where rules are identical today; simplified, approximate near borders (ODbL)</span>
                  </>
                )}
                {enabled.vessels && (
                  <>
                    <LegendIcon icon={VESSEL_ICON.tanker} color={VESSEL_COLOR.tanker} label="Tanker" />
                    <LegendIcon icon={VESSEL_ICON.cargo} color={VESSEL_COLOR.cargo} label="Cargo" />
                    <LegendIcon icon={VESSEL_ICON.passenger} color={VESSEL_COLOR.passenger} label="Passenger" />
                    <LegendIcon icon={VESSEL_ICON.fishing} color={VESSEL_COLOR.fishing} label="Fishing / Tug / Small" />
                  </>
                )}
                {enabled.trains && <LegendIcon icon="vt-train" color="#2dd4bf" label="Train" />}
                {enabled.flight_restrictions && (
                  <>
                    {RESTRICTION_KIND_ORDER.map((k) => (
                      <LegendIcon key={k} icon="vt-airspace" color={RESTRICTION_KIND_COLOR[k]} label={RESTRICTION_KIND_LABEL[k]} />
                    ))}
                    <span className="vt-legend-chip"><i style={{ borderRadius: 2, border: "1.5px solid #cbd5e1" }} /> The restriction's own outline</span>
                    <span className="vt-legend-chip"><i style={{ borderRadius: 2, border: "1.5px dotted #cbd5e1" }} /> Outline read from the notice's text</span>
                    <span className="vt-legend-chip"><i style={{ borderRadius: 2, border: "1.5px dashed #cbd5e1" }} /> A circle that encloses it (outline not sent)</span>
                    <span className="vt-legend-note">FAA public list (US) and FAA notice feed, each named on its card. The layer's status line says when the FAA's list was read; without that read this is not the FAA's complete list. Faint = starts within 6 hours. Not for flight planning.</span>
                  </>
                )}
              </div>
            </div>
          )}
          {(enabled.sites || enabled.powerplants || enabled.powergrid_hifld_plants || enabled.powergrid_hifld_sub || enabled.submarine_cables || enabled.offshore_platforms || enabled.pipelines || enabled.plant_operations || enabled.nrc_reactor_status || enabled.faa_airports || enabled.border_waits || enabled.coal_terminals || enabled.iron_ore_mines || enabled.iron_steel_plants || enabled.chemicals || enabled.lng_shipyards || enabled.steel_raw_materials) && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">Facilities</div>
              <div className="vt-legend-items">
                {enabled.sites && (
                  <>
                    <LegendIcon icon={SITE_ICON.port} color="#4ade80" label="Port" />
                    <LegendIcon icon={SITE_ICON.tank_farm} color="#fbb24c" label="Tank Farm" />
                    <LegendIcon icon={SITE_ICON.steel_mill} color="#ff5a6e" label="Steel Mill" />
                  </>
                )}
                {(enabled.powerplants || enabled.powergrid_hifld_plants) && Object.keys(POWER_FUEL_ICON).map((fuel) => (
                  <LegendIcon key={fuel} icon={POWER_FUEL_ICON[fuel]}
                              color={POWER_FUEL_COLOR[fuel]}
                              label={`${POWER_FUEL_LABEL[fuel]} Plant`} />
                ))}
                {enabled.powergrid_hifld_sub && (
                  <LegendIcon icon="vt-substation" color="#fbbf24" label="Substation" />
                )}
                {enabled.submarine_cables && (
                  <>
                    {CABLE_TYPE_ORDER.map((t) => (
                      <span key={t} className="vt-legend-chip" data-vt-cable-type={t}><i style={{ background: CABLE_TYPE_COLOR[t] }} /> {CABLE_TYPE_LABEL[t]}</span>
                    ))}
                    <span className="vt-legend-chip"><i style={{ borderRadius: 2, border: "1.5px dashed #cbd5e1" }} /> Dashed: disused cable</span>
                    <span className="vt-legend-chip"><i style={{ borderRadius: 2, border: "1.5px dotted #cbd5e1" }} /> Dotted: planned cable</span>
                    <span className="vt-legend-chip" data-vt-cable-approx=""><i style={{ borderRadius: 2, border: "2px dashed #e879f9" }} /> {CABLE_APPROX_LABEL}</span>
                    <LegendIcon icon={FAULT_ICON} color={FAULT_COLOR_OPEN} label={FAULT_LEGEND_OPEN} />
                    <LegendIcon icon={FAULT_ICON} color={FAULT_COLOR_CLOSED} label={FAULT_LEGEND_CLOSED} />
                    <span className="vt-legend-chip" data-vt-fault-detection="">{FAULT_DETECTION_NOTE}</span>
                    <LegendIcon icon={CABLE_END_ICON} color={CABLE_END_COLOR} label={CABLE_END_LABEL} />
                    <span className="vt-legend-note">Submarine cables: OpenStreetMap (ODbL) + Wikidata (CC0). Type from each cable's own OSM tags. {CABLE_COVERAGE_NOTE}</span>
                  </>
                )}
                {enabled.offshore_platforms && (
                  <>
                    {PLATFORM_KIND_ORDER.map((k) => (
                      <LegendIcon key={k} icon={PLATFORM_KIND_ICON[k]} color="#e2e8f0" label={PLATFORM_KIND_LABEL[k]} />
                    ))}
                    {PLATFORM_STATUS_ORDER.map((st) => (
                      <span key={st} className="vt-legend-item" data-vt-platform-status={st} data-vt-icon={PLATFORM_STATUS_ICON[st]} data-vt-status-color={PLATFORM_STATUS_COLOR[st]}><img src={iconDataURL(PLATFORM_STATUS_ICON[st], PLATFORM_STATUS_COLOR[st])} width={15} height={15} alt="" aria-hidden /> {PLATFORM_STATUS_LABEL[st]}</span>
                    ))}
                    <span className="vt-legend-note">Offshore platforms: BOEM (US Gulf), Norwegian Offshore Directorate (NLOD), OpenStreetMap (ODbL). Symbol = structure type, colour = status. {PLATFORM_NOT_SHOWN_NOTE}</span>
                  </>
                )}
                {enabled.pipelines && (
                  <>
                    {pipeSubstanceLegendRows(PIPELINE_TILES_ARE_CONTRACT).map((r) => (
                      <span key={r.c} className="vt-legend-chip" data-vt-pipe-substance={r.c}><i style={{ background: r.color }} /> {r.label}</span>
                    ))}
                    {pipeStatusLegendRows().map((r) => (
                      <span key={r.status} className="vt-legend-chip" data-vt-pipe-status={r.status}><img src={r.swatch} width={26} height={8} alt="" aria-hidden /> {r.label}</span>
                    ))}
                    <span className="vt-legend-note">Oil and gas pipelines: US EIA (public domain), Norwegian Offshore Directorate (NLOD), OpenStreetMap (ODbL). Colour = what the source says it carries; line style = status as the source states it. Trunk lines at every zoom, local lines when zoomed in. Live flow is not public for almost every pipeline and is not shown.</span>
                  </>
                )}
                {enabled.plant_operations && (
                  <>
                    <LegendIcon icon="vt-power" color={camdUtilizationColor(0.9)} label="EPA CAMD Util. 75%+" />
                    <LegendIcon icon="vt-power" color={camdUtilizationColor(0.6)} label="EPA CAMD Util. 50-75%" />
                    <LegendIcon icon="vt-power" color={camdUtilizationColor(0.35)} label="EPA CAMD Util. 25-50%" />
                    <LegendIcon icon="vt-power" color={camdUtilizationColor(0.1)} label="EPA CAMD Util. <25%" />
                    <span className="vt-legend-note">ground-truth capacity utilization from EPA's own unit-level CEMS reporting (TX pilot, quarterly) — not fuel type</span>
                  </>
                )}
                {enabled.nrc_reactor_status && (
                  <>
                    <LegendIcon icon="vt-nuclear" color={nrcReactorStatusColor("full")} label="Full power" />
                    <LegendIcon icon="vt-nuclear" color={nrcReactorStatusColor("reduced")} label="Reduced power" />
                    <LegendIcon icon="vt-nuclear" color={nrcReactorStatusColor("outage")} label="Outage" />
                    <LegendIcon icon="vt-nuclear" color={nrcReactorStatusColor("unknown")} label="No reading today" />
                    <span className="vt-legend-note">NRC daily reactor status — mean of today's reported % power across a plant's units, not fuel type</span>
                  </>
                )}
                {enabled.faa_airports && (
                  <>
                    <LegendIcon icon="vt-airport" color={faaEventColor("ground_stop")} label="Ground Stop" />
                    <LegendIcon icon="vt-airport" color={faaEventColor("closure")} label="Airport Closure" />
                    <LegendIcon icon="vt-airport" color={faaEventColor("ground_delay")} label="Ground Delay Program" />
                    <LegendIcon icon="vt-airport" color={faaEventColor("delay")} label="Arrival/Departure Delay" />
                    <span className="vt-legend-note">FAA National Airspace System status — curated major-airport subset, snapshot only (not an event log)</span>
                  </>
                )}
                {enabled.border_waits && (
                  <>
                    <LegendIcon icon="vt-bordercrossing" color={borderDelayColor(0)} label="No Delay" />
                    <LegendIcon icon="vt-bordercrossing" color={borderDelayColor(15)} label="Wait ≤30 min" />
                    <LegendIcon icon="vt-bordercrossing" color={borderDelayColor(45)} label="Wait 31-60 min" />
                    <LegendIcon icon="vt-bordercrossing" color={borderDelayColor(90)} label="Wait 60+ min" />
                    <LegendIcon icon="vt-bordercrossing" color={borderDelayColor(null)} label="Not Published" />
                    <span className="vt-legend-note">CBP land-border wait times — worst currently published lane per crossing, hourly snapshot</span>
                  </>
                )}
                {enabled.coal_terminals && (
                  <>
                    {Object.keys(COAL_TERMINAL_TYPE_ICON).map((cls) => (
                      <LegendIcon key={cls} icon={COAL_TERMINAL_TYPE_ICON[cls]} color="#94a3b8" label={COAL_TERMINAL_TYPE_LABEL[cls]} />
                    ))}
                    <LegendIcon icon="vt-coalpile" color={coalTerminalStatusColor("Operating")} label="Status: Operating" />
                    <LegendIcon icon="vt-coalpile" color={coalTerminalStatusColor("Construction")} label="Status: Construction" />
                    <LegendIcon icon="vt-coalpile" color={coalTerminalStatusColor("Proposed")} label="Status: Proposed" />
                    <LegendIcon icon="vt-coalpile" color={coalTerminalStatusColor("Shelved")} label="Status: Shelved" />
                    <LegendIcon icon="vt-coalpile" color={coalTerminalStatusColor("Mothballed")} label="Status: Mothballed" />
                    <LegendIcon icon="vt-coalpile" color={coalTerminalStatusColor("Retired")} label="Status: Retired" />
                    <LegendIcon icon="vt-coalpile" color={coalTerminalStatusColor("Cancelled")} label="Status: Cancelled" />
                    <span className="vt-legend-note">Global Energy Monitor — Global Coal Terminals Tracker: shape = terminal role, color = lifecycle status. Off by default. No throughput or output claim.</span>
                  </>
                )}
                {enabled.iron_ore_mines && (
                  <>
                    {Object.keys(IRON_ORE_STATUS_LABEL).map((st) => (
                      <LegendIcon key={st} icon="vt-oremine" color={ironOreStatusColor(st)} label={IRON_ORE_STATUS_LABEL[st]} />
                    ))}
                    <span className="vt-legend-note">Global Energy Monitor — Global Iron Ore Mines Tracker: colour = lifecycle operating status. Off by default. No production or valuation claim.</span>
                  </>
                )}
                {enabled.iron_steel_plants && (
                  <>
                    {Object.keys(IRON_STEEL_TECH_LABEL).map((t) => (
                      <LegendIcon key={t} icon="vt-mill" color={ironSteelTechColor(t)} label={IRON_STEEL_TECH_LABEL[t]} />
                    ))}
                    <span className="vt-legend-note">Global Energy Monitor — Global Iron and Steel Tracker: colour = primary production technology, as catalogued. Off by default. No output or valuation claim.</span>
                  </>
                )}
                {enabled.chemicals && (
                  <>
                    {Object.keys(CHEMICAL_FEEDSTOCK_LABEL).map((f) => (
                      <LegendIcon key={f} icon="vt-flask" color={chemicalFeedstockColor(f)} label={CHEMICAL_FEEDSTOCK_LABEL[f]} />
                    ))}
                    <span className="vt-legend-note">Global Energy Monitor — Global Chemicals Inventory: colour = primary feedstock family, as catalogued. Off by default. No output or valuation claim.</span>
                  </>
                )}
                {enabled.lng_shipyards && (
                  <>
                    {Object.keys(LNG_SHIPYARD_COUNTRY_LABEL).map((t) => (
                      <LegendIcon key={t} icon="vt-shipyard" color={LNG_SHIPYARD_COUNTRY_COLOR[t as keyof typeof LNG_SHIPYARD_COUNTRY_COLOR]} label={LNG_SHIPYARD_COUNTRY_LABEL[t as keyof typeof LNG_SHIPYARD_COUNTRY_LABEL]} />
                    ))}
                    <span className="vt-legend-note">Global Energy Monitor — Global LNG Carrier Tracker: one point per SHIPBUILDING YARD, not a vessel position — colour = shipbuilder's country. Off by default. No output or valuation claim.</span>
                  </>
                )}
                {enabled.steel_raw_materials && (
                  <>
                    {STEEL_RAW_STOPS.map(([stop, color], i) => (
                      <span key={stop} className="vt-legend-chip">
                        <i style={{ background: color }} />
                        {i === STEEL_RAW_STOPS.length - 1 ? `≥ ${stop.toLocaleString()}` : `${stop.toLocaleString()}–${STEEL_RAW_STOPS[i + 1][0].toLocaleString()}`} kt/yr
                      </span>
                    ))}
                    <span className="vt-legend-chip"><i style={{ background: STEEL_RAW_ZERO }} /> Reports 0 mined</span>
                    <span className="vt-legend-chip"><i style={{ background: STEEL_RAW_NO_DATA }} /> No GEM record</span>
                    <span className="vt-legend-note">Global Energy Monitor — national met-coal/iron-ore balance sheet: colour = iron ore mined (ttpa), country-level accounting figure. Off by default. No forecast or trading signal.</span>
                  </>
                )}
              </div>
            </div>
          )}
          {(enabled.fires || enabled.surfacewater || enabled.forest || enabled.nightlights || enabled.aerosol || enabled.vegetation || enabled.soilmoisture || enabled.no2 || enabled.so2 || enabled.floods || enabled.firetemp || enabled.biomass || enabled.rivergauges || enabled.alerts || enabled.spaceweather || enabled.meteors || enabled.earthquakes || enabled.volcanoes || enabled.buoys || enabled.methane_plumes || enabled.coal_mine_features) && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">Environmental</div>
              <div className="vt-legend-items">
                {enabled.fires && (
                  <>
                    <LegendIcon icon="vt-fire" color={FIRE_CONFIDENCE_COLOR.high} label="Fire — High Confidence" />
                    <LegendIcon icon="vt-fire" color={FIRE_CONFIDENCE_COLOR.nominal} label="Fire — Nominal" />
                    <LegendIcon icon="vt-fire" color={FIRE_CONFIDENCE_COLOR.low} label="Fire — Low Confidence" />
                  </>
                )}
                {enabled.methane_plumes && (
                  <>
                    <LegendIcon icon="vt-plume" color={METHANE_MATCH_COLOR.oil_gas_extraction} label={METHANE_MATCH_LABEL.oil_gas_extraction} />
                    <LegendIcon icon="vt-plume" color={METHANE_MATCH_COLOR.coal_mine} label={METHANE_MATCH_LABEL.coal_mine} />
                    <LegendIcon icon="vt-plume" color={METHANE_MATCH_COLOR.unmatched} label={METHANE_MATCH_LABEL.unmatched} />
                    <span className="vt-legend-note">nearest catalogued GEM asset within 2km — a proximity fact, not a confirmed emissions attribution</span>
                  </>
                )}
                {enabled.coal_mine_features && (
                  <>
                    <LegendIcon icon={COAL_CATEGORY_ICON["mine boundary"]} color={COAL_GRADE_UNKNOWN_COLOR} label={COAL_CATEGORY_LABEL["mine boundary"]} />
                    <LegendIcon icon={COAL_CATEGORY_ICON["ventilation system"]} color={COAL_GRADE_UNKNOWN_COLOR} label={COAL_CATEGORY_LABEL["ventilation system"]} />
                    <LegendIcon icon={COAL_CATEGORY_ICON["degasification system"]} color={COAL_GRADE_UNKNOWN_COLOR} label={COAL_CATEGORY_LABEL["degasification system"]} />
                    <LegendIcon icon={COAL_CATEGORY_ICON.other} color={COAL_GRADE_UNKNOWN_COLOR} label={COAL_CATEGORY_LABEL.other} />
                    <LegendIcon icon={COAL_CATEGORY_ICON.other} color={COAL_GRADE_COLOR.Met} label="Coal grade: metallurgical" />
                    <LegendIcon icon={COAL_CATEGORY_ICON.other} color={COAL_GRADE_COLOR.Thermal} label="Coal grade: thermal" />
                    <LegendIcon icon={COAL_CATEGORY_ICON.other} color={COAL_GRADE_COLOR["Thermal & Met"]} label="Coal grade: thermal & met" />
                    <span className="vt-legend-note">symbol = mine feature category, colour = catalogued coal grade — Global Energy Monitor, no output/production claim</span>
                  </>
                )}
                {enabled.rivergauges && <LegendIcon icon="vt-gauge" color="#4d9fff" label="River Gauge (USGS)" />}
                {enabled.earthquakes && (
                  <>
                    <LegendIcon icon="vt-quake" color="#8bc34a" label="Quake M2.5-4" />
                    <LegendIcon icon="vt-quake" color="#ffd23f" label="Quake M4-5" />
                    <LegendIcon icon="vt-quake" color="#ff8c42" label="Quake M5-6" />
                    <LegendIcon icon="vt-quake" color="#ff3b3b" label="Quake M6+" />
                  </>
                )}
                {enabled.meteors && (
                  <>
                    <LegendIcon icon="vt-meteor" color="#7cc4ff" label="Meteor blast < 0.1 kt (common)" />
                    <LegendIcon icon="vt-meteor" color="#fbb24c" label="0.1 – 1 kt" />
                    <LegendIcon icon="vt-meteor" color="#ff5a6e" label="≥ 1 kt (rare; Hiroshima ≈ 15)" />
                    <span className="vt-legend-note">streak = direction of travel, drawn only when NASA publishes the velocity vector; size = flash brightness (log); recorded after the fact — not live</span>
                  </>
                )}
                {enabled.volcanoes && (
                  <>
                    <LegendIcon icon="vt-volcano" color={volcanoAlertColor("RED")} label="Volcano — Warning" />
                    <LegendIcon icon="vt-volcano" color={volcanoAlertColor("ORANGE")} label="Volcano — Watch" />
                    <LegendIcon icon="vt-volcano" color={volcanoAlertColor("YELLOW")} label="Volcano — Advisory" />
                    <span className="vt-legend-note">USGS elevated-alert volcanoes only (steady-state NORMAL volcanoes aren't in this feed); coordinates joined live from the Smithsonian GVP database — a marker missing its coordinate still counts toward totals but can't be placed</span>
                  </>
                )}
                {enabled.buoys && <LegendIcon icon="vt-buoy" color="#22d3ee" label="Ocean Buoy (NDBC)" />}
                {enabled.alerts && (
                  <>
                    {([["Extreme", "#ff3b3b"], ["Severe", "#ff8c42"], ["Moderate", "#ffd23f"], ["Minor", "#4d9fff"]] as const)
                      .map(([t, c]) => (
                        <span key={t} className="vt-legend-chip"><i style={{ background: c }} /> {t} Alert</span>
                      ))}
                  </>
                )}
                {enabled.spaceweather && (
                  <>
                    {([["Aurora 2–15%", "#1f8f4f"], ["15–35%", "#37d67a"], ["35–60%", "#ffd23f"], ["60%+", "#ff3b3b"]] as const)
                      .map(([t, c]) => (
                        <span key={t} className="vt-legend-chip"><i style={{ background: c }} /> {t}</span>
                      ))}
                    <span className="vt-legend-note">viewing-probability FORECAST (OVATION Prime model, NOAA SWPC) — not an observation</span>
                  </>
                )}
                {enabled.surfacewater && (
                  <>
                    {([["Rare", "#ffcccc"], ["Seasonal", "#8683ff"], ["Permanent", "#0000ff"]] as const)
                      .map(([t, c]) => (
                        <span key={t} className="vt-legend-chip"><i style={{ background: c }} /> {t} Water</span>
                      ))}
                    <span className="vt-legend-note">(1984–2021, JRC GSW)</span>
                  </>
                )}
                {enabled.forest && (
                  <>
                    <span className="vt-legend-chip"><i style={{ background: "#2e7d32" }} /> Forest Extent</span>
                    <span className="vt-legend-note">(2020 10m, JRC GFC2020)</span>
                  </>
                )}
                {enabled.nightlights && (
                  <>
                    <span className="vt-legend-chip"><i style={{ background: "#ffe873" }} /> Night Lights Radiance</span>
                    <span className="vt-legend-note">(daily, NASA GIBS/VIIRS — {nightlightsDate})</span>
                  </>
                )}
                {enabled.aerosol && (
                  <>
                    <span className="vt-legend-chip"><i style={{ background: "#c8842a" }} /> Aerosol Optical Depth</span>
                    <span className="vt-legend-note">(daily, NASA GIBS/MODIS — {aerosolDate})</span>
                  </>
                )}
                {enabled.vegetation && (
                  <>
                    <span className="vt-legend-chip"><i style={{ background: "#2e9e4a" }} /> Vegetation (NDVI)</span>
                    <span className="vt-legend-note">(8-day, NASA GIBS/VIIRS — {vegetationDate})</span>
                  </>
                )}
                {enabled.soilmoisture && (
                  <>
                    <span className="vt-legend-chip"><i style={{ background: "#2b6cb0" }} /> Soil Moisture (SMAP)</span>
                    <span className="vt-legend-note">(~6-day lag, NASA GIBS/SMAP — {soilmoistureDate})</span>
                  </>
                )}
                {enabled.no2 && (
                  <>
                    <span className="vt-legend-chip"><i style={{ background: "#e53e3e" }} /> NO₂ (TROPOMI)</span>
                    <span className="vt-legend-note">(daily, NASA GIBS/Sentinel-5P — {no2Date})</span>
                  </>
                )}
                {enabled.so2 && (
                  <>
                    <span className="vt-legend-chip"><i style={{ background: "#9c5fd6" }} /> SO₂ (OMPS, planetary boundary layer)</span>
                    <span className="vt-legend-note">(daily, NASA GIBS/OMPS-NOAA20 — {so2Date})</span>
                  </>
                )}
                {enabled.floods && (
                  <>
                    <span className="vt-legend-chip"><i style={{ background: "#1a4fa0" }} /> Flood/Water Extent</span>
                    <span className="vt-legend-note">(3-day, NASA GIBS/MODIS — {floodsDate})</span>
                  </>
                )}
                {enabled.firetemp && (
                  <>
                    <span className="vt-legend-chip"><i style={{ background: "#ff7a1a" }} /> Fire/Hotspot Temp (GOES-East)</span>
                    <span className="vt-legend-note">(~10-min, NASA GIBS/ABI — {firetempScanTime ? `${firetempScanTime} UTC` : "latest"})</span>
                  </>
                )}
                {enabled.biomass && (
                  <>
                    <span className="vt-legend-chip"><i style={{ background: "#6b8e23" }} /> Biomass Density (GEDI)</span>
                    <span className="vt-legend-note">(static, 2019-04 to 2023-03 mean, NASA GIBS/GEDI L4B)</span>
                  </>
                )}
              </div>
            </div>
          )}
          {enabled.radiation && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">Ambient Radiation</div>
              <div className="vt-legend-items">
                <LegendIcon icon="vt-radiation" color="#eef3fb" label="Gamma Monitor (exact location)" />
                <span className="vt-legend-chip"><i style={{ background: "rgba(74,222,128,0.35)", borderRadius: "50%" }} /> US Monitor — City-Area Circle</span>
                {RADIATION_BANDS.map((b) => (
                  <span key={b.label} className="vt-legend-chip"><i style={{ background: b.color }} /> {b.label}</span>
                ))}
                <span className="vt-legend-chip"><i style={{ background: RADIATION_CPM_COLOR }} /> CPM-only Station</span>
                <span className="vt-legend-note">(bands = display buckets, not thresholds; US circles span roughly the city's area — exact addresses not public)</span>
              </div>
            </div>
          )}
          {enabled.pfas && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">PFAS Drinking-Water Detections</div>
              <div className="vt-legend-items">
                <LegendIcon icon="vt-pfas" color="#eef3fb" label="Water System (service-area centroid)" />
                {PFAS_COUNT_BANDS.map((b) => (
                  <span key={b.label} className="vt-legend-chip"><i style={{ background: b.color }} /> {b.label}</span>
                ))}
                <span className="vt-legend-note">(color = count of distinct PFAS compounds detected, a fact — not a concentration or health-risk tier; EPA UCMR 5, 2023-2025 monitoring)</span>
              </div>
            </div>
          )}
          {enabled.cancerrates && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">County Cancer Rates</div>
              <div className="vt-legend-items">
                {CANCER_RATE_STOPS.map(([stop, color], i) => (
                  <span key={stop} className="vt-legend-chip">
                    <i style={{ background: color }} />
                    {i === 0 ? `< ${CANCER_RATE_STOPS[1][0]}` : i === CANCER_RATE_STOPS.length - 1 ? `≥ ${stop}` : `${stop}–${CANCER_RATE_STOPS[i + 1][0]}`}
                  </span>
                ))}
                <span className="vt-legend-chip"><i style={{ background: CANCER_RATE_NO_DATA }} /> No NCI record</span>
                <span className="vt-legend-note">(color = age-adjusted incidence rate per 100,000, NCI State Cancer Profiles 2018-2022 — a COUNTY-LEVEL AGGREGATE statistic, never a claim about any specific address or resident)</span>
              </div>
            </div>
          )}
          {enabled.superfund && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">EPA Superfund (NPL) Sites</div>
              <div className="vt-legend-items">
                <LegendIcon icon="vt-superfund" color="#eef3fb" label="Superfund Site" />
                <span className="vt-legend-chip"><i style={{ background: "#ef4444" }} /> NPL Site</span>
                <span className="vt-legend-chip"><i style={{ background: "#fb923c" }} /> Proposed NPL Site</span>
                <span className="vt-legend-chip"><i style={{ background: "#fbbf24" }} /> Partial NPL Deletion</span>
                <span className="vt-legend-chip"><i style={{ background: "#94a3b8" }} /> Deleted NPL Site</span>
                <span className="vt-legend-note">(EPA SEMS/NPL, public domain — location + status + Hazard Ranking System score as published; not a risk claim about any specific property)</span>
              </div>
            </div>
          )}
          {enabled.waterviolators && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">CWA Water Violators</div>
              <div className="vt-legend-items">
                <LegendIcon icon="vt-outfall" color="#eef3fb" label="Facility (NPDES permit)" />
                <span className="vt-legend-chip"><i style={{ background: "#ef4444" }} /> Effluent Violation</span>
                <span className="vt-legend-chip"><i style={{ background: "#f59e0b" }} /> Reporting Violation</span>
                <span className="vt-legend-chip"><i style={{ background: "#a78bfa" }} /> Schedule/Other Violation</span>
                <span className="vt-legend-chip"><i style={{ background: "#64748b" }} /> Not Currently in SNC</span>
                <span className="vt-legend-note">(EPA ECHO, public domain — facilities &gt;8/12 quarters in Clean Water Act noncompliance as EPA publishes them; not a water-safety claim about any location)</span>
              </div>
            </div>
          )}
          {enabled.nukefacilities && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">Nuclear Facilities</div>
              <div className="vt-legend-items">
                <LegendIcon icon="vt-nukefacility" color="#eef3fb" label="Fuel-cycle / Production Site" />
                {Object.entries(NUKE_FACILITY_COLOR).map(([cat, col]) => (
                  <span key={cat} className="vt-legend-chip"><i style={{ background: col }} /> {cat}</span>
                ))}
              </div>
            </div>
          )}
          {enabled.military_installations && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">Military installations</div>
              <div className="vt-legend-items">
                {["United States of America", "China", "Russia", "United Kingdom", "France", "India", "Other"].map((n) => (
                  <LegendIcon key={n} icon="vt-military"
                    color={n === "Other" ? militaryNationTint("zzz-other") : militaryNationTint(n)}
                    label={n === "United States of America" ? "United States" : n} />
                ))}
                <span className="vt-legend-note">colour = operator nation (reference palette, not a threat board) · shield symbols at low zoom, boundaries at high zoom · Officially published installation locations. Sources: US DoD open data, OpenStreetMap contributors (© OpenStreetMap contributors), and cited government publications. Reference geography only — current as of retrieval date; not operational information.</span>
              </div>
            </div>
          )}
          {enabled.nukeaccidents && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">Nuclear Accidents</div>
              <div className="vt-legend-items">
                <LegendIcon icon="vt-meltdown" color="#eef3fb" label="Accident / Incident Site" />
                <span className="vt-legend-chip"><i style={{ background: inesColor(7) }} /> INES 6–7 Major/Serious</span>
                <span className="vt-legend-chip"><i style={{ background: inesColor(4) }} /> INES 4–5 Accident</span>
                <span className="vt-legend-chip"><i style={{ background: inesColor(2) }} /> INES 1–3 Incident</span>
                <span className="vt-legend-chip"><i style={{ background: inesColor(null) }} /> Unrated (no INES catalogued)</span>
              </div>
            </div>
          )}
          {enabled.nucleartests && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">Nuclear Tests</div>
              <div className="vt-legend-items">
                {(Object.keys(NUKE_CLASS_ICON) as Array<keyof typeof NUKE_CLASS_ICON>).map((k) => (
                  <LegendIcon key={k} icon={NUKE_CLASS_ICON[k]} color="#eef3fb" label={NUKE_CLASS_LABEL[k]} />
                ))}
                {Object.entries(NUKE_COUNTRY_COLOR).map(([c, col]) => (
                  <span key={c} className="vt-legend-chip"><i style={{ background: col }} /> {
                    ({ USA: "USA", USSR: "USSR", FRANCE: "France", UK: "UK", CHINA: "China", INDIA: "India", PAKIST: "Pakistan" } as Record<string, string>)[c] || c
                  }</span>
                ))}
                <span className="vt-legend-chip"><i style={{ background: "rgba(253,224,71,0.6)" }} /> 5-psi Blast Estimate Ring</span>
                <span className="vt-legend-note">(ring = Glasstone–Dolan blast estimate, not fallout)</span>
              </div>
            </div>
          )}
          {(enabled.weather_temp || (enabled.weather_wind && windArrows)) && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">Fields</div>
              <div className="vt-legend-items">
                {enabled.weather_wind && windArrows && (
                  <LegendIcon icon="vt-wind-arrow" color="#eef3fb" label="Wind (Direction + kt)" />
                )}
                {enabled.weather_temp && (
                  <>
                    {([["-40", "#821692"], ["-20", "#208CEC"], ["0", "#23DDDD"],
                       ["10", "#C2FF28"], ["20", "#FFF028"], ["30+", "#FC8014"]] as const)
                      .map(([t, c]) => (
                        <span key={t} className="vt-legend-chip"><i style={{ background: c }} /> {tempUnitF ? `${Math.round(Number(t.replace("+", "")) * 9 / 5 + 32)}${t.includes("+") ? "+" : ""}°F` : `${t}°C`}</span>
                      ))}
                    <span className="vt-legend-note">(approx — amplified for dark basemap)</span>
                  </>
                )}
              </div>
            </div>
          )}
          {enabled["orbital_sats"] && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">Orbital</div>
              <SatFinder
                gp={orbitalGpRef.current}
                gpVersion={gpVersion}
                activeGroup={satGroup}
                groupCount={satGroupCount}
                orbitsOn={satGroupOrbits}
                arcInfo={satArcInfo}
                onFind={onFindSat}
                onGroup={applySatGroup}
                onOrbits={setSatGroupOrbits}
              />
              <div className="vt-legend-items">
                <span className="vt-legend-chip"><i style={{ background: "#4d9fff" }} /> LEO</span>
                <span className="vt-legend-chip"><i style={{ background: "#ffb840" }} /> MEO</span>
                <span className="vt-legend-chip"><i style={{ background: "#d973ff" }} /> GEO</span>
                <span className="vt-legend-chip">shape = type: ▣ payload · ▮ rocket body · ◆ debris · ● not yet identified</span>
                <span className="vt-legend-note">the FULL catalog live — near-earth SGP4 + deep-space SDP4 (GPS/GLONASS/Galileo/GEO comms included) · zoom below ~{fmtKm(MINI_MAX_CAM_KM)} camera altitude: the nearest CATALOGUED satellites render as 3D class forms (unidentified stay dots) · click one to identify + FOLLOW it — it zooms in, shows its full SGP4 orbit track, and keeps flying while you pan anywhere; drag frees the camera, the card's ✕ ends the focus · click empty ground for Starlink coverage there · fades out by city zoom (LOD) — zoom out to bring the sky back</span>
              </div>
            </div>
          )}
          {enabled.daynight && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">Day/Night</div>
              <div className="vt-legend-items">
                <span className="vt-legend-chip"><i style={{ background: "#020617" }} /> night side (right now)</span>
                <span className="vt-legend-note">terminator: computed ephemeris (Meeus low-precision) — display-grade, recomputed each minute; no feed. The Sun, Moon (real phase) and planets render in the sky itself — always on, real astronomy-engine ephemeris at true apparent size; tilt toward the horizon they're above to see them</span>
              </div>
            </div>
          )}
          {enabled.celestial_paths && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">Celestial paths</div>
              <div className="vt-legend-items">
                <span className="vt-legend-chip"><i style={{ background: "#f2d980" }} /> ecliptic</span>
                <span className="vt-legend-chip">body-colored lines = Moon/planet sky tracks</span>
                <span className="vt-legend-note">real ephemeris (astronomy-engine), sky frozen at the current sidereal time; segments below the horizon fade out — reference lines, not observations</span>
              </div>
            </div>
          )}
          {enabled.seafloor && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">Seafloor depth</div>
              <div className="vt-legend-items">
                {/* chips render from the SAME stops the map ramp uses
                    (lib/bathymetry — one source of truth), shallow → deep */}
                {[...BATHYMETRY_STOPS].reverse().map((s) => (
                  <span key={s.elevM} className="vt-legend-chip">
                    <i style={{ background: s.color }} /> {s.label}{s.depthM > 0 ? ` ~${fmtMeters(s.depthM)}` : ""}
                  </span>
                ))}
                <span className="vt-legend-note">chips decode OUR depth tint (drawn at low opacity); the dominant coloring + ridge texture beneath is GEBCO_2024 shaded relief (15 arc-sec) with its own depth palette — ship soundings + satellite-gravity interpolation; indicative depths, not for navigation · land shows GEBCO's hypsometric tint while drained · turn on Terrain (3D relief) to make the basins physically sink</span>
              </div>
            </div>
          )}
          {enabled.seafloor_confidence && (
            <div className="vt-legend-sec">
              <div className="vt-legend-sec-head">Seafloor mapping confidence</div>
              <div className="vt-legend-items">
                {/* rows + colors from the SAME GEBCO TID decode table the
                    map's color-relief expression uses (lib/seafloorV2) —
                    they can never drift apart */}
                {tidConfidenceLegend().map((row) => (
                  <span key={row.group} className="vt-legend-chip">
                    <i style={{ background: row.color }} /> {row.label}
                  </span>
                ))}
                {SEAFLOOR_V2_REGIONS.map((r) => {
                  const shares = seafloorConfShares[r.name];
                  return (
                    <span key={r.name} className="vt-legend-note">
                      {r.name}: {shares
                        ? Object.entries(shares).map(([g, v]) => `${Math.round(v * 1000) / 10}% ${g}`).join(" · ")
                        : "measured shares loading…"}
                    </span>
                  );
                })}
                <span className="vt-legend-note">{GEBCO_ATTRIBUTION}</span>
                <span className="vt-legend-note">{GEBCO_NOT_FOR_NAVIGATION} Regional coverage only — the dashed border draws the data's true extent; everywhere else is transparent (no data), never a guessed class.</span>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
});

export default function DataMapPage() {
  const mapContainer = useRef<HTMLDivElement>(null);
  const mapRef = useRef<any>(null);
  const glRef = useRef<any>(null);
  const sinceRef = useRef<Record<string, string>>({});
  // the view (the ask's bbox string) each cursor above was issued for
  const sinceViewRef = useRef<Record<string, string>>({});
  // EARTH TWIN E3 follow-up: hover tooltip for the 3D aircraft silhouettes
  // (altitude label on hover — deferred from the E3 polish slice). Updated
  // imperatively (direct style/text writes, no setState) so cursor movement
  // never triggers a React re-render of this large component.
  const airHoverTipRef = useRef<HTMLDivElement | null>(null);
  // ORBITAL O2: the satellite worker + GPU layer live across renders so the
  // enable/disable effect can tear both down cleanly (zero-cost-when-off).
  const satWorkerRef = useRef<Worker | null>(null);
  const placesDetach = useRef<(() => void) | null>(null);
  const satLayerRef = useRef<SatLayer | null>(null);
  // ORBITAL O3 (click-to-identify): the GP array the worker was initialized
  // with, kept index-aligned to the layer's position buffer per satWorker.ts's
  // INDEX ALIGNMENT contract — the picking effect resolves a click to an
  // index into this same array.
  const orbitalGpRef = useRef<GpRecord[] | null>(null);
  // EARTH TWIN A1: the registry-declared camera-altitude envelope for
  // orbital_sats, kept in a ref so the O2 effect's move handler always reads
  // the freshest registry value WITHOUT re-running (and tearing down) the
  // whole effect when the registry fetch lands.
  const orbitalLodRef = useRef<LodEnvelope | null>(null);
  // B1 fade-by-relevance (MARKER_LOD_TARGETS): current 0..1 LOD opacity per
  // surface-traffic feed id — the apply effect writes it, the feed ticks
  // read it so the panel honestly says WHY a hidden layer shows nothing
  // (A1 rail: opacity 0 must be surfaced, never silent).
  const markerLodOpRef = useRef<Record<string, number>>({});
  // registry override for those envelopes (same pattern as orbitalLodRef)
  const markerLodEnvRef = useRef<Record<string, LodEnvelope | null>>({});
  // ORBITAL O5 slice 1: the followed satellite (buffer index is stable —
  // the worker keeps ONE slot per GP record forever). null = not following.
  // O6-1 follow v2 + lock modes (human-refined): 'sat' pins the camera to
  // the CRAFT — rotate/tilt/zoom freely around it, it stays centered until
  // unpressed (drag never releases it); 'ground' pins the nadir and a drag
  // releases to free camera; null = free camera, focus persists until ✕.
  const satFollowRef = useRef<{ index: number; noradId: number; name: string | null; lockMode: "sat" | "ground" | null } | null>(null);
  // GUIDED CAMERA APPROACH (human 2026-07-20: "in orbit or inspect it
  // should zoom in more and keep the sat in view for any sat"): Inspect/
  // Orbit/Onboard used a one-shot easeTo toward where the craft WAS at
  // click time — the per-frame chase paused during the ease (isZooming
  // guard), so a fast LEO craft drifted off the ease's stale target. Now
  // the approach itself rides the chase: zoom/pitch interpolate per FRAME
  // while the center stays the LIVE propagated craft — the sat is pinned
  // through the whole zoom, exactly the reference-demo mechanic. Any user
  // camera input (wheel, ±, drag) cancels the approach and keeps the chase.
  const camApproachRef = useRef<{ z0: number; z1: number; p0: number; p1: number; t0: number; dur: number } | null>(null);
  const satArcLayerRef = useRef<ArcLayer | null>(null);
  // (the aircraft 3D trail's ArcLayer ref moved 2026-07-20: the flight
  // track now renders through lib/air/flightTrackLayer — see the FLIGHT
  // TRACK 3D state block; ArcLayer serves satellite orbit ribbons only)
  const stopSatFocusRef = useRef<(() => void) | null>(null);
  // O6-3 find & group: search focuses via the same path as a click; a group
  // filters the sky by writing the layer's own sentinel into non-members.
  const focusSatByIndexRef = useRef<((index: number) => void) | null>(null);
  const satGroupMaskRef = useRef<Uint8Array | null>(null);
  const satGroupInfoRef = useRef<{ label: string; count: number } | null>(null);
  // O8 (live report 2026-07-18): the last RAW worker tick buffer, BEFORE the
  // group sentinel copy. The worker always propagates the WHOLE sky (the
  // group chip is a display-only filter), so retaining the raw tick lets
  // (a) a chip change re-derive the layer buffer THIS frame instead of
  // waiting up to a full 1s tick, and (b) search/coverage read the full
  // catalog while the display stays filtered. Cost: one extra retained
  // Float32Array only while a filter is active (~340KB at 12k objects).
  const satRawPosRef = useRef<Float32Array | null>(null);
  const satRepushRef = useRef<(() => void) | null>(null);
  const [satGroup, setSatGroup] = useState<string | null>(null);
  const [satGroupOrbits, setSatGroupOrbits] = useState(false);
  const [satGroupCount, setSatGroupCount] = useState<number | null>(null);
  const [satArcInfo, setSatArcInfo] = useState<{ shown: number; total: number } | null>(null);
  const [gpVersion, setGpVersion] = useState(0);
  // O6-4: aircraft operator filter (broadcast callsign prefix, e.g. AAL*)
  const [airFilter, setAirFilter] = useState<string | null>(null);
  // O6 follow tools (human-requested): re-center lock, zoom-on-sat, ground-
  // spot marker — a minimizable cluster shown only while following.
  const [satFollowing, setSatFollowing] = useState(false);
  const [satLockMode, setSatLockMode] = useState<"sat" | "ground" | null>(null);
  const [satToolsMin, setSatToolsMin] = useState(false);
  const [showNadir, setShowNadir] = useState(false);
  const showNadirRef = useRef(false);
  useEffect(() => { showNadirRef.current = showNadir; }, [showNadir]);
  // O6 tools drag (human-requested round 7: "you cant move them around"):
  // the WHOLE cluster is the drag surface — the tiny grip glyph alone was
  // undiscoverable. Buttons stay buttons via the closest() guard; pointer
  // capture goes on the cluster so the drag survives leaving it. Direct
  // style mutation so a drag never re-renders the whole page component.
  const satToolsRef = useRef<HTMLDivElement | null>(null);
  const satToolsDrag = useRef<{ dx: number; dy: number } | null>(null);
  const onToolsDown = useCallback((e: React.PointerEvent) => {
    if ((e.target as Element).closest("button")) return; // buttons stay buttons
    const el = satToolsRef.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    satToolsDrag.current = { dx: e.clientX - r.left, dy: e.clientY - r.top };
    el.setPointerCapture?.(e.pointerId);
    e.preventDefault();
  }, []);
  const onToolsMove = useCallback((e: React.PointerEvent) => {
    const el = satToolsRef.current;
    const d = satToolsDrag.current;
    if (!el || !d) return;
    el.style.left = `${Math.max(4, Math.min(window.innerWidth - 70, e.clientX - d.dx))}px`;
    el.style.top = `${Math.max(48, Math.min(window.innerHeight - 46, e.clientY - d.dy))}px`;
    el.style.bottom = "auto";
    el.style.transform = "none"; // resting spot centers via translateX
  }, []);
  const onToolsUp = useCallback(() => { satToolsDrag.current = null; }, []);
  // INSPECT IS THE MAP (human, third repetition 2026-07-18: "i want that to
  // be part of the system not a separate thing so you can inspect as it
  // moves around the earth and see it on the map"). The O7 separate
  // free-orbit scene (lib/orbital/inspectScene) is RETIRED — the map-native
  // follow already orbits the craft itself (setCenterElevation puts the
  // camera center AT the craft: rotate/tilt orbit it, zoom approaches it)
  // over the live map, with the always-on celestial sky supplying the real
  // Sun/Moon context toward the horizon. inspectCraft() below is a single
  // ease into the close-orbit framing — same camera model, no mode switch,
  // the Earth keeps moving underneath. What the map camera structurally
  // cannot do (look fully AWAY from the ground, pitch past the horizon)
  // stays honestly out of scope rather than living in a disconnected scene
  // the human rejected.
  // ONE ENTRY POINT (human 2026-07-19 Space View brief FIX 2, superseding
  // the 2026-07-18 §3 overlay decision): the SEPARATE ephemeris overlay
  // (lib/orbital/followCamera) is DELETED — "the craft renders in the SAME
  // scene/camera as the real map". inspectCraft() below IS the single
  // Inspect action: close-orbit ease + sat lock in the live map, over real
  // imagery with every active layer intact; the card's ✕ releases back to
  // the free map (stopFollow). Close zoom can't lose the craft — the model
  // scales to MODEL_MAX_PIXELS (1600) with no high-zoom cull, and the
  // per-frame smooth follow keeps camera + model riding the real SGP4 arc.
  const inspectCraft = useCallback(() => {
    const map = mapRef.current;
    const f = satFollowRef.current;
    if (!map || !f) return;
    const t = followTarget(satLayerRef.current?.getPositions() ?? null, f.index);
    if (!t) return;
    // ensure the craft-centered lock so the approach orbits the craft
    if (f.lockMode !== "sat") { f.lockMode = "sat"; setSatLockMode("sat"); }
    const altKmNow = t.altKm;
    // ZOOM WAY IN (human 2026-07-20): LEO targets zoom 9 — the model climbs
    // its px curve toward the MODEL_MAX_PIXELS (1600) ceiling and fills the
    // frame like the reference demo (the old 6.5 reached ~440px). Safe at
    // any speed because the guided approach keeps the craft pinned center
    // every frame. Higher orbits park just above their own shell.
    const zoom = altKmNow < 3000 ? 9
      : zoomForCameraAltitudeKm(altKmNow * 1.8, t.latDeg,
          map.getCanvas()?.height ?? 900,
          (map as any).getVerticalFieldOfView?.(), 65);
    camApproachRef.current = {
      z0: map.getZoom() ?? 0, z1: zoom,
      p0: map.getPitch() ?? 0, p1: 65,
      t0: performance.now(), dur: 1600,
    };
  }, []);
  // ORBIT / ONBOARD as IN-MAP modes (human 2026-07-20: "the other functions
  // of orbit or onboard need to be in the same place as the inspect button
  // and work") — the old overlay's two views, rebuilt on the live map:
  // ORBIT re-frames to the standard follow view (craft centered, camera
  // parked at 2.3× its altitude — drag/tilt then orbit the moving craft);
  // ONBOARD rides the craft's own viewpoint: ground lock on the nadir,
  // top-down, camera altitude ≈ the craft's real altitude — you see the
  // ground the craft sees, gliding with it per frame.
  const orbitCraft = useCallback(() => {
    const map = mapRef.current;
    const f = satFollowRef.current;
    if (!map || !f) return;
    const t = followTarget(satLayerRef.current?.getPositions() ?? null, f.index);
    if (!t) return;
    if (f.lockMode !== "sat") { f.lockMode = "sat"; setSatLockMode("sat"); }
    const altKmNow = t.altKm;
    // closer than the old framing (human: "it should zoom in more and keep
    // the sat in view") — camera parks at 1.6× the craft's altitude with a
    // working tilt, guided per frame so the craft never leaves center.
    const frameZoom = zoomForCameraAltitudeKm(
      Math.max(altKmNow * 1.6, 500), t.latDeg,
      map.getCanvas()?.height ?? 900,
      (map as any).getVerticalFieldOfView?.(), 45);
    const zoom = altKmNow < 3000 ? Math.min(frameZoom, 7.5) : Math.min(frameZoom, 1.2);
    camApproachRef.current = {
      z0: map.getZoom() ?? 0, z1: zoom,
      p0: map.getPitch() ?? 0, p1: 45,
      t0: performance.now(), dur: 1400,
    };
  }, []);
  const onboardCraft = useCallback(() => {
    const map = mapRef.current;
    const f = satFollowRef.current;
    if (!map || !f) return;
    const t = followTarget(satLayerRef.current?.getPositions() ?? null, f.index);
    if (!t) return;
    if (f.lockMode !== "ground") { f.lockMode = "ground"; setSatLockMode("ground"); }
    const zoom = zoomForCameraAltitudeKm(
      Math.max(t.altKm, 120), t.latDeg,
      map.getCanvas()?.height ?? 900,
      (map as any).getVerticalFieldOfView?.(), 0);
    camApproachRef.current = {
      z0: map.getZoom() ?? 0, z1: zoom,
      p0: map.getPitch() ?? 0, p1: 0,
      t0: performance.now(), dur: 1600,
    };
  }, []);
  // CONTINUOUS SPACE FRAME (human-approved 2026-07-18 — the third "no
  // separate scenes" directive, same precedent as INSPECT IS THE MAP above):
  // the O6-7 separate solar-system scene (lib/celestial/solarView) is
  // RETIRED. Past the globe's zoom floor the LIVE MAP CANVAS itself becomes
  // the Earth inside lib/celestial/spaceFrame — it keeps rendering (layers,
  // terminator and all) while a per-frame CSS pose (translate/scale/opacity,
  // computed by the frame) shrinks it into a true-scale star-space frame;
  // when Earth's disc drops under the fade band a live-shaded impostor
  // (real terminator) crossfades in. Zooming back through the seam hands the
  // camera to MapLibre at the zoom floor — the exact reverse of entry, no
  // chip, no flash, no easeTo. Real ephemeris positions and sizes
  // everywhere; the camera does the compressing.
  const spaceActiveRef = useRef(false);
  const spaceHandleRef = useRef<import("@/lib/celestial/spaceFrame").SpaceFrameHandle | null>(null);
  const spaceCleanupRef = useRef<(() => void) | null>(null);
  const [spaceActive, setSpaceActive] = useState(false);
  const exitSpaceRef = useRef<() => void>(() => {});
  const exitSpace = useCallback(() => {
    if (!spaceActiveRef.current) return;
    spaceActiveRef.current = false;
    setSpaceActive(false);
    setSpaceFocus(null); // body card never outlives the space view
    setSpaceSite(null); // site card neither
    const container = mapContainer.current;
    const handle = spaceHandleRef.current;
    spaceHandleRef.current = null;
    spaceCleanupRef.current?.();
    spaceCleanupRef.current = null;
    // dispose releases the map canvas pose (applyEarthAnchor(null) resets
    // transform/opacity) — at the seam that is a visual no-op: scale is
    // already 1, opacity already 1
    try { handle?.dispose(); } catch {}
    container?.classList.remove("vt-space-active");
    const map = mapRef.current;
    if (map) {
      // NOT "keyboard": the map is created keyboard:false (the nav cluster
      // owns the keys); re-enabling it here made arrows/+/- double-fire
      // after one space round-trip
      for (const h of ["scrollZoom", "dragPan", "dragRotate", "doubleClickZoom", "touchZoomRotate"] as const) {
        try { (map as any)[h]?.enable(); } catch {}
      }
      // NO easeTo: the frame lands exactly at the zoom floor, above the
      // hemisphere you flew home over — the next wheel-in keeps zooming.
      // Re-entry hysteresis is the wheel accumulator itself (≥60 deltaY).
    }
  }, []);
  useEffect(() => { exitSpaceRef.current = exitSpace; }, [exitSpace]);
  const enterSpace = useCallback(async (entry?: { nudgeDeltaY?: number }) => {
    const map = mapRef.current;
    const container = mapContainer.current;
    if (!map || !container || spaceActiveRef.current) return;
    spaceActiveRef.current = true;
    bmark("space-enter", { zoom: (() => { try { return Number(map.getZoom().toFixed(2)); } catch { return null; } })() });
    try {
      // lazy: the map bundle grows by nothing until a user actually leaves Earth
      const { mountSpaceFrame } = await import("@/lib/celestial/spaceFrame");
      // the seam reads Earth's disc from the GLOBE — flip mercator first
      try {
        if (((map as any).getProjection?.() || {}).type !== "globe" && typeof (map as any).setProjection === "function") {
          (map as any).setProjection({ type: "globe" });
        }
      } catch {}
      // the anchor assumes the map's own north-up, top-down drawing (the
      // frame's axis-referenced camera keeps roll at 0 — tested contract)
      try { if (map.getBearing() !== 0 || map.getPitch() !== 0) map.jumpTo({ bearing: 0, pitch: 0 }); } catch {}
      const mapCanvas = container.querySelector(".maplibregl-canvas") as HTMLElement | null;
      const axis = getTimeAxis();
      const handle = mountSpaceFrame(container, {
        // B3: the ONE simulation clock is the frame's time source (at 1×
        // realtime simNow() === Date.now() bit-exactly — no behavior
        // change); a historical Time Machine instant still overrides
        // (archive replay wins over the sim clock, the E1 contract).
        timeMs: axis.mode === "historical" ? axis.atMs : simNow(),
        // B2: layout scale from the persisted preference (VISIBLE default);
        // labels/scale bar stay true regardless — layout only
        scale: getCelestialScale(),
        // B3: orbit-ellipse polylines per the persisted toggle
        orbitPaths: getOrbitPathsPref(),
        apolloSites: getApolloSitesPref(),
        // B6: enter with the persisted lighting mode (the frame defaulted to
        // the same pref internally; passing it explicitly keeps entry state
        // and the live subscription below reading ONE source)
        realisticLighting: getRealisticLightingPref(),
        // 2026-07-18 scene toggles (persisted): panorama/grid/trails/labels
        milkyWay: getMilkyWayPref(),
        eclipticGrid: getEclipticGridPref(),
        lockHorizon: getLockHorizonPref(),
        motionTrails: getMotionTrailsPref(),
        bodyLabels: getBodyLabelsPref(),
        // the footer's "time ×N" reads the ONE sim clock's rate (display
        // only — the frame never owns time)
        getTimeRate: () => getSimClock().rate,
        // body card: fly-to opens it, release/fly-home closes it
        onFocusBody: (id) => setSpaceFocus(id),
        onFocusSite: (id) => setSpaceSite(id),
        getMapSeam: () => {
          const c = map.getCenter();
          return { zoom: map.getZoom(), minZoom: map.getMinZoom(), centerLatDeg: c.lat, centerLonDeg: c.lng };
        },
        applyEarthAnchor: (a) => {
          if (!mapCanvas) return;
          if (a === null) {
            // release (dispose): hand the untouched canvas back to MapLibre
            mapCanvas.style.transform = "";
            mapCanvas.style.opacity = "";
            mapCanvas.style.transformOrigin = "";
            return;
          }
          if (!a.visible) { mapCanvas.style.opacity = "0"; return; }
          mapCanvas.style.transformOrigin = "center center";
          mapCanvas.style.transform =
            `translate(${a.dxPx}px, ${a.dyPx}px) rotate(${a.rollDeg}deg) scale(${a.scale})`;
          mapCanvas.style.opacity = String(a.opacity);
        },
        // hemisphere alignment: the live map always shows Earth's face that
        // looks at the camera (throttled inside the frame; ±85 pre-clamped)
        recenterMap: (latDeg, lonDeg) => { try { map.jumpTo({ center: [lonDeg, latDeg] }); } catch {} },
        onExitToMap: () => exitSpaceRef.current(),
      });
      spaceHandleRef.current = handle;
      (window as any).__vtSpace = handle; // harness seam (prod-inert, like __vtMap)
      // while active: the time axis drives the ephemeris (the scrubber is a
      // planetarium), units repaint labels; live mode ticks 60s (Moon ≈ 0.5'/min)
      const offAxis = subscribeTimeAxis(() => {
        const a = getTimeAxis();
        try { handle.setTime(a.mode === "historical" ? a.atMs : simNow()); } catch {}
      });
      const offUnits = subscribeUnits(() => { try { handle.render(); } catch {} });
      // B2: panel slider/preset changes re-flow the space layout live
      const offScale = subscribeCelestialScale(() => { try { handle.setScale(getCelestialScale()); } catch {} });
      // B3: orbit-paths toggle applies live
      const offOrbits = subscribeOrbitPathsPref(() => { try { handle.setOrbitPaths(getOrbitPathsPref()); } catch {} });
      // Apollo landing-site markers toggle applies live (2026-08-12)
      const offApollo = subscribeApolloSitesPref(() => { try { handle.setApolloSites(getApolloSitesPref()); } catch {} });
      // B6 realistic-lighting toggle applies live to EVERY body (2026-08-13)
      const offRealistic = subscribeRealisticLightingPref(() => { try { handle.setRealisticLighting(getRealisticLightingPref()); } catch {} });
      // 2026-07-18 scene toggles apply live while mounted
      const offGalaxy = subscribeMilkyWayPref(() => { try { handle.setMilkyWay(getMilkyWayPref()); } catch {} });
      const offGrid = subscribeEclipticGridPref(() => { try { handle.setEclipticGrid(getEclipticGridPref()); } catch {} });
      const offLock = subscribeLockHorizonPref(() => { try { handle.setLockHorizon(getLockHorizonPref()); } catch {} });
      const offTrails = subscribeMotionTrailsPref(() => { try { handle.setMotionTrails(getMotionTrailsPref()); } catch {} });
      const offLabels = subscribeBodyLabelsPref(() => { try { handle.setBodyLabels(getBodyLabelsPref()); } catch {} });
      const iv = window.setInterval(() => {
        if (getTimeAxis().mode === "live") { try { handle.setTime(simNow()); } catch {} }
      }, 60_000);
      // B3 TIME WARP: at rates > 1× the sky visibly moves (1 day/s sweeps
      // the Moon's whole orbit in ~27 s) — drive the frame per-frame while
      // warped; at 1×/paused the 60 s tick above is exactly the pre-B3
      // cadence (no rAF loop mounted, idle frames stay free).
      let warpRaf = 0;
      const warpLoop = (): void => {
        warpRaf = 0;
        if (getSimClock().rate <= 1 || getTimeAxis().mode !== "live") return;
        try { handle.setTime(simNow()); } catch {}
        warpRaf = requestAnimationFrame(warpLoop);
      };
      const armWarp = (): void => {
        if (!warpRaf && getSimClock().rate > 1 && getTimeAxis().mode === "live") {
          warpRaf = requestAnimationFrame(warpLoop);
        }
      };
      const offSim = subscribeSimClock(() => {
        const a = getTimeAxis();
        try { handle.setTime(a.mode === "historical" ? a.atMs : simNow()); } catch {}
        armWarp();
      });
      armWarp(); // entering space while already warped keeps time flowing
      spaceCleanupRef.current = () => {
        offAxis(); offUnits(); offScale(); offOrbits(); offSim();
        offGalaxy(); offGrid(); offLock(); offTrails(); offLabels();
        // offApollo was created at mount but never released (leak: every
        // enter/exit of the space view orphaned a listener that then called
        // into a disposed handle). Released here with the new lighting
        // subscription — same statement, same lifetime as its siblings.
        offApollo(); offRealistic();
        window.clearInterval(iv);
        if (warpRaf) { cancelAnimationFrame(warpRaf); warpRaf = 0; }
        try { delete (window as any).__vtSpace; } catch {}
      };
      container.classList.add("vt-space-active");
      for (const h of ["scrollZoom", "dragPan", "dragRotate", "doubleClickZoom", "touchZoomRotate", "keyboard"] as const) {
        try { (map as any)[h]?.disable(); } catch {}
      }
      // the space frame owns the camera — an active flight follow (or a
      // click-frame ease about to arm one) must hand it over, exactly like
      // the sat locks; otherwise the follow recenter fights the frame
      pendingFollowRef.current = null;
      if (flightFollowRef.current) { flightFollowRef.current = false; setFlightFollow(false); }
      setSpaceActive(true);
      // continuity: the triggering gesture's momentum carries into the frame
      // — the accumulated wheel/pinch delta or one button/key step (B1: no
      // entry button exists; every zoom input rides the same seam)
      if (entry?.nudgeDeltaY) handle.nudgeZoom(entry.nudgeDeltaY);
    } catch {
      // degrade, never break: the map stays fully usable
      spaceActiveRef.current = false;
      spaceCleanupRef.current?.();
      spaceCleanupRef.current = null;
      try { container.classList.remove("vt-space-active"); } catch {}
    }
  }, []);
  // O5-2b: the on-map 3D form layer for the followed satellite (one instance,
  // same lifecycle as satLayerRef).
  const satModelLayerRef = useRef<SatModelLayer | null>(null);
  // Pillar-6 cross-tie cache: generating capacity near each river gauge, keyed
  // by USGS site, populated when the rivergauges layer loads so the gauge-click
  // detail can surface the exposed plants without a network round-trip on click.
  const riverPlantsRef = useRef<Record<string, any>>({});
  const [layers, setLayers] = useState<LayerMeta[]>([]);
  // A1 view memory: read once per mount (an in-app return to the map gets the
  // latest saved view, not the one from the page's first load).
  const [bootView] = useState(() => bootMapView(readMapView(BOOT_STORE), { allOff: ALL_OFF, safe: BOOT_SAFE }));
  const [enabled, setEnabled] = useState<Record<string, boolean>>(bootView.layers);
  const [runtime, setRuntime] = useState<Record<string, { status: RuntimeStatus; count?: number; note?: string }>>({});
  const [mapReady, setMapReady] = useState(false);
  // v2.4 load-perf: heavy default-on layers (registry data, pollers) mount
  // AFTER the map's first idle so the base map + aircraft win the initial
  // network/CPU contention. Safety timeout keeps a tile-erroring session
  // from never mounting them.
  const [mapSettled, setMapSettled] = useState(false);
  const [mapError, setMapError] = useState<string | null>(null);
  // BOOT HEALTH + HEARTBEAT. Two separate jobs, deliberately not conflated:
  //  · the 20s wall-clock timer declares the BOOT healthy. It must not depend on
  //    map "idle" — tiles can be slow or fail entirely (they never load at all in
  //    the CI sandbox), and a boot that never completes would falsely look like a
  //    crash on every subsequent load and pin the user in reduced mode forever.
  //  · the heartbeat records that a HEALTHY session was still alive N seconds in,
  //    so a late death (the reported OOM hit ~190s) is still reportable without
  //    triggering safe mode, which is only for start-up loops.
  //  · the marker is armed exactly while a map is starting: this effect arms it
  //    (a direct load already armed it at module evaluation; opening the map
  //    from another page of the app arms it here), and leaving the map inside
  //    the app is a navigation — no marker and no heartbeat are left behind to
  //    accuse the next visit. pagehide is handled for every page (lib/bootWatch.ts).
  useEffect(() => {
    BOOT_MAP_MOUNTED = true;
    armBoot(BOOT_STORE, BOOT_STARTED_AT, BOOT_REPORT.bootId);
    bmark("map-mount");
    const healthy = window.setTimeout(() => { bootComplete(BOOT_STORE); bmark("healthy"); }, BOOT_HEALTHY_MS);
    const beat = window.setInterval(
      () => heartbeat(BOOT_STORE, Date.now() - BOOT_STARTED_AT, BOOT_LAST_STEP), 5_000);
    return () => {
      window.clearTimeout(healthy);
      window.clearInterval(beat);
      BOOT_MAP_MOUNTED = false;
      closeCleanly(BOOT_STORE);
    };
  }, []);
  // W1 always-on celestial sky: handle + readiness (the paths toggle effect
  // must re-run once the async mount lands).
  const celestialRef = useRef<any>(null);
  const [celestialReady, setCelestialReady] = useState(false);
  // W2 debug flag — evaluated once; when false the FpsChip (and its rAF
  // loop) never mounts.
  const [fpsDebug] = useState<boolean>(() => {
    try {
      return new URLSearchParams(window.location.search).has("fps") ||
        window.localStorage?.getItem("vt-fps") === "1";
    } catch { return false; }
  });
  // §6 long-task watchdog: observe >50ms main-thread blocks for the page's
  // lifetime (dev / ?lt only — longTaskWatchdogArmed gates, so prod mounts
  // nothing and pays nothing).
  useEffect(() => {
    if (!longTaskWatchdogArmed()) return;
    return startLongTaskWatchdog();
  }, []);
  // layers panel open/collapsed state is REMEMBERED on desktop (layout
  // memory, human 2026-07-20); phones keep collapsed-by-default
  const [panelOpen, setPanelOpen] = useState<boolean>(() => {
    if (typeof window === "undefined") return true;
    if (window.innerWidth < 768) return false;
    const saved = getPanelPrefs("layers-panel").min;
    return saved == null ? true : !saved;
  });
  // Legend v3: collapsible as one unit so it never fights the panel for
  // space — open on desktop, collapsed on phone by default.
  // history time machine (shared): scrub 1900 -> now across every history
  // layer (nuclear tests 1945-98, earthquakes 1900+). Filters run on the GPU
  // so dragging is glitch-free (no refetch — one setFilter per tick per layer).
  const [histYear, setHistYear] = useState(HIST_MAX_YEAR);
  const [histPlay, setHistPlay] = useState(false);
  const [legendOpen, setLegendOpen] = useState<boolean>(() => {
    const saved = getPanelPrefs("legend-float").min;
    if (saved != null) return !saved;
    return typeof window !== "undefined" ? window.innerWidth >= 768 : true;
  });
  // collapse state persists (panelLayout min flag), spot remembered via drag
  const setLegendOpenPersist: React.Dispatch<React.SetStateAction<boolean>> = useCallback((v) => {
    setLegendOpen((prev) => {
      const next = typeof v === "function" ? (v as (p: boolean) => boolean)(prev) : v;
      savePanelPrefs("legend-float", { min: !next });
      return next;
    });
  }, []);
  const legendFloatRef = useRef<HTMLDivElement | null>(null);
  const legendDrag = useMemo(
    () => panelDragProps("legend-float", () => legendFloatRef.current, () => false,
      { defaultOrigin: "bottom left" }),
    [],
  );
  useEffect(() => {
    const el = legendFloatRef.current;
    if (el && !applyPanelPos(el, "legend-float")) clearPanelPos(el);
  }, [legendOpen, mapReady]);
  // WHEEL PASS-THROUGH (2026-08-13 live report: "i cant see space it wont
  // let me zoom out" — the legend's overflow body swallowed every wheel
  // over its 272px × 46vh box, so zooming with the cursor there did
  // nothing). Nested-scroll convention: the legend scrolls only while it
  // CAN (nestedScrollConsumes); otherwise the event is re-dispatched onto
  // the map canvas — same deltas, same cursor anchor — so map zoom (and
  // the space-entry seam accumulator listening above it) work everywhere.
  // Native non-passive listener: React root wheel handlers are passive
  // and cannot preventDefault.
  useEffect(() => {
    const el = legendFloatRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      const body = el.querySelector(".vt-legend-body") as HTMLElement | null;
      if (body && nestedScrollConsumes(body.scrollTop, body.clientHeight, body.scrollHeight, e.deltaY)) return;
      e.preventDefault();
      e.stopPropagation();
      const canvas = document.querySelector(".maplibregl-canvas");
      canvas?.dispatchEvent(new WheelEvent("wheel", {
        deltaY: e.deltaY, deltaX: e.deltaX, deltaMode: e.deltaMode,
        clientX: e.clientX, clientY: e.clientY,
        ctrlKey: e.ctrlKey, bubbles: true, cancelable: true,
      }));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [mapReady, spaceActive]);
  // Celestial v2 B2: the CELESTIAL panel section's view of the persisted
  // scale state. Store-of-record is lib/celestial/scaleModel.ts (localStorage
  // — the vt-units pattern); the space frame subscribes separately inside
  // enterSpace, so slider moves re-flow the layout live when it's mounted
  // and simply persist when it isn't.
  const [celScale, setCelScaleView] = useState(getCelestialScale());
  useEffect(() => subscribeCelestialScale(() => setCelScaleView(getCelestialScale())), []);
  // Celestial v2 B3: the panel's view of the ONE simulation clock + the
  // orbit-paths toggle (stores of record: lib/celestial/simClock.ts —
  // deliberately NOT persisted, reload returns to live — and orbitPath.ts).
  const [simSt, setSimSt] = useState(getSimClock());
  useEffect(() => subscribeSimClock(() => setSimSt(getSimClock())), []);
  // the honest offset chip's "+3h 12m" grows while warped — re-render 1 Hz,
  // only while simulated ≠ real (costs nothing at realtime)
  const [, setSimChipTick] = useState(0);
  const simIsReal = isRealtime(simSt);
  useEffect(() => {
    if (simIsReal) return;
    const iv = window.setInterval(() => setSimChipTick((v) => v + 1), 1000);
    return () => window.clearInterval(iv);
  }, [simIsReal]);
  const [celOrbits, setCelOrbitsView] = useState(getOrbitPathsPref());
  useEffect(() => subscribeOrbitPathsPref(() => setCelOrbitsView(getOrbitPathsPref())), []);
  const [celApollo, setCelApolloView] = useState(getApolloSitesPref());
  useEffect(() => subscribeApolloSitesPref(() => setCelApolloView(getApolloSitesPref())), []);
  const [celRealistic, setCelRealisticView] = useState(getRealisticLightingPref());
  useEffect(() => subscribeRealisticLightingPref(() => setCelRealisticView(getRealisticLightingPref())), []);
  // SPACE VIEW VISUAL UPGRADE (2026-07-18): the scene toggles' panel view
  // (stores of record in lib/celestial/spaceAssets.ts — persisted).
  const [celGalaxy, setCelGalaxyView] = useState(getMilkyWayPref());
  useEffect(() => subscribeMilkyWayPref(() => setCelGalaxyView(getMilkyWayPref())), []);
  const [celGrid, setCelGridView] = useState(getEclipticGridPref());
  useEffect(() => subscribeEclipticGridPref(() => setCelGridView(getEclipticGridPref())), []);
  const [celLock, setCelLockView] = useState(getLockHorizonPref());
  useEffect(() => subscribeLockHorizonPref(() => setCelLockView(getLockHorizonPref())), []);
  const [celTrails, setCelTrailsView] = useState(getMotionTrailsPref());
  useEffect(() => subscribeMotionTrailsPref(() => setCelTrailsView(getMotionTrailsPref())), []);
  const [celLabels, setCelLabelsView] = useState(getBodyLabelsPref());
  useEffect(() => subscribeBodyLabelsPref(() => setCelLabelsView(getBodyLabelsPref())), []);
  // the space frame's focused body → the body info card (reference
  // #bodycard). Focus comes from the frame's onFocusBody; the card's
  // values re-read every second while open (live true distances).
  const [spaceFocus, setSpaceFocus] = useState<string | null>(null);
  // Apollo landing-site card (2026-08-12): follows the frame's onFocusSite
  const [spaceSite, setSpaceSite] = useState<string | null>(null);
  const [spaceCard, setSpaceCard] = useState<import("@/lib/celestial/spaceFrame").BodyCardInfo | null>(null);
  useEffect(() => {
    if (!spaceActive || !spaceFocus) { setSpaceCard(null); return; }
    const read = (): void => {
      try { setSpaceCard(spaceHandleRef.current?.getBodyCard(spaceFocus) ?? null); } catch { /* frame gone */ }
    };
    read();
    const iv = window.setInterval(read, 1000);
    return () => window.clearInterval(iv);
  }, [spaceActive, spaceFocus]);
  // collapsed by default, like every non-base/live panel group
  const [celOpen, setCelOpen] = useState(false);
  // "Dashboards & data" (Workstream C item 2): the page launchers' one group
  // at the bottom of the layers panel — collapsed on every visit.
  const [dashOpen, setDashOpen] = useState(false);
  const [showRawInfo, setShowRawInfo] = useState(false);
  const [detail, setDetailState] = useState<Detail | null>(null);
  // LOCATION DOSSIER hazard radius (client toggle — see HAZARD_RADIUS_PRESETS_KM
  // above). One shared setting across cards, like unitSystem, not per-card:
  // switching radius mid-session is a search-breadth preference, not a
  // per-entity fact worth resetting on every new click.
  const [dossierRadiusKm, setDossierRadiusKm] = useState(HAZARD_RADIUS_KM_DEFAULT);
  // TAP-AWAY DISMISS (2026-07-18 directive §1: "Dismiss via ✕, tap-away, and
  // Esc"): every setDetail bumps a sequence counter, so a map-click listener
  // can tell "some layer handler claimed this click" (seq moved — MapLibre
  // fires all click handlers synchronously) from "nothing claimed it" (seq
  // unchanged → close the open card) WITHOUT wrapping 40+ call sites.
  const detailSeqRef = useRef(0);
  const detailRef = useRef<Detail | null>(null);
  const setDetail = useCallback((v: React.SetStateAction<Detail | null>) => {
    detailSeqRef.current++;
    setDetailState(v);
  }, []);
  useEffect(() => { detailRef.current = detail; }, [detail]);
  const applySatGroup = useCallback((key: string | null) => {
    const gp = orbitalGpRef.current;
    const mask = key && gp ? groupMask(gp, key) : null;
    const count = mask ? maskCount(mask) : null;
    // O8 TAKE-ME-THERE (live report 2026-07-18: the ISS chip "does not send
    // you to the satellite and it's hard to find"): a group that resolves to
    // exactly ONE catalog object (ISS after the station collapse) is a
    // shortcut, not a filter — do what searching it does: end the old
    // focus/card and any active filter, then focus + follow + zoom. Multi-
    // object groups keep the filter behavior (and the finder lists their
    // members as the click path).
    if (mask && count === 1 && focusSatByIndexRef.current) {
      setSatGroup(null);
      setSatGroupOrbits(false);
      setSatGroupCount(null);
      satGroupMaskRef.current = null;
      satGroupInfoRef.current = null;
      satRepushRef.current?.(); // clear any prior filter THIS frame — the focus below reads the buffer
      stopSatFocusRef.current?.();
      setDetail(null);
      focusSatByIndexRef.current(mask.indexOf(1));
      return;
    }
    setSatGroup(key);
    setSatGroupOrbits(false);
    satGroupMaskRef.current = mask;
    setSatGroupCount(count);
    satGroupInfoRef.current = mask && key
      ? { label: SAT_GROUPS.find((g) => g.key === key)?.label ?? key, count: count ?? 0 }
      : null;
    // O8: the filter applies/clears THIS frame (re-derives the layer buffer
    // from the retained raw tick) — not on the next 1Hz worker tick.
    satRepushRef.current?.();
  }, []);
  // O6-3 SatFinder entrance (search hits + group-member list), hardened by
  // two live-report fixes: (2026-07-16) searching while an old focus card
  // was open left the STALE card up — hard-swap: end the old focus, drop
  // the old card, then focus fresh. (2026-07-18) SEARCH OVERRIDES FILTER:
  // the finder searches the FULL catalog, so a hit OUTSIDE the active group
  // chip clears the filter first — otherwise the target's buffer slot is
  // sentineled and the focus dead-ends as "no live position" while the old
  // object stays on screen (the reported bug). Clearing goes through
  // applySatGroup, whose instant repush restores the slot before focusSat
  // reads the buffer.
  const findSat = useCallback((index: number) => {
    stopSatFocusRef.current?.();
    setDetail(null);
    const gmask = satGroupMaskRef.current;
    if (gmask && !gmask[index]) applySatGroup(null);
    focusSatByIndexRef.current?.(index);
  }, [applySatGroup]);
  // O6 minimize: collapse the card to a pill (focus keeps running); a NEW
  // detail always restores the full card so fresh clicks are never hidden.
  const [detailMin, setDetailMin] = useState(false);
  // DETAILS expander (design 1a↔1b): cards WITH a stat-chip row open compact;
  // cards without chips open with Details expanded (their content would
  // otherwise be a bare header) — either way the expanded body scrolls
  // INSIDE the card, never past the viewport. On phone the same flag doubles
  // as the bottom sheet's collapsed/expanded state (design 1c↔1d).
  const [detailsOpen, setDetailsOpen] = useState(false);
  // The compact-or-expanded choice is made WHILE RENDERING a new card, never in
  // an effect after it: an effect let the new card's first commit carry the
  // previous card's (or the close's) expanded state, so every card painted
  // expanded for a frame and then snapped compact (measured 2026-12-09: an
  // expanded body committed 6-16 ms after every cable click, at every width;
  // the phone battery read it intermittently). Same key as before: title + kind,
  // so async enrichments of the same card never yank the expander.
  const detailOpenKey = detail ? `${detail.kind}|${detail.title ?? ""}` : null;
  const [detailsOpenKey, setDetailsOpenKey] = useState<string | null>(detailOpenKey);
  if (detailsOpenKey !== detailOpenKey) {
    setDetailsOpenKey(detailOpenKey);
    setDetailsOpen(!(detail?.stats && detail.stats.length > 0));
  }
  // bottom-sheet drag handle (phone): drag up = expand, drag down = collapse
  // (a second down-drag dismisses), tap = toggle.
  const sheetDragY = useRef<number | null>(null);
  const onHandleDown = useCallback((e: React.PointerEvent) => {
    sheetDragY.current = e.clientY;
    (e.target as Element).setPointerCapture?.(e.pointerId);
  }, []);
  const onHandleUp = useCallback((e: React.PointerEvent) => {
    const start = sheetDragY.current;
    sheetDragY.current = null;
    if (start == null) return;
    const dy = e.clientY - start;
    if (dy > 40) {
      if (detailsOpen) setDetailsOpen(false);
      else { setDetail(null); setDetailMin(false); }
    } else if (dy < -40) setDetailsOpen(true);
    else setDetailsOpen((v) => !v);
  }, [detailsOpen, setDetail]);
  // O6 round 6 + layout memory (human 2026-07-20): the card is DRAGGABLE by
  // its header and the spot is REMEMBERED automatically (panelLayout lib) —
  // a new card opens where you left the last one, not back at the default.
  // The padlock stops accidental drags; double-click the grip resets.
  const detailCardRef = useRef<HTMLDivElement | null>(null);
  const [cardLocked, setCardLocked] = useState<boolean>(() => !!getPanelPrefs("site-card").locked);
  const cardLockedRef = useRef(cardLocked);
  cardLockedRef.current = cardLocked;
  const cardDrag = useMemo(
    () => panelDragProps("site-card", () => detailCardRef.current, () => cardLockedRef.current,
      { defaultOrigin: "top left" }),
    [],
  );
  const toggleCardLock = useCallback(() => {
    setCardLocked((v) => { const n = !v; savePanelPrefs("site-card", { locked: n }); return n; });
  }, []);
  // panel SCALE (human 2026-07-20: "scale them up or down to fit your
  // screen") — remembered CSS transform per card, stepped by ± buttons
  const [cardScale, setCardScale] = useState<number>(() => clampScale(getPanelPrefs("site-card").scale));
  const bumpCardScale = useCallback((dir: number) => setCardScale(stepPanelScale("site-card", dir)), []);
  useEffect(() => {
    setDetailMin(false);
    // compact-or-expanded is chosen while rendering (detailsOpenKey above);
    // deps stay title/kind so async enrichments — dossier/trail merges —
    // never move the dragged position out from the user
    const el = detailCardRef.current;
    if (el && !applyPanelPos(el, "site-card")) clearPanelPos(el);
    applyPanelScale(el, "site-card", "top left");
  }, [detail?.title, detail?.kind]);
  // the min pill and the full card are different DOM nodes — re-apply the
  // remembered spot + scale whenever the variant swaps
  useEffect(() => {
    const el = detailCardRef.current;
    if (el && !applyPanelPos(el, "site-card")) clearPanelPos(el);
    applyPanelScale(el, "site-card", "top left");
  }, [detailMin, cardScale]);
  // space-view body card — same movable/locked/remembered chrome ("all
  // controls"), its own remembered spot (space is a different workspace)
  const spaceCardRef = useRef<HTMLDivElement | null>(null);
  const [spaceCardLocked, setSpaceCardLocked] = useState<boolean>(() => !!getPanelPrefs("space-card").locked);
  const spaceCardLockedRef = useRef(spaceCardLocked);
  spaceCardLockedRef.current = spaceCardLocked;
  const spaceCardDrag = useMemo(
    () => panelDragProps("space-card", () => spaceCardRef.current, () => spaceCardLockedRef.current,
      { defaultOrigin: "top right" }),
    [],
  );
  const toggleSpaceCardLock = useCallback(() => {
    setSpaceCardLocked((v) => { const n = !v; savePanelPrefs("space-card", { locked: n }); return n; });
  }, []);
  const [spaceCardScale, setSpaceCardScale] = useState<number>(() => clampScale(getPanelPrefs("space-card").scale));
  const bumpSpaceCardScale = useCallback((dir: number) => setSpaceCardScale(stepPanelScale("space-card", dir)), []);
  useEffect(() => {
    const el = spaceCardRef.current;
    if (el && !applyPanelPos(el, "space-card")) clearPanelPos(el);
    // right-anchored card grows leftward into the map, never off-screen
    applyPanelScale(el, "space-card", "top right");
  }, [spaceCard?.name, spaceCardScale]);
  // Full filings view (#/data/filings) — overlay on top of the map page so
  // the map stays mounted; hash-driven so it deep-links and back-buttons.
  const [filingsOpen, setFilingsOpen] = useState(() => window.location.hash === "#/data/filings");
  // Full earnings-language view (#/data/earnings) — same overlay pattern.
  const [earningsOpen, setEarningsOpen] = useState(() => window.location.hash === "#/data/earnings");
  // Full FINRA short-volume view (#/data/short-volume) — same overlay pattern.
  const [shortvolOpen, setShortvolOpen] = useState(() => window.location.hash === "#/data/short-volume");
  // Full Wikipedia attention view (#/data/attention) — same overlay pattern.
  const [attentionOpen, setAttentionOpen] = useState(() => window.location.hash === "#/data/attention");
  // Wikipedia attention spike->volume SIGNAL (#/data/wiki-attention-signal)
  // — the second gate-2-passed live SIGNAL surface, after gnss-integrity.
  const [wikiAttentionSignalOpen, setWikiAttentionSignalOpen] = useState(() => window.location.hash === "#/data/wiki-attention-signal");
  // Full CFTC COT view (#/data/cot) — same overlay pattern.
  const [cotOpen, setCotOpen] = useState(() => window.location.hash === "#/data/cot");
  // Everything Graph full view (#/data/graph) — same overlay pattern.
  const [graphOpen, setGraphOpen] = useState(() => window.location.hash === "#/data/graph");
  // Streams inventory (#/data/streams) — same overlay pattern (Phase 4).
  const [streamsOpen, setStreamsOpen] = useState(() => window.location.hash === "#/data/streams");
  // Data quality dashboard (#/data/quality) — same overlay pattern (MAP V2
  // ROADMAP R6(b), 2026-07-30).
  const [qualityOpen, setQualityOpen] = useState(() => window.location.hash === "#/data/quality");
  // Signal-strength dashboard (#/data/signals) — same overlay pattern (MAP V2
  // ROADMAP R6(a), 2026-07-30): ladder position of every root.
  const [signalsOpen, setSignalsOpen] = useState(() => window.location.hash === "#/data/signals");
  // Signals PRODUCT hub (#/data/validated-signals) — the nav's "Signals" leaf
  // (PLATFORM INTEGRATION PROGRAM): only gate-2-passed roots, as products.
  // Same overlay pattern; distinct from the ladder dashboard above, which
  // lists EVERY root including killed/failed ones.
  const [validatedSignalsOpen, setValidatedSignalsOpen] = useState(() => window.location.hash === "#/data/validated-signals");
  // Pipeline-health dashboard (#/data/pipeline-health) — same overlay pattern
  // (MAP V2 ROADMAP R6(c), 2026-07-31): closes the R6 dashboard trio.
  const [pipelineHealthOpen, setPipelineHealthOpen] = useState(() => window.location.hash === "#/data/pipeline-health");
  // Grid-stress descriptive reading (#/data/grid-stress) — same overlay
  // pattern (GRID VISION A1 gate-2 FAIL path product, 2026-07-07).
  const [gridStressOpen, setGridStressOpen] = useState(() => window.location.hash === "#/data/grid-stress");
  // Crop-conditions chart/table view (#/data/crop-conditions) — same
  // overlay pattern (RAW national aggregate, not a spatial layer).
  const [cropCondOpen, setCropCondOpen] = useState(() => window.location.hash === "#/data/crop-conditions");
  // Drought severity view (#/data/drought) — same overlay pattern (RAW
  // CONUS + belt-state aggregate, no per-row lat/lon, so it launches from
  // the panel-top list like crop-conditions rather than the layer-toggle
  // sidebar; server/droughtMonitor.ts shipped API-only v1.0.118, BUILD
  // ORDER 2 #5, no client view until now).
  const [droughtOpen, setDroughtOpen] = useState(() => window.location.hash === "#/data/drought");
  // Facilities-near-active-fires cross-tie view (#/data/fires-near-facilities)
  // — same overlay pattern (RAW gate-0 cross-tie, not a spatial layer of its
  // own; server/firesFacilities.ts shipped API-only, worldview-globe Pillar
  // 6, no client view until now).
  const [firesFacilitiesOpen, setFiresFacilitiesOpen] = useState(() => window.location.hash === "#/data/fires-near-facilities");
  // Air quality at strategic sites (#/data/air-quality) — same overlay
  // pattern (RAW per-site readings, not a spatial layer of its own;
  // server/airQuality.ts shipped API-only, no client view until now).
  const [airQualityOpen, setAirQualityOpen] = useState(() => window.location.hash === "#/data/air-quality");
  // US port imports (#/data/imports) — same overlay pattern (RAW monthly
  // Census FT920 port-level values, not a spatial layer: the feed carries no
  // coordinates, only Schedule D port codes; server/censusImports.ts shipped
  // API-only 2026-07-05, no client view until now).
  const [portImportsOpen, setPortImportsOpen] = useState(() => window.location.hash === "#/data/imports");
  // Plants under weather warnings (#/data/plants-under-alerts) and rail
  // carloads (#/data/rail-traffic) — UI coverage batch C, 2026-11-20: two
  // routes that had no panel. Same overlay pattern as the two above.
  const [plantsAlertsOpen, setPlantsAlertsOpen] = useState(() => window.location.hash === "#/data/plants-under-alerts");
  const [railTrafficOpen, setRailTrafficOpen] = useState(() => window.location.hash === "#/data/rail-traffic");
  // Media events near tracked facilities (#/data/facility-events) — same
  // overlay pattern. Deliberately NOT a spatial layer: GDELT geocoding is
  // city/ADM-approximate, so plotting these beside our metre-accurate layers
  // would assert a precision the feed does not have (server/gdeltEvents.ts
  // shipped API-only 2026-07-05, no client view until now).
  const [facilityEventsOpen, setFacilityEventsOpen] = useState(() => window.location.hash === "#/data/facility-events");
  const [appStoreOpen, setAppStoreOpen] = useState(() => window.location.hash === "#/data/appstore-rankings");
  const [githubActivityOpen, setGithubActivityOpen] = useState(() => window.location.hash === "#/data/github-activity");
  // Cboe VIX term structure view (#/data/vix-term-structure) — same
  // overlay pattern (RAW national-market reading, not a spatial layer).
  const [vixTermOpen, setVixTermOpen] = useState(() => window.location.hash === "#/data/vix-term-structure");
  // JODI world oil closing-stock levels (#/data/jodi-oil-stocks) — same
  // overlay pattern (RAW self-reported reading, not a spatial layer;
  // gate1_pass since 2026-08-06, gate2 killed same day, no client view
  // until now).
  const [jodiOilOpen, setJodiOilOpen] = useState(() => window.location.hash === "#/data/jodi-oil-stocks");
  // DTCC SBSDR equity swap dissemination (#/data/dtcc-swaps) — same overlay
  // pattern (RAW per-event reading, not a spatial layer; gate1_pass since
  // 2026-08-22, no client view until now).
  const [dtccSwapsOpen, setDtccSwapsOpen] = useState(() => window.location.hash === "#/data/dtcc-swaps");
  // FMCSA Out-of-Service orders (#/data/fmcsa-oos) — same overlay pattern
  // (RAW per-order enforcement reading, no lat/lon in the upstream dataset
  // so not a spatial layer; built 2026-09-28, no client view until now).
  const [fmcsaOosOpen, setFmcsaOosOpen] = useState(() => window.location.hash === "#/data/fmcsa-oos");
  const [xbrlFundamentalsOpen, setXbrlFundamentalsOpen] = useState(() => window.location.hash === "#/data/xbrl-fundamentals");
  // European macro cluster view (#/data/eu-macro) — same overlay pattern
  // (RAW regime-input reading, not a spatial layer; gate1_pass since
  // 2026-07-07, no client view until now).
  const [euMacroOpen, setEuMacroOpen] = useState(() => window.location.hash === "#/data/eu-macro");
  // Institutional 13F-HR holdings view (#/data/filings13f) — same overlay
  // pattern (RAW as-filed reading, not a spatial layer; gate1_pass since
  // 2026-07-05, no client view until now).
  const [filings13fOpen, setFilings13fOpen] = useState(() => window.location.hash === "#/data/filings13f");
  // US macro regime cluster view (#/data/fred-macro) — same overlay pattern
  // (RAW regime-input reading, not a spatial layer; gate1_pass since
  // 2026-07-05, no client view until now).
  const [fredMacroOpen, setFredMacroOpen] = useState(() => window.location.hash === "#/data/fred-macro");
  // FINRA consolidated short interest + Reg SHO threshold list
  // (#/data/short-interest) — same overlay pattern (RAW semi-monthly
  // settlement-position reading, not a spatial layer; API-only since
  // v1.0.207/2026-07-07, no client view until now — the last FINRA Query
  // API cluster root missing one, see research/data_census.md section 2).
  const [shortInterestOpen, setShortInterestOpen] = useState(() => window.location.hash === "#/data/short-interest");
  // USA bilateral goods trade view (#/data/un-comtrade) — same overlay
  // pattern (RAW self-reported reading, not a spatial layer; gate1_pass
  // since 2026-09-07, no client view until now).
  const [unComtradeOpen, setUnComtradeOpen] = useState(() => window.location.hash === "#/data/un-comtrade");
  // NRC daily reactor status full view (#/data/nrc-reactor-status) — same
  // "open full view" overlay pattern as methane_plumes below (a spatial
  // layer whose per-asset ranked table doesn't belong in the layer-toggle
  // sidebar); complements the nrc_reactor_status map layer, not a
  // replacement for it.
  const [nrcStatusOpen, setNrcStatusOpen] = useState(() => window.location.hash === "#/data/nrc-reactor-status");
  // EPA CAMD power-plant utilization full view (#/data/plant-operations) —
  // same "open full view" overlay pattern as nrc-reactor-status above;
  // complements the plant_operations map layer (BUILT v1.0.385/shipped
  // 2026-07-20), not a replacement for it. Closes the standing
  // "shipped-data-no-client-page" gap for this root (research/data_census.md).
  const [plantOpsOpen, setPlantOpsOpen] = useState(() => window.location.hash === "#/data/plant-operations");
  // Methane repeat-detection hotspots (#/data/methane-hotspots) — same
  // overlay pattern (gate-2(b) of the GEM METHANE-PLUME × EXTRACTION-
  // REGISTRY PROXIMITY hypothesis, research/open_questions.md).
  const [methaneHotspotsOpen, setMethaneHotspotsOpen] = useState(() => window.location.hash === "#/data/methane-hotspots");
  // FINRA ATS/OTC venue volume leaderboards (#/data/ats-summary) — same
  // overlay pattern (DATACORE MAXIMUS census build #4 part 2's own filed
  // UI follow-up, /api/data/ats-summary, shipped API-only v1.0.208).
  const [atsSummaryOpen, setAtsSummaryOpen] = useState(() => window.location.hash === "#/data/ats-summary");
  // SEC MIDAS market-structure metrics (#/data/midas) — same overlay
  // pattern (DATACORE MAXIMUS census build #10's own filed UI follow-up,
  // /api/data/microstructure, shipped API-only v1.0.265).
  const [midasOpen, setMidasOpen] = useState(() => window.location.hash === "#/data/midas");
  // GNSS integrity anomaly signal (#/data/gnss-integrity) — the first root
  // to reach ladder gate 2 and get a live SIGNAL detail page (2026-08-16
  // scheduled-routine PRODUCT session; research/open_questions.md
  // gnss_integrity_adsb, gate2_pass). Same overlay pattern as
  // midas/methaneHotspots above.
  const [gnssIntegrityOpen, setGnssIntegrityOpen] = useState(() => window.location.hash === "#/data/gnss-integrity");
  // EU power markets — ENTSO-E load/generation-mix/day-ahead-price
  // (#/data/eu-power) — three RAW pipelines (euLoad shipped 2026-07-07,
  // euGenerationMix 2026-07-21, euDayAheadPrices 2026-07-27), each still
  // "HYPOTHESIS (gate-locked)" per its own module header — no gate-1
  // attempt has ever been run for any of the three (datacore/
  // signal_ladder.json entsoe_eu_power, status raw_only; a prior version
  // of this comment incorrectly said "euLoad gate1_pass 2026-07-07",
  // conflating the ship date with a gate result — corrected 2026-09-21).
  // Shipped API-only with no client view until euPower.tsx; same overlay
  // pattern as eu-macro/fred-macro above.
  const [euPowerOpen, setEuPowerOpen] = useState(() => window.location.hash === "#/data/eu-power");
  // SEC CNS fails-to-deliver (#/data/ftd) — same overlay pattern
  // (DATACORE MAXIMUS census build #6's own filed UI follow-up,
  // /api/data/ftd, shipped API-only v1.0.171; already has an
  // /api/v1/stats/secftd paid-tier mirror).
  const [secFtdOpen, setSecFtdOpen] = useState(() => window.location.hash === "#/data/ftd");
  // Corporate/LLC aircraft fleet utilization (#/data/fleet-utilization) —
  // same overlay pattern (BUILD ORDER 3 #1's own filed UI follow-up,
  // /api/data/fleet-utilization, shipped API-only v1.0.578; GATE 1 join
  // accuracy passed, GATE 2 utilization-x-earnings not attempted — RAW
  // display only, no signal claim).
  const [fleetUtilOpen, setFleetUtilOpen] = useState(() => window.location.hash === "#/data/fleet-utilization");
  // EIA-930 hourly electric grid demand (#/data/grid-demand) — same overlay
  // pattern (DATACORE MAXIMUS Phase 0's own filed UI follow-up, /api/data/
  // grid-demand, shipped API-only v1.0.163; GATE 1 revision-stability
  // passed, GATE 2 demand-residual-vs-industrial-returns ATTEMPTED AND
  // KILLED 2026-08-09 — RAW display only, no signal claim).
  const [gridDemandOpen, setGridDemandOpen] = useState(() => window.location.hash === "#/data/grid-demand");
  // EIA-930 hourly net generation by fuel type (#/data/grid-generation) —
  // same overlay pattern, grid_demand's sibling series (generation-by-source
  // vs. demand; /api/data/grid-generation, shipped API-only v1.0.870 — the
  // missing raw ingredient for CLAUDE.md's FUSION HYPOTHESIS (b). RAW
  // display only, gate 1 for the fusion reconciliation has not run yet).
  const [gridGenerationOpen, setGridGenerationOpen] = useState(() => window.location.hash === "#/data/grid-generation");
  // OCC daily options cleared volume by trade origin (#/data/occ-volume) —
  // same overlay pattern (DATACORE MAXIMUS census #1's own filed UI
  // follow-up, /api/data/occ-volume, shipped API-only v1.0.580; GATE 1
  // day-total accuracy PASSED, GATE 2 customer call/put skew ATTEMPTED AND
  // KILLED v1.0.585 — RAW display only, no signal claim).
  const [occVolumeOpen, setOccVolumeOpen] = useState(() => window.location.hash === "#/data/occ-volume");
  // CFTC Traders in Financial Futures (#/data/tff) — same overlay pattern
  // (DATACORE MAXIMUS census build 6 #1's own filed UI follow-up,
  // /api/data/tff, keyless Socrata sibling of /api/data/cot; no client
  // view until now).
  const [tffOpen, setTffOpen] = useState(() => window.location.hash === "#/data/tff");
  // US Treasury auctions (#/data/treasury-auctions) — same overlay pattern
  // (server/treasuryAuctions.ts, BUILD ORDER 2 #4, shipped API-only
  // 2026-07-05; no client view until now, same "shipped-data-no-UI" gap
  // class as secFtd/tff above).
  const [treasuryAuctionsOpen, setTreasuryAuctionsOpen] = useState(() => window.location.hash === "#/data/treasury-auctions");
  // Treasury Daily Statement (#/data/treasury-dts) — same overlay pattern
  // (server/treasuryDts.ts, BUILD ORDER 6 #2, shipped API-only 2026-07-06;
  // no client view until now, same "shipped-data-no-UI" gap class as
  // treasury_auctions/tff above).
  const [treasuryDtsOpen, setTreasuryDtsOpen] = useState(() => window.location.hash === "#/data/treasury-dts");
  // FDA binary events (#/data/fda-events) — same overlay pattern
  // (server/fdaEvents.ts, DATA STREAM EXPANSION stream #5, shipped
  // API-only 2026-07-05; no client view until now, same "shipped-data-
  // no-UI" gap class as treasury_dts/treasury_auctions/tff above).
  const [fdaEventsOpen, setFdaEventsOpen] = useState(() => window.location.hash === "#/data/fda-events");
  // ClinicalTrials.gov date-drift archive (#/data/clinical-trials) — same
  // overlay pattern (server/clinicalTrials.ts, v1.0.1102, shipped API-only;
  // same "shipped-data-no-UI" gap class as fda_events above).
  const [clinicalTrialsOpen, setClinicalTrialsOpen] = useState(() => window.location.hash === "#/data/clinical-trials");
  // NHTSA vehicle complaints (#/data/vehicle-complaints) — same overlay
  // pattern (server/nhtsaComplaints.ts, BUILD ORDER 6 #4, shipped
  // API-only 2026-07-06; no client view AND no registry entry until now —
  // same "shipped-data-no-UI" gap class as fda_events/treasury_dts above).
  const [vehicleComplaintsOpen, setVehicleComplaintsOpen] = useState(() => window.location.hash === "#/data/vehicle-complaints");
  // FDIC bank failures (#/data/bank-failures) — same overlay pattern
  // (server/fdicBanks.ts, BUILD ORDER 6 #3 v1, shipped API-only
  // 2026-07-06; no client view AND no registry entry until now — same
  // "double zero" gap class as vehicle_complaints above).
  const [bankFailuresOpen, setBankFailuresOpen] = useState(() => window.location.hash === "#/data/bank-failures");
  const [contractsOpen, setContractsOpen] = useState(() => window.location.hash === "#/data/contracts");
  // Port dwell & transit ranked table (#/data/port-dwell) — same "open full
  // view" overlay pattern as nrc-reactor-status/plant-operations above: a
  // per-port ranked table doesn't belong in the layer-toggle sidebar, this
  // complements the portdwell map layer's markers, not a replacement.
  // Closes the last remaining gate1_pass-root-with-no-dedicated-page gap
  // (research/experiments.md 2026-09-16 session's own NEXT).
  const [portDwellOpen, setPortDwellOpen] = useState(() => window.location.hash === "#/data/port-dwell");
  // v2.3: groups beyond the first fold start collapsed — the panel stays
  // scannable and everything below is one visible tap away. Derived from
  // PANEL_GROUPS + OPEN_GROUPS_BY_DEFAULT (BUILD ORDER 4 #2) instead of a
  // second hardcoded list: today's result is identical
  // ({base: false, live: false, facilities: true, environmental: true,
  // filings: true, signals: true}) but any group PANEL_GROUPS gains later
  // defaults collapsed automatically, closing the "forgot to add it to the
  // collapsed list" gap that let a big new group dump its full DOM by default.
  const [groupCollapsed, setGroupCollapsed] = useState<Record<string, boolean>>(() =>
    Object.fromEntries(PANEL_GROUPS.map((g) => [g.id, !OPEN_GROUPS_BY_DEFAULT.has(g.id)])));
  // per-group "show all" override for the GROUP_ROW_CAP progressive-
  // disclosure cap (BUILD ORDER 4 #2 panel-scale item) — starts empty
  // (every group capped) until the user explicitly expands one past 12 rows.
  const [groupShowAll, setGroupShowAll] = useState<Record<string, boolean>>({});
  // W6 ANALYST pane — closed by default at every width (a chat panel is a
  // deliberate act, never a permanent overlay); no persistence: the pane's
  // session history lives inside the lazy chunk instead.
  const [analystOpen, setAnalystOpen] = useState(false);
  // W3 TIME SCRUBBER panel — same "deliberate act, never a permanent overlay"
  // rule as the analyst pane; closed by default, no persistence.
  const [timescrubOpen, setTimescrubOpen] = useState(false);
  // a replay asked for elsewhere opens the panel; the panel takes the request itself
  useEffect(() => subscribeOpenReplay(() => setTimescrubOpen(true)), []);
  // v2.3 fullscreen map mode — nav hidden via a body class; remembered per
  // session; the map needs a resize after the container jumps.
  const [fullscreen, setFullscreen] = useState<boolean>(() => {
    try { return sessionStorage.getItem("vt-map-fs") === "1"; } catch { return false; }
  });
  useEffect(() => {
    document.body.classList.toggle("vt-map-fullscreen", fullscreen);
    try { sessionStorage.setItem("vt-map-fs", fullscreen ? "1" : "0"); } catch {}
    const t = window.setTimeout(() => { try { mapRef.current?.resize(); } catch {} }, 60);
    return () => {
      window.clearTimeout(t);
      document.body.classList.remove("vt-map-fullscreen");
    };
  }, [fullscreen]);
  // ── W1 globe/flat projection toggle (console charter) ──
  // globeSupport: "ok" once the loaded maplibre exposes setProjection;
  // "unavailable" if it doesn't OR a projection call throws at runtime
  // (GPU/WebGL constraint) — then the map stays mercator and the toggle
  // renders disabled with the reason in its title. Never a broken map,
  // never a silent failure.
  const [globeOn, setGlobeOn] = useState<boolean>(readGlobePref);
  const [globeSupport, setGlobeSupport] = useState<"unknown" | "ok" | "unavailable">("unknown");
  // Style presets (worldview-globe G1): switch the BASE look on the one globe —
  // real-first geographic identities, no tactical FLIR/NVG. Persisted per browser.
  const [mapPreset, setMapPreset] = useState<string>(() => {
    // "terrain" preset retired 2026-07-22 (it duplicated Natural + the
    // Layers 3D-relief toggle) — migrate a saved value to "natural"; the
    // terrain layer keeps its own persisted on/off state independently.
    try { const p = window.localStorage.getItem("vt-map-preset") || "natural"; return p === "terrain" ? "natural" : p; } catch { return "natural"; }
  });
  // preset popout (human 2026-07-21): collapsed chip in the top-left,
  // expands to the right on hover/click, collapses on mouse-leave. The
  // open/close behaviour and the placement live in components/RailMenu.
  const [presetOpen, setPresetOpen] = useState(false);
  // A4 "Daily" base (lib/baseImagery): NASA GIBS true color for the Time
  // Machine's date (yesterday when live). Followed in the axis effect below.
  const [dailyImageryDate, setDailyImageryDate] = useState<string>(() => gibsDateForAxis(getTimeAxis(), Date.now()).dateISO);
  const imageryOnRef = useRef(true);
  useEffect(() => {
    try { window.localStorage.setItem(GLOBE_PREF_KEY, globeOn ? "1" : "0"); } catch {}
    const map = mapRef.current;
    if (!map || !mapReady || globeSupport !== "ok") return;
    try {
      // normalize: getProjection() is undefined until a projection was set
      const cur = (map.getProjection?.() || {}).type || "mercator";
      const want = globeOn ? "globe" : "mercator";
      // zero-cost-when-off: with the flat preference the bootstrap style
      // carries no projection and cur===want — no projection API work at all.
      if (cur !== want) map.setProjection({ type: want });
    } catch {
      setGlobeSupport("unavailable");
      setGlobeOn(false);
    }
  }, [globeOn, mapReady, globeSupport]);

  // Style-preset base look (worldview-globe G1). Switches the BASE imagery on the
  // one globe — real-first geographic presets, never a tactical filter:
  //   natural  = Esri World Imagery (default)
  //   night    = NASA VIIRS Black Marble (Earth at night — city lights)
  //   terrain  = Esri imagery + auto-enable the 3D relief layer
  //   minimal  = no imagery (clean dark astro base + boundaries for reference)
  // Only base-imagery visibility changes here; all data layers are untouched.
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    try { window.localStorage.setItem("vt-map-preset", mapPreset); } catch {}
    try {
      const BLACK_MARBLE = "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_Black_Marble/default/2016-01-01/GoogleMapsCompatible_Level8/{z}/{y}/{x}.png";
      if (mapPreset === "night") {
        if (!map.getSource("blackmarble")) {
          map.addSource("blackmarble", {
            type: "raster", tiles: [BLACK_MARBLE], tileSize: 256, maxzoom: 8,
            attribution: "Earth at Night — VIIRS Black Marble · NASA GIBS/ESDIS (public domain)",
          } as any);
        }
        if (!map.getLayer("blackmarble")) {
          map.addLayer({ id: "blackmarble", type: "raster", source: "blackmarble",
            paint: { "raster-fade-duration": 0 } } as any, "imagery");
        }
      } else {
        if (map.getLayer("blackmarble")) map.removeLayer("blackmarble");
        if (map.getSource("blackmarble")) map.removeSource("blackmarble");
      }
      // A4 Daily: one global NASA image per day (250 m) on the axis date.
      // Its tiles follow the date in the effect below; zero cost off-preset.
      if (mapPreset === "daily") {
        if (!map.getSource("dailytc")) {
          map.addSource("dailytc", {
            type: "raster", tiles: dailyTrueColorTiles(dailyImageryDateRef.current), tileSize: 256,
            maxzoom: DAILY_TRUECOLOR_MAXZOOM, attribution: DAILY_TRUECOLOR_ATTRIB,
          } as any);
        }
        if (!map.getLayer("dailytc")) {
          map.addLayer({ id: "dailytc", type: "raster", source: "dailytc", paint: baseRasterPaint({}),
            layout: { visibility: imageryOnRef.current ? "visible" : "none" } } as any, "imagery");
        }
      } else {
        if (map.getLayer("dailytc")) map.removeLayer("dailytc");
        if (map.getSource("dailytc")) map.removeSource("dailytc");
      }
      // Base imagery hidden for night (black marble shows through) + minimal
      // (clean dark base shows through) + daily (NASA shows through);
      // visible for natural + terrain.
      const imageryVisible = mapPreset === "natural" || mapPreset === "terrain";
      if (map.getLayer("imagery")) {
        map.setLayoutProperty("imagery", "visibility", imageryVisible ? "visible" : "none");
      }
      // Terrain preset auto-enables the 3D relief + boundaries give minimal a
      // reference frame — set once, the user can still toggle afterwards.
      if (mapPreset === "terrain") setEnabled((s) => (s.terrain ? s : { ...s, terrain: true }));
      if (mapPreset === "minimal") setEnabled((s) => (s.boundaries ? s : { ...s, boundaries: true }));
    } catch { /* base swap failed — data layers unaffected, map stays alive */ }
  }, [mapPreset, mapReady]);

  const dailyImageryDateRef = useRef(dailyImageryDate);
  dailyImageryDateRef.current = dailyImageryDate;
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady || mapPreset !== "daily") return;
    try {
      (map.getSource("dailytc") as { setTiles?: (t: string[]) => void } | undefined)?.setTiles?.(dailyTrueColorTiles(dailyImageryDate));
    } catch (e) {
      console.warn("[VT] daily imagery could not switch to", dailyImageryDate, e); // Law V: never silent
    }
  }, [dailyImageryDate, mapPreset, mapReady]);

  // FAA AERONAUTICAL CHART BASE VIEWS (lib/aeroCharts + server/aeroCharts):
  // Satellite | VFR Sectional | VFR Terminal | IFR Low | IFR High, with a
  // chart-opacity fade over the satellite. Persisted per viewer. The chart
  // is a MapLibre raster from OUR origin inserted directly above the base
  // imagery, so aircraft, curtains and every overlay draw above it, and the
  // satellite shows through outside coverage. Zero cost while "Satellite":
  // no source, no status fetch, no tiles.
  const [aeroView, dispatchAero] = useReducer(aeroViewReducer, undefined, () => readAeroViewPref());
  const [aeroStatusRows, setAeroStatusRows] = useState<unknown>(null);
  const aeroFetchedRef = useRef(false);
  const aeroAbortRef = useRef<AbortController | null>(null);
  useEffect(() => { writeAeroViewPref(aeroView); }, [aeroView]);
  // one status fetch per page life (first chart pick), aborted only on
  // unmount — switching charts mid-flight must not cancel the one answer
  useEffect(() => () => aeroAbortRef.current?.abort(), []);
  useEffect(() => {
    if (aeroView.view === "satellite" || aeroFetchedRef.current) return;
    aeroFetchedRef.current = true;
    const ac = new AbortController();
    aeroAbortRef.current = ac;
    fetch("/api/data/aero/status", { signal: ac.signal })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => { if (d && Array.isArray(d.charts)) setAeroStatusRows(d.charts); })
      .catch((e: unknown) => {
        // registry editions (or "unverified") stay on the badge; retry on next pick
        aeroFetchedRef.current = false;
        if (!(e instanceof DOMException && e.name === "AbortError")) console.warn("[aero] status fetch failed", e);
      });
  }, [aeroView.view]);
  const aeroMeta = useMemo(
    () => mergeAeroMeta(aeroStatusRows ?? layers.find((l) => l.id === "imagery")?.aeroCharts),
    [aeroStatusRows, layers],
  );
  const aeroActive = aeroView.view === "satellite" ? null : aeroMeta[aeroView.view];
  // one continuous map: TAC draws over a sectional underlay (2026-10-05)
  const aeroUnderId = aeroUnderlayFor(aeroView.view);
  const aeroUnder = aeroUnderId ? aeroMeta[aeroUnderId] : null;
  // rebuild key: a new edition is a new tile URL; a new LOD band re-sources
  const aeroSourceKey = aeroActive
    ? [aeroActive, aeroUnder].map((m) => (m ? `${m.tiles}|${m.servedMinzoom}|${m.maxzoom}` : "-")).join("||")
    : null;
  const aeroOpacityRef = useRef(aeroView.opacity);
  aeroOpacityRef.current = aeroView.opacity;
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    const teardown = () => {
      for (const [lid, sid] of [[AERO_LAYER_ID, AERO_SOURCE_ID], [AERO_UNDER_LAYER_ID, AERO_UNDER_SOURCE_ID]]) {
        if (map.getLayer(lid)) map.removeLayer(lid);
        if (map.getSource(sid)) map.removeSource(sid);
      }
    };
    try {
      teardown();
      if (!aeroActive) return;
      const ids = (map.getStyle()?.layers || []).map((l: { id: string }) => l.id);
      const above = beforeIdAbove(ids, "imagery");
      if (aeroUnder) {
        map.addSource(AERO_UNDER_SOURCE_ID, aeroSourceSpec(aeroUnder) as any);
        map.addLayer({ id: AERO_UNDER_LAYER_ID, type: "raster", source: AERO_UNDER_SOURCE_ID,
          paint: aeroPaint(aeroOpacityRef.current) } as any, above);
      }
      map.addSource(AERO_SOURCE_ID, aeroSourceSpec(aeroActive) as any);
      map.addLayer({ id: AERO_LAYER_ID, type: "raster", source: AERO_SOURCE_ID,
        paint: aeroPaint(aeroOpacityRef.current) } as any, above);
    } catch (e: unknown) {
      console.warn("[aero] chart layer mount failed — satellite base unaffected", e);
    }
    return () => {
      try { teardown(); } catch (e: unknown) { console.warn("[aero] chart teardown failed", e); }
    };
    // aeroSourceKey (not the meta object, whose identity changes on every
    // registry refresh) keys the rebuild; opacity is applied in place below.
  }, [aeroView.view, aeroSourceKey, mapReady]);
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady || !map.getLayer(AERO_LAYER_ID)) return;
    try {
      for (const lid of [AERO_UNDER_LAYER_ID, AERO_LAYER_ID]) {
        if (map.getLayer(lid)) map.setPaintProperty(lid, "raster-opacity", aeroView.opacity / 100);
      }
    } catch (e: unknown) { console.warn("[aero] opacity update failed", e); }
  }, [aeroView.opacity, mapReady]);
  const aeroBadgeInfo = aeroActive ? aeroBadge(aeroActive) : null;

  const [descOpen, setDescOpen] = useState<Record<string, boolean>>({});
  // worldview_globe.md G2a: night-lights time-scrubber state. Defaults to
  // the charter's "yesterday" — GIBS daily layers never carry today's data.
  const [nightlightsDate, setNightlightsDate] = useState<string>(() => gibsDefaultDate(Date.now()));
  // held at the product's newest GIBS date (Suomi NPP stopped 2026-11-02; lib/gibsLatest.ts)
  useGibsDateClamp(GIBS_NIGHTLIGHTS, !!enabled.nightlights, nightlightsDate, setNightlightsDate);
  // worldview_globe.md G2c: aerosol optical depth time-scrubber state (same
  // yesterday-default rule as night lights — GIBS daily layers never carry
  // same-day data).
  const [aerosolDate, setAerosolDate] = useState<string>(() => gibsDefaultDate(Date.now()));
  // worldview_globe.md G2e: vegetation health (NDVI) time-scrubber state. Same
  // yesterday-default; NDVI is an 8-day composite, so a yesterday request
  // returns the current composite (verified non-blank over land at build time).
  const [vegetationDate, setVegetationDate] = useState<string>(() => gibsDefaultDate(Date.now()));
  useGibsDateClamp(GIBS_VEGETATION, !!enabled.vegetation, vegetationDate, setVegetationDate);
  // worldview_globe.md G2d: root-zone soil moisture (SMAP). Unlike the daily/
  // composite layers above, SMAP L4 lands ~6 days back, so the default steps
  // back a conservative 7 days (SOIL_LATENCY_DAYS) rather than "yesterday" —
  // otherwise the scrubber would default to a guaranteed-blank tile.
  const [soilmoistureDate, setSoilmoistureDate] = useState<string>(() => gibsDefaultDate(Date.now(), SOIL_LATENCY_DAYS));
  // worldview_globe.md G2g: tropospheric NO2 column (TROPOMI). Daily, ~1-day
  // lag like the other daily layers — the charter's "genuinely differentiated"
  // layer (industrial/traffic combustion throughput nowcast).
  const [no2Date, setNo2Date] = useState<string>(() => gibsDefaultDate(Date.now()));
  // open_questions.md 2026-07-27 "NOT PREVIOUSLY FILED" C.1: SO2 column
  // (OMPS-NOAA20, planetary boundary layer — nearest-surface of the three
  // altitude bands GIBS offers, most relevant to volcanic degassing and
  // industrial/smelter plumes). Same daily/~1-day-lag pattern as NO2.
  const [so2Date, setSo2Date] = useState<string>(() => gibsDefaultDate(Date.now()));
  // worldview_globe.md G2f: MODIS 3-day flood/water-extent composite. Daily
  // P1D like the other daily layers — GIBS's own Default for this layer is
  // actually "today" (rolling 3-day window), but the shared factory floors
  // latencyDays at 1 (yesterday) for consistency; verified live 2026-07-09
  // that yesterday still carries real, non-blank data (61-82% land coverage
  // sampled across 3 continents), so the standard default is safe here too.
  const [floodsDate, setFloodsDate] = useState<string>(() => gibsDefaultDate(Date.now()));
  // ── EARTH TWIN E1: GLOBAL TIME AXIS — one clock moves the whole world.
  // The Time Machine panel publishes the axis (lib/timeAxis); every dated
  // GIBS layer above follows it to ITS OWN honest ceiling (latency-aware —
  // SMAP snaps ~7 days back, dailies to yesterday), and returning to LIVE
  // restores each layer's default. Per-layer scrubbers still work as manual
  // overrides afterward. firetemp is deliberately NOT wired: it is sub-daily
  // latest-scan-only (no dated archive endpoint on this map yet — honest gap,
  // charter A3 sub-daily work). React bails cheaply on identical dates. ──
  useEffect(() => {
    const apply = () => {
      const axis = getTimeAxis();
      const now = Date.now();
      setNightlightsDate(gibsDateForAxis(axis, now).dateISO);
      setAerosolDate(gibsDateForAxis(axis, now).dateISO);
      setVegetationDate(gibsDateForAxis(axis, now).dateISO);
      setNo2Date(gibsDateForAxis(axis, now).dateISO);
      setSo2Date(gibsDateForAxis(axis, now).dateISO);
      setFloodsDate(gibsDateForAxis(axis, now).dateISO);
      setSoilmoistureDate(gibsDateForAxis(axis, now, SOIL_LATENCY_DAYS).dateISO);
      setDailyImageryDate(gibsDateForAxis(axis, now).dateISO);
    };
    return subscribeTimeAxis(apply);
  }, []);
  // EARTH TWIN E1 remainder: a persistent LIVE/HISTORICAL indicator OUTSIDE
  // the Time Machine panel — the panel is small and can scroll out of view
  // (mobile especially), and dated imagery layers silently show the past
  // while the rest of the map looks unchanged, so the mode needs its own
  // always-visible chip, not just the panel's inline date line.
  const [historicalAtMs, setHistoricalAtMs] = useState<number | null>(() => {
    const axis = getTimeAxis();
    return axis.mode === "historical" ? axis.atMs : null;
  });
  useEffect(() => {
    const apply = () => {
      const axis = getTimeAxis();
      setHistoricalAtMs(axis.mode === "historical" ? axis.atMs : null);
    };
    return subscribeTimeAxis(apply);
  }, []);
  // worldview_globe.md G2b: GOES-East fire/hotspot brightness temperature.
  // Genuinely sub-daily (~10-min, irregular scan gaps) — no day-granularity
  // scrubber like the layers above; always requests GIBS's own "default"
  // (freshest available scan) and separately reads the real scan timestamp
  // via gibsLatestScanTime for an honest freshness note. null = not yet
  // fetched or fetch failed — rendered as "scan time unknown", never guessed.
  const [firetempScanTime, setFiretempScanTime] = useState<string | null>(null);
  // worldview_globe.md G2h: GEDI L4B aboveground biomass density — a
  // genuinely STATIC composite (single 2019-04–2023-03 mission-life mean,
  // no daily/8-day cadence, no scrubber), unlike every dated layer above.
  // ── weather-upgrade (2026-07-04): registry-native FIELD layer controls ──
  // Field layers (registry flag `field: true`) get a per-layer opacity
  // slider; default 60% so the basemap + live layers stay visible beneath
  // (directive: the field is context, never a curtain).
  const FIELD_MAP_LAYER: Record<string, string> = {
    weather: "weather-radar", weather_temp: "wx-temp_new", weather_wind: "wx-wind_new",
    surfacewater: "gsw-occurrence", forest: "jrc-forest", nightlights: "gibs-nightlights",
    aerosol: "gibs-aerosol",
    vegetation: "gibs-vegetation",
    soilmoisture: "gibs-soilmoisture",
    no2: "gibs-no2",
    so2: "gibs-so2",
    floods: "gibs-floods",
    firetemp: "gibs-firetemp",
    biomass: "gibs-biomass",
    floodzones: "fema-floodzones",
    // E2 v2: the slider drives the GEBCO shaded-relief raster (the dominant
    // visual); the legend-bearing depth tint above it stays at a fixed low
    // opacity (see the seafloor effect)
    seafloor: OCEAN_BASEMAP_LAYER_ID,
  };
  // Most field layers are raster (paint prop "raster-opacity"); layer types
  // with their own opacity prop override here.
  const FIELD_OPACITY_PROP: Record<string, string> = {};
  // Per-layer opacity DEFAULTS: fields default to 60% (context, never a
  // curtain); the drained ocean is a basemap swap, not a context field —
  // it defaults to full and the slider still blends it.
  // seafloor_confidence defaults high (not the standard 60% "context" fade):
  // the confidence classes ARE the content, not a backdrop — a faint tint
  // would defeat the honesty-display purpose of the layer.
  const FIELD_OPACITY_DEFAULT: Record<string, number> = { seafloor: 100, seafloor_confidence: 85 };
  const [fieldOpacity, setFieldOpacityState] = useState<Record<string, number>>(() => {
    try { return JSON.parse(sessionStorage.getItem("vt-field-opacity") || "{}"); } catch { return {}; }
  });
  const opacityOf = (id: string) => fieldOpacity[id] ?? FIELD_OPACITY_DEFAULT[id] ?? 60;
  const setFieldOpacity = (id: string, v: number) => {
    setFieldOpacityState((s) => {
      const next = { ...s, [id]: v };
      try { sessionStorage.setItem("vt-field-opacity", JSON.stringify(next)); } catch {}
      return next;
    });
    try {
      if (id === "seafloor_confidence") {
        // multi-region layer (today: Mariana only) — apply to every committed
        // region's TID layer so SEAFLOOR_V2_REGIONS growing needs no new code
        // here, only a new array entry + pipeline run.
        for (const r of SEAFLOOR_V2_REGIONS) {
          mapRef.current?.setPaintProperty(`seafloor-confidence-relief-${r.name}`, "color-relief-opacity", v / 100);
        }
      } else {
        mapRef.current?.setPaintProperty(FIELD_MAP_LAYER[id], FIELD_OPACITY_PROP[id] ?? "raster-opacity", v / 100);
      }
    } catch {}
  };
  // Terrain vertical exaggeration — state is the UI source of truth; the ref
  // lets non-React map callbacks (the aircraft setAltScale sync, the terrain
  // effect, the trail-curtain builder) read the LIVE value without a re-render.
  const [terrainExag, setTerrainExag] = useState<number>(readTerrainExag);
  const terrainExagRef = useRef<number>(terrainExag);
  // EXAG CEILING BY DEVICE (2026-07-22 live crash: pushing exag to 3.0 on a
  // software renderer lost the WebGL context — a sudden re-mesh+curtain+
  // drape spike the GPU couldn't take). On weaker tiers the slider maxes
  // out lower so the user cannot drive the map into a context loss; capable
  // GPUs keep the full range. Set from the device tier in the governor
  // effect; TERRAIN_EXAG_MAX until classified.
  const [maxExag, setMaxExag] = useState<number>(TERRAIN_EXAG_MAX);
  // DEM pyramid selection with automatic fallback (blank-page root cause,
  // probe-reproduced 2026-07-21: tiles.mapterhorn.com blocked by a network
  // filter left MapLibre with nothing to drape → whole canvas blank).
  // mapterhorn → aws (Terrain Tiles, same terrarium encoding) → failed
  // (toggle snaps off with an honest error). Escalated by the AFFIRMATIVE
  // pre-flight in the terrain effect (absence-of-tiles heuristics false-
  // positive on healthy meshes — probe-caught); reset on re-toggle.
  const [demSource, setDemSource] = useState<"mapterhorn" | "aws" | "failed">("mapterhorn");
  // per-session pyramid reachability verdicts (undefined = not probed yet)
  const demPreflightRef = useRef<Record<string, boolean | undefined>>({});
  // bumped when a pre-flight verdict lands so the terrain effect re-runs
  const [demNonce, setDemNonce] = useState(0);
  // A1: a restored view with terrain on is not an off→on toggle — its saved
  // pitch stands instead of the one-time auto-tilt
  const terrainWasOnRef = useRef<boolean>(!!(bootView.camera && bootView.layers.terrain));
  const autoTiltedRef = useRef<boolean>(false); // WE tilted the camera — terrain-off undoes it
  const exagRafRef = useRef<number | null>(null); // rAF-coalesced slider apply
  const exagTrailTimerRef = useRef<number | null>(null); // trailing trail re-datum — rebuilding the curtain per-frame is what made the drag lag
  const lastUserPitchAtRef = useRef<number>(0); // last REAL pitch gesture — the restore never fights it
  useEffect(() => {
    terrainExagRef.current = terrainExag;
    try { window.localStorage.setItem(TERRAIN_EXAG_KEY, String(terrainExag)); } catch {}
  }, [terrainExag]);
  // Wind vectors + temperature labels — sampled point grid (HONEST: OWM
  // tiles carry no vector data; numbers come from point samples, arrows
  // never denser than the sampling — the note shows real spacing).
  const [windArrows, setWindArrows] = useState(true);
  const [tempLabels, setTempLabels] = useState(false);
  // site-wide unit system (imperial|metric; lib/units.ts). useSyncExternalStore
  // keeps panel JSX (legends, chips, the toggle itself) re-rendering on change;
  // click handlers read the live pref at call time through the fmt* helpers.
  const unitSystem = useSyncExternalStore(subscribeUnits, getUnits, getUnits);
  // weather temp labels follow the global pref by default; its own °F/°C
  // chip still overrides for the map-label layer specifically.
  // ONE unit system site-wide (human 2026-07-20: "have that change all
  // units thru the entire site when switched"): the temperature-label
  // display follows the site setting; its layer-panel °F/°C button is
  // just another entry point to the SAME setting (setUnits below).
  const [tempUnitF, setTempUnitF] = useState(() => getUnits() === "imperial");
  useEffect(() => subscribeUnits(() => setTempUnitF(getUnits() === "imperial")), []);
  useEffect(() => { setTempUnitF(unitSystem === "imperial"); }, [unitSystem]);
  const [wxGrid, setWxGrid] = useState<any>(null);
  useEffect(() => {
    const onHash = () => {
      setFilingsOpen(window.location.hash === "#/data/filings");
      setEarningsOpen(window.location.hash === "#/data/earnings");
      setShortvolOpen(window.location.hash === "#/data/short-volume");
      setAttentionOpen(window.location.hash === "#/data/attention");
      setWikiAttentionSignalOpen(window.location.hash === "#/data/wiki-attention-signal");
      setCotOpen(window.location.hash === "#/data/cot");
      setGraphOpen(window.location.hash === "#/data/graph");
      setStreamsOpen(window.location.hash === "#/data/streams");
      setQualityOpen(window.location.hash === "#/data/quality");
      setSignalsOpen(window.location.hash === "#/data/signals");
      setValidatedSignalsOpen(window.location.hash === "#/data/validated-signals");
      setPipelineHealthOpen(window.location.hash === "#/data/pipeline-health");
      setGridStressOpen(window.location.hash === "#/data/grid-stress");
      setCropCondOpen(window.location.hash === "#/data/crop-conditions");
      setDroughtOpen(window.location.hash === "#/data/drought");
      setFiresFacilitiesOpen(window.location.hash === "#/data/fires-near-facilities");
      setAirQualityOpen(window.location.hash === "#/data/air-quality");
      setPortImportsOpen(window.location.hash === "#/data/imports");
      setPlantsAlertsOpen(window.location.hash === "#/data/plants-under-alerts");
      setRailTrafficOpen(window.location.hash === "#/data/rail-traffic");
      setFacilityEventsOpen(window.location.hash === "#/data/facility-events");
      setAppStoreOpen(window.location.hash === "#/data/appstore-rankings");
      setGithubActivityOpen(window.location.hash === "#/data/github-activity");
      setVixTermOpen(window.location.hash === "#/data/vix-term-structure");
      setJodiOilOpen(window.location.hash === "#/data/jodi-oil-stocks");
      setDtccSwapsOpen(window.location.hash === "#/data/dtcc-swaps");
      setFmcsaOosOpen(window.location.hash === "#/data/fmcsa-oos");
      setXbrlFundamentalsOpen(window.location.hash === "#/data/xbrl-fundamentals");
      setEuMacroOpen(window.location.hash === "#/data/eu-macro");
      setFilings13fOpen(window.location.hash === "#/data/filings13f");
      setFredMacroOpen(window.location.hash === "#/data/fred-macro");
      setShortInterestOpen(window.location.hash === "#/data/short-interest");
      setUnComtradeOpen(window.location.hash === "#/data/un-comtrade");
      setNrcStatusOpen(window.location.hash === "#/data/nrc-reactor-status");
      setPlantOpsOpen(window.location.hash === "#/data/plant-operations");
      setMethaneHotspotsOpen(window.location.hash === "#/data/methane-hotspots");
      setAtsSummaryOpen(window.location.hash === "#/data/ats-summary");
      setMidasOpen(window.location.hash === "#/data/midas");
      setGnssIntegrityOpen(window.location.hash === "#/data/gnss-integrity");
      setEuPowerOpen(window.location.hash === "#/data/eu-power");
      setSecFtdOpen(window.location.hash === "#/data/ftd");
      setFleetUtilOpen(window.location.hash === "#/data/fleet-utilization");
      setGridDemandOpen(window.location.hash === "#/data/grid-demand");
      setGridGenerationOpen(window.location.hash === "#/data/grid-generation");
      setOccVolumeOpen(window.location.hash === "#/data/occ-volume");
      setTffOpen(window.location.hash === "#/data/tff");
      setTreasuryAuctionsOpen(window.location.hash === "#/data/treasury-auctions");
      setTreasuryDtsOpen(window.location.hash === "#/data/treasury-dts");
      setFdaEventsOpen(window.location.hash === "#/data/fda-events");
      setClinicalTrialsOpen(window.location.hash === "#/data/clinical-trials");
      setVehicleComplaintsOpen(window.location.hash === "#/data/vehicle-complaints");
      setBankFailuresOpen(window.location.hash === "#/data/bank-failures");
      setContractsOpen(window.location.hash === "#/data/contracts");
      setPortDwellOpen(window.location.hash === "#/data/port-dwell");
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  // v2.4 eternal-spinner rule (DESIGN.md): every status change is
  // timestamped; a watchdog upgrades any bare "loading" older than 30s to a
  // designed retrying note so no spinner ever lives unexplained.
  const statusAtRef = useRef<Record<string, number>>({});
  const setStatus = useCallback((id: string, status: RuntimeStatus, count?: number, note?: string) => {
    statusAtRef.current[id] = Date.now();
    setRuntime(s => {
      // No-op bail ([REPAIR 2026-07-05] map perf): five default layers
      // poll on 15-60s ticks and re-reported identical status every tick —
      // each write re-rendered the whole page (18 panel rows + legend),
      // contending with the map's rAF. Identical payload → same state
      // object → React skips the render.
      const prev = s[id];
      if (prev && prev.status === status && prev.count === count && prev.note === note) return s;
      return { ...s, [id]: { status, count, note } };
    });
  }, []);
  useEffect(() => {
    const iv = window.setInterval(() => {
      setRuntime((s) => {
        let changed = false;
        const next: typeof s = { ...s };
        for (const [id, rt] of Object.entries(s)) {
          if (rt.status === "loading" && !rt.note &&
              Date.now() - (statusAtRef.current[id] || 0) > 30_000) {
            next[id] = { ...rt, note: "no response in 30s — still retrying automatically" };
            changed = true;
          }
        }
        return changed ? next : s;
      });
    }, 10_000);
    return () => window.clearInterval(iv);
  }, []);

  // Layer registry (datacore boundary) + open-tab version-skew detection.
  // [REPAIR 2026-10-14] retried until it lands (lib/layerRegistry.ts). The
  // old one-shot fetch left every panel group missing for the whole session
  // after a single startup failure. registryRetry > 0 = at least one attempt
  // failed and a retry is pending (surfaced in the panel); registryNonce
  // restarts the loop from the panel's "Retry now".
  const [versionSkew, setVersionSkew] = useState<string | null>(null);
  const [registryRetry, setRegistryRetry] = useState(0);
  const [registryNonce, setRegistryNonce] = useState(0);
  useEffect(() => runResilientLoad(async (signal) => {
    const reg = await fetchLayerRegistry<LayerMeta>(fetch, signal);
    if (signal.aborted) return;
    setLayers(reg.layers);
    setRegistryRetry(0);
    if (isVersionSkew(reg.serverVersion)) {
      setVersionSkew(reg.serverVersion);
    }
  }, (failures) => setRegistryRetry(failures + 1)), [registryNonce]);
  // overnight-tab version re-check (repair 2026-10-14, lib/tabResume.ts)
  useEffect(() => onTabResume(({ awayMs }) => {
    if (awayMs < VERSION_RECHECK_AWAY_MS) return;
    fetchLayerRegistry(fetch, timeoutSignal(LIVE_FETCH_TIMEOUT_MS))
      .then((reg) => {
        if (isVersionSkew(reg.serverVersion)) setVersionSkew(reg.serverVersion);
      })
      .catch(() => { /* next resume tries again; the feeds refresh regardless */ });
  }), []);

  // ── A1 VIEW MEMORY (lib/mapViewMemory.ts) ──
  // Once the registry lands: a restored id the registry no longer lists is
  // dropped; one it lists but that cannot run now (awaiting key, feed down)
  // is HELD — switched off so it is not fetched, still saved so it comes back.
  const viewHeldRef = useRef<string[]>([]);
  const viewRegistryIdsRef = useRef<Set<string> | undefined>(undefined);
  const viewWriterRef = useRef<MapViewWriter | null>(null);
  if (bootView.persist && !viewWriterRef.current) {
    viewWriterRef.current = new MapViewWriter(BOOT_STORE, {
      layers: Object.keys(bootView.layers), camera: bootView.camera,
    });
  }
  useEffect(() => {
    if (!layers.length || viewRegistryIdsRef.current) return;
    viewRegistryIdsRef.current = new Set(layers.map((l) => l.id));
    const reg = layers.map((l) => ({ id: l.id, status: l.status }));
    setEnabled((s) => {
      const r = reconcileLayers(s, reg);
      viewHeldRef.current = r.held;
      return r.enabled;
    });
  }, [layers]);
  // writes are driven from STATE: the layer map here, a camera sample below
  useEffect(() => {
    viewWriterRef.current?.setLayers(layersToSave(enabled, viewHeldRef.current, viewRegistryIdsRef.current));
  }, [enabled]);
  // The camera is SAMPLED on the shared frame loop (~1 Hz) and written once it
  // has settled — no map-event handler (Law I), nothing visual recomputed.
  // Page hide / unmount flush whatever is pending.
  useEffect(() => {
    const map = mapRef.current;
    const writer = viewWriterRef.current;
    if (!map || !mapReady || !writer) return;
    let lastSample = -Infinity;
    const off = frameCore().register((_dt, nowMs) => {
      if (nowMs - lastSample < CAMERA_SAMPLE_MS) return;
      lastSample = nowMs;
      writer.setCamera(readCamera(map));
    }, PRIORITY.RENDER, { label: "view-memory" });
    const onHide = () => { writer.setCamera(readCamera(map)); writer.flush(); };
    const offLeave = onPageLeave(onHide); // pagehide, or the tab going hidden
    return () => {
      off();
      offLeave();
      onHide();
    };
  }, [mapReady]);

  // Map bootstrap (maplibre JS lazy-loaded to keep the main bundle lean)
  useEffect(() => {
    let cancelled = false;
    let offScaleUnits: (() => void) | null = null;
    let offDrapeGuard: (() => void) | null = null;
    let bakeKeeper: TerrainBakeKeeper | null = null;
    (async () => {
      try {
        const maplibregl = (await import("maplibre-gl")).default;
        if (cancelled || !mapContainer.current || mapRef.current) return;
        glRef.current = maplibregl;
        // Perceived speed: raise the tile-fetch concurrency ceiling (default 16)
        // so imagery/DEM/GIBS fill faster on pan and zoom. Global to maplibre.
        try { (maplibregl as any).setMaxParallelImageRequests?.(32); } catch {}
        // pmtiles:// protocol (single static file on our origin, range
        // requests — powers the OSM grid layer; registration is idempotent)
        try {
          const { Protocol } = await import("pmtiles");
          maplibregl.addProtocol("pmtiles", new Protocol().tile);
        } catch {}
        // W1 globe: feature-detect on the loaded library (an older bundle
        // or constrained runtime without setProjection degrades to flat
        // with the toggle disabled), then bake the initial projection into
        // the style so the first paint is already in the preferred mode.
        const canGlobe = typeof (maplibregl.Map.prototype as any).setProjection === "function";
        setGlobeSupport(canGlobe ? "ok" : "unavailable");
        // safe mode: mercator, not globe — the globe path is the heavier one and
        // is what the crashing sessions were in (inSpace:true, negative zoom)
        const startGlobe = canGlobe && !BOOT_SAFE && readGlobePref();
        bmark("map-create", { globe: startGlobe, safe: BOOT_SAFE });
        const map = new maplibregl.Map({
          container: mapContainer.current,
          // flight-track handoff (2026-07-20): near-grazing tilt for the
          // curtain (was 80 from the round-8 realism pass). Capped at 84,
          // NOT the prototype's 88: MapLibre marks pitch >~85 experimental,
          // and near-horizon views explode the visible tile cover — the
          // "system freezes constantly" live report. Matches the rig's
          // RIG_PITCH_MAX so the pitch goal is always reachable.
          maxPitch: 84,
          // ZOOM RE-RENDER FROM CACHE (round 17: "if i zoom in and out …
          // it shows me the square tiles building"): retain tiles across
          // more zoom levels (default 5) so zooming back through levels
          // redraws from cache instead of re-fetching/re-decoding — with
          // terrain on, every re-fetched tile also re-drapes, which is
          // what made the squares so visible there. First visits still
          // pay the network once; repeats are instant.
          // 8, except on shared-memory Intel integrated GPUs (2026-08-01):
          // field losses #3/#5 show the map's context dying alone with the GPU
          // process still alive — the eviction signature — on a chip whose
          // "VRAM" is the same RAM everything else uses. The 8-level retention
          // (round 17, zoom re-render from cache) multiplies GPU tile memory
          // for a nicety those machines cannot afford; MapLibre's default 5 is
          // the fallback. ROLLBACK TRIGGER: if integrated-GPU users report the
          // round-17 "square tiles building" regression without crash relief,
          // revert to 8 and pursue proposal C instead.
          maxTileCacheZoomLevels: INTEGRATED_GPU ? 5 : 8,
          // Rendering & Motion Law (Law II) — fadeDuration (symbol fade),
          // maxTileCacheSize (hard tile ceiling, the integrated-GPU
          // context-loss lever above only bounds LEVELS, not total tiles)
          // and refreshExpiredTiles. Reasoning lives with the constants in
          // render/mapBaseConfig.ts, not inline.
          ...baseMapMotionOptions(),
          style: {
            version: 8,
            ...(startGlobe ? { projection: { type: "globe" } } : {}),
            glyphs: "https://demotiles.maplibre.org/font/{fontstack}/{range}.pbf",
            sources: {
              imagery: { type: "raster", tiles: [IMAGERY_TILES], tileSize: 256, attribution: IMAGERY_ATTRIB },
              // Law II.2 pinned base (A3, 2026-12-05): the same imagery capped at
              // IMAGERY_PIN_MAXZOOM in its own tile cache, drawn UNDER the main
              // layer — a few low-zoom tiles nothing else evicts, so a region the
              // main layer has not loaded yet is softer, never blank
              "imagery-pin": { type: "raster", tiles: [IMAGERY_TILES], tileSize: 256, maxzoom: IMAGERY_PIN_MAXZOOM },
            },
            layers: [
              { id: "bg", type: "background", paint: { "background-color": "#050a13" } },
              // Rendering & Motion Law II.1. This was `raster-fade-duration:
              // 0` for perceived speed — but a tile appearing instantly at
              // full opacity over its upscaled parent is a HARD POP on every
              // zoom step, which is exactly what the moon/base "flicker on
              // zoom" report describes. RASTER_FADE_MS turns the snap into a
              // resolve; the parent is always present underneath, so the fade
              // costs no blankness. Saturation/contrast lift unchanged.
              { id: "imagery-pin", type: "raster", source: "imagery-pin",
                paint: baseRasterPaint({ "raster-saturation": 0.18, "raster-contrast": 0.12 }) },
              { id: "imagery", type: "raster", source: "imagery",
                paint: baseRasterPaint({ "raster-saturation": 0.18, "raster-contrast": 0.12 }) },
            ],
          },
          // A1: the camera this browser left the map in, else the US default
          center: bootView.camera ? [bootView.camera.lng, bootView.camera.lat] : [-96.77, 37.5],
          zoom: bootView.camera ? bootView.camera.zoom : 3.6,
          ...(bootView.camera ? { bearing: bootView.camera.bearing, pitch: bootView.camera.pitch } : {}),
          attributionControl: { compact: true } as any,
          // flight-track handoff (2026-07-20): the nav cluster owns the
          // keyboard (Q/E rotate, R/F tilt, arrows pan, +/− zoom — window-
          // level, no canvas focus needed); MapLibre's own handler would
          // double-fire on arrows/+/-.
          keyboard: false,
        });
        // (2026-07-20) The stock NavigationControl (compass + zoom, bottom-
        // left since v2.4) is REPLACED by the handoff's right-edge nav
        // cluster (MapNavCluster: compass dial + rotate/tilt/zoom/pan hold-
        // buttons + reset) — one navigation system, site-wide on every 3D
        // map view. The zoom-seam button intercepts moved with it.
        // Scale bar is now our OWN combined bottom status bar (2026-07-22:
        // "build our own … put that and the capture data in one thing at
        // the bottom") — see vt-map-statusbar below. MapLibre's
        // ScaleControl is retired so there is exactly one scale readout.
        mapRef.current = map;
        // One zoom feel across the Earth base and the celestial views. No-op
        // against MapLibre 5.24 (its default is already 1/450) — it exists so
        // the two cannot drift apart silently if either side is retuned.
        applyWheelZoomRate(map as any);
        // Perf-harness hook (scripts/visual_check.mjs drives pans through this).
        (window as any).__vtMap = map;
        // DRAPE-ORDER GUARD (terrain lag root cause, probe-proven
        // 2026-07-20): a custom GL layer buried under a draped layer splits
        // MapLibre's terrain texture stack and defeats the RTT cache —
        // 588ms/frame buried vs 180ms floated in the same scene. Layers
        // mount in async order all over this file, so the guard re-floats
        // buried customs on every styledata instead of trusting add order.
        offDrapeGuard = installDrapeOrderGuard(map as any);
        // TERRAIN BAKE KEEPER (2026-12-07): a data tick on a source that only
        // feeds icons (aircraft, vessels, trains…) no longer frees MapLibre's
        // terrain bake — only sources that draw into it do. One re-bake per
        // tick per live layer was the cost left after the one-stack fix.
        bakeKeeper = installTerrainBakeKeeper(map as unknown as Parameters<typeof installTerrainBakeKeeper>[0]);
        (window as unknown as BakeKeeperSeam).__vtBakeKeeper = bakeKeeper; // harness seam (prod-inert, like __vtMap)
        let readyFired = false;
        const ready = () => {
          if (cancelled || readyFired) return;
          readyFired = true;
          window.clearInterval(stylePoll);
          try { map.resize(); } catch {}
          // attribution collapsed by default (2026-07-22: "get rid of toggle
          // attributions on the page of the map") — MapLibre opens the
          // compact <details> on a wide map; close it so only the ⓘ shows,
          // credits one click away (licensing stays reachable).
          try { map.getContainer().querySelector(".maplibregl-ctrl-attrib")?.removeAttribute("open"); } catch {}
          setMapReady(true);
          // STARTUP TTI (2026-07-22: skeleton-clear crept ~250ms over the
          // gate as symbol layers accumulated — registerIcons is the one
          // pre-ready call that scales with layer count, and it adds every
          // layer's SDF icon synchronously). Defer it to the next frame:
          // the skeleton clears the instant the BASE map is interactive,
          // and icons are only consumed by symbol layers, which mount
          // behind mapSettled below — so nothing needs them this frame.
          requestAnimationFrame(() => { if (!cancelled) { try { registerIcons(map); } catch {} } });
          // v2.4 deferred mount: heavy default-on layers wait for the first
          // post-ready idle (base map + aircraft win the initial contention);
          // 4s failsafe so tile errors can't starve them forever.
          map.once("idle", () => {
            if (cancelled) return;
            setMapSettled(true);
            bmark("first-idle");
            // Declare the boot healthy only after surviving a while PAST first
            // idle. Clearing the marker at idle would call a crash-loop clean:
            // the OOM hit ~190s in, long after the map settled.
            // fast path only; the wall-clock timer below is the guarantee
            window.setTimeout(() => { if (!cancelled) { bootComplete(BOOT_STORE); bmark("healthy-idle"); } }, 8000);
          });
          window.setTimeout(() => { if (!cancelled) setMapSettled(true); }, 4000);
        };
        map.once("load", ready);
        map.once("idle", ready);
        const stylePoll = window.setInterval(() => {
          try { if (map.isStyleLoaded()) ready(); } catch {}
        }, 400);
        // Failsafe: a hostile network (tiles resetting forever) must degrade
        // to a usable map with layer-level error states, never a dead page.
        window.setTimeout(ready, 8000);
        map.on("error", (e: any) => {
          const msg = e?.error?.message || "";
          // WebGL creation blocked (2026-07-22: Chrome blocks a page's
          // WebGL after repeated context losses — "context loss and was
          // blocked" / "Failed to initialize WebGL"). Show a friendly,
          // actionable message, never the raw error JSON.
          if (/webgl|context loss|context creation/i.test(msg)) { setMapError(WEBGL_BLOCKED_MSG); return; }
          if (readyFired) return;
          if (/style/i.test(msg)) setMapError(msg);
        });
      } catch (e: any) {
        const m = String(e?.message || "");
        setMapError(/webgl|context loss|context creation/i.test(m) ? WEBGL_BLOCKED_MSG : (e?.message || "Map failed to load"));
      }
    })();
    return () => {
      cancelled = true;
      try { offScaleUnits?.(); } catch {}
      try { offDrapeGuard?.(); } catch {}
      bakeKeeper?.dispose();
      (window as unknown as BakeKeeperSeam).__vtBakeKeeper = undefined;
      try { delete (window as any).__vtMap; } catch {}
      try { mapRef.current?.remove(); mapRef.current = null; } catch {}
    };
  }, []);

  // Escape closes card / tooltip / (phone) panel
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      // space frame: Escape = fly home — a continuous flight back through
      // the seam (the frame exits itself on landing), never a scene cut
      if (spaceActiveRef.current) { try { spaceHandleRef.current?.flyHome(); } catch {} return; }
      setDetail(null);
      clearTrail();
      // AUDIT FIX (drive-caught 2026-07-18): Esc must be equivalent to the
      // card's ✕ — it closed the satellite card but left the FOLLOW camera
      // running with no card on screen (no way left to end it; every later
      // camera move got re-centered onto the craft each tick).
      stopSatFocusRef.current?.();
      setDetailMin(false);
      setShowRawInfo(false);
      setAnalystOpen(false); // DESIGN.md: Escape closes panels/popovers
      setTimescrubOpen(false);
      if (window.innerWidth < 768) setPanelOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // TAP-AWAY DISMISS (2026-07-18 directive §1): a map click that NO layer
  // handler claims closes the open card — same teardown as the ✕. MapLibre
  // dispatches all click handlers synchronously, and every handler that
  // opens/replaces a card goes through setDetail (which bumps detailSeqRef),
  // so "seq unchanged one tick later" = genuinely empty ground. The
  // satellite layer's own empty-ground coverage report keeps priority (it
  // sets a card, so the seq moves and this dismisser stays silent).
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    const onClick = () => {
      const seq = detailSeqRef.current;
      window.setTimeout(() => {
        if (detailSeqRef.current !== seq) return; // a handler claimed the click
        if (!detailRef.current) return;           // nothing open
        setDetail(null);
        setDetailMin(false);
        clearTrail();
        stopSatFocusRef.current?.();
      }, 60);
    };
    map.on("click", onClick);
    return () => { try { map.off("click", onClick); } catch {} };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mapReady]);

  // CONTINUOUS ZOOM SEAM: at the zoom floor further wheel-out is inert to
  // MapLibre — read the raw gesture and hand the SAME motion straight to the
  // space frame (≥60 accumulated deltaY inside 400ms windows ≈ one real
  // notch, so "keep zooming out" simply keeps going; trackpad micro-jitter
  // never triggers). The accumulated delta is forwarded as the frame's first
  // zoom impulse — no dead notch at the boundary. The ☉ chip (shown while
  // atZoomFloor) is the touch/a11y path and triggers the same continuous
  // outward fly, never a scene swap.
  // CONTINUOUS ZOOM SEAM (celestial v2 B1 §1: ONE camera, NO entry button —
  // the ☉ chip is deleted): at the zoom floor every further zoom-OUT input
  // is inert to MapLibre, so each input path reads its own raw gesture and
  // hands the SAME motion straight to the space frame:
  //  · wheel — ≥SEAM_ENTRY_DELTAY accumulated deltaY inside 400ms windows
  //    ≈ one real notch ("keep zooming out" simply keeps going; trackpad
  //    micro-jitter never triggers), the accumulated delta forwarded as the
  //    frame's first zoom impulse — no dead notch at the boundary;
  //  · the map's +/- NavigationControl BUTTONS — a zoom-out click at the
  //    floor enters the frame with one button-step (×2, exactly one map
  //    zoom level); while the frame is active the same buttons keep working
  //    (capture-intercepted before MapLibre's own handler) and a zoom-in
  //    click near the seam rides the frame's own scale>1 handback;
  //  · pinch — two-finger pinch-in past the floor accumulates the gesture's
  //    scale ratio and enters with the equivalent deltaY (in-frame pinch is
  //    the frame's own pointer handling);
  //  · keyboard +/- — same step as the buttons.
  // Zoom-in return needs no wiring here: inside the frame every input
  // shrinks camera distance until the anchor scale crosses 1 and the frame
  // hands the camera back to MapLibre (onExitToMap) — the exact reverse.
  useEffect(() => {
    if (!mapReady) return;
    const map = mapRef.current;
    const el = mapContainer.current;
    if (!map || !el) return;
    const atFloor = () => {
      try { return map.getZoom() <= map.getMinZoom() + 0.05; } catch { return false; }
    };
    // (2026-07-20) The NavigationControl zoom-button intercepts and the
    // undisable-at-floor shim moved into the nav cluster's own callbacks:
    // MapNavCluster's zoom-out hold calls onZoomOutAtFloor (seam entry) and
    // its suspended (space) mode routes both zoom buttons straight to
    // spaceHandleRef.nudgeZoom — no DOM interception needed.
    // wheel
    let acc = 0;
    let timer: number | null = null;
    const onWheel = (e: WheelEvent) => {
      if (spaceActiveRef.current || e.deltaY <= 0) return;
      if (!atFloor()) { acc = 0; return; }
      acc += e.deltaY;
      if (timer) window.clearTimeout(timer);
      timer = window.setTimeout(() => { acc = 0; }, 400);
      if (acc >= SEAM_ENTRY_DELTAY) { const carry = acc; acc = 0; void enterSpace({ nudgeDeltaY: carry }); }
    };
    // keyboard +/- (the map's own keyboard handler is disabled in space;
    // typing surfaces — inputs, the analyst pane — are never hijacked)
    const onKeyDown = (e: KeyboardEvent) => {
      const zin = e.key === "+" || e.key === "=";
      const zout = e.key === "-" || e.key === "_";
      if ((!zin && !zout) || e.ctrlKey || e.metaKey || e.altKey) return;
      const t = e.target as HTMLElement | null;
      if (t?.closest?.("input, textarea, select, [contenteditable=true]")) return;
      if (spaceActiveRef.current) {
        e.preventDefault();
        try { spaceHandleRef.current?.nudgeZoom(zout ? ZOOM_BUTTON_DELTAY : -ZOOM_BUTTON_DELTAY); } catch {}
      } else if (zout && atFloor()) {
        e.preventDefault();
        void enterSpace({ nudgeDeltaY: ZOOM_BUTTON_DELTAY });
      }
    };
    // pinch-in past the floor (passive observers — MapLibre keeps its own
    // gesture handling; we only watch for the clamped-at-the-floor case)
    const touches = new Map<number, { x: number; y: number }>();
    let pinchPrev = 0;
    let pinchAcc = 1;
    const onPointerDown = (e: PointerEvent) => {
      if (e.pointerType !== "touch") return;
      touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (touches.size === 2) {
        const [a, b] = Array.from(touches.values());
        pinchPrev = Math.hypot(a.x - b.x, a.y - b.y);
        pinchAcc = 1;
      }
    };
    const onPointerMove = (e: PointerEvent) => {
      if (spaceActiveRef.current || e.pointerType !== "touch" || !touches.has(e.pointerId)) return;
      touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (touches.size !== 2) return;
      const [a, b] = Array.from(touches.values());
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      if (pinchPrev > 0 && d > 0) {
        if (atFloor()) {
          pinchAcc *= pinchPrev / d; // >1 ⇒ fingers closing ⇒ zooming out
          if (pinchAcc >= 1.25) {
            const carry = wheelDeltaForFactor(pinchAcc);
            pinchAcc = 1;
            touches.clear();
            void enterSpace({ nudgeDeltaY: carry });
          }
        } else {
          pinchAcc = 1;
        }
      }
      pinchPrev = d;
    };
    const onPointerEnd = (e: PointerEvent) => {
      touches.delete(e.pointerId);
      pinchPrev = 0;
      pinchAcc = 1;
    };
    el.addEventListener("wheel", onWheel, { capture: true, passive: true });
    window.addEventListener("keydown", onKeyDown);
    el.addEventListener("pointerdown", onPointerDown, { capture: true, passive: true });
    el.addEventListener("pointermove", onPointerMove, { capture: true, passive: true });
    el.addEventListener("pointerup", onPointerEnd, { capture: true, passive: true });
    el.addEventListener("pointercancel", onPointerEnd, { capture: true, passive: true });
    return () => {
      el.removeEventListener("wheel", onWheel, { capture: true } as any);
      window.removeEventListener("keydown", onKeyDown);
      el.removeEventListener("pointerdown", onPointerDown, { capture: true } as any);
      el.removeEventListener("pointermove", onPointerMove, { capture: true } as any);
      el.removeEventListener("pointerup", onPointerEnd, { capture: true } as any);
      el.removeEventListener("pointercancel", onPointerEnd, { capture: true } as any);
      if (timer) window.clearTimeout(timer);
    };
  }, [mapReady, enterSpace]);

  // SESSION BREADCRUMBS state (2026-07-18): the followed aircraft's live
  // fixes this session (display-only; the archive stays the recorded
  // truth), and the last fetched archived track so a fresh crumb can
  // repaint the merged trail WITHOUT hitting the track endpoint.
  const airCrumbsRef = useRef<{ id: string | null; crumbs: Crumb[] }>({ id: null, crumbs: [] });
  const archivedTrackRef = useRef<{ kind: string; id: string; raw: TrackPoint[] } | null>(null);
  // The followed plane's latest REAL fix and the model that draws it.
  // `motion` (2026-11-19) is the ONE model of where this plane is DRAWN
  // (lib/air/planeMotion.ts): the tail's end, the plane, its tag and the
  // follow camera all read it, so the line can never run ahead of the plane.
  const airFollowLiveRef = useRef<{ id: string; fix: Crumb; motion: PlaneMotion } | null>(null);
  // the last feed answer's own clock (area snapshot `time` / worldwide flag)
  // and when it arrived: a row's position is as old as the feed says, never
  // "true now" (feedRowAgeMs)
  const airPayloadMetaRef = useRef<{ global: boolean; time: unknown; at: unknown; recvWallMs: number } | null>(null);
  // seconds of display glide the feed renderers are applying right now, so a
  // newly selected plane starts where its icon is drawn (set by the layer)
  const airDrawnGlideSecRef = useRef<() => number>(() => 0);
  // A live fix the watched-plane lookup found OUTSIDE the viewport feed
  // (worldwide snapshot / tracked registry — 2026-09-30 N843S): the curtain
  // seed below uses it when the clicked row is not in airPayloadRef yet.
  const watchedSeedRef = useRef<{ id: string; callsign: string | null; fix: Crumb; mfix: MotionFix } | null>(null);
  // The selected plane's last REAL callsign seen in any feed row this
  // selection — the plan query keeps sending it after the row leaves the
  // viewport feed (a NONE plan was the symptom of sending none).
  const selectedCallsignRef = useRef<{ id: string; callsign: string } | null>(null);
  // wireLivePoints' poll-loop re-arm (repair 2026-08-05): lets a freshly
  // opened plane card cancel the pending SLOW timer and adopt the 2s fast
  // cadence immediately instead of waiting out up to a full slow period.
  const airPollRearmRef = useRef<(() => void) | null>(null);
  // Ground-elevation memo for the terrain-following curtain base — keyed by
  // terrain config (source|exaggeration: queryTerrainElevation's result
  // already includes the exaggeration, so a slider move changes every value).
  // 25s TTL: DEM tiles that load AFTER a query returned 0 refine the base on
  // the next cycle instead of freezing flat. Archived points never move, so
  // the 300ms glide-tick rebuild is Map hits + one query for the moving tail.
  const groundElevCacheRef = useRef<{ cfg: string; at: number; m: Map<string, number> }>({ cfg: "", at: 0, m: new Map() });

  // ── FLIGHT TRACK 3D state (design_handoff_flight_track_3d, 2026-07-20) ──
  // The selected aircraft's densified track model — ONE model feeds the 3D
  // layer, the profile chart, the marker/tag and the flight-card readouts
  // (terrain sampled once per point, the handoff's shared-samples contract).
  const flightTrackRef = useRef<FlightTrackLayer | null>(null);
  const trackSamplesRef = useRef<{
    id: string;
    samples: TrackSample[];
    altMin: number;
    altMax: number;
    merc: Float32Array;
    groundZ: Float32Array; // display datum (exaggeration-scaled)
    groundM: Float32Array; // REAL meters (for the profile chart / AGL)
    altDisp: Float32Array; // DISPLAY altitudes (AGL flat / mesh-clamped MSL) — GL consumers
  } | null>(null);
  // ONE playback clock shared by the profile playhead, the 3D marker and
  // the card readouts (they can never disagree). live=true → pinned to the
  // newest fix; false → replaying history at clock.t.
  const flightClockRef = useRef<FlightClock>({ t: 0, live: true, playing: false });
  // plane-tracking T3 (2026-08-08): watchlist re-render tick + per-card trips
  const [wlTick, setWlTick] = useState(0);
  useEffect(() => subscribeWatchlist(() => setWlTick((t) => t + 1)), []);
  const [cardTrips, setCardTrips] = useState<{ hex: string; trips: any[]; coverageNote: string; error?: boolean } | null>(null);
  const [tripReplay, setTripReplay] = useState<number | null>(null); // start_t of the replayed trip
  // "retry" on the unavailable note bumps this (the uncached 30-day archive
  // scan measured ~114 s live on 2026-09-30 — a first read can fail/time out)
  const [tripsRetry, setTripsRetry] = useState(0);
  useEffect(() => {
    // trips arrive async after an aircraft card opens; hex change resets
    const hex = detail?.kind === "aircraft" ? String(detail.trailId || "") : "";
    setCardTrips(null);
    setTripReplay(null);
    if (!/^[0-9a-f]{6}$/i.test(hex)) return;
    let gone = false;
    (async () => {
      try {
        const r = await fetch(`/api/data/aircraft/trips/${hex.toLowerCase()}`);
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (!gone) setCardTrips({ hex: hex.toLowerCase(), trips: d.trips || [], coverageNote: d.coverage?.note || "" });
      } catch {
        if (!gone) setCardTrips({ hex: hex.toLowerCase(), trips: [], coverageNote: "", error: true });
      }
    })();
    return () => { gone = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [detail?.kind === "aircraft" ? detail?.trailId : null, tripsRetry]);
  const [flightProfile, setFlightProfile] = useState<{
    samples: TrackSample[]; groundM: Float32Array; altMin: number; altMax: number;
    tzMarks: { t: number; label: string }[];
  } | null>(null);
  // tz-crossing cache (computeTzCrossings walks every densified sample —
  // an unchanged track must not re-pay the zone lookups every 30s repaint)
  const tzXCacheRef = useRef<{ key: string; val: TzCrossing[] } | null>(null);
  // AUTO-ON guard (human 2026-08-11: "it come on automatically if your
  // click on plane and it passes a time zone"): enables once per selected
  // flight, so the user turning the layer off afterwards STAYS off
  const tzAutoRef = useRef<string | null>(null);
  // Follow-aircraft camera lock (handoff flight card): target tracks the
  // craft, heading/tilt/zoom stay the user's. Ref mirrors state for the
  // per-frame rig getter.
  const [flightFollow, setFlightFollow] = useState(false);
  const flightFollowRef = useRef(false);
  // a real drag hands the camera back (the same convention as the sat
  // ground lock) — and disarms a click-frame ease that hasn't landed yet
  const pendingFollowRef = useRef<string | null>(null);
  useEffect(() => {
    if (!mapReady) return;
    const map = mapRef.current;
    if (!map) return;
    const release = () => {
      // UNBREAKABLE FOLLOW (human 2026-07-21 round 16: "it needs to keep it
      // in view regardless of what i do with the camera/views"): an ACTIVE
      // flight follow now survives every gesture — drags orbit the plane
      // (the rig re-locks center each frame), zoom stays around center.
      // Only a not-yet-landed click-frame ease still disarms, so a drag
      // during the initial approach doesn't ambush the camera later.
      pendingFollowRef.current = null;
    };
    try { map.on("dragstart", release); } catch {}
    return () => { try { map.off("dragstart", release); } catch {} };
  }, [mapReady]);
  // GL context recovery (2026-07-20 "white page sometimes" report; deepened
  // by the stability audit): on restore MapLibre re-applies the serialized
  // style — but style serialization SKIPS custom layers (maplibre
  // style.serialize, type !== 'custom'), so every custom GL layer silently
  // vanishes until its owner effect happens to re-run. The registry holds
  // the LIVE instances (owner effects register/unregister); the restore
  // handler re-adds any that MapLibre dropped — their self-healing GL paths
  // rebuild programs/buffers on the recovered context, and the drape-order
  // guard re-floats them above the draped layers.
  const customLayerRegistryRef = useRef<Map<string, any>>(new Map());
  // GL context lost and never restored (GPU reset/driver death — the OTHER
  // blank-canvas mechanism): after 8s without a restore event the map is
  // gone for good and only a reload brings it back — say so ON the canvas
  // instead of leaving a silent dead screen (2026-07-21 blank-page work).
  const [glLost, setGlLost] = useState(false);
  // last aircraft payload + rebuilder — the terrain toggle re-datums the
  // silhouettes immediately (displayAltReal switches AGL↔clamped-MSL)
  // instead of waiting up to 15s for the next poll
  const airPayloadRef = useRef<any[]>([]);
  const airRebuildRef = useRef<(() => void) | null>(null);
  useEffect(() => {
    if (!mapReady) return;
    const map = mapRef.current;
    if (!map) return;
    // ONE re-add path for every registered custom layer (lib/layerKeeper,
    // 2026-09-30 "the curtain disappeared after fullscreen until I clicked
    // the plane again"): a frameCore poll — never a map-event handler (Law
    // I) — re-adds whatever a context restore / style rebuild dropped, the
    // gray plan just under the live curtain. The restore EVENT now only
    // repaints; the keeper notices the missing layers on its next check
    // (the restore fires while the re-applied style is still loading — the
    // keeper simply waits for isStyleLoaded, no retry timers).
    const stopKeeper = startLayerKeeper({
      map: map as unknown as KeeperMapLike,
      registry: customLayerRegistryRef.current,
      beforeOf: (id) => (id === PLAN_LAYER_ID ? "flight-track-3d" : undefined),
      onRestored: (ids) => {
        bmark("layers-restored", { ids: ids.join(",") });
        // the datum may have changed with the context (terrain re-created)
        if (ids.includes("flight-track-3d")) repaintTrail3d();
      },
    });
    const onRestore = () => { map.triggerRepaint(); };
    map.on("webglcontextrestored" as any, onRestore);
    // dead-context detector: lost with no restore within 8s = the GPU is
    // not giving the context back (browser only fires restore if it can) —
    // surface the honest reload banner instead of a silent blank canvas
    let lostTimer: number | null = null;
    const canvas = (() => { try { return map.getCanvas(); } catch { return null; } })();
    const onCtxLost = () => {
      // FIRST, before any recovery decision: record what was resident. The
      // space/moon view is the newest suspect — MapLibre keeps the DEM mesh,
      // the RTT drape, every layer buffer and its tile caches alive while the
      // space frame allocates a full-screen 2D canvas plus a 2048px mosaic and
      // celestialSky holds a SECOND WebGL context, so peak GPU demand lands
      // exactly when the user is furthest from needing the Earth map at all.
      captureGlSnapshot("webglcontextlost", {
        inSpace: !!spaceActiveRef.current,
        terrainLive: (() => { try { return !!(map as any).getTerrain?.(); } catch { return null; } })(),
        terrainExag: terrainExagRef.current,
        mapZoom: (() => { try { return Number(map.getZoom().toFixed(2)); } catch { return null; } })(),
        projection: (() => { try { return ((map as any).getProjection?.() || {}).type ?? null; } catch { return null; } })(),
        styleLayers: (() => { try { return map.getStyle()?.layers?.length ?? null; } catch { return null; } })(),
      });
      if (lostTimer != null) window.clearTimeout(lostTimer);
      lostTimer = window.setTimeout(() => {
        // AUTO-RECOVERY, SAFELY (live incident 2026-07-22: pushing exag to
        // 3.0 on a software renderer lost the context; the old auto-reload
        // then reloaded straight back INTO exag 3.0, re-crashed, and after
        // a few such losses Chrome PERMANENTLY BLOCKED WebGL for the page —
        // "Web page caused context loss and was blocked", a dead map). Two
        // guards now break that cascade:
        //  1. SHED LOAD before reloading — force terrain OFF and exag back
        //     to the safe default in persisted state, so the reloaded page
        //     comes back in a light configuration that won't re-crash.
        //  2. ONE reload per 10-min window AND never within 30s of a page
        //     load (a loss right after load means the reload didn't help →
        //     go straight to the banner instead of looping).
        const GUARD = "vt-gl-auto-reload";
        let recent: number[] = [];
        try {
          recent = (JSON.parse(window.sessionStorage.getItem(GUARD) ?? "[]") as number[])
            .filter((t) => Date.now() - t < 10 * 60_000);
        } catch {}
        const sinceLoad = performance.now();
        if (recent.length < 1 && sinceLoad > 30_000) {
          try {
            window.sessionStorage.setItem(GUARD, JSON.stringify([...recent, Date.now()]));
            // shed the heaviest GPU load so the reload can't re-crash
            window.localStorage.setItem(TERRAIN_EXAG_KEY, String(TERRAIN_EXAG_DEFAULT));
            window.sessionStorage.setItem("vt-gl-safe-mode", "1");
          } catch {}
          try { window.location.reload(); return; } catch {}
        }
        setGlLost(true);
      }, 8000);
    };
    const onCtxBack = () => {
      if (lostTimer != null) { window.clearTimeout(lostTimer); lostTimer = null; }
      setGlLost(false);
    };
    canvas?.addEventListener("webglcontextlost", onCtxLost);
    canvas?.addEventListener("webglcontextrestored", onCtxBack);
    // record frame intervals so a loss can be attributed to (or cleared of) a
    // long-frame stall. Pure arithmetic in a rAF callback — it forces no layout
    // or paint of its own, and rAF is already suspended while the tab is hidden.
    startFrameRecorder();
    return () => {
      stopFrameRecorder();
      stopKeeper();
      if (lostTimer != null) window.clearTimeout(lostTimer);
      canvas?.removeEventListener("webglcontextlost", onCtxLost);
      canvas?.removeEventListener("webglcontextrestored", onCtxBack);
      try { map.off("webglcontextrestored" as any, onRestore); } catch {}
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mapReady]);
  // ── DEVICE CAPABILITY + FRAME GOVERNOR (lib/deviceTier — live incident
  // 2026-07-21: a machine lost its GL context outright with all layers +
  // terrain on; "can the computer run all the layers at once?" must be
  // MEASURED, not assumed). Startup: classify the machine (GPU class from
  // the renderer string, RAM, cores) and cap the canvas pixel ratio.
  // Runtime: rolling rAF frame-time median with hysteresis steps the ratio
  // down under sustained overload and back up after sustained calm.
  // HONESTY: adaptation never drops a layer or a number — only canvas
  // pixel density trades for smoothness, and every step surfaces in the
  // notice chip. Harness/probes pin determinism with vt-gov-off=1.
  const [deviceNotice, setDeviceNotice] = useState<string | null>(null);
  // one-time recovery notice: the GL-loss handler reloads in "safe mode"
  // (terrain exaggeration reset to default) after a context crash — tell
  // the user why their exaggeration setting changed, then clear the flag.
  useEffect(() => {
    try {
      if (window.sessionStorage.getItem("vt-gl-safe-mode") === "1") {
        window.sessionStorage.removeItem("vt-gl-safe-mode");
        setDeviceNotice("Recovered from a 3D graphics crash — terrain exaggeration was reset to keep the map stable. You can raise it again in the Terrain layer.");
      }
    } catch {}
  }, []);
  useEffect(() => {
    if (!deviceNotice) return;
    const t = window.setTimeout(() => setDeviceNotice(null), 12_000);
    return () => window.clearTimeout(t);
  }, [deviceNotice]);
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    try { if (window.sessionStorage.getItem("vt-gov-off") === "1") return; } catch {}
    let renderer = "";
    try {
      const glc: any = map.getCanvas().getContext("webgl2") || map.getCanvas().getContext("webgl");
      const dbg = glc?.getExtension?.("WEBGL_debug_renderer_info");
      renderer = glc ? String(glc.getParameter(dbg ? dbg.UNMASKED_RENDERER_WEBGL : glc.RENDERER) ?? "") : "";
    } catch {}
    const dpr = window.devicePixelRatio || 1;
    const tier = classifyDevice({
      renderer,
      deviceMemoryGB: (navigator as any).deviceMemory,
      cores: navigator.hardwareConcurrency,
      devicePixelRatio: dpr,
    });
    (window as any).__vtDeviceTier = tier; // probe/diagnostics hook
    // EXAG CEILING (2026-07-22 crash): weaker GPUs can't survive high
    // exaggeration (the re-mesh spike lost the context at 3.0 on software
    // GL). Cap the slider so the user can't drive into a loss; clamp any
    // persisted value that's already above the cap. Full-tier GPUs keep 3×.
    const exagCap = tier.tier === "full" ? TERRAIN_EXAG_MAX : 2;
    setMaxExag(exagCap);
    if (terrainExagRef.current > exagCap) {
      terrainExagRef.current = exagCap;
      setTerrainExag(exagCap);
    }
    const startRatio = Math.min(dpr, tier.pixelRatioCap);
    if (startRatio < dpr - 1e-6) {
      try { (map as any).setPixelRatio?.(startRatio); } catch {}
      setDeviceNotice(
        `Render resolution set to ${startRatio}× for this device (${tier.reasons.join("; ")}) — all layers and data stay on`,
      );
    } else if (tier.tier === "minimal") {
      // nothing to cap (already 1×) but the user deserves to know WHY the
      // 3D map feels slow on this machine — GPU acceleration is off, which
      // is usually browser settings or corporate policy, not our code
      setDeviceNotice(
        "This browser is rendering 3D without GPU acceleration (software renderer) — heavy layers will feel slow here; enabling hardware acceleration in the browser/OS restores full speed",
      );
    }
    let gov = govInit(startRatio, performance.now());
    // rAF deltas ARE the felt jank (maplibre renders inside rAF)
    const samples: number[] = [];
    let last = 0;
    let raf = requestAnimationFrame(function tick(t) {
      if (last) { samples.push(t - last); if (samples.length > 150) samples.shift(); }
      last = t;
      raf = requestAnimationFrame(tick);
    });
    const iv = window.setInterval(() => {
      if (samples.length < 30) return; // need a real window before judging
      const now = performance.now();
      const d = govStep(gov, median(samples), now);
      gov = d.state;
      // second lever: even at the 1× pixel floor, a sustained-overloaded
      // machine gets idle gaps — animation drivers (aircraft glide, vessel/
      // train steppers) skip alternate ticks while this flag is up
      const wasOver = isOverloaded();
      const over = overloadFromState(gov, now, wasOver);
      if (over !== wasOver) {
        setOverloaded(over);
        (window as any).__vtOverloaded = over; // probe hook
        if (over && d.apply == null && gov.ratio <= 1 + 1e-6) {
          setDeviceNotice(
            "This device is at its limit — animation updates halved to keep the map responsive (all layers and data stay on)",
          );
        }
      }
      if (d.apply != null) {
        try { (map as any).setPixelRatio?.(d.apply); } catch {}
        (window as any).__vtGovRatio = d.apply; // probe hook
        setDeviceNotice(d.note ?? null);
      }
    }, 2_000);
    return () => { cancelAnimationFrame(raf); window.clearInterval(iv); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mapReady]);
  // ── CLICK-OFF DESELECT (human 2026-07-21 round 16: "i click off the
  // plane and it keeps the curtain it should go away the second i click
  // off the plane to something else"). Runs one macrotask after every
  // other click handler on the same event: the plane pick stamps
  // __vtAirClaim; landed feature/sat/coverage handlers stamp __vtFeatClaim.
  // No claim = empty ground → plane card AND curtain close. Feature claim =
  // something else selected → its new card stays, the plane curtain still
  // clears. Camera drags never emit 'click', so mouse navigation (the
  // "other than moving the camera" carve-out) is untouched. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    // DRAG GUARD (2026-07-22 live: "i just move the camera … and the curtain
    // goes away"): the round-16 assumption "camera drags never emit click"
    // is FALSE in the plane-view orbit scheme — the nav rig handles mouse
    // drags itself, bypassing MapLibre's own click-after-drag suppression,
    // so a rotate/pan drag could surface as a map 'click' and clear the
    // curtain. Record the pointer-down point; a click that moved more than
    // a few px from it is a DRAG, never a deselect. Provably correct: a
    // moved pointer is navigation, a still one is a tap.
    let downX = 0, downY = 0, downT = 0;
    const canvasEl = (() => { try { return map.getCanvas(); } catch { return null; } })();
    const onDown = (ev: PointerEvent) => { downX = ev.clientX; downY = ev.clientY; downT = performance.now(); };
    canvasEl?.addEventListener("pointerdown", onDown, { capture: true });
    const onClickOff = (e: any) => {
      const oe = e?.originalEvent as any;
      // a click whose pointer travelled (a drag/orbit) or lingered is a
      // camera move, not a deselect — leave the selection + curtain alone
      const moved = oe && (Math.abs((oe.clientX ?? downX) - downX) + Math.abs((oe.clientY ?? downY) - downY)) > 6;
      if (moved) return;
      window.setTimeout(() => {
        try {
          if (oe?.__vtAirClaim) return; // the plane won this click
          const det = detailRef.current;
          const planeSelected = det?.trailKind === "aircraft" || !!airCrumbsRef.current.id;
          if (!planeSelected) return;
          if (oe?.__vtFeatClaim) { clearTrail(); return; } // curtain goes; the new card stays
          setDetail(null);
          setDetailMin(false);
          clearTrail();
        } catch {}
      }, 0);
    };
    map.on("click", onClickOff);
    return () => { try { map.off("click", onClickOff); } catch {} canvasEl?.removeEventListener("pointerdown", onDown, { capture: true } as any); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mapReady]);
  const flightMarkerPosRef = useRef<{ lng: number; lat: number } | null>(null);
  const flightShapeRef = useRef(0);
  // [REPAIR 2026-10-14] the LIVE tail's end point, computed ONCE per tick by
  // updateFlightTail and reused by the marker + floating tag, so the line,
  // the plane and its label can never disagree (owner report: "the line is
  // not following the plane ... it's not up to the plane"). altDisp is the
  // display-datum altitude (displayAltReal), NaN = altitude gap.
  // 2026-11-19: it IS the selected plane's drawn position (planeMotion), with
  // its eased heading and whether it is an estimate (drawn faded).
  const liveTailEndRef = useRef<{ lon: number; lat: number; altDisp: number; headingDeg: number | null; estimated: boolean } | null>(null);
  // the flight card's sentence about the drawn position (null while live);
  // state changes only when the sentence does
  const [planeNote, setPlaneNote] = useState<string | null>(null);
  const planeNoteRef = useRef<string | null>(null);
  const syncPlaneNote = (n: string | null) => {
    if (planeNoteRef.current === n) return;
    planeNoteRef.current = n;
    setPlaneNote(n);
  };
  // the tail's terrain-following interior points, rebuilt at the glide step
  // cadence and reused by the per-frame tail in between
  const tailInnerCacheRef = useRef<{ atMs: number; li: number; inner: { mercX: number; mercY: number; altM: number; groundZ: number }[] | undefined } | null>(null);
  // the tracked plane's 2D icon is hidden while its 3D marker draws it
  // (below AIR_3D_MIN_ZOOM) — one representation, never two
  const hiddenIconHexRef = useRef<string | null>(null);
  const iconFilterWarnedRef = useRef(false);
  const tailWarnedRef = useRef(false);
  // the selected plane's latest BROADCAST rates (real feed values — the
  // live card prefers them over derivation; replay derives from fixes)
  const lastLiveKtsRef = useRef<number | null>(null);
  const lastLiveHeadingRef = useRef<number | null>(null);
  // the selected plane's BROADCAST vertical rate from the fast lane, keyed to
  // its fix time (epoch s) — the card prefers it over derivation while fresh
  const lastLiveVsRef = useRef<{ t: number; fpm: number } | null>(null);
  const flightTagRef = useRef<HTMLDivElement | null>(null);
  const flightGridRef = useRef<HTMLDivElement | null>(null);

  // ── PLANNED ROUTE (FLIGHT PROGRAM 2026-09-28): the GRAY curtain from the
  // selected plane forward to its destination. Fetch, geometry, the seam,
  // teardown and the card row all live in components/PlannedRoute.tsx +
  // lib/air/planRouteController.ts — this block only hands over the page's
  // refs. The seam is the live curtain's DRAWN end (the moving tail's end,
  // else the track's last sample), so gray and colored meet exactly.
  const selectedHexLc = () => String(detailRef.current?.trailId || "").toLowerCase();
  const selectedCallsignOf = (hexLc: string): string | null => {
    const sc = selectedCallsignRef.current;
    return sc && hexLc && sc.id === hexLc ? sc.callsign : null;
  };
  // PLAN CHANGES (2026-11-20, UI coverage batch B): how the selected aircraft's FILED plan changed — versions,
  // changes, off-route stretches. Fetch, refresh, teardown and the row all live in components/PlanChanges.tsx.
  const planChanges = usePlanChanges({
    hex: detail?.kind === "aircraft" ? String(detail.trailId || "") : null,
    getCallsign: () => selectedCallsignOf(selectedHexLc()),
  });
  // AIRPORT TRAFFIC (2026-11-20, UI coverage batch B, part 3): what the FAA's traffic-management feed lists for the
  // selected FAA airport (programs, restrictions, runways and rates). The card's dossier key carries the airport's
  // FAA code ("faaairport:<CODE>:<time>"). Fetch, refresh, teardown and the row live in components/AirportTraffic.tsx.
  const airportTraffic = useAirportTraffic({
    code: detail?.kind === "faaairport" ? (/^faaairport:([A-Z0-9]{3,4}):/.exec(String(detail.dossierKey || ""))?.[1] ?? null) : null,
  });
  const plannedRoute = usePlannedRoute({
    mapRef, mapReady,
    hex: detail?.kind === "aircraft" ? String(detail.trailId || "") : null,
    suppressed: tripReplay != null, // an archived trip owns the curtain
    registry: customLayerRegistryRef.current,
    getLive: () => {
      const lv = airFollowLiveRef.current;
      if (!lv || String(lv.id).toLowerCase() !== selectedHexLc()) return null;
      const row = (airPayloadRef.current || []).find((x) => x?.icao24 === lv.id);
      return {
        lon: lv.fix.lo, lat: lv.fix.la, altM: lv.fix.al,
        trkDeg: lastLiveHeadingRef.current ?? row?.heading ?? null,
        callsign: String(row?.callsign || "").trim() || selectedCallsignOf(selectedHexLc()),
      };
    },
    getCallsign: () => selectedCallsignOf(selectedHexLc()),
    getSeam: () => {
      const e = flightTrackRef.current?.getTailEnd();
      if (e) return { mercX: e.mercX, mercY: e.mercY, altM: e.altZ, groundZ: e.groundZ };
      const st = trackSamplesRef.current;
      const li = st ? st.samples.length - 1 : -1;
      if (!st || li < 0 || String(st.id).toLowerCase() !== selectedHexLc()) return null;
      return { mercX: st.merc[li * 2], mercY: st.merc[li * 2 + 1], altM: st.altDisp[li], groundZ: st.groundZ[li] };
    },
  });
  // ── INSTRUMENT PROCEDURES (2026-09-30): filed DP/STAR + suggested
  // approaches for the selected flight, the FAA CIFP path on the map and the
  // georeferenced FAA plate under it — components/FlightProcedures.tsx.
  // The plan's airports come from the planned-route store (no second fetch).
  // runway state (2026-10-14): lined up / taking off / on final / departed,
  // inferred from the live fix against FAA CIFP runways (RunwayStatus.tsx)
  // AIRCRAFT INTENT C1: the selected aircraft's broadcast intent (fast lane)
  const [selectedIntent, setSelectedIntent] = useState<IntentViewWire | null>(null);
  const selectedIntentKeyRef = useRef("");
  const selectedIntentAtRef = useRef(0);
  const runwayStatus = useRunwayStatus({
    hex: detail?.kind === "aircraft" ? String(detail.trailId || "") : null,
    suppressed: tripReplay != null,
    getLive: () => {
      const lv = airFollowLiveRef.current;
      if (!lv || String(lv.id).toLowerCase() !== selectedHexLc()) return null;
      const row = (airPayloadRef.current || []).find((x) => String(x?.icao24 || "").toLowerCase() === selectedHexLc());
      const altM = lv.fix.al ?? row?.altitude_m ?? null;
      const vs = lastLiveVsRef.current;
      return {
        lat: lv.fix.la, lon: lv.fix.lo,
        altFt: altM == null ? null : altM * 3.28084,
        gsKt: lastLiveKtsRef.current ?? (row?.velocity_ms != null ? row.velocity_ms * 1.94384 : null),
        trk: lastLiveHeadingRef.current ?? row?.heading ?? null,
        onGround: !!row?.on_ground,
        vsFpm: vs && Math.abs(vs.t - lv.fix.t) < 5 ? vs.fpm : null,
      };
    },
  });
  const flightProcedures = useFlightProcedures({
    mapRef, mapReady,
    hex: detail?.kind === "aircraft" ? String(detail.trailId || "") : null,
    suppressed: tripReplay != null,
    planStore: plannedRoute.store,
    getCallsign: () => {
      const id = selectedHexLc();
      const row = (airPayloadRef.current || []).find((x) => String(x?.icao24 || "").toLowerCase() === id);
      return String(row?.callsign || "").trim() || selectedCallsignOf(id);
    },
  });

  /** Ground elevation in the DISPLAY datum (queryTerrainElevation output —
   *  already exaggeration-scaled; 0 with terrain off), memoized in
   *  groundElevCacheRef. Key rounded to ~1m so densified sample coords hit
   *  across rebuilds. */
  const groundDisplayAt = (map: maplibregl.Map, lo: number, la: number): number => {
    const terrSpec = map.getTerrain?.() as any;
    if (!terrSpec) return 0;
    const gcfg = `${terrSpec.source}|${terrSpec.exaggeration}`;
    const gc = groundElevCacheRef.current;
    const gnow = Date.now();
    // cap raised 4000 → 9000 with the handoff's ~120m densification (up to
    // TRACK_MAX_SAMPLES points per track need to stay warm across rebuilds).
    // TTL 25s → 10min (glitch report 2026-07-21): rebuild triggers arrive
    // every 15-30s (poll + trail refetch), so a 25s TTL guaranteed a full
    // ~9k queryTerrainElevation main-thread re-sweep on almost every
    // rebuild — the periodic terrain-mode hitch. Correctness lives in the
    // cfg key (source|exaggeration — any datum change flushes) and the
    // explicit repaintTrail3d flush; the TTL only covers late DEM-tile
    // refinement, which the once-idle re-datum and the chart's bounded
    // retries already handle.
    if (gc.cfg !== gcfg || gnow - gc.at > 600_000 || gc.m.size > 9000) {
      gc.cfg = gcfg; gc.at = gnow; gc.m.clear();
    }
    const k = `${lo.toFixed(5)},${la.toFixed(5)}`;
    let g = gc.m.get(k);
    if (g === undefined) {
      try { g = map.queryTerrainElevation([lo, la]) ?? 0; } catch { g = 0; }
      // NEVER memoize a 0: it is indistinguishable from "DEM tile still
      // loading", and with the 10-min TTL a pre-load 0 would pin planes/
      // curtain to sea level for 10 minutes (probe-caught 2026-07-21).
      // Real sea-level ground just re-queries — a local DEM lookup.
      if (g !== 0) gc.m.set(k, g);
    }
    return g;
  };

  /** ONE display-datum ground read for trace, curtain, tail and marker
   *  (repair 2026-08-07 "the line … doesn't follow the terrain"): rendered
   *  mesh first — it IS what's on screen — own-DEM×exag only where the mesh
   *  has no tile (contract + rationale in lib/air/groundDatum.ts). */
  /**
   * LAW I + LAW V FIX (2026-08-12) — "the plane at the end disappears when I
   * move the camera".
   *
   * resolveGroundDisplayZ has THREE outcomes, not two: mesh, dem, and
   * PENDING. `pending` means neither the rendered mesh nor our own DEM has
   * answered for this position yet — and it returns g:0. Throwing the
   * source away and using that 0 silently renders "I don't know the ground
   * here" as "the ground is at sea level".
   *
   * That is camera-coupled, which is the Law I violation: `groundDisplayAt`
   * calls map.queryTerrainElevation(), which only answers where MESH TILES
   * ARE CURRENTLY LOADED, and which tiles are loaded is a function of camera
   * position, angle and zoom. Orbit to a new angle -> the mesh under the
   * aircraft unloads -> our DEM for that spot may not be fetched yet ->
   * pending -> the anchor snaps from real terrain height to 0 -> the tail
   * quad degenerates and the aircraft at the end of the track vanishes.
   * Hold still and it comes back. That is the whole symptom.
   *
   * `fallbackG` is the caller's last-known-good ground in the SAME display
   * datum. Law V: render last-known state, swap when the real value lands —
   * never substitute a fabricated zero for a value that has not arrived.
   */
  const groundZAt = (map: maplibregl.Map, lo: number, la: number, fallbackG?: number): number => {
    const r = resolveGroundDisplayZ(
      groundDisplayAt(map, lo, la),
      groundElevationSync(lo, la),
      map.getTerrain() ? terrainExagRef.current : 1,
    );
    return holdGroundZ(r, fallbackG).g;
  };

  /** ONE display-altitude datum (REAL meters, pre-exaggeration) for every
   *  3D renderer — silhouettes, marker, tag, dead-reckoned tail, curtain
   *  top, follow camera (2026-07-21 "the plane gets moved … when it's near
   *  the ground"). Terrain ON: MSL clamped to the mesh ground — the
   *  baro-vs-DEM mismatch rendered landing planes UNDER the mesh, and
   *  on_ground planes sat at z=0 inside elevated terrain. Terrain OFF: the
   *  vertical axis is height above the FLAT plane, so display = AGL from
   *  the DEM decode — MSL floated parked planes ~1.6km over Denver,
   *  laterally displacing them at pitch. Cruise appearance barely changes
   *  (ground ≪ altitude). NaN (honest gap) passes through. The clamp query
   *  is skipped above 9km — no terrain on Earth reaches it, so max() is
   *  provably identity there (bounds the per-fleet query cost). */
  // fetchOnMiss=false (the whole fleet, A3 2026-12-05): read only tiles the
  // bounded fleet plan already brought in — one request per aircraft was the
  // 1,164-tile orbit-to-street zoom. A miss is MSL above a flat plane, as before.
  const displayAltReal = (map: maplibregl.Map, altM: number, lon: number, lat: number, onGround = false, fetchOnMiss = true): number => {
    if (!onGround && Number.isNaN(altM)) return altM; // honest gap in every datum
    if (map.getTerrain?.()) {
      // TRUE-ALTITUDE DATUM (human 2026-07-21 round 16: "the plane shoots
      // way up visually in the sky i dont want that … but it also doesn't
      // need to hit terrain"): exaggeration lifts the TERRAIN, never the
      // aircraft. Return real MSL meters, clamped above the EXAGGERATED
      // mesh (groundDisplayAt is already in display/exaggerated meters) so
      // a plane can never render inside a stretched mountain. Every 3D
      // renderer consumes this value with altScale pinned to 1.
      const scale = terrainExagRef.current > 0 ? terrainExagRef.current : 1;
      if (onGround) return groundDisplayAt(map, lon, lat);
      if (altM >= 9000 * scale) return altM; // above the tallest possible display mesh — clamp provably identity
      return Math.max(altM, groundDisplayAt(map, lon, lat));
    }
    if (onGround) return 0;
    const g = (fetchOnMiss ? groundElevationSync(lon, lat) : groundElevationPeek(lon, lat)) ?? 0;
    return Math.max(0, altM - g);
  };

  // DEM-tile fill-in retries for the chart's ground profile (bounded — a
  // permanently failing tile must never loop the repaint)
  const elevRetryRef = useRef(0);
  const clearTrail = () => {
    const map = mapRef.current;
    if (!map) return;
    elevRetryRef.current = 0;
    try {
      if (map.getLayer("trail-line")) map.removeLayer("trail-line");
      if (map.getSource("trail")) map.removeSource("trail");
    } catch {}
    try {
      flightTrackRef.current?.setTrack(null);
      flightTrackRef.current?.setTail(null);
      flightTrackRef.current?.setMarker(null);
    } catch {}
    trackSamplesRef.current = null;
    setFlightProfile(null);
    flightMarkerPosRef.current = null;
    flightClockRef.current = { t: 0, live: true, playing: false };
    pendingFollowRef.current = null; // an in-flight click-frame must not re-arm follow
    if (flightFollowRef.current) { flightFollowRef.current = false; setFlightFollow(false); }
    if (flightTagRef.current) flightTagRef.current.style.display = "none";
    // NOTE: archivedTrackRef is deliberately NOT cleared here. paintTrack's
    // first-paint setup branch calls clearTrail before adding the source —
    // clearing the cache there wiped the archived points showTrail had just
    // stored, so every follow-tick repainted crumbs-only until the 30s
    // refresh (probe-caught: ArcLayer held 2 quads instead of ~30). The
    // cache is read only under a {kind,id} match while that card is open —
    // a stale entry can never be misused.
  };

  /** Paint/refresh the trail layers from a (possibly crumb-extended) point
   *  list — extracted from showTrail so a live breadcrumb can repaint
   *  without a refetch. Returns the newest position time.
   *
   *  AIRCRAFT (design_handoff_flight_track_3d, 2026-07-20): the flat dashed
   *  geojson line is REPLACED by the FlightTrackLayer — ground trace draped
   *  on the terrain, THE CURTAIN (bottom 40m BELOW the re-sampled terrain,
   *  34% alpha, double-sided, depth-tested-never-written), and the altitude
   *  line on the teal→blue→violet ramp mapped min→max across the track.
   *  Archived fixes densify to ~120m spacing by LINEAR interpolation
   *  (straight segments join real recorded fixes — never smoothed into
   *  invented curves); no-altitude fixes stay honest gaps.
   *  Vessels/trains keep the flat dashed surface trail. */
  const paintTrack = (kind: "aircraft" | "vessels" | "trains", raw: TrackPoint[]): number | undefined => {
    const map = mapRef.current;
    if (!map) return undefined;
    try {
      const lastT = raw.length ? raw[raw.length - 1].t : undefined;
      if (kind !== "aircraft") {
        const pts = raw.map((p) => [p.lo, p.la]);
        const feature = {
          type: "Feature", geometry: { type: "LineString", coordinates: pts }, properties: {},
        } as any;
        const existing = map.getSource("trail") as any;
        if (existing && pts.length >= 2) {
          existing.setData(feature); // live append — no remove/re-add flicker
        } else {
          clearTrail();
          if (pts.length >= 2) {
            map.addSource("trail", { type: "geojson", data: feature });
            map.addLayer({
              id: "trail-line", type: "line", source: "trail",
              paint: { "line-color": "#7cc4ff", "line-width": 2, "line-opacity": 0.8, "line-dasharray": [1, 1.5] },
            });
          }
        }
        (window as any).__vtTrailLen = pts.length; // harness ratchet reads this
        return lastT;
      }
      // aircraft — the handoff pipeline
      try {
        // a leftover surface trail from a previous vessel/train selection
        try {
          if (map.getLayer("trail-line")) map.removeLayer("trail-line");
          if (map.getSource("trail")) map.removeSource("trail");
        } catch {}
        // terrain match: the DEM mesh is exaggerated by terrainExagRef — the
        // track uses the SAME factor so it flies over the mountains it really
        // flew over (airLayer.setAltScale precedent); queryTerrainElevation
        // returns the ground ALREADY in that datum.
        const terrainOn = !!map.getTerrain();
        const altScale = terrainOn ? terrainExagRef.current : 1;
        // display = the CURRENT flight (archive gaps + parked dwells split
        // flights; the newest wins) — the archive itself keeps everything
        // CURTAIN TRUTH (recon-proven 2026-08-11): a range replay IS the
        // requested window — never re-trim it; otherwise prefer the newest
        // block WITH airborne fixes so a parked plane still shows its last
        // flight (the taxi-sliver bug that read as "curtain disappeared").
        const flight = activeTrailRangeRef.current ? raw : trimToCurrentFlightWithAirborne(raw);
        const { samples, altMin, altMax } = buildTrackSamples(flight);
        const n = samples.length;
        // TIME-ZONE CROSSINGS (human 2026-08-11): where the local clock
        // changed along this track — curtain marks + slider marks + the
        // layer auto-on all read this one computation (cached per track).
        let tzX: TzCrossing[] = [];
        if (n >= 2) {
          const tzKey = `${n}|${samples[0].t}|${samples[n - 1].t}`;
          if (tzXCacheRef.current?.key === tzKey) tzX = tzXCacheRef.current.val;
          else {
            tzX = computeTzCrossings(samples);
            tzXCacheRef.current = { key: tzKey, val: tzX };
          }
        }
        const merc = new Float32Array(n * 2);
        const altM = new Float32Array(n);
        const groundZ = new Float32Array(n);
        const groundM = new Float32Array(n);
        // terrain toggle OFF: the DISPLAY ground stays 0 (the map is a flat
        // plane without the mesh) but the REAL ground for the chart's
        // terrain profile / AGL band comes from the DEM tiles directly
        // (lib/elevation — human 2026-07-20 AGL directive). Tiles still in
        // flight read 0 this paint; the retry below fills them in.
        let elevPending = false;
        // BOTH modes prefetch our own DEM tiles (round 17: "the curtain …
        // did not follow the terrain at the bottom"): queryTerrainElevation
        // only answers where MESH tiles are loaded — a cross-country track
        // has no mesh outside the viewport, so the base plunged to sea
        // level along the route. lib/elevation decodes tiles we fetch
        // ourselves, viewport-independent; ×exag = the displayed mesh
        // height (same SRTM-class data family; the scaled ridge seal
        // absorbs the small source deltas).
        prefetchElevation(samples);
        for (let i = 0; i < n; i++) {
          const s = samples[i];
          const m = lonLatToMercator(s.lon, s.lat);
          merc[i * 2] = m.x;
          merc[i * 2 + 1] = m.y;
          altM[i] = s.altM; // NaN = honest gap
          if (terrainOn) {
            const gDem = groundElevationSync(s.lon, s.lat);
            if (gDem == null) elevPending = true;
            // DISPLAY datum: rendered mesh first (what the eye sees), own
            // DEM only off-mesh — resolveGroundDisplayZ, lib/air/groundDatum
            const g = resolveGroundDisplayZ(groundDisplayAt(map, s.lon, s.lat), gDem, altScale).g;
            groundZ[i] = g;
            // chart/AGL keep the TRUE ground: DEM sample first, unchanged
            groundM[i] = gDem ?? (altScale > 0 ? g / altScale : g);
          } else {
            groundZ[i] = 0;
            const gDem = groundElevationSync(s.lon, s.lat);
            if (gDem == null) elevPending = true;
            groundM[i] = gDem ?? 0;
          }
        }
        if (elevPending && elevRetryRef.current < 3) {
          elevRetryRef.current++;
          window.setTimeout(() => { try { repaintTrail3d(); } catch {} }, 2500);
        }
        let layer = flightTrackRef.current;
        if (!layer) {
          layer = new FlightTrackLayer({ id: "flight-track-3d" });
          flightTrackRef.current = layer;
        }
        if (!map.getLayer("flight-track-3d")) map.addLayer(layer);
        // registered for the layer keeper: a context restore / style rebuild
        // re-adds it from the frame loop (it was never in the registry — the
        // 2026-09-30 fullscreen report). Zero cost while empty.
        customLayerRegistryRef.current.set("flight-track-3d", layer);
        // DISPLAY datum for the 3D geometry (same rule as displayAltReal —
        // groundM is already the REAL ground in both branches): terrain ON
        // clamps to the mesh (landing tracks rendered under ridges on
        // baro-vs-DEM mismatch); terrain OFF is height above the flat
        // plane (AGL) so a taxiing track hugs the map instead of floating
        // at MSL. The chart keeps TRUE MSL (flightProfile below). NaN gaps
        // pass through untouched.
        const altDisp = new Float32Array(n);
        let dMin = Infinity, dMax = -Infinity;
        for (let i = 0; i < n; i++) {
          const a = altM[i];
          if (Number.isNaN(a)) { altDisp[i] = NaN; continue; }
          // TRUE-ALTITUDE DATUM (round 16): tops stay at real MSL, clamped
          // above the EXAGGERATED mesh (groundZ is display meters) — the
          // curtain top no longer scales with the exag slider; the base
          // (groundZ inside the geometry) rides the displayed terrain.
          const v = terrainOn ? Math.max(a, groundZ[i]) : Math.max(0, a - groundM[i]);
          altDisp[i] = v;
          if (v < dMin) dMin = v;
          if (v > dMax) dMax = v;
        }
        if (!Number.isFinite(dMin)) { dMin = 0; dMax = 1; }
        // GEOMETRY DECIMATION (rendering_motion_overhaul.md "Remaining
        // queue" item 2 — trail decimation, PR8b's own reserved NEXT step):
        // the 3D layer's GPU buffer is capped at FT_MAX_FEATURES points,
        // which `buildTrackVertices` only REPORTS when exceeded (decimating
        // there would desync tzMarkIdx — see that function's own comment).
        // Decimate HERE, one level up, where index alignment is cheap to
        // keep correct — trackSamplesRef below keeps the FULL-resolution
        // merc/altDisp/groundZ (the flight tail and profile chart index
        // them by samples.length, which must stay untouched); only the
        // geometry actually handed to the 3D layer is thinned.
        // TERRAIN-FOLLOWING + DEVICE BUDGET (2026-09-30): the cap is the
        // device tier's (terrainFollow.trackBudget, ≤ FT_MAX_FEATURES). With
        // terrain ON, 60% goes to the uniform pass and the rest is spent
        // where the rendered ground bends away from the straight bottom
        // edge (refineForGround) — a uniformly thinned track drew every
        // quad's base as one straight line over ridges ("it follows the flat
        // curve of the earth"). Terrain OFF: uniform, as before.
        const tb = trackBudget(currentDeviceTier());
        const cap = Math.min(FT_MAX_FEATURES, tb.trackMaxPoints);
        const geomIdx = terrainOn && n > cap
          ? refineForGround(decimateForCap(samples, Math.max(2, Math.floor(cap * 0.6))),
              cumulativeAlongM(samples), groundZ, cap, GROUND_TOL_M * (altScale > 0 ? altScale : 1))
          : decimateForCap(samples, cap);
        let gMerc = merc, gAltDisp = altDisp, gGroundZ = groundZ;
        let gTzMarkIdx = tzX.length ? tzX.map((c) => c.idx) : undefined;
        if (geomIdx.length !== n) {
          gMerc = new Float32Array(geomIdx.length * 2);
          gAltDisp = new Float32Array(geomIdx.length);
          gGroundZ = new Float32Array(geomIdx.length);
          for (let i = 0; i < geomIdx.length; i++) {
            const s = geomIdx[i];
            gMerc[i * 2] = merc[s * 2];
            gMerc[i * 2 + 1] = merc[s * 2 + 1];
            gAltDisp[i] = altDisp[s];
            gGroundZ[i] = groundZ[s];
          }
          if (gTzMarkIdx) gTzMarkIdx = remapIndices(gTzMarkIdx, geomIdx);
        }
        const input: TrackGeomInput | null = n >= 2 ? {
          merc: gMerc, altM: gAltDisp, groundZ: gGroundZ, altMin: dMin, altMax: dMax,
          // the drape overlap seals ridges against the DEM — scaled by the
          // exaggeration so the seal survives stretched relief; a flat
          // sea-level base (terrain off) has nothing to seal against
          drapeBelowM: terrainOn ? CURTAIN_BELOW_TERRAIN_M * (altScale > 0 ? altScale : 1) : 0,
          tzMarkIdx: gTzMarkIdx,
        } : null;
        // altScale 1: every input above is ALREADY in display meters
        layer.setTrack(input, 1);
        bmark("curtain-set", { n, terrain: terrainOn });
        layer.setTail(null); // full geometry reaches the newest real fix
        const id = detailRef.current?.trailId || airCrumbsRef.current.id || "";
        // altMin/altMax here = the DISPLAY ramp domain (tail shares it);
        // the chart's TRUE-MSL domain lives on flightProfile
        trackSamplesRef.current = n >= 2
          ? { id, samples, altMin: dMin, altMax: dMax, merc, groundZ, groundM, altDisp }
          : null;
        // DIFF-AWARE (glitch fix 2026-08-11): an unchanged track must not
        // re-identity the profile — the panel rebuilds every SVG path on new
        // identities, and the 30s refresh fired that for nothing.
        setFlightProfile((prev) => {
          if (n < 2) return null;
          if (prev && prev.samples.length === samples.length
              && prev.samples[0]?.t === samples[0]?.t
              && prev.samples[prev.samples.length - 1]?.t === samples[samples.length - 1]?.t
              && prev.altMin === altMin && prev.altMax === altMax) return prev;
          return {
            samples, groundM, altMin, altMax,
            tzMarks: tzX.map((c) => ({ t: c.t, label: c.label })),
          };
        });
        // AUTO-ON: a crossing flight turns the tz map lines on, once per
        // selection — a later manual OFF is respected for this flight
        if (tzX.length && id && tzAutoRef.current !== id) {
          tzAutoRef.current = id;
          setEnabled((s) => (s.timezones ? s : { ...s, timezones: true }));
        }
        updateFlightTail();
      } catch (err) {
        // the click card still works without the 3D track — but a swallowed
        // failure here IS the human's "it didn't show the curtain" with no
        // signal anywhere. Name it in the console and the blackbox trail.
        // eslint-disable-next-line no-console
        console.error("[VT CURTAIN] paint failed", err);
        bmark("curtain-error", { err: String((err as Error)?.message ?? err).slice(0, 120) });
      }
      (window as any).__vtTrailLen = raw.length; // harness ratchet reads this
      return lastT;
    } catch { return undefined; }
  };

  /** The moving LIVE tail: last real fix → the plane's glided position (the
   *  same broadcast-velocity dead-reckoning the plane itself renders with,
   *  same MAX_AIR_GLIDE_SEC cap; altitude held at the last broadcast value —
   *  vertical rate isn't in the feed, never invented). Rebuilt per glide
   *  tick as a ≤3-quad buffer — the full track geometry is untouched. */
  /** ONE live path for the selected plane's newest REAL fix — fed by the
   *  viewport/worldwide poll AND the selected-aircraft fast lane (2026-09-30:
   *  "optimize for the plane you have clicked on"). Newest fix wins: an
   *  older fix never moves the tail backwards. `ageMs` is the fix's OWN age:
   *  the plane is reckoned from when the fix was true, whichever source
   *  delivered it. A new fix is a new TARGET for the drawn position
   *  (planeMotion), never an assignment: the plane does not jump. Returns
   *  true when the fix was taken. */
  const ingestSelectedLiveFix = (
    fid: string,
    fix: Crumb,
    row: { lat: number; heading: number | null; velocity_ms: number | null; on_ground: boolean },
    opts: { ageMs: number; vsFpm?: number | null },
  ): boolean => {
    const cur = airFollowLiveRef.current;
    if (cur && cur.id === fid && fix.t < cur.fix.t - 0.5) return false;
    const nowMs = performance.now();
    const anchorMs = nowMs - Math.max(0, opts.ageMs);
    const mfix: MotionFix = {
      lon: fix.lo, lat: fix.la, altM: fix.al, headingDeg: row.heading ?? null,
      speedMs: row.velocity_ms ?? null, onGround: !!row.on_ground,
    };
    if (cur && cur.id === fid) {
      // the SAME fix of a moving plane re-delivered (another source, an
      // unchanged feed row): keep its first anchor — re-anchoring it as newer
      // would drag the plane back to where it already was
      const sameFix = cur.motion.vel != null && fix.lo === cur.fix.lo && fix.la === cur.fix.la;
      if (!sameFix) {
        retargetPlaneMotion(cur.motion, mfix, anchorMs, nowMs);
        airFollowLiveRef.current = { id: fid, fix, motion: cur.motion };
      }
    } else {
      airFollowLiveRef.current = { id: fid, fix, motion: createPlaneMotion(mfix, anchorMs, nowMs) };
    }
    // flight-card readouts: the BROADCAST rates (real feed values; the card
    // prefers them over derivation while live)
    lastLiveKtsRef.current = row.velocity_ms == null ? null : row.velocity_ms * 1.94384;
    lastLiveHeadingRef.current = row.heading ?? null;
    if (opts.vsFpm != null) lastLiveVsRef.current = { t: fix.t, fpm: opts.vsFpm };
    const before = airCrumbsRef.current.crumbs;
    const after = pushCrumb(before, fix);
    // "last position Xs ago" follows EVERY newer real fix (the breadcrumb
    // buffer keeps its own ≥5 s spacing; the card's age must not)
    if (fix.t > (detailRef.current?.trailId === fid ? (detailRef.current.trailLastT ?? 0) : 0) + 0.5) {
      setDetail(prev => prev && prev.trailId === fid && (prev.trailLastT ?? 0) < fix.t ? { ...prev, trailLastT: fix.t } : prev);
    }
    if (after !== before) {
      airCrumbsRef.current.crumbs = after;
      paintFollowedTrail(); // NEW real fix — rebuild the track geometry
    } else {
      updateFlightTail(); // same fixes — only re-anchor the glide tail
    }
    return true;
  };

  /** TERRAIN-FOLLOWING TAIL (2026-09-30): the bridge from the last recorded
   *  fix to the plane can be many km (archive cadence, a gap); as ONE quad
   *  its trace + curtain bottom were a straight chord through the terrain.
   *  Split it (device-tier bounded) with every interior point on the
   *  rendered ground; undefined when the tail is short enough already. */
  const tailInnerOnGround = (
    map: maplibregl.Map,
    st: { samples: TrackSample[]; groundZ: Float32Array },
    li: number, lo: number, la: number, fromAlt: number, toAlt: number,
  ): { mercX: number; mercY: number; altM: number; groundZ: number }[] | undefined => {
    const last = st.samples[li];
    const tb = trackBudget(currentDeviceTier());
    const k = subdivisionCount(distMeters(last.lat, last.lon, la, lo), tb.groundStepM, tb.tailMaxSubdiv);
    if (k <= 1) return undefined;
    let prevG = st.groundZ[li];
    return lerpPoints(last.lon, last.lat, lo, la, k).map(([plo, pla, u]) => {
      const pm = lonLatToMercator(plo, pla);
      prevG = groundZAt(map, plo, pla, prevG);
      return { mercX: pm.x, mercY: pm.y, altM: fromAlt + (toAlt - fromAlt) * u, groundZ: prevG };
    });
  };

  /** Hide ONE aircraft's 2D icon AND its 3D silhouette instance (the
   *  tracked plane while the track layer's own marker draws it, at every
   *  zoom since 2026-11-19), or none. Filter writes and the instance rebuild
   *  run only when the hidden hex CHANGES, never per tick. The low-zoom
   *  layer keeps its rank thinning. */
  const syncHiddenAircraftIcon = (map: maplibregl.Map, hex: string | null) => {
    if (hiddenIconHexRef.current === hex) return;
    try {
      const not: maplibregl.FilterSpecification | null = hex ? ["!=", ["get", "icao24"], hex] : null;
      if (map.getLayer("aircraft-sym")) map.setFilter("aircraft-sym", not);
      if (map.getLayer("aircraft-sym-lo")) {
        const rank: maplibregl.FilterSpecification = ["<", ["get", "rank"], AIR_LOW_ZOOM_KEEP];
        map.setFilter("aircraft-sym-lo", not ? ["all", rank, not] : rank);
      }
      hiddenIconHexRef.current = hex;
      // the 3D instance buffer drops / regains the same aircraft (rebuild
      // from the held payload; its glide anchor is untouched)
      airRebuildRef.current?.();
    } catch (e) {
      // style mid-reload: the ref is NOT updated, so the next tick retries;
      // said once, never silent
      if (!iconFilterWarnedRef.current) {
        iconFilterWarnedRef.current = true;
        console.warn("[datamap] tracked-plane icon filter deferred:", e instanceof Error ? e.message : String(e));
      }
    }
  };

  const updateFlightTail = (frameNowMs?: number) => {
    const map = mapRef.current;
    const layer = flightTrackRef.current;
    const st = trackSamplesRef.current;
    if (!map || !layer) return;
    try {
      const fid = airCrumbsRef.current.id;
      const lv = airFollowLiveRef.current;
      if (!fid || !lv || lv.id !== fid) {
        layer.setTail(null);
        liveTailEndRef.current = null;
        syncPlaneNote(null);
        updateFlightMarker();
        return;
      }
      // ONE drawn position (owner 2026-11-19: "the bluish line runs in front
      // of the plane"): the tail ends where planeMotion draws the plane, and
      // the plane IS this layer's marker at that same point, at every zoom.
      // The old per-renderer glide clocks (and the frozen-2D special case
      // that kept two of them in step) are gone with the second renderer.
      const out = stepPlaneMotion(lv.motion, frameNowMs ?? performance.now());
      const lo = out.lon, la = out.lat;
      const estimated = out.phase !== "live";
      syncPlaneNote(planeMotionNote(out));
      const li = st ? st.samples.length - 1 : -1;
      // ALTITUDE HOLD (2026-07-31): a live fix without altitude reuses the
      // track's last display altitude; NaN (an honest gap) with no track
      const toAlt = out.altM == null ? (st && li >= 0 ? st.altDisp[li] : NaN) : displayAltReal(map, out.altM, lo, la);
      liveTailEndRef.current = { lon: lo, lat: la, altDisp: toAlt, headingDeg: out.headingDeg, estimated };
      if (!st || li < 0) {
        // no recorded track yet: the plane is still drawn, at the same point
        layer.setTail(null);
        updateFlightMarker();
        return;
      }
      const m = lonLatToMercator(lo, la);
      const terrainOn = !!map.getTerrain();
      const fromAlt = st.altDisp[li];
      // interior ground points: rebuilt at the step cadence, reused between
      // (a per-frame tail must not issue a terrain query per point per frame)
      let inner: { mercX: number; mercY: number; altM: number; groundZ: number }[] | undefined;
      if (terrainOn) {
        const nowMs = frameNowMs ?? performance.now();
        const c = tailInnerCacheRef.current;
        if (c && c.li === li && nowMs - c.atMs < AIR_GLIDE_STEP_MS) inner = c.inner;
        else {
          inner = tailInnerOnGround(map, st, li, lo, la, fromAlt, toAlt);
          tailInnerCacheRef.current = { atMs: nowMs, li, inner };
        }
      }
      layer.setTail({
        inner,
        fromMercX: st.merc[li * 2], fromMercY: st.merc[li * 2 + 1],
        // DISPLAY datum, same as the curtain's last vertex — a raw-MSL
        // tail visibly stepped at the seam on the flat map (AGL datum)
        fromAltM: st.altDisp[li], fromGroundZ: st.groundZ[li],
        toMercX: m.x, toMercY: m.y,
        toAltM: toAlt,
        toGroundZ: terrainOn ? groundZAt(map, lo, la, st.groundZ[li]) : 0,
        altMin: st.altMin, altMax: st.altMax,
        drapeBelowM: terrainOn ? CURTAIN_BELOW_TERRAIN_M * (terrainExagRef.current > 0 ? terrainExagRef.current : 1) : 0,
        // past 30 s without a real fix the stretch to the plane is an estimate
        estimated,
      });
      updateFlightMarker();
    } catch (e) {
      // tail continuity must never break the tick — but a failure here is the
      // plane and its line standing still, so it is said once, never silent
      if (!tailWarnedRef.current) {
        tailWarnedRef.current = true;
        console.warn("[datamap] selected-plane tail update failed:", e instanceof Error ? e.message : String(e));
        bmark("tail-error", { err: String((e as Error)?.message ?? e).slice(0, 120) });
      }
    }
  };

  /** ONE update for everything anchored to the flight clock: the replay
   *  marker (glyph + AGL drop line + ground dot — REPLAY ONLY; in live mode
   *  the airLayer silhouette IS the aircraft, a duplicate glyph would draw
   *  two planes), the floating tag, the card's 2×2 readouts, and the
   *  follow-camera target. DOM-ref writes only — no setState per tick. */
  const updateFlightMarker = () => {
    const map = mapRef.current;
    const layer = flightTrackRef.current;
    const tag = flightTagRef.current;
    const st = trackSamplesRef.current;
    const det = detailRef.current;
    if (!map || !layer) return;
    const hasTrack = !!st && st.samples.length > 0;
    const lvSel = airFollowLiveRef.current;
    // live: the plane is drawn from its motion model even before a recorded
    // track exists (a plane first seen now); replay needs the track
    const liveOk = flightClockRef.current.live && !!lvSel && lvSel.id === airCrumbsRef.current.id;
    if (!det || det.trailKind !== "aircraft" || (!hasTrack && !liveOk)) {
      try { layer.setMarker(null); } catch {}
      syncHiddenAircraftIcon(map, null);
      if (tag) tag.style.display = "none";
      flightMarkerPosRef.current = null;
      return;
    }
    try {
      const clock = flightClockRef.current;
      let lon: number, lat: number, alt: number;
      let headingDeg: number | null;
      let gsKt: number | null;
      let vsFpm: number | null;
      const end = hasTrack ? st!.samples[st!.samples.length - 1] : null;
      if (clock.live) {
        const lv = airFollowLiveRef.current;
        const tailEnd = liveTailEndRef.current;
        if (lv && lv.id === airCrumbsRef.current.id) {
          // the SAME point the tail ends at: the motion model's drawn position
          lon = tailEnd ? tailEnd.lon : lv.motion.lon;
          lat = tailEnd ? tailEnd.lat : lv.motion.lat;
          alt = lv.fix.al == null ? NaN : lv.fix.al; // the card reads the REAL last altitude
          headingDeg = tailEnd?.headingDeg ?? lastLiveHeadingRef.current; // eased toward the broadcast track
          gsKt = lastLiveKtsRef.current; // broadcast (real feed value)
          // broadcast rate (fast lane) while it belongs to the current fix,
          // else derived from recorded fixes
          const bv = lastLiveVsRef.current;
          vsFpm = bv && Math.abs(bv.t - lv.fix.t) < 1 ? bv.fpm : (end && !end.gap ? end.vsFpm : null);
        } else if (end) {
          lon = end.lon; lat = end.lat; alt = end.altM;
          headingDeg = trackHeadingAt(st!.samples, end.t);
          gsKt = end.gap ? null : end.gsKt;
          vsFpm = end.gap ? null : end.vsFpm;
        } else return;
        // LIVE: the tracked plane is THIS layer's marker at the tail's own end
        // point (altitude included), and its 2D icon and 3D feed instance are
        // hidden: one plane, joined to its line. Below the 3D zoom since
        // 2026-10-14; at EVERY zoom since 2026-11-19 (owner: "the bluish line
        // runs in front of the plane") — above it the feed's instance was a
        // second renderer with its own older fix and its own clock, so the
        // line's head and the plane were two different points.
        const fid = airCrumbsRef.current.id;
        if (lv && lv.id === fid) {
          const mm = lonLatToMercator(lon, lat);
          const terrOn = !!map.getTerrain();
          layer.setMarker({
            mercX: mm.x, mercY: mm.y,
            altM: tailEnd ? tailEnd.altDisp : (Number.isNaN(alt) ? alt : displayAltReal(map, alt, lon, lat)),
            groundZ: terrOn ? groundZAt(map, lon, lat) : 0,
            headingDeg: headingDeg ?? 0,
            climb: climbRatio(vsFpm == null ? null : vsFpm * 0.00508, gsKt == null ? null : gsKt * 0.5144),
            shape: flightShapeRef.current,
            estimated: !!tailEnd?.estimated,
          });
          syncHiddenAircraftIcon(map, fid);
        } else {
          layer.setMarker(null); // no live fix for it: the feed renderers draw the plane
          syncHiddenAircraftIcon(map, null);
        }
      } else {
        syncHiddenAircraftIcon(map, null); // replay: the live icon stays visible
        const s = trackSampleAt(st!.samples, clock.t);
        if (!s) return;
        lon = s.lon; lat = s.lat; alt = s.altM;
        headingDeg = trackHeadingAt(st!.samples, clock.t);
        gsKt = s.gsKt; // derived from recorded fixes (replay)
        vsFpm = s.gap ? null : s.vsFpm;
        const mm = lonLatToMercator(lon, lat);
        const terrOn = !!map.getTerrain();
        layer.setMarker({
          // ONE display datum with the silhouettes/curtain (displayAltReal)
          mercX: mm.x, mercY: mm.y,
          altM: Number.isNaN(alt) ? alt : displayAltReal(map, alt, lon, lat),
          groundZ: terrOn ? groundZAt(map, lon, lat) : 0,
          headingDeg: headingDeg ?? 0,
          // nose pitches along the replayed climb/descent (rates derived
          // from the recorded fixes; null either way -> level)
          climb: climbRatio(vsFpm == null ? null : vsFpm * 0.00508, gsKt == null ? null : gsKt * 0.5144),
          shape: flightShapeRef.current,
        });
      }
      flightMarkerPosRef.current = { lng: lon, lat };
      const terrainOn = !!map.getTerrain();
      const gZ = terrainOn ? groundZAt(map, lon, lat) : 0;
      // SCOPE FIX (T0.0, 2026-08-13): this tick used `altScale` at the AGL
      // readout and the follow-camera datum below, but the only declaration
      // lives inside the flight-track paint closure above and is NOT in scope
      // here — a TS2304 that `tsc --noEmit || true` printed for months. The
      // resulting ReferenceError was swallowed by the outer
      // `catch { /* readouts must never break the tick */ }`, which also
      // skipped every statement after it: GND SPD, VERT SPD, and the whole
      // follow-aircraft recenter block. Same expression as the paint closure.
      const altScale = terrainOn ? terrainExagRef.current : 1;
      // floating tag above the craft (screen-projected DOM chip, §4) —
      // display meters straight through (layer altScale is pinned 1)
      if (tag) {
        const canvas = map.getCanvas();
        const mm = lonLatToMercator(lon, lat);
        // live: the tail's own end altitude (held when the fix has none), so
        // the tag sits on the plane the line ends at
        const tailEnd = clock.live ? liveTailEndRef.current : null;
        const tagAlt = tailEnd && Number.isFinite(tailEnd.altDisp)
          ? tailEnd.altDisp
          : (Number.isNaN(alt) ? gZ : displayAltReal(map, alt, lon, lat));
        const p = layer.projectToScreen(mm.x, mm.y, tagAlt, canvas.clientWidth || 1, canvas.clientHeight || 1);
        if (p) {
          tag.style.display = "flex";
          tag.style.left = `${p.x}px`;
          tag.style.top = `${p.y - 14}px`;
          const altEl = tag.querySelector<HTMLElement>(".alt");
          const altTxt = Number.isNaN(alt) ? "alt n/a" : fmtMeters(alt);
          if (altEl && altEl.textContent !== altTxt) altEl.textContent = altTxt;
        } else {
          tag.style.display = "none"; // behind the camera / far side
        }
      }
      // card 2×2 readouts (ALT MSL · ALT AGL · GND SPD · VERT SPD)
      const grid = flightGridRef.current;
      if (grid) {
        const set = (k: string, num: string, unit: string | null) => {
          // written only when the text changes: this runs every frame at
          // close zoom (the cells' React children are a constant dash)
          const el = grid.querySelector(`[data-flight-stat="${k}"]`) as (HTMLElement & { __vtHtml?: string }) | null;
          const html = unit ? `${num} <small>${unit}</small>` : num;
          if (el && el.__vtHtml !== html) { el.innerHTML = html; el.__vtHtml = html; }
        };
        if (Number.isNaN(alt)) {
          set("alt", "—", null);
          set("agl", "—", null);
        } else {
          const fa = splitUnit(fmtMeters(alt));
          set("alt", fa.num, fa.unit);
          if (terrainOn) {
            // AGL = MSL − real terrain under the craft (exaggeration undone)
            const aglM = Math.max(0, alt - (altScale > 0 ? gZ / altScale : 0));
            const fg = splitUnit(fmtMeters(aglM));
            set("agl", fg.num, fg.unit);
          } else {
            // TERRAIN TOGGLE OFF (human 2026-07-20: "take the msl and if we
            // know the ground point … calculate the agl") — the same global
            // DEM is a plain tile set; decode it directly. null = the tile
            // is still in flight → "—" this tick, real AGL the next.
            const gDem = groundElevationSync(lon, lat);
            if (gDem == null) {
              set("agl", "—", null);
            } else {
              const fg = splitUnit(fmtMeters(Math.max(0, alt - gDem)));
              set("agl", fg.num, fg.unit);
            }
          }
        }
        set("gs", gsKt == null ? "—" : String(Math.round(gsKt)), gsKt == null ? null : "kt");
        set("vs", vsFpm == null ? "—" : `${vsFpm >= 0 ? "+" : ""}${Math.round(vsFpm)}`,
          vsFpm == null ? null : "fpm");
      }
      // FOLLOW AIRCRAFT — 300ms FALLBACK recenter only. The rig owns
      // follow recentering (per-frame, damped, 3D-centered); this tick
      // stands down whenever the rig stamped a follow frame in the last
      // 600ms — running both was a double-writer fight: the rig glided
      // while this jumped, the lurching in the 2026-07-21 video. NEVER
      // while an ease is in flight (click-frame ease / north-lock died
      // mid-animation when stomped — live report 2026-07-20 round 2).
      if (flightFollowRef.current) {
        const rigAt = (window as any).__vtRigFollowAt as number | undefined;
        const rigDriving = rigAt != null && performance.now() - rigAt < 600;
        try {
          if (!rigDriving && !(map as any).isEasing?.()) {
            // SAME DATUM AS THE RIG (probe-caught 2026-07-21): a jumpTo
            // without `elevation` under terrain re-clamps the camera to the
            // GROUND (maplibre camera.ts) — one fallback tick between rig
            // frames bounced the view plane-center → ground-center → back.
            const camElev = Number.isNaN(alt) ? null : Math.max(0, alt) * altScale;
            if (camElev != null) (map as any).setCenterClampedToGround?.(false);
            map.jumpTo({
              center: [lon, lat],
              ...(camElev != null ? { elevation: camElev } : {}),
            } as any);
          }
        } catch {}
      }
    } catch { /* readouts must never break the tick */ }
  };

  /** Compose the followed aircraft's display track — archived history +
   *  session crumbs (REAL fixes only; the dead-reckoned reach-the-plane
   *  extension is the separate setTail buffer, updated per glide tick) —
   *  and paint it. Snaps to the real fix on every poll. */
  const paintFollowedTrail = () => {
    const fid = airCrumbsRef.current.id;
    if (!fid) return;
    const at = archivedTrackRef.current;
    const base = at && at.kind === "aircraft" && at.id === fid ? at.raw : [];
    const track = mergeTrackWithCrumbs(base, airCrumbsRef.current.crumbs);
    paintTrack("aircraft", track);
  };

  /** Re-derive the 3D track + curtain from the cached fixes when the terrain
   *  DATUM changes (exaggeration slider, terrain/drain toggle): top z AND the
   *  terrain-following base both depend on it — waiting for the next poll
   *  left the curtain floating/clipped for up to 30s. No-op unless a 3D
   *  track is actually on screen; reads refs only. */
  const repaintTrail3d = () => {
    try {
      if (!flightTrackRef.current || flightTrackRef.current.getVertexCount() === 0) return;
      groundElevCacheRef.current.cfg = "__DATUM_STALE__"; // datum changed — force fresh queries
      if (airCrumbsRef.current.id) { paintFollowedTrail(); return; }
      const at = archivedTrackRef.current;
      if (at && at.kind === "aircraft") paintTrack("aircraft", at.raw);
    } catch {}
  };

  /** Fetch the archived track, merge the session's live breadcrumbs for the
   *  followed aircraft (mergeTrackWithCrumbs — archived history untouched,
   *  crumbs only extend past its newest sample), and paint/refresh the
   *  trail. On refresh the existing geojson source is UPDATED via setData
   *  (no layer churn). Returns the note + newest position time so the card
   *  can show live freshness. ([REPAIR 2026-07-05]: the trail was fetched
   *  ONCE at selection and never again — a static snapshot while the
   *  aircraft kept moving; see the refresh effect below.) */
  /** the active trip-replay window — the 30s card refresh MUST pass it
   *  through (recon-proven 2026-08-11: the no-range refresh silently
   *  clobbered a clicked replay within <=30s, reverting the curtain to the
   *  trimmed recent read: trailLen 581->500 with zero user input) */
  const activeTrailRangeRef = useRef<{ from: number; to: number } | null>(null);
  const showTrail = async (kind: "aircraft" | "vessels" | "trains", id: string,
      range?: { from: number; to: number }):
      Promise<{ note: string; lastT?: number }> => {
    if (!mapRef.current) return { note: "" };
    activeTrailRangeRef.current = range ?? null;
    try {
      // plane-tracking T3: a range replays ONE archived trip (server slices
      // the raw window); the no-range path is the legacy recent read.
      const qs = range ? `?from=${Math.floor(range.from)}&to=${Math.ceil(range.to)}` : "";
      const r = await fetch(`/api/data/track/${kind}/${encodeURIComponent(id)}${qs}`);
      const d = await r.json();
      const raw = (d.points || []) as TrackPoint[];
      bmark("track-loaded", { kind, pts: raw.length });
      if (kind === "aircraft") {
        // the flight this read returned is what "Replay this flight" replays — no second read
        const tf = { ...summarizeCardTrack(d), id: id.toLowerCase() };
        setDetail((prev) => (prev && String(prev.trailId || "").toLowerCase() === tf.id ? { ...prev, trailFlight: tf } : prev));
      }
      archivedTrackRef.current = { kind, id, raw };
      // a historical trip replay never merges the live tail — it is history
      const followed = kind === "aircraft" && airCrumbsRef.current.id === id && !range;
      const merged = followed ? mergeTrackWithCrumbs(raw, airCrumbsRef.current.crumbs) : raw;
      let lastT: number | undefined;
      if (followed) {
        paintFollowedTrail(); // includes the dead-reckoned tail to the drawn plane
        lastT = merged.length ? merged[merged.length - 1].t : undefined;
      } else {
        lastT = paintTrack(kind, merged);
      }
      const liveN = merged.length - raw.length;
      return {
        note: d.note || (merged.length
          ? `${raw.length} archived positions (our own feed history, sampled ~1-5 min at cruise)` +
            (liveN > 0 ? ` + ${liveN} live fixes this session` : "")
          : ""),
        lastT,
      };
    } catch { return { note: "trail unavailable" }; }
  };

  /** ENTITY DOSSIER v2 (ANALYST CONSOLE charter W5) — fetch identity +
   *  cross-layer Everything-Graph neighborhood + ticker-matched USAspending
   *  contracts + nearest strategic sites for the just-clicked entity, and
   *  patch it onto the open card. `entityId` is a graph-resolvable id
   *  (facility/company/vessel) when the clicked kind has one; null for kinds
   *  the graph doesn't model yet (aircraft, trains, fires, gauges, alerts,
   *  quakes, buoys) —
   *  those still get `nearest_sites` from lat/lon alone, which is why lat/lon
   *  is always sent even when entityId is present. Matched back via
   *  `dossierKey`, not trailId/title (see the Detail interface note). Fails
   *  silently like every other async card enrichment (owner/timeline above) —
   *  a dossier that never arrives just leaves that section absent. */

  // ── plane-tracking T3 bridges (2026-08-08) ────────────────────────────────
  // LegendPanel is a memo boundary, so it gets STABLE callbacks; the live
  // machinery they need is reached through refs. showTrail is re-created per
  // render but closes over refs only — the mirror keeps the callback fresh.
  const showTrailRef = useRef(showTrail);
  showTrailRef.current = showTrail;
  /** assigned inside the aircraft wiring effect where the click handler
   *  lives — the search/watchlist paths reuse the exact plane-click path */
  const airClickRef = useRef<((p: any, lngLat: any) => void | Promise<void>) | null>(null);
  const findAbortRef = useRef<AbortController | null>(null);
  const findPlaneCb = useCallback((q: string, setNote: (note: string | null) => void): string | null => {
    const Q = q.trim().toUpperCase();
    findAbortRef.current?.abort(); // a newer search supersedes a pending one
    const rows: any[] = airPayloadRef.current || [];
    const hit = rows.find((a) => String(a.registration || "").toUpperCase() === Q)
      || rows.find((a) => String(a.callsign || "").toUpperCase() === Q)
      || rows.find((a) => String(a.icao24 || "").toUpperCase() === Q)
      || rows.find((a) => String(a.registration || "").toUpperCase().startsWith(Q))
      || rows.find((a) => String(a.callsign || "").toUpperCase().startsWith(Q))
      || rows.find((a) => String(a.type || "").toUpperCase() === Q);
    if (!hit) {
      // NOT IN THIS VIEW (2026-11-12, N843S): the viewport rows are not the
      // world. Ask the server for the plane anywhere — its worldwide feed,
      // the 24/7 tracked list, one provider lookup — and act on the honest
      // answer. The note under the box says "checking" at once (the lookup
      // never blocks the paint); a user action, never a map event (Law I).
      const ac = new AbortController();
      findAbortRef.current = ac;
      void fetchPlaneFind(Q, { signal: ac.signal }).then((ans) => {
        if (ac.signal.aborted) return;
        const d = decidePlaneFind(Q, ans, Date.now());
        setNote(d.note);
        if (d.kind === "live") openLiveAircraftRowRef.current(d.row);
        // last seen: the archive card (trips + trail), as a watchlist tap opens it
        else if (d.kind === "last_seen" && d.hex) openWatchedCb({ hex: d.hex, reg: d.reg });
      });
      return findPendingNote(Q);
    }
    try { mapRef.current?.easeTo({ center: [hit.lon, hit.lat], zoom: Math.max(mapRef.current.getZoom(), 8.5), duration: 900 }); } catch {}
    void airClickRef.current?.({
      cls: classifyAircraft(hit.type, hit.category),
      callsign: hit.callsign || hit.icao24, icao24: hit.icao24,
      reg: hit.registration, type: hit.type || "",
      alt: hit.altitude_m, ground: !!hit.on_ground, heading: hit.heading ?? 0,
      kts: hit.velocity_ms == null ? null : Math.round(hit.velocity_ms * 1.944),
      category: hit.category ?? null,
    }, { lng: hit.lon, lat: hit.lat });
    return null;
  }, []);
  /** Open the NORMAL live card for a feed row (viewport, worldwide snapshot
   *  or tracked-registry fix) exactly like a map click: fly there (a user
   *  action — never a map-event handler, Law I) and hand the row to the
   *  plane-click path. Seeds the live anchor so the curtain tail + the plan
   *  query have the fix even before the viewport poll lists the plane. */
  const openLiveAircraftRow = (row: WatchedRow) => {
    try {
      mapRef.current?.easeTo({ center: [row.lon, row.lat], zoom: Math.max(mapRef.current.getZoom(), 8.5), duration: 900 });
    } catch (e) {
      bmark("watched-ease-failed", { err: String(e).slice(0, 80) });
    }
    const hex = String(row.icao24 || "").toLowerCase();
    if (hex) {
      watchedSeedRef.current = {
        id: hex, callsign: String(row.callsign || "").trim() || null,
        fix: { lo: row.lon, la: row.lat, al: row.on_ground ? 0 : (row.altitude_m ?? null), t: Date.now() / 1000 - (row.seen_pos ?? 0) },
        mfix: motionFixFromRow(row),
      };
    }
    void airClickRef.current?.({
      cls: classifyAircraft(row.type, row.category),
      callsign: row.callsign || row.registration || row.icao24, icao24: hex || row.icao24,
      reg: row.registration, type: row.type || "",
      alt: row.altitude_m, ground: !!row.on_ground, heading: row.heading ?? 0,
      kts: row.velocity_ms == null ? null : Math.round(row.velocity_ms * 1.944),
      category: row.category ?? null,
    }, { lng: row.lon, lat: row.lat });
  };
  const openLiveAircraftRowRef = useRef(openLiveAircraftRow);
  openLiveAircraftRowRef.current = openLiveAircraftRow;
  const watchedAbortRef = useRef<AbortController | null>(null);
  const openWatchedCb = useCallback((p: { hex: string; reg?: string | null; callsign?: string | null; type?: string | null }) => {
    const hex = String(p.hex || "").toLowerCase();
    const rows: WatchedRow[] = airPayloadRef.current || [];
    const local = rows.find((a) => String(a.icao24 || "").toLowerCase() === hex) ?? null;
    const fast = decideWatchedOpen({ hex, local, snapshot: null, tracked: null, nowMs: Date.now() });
    if (fast.kind === "live") { openLiveAircraftRowRef.current(fast.row); return; }
    // OFF-VIEWPORT (2026-09-30, N843S): the viewport rows are not the world —
    // ask the server's worldwide snapshot + the 24/7 tracked registry before
    // ever calling the plane dark. A superseding click aborts this one.
    watchedAbortRef.current?.abort();
    const ac = new AbortController();
    watchedAbortRef.current = ac;
    void fetchWatchedSources(hex, { signal: ac.signal }).then(({ snapshot, tracked, failed }) => {
      if (ac.signal.aborted) return;
      const d = decideWatchedOpen({ hex, local, snapshot, tracked, nowMs: Date.now() });
      if (d.kind === "live") {
        // registry fixes carry no callsign/reg — the watch entry's own are real data
        const row: WatchedRow = { ...d.row };
        if (!row.callsign && p.callsign) row.callsign = String(p.callsign);
        if (!row.registration && p.reg) row.registration = String(p.reg);
        openLiveAircraftRowRef.current(row);
        return;
      }
      // no fix in the last 2 min anywhere we can see: an archive-backed card
      // (trips + trail still work), worded from the real last-seen time
      const label = p.reg || p.callsign || hex;
      const lastSeen = d.lastSeenMs;
      // heard without a position (24/7 tracked tails): say so before "last seen"
      const heardNow = tracked?.heard && planeSignal(tracked, Date.now()) === "heard"
        ? `${heardSentence(label, tracked.heard, Date.now(), null)}. ` : "";
      setDetail({
        kind: "aircraft",
        title: `✈ ${label}`,
        subtitle: `${p.type || "aircraft"}`,
        freshSeedSec: lastSeen != null ? lastSeen / 1000 : 0,
        facts: [
          { label: "Reg", value: p.reg || "—" },
          { label: "Country (ICAO alloc)", value: countryFromIcao24(hex) ?? countryFromRegistration(p.reg) ?? "—" },
          { label: "ICAO24", value: hex },
        ],
        sourceTag: "ARCHIVE",
        body: heardNow + (lastSeen != null
          ? `No position from this watched plane in the last 2 minutes — last seen ${fmtAgeShort(Date.now() - lastSeen)} ago (worldwide snapshot / 24-7 tracked poll). `
          : "No position from this watched plane in our worldwide snapshot or the 24-7 tracked poll. ")
          + (failed ? "One of the live lookups could not be reached just now, so this may be out of date. " : "")
          + (heardNow ? "" : "Usually on the ground without ADS-B, or out of receiver coverage. ")
          + "Trips and the trail come from our own archive; the card switches to live values the moment a fix arrives.",
        trailId: hex, trailKind: "aircraft",
        links: [{ label: "Photos/registry (Planespotters)", href: `https://www.planespotters.net/hex/${hex.toUpperCase()}` }],
      } as Detail);
      void showTrailRef.current("aircraft", hex);
    });
  }, []);

  const fetchDossier = async (
    dossierKey: string, entityId: string | null, lat: number, lon: number, radiusKm?: number,
  ) => {
    const r_km = radiusKm ?? dossierRadiusKm;
    // Stash the anchor immediately (not after the response) so the radius
    // toggle can re-fetch this exact card even if the user changes radius
    // before the first response lands.
    setDetail((prev) => (prev && prev.dossierKey === dossierKey ? { ...prev, dossierAnchor: { entityId, lat, lon } } : prev));
    try {
      const qs = new URLSearchParams({ lat: String(lat), lon: String(lon), radius_km: String(r_km) });
      if (entityId) qs.set("entity", entityId);
      const r = await fetch(`/api/data/dossier?${qs.toString()}`);
      if (!r.ok) return;
      const d = await r.json();
      setDetail((prev) => (prev && prev.dossierKey === dossierKey ? { ...prev, dossier: d } : prev));
    } catch {}
  };

  // Live trail refresh — while a track-bearing card is open, re-pull the
  // archived track every 30s so the trail extends as new positions land
  // (the archive tick appends every few minutes; 30s keeps the popup
  // honest without hammering the tiny track endpoint).
  const detailTrailId = detail?.trailId;
  const detailTrailKind = detail?.trailKind;
  // Breadcrumb ownership follows the open card: a fresh aircraft card
  // starts an empty session buffer for that hex; closing the card (or
  // following a non-aircraft) drops it — crumbs never outlive the follow.
  useEffect(() => {
    if (detailTrailKind === "aircraft" && detailTrailId) {
      if (airCrumbsRef.current.id !== detailTrailId) {
        airCrumbsRef.current = { id: detailTrailId, crumbs: [] };
        // CURTAIN SEED (repair 2026-08-05, diagnosis wf_c7f2a61b-16c —
        // "the curtain is not up to the plane"): the live tail used to wait
        // for the NEXT poll's onData to learn the plane's fix, leaving the
        // curtain ending at the archived track (1-5 min stale = km short of
        // the drawn plane) for up to a full slow-poll period. Seed the live
        // anchor from the clicked row already in the payload buffer — the
        // tail meets the plane on the very first tick; the next real poll
        // replaces the seed with a fresh fix.
        const row = airPayloadRef.current.find((x: any) => x?.icao24 === detailTrailId);
        const nowMs = performance.now();
        if (row && row.lat != null && row.lon != null) {
          // 2026-11-19: the row is as OLD as the feed says (it used to be
          // stamped "true now", so a 40 s old row put the plane 40 s behind
          // its own track). The model reckons from the fix's own time, and
          // STARTS where the feed draws the plane this instant, so selecting
          // it never moves it in one step.
          const meta = airPayloadMetaRef.current;
          const ageMs = (meta ? feedRowAgeMs(meta, row, Date.now()) : null) ?? 0;
          const tFeed = meta ? feedRowFixTimeSec(meta, row) : null;
          const fix: Crumb = { lo: row.lon, la: row.lat, al: row.on_ground ? 0 : (row.altitude_m ?? null), t: tFeed ?? (Date.now() - ageMs) / 1000 };
          const v = glideDegPerSec(row.lat, row.heading, row.velocity_ms, row.on_ground);
          const g = v ? airDrawnGlideSecRef.current() : 0;
          const motion = createPlaneMotion(motionFixFromRow(row), nowMs - ageMs, nowMs,
            { lon: row.lon + (v?.dLon ?? 0) * g, lat: row.lat + (v?.dLat ?? 0) * g });
          airFollowLiveRef.current = { id: detailTrailId, fix, motion };
        } else if (watchedSeedRef.current && watchedSeedRef.current.id === String(detailTrailId).toLowerCase()) {
          // opened from the watch/tracked list while outside the viewport
          // feed — the lookup's fresh snapshot/registry fix seeds the tail,
          // anchored at the fix's own age
          const ws = watchedSeedRef.current;
          const ageMs = Math.max(0, Date.now() - ws.fix.t * 1000);
          airFollowLiveRef.current = { id: detailTrailId, fix: ws.fix, motion: createPlaneMotion(ws.mfix, nowMs - ageMs, nowMs) };
        } else {
          airFollowLiveRef.current = null;
        }
        const cs = String(row?.callsign || "").trim()
          || (watchedSeedRef.current?.id === String(detailTrailId).toLowerCase() ? watchedSeedRef.current.callsign : null);
        selectedCallsignRef.current = cs ? { id: String(detailTrailId).toLowerCase(), callsign: cs } : null;
        watchedSeedRef.current = null; // one-shot: consumed by this selection
        // fast-poll re-arm: the 15s slow timer already armed keeps a fresh
        // card waiting; kick the poll loop over to the 2s cadence NOW.
        try { airPollRearmRef.current?.(); } catch {}
      }
    } else {
      airCrumbsRef.current = { id: null, crumbs: [] };
      airFollowLiveRef.current = null;
      syncPlaneNote(null);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [detailTrailId, detailTrailKind]);
  // SELECTED-AIRCRAFT FAST LANE (human 2026-09-30: "optimize for the plane
  // you have clicked on … I don't want it to lag if there is data"): while
  // a plane card is open, poll its one-hex live endpoint every ~2.5 s
  // (server: fresh snapshot, else adsb.lol for that hex) and feed each NEWER
  // fix into the same live path as the feed poll — tail, breadcrumbs, card
  // readouts, "last position" age, plan seam. Stops on deselect/close
  // (abort), pauses while the tab is hidden. Watched-list chips stay on the
  // 30 s tracked poller — only the selected plane gets this lane.
  useEffect(() => {
    if (detailTrailKind !== "aircraft" || !detailTrailId) return;
    const fid = detailTrailId;
    lastLiveVsRef.current = null;
    const lane = startSelectedFastLane({
      // AIRCRAFT INTENT C1: the status line re-renders only when its TEXT
      // changes (a per-poll setState would re-render this page every 2.5 s);
      // the poll time lives in a ref and the line hides once 30 s old
      onPoll: (f) => {
        if (airCrumbsRef.current.id !== fid || !f) return;
        selectedIntentAtRef.current = Date.now();
        const key = intentStatusParts(f.intent).map((p) => `${p.key}:${p.text}${p.inferred ? "*" : ""}`).join("|");
        if (key !== selectedIntentKeyRef.current) { selectedIntentKeyRef.current = key; setSelectedIntent(f.intent); }
      },
      hex: fid,
      // device-aware (terrainFollow.trackBudget): 2.5 s full · 3 s reduced · 4 s minimal
      pollMs: trackBudget(currentDeviceTier()).fastPollMs,
      onFix: (f) => {
        if (airCrumbsRef.current.id !== fid) return;
        const r = f.row;
        const cs = String(r.callsign || "").trim();
        if (cs) selectedCallsignRef.current = { id: String(fid).toLowerCase(), callsign: cs };
        const fix: Crumb = { lo: r.lon, la: r.lat, al: r.on_ground ? 0 : (r.altitude_m ?? null), t: f.fixMs / 1000 };
        ingestSelectedLiveFix(fid, fix, r, { ageMs: Math.max(0, Date.now() - f.fixMs), vsFpm: f.baroRateFpm });
      },
    });
    return () => {
      lane.stop();
      selectedIntentKeyRef.current = ""; selectedIntentAtRef.current = 0; setSelectedIntent(null);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [detailTrailId, detailTrailKind]);
  useEffect(() => {
    if (!detailTrailId || !detailTrailKind) return;
    const refresh = async () => {
      // skip the fetch while backgrounded (matches the fleet-poll hidden
      // gate — no point hammering a tiny endpoint no one is looking at)
      if (document.hidden) return;
      const { note, lastT } = await showTrail(detailTrailKind, detailTrailId,
        activeTrailRangeRef.current ?? undefined);
      setDetail((prev) => prev && prev.trailId === detailTrailId
        ? { ...prev, trailNote: note || prev.trailNote, // never older than a live fix the fast lane already stamped
          trailLastT: Math.max(lastT ?? 0, prev.trailLastT ?? 0) || undefined }
        : prev);
    };
    const iv = setInterval(refresh, 30_000);
    // STALE-ON-RETURN FIX (2026-07-22 "i leave the page … come back and the
    // data is stale if i click on a plane"): the 30s interval is throttled
    // or suspended while the tab is backgrounded, so an open card sat stale
    // for up to 30s after returning. Refresh it the instant the tab becomes
    // visible again — the freshest archive track + last-position land right
    // away instead of waiting for the next interval tick. (The fleet poll
    // has its own visibilitychange refresh for the live marker.)
    // [REPAIR 2026-10-14] tab return only: a sleep/wake with the tab in
    // front, or a network drop, left the card stale. lib/tabResume.ts covers
    // all three.
    const offResume = onTabResume(() => { if (!document.hidden) refresh(); });
    return () => { clearInterval(iv); offResume(); };
  }, [detailTrailId, detailTrailKind]);

  // 10s ticker so the freshness age in the open card counts up between
  // refreshes instead of freezing at its fetch-time value.
  const [freshTick, setFreshTick] = useState(0);
  useEffect(() => {
    if (!detailTrailId) return;
    const iv = setInterval(() => setFreshTick((n) => n + 1), 10_000);
    return () => clearInterval(iv);
  }, [detailTrailId]);

  const formatAge = (epochSec?: number): string | null => {
    if (!epochSec) return null;
    const s = Math.max(0, Math.floor(Date.now() / 1000 - epochSec));
    if (s < 90) return `${s}s ago`;
    if (s < 5400) return `${Math.round(s / 60)}m ago`;
    return `${Math.round(s / 3600)}h ago`;
  };

  // ── imagery toggle ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    // A4: Esri is drawn only under the presets that show it. This effect runs
    // after the preset effect, so on a boot with a saved Daily/Night preset it
    // used to turn Esri back on over the chosen base (measured with real tiles
    // 2026-12-05: a saved Daily preset rendered pixel-identical to Natural).
    const esriDrawn = !!enabled.imagery && (mapPreset === "natural" || mapPreset === "terrain");
    try { map.setLayoutProperty("imagery", "visibility", esriDrawn ? "visible" : "none"); } catch {}
    try { map.setLayoutProperty("imagery-pin", "visibility", esriDrawn ? "visible" : "none"); } catch { setStatus("imagery", "error"); }
    imageryOnRef.current = !!enabled.imagery;
    try { if (map.getLayer("dailytc")) map.setLayoutProperty("dailytc", "visibility", enabled.imagery ? "visible" : "none"); } catch { setStatus("imagery", "error"); }
    // IMAGERY METADATA honesty (DESIGN.md 2026-07-04): the rule says
    // display capture dates WHERE AVAILABLE — available since the
    // identify endpoint was verified (census §3 #9, DATACORE MAXIMUS
    // Phase 3a); the live readout below owns the on-map chip and this
    // panel note points to it.
    if (enabled.imagery) setStatus("imagery", "active", undefined, "capture date of the view centre shown on-map (bottom-left); dates vary within a view");
    else setStatus("imagery", "off");
    // the camera stops where Esri's imagery stops (owner report 2026-12-06)
    if (esriDrawn) return attachImageryZoomLimit(map);
  }, [enabled.imagery, mapReady, setStatus, mapPreset]);

  // `?perf=1`: frame times, tiles, long tasks and heap, with "copy numbers",
  // for a reading from a real device (A.5); nothing at all without the flag
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady || !perfEnabledFromHost()) return;
    return attachMapPerfHud(map);
  }, [mapReady]);

  // ── Phase 3a: live viewport capture-date readout (2026-07-07) ──
  // Esri World_Imagery identify at the VIEW CENTRE on every settle
  // (debounced moveend), picking the metadata level that spans the
  // current zoom. Honesty: low zooms have no dated metadata (verified:
  // TerraColor NextGen carries no DATE) → "date unknown at this zoom",
  // never a fabricated or stale-implying value. Esri terms reading
  // (census §3 #9): a recency check displayed on the imagery it
  // describes — client-side only, nothing archived, no API route.
  // short labels for the combined bottom status bar (2026-07-22 "less
  // words"): just the ISO date when known, "date n/a" otherwise
  const [imageryDate, setImageryDate] = useState<{ label: string; known: boolean }>(
    { label: "…", known: false });
  // COMBINED BOTTOM STATUS BAR (2026-07-22): our own scale + zoom readout
  // (lib/mapScale) fused with the capture date into ONE element. The scale
  // and zoom part is components/MapScaleReadout, which follows the camera
  // itself: a camera move re-renders that readout, never this page. The
  // page keeps its unit tick, so a unit-system change re-renders it as before.
  const [unitsTick, setUnitsTick] = useState(0);
  useEffect(() => {
    if (!mapRef.current || !mapReady) return;
    return subscribeUnits(() => setUnitsTick((n) => n + 1));
  }, [mapReady]);
  // A4 (2026-12-05): the lookup is driven from a camera SAMPLE on the shared
  // frame loop, not a moveend handler (Law I, retroactive on touch). The
  // SettleGate fires once the view centre's tile key has held still for
  // CAPTURE_SETTLE_MS — the same "date of where you came to rest" as before,
  // with no map event. Only while Esri is the drawn base (Natural preset).
  const [imageryCaptureTitle, setImageryCaptureTitle] = useState<string>("");
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady || !enabled.imagery || mapPreset !== "natural") return;
    let ctrl: AbortController | null = null;
    let gone = false;
    const lookup = async () => {
      try {
        ctrl?.abort();
        ctrl = new AbortController();
        const c = map.getCenter();
        const b = map.getBounds();
        const zoom = map.getZoom();
        const el = map.getContainer();
        const url = esriIdentifyUrl({
          lng: c.lng, lat: c.lat, zoom, west: b.getWest(), south: b.getSouth(), east: b.getEast(), north: b.getNorth(),
          widthPx: el.clientWidth || 400, heightPx: el.clientHeight || 400,
        });
        const r = await fetch(url, { signal: ctrl.signal });
        const cap = pickEsriCapture(await r.json(), drawnEsriZoom(zoom, imageryZoomStop(map)));
        if (gone) return;
        setImageryDate({ label: cap.label, known: cap.known });
        setImageryCaptureTitle(captureTitle(cap));
      } catch {
        // transport/abort: keep a known value; never fabricate one
        if (!gone) setImageryDate((v) => (v.known ? v : { label: "date n/a", known: false }));
      }
    };
    const gate = new SettleGate();
    let lastSample = -Infinity;
    const off = frameCore().register((_dt, nowMs) => {
      if (nowMs - lastSample < CAPTURE_SAMPLE_MS) return;
      lastSample = nowMs;
      const c = map.getCenter();
      if (gate.sample(captureKey(c.lng, c.lat, map.getZoom()), nowMs)) void lookup();
    }, PRIORITY.RENDER, { label: "imagery-date" });
    return () => {
      gone = true;
      off();
      ctrl?.abort();
    };
  }, [mapReady, enabled.imagery, mapPreset]);

  // ── terrain mesh + hillshade + drained-ocean mesh (RAW). ONE effect owns
  // map.setTerrain so the terrain and seafloor toggles can never race over
  // the mesh. Sources: Mapterhorn terrarium DEM (land; geospatial Tier-1(a),
  // licensing register 2026-07-04: commercial-OK, © Mapterhorn attribution
  // via TileJSON) and the AWS Terrain Tiles terrarium set (ETOPO1 bathymetry
  // baked in) for the drain — real soundings + satellite-gravity
  // interpolation, global coverage, labeled as an estimate.
  // Round 8 realism (human: "real 3d terrain… like the example pic; the
  // [drain] toggle — use radar-mapped ocean data"):
  //  · drain ON → the mesh deforms from the bathymetric DEM, so ocean basins
  //    PHYSICALLY sink instead of only tinting (land relief rides along from
  //    the same set — SRTM-class there; Mapterhorn resumes when drain is off)
  //  · the stylized blue-dark hillshade paints ONLY on the dark bases (night/
  //    minimal) where it is the sole relief cue — over photo imagery it made
  //    real mountains look like a tinted map, so imagery presets now show
  //    the photo draped on the true displacement + a sky/fog horizon
  // exaggeration = terrainExagRef.current (user slider, default 1.3): the
  // aircraft layer + 3D trails match their altitudes to this SAME live value
  // (setAltScale coupling), kept in lock-step. Degrade-safe:
  // any failure keeps the base map alive. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    // Auto-tilt on a genuine off→on transition from a top-down camera: 3D
    // relief is invisible at zero pitch, so ease to a Google-Earth angle once.
    // 58° stays safely above peaks (steeper landings clip the camera INTO
    // terrain — a smeared wall). Never on exaggeration change, and never when
    // the user is already tilted. SYMMETRIC RESTORE with OWNERSHIP: once WE
    // tilt, autoTiltedRef stays true through the whole tilt/restore cycle —
    // re-enabling terrain mid-restore re-tilts (pitch is ours even at ≥15°),
    // and ONLY a real user pitch gesture (pitchstart with an originalEvent)
    // ends our ownership. The v425 flag-cleared-at-restore-start version
    // lost ownership when the harness preset sweep re-enabled terrain
    // mid-restore: no re-tilt, no restore, camera stuck mid-ease. The
    // verification re-arms while the camera is busy and re-checks that
    // terrain is STILL off before enforcing (terrainWasOnRef mirrors the
    // live enabled state after every effect run).
    // a re-toggle after a declared DEM failure gets a fresh chance at the
    // primary pyramid (networks change; the failure is never permanent)
    if (enabled.terrain && !terrainWasOnRef.current && demSource === "failed") {
      demPreflightRef.current = {}; // fresh reachability probes too
      setDemSource("mapterhorn"); // effect re-runs with the reset value
      terrainWasOnRef.current = enabled.terrain;
      return;
    }
    if (enabled.terrain && !terrainWasOnRef.current) {
      try {
        if (map.getPitch() < 15 || autoTiltedRef.current) {
          map.easeTo({ pitch: 58, duration: 1400 });
          autoTiltedRef.current = true;
        }
      } catch {}
    }
    terrainWasOnRef.current = enabled.terrain;
    // RESTORE WATCHDOG (replaces v425's one-shot timeout chain, which lost
    // every race the harness could produce — teardown stop() killing the
    // ease, a jank-delayed tilt ease landing AFTER the restore, rapid
    // preset/toggle sweeps re-enabling terrain mid-restore): while terrain
    // is OFF and WE still own a tilt, a 700ms tick drives pitch home —
    // ease when the camera is idle, wait when it's animating — until pitch
    // lands (ownership ends) or a user gesture takes over. Every ordering
    // collapses into eventual consistency; the interval lives only for the
    // duration of a pending restore and is torn down with the effect.
    let restoreIv: number | null = null;
    if (!enabled.terrain && autoTiltedRef.current) {
      restoreIv = window.setInterval(() => {
        const m = mapRef.current;
        const done = () => { if (restoreIv != null) { window.clearInterval(restoreIv); restoreIv = null; } };
        if (!m || !autoTiltedRef.current) { done(); return; }
        try {
          if (m.getPitch() <= 0.5) { autoTiltedRef.current = false; done(); return; }
          if (!m.isMoving()) m.easeTo({ pitch: 0, duration: 900 });
        } catch {}
      }, 700);
    }
    const onUserPitch = (e: any) => {
      if (e && e.originalEvent) { autoTiltedRef.current = false; lastUserPitchAtRef.current = performance.now(); }
    };
    try { map.on("pitchstart", onUserPitch); } catch {}
    const imageryVisible = mapPreset === "natural" || mapPreset === "terrain";
    const meshSource = enabled.seafloor ? "ocean-terrain-dem" : enabled.terrain ? "terrain-dem" : null;
    try {
      // only attach the DEM pyramid when it will BE the mesh — with the
      // drain on, meshSource is ocean-terrain-dem and a parked terrain-dem
      // just retains a third DEM tile cache for nothing (GPU-memory
      // finding, stability audit 2026-07-20)
      if (meshSource === "terrain-dem" && !map.getSource("terrain-dem")) {
        // BLANK-PAGE ROOT CAUSE (probe-reproduced 2026-07-21): a terrain
        // source whose tiles never arrive (tiles.mapterhorn.com blocked by
        // a corporate web filter / unreachable network) leaves MapLibre
        // with NOTHING to drape — the whole canvas renders blank while the
        // DOM stays alive, and queryTerrainElevation returns 0 (AGL=MSL).
        // demSource selects the pyramid: Mapterhorn first; on source
        // errors the effect re-runs on the AWS Terrain Tiles fallback
        // (same terrarium encoding, SRTM-class, already used by the
        // seafloor + the chart); if BOTH fail the toggle snaps off with an
        // honest error instead of a dead screen.
        map.addSource("terrain-dem", demSource === "aws" ? ({
          type: "raster-dem",
          tiles: ["https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"],
          encoding: "terrarium",
          tileSize: 256,
          maxzoom: 12, // same perf cap as the primary
          attribution: "Terrain Tiles (Mapzen, AWS Open Data)",
        } as any) : ({
          type: "raster-dem",
          url: "https://tiles.mapterhorn.com/tilejson.json",
          encoding: "terrarium",
          // PERF (human 2026-07-20: "terrain … renders very slowly and it
          // very laggy"): cap DEM fetches at z12 — the 30m source data is
          // exhausted by ~z11.5, so deeper tiles were pure upsampled churn
          // (16× the requests at z14, re-meshed per tile). Explicit source
          // options take precedence over the TileJSON (maplibre
          // loadTileJson), so this cap is authoritative.
          maxzoom: 12,
        } as any));
      }
      if (enabled.seafloor && !map.getSource("ocean-terrain-dem")) {
        // own source for the MESH — the seafloor tint keeps its separate
        // seafloor-dem source (same tiles, shared HTTP cache): a source
        // consumed by setTerrain is treated specially by MapLibre (session
        // #1 finding), so mesh and paint never share one
        map.addSource("ocean-terrain-dem", {
          type: "raster-dem",
          tiles: ["https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"],
          encoding: "terrarium",
          tileSize: 256,
          // same z12 perf cap as the land mesh (ETOPO bathymetry is ~1.8km
          // native — z15 fetches were 64× upsampled churn)
          maxzoom: 12,
          attribution: "Bathymetry: NOAA ETOPO1 · Terrain Tiles (Mapzen, AWS Open Data)",
        } as any);
      }
      map.setTerrain(meshSource ? ({ source: meshSource, exaggeration: terrainExagRef.current } as any) : null);
    } catch {
      if (enabled.terrain) setStatus("terrain", "error");
    }
    // ONE VERTICAL DATUM, EVERY RENDERER (live report 2026-07-21: "the
    // curtain stay above the plane … only came on when i had 3d terrain"):
    // the curtain re-datums below via repaintTrail3d and the marker reads
    // the exaggeration per tick, but the aircraft SILHOUETTES only synced
    // from the slider handler — toggling terrain on with a saved 3× exag
    // left the planes at 1× while everything else moved to 3× (and toggling
    // off left them stuck at the stale exaggeration). Sync here, on every
    // mesh-state change, through the registry's live instance.
    try {
      // TRUE-ALTITUDE DATUM (round 16): altScale stays 1 in every mesh
      // state — exaggeration lifts the terrain, never the aircraft. The
      // displayAlt hook clamps against the exaggerated mesh instead.
      (customLayerRegistryRef.current.get("aircraft-3d") as any)?.setAltScale?.(1);
    } catch {}
    // 3D trail + curtain + silhouette datum follows the mesh state
    // (altScale + terrain base) — re-derive now, and once more when DEM
    // tiles finish loading (ground queries return 0 until then — probe-
    // caught: an on_ground plane re-datumed pre-idle sat at z=0 inside
    // the mesh). The idle handler is cleaned up below.
    const redatum3d = () => {
      // fresh ground queries first — DEM tiles may have arrived since the
      // last pass, and the silhouette rebuild reads the same cache
      groundElevCacheRef.current.cfg = "__DATUM_STALE__";
      airRebuildRef.current?.(); // silhouettes: AGL ↔ mesh-clamped MSL
      repaintTrail3d();
    };
    redatum3d();
    const redatumTimers: number[] = [];
    if (meshSource) {
      try { map.once("idle", redatum3d); } catch {}
      // the aircraft glide loop can hold the map out of IDLE indefinitely
      // (measured 2026-07-20: never-idle with aircraft on), so the idle
      // hook alone left on_ground planes at z=0 inside the mesh until the
      // next poll — bounded timer retries land the datum deterministically
      // once the DEM tiles arrive.
      for (const ms of [2500, 6000, 12000]) redatumTimers.push(window.setTimeout(redatum3d, ms));
    }
    // PYRAMID PRE-FLIGHT (blank-page root cause, probe-reproduced
    // 2026-07-21): a terrain pyramid whose tiles never arrive
    // (tiles.mapterhorn.com blocked by a corporate web filter / outage)
    // leaves MapLibre with nothing to drape — the canvas goes blank while
    // the DOM lives. Detection is AFFIRMATIVE reachability (one 5s fetch
    // of the pyramid's own endpoint, verdict cached per session) — NOT
    // absence-of-tiles: maplibre's mesh wrappers report 'loading' even on
    // a healthy mesh, and slow machines load tiles late (both probe-
    // caught as false positives). Terrain stays added optimistically, so
    // the healthy path renders with zero added latency; a failed
    // pre-flight escalates mapterhorn → aws fallback → honest off.
    let demEscalated = false; // this pass declared its pyramid dead — the
    // status writes at the bottom of the effect must not overwrite the
    // escalation's own message (probe-caught: the error was erased by the
    // same-pass "active" write, since enabled.terrain is still true here)
    if (meshSource === "terrain-dem" && demSource !== "failed") {
      const verdict = demPreflightRef.current[demSource];
      if (verdict === false) {
        // known-dead pyramid (cached verdict) — escalate immediately
        try { map.setTerrain(null); } catch {}
        try { if (map.getLayer("terrain-hillshade")) map.removeLayer("terrain-hillshade"); } catch {}
        try { if (map.getSource("terrain-dem")) map.removeSource("terrain-dem"); } catch {}
        demEscalated = true;
        if (demSource === "mapterhorn") {
          setDemSource("aws");
        } else {
          setDemSource("failed");
          setStatus("terrain", "error", undefined,
            "DEM tiles unreachable from this network (primary AND fallback) — 3D relief can't render here; toggling again retries fresh");
          setEnabled((s) => ({ ...s, terrain: false })); // never leave a blank map
        }
      } else if (verdict === undefined) {
        const probing = demSource;
        const ctl = new AbortController();
        const tt = window.setTimeout(() => ctl.abort(), 5000);
        fetch(probing === "aws"
          ? "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/0/0/0.png"
          : "https://tiles.mapterhorn.com/tilejson.json",
        { signal: ctl.signal, mode: "cors", cache: "no-store" })
          .then((r) => { demPreflightRef.current[probing] = r.ok; })
          .catch(() => { demPreflightRef.current[probing] = false; })
          .finally(() => {
            window.clearTimeout(tt);
            // re-run the effect only when the verdict demands action
            if (demPreflightRef.current[probing] === false) setDemNonce((n) => n + 1);
          });
      }
    }
    // hillshade: rebuild each pass (source may swap with the drain) — dark
    // bases only; inserted beneath the lowest data layer so shading never
    // covers markers or velocity vectors
    try { if (map.getLayer("terrain-hillshade")) map.removeLayer("terrain-hillshade"); } catch {}
    if (enabled.terrain && !imageryVisible && !demEscalated) {
      try {
        const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
        map.addLayer({
          id: "terrain-hillshade", type: "hillshade", source: meshSource ?? "terrain-dem",
          paint: {
            "hillshade-exaggeration": 0.45,
            "hillshade-shadow-color": "rgba(5,10,19,0.9)",
            "hillshade-highlight-color": "rgba(238,243,251,0.25)",
            "hillshade-accent-color": "rgba(77,159,255,0.15)",
          },
        } as any, firstMarker?.id);
      } catch {}
    }
    // sky/atmosphere — ONE always-on setSky (lib/globeAtmosphere, verified
    // against the installed v5.24 shaders): the globe limb glow is
    // hardcoded Rayleigh/Mie physics gated only by atmosphere-blend
    // (zoom-faded, pass skipped at 0 — free at street zooms), and the
    // horizon/fog colors only render on the mercator/pitched side, so a
    // single spec covers the hero globe AND tilted terrain with no
    // conditional churn. Presentation, not data: the rim is a physical
    // render of Earth's atmosphere, not a measurement. ADAPTIVE TIER:
    // software GL (SwiftShader/llvmpipe — VMs, the perf harness) can't
    // afford the scattering pass (~156ms/frame measured) → those
    // renderers get the sky with atmosphere-blend pinned 0.
    try {
      const glc: any = map.getCanvas().getContext("webgl2") || map.getCanvas().getContext("webgl");
      const dbg = glc?.getExtension?.("WEBGL_debug_renderer_info");
      const renderer = glc ? String(glc.getParameter(dbg ? dbg.UNMASKED_RENDERER_WEBGL : glc.RENDERER) ?? "") : "";
      (map as any).setSky?.(skyForRenderer(renderer) as any);
    } catch {}
    // demSource "failed" means the pre-flight escalation snapped the toggle
    // off WITH an explanation — writing "off" here would erase the one
    // message that tells the user why the toggle bounced (probe-caught: the
    // both-blocked scenario showed a bare "off"). A re-toggle resets
    // demSource and clears this state. demEscalated guards the same-pass
    // overwrite (enabled.terrain is still true in this closure).
    if (!enabled.terrain) { if (demSource !== "failed") setStatus("terrain", "off"); }
    else if (demEscalated) { /* escalation owns the status this pass */ }
    else setStatus("terrain", "active", undefined, enabled.seafloor
      ? "3D relief from the drained-ocean DEM — basins sink for real; land is SRTM-class while the drain is on (© Mapterhorn set resumes when it's off)"
      : demSource === "aws"
        ? "3D relief on the FALLBACK DEM (Terrain Tiles — Mapzen/AWS Open Data, SRTM-class): the primary Mapterhorn source is unreachable from this network"
        : imageryVisible
          ? "true 3D relief — imagery draped on the Copernicus GLO-30 mesh + sky horizon (© Mapterhorn); tilt the map to see it"
          : "3D relief + hillshade — Copernicus GLO-30 + national DEMs (© Mapterhorn)");
    // keep the map lean when off (mesh + hillshade already detached above);
    // terrain-dem also goes whenever it is NOT the active mesh (the drain
    // owns the mesh then) — a parked DEM pyramid is pure GPU-memory cost
    if (meshSource !== "terrain-dem") { try { if (map.getSource("terrain-dem")) map.removeSource("terrain-dem"); } catch {} }
    if (!enabled.seafloor) { try { if (map.getSource("ocean-terrain-dem")) map.removeSource("ocean-terrain-dem"); } catch {} }
    return () => {
      if (restoreIv != null) { window.clearInterval(restoreIv); restoreIv = null; }
      try { map.off("pitchstart", onUserPitch); } catch {}
      try { map.off("idle", redatum3d); } catch {}
      for (const t of redatumTimers) window.clearTimeout(t);
    };
  }, [enabled.terrain, enabled.seafloor, mapPreset, mapReady, setStatus, demSource, demNonce]);

  // ── seafloor bathymetry (RAW; EARTH TWIN E2-1 — "drain the ocean" v1,
  // research/earth_twin_program.md V4). NOAA ETOPO1 ocean depths via the open
  // Terrain Tiles bucket (terrarium raster-dem with bathymetry baked in at
  // every zoom — verified live: the z0 tile's imagery-sources header names
  // ETOPO1), drawn as a color-relief depth tint that is TRANSPARENT at and
  // above sea level: toggling swaps the sea surface for seafloor relief while
  // land imagery stays untouched. Its OWN raster-dem source — never reuses
  // terrain-dem (that source is land-only and feeds setTerrain; MapLibre
  // treats terrain-owned sources specially) and never calls setTerrain.
  // E2 v2 QUALITY (human's Google Earth reference): the ridge texture is the
  // GEBCO_2024 shaded-relief WMS raster (15 arc-sec — 4x the old ETOPO1
  // hillshade), drawn UNDER the legend-bearing depth tint (fixed 0.25) so
  // the legend chips stay the one source of truth for OUR palette; NOAA
  // ETOPO 2022 hillshade swaps in if the GEBCO WMS errors (degrade, never
  // break). Licensing + fetch evidence: research/ocean_quality_notes.md.
  // HONESTY: soundings + satellite-gravity interpolation, indicative, not
  // navigational; on-screen colors are dominated by GEBCO's own depth
  // palette; LAND shows GEBCO's hypsometric tint while drained (a raster
  // cannot be elevation-masked); per-cell TID confidence is the charter's
  // next E2 slice. E2 v2 DEPTH BLEND (2026-07-16, the WIRING RECIPE's other
  // half, left unclaimed by the seafloor_confidence PR): each
  // SEAFLOOR_V2_REGIONS entry's OWN native-15-arc-sec `demUrl` is layered
  // ON TOP of the v1 global ETOPO1 tint using the SAME bathymetryColorRelief()
  // ramp (one legend, two resolutions) — the pmtiles archive only carries
  // tiles inside its committed bbox, so outside the region there is no tile
  // to draw and the v1 relief beneath shows through unchanged (never a
  // guessed blend, never a visible seam beyond the bbox edge). Own
  // source/layer ids per region so toggling "seafloor" adds/removes both
  // resolutions atomically; nothing here touches seafloor_confidence's TID
  // sources. raster-resampling "nearest" is deliberately NOT set — this is a
  // depth-color ramp already smoothed by bathymetryColorRelief()'s stops
  // (unlike the TID class raster, cross-pixel interpolation here can't
  // produce a wrong discrete class, only a slightly softer gradient). ──
  const oceanBasemapErrRef = useRef<((e: any) => void) | null>(null);
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.seafloor) {
      try {
        if (oceanBasemapErrRef.current) { map.off("error", oceanBasemapErrRef.current); oceanBasemapErrRef.current = null; }
        for (const r of SEAFLOOR_V2_REGIONS) {
          if (map.getLayer(`seafloor-relief-v2-${r.name}`)) map.removeLayer(`seafloor-relief-v2-${r.name}`);
          if (map.getSource(`seafloor-dem-v2-${r.name}`)) map.removeSource(`seafloor-dem-v2-${r.name}`);
        }
        if (map.getLayer("seafloor-relief")) map.removeLayer("seafloor-relief");
        if (map.getLayer(OCEAN_BASEMAP_LAYER_ID)) map.removeLayer(OCEAN_BASEMAP_LAYER_ID);
        if (map.getSource("seafloor-dem")) map.removeSource("seafloor-dem");
        if (map.getSource(OCEAN_BASEMAP_SOURCE_ID)) map.removeSource(OCEAN_BASEMAP_SOURCE_ID);
      } catch {}
      setStatus("seafloor", "off");
      return;
    }
    try {
      if (!map.getSource("seafloor-dem")) {
        map.addSource("seafloor-dem", {
          type: "raster-dem",
          tiles: ["https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"],
          encoding: "terrarium",
          tileSize: 256,
          // z12 perf cap, same rationale as the mesh sources (2026-07-20
          // "very laggy" fix): ETOPO bathymetry is ~1.8km native, so deeper
          // tiles were pure upsampled churn — this tint source missed the
          // cap and kept fetching to z15 (stability audit, 2026-07-20).
          maxzoom: 12,
          attribution: "Bathymetry: NOAA ETOPO1 · Terrain Tiles (Mapzen, AWS Open Data)",
        } as any);
      }
      if (!map.getSource(OCEAN_BASEMAP_SOURCE_ID)) {
        map.addSource(OCEAN_BASEMAP_SOURCE_ID, oceanBasemapSource() as any);
      }
      if (!map.getLayer("seafloor-relief")) {
        // under all marker layers, same anchor rule as every raster overlay —
        // and DETERMINISTICALLY below terrain-hillshade when terrain is on
        // (both share the firstMarker anchor, so without this the stacking
        // depended on toggle order; review finding, session #1)
        const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
        const beforeId = map.getLayer("terrain-hillshade") ? "terrain-hillshade" : firstMarker?.id;
        map.addLayer({
          id: "seafloor-relief", type: "color-relief", source: "seafloor-dem",
          paint: {
            "color-relief-color": bathymetryColorRelief(),
            "color-relief-opacity": 0.25,
          },
        } as any, beforeId);
        // GEBCO shaded relief directly BELOW the tint; the opacity slider
        // drives this raster (FIELD_MAP_LAYER), default 100
        map.addLayer(oceanBasemapLayer(opacityOf("seafloor")) as any, "seafloor-relief");
      }
      // v2 regional depth blend: native-resolution GEBCO DEM per committed
      // region, stacked ABOVE the v1 global tint (same anchor rule, added
      // after so it lands on top) — same ramp, so the only visible change
      // inside a region's bbox is sharper relief, never a different palette.
      {
        const firstMarkerV2 = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
        const beforeIdV2 = map.getLayer("terrain-hillshade") ? "terrain-hillshade" : firstMarkerV2?.id;
        for (const r of SEAFLOOR_V2_REGIONS) {
          const sid = `seafloor-dem-v2-${r.name}`;
          const lid = `seafloor-relief-v2-${r.name}`;
          if (!map.getSource(sid)) {
            map.addSource(sid, {
              type: "raster-dem",
              url: `pmtiles://${window.location.origin}${r.demUrl}`,
              encoding: r.encoding,
              tileSize: r.tileSize,
              minzoom: r.minzoom,
              maxzoom: r.maxzoom,
              attribution: GEBCO_ATTRIBUTION,
            } as any);
          }
          if (!map.getLayer(lid)) {
            map.addLayer({
              id: lid, type: "color-relief", source: sid,
              paint: {
                "color-relief-color": bathymetryColorRelief(),
                "color-relief-opacity": 0.25,
              },
            } as any, beforeIdV2);
          }
        }
      }
      if (!oceanBasemapErrRef.current) {
        // one-shot degrade to the NOAA public-domain hillshade if the GEBCO
        // WMS errors — the status note stays honest about which source is live
        const onErr = (e: any) => {
          if (e?.sourceId !== OCEAN_BASEMAP_SOURCE_ID) return;
          try { map.off("error", onErr); } catch {}
          if (oceanBasemapErrRef.current === onErr) oceanBasemapErrRef.current = null;
          try {
            if (map.getLayer(OCEAN_BASEMAP_LAYER_ID)) map.removeLayer(OCEAN_BASEMAP_LAYER_ID);
            if (map.getSource(OCEAN_BASEMAP_SOURCE_ID)) map.removeSource(OCEAN_BASEMAP_SOURCE_ID);
            map.addSource(OCEAN_BASEMAP_SOURCE_ID, oceanBasemapFallbackSource() as any);
            map.addLayer(oceanBasemapLayer(opacityOf("seafloor")) as any, "seafloor-relief");
            setStatus("seafloor", "active", undefined,
              "ocean drained — NOAA ETOPO 2022 hillshade (fallback; GEBCO WMS unreachable) + depth tint + 3D basins; soundings + gravity interpolation, not navigational");
          } catch {}
        };
        oceanBasemapErrRef.current = onErr;
        map.on("error", onErr);
      }
      setStatus("seafloor", "active", undefined,
        `ocean drained — GEBCO_2024 shaded relief (15 arc-sec; real soundings + satellite-gravity interpolation, not navigational) + depth tint + 3D basins · land shows GEBCO's tint while drained · native-resolution GEBCO_2026 depth blend over ${SEAFLOOR_V2_REGIONS.map((r) => r.name).join(", ")} (elsewhere the global ETOPO1 relief above applies)`);
    } catch {
      setStatus("seafloor", "error");
    }
  }, [enabled.seafloor, mapReady, setStatus]);

  // Measured TID group shares per region — read from each region's own
  // provenance sidecar (never a hardcoded quote): "the shipped Mariana demo
  // region measures 65.9% direct / 34.1% predicted — computed from the
  // data, never quoted" (layers.json's own description of this layer).
  const [seafloorConfShares, setSeafloorConfShares] = useState<Record<string, Record<string, number>>>({});

  // ── seafloor mapping confidence (RAW; EARTH TWIN E2 v2 wiring —
  // research/earth_twin_program.md RESUME STATE 2026-07-16: "the honesty-as-
  // hero moment"). GEBCO_2026 TID grid, per-cell measured (direct soundings/
  // lidar/seismic) vs predicted (satellite-gravity/interpolated) vs unknown —
  // colors + legend come from the ONE decode table (lib/seafloorV2, mirrors
  // datacore/gebco/tid_decode.json verbatim; no re-grouping here). Own
  // raster-dem source per committed region (today: Mariana Trench only —
  // SEAFLOOR_V2_REGIONS is the pipeline's scale-by-region list; looping it
  // means a future region needs zero code here, only a new array entry + a
  // pipeline run) — never touches the depth "seafloor" layer's sources, so
  // the two toggles can never race over shared state. Coverage is regional
  // and said so on the panel + legend; nothing outside a committed bbox
  // renders (pmtiles returns no tile there — absence, never a guessed
  // class). ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.seafloor_confidence) {
      try {
        for (const r of SEAFLOOR_V2_REGIONS) {
          const lid = `seafloor-confidence-relief-${r.name}`;
          const sid = `seafloor-tid-${r.name}`;
          if (map.getLayer(lid)) map.removeLayer(lid);
          if (map.getLayer(`${lid}-extent`)) map.removeLayer(`${lid}-extent`);
          if (map.getSource(sid)) map.removeSource(sid);
          if (map.getSource(`${sid}-extent`)) map.removeSource(`${sid}-extent`);
        }
      } catch {}
      setStatus("seafloor_confidence", "off");
      return;
    }
    try {
      const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
      for (const r of SEAFLOOR_V2_REGIONS) {
        const lid = `seafloor-confidence-relief-${r.name}`;
        const sid = `seafloor-tid-${r.name}`;
        if (!map.getSource(sid)) {
          map.addSource(sid, {
            type: "raster-dem",
            url: `pmtiles://${window.location.origin}${r.tidUrl}`,
            encoding: r.encoding,
            tileSize: r.tileSize,
          } as any);
        }
        if (!map.getLayer(lid)) {
          map.addLayer({
            id: lid, type: "color-relief", source: sid,
            paint: {
              "color-relief-color": tidConfidenceColorRelief(),
              "color-relief-opacity": opacityOf("seafloor_confidence") / 100,
            },
          } as any, firstMarker?.id);
        }
        // CLOSED COVERAGE BORDER (human-directed 2026-07-16: "just have a
        // closed border of the area") — the region's true bbox drawn as a
        // dashed ring, so partial coverage is visible on the map itself,
        // not only stated in panel/legend text.
        const [w, s, e, n] = r.bbox;
        if (!map.getSource(`${sid}-extent`)) {
          map.addSource(`${sid}-extent`, {
            type: "geojson",
            data: {
              type: "Feature", properties: { region: r.name },
              geometry: { type: "LineString", coordinates: [[w, s], [e, s], [e, n], [w, n], [w, s]] },
            },
          } as any);
        }
        if (!map.getLayer(`${lid}-extent`)) {
          map.addLayer({
            id: `${lid}-extent`, type: "line", source: `${sid}-extent`,
            paint: {
              "line-color": "#8ab8ff", "line-width": 1.4,
              "line-dasharray": [2, 2], "line-opacity": 0.8,
            },
          } as any);
        }
      }
      setStatus("seafloor_confidence", "active", undefined,
        `regional coverage only (${SEAFLOOR_V2_REGIONS.map((r) => r.name).join(", ")}) — everywhere else renders transparent, never a guessed reading · ${GEBCO_NOT_FOR_NAVIGATION}`);
    } catch {
      setStatus("seafloor_confidence", "error");
    }
    // measured shares for the legend — fetched from the pipeline's own
    // provenance sidecar, one per region, never hardcoded (see the state
    // declaration above)
    let gone = false;
    for (const r of SEAFLOOR_V2_REGIONS) {
      fetch(r.provenanceUrl).then((res) => res.json()).then((p) => {
        if (gone) return;
        const shares = p?.tid?.group_share_of_covered_cells;
        if (shares) setSeafloorConfShares((s) => ({ ...s, [r.name]: shares }));
      }).catch(() => {});
    }
    return () => { gone = true; };
  }, [enabled.seafloor_confidence, mapReady, setStatus]);

  // ── surface water (RAW; JRC Global Surface Water v2021 — atlas-parity
  // layer 1, licensing per open_questions ATLAS PARITY: free with EC
  // JRC/Google attribution + Pekel et al. 2016 citation. STATIC dataset —
  // 1984–2021 occurrence, stated in the status note per the imagery-date
  // honesty rule. Tiles direct from the JRC public bucket: zero server
  // cost, zero key. field:true — opacity slider inherited.) ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.surfacewater) {
      try {
        if (map.getLayer("gsw-occurrence")) map.removeLayer("gsw-occurrence");
        if (map.getSource("gsw-occurrence")) map.removeSource("gsw-occurrence");
      } catch {}
      setStatus("surfacewater", "off");
      return;
    }
    try {
      if (!map.getSource("gsw-occurrence")) {
        map.addSource("gsw-occurrence", {
          type: "raster",
          tiles: ["https://storage.googleapis.com/global-surface-water/tiles2021/occurrence/{z}/{x}/{y}.png"],
          tileSize: 256, maxzoom: 13,
          attribution: "Surface water © EC JRC/Google",
        } as any);
      }
      if (!map.getLayer("gsw-occurrence")) {
        const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
        map.addLayer({
          id: "gsw-occurrence", type: "raster", source: "gsw-occurrence",
          paint: { "raster-opacity": opacityOf("surfacewater") / 100 },
        } as any, firstMarker?.id);
      }
      setStatus("surfacewater", "active", undefined,
        "water occurrence 1984–2021 (static, v2021) · EC JRC/Google, Pekel et al. 2016");
    } catch {
      setStatus("surfacewater", "error");
    }
  }, [enabled.surfacewater, mapReady, setStatus]);

  // ── forest cover (RAW; JRC Global Forest Cover 2020 — atlas-parity
  // layer 2, licensing per open_questions ATLAS PARITY: CC BY 4.0, tiles
  // via the GFW public tile API. STATIC 2020 vintage stated per the
  // imagery-date honesty rule. Zero server cost, zero key. field:true —
  // opacity slider inherited.) ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.forest) {
      try {
        if (map.getLayer("jrc-forest")) map.removeLayer("jrc-forest");
        if (map.getSource("jrc-forest")) map.removeSource("jrc-forest");
      } catch {}
      setStatus("forest", "off");
      return;
    }
    try {
      if (!map.getSource("jrc-forest")) {
        map.addSource("jrc-forest", {
          type: "raster",
          tiles: ["https://tiles.globalforestwatch.org/jrc_global_forest_cover/latest/dynamic/{z}/{x}/{y}.png"],
          tileSize: 256, maxzoom: 12,
          attribution: "Forest cover © EC JRC (CC BY 4.0), tiles by GFW",
        } as any);
      }
      if (!map.getLayer("jrc-forest")) {
        const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
        map.addLayer({
          id: "jrc-forest", type: "raster", source: "jrc-forest",
          paint: { "raster-opacity": opacityOf("forest") / 100 },
        } as any, firstMarker?.id);
      }
      setStatus("forest", "active", undefined,
        "forest extent 2020, 10m (static) · EC JRC GFC2020 · tiles via Global Forest Watch");
    } catch {
      setStatus("forest", "error");
    }
  }, [enabled.forest, mapReady, setStatus]);

  // ── night lights (RAW; worldview_globe.md Phase G2a — the first NASA
  // GIBS layer, via the shared gibs.ts factory. DATED daily layer (unlike
  // surfacewater/forest above): re-adds the source/layer whenever the
  // scrubbed date changes, which is fine at human click cadence (no
  // polling). Tile access verified live 2026-07-08 (Level8 is the correct
  // TileMatrixSet for this layer; Level9 is explicitly rejected by GIBS,
  // not a network fluke — see gibs.ts header). field:true — opacity slider
  // inherited; the date scrubber is this layer's own extra control,
  // rendered next to it the same way weather_temp/weather_wind add theirs.
  //
  // LAYER CHANGED 2026-09-07 (scripts/nasa_gibs_nightlights_gate1.py, the
  // nasa_gibs_nightlights root's own mechanical gate-1 spot-check): the
  // original layer here, VIIRS_SNPP_DayNightBand_At_Sensor_Radiance, is
  // uncorrected at-sensor radiance — dominated by lunar phase/cloud
  // reflectance, not city lights (live-measured: open ocean rendered
  // BRIGHTER than Las Vegas/Tokyo/London on 2026-09-01; the whole globe's
  // brightness moved in lockstep with the moon cycle across dates, not
  // with known light/dark geography — it failed a pre-registered
  // bright-metro-vs-open-ocean ratio bar on 1 of 3 sampled dates). Swapped
  // to VIIRS_SNPP_GapFilled_BRDF_Corrected_DayNightBand_Radiance — same
  // TileMatrixSet/daily cadence, still live-updating (unlike GIBS's other
  // corrected product, ENCC, which stopped publishing 2023-07-07) — which
  // passed the identical bar on every sampled date (ratio 2.9-3.8x vs the
  // old layer's 1.25-2.2x). Full account in research/experiments.md's
  // 2026-09-07 entry. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.nightlights) {
      try {
        if (map.getLayer("gibs-nightlights")) map.removeLayer("gibs-nightlights");
        if (map.getSource("gibs-nightlights")) map.removeSource("gibs-nightlights");
      } catch {}
      setStatus("nightlights", "off");
      return;
    }
    try {
      if (map.getLayer("gibs-nightlights")) map.removeLayer("gibs-nightlights");
      if (map.getSource("gibs-nightlights")) map.removeSource("gibs-nightlights");
      const url = gibsTileUrl(
        GIBS_NIGHTLIGHTS,
        nightlightsDate,
      );
      map.addSource("gibs-nightlights", {
        type: "raster", tiles: [url], tileSize: 256, maxzoom: 8,
        attribution: `Night lights (moon/cloud-corrected) · ${GIBS_NIGHTLIGHTS.sensor} · NASA GIBS/ESDIS (public domain)`,
      } as any);
      const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
      map.addLayer({
        id: "gibs-nightlights", type: "raster", source: "gibs-nightlights",
        paint: { "raster-opacity": opacityOf("nightlights") / 100 },
      } as any, firstMarker?.id);
      setStatus("nightlights", "active", undefined,
        `corrected radiance for ${nightlightsDate} (UTC) · NASA GIBS/ESDIS — some dates/areas may render blank ` +
        `(daylight side of the terminator, sensor gaps); step back a day if so`);
    } catch {
      setStatus("nightlights", "error");
    }
  }, [enabled.nightlights, nightlightsDate, mapReady, setStatus]);

  // ── aerosol optical depth (RAW; worldview_globe.md Phase G2c — NASA GIBS
  // via the shared gibs.ts factory, same DATED-daily pattern as night lights.
  // Tile access verified live 2026-07-08 against GIBS GetCapabilities:
  // MODIS_Combined_Value_Added_AOD is PNG at GoogleMapsCompatible_Level6
  // (max native zoom 6); a real yesterday tile pixel-checked non-blank (21%
  // coverage over land). field:true — opacity slider inherited; date scrubber
  // is this layer's own extra control, rendered next to it like night lights. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.aerosol) {
      try {
        if (map.getLayer("gibs-aerosol")) map.removeLayer("gibs-aerosol");
        if (map.getSource("gibs-aerosol")) map.removeSource("gibs-aerosol");
      } catch {}
      setStatus("aerosol", "off");
      return;
    }
    try {
      if (map.getLayer("gibs-aerosol")) map.removeLayer("gibs-aerosol");
      if (map.getSource("gibs-aerosol")) map.removeSource("gibs-aerosol");
      const url = gibsTileUrl(
        { layer: "MODIS_Combined_Value_Added_AOD", tileMatrixSet: "GoogleMapsCompatible_Level6", ext: "png" },
        aerosolDate,
      );
      map.addSource("gibs-aerosol", {
        type: "raster", tiles: [url], tileSize: 256, maxzoom: 6,
        attribution: "Aerosol optical depth · MODIS (Terra+Aqua) · NASA GIBS/ESDIS (public domain)",
      } as any);
      const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
      map.addLayer({
        id: "gibs-aerosol", type: "raster", source: "gibs-aerosol",
        paint: { "raster-opacity": opacityOf("aerosol") / 100 },
      } as any, firstMarker?.id);
      setStatus("aerosol", "active", undefined,
        `aerosol optical depth for ${aerosolDate} (UTC) · NASA GIBS/ESDIS — blank over cloud/glint/` +
        `high-albedo areas is the retrieval's honest coverage; step back a day if a region is empty`);
    } catch {
      setStatus("aerosol", "error");
    }
  }, [enabled.aerosol, aerosolDate, mapReady, setStatus]);

  // ── vegetation health (RAW; worldview_globe.md Phase G2e — NASA GIBS via
  // the shared gibs.ts factory, same DATED pattern. VIIRS_SNPP_NDVI_8Day is
  // an 8-DAY COMPOSITE, PNG at GoogleMapsCompatible_Level8; access + non-blank
  // land coverage verified live 2026-07-08 (US/N.America yesterday tile 41%
  // coverage — vegetation is land-only, so ocean tiles are legitimately
  // transparent). field:true opacity slider + own date scrubber, like above. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.vegetation) {
      try {
        if (map.getLayer("gibs-vegetation")) map.removeLayer("gibs-vegetation");
        if (map.getSource("gibs-vegetation")) map.removeSource("gibs-vegetation");
      } catch {}
      setStatus("vegetation", "off");
      return;
    }
    try {
      if (map.getLayer("gibs-vegetation")) map.removeLayer("gibs-vegetation");
      if (map.getSource("gibs-vegetation")) map.removeSource("gibs-vegetation");
      const url = gibsTileUrl(
        GIBS_VEGETATION,
        vegetationDate,
      );
      map.addSource("gibs-vegetation", {
        type: "raster", tiles: [url], tileSize: 256, maxzoom: 8,
        attribution: `Vegetation index (NDVI, 8-day) · ${GIBS_VEGETATION.sensor} · NASA GIBS/ESDIS (public domain)`,
      } as any);
      const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
      map.addLayer({
        id: "gibs-vegetation", type: "raster", source: "gibs-vegetation",
        paint: { "raster-opacity": opacityOf("vegetation") / 100 },
      } as any, firstMarker?.id);
      setStatus("vegetation", "active", undefined,
        `NDVI 8-day composite ending ${vegetationDate} (UTC) · NASA GIBS/ESDIS — greener = denser/` +
        `healthier vegetation; ocean and barren areas are legitimately blank (land-only index)`);
    } catch {
      setStatus("vegetation", "error");
    }
  }, [enabled.vegetation, vegetationDate, mapReady, setStatus]);

  // ── root-zone soil moisture (RAW; worldview_globe.md Phase G2d — NASA GIBS
  // SMAP L4 via the shared gibs.ts factory. PNG at GoogleMapsCompatible_Level6.
  // ~6-day processing lag (SOIL_LATENCY_DAYS), so the date defaults 7 days back
  // rather than "yesterday" — verified live 2026-07-08 (07-01/07-02 carry data,
  // 07-07 does not). Land-only, like NDVI; ocean tiles legitimately blank. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.soilmoisture) {
      try {
        if (map.getLayer("gibs-soilmoisture")) map.removeLayer("gibs-soilmoisture");
        if (map.getSource("gibs-soilmoisture")) map.removeSource("gibs-soilmoisture");
      } catch {}
      setStatus("soilmoisture", "off");
      return;
    }
    try {
      if (map.getLayer("gibs-soilmoisture")) map.removeLayer("gibs-soilmoisture");
      if (map.getSource("gibs-soilmoisture")) map.removeSource("gibs-soilmoisture");
      const url = gibsTileUrl(
        { layer: "SMAP_L4_Analyzed_Root_Zone_Soil_Moisture", tileMatrixSet: "GoogleMapsCompatible_Level6", ext: "png" },
        soilmoistureDate,
      );
      map.addSource("gibs-soilmoisture", {
        type: "raster", tiles: [url], tileSize: 256, maxzoom: 6,
        attribution: "Root-zone soil moisture · SMAP L4 · NASA GIBS/ESDIS (public domain)",
      } as any);
      const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
      map.addLayer({
        id: "gibs-soilmoisture", type: "raster", source: "gibs-soilmoisture",
        paint: { "raster-opacity": opacityOf("soilmoisture") / 100 },
      } as any, firstMarker?.id);
      setStatus("soilmoisture", "active", undefined,
        `SMAP L4 root-zone soil moisture for ${soilmoistureDate} (UTC, ~6-day lag) · NASA GIBS/ESDIS — ` +
        `wetter soils darker/bluer; ocean is legitimately blank (land soil index)`);
    } catch {
      setStatus("soilmoisture", "error");
    }
  }, [enabled.soilmoisture, soilmoistureDate, mapReady, setStatus]);

  // ── tropospheric NO2 (RAW; worldview_globe.md Phase G2g — NASA GIBS TROPOMI
  // via the shared gibs.ts factory. Daily, PNG at GoogleMapsCompatible_Level6;
  // access + non-blank field verified live 2026-07-08 (yesterday tile 100% over
  // N.America — a continuous column-density field: ocean legitimately LOW/dark,
  // industrial zones/ports HIGH. The charter's "genuinely differentiated" layer:
  // NO2 as a real-time combustion/throughput nowcast). ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.no2) {
      try {
        if (map.getLayer("gibs-no2")) map.removeLayer("gibs-no2");
        if (map.getSource("gibs-no2")) map.removeSource("gibs-no2");
      } catch {}
      setStatus("no2", "off");
      return;
    }
    try {
      if (map.getLayer("gibs-no2")) map.removeLayer("gibs-no2");
      if (map.getSource("gibs-no2")) map.removeSource("gibs-no2");
      const url = gibsTileUrl(
        { layer: "TROPOMI_L2_Nitrogen_Dioxide_Tropospheric_Column", tileMatrixSet: "GoogleMapsCompatible_Level6", ext: "png" },
        no2Date,
      );
      map.addSource("gibs-no2", {
        type: "raster", tiles: [url], tileSize: 256, maxzoom: 6,
        attribution: "Tropospheric NO₂ column · Sentinel-5P/TROPOMI · NASA GIBS/ESDIS (public domain)",
      } as any);
      const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
      map.addLayer({
        id: "gibs-no2", type: "raster", source: "gibs-no2",
        paint: { "raster-opacity": opacityOf("no2") / 100 },
      } as any, firstMarker?.id);
      setStatus("no2", "active", undefined,
        `tropospheric NO₂ column for ${no2Date} (UTC) · Sentinel-5P/TROPOMI via NASA GIBS/ESDIS — ` +
        `redder = more NO₂ (industry/traffic); satellite swath gaps and cloud can leave stripes/blanks`);
    } catch {
      setStatus("no2", "error");
    }
  }, [enabled.no2, no2Date, mapReady, setStatus]);

  // ── sulfur dioxide column (RAW; open_questions.md 2026-07-27 "NOT
  // PREVIOUSLY FILED" C.1 — NASA GIBS OMPS-NOAA20 planetary-boundary-layer
  // SO2 via the shared gibs.ts factory, the same DATED-daily pattern as
  // NO2/aerosol above). Access + non-blank field verified live 2026-08-01
  // (six z=2 tiles sampled globally, distinct byte sizes/hashes — a real
  // field, not a placeholder). PBL (nearest-surface of GIBS's three SO2
  // altitude bands: Lower/Middle/PBL) is the band most relevant to the
  // filed cross-ties: volcanic degassing (vs. USGS volcano alert levels,
  // still unbuilt) and industrial/smelter/refinery plumes (vs. powerplants
  // + coal_mine_features). As-is display only — no predictive claim; both
  // cross-ties remain open gate-2 hypotheses. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.so2) {
      try {
        if (map.getLayer("gibs-so2")) map.removeLayer("gibs-so2");
        if (map.getSource("gibs-so2")) map.removeSource("gibs-so2");
      } catch {}
      setStatus("so2", "off");
      return;
    }
    try {
      if (map.getLayer("gibs-so2")) map.removeLayer("gibs-so2");
      if (map.getSource("gibs-so2")) map.removeSource("gibs-so2");
      const url = gibsTileUrl(
        { layer: "OMPS_NOAA20_SO2_Planetary_Boundary_Layer", tileMatrixSet: "GoogleMapsCompatible_Level6", ext: "png" },
        so2Date,
      );
      map.addSource("gibs-so2", {
        type: "raster", tiles: [url], tileSize: 256, maxzoom: 6,
        attribution: "Sulfur dioxide column (planetary boundary layer) · Suomi NPP/NOAA-20 OMPS · NASA GIBS/ESDIS (public domain)",
      } as any);
      const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
      map.addLayer({
        id: "gibs-so2", type: "raster", source: "gibs-so2",
        paint: { "raster-opacity": opacityOf("so2") / 100 },
      } as any, firstMarker?.id);
      setStatus("so2", "active", undefined,
        `SO₂ column (planetary boundary layer) for ${so2Date} (UTC) · OMPS-NOAA20 via NASA GIBS/ESDIS — ` +
        `purpler = more SO₂ (volcanic degassing, smelters/refineries); satellite swath gaps and cloud can leave stripes/blanks`);
    } catch {
      setStatus("so2", "error");
    }
  }, [enabled.so2, so2Date, mapReady, setStatus]);

  // ── flood / water extent (RAW; worldview_globe.md Phase G2f — NASA GIBS
  // MODIS Terra+Aqua 3-day combined flood composite via the shared gibs.ts
  // factory. Daily, PNG at GoogleMapsCompatible_Level9; access + non-blank
  // field verified live 2026-07-09 across multiple continents. The field
  // shows ALL standing water — normal rivers/lakes/reservoirs as well as
  // flood anomalies — the honest reading of a water-extent composite, not
  // a defect; distinct from the "floodzones" layer (FEMA's static regulatory
  // hazard-zone designation) — this is observed current water, not risk. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.floods) {
      try {
        if (map.getLayer("gibs-floods")) map.removeLayer("gibs-floods");
        if (map.getSource("gibs-floods")) map.removeSource("gibs-floods");
      } catch {}
      setStatus("floods", "off");
      return;
    }
    try {
      if (map.getLayer("gibs-floods")) map.removeLayer("gibs-floods");
      if (map.getSource("gibs-floods")) map.removeSource("gibs-floods");
      const url = gibsTileUrl(
        { layer: "MODIS_Combined_Flood_3-Day", tileMatrixSet: "GoogleMapsCompatible_Level9", ext: "png" },
        floodsDate,
      );
      map.addSource("gibs-floods", {
        type: "raster", tiles: [url], tileSize: 256, maxzoom: 9,
        attribution: "Flood/water extent (3-day) · MODIS Terra+Aqua · NASA GIBS/ESDIS (public domain)",
      } as any);
      const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
      map.addLayer({
        id: "gibs-floods", type: "raster", source: "gibs-floods",
        paint: { "raster-opacity": opacityOf("floods") / 100 },
      } as any, firstMarker?.id);
      setStatus("floods", "active", undefined,
        `MODIS 3-day flood/water extent for ${floodsDate} (UTC) · NASA GIBS/ESDIS — ` +
        `shows standing water incl. normal rivers/lakes, not only flood anomalies; cloud cover can leave gaps`);
    } catch {
      setStatus("floods", "error");
    }
  }, [enabled.floods, floodsDate, mapReady, setStatus]);

  // ── fire/hotspot brightness temperature (RAW; worldview_globe.md Phase
  // G2b — NASA GIBS GOES-East ABI via the shared gibs.ts factory. Access +
  // non-blank field verified live 2026-07-10 (z=0 tile 99% non-transparent —
  // a continuous full-disk brightness field, not just discrete hotspots).
  // Genuinely different cadence class from every G2 layer above (~10-min,
  // irregular scan gaps, `GoogleMapsCompatible_Level7` max native zoom) —
  // no day scrubber; always requests GIBS's "default" (freshest scan) and
  // re-fetches every REFRESH_MS to pick up the next scan, since the server
  // marks every response no-store (verified: never safe to trust a stale
  // cached tile). COMPLEMENTS, does not replace, the existing NASA FIRMS
  // point-detection `fires` layer above: FIRMS gives discrete confirmed-fire
  // detections (~3h latency), this gives a continuous heat-intensity field
  // at ~10-min cadence — the fires×facilities cross-tie hypothesis already
  // filed against FIRMS (#388) is unchanged; this is a complementary visual,
  // not a new signal path. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.firetemp) {
      try {
        if (map.getLayer("gibs-firetemp")) map.removeLayer("gibs-firetemp");
        if (map.getSource("gibs-firetemp")) map.removeSource("gibs-firetemp");
      } catch {}
      setStatus("firetemp", "off");
      return;
    }
    const FIRETEMP_SPEC = { layer: "GOES-East_ABI_FireTemp", tileMatrixSet: "GoogleMapsCompatible_Level7", ext: "png" as const };
    const REFRESH_MS = 5 * 60 * 1000; // ~10-min product cadence; poll at 2x rate
    let cancelled = false;
    const paint = () => {
      if (cancelled) return;
      try {
        if (map.getLayer("gibs-firetemp")) map.removeLayer("gibs-firetemp");
        if (map.getSource("gibs-firetemp")) map.removeSource("gibs-firetemp");
        const url = gibsTileUrl(FIRETEMP_SPEC, "default");
        map.addSource("gibs-firetemp", {
          type: "raster", tiles: [url], tileSize: 256, maxzoom: 7,
          attribution: "Fire/hotspot brightness temperature · GOES-East ABI · NASA GIBS/ESDIS (public domain)",
        } as any);
        const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
        map.addLayer({
          id: "gibs-firetemp", type: "raster", source: "gibs-firetemp",
          paint: { "raster-opacity": opacityOf("firetemp") / 100 },
        } as any, firstMarker?.id);
        setStatus("firetemp", "active", undefined,
          `brightness temperature, most recent GOES-East scan · NASA GIBS/ESDIS — brighter/hotter pixels ` +
          `indicate fire/thermal anomalies; coverage is GOES-East's fixed Americas+Atlantic scan domain, ` +
          `not global (blank tiles outside it are the honest domain edge, not an error)`);
      } catch {
        if (!cancelled) setStatus("firetemp", "error");
      }
    };
    const refreshScanTime = () => {
      gibsLatestScanTime(FIRETEMP_SPEC).then((t) => { if (!cancelled) setFiretempScanTime(t); });
    };
    paint();
    refreshScanTime();
    const timer = setInterval(() => { paint(); refreshScanTime(); }, REFRESH_MS);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [enabled.firetemp, mapReady, setStatus]);

  // ── biomass (RAW; worldview_globe.md Phase G2h — NASA GIBS GEDI L4B
  // aboveground biomass density via the shared gibs.ts factory). Genuinely
  // STATIC unlike every G2 layer above: GEDI L4B is a single mission-life
  // mean composite (2019-04 through 2023-03), not a daily/8-day product, so
  // there is no scrubber and no refresh interval — it mounts once and never
  // changes. Requests GIBS's own "default" token rather than hardcoding the
  // 2019-04-18 date the current identifier advertises, so this survives a
  // future GIBS-side rollover to a newer mission-life composite without a
  // code change (same "default" pattern as firetemp above). Access + real
  // (non-fabricated) field verified live this session: Amazon basin tile
  // 95% non-transparent with plausible biomass-density coloring, Pacific-
  // NW forest 99% non-transparent, open ocean ~0.04% non-transparent
  // (legitimately blank — GEDI is a land vegetation-structure product). ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.biomass) {
      try {
        if (map.getLayer("gibs-biomass")) map.removeLayer("gibs-biomass");
        if (map.getSource("gibs-biomass")) map.removeSource("gibs-biomass");
      } catch {}
      setStatus("biomass", "off");
      return;
    }
    try {
      if (map.getLayer("gibs-biomass")) map.removeLayer("gibs-biomass");
      if (map.getSource("gibs-biomass")) map.removeSource("gibs-biomass");
      const url = gibsTileUrl(
        { layer: "GEDI_ISS_L4B_Aboveground_Biomass_Density_Mean_201904-202303", tileMatrixSet: "GoogleMapsCompatible_Level7", ext: "png" },
        "default",
      );
      map.addSource("gibs-biomass", {
        type: "raster", tiles: [url], tileSize: 256, maxzoom: 7,
        attribution: "Aboveground biomass density (GEDI L4B, 2019-04 to 2023-03 mean) · NASA GIBS/ESDIS (public domain)",
      } as any);
      const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
      map.addLayer({
        id: "gibs-biomass", type: "raster", source: "gibs-biomass",
        paint: { "raster-opacity": opacityOf("biomass") / 100 },
      } as any, firstMarker?.id);
      setStatus("biomass", "active", undefined,
        "aboveground biomass density · GEDI L4B mission-life mean (2019-04 to 2023-03), static — " +
        "NASA GIBS/ESDIS — denser/greener shading = more standing forest carbon; GEDI is spaceborne " +
        "LiDAR limited to roughly ±51.6° latitude and land vegetation only, so poles, ocean, and " +
        "non-forested areas are legitimately blank, not a gap");
    } catch {
      setStatus("biomass", "error");
    }
  }, [enabled.biomass, mapReady, setStatus]);

  // ── day/night terminator (RAW; EARTH TWIN O6-7 tier 1 — COMPUTED
  // EPHEMERIS, no feed: Meeus low-precision series, display-grade accuracy
  // stated on the layer; shade recomputes every minute). SPRINT W1
  // (human-directed 2026-07-17): the cartoon ☀️/🌗 emoji DOM markers are
  // REMOVED — the real Sun/Moon/planets now render in the always-on
  // celestial sky (next effect), at true apparent size/position from real
  // ephemeris. The terminator shade stays: it is the on-map "night side
  // right now" readout. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.daynight) {
      setStatus("daynight", "off");
      return;
    }
    let timer: number | undefined;
    const update = () => {
      try {
        // B3: the terminator derives its instant from the ONE simulation
        // clock (simNow() === Date.now() bit-exactly at 1× realtime)
        const feat = nightPolygon(simNow());
        const src: any = map.getSource("daynight");
        if (src) src.setData(feat as any);
        else {
          map.addSource("daynight", { type: "geojson", data: feat as any });
          const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
          map.addLayer({
            id: "daynight-shade", type: "fill", source: "daynight",
            paint: { "fill-color": "#020617", "fill-opacity": 0.38 },
          } as any, firstMarker?.id);
        }
        setStatus("daynight", "active", undefined,
          // DISCOVERABILITY (2026-08-13 report, REPAIRED 2026-08-14/28): this
          // shade is the MAP's night side. Naming the other switch here
          // (the original 2026-08-13 fix) did not work — the SAME report
          // came back the next day, because a sentence telling you where a
          // control lives is not the control. The row now carries the
          // body-lighting switch itself whenever the camera is at a body
          // (see the BODY control above), so this text no longer sends
          // anyone hunting through panels.
          "computed ephemeris (display-grade) — shaded side is night NOW · shades THIS MAP; " +
          "fly to the Moon or a planet and this row also carries that body's day/night · " +
          "the Sun/Moon/planets in the sky above the horizon render always (astronomy-engine)");
      } catch { /* style mid-swap — next tick retries */ }
    };
    // B3: recompute cadence follows the sim clock — 60 s at real time (the
    // pre-B3 cadence, ~0.25°/min of sun motion), 1 s while warped (at 1
    // day/s the terminator sweeps the globe once per second; 1 Hz is an
    // honest sampling of that, not an animation promise).
    const arm = () => {
      if (timer !== undefined) window.clearInterval(timer);
      timer = window.setInterval(update, getSimClock().rate > 1 ? 1_000 : 60_000);
    };
    const offSim = subscribeSimClock(() => { update(); arm(); });
    update();
    arm();
    return () => {
      window.clearInterval(timer);
      offSim();
      try {
        if (map.getLayer("daynight-shade")) map.removeLayer("daynight-shade");
        if (map.getSource("daynight")) map.removeSource("daynight");
      } catch {}
    };
  }, [enabled.daynight, mapReady, setStatus]);

  // ── ALWAYS-ON celestial sky (SPRINT W1, human-directed 2026-07-17:
  // "real scale sun moon and planets just always on that look real").
  // client/src/lib/celestial/celestialSky.ts — real astronomy-engine
  // ephemeris, true apparent angular sizes (0.35° render floor for planets,
  // stated in the lib), real moon phase + earthshine, sun flare that grows
  // as the look direction approaches the sun. Observer = map center; the
  // sky aligns to the map camera each frame (bearing/pitch/fov), so bodies
  // appear when the camera tilts toward the horizon they're above. Bundle
  // note: dynamic import keeps astronomy-engine in its own chunk. GL
  // failure latches inside the lib and the page continues. ──
  useEffect(() => {
    const map = mapRef.current;
    const container = mapContainer.current;
    if (!map || !mapReady || !container) return;
    // CONTEXT LIFECYCLE, not feature removal (2026-07-31 crash-report review).
    // The sky previously held a second full-screen WebGL context for the WHOLE
    // session, yet it is geometrically invisible until the camera pitches near
    // the horizon (lookEl = pitch − 90; with the default ~37° fov nothing above
    // the horizon enters the frame until pitch ≈ 72°). The human's crash
    // diagnostics (Intel Iris Xe, Chrome D3D11) show GPU-process context losses
    // with HEALTHY frame times and heap — driver-level instability, where every
    // standing GL context is surface area. Loss #3 in that report died 3.8s
    // after load, TOP-DOWN, with this context alive and contributing nothing.
    // So: mount when the sky could become visible (pitch ≥ 55°, well under the
    // ~72° visibility edge), dispose after 4s below 45° (hysteresis). The
    // 2026-07-17 "always on" directive is preserved — the sky is there every
    // time it can be SEEN; what no longer exists is an invisible context.
    // Safe mode (a prior boot died young) never mounts it at all.
    let disposed = false;
    let handle: any = null;
    let mounting = false;
    let downTimer: number | null = null;
    // 55 -> 62 (2026-08-01, crash-report loss #6 + pipeline trace): the plane
    // click eases pitch to EXACTLY 55, so a 55 threshold summoned this context
    // — a full-screen antialiased WebGL2 allocation plus four shader compiles —
    // at the same instant as the track fetch, curtain geometry build and GL
    // upload. On the reporting machine (Intel Iris Xe) that click died with a
    // 953ms final frame and the GPU process gone. Sky visibility genuinely
    // begins at pitch ≈ 72 (top of frame reaches the horizon at the default
    // fov), so 62 still pre-warms 10° early — it just no longer fires on the
    // click gesture. Mount also DEFERS to map idle, never mid-ease.
    const SKY_PITCH_ON = 62;
    const SKY_PITCH_OFF = 45;
    const mount = async () => {
      if (disposed || handle || mounting) return;
      mounting = true;
      const { mountCelestialSky } = await import("@/lib/celestial/celestialSky");
      mounting = false;
      if (disposed || handle) return;
      bmark("sky-mount", { pitch: Math.round(map.getPitch()) });
      handle = mountCelestialSky(container, {
        // repair 2026-08-06 (GL-loss case file): a driver reset used to
        // leave the sky a dead blank canvas for the session. Dispose the
        // dead instance immediately, then let the pitch lifecycle remount
        // a FRESH context after a 5s cool-down — bounded per loss (no tight
        // recreate loop on a mid-reset-episode driver; round-15 lesson).
        onContextLost: () => {
          bmark("sky-context-lost");
          unmount();
          window.setTimeout(() => { try { check(); } catch {} }, 5000);
        },
        getView: () => {
          const c = map.getCenter();
          // maplibre stores the vertical fov on the transform; normalize
          // radians vs degrees defensively (API differs across versions)
          const rawFov = (map as any).transform?.fov ?? 36.87;
          return {
            // B3: sky positions + moon phase follow the ONE simulation
            // clock (identical to Date.now() at 1× realtime); the sky's
            // own rAF loop re-reads this every frame, so time warp flows
            // through with no extra wiring
            timeMs: simNow(),
            observerLatDeg: c.lat,
            observerLonDeg: c.lng,
            lookAzDeg: map.getBearing(),
            lookElDeg: map.getPitch() - 90, // pitch 0 = straight down
            fovDeg: rawFov > 3.2 ? rawFov : (rawFov * 180) / Math.PI,
          };
        },
      });
      celestialRef.current = handle;
      (window as any).__vtCelestial = handle; // harness seam (prod-inert, like __vtMap)
      setCelestialReady(true);
    };
    const unmount = () => {
      if (!handle) return;
      bmark("sky-unmount");
      try { handle.dispose(); } catch { /* context may already be gone */ }
      handle = null;
      celestialRef.current = null;
      setCelestialReady(false);
      try { delete (window as any).__vtCelestial; } catch {}
    };
    const check = () => {
      if (disposed || BOOT_SAFE) return;
      const p = map.getPitch();
      if (p >= SKY_PITCH_ON) {
        if (downTimer != null) { window.clearTimeout(downTimer); downTimer = null; }
        // never create a GL context while the camera is animating — that is
        // exactly when the curtain/tiles are already bursting the GPU
        if (!handle && (map as any).isMoving?.()) { map.once("idle", check); return; }
        void mount();
      } else if (p < SKY_PITCH_OFF && handle && downTimer == null) {
        downTimer = window.setTimeout(() => { downTimer = null; unmount(); }, 4000);
      }
    };
    if (BOOT_SAFE) bmark("sky-skipped-safe-mode");
    map.on("pitch", check);
    map.on("pitchend", check);
    check();
    return () => {
      disposed = true;
      try { map.off("pitch", check); map.off("pitchend", check); } catch {}
      if (downTimer != null) window.clearTimeout(downTimer);
      unmount();
    };
  }, [mapReady]);

  // ── celestial paths toggle (SPRINT W1: "you could turn on the path of
  // everything") — ecliptic + Moon/planet sky tracks on the same sky
  // projection, real ephemeris, default OFF. Pure GPU-line render inside
  // the sky canvas; zero cost while off. ──
  useEffect(() => {
    const h = celestialRef.current;
    if (!celestialReady || !h) { if (!enabled.celestial_paths) setStatus("celestial_paths", "off"); return; }
    h.setPathsVisible(!!enabled.celestial_paths);
    if (enabled.celestial_paths) {
      setStatus("celestial_paths", "active", undefined,
        "ecliptic + Moon/planet sky tracks — real ephemeris (astronomy-engine), frozen sidereal frame; segments below the horizon fade out");
    } else {
      setStatus("celestial_paths", "off");
    }
  }, [enabled.celestial_paths, celestialReady, setStatus]);

  // ── satellites (RAW; ORBITAL program O2 — live GP elements client-fetched
  // from CelesTrak, SGP4 propagated off-thread in a Web Worker, drawn as
  // GPU-instanced points on the globe with LEO/MEO/GEO altitude shells. HEAVY
  // + off by default → zero-cost-when-off: the worker + layer only exist while
  // the toggle is on. REAL positions only — since the SDP4 port (O6-5) the
// deep-space population (GEO comms,
  // MEO nav) need SDP4 the near-earth kernel lacks, so they are skipped and
  // COUNTED in the status note, never faked. __vtOrbitalGpFixture is a
  // prod-inert test seam so the render path is verifiable offline. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;

    const teardown = () => {
      try { satWorkerRef.current?.postMessage({ type: "stop" }); } catch {}
      try { satWorkerRef.current?.terminate(); } catch {}
      satWorkerRef.current = null;
      try {
        const layer = satLayerRef.current;
        if (layer && map.getLayer(layer.id)) map.removeLayer(layer.id);
      } catch {}
      satLayerRef.current = null;
      orbitalGpRef.current = null;
      satFollowRef.current = null;
      try {
        const model = satModelLayerRef.current;
        if (model && map.getLayer(model.id)) map.removeLayer(model.id);
      } catch {}
      satModelLayerRef.current = null;
      try {
        const arcs = satArcLayerRef.current;
        if (arcs && map.getLayer(arcs.id)) map.removeLayer(arcs.id);
      } catch {}
      satArcLayerRef.current = null;
      // intentional removals — the context-restore re-add must not resurrect
      for (const id of ["orbital_sats", "orbital_sat_model", "orbital_arcs"]) {
        customLayerRegistryRef.current.delete(id);
      }
      stopSatFocusRef.current = null;
      // O6-3: masks are index-aligned to THIS gp load — never survive it
      satGroupMaskRef.current = null;
      satGroupInfoRef.current = null;
      satRawPosRef.current = null;
      satRepushRef.current = null;
      setSatGroup(null);
      setSatGroupOrbits(false);
      setSatGroupCount(null);
      try {
        // legacy ground-point ring (pre-O6-ring-fix sessions) — clean up if present
        if (map.getLayer("sat-focus-ring")) map.removeLayer("sat-focus-ring");
        if (map.getSource("sat-focus")) map.removeSource("sat-focus");
        if (map.getLayer("sat-nadir-pt")) map.removeLayer("sat-nadir-pt");
        if (map.getSource("sat-nadir")) map.removeSource("sat-nadir");
      } catch {}
      setSatFollowing(false);
    };

    // ── ORBITAL O5 slice 1: FOLLOW — each worker tick re-centers on the
    // followed object's fresh SGP4 position and moves the focus ring.
    // Camera eases 800ms (under the 1s tick) so tracking reads smooth;
    // easing is skipped while the map is already moving (a user gesture or
    // a running ease — dragstart below is the explicit hand-back). ──
    const followTick = () => {
      const f = satFollowRef.current;
      if (!f) return;
      const t = followTarget(satLayerRef.current?.getPositions() ?? null, f.index);
      // O5-2b + O6 ring fix: the 3D form AND the focus ring both ride the
      // anchor (rendered at true altitude — no more ground-point parallax);
      // null sentinel tick = both hidden, never a guessed placement.
      satModelLayerRef.current?.setAnchor(
        t ? { mercX: t.mercX, mercY: t.mercY, altMeters: t.altKm * 1000 } : null);
      // O6 tools: the GROUND-SPOT marker — the exact point the object is
      // passing over right now (its nadir; a real geodetic fact).
      try {
        const nsrc: any = map.getSource("sat-nadir");
        if (showNadirRef.current && t) {
          const fc = { type: "FeatureCollection", features: [{ type: "Feature", geometry: { type: "Point", coordinates: [t.lonDeg, t.latDeg] }, properties: {} }] };
          if (nsrc) nsrc.setData(fc);
          else {
            map.addSource("sat-nadir", { type: "geojson", data: fc as any });
            map.addLayer({
              id: "sat-nadir-pt", type: "circle", source: "sat-nadir",
              paint: {
                "circle-radius": 5, "circle-color": "#ffd166",
                "circle-stroke-width": 2, "circle-stroke-color": "#0b1220",
                "circle-pitch-alignment": "map",
              },
            });
          }
        } else if (nsrc) {
          nsrc.setData({ type: "FeatureCollection", features: [] });
        }
      } catch { /* marker is chrome */ }
      if (!t) return; // sentinel this tick — ring cleared, camera stays put
      // O6-1: camera tracks only while locked — after a drag the focus
      // persists (arc + moving model) from anywhere on the globe.
      if (!f.lockMode) {
        // lock just released → hand the camera back to normal ground use
        try { (map as any).setCenterClampedToGround?.(true); (map as any).setCenterElevation?.(0); } catch {}
        return;
      }
      // camera motion lives in smoothFollowFrame below (per-frame) — this
      // tick keeps ring/nadir/status honest at physics rate.
    };
    // ── SMOOTH FOLLOW (human 2026-07-19, demo sat-inspect-fix.html: "the
    // way the mechanics work for sat lock … the one on the site does not
    // move smoothly"): the ONE followed craft gets one extra SGP4
    // propagation per FRAME (same kernel as sampleOrbitArc; single object =
    // cheap) and camera + model anchor ride it via jumpTo — continuous
    // 60fps motion. The old per-tick 800ms easeTo raced the 1Hz worker and
    // was skipped whenever the map moved → hop-pause-hop. MAP-NATIVE CRAFT
    // ORBIT (round 10) is unchanged: center IS the craft at its real
    // altitude, so rotate/tilt/zoom still orbit the moving craft natively.
    let smoothRaf: number | null = null;
    const smoothFollowFrame = () => {
      smoothRaf = requestAnimationFrame(smoothFollowFrame);
      const f = satFollowRef.current;
      if (!f || document.hidden) return;
      const g = orbitalGpRef.current?.[f.index];
      if (!g) return;
      const p = propagate(g, simNow());
      if (!p) return; // no honest position this frame — never guess
      const m = lonLatToMercator(p.lonDeg, p.latDeg);
      // model + focus ring ride the frame-fresh anchor (worker tick backstops)
      satModelLayerRef.current?.setAnchor({ mercX: m.x, mercY: m.y, altMeters: p.altKm * 1000 });
      // GROUND SPOT rides the same frame-fresh fix (human 2026-07-20: "the
      // ground point is laggy still") — one tiny single-point setData per
      // frame; the tick's version stays as the create/teardown backstop.
      if (showNadirRef.current) {
        try {
          (map.getSource("sat-nadir") as any)?.setData({
            type: "FeatureCollection",
            features: [{ type: "Feature", geometry: { type: "Point", coordinates: [p.lonDeg, p.latDeg] }, properties: {} }],
          });
        } catch {}
      }
      if (!f.lockMode) return;              // camera handed back — the model still glides
      try {
        const ap = camApproachRef.current;
        // no approach: let user wheel/± zoom eases finish (a jumpTo would
        // abort them mid-flight); the chase resumes next frame. During an
        // APPROACH the jump IS the animation — nothing to yield to.
        if (!ap && map.isZooming()) return;
        // ELEVATION RIDES IN THE jumpTo OPTIONS (probe-caught 2026-07-21 on
        // the aircraft follow, same bug latent here): with terrain enabled,
        // maplibre's jumpTo re-clamps center elevation to the GROUND first
        // and only then applies options.elevation — a separate
        // setCenterElevation call is wiped by the next jumpTo.
        const camElev = f.lockMode === "sat" ? p.altKm * 1000 : 0;
        if (f.lockMode === "sat") {
          (map as any).setCenterClampedToGround?.(false);
        } else {
          (map as any).setCenterClampedToGround?.(true);
        }
        if (ap) {
          // guided approach: zoom/pitch ease per frame AROUND the live craft
          const e = Math.min(1, (performance.now() - ap.t0) / ap.dur);
          const k = e < 0.5 ? 4 * e * e * e : 1 - Math.pow(-2 * e + 2, 3) / 2;
          map.jumpTo({
            center: [p.lonDeg, p.latDeg],
            zoom: ap.z0 + (ap.z1 - ap.z0) * k,
            pitch: ap.p0 + (ap.p1 - ap.p0) * k,
            elevation: camElev,
          } as any);
          if (e >= 1) camApproachRef.current = null;
        } else {
          map.jumpTo({ center: [p.lonDeg, p.latDeg], elevation: camElev } as any);
        }
      } catch {}
    };
    smoothRaf = requestAnimationFrame(smoothFollowFrame);
    const stopFollow = () => {
      if (!satFollowRef.current) return;
      // ticks stop with the follow — restore the ground-clamped camera NOW
      try { (map as any).setCenterClampedToGround?.(true); (map as any).setCenterElevation?.(0); } catch {}
      satFollowRef.current = null;
      camApproachRef.current = null; // any guided approach dies with the follow
      satRepushRef.current?.(); // FOLLOW SOLO ends — the whole sky returns this frame
      satModelLayerRef.current?.setAnchor(null); // model + ring vanish with the follow
      satArcLayerRef.current?.setArcs(null); // the one-object orbit arc goes with it
      setSatFollowing(false); // tools cluster goes with the focus
      setSatLockMode(null);
      try { (map.getSource("sat-nadir") as any)?.setData({ type: "FeatureCollection", features: [] }); } catch {}
    };
    // O6-1: the card's X (and layer teardown) end the focus completely
    stopSatFocusRef.current = stopFollow;
    // user drag = the user takes the CAMERA back; the focus itself persists
    // ("you can move away from the sat … until you press the X")
    const releaseCamera = () => {
      const f = satFollowRef.current;
      // 'sat' lock survives drags by design ("stay centered … until
      // unpressed"); only the ground lock hands the camera back on drag.
      if (f && f.lockMode === "ground") { f.lockMode = null; setSatLockMode(null); }
    };
    map.on("dragstart", releaseCamera);
    // D3 FIX (filed v1.0.370, instrumented 2026-07-18): MapLibre's
    // dragstart intermittently never fires for a real canvas drag — 2/24
    // drags in instrumentation produced pointerdown with ZERO map gesture
    // events, leaving the ground lock stuck fighting the user (the
    // reported "doesn't work to follow" feel). Detect the pan gesture at
    // the DOM level — primary-button press + >4px movement with the
    // button still held — independent of the handler pipeline. Click
    // semantics preserved (no movement = no release); rotate (right/
    // ctrl-drag) keeps the lock as before.
    const d3Canvas = map.getCanvas();
    let d3Down: { x: number; y: number } | null = null;
    const d3PointerDown = (e: PointerEvent) => {
      // ANY pointer press on the map cancels a guided approach — the user's
      // hands own zoom/pitch from that instant (the chase itself continues)
      camApproachRef.current = null;
      if (e.button === 0 && !e.ctrlKey) d3Down = { x: e.clientX, y: e.clientY };
    };
    const d3PointerMove = (e: PointerEvent) => {
      if (!d3Down) return;
      if (!(e.buttons & 1)) { d3Down = null; return; } // button no longer held
      if (Math.hypot(e.clientX - d3Down.x, e.clientY - d3Down.y) > 4) {
        d3Down = null;
        releaseCamera();
      }
    };
    const d3PointerUp = () => { d3Down = null; };
    // wheel = the user takes zoom back mid-approach (passive: never blocks
    // the map's own wheel zoom — we only stop DRIVING zoom against it)
    const apCancelWheel = () => { camApproachRef.current = null; };
    d3Canvas.addEventListener("wheel", apCancelWheel, { passive: true });
    d3Canvas.addEventListener("pointerdown", d3PointerDown);
    d3Canvas.addEventListener("pointermove", d3PointerMove);
    d3Canvas.addEventListener("pointerup", d3PointerUp);
    const d3Detach = () => {
      d3Canvas.removeEventListener("wheel", apCancelWheel);
      d3Canvas.removeEventListener("pointerdown", d3PointerDown);
      d3Canvas.removeEventListener("pointermove", d3PointerMove);
      d3Canvas.removeEventListener("pointerup", d3PointerUp);
    };

    if (!enabled["orbital_sats"]) {
      teardown();
      setStatus("orbital_sats", "off");
      // LEAK FIX (stability audit 2026-07-20): the smooth-follow rAF, the
      // dragstart release, and the D3 pointer/wheel listeners are installed
      // ABOVE this gate — the old bare return leaked one perpetual rAF loop
      // + listener set per disabled-path run, and sats-off is the DEFAULT
      // (every /data mount leaked one). Clean them in THIS run — a returned
      // cleanup would only fire on the next dep change, too late.
      if (smoothRaf != null) { cancelAnimationFrame(smoothRaf); smoothRaf = null; }
      try { map.off("dragstart", releaseCamera); } catch {}
      d3Detach();
      return;
    }

    setStatus("orbital_sats", "loading", undefined, "fetching orbital elements (CelesTrak)…");

    // ── EARTH TWIN A1 (E0-2): camera-altitude LOD envelope. The satellite
    // population exists at globe/regional zooms and fades out approaching the
    // street (the registry's lod block says where); while fully hidden the
    // worker is STOPPED (zero propagation + zero draw cost) and the panel
    // says so — LOD is reversible by zoom and never a silent drop. ──
    let lodPaused = false;
    let lodLastOpacity = -1; // sentinel: first applyLod() always applies
    let lastCounts = { shown: 0, skipped: 0 };
    // ── B3 SIM CLOCK → SATELLITE PROPAGATION EPOCH (celestial v2 §3: "Time
    // rate drives EVERYTHING … satellite propagation epoch"). ONE function
    // asserts the worker's drive state from (LOD, sim clock):
    //   · LOD-hidden        → stop (exactly the pre-B3 pause).
    //   · realtime (1×, no offset) → the worker's own self-driven 1 Hz loop
    //     at Date.now() — the EXACT pre-B3 message sequence; regression-
    //     pinned by isRealtime()'s bit-exact identity.
    //   · warped/offset/paused → main thread drives explicit ticks at the
    //     SIMULATED now (real SGP4/SDP4 at the simulated instant — samples,
    //     never interpolation fiction): 4 Hz real cadence at rates > 1×
    //     (~15 sim-s steps at 60×), 1 Hz at 1×-with-offset, a single frozen
    //     tick when paused. The layer's glide runs at the sim rate between
    //     ticks under the same 2.5 sim-second honesty cap.
    const SAT_WARP_TICK_HZ = 4;
    let satWarpTimer: number | null = null;
    const stopSatWarpTimer = () => {
      if (satWarpTimer != null) { window.clearInterval(satWarpTimer); satWarpTimer = null; }
    };
    const applySatDrive = () => {
      const worker = satWorkerRef.current;
      if (!worker) return;
      const st = getSimClock();
      satLayerRef.current?.setTimeScale(st.rate); // 1 at realtime = identity
      stopSatWarpTimer();
      if (lodPaused) { worker.postMessage({ type: "stop" }); return; }
      if (isRealtime(st)) {
        worker.postMessage({ type: "start", hz: 1 }); // today's exact drive
        return;
      }
      worker.postMessage({ type: "stop" });
      worker.postMessage({ type: "tick", timeMs: simNow() }); // immediate
      if (st.rate > 0) {
        const hz = st.rate > 1 ? SAT_WARP_TICK_HZ : 1;
        satWarpTimer = window.setInterval(
          () => satWorkerRef.current?.postMessage({ type: "tick", timeMs: simNow() }),
          Math.round(1000 / hz),
        );
      }
    };
    // O8: the last tick's full meta, so a filter change can re-push the
    // retained raw buffer with honest counts without waiting for a tick.
    let lastMeta: { shown: number; deepSpaceSkipped: number; invalidSkipped: number } | null = null;
    // O6-2: per-index class forms (null until SATCAT lands); minis appear
    // in the close-zoom band without a click — catalogued classes only.
    let miniForms: (FormKind | null)[] | null = null;
    let miniCount = 0;
    const updateMinis = () => {
      const modelLayer = satModelLayerRef.current;
      const layer = satLayerRef.current;
      if (!modelLayer || !layer) return;
      const camKm = cameraAltitudeKmFromMap(map);
      const inBand = camKm != null && camKm <= MINI_MAX_CAM_KM && layer.getGlobalOpacity() > 0 && !!miniForms;
      if (!inBand) {
        if (miniCount) { miniCount = 0; modelLayer.setMinis(null); }
        return;
      }
      try {
        const b = map.getBounds();
        const sw = lonLatToMercator(b.getWest(), Math.max(-85, b.getSouth()));
        const ne = lonLatToMercator(b.getEast(), Math.min(85, b.getNorth()));
        const ctr = map.getCenter();
        const c = lonLatToMercator(ctr.lng, Math.max(-85, Math.min(85, ctr.lat)));
        // co-location thinning at ~34px (a mini's own size); the FOCUSED
        // object's spot is owned by the big model (docked craft bug)
        const followT = satFollowRef.current
          ? followTarget(layer.getPositions(), satFollowRef.current.index)
          : null;
        const minis = selectMiniSats(
          layer.getPositions(), miniForms,
          { minX: sw.x, maxX: ne.x, minY: ne.y, maxY: sw.y, cx: c.x, cy: c.y },
          undefined, satFollowRef.current?.index ?? -1,
          pixelToleranceToMercUnits(34, map.getZoom() ?? 0),
          followT ? { x: followT.mercX, y: followT.mercY } : null,
        );
        miniCount = minis.length;
        modelLayer.setMinis(minis);
      } catch { /* minis are chrome — never break the tick */ }
    };
    const publishOrbitalStatus = () => {
      if (lodPaused) {
        const minKm = orbitalLodRef.current?.camMinKm ?? ORBITAL_LOD_FALLBACK.camMinKm;
        setStatus("orbital_sats", "active", lastCounts.shown,
          `hidden at this zoom (LOD) — returns above ~${fmtKm(minKm)} camera altitude; propagation paused, nothing lost`);
      } else {
        const grp = satGroupInfoRef.current;
        setStatus("orbital_sats", "active", grp ? grp.count : lastCounts.shown,
          grp
            ? `filtered to ${grp.label} — ${grp.count.toLocaleString()} of ${lastCounts.shown.toLocaleString()} live shown (clear the chip to see the whole sky)`
            : `${lastCounts.shown.toLocaleString()} live (near-earth SGP4 + deep-space SDP4)${lastCounts.skipped ? ` · ${lastCounts.skipped.toLocaleString()} not rendered (incomplete/decayed elements)` : ""}${orbitalStaleNoteRef.current ? ` · ${orbitalStaleNoteRef.current}` : ""}`);
      }
    };
    // O8 (live report 2026-07-18): re-derive the layer's display buffer from
    // the retained RAW tick + the CURRENT group mask, immediately. Called by
    // applySatGroup so activating/clearing a chip takes effect this frame —
    // critically, clearing a filter restores every slot BEFORE a follow-up
    // focusSat() reads the buffer (the search-overrides-filter path). No
    // setTickTime: positions are from the same physics tick, so the shader's
    // velocity glide anchor stays honest.
    const repushPositions = () => {
      const layer = satLayerRef.current;
      const raw = satRawPosRef.current;
      if (!layer || !raw || !lastMeta) return;
      const gmask = satGroupMaskRef.current;
      // follow solo composes AFTER the group mask (both honor the same
      // sentinel; solo wins — one craft on screen while locked)
      let buf = gmask ? applyGroupSentinel(raw, gmask) : raw;
      buf = applyFollowSolo(buf, satFollowRef.current?.index ?? null);
      layer.updatePositions(buf, lastMeta);
      publishOrbitalStatus();
    };
    satRepushRef.current = repushPositions;
    const applyLod = () => {
      const layer = satLayerRef.current;
      if (!layer) return;
      const camKm = cameraAltitudeKmFromMap(map); // null → lodOpacity fails OPEN (visible)
      const op = lodOpacity(orbitalLodRef.current ?? ORBITAL_LOD_FALLBACK, camKm);
      if (op === lodLastOpacity) return;
      lodLastOpacity = op;
      layer.setGlobalOpacity(op);
      if (op <= 0 && !lodPaused) {
        lodPaused = true;
        applySatDrive(); // pause (stop): gp stays loaded — same message as pre-B3
        stopFollow(); // an invisible object is never silently "followed"
        publishOrbitalStatus();
      } else if (op > 0 && lodPaused) {
        lodPaused = false;
        applySatDrive(); // resume: realtime → start hz 1 (pre-B3 exact); warped → sim ticks
        publishOrbitalStatus();
      }
      updateMinis(); // zooming through the band updates minis between ticks
    };
    map.on("move", applyLod);
    map.on("resize", applyLod); // rotate/resize changes camera altitude without a move event

    // Resilient fetch+init: a CelesTrak stall/blip now retries automatically with
    // backoff instead of leaving the layer dead until a manual toggle (BUG 1). The
    // timeout signal is threaded into fetchGp's fetchImpl so a hung request aborts.
    const stopLoad = runResilientLoad(
      async (signal) => {
        const fixture = (window as any).__vtOrbitalGpFixture;
        let gp: GpRecord[];
        let staleCatalogAgeMs: number | null = null;
        if (Array.isArray(fixture) && fixture.length) {
          gp = fixture as GpRecord[];
        } else if (orbitalGpCache && Date.now() - orbitalGpCache.at < ORBITAL_GP_TTL_MS) {
          gp = orbitalGpCache.gp; // reuse cached elements — toggling never re-hits CelesTrak
        } else {
          // PERSISTENT CACHE (production outage 2026-07-18: reload-refetching
          // the full ~13MB catalog tripped CelesTrak's over-fetch IP block —
          // see lib/orbital/gpCache.ts). Fresh IDB catalog = ZERO network;
          // stale = refetch, falling back to the last-good catalog with its
          // age surfaced honestly if CelesTrak is unreachable/blocking.
          const persisted = await idbGetCatalog<GpRecord[]>("gp:active");
          if (persisted && catalogPlan(Date.now(), persisted.at, ORBITAL_GP_TTL_MS) === "use-cached") {
            gp = persisted.data;
            orbitalGpCache = { at: persisted.at, gp };
          } else {
            try {
              // PERF: fetched + parsed in a one-shot worker (150-500ms
              // main-thread freeze removed); the signal still aborts.
              gp = await fetchGpOffThread("active", signal);
              if (gp.length) {
                orbitalGpCache = { at: Date.now(), gp };
                void idbSetCatalog("gp:active", gp);
              }
            } catch (e) {
              // MIRROR rung (human-approved 2026-07-18): our origin relays a
              // 6h GitHub-fetched CelesTrak mirror — covers a blocked or
              // unreachable CelesTrak even for a first-ever visitor.
              let mirrored: GpRecord[] | null = null;
              let mirroredAt = 0;
              try {
                const r = await fetch("/api/data/orbital/catalog", { signal });
                if (r.ok) {
                  mirroredAt = Date.parse(r.headers.get("x-catalog-fetched-at") || "") || Date.now();
                  const rows = parseGp(await r.json());
                  if (rows.length) mirrored = rows;
                }
              } catch { /* fall through to stale cache */ }
              if (mirrored) {
                gp = mirrored;
                orbitalGpCache = { at: mirroredAt, gp };
                void idbSetCatalog("gp:active", gp, mirroredAt);
                const ageMs = Date.now() - mirroredAt;
                if (ageMs > 30 * 60_000) staleCatalogAgeMs = ageMs; // honest age when the mirror itself is old
              } else if (persisted && persisted.data.length) {
                gp = persisted.data; // last-good fallback — real elements, aged, labeled below
                orbitalGpCache = { at: persisted.at, gp };
                staleCatalogAgeMs = Date.now() - persisted.at;
              } else {
                throw e; // nothing cached anywhere — resilient-load backoff keeps retrying
              }
            }
          }
        }
        if (signal.aborted) return;
        if (!gp.length) throw new Error("no orbital elements returned");
        if (staleCatalogAgeMs != null) orbitalStaleNoteRef.current = staleCatalogNote(staleCatalogAgeMs);
        else if (!(Array.isArray(fixture) && fixture.length)) orbitalStaleNoteRef.current = null;
        // one physical station = ONE object (human-directed 2026-07-16):
        // ISS/CSS module entries collapse to the core-module keeper BEFORE
        // the worker/ref split, so buffer indices stay aligned everywhere
        gp = collapseStationComplexes(gp);
        orbitalGpRef.current = gp; // index-aligned to the worker's buffer — picking reads this
        setGpVersion((v) => v + 1); // O6-3: SatFinder can search now
        if (satWorkerRef.current) return; // already initialized — don't double-add

        const layer = new SatLayer({ id: "orbital_sats" });
        satLayerRef.current = layer;
        map.addLayer(layer);
        customLayerRegistryRef.current.set("orbital_sats", layer); // context-restore re-add
        // O5-2b: the focused-satellite 3D form layer sits above the points
        // (draws nothing until a follow sets its anchor + form)
        const modelLayer = new SatModelLayer({ id: "orbital_sat_model" });
        satModelLayerRef.current = modelLayer;
        map.addLayer(modelLayer);
        customLayerRegistryRef.current.set("orbital_sat_model", modelLayer);
        // O6-1: the focused object's real orbit track (zero cost until set)
        const arcLayer = new ArcLayer({ id: "orbital_arcs" });
        satArcLayerRef.current = arcLayer;
        map.addLayer(arcLayer);
        customLayerRegistryRef.current.set("orbital_arcs", arcLayer);

        const worker = new Worker(
          new URL("../lib/orbital/satWorker.ts", import.meta.url),
          { type: "module" },
        );
        satWorkerRef.current = worker;
        worker.onmessage = (ev: MessageEvent<SatWorkerOutbound>) => {
          const m = ev.data;
          if (m.type === "positions") {
            // PERF (scale_program.md item (c)): worker ticks at hz=1 below —
            // tickIntervalSec=1 lets updatePositions skip the forced repaint
            // when the accumulated worst-case ground-track motion is still
            // sub-pixel at the current camera (default globe view is the
            // common case). If the tick rate here ever changes, this must
            // change with it.
            // O6-3: an active group filter hides non-members via the layer's
            // own sentinel semantics (copy — the worker buffer stays whole).
            // O8: the raw tick is retained so filter changes / search /
            // coverage can read the whole sky between ticks (satRawPosRef).
            let posBuf = new Float32Array(m.buf);
            satRawPosRef.current = posBuf;
            lastMeta = { shown: m.shown, deepSpaceSkipped: m.deepSpaceSkipped, invalidSkipped: m.invalidSkipped };
            const gmask = satGroupMaskRef.current;
            if (gmask) posBuf = applyGroupSentinel(posBuf, gmask);
            // follow solo (2026-07-20): only the locked craft renders/picks
            posBuf = applyFollowSolo(posBuf, satFollowRef.current?.index ?? null);
            // B3: at realtime the stream is the worker's own 1 Hz loop —
            // declare it so tick-repaint skipping works exactly as pre-B3;
            // under sim-clock warp the ticks are main-driven at the
            // simulated instant and every one repaints (motion is rate×
            // faster than the skip math's real-speed bound assumes).
            const simSt = getSimClock();
            satLayerRef.current?.updatePositions(posBuf, {
              shown: m.shown,
              deepSpaceSkipped: m.deepSpaceSkipped,
              invalidSkipped: m.invalidSkipped,
            }, isRealtime(simSt) ? 1 : undefined);
            // SMOOTH SKY (human: "make them move smoothly … still use the
            // data we get"): anchor the velocity glide at this tick — the
            // shader slides every sat along its REAL SGP4 velocity between
            // 1Hz exact-physics ticks (measured 0.23m/1s vs true
            // propagation; capped 2.5s so a stale worker holds, never lies).
            // PULSE FIX (2026-07-18): anchor at the worker's PROPAGATION
            // EPOCH (m.timeMs, mapped Date.now→performance.now), not at
            // arrival — the ~60-120ms 16k×2-SGP4 pack + transfer latency
            // otherwise lagged the display and its jitter snapped every tick.
            // B3: under warp m.timeMs is a SIMULATED epoch — map its lag
            // through the sim rate (tickAnchorFromSimEpoch; rate 1 is the
            // bit-identical pre-B3 mapping, pinned by satLayer tests).
            satLayerRef.current?.setTickTime(
              isRealtime(simSt)
                ? tickAnchorFromEpoch(m.timeMs, Date.now(), performance.now())
                : tickAnchorFromSimEpoch(m.timeMs, simNowMs(simSt, Date.now()), performance.now(), simSt.rate),
            );
            lastCounts = { shown: m.shown, skipped: m.deepSpaceSkipped + m.invalidSkipped };
            publishOrbitalStatus(); // formats the LOD-paused note when applicable
            followTick(); // O5: keep the followed satellite centered + ringed
            updateMinis(); // O6-2: auto-3D forms in the close-zoom band
          }
        };
        worker.postMessage({ type: "init", gp });
        applySatDrive(); // realtime → the pre-B3 `start hz 1`; warped → sim ticks
        applyLod(); // a page opened already deep-zoomed pauses immediately
        // E4-1: identity catalog in the background, non-blocking — and once
        // it lands, identified objects stop being dots (SYMBOLS NOT DOTS):
        // shape = catalogued type, color = orbit class, dot = unidentified.
        ensureSatcat().then(() => {
          const g = orbitalGpRef.current;
          if (g && satcatByNorad) {
            satLayerRef.current?.setShapeCodes(shapeCodesFromSatcat(g, satcatByNorad));
            miniForms = formsFromSatcat(g, satcatByNorad); // O6-2 minis unlock
          }
        }).catch(() => {});
      },
      (failures) => setStatus("orbital_sats", "error", undefined,
        failures === 0 ? "could not reach CelesTrak — retrying automatically…" : "still retrying automatically…"),
      // The ~2.4 MB CSV `active` fetch needs headroom on slow links (default 15s
      // was too tight and aborted mid-download → the "retrying" the user
      // reported); CSV (vs the old 6.7 MB JSON) also finishes well inside this.
      { timeoutMs: 45_000 },
    );

    // B3: rate changes re-assert the worker drive mode live
    const offSimClock = subscribeSimClock(applySatDrive);

    return () => { if (smoothRaf != null) cancelAnimationFrame(smoothRaf); offSimClock(); stopSatWarpTimer(); map.off("move", applyLod); map.off("resize", applyLod); map.off("dragstart", releaseCamera); d3Detach(); stopLoad(); teardown(); };
  }, [enabled["orbital_sats"], mapReady, setStatus]);

  // EARTH TWIN A1: keep the orbital LOD envelope in sync with the fetched
  // registry (source of truth; ORBITAL_LOD_FALLBACK covers older registries).
  useEffect(() => {
    const entry = layers.find((l) => l.id === "orbital_sats") as any;
    orbitalLodRef.current = entry?.lod ?? null;
    for (const id of Object.keys(MARKER_LOD_TARGETS)) {
      const e = layers.find((l) => l.id === id) as any;
      markerLodEnvRef.current[id] = e?.lod ?? null;
    }
  }, [layers]);

  // B1 §1 fade-by-relevance for the surface-traffic symbol layers
  // (aircraft/vessels/trains): camera-altitude opacity via the same
  // lib/lod.ts envelope math as orbital_sats, applied as a paint property.
  // Idle re-applies cover layers that (re)mount on their own data ticks;
  // transitions to/from fully-hidden patch the panel note in place (count
  // and status untouched — the feed keeps polling, only the RENDER fades).
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    const applied = new Map<string, number>();
    const applyMarkerLod = () => {
      const camKm = cameraAltitudeKmFromMap(map); // null → fails OPEN (visible)
      for (const [id, cfg] of Object.entries(MARKER_LOD_TARGETS)) {
        const op = lodOpacity(markerLodEnvRef.current[id] ?? MARKER_LOD_FALLBACK, camKm);
        const prevOp = markerLodOpRef.current[id] ?? 1;
        markerLodOpRef.current[id] = op;
        for (const lid of cfg.styleLayers) {
          let present = false;
          try { present = !!map.getLayer(lid); } catch {}
          if (!present) { applied.delete(lid); continue; }
          const val = Math.round(op * cfg.baseOpacity * 1000) / 1000;
          if (applied.get(lid) === val) continue;
          applied.set(lid, val);
          try { map.setPaintProperty(lid, "icon-opacity", val); } catch {}
        }
        // panel honesty on the 0-crossing, preserving whatever the tick
        // last reported (count, status) — only the note changes here
        if ((op <= 0) !== (prevOp <= 0)) {
          setRuntime((s) => {
            const prev = s[id];
            if (!prev || prev.status !== "active") return s;
            const note = op <= 0 ? MARKER_LOD_NOTE : (prev.note === MARKER_LOD_NOTE ? undefined : prev.note);
            if (prev.note === note) return s;
            return { ...s, [id]: { ...prev, note } };
          });
        }
      }
    };
    map.on("move", applyMarkerLod);
    map.on("resize", applyMarkerLod);
    map.on("idle", applyMarkerLod); // catches layers created after a data tick
    applyMarkerLod();
    return () => {
      try { map.off("move", applyMarkerLod); map.off("resize", applyMarkerLod); map.off("idle", applyMarkerLod); } catch {}
    };
  }, [mapReady]);

  // ── O6-3: GROUP ORBITS — the real SGP4 tracks of the filtered
  // constellation, RAAN-colored so planes read apart, evenly sampled under
  // GROUP_ARC_CAP with the cap DISCLOSED in the panel. A live follow's own
  // arc takes the layer over; toggling here rebuilds. ──
  useEffect(() => {
    const arcs = satArcLayerRef.current;
    if (!arcs || !mapReady) return;
    if (!satGroup || !satGroupOrbits) {
      setSatArcInfo(null);
      if (!satFollowRef.current) arcs.setArcs(null);
      return;
    }
    // O8 (live report 2026-07-18, "the track feature looks to be gone"):
    // while a follow is live, its single amber arc owns the layer (focusSat
    // set it) — do NOT rebuild group arcs over it. `satFollowing` in the
    // deps re-runs this effect when the follow ENDS, so closing the card
    // RESTORES the group orbits instead of leaving the orbits toggle ON
    // with zero tracks rendered (the old dead state: stopFollow cleared
    // arcs and nothing ever rebuilt them until the toggle was flicked).
    if (satFollowRef.current) return;
    const gp = orbitalGpRef.current;
    const mask = satGroupMaskRef.current;
    if (!gp || !mask) return;
    const members: number[] = [];
    for (let i = 0; i < mask.length; i++) if (mask[i]) members.push(i);
    // sort by RAAN so the capped sample covers EVERY orbital plane evenly
    // (live feedback: index-order sampling read as "a fraction of the orbits")
    members.sort((a, b) => (gp[a].raan ?? 0) - (gp[b].raan ?? 0));
    const chosen = spreadIndices(members);
    const now = Date.now();
    const list: { pts: Float32Array; color: [number, number, number, number] }[] = [];
    for (const idx of chosen) {
      const pts = sampleOrbitArc(gp[idx], now, 121);
      if (pts) list.push({ pts, color: raanColor(gp[idx].raan) });
    }
    arcs.setArcs(list.length ? list : null);
    setSatArcInfo({ shown: list.length, total: members.length });
  }, [satGroup, satGroupOrbits, mapReady, gpVersion, satFollowing]);

  // ── satellite click-to-identify (ORBITAL O3; research/orbital_program.md's
  // "O3 picking" recipe). SatLayer is a raw custom WebGL layer with no
  // MapLibre queryRenderedFeatures hit-testing (see satLayer.ts's PICKING
  // note), so this is a plain map-wide click listener + CPU nearest-point
  // search over the layer's own position buffer via pick.ts, gated to a tight
  // screen-pixel tolerance so it only fires on near-exact clicks and doesn't
  // steal clicks meant for other (properly feature-scoped) layers. Only
  // registered while orbital_sats is enabled. A miss (nothing within pixel
  // tolerance) is now a Starlink COVERAGE query at the clicked ground point
  // (O7; see siteQuery.ts) instead of a no-op — GPS DOP, the charter's other
  // O7 example, is NOT wired here: GPS is MEO and this catalog's near-earth-
  // only SGP4 kernel never gives it a valid position, so querying it would
  // silently report permanent "no coverage" (a modeling gap, not a finding). ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady || !enabled["orbital_sats"]) return;

    const PICK_TOLERANCE_PX = 12; // touch-friendly; was 8
    const ORBIT_CLASS_NAME = ["LEO", "MEO", "GEO"];

    const onClick = (e: any) => {
      // aircraft click claim (2026-07-21): a picked 3D plane owns the click
      if (e?.originalEvent?.__vtAirClaim) return;
      const layer = satLayerRef.current;
      const gp = orbitalGpRef.current;
      if (!layer || !gp || !gp.length) return;
      // EARTH TWIN A1: while the LOD envelope has the layer fully hidden, its
      // worker is paused and the position buffer is STALE — an invisible
      // satellite must not be clickable, and a coverage report from stale
      // positions would be dishonest. The whole handler goes dormant.
      if (layer.getGlobalOpacity() <= 0) return;
      const positions = layer.getPositions();
      if (!positions) return;

      const clickLL = map.unproject(e.point);
      const clickMerc = lonLatToMercator(clickLL.lng, clickLL.lat);
      // O6 PICK FIX: in globe mode, pick in SCREEN space with the exact
      // frame matrix the shader used — a MEO object renders displaced from
      // its ground point by its altitude, and ground-mercator picking was
      // selecting whatever LEO object's nadir sat under the cursor.
      const globeMatrix = layer.getGlobeProjection();
      const mercMatrix = layer.getMercatorProjection();
      const canvas = map.getCanvas();
      const hit = globeMatrix
        ? pickNearestSatelliteScreen(
            positions, layer.getStride(), gp, globeMatrix,
            e.point.x, e.point.y, canvas.clientWidth || 1, canvas.clientHeight || 1,
            PICK_TOLERANCE_PX, layer.getGlobeCamera())
        // MERCATOR screen pick (2026-07-20, same displaced-by-altitude miss
        // as aircraft): tilted terrain views draw orbits far from their
        // ground points — pick with the frame's own projection. The camera
        // (non-null mid globe↔mercator transition, 2026-07-31) excludes
        // far-side satellites — parked at ~100-250km camera altitude this
        // path is live indefinitely, and clicking empty ground was
        // selecting a satellite on the other side of the planet.
        : mercMatrix
        ? pickNearestSatelliteScreenMercator(
            positions, layer.getStride(), gp, mercMatrix,
            e.point.x, e.point.y, canvas.clientWidth || 1, canvas.clientHeight || 1,
            PICK_TOLERANCE_PX, layer.getGlobeCamera())
        : pickNearestSatellite(
        positions, layer.getStride(), gp, clickMerc.x, clickMerc.y,
        pixelToleranceToMercUnits(PICK_TOLERANCE_PX, map.getZoom()),
        // globe mode: exclude satellites the far-side cull has hidden — a
        // click at the limb must not select an invisible object (null in
        // mercator view, where nothing is culled).
        layer.getGlobeCamera(),
      );
      if (!hit) {
        // O6-1: empty ground NO LONGER releases the focus — the directive is
        // explicit: the focus lives until the card's ✕ (drag already freed
        // the camera). Fall through to the coverage report only.
        // FOLLOW OWNS THE CLICKS (human 2026-07-20: "I clicked on the ISS
        // and then I clicked on the screen, and it popped up the Starlink
        // card"): while locked on a craft, a stray tap/click while
        // maneuvering must never swap the sat card for a coverage report —
        // the follow keeps its card until ✕. Coverage clicks resume the
        // moment the focus ends.
        if (satFollowRef.current) return;
        // FEATURE CLICKS OWN THEIR POPUPS: only fall through to the coverage
        // report on genuinely empty ground. The basemap is raster-only, so any
        // rendered vector feature under the cursor belongs to a data layer
        // (port markers, plants, alerts, …) — its handler owns the click, and
        // the coverage card must not paint over it (live bug: clicking the LA
        // port marker showed "Starlink coverage" instead of the port).
        let atPoint: unknown[] = [];
        try { atPoint = map.queryRenderedFeatures(e.point) ?? []; } catch { /* style mid-swap */ }
        if (!coverageQueryAllowed(atPoint)) return;
        // O7 STARLINK COVERAGE: reuse this tick's already-propagated buffer
        // to answer "does Starlink cover this ground point right now" rather
        // than leaving the click a pure no-op.
        // O8 (live report 2026-07-18, replaces the O6-3 instruction card):
        // a group chip must not dead-end this click. The DISPLAY buffer is
        // sentineled to the group, but the worker always propagates the
        // whole sky (the filter is a display-only copy) — so with a chip
        // active the query reads the retained RAW tick buffer instead: one
        // click, a real numeric answer, the map stays filtered, and the
        // card states the bypass.
        const grpInfo = satGroupInfoRef.current;
        const covBuf = grpInfo ? satRawPosRef.current ?? positions : positions;
        const { visible, totalModeled } = siteCoverageReport(
          covBuf, layer.getStride(), gp, clickLL.lat, clickLL.lng,
        );
        const nearest = visible.slice(0, 5);
        // feature claim (round 16): the coverage card owns this click
        try { if (e?.originalEvent) e.originalEvent.__vtFeatClaim = true; } catch {}
        setDetail({
          kind: "coverage",
          title: "Starlink coverage",
          subtitle: `${clickLL.lat.toFixed(2)}°, ${clickLL.lng.toFixed(2)}°`,
          body: [
            totalModeled === 0
              ? "No Starlink elements in the current CelesTrak fetch had a valid position this tick."
              : visible.length === 0
                ? `0 of ${totalModeled} modeled Starlinks currently cover this point (>=${STARLINK_MIN_ELEV_DEG}° elevation mask) — a real gap right now, not missing data.`
                : `${visible.length} of ${totalModeled} modeled Starlinks currently cover this point (>=${STARLINK_MIN_ELEV_DEG}° elevation mask).`,
            ...nearest.map((s) =>
              `${s.name ?? `NORAD ${s.noradId}`}: ${s.elevationDeg.toFixed(1)}° elevation, ${fmtKm(s.rangeKm)} range`),
            grpInfo
              ? `Sky is filtered to ${grpInfo.label} right now — this query bypassed the filter and read the full live catalog (the map stays filtered as you set it).`
              : null,
            "Geometric visibility only (published ~25° user-terminal mask) — no link-budget, beam-steering, or cell-capacity model; real SGP4 position, no predictive claim.",
          ].filter(Boolean).join("\n"),
        });
        return;
      }

      focusSat(hit.index, e);
    };

    // ── O6-3: one focus path for BOTH entrances — a map click (above) and a
    // search hit (SatFinder → focusSatByIndexRef). Position/class come from
    // the live buffer; an object with no live position this tick (deep-space,
    // group-filtered) still gets its identity card, honestly un-followed. ──
    // SCOPE FIX (T0.0, 2026-08-13): the body below stamps `__vtFeatClaim` on
    // the click event, but when it was extracted out of `onClick(e)` for the
    // SatFinder entrance the `e` came with it and lost its binding — a TS2304
    // swallowed by that line's own empty catch, so satellite clicks silently
    // never claimed the feature and the click-off handler took the wrong
    // branch. The event is threaded through as OPTIONAL because the SatFinder
    // entrances genuinely have none: a search hit is not a map click and has
    // no `originalEvent` to stamp, so it correctly makes no claim.
    // Typed structurally rather than `any` so the claim protocol is stated in
    // the signature (and so this fix does not push the `ts_any` ratchet up).
    const focusSat = (
      index: number,
      e?: { originalEvent?: { __vtFeatClaim?: boolean } },
    ) => {
      const layer = satLayerRef.current;
      const gp = orbitalGpRef.current;
      const g = gp?.[index];
      if (!layer || !g) return;
      const positions = layer.getPositions();
      const t = followTarget(positions ?? null, index);
      const s = positions ? readSatAt(positions, index) : null;
      const cls = t && s ? (ORBIT_CLASS_NAME[s.classCode] ?? "unknown") : "no live position";
      const altKm = s && t ? s.altMeters / 1000 : null;
      const ageDays = epochAgeDays(g.epoch, Date.now());
      // E4-1 identity: SATCAT row (may still be downloading — honest line) +
      // conservative operator resolve (owner code first, then the
      // constellation name stem; null = honestly unmapped, never guessed).
      if (satcatState === "error") ensureSatcat(); // failed earlier → retry on demand (this card stays honest, the next click enriches)
      const sc = satcatByNorad?.get(g.noradId) ?? null;
      const op = sc
        ? resolveOperator(sc.owner, sc.country) ??
          resolveOperator(nameStemForOperator(g.name ?? sc.name), sc.country)
        : null;
      // ── ORBITAL O5 slice 1 + O6-1: FOLLOW — only with an honest live
      // position this tick; the focus persists until the card's ✕. ──
      if (t && s) {
        satFollowRef.current = { index, noradId: g.noradId, name: g.name ?? null, lockMode: "sat" };
        satRepushRef.current?.(); // FOLLOW SOLO takes effect THIS frame — the rest of the sky hides
        setSatFollowing(true); // shows the follow-tools cluster
        setSatLockMode("sat");
        // phone (live report round 9): the layers panel covers ~half the
        // viewport — a correctly-centered craft hides behind it. Locking
        // on closes the panel so the real center is visible (same gesture
        // Escape already uses on phones).
        if (window.innerWidth < 768) setPanelOpen(false);
        // the REAL orbit track for this one object — one full period,
        // SGP4-propagated (gaps honest, never bridged). Amber = focus ring.
        try {
          const arcPts = sampleOrbitArc(g, Date.now());
          satArcLayerRef.current?.setArcs(arcPts ? [{ pts: arcPts, color: [1.0, 0.82, 0.4, 0.85] }] : null);
        } catch { satArcLayerRef.current?.setArcs(null); }
        // zoom to FRAME the object — by its ALTITUDE, not just class (live
        // bug: Cluster II's ~119,000 km apogee is unframeable at the GEO
        // zoom; super-high objects need the camera to back OUT so the
        // craft appears above the globe). ALWAYS center.
        try {
          const altKmNow = s.altMeters / 1000;
          const cur = map.getZoom() ?? 0;
          // FRAMING FROM ALTITUDE (live report 2026-07-18: far/GEO clicks
          // zoomed PAST the craft — camera inside the orbit shell, craft
          // behind it). Camera parks at 2.3x the craft's altitude: in front
          // of the camera at ANY orbit height. LEO keeps a close floor so
          // low craft still read big.
          const frameZoom = zoomForCameraAltitudeKm(
            Math.max(altKmNow * 2.3, 900), t.latDeg,
            map.getCanvas()?.height ?? 900,
            (map as any).getVerticalFieldOfView?.(), map.getPitch?.());
          const zoom = altKmNow < 3000 ? Math.max(cur, Math.min(frameZoom, 4.3))
            : Math.max(Math.min(cur, frameZoom), Math.min(frameZoom, 1.0));
          map.easeTo({ center: [t.lonDeg, t.latDeg], zoom, duration: 1200 });
        } catch {}
        // O5-2b: the on-map 3D form — ONLY when the catalog knows the class
        // (unknown class = honest ring-only follow, never a guessed spacecraft)
        const focusForm = sc ? classFormNamed(sc.objectType, sc.rcsSize, g.name ?? sc.name) : null;
        satModelLayerRef.current?.setForm(focusForm);
        // O5-3b: REAL model where a verified public asset exists. Cleared
        // FIRST so the previous target's model never rides this orbit.
        satModelLayerRef.current?.setRealMesh(null);
        // name passed through: ISS MODULE entries (e.g. "ISS (UNITY)"
        // 25575) resolve to the station model — live report 2026-07-16
        if (realModelLabel(g.noradId, g.name ?? sc?.name)) {
          const wantNorad = g.noradId;
          loadRealModel(wantNorad, g.name ?? sc?.name).then((mesh) => {
            if (!mesh) return; // fetch/decode failed → representative form stays
            if (satFollowRef.current?.noradId !== wantNorad) return;
            satModelLayerRef.current?.setRealMesh(mesh);
          });
        }
        // O6 ring fix: seed the altitude-anchored ring/model IMMEDIATELY
        // (the next worker tick takes over) — no geojson ground-point ring.
        satModelLayerRef.current?.setAnchor({ mercX: t.mercX, mercY: t.mercY, altMeters: s.altMeters });
      }
      const realLabel = realModelLabel(g.noradId, g.name ?? sc?.name);
      // feature claim (round 16): the sat card owns this click — the
      // deferred click-off handler drops the plane curtain but not the card
      try { if (e?.originalEvent) e.originalEvent.__vtFeatClaim = true; } catch {}
      // design 1a chip row + 1b details grid: chips are live/derived vitals
      // through the units formatters; period/inclination values moved from
      // the old body prose INTO the chips (still reachable, now glanceable).
      const aps = apsidesKm(g.meanMotion, g.ecc);
      const spdKmh = orbitalSpeedKmh(g.meanMotion, altKm);
      const perMin = periodMinutes(g.meanMotion);
      setDetail({
        kind: "satellite",
        title: g.name || `NORAD ${g.noradId}`,
        subtitle: `${sc?.objectType === "ROCKET BODY" ? "Rocket body · " : sc?.objectType === "DEBRIS" ? "Debris · " : ""}${cls}${op?.company ? ` · ${op.company}` : sc?.owner ? ` · ${sc.owner}` : ""}`,
        // chips carry their unit in the LABEL (design 1a: "ALT MI · 254") —
        // values still come from the units formatters, splitUnit only
        // re-typesets (units directive 2026-07-13 upheld).
        stats: (() => {
          const alt = altKm != null ? splitUnit(fmtKm(altKm)) : { num: "—", unit: null };
          const spd = spdKmh != null ? splitUnit(fmtKmh(spdKmh)) : { num: "—", unit: null };
          return [
            { label: `Alt${alt.unit ? ` ${alt.unit}` : ""}`, value: alt.num },
            { label: `Spd${spd.unit ? ` ${spd.unit}` : ""}`, value: spd.num },
            { label: "Incl", value: g.inclination != null ? `${g.inclination.toFixed(1)}°` : "—" },
            // "PER MIN" — the design doc's own abbreviation (screens 1c/1d);
            // the full "PERIOD MIN" ellipsized at the 4-chip width
            { label: "Per min", value: perMin != null ? perMin.toFixed(1) : "—" },
          ];
        })(),
        sourceTag: "SGP4",
        // Inspect = the in-map close-orbit ease + sat lock (2026-07-19 brief:
        // same viewer, real imagery, layers intact; ✕ releases via stopFollow)
        actions: t ? [
          // one place, three working views (human 2026-07-20): Inspect zooms
          // onto the locked craft; Orbit re-frames the follow view; Onboard
          // rides the craft's own viewpoint — all in the live map.
          { label: "Inspect", primary: true, run: () => inspectCraft() },
          { label: "Orbit", run: () => orbitCraft() },
          { label: "Onboard", run: () => onboardCraft() },
        ] : undefined,
        facts: ([
          aps ? { label: "Apogee", value: fmtKm(aps.apogeeKm) } : null,
          aps ? { label: "Perigee", value: fmtKm(aps.perigeeKm) } : null,
          g.ecc != null ? { label: "Eccentricity", value: g.ecc.toFixed(7) } : null,
          g.raan != null ? { label: "RAAN", value: `${g.raan.toFixed(4)}°` } : null,
          g.argp != null ? { label: "Arg perigee", value: `${g.argp.toFixed(4)}°` } : null,
          g.meanAnomaly != null ? { label: "Mean anomaly", value: `${g.meanAnomaly.toFixed(4)}°` } : null,
          g.meanMotion != null ? { label: "Mean motion", value: `${g.meanMotion.toFixed(4)} rev/d` } : null,
          g.bstar != null ? { label: "B* drag", value: g.bstar.toExponential(4) } : null,
          g.epoch ? { label: "Epoch", value: `${String(g.epoch).slice(0, 16)}Z` } : null,
          ageDays != null ? { label: "TLE age", value: ageDays < 1 ? `${(ageDays * 24).toFixed(1)} h` : `${ageDays.toFixed(1)} d` } : null,
          sc?.intlDes ? { label: "Intl desig", value: sc.intlDes } : null,
          sc?.launchDate ? { label: "Launch", value: sc.launchDate } : null,
          sc?.objectType ? { label: "Object", value: sc.objectType } : null,
          { label: "NORAD ID", value: String(g.noradId) },
        ].filter(Boolean)) as DetailKV[],
        body: [
          ...satelliteIdentityLines(sc, op, satcatState),
          ageDays != null ? "Element-set age above: orbit uncertainty grows with age." : null,
          aps ? "Apogee/perigee/speed are derived from the catalogued elements (two-body a·(1±e), vis-viva) — stated derivations, not measured downlink values." : null,
          t
            ? "FOLLOWING — the camera tracks this object as it moves (updates each second). Drag to look elsewhere: the focus and orbit track stay until you close this card (✕)."
            : "No live position this tick (incomplete or decayed elements, or filtered out by a group chip) — identity only, nothing followed.",
          t ? "Orbit track shown: one full period, SGP4-propagated from the epoch elements — the real path, not a drawn ellipse." : null,
          t && realLabel
            ? `On-map 3D: ${realLabel}.`
            : t && sc ? `On-map 3D: ${formLabel(classFormNamed(sc.objectType, sc.rcsSize, g.name ?? sc.name))}.` : null,
          isStationComplex(g.name)
            ? "One station, one object: modules cataloged separately (e.g. UNITY, NAUKA) are collapsed into this single entry — visiting vehicles stay separate."
            : null,
          "RAW catalog data (CelesTrak GP + SATCAT), SGP4-propagated — real position, no predictive claim. TLE via CelesTrak · refreshed ~6h.",
        ].filter(Boolean).join("\n"),
        links: [{
          label: "CelesTrak catalog entry",
          href: `https://celestrak.org/satcat/table-satcat.php?NORAD_CAT_ID=${g.noradId}`,
        }],
      });
    };
    focusSatByIndexRef.current = focusSat; // SatFinder's entrance

    map.on("click", onClick);
    return () => { map.off("click", onClick); focusSatByIndexRef.current = null; };
  }, [enabled["orbital_sats"], mapReady, setDetail]);

  // ── country borders (RAW; Natural Earth 1:110m admin-0, PUBLIC DOMAIN —
  // atlas-parity layer 3. Self-hosted datacore compile served by our own
  // API: zero external dependency. Fetched ONLY on enable (zero-cost-
  // when-off); generalized-resolution honesty in the status note.) ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.boundaries) {
      try {
        if (map.getLayer("ne-boundaries")) map.removeLayer("ne-boundaries");
        if (map.getSource("ne-boundaries")) map.removeSource("ne-boundaries");
      } catch {}
      setStatus("boundaries", "off");
      return;
    }
    setStatus("boundaries", "loading");
    return runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/boundaries", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted) return;
        if (!map.getSource("ne-boundaries")) {
          map.addSource("ne-boundaries", { type: "geojson", data: d as any } as any);
        }
        if (!map.getLayer("ne-boundaries")) {
          const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
          map.addLayer({
            id: "ne-boundaries", type: "line", source: "ne-boundaries",
            paint: {
              "line-color": "rgba(179,194,216,0.55)",
              "line-width": ["interpolate", ["linear"], ["zoom"], 2, 0.7, 8, 1.6],
            },
          } as any, firstMarker?.id);
        }
        setStatus("boundaries", "active", d?.features?.length,
          "1:110m generalized (Natural Earth, public domain) — reference, not survey-grade");
      },
      (failures) => setStatus("boundaries", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
  }, [enabled.boundaries, mapReady, setStatus]);

  // ── TIME ZONE LINES (human directive 2026-08-11: "have the time zones
  // as a line on the map... have a toggle for it in the layer"). Static
  // client asset (client/public/tz — timezone-boundary-builder 2025b
  // innerlines compile, ODbL): solid violet = borders between LAND zones
  // whose clocks differ today; dashed amber = the International Date Line
  // + ocean nautical-zone meridians. Approximate near borders (simplified
  // for display) — the registry description says so. Auto-on for
  // zone-crossing flights + curtain/slider crossing marks are the next
  // slice (needs the tz-lookup dep). ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.timezones) {
      try {
        if (map.getLayer("tz-borders")) map.removeLayer("tz-borders");
        if (map.getLayer("tz-dateline")) map.removeLayer("tz-dateline");
        if (map.getSource("tz-lines")) map.removeSource("tz-lines");
      } catch {}
      setStatus("timezones", "off");
      return;
    }
    setStatus("timezones", "loading");
    return runResilientLoad(
      async (signal) => {
        const r = await fetch("/tz/timezone_lines.json", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted) return;
        if (!map.getSource("tz-lines")) {
          map.addSource("tz-lines", { type: "geojson", data: d as any } as any);
        }
        const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
        if (!map.getLayer("tz-borders")) {
          map.addLayer({
            id: "tz-borders", type: "line", source: "tz-lines",
            filter: ["==", ["get", "kind"], "border"],
            paint: {
              "line-color": "rgba(167,139,250,0.6)",
              "line-width": ["interpolate", ["linear"], ["zoom"], 2, 0.8, 8, 1.8],
            },
          } as any, firstMarker?.id);
        }
        if (!map.getLayer("tz-dateline")) {
          map.addLayer({
            id: "tz-dateline", type: "line", source: "tz-lines",
            filter: ["==", ["get", "kind"], "dateline"],
            paint: {
              "line-color": "rgba(251,178,76,0.7)",
              "line-width": ["interpolate", ["linear"], ["zoom"], 2, 1.0, 8, 2.0],
              "line-dasharray": [2, 2],
            },
          } as any, firstMarker?.id);
        }
        setStatus("timezones", "active", d?.features?.length,
          "zones merged where rules are identical today; simplified for display — approximate near borders (ODbL)");
      },
      (failures) => setStatus("timezones", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
  }, [enabled.timezones, mapReady, setStatus]);

  // ── state/province borders (RAW; Natural Earth 1:50m admin-1 lines,
  // PUBLIC DOMAIN — sprint W3 2026-07-17). Same self-hosted pattern as
  // country borders, one level down: thinner, dimmer, and faded out below
  // zoom ~3 where 581 sub-national lines are just noise on a globe view. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.boundaries_admin1) {
      try {
        if (map.getLayer("ne-admin1")) map.removeLayer("ne-admin1");
        if (map.getSource("ne-admin1")) map.removeSource("ne-admin1");
      } catch {}
      setStatus("boundaries_admin1", "off");
      return;
    }
    setStatus("boundaries_admin1", "loading");
    return runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/boundaries_admin1", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted) return;
        if (!map.getSource("ne-admin1")) {
          map.addSource("ne-admin1", { type: "geojson", data: d as any } as any);
        }
        if (!map.getLayer("ne-admin1")) {
          const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
          map.addLayer({
            id: "ne-admin1", type: "line", source: "ne-admin1", minzoom: 2,
            paint: {
              // dimmer + thinner than country borders (visual hierarchy:
              // admin-0 reads first), fading in across zoom 2→4
              "line-color": "rgba(179,194,216,0.38)",
              "line-width": ["interpolate", ["linear"], ["zoom"], 3, 0.5, 8, 1.1],
              "line-opacity": ["interpolate", ["linear"], ["zoom"], 2, 0, 3, 0.55, 4, 1],
            },
          } as any, firstMarker?.id);
        }
        setStatus("boundaries_admin1", "active", d?.features?.length,
          "1:50m generalized (Natural Earth, public domain) — first-level subdivisions worldwide; reference, not survey-grade");
      },
      (failures) => setStatus("boundaries_admin1", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
  }, [enabled.boundaries_admin1, mapReady, setStatus]);

  // ── power grid (RAW; OSM power features © OpenStreetMap contributors,
  // ODbL — DATACORE MAXIMUS Phase 2 TX pilot. Single 16MB PMTiles on our
  // origin (range requests, zero-cost-when-off: the file is fetched only
  // when the layer is on). VOLTAGE HONESTY: lines whose voltage tag is
  // missing or unparseable (multi-value "138000;69000") render as a
  // distinct dashed class — never hidden. Zoom gates per the grid build
  // order keep low-zoom vertex counts phone-safe.) ──
  // stable key over the master + every per-state grid flag, so the effect below
  // re-runs on any grid toggle without hardcoding one dependency per state.
  const powerGridKey = (enabled.powergrid ? "M" : "") + (enabled.powergrid_hifld ? "H" : "") +
    (enabled.powergrid_hifld_sub ? "S" : "") + (enabled.powergrid_hifld_plants ? "P" : "") +
    (enabled.powergrid_canada ? "C" : "") + (enabled.powergrid_southamerica ? "Z" : "") +
    POWER_STATES.map((s) => (enabled[`powergrid_${s.code}`] ? s.code : "")).join("") +
    CANADA_PROVINCES.map((p) => (enabled[`powergrid_${p.code}`] ? p.code : "")).join("") +
    SA_COUNTRIES.map((c) => (enabled[`powergrid_${c.code}`] ? c.code : "")).join("") +
    (enabled.powergrid_europe ? "E" : "") +
    EU_COUNTRIES.map((c) => (enabled[`powergrid_${c.code}`] ? c.code : "")).join("") +
    (enabled.powergrid_asia ? "A" : "") +
    AS_COUNTRIES.map((c) => (enabled[`powergrid_${c.code}`] ? c.code : "")).join("");
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    // voltage as a number; -1 = missing/unparseable (to-number fallback)
    const V = ["to-number", ["get", "voltage"], -1] as any;
    const isLine = ["match", ["get", "power"], ["line", "minor_line", "cable"], true, false] as any;
    const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle"].includes(l.type));
    const add = (def: any) => { if (!map.getLayer(def.id)) map.addLayer(def, firstMarker?.id); };
    // click/hover handlers to detach on cleanup (mapInteractions contract —
    // callers MUST detach or handlers stack across toggle cycles).
    const gridDetach: Array<() => void> = [];
    // fuel-driven icon + tint for HIFLD plants, built from the EIA-code tables
    // so plant markers read as their generation type (solar/wind/gas/...) and
    // tint to the same palette as the legend and the WRI plants layer.
    const fuelIcon = ["match", ["get", "fuel"],
      ...Object.entries(EIA_FUEL_TO_CANON).flatMap(([code, canon]) => [code, POWER_FUEL_ICON[canon]]),
      POWER_FUEL_ICON.other] as any;
    const fuelColor = ["match", ["get", "fuel"],
      ...Object.entries(EIA_FUEL_TO_CANON).flatMap(([code, canon]) => [code, POWER_FUEL_COLOR[canon]]),
      POWER_FUEL_COLOR.other] as any;
    const STATUS_LABEL: Record<string, string> = {
      OP: "Operating", SB: "Standby", OS: "Out of service", RE: "Retired",
      PL: "Planned", CN: "Cancelled", TS: "Under construction",
    };

    // add the 6 voltage/element sublayers for one grid source (national or a state)
    const addGrid = (src: string, file: string) => {
      if (!map.getSource(src)) {
        map.addSource(src, {
          type: "vector",
          url: `pmtiles://${window.location.origin}${tilePath(file)}`,
          attribution: "© OpenStreetMap contributors, ODbL",
        } as any);
      }
      add({ id: `${src}-substation`, type: "fill", source: src, "source-layer": "power",
            minzoom: 9, filter: ["==", ["get", "power"], "substation"],
            paint: { "fill-color": "rgba(250,204,21,0.14)", "fill-outline-color": "rgba(250,204,21,0.6)" } });
      add({ id: `${src}-plant`, type: "fill", source: src, "source-layer": "power",
            minzoom: 9, filter: ["==", ["get", "power"], "plant"],
            paint: { "fill-color": "rgba(74,222,128,0.10)", "fill-outline-color": "rgba(74,222,128,0.5)" } });
      add({ id: `${src}-unknown`, type: "line", source: src, "source-layer": "power",
            minzoom: 8, filter: ["all", isLine, ["<", V, 0]],
            paint: { "line-color": "rgba(216,180,254,0.55)", "line-width": 0.9, "line-dasharray": [2, 2] } });
      add({ id: `${src}-low`, type: "line", source: src, "source-layer": "power",
            minzoom: 11, filter: ["all", isLine, [">=", V, 0], ["<", V, 100000]],
            paint: { "line-color": "rgba(148,163,184,0.55)", "line-width": 0.8 } });
      add({ id: `${src}-mv`, type: "line", source: src, "source-layer": "power",
            minzoom: 6, filter: ["all", isLine, [">=", V, 100000], ["<", V, 230000]],
            paint: { "line-color": "rgba(56,189,248,0.75)",
                     "line-width": ["interpolate", ["linear"], ["zoom"], 6, 0.8, 12, 2] } });
      add({ id: `${src}-hv`, type: "line", source: src, "source-layer": "power",
            filter: ["all", isLine, [">=", V, 230000]],
            paint: { "line-color": "rgba(250,204,21,0.9)",
                     "line-width": ["interpolate", ["linear"], ["zoom"], 3, 1, 12, 3] } });
    };
    const removeGrid = (src: string) => {
      try {
        [`${src}-hv`, `${src}-mv`, `${src}-low`, `${src}-unknown`, `${src}-substation`, `${src}-plant`]
          .forEach((id) => { if (map.getLayer(id)) map.removeLayer(id); });
        if (map.getSource(src)) map.removeSource(src);
      } catch {}
    };

    // "US Power Grid (all states)" master -> ONE efficient national tile (not 51
    // simultaneous state sources). Whole US grid in a single range-served file.
    if (enabled.powergrid) {
      try {
        setStatus("powergrid", "loading");
        addGrid("powergrid_us", "power_us.pmtiles");
        setStatus("powergrid", "active", undefined,
          "Entire US grid — all 50 states + DC (OSM, ODbL): voltage-classed; dashed = voltage untagged (never hidden); overview fidelity");
      } catch { setStatus("powergrid", "error"); }
    } else {
      removeGrid("powergrid_us");
      setStatus("powergrid", "off");
    }

    // "Canada Power Grid (all provinces)" master -> ONE national tile merged
    // from all 13 provinces/territories (OSM, ODbL). Same voltage-classed
    // rendering as the US master.
    if (enabled.powergrid_canada) {
      try {
        setStatus("powergrid_canada", "loading");
        addGrid("powergrid_canada_src", "power_canada.pmtiles");
        setStatus("powergrid_canada", "active", undefined,
          "Entire Canada grid — all 13 provinces & territories (OSM, ODbL): voltage-classed; dashed = voltage untagged (never hidden); overview fidelity");
      } catch { setStatus("powergrid_canada", "error"); }
    } else {
      removeGrid("powergrid_canada_src");
      setStatus("powergrid_canada", "off");
    }

    // "South America Power Grid (all countries)" master -> ONE continental tile
    // merged from all 13 countries incl. French Guiana (OSM, ODbL). Same
    // voltage-classed rendering; coverage honesty caveat — OSM completeness
    // varies by country, sparse rendering = sparse mapping, not a sparse grid.
    if (enabled.powergrid_southamerica) {
      try {
        setStatus("powergrid_southamerica", "loading");
        addGrid("powergrid_southamerica_src", "power_southamerica.pmtiles");
        setStatus("powergrid_southamerica", "active", undefined,
          "Entire South America grid — 13 countries incl. French Guiana (OSM, ODbL): voltage-classed; dashed = voltage untagged (never hidden); OSM coverage varies by country");
      } catch { setStatus("powergrid_southamerica", "error"); }
    } else {
      removeGrid("powergrid_southamerica_src");
      setStatus("powergrid_southamerica", "off");
    }

    // "Europe Power Grid (all countries)" master -> ONE continental tile merged
    // from all 48 Geofabrik Europe extracts (OSM, ODbL). Same voltage-classed
    // rendering. Russia excluded this wave (own extract, later wave).
    if (enabled.powergrid_europe) {
      try {
        setStatus("powergrid_europe", "loading");
        addGrid("powergrid_europe_src", "power_europe.pmtiles");
        setStatus("powergrid_europe", "active", undefined,
          "Entire Europe grid — 48 countries/territories (OSM, ODbL): voltage-classed; dashed = voltage untagged (never hidden); overview fidelity (z8) — per-country toggles carry full detail; Russia excluded (own extract, later wave)");
      } catch { setStatus("powergrid_europe", "error"); }
    } else {
      removeGrid("powergrid_europe_src");
      setStatus("powergrid_europe", "off");
    }

    // "Asia Power Grid" master -> ONE continental tile (37 regions incl.
    // Russia; OSM, ODbL) at z8 overview fidelity, served from R2 through the
    // same-origin proxy (first continent too large for committed repo tiles).
    if (enabled.powergrid_asia) {
      try {
        setStatus("powergrid_asia", "loading");
        addGrid("powergrid_asia_src", "power_asia.pmtiles");
        setStatus("powergrid_asia", "active", undefined,
          "Entire Asia grid — 37 countries/regions incl. Russia (OSM, ODbL): voltage-classed; dashed = voltage untagged (never hidden); overview fidelity (z8) — per-country toggles carry full detail");
      } catch { setStatus("powergrid_asia", "error"); }
    } else {
      removeGrid("powergrid_asia_src");
      setStatus("powergrid_asia", "off");
    }

    // HIFLD — AUTHORITATIVE national transmission lines (DHS / Oak Ridge National
    // Lab; EIA defers to it). Public-domain surveyed vector data, 69–765 kV — not
    // ML, no generalization problem. Lines carry no `power` tag (all transmission),
    // so classify by voltage only; no substation/plant here. Voltage normalized
    // kV->V at ingest so the same class thresholds apply.
    const hSrc = "powergrid_hifld";
    const hIDS = [`${hSrc}-hv`, `${hSrc}-mv`, `${hSrc}-low`, `${hSrc}-unknown`];
    if (enabled.powergrid_hifld) {
      try {
        setStatus("powergrid_hifld", "loading");
        if (!map.getSource(hSrc)) {
          map.addSource(hSrc, {
            type: "vector",
            url: `pmtiles://${window.location.origin}${tilePath("power_hifld.pmtiles")}`,
            attribution: "HIFLD — U.S. DHS / Oak Ridge National Laboratory (public domain)",
          } as any);
        }
        add({ id: `${hSrc}-unknown`, type: "line", source: hSrc, "source-layer": "power",
              minzoom: 4, filter: ["<", V, 0],
              paint: { "line-color": "rgba(216,180,254,0.7)", "line-width": 0.9, "line-dasharray": [2, 2] } });
        add({ id: `${hSrc}-low`, type: "line", source: hSrc, "source-layer": "power",
              minzoom: 6, filter: ["all", [">=", V, 0], ["<", V, 100000]],
              paint: { "line-color": "rgba(148,163,184,0.7)", "line-width": 0.8 } });
        add({ id: `${hSrc}-mv`, type: "line", source: hSrc, "source-layer": "power",
              minzoom: 4, filter: ["all", [">=", V, 100000], ["<", V, 230000]],
              paint: { "line-color": "rgba(56,189,248,0.85)",
                       "line-width": ["interpolate", ["linear"], ["zoom"], 4, 0.7, 12, 2.2] } });
        add({ id: `${hSrc}-hv`, type: "line", source: hSrc, "source-layer": "power",
              filter: [">=", V, 230000],
              paint: { "line-color": "rgba(250,204,21,1)",
                       "line-width": ["interpolate", ["linear"], ["zoom"], 3, 1.1, 12, 3.2] } });
        gridDetach.push(attachLayerInteractions(map,
          [`${hSrc}-hv`, `${hSrc}-mv`, `${hSrc}-low`, `${hSrc}-unknown`], (e: any) => {
            const f = e.features?.[0]; if (!f) return;
            const v = Number(f.properties.voltage);
            const vl = (isFinite(v) && v > 0) ? `${Math.round(v / 1000).toLocaleString()} kV` : "voltage untagged";
            setDetail({
              kind: "transmission",
              title: "Transmission line",
              subtitle: vl,
              body: "Part of the authoritative U.S. transmission tier (69–765 kV).\n\n" +
                    "HIFLD authoritative (U.S. DHS / Oak Ridge National Laboratory, public domain).",
            });
          }));
        setStatus("powergrid_hifld", "active", undefined,
          "US transmission — HIFLD authoritative (DHS / Oak Ridge Nat'l Lab, public domain): 69–765 kV, voltage-classed; dashed = voltage untagged — tap a line for its voltage");
      } catch { setStatus("powergrid_hifld", "error"); }
    } else {
      try { hIDS.forEach((id) => { if (map.getLayer(id)) map.removeLayer(id); }); if (map.getSource(hSrc)) map.removeSource(hSrc); } catch {}
      setStatus("powergrid_hifld", "off");
    }

    // HIFLD — AUTHORITATIVE national substations (75,328 points, ≥69 kV; DHS/ORNL,
    // public domain). Rendered as circle markers, sized by zoom.
    const sSrc = "powergrid_hifld_sub";
    if (enabled.powergrid_hifld_sub) {
      try {
        setStatus(sSrc, "loading");
        if (!map.getSource(sSrc)) {
          map.addSource(sSrc, {
            type: "vector",
            url: `pmtiles://${window.location.origin}${tilePath("power_hifld_sub.pmtiles")}`,
            attribution: "HIFLD — U.S. DHS / Oak Ridge National Laboratory (public domain)",
          } as any);
        }
        if (!map.getLayer(`${sSrc}-pt`)) {
          map.addLayer({
            id: `${sSrc}-pt`, type: "symbol", source: sSrc, "source-layer": "subs", minzoom: 6,
            layout: {
              "icon-image": "vt-substation",
              "icon-size": ["interpolate", ["linear"], ["zoom"], 6, 0.4, 10, 0.62, 14, 0.85],
              "icon-allow-overlap": false,       // declutter at low zoom (collision cull)
            },
            paint: {
              "icon-color": "#fbbf24",
              "icon-halo-color": "rgba(5,10,19,0.92)", "icon-halo-width": 1.1,
            },
          } as any, firstMarker?.id);
        }
        gridDetach.push(attachLayerInteractions(map, `${sSrc}-pt`, (e: any) => {
          const f = e.features?.[0]; if (!f) return; const p = f.properties;
          const kv = (p.maxvolt != null && p.maxvolt !== "") ? `${Number(p.maxvolt).toLocaleString()} kV max` : "voltage n/a";
          setDetail({
            kind: "substation",
            title: p.name || "Substation",
            subtitle: `${kv}${p.type ? ` · ${p.type}` : ""}`,
            body: `${p.state ? `State: ${p.state}\n` : ""}` +
                  `\nHIFLD authoritative (U.S. DHS / Oak Ridge National Laboratory, public domain).`,
          });
        }));
        setStatus(sSrc, "active", undefined,
          "US substations — HIFLD authoritative (DHS / Oak Ridge Nat'l Lab, public domain): 75,328 sites, ≥69 kV — tap for details");
      } catch { setStatus(sSrc, "error"); }
    } else {
      try { if (map.getLayer(`${sSrc}-pt`)) map.removeLayer(`${sSrc}-pt`); if (map.getSource(sSrc)) map.removeSource(sSrc); } catch {}
      setStatus(sSrc, "off");
    }

    // HIFLD — AUTHORITATIVE national power plants (11,810 generating stations;
    // DHS/ORNL, sourced from EIA-860, public domain). Rendered as FUEL-TYPE
    // SDF icons (solar/wind/gas/coal/hydro/nuclear/oil/biomass/other), tinted to
    // the shared fuel palette — the generation type readable at a glance. Click
    // any plant for name, fuel, capacity (MW), operator, and status.
    const pSrc = "powergrid_hifld_plants";
    if (enabled.powergrid_hifld_plants) {
      try {
        setStatus(pSrc, "loading");
        if (!map.getSource(pSrc)) {
          map.addSource(pSrc, {
            type: "vector",
            url: `pmtiles://${window.location.origin}${tilePath("power_hifld_plants.pmtiles")}`,
            attribution: "HIFLD — U.S. DHS / Oak Ridge National Laboratory (public domain), from EIA-860",
          } as any);
        }
        if (!map.getLayer(`${pSrc}-pt`)) {
          map.addLayer({
            id: `${pSrc}-pt`, type: "symbol", source: pSrc, "source-layer": "plants", minzoom: 3,
            layout: {
              // fuel-type silhouette (solar/wind/gas/coal/hydro/nuclear/oil/
              // biomass/other) — the generation type readable at a glance
              "icon-image": fuelIcon,
              // grows with zoom; ≥500 MW plants render a touch larger
              "icon-size": ["interpolate", ["linear"], ["zoom"],
                3, ["case", [">=", ["coalesce", ["to-number", ["get", "mw"], 0], 0], 500], 0.42, 0.3],
                8, ["case", [">=", ["coalesce", ["to-number", ["get", "mw"], 0], 0], 500], 0.72, 0.5],
                13, ["case", [">=", ["coalesce", ["to-number", ["get", "mw"], 0], 0], 500], 1.0, 0.72]],
              "icon-allow-overlap": false,       // declutter at low zoom (collision cull)
            },
            paint: {
              "icon-color": fuelColor,
              "icon-halo-color": "rgba(5,10,19,0.92)", "icon-halo-width": 1.2,
            },
          } as any, firstMarker?.id);
        }
        gridDetach.push(attachLayerInteractions(map, `${pSrc}-pt`, (e: any) => {
          const f = e.features?.[0]; if (!f) return; const p = f.properties;
          const canon = EIA_FUEL_TO_CANON[p.fuel] || "other";
          const fuelLabel = EIA_FUEL_LABEL[p.fuel] || POWER_FUEL_LABEL[canon] || p.fuel || "Unknown fuel";
          const mw = (p.mw != null && p.mw !== "") ? `${Number(p.mw).toLocaleString()} MW` : "capacity n/a";
          // dossier parity fix (2026-07-14, filed PRODUCT-DEBT 2026-07-09): this
          // layer never called fetchDossier — every other clickable layer does
          // (aircraft/trains/fires/gauges/quakes/buoys all pass entityId:null +
          // lat/lon for "nearest_sites"+hazards enrichment, per fetchDossier's own
          // doc comment). HIFLD plants have no entity-graph node of their own
          // (entityGraph.ts's facility:plant:N ids are built from the WRI GPPD
          // array only). entityId stays null here because no reliable row-level
          // WRI<->HIFLD id crosswalk exists — NOT because HIFLD is expected to
          // eventually replace WRI as entityGraph.ts's source: re-checked
          // 2026-09-26 (research/open_questions.md PRODUCT-DEBT entry) and WRI is
          // now the larger, more recently refreshed registry of the two (14,428
          // EIA-860-supplemented plants vs. HIFLD's static ~2022-vintage 11,810),
          // so that migration is no longer the presumed direction. lat/lon alone
          // still surfaces the location-dossier hazard/nearest-site section.
          const dossierKey = `plant_hifld:${e.lngLat?.lat},${e.lngLat?.lng}:${Date.now()}`;
          setDetail({
            kind: "powerplant",
            title: p.name || "Power plant",
            subtitle: `${fuelLabel} · ${mw}`,
            // design 1g chip row: TYPE · CAP MW · STATE · STATUS (EIA-860)
            stats: [
              { label: "Type", value: String(fuelLabel).replace(/ plant$/i, "") },
              { label: "Cap MW", value: (p.mw != null && p.mw !== "") ? Number(p.mw).toLocaleString() : "—" },
              { label: "State", value: p.state || "—" },
              { label: "Status", value: STATUS_LABEL[p.status] || p.status || "—" },
            ],
            sourceTag: "EIA-860",
            body: `${p.operator ? `Operator: ${p.operator}\n` : ""}` +
                  `${p.state ? `State: ${p.state}\n` : ""}` +
                  `${p.status ? `Status: ${STATUS_LABEL[p.status] || p.status}\n` : ""}` +
                  // per-plant position honesty (HIFLD VAL_METHOD; mirrors the WRI
                  // layer's convention) — user report: a wind-plant icon sat on a
                  // house; registry-reported points can mark the plant's
                  // registered address rather than the equipment itself.
                  `${p.val === "IMAGERY" ? "Position imagery-verified (HIFLD).\n"
                    : p.val === "IMAGERY/OTHER" ? "Position verified against imagery/other sources (HIFLD).\n"
                    : p.val === "OTHER" ? "Position verified by a non-imagery source (HIFLD).\n"
                    : "Position registry-reported (EIA-860), unverified — the point may mark the plant's registered address rather than the equipment.\n"}` +
                  `\nHIFLD authoritative (U.S. DHS / Oak Ridge National Laboratory, public domain; from EIA-860).`,
            dossierKey,
          });
          fetchDossier(dossierKey, null, e.lngLat?.lat, e.lngLat?.lng);
        }));
        setStatus(pSrc, "active", undefined,
          "US power plants — HIFLD authoritative (DHS / Oak Ridge Nat'l Lab, public domain; EIA-860): 11,810 stations, fuel-typed icons — tap for details");
      } catch { setStatus(pSrc, "error"); }
    } else {
      try { if (map.getLayer(`${pSrc}-pt`)) map.removeLayer(`${pSrc}-pt`); if (map.getSource(pSrc)) map.removeSource(pSrc); } catch {}
      setStatus(pSrc, "off");
    }

    // individual per-state layers (each its own toggle, independent of the master)
    POWER_STATES.forEach((st) => {
      const src = `powergrid_${st.code}`;
      if (!enabled[src]) { removeGrid(src); setStatus(src, "off"); return; }
      try {
        setStatus(src, "loading");
        addGrid(src, st.file);
        setStatus(src, "active", undefined,
          `${st.name} — OSM community grid (ODbL): voltage-classed; dashed = voltage untagged (never hidden); no CEII/underground detail`);
      } catch { setStatus(src, "error"); }
    });
    // Canada per-province/territory layers (each its own toggle, like the US states)
    CANADA_PROVINCES.forEach((pr) => {
      const src = `powergrid_${pr.code}`;
      if (!enabled[src]) { removeGrid(src); setStatus(src, "off"); return; }
      try {
        setStatus(src, "loading");
        addGrid(src, pr.file);
        setStatus(src, "active", undefined,
          `${pr.name} — OSM community grid (ODbL): voltage-classed; dashed = voltage untagged (never hidden)`);
      } catch { setStatus(src, "error"); }
    });
    // South America per-country layers (each its own toggle, like Canada)
    SA_COUNTRIES.forEach((co) => {
      const src = `powergrid_${co.code}`;
      if (!enabled[src]) { removeGrid(src); setStatus(src, "off"); return; }
      try {
        setStatus(src, "loading");
        addGrid(src, co.file);
        setStatus(src, "active", undefined,
          `${co.name} — OSM community grid (ODbL): voltage-classed; dashed = voltage untagged (never hidden); OSM coverage varies by country`);
      } catch { setStatus(src, "error"); }
    });
    // Europe per-country layers (each its own toggle, like Canada/South America)
    EU_COUNTRIES.forEach((co) => {
      const src = `powergrid_${co.code}`;
      if (!enabled[src]) { removeGrid(src); setStatus(src, "off"); return; }
      try {
        setStatus(src, "loading");
        addGrid(src, co.file);
        setStatus(src, "active", undefined,
          `${co.name} — OSM community grid (ODbL): voltage-classed; dashed = voltage untagged (never hidden)`);
      } catch { setStatus(src, "error"); }
    });
    // Asia per-country layers (R2-served via the same-origin proxy)
    AS_COUNTRIES.forEach((co) => {
      const src = `powergrid_${co.code}`;
      if (!enabled[src]) { removeGrid(src); setStatus(src, "off"); return; }
      try {
        setStatus(src, "loading");
        addGrid(src, co.file);
        setStatus(src, "active", undefined,
          `${co.name} — OSM community grid (ODbL): voltage-classed; dashed = voltage untagged (never hidden); OSM coverage varies by country`);
      } catch { setStatus(src, "error"); }
    });
    // scales to N states: re-run when the master OR any per-state grid flag flips
    // (derived key below), so adding a state needs no new dependency wiring.
    // Detach every click/hover handler on cleanup so they don't stack across
    // toggle cycles (mapInteractions contract — BUG 4 discipline).
    return () => { gridDetach.forEach((d) => d()); };
  }, [powerGridKey, mapReady, setStatus]);

  // ── submarine cables (RAW; OpenStreetMap seamark:type=cable_submarine + parent
  // relations, © OpenStreetMap contributors, ODbL; Wikidata facts, CC0, joined by
  // explicit tag only — compiled by scripts/submarine_cables_build.py). Static
  // committed GeoJSON fetched only when the layer is on (zero cost when off).
  // Colour = cable type decoded from catalogued tags, dash = lifecycle status;
  // layer defs, legend table and card live in lib/submarineCables.ts. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.submarine_cables) {
      removeCableLayers(map);
      setStatus("submarine_cables", "off");
      return;
    }
    setStatus("submarine_cables", "loading");
    const cableDetach: Array<() => void> = [];
    const cleanup = runResilientLoad(
      async (signal) => {
        const r = await fetch("/cables/submarine_cables.json", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted) return;
        const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
        addCableLayers(map, d, firstMarker?.id);
        // cables our OSM source lacks, drawn as approximate dashed paths (their own file; the layer works without it)
        const ra = await fetch("/cables/submarine_cables_approx.json", { signal }).catch(() => null);
        const a = ra && ra.ok ? await ra.json().catch(() => null) : null;
        if (signal.aborted) return;
        if (a) addCableApproxLayer(map, a, firstMarker?.id);
        // publicly reported faults (lib/cableFaults.ts): markers where the source names a place, rows on cable cards
        const rf = await fetch("/cables/cable_faults.json", { signal }).catch(() => null);
        const faults: FaultDoc | null = rf && rf.ok ? await rf.json().catch(() => null) : null;
        if (signal.aborted) return;
        if (faults) addFaultLayer(map, faults);
        const doc: CableDoc = { systems: d?.systems, groups: d?.groups, wikidata: { ...(a?.wikidata || {}), ...(d?.wikidata || {}) }, country_iso: d?.country_iso, faults: faults?.faults };
        // a section-end symbol carries only its way id: the card reads that way's own properties
        const byId = new Map<number, Record<string, unknown>>((d?.features || []).map((f: { properties: Record<string, unknown> }) => [Number(f.properties.id), f.properties]));
        cableDetach.push(attachLayerInteractions(map, [...Object.values(CABLE_LAYER_IDS), ...(a ? [CABLE_APPROX_LAYER_ID] : []), ...(faults ? [FAULT_LAYER_ID] : []), CABLE_END_LAYER_ID], (e: any) => {
          const f = e.features?.[0]; if (!f) return;
          if (f.layer?.id === FAULT_LAYER_ID) { const fc = faultDetail(f.properties.fid, faults); if (fc) setDetail({ kind: "cable", ...fc }); return; }
          const props = f.layer?.id === CABLE_END_LAYER_ID ? byId.get(Number(f.properties.id)) : f.properties;
          if (props) setDetail({ kind: "cable", ...cableDetail(props as CableProps, doc) });
        }));
        setStatus("submarine_cables", "active", (d?.features?.length || 0) + (a?.features?.length || 0), withDatasetAge(cableStatusNote({ ...d, approximate_cables: a?.count }) + faultStatusNote(faults), "submarine_cables"));
      },
      (failures) => setStatus("submarine_cables", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { cleanup(); cableDetach.forEach((d) => d()); };
  }, [enabled.submarine_cables, mapReady, setStatus]);

  // ── offshore oil and gas platforms (RAW; BOEM US Gulf register, Norwegian
  // Offshore Directorate fixed facilities (NLOD), OpenStreetMap (ODbL), compiled by
  // scripts/offshore_platforms_build.py). Static committed GeoJSON fetched only when
  // the layer is on; one symbol layer (structure type) tinted by status; layer def,
  // legend tables and card in lib/offshorePlatforms.ts. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.offshore_platforms) {
      removePlatformLayer(map);
      setStatus("offshore_platforms", "off");
      return;
    }
    setStatus("offshore_platforms", "loading");
    const detach: Array<() => void> = [];
    const cleanup = runResilientLoad(
      async (signal) => {
        const r = await fetch("/platforms/offshore_platforms.json", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted) return;
        addPlatformLayer(map, d);
        detach.push(attachLayerInteractions(map, PLATFORM_LAYER_ID, (e: { features?: Array<{ properties: PlatformProps }> }) => {
          const f = e.features?.[0]; if (!f) return;
          setDetail({ kind: "platform", ...platformDetail(f.properties) });
        }));
        setStatus("offshore_platforms", "active", d?.features?.length, withDatasetAge(platformStatusNote(d), "offshore_platforms"));
      },
      (failures) => setStatus("offshore_platforms", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { cleanup(); detach.forEach((x) => x()); };
  }, [enabled.offshore_platforms, mapReady, setStatus]);

  // ── oil and gas pipelines (RAW; US EIA pipeline layers, Norwegian Offshore
  // Directorate transport pipelines (NLOD), OpenStreetMap (ODbL), compiled by
  // scripts/pipelines_build.py into zoom-gated PMTiles: trunk lines from z0, local
  // lines from z7). One draped LINE layer, data-driven colour/width/dash; layer def,
  // legend table and card in lib/pipelines.ts. Zero cost when off. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.pipelines) {
      removePipelineLayer(map);
      setStatus("pipelines", "off");
      return;
    }
    setStatus("pipelines", "loading");
    const detach: Array<() => void> = [];
    const cleanup = runResilientLoad(
      async (signal) => {
        const r = await fetch(tilePath("pipelines.meta.json"), { signal });
        if (!r.ok) throw new Error(String(r.status));
        const meta = await r.json();
        if (signal.aborted) return;
        addPipelineLayer(map, `${window.location.origin}${tilePath(PIPELINE_TILES)}`, PIPELINE_TILES_ARE_CONTRACT);
        detach.push(attachLayerInteractions(map, PIPELINE_LAYER_ID, (e: { features?: Array<{ properties: PipeProps }> }) => {
          const f = e.features?.[0]; if (!f) return;
          setDetail({ kind: "pipeline", ...pipelineDetail(f.properties) });
        }));
        setStatus("pipelines", "active", meta?.summary?.count, withDatasetAge(pipelineStatusNote(meta), "pipelines"));
      },
      (failures) => setStatus("pipelines", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { cleanup(); detach.forEach((x) => x()); };
  }, [enabled.pipelines, mapReady, setStatus]);

  // ── weather radar (RAW; NOAA nowCOAST WMS — geospatial Tier-1(b), licensing
  // register 2026-07-04: public domain, no key, US-only. Honest gap stated in
  // the registry: no free lawful GLOBAL radar exists; global temp/wind fields
  // activate later if the human sets the OpenWeatherMap key. Tiles refresh on
  // a 5-min bucket — radar mosaics update every ~4-10 min upstream.) ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.weather) {
      try {
        if (map.getLayer("weather-radar")) map.removeLayer("weather-radar");
        if (map.getSource("weather-radar")) map.removeSource("weather-radar");
      } catch {}
      setStatus("weather", "off");
      return;
    }
    const radarTiles = (bucket: number) =>
      "https://nowcoast.noaa.gov/geoserver/observations/weather_radar/ows" +
      "?service=WMS&version=1.3.0&request=GetMap&layers=base_reflectivity_mosaic" +
      "&styles=&format=image/png&transparent=true&crs=EPSG:3857" +
      "&bbox={bbox-epsg-3857}&width=256&height=256&_t=" + bucket;
    const bucketNow = () => Math.floor(Date.now() / 300_000);
    try {
      if (!map.getSource("weather-radar")) {
        map.addSource("weather-radar", {
          type: "raster", tiles: [radarTiles(bucketNow())], tileSize: 256,
          attribution: "NOAA/NWS radar (nowCOAST)",
        } as any);
        const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
        map.addLayer({
          id: "weather-radar", type: "raster", source: "weather-radar",
          paint: { "raster-opacity": opacityOf("weather") / 100 },
        } as any, firstMarker?.id);
      }
      setStatus("weather", "active", undefined, "US radar mosaic (NOAA nowCOAST) · refreshes ~5 min · US-only — no free lawful global radar exists");
    } catch {
      setStatus("weather", "error");
    }
    const iv = window.setInterval(() => {
      try {
        const src: any = map.getSource("weather-radar");
        if (src?.setTiles) src.setTiles([radarTiles(bucketNow())]);
      } catch {}
    }, 300_000);
    return () => { window.clearInterval(iv); };
  }, [enabled.weather, mapReady, setStatus]);

  // ── places & labels (RAW discovery layer; our OWN vector tile built from the
  // GeoNames gazetteer, CC-BY — countries, states, cities/towns, ISLANDS, seas
  // & bays as named points. Zoom-tiered via a per-feature rank `r` (label shows
  // once zoom >= r) so the world reads at every scale without clutter. Click a
  // label to see what it is. Ownable + storeable (unlike Google labels); this
  // is "know what you're looking at" for discovery. Photorealistic 3D imagery
  // of a place stays the separate Google 3D Tiles path at deep zoom.) ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    const IDS = ["places-water", "places-admin", "places-city", "places-dot"];
    if (!enabled.places) {
      try {
        IDS.forEach((id) => { if (map.getLayer(id)) map.removeLayer(id); });
        if (map.getSource("places")) map.removeSource("places");
      } catch {}
      setStatus("places", "off");
      return;
    }
    try {
      if (!map.getSource("places")) {
        map.addSource("places", {
          type: "vector",
          url: `pmtiles://${window.location.origin}${tilePath("places.pmtiles")}`,
          attribution: "Place data © GeoNames (CC BY 4.0)",
        } as any);
      }
      const showByZoom = ["<=", ["to-number", ["get", "r"], 9], ["zoom"]] as any;
      // small dot for populated places (cities/towns), so a place reads even
      // before its label declutters in
      if (!map.getLayer("places-dot")) {
        map.addLayer({
          id: "places-dot", type: "circle", source: "places", "source-layer": "places",
          filter: ["all", showByZoom, ["==", ["get", "kind"], "city"]],
          paint: {
            "circle-radius": ["interpolate", ["linear"], ["zoom"], 3, 1.2, 10, 3],
            "circle-color": "rgba(226,232,240,0.9)",
            "circle-stroke-color": "rgba(8,12,20,0.9)", "circle-stroke-width": 0.6,
          },
        } as any);
      }
      const labelBase = {
        type: "symbol", source: "places", "source-layer": "places",
        layout: {
          "text-field": ["get", "name"],
          "text-font": ["Open Sans Semibold"],
          "text-size": ["interpolate", ["linear"], ["zoom"],
            2, ["match", ["get", "kind"], "country", 13, "water", 11, 9],
            8, ["match", ["get", "kind"], "country", 16, "water", 13, 12]],
          "text-max-width": 8,
          "text-offset": [0, 0.6],
          "text-allow-overlap": false,
        },
      };
      const paintFor = (color: string, halo = "rgba(3,7,13,0.95)") => ({
        "text-color": color, "text-halo-color": halo, "text-halo-width": 1.3,
      });
      // water (italic-ish blue), admin (countries/states), cities — three passes
      // so styling differs by kind; each gated by the zoom rank.
      if (!map.getLayer("places-water")) {
        map.addLayer({ id: "places-water", ...labelBase,
          filter: ["all", showByZoom, ["==", ["get", "kind"], "water"]],
          paint: paintFor("rgba(125,211,252,0.95)") } as any);
      }
      if (!map.getLayer("places-admin")) {
        map.addLayer({ id: "places-admin", ...labelBase,
          filter: ["all", showByZoom, ["match", ["get", "kind"], ["country", "state"], true, false]],
          paint: paintFor("rgba(248,250,252,1)") } as any);
      }
      if (!map.getLayer("places-city")) {
        map.addLayer({ id: "places-city", ...labelBase,
          filter: ["all", showByZoom, ["match", ["get", "kind"], ["city", "island"], true, false]],
          paint: paintFor("rgba(226,232,240,0.98)") } as any);
      }
      // click any label -> "what is this place"
      placesDetach.current?.();
      placesDetach.current = attachLayerInteractions(map, ["places-city", "places-admin", "places-water"], (e: any) => {
        const f = e.features?.[0]; if (!f) return; const p = f.properties;
        const KIND: Record<string, string> = { country: "Country", state: "State / province", city: "City / town", island: "Island", water: "Sea / bay" };
        setDetail({
          kind: "place",
          title: p.name || "Place",
          subtitle: `${KIND[p.kind] || p.kind}${p.cc ? ` · ${p.cc}` : ""}`,
          body: `${p.pop && Number(p.pop) > 0 ? `Population: ${Number(p.pop).toLocaleString()}\n` : ""}` +
                `\nPlace reference — GeoNames (CC BY 4.0). Names/coordinates as gazetteered, not survey-grade.`,
        });
      });
      setStatus("places", "active", undefined,
        "Places & labels (GeoNames, CC BY) — countries, cities, islands, seas; zoom in for more, tap a name to see what it is");
    } catch { setStatus("places", "error"); }
    return () => { placesDetach.current?.(); placesDetach.current = null; };
  }, [enabled.places, mapReady, setStatus]);

  // ── sampled weather grid: fetch when arrows or labels are wanted;
  // refetch on pan (debounced) + 10-min interval; stale beats spinner ──
  useEffect(() => {
    const map = mapRef.current;
    const want = (enabled.weather_wind && windArrows) || (enabled.weather_temp && tempLabels);
    if (!want || !map || !mapReady) { setWxGrid(null); return; }
    let stop = false;
    let debounce: number | undefined;
    const load = async () => {
      try {
        const b = map.getBounds();
        const r = await fetch(`/api/data/weather/grid?bbox=${b.getSouth().toFixed(2)},${b.getWest().toFixed(2)},${b.getNorth().toFixed(2)},${b.getEast().toFixed(2)}`);
        if (!r.ok) return;
        const d = await r.json();
        if (!stop) setWxGrid(d);
      } catch {}
    };
    const onMove = () => { window.clearTimeout(debounce); debounce = window.setTimeout(load, 600); };
    load();
    map.on("moveend", onMove);
    const iv = pollWhenVisible(load, 10 * 60_000, { whileHidden: true });
    return () => { stop = true; iv(); window.clearTimeout(debounce); try { map.off("moveend", onMove); } catch {} };
  }, [enabled.weather_wind, enabled.weather_temp, windArrows, tempLabels, mapReady]);

  // ── wind arrows layer (static grid — redraws on pan; no animation by
  // design: phone budget over spectacle) ──
  useEffect(() => {
    const map = mapRef.current;
    const on = enabled.weather_wind && windArrows && wxGrid?.points?.length;
    if (!map || !mapReady) return;
    if (!on) {
      try {
        if (map.getLayer("wx-wind-arrows")) map.removeLayer("wx-wind-arrows");
        if (map.getSource("wx-grid-wind")) map.removeSource("wx-grid-wind");
      } catch {}
      return;
    }
    const fc = {
      type: "FeatureCollection",
      features: (wxGrid.points as any[])
        .filter((p) => p.wd != null && p.ws != null)
        .map((p) => ({
          type: "Feature",
          geometry: { type: "Point", coordinates: [p.lo, p.la] },
          properties: {
            rot: (p.wd + 180) % 360,             // OWM reports FROM-direction; arrow points TO
            kts: Math.round((p.ws || 0) * 1.944),
            sz: Math.max(0.45, Math.min(1.0, 0.45 + (p.ws || 0) / 25)),
          },
        })),
    };
    try {
      const src: any = map.getSource("wx-grid-wind");
      if (src) src.setData(fc as any);
      else {
        map.addSource("wx-grid-wind", { type: "geojson", data: fc as any } as any);
        map.addLayer({
          id: "wx-wind-arrows", type: "symbol", source: "wx-grid-wind",
          layout: {
            "icon-image": "vt-wind-arrow",
            "icon-rotate": ["get", "rot"],       // always-numeric (MapLibre lesson)
            "icon-size": ["get", "sz"],
            // Arrow + kt text are ONE unit, fully outside the collision
            // pass in BOTH directions (never hidden, never reserving
            // space). REPAIR 2026-07-05: temp value-labels sample the
            // same grid points and, sitting higher in the style, won
            // placement — the arrow/kt pair got collision-split (arrows
            // vanished, orphaned kt survived). Density stays bounded by
            // the server-side sampled grid, so opting out of declutter
            // is safe; the temp label offset (see wx-temp-labels) does
            // the visual dodge at shared points.
            "icon-allow-overlap": true,
            "icon-ignore-placement": true,
            "text-field": ["concat", ["to-string", ["get", "kts"]], " kt"],
            "text-font": ["Open Sans Semibold"],
            "text-size": 9.5,
            "text-offset": [0, 1.3],
            "text-anchor": "top",
            "text-allow-overlap": true,
            "text-ignore-placement": true,
          },
          paint: {
            "icon-color": "#eef3fb",
            "icon-halo-color": "rgba(5,10,19,0.95)",
            "icon-halo-width": 1.2,
            "text-color": "#b3c2d8",
            "text-halo-color": "rgba(5,10,19,0.95)",
            "text-halo-width": 1.1,
          },
        } as any);
      }
    } catch {}
  }, [wxGrid, enabled.weather_wind, windArrows, mapReady]);

  // ── temperature value labels (°F default, °C toggle) ──
  useEffect(() => {
    const map = mapRef.current;
    const on = enabled.weather_temp && tempLabels && wxGrid?.points?.length;
    if (!map || !mapReady) return;
    if (!on) {
      try {
        if (map.getLayer("wx-temp-labels")) map.removeLayer("wx-temp-labels");
        if (map.getSource("wx-grid-temp")) map.removeSource("wx-grid-temp");
      } catch {}
      return;
    }
    const fc = {
      type: "FeatureCollection",
      features: (wxGrid.points as any[])
        .filter((p) => p.tc != null)
        .map((p) => ({
          type: "Feature",
          geometry: { type: "Point", coordinates: [p.lo, p.la] },
          properties: { lbl: tempUnitF ? `${Math.round(p.tc * 9 / 5 + 32)}°F` : `${Math.round(p.tc)}°C` },
        })),
    };
    try {
      const src: any = map.getSource("wx-grid-temp");
      if (src) src.setData(fc as any);
      else {
        map.addSource("wx-grid-temp", { type: "geojson", data: fc as any } as any);
        map.addLayer({
          id: "wx-temp-labels", type: "symbol", source: "wx-grid-temp",
          layout: {
            "text-field": ["get", "lbl"],
            "text-font": ["Open Sans Semibold"],
            "text-size": 11,
            // Shares grid points with the wind arrows: temp reads ABOVE
            // the point, arrow + kt read at/below it (kt offset [0,1.3]).
            // Still declutters against ITSELF at low zoom (allow-overlap
            // stays false) — the arrows layer ignores placement, so the
            // two never contend.
            "text-anchor": "bottom",
            "text-offset": [0, -1.2],
            "text-allow-overlap": false,
          },
          paint: {
            "text-color": "#eef3fb",
            "text-halo-color": "rgba(5,10,19,0.95)",
            "text-halo-width": 1.4,
          },
        } as any);
      }
    } catch {}
  }, [wxGrid, enabled.weather_temp, tempLabels, tempUnitF, mapReady]);

  // ── OpenWeatherMap GLOBAL weather fields (temp/wind) — Tier-1(b) global
  // half, unblocked when the human set OPENWEATHERMAP_KEY (2026-07-04).
  // Tiles come through OUR proxy (/api/data/wxtile) so the key stays
  // server-side and the 60-calls/min free budget is shared-cache bounded.
  // FRESH-KEY RULE (human directive): while OWM activates a new key (~2h,
  // upstream 401), the status is "activating" -> shown as LOADING with a
  // retry note and re-probed every 10 min — never an error state. ──
  useEffect(() => {
    const map = mapRef.current;
    const FIELDS: Array<{ id: "weather_temp" | "weather_wind"; owm: string }> = [
      { id: "weather_temp", owm: "temp_new" },
      { id: "weather_wind", owm: "wind_new" },
    ];
    const anyOn = FIELDS.some((f) => enabled[f.id]);
    const removeField = (f: { id: string; owm: string }) => {
      try {
        if (map?.getLayer(`wx-${f.owm}`)) map.removeLayer(`wx-${f.owm}`);
        if (map?.getSource(`wx-${f.owm}`)) map.removeSource(`wx-${f.owm}`);
      } catch {}
    };
    for (const f of FIELDS) if (!enabled[f.id]) { removeField(f); setStatus(f.id, "off"); }
    if (!anyOn) return;
    if (!map || !mapReady) return;
    let stop = false;
    // LAW V ROOT-CAUSE FIX (2026-08-12) — the OpenWeatherMap non-render.
    //
    // These layers are added imperatively, and `setProjection()` (the
    // globe/flat toggle) REBUILDS THE STYLE, which wipes every imperatively
    // added source and layer. This effect's deps don't include anything a
    // style rebuild changes, and nothing listened for `styledata` — so the
    // ONLY thing that re-added them was the 10-minute interval below. Toggle
    // the globe with weather on and the layer vanished for up to ten minutes
    // while the panel still said "active". That is the non-render, and it is
    // not fixable by a retry: the retry IS the ten-minute timer.
    //
    // Presence is now RECONCILED against map state (see needsReconcile) and
    // re-applied on `styledata`. This does not violate Law I: `styledata` is
    // a lifecycle event — the map telling us it threw our layers away — not
    // a camera event, and re-adding is restoration, not animation. The
    // drape-order guard already reconciles on the same event.
    let providerOk = false;
    const ensureField = (f: { id: "weather_temp" | "weather_wind"; owm: string }) => {
      if (!map || !enabled[f.id] || !providerOk) return;
      const sourcePresent = !!map.getSource(`wx-${f.owm}`);
      const layerPresent = !!map.getLayer(`wx-${f.owm}`);
      if (!needsReconcile({ wanted: true, providerOk, sourcePresent, layerPresent })) return;
      try {
        // A half-built pair (source without layer, or vice versa) draws
        // nothing and throws on the next add — tear both down first.
        if (layerPresent) map.removeLayer(`wx-${f.owm}`);
        if (sourcePresent) map.removeSource(`wx-${f.owm}`);
      } catch {}
      try {
        map.addSource(`wx-${f.owm}`, {
          type: "raster",
          tiles: [`/api/data/wxtile/${f.owm}/{z}/{x}/{y}`],
          tileSize: 256, maxzoom: 7,
          attribution: "Weather data © OpenWeatherMap",
        } as any);
        const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
        map.addLayer({
          id: `wx-${f.owm}`, type: "raster", source: `wx-${f.owm}`,
          // registry-native field opacity (default 60%): tiles arrive
          // alpha-amplified from the proxy; the slider owns the blend.
          // Law II.1: a nonzero fade, so a re-add resolves rather than pops.
          paint: { "raster-opacity": opacityOf(f.id) / 100, "raster-fade-duration": RASTER_FADE_MS },
        } as any, firstMarker?.id);
      } catch {}
    };
    // Re-apply after any style rebuild that discarded our layers.
    const onStyleData = () => { if (!stop) for (const f of FIELDS) ensureField(f); };
    map.on("styledata", onStyleData);
    const probe = async () => {
      for (const f of FIELDS) if (enabled[f.id]) setStatus(f.id, "loading");
      try {
        const r = await fetch("/api/data/weather/global/status");
        const d = await r.json();
        if (stop) return;
        providerOk = d.status === "ok";
        if (providerOk) wxFreshness.markFresh(); else wxFreshness.markFailure();
        for (const f of FIELDS) {
          if (!enabled[f.id]) continue;
          if (d.status === "ok") {
            ensureField(f);
            // Law V: every layer surfaces its own data age.
            setStatus(f.id, "active", undefined, `global field · ${wxFreshness.describe()} · Weather data © OpenWeatherMap`);
          } else if (d.status === "awaiting_key") {
            removeField(f);
            setStatus(f.id, "awaiting_key");
          } else if (d.status === "activating") {
            // fresh-key delay is NOT an error: keep it in loading with the
            // retry note; the 10-min interval below re-probes.
            removeField(f);
            setStatus(f.id, "loading", undefined, d.note);
          } else {
            removeField(f);
            setStatus(f.id, "error", undefined, d.note || "upstream error — retrying");
          }
        }
      } catch {
        if (!stop) for (const f of FIELDS) if (enabled[f.id]) setStatus(f.id, "error");
      }
    };
    probe();
    const iv = window.setInterval(probe, 10 * 60_000);
    return () => { stop = true; window.clearInterval(iv); map.off("styledata", onStyleData); };
  }, [enabled.weather_temp, enabled.weather_wind, mapReady, setStatus]);

  // ── generic live-points wiring (aircraft + vessels share the machinery) ──
  const wireLivePoints = useCallback((opts: {
    id: "aircraft" | "vessels";
    intervalMs: number;
    /** round 17 freshness: while this returns true, poll at fastIntervalMs
     *  and send fresh=1 (the server tightens its SWR window per-request) */
    fastWhen?: () => boolean;
    fastIntervalMs?: number;
    /** receives a poll-loop re-arm fn — call to reschedule the pending
     *  timer at the CURRENT fastWhen cadence (repair 2026-08-05). */
    rearmRef?: React.MutableRefObject<(() => void) | null>;
    toFeatures: (d: any) => any[];
    toVectors?: (d: any) => any[];
    onClick: (props: any, lngLat: any) => void;
    iconLayout: any;
    iconPaint: any;
    /** E3 LOD hand-off: cap the 2D symbol layer at this zoom (the 3D
     *  silhouette layer takes over above it — one representation at a time). */
    iconMaxZoom?: number;
    /** E3: fresh-snapshot hook — the caller feeds side renderers (the 3D
     *  aircraft layer) from the same payload the symbols use. */
    onData?: (d: any) => void;
    /** O6-4: display-side payload transform (operator/callsign filtering).
     *  Applied AFTER the delta cursor is recorded (the raw feed stays the
     *  delta unit) and before features/vectors/onData/status — one filter,
     *  every renderer. Must return an honest count/coverage_note. */
    transformData?: (d: any) => any;
    /** Low-zoom render decimation ([REPAIR 2026-07-05] perf 3/3): below
     *  splitZoom draw only features with rank < keepFraction (rank is a
     *  stable per-feature hash set by toFeatures). RENDER-side only — the
     *  source always holds every feature (harness data-richness guard
     *  pins >=9500 in source at 1440), and zooming past splitZoom shows
     *  everything. At the default z3.6 view, 10k overlapping icons were
     *  pure overdraw. */
    lowZoom?: { splitZoom: number; keepFraction: number };
    /** SCREEN-SPACE WRITE CADENCE (2026-12-09, lib/livePoints (d)): the
     *  fastest ground speed this layer plans for. With it set, a poll's
     *  features are written to the source only when its fastest feature
     *  could have moved 2 px since the drawn positions were received (never
     *  held past a minute; a new view, a change of feed state or a jump in
     *  the count is written at once). Unset = every changed poll is written. */
    maxSpeedMps?: number;
    /** DEAD-RECKONING GLIDE (2026-07-18, "planes stopped moving"): between
     *  polls, re-ship the source at stepMs with each row extrapolated along
     *  its BROADCAST velocity (velOf; null = frozen — never a guessed
     *  vector), capped at maxSec then FROZEN (honesty cap — see airGlide).
     *  Runs only in [minZoom, iconMaxZoom) where the motion is visible and
     *  the icons own the map (above, the 3D layer glides in-shader), and
     *  only over rows within the padded viewport — the setData payload
     *  stays a few hundred features, not the full 10k snapshot. Rebuilds
     *  THROUGH toFeatures/toVectors via withRows, so glided symbols and
     *  velocity whiskers can never drift apart. */
    glide?: {
      rows: (d: any) => any[];
      withRows: (d: any, rows: any[]) => any;
      velOf: (row: any) => { dLon: number; dLat: number } | null;
      minZoom: number;
      maxSec: number;
      stepMs: number;
    };
  }) => {
    const map = mapRef.current;
    const { id } = opts;
    let stop = false;
    const srcId = id, layerId = `${id}-sym`, loLayerId = `${id}-sym-lo`, vecSrc = `${id}-vec`, vecLayer = `${id}-veclines`;
    // O6 toggle fix (live report: "click it on and off, the second time the
    // data doesn't load"): every fresh wire starts from a clean slate — no
    // inherited delta cursor, and the FIRST fetch bypasses the browser's
    // HTTP cache (Cache-Control max-age landed in v1.0.340; a cached
    // unchanged/stale body must never decide a fresh mount).
    delete sinceRef.current[id];
    let firstFetch = true;
    // FLIGHT PROGRAM B1: aircraft views wider than 8 coverage discs read the
    // worldwide snapshot (/api/data/aircraft/global), adapted to this feed's
    // row shape — lib/air/globalFeed.ts (abortable; disposed on teardown)
    const airFeed = id === "aircraft" ? createAircraftFeed() : null;

    // Named handlers so teardown can map.off() them — listeners are keyed
    // by layerId string and SURVIVE layer removal; without off(), each
    // toggle cycle stacked another set (N clicks -> N detail cards + N
    // trail fetches). ([REPAIR 2026-07-05] map perf/correctness.)
    const onClickLayer = (e: any) => {
      // aircraft click claim (2026-07-21): a picked 3D plane owns the click
      if (e?.originalEvent?.__vtAirClaim) return;
      const f = e.features?.[0];
      if (f) {
        // feature claim (round 16): a landed live-point click keeps its own
        // card while the deferred click-off handler drops the plane curtain
        try { if (e?.originalEvent) e.originalEvent.__vtFeatClaim = true; } catch {}
        opts.onClick(f.properties, e.lngLat);
      }
    };
    const onEnter = () => { map.getCanvas().style.cursor = "pointer"; };
    const onLeave = () => { map.getCanvas().style.cursor = ""; };

    const teardown = () => {
      stop = true;
      // Clear the delta cursor: a re-enabled layer must fetch a FULL
      // snapshot. With a stale ?since= the server answers {unchanged:true}
      // and the early return skips addSource/addLayer entirely — the layer
      // stays absent until upstream data changes (toggle-repair 2026-07-04,
      // caught by the toggle-consistency battery).
      delete sinceRef.current[id];
      try {
        for (const l of [layerId, loLayerId]) {
          map.off("click", l, onClickLayer);
          map.off("mouseenter", l, onEnter);
          map.off("mouseleave", l, onLeave);
        }
      } catch {}
      try {
        if (map.getLayer(layerId)) map.removeLayer(layerId);
        if (map.getLayer(loLayerId)) map.removeLayer(loLayerId);
        if (map.getLayer(vecLayer)) map.removeLayer(vecLayer);
        if (map.getSource(srcId)) map.removeSource(srcId);
        if (map.getSource(vecSrc)) map.removeSource(vecSrc);
      } catch {}
    };

    // PERF session #2: last successful fetch's coverage + payload, for the
    // redundant-refetch skip and the lazy vector build (see lib/livePoints).
    let lastFetch: FetchFootprint | null = null;
    let lastPayload: any = null;
    let vectorsCurrent = false;
    // glide state: when the current payload's positions were received, the
    // last dt actually shipped (lets the stepper stop once frozen at the
    // cap instead of re-shipping identical frames forever), and whether the
    // last step shipped an empty set (skip repeat empty setDatas — measured
    // at ~2x idle frame cost on an empty viewport under SwiftShader).
    let glideAnchor: number | null = null;
    let lastGlideDt = -1;
    let lastGlideEmpty = false;
    // write cadence (opts.maxSpeedMps): what the source holds (when those
    // positions were received, for which view and feed state), and whether
    // a newer polled payload is being held back from it
    let drawnMark: LiveWriteMark | null = null;
    let heldNewer = false;
    let heldMark: LiveWriteMark | null = null;
    const writeHoldMs = () => {
      try { return liveWriteHoldMs(map.getZoom(), map.getCenter().lat, opts.maxSpeedMps); } catch { return 0; }
    };

    // add-or-update the velocity-vector source/layer from a payload — shared
    // by the tick path (zoom high enough) and the zoomend lazy build.
    const applyVectors = (d: any) => {
      if (!opts.toVectors) return;
      const vfc = { type: "FeatureCollection", features: opts.toVectors(d) };
      const vsrc: any = map.getSource(vecSrc);
      if (vsrc) {
        vsrc.setData(vfc);
      } else {
        map.addSource(vecSrc, { type: "geojson", data: vfc as any });
        map.addLayer({
          id: vecLayer, type: "line", source: vecSrc,
          minzoom: 6,   // vectors are 2px noise at continent zooms and double
                        // the draw load — appear once you zoom into a region
          paint: { "line-color": ["get", "color"], "line-width": 1, "line-opacity": 0.45 },
        }, layerId);
      }
      vectorsCurrent = true;
    };

    // [REPAIR 2026-12-06] WHEN THE POLL MAY ASK AGAIN (lib/pollBackoff.ts).
    // Production 2026-12-04: one session asked this feed every ~2 s for hours
    // while it answered 502 (about 8,800 requests): the catch below said
    // "backing off" and the next timer was armed at the same interval. Now
    // load() reports how the ask ended and cycle() below arms the next one:
    // longer after each failure, never inside a Retry-After, soon after a
    // partial answer, the normal cadence again on the first success.
    const backoff = createPollBackoff();
    const SKIPPED: PollOutcome = { kind: "skipped" };
    // the newest answer that drew: its wall time and count, for the status
    // line while the feed is down (Law V: say how old the drawn data is)
    let lastGoodAt = 0;
    let lastGoodCount = 0;
    // set by an answer that carried rows AND a refresh error (see load)
    let failedWithRows: { count: number; note: string } | null = null;
    /** `newView`: the camera settled on a view the last good answer does not
     *  cover (the camera-settle reload). That is a new question: during a plain
     *  backoff it may ask once at once (at most one per 5 s); during a wait the
     *  server named (Retry-After) it may not. */
    const load = async (newView = false): Promise<PollOutcome> => {
      // Hidden-tab gate ([REPAIR 2026-07-05] map perf): a backgrounded /data
      // tab kept polling aircraft 4x/min. Skip while hidden; the
      // visibilitychange listener below refreshes immediately on return
      // (stale-with-timestamp already covers the gap honestly).
      if (document.hidden) return SKIPPED;
      // PERF session #2: never rebuild mid-gesture — a tick landing during a
      // drag stacked a full parse+setData onto the busiest frames; the
      // moveend debounce below already reloads at settle.
      try { if (map.isMoving()) return SKIPPED; } catch {}
      // a backoff or Retry-After wait is running: the timer and a tab coming
      // back ask nothing; a camera move to an uncovered view asks under its
      // own rule (above). Everyone passes through here.
      if (!(newView ? mayAskForNewView(backoff, Date.now()) : mayPollNow(backoff, Date.now()))) return SKIPPED;
      try {
        const b = map.getBounds();
        // the requested view; the delta cursor is sent only with an ask for
        // the view it was issued for (lib/pollBackoff sinceForView: the
        // server compares `since` by time alone, so a cursor carried into
        // another view could be answered "unchanged" and leave the old
        // view's aircraft drawn)
        const view = `lamin=${b.getSouth().toFixed(2)}&lamax=${b.getNorth().toFixed(2)}&lomin=${b.getWest().toFixed(2)}&lomax=${b.getEast().toFixed(2)}`;
        const cur = sinceRef.current[id];
        const since = sinceForView(cur ? { view: sinceViewRef.current[id] ?? "", since: cur } : null, view);
        const fresh = opts.fastWhen?.() === true ? "&fresh=1" : "";
        const q = `${view}${since ? `&since=${since}` : ""}${fresh}`;
        const bnd = { north: b.getNorth(), south: b.getSouth(), east: b.getEast(), west: b.getWest() };
        let d;
        if (airFeed?.shouldUseGlobal(bnd, map.getZoom())) {
          d = await airFeed.fetchGlobal(bnd, firstFetch); // B1 worldwide snapshot
          if (!("unchanged" in d)) firstFetch = false;
        } else {
          // [REPAIR 2026-10-14] time-boxed: the poll chain awaits this
          // load before re-arming, so a request stuck on a connection that
          // died in a sleep froze the layer until the next pan
          const r = await fetch(`/api/data/${id}?${q}`, {
            ...(firstFetch ? { cache: "reload" as RequestCache } : {}),
            signal: timeoutSignal(LIVE_FETCH_TIMEOUT_MS),
          });
          firstFetch = false;
          if (!r.ok) {
            // the wait the server asked for rides on the error: the Retry-After
            // header, or retry_after_s in the body
            let body: unknown = null;
            try { body = await r.json(); } catch { body = null; } // a 502 from a proxy has no JSON body
            throw new PollHttpError(r.status, retryAfterMs(r.headers.get("retry-after"), body, Date.now()));
          }
          d = await r.json();
        }
        if (stop) return SKIPPED;
        if (d.enabled === false) { setStatus(id, "awaiting_key"); return { kind: "ok" }; }
        if (d.unchanged) {
          // delta says nothing new — but if the layer isn't mounted yet the
          // cursor is stale (fresh mount): drop it so the next tick fetches
          // the full snapshot instead of staying invisible forever.
          if (!map.getSource(srcId)) delete sinceRef.current[id];
          return { kind: "ok" };
        }
        // PARTIAL ANSWER (server contract 2026-12-06): `partial: true` means the
        // view is still being filled. Its rows are drawn now (they carry
        // `stale` and the builder dims them) and the poll asks again after the
        // server's retry_after_ms. The delta cursor is NOT advanced on a
        // partial answer: the re-ask must get the whole view, never
        // "unchanged" against a half-filled one.
        const outcome = outcomeOfAnswer(d, Date.now());
        if (outcome.kind === "ok") { if (d.time != null) { sinceRef.current[id] = String(d.time); sinceViewRef.current[id] = view; } }
        else delete sinceRef.current[id];
        // O6-4: display-side transform (operator filter) — after the delta
        // cursor, before every renderer reads the payload.
        const dd = opts.transformData ? opts.transformData(d) : d;
        // record what this fetch covered (redundant-refetch skip) + keep the
        // payload for the lazy vector build on zoom-in
        try {
          const c = map.getCenter();
          lastFetch = fetchFootprint(c.lat, c.lng, map.getZoom(), b.getNorth(), b.getSouth(), b.getEast(), b.getWest());
        } catch {}
        lastPayload = dd;
        glideAnchor = performance.now(); // fresh REAL positions — glide restarts from truth
        lastGlideDt = -1;

        // Honest feed states (DESIGN.md): partial coverage + staleness shown.
        let note: string | undefined;
        if ((dd.coverage === "partial" || d.partial === true) && dd.coverage_note) note = dd.coverage_note;
        else if (d.partial === true) note = partialProgressNote(d) ?? undefined;
        if (dd.filter_note) note = dd.filter_note; // O6-4 operator filter disclosure
        if (dd.stale) note = `stale — data as of ${new Date(dd.stale_at || Date.now()).toLocaleTimeString()}`;
        // B1 fade-by-relevance: while the LOD envelope holds the layer at
        // opacity 0 the tick must keep saying so (A1 rail — never silent)
        if ((markerLodOpRef.current[id] ?? 1) <= 0) note = MARKER_LOD_NOTE;

        const features = opts.toFeatures(dd);
        const fc = { type: "FeatureCollection", features };
        const src: any = map.getSource(srcId);
        // what this answer would draw: received now, for this view, in this feed state
        const mark: LiveWriteMark = {
          at: Date.now(), view, count: features.length,
          state: `${outcome.kind}|${d.partial === true}|${!!dd.stale}|${dd.global === true}|${dd.filter_note ?? ""}`,
        };
        if (src) {
          // SCREEN-SPACE WRITE CADENCE: at wide zooms a poll moves every icon
          // by less than a pixel, and a write re-tiles and re-lays-out the
          // whole source (production 2026-12-08, z4.2: 13 writes of 2.8 MB in
          // 120 s, 0.7-1.9 s each). The payload is kept (lastPayload above)
          // and written once it could be SEEN to differ.
          if (shouldWriteLivePoints(drawnMark, mark, writeHoldMs(), normalMs())) {
            src.setData(fc);
            drawnMark = mark; heldNewer = false; heldMark = null;
            bumpPerf(SOURCE_WRITE_METRIC.written);
          } else {
            heldNewer = true; heldMark = mark;
            bumpPerf(SOURCE_WRITE_METRIC.held);
          }
        } else {
          drawnMark = mark; heldNewer = false; heldMark = null;
          map.addSource(srcId, { type: "geojson", data: fc as any });
          const lz = opts.lowZoom;
          map.addLayer({
            id: layerId, type: "symbol", source: srcId,
            ...(lz ? { minzoom: lz.splitZoom } : {}),
            ...(opts.iconMaxZoom ? { maxzoom: opts.iconMaxZoom } : {}),
            layout: opts.iconLayout, paint: opts.iconPaint,
          });
          if (lz) {
            // same source, same styling — just fewer drawn at continent zoom
            map.addLayer({
              id: loLayerId, type: "symbol", source: srcId,
              maxzoom: lz.splitZoom,
              filter: ["<", ["get", "rank"], lz.keepFraction],
              layout: opts.iconLayout, paint: opts.iconPaint,
            });
          }
          for (const l of lz ? [layerId, loLayerId] : [layerId]) {
            map.on("click", l, onClickLayer);
            map.on("mouseenter", l, onEnter);
            map.on("mouseleave", l, onLeave);
          }
        }
        // PERF session #2: the vector pass (a second full iteration + a
        // second structured-clone setData over up to 10k records) only runs
        // when the vec layer can actually be seen; below that the payload is
        // kept and the zoomend handler builds lazily on the way in.
        if (opts.toVectors && shouldBuildVectors(map.getZoom())) applyVectors(dd);
        else vectorsCurrent = false;
        try { opts.onData?.(dd); } catch {} // E3 side renderers — never break the tick
        // Quantized count (nearest-25 above 500, display-only): the exact
        // count jiggled ±dozens per tick, defeating setStatus's no-op bail
        // and re-rendering the entire page component every fresh snapshot.
        const shown = quantizeLiveCount(dd.count ?? features.length);
        if (outcome.kind === "failed") {
          // rows, but the server could not refresh them (partial + refresh_error):
          // they are drawn dimmed; cycle() writes the status line with the next try
          failedWithRows = { count: shown, note: note ?? "the feed could not refresh this view — showing its last positions, dimmed" };
          return outcome;
        }
        failedWithRows = null;
        lastGoodAt = Date.now();
        lastGoodCount = shown;
        setStatus(id, "active", shown, note);
        return outcome;
      } catch (err) {
        if (stop) return SKIPPED;
        failedWithRows = null;
        return { kind: "failed", retryAfterMs: err instanceof PollHttpError ? err.retryAfterMs : null };
      }
    };
    // ADAPTIVE POLL (round 17 "the adsb data is laggy … the update speed is
    // slow"): a fixed interval left a followed plane up to pollMs + server
    // TTL stale. While fastWhen() holds (a craft card open), poll at
    // fastIntervalMs — each request also carries fresh=1 so the server
    // tightens its own refresh window for that stream.
    let pollTimer: number | undefined;
    // true while no timer is armed because the tab is hidden: a hidden tab
    // asks nothing and schedules nothing; the resume handler starts it again
    let parked = false;
    const normalMs = () => (opts.fastWhen?.() === true
      ? (opts.fastIntervalMs ?? opts.intervalMs)
      : (airFeed?.pollMs() ?? opts.intervalMs));
    const arm = (ms: number) => {
      window.clearTimeout(pollTimer);
      parked = false;
      pollTimer = window.setTimeout(() => { void cycle(true); }, ms);
    };
    /** One ask and what follows from how it ended. `own` = this call owns the
     *  schedule (the timer, the first load, a resume). `!own` = the camera-settle
     *  reload: it asks as a new view, and leaves a pending timer alone when it
     *  asked nothing. */
    const cycle = async (own: boolean) => {
      const out = await load(!own);
      if (stop) return;
      if (out.kind === "skipped") {
        if (!own) return;
        if (document.hidden) { window.clearTimeout(pollTimer); parked = true; return; }
        arm(nextPollDelayMs(backoff, out, normalMs(), Date.now()));
        return;
      }
      const wait = nextPollDelayMs(backoff, out, normalMs(), Date.now());
      if (out.kind === "failed") {
        // Law V: the last good rows stay drawn (the source is untouched) and
        // the status line says how old they are and when the next try is.
        const unit = id === "aircraft" ? "aircraft" : "vessels";
        const at = (ms: number) => new Date(ms).toLocaleTimeString();
        if (failedWithRows) {
          // the server answered with what it has: its own note, plus the next try
          setStatus(id, "active", failedWithRows.count,
            `${failedWithRows.note}; ${retryAfterInForce(backoff, Date.now()) ? "the feed asked us to wait, " : ""}next try ${at(Date.now() + wait)}`);
        } else {
          // a wait the server itself named is obeyed even for a new view, and the line says so
          const why = retryAfterInForce(backoff, Date.now()) ? "feed not answering and asked us to wait" : "feed not answering";
          setStatus(id, "error", undefined, lastGoodAt
            ? `${why} — showing ${lastGoodCount.toLocaleString()} ${unit} as of ${at(lastGoodAt)}; next try ${at(Date.now() + wait)}`
            : `${why} — next try ${at(Date.now() + wait)}`);
        }
      }
      arm(wait);
    };
    void cycle(true);
    // re-arm hook (repair 2026-08-05): fastWhen is only consulted when a
    // timer is SCHEDULED — a card opening right after a slow timer armed
    // waited out the whole slow period before its first fast poll. The
    // consumer calls this to reschedule at the now-current cadence.
    if (opts.rearmRef) {
      opts.rearmRef.current = () => {
        if (stop || parked) return;
        // the now-current cadence, but never inside a running wait
        arm(nextPollDelayMs(backoff, SKIPPED, normalMs(), Date.now()));
      };
    }
    // GLIDE stepper (~3.3Hz): dead-reckoned setData between polls. Skips
    // whenever it could not be seen (hidden tab, mid-gesture — symbols ride
    // the camera transform anyway, outside the visible-glide zoom band) or
    // could not be honest (no payload, frozen at the cap). Downstream chain
    // (REASONING STANDARD): setData → geojson source re-tile of a few
    // hundred viewport rows (~1-3ms worker-side, measured in the drive);
    // the delta-poll cursor is untouched (server-time based) and the next
    // real payload rebuilds from truth, snapping the glide to zero.
    let glideIv: number | undefined;
    let glideParity = false;
    if (opts.glide) {
      const g = opts.glide;
      glideIv = window.setInterval(() => {
        if (stop || document.hidden || glideAnchor == null || !lastPayload) return;
        // terrain saturation (2026-07-31 probe — see airLayer.glideRepaintTick):
        // under an active terrain mesh a drowning renderer gets NO glide
        // writes at all; each setData both re-tiles the source and forces a
        // frame terrain multiplies ~7-10x. Positions snap on the next poll.
        try { if (isOverloaded() && (map as any).getTerrain?.()) return; } catch {}
        // device overloaded (deviceTier governor): halve the glide cadence
        // — every setData re-tiles the source AND repaints; a drowning
        // renderer needs the idle gaps more than 3.3Hz motion
        if (isOverloaded() && (glideParity = !glideParity)) return;
        try { if (map.isMoving()) return; } catch {}
        const z = map.getZoom();
        if (!(z >= g.minZoom)) return;                       // sub-pixel motion — pure cost
        if (opts.iconMaxZoom != null && z >= opts.iconMaxZoom) return; // 3D silhouettes own it
        const dt = Math.min((performance.now() - glideAnchor) / 1000, g.maxSec);
        if (dt <= 0 || dt === lastGlideDt) return;           // frozen at the honesty cap
        lastGlideDt = dt;
        const src: any = map.getSource(srcId);
        if (!src) return;
        let s: number, n2: number, w2: number, e2: number;
        try {
          const b = map.getBounds();
          const mLat = (b.getNorth() - b.getSouth()) * 0.3;  // 30% margin: pans inside
          const mLon = (b.getEast() - b.getWest()) * 0.3;    // coverage refill next step
          s = b.getSouth() - mLat; n2 = b.getNorth() + mLat;
          w2 = b.getWest() - mLon; e2 = b.getEast() + mLon;
        } catch { return; }
        // bounds unwrap past ±180 — test lon and its ±360 aliases so a
        // viewport straddling the antimeridian never DROPS the wrapped side
        const inLon = (lo: number) => (lo >= w2 && lo <= e2) || (lo + 360 >= w2 && lo + 360 <= e2) || (lo - 360 >= w2 && lo - 360 <= e2);
        const glided: any[] = [];
        for (const row of g.rows(lastPayload)) {
          if (row.lat == null || row.lon == null || row.lat < s || row.lat > n2 || !inLon(row.lon)) continue;
          const v = g.velOf(row);
          glided.push(v ? { ...row, lon: row.lon + v.dLon * dt, lat: row.lat + v.dLat * dt } : row);
        }
        if (glided.length === 0 && lastGlideEmpty) return; // nothing to move, nothing to clear
        lastGlideEmpty = glided.length === 0;
        const gliddedPayload = g.withRows(lastPayload, glided);
        src.setData({ type: "FeatureCollection", features: opts.toFeatures(gliddedPayload) });
        // draped-write guard (2026-07-31 probe): with a terrain mesh active,
        // ANY setData on a draped (line) source bumps the revision inside
        // maplibre's RTT fingerprint (webgl/render_to_texture.ts) and clears
        // every visible terrain tile's drape cache — the whole raster stack
        // re-rasterizes per 300ms tick, the same per-tile cost class the
        // 2026-07-20 drape-order fix removed. While terrain is on, the
        // vector lines refresh on real 15s polls only.
        if (opts.toVectors && shouldBuildVectors(z) && !(map as any).getTerrain?.()) {
          const vsrc: any = map.getSource(vecSrc);
          if (vsrc) vsrc.setData({ type: "FeatureCollection", features: opts.toVectors(gliddedPayload) });
        }
      }, g.stepMs);
    }
    // Trailing debounce ([REPAIR 2026-07-05] map perf): bare moveend fired a
    // full fetch + 10k-feature rebuild on EVERY camera settle — each wheel
    // step during a zoom was a fetch. Same 400ms pattern the wx-grid effect
    // already used.
    let moveDebounce: number | undefined;
    /** write cadence: a payload held back at a wider view is written when the
     *  camera settles on a view that shows its motion. Not when a new ask is
     *  about to go out (its answer is drawn at once, as a new view), so a
     *  settle never writes twice. Runs from the settle debounce (a timer). */
    const writeHeldAtSettle = () => {
      if (!lastPayload || !heldMark || !heldWriteIsDue(drawnMark, heldNewer, writeHoldMs(), Date.now())) return;
      const c = map.getCenter();
      const nb = map.getBounds();
      if (needsRefetch(lastFetch, fetchFootprint(c.lat, c.lng, map.getZoom(), nb.getNorth(), nb.getSouth(), nb.getEast(), nb.getWest()))) return;
      const hsrc = map.getSource(srcId) as maplibregl.GeoJSONSource | undefined;
      if (!hsrc) return;
      hsrc.setData({ type: "FeatureCollection" as const, features: opts.toFeatures(lastPayload) });
      drawnMark = heldMark; heldNewer = false; heldMark = null;
      bumpPerf(SOURCE_WRITE_METRIC.written);
    };
    const onMove = () => {
      window.clearTimeout(moveDebounce);
      moveDebounce = window.setTimeout(() => {
        try { writeHeldAtSettle(); } catch (e) { console.warn(`[${id}] held write at settle failed:`, e); }
        // PERF session #2: a jitter pan inside the last fetch's served
        // coverage re-downloaded the SAME 250nm circle under a new cache
        // key (full parse + rebuild for nothing). Skip until the camera
        // meaningfully leaves coverage; the interval still polls (cheap
        // `unchanged` answers), so data never ages past one interval.
        try {
          const c = map.getCenter();
          const nb = map.getBounds();
          const next = fetchFootprint(c.lat, c.lng, map.getZoom(), nb.getNorth(), nb.getSouth(), nb.getEast(), nb.getWest());
          if (!needsRefetch(lastFetch, next)) return;
        } catch {}
        void cycle(false);
      }, 400);
    };
    map.on("moveend", onMove);
    // Lazy vector build: crossing into vector-visible zoom between ticks
    // builds from the kept payload instead of waiting up to a full interval.
    const onZoomEnd = () => {
      if (vectorsCurrent || !lastPayload || !opts.toVectors) return;
      if (!shouldBuildVectors(map.getZoom())) return;
      try { applyVectors(lastPayload); } catch {}
    };
    map.on("zoomend", onZoomEnd);
    // tab return, wake from sleep, network back (lib/tabResume.ts) — the
    // old visibilitychange-only listener missed the last two
    // (2026-12-06: the resume also restarts a schedule parked by a hidden tab)
    const offResume = onTabResume(() => { if (!document.hidden) void cycle(true); });
    return () => {
      teardown();
      airFeed?.dispose(); // abort any in-flight global fetch
      window.clearTimeout(pollTimer);
      if (glideIv != null) window.clearInterval(glideIv);
      window.clearTimeout(moveDebounce);
      offResume();
      try { map.off("moveend", onMove); } catch {}
      try { map.off("zoomend", onZoomEnd); } catch {}
    };
  }, [setStatus]);

  // ── live aircraft (RAW; WebGL symbols, heading-rotated, class icons;
  // EARTH TWIN E3: at/above AIR_3D_MIN_ZOOM the icons hand off to 3D
  // heading-oriented silhouettes at REAL baro altitude — with pitch +
  // terrain, planes fly above the ground instead of being painted on it) ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.aircraft) {
      if (airHoverTipRef.current) airHoverTipRef.current.style.display = "none";
      try {
        if (map.getLayer("aircraft-sym")) map.removeLayer("aircraft-sym");
        if (map.getLayer("aircraft-sym-lo")) map.removeLayer("aircraft-sym-lo");
        if (map.getLayer("aircraft-veclines")) map.removeLayer("aircraft-veclines");
        customLayerRegistryRef.current.delete("aircraft-3d"); // intentional — the layer keeper must not resurrect it
        if (map.getLayer("aircraft-3d")) map.removeLayer("aircraft-3d");
        if (map.getSource("aircraft")) map.removeSource("aircraft");
        if (map.getSource("aircraft-vec")) map.removeSource("aircraft-vec");
      } catch {}
      setStatus("aircraft", "off");
      return;
    }
    setStatus("aircraft", "loading");
    // stable per-aircraft hash for the low-zoom decimation filter — by
    // icao24 so an aircraft never flickers in/out across refreshes
    const rankOf = (s: string) => {
      let h = 0;
      for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0;
      return (Math.abs(h) % 100) / 100;
    };

    // E3: the 3D silhouette layer — draws nothing below the hand-off zoom or
    // before the first payload; instances rebuilt from each fresh snapshot.
    const airLayer = new AirLayer({ id: "aircraft-3d" });
    try { map.addLayer(airLayer); } catch {}
    customLayerRegistryRef.current.set("aircraft-3d", airLayer); // context-restore re-add
    (window as any).__vtAir = airLayer; // harness seam (prod-inert, like __vtMap)
    let airRows: any[] = []; // index-aligned to the instance buffer (picking)

    const wire = () => wireLivePoints({
      id: "aircraft",
      intervalMs: 15_000,
      // a followed/selected craft deserves the freshest feed we can get —
      // 2s polls + fresh=1 (server tightens its SWR TTL for these) while a
      // plane card is open (round 18 "every second or less"). Real ADS-B
      // fixes are provider-rate-bound (~1-5s); the marker dead-reckons
      // smoothly between them, so 2s polling + glide reads as live.
      fastWhen: () => !!airCrumbsRef.current.id,
      fastIntervalMs: 2_000,
      rearmRef: airPollRearmRef,
      lowZoom: { splitZoom: 4.5, keepFraction: AIR_LOW_ZOOM_KEEP },
      // write cadence: at wide zooms the 10k-icon source is rewritten only
      // when a plane could have moved 2 px (lib/livePoints (d))
      maxSpeedMps: AIR_MAX_GROUND_SPEED_MPS,
      // E3: icons cap at the hand-off zoom; the 3D silhouettes take over
      iconMaxZoom: AIR_3D_MIN_ZOOM,
      // O6-4: operator filter — one pass feeds symbols, vectors AND the 3D
      // layer; the note discloses exactly what the filter dropped.
      transformData: (d: any) => applyAirlineFilter(d, airFilter),
      onData: (d: any) => {
        // ONE display datum with the curtain/marker (displayAltReal):
        // terrain-off = AGL above the flat plane, terrain-on = MSL clamped
        // to the mesh (2026-07-21 near-ground displacement report). DEM
        // tiles for the low fleet prefetch async; until they land the
        // datum falls back to raw MSL and the next poll corrects — honest.
        const rowsIn = (d.aircraft || []) as any[];
        // B1: a worldwide (d.global) payload only ever renders as 2D icons —
        // the 3D layer draws at z8+, where the viewport feed is the source —
        // so it skips the per-row DEM datum (thousands of z9 tile fetches
        // worldwide per poll otherwise); legacy datum: ground 0, else MSL
        const worldwide = d.global === true;
        try {
          // A3: only where the 3D datum is about to be drawn (one zoom level
          // before the 2D→3D hand-off), at most ELEV_PREFETCH_MAX tiles nearest
          // the view centre, replacing the previous poll's plan
          if (!map.getTerrain() && !worldwide && map.getZoom() >= AIR_3D_MIN_ZOOM - 1) {
            const c = map.getCenter();
            prefetchElevation(rowsIn.filter((a) => a && (a.on_ground || (a.altitude_m ?? 1e9) < 9000))
              .map((a) => ({ lon: a.lon, lat: a.lat })), { lane: "fleet", center: { lon: c.lng, lat: c.lat } });
          }
        } catch {}
        const rebuild = (rowsNow: any[]) => {
          // the selected plane is drawn by the track layer's marker, at the
          // head of its own track — never a second time from this buffer
          const hide = hiddenIconHexRef.current;
          const shown = hide ? rowsNow.filter((a) => a?.icao24 !== hide) : rowsNow;
          const built = buildAircraftInstances(shown, worldwide ? undefined : {
            displayAlt: (altM, lon, lat, onGround) => displayAltReal(map, altM, lon, lat, onGround, false),
          });
          airRows = built.rows;
          airLayer.setInstances(built.inst, built.groups);
          return built;
        };
        airPayloadRef.current = rowsIn; // terrain toggles re-datum without waiting a poll
        airPayloadMetaRef.current = { global: worldwide, time: d.time, at: d.at, recvWallMs: Date.now() };
        airRebuildRef.current = () => { try { rebuild(airPayloadRef.current); } catch {} };
        rebuild(rowsIn);
        airLayer.setTickTime(); // glide anchor: these positions are true NOW
        // TRUE-ALTITUDE DATUM (round 16): altScale pinned 1 — the hook's
        // displayAltReal already clamps above the EXAGGERATED mesh, so a
        // plane above a peak stays above the stretched peak without its own
        // cruise altitude being stretched into the sky
        try { airLayer.setAltScale(1); } catch {}
        // SESSION BREADCRUMB: while this plane's card is open, append its
        // fresh REAL fix and repaint the merged trail + curtain so they
        // reach the CURRENT position (the archive lags 1-5 min at cruise).
        // pushCrumb dedupes the server-cache window (same snapshot time).
        try {
          const fid = airCrumbsRef.current.id;
          if (fid) {
            const live = (d.aircraft || []).find((x: any) => x.icao24 === fid);
            const liveCs = String(live?.callsign || "").trim();
            if (liveCs) selectedCallsignRef.current = { id: String(fid).toLowerCase(), callsign: liveCs };
            // B1: worldwide rows carry per-row ages (up to 10 min), not one
            // snapshot time. 2026-09-30 ("the track disappears at different
            // distances"): a FRESH worldwide row (< 2 min, not dimmed) is
            // stamped at its OWN fix time (server at − row age) so the
            // selected plane keeps its live tail + breadcrumbs zoomed out;
            // stale rows are still never stamped (feedFixTimeSec → null).
            const t = live && live.lat != null && live.lon != null ? feedFixTimeSec(d, live, Date.now()) : null;
            if (live && t != null) {
              // 2026-11-19: stamped at the row's OWN fix time and age (an
              // area row is `seen_pos` older than its snapshot, and the
              // snapshot can be seconds old) — as "true now" it outranked the
              // one-plane lookup's fresher fixes and pulled the plane back.
              const meta = airPayloadMetaRef.current!;
              const fix: Crumb = {
                lo: live.lon, la: live.lat,
                al: live.on_ground ? 0 : (live.altitude_m ?? null), t: feedRowFixTimeSec(meta, live) ?? t,
              };
              ingestSelectedLiveFix(fid, fix, live, { ageMs: feedRowAgeMs(meta, live, Date.now()) ?? 0 });
            }
          }
        } catch { /* trail continuity must never break the tick */ }
      },
      // 2D glide: same dead-reckoning the 3D shader applies (one honesty
      // model, two renderers) — icons stop jumping poll-to-poll at z5.5-8.
      glide: {
        rows: (d: any) => d.aircraft || [],
        withRows: (d: any, rows: any[]) => ({ ...d, aircraft: rows }),
        velOf: (a: any) => glideDegPerSec(a.lat, a.heading, a.velocity_ms, a.on_ground),
        minZoom: AIR_GLIDE_2D_MIN_ZOOM,
        maxSec: MAX_AIR_GLIDE_SEC,
        stepMs: AIR_GLIDE_STEP_MS,
      },
      toFeatures: (d) => (d.aircraft || []).map((a: any) => {
        const cls = classifyAircraft(a.type, a.category);
        return {
          type: "Feature",
          geometry: { type: "Point", coordinates: [a.lon, a.lat] },
          properties: {
            icon: AIRCRAFT_ICON[cls], cls,
            rank: rankOf(String(a.icao24 || a.callsign || "")),
            heading: a.heading ?? 0,
            callsign: a.callsign || a.icao24, icao24: a.icao24,
            reg: a.registration, type: a.type || "",
            alt: a.altitude_m, ground: !!a.on_ground,
            kts: a.velocity_ms == null ? null : Math.round(a.velocity_ms * 1.944),
            stale: !!a.stale, // B1 global feed: fix older than 2 min -> dimmed
          },
        };
      }),
      toVectors: (d) => (d.aircraft || [])
        .filter((a: any) => a.heading != null && !a.on_ground)
        .map((a: any) => ({
          type: "Feature",
          geometry: { type: "LineString", coordinates: [[a.lon, a.lat], velocityEndpoint(a.lat, a.lon, a.heading, a.velocity_ms)] },
          properties: { color: a.on_ground ? "#6680a0" : (a.altitude_m != null && a.altitude_m < 3000 ? "#fbb24c" : "#4d9fff") },
        })),
      iconLayout: {
        "icon-image": ["get", "icon"],
        // Zoom-interpolated: SwiftShader/mid-range-GPU profiling (M4,
        // 2026-07-03) showed the 10k-icon layer is FILL-RATE bound at
        // global zooms — smaller icons where they're dense cut drawn
        // pixels ~60% and roughly halve the layer's frame cost.
        "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.32, 5, 0.42, 7, 0.55],
        "icon-rotate": ["get", "heading"],
        "icon-rotation-alignment": "map",
        "icon-allow-overlap": true,
        "icon-ignore-placement": true,
      },
      iconPaint: { "icon-color": ["case", ["==", ["get", "stale"], true], STALE_ALT_COLOR, ALT_COLOR], "icon-opacity": 0.95 },
      onClick: (p: any, lngLat: any) => { void onAircraftClickProps(p, lngLat); },
    });
    // one card handler for BOTH renderers (2D symbol clicks + 3D picks)
    const onAircraftClickProps = async (p: any, lngLat: any) => {
        // blackbox breadcrumb: the plane-click crash of 2026-07-31 left a
        // blank report; if it recurs, the heartbeat's lastStep now names it
        bmark("plane-select", {
          icao: String(p?.icao24 ?? "?"),
          zoom: (() => { try { return Number(mapRef.current?.getZoom().toFixed(1)); } catch { return null; } })(),
          terrain: (() => { try { return !!(mapRef.current as any)?.getTerrain?.(); } catch { return null; } })(),
        });
        const cls = AIRCRAFT_CLASS_LABEL[(p.cls || "unknown") as keyof typeof AIRCRAFT_CLASS_LABEL] || "Aircraft";
        const dossierKey = `aircraft:${p.icao24}:${Date.now()}`;
        // CLICK-TO-FRAME + AUTO-FOLLOW (human 2026-07-20 round 2: "when you
        // click on a plane it should show up and zoom in to the plane and
        // follow it and the trail should appear") — EVERY click centers the
        // plane at a working 3D-trail view (zoom only ever goes UP; tilt
        // lifts to 55 so the curtain reads) and the follow lock engages the
        // moment the ease lands. Rotating/tilting/zooming afterwards keeps
        // the lock (the rig composes them); only a pan/drag releases it.
        try { stopSatFocusRef.current?.(); } catch {}
        try {
          if (lngLat) {
            const zNow = map.getZoom();
            const key = String(p.icao24 || "");
            pendingFollowRef.current = key;
            map.easeTo({
              center: [lngLat.lng, lngLat.lat],
              zoom: Math.max(zNow, 9.2),
              pitch: Math.max(map.getPitch(), 55),
              duration: zNow < 8.6 ? 1600 : 800,
            });
            map.once("moveend", () => {
              if (pendingFollowRef.current !== key) return; // disarmed (drag/close/new click)
              pendingFollowRef.current = null;
              flightFollowRef.current = true;
              setFlightFollow(true);
            });
          }
        } catch {}
        // FLIGHT CARD (handoff §2): the live 2×2 grid (ALT MSL / ALT AGL /
        // GND SPD / VERT SPD, ref-updated every glide tick + poll) replaces
        // the click-time stat chips; the replay marker's class silhouette
        // keeps SYMBOLS-NOT-DOTS for the selected craft.
        flightShapeRef.current = shapeForCategory(p.category ?? null);
        lastLiveKtsRef.current = p.kts != null && p.kts !== "" ? Number(p.kts) : null;
        lastLiveHeadingRef.current = p.heading != null ? Number(p.heading) : null;
        flightClockRef.current = { t: 0, live: true, playing: false };
        setDetail({
          kind: "aircraft",
          title: `✈ ${p.callsign}`,
          subtitle: `${cls}${p.reg ? ` · ${p.reg}` : ""} · ${typeInfo(p.type).label || p.type || "—"}`,
          facts: [
            // identity repair 2026-08-08: readsb `r` is the REGISTRATION —
            // it rendered as "Country" here for a month. Country now decodes
            // from the icao24 allocation block (labeled, honest null).
            { label: "Aircraft", value: typeInfo(p.type).label || p.type || "—" },
            { label: "Reg", value: p.reg || "—" },
            { label: "Country (ICAO alloc)", value: countryFromIcao24(p.icao24) ?? countryFromRegistration(p.reg) ?? "—" },
            { label: "ICAO24", value: String(p.icao24 || "—") },
          ],
          sourceTag: "ADS-B",
          body: `Planned route (gray curtain ahead of the plane): FILED when the FAA SWIM flight plan is available, otherwise PREDICTED from this flight's last recorded trip or the community route database — labeled on the Planned route row; ` +
                `trail is our own archived feed history — the 3D altitude line + translucent curtain climb at the RECORDED altitude, colored low-teal → cruise-blue → high-violet across this track's altitude range, with the ground trace draped on the terrain (gaps where altitude wasn't broadcast). ` +
                `Archived history is sampled every 1-5 min, so straight segments join real recorded fixes (never smoothed into invented curves); while this card is open the newest segment extends LIVE at the ~15s feed cadence. ` +
                `GND SPD is the live broadcast; VERT SPD is the broadcast vertical rate when the selected-plane fast lane has one for the current fix, otherwise (and for replay speeds) derived from consecutive recorded fixes.`,
          trailId: p.icao24, trailKind: "aircraft", dossierKey,
          links: [
            { label: "Photos/registry (Planespotters)", href: `https://www.planespotters.net/hex/${String(p.icao24 || "").toUpperCase()}` },
            { label: "Live track (adsb.lol)", href: `https://adsb.lol/?icao=${p.icao24}` },
          ],
        });
        // entity spine enrichment (BUILD ORDER 2 #1): owner/model from the
        // FAA registry by exact Mode S hex. Non-US hexes have no entity —
        // the card simply shows nothing extra, never a guess.
        fetch(`/api/data/aircraft/entity/${p.icao24}`)
          .then((r) => (r.ok ? r.json() : null))
          .then((d) => {
            const e = d?.entity;
            if (!e?.owner) return;
            const bits = [e.owner, [e.mfr, e.model].filter(Boolean).join(" "), e.year_mfr].filter(Boolean);
            setDetail(prev => prev && prev.trailId === p.icao24
              ? { ...prev, owner: `${bits.join(" · ")} — ${e.n_number}, FAA registry` } : prev);
          })
          .catch(() => {});
        // Aircraft aren't Everything Graph nodes yet (see research/
        // open_questions.md) — entity=null, but lat/lon alone still surfaces
        // nearest strategic sites.
        fetchDossier(dossierKey, null, lngLat?.lat, lngLat?.lng);
        const { note, lastT } = await showTrail("aircraft", p.icao24);
        setDetail(prev => prev && prev.trailId === p.icao24 ? { ...prev, trailNote: note, trailLastT: Math.max(lastT ?? 0, prev.trailLastT ?? 0) || undefined } : prev);
    };
    airClickRef.current = onAircraftClickProps; // arm the search/watchlist bridge (T3)
    const stopWire = wire();
    // E3 picking above the hand-off zoom: custom layers have no
    // queryRenderedFeatures (the satellite-picking precedent) — CPU nearest
    // over the instance buffer; any real rendered feature keeps priority.
    // PICK FIX (live bug: at 45° tilt the plane renders displaced by its
    // altitude — ground-mercator picking never registered the click).
    // Globe mode projects instances with the frame matrix (screen-space);
    // mercator mode keeps the ground pick.
    const pickAir = (e: any, tolPx: number): number => {
      // pick at the GLIDED position — the pixels are dead-reckoned up to
      // MAX_AIR_GLIDE_SEC ahead of the poll positions (many px at z8+)
      const dtSec = airLayer.getGlideDtSec();
      const canvas = map.getCanvas();
      const matrix = airLayer.getGlobeProjection();
      if (matrix) {
        return pickNearestAircraftScreen(
          airLayer.getInstances(), matrix, e.point.x, e.point.y,
          canvas.clientWidth || 1, canvas.clientHeight || 1, tolPx, dtSec);
      }
      // MERCATOR screen pick (2026-07-20: "you cant click on planes … they
      // only work on an overhead view") — at tilt the silhouette renders
      // displaced by altitude×exaggeration; picking must use the same
      // projection the shader drew with, not the ground point.
      const mercMatrix = airLayer.getMercatorProjection();
      if (mercMatrix) {
        return pickNearestAircraftScreenMercator(
          airLayer.getInstances(), mercMatrix, airLayer.getAltScale(),
          e.point.x, e.point.y,
          canvas.clientWidth || 1, canvas.clientHeight || 1, tolPx, dtSec);
      }
      const ll = map.unproject(e.point);
      const merc = lonLatToMercator(ll.lng, ll.lat);
      return pickNearestAircraft(airLayer.getInstances(), merc.x, merc.y, pixelToleranceToMercUnits(tolPx, map.getZoom()), dtSec);
    };
    const onAir3dClick = (e: any) => {
      // the selected plane is the track layer's marker, not an instance of
      // this buffer: a click ON it claims the click (the selection stays)
      // instead of falling through to the click-off deselect
      // (guarded like the other click claims: this must never break a click)
      try {
        const te = liveTailEndRef.current, ft = flightTrackRef.current;
        if (te && ft && airFollowLiveRef.current && flightClockRef.current.live) {
          const mm = lonLatToMercator(te.lon, te.lat);
          const cv = map.getCanvas();
          const sp = ft.projectToScreen(mm.x, mm.y, te.altDisp, cv.clientWidth || 1, cv.clientHeight || 1);
          if (sp && Math.hypot(sp.x - e.point.x, sp.y - e.point.y) <= 16) {
            if (e.originalEvent) (e.originalEvent as any).__vtAirClaim = true;
            return;
          }
        }
      } catch {}
      if (map.getZoom() < AIR_3D_MIN_ZOOM) return;
      // NO feature-precedence guard (live report 2026-07-20 round 2: "at
      // extreme angles you try to click on a plane and it will not
      // recognize it") — at tilt the horizon compresses labels, borders and
      // site markers under half the sky, so queryRenderedFeatures almost
      // always found SOMETHING and the guard dropped the plane click. The
      // pick tolerance (±12px around the RENDERED silhouette) is the
      // plane's whole claim; a click outside it falls through to the
      // feature layers' own handlers exactly as before, and a click ON a
      // plane overlapping a marker goes to the plane — the thing drawn on
      // top is the thing you clicked.
      const ll = map.unproject(e.point);
      const idx = pickAir(e, 14);
      if (idx < 0) return;
      const a = airRows[idx];
      if (!a) return;
      // CLICK CLAIM (2026-07-21 "near a ground object … it thinks i am
      // clicking on the ground object"): a successful plane pick stamps
      // the shared originalEvent so every ground-feature handler on the
      // same click stands down (attachLayerInteractions, wireLivePoints,
      // the satellite picker all check it). Handlers that already ran
      // before this one are simply overwritten by the plane card below —
      // either dispatch order ends with the plane winning.
      try { if (e.originalEvent) (e.originalEvent as any).__vtAirClaim = true; } catch {}
      void onAircraftClickProps({
        cls: classifyAircraft(a.type, a.category),
        callsign: a.callsign || a.icao24, icao24: a.icao24,
        reg: a.registration, type: a.type || "",
        alt: a.altitude_m, ground: !!a.on_ground, heading: a.heading ?? 0,
        kts: a.velocity_ms == null ? null : Math.round(a.velocity_ms * 1.944),
      }, ll);
    };
    map.on("click", onAir3dClick);
    // altitude-on-hover (E3 follow-up, deferred from the original polish
    // slice): same CPU-nearest pick + precedence rule as the click handler
    // above, rAF-throttled so a fast mousemove stream never re-picks more
    // than once per frame. Writes the tooltip DOM node directly (no
    // setState) — see airHoverTipRef's declaration for why.
    let hoverFrame: number | null = null;
    const hideHoverTip = () => { if (airHoverTipRef.current) airHoverTipRef.current.style.display = "none"; };
    const onAir3dMove = (e: any) => {
      if (hoverFrame != null) return;
      hoverFrame = requestAnimationFrame(() => {
        hoverFrame = null;
        const tip = airHoverTipRef.current;
        if (!tip) return;
        if (map.getZoom() < AIR_3D_MIN_ZOOM) { hideHoverTip(); return; }
        // no feature-precedence guard — same reasoning as the click handler
        const idx = pickAir(e, 10);
        const a = idx >= 0 ? airRows[idx] : null;
        if (!a) { hideHoverTip(); return; }
        const alt = a.on_ground ? "on ground" : (a.altitude_m != null ? fmtMeters(a.altitude_m) : "alt unknown");
        tip.textContent = `${a.callsign || a.icao24 || "aircraft"} · ${alt}`;
        const oe = e.originalEvent as MouseEvent | undefined;
        tip.style.left = `${(oe?.clientX ?? e.point.x) + 14}px`;
        tip.style.top = `${(oe?.clientY ?? e.point.y) + 14}px`;
        tip.style.display = "block";
      });
    };
    map.on("mousemove", onAir3dMove);
    map.on("mouseout", hideHoverTip);
    // 3D glide low-rate repaint (~3.3Hz): re-evaluates u_dtSec between polls
    // at z8+ where the silhouettes own the map; the layer upgrades itself to
    // per-frame self-repaint at close zooms (shouldGlidePerFrame) and stops
    // at the honesty cap. No-op below the hand-off or with no planes.
    const glideRepaintIv = window.setInterval(() => { airLayer.glideRepaintTick(); }, AIR_GLIDE_STEP_MS);
    airDrawnGlideSecRef.current = () => {
      try { return map.getZoom() >= AIR_GLIDE_2D_MIN_ZOOM ? airLayer.getGlideDtSec() : 0; } catch { return 0; }
    };
    // THE SELECTED PLANE (2026-11-19) advances on the shared frame loop (Law
    // I): its drawn position, the tail that ends there, the tag and the card
    // readouts. Every frame only where a 300 ms step would be seen (close
    // zoom, or while a new fix is being blended in); otherwise at the old
    // 300 ms step. PACED EXEMPTION KEPT (repair 2026-08-05): under the
    // terrain-saturation gate it runs at ~1.1 Hz — one plane's small tail
    // buffer and one forced frame per second, never a per-frame repaint on a
    // drowning renderer.
    let planeTickMs = 0;
    const offPlaneFrame = frameCore().register((_dtMs, nowMs) => {
      const lv = airFollowLiveRef.current;
      if (!lv) {
        // deselected: hand the plane back to the feed renderers once
        if (hiddenIconHexRef.current) updateFlightTail(nowMs);
        return;
      }
      // (a throw here is caught, counted and named by frameCore itself)
      const z = map.getZoom();
      const stepVisible = shouldGlidePerFrame(lv.motion.lat, z);
      const terrain = !!(map as any).getTerrain?.();
      // a correction counts while it is still a visible part of a pixel
      const correcting = Math.hypot(lv.motion.offE, lv.motion.offN) > 0.25 * metersPerPixel(lv.motion.lat, z);
      const every = selectedPlaneCadenceMs({ stepVisible, terrain, overloaded: isOverloaded(), correcting }, AIR_GLIDE_STEP_MS);
      if (nowMs - planeTickMs < every) return;
      planeTickMs = nowMs;
      updateFlightTail(nowMs);
    }, PRIORITY.SIM, { label: "selected-plane" });
    return () => {
      stopWire();
      window.clearInterval(glideRepaintIv);
      offPlaneFrame();
      airDrawnGlideSecRef.current = () => 0;
      try { map.off("click", onAir3dClick); } catch {}
      try { map.off("mousemove", onAir3dMove); } catch {}
      try { map.off("mouseout", hideHoverTip); } catch {}
      if (hoverFrame != null) cancelAnimationFrame(hoverFrame);
      hideHoverTip();
      try { delete (window as any).__vtAir; } catch {}
      airRebuildRef.current = null;
      airPayloadRef.current = [];
      customLayerRegistryRef.current.delete("aircraft-3d"); // intentional removal — not a restore case
      try { if (map.getLayer("aircraft-3d")) map.removeLayer("aircraft-3d"); } catch {}
    };
  }, [enabled.aircraft, mapReady, wireLivePoints, setStatus, airFilter]);

  // ── live vessels (RAW; class icons + heading, destination from AIS) ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    const meta = layers.find(l => l.id === "vessels");
    if (meta && meta.status === "awaiting_key") setStatus("vessels", "awaiting_key");
    if (!enabled.vessels) {
      try {
        if (map.getLayer("vessels-sym")) map.removeLayer("vessels-sym");
        if (map.getLayer("vessels-veclines")) map.removeLayer("vessels-veclines");
        if (map.getSource("vessels")) map.removeSource("vessels");
        if (map.getSource("vessels-vec")) map.removeSource("vessels-vec");
      } catch {}
      if (!meta || meta.status !== "awaiting_key") setStatus("vessels", "off");
      return;
    }
    setStatus("vessels", "loading");
    return wireLivePoints({
      id: "vessels",
      intervalMs: 20_000,
      toFeatures: (d) => (d.vessels || []).map((v: any) => {
        const cls = classifyVessel(v.shiptype);
        return {
          type: "Feature",
          geometry: { type: "Point", coordinates: [v.lon, v.lat] },
          properties: {
            icon: VESSEL_ICON[cls], cls, color: VESSEL_COLOR[cls],
            heading: v.cog ?? 0,
            name: v.name, mmsi: v.mmsi,
            kts: v.sog == null ? null : Math.round(v.sog),
            destination: v.destination || "",
          },
        };
      }),
      toVectors: (d) => (d.vessels || [])
        .filter((v: any) => v.cog != null && (v.sog || 0) > 0.5)
        .map((v: any) => ({
          type: "Feature",
          geometry: { type: "LineString", coordinates: [[v.lon, v.lat], velocityEndpoint(v.lat, v.lon, v.cog, (v.sog || 0) * 0.5144, 0.25)] },
          properties: { color: VESSEL_COLOR[classifyVessel(v.shiptype)] },
        })),
      iconLayout: {
        "icon-image": ["get", "icon"],
        // same fill-rate treatment as aircraft (M4 profile)
        "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.3, 5, 0.38, 7, 0.5],
        "icon-rotate": ["get", "heading"],
        "icon-rotation-alignment": "map",
        "icon-allow-overlap": true,
        "icon-ignore-placement": true,
      },
      iconPaint: { "icon-color": ["get", "color"], "icon-opacity": 0.95 },
      onClick: async (p, lngLat) => {
        const cls = VESSEL_CLASS_LABEL[(p.cls || "other") as keyof typeof VESSEL_CLASS_LABEL] || "Vessel";
        const flag = mmsiFlag(p.mmsi);
        const dossierKey = `vessel:${p.mmsi}:${Date.now()}`;
        setDetail({
          kind: "vessel",
          title: `⚓ ${p.name}`,
          subtitle: `${cls} · MMSI ${p.mmsi}${flag ? ` · ${flag}` : ""}`,
          // §5 chip row (knots stay knots — domain convention, units directive)
          stats: [
            { label: "Speed kt", value: p.kts != null ? String(p.kts) : "—" },
            { label: "Hdg", value: `${Math.round(p.heading || 0)}°` },
            { label: "Class", value: cls },
            { label: "Flag", value: flag || "—" },
          ],
          sourceTag: "AIS",
          body: `${p.destination ? `Destination (AIS-broadcast): ${p.destination}` : "Destination: not broadcast"}`,
          trailId: p.mmsi, trailKind: "vessels", dossierKey,
          links: [
            { label: "MarineTraffic", href: `https://www.marinetraffic.com/en/ais/details/ships/mmsi:${p.mmsi}` },
            { label: "VesselFinder", href: `https://www.vesselfinder.com/vessels/details/${p.mmsi}` },
          ],
        });
        // vessel:<mmsi> resolves to a real Everything Graph node only if this
        // vessel has an archived port call (calls_at edge) — otherwise the
        // dossier degrades to nearest_sites-only, honestly, not an error.
        fetchDossier(dossierKey, `vessel:${p.mmsi}`, lngLat?.lat, lngLat?.lng);
        const { note, lastT } = await showTrail("vessels", p.mmsi);
        setDetail(prev => prev && prev.trailId === p.mmsi ? { ...prev, trailNote: note, trailLastT: lastT } : prev);
      },
    });
  }, [enabled.vessels, mapReady, layers, wireLivePoints, setStatus]);

  // ── strategic sites (RAW; opens the detail card) ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.sites) {
      try {
        if (map.getLayer("sites-icons")) map.removeLayer("sites-icons");
        if (map.getSource("sites")) map.removeSource("sites");
      } catch {}
      setStatus("sites", "off");
      return;
    }
    setStatus("sites", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/sites", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted) return;
        if (!d.sites) throw new Error("no sites in response");
        if (map.getSource("sites")) return;
        const colors: Record<string, string> = {};
        const catLabels: Record<string, string> = {};
        Object.entries(d.categories || {}).forEach(([k, v]: any) => { colors[k] = v.color; catLabels[k] = v.label; });
        map.addSource("sites", { type: "geojson", data: {
          type: "FeatureCollection",
          features: d.sites.map((s: any) => ({
            type: "Feature",
            geometry: { type: "Point", coordinates: [s.lon, s.lat] },
            properties: {
              id: s.id,
              name: s.name, category: catLabels[s.category] || s.category,
              operator: s.operator, relevance: s.relevance,
              color: colors[s.category] || "#4d9fff",
              icon: SITE_ICON[s.category] || "vt-tank",
              // DATACORE MAXIMUS Phase 3b: flat primitives, not a nested
              // object — geojson sources round-trip properties through the
              // tiling worker, and a null-vs-absent-key distinction is not
              // worth the risk there; every site carries the same key set.
              imagery_file: s.imagery?.file ?? null,
              imagery_scene: s.imagery?.scene ?? null,
              imagery_date: s.imagery?.date ?? null,
              imagery_cloud: s.imagery?.cloud_pct ?? null,
              imagery_attribution: s.imagery?.attribution ?? null,
            },
          })),
        } as any });
        // Category silhouettes (anchor / tank cluster / factory), same SDF
        // system as aircraft/vessel classes — per-feature icon + icon-color,
        // upright (sites don't rotate), dark halo for imagery contrast.
        map.addLayer({
          id: "sites-icons", type: "symbol", source: "sites",
          layout: {
            "icon-image": ["get", "icon"],
            "icon-size": ["interpolate", ["linear"], ["zoom"], 3, 0.55, 8, 0.85],
            "icon-allow-overlap": true,
            "icon-ignore-placement": true,
          },
          paint: {
            "icon-color": ["get", "color"],
            "icon-halo-color": "rgba(5,10,19,0.95)",
            "icon-halo-width": 1.4,
          },
        });
        detach = attachLayerInteractions(map, "sites-icons", (e: any) => {
          const f = e.features?.[0];
          if (!f) return;
          const dossierKey = `site:${f.properties.id}:${Date.now()}`;
          setDetail({
            kind: "site",
            title: f.properties.name,
            subtitle: `${f.properties.category} · ${f.properties.operator}`,
            body: f.properties.relevance,
            dossierKey,
            imagery: f.properties.imagery_file ? {
              file: f.properties.imagery_file, scene: f.properties.imagery_scene,
              date: f.properties.imagery_date, cloud_pct: f.properties.imagery_cloud,
              attribution: f.properties.imagery_attribution,
            } : undefined,
          });
          // Everything Graph R1: async 7-day cross-stream timeline; any
          // failure just leaves the section absent — the card never degrades
          if (f.properties.id) {
            fetch(`/api/data/site-timeline/${f.properties.id}`)
              .then((r) => (r.ok ? r.json() : null))
              .then((d) => {
                if (!d) return;
                setDetail((prev) => prev && prev.title === f.properties.name
                  ? { ...prev, timeline: { events: d.events || [], density: d.density || {} } } : prev);
              })
              .catch(() => {});
            // ENTITY DOSSIER v2 (W5): sites are facility:site:<id> nodes —
            // resolveEntityId's bare-id suffix match finds them directly.
            fetchDossier(dossierKey, f.properties.id, e.lngLat?.lat, e.lngLat?.lng);
          }
        });
        setStatus("sites", "active", d.sites.length);
      },
      (failures) => setStatus("sites", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.sites, mapReady, setStatus]);

  // ── US power plants (RAW; static reference data, WRI GPPD CC BY 4.0) ──
  // ~9.8k plants rendered as fuel-type SDF silhouettes with per-feature
  // tint at EVERY zoom; density is handled by the symbol collision cull
  // (no count-cluster circles — human-directed 2026-07-18), matching the
  // grid/substation layers. Server serves one cached static JSON.
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.powerplants) {
      try {
        if (map.getLayer("pp-points")) map.removeLayer("pp-points");
        if (map.getSource("powerplants")) map.removeSource("powerplants");
      } catch {}
      setStatus("powerplants", "off");
      return;
    }
    if (!mapSettled) { setStatus("powerplants", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("powerplants", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/powerplants", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted) return;
        if (!d.plants) throw new Error("no plants in response");
        if (map.getSource("powerplants")) return;
        // NO COUNT-CLUSTER BUBBLES (human-directed 2026-07-18: "get rid of
        // the circles that show how many there are in a region"): plants
        // render as their fuel symbols at every zoom, decluttered by the
        // collision cull (the grid/substation precedent) — smaller when
        // dense, filling in as you zoom, never a count circle.
        map.addSource("powerplants", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: d.plants.map(([name, mw, fuel, owner, lat, lon, verified]: [string, number, string, string, number, number, number], idx: number) => ({
              type: "Feature",
              geometry: { type: "Point", coordinates: [lon, lat] },
              properties: {
                name, mw, fuel, owner, verified: verified === 1,
                // W5 entity dossier: entityGraph.ts builds plantFacilityId(idx)
                // from this SAME datacore/powerplants/us_power_plants.json
                // array, unfiltered/unsorted — the index is stable as long as
                // both this route and entityGraph.ts read the file verbatim
                // (verified true of both today).
                plantId: idx,
                icon: POWER_FUEL_ICON[fuel] || "vt-power",
                color: POWER_FUEL_COLOR[fuel] || "#6680a0",
              },
            })),
          } as any,
        });
        map.addLayer({
          id: "pp-points", type: "symbol", source: "powerplants",
          layout: {
            "icon-image": ["get", "icon"],
            // low-zoom sizes shrink (aircraft fill-rate precedent) and the
            // collision cull decides density — bigger plants win nothing;
            // it's spatial, honest, and circle-free
            "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.3, 6, 0.5, 10, 0.8],
            "icon-allow-overlap": false,
          },
          paint: {
            "icon-color": ["get", "color"],
            "icon-halo-color": "rgba(5,10,19,0.95)",
            "icon-halo-width": 1.3,
          },
        });
        const detachPoints = attachLayerInteractions(map, "pp-points", (e: any) => {
          const f = e.features?.[0];
          if (!f) return;
          const p = f.properties;
          const dossierKey = `powerplant:${p.plantId}:${Date.now()}`;
          setDetail({
            kind: "powerplant",
            title: p.name,
            subtitle: `${POWER_FUEL_LABEL[p.fuel] || p.fuel} · ${Number(p.mw).toLocaleString()} MW`,
            // design 1g chip row (MW fixed in both unit systems)
            stats: [
              { label: "Type", value: String(POWER_FUEL_LABEL[p.fuel] || p.fuel || "—").replace(/ plant$/i, "") },
              { label: "Cap MW", value: Number(p.mw) ? Number(p.mw).toLocaleString() : "—" },
              { label: "Position", value: (p.verified === true || p.verified === "true") ? "verified" : "approx" },
            ],
            sourceTag: "GPPD/EIA",
            body: `${p.owner ? `Operator: ${p.owner}\n` : ""}` +
                  `${p.verified === true || p.verified === "true"
                     ? "Position imagery-verified.\n"
                     : "Position approximate (registry-reported — GPPD/EIA-860).\n"}` +
                  // wind-centroid caveat (position audit 2026-07-18): a CORRECT
                  // wind-farm point is the farm centroid — turbines spread over
                  // km around it, so imagery at the exact marker can honestly
                  // show empty ground (the human's screenshot case, distinct
                  // from the 4 genuinely-wrong coords the audit fixed).
                  `${p.fuel === "wind"
                     ? "Wind farms span many turbines — this marker is the farm centroid; the nearest turbine may be a few km away.\n"
                     : ""}` +
                  `Static reference data — WRI GPPD v1.3.0 (CC BY 4.0) + EIA-860.`,
            dossierKey,
          });
          fetchDossier(dossierKey, `facility:plant:${p.plantId}`, e.lngLat?.lat, e.lngLat?.lng);
        });
        detach = () => { detachPoints(); };
        setStatus("powerplants", "active", d.count ?? d.plants.length,
          `top ${d.verified_count ?? 100} by MW imagery-verified · rest approximate`);
      },
      (failures) => setStatus("powerplants", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.powerplants, mapReady, mapSettled, setStatus]);

  // ── EPA CAMD CEMS plant operations (RAW; ground-truth utilization, TX
  // pilot — server/epaCamd.ts, research/experiments.md 2026-07-18). One
  // marker per facility, the vt-power silhouette (same "kind" as the GPPD
  // powerplants layer above) tinted by camdUtilizationColor — a DATA-DRIVEN
  // second dimension (real EPA CEMS operating-hours utilization), not fuel
  // type: this stream's whole point is ground truth for OTHER inference
  // roots, so the map leads with the number that's actually new. Facilities
  // whose facility/attributes join missed (lat/lon null) are skipped
  // honestly rather than guessed. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.plant_operations) {
      try {
        if (map.getLayer("camd-plants-pt")) map.removeLayer("camd-plants-pt");
        if (map.getSource("camd-plants")) map.removeSource("camd-plants");
      } catch {}
      setStatus("plant_operations", "off");
      return;
    }
    if (!mapSettled) { setStatus("plant_operations", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("plant_operations", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/plant-operations", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted) return;
        if (d.warming_up) { setStatus("plant_operations", "loading", 0, "warming up — first EPA CAMD quarter still loading (quarterly cadence)"); return; }
        if (!Array.isArray(d.facilities)) throw new Error("no facilities in response");
        if (map.getSource("camd-plants")) return;
        const geoFacilities = d.facilities.filter((f: any) => Number.isFinite(f.lat) && Number.isFinite(f.lon));
        map.addSource("camd-plants", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: geoFacilities.map((f: any) => {
              const pct = camdUtilizationPct(f.sumOpTime, f.unitCount, d.year, d.quarter);
              return {
                type: "Feature",
                geometry: { type: "Point", coordinates: [f.lon, f.lat] },
                properties: {
                  facilityId: f.facilityId, name: f.facilityName || `Facility ${f.facilityId}`,
                  unitCount: f.unitCount, sumOpTime: f.sumOpTime, sumGrossLoad: f.sumGrossLoad,
                  primaryFuelInfo: f.primaryFuelInfo, ownerOperator: f.ownerOperator,
                  utilizationPct: pct,
                  icon: "vt-power", color: camdUtilizationColor(pct),
                },
              };
            }),
          } as any,
        });
        map.addLayer({
          id: "camd-plants-pt", type: "symbol", source: "camd-plants",
          layout: {
            "icon-image": ["get", "icon"],
            "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.35, 6, 0.55, 10, 0.85],
            "icon-allow-overlap": false,
          },
          paint: {
            "icon-color": ["get", "color"],
            "icon-halo-color": "rgba(5,10,19,0.95)",
            "icon-halo-width": 1.3,
          },
        });
        detach = attachLayerInteractions(map, "camd-plants-pt", (e: any) => {
          const f = e.features?.[0];
          if (!f) return;
          const p = f.properties;
          const pct = typeof p.utilizationPct === "number" ? p.utilizationPct : null;
          const dossierKey = `camdplant:${p.facilityId}:${Date.now()}`;
          setDetail({
            kind: "camdplant",
            title: p.name,
            subtitle: `EPA CAMD ground truth · TX · ${d.year} Q${d.quarter}`,
            stats: [
              { label: "Utilization", value: pct != null ? `${(pct * 100).toFixed(0)}%` : "—" },
              { label: "Units", value: String(p.unitCount ?? "—") },
              { label: "Op hours", value: Number.isFinite(p.sumOpTime) ? Number(p.sumOpTime).toLocaleString() : "—" },
              { label: "Gross load", value: Number.isFinite(p.sumGrossLoad) ? `${Number(p.sumGrossLoad).toLocaleString()} MW-days` : "—" },
            ],
            sourceTag: "EPA CAMD CEMS",
            body: `${p.primaryFuelInfo ? `Primary fuel: ${p.primaryFuelInfo}\n` : ""}` +
                  `${p.ownerOperator ? `Operator: ${p.ownerOperator}\n` : ""}` +
                  `Utilization = operating hours actually reported to EPA's Continuous Emissions Monitoring system, as a fraction of every possible unit-hour in ${d.year} Q${d.quarter} — direct ground truth, not a modeled estimate.\n` +
                  `v1 pilot scope: Texas only. ${d.key_mode === "shared api.data.gov DEMO_KEY (rate-limited)" ? "Served via the shared api.data.gov DEMO_KEY." : "Served via a dedicated EPA CAMD API key."}\n` +
                  `RAW ground-truth reading, no predictive claim — this stream exists to validate OTHER inference roots (satellite/imagery power-utilization estimators), not as a trading signal itself.`,
            dossierKey,
          });
          fetchDossier(dossierKey, null, e.lngLat?.lat, e.lngLat?.lng);
        });
        setStatus("plant_operations", "active", geoFacilities.length,
          `${d.year} Q${d.quarter} · TX pilot · ${d.facilities.length - geoFacilities.length} unmatched (no position)`);
      },
      (failures) => setStatus("plant_operations", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.plant_operations, mapReady, mapSettled, setStatus]);

  // ── NRC daily reactor status (RAW; server/nrcReactorStatus.ts joins
  // today's per-unit % power onto the nuclear-plant registry's lat/lon).
  // Same vt-nuclear silhouette the static powerplants/HIFLD layers use for
  // fuel type (SYMBOLS NOT DOTS: same KIND, so same shape) — color here is
  // instead the DATA-DRIVEN operating-status tier (full/reduced/outage/
  // unknown), the plant_operations/camdUtilizationColor precedent applied
  // to nuclear-specific live status rather than EPA utilization. Off by
  // default (reference layer, same precedent as plant_operations/buoys). ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.nrc_reactor_status) {
      try {
        if (map.getLayer("nrc-reactor-pt")) map.removeLayer("nrc-reactor-pt");
        if (map.getSource("nrc-reactor")) map.removeSource("nrc-reactor");
      } catch {}
      setStatus("nrc_reactor_status", "off");
      return;
    }
    if (!mapSettled) { setStatus("nrc_reactor_status", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("nrc_reactor_status", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/nrc-reactor-status", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted) return;
        if (d.warming_up) { setStatus("nrc_reactor_status", "loading", 0, "warming up — first NRC daily report still loading"); return; }
        if (!Array.isArray(d.plants)) throw new Error("no plants in response");
        if (map.getSource("nrc-reactor")) return;
        map.addSource("nrc-reactor", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: d.plants.map((p: any) => ({
              type: "Feature",
              geometry: { type: "Point", coordinates: [p.lon, p.lat] },
              properties: {
                idx: p.idx, name: p.name, mw: p.mw, owner: p.owner,
                avgPower: p.avgPower, plantStatus: p.status,
                units: JSON.stringify(p.units),
                icon: "vt-nuclear", color: nrcReactorStatusColor(p.status),
              },
            })),
          } as any,
        });
        map.addLayer({
          id: "nrc-reactor-pt", type: "symbol", source: "nrc-reactor",
          layout: {
            "icon-image": ["get", "icon"],
            "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.35, 6, 0.55, 10, 0.85],
            "icon-allow-overlap": false,
          },
          paint: {
            "icon-color": ["get", "color"],
            "icon-halo-color": "rgba(5,10,19,0.95)",
            "icon-halo-width": 1.3,
          },
        });
        detach = attachLayerInteractions(map, "nrc-reactor-pt", (e: any) => {
          const f = e.features?.[0];
          if (!f) return;
          const p = f.properties;
          const units: { unit: string; power: number | null }[] = JSON.parse(p.units || "[]");
          const avgPower = typeof p.avgPower === "number" ? p.avgPower : null;
          const statusLabel: Record<string, string> = { full: "Full power", reduced: "Reduced power", outage: "Outage", unknown: "No reading today" };
          const dossierKey = `nrcreactor:${p.idx}:${Date.now()}`;
          setDetail({
            kind: "nrcreactor",
            title: p.name,
            subtitle: `${statusLabel[p.plantStatus] || p.plantStatus} · ${avgPower != null ? `${avgPower.toFixed(0)}% avg` : "—"} · ${units.length} unit${units.length === 1 ? "" : "s"}`,
            stats: [
              { label: "Status", value: statusLabel[p.plantStatus] || p.plantStatus || "—" },
              { label: "Avg power", value: avgPower != null ? `${avgPower.toFixed(0)}%` : "—" },
              { label: "Units", value: String(units.length) },
              { label: "Cap MW", value: Number(p.mw) ? Number(p.mw).toLocaleString() : "—" },
            ],
            sourceTag: "NRC Power Reactor Status",
            body: `${p.owner ? `Operator: ${p.owner}\n` : ""}` +
                  `Per-unit % of rated thermal power today:\n` +
                  units.map((u) => `  ${u.unit}: ${u.power != null ? `${u.power}%` : "not reported"}`).join("\n") +
                  `\n\nU.S. NRC daily Power Reactor Status Report — NRC collects this once daily (4am-8am ET), not a live/real-time feed. RAW ground-truth reading, no predictive claim — outage-adjacent signals stay gate-locked until ladder validation.`,
            dossierKey,
          });
          fetchDossier(dossierKey, `facility:plant:${p.idx}`, e.lngLat?.lat, e.lngLat?.lng);
        });
        setStatus("nrc_reactor_status", "active", d.plants.length, `NRC daily reactor status — ${d.date || "latest"}`);
      },
      (failures) => setStatus("nrc_reactor_status", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.nrc_reactor_status, mapReady, mapSettled, setStatus]);

  // ── FAA National Airspace System status (RAW; ground stops/GDPs/delays/
  // closures — a rolling snapshot, not an event log, per server/faaStatus.ts's
  // own docstring naming this map layer as the deliberate follow-up once a
  // coordinate table existed). Position comes from a CURATED major-airport
  // table (client/src/lib/faaAirports.ts) — an ARPT code we don't have
  // coordinates for is honestly omitted, never guessed. Color is the event
  // TYPE the feed itself reports (ground stop/closure/GDP/delay), never a
  // graded severity inferred from the free-text avg/max delay strings. Off
  // by default (reference layer, same precedent as buoys/quakes). ──
  useEffect(() => {
    const map = mapRef.current;
    if (!enabled.faa_airports) {
      try {
        if (map?.getLayer("faa-airports-sym")) map.removeLayer("faa-airports-sym");
        if (map?.getSource("faa-airports")) map.removeSource("faa-airports");
      } catch {}
      setStatus("faa_airports", "off");
      return;
    }
    if (!map || !mapReady) return;
    setStatus("faa_airports", "loading");
    let stop = false;
    let detach = () => {};
    const load = async () => {
      try {
        const r = await fetch("/api/data/airport-status");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("faa_airports", "loading", 0, "warming up — first poll can take a minute"); return; }
        const events: any[] = d.events || [];
        const matched = events
          .map((e) => ({ e, coord: AIRPORT_COORDS[e.airport] }))
          .filter((x): x is { e: any; coord: NonNullable<typeof x.coord> } => !!x.coord);
        const fc = {
          type: "FeatureCollection",
          features: matched.map(({ e, coord }) => ({
            type: "Feature",
            geometry: { type: "Point", coordinates: [coord.lon, coord.lat] },
            properties: {
              airport: e.airport, name: coord.name, city: coord.city, state: coord.state,
              type: e.type, reason: e.reason, avg: e.avg, max: e.max, min: e.min,
              trend: e.trend, direction: e.direction, end_time: e.end_time, reopen: e.reopen,
              update_time: e.update_time, color: faaEventColor(e.type),
            },
          })),
        };
        const src: any = map.getSource("faa-airports");
        if (src) {
          src.setData(fc as any);
        } else {
          map.addSource("faa-airports", { type: "geojson", data: fc as any });
          map.addLayer({
            id: "faa-airports-sym", type: "symbol", source: "faa-airports",
            layout: {
              "icon-image": "vt-airport",
              "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.4, 8, 0.7],
              "icon-allow-overlap": true,
              "icon-ignore-placement": true,
            },
            paint: { "icon-color": ["get", "color"], "icon-halo-color": "rgba(5,10,19,0.95)", "icon-halo-width": 1.3 },
          });
          detach = attachLayerInteractions(map, "faa-airports-sym", (e: any) => {
            const f = e.features?.[0];
            if (!f) return;
            const p = f.properties;
            const dossierKey = `faaairport:${p.airport}:${Date.now()}`;
            setDetail({
              kind: "faaairport",
              title: `${p.name || p.airport} (${p.airport})`,
              subtitle: `${faaEventLabel(p.type)} · ${p.city || "—"}, ${p.state || "—"}`,
              stats: [
                { label: "Event", value: faaEventLabel(p.type) },
                { label: "Avg delay", value: p.avg || "—" },
                { label: "Max delay", value: p.max || "—" },
                { label: "Trend", value: p.trend || "—" },
              ],
              sourceTag: "FAA NAS Status",
              body: `${p.reason ? `Reason: ${p.reason}\n` : ""}` +
                    `${p.direction ? `Direction: ${p.direction}\n` : ""}` +
                    `${p.end_time ? `Published end time: ${p.end_time}\n` : ""}` +
                    `${p.reopen ? `Published reopen time: ${p.reopen}\n` : ""}` +
                    `Feed update time: ${p.update_time || "unknown"}\n\n` +
                    `FAA National Airspace System Status — rolling snapshot, not an event log; durations are lower bounds from our own capture time, not published start-to-end durations. Displayed as-is, not for safety-of-life use.`,
              dossierKey,
            });
            // Airport status events aren't Everything Graph nodes — lat/lon-only dossier.
            fetchDossier(dossierKey, null, e.lngLat?.lat, e.lngLat?.lng);
          });
        }
        const unmatched = events.length - matched.length;
        setStatus("faa_airports", "active", matched.length,
          `NAS snapshot${unmatched ? ` · ${unmatched} event(s) at airports outside our coordinate table` : ""}`);
      } catch {
        if (!stop) setStatus("faa_airports", "error");
      }
    };
    load();
    // 15-min refresh, hidden-tab gated (matches server's 15-min poll cadence)
    const iv = pollWhenVisible(load, 15 * 60_000);
    return () => { stop = true; iv(); detach(); };
  }, [enabled.faa_airports, mapReady, setStatus]);

  // ── Flight restrictions (RAW; GET /api/data/swim/notam/tfrs, the FAA notice
  // feed's restrictions in force now or starting within 6 hours, and the US
  // restrictions on the FAA's own public list, each row labelled). Parsing,
  // kind, shape, caps and every sentence are lib/air/flightRestrictions.ts.
  // Drawn: a tinted area per restriction (its own outline, as sent or as the
  // FAA publishes it, solid; an outline
  // read from the notice's text dotted; the notice's index circle, which is
  // larger than the restriction, dashed), and one
  // vt-airspace symbol whose colour is the kind. RENDERING & MOTION LAW: no
  // map-event handler (I); at most 2,000 restrictions and 512 corners an
  // outline, thinned above that (IV); every request is aborted and both
  // sources and all five layers removed on toggle-off (IV); the status line
  // says when the feed's last notice arrived, and a failed read keeps what is
  // drawn and says so (V). Off by default. ──
  const flightRestrictionRowsRef = useRef<{ rows: Map<string, FlightRestriction>; kept: boolean; list: FaaListView | null }>({ rows: new Map(), kept: false, list: null });
  useEffect(() => {
    const map = mapRef.current;
    if (!enabled.flight_restrictions) {
      removeRestrictions(map);
      flightRestrictionRowsRef.current = { rows: new Map(), kept: false, list: null };
      setStatus("flight_restrictions", "off");
      return;
    }
    if (!map || !mapReady) return;
    setStatus("flight_restrictions", "loading");
    let stop = false;
    let drawn = false;
    let attached = false;
    let detach = () => {};
    let ctl: AbortController | null = null;
    const load = async () => {
      ctl?.abort();
      const mine = (ctl = new AbortController());
      try {
        const r = await fetch("/api/data/swim/notam/tfrs", { signal: mine.signal });
        if (!r.ok) throw new Error(String(r.status));
        const v = parseFlightRestrictions(await r.json());
        if (stop || mine.signal.aborted) return;
        if (!v) throw new Error("shape");
        flightRestrictionRowsRef.current = { rows: new Map(v.rows.map((x) => [x.id, x])), kept: v.kept, list: v.faaList };
        drawRestrictions(map, v.rows);
        // once per run of this effect: the layers can outlive a run (the map
        // becoming ready again), the click handlers do not
        if (!attached) {
          attached = true;
          detach = attachLayerInteractions(map, RESTRICTION_CLICK_LAYERS, (e: { features?: Array<{ properties?: { id?: string } }> }) => {
            const held = flightRestrictionRowsRef.current;
            const row = held.rows.get(e.features?.[0]?.properties?.id ?? "");
            if (!row) return;
            const card = restrictionCard(row, Date.now(), { km: (km, digits) => fmtKm(km, digits), meters: (m) => fmtMeters(m) }, held.kept, held.list);
            const dossierKey = `flightrestriction:${row.id}:${Date.now()}`;
            setDetail({ kind: "flightrestriction", ...card, dossierKey });
            // a restriction is not an Everything Graph node: place-only dossier at its symbol
            fetchDossier(dossierKey, null, row.center[1], row.center[0]);
          });
        }
        drawn = true;
        setStatus("flight_restrictions", "active", v.rows.length, flightRestrictionStatus(v, Date.now()));
      } catch (err) {
        if (stop || mine.signal.aborted) return;
        setStatus("flight_restrictions", "error", undefined,
          drawn ? "the last read failed; what is drawn is the answer before it. Retrying each minute" : "could not be read; retrying each minute");
      }
    };
    load();
    const iv = pollWhenVisible(load, FLIGHT_RESTRICTIONS_REFRESH_MS);
    return () => { stop = true; ctl?.abort(); iv(); detach(); };
  }, [enabled.flight_restrictions, mapReady, setStatus]);

  // ── CBP land-border wait times (RAW — server/cbpBorderWait.ts's own
  // manifest named this map layer "deferred with the FAA one" since
  // 2026-07-05; both coordinate tables now exist). Position comes from a
  // CURATED port-of-entry table (client/src/lib/cbpBorderCrossings.ts) —
  // a port_number we don't have coordinates for is honestly omitted, never
  // guessed. One marker per port_number (the feed reports up to 3 lane
  // classes per port); color is the WORST currently published delay across
  // that port's lanes, a raw numeric field the feed itself reports, never a
  // derived signal. Off by default (reference layer, same precedent as
  // buoys/quakes/faa_airports). ──
  useEffect(() => {
    const map = mapRef.current;
    if (!enabled.border_waits) {
      try {
        if (map?.getLayer("border-waits-sym")) map.removeLayer("border-waits-sym");
        if (map?.getSource("border-waits")) map.removeSource("border-waits");
      } catch {}
      setStatus("border_waits", "off");
      return;
    }
    if (!map || !mapReady) return;
    setStatus("border_waits", "loading");
    let stop = false;
    let detach = () => {};
    const load = async () => {
      try {
        const r = await fetch("/api/data/border-waits");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("border_waits", "loading", 0, "warming up — first poll can take a minute"); return; }
        const waits: any[] = d.waits || [];
        const byPort = new Map<string, any[]>();
        for (const w of waits) {
          const arr = byPort.get(w.port_number);
          if (arr) arr.push(w); else byPort.set(w.port_number, [w]);
        }
        const matched: { port_number: string; coord: BorderCrossingCoord; lanes: any[] }[] = [];
        let unmatched = 0;
        byPort.forEach((lanes, port_number) => {
          const coord = BORDER_CROSSING_COORDS[port_number];
          if (!coord) { unmatched++; return; }
          matched.push({ port_number, coord, lanes });
        });
        const fc = {
          type: "FeatureCollection",
          features: matched.map(({ port_number, coord, lanes }) => {
            const delays = lanes.map((l) => l.delay_min).filter((v): v is number => v != null);
            const worst = delays.length ? Math.max(...delays) : null;
            return {
              type: "Feature",
              geometry: { type: "Point", coordinates: [coord.lon, coord.lat] },
              properties: {
                port_number, name: coord.name, city: coord.city, state: coord.state,
                border: lanes[0]?.border || null,
                worstDelay: worst,
                color: borderDelayColor(worst),
                lanes: JSON.stringify(lanes),
              },
            };
          }),
        };
        const src: any = map.getSource("border-waits");
        if (src) {
          src.setData(fc as any);
        } else {
          map.addSource("border-waits", { type: "geojson", data: fc as any });
          map.addLayer({
            id: "border-waits-sym", type: "symbol", source: "border-waits",
            layout: {
              "icon-image": "vt-bordercrossing",
              "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.4, 8, 0.7],
              "icon-allow-overlap": true,
              "icon-ignore-placement": true,
            },
            paint: { "icon-color": ["get", "color"], "icon-halo-color": "rgba(5,10,19,0.95)", "icon-halo-width": 1.3 },
          });
          detach = attachLayerInteractions(map, "border-waits-sym", (e: any) => {
            const f = e.features?.[0];
            if (!f) return;
            const p = f.properties;
            let lanes: any[] = [];
            try { lanes = JSON.parse(p.lanes || "[]"); } catch {}
            const dossierKey = `borderwait:${p.port_number}:${Date.now()}`;
            setDetail({
              kind: "borderwait",
              title: `${p.name} (${p.city}, ${p.state})`,
              subtitle: `${p.border || "US Border"} · worst lane: ${borderDelayLabel(p.worstDelay)}`,
              stats: lanes.slice(0, 4).map((l) => ({
                label: borderLaneLabel(l.lane), value: borderDelayLabel(l.delay_min),
              })),
              sourceTag: "CBP Border Wait Times",
              body: lanes.map((l) =>
                `${borderLaneLabel(l.lane)}: ${l.status || "—"}` +
                (l.lanes_open != null ? ` · ${l.lanes_open} lane(s) open` : "") +
                (l.update_time ? ` · updated ${l.update_time}` : "")
              ).join("\n") +
                `\n\nCBP Border Wait Times — hourly snapshot, published locally by each crossing's serving region. Displayed as-is, not for safety-of-life use.`,
              dossierKey,
            });
            // Border crossings aren't Everything Graph nodes — lat/lon-only dossier.
            fetchDossier(dossierKey, null, e.lngLat?.lat, e.lngLat?.lng);
          });
        }
        setStatus("border_waits", "active", matched.length,
          `hourly snapshot${unmatched ? ` · ${unmatched} port(s) outside our coordinate table` : ""}`);
      } catch {
        if (!stop) setStatus("border_waits", "error");
      }
    };
    load();
    // hourly refresh, hidden-tab gated (matches server's hourly poll cadence)
    const iv = pollWhenVisible(load, 60 * 60_000);
    return () => { stop = true; iv(); detach(); };
  }, [enabled.border_waits, mapReady, setStatus]);

  // ── EPA Superfund NPL sites (RAW/FACTUAL hazard layer; U.S. EPA SEMS, public
  // domain — first Location Context Engine hazard layer. Points colored by NPL
  // status; every site passed the server-side data-quality gate. Facts only —
  // location/status/HRS score — never a risk claim about a specific property. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.superfund) {
      try {
        if (map.getLayer("superfund-pts")) map.removeLayer("superfund-pts");
        if (map.getSource("superfund")) map.removeSource("superfund");
      } catch {}
      setStatus("superfund", "off");
      return;
    }
    if (!mapSettled) { setStatus("superfund", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("superfund", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/superfund", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted) return;
        if (!Array.isArray(d.sites)) throw new Error("no sites in response");
        if (d.warming_up) { setStatus("superfund", "loading", undefined, "warming up — EPA fetch in progress"); return; }
        if (map.getSource("superfund")) return;
        map.addSource("superfund", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: d.sites.map((s: any) => ({
              type: "Feature",
              geometry: { type: "Point", coordinates: [s.lon, s.lat] },
              properties: s,
            })),
          } as any,
          attribution: "U.S. EPA Superfund (SEMS/NPL), public domain",
        } as any);
        map.addLayer({
          id: "superfund-pts", type: "symbol", source: "superfund", minzoom: 3,
          layout: {
            "icon-image": "vt-superfund",
            "icon-size": ["interpolate", ["linear"], ["zoom"], 3, 0.28, 8, 0.45, 13, 0.65],
            "icon-allow-overlap": false,
          },
          paint: {
            // color by NPL status: active red, proposed orange, deleted gray
            "icon-color": ["match", ["get", "status"],
              "NPL Site", "#ef4444",
              "Proposed NPL Site", "#fb923c",
              "Deleted NPL Site", "#94a3b8",
              "Partial NPL Deletion", "#fbbf24",
              "#a78bfa"],
            "icon-halo-color": "rgba(8,12,20,0.9)", "icon-halo-width": 1,
          },
        } as any);
        detach = attachLayerInteractions(map, "superfund-pts", (e: any) => {
          const f = e.features?.[0]; if (!f) return; const p = f.properties;
          setDetail({
            kind: "superfund",
            title: p.name || "Superfund site",
            subtitle: `${p.status}${p.hrs_score != null && p.hrs_score !== "" ? ` · HRS ${Number(p.hrs_score).toFixed(1)}` : ""}`,
            body: `${[p.city, p.county && `${p.county} County`, p.state].filter(Boolean).join(", ")}\n` +
                  `${p.listed ? `Listed: ${p.listed}\n` : ""}` +
                  `${p.epa_id ? `EPA ID: ${p.epa_id}\n` : ""}` +
                  `\nEPA Superfund NPL (SEMS, public domain). Factual site record — location + status + Hazard Ranking System score as published; not a risk claim about any specific property.`,
          });
        });
        const h = d.health;
        setStatus("superfund", "active", d.sites.length,
          `U.S. EPA Superfund NPL — ${d.sites.length.toLocaleString()} sites${h?.suspect ? ` (${h.suspect} quarantined by the data-quality gate)` : ""} · ${h?.freshness || "public domain"}`);
      },
      (failures) => setStatus("superfund", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.superfund, mapReady, mapSettled, setStatus]);

  // ── PFAS drinking-water detections (RAW/FACTUAL hazard layer; EPA UCMR 5,
  // public domain — location_context_engine.md's queued PFAS item. Droplet-
  // with-chemical-ring SYMBOLS (not bare dots, per the symbols directive)
  // tinted by the COUNT of distinct PFAS compounds detected at that system —
  // a factual count, never a concentration/risk tier. Location is the
  // system's service-area centroid, an approximation (stated in the card).
  // Static artifact (server/pfas.ts), rebuilt session-side — no boot poll. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.pfas) {
      try {
        if (map.getLayer("pfas-pts")) map.removeLayer("pfas-pts");
        if (map.getSource("pfas")) map.removeSource("pfas");
      } catch {}
      setStatus("pfas", "off");
      return;
    }
    if (!mapSettled) { setStatus("pfas", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("pfas", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/pfas", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted) return;
        if (!Array.isArray(d.systems)) throw new Error("no systems in response");
        if (map.getSource("pfas")) return;
        map.addSource("pfas", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: d.systems.map((s: any) => ({
              type: "Feature",
              geometry: { type: "Point", coordinates: [s.lon, s.lat] },
              properties: s,
            })),
          } as any,
          attribution: "U.S. EPA UCMR 5, public domain",
        } as any);
        map.addLayer({
          id: "pfas-pts", type: "symbol", source: "pfas", minzoom: 3,
          layout: {
            "icon-image": "vt-pfas",
            "icon-size": ["interpolate", ["linear"], ["zoom"], 3, 0.3, 8, 0.5, 13, 0.7],
            "icon-allow-overlap": false,
          },
          paint: {
            "icon-color": ["step", ["get", "n_analytes_detected"],
              "#fde047",
              2, "#fb923c",
              4, "#f87171"],
            "icon-halo-color": "rgba(8,12,20,0.9)", "icon-halo-width": 1.1,
          },
        } as any);
        detach = attachLayerInteractions(map, "pfas-pts", (e: any) => {
          const f = e.features?.[0]; if (!f) return; const p = f.properties;
          const dets: any[] = typeof p.detections === "string" ? JSON.parse(p.detections) : (p.detections || []);
          const lines = dets.map((det: any) =>
            `  ${det.contaminant}: max ${det.max_value} ${det.units} (${det.n_detections} detection${det.n_detections === 1 ? "" : "s"}, last ${det.last_detected})`);
          setDetail({
            kind: "pfas",
            title: p.name || "Water system",
            subtitle: `${p.n_analytes_detected} PFAS compound${p.n_analytes_detected === 1 ? "" : "s"} detected${p.population_served ? ` · serves ~${Number(p.population_served).toLocaleString()} people` : ""}`,
            body: `${lines.join("\n")}\n\n` +
                  `Location is this system's service-area CENTROID (an approximation, not the exact intake). ` +
                  `EPA UCMR 5 monitoring (2023-2025 cycle), public domain. NOT an MCL-exceedance or health-risk ` +
                  `claim — PFAS MCL compliance monitoring under the 2024 NPDWR doesn't begin until 2027-2029, ` +
                  `and UCMR5 predates that compliance data. Marker color is a display bucket of the detected-` +
                  `compound COUNT (see legend), not a concentration or risk threshold.`,
          });
        });
        const h = d.health;
        setStatus("pfas", "active", d.systems.length,
          `EPA UCMR 5 — ${d.systems.length.toLocaleString()} water systems with a PFAS detection${h?.suspect ? ` (${h.suspect} quarantined by the data-quality gate)` : ""} · ${h?.freshness || "public domain"}`);
      },
      (failures) => setStatus("pfas", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.pfas, mapReady, mapSettled, setStatus]);

  // ── County cancer rates (RAW/FACTUAL hazard layer; NCI State Cancer
  // Profiles, public domain — location_context_engine.md's last queued
  // hazard layer). Choropleth FILL by county polygon (server/cdcCancer.ts
  // pre-joins geometry + rate into one ready GeoJSON FeatureCollection) —
  // deliberately NOT points/centroids: a county rate is an aggregate about
  // the whole county, and rendering it as a point would imply a location-
  // specific claim the data doesn't support (ecological fallacy guard).
  // Static artifact, rebuilt session-side on NCI's own multi-year cadence
  // — no boot poll. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.cancerrates) {
      try {
        if (map.getLayer("cancerrates-fill")) map.removeLayer("cancerrates-fill");
        if (map.getLayer("cancerrates-outline")) map.removeLayer("cancerrates-outline");
        if (map.getSource("cancerrates")) map.removeSource("cancerrates");
      } catch {}
      setStatus("cancerrates", "off");
      return;
    }
    if (!mapSettled) { setStatus("cancerrates", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("cancerrates", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/cancer-rates", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted) return;
        if (!d.geojson?.features?.length) throw new Error("no county geometry in response");
        if (map.getSource("cancerrates")) return;
        map.addSource("cancerrates", {
          type: "geojson",
          data: d.geojson,
          attribution: "NCI State Cancer Profiles, public domain",
        } as any);
        map.addLayer({
          id: "cancerrates-fill", type: "fill", source: "cancerrates",
          paint: {
            "fill-color": [
              "case",
              ["==", ["get", "incidence_rate"], null], CANCER_RATE_NO_DATA,
              ["step", ["get", "incidence_rate"],
                CANCER_RATE_STOPS[0][1],
                CANCER_RATE_STOPS[1][0], CANCER_RATE_STOPS[1][1],
                CANCER_RATE_STOPS[2][0], CANCER_RATE_STOPS[2][1],
                CANCER_RATE_STOPS[3][0], CANCER_RATE_STOPS[3][1],
                CANCER_RATE_STOPS[4][0], CANCER_RATE_STOPS[4][1],
                CANCER_RATE_STOPS[5][0], CANCER_RATE_STOPS[5][1],
              ],
            ],
            "fill-opacity": opacityOf("cancerrates") / 100,
          },
        } as any);
        map.addLayer({
          id: "cancerrates-outline", type: "line", source: "cancerrates",
          paint: { "line-color": "rgba(255,255,255,0.12)", "line-width": 0.5 },
        } as any);
        detach = attachLayerInteractions(map, "cancerrates-fill", (e: any) => {
          const f = e.features?.[0]; if (!f) return; const p = f.properties;
          const label = (n: string | null) => n || "not stated";
          setDetail({
            kind: "cancercounty",
            title: p.county || "County",
            subtitle: p.state ? `${p.state}${p.has_data ? "" : " · no NCI record"}` : (p.has_data ? "" : "no NCI record"),
            body: p.has_data
              ? `Age-adjusted incidence: ${p.incidence_rate != null ? `${p.incidence_rate} per 100,000 (trend: ${label(p.incidence_trend)})` : "suppressed (fewer than 16 reported records)"}\n` +
                `Age-adjusted mortality: ${p.mortality_rate != null ? `${p.mortality_rate} per 100,000 (trend: ${label(p.mortality_trend)})` : "suppressed (fewer than 16 reported records)"}\n\n` +
                `2018-2022, All Cancer Sites combined, all races/sexes/ages. COUNTY-LEVEL AGGREGATE STATISTIC ` +
                `ONLY — describes this county's whole reported population, NOT any specific address or resident ` +
                `(ecological fallacy). NCI State Cancer Profiles, public domain.`
              : `No NCI record for this county (outside NCI's US county coverage, e.g. Puerto Rico, or a ` +
                `boundary edge case). Not a "zero risk" reading — simply no published data here.`,
          });
        });
        const h = d.health;
        setStatus("cancerrates", "active", d.county_count,
          `NCI State Cancer Profiles — ${Number(d.county_count).toLocaleString()} US counties${h?.suspect ? ` (${h.suspect} quarantined by the data-quality gate)` : ""} · county-level aggregate, not a point claim`);
      },
      (failures) => setStatus("cancerrates", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.cancerrates, mapReady, mapSettled, setStatus]);

  // ── FEMA flood hazard zones (RAW; location_context_engine.md hazard layer
  // #3 — "the closest direct Zillow parallel"). Raster overlay rendered LIVE
  // by FEMA's own public ArcGIS MapServer (hazards.fema.gov, CORS-open,
  // verified live) via MapLibre's `{bbox-epsg-3857}` template token — the
  // same "zero server cost, tiles from someone else's public service"
  // pattern as surfacewater/forest above, no data archived by us for the
  // overlay itself (the click-anywhere dossier's flood_zone field is the
  // separate server-side point lookup, server/femaFlood.ts). FEMA's own
  // scale limit (minScale ~1:36k) means this legitimately renders blank
  // until zoomed to roughly property level — stated in the status note, not
  // a bug. field:true — opacity slider inherited. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.floodzones) {
      try {
        if (map.getLayer("fema-floodzones")) map.removeLayer("fema-floodzones");
        if (map.getSource("fema-floodzones")) map.removeSource("fema-floodzones");
      } catch {}
      setStatus("floodzones", "off");
      return;
    }
    try {
      if (!map.getSource("fema-floodzones")) {
        map.addSource("fema-floodzones", {
          type: "raster",
          tiles: [
            "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/export?" +
            "bbox={bbox-epsg-3857}&bboxSR=102100&imageSR=102100&size=256,256&format=png32&" +
            "transparent=true&layers=show:28&f=image",
          ],
          tileSize: 256, maxzoom: 16,
          attribution: "Flood hazard zones © FEMA (public domain)",
        } as any);
      }
      if (!map.getLayer("fema-floodzones")) {
        const firstMarker = (map.getStyle().layers || []).find((l: any) => ["symbol", "circle", "line"].includes(l.type));
        map.addLayer({
          id: "fema-floodzones", type: "raster", source: "fema-floodzones",
          paint: { "raster-opacity": opacityOf("floodzones") / 100 },
        } as any, firstMarker?.id);
      }
      setStatus("floodzones", "active", undefined,
        "FEMA National Flood Hazard Layer · rendered live by FEMA's own map service — only visible " +
        "zoomed to roughly property level (FEMA's own scale limit, not a bug); click anywhere for the " +
        "exact zone/SFHA status at that point");
    } catch {
      setStatus("floodzones", "error");
    }
  }, [enabled.floodzones, mapReady, setStatus]);

  // ── nuclear tests time machine (RAW/FACTUAL; SIPRI/Johnston archive catalog,
  // 1945-1998 — 2,027 located tests; 24 unlocated quarantined server-side.
  // The "Lucy" scrub: a year slider drives a GPU filter (["<=",["get","y"],
  // year]) over one static geojson source — no refetch per tick, so dragging
  // through five decades is smooth. Tests IN the selected year pulse larger.
  // SYMBOL DIRECTIVE 2026-07-12: emplacement silhouettes (airburst / surface-
  // tower / water / underground shaft) instead of dots, country tint kept,
  // yield-scaled size — what KIND of shot it was reads at a glance. Blast
  // rings are 5-psi ESTIMATES (Glasstone & Dolan cube-root scaling, 0.47 km ×
  // ∛kt, surface-burst figure) drawn as true ground-distance polygons — an
  // honest labeled estimate of severe-blast reach, NEVER fallout modeling
  // (fallout depends on weather/burial the catalog doesn't carry). Buried
  // shots get no ring: contained. Facts only otherwise. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.nucleartests) {
      try {
        for (const l of ["nuke-ring-fill", "nuke-ring-year", "nuke-pts", "nuke-year"]) if (map.getLayer(l)) map.removeLayer(l);
        for (const s of ["nucleartests", "nucleartests-rings"]) if (map.getSource(s)) map.removeSource(s);
      } catch {}
      setStatus("nucleartests", "off");
      return;
    }
    if (!mapSettled) { setStatus("nucleartests", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("nucleartests", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/nucleartests", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted || !Array.isArray(d.tests)) throw new Error("no tests in response");
        if (map.getSource("nucleartests")) return;
        map.addSource("nucleartests", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: d.tests.map((t: any) => ({
              type: "Feature", geometry: { type: "Point", coordinates: [t.lon, t.lat] },
              properties: { ...t, cls: classifyNukeTest(t.t) },
            })),
          } as any,
          attribution: "SIPRI / Johnston archive nuclear test catalog",
        } as any);
        // 5-psi blast-radius rings as true ground-distance polygons (48-gon,
        // equirectangular — radii are a few km, distortion negligible). Only
        // above-ground/water shots with a catalogued yield get one.
        const ringFeatures: any[] = [];
        for (const t of d.tests) {
          const rkm = blastRadiusKm(t.kt, t.t);
          if (!rkm) continue;
          const dLat = rkm / 111.32;
          const dLon = rkm / (111.32 * Math.max(0.15, Math.cos((t.lat * Math.PI) / 180)));
          const ring: [number, number][] = [];
          for (let i = 0; i <= 48; i++) {
            const a = (i * 2 * Math.PI) / 48;
            ring.push([t.lon + dLon * Math.cos(a), t.lat + dLat * Math.sin(a)]);
          }
          ringFeatures.push({
            type: "Feature", geometry: { type: "Polygon", coordinates: [ring] },
            properties: { y: t.y, kt: t.kt },
          });
        }
        map.addSource("nucleartests-rings", {
          type: "geojson",
          data: { type: "FeatureCollection", features: ringFeatures } as any,
        } as any);
        // cumulative faint blast footprints up to the selected year…
        map.addLayer({
          id: "nuke-ring-fill", type: "fill", source: "nucleartests-rings",
          filter: ["<=", ["get", "y"], histYear],
          paint: { "fill-color": "rgba(253,224,71,0.05)", "fill-outline-color": "rgba(253,224,71,0.18)" },
        } as any);
        // …and the selected year's rings bright
        map.addLayer({
          id: "nuke-ring-year", type: "line", source: "nucleartests-rings",
          filter: ["==", ["get", "y"], histYear],
          paint: { "line-color": "#fde047", "line-width": 1.6, "line-opacity": 0.85 },
        } as any);
        // emplacement silhouette, country tint, yield-scaled size
        const kt = ["coalesce", ["to-number", ["get", "kt"], 0], 0] as any;
        const sizeAt = (base: number) =>
          ["min", base * 2.4, ["+", base, ["/", ["sqrt", kt], 90 / base]]] as any;
        map.addLayer({
          id: "nuke-pts", type: "symbol", source: "nucleartests",
          filter: ["<=", ["get", "y"], histYear],
          layout: {
            "icon-image": ["match", ["get", "cls"],
              "air", NUKE_CLASS_ICON.air, "water", NUKE_CLASS_ICON.water,
              "underground", NUKE_CLASS_ICON.underground, NUKE_CLASS_ICON.ground],
            "icon-size": ["interpolate", ["linear"], ["zoom"], 2, sizeAt(0.34), 8, sizeAt(0.62)],
            "icon-allow-overlap": true,      // history must not decimate under collision
          },
          paint: {
            "icon-color": ["match", ["get", "c"],
              "USA", NUKE_COUNTRY_COLOR.USA, "USSR", NUKE_COUNTRY_COLOR.USSR,
              "FRANCE", NUKE_COUNTRY_COLOR.FRANCE, "UK", NUKE_COUNTRY_COLOR.UK,
              "CHINA", NUKE_COUNTRY_COLOR.CHINA, "INDIA", NUKE_COUNTRY_COLOR.INDIA,
              "PAKIST", NUKE_COUNTRY_COLOR.PAKIST, "#94a3b8"],
            "icon-halo-color": "rgba(8,12,20,0.9)", "icon-halo-width": 1.1,
          },
        } as any);
        // tests detonated IN the selected year: bright pulse ring on top
        map.addLayer({
          id: "nuke-year", type: "circle", source: "nucleartests",
          filter: ["==", ["get", "y"], histYear],
          paint: {
            "circle-radius": ["interpolate", ["linear"], ["zoom"], 2, 11, 8, 20] as any,
            "circle-color": "rgba(0,0,0,0)",
            "circle-stroke-color": "#fde047", "circle-stroke-width": 2,
          },
        } as any);
        detach = attachLayerInteractions(map, "nuke-pts", (e: any) => {
          const f = e.features?.[0]; if (!f) return; const t = f.properties;
          const CTRY: Record<string, string> = { USA: "United States", USSR: "Soviet Union", UK: "United Kingdom", FRANCE: "France", CHINA: "China", INDIA: "India", PAKIST: "Pakistan" };
          const CTRY_SHORT: Record<string, string> = { USA: "USA", USSR: "USSR", UK: "UK", FRANCE: "France", CHINA: "China", INDIA: "India", PAKIST: "Pakistan" };
          const rkm = blastRadiusKm(t.kt, t.t);
          // who fired it vs WHERE: a UK test in Nevada reads "United Kingdom
          // test · in USA" (human, 2026-09-28: "It's in the usa")
          const host = siteHostCountry(t.r);
          const away = host && !testedAtHome(t.c, host);
          setDetail({
            kind: "nuketest",
            title: t.n && t.n !== "NA" ? t.n : "Nuclear test",
            subtitle: `${CTRY[t.c] || t.c} test${away ? ` · in ${host}` : ""} · ${t.d}${t.kt ? ` · ${Number(t.kt).toLocaleString()} kt` : ""}`,
            // §5 chip row — catalogued fields (yield in kt, catalog convention)
            stats: [
              { label: "Yield kt", value: t.kt ? Number(t.kt).toLocaleString() : "n/a" },
              // who FIRED it — not where: every UK test from 1962 on was a
              // joint shot at the US Nevada Test Site (see "Site" in the body)
              { label: "Tested by", value: CTRY_SHORT[t.c] || t.c || "—" },
              // date stays in the subtitle; this chip answers "where"
              { label: "Tested in", value: host ? host.split(" (")[0] : "—" },
            ],
            sourceTag: "FOA/SIPRI",
            body: `${t.r ? `Site: ${decodeSite(t.r)}\n` : ""}` +
                  `${t.loc === "site" ? `${siteLocationNote(t, (km) => fmtKm(km, 0))}\n` : ""}` +
                  `Conducted by: ${testingAgency(t.c, t.y)}\n\n` +
                  `How it was fired: ${decodeType(t.t)}.\n` +
                  `Why (catalog purpose): ${decodePurpose(t.p)}.\n\n` +
                  `Yield: ${yieldContext(t.kt)}\n` +
                  `${rkm ? `Ring on map: ~${fmtKm(rkm, 1)} severe-blast (5 psi) radius ESTIMATE — Glasstone & Dolan cube-root scaling from the catalogued yield. An estimate of blast reach, not fallout: fallout depends on weather and burst height the catalog doesn't record.\n` :
                          `No ring on map: ${Number(t.kt) > 0 ? "buried shot — blast contained underground" : "yield not catalogued, so no radius is estimated"}.\n`}` +
                  `\nSource: the "Nuclear Explosions 1945–1998" catalog (Bergkvist & Ferm, Swedish Defence Research Establishment FOA / SIPRI) — the standard open historical record of all known tests: who, when, where, yield, emplacement and stated purpose. Locations${t.loc === "site" ? " (except this test's — see Map position above)" : ""} and yields as catalogued (yields are the catalog's upper estimates).`,
          });
        });
        setStatus("nucleartests", "active", d.count,
          `${d.count.toLocaleString()} tests 1945–1998 (${d.quarantined} unlocated, quarantined) — symbols = how fired (air/surface/water/underground), color = country, ring = 5-psi blast estimate. Drag the year bar to travel`);
      },
      (failures) => setStatus("nucleartests", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
    // note: histYear is applied by the cheap setFilter effect below, not here —
    // the source/layers mount once, the filter moves per tick.
  }, [enabled.nucleartests, mapReady, mapSettled, setStatus]);

  // ── ambient radiation monitors (RAW; observed gamma dose-rate readings
  // from four national networks — BfS DE, Health Canada, STUK/FMI FI, EPA
  // RadNet US. Trefoil symbols tinted by dose DISPLAY band (bucket edges are
  // presentation, stated in the legend — not health thresholds); CPM-only
  // stations neutral-tinted, never converted to dose. US markers are
  // city-approximate and say so. No interpolation, no modeling. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.radiation) {
      try {
        for (const l of ["radiation-pt", "radiation-area-fill", "radiation-area-line"]) if (map.getLayer(l)) map.removeLayer(l);
        for (const s of ["radiation", "radiation-areas"]) if (map.getSource(s)) map.removeSource(s);
      } catch {}
      setStatus("radiation", "off");
      return;
    }
    if (!mapSettled) { setStatus("radiation", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("radiation", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/radiation", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted) return;
        if (d.warming_up) throw new Error("radiation feed warming up");
        if (!Array.isArray(d.stations) || !d.stations.length) throw new Error("no stations");
        if (map.getSource("radiation")) return;
        // EXACT-location stations (DE/CA/FI) keep the trefoil pin; US RadNet
        // stations are city-approximate, so a pin would fake precision — they
        // render instead as a translucent circle spanning roughly the CITY's
        // land area (rkm = equivalent-circle radius from the Census gazetteer):
        // "the instrument is somewhere in this shaded area."
        const exact = d.stations.filter((s: any) => s.approx !== true);
        const approx = d.stations.filter((s: any) => s.approx === true);
        map.addSource("radiation", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: exact.map((s: any) => ({
              type: "Feature", geometry: { type: "Point", coordinates: [s.lon, s.lat] },
              properties: { ...s, band: radiationBandColor(s.value, s.unit) },
            })),
          } as any,
          attribution: "BfS · Health Canada · STUK/FMI · EPA RadNet",
        } as any);
        // geodesic 48-gon per approx station (true ground distance, same
        // approach as the nuclear blast rings; radii are 2-25 km so
        // equirectangular distortion is negligible)
        map.addSource("radiation-areas", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: approx.map((s: any) => {
              const rkm = Number(s.rkm) > 0 ? Number(s.rkm) : 6;
              const dLat = rkm / 111.32;
              const dLon = rkm / (111.32 * Math.max(0.15, Math.cos((s.lat * Math.PI) / 180)));
              const ring: [number, number][] = [];
              for (let i = 0; i <= 48; i++) {
                const a = (i * 2 * Math.PI) / 48;
                ring.push([s.lon + dLon * Math.cos(a), s.lat + dLat * Math.sin(a)]);
              }
              return {
                type: "Feature", geometry: { type: "Polygon", coordinates: [ring] },
                properties: { ...s, band: radiationBandColor(s.value, s.unit) },
              };
            }),
          } as any,
          attribution: "EPA RadNet (public domain)",
        } as any);
        map.addLayer({
          id: "radiation-area-fill", type: "fill", source: "radiation-areas",
          paint: { "fill-color": ["get", "band"], "fill-opacity": 0.16 },
        } as any);
        map.addLayer({
          id: "radiation-area-line", type: "line", source: "radiation-areas",
          paint: { "line-color": ["get", "band"], "line-opacity": 0.65, "line-width": 1.4, "line-dasharray": [3, 2] },
        } as any);
        map.addLayer({
          id: "radiation-pt", type: "symbol", source: "radiation",
          layout: {
            "icon-image": "vt-radiation",
            "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.32, 8, 0.55, 12, 0.75],
            "icon-allow-overlap": false,
          },
          paint: {
            "icon-color": ["get", "band"],
            "icon-halo-color": "rgba(8,12,20,0.9)", "icon-halo-width": 1.1,
          },
        } as any);
        const NETWORK_LABEL: Record<string, string> = {
          "bfs-de": "Germany — BfS ODL network (DL-DE-BY-2.0)",
          "hc-ca": "Canada — Health Canada Fixed Point Surveillance (Open Government Licence – Canada)",
          "stuk-fi": "Finland — STUK via FMI open data (CC BY 4.0)",
          "radnet-us": "United States — EPA RadNet (public domain)",
        };
        // station reporting cadence, per each network's own documentation —
        // shown so "measured N min ago" reads as normal, not stale
        const NETWORK_CADENCE: Record<string, string> = {
          "bfs-de": "this network's stations report hourly",
          "hc-ca": "this network's stations report about every 15 minutes",
          "stuk-fi": "this network's stations report every 10 minutes",
          "radnet-us": "this network's monitors report several times a day",
        };
        const onRadiationClick = (e: any) => {
          const f = e.features?.[0]; if (!f) return; const s = f.properties;
          const v = Number(s.value);
          const val = s.unit === "uSv/h"
            ? `${v.toFixed(3)} µSv/h gamma dose rate`
            : `${v.toLocaleString()} counts/min gamma (this monitor publishes count rates, not dose — we never convert)`;
          // NOT live-streaming: each card states measured-at (relative + absolute),
          // the station's own cadence, and the platform's refresh cycle.
          let when = "Measurement time not published for this reading.";
          if (s.time) {
            const ageMin = Math.max(0, Math.round((Date.now() - Date.parse(s.time)) / 60000));
            const ago = ageMin < 60 ? `${ageMin} min ago`
              : ageMin < 2880 ? `${(ageMin / 60).toFixed(1)} h ago`
              : `${Math.round(ageMin / 1440)} days ago`;
            when = `Measured ${ago} (${s.time}) — not a live stream: ${NETWORK_CADENCE[s.network] || "stations report periodically"}, and this layer refreshes on a ~3-hour cycle.`;
          }
          // factual comparison against the typical natural background range —
          // banding of the measured value, no health interpretation
          let compare = "";
          if (s.unit === "uSv/h" && Number.isFinite(v)) {
            compare = v < 0.05
              ? `How this compares: BELOW the typical natural background range (0.05–0.3 µSv/h) — nothing unusual; low-geology sites and some instruments simply read low.`
              : v <= 0.3
              ? `How this compares: WITHIN the typical natural background range (0.05–0.3 µSv/h) — the normal gamma from soil minerals and cosmic rays.`
              : v <= 1.0
              ? `How this compares: ABOVE the typical background range (0.05–0.3 µSv/h). Elevated background is common over granite and at altitude; this is the measured value, not an alert.`
              : `How this compares: WELL ABOVE the typical background range (0.05–0.3 µSv/h) — a reading this high is rare; consult the source network's own site for context. We report the published value only.`;
          } else if (s.unit === "cpm") {
            compare = `How this compares: count rates (CPM) are instrument-specific and can't be compared to the µSv/h background range — compare this station against its own history on EPA's RadNet site.`;
          }
          setDetail({
            kind: "radiation",
            title: s.name,
            subtitle: val,
            body: `${s.approx === true || s.approx === "true" ? `LOCATION IS APPROXIMATE: the shaded circle spans roughly this CITY's land area — the EPA publishes RadNet locations as "City, ST" only, so the instrument is somewhere within the circle; its exact address is not public. The reading is real.\n\n` : ""}` +
                  `${when}\n\n` +
                  `${compare}\n\n` +
                  `Network: ${NETWORK_LABEL[s.network] || s.network}\n` +
                  `Observed reading from the network's own published feed — no interpolation, no modeling, no health claim. Marker color is a display bucket of the measured value (see legend), not a threshold.`,
          });
        };
        const d1 = attachLayerInteractions(map, "radiation-pt", onRadiationClick);
        const d2 = attachLayerInteractions(map, "radiation-area-fill", onRadiationClick);
        detach = () => { d1(); d2(); };
        const nets = d.networks || {};
        setStatus("radiation", "active", d.stations.length,
          `${d.stations.length.toLocaleString()} monitors — DE ${nets["bfs-de"] ?? 0} · CA ${nets["hc-ca"] ?? 0} · FI ${nets["stuk-fi"] ?? 0} · US ${nets["radnet-us"] ?? 0}. US monitors draw as translucent city-area circles (exact addresses not public); pins elsewhere are exact. Observed readings, no modeling`);
      },
      (failures) => setStatus("radiation", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.radiation, mapReady, mapSettled, setStatus]);

  // ── nuclear fuel-cycle & production facilities (RAW/FACTUAL; Wikidata CC0,
  // 67 curated sites: enrichment, reprocessing, waste repositories, test-site
  // facilities, weapons-complex — building+trefoil symbol, category-tinted.
  // Power plants/reactors excluded (the plant layers cover them). Static. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.nukefacilities) {
      try {
        if (map.getLayer("nukefac-pt")) map.removeLayer("nukefac-pt");
        if (map.getSource("nukefacilities")) map.removeSource("nukefacilities");
      } catch {}
      setStatus("nukefacilities", "off");
      return;
    }
    if (!mapSettled) { setStatus("nukefacilities", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("nukefacilities", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/nukefacilities", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted || !Array.isArray(d.facilities)) throw new Error("no facilities");
        if (map.getSource("nukefacilities")) return;
        map.addSource("nukefacilities", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: d.facilities.map((f: any) => ({
              type: "Feature", geometry: { type: "Point", coordinates: [f.lon, f.lat] },
              properties: { ...f, tint: NUKE_FACILITY_COLOR[f.cat] || "#94a3b8" },
            })),
          } as any,
          attribution: "Wikidata (CC0 1.0)",
        } as any);
        map.addLayer({
          id: "nukefac-pt", type: "symbol", source: "nukefacilities",
          layout: {
            "icon-image": "vt-nukefacility",
            "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.42, 8, 0.75],
            "icon-allow-overlap": true,
          },
          paint: {
            "icon-color": ["get", "tint"],
            "icon-halo-color": "rgba(8,12,20,0.9)", "icon-halo-width": 1.2,
          },
        } as any);
        detach = attachLayerInteractions(map, "nukefac-pt", (e: any) => {
          const f = e.features?.[0]; if (!f) return; const p = f.properties;
          setDetail({
            kind: "nukefacility",
            title: p.n || "Nuclear facility",
            subtitle: `${p.cat}${p.country ? ` · ${p.country}` : ""}`,
            // §5 chip row — catalogued Wikidata fields only
            stats: [
              { label: "Category", value: p.cat || "—" },
              { label: "Country", value: p.country || "—" },
              { label: "Catalog", value: p.qid || "Wikidata" },
            ],
            sourceTag: "WIKIDATA CC0",
            body: `What this marker is: a nuclear fuel-cycle or production FACILITY as catalogued in Wikidata — ` +
                  `${p.cat === "Enrichment plant" ? "a plant that enriches uranium for fuel or weapons." :
                     p.cat === "Reprocessing site" ? "a site that chemically reprocesses spent nuclear fuel." :
                     p.cat === "Waste repository" ? "a radioactive-waste storage/disposal site." :
                     p.cat === "Test site" ? "a nuclear test SITE facility/region — individual detonations live in the Nuclear Tests layer." :
                     p.cat === "Weapons-complex site" ? "a nuclear-weapons design, production, or assembly site." :
                     "a nuclear facility whose Wikidata classing is generic."}\n` +
                  `\nDistinct from power plants (atom icons in the plant layers), radiation monitors (bare trefoil), ` +
                  `and accident sites (warning triangle).\n` +
                  `\nSource: Wikidata (CC0), curated 2026-07-12 — power-plant-classed items excluded, English label + ` +
                  `valid coordinates required; 4 US weapons-complex sites resolved individually (the class tree misses them). ` +
                  `Provenance: wikidata.org/wiki/${p.qid}. Locations as catalogued — no activity, output, or risk claims.`,
          });
        });
        setStatus("nukefacilities", "active", d.count,
          `${d.count} fuel-cycle & production facilities (Wikidata CC0, curated) — building-trefoil = facility, color = category; plants/reactors live in the power-plant layers`);
      },
      (failures) => setStatus("nukefacilities", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.nukefacilities, mapReady, mapSettled, setStatus]);

  // ── Methane plumes (RAW; GEM GMET satellite plume detections, STATIC
  // reference dataset — see server/gemMethane.ts). Each plume carries
  // nearestAsset from the gate-2(a) proximity join (server/
  // gemMethaneProximity.ts, research/open_questions.md's GEM METHANE-PLUME
  // × EXTRACTION-REGISTRY PROXIMITY hypothesis): the nearest catalogued GEM
  // oil/gas-extraction or coal-mine asset within 2km, or null. icon-color
  // carries WHICH registry matched (never a risk/severity claim — a
  // geometric proximity fact, not a confirmed emissions attribution). ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.methane_plumes) {
      try {
        if (map.getLayer("methane-plumes-pt")) map.removeLayer("methane-plumes-pt");
        if (map.getSource("methane-plumes")) map.removeSource("methane-plumes");
      } catch {}
      setStatus("methane_plumes", "off");
      return;
    }
    if (!mapSettled) { setStatus("methane_plumes", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("methane_plumes", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/methane-plumes", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted || !Array.isArray(d.plumes)) throw new Error("no plumes");
        if (map.getSource("methane-plumes")) return;
        map.addSource("methane-plumes", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: d.plumes.map((p: any) => {
              const matchKind: MethaneMatchKind = p.nearestAsset?.kind || "unmatched";
              return {
                type: "Feature", geometry: { type: "Point", coordinates: [p.lon, p.lat] },
                properties: { ...p, matchKind, tint: METHANE_MATCH_COLOR[matchKind] },
              };
            }),
          } as any,
          attribution: "Global Energy Monitor (CC BY 4.0)",
        } as any);
        map.addLayer({
          id: "methane-plumes-pt", type: "symbol", source: "methane-plumes",
          layout: {
            "icon-image": "vt-plume",
            "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.32, 8, 0.62],
            "icon-allow-overlap": true,
          },
          paint: {
            "icon-color": ["get", "tint"],
            "icon-halo-color": "rgba(8,12,20,0.9)", "icon-halo-width": 1.2,
          },
        } as any);
        detach = attachLayerInteractions(map, "methane-plumes-pt", (e: any) => {
          const f = e.features?.[0]; if (!f) return; const p = f.properties;
          const asset = p.nearestAsset ? (typeof p.nearestAsset === "string" ? JSON.parse(p.nearestAsset) : p.nearestAsset) : null;
          const matchKind: MethaneMatchKind = p.matchKind;
          setDetail({
            kind: "methaneplume",
            title: p.name || "Methane plume detection",
            subtitle: `${p.infrastructureType || "unclassified infrastructure"}${p.country ? ` · ${p.country}` : ""}`,
            stats: [
              { label: "Detected", value: p.observedAt ? p.observedAt.slice(0, 10) : "—" },
              { label: "Provider", value: p.provider || "—" },
              { label: "Match", value: METHANE_MATCH_LABEL[matchKind] },
              ...(asset ? [{ label: "Distance", value: fmtKm(asset.distanceKm, 2) }] : []),
            ],
            sourceTag: "GEM CC BY 4.0",
            body: `What this marker is: a satellite methane-plume detection catalogued by Global Energy Monitor's GMET ` +
                  `(${p.provider || "unspecified provider"}${p.instrument ? `, ${p.instrument}` : ""}).` +
                  `${p.emissionsKgHr != null ? ` Modeled emissions rate: ${p.emissionsKgHr.toFixed(1)} kg/hr` +
                    `${p.emissionsUncertaintyKgHr != null ? ` (±${p.emissionsUncertaintyKgHr.toFixed(1)})` : ""}.` : ""}\n\n` +
                  (asset
                    ? `Nearest catalogued GEM asset: ${asset.name || asset.id} (${asset.kind === "coal_mine" ? "coal mine" : "oil/gas extraction"}), ` +
                      `${fmtKm(asset.distanceKm, 2)} away. ` +
                      `${asset.operator ? `Operator: ${asset.operator}. ` : ""}${asset.owner ? `Owner: ${asset.owner}. ` : ""}${asset.parent ? `Parent: ${asset.parent}. ` : ""}` +
                      `${p.ambiguousMatch ? "A second catalogued asset sits nearly as close — this match is AMBIGUOUS, shown as the nearest candidate only. " : ""}` +
                      `This is a GEOMETRIC PROXIMITY FACT, not a confirmed emissions attribution — flaring, pipeline leaks, and unrelated nearby infrastructure can all produce a similar-looking match.`
                    : `No GEM oil/gas-extraction or coal-mine asset is catalogued within 2km of this detection.`) +
                  `\n\nRAW satellite detection, no predictive claim. Source: Global Energy Monitor GMET / Oil & Gas Extraction Tracker / ` +
                  `Global Coal Mine Tracker (CC BY 4.0). The plume × extraction-registry proximity hypothesis (research/open_questions.md) ` +
                  `is gate-2(a) only — this proximity join, not a validated signal.`,
          });
        });
        setStatus("methane_plumes", "active", d.count,
          `${d.count} plume detections (${d.matchedCount ?? 0} within 2km of a catalogued asset, ${d.ambiguousCount ?? 0} ambiguous) — GEM GMET CC BY 4.0`);
      },
      (failures) => setStatus("methane_plumes", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.methane_plumes, mapReady, mapSettled, setStatus]);

  // ── GEM coal-mine catalogued infrastructure (RAW; server/
  // gemCoalMineFeatures.ts) — the underlying GEM asset geometry the Methane
  // Plumes layer above already matches detections against, shown directly
  // for the first time (wishlist.md's own named follow-up to the 2026-07-21
  // route-only PR). Mine-boundary polygons render as fill+outline;
  // ventilation/degasification/other features render as SYMBOLS keyed to
  // GEM's own "mine feature category" (symbols-not-dots directive) — icon
  // shape = category, icon-color = catalogued coal grade (never an output/
  // production claim). Static reference dataset (GEM releases ~2x/year, a
  // human re-runs the ingest on delivery), mounts once per toggle-on. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    const clear = () => {
      try {
        for (const l of ["coalmine-fill", "coalmine-outline", "coalmine-pt"]) if (map.getLayer(l)) map.removeLayer(l);
        for (const s of ["coalmine-poly", "coalmine-points"]) if (map.getSource(s)) map.removeSource(s);
      } catch {}
    };
    if (!enabled.coal_mine_features) { clear(); setStatus("coal_mine_features", "off"); return; }
    if (!mapSettled) { setStatus("coal_mine_features", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("coal_mine_features", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/coal-mine-features", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted || !Array.isArray(d.features)) throw new Error("no features");
        if (map.getSource("coalmine-poly") || map.getSource("coalmine-points")) return;
        const withStyle = (f: any) => ({
          ...f,
          tint: coalGradeColor(f.coalGrade),
          icon: COAL_CATEGORY_ICON[f.category || ""] || "vt-mineinfra",
        });
        // GEM's own geometry mix (live-verified): Polygon (mine boundaries)
        // + a single MultiLineString outlier both go to the poly source (a
        // fill layer simply ignores non-polygon geometry; the line layer
        // outlines both) — everything else is a Point.
        const polys = d.features.filter((f: any) => f.geometry?.type === "Polygon" || f.geometry?.type === "MultiLineString");
        const points = d.features.filter((f: any) => f.geometry?.type === "Point");
        map.addSource("coalmine-poly", {
          type: "geojson",
          data: { type: "FeatureCollection", features: polys.map((f: any) => ({
            type: "Feature", geometry: f.geometry, properties: withStyle(f),
          })) } as any,
          attribution: "Global Energy Monitor (CC BY 4.0)",
        } as any);
        map.addSource("coalmine-points", {
          type: "geojson",
          data: { type: "FeatureCollection", features: points.map((f: any) => ({
            type: "Feature", geometry: f.geometry, properties: withStyle(f),
          })) } as any,
          attribution: "Global Energy Monitor (CC BY 4.0)",
        } as any);
        map.addLayer({
          id: "coalmine-fill", type: "fill", source: "coalmine-poly",
          paint: { "fill-color": ["get", "tint"], "fill-opacity": 0.22 },
        } as any);
        map.addLayer({
          id: "coalmine-outline", type: "line", source: "coalmine-poly",
          paint: { "line-color": ["get", "tint"], "line-width": 1.3, "line-opacity": 0.8 },
        } as any);
        map.addLayer({
          id: "coalmine-pt", type: "symbol", source: "coalmine-points",
          layout: {
            "icon-image": ["get", "icon"],
            "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.3, 8, 0.55],
            "icon-allow-overlap": false,
          },
          paint: {
            "icon-color": ["get", "tint"],
            "icon-halo-color": "rgba(8,12,20,0.9)", "icon-halo-width": 1.1,
          },
        } as any);
        const onClick = (e: any) => {
          const f = e.features?.[0]; if (!f) return; const p = f.properties;
          const catLabel = COAL_CATEGORY_LABEL[p.category] || p.category || "Coal mine feature";
          setDetail({
            kind: "coalminefeature",
            title: p.mineName || catLabel,
            subtitle: `${catLabel}${p.subcategory ? ` · ${p.subcategory}` : ""}`,
            stats: [
              { label: "Category", value: catLabel },
              { label: "Coal grade", value: p.coalGrade || "not stated" },
              { label: "Country", value: p.country || "—" },
              { label: "Owner", value: p.owners || "—" },
            ],
            sourceTag: "GEM CC BY 4.0",
            body: `${p.description || "Catalogued mine feature."}\n\n` +
                  `Mine: ${p.mineName || "unnamed"}${p.mineId ? ` (GEM Mine ID ${p.mineId})` : ""}\n` +
                  `Category: ${catLabel}${p.subcategory ? ` — ${p.subcategory}` : ""}\n` +
                  `${p.parent ? `Parent company: ${p.parent}\n` : ""}` +
                  `${p.dataSourceDate ? `Catalogued as of: ${p.dataSourceDate}\n` : ""}` +
                  `\nSource: Global Energy Monitor — Coal Mine Boundaries and Methane Sources (CC BY 4.0). ` +
                  `Locations/geometry as catalogued; no activity, output, or emissions claims.`,
            sourceUrl: p.wiki || undefined,
          });
        };
        const d1 = attachLayerInteractions(map, "coalmine-pt", onClick);
        const d2 = attachLayerInteractions(map, "coalmine-fill", onClick);
        detach = () => { d1(); d2(); };
        setStatus("coal_mine_features", "active", d.count,
          `${polys.length.toLocaleString()} mine boundaries, ${points.length.toLocaleString()} point features — Global Energy Monitor CC BY 4.0${d.release ? `, release ${d.release}` : ""}`);
      },
      (failures) => setStatus("coal_mine_features", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.coal_mine_features, mapReady, mapSettled, setStatus]);

  // ── GEM coal terminals (RAW; server/gemCoalTerminals.ts) — 521 port
  // coal-handling terminals worldwide. Symbol = terminal type class
  // (exports/imports/domestic/mixed/unstated, symbols-not-dots directive);
  // color = lifecycle status (Operating/Construction/Proposed/Shelved/
  // Mothballed/Retired/Cancelled). Static reference dataset (GEM releases
  // ~2x/year, a human re-runs the ingest on delivery), mounts once per
  // toggle-on — same Law-I-compliant pattern as coal_mine_features above. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    const clear = () => {
      try {
        if (map.getLayer("coalterm-pt")) map.removeLayer("coalterm-pt");
        if (map.getSource("coalterm-points")) map.removeSource("coalterm-points");
      } catch {}
    };
    if (!enabled.coal_terminals) { clear(); setStatus("coal_terminals", "off"); return; }
    if (!mapSettled) { setStatus("coal_terminals", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("coal_terminals", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/coal-terminals", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted || !Array.isArray(d.terminals)) throw new Error("no terminals");
        if (map.getSource("coalterm-points")) return;
        map.addSource("coalterm-points", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: d.terminals.map((t: any) => ({
              type: "Feature",
              geometry: { type: "Point", coordinates: [t.lon, t.lat] },
              properties: {
                ...t,
                tint: coalTerminalStatusColor(t.status),
                icon: COAL_TERMINAL_TYPE_ICON[t.typeClass] || "vt-mineinfra",
              },
            })),
          } as any,
          attribution: "Global Energy Monitor (CC BY 4.0)",
        } as any);
        map.addLayer({
          id: "coalterm-pt", type: "symbol", source: "coalterm-points",
          layout: {
            "icon-image": ["get", "icon"],
            "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.3, 8, 0.55],
            "icon-allow-overlap": false,
          },
          paint: {
            "icon-color": ["get", "tint"],
            "icon-halo-color": "rgba(8,12,20,0.9)", "icon-halo-width": 1.1,
          },
        } as any);
        const onClick = (e: any) => {
          const f = e.features?.[0]; if (!f) return; const p = f.properties;
          const typeLabel = COAL_TERMINAL_TYPE_LABEL[p.typeClass] || p.typeClass;
          setDetail({
            kind: "coalterminal",
            title: p.name,
            subtitle: `${p.status || "Status not stated"} · ${typeLabel}`,
            stats: [
              { label: "Status", value: p.status || "not stated" },
              { label: "Role", value: typeLabel },
              { label: "Product", value: p.productType || "—" },
              { label: "Capacity", value: p.capacityMt != null ? `${p.capacityMt} Mt/yr` : "not stated" },
              { label: "Country", value: p.country || "—" },
              { label: "Owner", value: p.owner || "—" },
            ],
            sourceTag: "GEM CC BY 4.0",
            body: `${p.parentPort ? `Part of: ${p.parentPort}\n` : ""}` +
                  `Terminal type (as catalogued): ${p.typeRaw || "not stated"}\n` +
                  `${p.startYear ? `Start year: ${p.startYear}\n` : ""}` +
                  `${p.retiredYear ? `Retired year: ${p.retiredYear}\n` : ""}` +
                  `Location accuracy: ${p.locationAccuracy || "not stated"}\n\n` +
                  `Source: Global Energy Monitor — Global Coal Terminals Tracker (CC BY 4.0). ` +
                  `Location/status/type as catalogued; no throughput, activity, or output claims.`,
            sourceUrl: p.wiki || undefined,
          });
        };
        detach = attachLayerInteractions(map, "coalterm-pt", onClick);
        setStatus("coal_terminals", "active", d.count,
          `${d.count.toLocaleString()} terminals — Global Energy Monitor CC BY 4.0${d.release ? `, release ${d.release}` : ""}`);
      },
      (failures) => setStatus("coal_terminals", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.coal_terminals, mapReady, mapSettled, setStatus]);

  // ── GEM iron ore mines (RAW; server/gemIronOreMines.ts) — 949 iron ore
  // mines worldwide. One symbol for the whole layer (a single catalogued
  // "kind" — no per-row role field the way coal terminals has); color =
  // lifecycle Operating status (operating/proposed/mothballed/retired/
  // shelved/cancelled/unknown). Static reference dataset (GEM releases
  // ~2x/year, a human re-runs the ingest on delivery), mounts once per
  // toggle-on — same Law-I-compliant pattern as coal_terminals above. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    const clear = () => {
      try {
        if (map.getLayer("oremine-pt")) map.removeLayer("oremine-pt");
        if (map.getSource("oremine-points")) map.removeSource("oremine-points");
      } catch {}
    };
    if (!enabled.iron_ore_mines) { clear(); setStatus("iron_ore_mines", "off"); return; }
    if (!mapSettled) { setStatus("iron_ore_mines", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("iron_ore_mines", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/iron-ore-mines", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted || !Array.isArray(d.mines)) throw new Error("no mines");
        if (map.getSource("oremine-points")) return;
        map.addSource("oremine-points", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: d.mines.map((mn: any) => ({
              type: "Feature",
              geometry: { type: "Point", coordinates: [mn.lon, mn.lat] },
              properties: { ...mn, tint: ironOreStatusColor(mn.status), icon: "vt-oremine" },
            })),
          } as any,
          attribution: "Global Energy Monitor (CC BY 4.0)",
        } as any);
        map.addLayer({
          id: "oremine-pt", type: "symbol", source: "oremine-points",
          layout: {
            "icon-image": ["get", "icon"],
            "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.3, 8, 0.55],
            "icon-allow-overlap": false,
          },
          paint: {
            "icon-color": ["get", "tint"],
            "icon-halo-color": "rgba(8,12,20,0.9)", "icon-halo-width": 1.1,
          },
        } as any);
        const onClick = (e: any) => {
          const f = e.features?.[0]; if (!f) return; const p = f.properties;
          const statusLabel = IRON_ORE_STATUS_LABEL[p.status] || p.status;
          setDetail({
            kind: "ironoremine",
            title: p.name,
            subtitle: statusLabel,
            stats: [
              { label: "Status", value: statusLabel },
              { label: "2024 production", value: p.production2024Kt != null ? `${p.production2024Kt.toLocaleString()} kt` : "not stated" },
              { label: "Design capacity", value: p.designCapacityKt != null ? `${p.designCapacityKt.toLocaleString()} kt/yr` : "not stated" },
              { label: "Country", value: p.country || "—" },
              { label: "Owner", value: p.owner || "—" },
            ],
            sourceTag: "GEM CC BY 4.0",
            body: `${p.parent ? `Parent company: ${p.parent}\n` : ""}` +
                  `Operating status (as catalogued): ${p.statusRaw || "not stated"}\n` +
                  `${p.startDate ? `Start date: ${p.startDate}\n` : ""}` +
                  `${p.stopDate ? `Stop date: ${p.stopDate}\n` : ""}` +
                  `${p.totalReservesKt != null ? `Total reserves: ${p.totalReservesKt.toLocaleString()} kt\n` : ""}` +
                  `${p.totalResourceKt != null ? `Total resource: ${p.totalResourceKt.toLocaleString()} kt\n` : ""}` +
                  `Coordinate accuracy: ${p.coordinateAccuracy || "not stated"}\n\n` +
                  `Source: Global Energy Monitor — Global Iron Ore Mines Tracker (CC BY 4.0). ` +
                  `Location/status/tonnage as catalogued; no forecast, valuation, or trading signal.`,
            sourceUrl: p.wiki || undefined,
          });
        };
        detach = attachLayerInteractions(map, "oremine-pt", onClick);
        setStatus("iron_ore_mines", "active", d.count,
          `${d.count.toLocaleString()} mines — Global Energy Monitor CC BY 4.0${d.release ? `, release ${d.release}` : ""}`);
      },
      (failures) => setStatus("iron_ore_mines", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.iron_ore_mines, mapReady, mapSettled, setStatus]);

  // ── GEM iron & steel plants (RAW; server/gemIronSteelPlants.ts) — 1,293
  // plants worldwide. One symbol for the whole layer (reuses the existing
  // "vt-mill" glyph the "sites" layer's own steel_mill facility type
  // already draws — the same real-world object, not a new invented
  // shape); color = catalogued primary production technology (bf_bof/
  // dri/eaf/if/other), this release's own lifecycle-status-free
  // dimension. Static reference dataset, same Law-I-compliant
  // toggle-on/off mount pattern as coal_terminals/iron_ore_mines above. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    const clear = () => {
      try {
        if (map.getLayer("ironsteel-pt")) map.removeLayer("ironsteel-pt");
        if (map.getSource("ironsteel-points")) map.removeSource("ironsteel-points");
      } catch {}
    };
    if (!enabled.iron_steel_plants) { clear(); setStatus("iron_steel_plants", "off"); return; }
    if (!mapSettled) { setStatus("iron_steel_plants", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("iron_steel_plants", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/iron-steel-plants", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted || !Array.isArray(d.plants)) throw new Error("no plants");
        if (map.getSource("ironsteel-points")) return;
        map.addSource("ironsteel-points", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: d.plants.map((p: any) => ({
              type: "Feature",
              geometry: { type: "Point", coordinates: [p.lon, p.lat] },
              properties: { ...p, units: JSON.stringify(p.units || []), tint: ironSteelTechColor(p.technology), icon: "vt-mill" },
            })),
          } as any,
          attribution: "Global Energy Monitor (CC BY 4.0)",
        } as any);
        map.addLayer({
          id: "ironsteel-pt", type: "symbol", source: "ironsteel-points",
          layout: {
            "icon-image": ["get", "icon"],
            "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.3, 8, 0.55],
            "icon-allow-overlap": false,
          },
          paint: {
            "icon-color": ["get", "tint"],
            "icon-halo-color": "rgba(8,12,20,0.9)", "icon-halo-width": 1.1,
          },
        } as any);
        const onClick = (e: any) => {
          const f = e.features?.[0]; if (!f) return; const p = f.properties;
          const techLabel = IRON_STEEL_TECH_LABEL[p.technology] || p.technology;
          const units: { furnaceType: string; status: string; capacityTtpa: number | null }[] =
            typeof p.units === "string" ? JSON.parse(p.units || "[]") : (p.units || []);
          const furnaceLines = summarizeFurnaceUnits(units);
          setDetail({
            kind: "ironsteelplant",
            title: p.name,
            subtitle: techLabel,
            stats: [
              { label: "Technology", value: techLabel },
              { label: "Product category", value: p.categorySteelProduct || "not stated" },
              { label: "Country", value: p.country || "—" },
              { label: "Owner", value: p.owner || "—" },
              { label: "Workforce", value: p.workforceSize != null ? p.workforceSize.toLocaleString() : "not stated" },
              { label: "Furnace units", value: units.length > 0 ? String(units.length) : "not catalogued" },
            ],
            sourceTag: "GEM CC BY 4.0",
            body: `${p.parent ? `Parent company: ${p.parent}\n` : ""}` +
                  `Production equipment (as catalogued): ${p.technologyRaw || "not stated"}\n` +
                  `${p.startDate ? `Start date: ${p.startDate}\n` : ""}` +
                  `${p.idledDate ? `Idled date: ${p.idledDate}\n` : ""}` +
                  `${p.retiredDate ? `Retired date: ${p.retiredDate}\n` : ""}` +
                  `${p.soeStatus ? `SOE status: ${p.soeStatus}\n` : ""}` +
                  `Coordinate accuracy: ${p.coordinateAccuracy || "not stated"}\n` +
                  `${furnaceLines.length > 0 ? `\nFurnace units (GEM steel-unit release):\n${furnaceLines.join("\n")}\n` : ""}` +
                  `\nSource: Global Energy Monitor — Global Iron and Steel Tracker (CC BY 4.0). ` +
                  `Location/technology as catalogued; no forecast, valuation, or trading signal.`,
            sourceUrl: p.wiki || undefined,
          });
        };
        detach = attachLayerInteractions(map, "ironsteel-pt", onClick);
        setStatus("iron_steel_plants", "active", d.count,
          `${d.count.toLocaleString()} plants — Global Energy Monitor CC BY 4.0${d.release ? `, release ${d.release}` : ""}`);
      },
      (failures) => setStatus("iron_steel_plants", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.iron_steel_plants, mapReady, mapSettled, setStatus]);

  // ── GEM chemical plants (RAW; server/gemChemicals.ts) — 868 plants
  // worldwide. New "vt-flask" glyph (a chemical plant is a genuinely
  // different real-world kind from the mill/mine/terminal symbols above,
  // per SYMBOLS NOT DOTS — no existing glyph fit); color = catalogued
  // primary feedstock family (coal/natural_gas/petroleum/ngl/low_carbon/
  // other) — this release's own lifecycle-status-free dimension, same as
  // iron_steel_plants. Static reference dataset, same Law-I-compliant
  // toggle-on/off mount pattern as coal_terminals/iron_ore_mines/
  // iron_steel_plants above. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    const clear = () => {
      try {
        if (map.getLayer("chemicals-pt")) map.removeLayer("chemicals-pt");
        if (map.getSource("chemicals-points")) map.removeSource("chemicals-points");
      } catch {}
    };
    if (!enabled.chemicals) { clear(); setStatus("chemicals", "off"); return; }
    if (!mapSettled) { setStatus("chemicals", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("chemicals", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/chemicals", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted || !Array.isArray(d.plants)) throw new Error("no plants");
        if (map.getSource("chemicals-points")) return;
        map.addSource("chemicals-points", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: d.plants.map((p: any) => ({
              type: "Feature",
              geometry: { type: "Point", coordinates: [p.lon, p.lat] },
              properties: { ...p, tint: chemicalFeedstockColor(p.feedstockFamily), icon: "vt-flask" },
            })),
          } as any,
          attribution: "Global Energy Monitor (CC BY 4.0)",
        } as any);
        map.addLayer({
          id: "chemicals-pt", type: "symbol", source: "chemicals-points",
          layout: {
            "icon-image": ["get", "icon"],
            "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.3, 8, 0.55],
            "icon-allow-overlap": false,
          },
          paint: {
            "icon-color": ["get", "tint"],
            "icon-halo-color": "rgba(8,12,20,0.9)", "icon-halo-width": 1.1,
          },
        } as any);
        const onClick = (e: any) => {
          const f = e.features?.[0]; if (!f) return; const p = f.properties;
          const familyLabel = CHEMICAL_FEEDSTOCK_LABEL[p.feedstockFamily] || p.feedstockFamily;
          setDetail({
            kind: "chemicalplant",
            title: p.name,
            subtitle: familyLabel,
            stats: [
              { label: "Feedstock family", value: familyLabel },
              { label: "Primary products", value: p.primaryProducts || "not stated" },
              { label: "Country", value: p.country || "—" },
              { label: "Owner", value: p.owner || "—" },
            ],
            sourceTag: "GEM CC BY 4.0",
            body: `${p.secondaryProducts ? `Secondary products: ${p.secondaryProducts}\n` : ""}` +
                  `Feedstock (as catalogued): ${p.feedstockRaw || "not stated"}\n` +
                  `Coordinate accuracy: ${p.coordinateAccuracy || "not stated"}\n\n` +
                  `Source: Global Energy Monitor — Global Chemicals Inventory (CC BY 4.0). ` +
                  `Location/feedstock as catalogued; no forecast, valuation, or trading signal.`,
            sourceUrl: p.wiki || undefined,
          });
        };
        detach = attachLayerInteractions(map, "chemicals-pt", onClick);
        setStatus("chemicals", "active", d.count,
          `${d.count.toLocaleString()} plants — Global Energy Monitor CC BY 4.0${d.release ? `, release ${d.release}` : ""}`);
      },
      (failures) => setStatus("chemicals", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.chemicals, mapReady, mapSettled, setStatus]);

  // ── GEM LNG carrier shipyards (RAW; server/gemLngCarriers.ts) — 32
  // shipbuilding yards worldwide, AGGREGATED from 1,125 located carriers
  // (32 of 1,143 total; 18 "proposed" carriers with no yard assigned yet
  // are dropped upstream). New "vt-shipyard" glyph (a gantry crane over a
  // hull — a BUILD site, deliberately not vt-tanker/vt-cargo, per SYMBOLS
  // NOT DOTS this must read as a different kind from a vessel position);
  // colour = shipbuilder's country (top-3: South Korea/China/Japan, every
  // other nation pools to "other" — real concentration, not an artifact,
  // see mapIcons.ts's own comment). HONESTY NOTE: this is NOT a per-carrier
  // point layer — the release's only coordinate is where the ship was
  // built, not its current position; plotting all 1,143 rows would imply
  // 1,143 vessel positions that don't exist. Static reference dataset,
  // same Law-I-compliant toggle-on/off mount pattern as coal_terminals/
  // iron_ore_mines/iron_steel_plants/chemicals above. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    const clear = () => {
      try {
        if (map.getLayer("lngshipyard-pt")) map.removeLayer("lngshipyard-pt");
        if (map.getSource("lngshipyard-points")) map.removeSource("lngshipyard-points");
      } catch {}
    };
    if (!enabled.lng_shipyards) { clear(); setStatus("lng_shipyards", "off"); return; }
    if (!mapSettled) { setStatus("lng_shipyards", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("lng_shipyards", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/lng-shipyards", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted || !Array.isArray(d.shipyards)) throw new Error("no shipyards");
        if (map.getSource("lngshipyard-points")) return;
        map.addSource("lngshipyard-points", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: d.shipyards.map((y: any) => ({
              type: "Feature",
              geometry: { type: "Point", coordinates: [y.lon, y.lat] },
              properties: { ...y, tint: LNG_SHIPYARD_COUNTRY_COLOR[lngShipyardCountryTier(y.country)], icon: "vt-shipyard" },
            })),
          } as any,
          attribution: "Global Energy Monitor (CC BY 4.0)",
        } as any);
        map.addLayer({
          id: "lngshipyard-pt", type: "symbol", source: "lngshipyard-points",
          layout: {
            "icon-image": ["get", "icon"],
            "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.35, 8, 0.65],
            "icon-allow-overlap": false,
          },
          paint: {
            "icon-color": ["get", "tint"],
            "icon-halo-color": "rgba(8,12,20,0.9)", "icon-halo-width": 1.1,
          },
        } as any);
        const onClick = (e: any) => {
          const f = e.features?.[0]; if (!f) return; const p = f.properties;
          const countryLabel = LNG_SHIPYARD_COUNTRY_LABEL[lngShipyardCountryTier(p.country)];
          setDetail({
            kind: "lngshipyard",
            title: p.shipbuilder,
            subtitle: `${p.carrierCount.toLocaleString()} LNG carriers built here`,
            stats: [
              { label: "Country", value: p.country || "—" },
              { label: "Active", value: p.activeCount.toLocaleString() },
              { label: "On order", value: p.onOrderCount.toLocaleString() },
              { label: "Proposed", value: p.proposedCount.toLocaleString() },
              { label: "Total nameplate capacity", value: p.totalCapacityCbm != null ? `${p.totalCapacityCbm.toLocaleString()} cbm (${p.knownCapacityCount.toLocaleString()} of ${p.carrierCount.toLocaleString()} carriers reporting)` : "not stated" },
            ],
            sourceTag: "GEM CC BY 4.0",
            body: `This is where GEM's tracked LNG carriers were physically BUILT, not a vessel position — `
                  + `ships move, this shipyard does not. ${countryLabel} shipbuilding yard.\n`
                  + `Coordinate accuracy: ${p.coordinateAccuracy || "not stated"}\n\n`
                  + `Source: Global Energy Monitor — Global LNG Carrier Tracker (CC BY 4.0). `
                  + `Carrier counts/capacity as catalogued; no output, valuation, or trading signal.`,
          });
        };
        detach = attachLayerInteractions(map, "lngshipyard-pt", onClick);
        setStatus("lng_shipyards", "active", d.count,
          `${d.count.toLocaleString()} shipyards (${d.totalCarriers.toLocaleString()} carriers) — Global Energy Monitor CC BY 4.0${d.release ? `, release ${d.release}` : ""}`);
      },
      (failures) => setStatus("lng_shipyards", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.lng_shipyards, mapReady, mapSettled, setStatus]);

  // ── GEM steel raw-materials country balance sheet (RAW/FACTUAL; server/
  // gemSteelRawMaterials.ts) — the Iron & Steel Tracker's companion national
  // met-coal/iron-ore accounting release. Choropleth FILL by admin0 country
  // polygon (server/gemSteelRawMaterials.ts pre-joins geometry + balance
  // into one ready GeoJSON FeatureCollection, same shape as
  // server/cdcCancer.ts's county join) — deliberately NOT points: this
  // release has no per-row coordinates at all, only a country name, so a
  // point/centroid rendering would invent a location the data doesn't
  // carry. Static artifact, rebuilt session-side on GEM's own ~2x/year
  // release cadence — no boot poll. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.steel_raw_materials) {
      try {
        if (map.getLayer("steelraw-fill")) map.removeLayer("steelraw-fill");
        if (map.getLayer("steelraw-outline")) map.removeLayer("steelraw-outline");
        if (map.getSource("steelraw")) map.removeSource("steelraw");
      } catch {}
      setStatus("steel_raw_materials", "off");
      return;
    }
    if (!mapSettled) { setStatus("steel_raw_materials", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("steel_raw_materials", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/steel-raw-materials", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted) return;
        if (!d.geojson?.features?.length) throw new Error("no country geometry in response");
        if (map.getSource("steelraw")) return;
        map.addSource("steelraw", {
          type: "geojson",
          data: d.geojson,
          attribution: "Global Energy Monitor (CC BY 4.0)",
        } as any);
        map.addLayer({
          id: "steelraw-fill", type: "fill", source: "steelraw",
          paint: {
            "fill-color": [
              "case",
              ["==", ["get", "has_data"], false], STEEL_RAW_NO_DATA,
              ["==", ["get", "iron_ore_mined_ttpa"], null], STEEL_RAW_NO_DATA,
              ["==", ["get", "iron_ore_mined_ttpa"], 0], STEEL_RAW_ZERO,
              ["step", ["get", "iron_ore_mined_ttpa"],
                STEEL_RAW_STOPS[0][1],
                STEEL_RAW_STOPS[1][0], STEEL_RAW_STOPS[1][1],
                STEEL_RAW_STOPS[2][0], STEEL_RAW_STOPS[2][1],
                STEEL_RAW_STOPS[3][0], STEEL_RAW_STOPS[3][1],
                STEEL_RAW_STOPS[4][0], STEEL_RAW_STOPS[4][1],
              ],
            ],
            "fill-opacity": opacityOf("steel_raw_materials") / 100,
          },
        } as any);
        map.addLayer({
          id: "steelraw-outline", type: "line", source: "steelraw",
          paint: { "line-color": "rgba(255,255,255,0.12)", "line-width": 0.5 },
        } as any);
        const fmt = (v: number | null, unit = "kt/yr") => v == null ? "not stated" : `${Math.round(v).toLocaleString()} ${unit}`;
        detach = attachLayerInteractions(map, "steelraw-fill", (e) => {
          const f = e.features?.[0]; if (!f) return; const p = f.properties;
          setDetail({
            kind: "steelrawmaterials",
            title: p.name || "Country",
            subtitle: p.has_data ? "GEM steel raw-materials balance" : "no GEM record",
            body: p.has_data
              ? `Met coal mined: ${fmt(p.met_coal_mined_ttpa)}\n` +
                `Iron ore mined: ${fmt(p.iron_ore_mined_ttpa)}\n` +
                `Met coal consumed (pig iron route): ${fmt(p.met_coal_consumed_pig_iron_ttpa)}\n` +
                `Iron ore consumed — pig iron route: ${fmt(p.iron_ore_consumed_pig_iron_ttpa)}\n` +
                `Iron ore consumed — DRI route: ${fmt(p.iron_ore_consumed_dri_ttpa)}\n` +
                `Iron ore consumed total: ${fmt(p.iron_ore_consumed_total_ttpa)}\n` +
                `Pig iron produced: ${fmt(p.pig_iron_produced_ttpa)}\n` +
                `DRI produced: ${fmt(p.dri_produced_ttpa)}\n\n` +
                `COUNTRY-LEVEL ACCOUNTING STATISTIC — Global Energy Monitor, CC BY 4.0. ` +
                `Not a forecast, valuation, or trading signal.`
              : `No GEM record for this country in this release — not a "zero mined" reading, simply no ` +
                `published figure here.`,
          });
        });
        const matched = typeof d.matched_countries === "number" ? d.matched_countries : d.geojson.features.length;
        setStatus("steel_raw_materials", "active", matched,
          `${matched.toLocaleString()} countries with a GEM record — Global Energy Monitor CC BY 4.0${d.release ? `, release ${d.release}` : ""}`);
      },
      (failures) => setStatus("steel_raw_materials", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.steel_raw_materials, mapReady, mapSettled, setStatus]);

  // ── Military installations (RAW; STATIC REFERENCE GEOGRAPHY, human-specced
  // 2026-07-17). Officially published installation locations only — ~3,024
  // named OSM military=base sites (US bases included) + any cited government
  // publications; DoD authoritative overlay pending. Rendered polygons at
  // high zoom, centroid markers at low zoom (declutter). Colour by operator
  // nation, ONE MUTED reference palette — deliberately NO red / threat
  // styling: this is reference geography, not a threat board. DEFAULT OFF
  // (heavy). NO CROSS-TIES: this layer is NEVER joined to the live aircraft/
  // vessel layers or any correlation feature — the popup carries name/nation/
  // branch/type/source only, no timeline block (human's standing rule). ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    const clear = () => {
      try {
        for (const l of ["mil-inst-fill", "mil-inst-outline", "mil-inst-pt"]) if (map.getLayer(l)) map.removeLayer(l);
        for (const s of ["mil-inst-poly", "mil-inst-centroid"]) if (map.getSource(s)) map.removeSource(s);
      } catch {}
    };
    if (!enabled.military_installations) { clear(); setStatus("military_installations", "off"); return; }
    if (!mapSettled) { setStatus("military_installations", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("military_installations", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/military_installations", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted || !Array.isArray(d.installations)) throw new Error("no installations");
        if (map.getSource("mil-inst-poly") || map.getSource("mil-inst-centroid")) return;
        const withTint = (f: any) => ({ ...f, tint: militaryNationTint(f.operator_nation) });
        // polygons — high-zoom boundaries
        const polys = d.installations.filter((f: any) => f.geometry?.type === "Polygon" || f.geometry?.type === "MultiPolygon");
        map.addSource("mil-inst-poly", {
          type: "geojson",
          data: { type: "FeatureCollection", features: polys.map((f: any) => ({
            type: "Feature", geometry: f.geometry, properties: withTint(f),
          })) } as any,
          attribution: "© OpenStreetMap contributors",
        } as any);
        // centroids — low-zoom markers for EVERY installation (declutter)
        map.addSource("mil-inst-centroid", {
          type: "geojson",
          data: { type: "FeatureCollection", features: d.installations
            .filter((f: any) => Array.isArray(f.centroid))
            .map((f: any) => ({ type: "Feature", geometry: { type: "Point", coordinates: f.centroid }, properties: withTint(f) })) } as any,
          attribution: "© OpenStreetMap contributors",
        } as any);
        map.addLayer({
          id: "mil-inst-fill", type: "fill", source: "mil-inst-poly", minzoom: 7,
          paint: { "fill-color": ["get", "tint"], "fill-opacity": 0.22 },
        } as any);
        map.addLayer({
          id: "mil-inst-outline", type: "line", source: "mil-inst-poly", minzoom: 7,
          paint: { "line-color": ["get", "tint"], "line-width": 1.1, "line-opacity": 0.7 },
        } as any);
        map.addLayer({
          // SYMBOL not dot (human 2026-07-17: "can we get a symbol instead of
          // the dot — i like the outline and shade box, don't change that"):
          // shield/crossed-swords SDF, nation tint. Polygon fill+outline
          // layers above are untouched.
          id: "mil-inst-pt", type: "symbol", source: "mil-inst-centroid",
          layout: {
            "icon-image": "vt-military",
            "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.34, 6, 0.5, 10, 0.62],
            "icon-allow-overlap": false,       // declutter at low zoom (collision cull)
          },
          paint: {
            "icon-color": ["get", "tint"],
            "icon-halo-color": "rgba(8,12,20,0.9)", "icon-halo-width": 1.1,
            // fade the low-zoom symbols out as the polygons take over at high zoom
            "icon-opacity": ["interpolate", ["linear"], ["zoom"], 7, 0.9, 9, 0.35],
          },
        } as any);
        const onClick = (e: any) => {
          const f = e.features?.[0]; if (!f) return; const p = f.properties;
          setDetail({
            kind: "military_installation",
            title: p.name || "Military installation",
            subtitle: `${p.operator_nation || "nation unattributed"}${p.type && p.type !== "other" ? ` · ${p.type}` : ""}`,
            // §5 chip row — catalogued fields only, no inference
            stats: [
              { label: "Nation", value: p.operator_nation || "—" },
              { label: "Branch", value: p.branch || "n/s" },
              { label: "Type", value: p.type || "—" },
              { label: "Status", value: p.status || "—" },
            ],
            sourceTag: "OSM/DoD",
            // NO timeline / cross-tie block — this layer is static reference
            // geography and is NEVER correlated with live tracking (human rule).
            body: `Military installation (reference geography).\n` +
                  `Nation: ${p.operator_nation || "unattributed (offshore / unresolved at source resolution)"}\n` +
                  `Branch/service: ${p.branch || "not specified in source"}\n` +
                  `Type: ${p.type}\n` +
                  `Status: ${p.status}\n\n` +
                  `Officially published installation location — reference geography only, current as of ${p.source_retrieved_date}; ` +
                  `not operational information. Source: ${p.source}.`,
            sourceUrl: p.source_url,
          } as any);
        };
        const d1 = attachLayerInteractions(map, "mil-inst-pt", onClick);
        const d2 = attachLayerInteractions(map, "mil-inst-fill", onClick);
        detach = () => { d1(); d2(); };
        setStatus("military_installations", "active", d.count,
          `${d.count} named installations — © OpenStreetMap contributors + US DoD open data + cited government publications · colour = operator nation (reference palette, not a threat board) · reference geography, not operational information`);
      },
      (failures) => setStatus("military_installations", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.military_installations, mapReady, mapSettled, setStatus]);

  // ── nuclear accidents & radiological incidents (RAW/FACTUAL; Wikidata CC0,
  // 46 curated events through a quality gate. Hazard-triangle-trefoil symbols
  // tinted by official INES level where catalogued (never inferred; unrated =
  // gray). A MELTDOWN reads differently from a TEST at a glance — the symbol
  // directive's canonical case. Static history, mounts once. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.nukeaccidents) {
      try {
        if (map.getLayer("nukeacc-pt")) map.removeLayer("nukeacc-pt");
        if (map.getSource("nukeaccidents")) map.removeSource("nukeaccidents");
      } catch {}
      setStatus("nukeaccidents", "off");
      return;
    }
    if (!mapSettled) { setStatus("nukeaccidents", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("nukeaccidents", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/nukeaccidents", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted || !Array.isArray(d.events)) throw new Error("no events");
        if (map.getSource("nukeaccidents")) return;
        map.addSource("nukeaccidents", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: d.events.map((ev: any) => ({
              type: "Feature", geometry: { type: "Point", coordinates: [ev.lon, ev.lat] },
              properties: { ...ev, tint: inesColor(ev.ines) },
            })),
          } as any,
          attribution: "Wikidata (CC0 1.0)",
        } as any);
        map.addLayer({
          id: "nukeacc-pt", type: "symbol", source: "nukeaccidents",
          layout: {
            "icon-image": "vt-meltdown",
            // severity reads in size too: INES 6-7 render larger
            "icon-size": ["interpolate", ["linear"], ["zoom"],
              2, ["case", [">=", ["coalesce", ["get", "ines"], 0], 6], 0.55, 0.4],
              8, ["case", [">=", ["coalesce", ["get", "ines"], 0], 6], 0.95, 0.7]],
            "icon-allow-overlap": true,
          },
          paint: {
            "icon-color": ["get", "tint"],
            "icon-halo-color": "rgba(8,12,20,0.9)", "icon-halo-width": 1.2,
          },
        } as any);
        detach = attachLayerInteractions(map, "nukeacc-pt", (e: any) => {
          const f = e.features?.[0]; if (!f) return; const ev = f.properties;
          const ines = Number(ev.ines);
          const inesLine = Number.isFinite(ines) && ines >= 1
            ? `INES level ${ines} of 7 — the IAEA's official severity scale (1–3 incidents, 4–7 accidents; 7 = major accident like Chernobyl/Fukushima).`
            : "No official INES level is catalogued for this event — shown unrated, never guessed.";
          setDetail({
            kind: "nukeaccident",
            title: ev.n || "Nuclear event",
            subtitle: `${ev.d || "date not catalogued"}${ev.loc ? ` · ${ev.loc}` : ""}`,
            body: `${inesLine}\n` +
                  `\nWhat this marker is: the catalogued site of a nuclear or radiological accident/incident — ` +
                  `reactor accidents, criticality events, contamination releases and lost-source incidents. ` +
                  `Distinct from the nuclear TESTS layer (deliberate detonations, mushroom-cloud symbols).\n` +
                  `\nSource: Wikidata (CC0), curated 2026-07-12 through a quality gate (English label + date-or-INES ` +
                  `evidence required, duplicates merged, 3 majors resolved individually). Provenance: wikidata.org/wiki/${ev.qid}. ` +
                  `Facts as catalogued — no radiation, damage, or risk modeling.`,
          });
        });
        setStatus("nukeaccidents", "active", d.count,
          `${d.count} accidents & incidents 1949–2024 (Wikidata CC0, curated) — triangle-trefoil = nuclear event, color = official INES level, gray = unrated`);
      },
      (failures) => setStatus("nukeaccidents", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.nukeaccidents, mapReady, mapSettled, setStatus]);

  // ── earthquake history (RAW; USGS ComCat M6+ since 1900, public domain —
  // 14,492 events compiled through the data-quality gate. Shares the history
  // time bar: accumulate to the year, the year's quakes pulse. The LIVE quakes
  // layer covers the present separately.) ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.quakehistory) {
      try {
        for (const l of ["qh-pts", "qh-year"]) if (map.getLayer(l)) map.removeLayer(l);
        if (map.getSource("quakehistory")) map.removeSource("quakehistory");
      } catch {}
      setStatus("quakehistory", "off");
      return;
    }
    if (!mapSettled) { setStatus("quakehistory", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("quakehistory", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/quakehistory", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted || !Array.isArray(d.quakes)) throw new Error("no quakes in response");
        if (map.getSource("quakehistory")) return;
        map.addSource("quakehistory", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: d.quakes.map((q: any) => ({
              type: "Feature", geometry: { type: "Point", coordinates: [q.lon, q.lat] },
              properties: q,
            })),
          } as any,
          attribution: "USGS ANSS ComCat (public domain)",
        } as any);
        const mag = ["coalesce", ["get", "m"], 6] as any;
        const radius = ["interpolate", ["linear"], ["zoom"],
          2, ["-", mag, 4.6], 8, ["*", 2.2, ["-", mag, 4]]] as any;
        map.addLayer({
          id: "qh-pts", type: "circle", source: "quakehistory",
          filter: ["<=", ["get", "y"], histYear],
          paint: {
            "circle-radius": radius,
            "circle-color": ["interpolate", ["linear"], mag,
              6, "#facc15", 7, "#fb923c", 8, "#ef4444", 9, "#b91c1c"],
            "circle-opacity": 0.4,
            "circle-stroke-color": "rgba(8,12,20,0.8)", "circle-stroke-width": 0.4,
          },
        } as any);
        map.addLayer({
          id: "qh-year", type: "circle", source: "quakehistory",
          filter: ["==", ["get", "y"], histYear],
          paint: {
            "circle-radius": ["+", 3, radius] as any,
            "circle-color": "rgba(0,0,0,0)",
            "circle-stroke-color": "#f87171", "circle-stroke-width": 1.8,
          },
        } as any);
        detach = attachLayerInteractions(map, "qh-pts", (e: any) => {
          const f = e.features?.[0]; if (!f) return; const q = f.properties;
          const qhDepth = q.dep != null ? splitUnit(fmtKm(q.dep)) : { num: "—", unit: null as string | null };
          setDetail({
            kind: "quake",
            title: q.pl || "Earthquake",
            subtitle: `M${q.m} · ${q.d}`,
            stats: [
              { label: "Mag", value: q.m != null ? `M${q.m}` : "—" },
              { label: `Depth${qhDepth.unit ? ` ${qhDepth.unit}` : ""}`, value: qhDepth.num },
              { label: "Date", value: q.d || "—" },
            ],
            sourceTag: "USGS",
            body: `USGS ANSS ComCat (public domain) — historical catalog M6+ since 1900; the live quakes layer covers the present.`,
          });
        });
        setStatus("quakehistory", "active", d.count,
          `${d.count.toLocaleString()} quakes M6+ ${d.min_year}–${d.max_year} — drag the year bar to travel`);
      },
      (failures) => setStatus("quakehistory", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.quakehistory, mapReady, mapSettled, setStatus]);

  // ── CWA water violators (RAW/FACTUAL; EPA ECHO, public domain — active
  // facilities >8 of last 12 quarters in Clean Water Act noncompliance. The
  // "factories' water quality" layer: EPA's own compliance records, colored by
  // violation kind. Current snapshot (not time-scrubbed). ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.waterviolators) {
      try {
        if (map.getLayer("wv-pts")) map.removeLayer("wv-pts");
        if (map.getSource("waterviolators")) map.removeSource("waterviolators");
      } catch {}
      setStatus("waterviolators", "off");
      return;
    }
    if (!mapSettled) { setStatus("waterviolators", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("waterviolators", "loading");
    let detach = () => {};
    const stopLoad = runResilientLoad(
      async (signal) => {
        const r = await fetch("/api/data/waterviolators", { signal });
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (signal.aborted || !Array.isArray(d.violators)) throw new Error("no violators in response");
        // a failed refresh names its reason (2026-12-05: EPA renumbered ECHO's columns and this read "warming up" for weeks)
        if (d.warming_up && d.error) { setStatus("waterviolators", "error", undefined, `EPA ECHO refresh failed: ${d.error}`); return; }
        if (d.warming_up) { setStatus("waterviolators", "loading", undefined, "warming up — EPA ECHO fetch in progress"); return; }
        if (map.getSource("waterviolators")) return;
        map.addSource("waterviolators", {
          type: "geojson",
          data: {
            type: "FeatureCollection",
            features: d.violators.map((v: any) => ({
              type: "Feature", geometry: { type: "Point", coordinates: [v.lon, v.lat] },
              properties: v,
            })),
          } as any,
          attribution: "U.S. EPA ECHO / NPDES (public domain)",
        } as any);
        map.addLayer({
          id: "wv-pts", type: "symbol", source: "waterviolators", minzoom: 4,
          layout: {
            "icon-image": "vt-outfall",
            "icon-size": ["interpolate", ["linear"], ["zoom"], 4, 0.25, 9, 0.42, 13, 0.6],
            "icon-allow-overlap": false,
          },
          paint: {
            // effluent (actual discharge) violations red; reporting failures
            // amber; schedule/other violet; none-current slate
            "icon-color": ["case",
              ["in", "Effluent", ["coalesce", ["get", "snc"], ""]], "#ef4444",
              ["in", "Report", ["coalesce", ["get", "snc"], ""]], "#f59e0b",
              ["in", "Schedule", ["coalesce", ["get", "snc"], ""]], "#a78bfa",
              "#64748b"],
            "icon-halo-color": "rgba(8,12,20,0.85)", "icon-halo-width": 0.9,
          },
        } as any);
        detach = attachLayerInteractions(map, "wv-pts", (e: any) => {
          const f = e.features?.[0]; if (!f) return; const v = f.properties;
          setDetail({
            kind: "waterviolator",
            title: v.name || "Facility",
            subtitle: `${v.qtrs}/12 quarters in CWA noncompliance${v.snc ? ` · ${v.snc}` : ""}`,
            body: `${[v.city, v.state].filter(Boolean).join(", ")}\n` +
                  `${v.permit ? `Permit: ${v.permit} (${v.id})\n` : `NPDES ID: ${v.id}\n`}` +
                  `${v.actions ? `Formal enforcement actions: ${v.actions}\n` : ""}` +
                  `\nEPA ECHO Clean Water Act compliance record (public domain) — facts about permits and violations as EPA publishes them; not a water-safety claim about any location.`,
          });
        });
        const h = d.health;
        setStatus("waterviolators", "active", d.violators.length,
          `EPA ECHO — ${d.violators.length.toLocaleString()} facilities >8/12 quarters in CWA noncompliance${h?.suspect ? ` (${h.suspect} quarantined)` : ""}`);
      },
      (failures) => setStatus("waterviolators", "error", undefined,
        failures === 0 ? "load failed — retrying automatically…" : "still retrying automatically…"),
    );
    return () => { stopLoad(); detach(); };
  }, [enabled.waterviolators, mapReady, mapSettled, setStatus]);

  // year scrub -> GPU filter update on every history layer (cheap; no source churn)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    try {
      if (map.getLayer("nuke-pts")) map.setFilter("nuke-pts", ["<=", ["get", "y"], histYear]);
      if (map.getLayer("nuke-year")) map.setFilter("nuke-year", ["==", ["get", "y"], histYear]);
      if (map.getLayer("nuke-ring-fill")) map.setFilter("nuke-ring-fill", ["<=", ["get", "y"], histYear]);
      if (map.getLayer("nuke-ring-year")) map.setFilter("nuke-ring-year", ["==", ["get", "y"], histYear]);
      if (map.getLayer("qh-pts")) map.setFilter("qh-pts", ["<=", ["get", "y"], histYear]);
      if (map.getLayer("qh-year")) map.setFilter("qh-year", ["==", ["get", "y"], histYear]);
    } catch {}
  }, [histYear, enabled.nucleartests, enabled.quakehistory, mapReady]);

  // play: advance one year every 500ms, loop at the end
  useEffect(() => {
    if (!histPlay || (!enabled.nucleartests && !enabled.quakehistory)) return;
    const iv = window.setInterval(() => {
      setHistYear((y) => (y >= HIST_MAX_YEAR ? HIST_MIN_YEAR : y + 1));
    }, 500);
    return () => window.clearInterval(iv);
  }, [histPlay, enabled.nucleartests, enabled.quakehistory]);

  // ── live trains (RAW; Finland Digitraffic CC BY 4.0 + Norway Entur NLOD;
  // per-source status from the server keeps coverage labeling honest) ──
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (!enabled.trains) {
      try {
        if (map.getLayer("trains-icons")) map.removeLayer("trains-icons");
        if (map.getSource("trains")) map.removeSource("trains");
      } catch {}
      setStatus("trains", "off");
      return;
    }
    if (!mapSettled) { setStatus("trains", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("trains", "loading");
    let stop = false;
    let detach = () => {};
    const load = async () => {
      try {
        const r = await fetch("/api/data/trains");
        const d = await r.json();
        if (stop || !d.trains) return;
        const fc = {
          type: "FeatureCollection",
          features: d.trains.map((t: any) => ({
            type: "Feature",
            geometry: { type: "Point", coordinates: [t.lon, t.lat] },
            properties: {
              id: t.id, country: t.country, label: t.label || t.id,
              speed: t.speed_kmh,
              // numeric always: Entur publishes bearing, Digitraffic doesn't
              // (those render upright at 0)
              bearing: t.bearing ?? 0,
            },
          })),
        };
        const src: any = map.getSource("trains");
        if (src) src.setData(fc);
        else {
          map.addSource("trains", { type: "geojson", data: fc as any });
          map.addLayer({
            id: "trains-icons", type: "symbol", source: "trains",
            layout: {
              "icon-image": "vt-train",
              "icon-size": ["interpolate", ["linear"], ["zoom"], 3, 0.4, 8, 0.7],
              "icon-rotate": ["get", "bearing"],
              "icon-rotation-alignment": "map",
              "icon-allow-overlap": true,
              "icon-ignore-placement": true,
            },
            paint: {
              "icon-color": "#2dd4bf",
              "icon-halo-color": "rgba(5,10,19,0.95)",
              "icon-halo-width": 1.3,
            },
          });
          detach = attachLayerInteractions(map, "trains-icons", async (e: any) => {
            const f = e.features?.[0];
            if (!f) return;
            const p = f.properties;
            const dossierKey = `train:${p.id}:${Date.now()}`;
            const spdF = p.speed != null && p.speed !== "null" ? splitUnit(fmtKmh(Number(p.speed))) : { num: "—", unit: null as string | null };
            setDetail({
              kind: "train",
              title: `${p.label}`,
              subtitle: `${p.country === "FI" ? "Finland · Digitraffic (CC BY 4.0)" : "Norway · Entur (NLOD)"}`,
              stats: [
                { label: `Speed${spdF.unit ? ` ${spdF.unit}` : ""}`, value: spdF.num },
                { label: "Country", value: p.country || "—" },
                { label: "Feed", value: p.country === "FI" ? "Digitraffic" : "Entur" },
              ],
              sourceTag: "RAIL",
              body: `Live passenger-rail position, shown as received.`,
              trailId: p.id, trailKind: "trains", dossierKey,
            });
            // Trains aren't Everything Graph nodes — lat/lon-only dossier.
            fetchDossier(dossierKey, null, e.lngLat?.lat, e.lngLat?.lng);
            const { note, lastT } = await showTrail("trains", p.id);
            setDetail(prev => prev && prev.trailId === p.id ? { ...prev, trailNote: note, trailLastT: lastT } : prev);
          });
        }
        const per = (d.sources || []).map((s: any) => `${s.country} ${s.status === "ok" ? s.count : s.status}`).join(" · ");
        setStatus("trains", "active", d.count,
          (markerLodOpRef.current.trains ?? 1) <= 0 ? MARKER_LOD_NOTE : (per || undefined));
      } catch {
        if (!stop) setStatus("trains", "error");
      }
    };
    load();
    // hidden-tab gate ([REPAIR 2026-07-05] map perf) — refresh resumes on
    // the next tick after the tab returns; server cache covers the gap
    const iv = pollWhenVisible(load, 30_000);
    return () => { stop = true; iv(); detach(); };
  }, [enabled.trains, mapReady, mapSettled, setStatus]);

  // ── active fires (RAW; NASA FIRMS/LANCE VIIRS 375m NRT — Tier-1(c)
  // geospatial root, key-gated exactly like vessels. No free history exists
  // upstream, so the server archives every fetch from day one. NOT FOR
  // SAFETY-OF-LIFE USE per the LANCE data-use disclaimer, restated in every
  // detection's detail card, not just the layer description.) ──
  useEffect(() => {
    const map = mapRef.current;
    const meta = layers.find(l => l.id === "fires");
    if (meta && meta.status === "awaiting_key") setStatus("fires", "awaiting_key");
    if (!enabled.fires) {
      try {
        if (map?.getLayer("fires-sym")) map.removeLayer("fires-sym");
        if (map?.getSource("fires")) map.removeSource("fires");
      } catch {}
      if (!meta || meta.status !== "awaiting_key") setStatus("fires", "off");
      return;
    }
    if (!map || !mapReady) return;
    setStatus("fires", "loading");
    let stop = false;
    let detach = () => {};
    const load = async () => {
      try {
        // SCALE S1: bound the served payload to the current viewport (the
        // NASA FIRMS feed is global — during an active fire season the
        // uncapped world set can run into the tens of thousands, so a
        // viewport-first cut is both cheaper AND more useful than an
        // arbitrary head-of-array slice; server/nasaFirms.ts still caps as a
        // last-resort safety net and states it honestly, never inside `count`).
        const b = map.getBounds();
        const bbox = `${b.getWest().toFixed(2)},${b.getSouth().toFixed(2)},${b.getEast().toFixed(2)},${b.getNorth().toFixed(2)}`;
        const r = await fetch(`/api/data/fires?bbox=${bbox}`);
        const d = await r.json();
        if (stop) return;
        if (d.enabled === false) { setStatus("fires", "awaiting_key"); return; }
        // A poll that found no detection on any satellite is not a warm-up
        // (lib/fireSource.ts): the line names what NASA was asked and when.
        if (d.warming_up || d.no_detections) { setStatus("fires", d.no_detections ? "error" : "loading", 0, firesEmptyNote(d, Date.now())); return; }
        const fc = {
          type: "FeatureCollection",
          features: (d.fires || []).map((f: any) => ({
            type: "Feature",
            geometry: { type: "Point", coordinates: [f.lon, f.lat] },
            properties: {
              color: FIRE_CONFIDENCE_COLOR[f.confidence] || FIRE_CONFIDENCE_COLOR.nominal,
              confidence: f.confidence, brightness: f.brightness, frp: f.frp,
              acq_date: f.acq_date, acq_time: f.acq_time, satellite: f.satellite,
              daynight: f.daynight || "",
            },
          })),
        };
        const src: any = map.getSource("fires");
        if (src) {
          src.setData(fc as any);
        } else {
          map.addSource("fires", { type: "geojson", data: fc as any });
          map.addLayer({
            id: "fires-sym", type: "symbol", source: "fires",
            layout: {
              "icon-image": "vt-fire",
              "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.28, 6, 0.5],
              "icon-allow-overlap": true,
              "icon-ignore-placement": true,
            },
            paint: { "icon-color": ["get", "color"], "icon-opacity": 0.9 },
          });
          detach = attachLayerInteractions(map, "fires-sym", (e: any) => {
            const f = e.features?.[0];
            if (!f) return;
            const p = f.properties;
            const dossierKey = `fire:${e.lngLat?.lat},${e.lngLat?.lng}:${Date.now()}`;
            setDetail({
              kind: "fire",
              title: "Active fire detection",
              subtitle: `${p.confidence} confidence · ${fireSatelliteName(p.satellite)}${p.daynight ? ` · ${p.daynight === "D" ? "day" : "night"}` : ""}`,
              body: `Detected ${p.acq_date} ${String(p.acq_time).padStart(4, "0")} UTC` +
                    `${p.brightness != null ? `\nBrightness: ${Math.round(p.brightness)} K` : ""}` +
                    `${p.frp != null ? `\nFire radiative power: ${p.frp} MW` : ""}\n\n` +
                    `NASA FIRMS/LANCE — for informational purposes only, NOT for safety-of-life use.`,
              links: [{ label: "NASA FIRMS map", href: "https://firms.modaps.eosdis.nasa.gov/map/" }],
              dossierKey,
            });
            // Fires aren't Everything Graph nodes — lat/lon-only dossier
            // (nearest strategic sites is the useful part here).
            fetchDossier(dossierKey, null, e.lngLat?.lat, e.lngLat?.lng);
          });
        }
        const from = firesSourceNote(d.poll);
        const baseNote = `NASA FIRMS/LANCE · VIIRS 375m${from ? ` ${from}` : ""} · ~3h latency · not for safety-of-life use`;
        const note = d.capped
          ? `showing ${d.count.toLocaleString()} of ${d.count_before_cap.toLocaleString()} in view (capped) · ${baseNote}`
          : baseNote;
        setStatus("fires", "active", d.count ?? (d.fires || []).length, note);
      } catch {
        if (!stop) setStatus("fires", "error");
      }
    };
    load();
    const iv = pollWhenVisible(load, 15 * 60_000, { whileHidden: true });
    return () => { stop = true; iv(); detach(); };
  }, [enabled.fires, mapReady, layers, setStatus]);

  // ── USGS river gauges (RAW; stream #6 surface — 14 barge-corridor
  // gauges, raw stage/discharge as published; the low-water SIGNAL stays
  // gate-2-locked). Off by default (reference layer; initial-load budget). ──
  useEffect(() => {
    const map = mapRef.current;
    if (!enabled.rivergauges) {
      try {
        if (map?.getLayer("rivergauges-sym")) map.removeLayer("rivergauges-sym");
        if (map?.getSource("rivergauges")) map.removeSource("rivergauges");
      } catch {}
      setStatus("rivergauges", "off");
      return;
    }
    if (!map || !mapReady) return;
    setStatus("rivergauges", "loading");
    let stop = false;
    let detach = () => {};
    const load = async () => {
      try {
        const r = await fetch("/api/data/rivergauges");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("rivergauges", "loading", 0, "warming up — first poll can take a minute"); return; }
        // Pillar-6 cross-tie: fetch the generating capacity near each gauge once
        // per load and index it by site, so the gauge-click detail can name the
        // exposed plants (RAW proximity join — see /api/data/plants-near-rivergauges).
        fetch("/api/data/plants-near-rivergauges")
          .then((pr) => pr.json())
          .then((pd) => {
            if (stop || !pd || !Array.isArray(pd.gauges)) return;
            const bySite: Record<string, any> = {};
            for (const g of pd.gauges) bySite[g.site] = g;
            riverPlantsRef.current = bySite;
          })
          .catch(() => {});
        const fc = {
          type: "FeatureCollection",
          features: (d.gauges || []).filter((g: any) => g.lat != null && g.lon != null).map((g: any) => ({
            type: "Feature",
            geometry: { type: "Point", coordinates: [g.lon, g.lat] },
            properties: {
              site: g.site, name: g.name, param: g.param, v: g.v, q: g.q, d: g.d,
            },
          })),
        };
        const src: any = map.getSource("rivergauges");
        if (src) {
          src.setData(fc as any);
        } else {
          map.addSource("rivergauges", { type: "geojson", data: fc as any });
          map.addLayer({
            id: "rivergauges-sym", type: "symbol", source: "rivergauges",
            layout: {
              "icon-image": "vt-gauge",
              "icon-size": ["interpolate", ["linear"], ["zoom"], 3, 0.5, 8, 0.8],
              "icon-allow-overlap": true,
              "icon-ignore-placement": true,
            },
            paint: {
              "icon-color": "#4d9fff",
              "icon-halo-color": "rgba(5,10,19,0.95)",
              "icon-halo-width": 1.3,
            },
          });
          detach = attachLayerInteractions(map, "rivergauges-sym", (e: any) => {
            const f = e.features?.[0];
            if (!f) return;
            const p = f.properties;
            const unit = p.param === "00060" ? "ft³/s (discharge)" : "ft (gage height)";
            // Pillar-6 cross-tie surface: generating capacity within 50 km of this
            // gauge (RAW proximity join). No predictive claim — this is the exposed
            // capacity a low-water reading would name, not a forecast that it will.
            const xt = riverPlantsRef.current[p.site];
            let exposure = "";
            if (xt && xt.plant_count > 0) {
              const fuels = Object.entries(xt.capacity_by_fuel || {})
                .sort((a: any, b: any) => b[1] - a[1])
                .slice(0, 4)
                .map(([fuel, mw]: any) => `${fuel} ${Math.round(mw).toLocaleString()} MW`)
                .join(", ");
              const top = (xt.plants || []).slice(0, 3)
                .map((pl: any) => `${pl.name} (${pl.capacity_mw.toLocaleString()} MW ${pl.fuel}, ${fmtKm(pl.distance_km)})`)
                .join("\n  ");
              exposure =
                `\n\nGenerating capacity within ${fmtKm(50)}: ${xt.plant_count} plants, ` +
                `${xt.total_capacity_mw.toLocaleString()} MW\n  ${fuels}` +
                `${top ? `\nNearest:\n  ${top}` : ""}` +
                `\nRAW proximity join (plants near this reach), NOT confirmed water-intake ` +
                `dependence — low-water → operator-risk is validation-gated.`;
            }
            const dossierKey = `gauge:${p.site}:${Date.now()}`;
            setDetail({
              kind: "gauge",
              title: `≈ ${p.name || p.site}`,
              subtitle: `USGS ${p.site}`,
              body: `${p.v} ${unit}\nObserved ${p.d}\n` +
                    `${p.q === "P" ? "PROVISIONAL — subject to revision" : p.q === "A" ? "Approved reading" : ""}\n\n` +
                    `Data courtesy U.S. Geological Survey. Raw readings only — ` +
                    `low-water interpretation is validation-gated.` + exposure,
              links: [{ label: "USGS monitoring page", href: `https://waterdata.usgs.gov/monitoring-location/${p.site}/` }],
              dossierKey,
            });
            // Gauges aren't Everything Graph nodes — lat/lon-only dossier
            // (the plants-near-rivergauges exposure above already covers the
            // power-plant cross-tie; nearest_sites here is a broader net).
            fetchDossier(dossierKey, null, e.lngLat?.lat, e.lngLat?.lng);
          });
        }
        setStatus("rivergauges", "active", fc.features.length, "USGS NWIS · provisional readings revise");
      } catch {
        if (!stop) setStatus("rivergauges", "error");
      }
    };
    load();
    // hourly refresh, hidden-tab gated (matches the server's 1h poll)
    const iv = pollWhenVisible(load, 60 * 60_000);
    return () => { stop = true; iv(); detach(); };
  }, [enabled.rivergauges, mapReady, setStatus]);

  // ── NWS severe-weather alerts (RAW overlay — official warnings as-is,
  // colored by CAP severity; zone-only alerts are counted, not drawn). ──
  useEffect(() => {
    const map = mapRef.current;
    if (!enabled.alerts) {
      try {
        if (map?.getLayer("alerts-line")) map.removeLayer("alerts-line");
        if (map?.getLayer("alerts-fill")) map.removeLayer("alerts-fill");
        if (map?.getSource("alerts")) map.removeSource("alerts");
      } catch {}
      setStatus("alerts", "off");
      return;
    }
    if (!map || !mapReady) return;
    setStatus("alerts", "loading");
    let stop = false;
    let detach = () => {};
    const SEV_COLOR: any = ["match", ["get", "severity"],
      "Extreme", "#ff3b3b", "Severe", "#ff8c42", "Moderate", "#ffd23f", "Minor", "#4d9fff",
      "#9aa4b2"];
    const load = async () => {
      try {
        const r = await fetch("/api/data/alerts");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("alerts", "loading", 0, "warming up — first poll can take a minute"); return; }
        const fc = {
          type: "FeatureCollection",
          features: (d.alerts || []).map((a: any) => ({
            type: "Feature",
            geometry: { type: "Polygon", coordinates: a.rings },
            properties: { id: a.id, event: a.event, severity: a.severity || "Unknown", area: a.area, ends: a.ends },
          })),
        };
        const src: any = map.getSource("alerts");
        if (src) {
          src.setData(fc as any);
        } else {
          map.addSource("alerts", { type: "geojson", data: fc as any });
          map.addLayer({
            id: "alerts-fill", type: "fill", source: "alerts",
            paint: { "fill-color": SEV_COLOR, "fill-opacity": 0.18 },
          });
          map.addLayer({
            id: "alerts-line", type: "line", source: "alerts",
            paint: { "line-color": SEV_COLOR, "line-width": 1.2, "line-opacity": 0.8 },
          });
          detach = attachLayerInteractions(map, "alerts-fill", (e: any) => {
            const f = e.features?.[0];
            if (!f) return;
            const p = f.properties;
            const dossierKey = `alert:${p.id}:${Date.now()}`;
            setDetail({
              kind: "alert",
              title: `⚠ ${p.event}`,
              subtitle: `NWS · ${p.severity} severity`,
              body: `${p.area || ""}\n${p.ends ? `Ends ${p.ends}` : ""}\n\n` +
                    `Official National Weather Service alert, displayed as published. ` +
                    `Not for safety-of-life use — see weather.gov for authoritative guidance.`,
              links: [{ label: "weather.gov alerts", href: "https://www.weather.gov/alerts" }],
              dossierKey,
            });
            // Alerts aren't Everything Graph nodes — lat/lon-only dossier,
            // anchored on the clicked point (alert polygons can span states;
            // "nearest sites" is honest for the click point, not the whole
            // polygon's centroid).
            fetchDossier(dossierKey, null, e.lngLat?.lat, e.lngLat?.lng);
          });
        }
        const note = d.zone_only ? `NWS · ${d.zone_only} zone-coded alerts not drawn` : "NWS api.weather.gov";
        setStatus("alerts", "active", fc.features.length, note);
      } catch {
        if (!stop) setStatus("alerts", "error");
      }
    };
    load();
    // 5-min refresh, hidden-tab gated (server polls upstream every 10)
    const iv = pollWhenVisible(load, 5 * 60_000);
    return () => { stop = true; iv(); detach(); };
  }, [enabled.alerts, mapReady, setStatus]);

  // ── NOAA SWPC space weather (RAW overlay): aurora viewing-probability
  // FORECAST (OVATION Prime model — always labeled forecast, never passed
  // off as an observation) drawn as aggregated grid cells; observed Kp,
  // R/S/G scales, and solar-wind summary carry the status note + click
  // card. The grid/utility trading hypothesis stays validation-gated —
  // this layer displays official NOAA readings as-is. ──
  useEffect(() => {
    const map = mapRef.current;
    if (!enabled.spaceweather) {
      try {
        if (map?.getLayer("spaceweather-fill")) map.removeLayer("spaceweather-fill");
        if (map?.getSource("spaceweather")) map.removeSource("spaceweather");
      } catch {}
      setStatus("spaceweather", "off");
      return;
    }
    if (!map || !mapReady) return;
    setStatus("spaceweather", "loading");
    let stop = false;
    let detach = () => {};
    let latest: any = null; // newest payload for the click card (source added once)
    const kpNote = (d: any) => (d.kp_recent?.length ? `Kp ${d.kp_recent[d.kp_recent.length - 1].kp}` : null);
    const load = async () => {
      try {
        const r = await fetch("/api/data/spaceweather");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("spaceweather", "loading", 0, "warming up — first poll can take a minute"); return; }
        latest = d;
        const agg = d.aurora?.aggDeg || 2;
        const cells: Array<[number, number, number]> = d.aurora?.cells || [];
        const fc = {
          type: "FeatureCollection",
          features: cells.map(([lonW, latS, p]) => ({
            type: "Feature",
            geometry: {
              type: "Polygon",
              coordinates: [[[lonW, latS], [lonW + agg, latS], [lonW + agg, latS + agg], [lonW, latS + agg], [lonW, latS]]],
            },
            properties: { p },
          })),
        };
        const src: any = map.getSource("spaceweather");
        if (src) {
          src.setData(fc as any);
        } else {
          map.addSource("spaceweather", { type: "geojson", data: fc as any });
          map.addLayer({
            id: "spaceweather-fill", type: "fill", source: "spaceweather",
            paint: {
              "fill-color": ["interpolate", ["linear"], ["get", "p"], 2, "#1f8f4f", 15, "#37d67a", 35, "#ffd23f", 60, "#ff8c42", 90, "#ff3b3b"] as any,
              "fill-opacity": ["interpolate", ["linear"], ["get", "p"], 2, 0.1, 15, 0.25, 35, 0.4, 90, 0.55] as any,
            },
          });
          detach = attachLayerInteractions(map, "spaceweather-fill", (e: any) => {
            const f = e.features?.[0];
            if (!f || !latest) return;
            const p = Number(f.properties?.p) || 0;
            const cur = latest.scales?.current;
            const kpLast = latest.kp_recent?.length ? latest.kp_recent[latest.kp_recent.length - 1] : null;
            const w = latest.wind || {};
            const dossierKey = `spaceweather:${Date.now()}`;
            setDetail({
              kind: "spaceweather",
              title: "Aurora forecast — space weather",
              subtitle: `NOAA SWPC · ${p}% viewing probability at this cell`,
              stats: [
                ...(kpLast ? [{ label: "Kp", value: String(kpLast.kp) }] : []),
                ...(cur?.g != null ? [{ label: "G", value: String(cur.g) }] : []),
                ...(w.speedKms != null ? [{ label: "SW KM/S", value: String(w.speedKms) }] : []),
                ...(w.bzNt != null ? [{ label: "Bz", value: `${w.bzNt} nT` }] : []),
                ...(latest.xray_flare?.label ? [{ label: "X-ray flare", value: latest.xray_flare.label }] : []),
              ],
              facts: [
                ...(cur ? [{ label: "Scales now (observed)", value: `R${cur.r ?? "?"} S${cur.s ?? "?"} G${cur.g ?? "?"}` }] : []),
                ...(latest.aurora?.forecast ? [{ label: "Aurora forecast valid", value: latest.aurora.forecast }] : []),
                ...(kpLast ? [{ label: "Kp bin (UTC)", value: kpLast.t }] : []),
                ...(latest.xray_latest?.time_tag ? [{ label: "X-ray flux (0.1-0.8nm, observed)", value: `${latest.xray_latest.flux} W/m² (${latest.xray_flare?.label ?? "?"}) @ ${latest.xray_latest.time_tag}` }] : []),
              ],
              body:
                `Aurora oval is the OVATION Prime MODEL FORECAST (probability of visible aurora), not an observation. ` +
                `Kp, R/S/G scales, solar wind, and GOES X-ray flare class are observed NOAA readings displayed as published ` +
                `(flare class via NOAA's own published A/B/C/M/X formula, not a fit). ` +
                `Preliminary values revise — see swpc.noaa.gov for authoritative guidance.`,
              sourceTag: "NOAA SWPC",
              sourceUrl: "https://www.swpc.noaa.gov/",
              dossierKey,
            } as any);
            // Not an Everything Graph node — lat/lon dossier on the click point.
            fetchDossier(dossierKey, null, e.lngLat?.lat, e.lngLat?.lng);
          });
        }
        const condLine = [
          kpNote(d),
          d.scales?.current?.g != null ? `G${d.scales.current.g}` : null,
          d.wind?.speedKms != null ? `wind ${d.wind.speedKms} km/s` : null,
          d.xray_flare?.label ? `flare ${d.xray_flare.label}` : null,
        ].filter(Boolean).join(" · ");
        setStatus("spaceweather", "active", cells.length, condLine ? `NOAA SWPC · ${condLine}` : "NOAA SWPC");
      } catch {
        if (!stop) setStatus("spaceweather", "error");
      }
    };
    load();
    // 5-min refresh, hidden-tab gated (server polls upstream every 10)
    const iv = pollWhenVisible(load, 5 * 60_000);
    return () => { stop = true; iv(); detach(); };
  }, [enabled.spaceweather, mapReady, setStatus]);

  // ── USGS earthquakes (RAW; M2.5+, global, rolling 24h — sized/colored by
  // magnitude, no predictive claim). Off by default (reference layer;
  // initial-load budget, same precedent as rivergauges/alerts). ──
  useEffect(() => {
    const map = mapRef.current;
    if (!enabled.earthquakes) {
      try {
        if (map?.getLayer("earthquakes-sym")) map.removeLayer("earthquakes-sym");
        if (map?.getSource("earthquakes")) map.removeSource("earthquakes");
      } catch {}
      setStatus("earthquakes", "off");
      return;
    }
    if (!map || !mapReady) return;
    setStatus("earthquakes", "loading");
    let stop = false;
    let detach = () => {};
    const load = async () => {
      try {
        const r = await fetch("/api/data/earthquakes");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("earthquakes", "loading", 0, "warming up — first poll can take a minute"); return; }
        const fc = {
          type: "FeatureCollection",
          features: (d.quakes || []).filter((q: any) => q.lat != null && q.lon != null).map((q: any) => ({
            type: "Feature",
            geometry: { type: "Point", coordinates: [q.lon, q.lat] },
            properties: {
              id: q.id, mag: q.mag, place: q.place, depth: q.depth, time: q.time,
              tsunami: !!q.tsunami, sig: q.sig, magType: q.magType, status: q.status,
              type: q.type, url: q.url, color: quakeMagnitudeColor(q.mag),
            },
          })),
        };
        const src: any = map.getSource("earthquakes");
        if (src) {
          src.setData(fc as any);
        } else {
          map.addSource("earthquakes", { type: "geojson", data: fc as any });
          map.addLayer({
            id: "earthquakes-sym", type: "symbol", source: "earthquakes",
            layout: {
              "icon-image": "vt-quake",
              "icon-size": ["interpolate", ["linear"], ["get", "mag"], 2.5, 0.32, 4, 0.48, 6, 0.7, 8, 0.95],
              "icon-allow-overlap": true,
              "icon-ignore-placement": true,
            },
            paint: { "icon-color": ["get", "color"], "icon-opacity": 0.92 },
          });
          detach = attachLayerInteractions(map, "earthquakes-sym", (e: any) => {
            const f = e.features?.[0];
            if (!f) return;
            const p = f.properties;
            const dossierKey = `quake:${p.id}:${Date.now()}`;
            const qDepth = p.depth != null ? splitUnit(fmtKm(p.depth)) : { num: "—", unit: null as string | null };
            setDetail({
              kind: "quake",
              title: `M${p.mag != null ? Number(p.mag).toFixed(1) : "?"} — ${p.place || "unknown location"}`,
              subtitle: `${p.time ? new Date(p.time).toUTCString() : "time unknown"}`,
              // §5 chip row (magnitude is unit-system-fixed; depth through the
              // units formatter with the unit in the label)
              stats: [
                { label: "Mag", value: p.mag != null ? `M${Number(p.mag).toFixed(1)}` : "—" },
                { label: `Depth${qDepth.unit ? ` ${qDepth.unit}` : ""}`, value: qDepth.num },
                { label: "Status", value: p.status || "—" },
                { label: "Tsunami", value: p.tsunami ? "ADVISORY" : "none" },
              ],
              sourceTag: "USGS",
              body: `${p.type !== "earthquake" ? `Reported type: ${p.type}\n` : ""}` +
                    `${p.status ? `Review status: ${p.status}\n` : ""}` +
                    `${p.magType ? `Magnitude type: ${p.magType}\n` : ""}` +
                    `${p.tsunami ? "⚠ TSUNAMI ADVISORY ISSUED\n" : ""}` +
                    `\nUSGS Earthquake Hazards Program — official feed displayed as-is, ` +
                    `not for safety-of-life use.`,
              links: p.url ? [{ label: "USGS event page", href: p.url }] : [],
              dossierKey,
            });
            // Quakes aren't Everything Graph nodes — lat/lon-only dossier
            // (nearest strategic sites is the useful part here).
            fetchDossier(dossierKey, null, e.lngLat?.lat, e.lngLat?.lng);
          });
        }
        setStatus("earthquakes", "active", fc.features.length, "USGS · M2.5+ · rolling 24h · not for safety-of-life use");
      } catch {
        if (!stop) setStatus("earthquakes", "error");
      }
    };
    load();
    // 2-min refresh, hidden-tab gated (matches server's max-age=120)
    const iv = pollWhenVisible(load, 2 * 60_000);
    return () => { stop = true; iv(); detach(); };
  }, [enabled.earthquakes, mapReady, setStatus]);

  // ── LARGE METEORS (NASA/JPL CNEOS bolides — human-approved mock
  // 2026-08-13): starburst symbol (blast), color = blast-energy severity,
  // size = log flash energy, and a direction streak line ONLY for events
  // where NASA published the velocity vector. Card: viewer-local time
  // first, at-site local clock via the tz database, coverage links (AMS
  // reports + date/region searches — searches, never claimed stories). ──
  useEffect(() => {
    const map = mapRef.current;
    if (!enabled.meteors) {
      try {
        if (map?.getLayer("meteors-sym")) map.removeLayer("meteors-sym");
        if (map?.getLayer("meteors-streaks")) map.removeLayer("meteors-streaks");
        if (map?.getSource("meteors")) map.removeSource("meteors");
        if (map?.getSource("meteors-streaks")) map.removeSource("meteors-streaks");
      } catch {}
      setStatus("meteors", "off");
      return;
    }
    if (!map || !mapReady) return;
    setStatus("meteors", "loading");
    let stop = false;
    let detach = () => {};
    const load = async () => {
      try {
        const r = await fetch("/api/data/meteors");
        const d = await r.json();
        if (stop) return;
        const events: any[] = d.events || [];
        const pts = {
          type: "FeatureCollection",
          features: events.map((ev: any) => ({
            type: "Feature",
            geometry: { type: "Point", coordinates: [ev.lo, ev.la] },
            properties: {
              t: ev.t, date: ev.date, e: ev.e, imp: ev.imp, alt: ev.alt,
              vel: ev.vel, hdg: ev.hdg, la: ev.la, lo: ev.lo,
              color: meteorSeverity(ev.imp).color,
              size: meteorIconSize(ev.e),
            },
          })),
        };
        const streaks = {
          type: "FeatureCollection",
          features: events.flatMap((ev: any) => {
            const line = meteorStreak(ev.la, ev.lo, ev.hdg, ev.vel);
            return line ? [{
              type: "Feature",
              geometry: { type: "LineString", coordinates: line },
              properties: { color: meteorSeverity(ev.imp).color },
            }] : [];
          }),
        };
        const src: any = map.getSource("meteors");
        if (src) {
          src.setData(pts as any);
          (map.getSource("meteors-streaks") as any)?.setData(streaks as any);
        } else {
          map.addSource("meteors-streaks", { type: "geojson", data: streaks as any });
          map.addLayer({
            id: "meteors-streaks", type: "line", source: "meteors-streaks",
            paint: { "line-color": ["get", "color"], "line-width": 2, "line-opacity": 0.5 },
          });
          map.addSource("meteors", { type: "geojson", data: pts as any });
          map.addLayer({
            id: "meteors-sym", type: "symbol", source: "meteors",
            layout: {
              "icon-image": "vt-meteor",
              "icon-size": ["get", "size"],
              "icon-allow-overlap": true,
              "icon-ignore-placement": true,
            },
            paint: { "icon-color": ["get", "color"], "icon-opacity": 0.92 },
          });
          detach = attachLayerInteractions(map, "meteors-sym", (e: any) => {
            const f = e.features?.[0];
            if (!f) return;
            const p = f.properties;
            const tSec = Number(p.t);
            const dt = new Date(tSec * 1000);
            const yourTime = dt.toLocaleString(undefined, {
              month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
            });
            const site = siteLocalTime(tSec, Number(p.la), Number(p.lo));
            const altKm = p.alt != null && p.alt !== "null" ? Number(p.alt) : null;
            const velKms = p.vel != null && p.vel !== "null" ? Number(p.vel) : null;
            const hdg = p.hdg != null && p.hdg !== "null" ? Number(p.hdg) : null;
            const imp = Number(p.imp);
            const sys = getUnits();
            const verdict = meteorCoverageVerdict(tSec, Number(p.la), Number(p.lo));
            setDetail({
              kind: "meteor",
              title: `Meteor blast · ${String(p.date).slice(0, 10)}`,
              subtitle: `Your time: ${yourTime} (${String(p.date).slice(11, 16)} UTC` +
                        `${site ? ` · ${site} at the site` : ""})`,
              // short labels + compact values (2026-08-13: the long forms
              // truncated to "106299…" in the chip row); "—" = not published
              stats: [
                { label: "Blast", value: `${imp} kt` },
                { label: "Altitude", value: fmtBlastAlt(altKm, sys) },
                { label: "Speed", value: fmtEntrySpeed(velKms, sys) },
                { label: "Heading", value: hdg != null ? `${Math.round(hdg)}° ${compassPoint(hdg)}` : "—" },
              ],
              sourceTag: "NASA/JPL CNEOS",
              body: `${verdict.label}\n\n` +
                    `Flash energy ${p.e} × 10¹⁰ J · blast ≈ ${(imp / 15 * 100).toFixed(0)}% of Hiroshima. ` +
                    `A bolide — a large meteor that exploded in the atmosphere — detected by US Government ` +
                    `sensors, published by NASA/JPL after the fact. "—" = not published by NASA, never invented.\n\n` +
                    `Coverage links are searches and report browsers, not curated stories.`,
              links: meteorCoverageLinks(String(p.date), Number(p.la), Number(p.lo)),
              dossierKey: `meteor:${p.date}:${Date.now()}`,
            });
          });
        }
        setStatus("meteors", "active", pts.features.length,
          `NASA/JPL CNEOS · ${pts.features.length} blasts · ${streaks.features.length} with direction · self-archived`);
      } catch {
        if (!stop) setStatus("meteors", "error");
      }
    };
    load();
    const iv = pollWhenVisible(load, 10 * 60_000);
    return () => { stop = true; iv(); detach(); };
  }, [enabled.meteors, mapReady, setStatus]);

  // ── USGS volcano alert levels (RAW; elevated volcanoes only, coordinates
  // joined live from the Smithsonian GVP database — see server/
  // usgsVolcanoes.ts). Off by default (reference layer; initial-load
  // budget, same precedent as earthquakes/rivergauges/alerts). ──
  useEffect(() => {
    const map = mapRef.current;
    if (!enabled.volcanoes) {
      try {
        if (map?.getLayer("volcanoes-sym")) map.removeLayer("volcanoes-sym");
        if (map?.getSource("volcanoes")) map.removeSource("volcanoes");
      } catch {}
      setStatus("volcanoes", "off");
      return;
    }
    if (!map || !mapReady) return;
    setStatus("volcanoes", "loading");
    let stop = false;
    let detach = () => {};
    const load = async () => {
      try {
        const r = await fetch("/api/data/volcanoes");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("volcanoes", "loading", 0, "warming up — first poll can take a minute"); return; }
        // archive keeps every reported alert; the map can only place ones
        // with a resolved GVP coordinate (unmatched vnums are rare — see
        // the layer registry description).
        const placeable = (d.volcanoes || []).filter((v: any) => v.lat != null && v.lon != null);
        const fc = {
          type: "FeatureCollection",
          features: placeable.map((v: any) => ({
            type: "Feature",
            geometry: { type: "Point", coordinates: [v.lon, v.lat] },
            properties: {
              vnum: v.vnum, name: v.name, obs: v.obs, obsFullname: v.obsFullname,
              alertLevel: v.alertLevel, colorCode: v.colorCode, sentUtc: v.sentUtc,
              noticeUrl: v.noticeUrl, elevationM: v.elevationM, country: v.country,
              color: volcanoAlertColor(v.colorCode),
            },
          })),
        };
        const src: any = map.getSource("volcanoes");
        if (src) {
          src.setData(fc as any);
        } else {
          map.addSource("volcanoes", { type: "geojson", data: fc as any });
          map.addLayer({
            id: "volcanoes-sym", type: "symbol", source: "volcanoes",
            layout: { "icon-image": "vt-volcano", "icon-size": 0.62, "icon-allow-overlap": true, "icon-ignore-placement": true },
            paint: { "icon-color": ["get", "color"], "icon-opacity": 0.95 },
          });
          detach = attachLayerInteractions(map, "volcanoes-sym", (e: any) => {
            const f = e.features?.[0];
            if (!f) return;
            const p = f.properties;
            const dossierKey = `volcano:${p.vnum}:${Date.now()}`;
            const elev = p.elevationM != null ? splitUnit(fmtMeters(Number(p.elevationM))) : { num: "—", unit: null as string | null };
            setDetail({
              kind: "volcano",
              title: `${p.name || "Unknown volcano"}${p.country ? ` — ${p.country}` : ""}`,
              subtitle: `${p.sentUtc ? `Notice issued ${p.sentUtc} UTC` : "issue time unknown"}`,
              stats: [
                { label: "Alert level", value: p.alertLevel || "—" },
                { label: "Color code", value: p.colorCode || "—" },
                { label: `Elevation${elev.unit ? ` ${elev.unit}` : ""}`, value: elev.num },
                { label: "Observatory", value: p.obs ? p.obs.toUpperCase() : "—" },
              ],
              sourceTag: "USGS/GVP",
              body: `${p.obsFullname ? `${p.obsFullname}\n` : ""}` +
                    `\nUSGS Volcano Hazards Program alert level, coordinates joined from the ` +
                    `Global Volcanism Program, Smithsonian Institution — displayed as-is, not for ` +
                    `safety-of-life use.`,
              links: p.noticeUrl ? [{ label: "USGS notice", href: p.noticeUrl }] : [],
              dossierKey,
            });
            // Volcanoes aren't Everything Graph nodes — lat/lon-only dossier.
            fetchDossier(dossierKey, null, e.lngLat?.lat, e.lngLat?.lng);
          });
        }
        setStatus("volcanoes", "active", fc.features.length, "USGS/GVP · elevated volcanoes only · not for safety-of-life use");
      } catch {
        if (!stop) setStatus("volcanoes", "error");
      }
    };
    load();
    // 5-min refresh, hidden-tab gated (matches server's max-age=300 —
    // alert-level changes are far rarer than earthquakes, no need for a
    // tighter poll)
    const iv = pollWhenVisible(load, 5 * 60_000);
    return () => { stop = true; iv(); detach(); };
  }, [enabled.volcanoes, mapReady, setStatus]);

  // ── NOAA NDBC ocean buoys (RAW; ~889 stations worldwide, latest obs —
  // wave height/period, wind, pressure, temps, no predictive claim). Off by
  // default (reference layer; initial-load budget, same precedent as
  // rivergauges/alerts/earthquakes). ──
  useEffect(() => {
    const map = mapRef.current;
    if (!enabled.buoys) {
      try {
        if (map?.getLayer("buoys-sym")) map.removeLayer("buoys-sym");
        if (map?.getSource("buoys")) map.removeSource("buoys");
      } catch {}
      setStatus("buoys", "off");
      return;
    }
    if (!map || !mapReady) return;
    setStatus("buoys", "loading");
    let stop = false;
    let detach = () => {};
    const load = async () => {
      try {
        const r = await fetch("/api/data/buoys");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("buoys", "loading", 0, "warming up — first poll can take a minute"); return; }
        const fc = {
          type: "FeatureCollection",
          features: (d.buoys || []).filter((b: any) => b.lat != null && b.lon != null).map((b: any) => ({
            type: "Feature",
            geometry: { type: "Point", coordinates: [b.lon, b.lat] },
            properties: {
              station: b.station, time: b.time, waveHeight: b.waveHeight,
              dominantPeriod: b.dominantPeriod, windSpeed: b.windSpeed, windDir: b.windDir,
              pressure: b.pressure, pressureTendency: b.pressureTendency,
              airTemp: b.airTemp, waterTemp: b.waterTemp,
            },
          })),
        };
        const src: any = map.getSource("buoys");
        if (src) {
          src.setData(fc as any);
        } else {
          map.addSource("buoys", { type: "geojson", data: fc as any });
          map.addLayer({
            id: "buoys-sym", type: "symbol", source: "buoys",
            layout: {
              "icon-image": "vt-buoy",
              "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.4, 8, 0.7],
              "icon-allow-overlap": true,
              "icon-ignore-placement": true,
            },
            paint: { "icon-color": "#22d3ee", "icon-halo-color": "rgba(5,10,19,0.95)", "icon-halo-width": 1.3 },
          });
          detach = attachLayerInteractions(map, "buoys-sym", (e: any) => {
            const f = e.features?.[0];
            if (!f) return;
            const p = f.properties;
            const fmt = (v: any, unit: string, digits = 1) => v == null ? "no data" : `${Number(v).toFixed(digits)} ${unit}`;
            const dossierKey = `buoy:${p.station}:${Date.now()}`;
            setDetail({
              kind: "buoy",
              title: `Buoy ${p.station}`,
              subtitle: p.time ? new Date(p.time).toUTCString() : "time unknown",
              // hPa stays in both systems (NDBC/NWS marine convention — units.ts)
              body: `Wave height: ${fmtMetersSmall(p.waveHeight)}\n` +
                    `Dominant period: ${fmt(p.dominantPeriod, "s", 0)}\n` +
                    `Wind speed: ${fmtMetersPerSec(p.windSpeed)}\n` +
                    `Pressure: ${fmt(p.pressure, "hPa", 0)}${p.pressureTendency != null ? ` (${p.pressureTendency > 0 ? "+" : ""}${p.pressureTendency.toFixed(1)} hPa/3h)` : ""}\n` +
                    `Air / water temp: ${fmtCelsius(p.airTemp)} / ${fmtCelsius(p.waterTemp)}\n\n` +
                    `NOAA National Data Buoy Center — raw station reading, missing sensors shown as no data.`,
              links: [{ label: "NDBC station page", href: `https://www.ndbc.noaa.gov/station_page.php?station=${p.station}` }],
              dossierKey,
            });
            // Buoys aren't Everything Graph nodes — lat/lon-only dossier.
            fetchDossier(dossierKey, null, e.lngLat?.lat, e.lngLat?.lng);
          });
        }
        setStatus("buoys", "active", fc.features.length, "NOAA NDBC · latest observations");
      } catch {
        if (!stop) setStatus("buoys", "error");
      }
    };
    load();
    // 5-min refresh, hidden-tab gated (matches server's max-age=300)
    const iv = pollWhenVisible(load, 5 * 60_000);
    return () => { stop = true; iv(); detach(); };
  }, [enabled.buoys, mapReady, setStatus]);

  // ── dark-ship RAW statistics (non-geospatial; derived from our own AIS
  // archive — counts only, per-vessel claims stay ladder-gated) ──
  const [shadowStats, setShadowStats] = useState<any>(null);
  useEffect(() => {
    if (!enabled.shadowstats) { setStatus("shadowstats", "off"); setShadowStats(null); return; }
    if (!mapSettled) { setStatus("shadowstats", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("shadowstats", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/shadowstats");
        const d = await r.json();
        if (stop) return;
        setShadowStats(d);
        setStatus("shadowstats", "active", d.gap_events,
          `${d.window_hours}h: ${d.gap_events} gaps · ${d.identity_candidates} identity cand. · ${d.loiter_events} loiter (${d.vessels_seen} vessels archived)`);
      } catch {
        if (!stop) setStatus("shadowstats", "error");
      }
    };
    load();
    const iv = pollWhenVisible(load, 10 * 60_000, { whileHidden: true });
    return () => { stop = true; iv(); };
  }, [enabled.shadowstats, mapSettled, setStatus]);

  // ── port dwell RAW statistics (fusion directive 2026-07-04) — per-port
  // arrivals/dwell from our own AIS archive, rendered as small text labels
  // under the 9 imagery-verified port sites plus a per-port panel note.
  // Anomaly FLAGS only (3x median, thin-history suppressed); the congestion
  // SIGNAL stays ladder-gated. ──
  const [dwellStats, setDwellStats] = useState<any>(null);
  useEffect(() => {
    const map = mapRef.current;
    if (!enabled.portdwell) {
      try {
        if (map?.getLayer("portdwell-labels")) map.removeLayer("portdwell-labels");
        if (map?.getSource("portdwell")) map.removeSource("portdwell");
      } catch {}
      setStatus("portdwell", "off"); setDwellStats(null);
      return;
    }
    if (!map || !mapReady) return;
    if (!mapSettled) { setStatus("portdwell", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("portdwell", "loading");
    let stop = false;
    let detachClicks: (() => void) | null = null;
    const load = async () => {
      try {
        const r = await fetch("/api/data/portdwell");
        const d = await r.json();
        if (stop) return;
        setDwellStats(d);
        const fc = {
          type: "FeatureCollection",
          features: (d.ports || []).map((p: any) => ({
            type: "Feature",
            geometry: { type: "Point", coordinates: [p.lon, p.lat] },
            properties: {
              label: `${String(p.name).replace(/^Port of /, "")}\n` +
                     `${p.in_port_now} in port · ` +
                     (p.dwell_median_h != null ? `med ${p.dwell_median_h}h` : `${p.visits_completed} calls`),
              // full per-port stats ride in the feature so the click card
              // (attached ONCE below) always shows the latest setData payload
              name: p.name,
              in_port_now: p.in_port_now,
              visits_completed: p.visits_completed,
              unique_vessels: p.unique_vessels,
              dwell_median_h: p.dwell_median_h,
              dwell_p90_h: p.dwell_p90_h,
              dwell_max_h: p.dwell_max_h,
              anomaly_count: p.anomaly_count,
              anomaly_examples: JSON.stringify(p.anomaly_examples || []),
              window_hours: d.window_hours,
              caveat: d.caveat, // server's own honesty text — pass through verbatim
            },
          })),
        };
        const src: any = map.getSource("portdwell");
        if (src) src.setData(fc as any);
        else {
          map.addSource("portdwell", { type: "geojson", data: fc as any });
          map.addLayer({
            id: "portdwell-labels", type: "symbol", source: "portdwell",
            layout: {
              "text-field": ["get", "label"],
              "text-font": ["Open Sans Semibold"],
              "text-size": 10,
              "text-anchor": "top",
              "text-offset": [0, 1.4],
            },
            paint: {
              "text-color": "#4ade80",
              "text-halo-color": "rgba(5,10,19,0.95)",
              "text-halo-width": 1.3,
            },
          });
          // click card (user report: clicking a port marker showed the
          // Starlink coverage fallback because ports had NO handler at all).
          // Attached once per layer creation, detached in cleanup — never
          // per-load (BUG 4: stacked anonymous handlers).
          detachClicks = attachLayerInteractions(map, "portdwell-labels", (e: any) => {
            const p = e.features?.[0]?.properties; if (!p) return;
            setDetail({ kind: "port", ...formatPortDetail(p) });
          });
        }
        setStatus("portdwell", "active", d.visits_completed,
          `${Math.round(d.window_hours / 24)}d: ${d.visits_completed} completed calls · ${d.in_port_now} in port now · ` +
          `${d.anomaly_count} anomaly flag${d.anomaly_count === 1 ? "" : "s"} (${d.vessels_seen} vessels archived)`);
      } catch {
        if (!stop) setStatus("portdwell", "error");
      }
    };
    load();
    const iv = pollWhenVisible(load, 10 * 60_000, { whileHidden: true });
    return () => { stop = true; iv(); detachClicks?.(); };
  }, [enabled.portdwell, mapReady, mapSettled, setStatus]);

  // ── SEC EDGAR Form 4 insider transactions (RAW; non-geospatial — no
  // markers, an inline list inside the layer panel instead) ──
  useEffect(() => {
    if (!enabled.insider) { setStatus("insider", "off"); return; }
    if (!mapSettled) { setStatus("insider", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("insider", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/insider");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("insider", "loading", 0, "warming up — first poll can take a minute"); return; }
        setStatus("insider", "active", d.count ?? (d.filings || []).length);
      } catch {
        if (!stop) setStatus("insider", "error", undefined, "feed error — retrying");
      }
    };
    load();
    // 300s ([REPAIR 2026-07-05] map perf): this poll only renders a panel
    // COUNT — the actual feed lives in the overlay view; the server caches
    // upstream at 15-min anyway. Hidden-tab gated inside load's fetch cost
    // via the interval guard.
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.insider, mapSettled, setStatus]);

  // ── SEC EDGAR 8-K Item 2.02 earnings-language releases (RAW;
  // non-geospatial — same inline-panel-row + full-view pattern as insider) ──
  useEffect(() => {
    if (!enabled.earnings) { setStatus("earnings", "off"); return; }
    if (!mapSettled) { setStatus("earnings", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("earnings", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/earnings-language");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("earnings", "loading", 0, "warming up — first poll can take a minute"); return; }
        setStatus("earnings", "active", d.count ?? (d.filings || []).length);
      } catch {
        if (!stop) setStatus("earnings", "error", undefined, "feed error — retrying");
      }
    };
    load();
    // 300s + hidden-gate — same rationale as the insider poll above.
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.earnings, mapSettled, setStatus]);

  // ── FINRA daily short-sale volume (RAW; non-geospatial — same
  // inline-panel-row + full-view pattern as insider/earnings). The
  // underlying data is a once-per-trading-day batch (server itself only
  // refetches every 6h), so this poll exists to refresh the panel's
  // symbol-count badge, not to chase intraday freshness — 300s matches
  // the sibling layers rather than inventing a slower one-off cadence. ──
  useEffect(() => {
    if (!enabled.shortvol) { setStatus("shortvol", "off"); return; }
    if (!mapSettled) { setStatus("shortvol", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("shortvol", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/short-volume");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("shortvol", "loading", 0, "warming up — first poll can take a minute"); return; }
        setStatus("shortvol", "active", d.summary?.symbols);
      } catch {
        if (!stop) setStatus("shortvol", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.shortvol, mapSettled, setStatus]);

  // ── FINRA ATS/OTC venue volume leaderboards (RAW; non-geospatial — same
  // inline-panel-row + full-view pattern as insider/earnings/shortvol). The
  // server itself refreshes every 6h (weekly/monthly cadence data), so this
  // poll exists only to refresh the panel's record-count badge, same 300s
  // convention as the sibling filings layers. ──
  useEffect(() => {
    if (!enabled.ats_summary) { setStatus("ats_summary", "off"); return; }
    if (!mapSettled) { setStatus("ats_summary", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("ats_summary", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/ats-summary");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("ats_summary", "loading", 0, "warming up — first poll can take a minute"); return; }
        setStatus("ats_summary", "active", d.weekly?.records ?? d.monthly?.records ?? d.blocks?.records);
      } catch {
        if (!stop) setStatus("ats_summary", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.ats_summary, mapSettled, setStatus]);

  // ── SEC MIDAS market-structure metrics (RAW; non-geospatial — same
  // inline-panel-row + full-view pattern as ats_summary/shortvol). Server
  // refreshes on a daily poll (quarterly-cadence source), so this poll only
  // refreshes the panel's row-count badge, same 300s convention as the
  // sibling filings layers. ──
  useEffect(() => {
    if (!enabled.midas) { setStatus("midas", "off"); return; }
    if (!mapSettled) { setStatus("midas", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("midas", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/microstructure");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("midas", "loading", 0, "warming up — first poll can take a minute"); return; }
        setStatus("midas", "active", d.summary?.smallcap_watch?.length);
      } catch {
        if (!stop) setStatus("midas", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.midas, mapSettled, setStatus]);

  // ── SEC CNS fails-to-deliver (RAW; non-geospatial — same inline-panel-
  // row + full-view pattern as ats_summary/midas). Server refreshes on a
  // 12h poll (half-month cadence source), so this poll only refreshes the
  // panel's row-count badge, same 300s convention as the sibling filings
  // layers. ──
  useEffect(() => {
    if (!enabled.secftd) { setStatus("secftd", "off"); return; }
    if (!mapSettled) { setStatus("secftd", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("secftd", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/ftd");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("secftd", "loading", 0, "warming up — first poll can take a minute"); return; }
        setStatus("secftd", "active", d.summary?.top_fails?.length);
      } catch {
        if (!stop) setStatus("secftd", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.secftd, mapSettled, setStatus]);

  // ── Corporate/LLC aircraft fleet utilization (RAW; non-geospatial — same
  // inline-panel-row + full-view pattern as ats_summary/midas/secftd).
  // Server refreshes on a 6h TTL cache over the archive, so this poll only
  // refreshes the panel's owner-count badge, same 300s convention as the
  // sibling filings layers. ──
  useEffect(() => {
    if (!enabled.fleet_utilization) { setStatus("fleet_utilization", "off"); return; }
    if (!mapSettled) { setStatus("fleet_utilization", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("fleet_utilization", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/fleet-utilization");
        const d = await r.json();
        if (stop) return;
        setStatus("fleet_utilization", "active", d.count);
      } catch {
        if (!stop) setStatus("fleet_utilization", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.fleet_utilization, mapSettled, setStatus]);

  // ── EIA-930 hourly electric grid demand (RAW; non-geospatial — same
  // inline-panel-row + full-view pattern as fleet_utilization/ats_summary).
  // Server refreshes on a 2h poll (per-BA cache), same 300s badge-refresh
  // convention as the sibling filings/facilities layers. ──
  useEffect(() => {
    if (!enabled.grid_demand) { setStatus("grid_demand", "off"); return; }
    if (!mapSettled) { setStatus("grid_demand", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("grid_demand", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/grid-demand");
        const d = await r.json();
        if (stop) return;
        if (d.enabled === false) { setStatus("grid_demand", "awaiting_key"); return; }
        setStatus("grid_demand", "active", d.count);
      } catch {
        if (!stop) setStatus("grid_demand", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.grid_demand, mapSettled, setStatus]);

  // ── EIA-930 hourly net generation by fuel type (RAW; non-geospatial —
  // same inline-panel-row + full-view pattern as grid_demand, its sibling
  // series). Server refreshes on the same 2h poll / 300s badge-refresh
  // convention. ──
  useEffect(() => {
    if (!enabled.grid_generation) { setStatus("grid_generation", "off"); return; }
    if (!mapSettled) { setStatus("grid_generation", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("grid_generation", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/grid-generation");
        const d = await r.json();
        if (stop) return;
        if (d.enabled === false) { setStatus("grid_generation", "awaiting_key"); return; }
        setStatus("grid_generation", "active", d.count);
      } catch {
        if (!stop) setStatus("grid_generation", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.grid_generation, mapSettled, setStatus]);

  // ── OCC daily options cleared volume by trade origin (RAW; non-geospatial
  // — same inline-panel-row + full-view pattern as grid_demand/secftd).
  // Server refreshes on a 4h poll (cached top-underlyings only), same 300s
  // badge-refresh convention as the sibling filings layers. ──
  useEffect(() => {
    if (!enabled.occ_volume) { setStatus("occ_volume", "off"); return; }
    if (!mapSettled) { setStatus("occ_volume", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("occ_volume", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/occ-volume");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("occ_volume", "loading", undefined, "warming up — first archive scan in progress"); return; }
        setStatus("occ_volume", "active", d.underlyings);
      } catch {
        if (!stop) setStatus("occ_volume", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.occ_volume, mapSettled, setStatus]);

  // ── CFTC Traders in Financial Futures (RAW; non-geospatial — same
  // inline-panel-row + full-view pattern as cot/secftd). Server refreshes
  // on a 12h poll (weekly report cadence), so this poll only refreshes the
  // panel's market-count badge, same 300s convention as the sibling
  // filings layers. ──
  useEffect(() => {
    if (!enabled.tff) { setStatus("tff", "off"); return; }
    if (!mapSettled) { setStatus("tff", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("tff", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/tff");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("tff", "loading", 0, "warming up — first poll can take a minute"); return; }
        setStatus("tff", "active", d.count);
      } catch {
        if (!stop) setStatus("tff", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.tff, mapSettled, setStatus]);

  // ── US Treasury auctions (RAW; non-geospatial — same inline-panel-row +
  // full-view pattern as tff/secftd). Server refreshes on a 6h poll
  // (auctions settle ~1pm ET on auction days), so this poll only refreshes
  // the panel's auction-count badge, same 300s convention as the sibling
  // filings layers. ──
  useEffect(() => {
    if (!enabled.treasury_auctions) { setStatus("treasury_auctions", "off"); return; }
    if (!mapSettled) { setStatus("treasury_auctions", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("treasury_auctions", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/treasury-auctions");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("treasury_auctions", "loading", 0, "warming up — first poll can take a minute"); return; }
        setStatus("treasury_auctions", "active", d.count);
      } catch {
        if (!stop) setStatus("treasury_auctions", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.treasury_auctions, mapSettled, setStatus]);

  // ── Treasury Daily Statement (RAW; non-geospatial — same inline-panel-
  // row + full-view pattern as treasury_auctions/tff). Server refreshes on
  // a 6h poll (published ~afternoon ET for the prior business day), so
  // this poll only refreshes the panel's line-count badge, same 300s
  // convention as the sibling filings layers. ──
  useEffect(() => {
    if (!enabled.treasury_dts) { setStatus("treasury_dts", "off"); return; }
    if (!mapSettled) { setStatus("treasury_dts", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("treasury_dts", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/dts");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("treasury_dts", "loading", 0, "warming up — first poll can take a minute"); return; }
        setStatus("treasury_dts", "active", d.count);
      } catch {
        if (!stop) setStatus("treasury_dts", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.treasury_dts, mapSettled, setStatus]);

  // ── FDA binary events (RAW; non-geospatial — same inline-panel-row +
  // full-view pattern as treasury_dts/treasury_auctions/tff). Server
  // refreshes on a 6h poll (both openFDA and Federal Register publish on
  // daily-or-slower cycles), so this poll only refreshes the panel's
  // event-count badge, same 300s convention as the sibling filings
  // layers. ──
  useEffect(() => {
    if (!enabled.fda_events) { setStatus("fda_events", "off"); return; }
    if (!mapSettled) { setStatus("fda_events", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("fda_events", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/fda-events");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("fda_events", "loading", 0, "warming up — first poll can take a minute"); return; }
        setStatus("fda_events", "active", d.count);
      } catch {
        if (!stop) setStatus("fda_events", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.fda_events, mapSettled, setStatus]);

  // ── ClinicalTrials.gov date drift (RAW; non-geospatial — same inline-
  // panel-row + full-view pattern as fda_events). Server polls daily, so
  // this poll only refreshes the panel's change-count badge (300s). ──
  useEffect(() => {
    if (!enabled.clinical_trials) { setStatus("clinical_trials", "off"); return; }
    if (!mapSettled) { setStatus("clinical_trials", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("clinical_trials", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/clinical-trials");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("clinical_trials", "loading", 0, "warming up — first poll can take a minute"); return; }
        setStatus("clinical_trials", "active", d.count);
      } catch {
        if (!stop) setStatus("clinical_trials", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.clinical_trials, mapSettled, setStatus]);

  // ── NHTSA vehicle complaints (RAW; non-geospatial — same inline-panel-
  // row + full-view pattern as fda_events/treasury_dts/treasury_auctions/
  // tff). Server refreshes on a 12h poll (bulk file updates daily), so
  // this poll only refreshes the panel's vehicle-count badge, same 300s
  // convention as the sibling filings layers. ──
  useEffect(() => {
    if (!enabled.vehicle_complaints) { setStatus("vehicle_complaints", "off"); return; }
    if (!mapSettled) { setStatus("vehicle_complaints", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("vehicle_complaints", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/vehicle-complaints");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("vehicle_complaints", "loading", 0, "warming up — first poll can take a minute"); return; }
        setStatus("vehicle_complaints", "active", d.count);
      } catch {
        if (!stop) setStatus("vehicle_complaints", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.vehicle_complaints, mapSettled, setStatus]);

  // ── FDIC bank failures (RAW; non-geospatial — same inline-panel-row +
  // full-view pattern as vehicle_complaints/fda_events above). Server
  // refreshes on a 12h poll (failures are event-driven and rare), so this
  // poll only refreshes the panel's event-count badge, same 300s
  // convention as the sibling filings layers. ──
  useEffect(() => {
    if (!enabled.bank_failures) { setStatus("bank_failures", "off"); return; }
    if (!mapSettled) { setStatus("bank_failures", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("bank_failures", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/bank-failures");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("bank_failures", "loading", 0, "warming up — first poll can take a minute"); return; }
        setStatus("bank_failures", "active", d.count);
      } catch {
        if (!stop) setStatus("bank_failures", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.bank_failures, mapSettled, setStatus]);

  // ── USAspending.gov federal contract awards (RAW; non-geospatial — same
  // inline-panel-row + full-view pattern as bank_failures/fleet_utilization
  // above). Server refreshes on a 6h poll; this poll only refreshes the
  // panel's award-count badge, same 300s convention as the sibling filings
  // layers. GATE 2's award/mcap-ratio hypothesis was REJECTED 2026-08-15 —
  // RAW display only, never surfaced as a signal (usaspendingContracts.tsx
  // carries the full honesty account). ──
  useEffect(() => {
    if (!enabled.contracts) { setStatus("contracts", "off"); return; }
    if (!mapSettled) { setStatus("contracts", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("contracts", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/contracts");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("contracts", "loading", 0, "warming up — first poll can take a minute"); return; }
        setStatus("contracts", "active", d.count);
      } catch {
        if (!stop) setStatus("contracts", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.contracts, mapSettled, setStatus]);

  // ── Wikipedia pageviews attention proxy (RAW; non-geospatial — same
  // inline-panel-row + full-view pattern as insider/earnings/shortvol).
  // BUILD ORDER 5 #3 pipeline shipped API-only 2026-07-05; this is its
  // UI follow-up (the "next lowest-effort UI gap" the build-order note
  // named). Server polls every 12h; this poll only refreshes the panel's
  // ticker-count badge, same cadence convention as the sibling layers. ──
  useEffect(() => {
    if (!enabled.attention) { setStatus("attention", "off"); return; }
    if (!mapSettled) { setStatus("attention", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("attention", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/attention");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("attention", "loading", 0, "warming up — first poll can take a minute"); return; }
        setStatus("attention", "active", d.count);
      } catch {
        if (!stop) setStatus("attention", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.attention, mapSettled, setStatus]);

  // ── CFTC Commitments of Traders, disaggregated (RAW; non-geospatial —
  // same inline-panel-row + full-view pattern as insider/earnings/shortvol/
  // attention). BUILD ORDER 5 #2 pipeline shipped API-only 2026-07-05; this
  // is its UI follow-up (the last remaining item from that build-order's
  // own UI-status note). Server polls every 12h; this poll only refreshes
  // the panel's market-count badge, same cadence convention as the
  // sibling layers. ──
  useEffect(() => {
    if (!enabled.cot) { setStatus("cot", "off"); return; }
    if (!mapSettled) { setStatus("cot", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("cot", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/cot");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("cot", "loading", 0, "warming up — first poll can take a minute"); return; }
        setStatus("cot", "active", d.count);
      } catch {
        if (!stop) setStatus("cot", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.cot, mapSettled, setStatus]);

  // ── Everything Graph (RAW join over insiders/facilities/vessels; non-
  // geospatial — same inline-panel-row + full-view pattern as insider/
  // earnings/shortvol). Server rebuilds every 15 min; this poll only reads
  // the cached counts-only summary, never a full entity dump. ──
  useEffect(() => {
    if (!enabled.graph) { setStatus("graph", "off"); return; }
    if (!mapSettled) { setStatus("graph", "loading", undefined, "queued — mounts after the map settles"); return; }
    setStatus("graph", "loading");
    let stop = false;
    const load = async () => {
      try {
        const r = await fetch("/api/data/graph");
        const d = await r.json();
        if (stop) return;
        if (d.warming_up) { setStatus("graph", "loading", 0, "first graph build in progress — retry shortly"); return; }
        setStatus("graph", "active", d.counts?.nodes, d.counts ? `${d.counts.edges.toLocaleString()} connections` : undefined);
      } catch {
        if (!stop) setStatus("graph", "error", undefined, "feed error — retrying");
      }
    };
    load();
    const iv = pollWhenVisible(load, 300_000);
    return () => { stop = true; iv(); };
  }, [enabled.graph, mapSettled, setStatus]);

  // ── panel helpers ──
  const layerIcon = (id: string) =>
    id === "imagery" ? <Satellite size={15} /> :
    id === "terrain" ? <Mountain size={15} /> :
    id === "seafloor" ? <Anchor size={15} /> :
    id === "seafloor_confidence" ? <Gauge size={15} /> :
    id === "weather" ? <CloudRain size={15} /> :
    id === "weather_temp" ? <Thermometer size={15} /> :
    id === "weather_wind" ? <Wind size={15} /> :
    id === "aircraft" ? <Plane size={15} /> :
    id === "vessels" ? <Ship size={15} /> :
    id === "sites" ? <MapPin size={15} /> :
    id === "powerplants" ? <Zap size={15} /> :
    id === "plant_operations" ? <Gauge size={15} /> :
    id === "nrc_reactor_status" ? <Zap size={15} /> :
    id === "faa_airports" ? <TowerControl size={15} /> :
    id === "flight_restrictions" ? <Ban size={15} /> :
    id === "border_waits" ? <Milestone size={15} /> :
    id === "coal_mine_features" ? <Mountain size={15} /> :
    id === "coal_terminals" ? <ArrowLeftRight size={15} /> :
    id === "iron_ore_mines" ? <Gem size={15} /> :
    id === "iron_steel_plants" ? <Factory size={15} /> :
    id === "chemicals" ? <FlaskConical size={15} /> :
    id === "lng_shipyards" ? <Anchor size={15} /> :
    id === "military_installations" ? <Shield size={15} /> :
    id === "trains" ? <TrainFront size={15} /> :
    id === "fires" ? <Flame size={15} /> :
    id === "methane_plumes" ? <Cloud size={15} /> :
    id === "nightlights" ? <Moon size={15} /> :
    id === "aerosol" ? <CloudFog size={15} /> :
    id === "vegetation" ? <Leaf size={15} /> :
    id === "soilmoisture" ? <Droplets size={15} /> :
    id === "no2" ? <Factory size={15} /> :
    id === "so2" ? <FlaskConical size={15} /> :
    id === "floods" ? <Droplet size={15} /> :
    id === "firetemp" ? <ThermometerSun size={15} /> :
    id === "biomass" ? <TreePine size={15} /> :
    id === "earthquakes" ? <Activity size={15} /> :
    id === "volcanoes" ? <Mountain size={15} /> :
    id === "buoys" ? <Waves size={15} /> :
    id === "attention" ? <Eye size={15} /> :
    id === "cot" ? <Scale size={15} /> :
    id === "insider" || id === "earnings" ? <FileText size={15} /> :
    id === "shortvol" ? <TrendingUp size={15} /> :
    id === "ats_summary" ? <Landmark size={15} /> :
    id === "midas" ? <Radar size={15} /> :
    id === "secftd" ? <TrendingDown size={15} /> :
    id === "fleet_utilization" ? <Plane size={15} /> :
    id === "grid_demand" ? <Zap size={15} /> :
    id === "grid_generation" ? <Zap size={15} /> :
    id === "occ_volume" ? <Percent size={15} /> :
    id === "tff" ? <Scale size={15} /> :
    id === "treasury_auctions" ? <Tag size={15} /> :
    id === "treasury_dts" ? <Banknote size={15} /> :
    id === "fda_events" ? <Pill size={15} /> :
    id === "clinical_trials" ? <FlaskConical size={15} /> :
    id === "vehicle_complaints" ? <Car size={15} /> :
    id === "bank_failures" ? <Building2 size={15} /> :
    id === "contracts" ? <Handshake size={15} /> :
    id === "graph" ? <Share2 size={15} /> : <LayersIcon size={15} />;

  const statusFor = (l: LayerMeta): { dot: string; text: string; note?: string } => {
    const rt = runtime[l.id];
    if (l.status === "planned") return { dot: "var(--text-tertiary)", text: "coming soon" };
    // health-aware registry override ([REPAIR 2026-07-05] audit #2): a feed
    // the server knows is down says so — never "off", never a dead toggle
    // pretending the layer is fine
    if (l.status === "down") return { dot: "var(--accent-red)", text: "feed down", note: (l as any).status_note || "source outage — auto-recovers" };
    if (l.status === "awaiting_key" || rt?.status === "awaiting_key") return { dot: "var(--accent-orange)", text: "awaiting API key" };
    if (rt?.status === "error") return { dot: "var(--accent-red)", text: rt.note || "feed error — retrying" };
    // v2.4 eternal-spinner rule: loading always carries its note (the OWM
    // "activating" retry note was being dropped here — the production defect).
    if (rt?.status === "loading") return { dot: "var(--accent-orange)", text: "loading…", note: rt.note };
    if (rt?.status === "active") {
      const c = rt.count;
      const unit = l.id === "sites" ? "sites" : l.id === "insider" ? "filings" : l.id === "earnings" ? "releases" : l.id === "shortvol" ? "symbols" : l.id === "ats_summary" ? "records" : l.id === "midas" ? "watchlist" : l.id === "secftd" ? "top fails" : l.id === "fleet_utilization" ? "owners" : l.id === "grid_demand" ? "respondents" : l.id === "grid_generation" ? "respondents" : l.id === "occ_volume" ? "underlyings" : l.id === "tff" ? "markets" : l.id === "treasury_auctions" ? "auctions" : l.id === "treasury_dts" ? "lines" : l.id === "fda_events" ? "events" : l.id === "clinical_trials" ? "changes" : l.id === "vehicle_complaints" ? "vehicles" : l.id === "bank_failures" ? "failures" : l.id === "powerplants" ? "plants" : l.id === "plant_operations" ? "facilities" : l.id === "nrc_reactor_status" ? "plants" : l.id === "trains" ? "trains" : l.id === "shadowstats" ? "gap events" : l.id === "portdwell" ? "port calls" : l.id === "fires" ? "detections" : l.id === "methane_plumes" ? "plumes" : l.id === "graph" ? "entities" : l.id === "earthquakes" ? "quakes" : l.id === "meteors" ? "blasts" : l.id === "volcanoes" ? "elevated" : l.id === "buoys" ? "stations" : l.id === "faa_airports" ? "events" : l.id === "flight_restrictions" ? "restrictions" : l.id === "border_waits" ? "crossings" : l.id === "coal_mine_features" ? "features" : l.id === "coal_terminals" ? "terminals" : l.id === "iron_ore_mines" ? "mines" : l.id === "iron_steel_plants" ? "plants" : l.id === "chemicals" ? "plants" : l.id === "lng_shipyards" ? "shipyards" : l.id === "attention" ? "tickers" : l.id === "cot" ? "markets" : l.id === "contracts" ? "awards" : l.id;
      return { dot: "var(--accent-green)", text: c != null ? `${c.toLocaleString()} ${unit}` : "active", note: rt.note };
    }
    return { dot: "var(--text-tertiary)", text: "off" };
  };

  const toggleable = (l: LayerMeta) => l.status === "live";

  // ── W6 ANALYST map commands (console charter): the pane executes the
  // server-validated commands through THIS callback so toggle_layer drives
  // the exact same `enabled` state the layer panel's switches use (no
  // parallel state) and fly_to uses the live map ref. Returns the
  // human-readable note the chat renders ("→ flew to …"). Honesty: a layer
  // this bundle can't toggle (awaiting key, planned, unwired mid-deploy)
  // says so instead of flipping a switch that paints nothing.
  const runAnalystMapCommand = useCallback((cmd: AnalystMapCommand): string => {
    if (cmd?.command === "fly_to" && Number.isFinite(cmd.lat) && Number.isFinite(cmd.lon)) {
      try {
        mapRef.current?.flyTo({
          center: [cmd.lon, cmd.lat],
          ...(cmd.zoom != null ? { zoom: cmd.zoom } : {}),
        });
      } catch { return `fly_to failed — map not ready`; }
      return `flew to ${cmd.lat!.toFixed(2)}, ${cmd.lon!.toFixed(2)}${cmd.zoom != null ? ` (z${cmd.zoom})` : ""}`;
    }
    if (cmd?.command === "toggle_layer" && typeof cmd.layer === "string" && typeof cmd.on === "boolean") {
      const id = cmd.layer, on = cmd.on;
      const meta = layers.find((l) => l.id === id);
      if (!meta) return `layer '${id}' is not in this page's registry — not toggled`;
      // same unwired guard as the panel row (open-tab skew, [REPAIR R15])
      const unwired = !(id in LAYER_GROUP) && meta.kind !== "signal" && meta.status !== "planned";
      if (!toggleable(meta) || unwired)
        return `layer '${meta.name}' can't be toggled (${unwired ? "reload to enable" : meta.status.replace("_", " ")})`;
      setEnabled((s) => ({ ...s, [id]: on }));
      return `turned ${on ? "on" : "off"} ${meta.name}`;
    }
    return "unrecognized map command — ignored";
  }, [layers]);

  // active-cost-budget advisory (BUILD ORDER 4 #2): sums the registry-native
  // costTier of every currently-active layer. The first-visit set (A1,
  // 2026-12-05: imagery+aircraft+vessels+boundaries) weighs 8 with vessels
  // live (6 while held) — under the "light" ceiling of 14, so the badge
  // stays silent by default (zero visual regression); it only surfaces once
  // a user (or a future larger registry's defaults) actually loads enough
  // heavy layers to matter.
  const activeCostWeight = layers.reduce(
    (sum, l) => sum + (enabled[l.id] && toggleable(l) ? costWeightOf(l) : 0), 0);
  const costLoad: "light" | "moderate" | "heavy" =
    activeCostWeight <= 14 ? "light" : activeCostWeight <= 26 ? "moderate" : "heavy";

  const renderLayerRow = (l: LayerMeta) => {
    const st = statusFor(l);
    const on = !!enabled[l.id] && toggleable(l);
    const descIsOpen = !!descOpen[l.id];
    // Open-tab skew guard: a live layer id this bundle has NO wiring for
    // (registry newer than the running code) must not render a
    // functional-looking toggle — pill would flip while the label stays
    // "off" and nothing paints (the 2026-07-04 production desync).
    const unwired = !(l.id in LAYER_GROUP) && l.kind !== "signal" && l.status !== "planned";
    return (
      <div key={l.id}>
        <div className={`vt-layer-row${toggleable(l) ? "" : " vt-layer-row-disabled"}`} data-vt-layer={l.id}
             data-vt-rt={runtime[l.id]?.status || "none"} data-vt-since={statusAtRef.current[l.id] || 0}>
          <span className="vt-layer-ic">{layerIcon(l.id)}</span>
          <span className="vt-layer-name">
            <button className="vt-layer-namebtn" aria-expanded={descIsOpen}
                    aria-label={`About ${l.name}`}
                    onClick={() => setDescOpen((s) => ({ ...s, [l.id]: !s[l.id] }))}>
              {l.name} <Info size={11} aria-hidden style={{ opacity: 0.55 }} />
            </button>
            <span className={`vt-kind-badge ${l.kind}`}>{l.kind === "raw" ? "RAW" : "SIGNAL"}</span>
            <span className="vt-layer-status">
              <i style={{ background: st.dot }} /> {unwired ? "reload to enable" : st.text}
            </span>
            {toggleable(l) && !unwired && l.freshness && (
              <span className={`vt-layer-freshness vt-layer-freshness-${l.freshness.health}`}
                    data-testid={`layer-freshness-${l.id}`} title={l.freshness.health_note}>
                <i /> {freshnessLabel(l.freshness)}
              </span>
            )}
            {unwired && <span className="vt-layer-covnote">site updated — reload the page to enable this new layer</span>}
            {!unwired && st.note && <span className="vt-layer-covnote">{st.note}</span>}
          </span>
          <button
            role="switch"
            aria-checked={on}
            aria-label={`Toggle ${l.name}`}
            disabled={!toggleable(l) || unwired}
            className={`vt-switch${on ? " on" : ""}`}
            onClick={() => setEnabled(s => ({ ...s, [l.id]: !s[l.id] }))}
          >
            <i />
          </button>
        </div>
        {descIsOpen && (
          <div className="vt-layer-desc" role="note">
            {l.description}
            <span className="vt-layer-desc-src">Source: {l.source}</span>
          </div>
        )}
        {l.id === "aircraft" && on && (
          <TrackedPlanesPanel onOpen={openWatchedCb} />
        )}
        {l.id === "flight_restrictions" && on && <RestrictionHistoryPanel />}
        {l.id === "aircraft" && on && (
          // GNSS integrity anomaly — a SIGNAL derived from this RAW layer's
          // own archive (gate 2 passed, gate 1 partial), same "doesn't
          // belong in a layer-toggle sidebar" pattern as methane_plumes/
          // nrc_reactor_status below.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/gnss-integrity"; setGnssIntegrityOpen(true); }}>
              Open GNSS integrity signal — Baltic GPS-jamming discrimination →
            </button>
          </div>
        )}
        {/* BODY DAY/NIGHT — the control that governs what you are actually
            looking at, surfaced where you are looking.

            HISTORY (ported from stale PR #844, 2026-08-14, orphaned by a
            main history rewrite before it could merge — re-derived against
            current datamap.tsx this session rather than git-merged). The
            2026-08-13 report was "day/night is on but the Moon has no dark
            side"; that pass answered it by naming the real switch in this
            layer's status line ("CELESTIAL › Realistic lighting"). The
            IDENTICAL report came back 2026-08-14, because A POINTER IS NOT A
            CONTROL: the user was in the layers panel reading a row named
            "Day/Night & Moon" while the switch sat in a different, collapsed
            panel. Offered a rename as the fix, the human's answer was
            explicit: "i want the feature not to rename." So the row keeps
            its name and earns it.

            On the flat map it shades the map, unchanged. With the camera at
            a body it also carries that body's terminator — bound to the
            SAME `vt-celestial-realistic` pref the CELESTIAL panel drives
            (celRealistic / setRealisticLightingPref), never a second source
            of truth, so the two surfaces cannot disagree.

            Deliberately NOT gated on the row's own switch (`on`): out at a
            body the map shade is invisible, so gating the body control
            behind it would hide the lighting switch exactly when it is the
            only one of the two that does anything. */}
        {l.id === "daynight" && spaceActive && (
          <div className="vt-field-controls" role="group" aria-label="Body day/night lighting">
            <span style={{ letterSpacing: "1.5px", fontSize: "10px", color: "var(--text-tertiary)" }}>
              BODY
            </span>
            <span className="vt-layer-covnote" style={{ flex: 1, minWidth: 0 }}>
              {celRealistic
                ? "sun-driven terminator on the Moon and planets, from the sim-clock ephemeris"
                : "even-lit inspection mode — no terminator, so night-side landing sites stay visible"}
            </span>
            <button
              role="switch"
              aria-checked={celRealistic}
              aria-label="Toggle realistic sun-driven lighting on the Moon and planets"
              data-vt-body-daynight
              title="Day/night on the BODY you are looking at. Same switch as CELESTIAL › Realistic lighting."
              className={`vt-switch${celRealistic ? " on" : ""}`}
              onClick={() => setRealisticLightingPref(!celRealistic)}
            >
              <i />
            </button>
          </div>
        )}
        {l.id === "terrain" && on && (
          <div className="vt-field-controls" role="group" aria-label="Terrain relief controls">
            {/* ONE vertical datum (user question 2026-07-20 "is it supposed
                to?"): exaggeration scales terrain AND flight-track heights
                together — otherwise a plane at 10k ft would render inside a
                mountain drawn 3× taller. Displayed numbers stay true. */}
            <label className="vt-field-slider"
                   title="Scales ALL vertical relief — terrain and flight-track heights share one datum so planes never sink into stretched mountains; displayed altitudes stay true">
              <span style={{ letterSpacing: "1.5px", fontSize: "10px", color: "var(--text-tertiary)" }}>
                EXAG
              </span>
              <input
                type="range" min={TERRAIN_EXAG_MIN} max={maxExag} step={0.1}
                value={terrainExag}
                aria-label="Terrain vertical exaggeration — scales terrain and flight-track heights together"
                data-vt-terrain-exag
                onChange={(e) => {
                  // clamp to the device ceiling (weak GPUs crashed at 3.0)
                  const v = Math.min(maxExag, Number(e.target.value));
                  setTerrainExag(v);
                  terrainExagRef.current = v; // live value for every reader
                  // rAF-COALESCED APPLY (human 2026-07-20: "when you would
                  // slide there was bugs"): a drag fires dozens of input
                  // events per second, and each one re-applied the terrain
                  // mesh AND rebuilt the whole curtain — GL thrash, visible
                  // glitching. Now the label updates per event (cheap) and
                  // the mesh/datum/curtain apply once per frame at the
                  // LATEST value.
                  if (exagRafRef.current == null) {
                    exagRafRef.current = requestAnimationFrame(() => {
                      exagRafRef.current = null;
                      const map = mapRef.current;
                      const vv = terrainExagRef.current;
                      try {
                        const t = map?.getTerrain?.();
                        if (map && t) map.setTerrain({ source: (t as any).source, exaggeration: vv } as any);
                        // altScale stays 1 (true-altitude datum) — but the
                        // clamp heights changed with the mesh, so the fleet
                        // re-datums against the new exaggeration
                        (window as any).__vtAir?.setAltScale?.(1);
                        airRebuildRef.current?.();
                      } catch {}
                    });
                  }
                  // the TRACK rebuild is the heavy half (thousands of
                  // terrain queries, cache datum-flushed each time) — a
                  // per-frame rebuild during the drag was the "very laggy"
                  // report; trail re-datums once, 250ms after the last move
                  if (exagTrailTimerRef.current != null) window.clearTimeout(exagTrailTimerRef.current);
                  exagTrailTimerRef.current = window.setTimeout(() => {
                    exagTrailTimerRef.current = null;
                    try { repaintTrail3d(); } catch {}
                  }, 250);
                }}
              />
              <span style={{ fontSize: "11.5px", fontVariantNumeric: "tabular-nums", marginLeft: "auto" }}>
                {terrainExag.toFixed(1)}×
              </span>
            </label>
            {/* design ref (human 2026-07-20): the row is JUST the compact
                EXAG slider + value — the full approved explainer lives
                behind the ⓘ (registry description), verbatim */}
          </div>
        )}
        {(l as any).field && on && (
          <div className="vt-field-controls" role="group" aria-label={`${l.name} display controls`}>
            <label className="vt-field-slider">
              <span>intensity {opacityOf(l.id)}%</span>
              <input
                type="range" min={0} max={100} step={5}
                value={opacityOf(l.id)}
                aria-label={`${l.name} opacity`}
                onChange={(e) => setFieldOpacity(l.id, Number(e.target.value))}
              />
            </label>
            {l.id === "weather_wind" && (
              <label className="vt-field-check">
                <input type="checkbox" checked={windArrows} onChange={() => setWindArrows(!windArrows)} />
                <span>arrows (direction + kt)</span>
              </label>
            )}
            {l.id === "weather_temp" && (
              <>
                <label className="vt-field-check">
                  <input type="checkbox" checked={tempLabels} onChange={() => setTempLabels(!tempLabels)} />
                  <span>value labels</span>
                </label>
                {tempLabels && (
                  // flips the SITE unit system (one setting everywhere —
                  // the subscription above keeps this state in step)
                  <button className="vt-field-unit" onClick={() => setUnits(tempUnitF ? "metric" : "imperial")}
                          aria-label="Toggle unit system (site-wide)">
                    {tempUnitF ? "°F" : "°C"}
                  </button>
                )}
              </>
            )}
            {(l.id === "weather_wind" && windArrows) || (l.id === "weather_temp" && tempLabels) ? (
              <span className="vt-field-note">
                {wxGrid?.note || "sampling grid…"}
              </span>
            ) : null}
            {l.id === "nightlights" && (
              <div className="vt-gibs-scrubber" role="group" aria-label="Night lights date">
                <button
                  aria-label="Previous day"
                  onClick={() => setNightlightsDate((d) => gibsStepDate(d, -1))}
                >
                  <ChevronLeft size={13} />
                </button>
                <span className="vt-gibs-scrubber-date">{nightlightsDate} UTC</span>
                <button
                  aria-label="Next day"
                  disabled={gibsIsLatestAvailable(nightlightsDate, Date.now())}
                  onClick={() => setNightlightsDate((d) => gibsStepDate(d, 1))}
                >
                  <ChevronRight size={13} />
                </button>
              </div>
            )}
            {l.id === "aerosol" && (
              <div className="vt-gibs-scrubber" role="group" aria-label="Aerosol optical depth date">
                <button
                  aria-label="Previous day"
                  onClick={() => setAerosolDate((d) => gibsStepDate(d, -1))}
                >
                  <ChevronLeft size={13} />
                </button>
                <span className="vt-gibs-scrubber-date">{aerosolDate} UTC</span>
                <button
                  aria-label="Next day"
                  disabled={gibsIsLatestAvailable(aerosolDate, Date.now())}
                  onClick={() => setAerosolDate((d) => gibsStepDate(d, 1))}
                >
                  <ChevronRight size={13} />
                </button>
              </div>
            )}
            {l.id === "vegetation" && (
              <div className="vt-gibs-scrubber" role="group" aria-label="Vegetation NDVI date">
                <button
                  aria-label="Previous day"
                  onClick={() => setVegetationDate((d) => gibsStepDate(d, -1))}
                >
                  <ChevronLeft size={13} />
                </button>
                <span className="vt-gibs-scrubber-date">{vegetationDate} UTC</span>
                <button
                  aria-label="Next day"
                  disabled={gibsIsLatestAvailable(vegetationDate, Date.now())}
                  onClick={() => setVegetationDate((d) => gibsStepDate(d, 1))}
                >
                  <ChevronRight size={13} />
                </button>
              </div>
            )}
            {l.id === "soilmoisture" && (
              <div className="vt-gibs-scrubber" role="group" aria-label="Soil moisture date">
                <button
                  aria-label="Previous day"
                  onClick={() => setSoilmoistureDate((d) => gibsStepDate(d, -1))}
                >
                  <ChevronLeft size={13} />
                </button>
                <span className="vt-gibs-scrubber-date">{soilmoistureDate} UTC</span>
                <button
                  aria-label="Next day"
                  disabled={gibsIsLatestAvailable(soilmoistureDate, Date.now(), SOIL_LATENCY_DAYS)}
                  onClick={() => setSoilmoistureDate((d) => gibsStepDate(d, 1))}
                >
                  <ChevronRight size={13} />
                </button>
              </div>
            )}
            {l.id === "no2" && (
              <div className="vt-gibs-scrubber" role="group" aria-label="NO2 date">
                <button
                  aria-label="Previous day"
                  onClick={() => setNo2Date((d) => gibsStepDate(d, -1))}
                >
                  <ChevronLeft size={13} />
                </button>
                <span className="vt-gibs-scrubber-date">{no2Date} UTC</span>
                <button
                  aria-label="Next day"
                  disabled={gibsIsLatestAvailable(no2Date, Date.now())}
                  onClick={() => setNo2Date((d) => gibsStepDate(d, 1))}
                >
                  <ChevronRight size={13} />
                </button>
              </div>
            )}
            {l.id === "so2" && (
              <div className="vt-gibs-scrubber" role="group" aria-label="SO2 date">
                <button
                  aria-label="Previous day"
                  onClick={() => setSo2Date((d) => gibsStepDate(d, -1))}
                >
                  <ChevronLeft size={13} />
                </button>
                <span className="vt-gibs-scrubber-date">{so2Date} UTC</span>
                <button
                  aria-label="Next day"
                  disabled={gibsIsLatestAvailable(so2Date, Date.now())}
                  onClick={() => setSo2Date((d) => gibsStepDate(d, 1))}
                >
                  <ChevronRight size={13} />
                </button>
              </div>
            )}
            {l.id === "floods" && (
              <div className="vt-gibs-scrubber" role="group" aria-label="Flood/water extent date">
                <button
                  aria-label="Previous day"
                  onClick={() => setFloodsDate((d) => gibsStepDate(d, -1))}
                >
                  <ChevronLeft size={13} />
                </button>
                <span className="vt-gibs-scrubber-date">{floodsDate} UTC</span>
                <button
                  aria-label="Next day"
                  disabled={gibsIsLatestAvailable(floodsDate, Date.now())}
                  onClick={() => setFloodsDate((d) => gibsStepDate(d, 1))}
                >
                  <ChevronRight size={13} />
                </button>
              </div>
            )}
            {l.id === "firetemp" && (
              // No day scrubber (10-min irregular cadence — always "default"/
              // freshest). Freshness comes from the real layer-time-actual
              // header, never a guess; "unknown" until the first fetch lands.
              <span className="vt-field-note">
                {firetempScanTime ? `scan: ${firetempScanTime} UTC` : "live · ~10-min cadence · scan time unknown"}
              </span>
            )}
          </div>
        )}
        {l.id === "shadowstats" && on && shadowStats && shadowStats.loiter_events > 0 && (
          <div className="vt-layer-desc" role="note">
            {Object.entries(shadowStats.loiter_by_zone as Record<string, number>)
              .filter(([, n]) => n > 0)
              .map(([zid, n]) => {
                const z = (shadowStats.zones || []).find((x: any) => x.id === zid);
                return `${z?.name || zid}: ${n} loitering`;
              }).join(" · ")}
          </div>
        )}
        {l.id === "portdwell" && on && dwellStats && (dwellStats.ports || []).length > 0 && (
          <div className="vt-layer-desc" role="note">
            {(dwellStats.ports as any[])
              .filter((p) => p.in_port_now > 0 || p.visits_completed > 0)
              .map((p) => `${String(p.name).replace(/^Port of /, "")}: ${p.in_port_now} in port` +
                          (p.dwell_median_h != null ? ` · med ${p.dwell_median_h}h` : ""))
              .join(" · ") || "no port calls in window yet (archive accumulating)"}
          </div>
        )}
        {l.id === "portdwell" && on && (
          // Same pattern as nrc_reactor_status/plant_operations above: a
          // ranked per-port dwell table doesn't belong in a layer-toggle
          // sidebar — this complements the map layer's markers, not a
          // replacement for them.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/port-dwell"; setPortDwellOpen(true); }}>
              Open port dwell view — ranked table, anomaly flags →
            </button>
          </div>
        )}
        {l.id === "insider" && on && (
          // v2.3: the filings FEED does not belong inside a layer-toggle
          // sidebar — it lives in the full view; the panel keeps one button.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/filings"; setFilingsOpen(true); }}>
              Open filings view — history, filters, SEC links →
            </button>
          </div>
        )}
        {l.id === "earnings" && on && (
          // Same pattern as insider: a scrolling text feed doesn't belong in
          // a layer-toggle sidebar — the panel keeps one button to the view.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/earnings"; setEarningsOpen(true); }}>
              Open earnings language view — full releases, SEC links →
            </button>
          </div>
        )}
        {l.id === "shortvol" && on && (
          // Same pattern as insider/earnings: a per-symbol ratio table +
          // search doesn't belong in a layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/short-volume"; setShortvolOpen(true); }}>
              Open short-volume view — ticker lookup, top movers →
            </button>
          </div>
        )}
        {l.id === "ats_summary" && on && (
          // Same pattern as insider/earnings/shortvol: per-symbol/per-venue
          // leaderboard tables don't belong in a layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/ats-summary"; setAtsSummaryOpen(true); }}>
              Open ATS/OTC venue view — weekly, monthly, block ranks →
            </button>
          </div>
        )}
        {l.id === "midas" && on && (
          // Same pattern as insider/earnings/shortvol/ats_summary: a
          // per-ticker ranked metrics table doesn't belong in a
          // layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/midas"; setMidasOpen(true); }}>
              Open market microstructure view — small-cap watchlist →
            </button>
          </div>
        )}
        {l.id === "secftd" && on && (
          // Same pattern as insider/earnings/shortvol/ats_summary/midas: a
          // per-ticker fail-balance leaderboard doesn't belong in a
          // layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/ftd"; setSecFtdOpen(true); }}>
              Open fails-to-deliver view — top fail balances →
            </button>
          </div>
        )}
        {l.id === "fleet_utilization" && on && (
          // Same pattern as insider/earnings/shortvol/ats_summary/midas/
          // secftd: a per-owner utilization leaderboard doesn't belong in a
          // layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/fleet-utilization"; setFleetUtilOpen(true); }}>
              Open fleet utilization view — ranked by airborne hours →
            </button>
          </div>
        )}
        {l.id === "grid_demand" && on && (
          // Same pattern as fleet_utilization/ats_summary/midas/secftd: a
          // per-balancing-authority demand table doesn't belong in a
          // layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/grid-demand"; setGridDemandOpen(true); }}>
              Open grid demand view — by balancing authority →
            </button>
          </div>
        )}
        {l.id === "grid_generation" && on && (
          // Same pattern as grid_demand/fleet_utilization/ats_summary: a
          // per-balancing-authority generation-by-fuel-type table doesn't
          // belong in a layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/grid-generation"; setGridGenerationOpen(true); }}>
              Open grid generation view — by fuel type →
            </button>
          </div>
        )}
        {l.id === "occ_volume" && on && (
          // Same pattern as grid_demand/fleet_utilization/secftd: a
          // per-underlying cleared-volume table doesn't belong in a
          // layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/occ-volume"; setOccVolumeOpen(true); }}>
              Open options cleared volume view — top underlyings →
            </button>
          </div>
        )}
        {l.id === "tff" && on && (
          // Same pattern as cot/secftd: a per-market positioning table
          // doesn't belong in a layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/tff"; setTffOpen(true); }}>
              Open financial futures positioning view — ranked panel →
            </button>
          </div>
        )}
        {l.id === "treasury_auctions" && on && (
          // Same pattern as tff/secftd: a chronological auction-results
          // table doesn't belong in a layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/treasury-auctions"; setTreasuryAuctionsOpen(true); }}>
              Open Treasury auctions view — bid-to-cover, bidder shares →
            </button>
          </div>
        )}
        {l.id === "treasury_dts" && on && (
          // Same pattern as treasury_auctions/tff: a daily deposit/
          // withdrawal line-item table doesn't belong in a layer-toggle
          // sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/treasury-dts"; setTreasuryDtsOpen(true); }}>
              Open Treasury Daily Statement view — deposits &amp; withdrawals →
            </button>
          </div>
        )}
        {l.id === "fda_events" && on && (
          // Same pattern as treasury_dts/treasury_auctions/tff: an
          // approvals + advisory-committee event listing doesn't belong
          // in a layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/fda-events"; setFdaEventsOpen(true); }}>
              Open FDA binary events view — approvals &amp; advisory-committee meetings →
            </button>
          </div>
        )}
        {l.id === "clinical_trials" && on && (
          // Same pattern as fda_events: a change listing doesn't belong in
          // a layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/clinical-trials"; setClinicalTrialsOpen(true); }}>
              Open clinical-trial date drift view — primary completion date changes →
            </button>
          </div>
        )}
        {l.id === "vehicle_complaints" && on && (
          // Same pattern as fda_events/treasury_dts/treasury_auctions/tff:
          // a per-vehicle complaint count table doesn't belong in a
          // layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/vehicle-complaints"; setVehicleComplaintsOpen(true); }}>
              Open vehicle complaints view — per-ticker complaint counts →
            </button>
          </div>
        )}
        {l.id === "bank_failures" && on && (
          // Same pattern as vehicle_complaints/fda_events/treasury_dts/
          // treasury_auctions/tff: a bank-failure event listing doesn't
          // belong in a layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/bank-failures"; setBankFailuresOpen(true); }}>
              Open bank failures view — FDIC failure &amp; assistance events →
            </button>
          </div>
        )}
        {l.id === "contracts" && on && (
          // Same pattern as bank_failures/fleet_utilization/tff: a ranked
          // contract-award listing doesn't belong in a layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/contracts"; setContractsOpen(true); }}>
              Open contract awards view — ranked by amount →
            </button>
          </div>
        )}
        {l.id === "attention" && on && (
          // Same pattern as insider/earnings/shortvol: a ticker search +
          // trend table doesn't belong in a layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/attention"; setAttentionOpen(true); }}>
              Open attention view — ticker lookup, ranked panel →
            </button>
          </div>
        )}
        {l.id === "attention" && on && (
          // Attention spike -> forward volume SIGNAL derived from this RAW
          // layer's own archive (gate 2 passed for the volume channel, see
          // datacore/signal_ladder.json) — same "doesn't belong in a
          // layer-toggle sidebar" pattern as the GNSS integrity signal
          // under the aircraft layer above.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/wiki-attention-signal"; setWikiAttentionSignalOpen(true); }}>
              Open attention→volume signal — gate 2 validated, live board →
            </button>
          </div>
        )}
        {l.id === "cot" && on && (
          // Same pattern as insider/earnings/shortvol/attention: a market
          // search + weekly positioning table doesn't belong in a
          // layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/cot"; setCotOpen(true); }}>
              Open COT view — market search, ranked panel →
            </button>
          </div>
        )}
        {l.id === "graph" && on && (
          // Same pattern as insider/earnings/shortvol: an entity-search +
          // connections view doesn't belong in a layer-toggle sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/graph"; setGraphOpen(true); }}>
              Open Everything Graph — entity search, connections →
            </button>
          </div>
        )}
        {l.id === "nrc_reactor_status" && on && (
          // Same pattern as methane_plumes below: a sortable per-plant
          // status table doesn't belong in a layer-toggle sidebar — this
          // complements the map layer's markers, it doesn't replace them.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/nrc-reactor-status"; setNrcStatusOpen(true); }}>
              Open reactor status — sortable table, worst status first →
            </button>
          </div>
        )}
        {l.id === "plant_operations" && on && (
          // Same pattern as nrc_reactor_status above: a ranked per-facility
          // utilization table doesn't belong in a layer-toggle sidebar —
          // this complements the map layer's markers, not a replacement.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/plant-operations"; setPlantOpsOpen(true); }}>
              Open plant utilization — ranked table, EPA CAMD ground truth →
            </button>
          </div>
        )}
        {l.id === "methane_plumes" && on && (
          // Same pattern as insider/earnings/shortvol/attention/cot/graph:
          // a per-asset ranked stat table doesn't belong in a layer-toggle
          // sidebar.
          <div style={{ padding: "0 14px" }}>
            <button className="vt-filings-openfull"
                    onClick={() => { window.location.hash = "#/data/methane-hotspots"; setMethaneHotspotsOpen(true); }}>
              Open methane hotspots — repeat detections by asset →
            </button>
          </div>
        )}
      </div>
    );
  };

  // shared by every named PANEL_GROUPS entry AND the unknown-group catch-all
  // below — GROUP_ROW_CAP progressive disclosure lives here once, not
  // duplicated per call site.
  // ── ALL POWER GRIDS master switch (human request 2026-07-31): one motion
  // shows everything mapped so far — the continental OSM masters (US,
  // Canada, South America, Europe, Asia; lib/gridMaster.ts's GRID_MASTER_IDS
  // holds the state rules: derived position, masters-only ON, whole-family
  // OFF). Rendered pinned above the first per-region grid group, where a
  // user hunting "power grid" is already looking. Coverage note stays
  // honest about what is NOT mapped yet. ──
  const renderAllGridsRow = () => {
    const on = allGridsOn(enabled);
    return (
      <div key="powergrid-all" className="vt-layer-group">
        <div className="vt-layer-row" data-vt-layer="powergrid_all">
          <span className="vt-layer-ic">{layerIcon("powergrid")}</span>
          <span className="vt-layer-name">
            <button className="vt-layer-namebtn" aria-expanded={!!descOpen["powergrid_all"]}
                    aria-label="About All power grids"
                    onClick={() => setDescOpen((s) => ({ ...s, powergrid_all: !s.powergrid_all }))}>
              All power grids <Info size={11} aria-hidden style={{ opacity: 0.55 }} />
            </button>
            <span className="vt-kind-badge raw">RAW</span>
            <span className="vt-layer-status">
              <i style={{ background: on ? "var(--accent-green)" : "var(--text-tertiary)" }} />
              {on ? "US · Canada · S. America · Europe · Asia" : "off"}
            </span>
          </span>
          <button
            role="switch"
            aria-checked={on}
            aria-label="Toggle all power grids"
            className={`vt-switch${on ? " on" : ""}`}
            onClick={() => setEnabled((s) => setAllGrids(s, !allGridsOn(s)))}
          >
            <i />
          </button>
        </div>
        {!!descOpen["powergrid_all"] && (
          <div className="vt-layer-desc" role="note">
            Every grid mapped so far in one switch: the US (all 50 states + DC),
            Canada (13 provinces/territories), South America (13 countries),
            Europe (48 countries/territories) and Asia (37 countries/regions +
            Russia) continental masters together.
            Not yet mapped: Africa, Oceania — coming in later waves.
            Off clears the whole power-grid family, including any per-state or
            per-country picks. HIFLD (US authoritative transmission) stays a
            separate toggle under Facilities — it overlays the same US lines.
            <span className="vt-layer-desc-src">Source: OpenStreetMap power features (© OpenStreetMap contributors, ODbL) — vector tiles by scripts/build_power_tiles.sh</span>
          </div>
        )}
      </div>
    );
  };

  // ── ALL STATES (human request 2026-11-19: "I want the option to have all
  // power grids for states, but the way you have all the drop-downs"): the
  // first row INSIDE the "Power grid — US (by state)" drop-down, above the
  // 51 state rows and outside GROUP_ROW_CAP, so one press replaces 51.
  // lib/gridMaster.ts holds the rule: the three positions are derived from
  // the per-state `enabled` values (never parallel state), "some" completes
  // to all, and off touches the state layers only.
  // A tri-state control is a CHECKBOX to assistive tech (role="switch" has
  // no "mixed"); it keeps the panel's switch look, a mid-track dash for some.
  // HONESTY: this is not the US master. The master is one overview tile
  // set; this is 51 separate state tile sets, more detail and more load.
  // The row says so in words and the description gives the cheap option.
  const renderAllStatesRow = (members: LayerMeta[]) => {
    const ids = members
      .filter((l) => isUsStateGridId(l.id) && toggleable(l) && l.id in LAYER_GROUP)
      .map((l) => l.id);
    if (ids.length === 0) return null;
    const st = gridGroupState(enabled, ids);
    const n = countGridGroupOn(enabled, ids);
    const descKey = "powergrid_states_all";
    return (
      <div key="powergrid-states-all" data-vt-all-states={st}>
        <div className="vt-layer-row" data-vt-control="powergrid_states_all">
          <span className="vt-layer-ic">{layerIcon("powergrid")}</span>
          <span className="vt-layer-name">
            <button className="vt-layer-namebtn" aria-expanded={!!descOpen[descKey]}
                    aria-label="About All states"
                    onClick={() => setDescOpen((s) => ({ ...s, [descKey]: !s[descKey] }))}>
              All states <Info size={11} aria-hidden style={{ opacity: 0.55 }} />
            </button>
            <span className="vt-kind-badge raw">RAW</span>
            <span className="vt-layer-status">
              <i style={{ background: st === "all" ? "var(--accent-green)" : st === "some" ? "var(--accent)" : "var(--text-tertiary)" }} />
              {st === "all" ? `all ${ids.length} on` : st === "some" ? `${n} of ${ids.length} on` : "off"}
            </span>
            {st === "all" && (
              <span className="vt-layer-covnote">
                {ids.length} state tile sets at state detail — the heavy option; the one-source US master is under Facilities
              </span>
            )}
          </span>
          <button
            role="checkbox"
            aria-checked={st === "all" ? true : st === "some" ? "mixed" : false}
            aria-label="Toggle all state power grids"
            className={`vt-switch${st === "all" ? " on" : st === "some" ? " mixed" : ""}`}
            onClick={() => setEnabled((s) => toggleGridGroup(s, ids))}
          >
            <i />
          </button>
        </div>
        {!!descOpen[descKey] && (
          <div className="vt-layer-desc" role="note">
            Every US state grid in one switch: all 50 states + DC, each drawn
            from its own state tile set ({ids.length} sources), with the
            detail the single-state rows show. This is the heavy option:
            with the whole country in view it is more than ten times the
            drawing work of the master (measured 2026-11-19). For a light
            national picture use "US Power Grid (all states)" under
            Facilities: one overview tile set for the whole country, which
            thins the densest lines that the state tiles keep. The two are
            not the same picture.
            With some states on, the switch shows a dash and a press turns
            the rest on; the next press turns the states off. Off here leaves
            the masters, HIFLD and other regions as they are.
            <span className="vt-layer-desc-src">Source: OpenStreetMap power features (© OpenStreetMap contributors, ODbL) — vector tiles by scripts/build_power_tiles.sh</span>
          </div>
        )}
      </div>
    );
  };

  // `lead`: an optional control row pinned above the member rows (inside the
  // drop-down, shown only when it is open, never counted against
  // GROUP_ROW_CAP). The header, the count and the collapse rule are the same
  // for every group.
  const renderPanelGroup = (id: string, label: string, members: LayerMeta[], lead?: React.ReactNode) => {
    if (members.length === 0) return null;
    const onCount = members.filter((l) => !!enabled[l.id] && toggleable(l)).length;
    // groups outside PANEL_GROUPS (the "_more" catch-all) have no entry in
    // groupCollapsed's initial state — default those to collapsed, same
    // rule OPEN_GROUPS_BY_DEFAULT already applies to every named group.
    const isCollapsed = groupCollapsed[id] !== undefined ? groupCollapsed[id] : !OPEN_GROUPS_BY_DEFAULT.has(id);
    const showAll = members.length <= GROUP_ROW_CAP || !!groupShowAll[id];
    const shown = showAll ? members : members.slice(0, GROUP_ROW_CAP);
    return (
      <div key={id} className="vt-layer-group">
        <button className="vt-layer-group-head" aria-expanded={!isCollapsed}
                onClick={() => setGroupCollapsed((s) => ({ ...s, [id]: !s[id] }))}>
          <span className={`vt-layer-group-chev${isCollapsed ? " closed" : ""}`}>▾</span>
          <span>{label}</span>
          <span className="vt-layer-group-count">{onCount}/{members.length} on</span>
        </button>
        {!isCollapsed && (
          <>
            {lead}
            {shown.map((l) => renderLayerRow(l))}
            {!showAll && (
              <button className="vt-layer-showmore"
                      onClick={() => setGroupShowAll((s) => ({ ...s, [id]: true }))}>
                + {members.length - GROUP_ROW_CAP} more — show all
              </button>
            )}
          </>
        )}
      </div>
    );
  };

  return (
    <div
      className={`vt-map-page${detail?.kind === "aircraft" && flightProfile && !spaceActive ? " vt-profile-open" : ""}`}
      data-vt-map
      data-vt-panel-open={panelOpen ? "true" : "false"}
      data-vt-analyst-open={analystOpen ? "true" : "false"}
      data-vt-timescrub-open={timescrubOpen ? "true" : "false"}>
      {filingsOpen && (
        <FilingsView onBack={() => { window.location.hash = "#/data"; setFilingsOpen(false); }} />
      )}
      {earningsOpen && (
        <EarningsView onBack={() => { window.location.hash = "#/data"; setEarningsOpen(false); }} />
      )}
      {shortvolOpen && (
        <ShortVolView onBack={() => { window.location.hash = "#/data"; setShortvolOpen(false); }} />
      )}
      {atsSummaryOpen && (
        <AtsSummaryView onBack={() => { window.location.hash = "#/data"; setAtsSummaryOpen(false); }} />
      )}
      {shortInterestOpen && (
        <FinraShortInterestView onBack={() => { window.location.hash = "#/data"; setShortInterestOpen(false); }} />
      )}
      {unComtradeOpen && (
        <UnComtradeView onBack={() => { window.location.hash = "#/data"; setUnComtradeOpen(false); }} />
      )}
      {midasOpen && (
        <MidasView onBack={() => { window.location.hash = "#/data"; setMidasOpen(false); }} />
      )}
      {gnssIntegrityOpen && (
        <GnssIntegritySignalView onBack={() => { window.location.hash = "#/data"; setGnssIntegrityOpen(false); }} />
      )}
      {euPowerOpen && (
        <EuPowerView onBack={() => { window.location.hash = "#/data"; setEuPowerOpen(false); }} />
      )}
      {secFtdOpen && (
        <SecFtdView onBack={() => { window.location.hash = "#/data"; setSecFtdOpen(false); }} />
      )}
      {fleetUtilOpen && (
        <FleetUtilizationView onBack={() => { window.location.hash = "#/data"; setFleetUtilOpen(false); }} />
      )}
      {gridDemandOpen && (
        <GridDemandView onBack={() => { window.location.hash = "#/data"; setGridDemandOpen(false); }} />
      )}
      {gridGenerationOpen && (
        <GridGenerationView onBack={() => { window.location.hash = "#/data"; setGridGenerationOpen(false); }} />
      )}
      {occVolumeOpen && (
        <OccVolumeView onBack={() => { window.location.hash = "#/data"; setOccVolumeOpen(false); }} />
      )}
      {tffOpen && (
        <TffView onBack={() => { window.location.hash = "#/data"; setTffOpen(false); }} />
      )}
      {treasuryAuctionsOpen && (
        <TreasuryAuctionsView onBack={() => { window.location.hash = "#/data"; setTreasuryAuctionsOpen(false); }} />
      )}
      {treasuryDtsOpen && (
        <TreasuryDtsView onBack={() => { window.location.hash = "#/data"; setTreasuryDtsOpen(false); }} />
      )}
      {fdaEventsOpen && (
        <FdaEventsView onBack={() => { window.location.hash = "#/data"; setFdaEventsOpen(false); }} />
      )}
      {clinicalTrialsOpen && (
        <ClinicalTrialsView onBack={() => { window.location.hash = "#/data"; setClinicalTrialsOpen(false); }} />
      )}
      {vehicleComplaintsOpen && (
        <VehicleComplaintsView onBack={() => { window.location.hash = "#/data"; setVehicleComplaintsOpen(false); }} />
      )}
      {bankFailuresOpen && (
        <BankFailuresView onBack={() => { window.location.hash = "#/data"; setBankFailuresOpen(false); }} />
      )}
      {contractsOpen && (
        <UsaspendingContractsView onBack={() => { window.location.hash = "#/data"; setContractsOpen(false); }} />
      )}
      {attentionOpen && (
        <AttentionView onBack={() => { window.location.hash = "#/data"; setAttentionOpen(false); }} />
      )}
      {wikiAttentionSignalOpen && (
        <WikiAttentionSignalView onBack={() => { window.location.hash = "#/data"; setWikiAttentionSignalOpen(false); }} />
      )}
      {cotOpen && (
        <CotView onBack={() => { window.location.hash = "#/data"; setCotOpen(false); }} />
      )}
      {graphOpen && (
        <GraphView onBack={() => { window.location.hash = "#/data"; setGraphOpen(false); }} />
      )}
      {streamsOpen && (
        <StreamsView onBack={() => { window.location.hash = "#/data"; setStreamsOpen(false); }} />
      )}
      {qualityOpen && (
        <QualityDashboardView onBack={() => { window.location.hash = "#/data"; setQualityOpen(false); }} />
      )}
      {signalsOpen && (
        <SignalLadderView onBack={() => { window.location.hash = "#/data"; setSignalsOpen(false); }} />
      )}
      {validatedSignalsOpen && (
        <ValidatedSignalsView onBack={() => { window.location.hash = "#/data"; setValidatedSignalsOpen(false); }} />
      )}
      {pipelineHealthOpen && (
        <PipelineHealthDashboardView onBack={() => { window.location.hash = "#/data"; setPipelineHealthOpen(false); }} />
      )}
      {gridStressOpen && (
        <GridStressView onBack={() => { window.location.hash = "#/data"; setGridStressOpen(false); }} />
      )}
      {cropCondOpen && (
        <CropConditionsView onBack={() => { window.location.hash = "#/data"; setCropCondOpen(false); }} />
      )}
      {droughtOpen && (
        <DroughtMonitorView onBack={() => { window.location.hash = "#/data"; setDroughtOpen(false); }} />
      )}
      {firesFacilitiesOpen && (
        <FiresNearFacilitiesView onBack={() => { window.location.hash = "#/data"; setFiresFacilitiesOpen(false); }} />
      )}
      {airQualityOpen && (
        <AirQualityView onBack={() => { window.location.hash = "#/data"; setAirQualityOpen(false); }} />
      )}
      {portImportsOpen && (
        <PortImportsView onBack={() => { window.location.hash = "#/data"; setPortImportsOpen(false); }} />
      )}
      {plantsAlertsOpen && (
        <PlantsUnderAlertsView onBack={() => { window.location.hash = "#/data"; setPlantsAlertsOpen(false); }} />
      )}
      {railTrafficOpen && (
        <RailTrafficView onBack={() => { window.location.hash = "#/data"; setRailTrafficOpen(false); }} />
      )}
      {facilityEventsOpen && (
        <FacilityEventsView onBack={() => { window.location.hash = "#/data"; setFacilityEventsOpen(false); }} />
      )}
      {appStoreOpen && (
        <AppStoreRankingsView onBack={() => { window.location.hash = "#/data"; setAppStoreOpen(false); }} />
      )}
      {githubActivityOpen && (
        <GithubOrgActivityView onBack={() => { window.location.hash = "#/data"; setGithubActivityOpen(false); }} />
      )}
      {vixTermOpen && (
        <VixTermStructureView onBack={() => { window.location.hash = "#/data"; setVixTermOpen(false); }} />
      )}
      {jodiOilOpen && (
        <JodiOilStocksView onBack={() => { window.location.hash = "#/data"; setJodiOilOpen(false); }} />
      )}
      {dtccSwapsOpen && (
        <DtccSwapsView onBack={() => { window.location.hash = "#/data"; setDtccSwapsOpen(false); }} />
      )}
      {xbrlFundamentalsOpen && (
        <XbrlFundamentalsView onBack={() => { window.location.hash = "#/data"; setXbrlFundamentalsOpen(false); }} />
      )}
      {fmcsaOosOpen && (
        <FmcsaOosView onBack={() => { window.location.hash = "#/data"; setFmcsaOosOpen(false); }} />
      )}
      {euMacroOpen && (
        <EuMacroView onBack={() => { window.location.hash = "#/data"; setEuMacroOpen(false); }} />
      )}
      {filings13fOpen && (
        <Institutional13FView onBack={() => { window.location.hash = "#/data"; setFilings13fOpen(false); }} />
      )}
      {fredMacroOpen && (
        <FredMacroView onBack={() => { window.location.hash = "#/data"; setFredMacroOpen(false); }} />
      )}
      {nrcStatusOpen && (
        <NrcReactorStatusView onBack={() => { window.location.hash = "#/data"; setNrcStatusOpen(false); }} />
      )}
      {plantOpsOpen && (
        <PlantOperationsView onBack={() => { window.location.hash = "#/data"; setPlantOpsOpen(false); }} />
      )}
      {methaneHotspotsOpen && (
        <MethaneHotspotsView onBack={() => { window.location.hash = "#/data"; setMethaneHotspotsOpen(false); }} />
      )}
      {portDwellOpen && (
        <PortDwellView onBack={() => { window.location.hash = "#/data"; setPortDwellOpen(false); }} />
      )}

      {/* EARTH TWIN E1 remainder: persistent LIVE/HISTORICAL badge, outside
          the Time Machine panel — see the historicalAtMs effect above.
          "Back to live" mirrors the panel's own close behavior (its unmount
          cleanup already resets the axis) so there is one path that resets
          both the panel's replay state and the axis, never two that could
          drift apart; the direct setTimeAxis call is a defensive fallback
          for the (currently unreachable) case of historical mode without
          the panel open. */}
      {historicalAtMs !== null && (
        <div className="vt-time-axis-badge" data-testid="time-axis-badge" role="status">
          <Clock size={13} />
          <span>HISTORICAL — {formatAxisInstant(historicalAtMs)}</span>
          <button
            className="vt-time-axis-badge-live"
            onClick={() => {
              if (timescrubOpen) setTimescrubOpen(false);
              else setTimeAxis({ mode: "live" });
            }}
          >
            Back to live
          </button>
        </div>
      )}
      {/* Celestial v2 B3: ALWAYS-VISIBLE honest offset chip whenever the
          simulation clock diverges from real time (directive §3 + PREMIUM
          EXPERIENCE STANDARD: simulated ≠ live is never silent). Same amber
          honesty language as the HISTORICAL badge; stacks under it when
          both are up. ⟲ now snaps everything back to live. */}
      {!simIsReal && (
        <div
          className={`vt-time-axis-badge vt-sim-clock-chip${historicalAtMs !== null ? " vt-sim-clock-chip-stacked" : ""}`}
          data-testid="sim-clock-chip"
          role="status"
        >
          <Clock size={13} />
          <span>
            SIM {fmtSimOffset(simOffsetMs(simSt, Date.now()))} · {simRateLabel(simSt.rate)} — not live
          </span>
          <button className="vt-time-axis-badge-live" onClick={() => resetSimClock()}>
            ⟲ now
          </button>
        </div>
      )}

      {/* EARTH TWIN E3 follow-up: 3D aircraft hover tooltip (altitude on
          hover). Always mounted (so the ref is live before the aircraft
          effect ever fires) but hidden by default; the aircraft effect
          below writes text/position/display directly, never via setState —
          pointer-events:none keeps it from stealing map interaction. */}
      <div ref={airHoverTipRef} className="vt-air-hover-tip" style={{ display: "none" }} />

      {/* COMBINED BOTTOM STATUS BAR (human 2026-07-22): our own scale bar +
          zoom + the imagery capture date, fused into ONE compact element at
          the bottom-left — replaces MapLibre's ScaleControl and the old
          floating date chip. Hidden while the space frame owns the viewport
          (a ground-scale readout is meaningless on a shrinking globe). */}
      {!spaceActive && (() => {
        void unitsTick; // re-render on unit-system change
        return (
          <div className="vt-map-statusbar" data-testid="imagery-date" role="status"
               title="Map scale · zoom level · date of the base imagery at the view centre">
            <MapScaleReadout map={mapReady ? mapRef.current : null} />
            {enabled.imagery && mapPreset !== "minimal" && (() => {
              // A4: the date of the imagery actually drawn (Law V)
              const daily = mapPreset === "daily", night = mapPreset === "night";
              const label = daily ? dailyImageryLabel(dailyImageryDate) : night ? "night lights 2016" : imageryDate.label;
              const known = daily || night || imageryDate.known;
              const title = daily
                ? `NASA GIBS VIIRS (NOAA-20) true color for ${dailyImageryDate}: one global image per day at 250 m, clouds included. Follows the Time Machine's date; yesterday when live.`
                : night ? "NASA VIIRS Black Marble, the 2016 annual composite of Earth at night."
                : (imageryCaptureTitle || "Esri World Imagery capture date at the view centre (varies within a view and by zoom)");
              return (
                <>
                  <span className="vt-statusbar-sep">·</span>
                  <span className={`vt-statusbar-date${known ? "" : " vt-statusbar-date-unknown"}`}
                        data-vt-imagery-base={mapPreset} title={title}>
                    {label}
                  </span>
                </>
              );
            })()}
          </div>
        );
      })()}

      {/* v2.3 fullscreen: hide the site nav for a full-viewport map */}
      <button className="vt-map-fs-btn" data-vt-fullscreen data-vt-rail-btn="fullscreen"
              aria-label={fullscreen ? "Exit fullscreen map" : "Fullscreen map"}
              aria-pressed={fullscreen}
              onClick={() => setFullscreen((v) => !v)}>
        {fullscreen ? <Minimize2 size={18} /> : <Maximize2 size={18} />}
      </button>
      {/* W1 globe/flat projection toggle — same control family as the
          fullscreen button above it (icon shows the action it performs,
          matching the fullscreen convention). Disabled-with-reason when
          the runtime can't do globe; the map stays flat, never broken. */}
      {(() => {
        const globeActive = globeOn && globeSupport !== "unavailable";
        return (
          <button className="vt-map-globe-btn" data-vt-globe data-vt-rail-btn="globe"
                  aria-label={globeActive ? "Switch to flat map projection" : "Switch to 3D globe projection"}
                  aria-pressed={globeActive}
                  disabled={globeSupport === "unavailable"}
                  title={globeSupport === "unavailable"
                    ? "3D globe unavailable on this device (the map runtime lacks globe projection support) — flat map shown"
                    : globeActive ? "Switch to flat map" : "Switch to 3D globe"}
                  onClick={() => setGlobeOn((v) => !v)}>
            {globeActive ? <FlatMapIcon size={18} /> : <GlobeIcon size={18} />}
          </button>
        );
      })()}
      {/* W6 ANALYST toggle — third button in the top-left control column
          (same 44px family as fullscreen/globe above it). The pane itself
          is a lazy chunk: closed = zero analyst code loaded, ever. */}
      <button className="vt-map-analyst-btn" data-vt-analyst data-vt-rail-btn="analyst"
              aria-label={analystOpen ? "Close analyst" : "Open analyst"}
              aria-pressed={analystOpen}
              title="Analyst — ask questions answered strictly from the platform's own data"
              onClick={() => setAnalystOpen((v) => !v)}>
        <MessageSquareText size={18} />
      </button>
      {analystOpen && (
        <Suspense fallback={
          <div className="vt-analyst-panel vt-analyst-panel-boot" data-vt-analyst-panel
               role="dialog" aria-label="Analyst loading">
            <div className="vt-map-skeleton-shimmer" />
            <span>Loading analyst…</span>
          </div>
        }>
          <AnalystPane onClose={() => setAnalystOpen(false)} onMapCommand={runAnalystMapCommand} />
        </Suspense>
      )}
      {/* W3 TIME SCRUBBER toggle — fourth button in the top-left control
          column. Lazy chunk: closed = zero time-scrubber code loaded, ever. */}
      <button className="vt-map-timescrub-btn" data-vt-timescrub data-vt-rail-btn="timescrub"
              aria-label={timescrubOpen ? "Close time machine" : "Open time machine"}
              aria-pressed={timescrubOpen}
              title="Time Machine — scrub our own recorded archives across the past week"
              onClick={() => setTimescrubOpen((v) => !v)}>
        <Clock size={18} />
      </button>
      {timescrubOpen && (
        <Suspense fallback={
          <div className="vt-timescrub-panel vt-timescrub-panel-boot" data-vt-timescrub-panel
               role="dialog" aria-label="Time machine loading">
            <div className="vt-map-skeleton-shimmer" />
            <span>Loading time machine…</span>
          </div>
        }>
          <TimeScrubber map={mapRef.current} onClose={() => setTimescrubOpen(false)} />
        </Suspense>
      )}
      {/* Nuclear-tests time machine bar — appears with the layer; the "Lucy"
          scrub. Range input drives a GPU filter, so dragging is smooth. */}
      {(enabled.nucleartests || enabled.quakehistory) && (
        <div className="vt-nuke-timebar" role="group" aria-label="Nuclear test year scrubber">
          <button className="vt-preset-pill" aria-label={histPlay ? "Pause" : "Play"}
                  onClick={() => setHistPlay((v) => !v)}>
            {histPlay ? "❚❚" : "▶"}
          </button>
          <input
            type="range" min={HIST_MIN_YEAR} max={HIST_MAX_YEAR} step={1} value={histYear}
            aria-label="Test year"
            onChange={(e) => { setHistPlay(false); setHistYear(Number(e.target.value)); }}
          />
          <span className="vt-nuke-year">{histYear}</span>
        </div>
      )}
      {/* Style presets (worldview-globe G1) — real-first geographic looks.
          RELOCATED + POPOUT (human 2026-07-21: "natural night terrain
          minimal need to be moved somewhere else, maybe the left-hand top
          corner and when you click on it it pops out to the right … when
          your mouse is not over it it goes away"): a 44px ICON button in
          the top-left column (human 2026-07-22: "should look the same as
          those other icons and not be placed behind them"); hover/click
          opens the pills to the RIGHT; mouse-leave (or picking a base
          style) closes. "Terrain" preset dropped 2026-07-22 — it only
          duplicated Natural + the Layers-tab 3D-relief toggle.
          RAIL MENU (owner 2026-11-19: "when you click on the mountain, it
          covers the other icon and moves down. Why does it move? It's
          where I have my mouse"): the menu is a RailMenu flyout — out of
          flow, so the button's slot never moves and no rail button is
          covered; a second click, Escape or an outside press closes it.
          Hidden while the space frame owns the viewport (unchanged). */}
      {!spaceActive && (
      <RailMenu
        id="style"
        open={presetOpen}
        onOpenChange={setPresetOpen}
        className="vt-preset-switch" openClassName="vt-preset-open"
        groupLabel="Map style preset"
        buttonClassName="vt-preset-chip"
        buttonLabel={`Map style: ${mapPreset}. Change base style`}
        buttonTitle="Base map style"
        icon={<Mountain size={18} aria-hidden />}
        menuClassName="vt-preset-pop"
      >
          <div className="vt-preset-pills">
            {([
              ["natural", "Natural"],
              ["daily", "Daily"],
              ["night", "Night"],
              ["minimal", "Minimal"],
            ] as const).map(([id, label]) => (
              <button
                key={id}
                className={`vt-preset-pill${mapPreset === id ? " vt-preset-pill-on" : ""}`}
                aria-pressed={mapPreset === id}
                onClick={() => { setMapPreset(id); setPresetOpen(false); }}
              >
                {label}
              </button>
            ))}
          </div>
          {/* FAA chart base views (lib/aeroCharts): picking one keeps the
              popout open so the opacity slider (in the on-map chart card)
              is the next thing in reach; Satellite = chart off. */}
          <div className="vt-preset-pills vt-aero-pills" role="group" aria-label="Aeronautical chart view">
            {([
              ["satellite", "Satellite"],
              ["sectional", "VFR Sectional"],
              ["tac", "VFR Terminal"],
              ["ifrlow", "IFR Low"],
              ["ifrhigh", "IFR High"],
            ] as ReadonlyArray<readonly [AeroViewId, string]>).map(([id, label]) => (
              <button
                key={id}
                className={`vt-preset-pill${aeroView.view === id ? " vt-preset-pill-on" : ""}`}
                aria-pressed={aeroView.view === id}
                title={id === "satellite" ? "No chart — satellite imagery only" : `${aeroMeta[id].label} (FAA) — not for navigation`}
                onClick={() => dispatchAero({ type: "setView", view: id })}
              >
                {label}
              </button>
            ))}
          </div>
      </RailMenu>
      )}

      {/* FAA chart freshness card (Law V: every layer says how old it is):
          chart name + edition effective–expiry (flagged when the FAA's
          newer cycle has not reached its tile service), coverage, opacity
          fade, and the not-for-navigation note. Top-centre (the left
          column, floating legend and bottom status bar own the other
          edges); drops below the time-axis badge when that is showing. */}
      {aeroActive && aeroBadgeInfo && !spaceActive && (
        <div className={`vt-aero-card vt-aero-${aeroBadgeInfo.tone}${historicalAtMs !== null ? " vt-aero-card-below-axis" : ""}`} role="region" aria-label="Aeronautical chart view" data-vt-aero-card>
          <div className="vt-aero-card-head">
            <span className="vt-aero-card-title">{aeroBadgeInfo.title}</span>
            <button className="vt-aero-card-x" aria-label="Back to satellite view" title="Back to satellite"
                    onClick={() => dispatchAero({ type: "setView", view: "satellite" })}>
              <X size={14} aria-hidden />
            </button>
          </div>
          <div className="vt-aero-card-ed">{aeroBadgeInfo.edition}</div>
          <label className="vt-aero-card-op">
            <span>Chart</span>
            <input type="range" min={AERO_OPACITY_MIN} max={100} step={1} value={aeroView.opacity}
                   aria-label="Chart opacity over satellite"
                   onChange={(e) => dispatchAero({ type: "setOpacity", opacity: Number(e.target.value) })} />
            <span className="vt-aero-card-pct">{aeroView.opacity}%</span>
          </label>
          <div className="vt-aero-card-note"><span className="vt-aero-card-cov">{aeroBadgeInfo.coverage} · </span><strong>{AERO_NOT_FOR_NAV}</strong> · FAA AIS (public domain)</div>
        </div>
      )}

      <div ref={mapContainer} className="vt-map-canvas" />
      {/* GL context died and never came back — honest recovery path
          instead of a silent blank canvas (2026-07-21) */}
      {glLost && (
        <div className="vt-gl-lost" role="alert">
          <div className="vt-gl-lost-card">
            <strong>3D rendering lost</strong>
            <p>The browser's graphics context died twice in a short window (GPU reset or driver failure) — the map already tried one automatic recovery. Reloading rebuilds it; your layers and view are remembered.</p>
            <button onClick={() => window.location.reload()}>Reload the map</button>
          </div>
        </div>
      )}
      {/* DEVICE GOVERNOR notice — every fidelity adaptation is announced,
          never silent (deviceTier honesty contract, 2026-07-21) */}
      {deviceNotice && (
        <div className="vt-device-notice" role="status" aria-live="polite">
          <span>{deviceNotice}</span>
          <button aria-label="Dismiss" onClick={() => setDeviceNotice(null)}>✕</button>
        </div>
      )}
      {/* FLIGHT TRACK 3D (handoff 2026-07-20): in-scene floating tag for the
          selected flight — screen-projected DOM chip, imperatively
          positioned every glide tick (the hover-tip ref pattern; hidden when
          behind the camera / far side of the globe). */}
      <div ref={flightTagRef} className="vt-flight-tag" style={{ display: "none" }}>
        <span>{detail?.kind === "aircraft" ? detail.title : ""}</span>
        <span className="alt">—</span>
      </div>
      {/* 360° nav cluster RE-LANDED (human 2026-07-20: "I want the
          implementation of the 360 control that we had before") with the
          arbitration BUG FIXED per the #561 post-mortem: onUserPan now
          follows the O6-1 drag convention — the GROUND lock hands the
          camera back, the SAT lock and the focus itself SURVIVE (focus
          lives until the card's ✕). The #561 version called
          stopSatFocus() on any pan, which killed the whole satellite
          focus — the incident's root symptom. */}
      <MapNavCluster
        map={mapReady ? mapRef.current : null}
        mapReady={mapReady}
        suspended={spaceActive}
        // BOTH input systems, everywhere (human 2026-07-20: "i want both
        // the new controls and mouse"): buttons always; the mouse stays
        // NATIVE (left-drag pans) except in the flight view, where the
        // prototype orbit scheme takes the canvas (right-drag still pans)
        dragScheme={detail?.kind === "aircraft" && !!flightProfile && !spaceActive}
        onZoomOutAtFloor={() => {
          void enterSpace({ nudgeDeltaY: ZOOM_BUTTON_DELTAY });
          return true;
        }}
        onSuspendedZoom={(out, scale = 1) => {
          // scale < 1 = a hold repeat (a fraction of one x2 level per tick);
          // the space frame eases every step, so holding reads as one flight
          try { spaceHandleRef.current?.nudgeZoom((out ? 1 : -1) * ZOOM_BUTTON_DELTAY * scale); } catch {}
        }}
        onSuspendedReset={() => {
          // FLY HOME from space — the same continuous flight back through
          // the seam Escape triggers (never a scene cut)
          try { spaceHandleRef.current?.flyHome(); } catch {}
        }}
        onUserPan={() => {
          // UNBREAKABLE FOLLOW (round 16): aircraft follow now SURVIVES
          // pans — the rig re-locks center to the plane next frame, so a
          // pan is a no-op instead of a follow-killer. Sat conventions
          // unchanged: a guided approach cancels; the sat GROUND lock
          // hands the camera back; the SAT lock + focus survive (O6-1).
          camApproachRef.current = null;
          const f = satFollowRef.current;
          if (f && f.lockMode === "ground") { f.lockMode = null; setSatLockMode(null); }
        }}
        followTarget={() => {
          // per-frame follow target — the SAME position the marker/tag
          // shows: glided live fix, or the replay sample under the playhead.
          // elevM = display altitude (MSL × active vertical scale): the rig
          // centers the camera on the PLANE in 3D, so it sits mid-window at
          // any pitch/exaggeration (live report 2026-07-21 — the ground-
          // shadow center pushed the rendered plane to the screen edge).
          if (!flightFollowRef.current) return null;
          const st = trackSamplesRef.current;
          if (!st || st.samples.length === 0) return null;
          const clock = flightClockRef.current;
          const m0 = mapRef.current;
          // same display datum as the rendered plane (displayAltReal is
          // already in display meters — true altitude clamped above the
          // exaggerated mesh; altScale everywhere is 1)
          const elevOf = (altM: number | null | undefined, lon: number, lat: number) =>
            altM == null || Number.isNaN(altM) || !m0
              ? undefined
              : Math.max(0, displayAltReal(m0, altM, lon, lat));
          if (clock.live) {
            const lv = airFollowLiveRef.current;
            if (lv && lv.id === airCrumbsRef.current.id) {
              // the plane's DRAWN position (planeMotion), advanced to this
              // frame — the camera follows what is on screen, eased like it
              const o = stepPlaneMotion(lv.motion, performance.now());
              return { lng: o.lon, lat: o.lat, elevM: elevOf(o.altM, o.lon, o.lat) };
            }
            const end = st.samples[st.samples.length - 1];
            return { lng: end.lon, lat: end.lat, elevM: elevOf(end.altM, end.lon, end.lat) };
          }
          const s = trackSampleAt(st.samples, clock.t);
          return s ? { lng: s.lon, lat: s.lat, elevM: elevOf(s.altM, s.lon, s.lat) } : null;
        }}
        followActive={flightFollow}
      />
      {/* ALTITUDE / TIME profile (handoff §3) — mounts with an open flight
          card; the 2D twin of the 3D curtain, sharing its clock with the
          marker and card readouts. */}
      {detail?.kind === "aircraft" && flightProfile && !spaceActive && (
        <FlightProfilePanel
          samples={flightProfile.samples}
          groundM={flightProfile.groundM}
          altMin={flightProfile.altMin}
          altMax={flightProfile.altMax}
          clockRef={flightClockRef}
          onClockChange={updateFlightMarker}
          onPhoneExpand={() => setDetailMin(true)}
          tzMarks={flightProfile.tzMarks}
          historical={tripReplay != null}
          sourceNote={tripReplay != null
            ? `archived trip${enabled.terrain ? "" : " · ground: Terrain Tiles DEM"}`
            : `ADS-B track (our archive + live)${enabled.terrain ? "" : " · ground: Terrain Tiles DEM"}`}
        />
      )}
      {fpsDebug && <FpsChip />}
      {/* Celestial v2 B1 (directive §1): the "☉ Solar system" chip is DELETED
          — there is no entry button and no separate mode. Every zoom input
          (wheel, +/- buttons, pinch, keyboard) carries through the floor into
          the space frame via the CONTINUOUS ZOOM SEAM wiring above. */}

      {!mapReady && !mapError && (
        <div className="vt-map-skeleton" aria-label="Map loading">
          <div className="vt-map-skeleton-shimmer" />
          <span>Loading map…</span>
        </div>
      )}
      {/* CRASH RECOVERY is silent now (human directive 2026-08-08: no
          startup popup): the report auto-writes to the console and
          localStorage 'vt-last-crash-payload' at module eval; safe mode
          still applies quietly and surfaces as a one-line note in the
          layers panel beside the version-skew banner. */}
      {mapError && (
        <div className="vt-map-skeleton">
          <div className="vt-gl-lost-card" role="alert">
            <strong>{mapError === WEBGL_BLOCKED_MSG ? "3D map unavailable" : "Map error"}</strong>
            <p>{mapError}</p>
            {mapError === WEBGL_BLOCKED_MSG && (
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap", justifyContent: "center" }}>
                <button onClick={() => window.location.reload()}>Reload the page</button>
                {/* the crash is not reproducible on a software renderer, so the
                    only way to root-cause it is the real machine's own record */}
                <button
                  style={{ background: "transparent", border: "1px solid rgba(148,163,184,.4)", color: "#cbd5e1" }}
                  onClick={() => {
                    let text = "";
                    try { text = window.localStorage.getItem("vt-gl-loss-log") ?? "[]"; } catch { text = "[]"; }
                    try { void navigator.clipboard?.writeText(text); } catch { /* fall through */ }
                    // eslint-disable-next-line no-console
                    console.error("[VT GL-LOSS LOG]", text);
                  }}
                >Copy diagnostics</button>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Layers control — top-right; collapsed by default on phone */}
      <div className="vt-map-controls">
        {!panelOpen ? (
          <button className="vt-map-fab" aria-label="Open layers panel"
                  onClick={() => { setPanelOpen(true); savePanelPrefs("layers-panel", { min: false }); }}>
            <LayersIcon size={19} />
          </button>
        ) : (
          <div className="vt-layer-panel om-sb" role="region" aria-label="Map layers">
            <div className="vt-layer-panel-head">
              <span>
                <LayersIcon size={14} /> Layers
                {costLoad !== "light" && (
                  <span className="vt-cost-note" data-tier={costLoad} role="status"
                        title={`Active layer cost budget: ${activeCostWeight} (heavy layers weigh 4x, moderate 2x, light 1x)`}>
                    {costLoad} load
                  </span>
                )}
              </span>
              <span style={{ display: "inline-flex", gap: 2 }}>
                <button className="vt-icon-btn" aria-label="About data labels"
                        onClick={() => setShowRawInfo(v => !v)}>
                  <Info size={15} />
                </button>
                <button className="vt-icon-btn" aria-label="Collapse layers panel"
                        onClick={() => { setPanelOpen(false); savePanelPrefs("layers-panel", { min: true }); }}>
                  <X size={15} />
                </button>
              </span>
            </div>
            {showRawInfo && (
              <div className="vt-layer-info-tip" role="note">
                <b>RAW DATA</b> layers show sources as-is with attribution — no
                predictive claim. <b>SIGNAL</b> layers appear only after
                statistical validation (ladder gate 2). Coverage limits are
                stated per layer (terrestrial AIS has mid-ocean gaps; ADS-B
                follows receiver density).
              </div>
            )}
            {versionSkew && (
              <div className="vt-skew-note" role="status">
                Site updated to v{versionSkew} (you're on v{CLIENT_VERSION}) —
                reload the page to enable the newest layers.
              </div>
            )}
            {/* [REPAIR 2026-10-14] the registry load failed and is retrying.
                Before this, the panel quietly showed no layer groups. Shown
                only after a real failure, so a normal load never flashes it. */}
            {layers.length === 0 && registryRetry > 0 && (
              <div className="vt-skew-note vt-registry-note" role="status" data-vt-registry-retry>
                <span>
                  Couldn't load the layer list — retrying automatically.
                  The map keeps running meanwhile.
                </span>
                <button type="button" className="vt-preset-pill"
                        onClick={() => setRegistryNonce((n) => n + 1)}>
                  Retry now
                </button>
              </div>
            )}
            {BOOT_SAFE && !BOOT_QS.get("reset") && (
              <div className="vt-skew-note" role="status">
                Reduced mode: the last visit ended during startup, so this one
                boots flat-projection for a clean start. Nothing is disabled —
                the globe returns after a healthy session.
              </div>
            )}
            {/* Site-wide unit system (human directive 2026-07-13): every
                measurement in cards/panels renders through lib/units.ts.
                Open cards keep their units until reopened. */}
            <div className="vt-units-toggle" role="group" aria-label="Unit system">
              <span className="vt-streams-launch-sub" style={{ marginRight: 6 }}>Units</span>
              {([["imperial", "mi · °F"], ["metric", "km · °C"]] as const).map(([id, label]) => (
                <button key={id}
                        className={`vt-preset-pill${unitSystem === id ? " vt-preset-pill-on" : ""}`}
                        aria-pressed={unitSystem === id}
                        onClick={() => setUnits(id)}>
                  {label}
                </button>
              ))}
            </div>
            {PANEL_GROUPS.flatMap((g) => {
              const members = layers.filter((l) => groupOf(l) === g.id);
              // the by-state drop-down opens on its ALL STATES control
              const grp = renderPanelGroup(g.id, g.label, members,
                g.id === "grid" ? renderAllStatesRow(members) : undefined);
              // ALL POWER GRIDS master pinned above the first per-region
              // grid group — one switch for everything mapped so far. Only
              // when a continental master is actually in the live registry:
              // a registry without them (older deploy, synthetic harness
              // battery) must not show a dead control.
              const mastersLive = g.id === "grid" &&
                layers.some((l) => (GRID_MASTER_IDS as readonly string[]).includes(l.id) && l.status === "live");
              return mastersLive ? [renderAllGridsRow(), grp] : [grp];
            })}
            {/* CELESTIAL section (celestial v2 B2/§7, 2026-07-18) — the
                space view's scale controls, styled as a panel group. Not a
                registry layer: it controls the client-side space frame, so
                it renders unconditionally (always ACTIVE — the state applies
                the moment you zoom out past the globe, and pre-setting it
                before entering space is exactly how presets are meant to be
                used; disabling it on the map would just add a dead state).
                Honesty: the descriptions are the directive's own wording;
                the render cost is stated measured, and excluded from the
                load badge above because the frame is not a data layer and
                costs 0 while idle (render-on-demand, no rAF loop). */}
            <div className="vt-layer-group" data-vt-celestial>
              <button className="vt-layer-group-head" aria-expanded={celOpen}
                      onClick={() => setCelOpen((v) => !v)}>
                <span className={`vt-layer-group-chev${celOpen ? "" : " closed"}`}>▾</span>
                <span>Celestial — space view</span>
                <span className="vt-layer-group-count" data-vt-celestial-state>
                  {/* reference "N/7 ON" family: our five SPACE FRAME handle
                      toggles (orbits · trails · galaxy · grid · labels) —
                      rotation + time are the sim clock, sats a separate layer */}
                  {[celOrbits, celTrails, celGalaxy, celGrid, celLabels, celLock, celApollo, celRealistic].filter(Boolean).length}/8 ON
                  {" · "}{isTrueScale(celScale) ? "TRUE 1:1" : "compressed"}
                </span>
              </button>
              {celOpen && (
                <>
                  <div className="vt-layer-row" data-vt-control="celestial_scale">
                    <span className="vt-layer-ic"><Moon size={15} /></span>
                    <span className="vt-layer-name">
                      <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>Solar-system scale</span>
                      <span className="vt-kind-badge raw">RAW</span>
                      <span className="vt-layer-status">
                        <i style={{ background: spaceActive ? "#4ade80" : "#6680a0" }} />{" "}
                        {spaceActive ? "active — in space view" : "applies past the globe (keep zooming out)"}
                      </span>
                    </span>
                  </div>
                  <div className="vt-layer-desc" role="note"
                       style={{ fontFamily: "var(--font-mono)", color: "var(--accent-orange)", fontSize: "10.5px" }}>
                    {isTrueScale(celScale)
                      ? "true 1:1 — real ephemeris distances and sizes; sub-pixel bodies carry markers"
                      : "distances/sizes compressed for visibility — labels always show real values"}
                  </div>
                  <div className="vt-field-controls" role="group" aria-label="Celestial scale controls">
                    <label className="vt-field-slider">
                      <span>{celScale.c === 0 ? "distance true 1:1" : `compression ${Math.round(celScale.c * 100)}%`}</span>
                      <input
                        type="range" min={0} max={100} step={1}
                        value={Math.round(celScale.c * 100)}
                        aria-label="Distance compression"
                        data-vt-celestial-dist
                        onChange={(e) => setCelestialScale({ c: Number(e.target.value) / 100 })}
                      />
                    </label>
                    <label className="vt-field-slider">
                      <span>body size ×{Math.round(celScale.s)}</span>
                      <input
                        type="range" min={0} max={100} step={1}
                        value={multToSizeSlider(celScale.s)}
                        aria-label="Body size multiplier"
                        data-vt-celestial-size
                        onChange={(e) => setCelestialScale({ s: sizeSliderToMult(Number(e.target.value)) })}
                      />
                    </label>
                    <span style={{ display: "inline-flex", gap: 6 }}>
                      <button
                        className={`vt-preset-pill${isTrueScale(celScale) ? " vt-preset-pill-on" : ""}`}
                        aria-pressed={isTrueScale(celScale)}
                        data-vt-celestial-true
                        onClick={() => setCelestialScale(SCALE_PRESET_TRUE)}>
                        TRUE SCALE
                      </button>
                      <button
                        className={`vt-preset-pill${celScale.c === SCALE_PRESET_VISIBLE.c && celScale.s === SCALE_PRESET_VISIBLE.s ? " vt-preset-pill-on" : ""}`}
                        aria-pressed={celScale.c === SCALE_PRESET_VISIBLE.c && celScale.s === SCALE_PRESET_VISIBLE.s}
                        data-vt-celestial-visible
                        onClick={() => setCelestialScale(SCALE_PRESET_VISIBLE)}>
                        VISIBLE
                      </button>
                    </span>
                    <span className="vt-field-note">
                      TRUE SCALE: everything at real 1:1 — planets go sub-pixel, markers + labels carry the
                      view. VISIBLE (default): all 8 planets in one view. Sun capped ×{SUN_SIZE_MULT_CAP};
                      Earth (the live map) always true size. Setting persists.
                    </span>
                    <span className="vt-field-note">
                      render cost: 0 while idle (draws only on input/flight; ~0.1 ms/frame measured) — not
                      counted in the load badge; the space frame is not a data layer.
                    </span>
                  </div>
                  {/* SPACE FRAME toggle group (celestial v2 B7, 2026-07-18) —
                      the human's reference #panel "SPACE FRAME" group,
                      reproduced in our design system: ONE row per toggle,
                      each an iOS .vt-switch + a per-toggle status LED
                      (green on / gray off) + an honest status line, under
                      the group's "N/6 ON" counter. Every toggle drives the
                      EXISTING spaceFrame handle setter through its persisted
                      pref (subscribed live in enterSpace: setOrbitPaths /
                      setMotionTrails / setMilkyWay / setEclipticGrid /
                      setBodyLabels / setLockHorizon) — the frame supports all six.
                      data-vt-control, NEVER data-vt-layer: these are view
                      controls, not registry layers (the layer-scale harness
                      counts data-vt-layer rows).
                      RECONCILED, not duplicated: the reference's "planet
                      rotation" and continuous "time ×" dial are our ONE sim
                      clock below (Simulation time) — bodies spin off that
                      clock, so there is no separate rotation handle to wire;
                      "Satellites (live)" is the orbital sat layer in its own
                      group above, not a space-frame toggle. */}
                  {([
                    { key: "orbits", name: "Orbit paths", icon: <Orbit size={15} />,
                      on: celOrbits, toggle: () => setOrbitPathsPref(!celOrbits),
                      status: celOrbits
                        ? "on — full ellipses Mercury–Neptune + 9 moons, real ephemeris"
                        : "off — orbit ellipses hidden" },
                    { key: "apollo", name: "Lunar surface missions", icon: <Flag size={15} />,
                      on: celApollo, toggle: () => setApolloSitesPref(!celApollo),
                      status: celApollo
                        ? `on — ${LUNAR_SITES.length} sites, 1959–2025 (Apollo · Luna/Lunokhod · Surveyor · Chang'e · Chandrayaan-3 · SLIM · commercial landers · deliberate impacts) at published coordinates; click one for the mission card + fly-to. Visible only when the Moon fills enough of the view — ${LUNAR_SIDE_NOTE}`
                        : "off — lunar mission markers hidden" },
                    // B6 REALISTIC LIGHTING (2026-08-13 report: "i want this
                    // feature to work on all planets... the missions are on the
                    // dark side and you would not be able to see them, that's
                    // why i want a toggle"). The Earth-map "Day/Night & Moon"
                    // layer only shades the FLAT MAP; the space view's bodies
                    // are lit by the B6 sun-driven model, whose pref+handle
                    // existed with no UI. This row is that switch — and unlike
                    // the map layer it applies to the Moon, every planet and
                    // the ring shadows, because that is what the pref already
                    // drives (spaceFrame fullBright/lambert call sites).
                    { key: "lighting", name: "Realistic lighting", icon: <SunMedium size={15} />,
                      on: celRealistic, toggle: () => setRealisticLightingPref(!celRealistic),
                      status: celRealistic
                        ? "on — real sun-driven day/night on the Moon and every planet (terminators, phases, eclipse + ring shadows) from the sim-clock ephemeris"
                        : "off — even-lit inspection mode: bodies render full-bright with no terminator, so night-side features (e.g. far-side + unlit landing sites) stay visible. Lighting geometry is hidden, not faked" },
                    { key: "trails", name: "Motion trails", icon: <Waypoints size={15} />,
                      on: celTrails, toggle: () => setMotionTrailsPref(!celTrails),
                      status: celTrails
                        ? "on — 60° trailing arc shows direction of travel"
                        : "off — no motion arcs" },
                    { key: "galaxy", name: "Milky Way", icon: <Sparkles size={15} />,
                      on: celGalaxy, toggle: () => setMilkyWayPref(!celGalaxy),
                      status: celGalaxy
                        ? "on — fades in past 8 AU camera altitude"
                        : "off — black sky (honest: no decorative stars)" },
                    { key: "grid", name: "Ecliptic grid", icon: <Grid3x3 size={15} />,
                      on: celGrid, toggle: () => setEclipticGridPref(!celGrid),
                      status: celGrid
                        ? "on — AU range rings + bearing spokes"
                        : "off — AU range rings + bearing spokes" },
                    { key: "labels", name: "Labels", icon: <Tag size={15} />,
                      on: celLabels, toggle: () => setBodyLabelsPref(!celLabels),
                      status: celLabels
                        ? "on — click a label to fly to that body"
                        : "off — sub-pixel honesty markers stay on" },
                    { key: "lockhorizon", name: "Lock horizon", icon: <Shield size={15} />,
                      on: celLock, toggle: () => setLockHorizonPref(!celLock),
                      status: celLock
                        ? "on — view never swings under the ecliptic"
                        : "off — full polar range (roll still impossible)" },
                  ] as const).map((t) => (
                    <div key={t.key} className="vt-layer-row" data-vt-control={`celestial_${t.key}`}>
                      <span className="vt-layer-ic">{t.icon}</span>
                      <span className="vt-layer-name">
                        <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                          {t.name}<span className="vt-kind-badge raw">RAW</span>
                        </span>
                        <span className="vt-layer-status">
                          <i style={{ background: t.on ? "#4ade80" : "#6680a0" }} /> {t.status}
                        </span>
                      </span>
                      <button
                        role="switch"
                        aria-checked={t.on}
                        aria-label={`Toggle ${t.name}`}
                        className={`vt-switch${t.on ? " on" : ""}`}
                        data-vt-celestial-toggle={t.key}
                        onClick={t.toggle}>
                        <i />
                      </button>
                    </div>
                  ))}
                  {/* APOLLO FLY-TO CHIPS (2026-08-12). Without these the
                      only way to reach a landing site is to CLICK a marker
                      you can already see — and the markers are invisible
                      whenever the far side faces the camera, which is most
                      of the time. Six chips make every site reachable from
                      the panel regardless of the Moon's current orientation.
                      Shown only in the space view, where flying means
                      something. data-vt-control, never data-vt-layer. */}
                  {celApollo && spaceActive && (
                    <div className="vt-field-controls" role="group"
                         aria-label="Fly to a lunar mission site" data-vt-control="celestial_apollo_sites">
                      {/* 35 chips in one flat row is unusable, so they group by
                          era (collapsed history first, Apollo always open).
                          These chips are the ONLY way to reach the three
                          far-side sites (Chang'e 4, Chang'e 6, LADEE) — a
                          marker you cannot see cannot be clicked. */}
                      {([
                        { era: "Apollo (crewed)", test: (s: typeof LUNAR_SITES[number]) => s.kind === "crewed" },
                        { era: "Soviet & Surveyor", test: (s: typeof LUNAR_SITES[number]) => (s.country === "USSR" || s.id.startsWith("surveyor")) },
                        { era: "Modern 2013–2025", test: (s: typeof LUNAR_SITES[number]) => new Date(s.date_utc).getUTCFullYear() >= 2013 },
                        { era: "Impacts", test: (s: typeof LUNAR_SITES[number]) => s.kind === "impactor" && s.country === "USA" },
                      ]).map((grp) => {
                        const sites = LUNAR_SITES.filter(grp.test);
                        if (!sites.length) return null;
                        return (
                          <span key={grp.era} style={{ display: "block", marginBottom: 6 }}>
                            <span className="vt-card-fact-l" style={{ display: "block", marginBottom: 3 }}>{grp.era}</span>
                            <span style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                              {sites.map((site) => (
                                <button
                                  key={site.id}
                                  className="vt-preset-pill"
                                  data-vt-apollo-flyto={site.id}
                                  aria-label={`Fly to the ${site.mission} site`}
                                  title={`${site.region} — ${OUTCOME_LABEL[site.outcome]}`}
                                  style={{ borderColor: countryColor(site.country) }}
                                  onClick={() => {
                                    try { spaceHandleRef.current?.flyToSite(site.id); } catch {}
                                  }}>
                                  {site.mission.replace("Apollo ", "A")}{site.near_side ? "" : " · FAR"}
                                </button>
                              ))}
                            </span>
                          </span>
                        );
                      })}
                      <span className="vt-field-note">
                        Click a mission to fly to its site — {LUNAR_SIDE_NOTE}.
                      </span>
                      {/* LEGEND rendered from the SAME glyph function the map
                          draws with (SYMBOLS NOT DOTS: every symbol gets a key) */}
                      <span style={{ display: "flex", flexWrap: "wrap", gap: 10, margin: "6px 0 2px" }}>
                        {LEGEND_KINDS.map((lk) => {
                          const url = siteGlyphDataURL({ kind: lk.kind, outcome: "landed", country: "USA" });
                          return (
                            <span key={lk.kind} style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 10, color: "var(--text-tertiary)" }}>
                              {url ? <img src={url} width={16} height={16} alt="" aria-hidden /> : null}
                              {lk.label}
                            </span>
                          );
                        })}
                      </span>
                      <span className="vt-field-note">
                        Shape = mission type · colour = country (
                        {["USA", "USSR", "China", "India", "Japan", "Israel"].map((c, i) => (
                          <span key={c}>{i ? " · " : ""}<span style={{ color: countryColor(c) }}>{c}</span></span>
                        ))}
                        ) · struck through = crashed · dashed ring = position never surveyed.
                      </span>
                      <span className="vt-field-note">
                        {LUNAR_COVERAGE_NOTE}
                      </span>
                      <span className="vt-field-note">
                        {APOLLO_IMAGERY_NOTE}
                      </span>
                    </div>
                  )}
                  <div className="vt-field-controls" role="note" aria-label="Space frame notes">
                    <span className="vt-field-note" style={{ fontFamily: "var(--font-mono)", color: "var(--accent-orange)" }}>
                      planet rotation &amp; time-warp: the one Simulation time clock below · live satellites: their own layer above.
                    </span>
                    <span className="vt-field-note">
                      orbits: full ellipses Mercury–Neptune + the Moon + Io, Europa, Ganymede, Callisto, Titan,
                      Triton, Phobos, Deimos (JPL mean elements), drawn in whatever compression the slider is set to.
                      Milky Way: 8k panorama © Solar System Scope (CC-BY 4.0, solarsystemscope.com), aligned to the
                      real galactic plane. Ecliptic grid off by default. Apollo sites: the six crewed landing coordinates (NASA/LPI published), flag markers on the Moon's face. All seven settings persist.
                    </span>
                    <span className="vt-field-note">
                      {SPACE_IMAGERY_CREDIT}. Textures load only in the space view (progressive tiers;
                      the 8k Moon only while the Moon is focused — unloaded on exit).
                    </span>
                  </div>
                  {/* B3 SIMULATION TIME (directive §3): one clock drives
                      planet/moon positions, rotations, the terminator, moon
                      phase AND the satellite propagation epoch together.
                      At 1× (live) behavior is exactly realtime; any warp
                      raises the always-visible SIM chip on the map. */}
                  <div className="vt-layer-row" data-vt-control="celestial_time">
                    <span className="vt-layer-ic"><Clock size={15} /></span>
                    <span className="vt-layer-name">
                      <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>Simulation time</span>
                      <span className="vt-kind-badge raw">RAW</span>
                      <span className="vt-layer-status">
                        <i style={{ background: simIsReal ? "#4ade80" : "#f5a524" }} />{" "}
                        {simIsReal
                          ? "live — tracking real time"
                          : `${simRateLabel(simSt.rate)} · SIM ${fmtSimOffset(simOffsetMs(simSt, Date.now()))} — not live`}
                      </span>
                    </span>
                  </div>
                  <div className="vt-field-controls" role="group" aria-label="Simulation time rate">
                    <span style={{ display: "inline-flex", gap: 6, flexWrap: "wrap" }}>
                      {SIM_RATES.map((r) => (
                        <button
                          key={r}
                          className={`vt-preset-pill${simSt.rate === r ? " vt-preset-pill-on" : ""}`}
                          aria-pressed={simSt.rate === r}
                          data-vt-sim-rate={r}
                          onClick={() => setSimRate(r)}>
                          {simRateLabel(r)}
                        </button>
                      ))}
                      <button
                        className={`vt-preset-pill${simSt.rate === 0 ? " vt-preset-pill-on" : ""}`}
                        aria-pressed={simSt.rate === 0}
                        aria-label="Pause simulation time"
                        data-vt-sim-pause
                        onClick={() => setSimRate(0)}>
                        ⏸ pause
                      </button>
                      <button
                        className="vt-preset-pill"
                        disabled={simIsReal}
                        aria-label="Snap back to real time"
                        data-vt-sim-reset
                        onClick={() => resetSimClock()}>
                        ⟲ now
                      </button>
                    </span>
                    {/* the reference's continuous "time ×" dial (1×–316k,
                        log) — a second input to the SAME clock the pills
                        set; satellites ride the existing warp path. */}
                    <label className="vt-field-slider">
                      <span>{simSt.rate === 0 ? "time paused" : `time ×${Math.round(simSt.rate).toLocaleString("en-US")}`}</span>
                      <input
                        type="range" min={0} max={100} step={1}
                        value={simSt.rate <= 1 ? 0 : Math.min(100, Math.round((Math.log10(simSt.rate) / 5.5) * 100))}
                        aria-label="Simulation time multiplier"
                        data-vt-sim-slider
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setSimRate(v <= 0 ? 1 : Math.round(Math.pow(10, (v / 100) * 5.5)));
                        }}
                      />
                    </label>
                    <span className="vt-field-note">
                      one simulation clock drives planet + moon positions, rotations, Earth&apos;s terminator,
                      moon phase and the live satellites&apos; propagation epoch together. Warped satellites are
                      re-propagated real SGP4/SDP4 samples at the simulated instant — never interpolated
                      fiction. Not persisted: reload returns to live.
                    </span>
                  </div>
                </>
              )}
            </div>
            {/* SELF-SEE FOR UNKNOWN GROUPS (BUILD ORDER 4 #2 — caught live by
                the layer-scale synthetic harness, not assumed): a registry-
                native `group` value the client doesn't have a PANEL_GROUPS
                label for must still render its layers somewhere — silently
                dropping them would be exactly the self-see violation
                DESIGN.md already treats as build-failing for known layers.
                Renders once, appended after the named groups, defaulting
                collapsed like any group not in OPEN_GROUPS_BY_DEFAULT. */}
            {(() => {
              const known = new Set(PANEL_GROUPS.map((g) => g.id));
              const orphans = layers.filter((l) => !known.has(groupOf(l)));
              return orphans.length ? renderPanelGroup("_more", "More", orphans) : null;
            })()}
            {/* DASHBOARDS & DATA (GridVision Workstream C item 2, 2026-12-06,
                owner: "you scroll past all of them to reach the actual map
                layers. Flip it … Move all launchers into one collapsed
                'Dashboards & data' group at the bottom"). Every page launcher
                that used to stack at the panel top lives here, unchanged —
                same buttons, same data-vt-*-launch hooks, same hash routes.
                Collapsed on every visit; the head is the panel's own group
                head (one keyboard / touch control, 44px). Nothing is removed:
                client/src/pages/layersPanelOrder.test.ts pins the full list
                and DASHBOARD_PAGE_COUNT; the harness's `panelorder` battery
                opens the group and reaches every launcher at 390 / S24 /
                768 / 1440. A NEW page launcher goes inside this list. */}
            <div className="vt-layer-group" data-vt-dashboards>
              <button className="vt-layer-group-head" aria-expanded={dashOpen}
                      aria-controls="vt-dashboards-list" data-vt-dashboards-head
                      onClick={() => setDashOpen((v) => !v)}>
                <span className={`vt-layer-group-chev${dashOpen ? "" : " closed"}`}>▾</span>
                <span>Dashboards &amp; data</span>
                <span className="vt-layer-group-count" data-vt-dashboards-count>{DASHBOARD_PAGE_COUNT} pages</span>
              </button>
              {dashOpen && (
                <div className="vt-dash-list" id="vt-dashboards-list" role="group"
                     aria-label="Dashboards and data pages">
                {/* Streams inventory launcher (Phase 4, 2026-07-06): the archive
                    census is page-wide, not layer-scoped, so it launches from the
                    Dashboards group — "nothing ships invisible". */}
                <button type="button" className="vt-streams-launch" data-vt-streams-launch
                        onClick={() => { window.location.hash = "#/data/streams"; setStreamsOpen(true); }}>
                  <DatabaseIcon size={13} /> Streams inventory
                  <span className="vt-streams-launch-sub">every archived stream · health &amp; freshness</span>
                </button>
                {/* Data-quality dashboard launcher (MAP V2 ROADMAP R6(b),
                    2026-07-30): platform-wide health/growth/verification
                    summary, page-wide like Streams inventory above rather than
                    a spatial layer. */}
                <button type="button" className="vt-streams-launch" data-vt-quality-launch
                        onClick={() => { window.location.hash = "#/data/quality"; setQualityOpen(true); }}>
                  <Shield size={13} /> Data quality
                  <span className="vt-streams-launch-sub">feed health · archive growth · verification coverage</span>
                </button>
                {/* Signal-strength dashboard launcher (MAP V2 ROADMAP R6(a),
                    2026-07-30): ladder position of every root, page-wide like
                    the two launchers above. */}
                {/* Signals PRODUCT hub launcher (PLATFORM INTEGRATION PROGRAM):
                    the gate-2-passed roots as products — the customer-facing
                    sibling of the ladder dashboard below. */}
                <button type="button" className="vt-streams-launch" data-vt-validated-signals-launch
                        onClick={() => { window.location.hash = "#/data/validated-signals"; setValidatedSignalsOpen(true); }}>
                  <Sparkles size={13} /> Signals
                  <span className="vt-streams-launch-sub">validated signal products · gate 2 passed · live boards + API</span>
                </button>
                <button type="button" className="vt-streams-launch" data-vt-signals-launch
                        onClick={() => { window.location.hash = "#/data/signals"; setSignalsOpen(true); }}>
                  <TrendingUp size={13} /> Signal strength
                  <span className="vt-streams-launch-sub">ladder position of every data root · what's validated, what isn't</span>
                </button>
                {/* Pipeline-health dashboard launcher (MAP V2 ROADMAP R6(c),
                    2026-07-31): closes the R6 dashboard trio, page-wide like the
                    two launchers above. */}
                <button type="button" className="vt-streams-launch" data-vt-pipelinehealth-launch
                        onClick={() => { window.location.hash = "#/data/pipeline-health"; setPipelineHealthOpen(true); }}>
                  <Activity size={13} /> Pipeline health
                  <span className="vt-streams-launch-sub">uptime, provider backoff, and compliance status over time</span>
                </button>
                {/* Grid-stress launcher (GRID VISION A1 gate-2 FAIL path, 2026-07-07):
                    TX/ERCOT-specific, not a spatial layer, so it launches from the
                    Dashboards group like Streams inventory rather than joining the map's
                    on/off layer list. */}
                <button type="button" className="vt-streams-launch" data-vt-gridstress-launch
                        onClick={() => { window.location.hash = "#/data/grid-stress"; setGridStressOpen(true); }}>
                  <Zap size={13} /> Grid stress (TX) — descriptive only
                  <span className="vt-streams-launch-sub">gate-2 FAILED · non-predictive reading</span>
                </button>
                {/* Crop-conditions launcher (2026-08-04): USDA NASS national
                    weekly condition ratings — an 18-state aggregate, not a
                    spatial layer, so it launches from the Dashboards group like the
                    other page-wide dashboards above. */}
                <button type="button" className="vt-streams-launch" data-vt-cropcond-launch
                        onClick={() => { window.location.hash = "#/data/crop-conditions"; setCropCondOpen(true); }}>
                  <Leaf size={13} /> Crop conditions — USDA NASS
                  <span className="vt-streams-launch-sub">weekly corn &amp; soybean condition ratings · RAW</span>
                </button>
                {/* Drought severity launcher (2026-08-20): CONUS + 8 belt
                    states, not a spatial layer, so it launches from the Dashboards
                    group like crop-conditions immediately above. */}
                <button type="button" className="vt-streams-launch" data-vt-drought-launch
                        onClick={() => { window.location.hash = "#/data/drought"; setDroughtOpen(true); }}>
                  <Droplet size={13} /> Drought severity — U.S. Drought Monitor
                  <span className="vt-streams-launch-sub">weekly D0-D4 coverage, CONUS + 8 ag/water states · RAW</span>
                </button>
                {/* Facilities-near-fires launcher (2026-08-20): a derived
                    cross-tie over the existing fires feed + strategic-sites
                    archive, not a spatial layer of its own, so it launches from
                    the Dashboards group like drought immediately above. */}
                <button type="button" className="vt-streams-launch" data-vt-firesfacilities-launch
                        onClick={() => { window.location.hash = "#/data/fires-near-facilities"; setFiresFacilitiesOpen(true); }}>
                  <Flame size={13} /> Facilities near active fires
                  <span className="vt-streams-launch-sub">strategic assets × NASA FIRMS, live radius join · RAW</span>
                </button>
                {/* Plants-under-warnings launcher (2026-11-20, UI coverage batch
                    C): the join of two existing layers (power plants, NWS
                    warnings), not a layer of its own, so it launches here like
                    fires-near-facilities immediately above. */}
                <button type="button" className="vt-streams-launch" data-vt-plantsalerts-launch
                        onClick={() => { window.location.hash = "#/data/plants-under-alerts"; setPlantsAlertsOpen(true); }}>
                  <Zap size={13} /> Power plants under weather warnings
                  <span className="vt-streams-launch-sub">US plants × active NWS warning polygons, live join · RAW</span>
                </button>
                {/* Air-quality launcher (2026-08-20): per-site current-conditions
                    readings over the strategic-sites archive, not a spatial layer
                    of its own, so it launches from the Dashboards group like
                    fires-near-facilities immediately above. */}
                <button type="button" className="vt-streams-launch" data-vt-airquality-launch
                        onClick={() => { window.location.hash = "#/data/air-quality"; setAirQualityOpen(true); }}>
                  <Wind size={13} /> Air quality at strategic sites
                  <span className="vt-streams-launch-sub">Universal + US EPA AQI, PM2.5/NO2, 16 sites · RAW</span>
                </button>
                {/* US port imports launcher (2026-08-20): monthly Census FT920
                    port-level values; the feed carries port codes, not
                    coordinates, so it launches from the Dashboards group like
                    air-quality immediately above rather than as a map layer. */}
                <button type="button" className="vt-streams-launch" data-vt-portimports-launch
                        onClick={() => { window.location.hash = "#/data/imports"; setPortImportsOpen(true); }}>
                  <Ship size={13} /> US port imports — monthly
                  <span className="vt-streams-launch-sub">general &amp; containerized value by port of entry, US Census FT920 · RAW</span>
                </button>
                {/* Rail carloads launcher (2026-11-20, UI coverage batch C):
                    system-wide weekly counts with no coordinates, so it launches
                    from the Dashboards group beside port imports. */}
                <button type="button" className="vt-streams-launch" data-vt-railtraffic-launch
                        onClick={() => { window.location.hash = "#/data/rail-traffic"; setRailTrafficOpen(true); }}>
                  <TrainFront size={13} /> Rail carloads — weekly
                  <span className="vt-streams-launch-sub">Class I railroads by commodity group, STB EP 724 · RAW</span>
                </button>
                {/* Facility media-events launcher (2026-08-20): GDELT unrest/
                    strike mentions geocoded near our strategic sites. NOT a map
                    layer on purpose — the geocoding is city/ADM-approximate and
                    would look far more precise than it is next to our own point
                    layers — so it launches from the Dashboards group like port imports
                    immediately above. */}
                <button type="button" className="vt-streams-launch" data-vt-facilityevents-launch
                        onClick={() => { window.location.hash = "#/data/facility-events"; setFacilityEventsOpen(true); }}>
                  <Megaphone size={13} /> Media events near facilities
                  <span className="vt-streams-launch-sub">GDELT unrest/strike mentions · RAW</span>
                </button>
                {/* App Store rankings launcher (2026-08-05): a 16-ticker
                    consumer-app watchlist, not a spatial layer, so it launches
                    from the Dashboards group like the other page-wide dashboards. */}
                <button type="button" className="vt-streams-launch" data-vt-appstore-launch
                        onClick={() => { window.location.hash = "#/data/appstore-rankings"; setAppStoreOpen(true); }}>
                  <Smartphone size={13} /> App Store rankings
                  <span className="vt-streams-launch-sub">daily rank &amp; rating, 16 consumer-app tickers · RAW</span>
                </button>
                {/* GitHub org engineering-momentum launcher (2026-08-05): a
                    15-org develop-in-public devtools/SaaS watchlist, not a
                    spatial layer, so it launches from the Dashboards group like the
                    other page-wide dashboards above. */}
                <button type="button" className="vt-streams-launch" data-vt-githubactivity-launch
                        onClick={() => { window.location.hash = "#/data/github-activity"; setGithubActivityOpen(true); }}>
                  <GitBranch size={13} /> GitHub engineering momentum
                  <span className="vt-streams-launch-sub">weekly merged-PR &amp; commit counts, 15 devtools tickers · RAW</span>
                </button>
                {/* Cboe VIX term structure launcher (2026-08-07): a national
                    volatility-complex reading, not a spatial layer, so it
                    launches from the Dashboards group like the other page-wide
                    dashboards above. */}
                <button type="button" className="vt-streams-launch" data-vt-vixterm-launch
                        onClick={() => { window.location.hash = "#/data/vix-term-structure"; setVixTermOpen(true); }}>
                  <Waves size={13} /> Volatility term structure
                  <span className="vt-streams-launch-sub">VIX1D–VIX6M + VVIX daily close · RAW</span>
                </button>
                {/* JODI world oil closing-stock levels launcher (2026-08-21):
                    self-reported TOTCRUDE stock levels by country, not a
                    spatial layer, so it launches from the Dashboards group like the
                    other page-wide dashboards above. */}
                <button type="button" className="vt-streams-launch" data-vt-jodioil-launch
                        onClick={() => { window.location.hash = "#/data/jodi-oil-stocks"; setJodiOilOpen(true); }}>
                  <Droplet size={13} /> World oil closing-stock levels
                  <span className="vt-streams-launch-sub">JODI TOTCRUDE by country, monthly · RAW</span>
                </button>
                {/* DTCC SBSDR equity swap dissemination launcher (2026-08-23):
                    per-event RAW reading, not a spatial layer, so it launches
                    from the Dashboards group like the other page-wide dashboards
                    above. */}
                <button type="button" className="vt-streams-launch" data-vt-dtccswaps-launch
                        onClick={() => { window.location.hash = "#/data/dtcc-swaps"; setDtccSwapsOpen(true); }}>
                  <Repeat size={13} /> Equity swap dissemination
                  <span className="vt-streams-launch-sub">DTCC SBSDR largest notionals, US underliers · RAW</span>
                </button>
                {/* Company fundamentals launcher (2026-11-21): the nightly SEC XBRL
                    record has no coordinates, so it opens as a page from the
                    Dashboards group like the other page-wide tables. */}
                <button type="button" className="vt-streams-launch" data-vt-xbrlfundamentals-launch
                        onClick={() => { window.location.hash = "#/data/xbrl-fundamentals"; setXbrlFundamentalsOpen(true); }}>
                  <Building2 size={13} /> Company fundamentals (SEC filings)
                  <span className="vt-streams-launch-sub">reported revenue, income and balance sheet, read nightly, with later changes · RAW</span>
                </button>
                {/* FMCSA Out-of-Service orders launcher (2026-09-28): per-order
                    enforcement reading with no lat/lon in the upstream dataset,
                    not a spatial layer, so it launches from the Dashboards group like
                    the other page-wide dashboards above. */}
                <button type="button" className="vt-streams-launch" data-vt-fmcsaoos-launch
                        onClick={() => { window.location.hash = "#/data/fmcsa-oos"; setFmcsaOosOpen(true); }}>
                  <Truck size={13} /> Out-of-service orders (FMCSA)
                  <span className="vt-streams-launch-sub">motor-carrier enforcement actions, trailing 45 days · RAW</span>
                </button>
                {/* European macro cluster launcher (2026-08-08): ECB/Eurostat/
                    Bundesbank regime-input reading, not a spatial layer, so it
                    launches from the Dashboards group like the other page-wide
                    dashboards above. */}
                <button type="button" className="vt-streams-launch" data-vt-eumacro-launch
                        onClick={() => { window.location.hash = "#/data/eu-macro"; setEuMacroOpen(true); }}>
                  <Euro size={13} /> European macro cluster
                  <span className="vt-streams-launch-sub">EUR/USD, €STR, ECB balance sheet, EA20 IP, Bund 10Y · RAW</span>
                </button>
                {/* EU power markets launcher (2026-08-16): ENTSO-E load/
                    generation-mix/day-ahead-price across 8 bidding zones, not a
                    spatial layer, so it launches from the Dashboards group like the
                    other page-wide dashboards above. */}
                <button type="button" className="vt-streams-launch" data-vt-eupower-launch
                        onClick={() => { window.location.hash = "#/data/eu-power"; setEuPowerOpen(true); }}>
                  <Plug size={13} /> EU power markets (ENTSO-E)
                  <span className="vt-streams-launch-sub">load, generation mix, day-ahead price · 8 bidding zones · RAW</span>
                </button>
                {/* Institutional 13F-HR holdings launcher (2026-08-08): manager
                    filings aren't a spatial layer, so it launches from the
                    Dashboards group like the other page-wide dashboards above. */}
                <button type="button" className="vt-streams-launch" data-vt-filings13f-launch
                        onClick={() => { window.location.hash = "#/data/filings13f"; setFilings13fOpen(true); }}>
                  <Landmark size={13} /> Institutional holdings (13F)
                  <span className="vt-streams-launch-sub">quarterly manager filings, top holdings by value · RAW</span>
                </button>
                {/* US macro regime cluster launcher (2026-08-08): FRED national
                    readings, not a spatial layer, so it launches from the Dashboards
                    group like the other page-wide dashboards above. */}
                <button type="button" className="vt-streams-launch" data-vt-fredmacro-launch
                        onClick={() => { window.location.hash = "#/data/fred-macro"; setFredMacroOpen(true); }}>
                  <Percent size={13} /> US macro cluster (FRED)
                  <span className="vt-streams-launch-sub">28 series — rates, curve, labor, inflation, activity · RAW</span>
                </button>
                {/* FINRA consolidated short interest + Reg SHO threshold list
                    launcher (2026-08-28): semi-monthly settlement positions,
                    not a spatial layer, so it launches from the Dashboards group like
                    the other page-wide dashboards above. */}
                <button type="button" className="vt-streams-launch" data-vt-shortinterest-launch
                        onClick={() => { window.location.hash = "#/data/short-interest"; setShortInterestOpen(true); }}>
                  <TrendingDown size={13} /> Short interest &amp; threshold list (FINRA)
                  <span className="vt-streams-launch-sub">days-to-cover, settlement change %, threshold securities · RAW</span>
                </button>
                {/* USA bilateral goods trade launcher (2026-09-07): UN Comtrade
                    national self-reported readings, not a spatial layer, so it
                    launches from the Dashboards group like the other page-wide
                    dashboards above. */}
                <button type="button" className="vt-streams-launch" data-vt-uncomtrade-launch
                        onClick={() => { window.location.hash = "#/data/un-comtrade"; setUnComtradeOpen(true); }}>
                  <ArrowLeftRight size={13} /> USA bilateral goods trade (UN Comtrade)
                  <span className="vt-streams-launch-sub">imports/exports vs 6 major partners, monthly · RAW</span>
                </button>
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {/* FLOATING LEGEND (human 2026-08-13: "the legend it hard to find if
          you have many layers on … the render was easy to understand and
          looked better") — the ONE legend now floats ON the map like the
          approved mock: draggable by its grip bar (panelLayout — spot
          remembered), collapsible to its LEGEND chip via the existing
          head button (state persisted), body scrolls internally when many
          layers are on. Same LegendPanel component, same icon source; the
          buried panel copy is gone. Hidden in space view (map-scoped). */}
      {mapReady && !spaceActive && (
        <div ref={legendFloatRef} className="vt-legend-float" data-vt-legend-float>
          <div className="vt-legend-float-bar" {...legendDrag}
               title="Drag to move — double-click to reset">
            <span className="vt-legend-float-dots">⠿</span>
          </div>
          <LegendPanel
            aeroLegendTitle={aeroBadgeInfo?.title ?? null} aeroLegendEdition={aeroBadgeInfo?.edition ?? null}
            legendOpen={legendOpen} setLegendOpen={setLegendOpenPersist}
            enabled={enabled} airFilter={airFilter} setAirFilter={setAirFilter}
            nightlightsDate={nightlightsDate} aerosolDate={aerosolDate}
            vegetationDate={vegetationDate} soilmoistureDate={soilmoistureDate}
            no2Date={no2Date} so2Date={so2Date} floodsDate={floodsDate} firetempScanTime={firetempScanTime}
            tempUnitF={tempUnitF} windArrows={windArrows}
            orbitalGpRef={orbitalGpRef} gpVersion={gpVersion}
            satGroup={satGroup} satGroupCount={satGroupCount}
            satGroupOrbits={satGroupOrbits} satArcInfo={satArcInfo}
            applySatGroup={applySatGroup} setSatGroupOrbits={setSatGroupOrbits}
            onFindSat={findSat} seafloorConfShares={seafloorConfShares}
            wlTick={wlTick} onFindPlane={findPlaneCb} onOpenWatched={openWatchedCb}
          />
        </div>
      )}

      {/* SPACE VIEW body info card (reference #bodycard, 2026-07-18):
          opens on fly-to, closes on release/fly-home/exit. Real IAU +
          ephemeris values, units-formatted, distances re-read every
          second while open. Desktop: right-anchored compact card;
          phone: the standard bottom sheet (vt-site-card media query). */}
      {spaceActive && spaceCard && (
        <div ref={spaceCardRef} className="vt-site-card vt-space-card" role="dialog"
             aria-label={`${spaceCard.name} — body data`} data-vt-space-card>
          <div className="vt-site-card-head" {...spaceCardDrag}
               style={{ cursor: spaceCardLocked ? "default" : "grab", touchAction: "none" }}
               title={spaceCardLocked ? "Position locked" : "Drag to move · double-click to reset · spot is remembered"}>
            <span className="vt-card-grip" aria-hidden>⠿</span>
            <div style={{ flex: "1 1 auto", minWidth: 132 }}>
              <div className="vt-site-card-title" title={spaceCard.name}
                   style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                {spaceCard.name}
              </div>
              <div className="vt-site-card-cat">{spaceCard.typeLabel} · TRACKED</div>
            </div>
            <div className="vt-card-head-actions">
            <button className="vt-icon-btn" data-vt-scale-down aria-label="Shrink card"
                    title="Smaller (size is remembered)" onClick={() => bumpSpaceCardScale(-1)}>
              <ZoomOut size={13} />
            </button>
            <button className="vt-icon-btn" data-vt-scale-up aria-label="Enlarge card"
                    title="Bigger (size is remembered)" onClick={() => bumpSpaceCardScale(1)}>
              <ZoomIn size={13} />
            </button>
            <button className={`vt-icon-btn vt-lock-btn${spaceCardLocked ? " on" : ""}`} aria-pressed={spaceCardLocked}
                    aria-label={spaceCardLocked ? "Unlock card position" : "Lock card position"}
                    title={spaceCardLocked ? "Position locked — click to unlock" : "Lock position"}
                    onClick={toggleSpaceCardLock}>
              {spaceCardLocked ? <Lock size={13} /> : <LockOpen size={13} />}
            </button>
            <button className="vt-icon-btn" aria-label="Close body card"
                    onClick={() => setSpaceFocus(null)}>
              <X size={14} />
            </button>
            </div>
          </div>
          <div className="vt-card-detbody om-sb">
            <div className="vt-card-facts">
              {spaceCard.rows.map((r) => (
                <div className="vt-card-fact" key={r.label}>
                  <div className="vt-card-fact-l">{r.label}</div>
                  <div className="vt-card-fact-v">{r.value}</div>
                </div>
              ))}
            </div>
            <p className="vt-card-fresh" style={{ padding: "10px 0 0" }}>
              IAU rotation model · Schlyter/van Flandern ephemeris (~arcmin) · distances live
            </p>
          </div>
        </div>
      )}
      {/* APOLLO LANDING SITE CARD (2026-08-12): opens from the flag markers
          drawn on the Moon's face; same chrome family as the body card.
          Facts are published NASA mission records; the imagery note states
          exactly what our streamed mosaic can and cannot resolve. */}
      {spaceActive && spaceSite && (() => {
        const site = LUNAR_SITES.find((s) => s.id === spaceSite);
        if (!site) return null;
        return (
          <div className="vt-site-card vt-space-card" role="dialog"
               aria-label={`${site.mission} landing site`} data-vt-apollo-card>
            <div className="vt-site-card-head">
              <div style={{ flex: "1 1 auto", minWidth: 132 }}>
                <div className="vt-site-card-title">
                  <span style={{ color: countryColor(site.country) }} aria-hidden>◆</span> {site.mission}
                </div>
                <div className="vt-site-card-cat">
                  {site.region} ·{" "}
                  {site.outcome === "crashed" ? "CRASHED"
                    : site.outcome === "impact_intentional" ? "IMPACT"
                      : site.outcome === "partial" ? "LANDED (tipped over)" : "LANDED"}{" "}
                  {/* date_is_day_only: LADEE's impact time was never published —
                      render the date alone rather than invent a timestamp */}
                  {site.date_is_day_only ? site.date_utc : site.date_utc.slice(0, 10)}
                </div>
              </div>
              <div className="vt-card-head-actions">
                <button className="vt-icon-btn" aria-label="Close site card"
                        onClick={() => setSpaceSite(null)}>
                  <X size={14} />
                </button>
              </div>
            </div>
            <div className="vt-card-detbody om-sb">
              <div className="vt-card-facts">
                {/* CREWED sites keep the moonwalker facts; every other kind
                    would render them as blanks, so those cards show the
                    operator/outcome instead (34 of 35 sites are not Apollo). */}
                {site.crew ? (
                  <>
                    <div className="vt-card-fact"><div className="vt-card-fact-l">Moonwalkers</div><div className="vt-card-fact-v">{site.crew.surface.join(" · ")}</div></div>
                    <div className="vt-card-fact"><div className="vt-card-fact-l">In orbit (CMP)</div><div className="vt-card-fact-v">{site.crew.cmp}</div></div>
                    <div className="vt-card-fact"><div className="vt-card-fact-l">EVAs</div><div className="vt-card-fact-v">{site.crew.evas} · {site.crew.eva_hours.toFixed(1)} h total</div></div>
                    <div className="vt-card-fact"><div className="vt-card-fact-l">Farthest from LM</div><div className="vt-card-fact-v">{fmtKm(site.crew.max_eva_km)}{site.crew.rover ? " (by rover)" : " (on foot)"}</div></div>
                  </>
                ) : (
                  <>
                    <div className="vt-card-fact"><div className="vt-card-fact-l">Operator</div><div className="vt-card-fact-v">{site.agency}</div></div>
                    <div className="vt-card-fact"><div className="vt-card-fact-l">Country</div><div className="vt-card-fact-v">{site.country}</div></div>
                    <div className="vt-card-fact"><div className="vt-card-fact-l">Type</div><div className="vt-card-fact-v">{KIND_LABEL[site.kind]}{site.rover_name ? ` · ${site.rover_name}` : ""}</div></div>
                    <div className="vt-card-fact"><div className="vt-card-fact-l">Outcome</div><div className="vt-card-fact-v">{OUTCOME_LABEL[site.outcome]}</div></div>
                  </>
                )}
                <div className="vt-card-fact"><div className="vt-card-fact-l">Coordinates</div><div className="vt-card-fact-v">{site.lat.toFixed(4)}°, {site.lon.toFixed(4)}°E</div></div>
                <div className="vt-card-fact">
                  <div className="vt-card-fact-l">Hemisphere</div>
                  <div className="vt-card-fact-v">{site.near_side ? "near side" : "FAR SIDE"}</div>
                </div>
              </div>
              {/* PROVENANCE ROW — every displayed number carries where it came
                  from and how well it is known (PREMIUM EXPERIENCE STANDARD (c)). */}
              <p style={{ fontSize: 10.5, lineHeight: 1.45, color: "var(--text-tertiary)", margin: "8px 0 2px" }}>
                {site.coord_confidence === "surveyed_lro"
                  ? `Position: hardware located in LRO/LROC imagery${site.uncertainty_m != null ? ` (±${site.uncertainty_m} m)` : ""}.`
                  : site.coord_confidence === "published_precise"
                    ? `Position: published${site.uncertainty_m != null ? ` with a stated ±${site.uncertainty_m} m` : ""} — not located in imagery.`
                    : site.coord_confidence === "catalogued"
                      ? "Position: mission-era tracking solution, kilometre-scale. This craft has never been found in imagery — the marker is a REPORTED position."
                      : `Position: impact region only${site.uncertainty_deg != null ? `, ±~${site.uncertainty_deg}° (roughly ${Math.round(site.uncertainty_deg * 30)} km)` : ""} — the crater has never been located.`}
                {site.attribution_certain === false
                  ? " The identification of this feature with this mission is LIKELY, not proven."
                  : ""}
              </p>
              <p style={{ fontSize: 11, lineHeight: 1.45, color: "var(--text-secondary)", margin: "6px 0 4px" }}>{site.note}</p>
              <p style={{ fontSize: 10, lineHeight: 1.4, color: "var(--text-tertiary)", margin: 0 }}>
                {/* only the six Apollo ids have a NAC strip — nothing else may
                    imply ~0.5 m/px detail we do not stream for it */}
                {APOLLO_SITE_IDS.includes(site.id as any) ? APOLLO_IMAGERY_NOTE : NON_APOLLO_IMAGERY_NOTE}
                {site.crew ? " Farthest-from-LM is the documented farthest point, never a path length." : ""}
              </p>
              {site.hardware && site.hardware.length > 0 && (
                <p style={{ fontSize: 10, lineHeight: 1.4, color: "var(--text-tertiary)", margin: "6px 0 0" }}>
                  Also surveyed here: {site.hardware.map((hw) =>
                    `${hw.label} ${hw.lat.toFixed(4)}°, ${hw.lon.toFixed(4)}°E${hw.uncertainty_m != null ? ` (±${hw.uncertainty_m} m)` : ""}`).join(" · ")}.
                  {" "}Separate surveyed points — no route is drawn between them.
                </p>
              )}
              <a href={site.source_url} target="_blank" rel="noreferrer"
                 style={{ fontSize: 10.5, display: "inline-block", marginTop: 6 }}>
                Source for this coordinate ↗
              </a>
              {APOLLO_SITE_IDS.includes(site.id as any) && (
                <a href={lrocFeaturedUrl(site.id)} target="_blank" rel="noreferrer"
                   style={{ fontSize: 10.5, display: "block", marginTop: 4 }}>
                  LROC NAC imagery of this site (hardware + tracks visible) ↗
                </a>
              )}
            </div>
          </div>
        );
      })()}

      {/* Detail card — side card on desktop, bottom sheet on phone */}
      {satFollowing && (
        // O6 follow tools (human-requested): minimizable cluster — re-lock
        // the camera on the object, zoom in/out AROUND it, toggle the exact
        // ground spot it's passing over.
        <div ref={satToolsRef} className={`vt-sat-tools${satToolsMin ? " vt-sat-tools-min" : ""}`}
             title="Drag anywhere to move"
             onPointerDown={onToolsDown} onPointerMove={onToolsMove}
             onPointerUp={onToolsUp} onPointerCancel={onToolsUp}>
          <span className="vt-sat-tools-grip" aria-hidden>⠿</span>
          <button className="vt-icon-btn" aria-label={satToolsMin ? "Expand satellite tools" : "Minimize satellite tools"}
                  onClick={() => setSatToolsMin(!satToolsMin)}>
            {satToolsMin ? <ChevronRight size={14} /> : <ChevronLeft size={14} />}
          </button>
          {!satToolsMin && (
            <>
              <button className={`vt-satfinder-chip${satLockMode === "sat" ? " vt-satfinder-chip-on" : ""}`}
                      title="Pin the camera to the CRAFT — rotate/tilt/zoom orbit it while it stays centered, until unpressed"
                      onClick={() => {
                        const f = satFollowRef.current;
                        const next = satLockMode === "sat" ? null : "sat";
                        if (f) f.lockMode = next;
                        setSatLockMode(next);
                      }}>
                ◉ sat lock
              </button>
              <button className={`vt-satfinder-chip${satLockMode === "ground" ? " vt-satfinder-chip-on" : ""}`}
                      title="Pin the camera to the point on the ground below it (a drag releases)"
                      onClick={() => {
                        const f = satFollowRef.current;
                        const next = satLockMode === "ground" ? null : "ground";
                        if (f) f.lockMode = next;
                        setSatLockMode(next);
                      }}>
                ⌖ ground lock
              </button>
              <button className="vt-satfinder-chip" title="Zoom in on the object"
                      onClick={() => {
                        const t = followTarget(satLayerRef.current?.getPositions() ?? null, satFollowRef.current?.index ?? -1);
                        const m = mapRef.current;
                        camApproachRef.current = null; // ± takes zoom back from a guided approach
                        if (t && m) try { m.easeTo({ center: [t.lonDeg, t.latDeg], zoom: Math.min((m.getZoom() ?? 0) + 1, 9), duration: 500 }); } catch {}
                      }}>
                +
              </button>
              <button className="vt-satfinder-chip" title="Zoom out"
                      onClick={() => {
                        const t = followTarget(satLayerRef.current?.getPositions() ?? null, satFollowRef.current?.index ?? -1);
                        const m = mapRef.current;
                        camApproachRef.current = null; // ± takes zoom back from a guided approach
                        if (t && m) try { m.easeTo({ center: [t.lonDeg, t.latDeg], zoom: Math.max((m.getZoom() ?? 0) - 1, 1.2), duration: 500 }); } catch {}
                      }}>
                −
              </button>
              <button className={`vt-satfinder-chip${showNadir ? " vt-satfinder-chip-on" : ""}`}
                      title="Mark the exact ground point the object is passing over"
                      onClick={() => setShowNadir(!showNadir)}>
                ⌖ ground spot
              </button>
            </>
          )}
        </div>
      )}
      {/* (the separate ephemeris inspect overlay + its chrome are DELETED —
          human 2026-07-19 Space View brief FIX 2: inspect IS the map; no
          on-screen methodology essay; honesty lives in the card's chips) */}
      {detail && detailMin && (
        // O6 minimize (human-requested): the card collapses to a pill so the
        // globe shows through — the focus/follow keeps running underneath;
        // click the pill to restore, ✕ still ends everything.
        <div ref={detailCardRef} className="vt-site-card vt-site-card-min" role="dialog" aria-label={detail.title}
             style={{ cursor: cardLocked ? "default" : "grab", touchAction: "none" }}
             {...cardDrag}>
          <span className="vt-card-grip" aria-hidden>⠿</span>
          <button className="vt-site-card-restore" onClick={() => setDetailMin(false)}
                  aria-label="Restore details">
            {detail.title}
          </button>
          <button className={`vt-icon-btn vt-lock-btn${cardLocked ? " on" : ""}`} aria-pressed={cardLocked}
                  aria-label={cardLocked ? "Unlock card position" : "Lock card position"}
                  title={cardLocked ? "Position locked — click to unlock" : "Lock position"}
                  onClick={toggleCardLock}>
            {cardLocked ? <Lock size={13} /> : <LockOpen size={13} />}
          </button>
          <button className="vt-icon-btn" aria-label="Close details"
                  onClick={() => { setDetail(null); setDetailMin(false); clearTrail(); stopSatFocusRef.current?.(); }}>
            <X size={15} />
          </button>
        </div>
      )}
      {detail && !detailMin && (
        <div ref={detailCardRef}
             className={`vt-site-card${!detailsOpen ? " vt-card-closed" : ""}`}
             role="dialog" aria-label={detail.title}>
          {/* phone bottom-sheet drag handle (design 1c/1d): tap or drag up =
              expand, drag down = collapse then dismiss. display:none ≥768px. */}
          <button className="vt-card-handle" aria-label={detailsOpen ? "Collapse details sheet" : "Expand details sheet"}
                  onPointerDown={onHandleDown} onPointerUp={onHandleUp} onPointerCancel={onHandleUp}>
            <i aria-hidden />
          </button>
          <div className="vt-site-card-head" style={{ cursor: cardLocked ? "default" : "grab", touchAction: "none" }}
               title={cardLocked ? "Position locked" : "Drag to move · double-click to reset · spot is remembered"}
               {...cardDrag}>
            <span className="vt-card-grip" aria-hidden>⠿</span>
            <div style={{ flex: "1 1 auto", minWidth: 132 }}>
              <div className="vt-site-card-title" style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <span title={detail.title}
                      style={{ minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {detail.title}
                </span>
                {detail.kind === "aircraft" && (() => {
                  // DATA-STATE BADGE (human 2026-07-22: "have the adsb on the
                  // card that blinks show the state of the data"): the dot
                  // was always a green pulse regardless of freshness. Now it
                  // reads the last-fix age (freshTick re-evaluates every 10s):
                  //   live  (<90s)   green pulse — receiving fresh positions
                  //   stale (<15min) amber, shows the age — feed lagging
                  //   lost  (≥15min) grey, shows the age — coverage gap /
                  //                  aircraft stopped transmitting (the same
                  //                  break the timeline greys out)
                  void freshTick;
                  const ageS = detail.trailLastT ? Math.floor(Date.now() / 1000 - detail.trailLastT) : null;
                  const state = ageS == null ? "wait" : ageS < 90 ? "live" : ageS < 900 ? "stale" : "lost";
                  const title = state === "live" ? "Live ADS-B — receiving fresh positions"
                    : state === "stale" ? `ADS-B feed lagging — last fix ${formatAge(detail.trailLastT)}`
                    : state === "lost" ? `No ADS-B fix recently — last ${formatAge(detail.trailLastT)} (a coverage gap, or the aircraft stopped transmitting)`
                    : "Waiting for the first ADS-B fix";
                  return (
                    <span className={`vt-flight-badge vt-flight-badge-${state}`} title={title}>
                      <span className="dot" />ADS-B
                    </span>
                  );
                })()}
              </div>
              <div className="vt-site-card-cat">
                {detail.freshSeedSec != null ? (() => {
                  // ARCHIVE aircraft card: freshness DERIVED per render (the
                  // 10 s freshTick + every live fix) — never frozen at click
                  void freshTick;
                  const newest = Math.max(detail.trailLastT ?? 0, detail.freshSeedSec ?? 0);
                  return `${detail.subtitle} · ${aircraftFreshnessClause(newest || null, Date.now())}`;
                })() : detail.subtitle}
              </div>
            </div>
            <div className="vt-card-head-actions">
            <button className="vt-icon-btn" data-vt-scale-down aria-label="Shrink card"
                    title="Smaller (size is remembered)" onClick={() => bumpCardScale(-1)}>
              <ZoomOut size={14} />
            </button>
            <button className="vt-icon-btn" data-vt-scale-up aria-label="Enlarge card"
                    title="Bigger (size is remembered)" onClick={() => bumpCardScale(1)}>
              <ZoomIn size={14} />
            </button>
            <button className={`vt-icon-btn vt-lock-btn${cardLocked ? " on" : ""}`} aria-pressed={cardLocked}
                    aria-label={cardLocked ? "Unlock card position" : "Lock card position"}
                    title={cardLocked ? "Position locked — click to unlock" : "Lock position"}
                    onClick={toggleCardLock}>
              {cardLocked ? <Lock size={14} /> : <LockOpen size={14} />}
            </button>
            <button className="vt-icon-btn" aria-label="Minimize details"
                    onClick={() => setDetailMin(true)}>
              <Minus size={17} />
            </button>
            <button className="vt-icon-btn" aria-label="Close details"
                    onClick={() => { setDetail(null); clearTrail(); stopSatFocusRef.current?.(); }}>
              <X size={17} />
            </button>
            </div>
          </div>
          {/* ONE row of stat chips — the whole default card (design 1a) */}
          {detail.stats && detail.stats.length > 0 && (
            <div className="vt-card-stats">
              {/* an FAA airport's chips: delays shortened and no repeat of the subtitle's event, so no value is cut
                  (lib/faaAirports.ts faaCardStats); every other card kind is unchanged */}
              {(detail.kind === "faaairport" ? faaCardStats(detail.stats) : detail.stats.slice(0, 4)).map((s) => (
                <div key={s.label} className="vt-card-stat">
                  <span className="vt-card-stat-l">{s.label}</span>
                  <span className="vt-card-stat-v">{s.value}</span>
                </div>
              ))}
            </div>
          )}
          {/* FLIGHT CARD (handoff §2): live 2×2 grid — values are DOM-ref
              updated on every glide tick / poll / scrub from the ONE flight
              clock (never stale click-time snapshots), through the units
              formatters (kt and fpm stay domain-fixed). */}
          {detail.kind === "aircraft" && (
            <div className="vt-flight-grid" ref={flightGridRef}>
              <div><div className="lbl">ALT MSL</div><div className="val" data-flight-stat="alt">—</div></div>
              <div><div className="lbl">ALT AGL</div><div className="val" data-flight-stat="agl">—</div></div>
              <div><div className="lbl">GND SPD</div><div className="val" data-flight-stat="gs">—</div></div>
              <div><div className="lbl">VERT SPD</div><div className="val" data-flight-stat="vs">—</div></div>
            </div>
          )}
          {/* plane-tracking T3 (2026-08-08): watch toggle + archived trips.
              wlTick re-renders on watchlist mutation from anywhere. */}
          {detail.kind === "aircraft" && detail.trailId && (() => {
            void wlTick;
            const hex = String(detail.trailId);
            const watched = isWatched(getWatchlist(), hex);
            return (
              <div className={`vt-card-trips${cardTrips && cardTrips.hex === hex.toLowerCase() && !cardTrips.error && cardTrips.trips.length > 0 ? " vt-card-trips-list" : ""}`}
                   data-testid="plane-watch-trips">
                {/* watch + replay share one row: the card grows by nothing */}
                <div className="vt-card-trips-actions">
                <button
                  className={`vt-satfinder-chip${watched ? " vt-satfinder-chip-on" : ""}`}
                  onClick={() => {
                    if (watched) unwatchPlane(hex);
                    else watchPlane({ hex, callsign: detail.title.replace(/^✈ /, ""), reg: detail.facts?.find((f) => f.label === "Reg")?.value || null, type: detail.facts?.find((f) => f.label === "Aircraft")?.value || null });
                  }}>
                  {watched ? "★ Watched — tap to remove" : "☆ Watch this plane"}
                </button>
                {(() => {
                  // "Replay this flight" (2026-12-08): the flight the card's trail read returned,
                  // opened in the Time Machine on its range with this plane's track focused.
                  // Until that read lands there is no control; with no flight it is disabled and says why.
                  const tf = detail.trailFlight && detail.trailFlight.id === hex.toLowerCase() ? detail.trailFlight : null;
                  if (!tf) return null;
                  const ask = flightReplayAsk(hex, tf, Date.now() / 1000);
                  return (
                    <button className="vt-satfinder-chip vt-replay-flight-chip" data-vt-replay-flight disabled={!ask.ok}
                            title={ask.ok ? `Open the Time Machine on this flight (${ask.fixes} archived positions${ask.inProgress ? ", still flying" : ""})` : ask.reason}
                            onClick={() => {
                              if (!ask.ok) return;
                              const res = openReplay(ask.ask);
                              if (!res.ok) { console.warn(`[replay flight] refused: ${res.error}`); return; }
                              // the card folds to its pill so the replay is on screen (the pill restores it)
                              setDetailMin(true);
                            }}>
                      {ask.ok ? "▶ Replay this flight" : ask.reason}
                    </button>
                  );
                })()}
                </div>
                {!cardTrips && /^[0-9a-f]{6}$/i.test(hex) && (
                  <span className="vt-card-trips-note" data-testid="trips-loading">loading trip history — the first read scans 30 days of our archive and can take a minute</span>
                )}
                {cardTrips && cardTrips.hex === hex.toLowerCase() && (
                  cardTrips.error ? (
                    <span className="vt-card-trips-note" data-testid="trips-unavailable">
                      trip history unavailable right now (the 30-day archive scan failed or timed out)
                      <button className="vt-card-trips-retry" onClick={() => setTripsRetry((n) => n + 1)}>retry</button>
                    </span>
                  ) : cardTrips.trips.length === 0 ? (
                    <span className="vt-card-trips-note">no archived flights in the last 30 days (raw-fix retention window)</span>
                  ) : (
                    <div className="vt-trips-list">
                      {/* QC-2 (2026-08-11): FLIGHTS only — "a plane could get
                          turned on and just taxi... that is not a flight".
                          Ground logs collapse into one honest count line. */}
                      <span className="vt-legend-note">Flights — our own archive, last 30 days ({cardTrips.trips.filter((t: any) => t.is_flight !== false).length}):</span>
                      {cardTrips.trips.filter((t: any) => t.is_flight !== false).slice(0, 8).map((t: any) => {
                        const d0 = new Date(t.start_t * 1000);
                        const durMin = Math.round(t.duration_s / 60);
                        const on = tripReplay === t.start_t;
                        return (
                          <button key={t.start_t}
                                  className={`vt-satfinder-chip${on ? " vt-satfinder-chip-on" : ""}`}
                                  title={`${t.quality ? `[${String(t.quality).replace(/_/g, " ")}] ${t.quality_basis || ""} · ` : ""}${t.fixes} archived fixes · ${(t.callsigns || []).join("/") || "no callsign"} · durations are lower bounds (thinned sampling)`}
                                  onClick={() => {
                                    setTripReplay(on ? null : t.start_t);
                                    if (!on && Array.isArray(t.bbox) && t.bbox.length === 4) {
                                      // 2026-08-11 directive: a past log zooms to WHERE the
                                      // flight happened, then the curtain draws there. maxZoom
                                      // keeps short hops from slamming to street level; follow
                                      // works during replay exactly like live (same clock rig).
                                      try {
                                        mapRef.current?.fitBounds(
                                          [[t.bbox[0], t.bbox[1]], [t.bbox[2], t.bbox[3]]],
                                          { padding: 90, duration: 1200, maxZoom: 11 },
                                        );
                                      } catch { /* bad bbox — replay still loads */ }
                                    }
                                    void showTrail("aircraft", hex, on ? undefined : { from: t.start_t, to: t.end_t });
                                  }}>
                            {TRIP_QUALITY_LABEL[String(t.quality)] || ""}{d0.toLocaleString(undefined, { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false })} · {durMin >= 60 ? `${Math.floor(durMin / 60)}h${String(durMin % 60).padStart(2, "0")}` : `${durMin}m`}
                            {t.from_airport?.id && t.to_airport?.id ? ` · ${t.from_airport.id}→${t.to_airport.id}${t.verified ? " ✓" : ""}` : t.max_alt_m != null ? ` · ${fmtMeters(t.max_alt_m)}` : ""}
                          </button>
                        );
                      })}
                      {(() => {
                        const fl = cardTrips.trips.filter((t: any) => t.is_flight !== false);
                        const ground = cardTrips.trips.length - fl.length;
                        return (
                          <>
                            {fl.length > 8 && <span className="vt-legend-note">+{fl.length - 8} older flights within the window</span>}
                            {ground > 0 && <span className="vt-legend-note">+{ground} ground log{ground > 1 ? "s" : ""} (ADS-B on, never flew — not flights)</span>}
                          </>
                        );
                      })()}
                    </div>
                  )
                )}
              </div>
            );
          })()}
          {detail.kind === "aircraft" && flightProfile && (
            <button
              className={`vt-flight-follow${flightFollow ? " on" : ""}`}
              aria-pressed={flightFollow}
              data-vt-flight-follow
              onClick={() => {
                const v = !flightFollowRef.current;
                flightFollowRef.current = v;
                setFlightFollow(v);
                // taking the aircraft camera releases a satellite lock
                if (v) { try { stopSatFocusRef.current?.(); } catch {} }
              }}>
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4">
                <circle cx="12" cy="12" r="3" /><path d="M12 2v4M12 18v4M2 12h4M18 12h4" />
              </svg>
              Follow aircraft
            </button>
          )}
          {/* planned-route toggle + provenance (FILED/PREDICTED, route,
              deviation, plan age) — components/PlannedRoute.tsx */}
          {detail.kind === "aircraft" && plannedRoute.row}
          {/* how the filed plan changed (versions, changes, off-route) — components/PlanChanges.tsx;
              rendered only when there is a change to show */}
          {detail.kind === "aircraft" && planChanges.row}
          {/* an FAA airport: ground stops and delay programs, restrictions, runways and rates from the FAA's
              traffic-management feed — components/AirportTraffic.tsx */}
          {detail.kind === "faaairport" && airportTraffic.row}
          {/* instrument procedures: filed DP/STAR, suggested approaches, CIFP
              path + georeferenced plate — components/FlightProcedures.tsx */}
          {detail.kind === "aircraft" && flightProcedures.row}
          {/* what the aircraft itself broadcasts: autopilot, selected
              altitude/heading, QNH, air data (components/IntentStatus.tsx) */}
          {detail.kind === "aircraft" && Date.now() - selectedIntentAtRef.current <= 30_000
            && <IntentStatusRow intent={selectedIntent} />}
          {/* runway state, inferred (components/RunwayStatus.tsx) */}
          {detail.kind === "aircraft" && runwayStatus.row}
          {/* published ATC frequencies for the fix (components/AtcFrequencies.tsx) */}
          {detail.kind === "aircraft" && runwayStatus.atcRow}
          {/* live-trail freshness — honesty machinery stays on the COMPACT
              card (PREMIUM EXPERIENCE STANDARD: every number visibly carries
              freshness), never buried behind the expander */}
          {detail.trailLastT != null && (
            <p className="vt-card-fresh">
              <span className="vt-trail-freshness" data-testid="trail-freshness" data-tick={freshTick}>
                last position {formatAge(detail.trailLastT)}
              </span>
            </p>
          )}
          {/* the plane keeps moving between fixes; once the last real fix is
              over 30 s old the card says the drawn position is an estimate,
              and past 2 min that it is held (lib/air/planeMotion.ts) */}
          {detail.kind === "aircraft" && planeNote && (
            <p className="vt-card-fresh" style={{ paddingTop: 4 }}>
              <span data-testid="plane-estimate">{planeNote}</span>
            </p>
          )}
          {/* actions + source tag — always visible without scrolling */}
          {((detail.actions && detail.actions.length > 0) || detail.sourceTag) && (
            <div className="vt-card-actions">
              {(detail.actions ?? []).map((a) => (
                <button key={a.label}
                        className={`vt-card-actbtn${a.primary ? " vt-card-actbtn-primary" : ""}`}
                        onClick={a.run}>
                  {a.label}
                </button>
              ))}
              {detail.sourceTag && <span className="vt-card-srctag">{detail.sourceTag}</span>}
            </div>
          )}
          <button className="vt-card-details-toggle" aria-expanded={detailsOpen}
                  onClick={() => setDetailsOpen((v) => !v)}>
            {detailsOpen ? "DETAILS ▴" : "DETAILS ▾"}
          </button>
          {detailsOpen && (
          <div className="vt-card-detbody om-sb">
          {detail.facts && detail.facts.length > 0 && (
            <div className="vt-card-facts">
              {detail.facts.map((f) => (
                <div key={f.label} className="vt-card-fact">
                  <div className="vt-card-fact-l">{f.label}</div>
                  <div className="vt-card-fact-v">{f.value}</div>
                </div>
              ))}
            </div>
          )}
          <p className="vt-site-card-body" style={{ whiteSpace: "pre-line" }}>{detail.body}</p>
          {detail.imagery && (
            <div className="vt-site-imagery" data-testid="site-imagery">
              <img className="vt-site-imagery-img" src={detail.imagery.file}
                   alt={`Latest Sentinel-2 imagery of ${detail.title}`} loading="lazy" />
              <p className="vt-site-card-trail">
                Sentinel-2 imagery · {detail.imagery.date}
                {detail.imagery.cloud_pct != null ? ` · ${Math.round(detail.imagery.cloud_pct)}% scene cloud cover` : ""}
              </p>
              <p className="vt-site-card-trail vt-site-imagery-attr">{detail.imagery.attribution} — RAW display, not a signal.</p>
            </div>
          )}
          {detail.sourceUrl && (
            <a className="vt-site-card-link" href={detail.sourceUrl} target="_blank" rel="noopener noreferrer">
              Source ↗
            </a>
          )}
          {detail.owner && (
            <p className="vt-site-card-trail">Registered: {detail.owner}</p>
          )}
          {detail.timeline && (
            <div>
              <p className="vt-site-card-trail" style={{ fontWeight: 600 }}>Past 7 days within {fmtKm(50)} (own archives):</p>
              {detail.timeline.events.length === 0 && (
                <p className="vt-site-card-trail">No archived alerts, fire detections, or gauge readings.</p>
              )}
              {detail.timeline.events.slice(0, 5).map((ev, i) => (
                <p key={i} className="vt-site-card-trail">
                  {ev.kind === "alert" ? "⚠" : ev.kind === "fire" ? "▲" : "≈"} {ev.label}
                  {ev.severity ? ` · ${ev.severity}` : ""} · {String(ev.t).slice(0, 10)}
                </p>
              ))}
              {(() => {
                const days = Object.keys(detail.timeline.density).sort();
                if (!days.length) return null;
                const a = days.reduce((s, d) => s + (detail.timeline!.density[d].a || 0), 0);
                const v = days.reduce((s, d) => s + (detail.timeline!.density[d].v || 0), 0);
                return (
                  <p className="vt-site-card-trail">
                    Traffic near site: {a.toLocaleString()} aircraft + {v.toLocaleString()} vessel archived points
                    over {days.length} day{days.length > 1 ? "s" : ""}
                  </p>
                );
              })()}
            </div>
          )}
          {detail.dossier && (() => {
            const dos = detail.dossier!;
            const companyNode = dos.graph?.nodes.find((n) => n.type === "company")
              ?? (dos.identity?.type === "company" ? dos.identity : null);
            const edges = dos.graph?.edges || [];
            const insiderEdges = edges.filter((e) => e.type === "insider_of");
            const callsAtEdges = edges.filter((e) => e.type === "calls_at");
            // Defensive `?? []` (not just `dos.graph?.edges`): a malformed or
            // not-yet-shaped response (e.g. a test harness's generic {}
            // fallback for an unfixtured route) must never crash the card.
            const contracts = dos.contracts ?? [];
            const nearestSites = dos.nearest_sites ?? [];
            // LOCATION DOSSIER hazard cross-join (research/location_context_engine.md) —
            // only categories whose layer cache was actually warm (`ready`) render, so
            // a cold cache shows nothing rather than a false "0 nearby" all-clear.
            const hazardSections: Array<{ key: string; label: string; section: DossierHazardSection | undefined }> = [
              { key: "superfund", label: "EPA Superfund (NPL) site", section: dos.hazards?.superfund },
              { key: "water_violators", label: "EPA Clean Water Act chronic violator", section: dos.hazards?.water_violators },
              { key: "pfas", label: "PFAS-detecting water system (EPA UCMR 5)", section: dos.hazards?.pfas },
              { key: "quakes", label: "historical M6+ earthquake", section: dos.hazards?.quakes },
              { key: "nuclear_tests", label: "historical nuclear test", section: dos.hazards?.nuclear_tests },
            ];
            const hazardCats = hazardSections.filter((c) => c.section?.ready && c.section.total_within > 0);
            // The radius toggle (and the "nothing within Xkm" note) only makes
            // sense once the cross-join actually loaded for at least one
            // category — same "cold cache shows nothing" honesty as hazardCats
            // itself, just not collapsed down to zero-hits-only.
            const hazardsReady = hazardSections.some((c) => c.section?.ready);
            // flood_zone is a POINT lookup, not a radius list — render only
            // once ready (mirrors the hazardCats ready-gate above); a
            // ready:true zone:null result (outside NFHL's footprint) is
            // still real content worth showing, not withheld like an
            // empty hazardCats section would be.
            const floodZone = dos.hazards?.flood_zone;
            const showFloodZone = Boolean(floodZone?.ready);
            // cancer_county is the same point-lookup shape as flood_zone —
            // render once ready; a real fips with rate:null (suppressed or
            // outside NCI coverage) is still real content, not withheld.
            const cancerCounty = dos.hazards?.cancer_county;
            const showCancerCounty = Boolean(cancerCounty?.ready && cancerCounty.fips);
            const hasContent = Boolean(companyNode) || insiderEdges.length > 0 || callsAtEdges.length > 0
              || contracts.length > 0 || nearestSites.length > 0 || hazardsReady || showFloodZone || showCancerCounty;
            if (!hasContent) return null;
            return (
              <div>
                {companyNode && (
                  <p className="vt-site-card-trail" style={{ fontWeight: 600 }}>
                    Linked ticker: {companyNode.label} (Everything Graph — RAW, no predictive claim)
                  </p>
                )}
                {insiderEdges.length > 0 && (
                  <p className="vt-site-card-trail">
                    {insiderEdges.length} insider{insiderEdges.length > 1 ? "s" : ""} on file
                    (SEC Form 4, our own 30-day archive)
                  </p>
                )}
                {callsAtEdges.length > 0 && (
                  <p className="vt-site-card-trail">
                    {callsAtEdges.reduce((s, e) => s + (e.attrs?.visit_count || 0), 0)} archived port call(s) —
                    our own AIS archive
                  </p>
                )}
                {contracts.length > 0 && (
                  <div>
                    <p className="vt-site-card-trail" style={{ fontWeight: 600 }}>
                      Related federal contracts (USAspending):
                    </p>
                    {contracts.slice(0, 5).map((c, i) => (
                      <p key={i} className="vt-site-card-trail">
                        {c.r || c.tkr || "recipient n/a"} · ${Math.round(c.amt).toLocaleString()}
                        {c.ag ? ` · ${c.ag}` : ""} · {c.rt}
                      </p>
                    ))}
                    {dos.contracts_capped && (
                      <p className="vt-site-card-trail">…more not shown (capped)</p>
                    )}
                  </div>
                )}
                {nearestSites.length > 0 && (
                  <div>
                    <p className="vt-site-card-trail" style={{ fontWeight: 600 }}>Nearest strategic sites:</p>
                    {nearestSites.map((s) => (
                      <p key={s.id} className="vt-site-card-trail">{s.name} · {fmtKm(s.km)}</p>
                    ))}
                  </div>
                )}
                {hazardsReady && (
                  <div>
                    <p className="vt-site-card-trail" style={{ fontWeight: 600 }}>
                      Nearby hazard records ({fmtKm(dos.hazards!.radius_km)} radius — facts only, no risk claim):
                    </p>
                    {detail.dossierAnchor && (
                      <div className="vt-radius-row" role="group" aria-label="Hazard search radius">
                        {HAZARD_RADIUS_PRESETS_KM.map((km) => (
                          <button
                            key={km}
                            type="button"
                            className={`vt-radius-btn${dossierRadiusKm === km ? " active" : ""}`}
                            aria-pressed={dossierRadiusKm === km}
                            onClick={() => {
                              setDossierRadiusKm(km);
                              const a = detail.dossierAnchor!;
                              fetchDossier(detail.dossierKey!, a.entityId, a.lat, a.lon, km);
                            }}
                          >
                            {fmtKm(km)}
                          </button>
                        ))}
                      </div>
                    )}
                    {hazardCats.length === 0 && (
                      <p className="vt-site-card-trail">None on file within this radius — try a larger one above.</p>
                    )}
                    {hazardCats.map((c) => (
                      <div key={c.key}>
                        <p className="vt-site-card-trail">
                          {c.section!.total_within} {c.label}{c.section!.total_within > 1 ? "s" : ""} nearby
                        </p>
                        {c.section!.hits.slice(0, 3).map((h) => (
                          <p key={h.id} className="vt-site-card-trail" style={{ paddingLeft: 8 }}>
                            {h.label} · {fmtKm(h.km, 1)}
                          </p>
                        ))}
                        {c.section!.capped && (
                          <p className="vt-site-card-trail" style={{ paddingLeft: 8 }}>…more not shown (capped)</p>
                        )}
                      </div>
                    ))}
                  </div>
                )}
                {showFloodZone && (
                  <div>
                    <p className="vt-site-card-trail" style={{ fontWeight: 600 }}>FEMA flood zone at this point:</p>
                    {floodZone!.zone ? (
                      <>
                        <p className="vt-site-card-trail">
                          Zone {floodZone!.zone}{floodZone!.subtype ? ` (${floodZone!.subtype})` : ""}
                          {floodZone!.sfha != null ? ` · ${floodZone!.sfha ? "Special Flood Hazard Area" : "not a Special Flood Hazard Area"}` : ""}
                        </p>
                        {floodZone!.meaning && (
                          <p className="vt-site-card-trail" style={{ paddingLeft: 8 }}>{floodZone!.meaning}</p>
                        )}
                        {floodZone!.base_flood_elevation_ft != null && (
                          <p className="vt-site-card-trail" style={{ paddingLeft: 8 }}>
                            Base flood elevation: {floodZone!.base_flood_elevation_ft} ft
                          </p>
                        )}
                      </>
                    ) : (
                      <p className="vt-site-card-trail">Outside FEMA's mapped NFHL footprint (unstudied, not a low-risk claim).</p>
                    )}
                  </div>
                )}
                {showCancerCounty && (
                  <div>
                    <p className="vt-site-card-trail" style={{ fontWeight: 600 }}>
                      County cancer rate — {cancerCounty!.county_name || cancerCounty!.fips}{cancerCounty!.state_code ? `, ${cancerCounty!.state_code}` : ""}:
                    </p>
                    {cancerCounty!.rate ? (
                      <>
                        <p className="vt-site-card-trail">
                          Incidence: {cancerCounty!.rate.incidence_rate != null ? `${cancerCounty!.rate.incidence_rate} per 100,000 (${cancerCounty!.rate.incidence_trend || "trend not stated"})` : "suppressed (fewer than 16 records)"}
                        </p>
                        <p className="vt-site-card-trail">
                          Mortality: {cancerCounty!.rate.mortality_rate != null ? `${cancerCounty!.rate.mortality_rate} per 100,000 (${cancerCounty!.rate.mortality_trend || "trend not stated"})` : "suppressed (fewer than 16 records)"}
                        </p>
                        <p className="vt-site-card-trail" style={{ paddingLeft: 8 }}>
                          COUNTY-LEVEL AGGREGATE — not a claim about this exact point or resident. NCI State Cancer Profiles, 2018-2022.
                        </p>
                      </>
                    ) : (
                      <p className="vt-site-card-trail">No NCI record for this county (outside NCI's US county coverage, e.g. Puerto Rico).</p>
                    )}
                  </div>
                )}
              </div>
            );
          })()}
          {detail.links && detail.links.length > 0 && (
            <div className="vt-site-card-links">
              {detail.links.map((l) => (
                <a key={l.href} href={l.href} target="_blank" rel="noreferrer">
                  {l.label} ↗
                </a>
              ))}
            </div>
          )}
          {detail.trailNote && (
            <p className="vt-site-card-trail">
              Trail: {detail.trailNote}
              {detail.trailLastT != null &&
                " (trail extends live; gaps = coverage/sampling, not necessarily staleness)"}
            </p>
          )}
          </div>
          )}
        </div>
      )}
    </div>
  );
}
