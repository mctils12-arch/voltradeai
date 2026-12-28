// Wires the space junk layer (lib/orbital/spaceJunkLayer) into the map page:
// switch, row status, the read with its saved copy, the tap and the card.
// Off by default and free when off: nothing is fetched, no worker exists.

import { useEffect, useRef } from "react";
import type { Map as MapLibreMap } from "maplibre-gl";
import { SpaceJunkLayer, fetchJunkOffThread, pickInLayer } from "@/lib/orbital/spaceJunkLayer";
import {
  JUNK_RETRY_MS, JUNK_TTL_MS, centreOn, junkCard, junkStatusNote, nearestPick, type JunkCard, type JunkRecord,
} from "@/lib/orbital/spaceJunk";
import { propagate } from "@/lib/orbital/propagate";
import { simNow } from "@/lib/celestial/simClock";
import { catalogPlan, idbGetCatalog, idbSetCatalog } from "@/lib/orbital/gpCache";
import type { SatLayer } from "@/lib/orbital/satLayer";
import type { GpRecord, SatcatRecord } from "@/lib/orbital/tle";
import { runResilientLoad } from "@/lib/resilientLoad";
import { cameraAltitudeKmFromMap, type LodEnvelope } from "@/lib/lod";
import { fmtKm } from "@/lib/units";

const ID = "space_junk";
const CACHE_KEY = "gp:junk";
/** the satellites layer's envelope, until the registry's own arrives */
const LOD_FALLBACK: LodEnvelope = { camMinKm: 100, fadeBandKm: 150 };

type Ref<T> = { readonly current: T };
type Status = "off" | "loading" | "active" | "error";
type Point = { x: number; y: number };
type MapClick = { point: Point; originalEvent?: MouseEvent & { __vtAirClaim?: boolean; __vtFeatClaim?: boolean } };

// kept for the page's life, so switching off and on costs nothing
let held: { at: number; recs: JunkRecord[] } | null = null;

/** The list to draw: held, then saved, then CelesTrak; an old list when CelesTrak fails. */
async function loadJunk(signal: AbortSignal): Promise<{ at: number; recs: JunkRecord[]; stale: boolean }> {
  // prod-inert seam, like __vtOrbitalGpFixture: the visual harness has no network
  const fixture = (window as unknown as { __vtSpaceJunkFixture?: JunkRecord[] }).__vtSpaceJunkFixture;
  if (fixture?.length) return { at: Date.now(), recs: fixture, stale: false };
  if (!held) {
    const saved = await idbGetCatalog<JunkRecord[]>(CACHE_KEY);
    if (saved?.data.length) held = { at: saved.at, recs: saved.data };
  }
  if (held && catalogPlan(Date.now(), held.at, JUNK_TTL_MS) === "use-cached") return { ...held, stale: false };
  try {
    const recs = await fetchJunkOffThread(signal);
    held = { at: Date.now(), recs };
    void idbSetCatalog(CACHE_KEY, recs, held.at);
    return { ...held, stale: false };
  } catch (e) {
    if (held && !signal.aborted) return { ...held, stale: true };
    throw e;
  }
}

export interface UseSpaceJunkArgs {
  mapRef: Ref<MapLibreMap | null>;
  mapReady: boolean;
  enabled: boolean;
  lod: LodEnvelope | null | undefined;
  setStatus: (id: string, status: Status, count?: number, note?: string) => void;
  openCard: (card: JunkCard) => void;
  /** the open card's kind: the mark and the orbit line end with the card */
  cardKind: string | null;
  registryRef: Ref<Map<string, unknown>>;
  satLayerRef: Ref<SatLayer | null>;
  satGpRef: Ref<GpRecord[] | null>;
  /** set while a satellite is followed: its open card must survive stray taps */
  satFollowRef: Ref<unknown>;
  satcat: { row: (noradId: number) => SatcatRecord | null; state: () => "loading" | "ready" | "error"; ensure: () => Promise<void> };
}

/** Returns "is this tap the junk layer's?", which the satellites' own click asks first. */
export function useSpaceJunk(a: UseSpaceJunkArgs): Ref<(p: Point) => boolean> {
  const args = useRef(a);
  args.current = a;
  const layerRef = useRef<SpaceJunkLayer | null>(null);
  const hitRef = useRef<(p: Point) => { index: number; altMeters: number } | null>(() => null);
  const ownsRef = useRef((p: Point) => hitRef.current(p) != null);

  useEffect(() => {
    const map = a.mapRef.current;
    if (!map || !a.mapReady) return;
    const status = (s: Status, n?: number, note?: string) => args.current.setStatus(ID, s, n, note);
    if (!a.enabled) { status("off"); return; }

    const lod = () => args.current.lod ?? LOD_FALLBACK;
    let list = { at: 0, stale: false };
    const layer = new SpaceJunkLayer(map, {
      lod,
      registry: args.current.registryRef.current,
      onShown: (shown, hidden) => status("active", shown, hidden
        ? `hidden this close to the ground, back above ~${fmtKm(lod().camMinKm ?? 0)}`
        : junkStatusNote(layer.records(), shown, Date.now() - list.at, list.stale)),
    });
    layerRef.current = layer;
    status("loading", undefined, "reading orbits from CelesTrak…");
    const stop = runResilientLoad(
      async (signal) => {
        const got = await loadJunk(signal);
        if (signal.aborted) return;
        list = got;
        layer.setRecords(got.recs);
      },
      () => { if (!layer.records().length) status("error", undefined, "CelesTrak is not answering. Trying again by itself."); },
      { timeoutMs: 60_000, repollMs: JUNK_TTL_MS, backoff: JUNK_RETRY_MS },
    );

    const tolerance = window.matchMedia?.("(pointer: coarse)").matches ? 14 : 8;
    // a followed satellite keeps its open card from stray taps; once that card is closed, junk is tappable again
    const followedCardOpen = () => args.current.satFollowRef.current != null && args.current.cardKind === "satellite";
    hitRef.current = (p) => followedCardOpen() ? null : nearestPick(
      (px) => layer.pick(p.x, p.y, px),
      (px) => pickInLayer(args.current.satLayerRef.current, args.current.satGpRef.current, map, p.x, p.y, px),
      tolerance,
    );
    const onClick = (e: MapClick) => {
      const oe = e.originalEvent;
      if (oe?.__vtAirClaim) return; // a plane won this tap
      const hit = hitRef.current(e.point);
      const r = hit && layer.records()[hit.index];
      if (!hit || !r) return;
      if (oe) oe.__vtFeatClaim = true;
      layer.select(hit.index);
      // a click brings what it opened to the middle and holds nothing; a followed satellite keeps its camera
      const to = args.current.satFollowRef.current ? null : centreOn(propagate(r, simNow()), cameraAltitudeKmFromMap(map as never), map.getPitch());
      if (to) map.easeTo({ center: to, duration: 700 });
      const live = { altKm: hit.altMeters / 1000, nowMs: Date.now() };
      const show = () => {
        const { satcat, openCard } = args.current;
        openCard(junkCard(r, layer.records(), live, satcat.row(r.noradId), satcat.state()));
      };
      const { satcat } = args.current;
      if (satcat.row(r.noradId)) { show(); return; }
      // launch date, owner and radar size are a separate 7 MB list, read on the first tap
      const more = satcat.ensure();
      show();
      void more.then(() => {
        if (layerRef.current === layer && args.current.cardKind === ID && layer.selectedId() === r.noradId) show();
      });
    };
    map.on("click", onClick as never);
    return () => {
      map.off("click", onClick as never);
      hitRef.current = () => null;
      stop();
      layerRef.current = null;
      layer.dispose();
    };
    // everything else is read through `args`, so a re-render never restarts the layer
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [a.enabled, a.mapReady]);

  useEffect(() => {
    if (a.cardKind !== ID) layerRef.current?.select(-1);
  }, [a.cardKind]);

  return ownsRef;
}
