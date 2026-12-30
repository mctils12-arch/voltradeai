// Wires the space junk layer (lib/orbital/spaceJunkLayer) into the map page:
// switch, row status, the read with its saved copy, the tap and the card.
// Off by default and free when off: nothing is fetched, no worker exists.

import { useEffect, useRef } from "react";
import type { Map as MapLibreMap } from "maplibre-gl";
import { SpaceJunkLayer, fetchJunkOffThread } from "@/lib/orbital/spaceJunkLayer";
import {
  JUNK_RETRY_MS, JUNK_TTL_MS, centreOn, junkCard, junkStatusNote, sameLaunchCount, type JunkCard, type JunkRecord,
} from "@/lib/orbital/spaceJunk";
import { propagate } from "@/lib/orbital/propagate";
import { simNow } from "@/lib/celestial/simClock";
import { catalogPlan, idbGetCatalog, idbSetCatalog } from "@/lib/orbital/gpCache";
import type { SatcatRecord } from "@/lib/orbital/tle";
import { runResilientLoad } from "@/lib/resilientLoad";
import { tellFeedSeen } from "@/lib/feedSeen";
import { cameraAltitudeKmFromMap, type LodEnvelope } from "@/lib/lod";
import { fmtKm } from "@/lib/units";
import { ownPick, registerOwnPicker, type PickedEvent } from "@/lib/tapPick";

const ID = "space_junk";
const CACHE_KEY = "gp:junk";
/** the satellites layer's envelope, until the registry's own arrives */
const LOD_FALLBACK: LodEnvelope = { camMinKm: 100, fadeBandKm: 150 };

type Ref<T> = { readonly current: T };
type Status = "off" | "loading" | "active" | "error";
type MapClick = { originalEvent?: MouseEvent & PickedEvent };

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
    tellFeedSeen(ID, recs);
    held = { at: Date.now(), recs };
    void idbSetCatalog(CACHE_KEY, recs, held.at);
    return { ...held, stale: false };
  } catch (e) {
    if (!signal.aborted) tellFeedSeen(ID, null);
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
  /** a satellite's lock has the camera (or is handing it back): what a tap opened waits for it */
  satCameraHeld: () => boolean;
  satcat: { row: (noradId: number) => SatcatRecord | null; state: () => "loading" | "ready" | "error"; ensure: () => Promise<void> };
}

export function useSpaceJunk(a: UseSpaceJunkArgs): void {
  const args = useRef(a);
  args.current = a;
  const layerRef = useRef<SpaceJunkLayer | null>(null);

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

    // while a satellite has the camera only a tap right on a piece opens it (lib/tapPick.ts decideHeld)
    const unregister = registerOwnPicker(map, ID, { name: "Space junk", near: (p, r, max) => layer.near(p, r, max) });
    let waiting = 0;
    const onClick = (e: MapClick) => {
      const oe = e.originalEvent;
      const index = ownPick(oe, ID);
      const r = index != null && layer.records()[index];
      if (index == null || !r) return; // this tap picked something else
      if (oe) oe.__vtFeatClaim = true;
      layer.select(index);
      // a click brings what it opened to the middle and holds nothing; the camera of a followed satellite eases back
      // onto the ordinary map first
      const centre = () => {
        const to = centreOn(propagate(r, simNow()), cameraAltitudeKmFromMap(map as never), map.getPitch());
        if (to) map.easeTo({ center: to, duration: 700 });
      };
      window.clearInterval(waiting);
      if (!args.current.satCameraHeld()) centre();
      else waiting = window.setInterval(() => {
        if (layer.selectedId() === r.noradId && args.current.satCameraHeld()) return;
        window.clearInterval(waiting);
        if (layer.selectedId() === r.noradId) centre();
      }, 100);
      // written now and again every second while the card is open (lib/liveCard.ts): its height and speed as it flies,
      // and its launch date, owner and radar size once their list (7 MB, read on the first tap) is here
      const siblings = sameLaunchCount(r, layer.records());
      const now = () => propagate(r, simNow());
      const face = () => {
        const { satcat } = args.current;
        return junkCard(r, siblings, { altKm: now()?.altKm ?? null, nowMs: Date.now() }, satcat.row(r.noradId), satcat.state());
      };
      const where = () => { const p = now(); return p && { lon: p.lonDeg, lat: p.latDeg, altM: p.altKm * 1000 }; };
      if (!args.current.satcat.row(r.noradId)) void args.current.satcat.ensure();
      args.current.openCard({ ...face(), refresh: face, where });
    };
    map.on("click", onClick as never);
    return () => {
      map.off("click", onClick as never);
      window.clearInterval(waiting);
      unregister();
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

}
