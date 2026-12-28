// The Cameras map layer (item 22): one map source for every camera source,
// filtered to the sub-layers (cameras_<source>) the panel has on. The layer
// specs + zoom tiers live in lib/cameras.ts; this file is only the map
// lifecycle so datamap.tsx carries one call. Law IV: declared caps, explicit
// teardown on toggle-off (sources, layers, click handler, poll, open viewers).

import { useEffect, useState } from "react";
import {
  type Camera, type CameraSource, cameraFeatures, coneFeatures, cameraLayerIds, cameraLayerSpecs, cameraLayerId,
  CAMERA_TIERS, rememberCameras, closeAllCameraViewers,
} from "./cameras";
import { pickCamera } from "./cameraWall";
import { attachLayerInteractions } from "./mapInteractions";
import { pollWhenVisible } from "./tabResume";

/** Law IV caps: points are tiny (one symbol each) and stills are never on
 *  the map — only in an open viewer (≤ MAX_VIEWERS). */
export const maxFeatures = 60_000;
/** bytes: one SDF atlas entry pair + clustered point buckets; stills never upload to the map */
export const vramBudget = 8 * 1024 * 1024;

type SetStatus = (id: string, status: "off" | "loading" | "active" | "error", count?: number, note?: string) => void;

// minimal surface of the maplibre map this layer uses
interface CamMap {
  getSource(id: string): unknown;
  addSource(id: string, spec: unknown): void;
  removeSource(id: string): void;
  getLayer(id: string): unknown;
  addLayer(spec: unknown): void;
  removeLayer(id: string): void;
  getCanvas(): HTMLCanvasElement;
  on(type: string, layer: string, fn: (e: unknown) => void): void;
  off(type: string, layer: string, fn: (e: unknown) => void): void;
  easeTo?(o: { center: [number, number]; zoom: number }): void;
}

/** The server answers at once with what it holds and marks a source it is still
 *  fetching; ask again after this long, at most this many times in a row. */
export const CAMERAS_ASK_AGAIN_MS = 6_000;
export const CAMERAS_ASK_AGAIN_MAX = 5;

const IDS = cameraLayerIds();

export function disposeCameraLayers(map: CamMap | null | undefined): void {
  if (!map) return;
  try {
    for (const l of cameraLayerSpecs(IDS).slice().reverse()) if (map.getLayer(l.id)) map.removeLayer(l.id);
    if (map.getSource(IDS.src)) map.removeSource(IDS.src);
    if (map.getSource(`${IDS.src}-cones`)) map.removeSource(`${IDS.src}-cones`);
  } catch (e) {
    console.warn("[cameras] teardown failed", e);
  }
}

let mountedMap: CamMap | null = null;

/** Law IV teardown handle: sources, layers and every open viewer go. */
export const camerasLayer = {
  dispose(): void {
    disposeCameraLayers(mountedMap);
    mountedMap = null;
    closeAllCameraViewers();
  },
};

/** Mount the camera layers while any cameras_<source> sub-layer is on.
 *  Returns the sources' metadata (credit lines) for the viewer host. */
export function useCamerasLayer(
  map: CamMap | null | undefined,
  mapReady: boolean,
  enabledSources: readonly string[],
  setStatus: SetStatus,
): CameraSource[] {
  const [sources, setSources] = useState<CameraSource[]>([]);
  const key = enabledSources.slice().sort().join(",");
  useEffect(() => {
    const want = new Set(key ? key.split(",") : []);
    if (!want.size) {
      mountedMap = map ?? mountedMap;
      camerasLayer.dispose();
      return;
    }
    if (!map || !mapReady) return;
    mountedMap = map;
    for (const s of want) setStatus(cameraLayerId(s), "loading");
    let stop = false;
    let detach = () => {};
    let attached = false;
    let again: ReturnType<typeof setTimeout> | undefined;
    let asked = 0;
    const load = async () => {
      try {
        const r = await fetch(`/api/data/cameras?sources=${encodeURIComponent([...want].join(","))}`);
        const d = await r.json() as { cameras?: Camera[]; sources?: CameraSource[] };
        if (stop) return;
        clearTimeout(again);
        if ((d.sources || []).some((x) => x.refreshing) && asked < CAMERAS_ASK_AGAIN_MAX) { asked++; again = setTimeout(load, CAMERAS_ASK_AGAIN_MS); }
        else asked = 0;
        const cams = (d.cameras || []).filter((c) => want.has(c.source) && Number.isFinite(c.lat) && Number.isFinite(c.lon))
          .slice(0, maxFeatures);
        rememberCameras(cams);
        setSources(d.sources || []);
        const fc = cameraFeatures(cams);
        const cones = coneFeatures(cams);
        const src = map.getSource(IDS.src) as { setData(d: unknown): void } | undefined;
        if (src) {
          src.setData(fc);
          (map.getSource(`${IDS.src}-cones`) as { setData(d: unknown): void } | undefined)?.setData(cones);
        } else {
          map.addSource(IDS.src, {
            type: "geojson", data: fc, cluster: true, clusterMaxZoom: CAMERA_TIERS.clusterMaxZoom, clusterRadius: 48,
          });
          map.addSource(`${IDS.src}-cones`, { type: "geojson", data: cones });
          for (const spec of cameraLayerSpecs(IDS)) map.addLayer(spec);
        }
        if (!attached) {
          attached = true;
          detach = attachLayerInteractions(map as never, IDS.icons, (e: { features?: Array<{ properties?: { id?: string } }> }) => {
            const id = e.features?.[0]?.properties?.id;
            if (id) void pickCamera(id);
          });
          // a tapped cluster count zooms to where it splits (user action, not a map event)
          const offCluster = attachLayerInteractions(map as never, IDS.clusters, (e: { features?: Array<{ properties?: { cluster_id?: number }; geometry?: { coordinates?: [number, number] } }> }) => {
            const f = e.features?.[0];
            const cid = f?.properties?.cluster_id;
            const src = map.getSource(IDS.src) as { getClusterExpansionZoom?(id: number): Promise<number> } | undefined;
            if (cid == null || !src?.getClusterExpansionZoom || !f?.geometry?.coordinates) return;
            void src.getClusterExpansionZoom(cid).then((z) => map.easeTo?.({ center: f.geometry!.coordinates!, zoom: z + 0.5 })).catch(() => undefined);
          });
          const offIcons = detach;
          detach = () => { offIcons(); offCluster(); };
        }
        for (const s of want) {
          const meta = (d.sources || []).find((x) => x.id === s);
          const n = cams.filter((c) => c.source === s).length;
          if (meta?.refreshing && !n && asked) setStatus(cameraLayerId(s), "loading");
          else if (meta?.error && !n) setStatus(cameraLayerId(s), "error", 0, meta.error);
          else setStatus(cameraLayerId(s), "active", n, meta ? `${meta.credit}${meta.error ? " · last-known (source failing)" : ""}` : undefined);
        }
      } catch {
        if (!stop) for (const s of want) setStatus(cameraLayerId(s), "error");
      }
    };
    void load();
    // catalog changes slowly (server TTL 1 h); a 10-min client poll, hidden-tab gated
    const iv = pollWhenVisible(load, 10 * 60_000);
    return () => { stop = true; clearTimeout(again); iv(); detach(); };
  }, [map, mapReady, key, setStatus]);
  return sources;
}
