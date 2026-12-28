/**
 * The camera adapter registry — one line per source. Later workers ADD a
 * line here (keep it alphabetical to avoid rebase collisions); everything
 * else (cache, rate limit, still proxy, snapping, client layer) is shared.
 * See ./README.md.
 */
import type { Express } from "express";
import { CameraService, registerCameraRoutes, type CameraAdapter, type KeptCatalogs } from "../cameras";
import { loadSnapshot, saveSnapshot, snapshotDir } from "../derivedSnapshot";
import { caltransAdapter } from "./caltrans";
import { az511Adapter, ga511Adapter, id511Adapter, nv511Adapter, udot511Adapter } from "./ibi511States";
import { iowaDotAdapter } from "./iowadot";
import { ncdotAdapter } from "./ncdot";
import { ohgoAdapter } from "./ohgo";
import { wsdotAdapter } from "./wsdot";
import { digitrafficFiAdapter } from "./digitraffic_fi";
import { drivebcAdapter } from "./drivebc";
import { ndbcBuoycamAdapter } from "./ndbc_buoycam";
import { npsYellowstoneAdapter } from "./nps_yellowstone";
import { usgsAshcamAdapter } from "./usgs_ashcam";
import { usgsRiversAdapter } from "./usgs_rivers";

export const CAMERA_ADAPTERS: CameraAdapter[] = [
  az511Adapter,
  caltransAdapter,
  ga511Adapter,
  id511Adapter,
  iowaDotAdapter,
  ncdotAdapter,
  ohgoAdapter,
  nv511Adapter,
  udot511Adapter,
  wsdotAdapter,
  digitrafficFiAdapter,
  drivebcAdapter,
  ndbcBuoycamAdapter,
  npsYellowstoneAdapter,
  usgsAshcamAdapter,
  usgsRiversAdapter,
];

/** Each source's last good catalog on the data volume, so the first visit after
 *  a release shows the cameras at once (derivedSnapshot.ts: atomic, 7 days at most). */
export function keptCatalogs(dir = snapshotDir()): KeptCatalogs {
  return {
    load: (source) => {
      const copy = loadSnapshot(`cameras_${source}`, dir);
      return copy ? { at: copy.at, cams: (copy.data as { cams?: unknown }).cams } : null;
    },
    save: (source, at, cams) => {
      if (!saveSnapshot(`cameras_${source}`, { at, data: { cams } }, dir)) console.warn(`[cameras] could not keep the ${source} catalog`);
    },
  };
}

/** routes.ts calls this once: GET /api/data/cameras + /api/data/cameras/still/:id.
 *  Catalogs load lazily on the first request (no upstream call at boot). */
export function registerCameras(app: Express): CameraService {
  const svc = new CameraService(CAMERA_ADAPTERS, { kept: keptCatalogs() });
  registerCameraRoutes(app, svc);
  return svc;
}
