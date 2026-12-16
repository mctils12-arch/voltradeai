/**
 * The camera adapter registry — one line per source. Later workers ADD a
 * line here (keep it alphabetical to avoid rebase collisions); everything
 * else (cache, rate limit, still proxy, snapping, client layer) is shared.
 * See ./README.md.
 */
import type { Express } from "express";
import { CameraService, registerCameraRoutes, type CameraAdapter } from "../cameras";
import { caltransAdapter } from "./caltrans";
import { az511Adapter, ga511Adapter, id511Adapter, nv511Adapter, udot511Adapter } from "./ibi511States";
import { iowaDotAdapter } from "./iowadot";
import { ncdotAdapter } from "./ncdot";
import { ohgoAdapter } from "./ohgo";
import { wsdotAdapter } from "./wsdot";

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
];

/** routes.ts calls this once: GET /api/data/cameras + /api/data/cameras/still/:id.
 *  Catalogs load lazily on the first request (no upstream call at boot). */
export function registerCameras(app: Express): CameraService {
  const svc = new CameraService(CAMERA_ADAPTERS);
  registerCameraRoutes(app, svc);
  return svc;
}
