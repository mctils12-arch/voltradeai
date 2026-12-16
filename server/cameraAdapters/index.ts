/**
 * The camera adapter registry — one line per source. Later workers ADD a
 * line here (keep it alphabetical to avoid rebase collisions); everything
 * else (cache, rate limit, still proxy, snapping, client layer) is shared.
 * See ./README.md.
 */
import type { Express } from "express";
import { CameraService, registerCameraRoutes, type CameraAdapter } from "../cameras";
import { caltransAdapter } from "./caltrans";
import { digitrafficFiAdapter } from "./digitraffic_fi";
import { drivebcAdapter } from "./drivebc";
import { ndbcBuoycamAdapter } from "./ndbc_buoycam";
import { usgsAshcamAdapter } from "./usgs_ashcam";

export const CAMERA_ADAPTERS: CameraAdapter[] = [
  caltransAdapter,
  digitrafficFiAdapter,
  drivebcAdapter,
  ndbcBuoycamAdapter,
  usgsAshcamAdapter,
];

/** routes.ts calls this once: GET /api/data/cameras + /api/data/cameras/still/:id.
 *  Catalogs load lazily on the first request (no upstream call at boot). */
export function registerCameras(app: Express): CameraService {
  const svc = new CameraService(CAMERA_ADAPTERS);
  registerCameraRoutes(app, svc);
  return svc;
}
