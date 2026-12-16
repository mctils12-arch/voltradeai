/**
 * The camera adapter registry — one line per source. Later workers ADD a
 * line here (keep it alphabetical to avoid rebase collisions); everything
 * else (cache, rate limit, still proxy, snapping, client layer) is shared.
 * See ./README.md.
 */
import type { CameraAdapter } from "../cameras";
import { caltransAdapter } from "./caltrans";

export const CAMERA_ADAPTERS: CameraAdapter[] = [
  caltransAdapter,
];
