// trackedAccess.ts — whose list the 24/7 tracked planes are (2026-12-28).
//
// The list is the site owner's own. It is sent only to the signed-in owner, and
// only the owner changes it. Everyone else gets an empty list that says why, never
// an error, so a page that reads it keeps working. The tracking itself (the poller,
// its log, the archive) reads the registry on the server and is not touched here.
//
// Who the owner is, is decided by ownerAccess.ts (auth.ts's own check).
import type { NextFunction, Request, Response } from "express";
import { isOwnerSession } from "./ownerAccess";
import { hasPlanePass } from "./planePass";
import { TRACKED_CAP } from "./trackedPlanes";

export const TRACKED_OWNER_NOTE = "The saved planes are shown only to the site's owner, signed in.";
export const TRACKED_FOR_VISITORS = { planes: [], log: null, count: 0, cap: TRACKED_CAP, owner_only: true, note: TRACKED_OWNER_NOTE } as const;

/** the list: the owner's request goes on to the route, and so does one from the owner's phone with a
 *  plane pass (planePass.ts, reading only); everyone else's is answered here */
export function trackedForVisitors<P>(req: Request<P>, res: Response, next: NextFunction): void {
  res.set("Cache-Control", "no-store"); // the owner's answer is not a visitor's
  if (isOwnerSession(req) || hasPlanePass(req)) next(); else res.json(TRACKED_FOR_VISITORS);
}

/** adding and removing */
export function trackedOwnerOnly<P>(req: Request<P>, res: Response, next: NextFunction): void {
  res.set("Cache-Control", "no-store");
  if (isOwnerSession(req)) next(); else res.status(403).json({ error: "Only the site's owner, signed in, can change the saved planes." });
}
