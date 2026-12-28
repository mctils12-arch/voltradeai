// OWNER ACCESS (2026-12-27, asked for by the owner: "on my account unlimited access
// no restrictions"). While the owner is signed in, the site's own request limits
// (rateLimit.ts, antiScraping.ts) do not apply to the owner's requests.
//
// Who counts as the owner is not decided here: index.ts passes auth.ts's own
// requireOwner, so it is the session row in the database, its 24 h life and the
// owner's account, never an address, a header or a value a visitor can choose.
// The answer is kept beside the request (a WeakSet), not on it, so nothing in a
// request can claim it.
//
// NOT covered, on purpose: everything under /api/auth/ (sign-in, sign-up and reset
// keep every limit they have), limits set by data suppliers, the spend caps on paid
// tiles, the public look-up queue (it guards the server's memory) and API-key tiers.

import type { Request, Response, NextFunction } from "express";

const owners = new WeakSet<object>();
/** Session tokens are 32 random bytes in hex (auth.ts). Anything else is not looked up. */
const SESSION = /(?:^|;)\s*session=([0-9a-f]{64})\s*(?:;|$)/;

type OwnerGate = (req: Request, res: Response, next: NextFunction) => unknown;

/** Did ownerAccess() recognise the signed-in owner on this request? */
export const isOwnerSession = (req: object): boolean => owners.has(req);

/** Asks `requireOwner` about the request's session and remembers a yes. It never
 *  answers the request itself: everyone else goes on, limited as before. */
export function ownerAccess(requireOwner: OwnerGate) {
  // requireOwner refuses through the response; here a refusal only means "not the owner".
  const silent = { status: () => silent, json: () => silent } as unknown as Response;
  return function ownerAccessMw(req: Request, _res: Response, next: NextFunction) {
    const session = SESSION.exec(req.headers.cookie ?? "")?.[1];
    if (session && !req.path.toLowerCase().startsWith("/api/auth")) {
      try {
        requireOwner({ cookies: { session } } as unknown as Request, silent, () => { owners.add(req); });
      } catch (e) {
        console.warn("[owner-access] session look-up failed, limits stay on:", (e as Error)?.message);
      }
    }
    next();
  };
}
