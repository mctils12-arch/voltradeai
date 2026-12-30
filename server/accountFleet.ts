// ACCOUNT FLEET (owner, 2026-12-29: "a feature where you can do fleet tracking ... displayed on the
// map and have all the overlays"). One saved list of planes per account, and where each one is now.
//
// ONE LIST, NOT TWO. For the site's owner the fleet IS the list tracked 24/7 (trackedPlanes.ts), which
// the plane page already shows: adding here adds there. Everyone else has a list of their own in the
// accounts database. It is sent to that account alone and goes when the account is deleted
// (accountProfile.ts).
//
// COST. A read is a table look-up plus one look at the snapshot in memory per plane. Nothing is asked
// of a provider and no archive file is read; past flights keep their own route
// (GET /api/data/aircraft/fleet?tails=), which the page asks far less often.
//
// Community ADS-B only. No FAA flight plan is in this answer.
import type { Database as DatabaseType } from "better-sqlite3";
import type { Express, Request, Response } from "express";
import type { Account } from "./accountSession";
import { fleetLive, type FleetLive } from "./aircraftTrackData";
import type { AircraftLiveLookup } from "./globalAircraft";
import { TRACKED_CAP, normalizeReg, type TrackedPlane } from "./trackedPlanes";

export const FLEET_CAP = TRACKED_CAP;
export const FLEET_TABLE = `CREATE TABLE IF NOT EXISTS account_planes (
  user_id INTEGER NOT NULL, reg TEXT NOT NULL, added_at INTEGER NOT NULL, PRIMARY KEY (user_id, reg))`;

export interface FleetPlane {
  reg: string; hex: string | null; type: string | null; added_at: number;
  live: FleetLive | null;
  /** the tracked list's own last fix; null for a list that is not tracked 24/7 */
  last_seen: number | null; last_pos: { la: number; lo: number } | null;
}
type Change = "ok" | "full";
interface SavedPlane { reg: string; added_at: number; hex?: string | null; last_seen?: number | null; last_pos?: { la: number; lo: number } | null }

export interface AccountFleetDeps {
  db: DatabaseType;
  accountOf: (req: Request) => Account | null;
  isOwner: (req: Request) => boolean;
  /** the owner's list: the one tracked 24/7 */
  tracked: { list: () => TrackedPlane[]; add: (reg: string) => boolean; remove: (reg: string) => void };
  live: () => AircraftLiveLookup | null;
  hexOf: (reg: string) => string | null;
  now?: () => number;
}

export function registerAccountFleetRoutes(app: Express, d: AccountFleetDeps): void {
  const now = d.now ?? Date.now;
  d.db.prepare(FLEET_TABLE).run();

  const mine = (id: number): SavedPlane[] => d.db.prepare("SELECT reg, added_at FROM account_planes WHERE user_id = ? ORDER BY added_at, reg").all(id) as SavedPlane[];
  const saved = (req: Request, who: Account): SavedPlane[] => (d.isOwner(req) ? d.tracked.list() : mine(who.id));

  const view = (req: Request, who: Account) => {
    const t = now(), lk = d.live();
    const planes = saved(req, who).map((p): FleetPlane => {
      // the registry answers at once; only a tail it doesn't know is looked for among the live rows
      const known = p.hex?.toLowerCase() ?? d.hexOf(p.reg), byReg = known ? null : lk?.byReg(p.reg) ?? null;
      const hex = known ?? byReg?.hex ?? null;
      const at = hex ? lk?.byHex(hex, t) ?? null : null;
      return {
        reg: p.reg, hex, type: at?.row.type ?? null, added_at: p.added_at,
        live: fleetLive(at, t).live,
        last_seen: p.last_seen ?? null, last_pos: p.last_pos ? { la: p.last_pos.la, lo: p.last_pos.lo } : null,
      };
    });
    return { at: t, planes, count: planes.length, cap: FLEET_CAP, tracked_all_day: d.isOwner(req) };
  };

  const signedIn = (handler: (req: Request, res: Response, who: Account) => unknown) => (req: Request, res: Response) => {
    res.set("Cache-Control", "no-store"); // one account's list is not another's
    const who = d.accountOf(req);
    return who ? handler(req, res, who) : res.status(401).json({ error: "Authentication required" });
  };
  const tail = (handler: (req: Request, res: Response, who: Account, reg: string) => unknown) => signedIn((req, res, who) => {
    const reg = normalizeReg(req.params.reg as string);
    return reg ? handler(req, res, who, reg) : res.status(400).json({ error: "That isn't a tail number" });
  });

  // counted and written in one step, so two tabs can't both take the last place
  const add = d.db.transaction((id: number, reg: string): Change => {
    if (d.db.prepare("SELECT 1 FROM account_planes WHERE user_id = ? AND reg = ?").get(id, reg)) return "ok";
    if ((d.db.prepare("SELECT COUNT(*) AS n FROM account_planes WHERE user_id = ?").get(id) as { n: number }).n >= FLEET_CAP) return "full";
    d.db.prepare("INSERT INTO account_planes (user_id, reg, added_at) VALUES (?, ?, ?)").run(id, reg, now());
    return "ok";
  });

  app.get("/api/account/fleet", signedIn((req, res, who) => res.json(view(req, who))));
  app.post("/api/account/fleet/:reg", tail((req, res, who, reg) => {
    const done: Change = d.isOwner(req) ? (d.tracked.add(reg) ? "ok" : "full") : add(who.id, reg);
    return done === "full" ? res.status(409).json({ error: `Your fleet is full (${FLEET_CAP} planes)` }) : res.json(view(req, who));
  }));
  app.delete("/api/account/fleet/:reg", tail((req, res, who, reg) => {
    if (d.isOwner(req)) d.tracked.remove(reg);
    else d.db.prepare("DELETE FROM account_planes WHERE user_id = ? AND reg = ?").run(who.id, reg);
    return res.json(view(req, who));
  }));
}
