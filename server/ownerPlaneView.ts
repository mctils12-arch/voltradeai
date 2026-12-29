// OWNER'S OWN PLANE VIEW (owner, 2026-12-29: "I want to have full access on my account and a
// toggle for it"). Aircraft on the FAA's private list are hidden for everybody
// (hiddenAircraft.ts). This is the one place that may show them, to the owner alone.
//
// LOCKED. Whether the agreement lets the owner's own signed-in view show them is a question to
// the FAA. FAA_ANSWER is null until it has answered, and while it is null the switch cannot be
// turned on, whatever is stored or sent. Changing it is a change to this file, reviewed like
// any other; there is no setting for it.
//
// DIRECTED. The agreement makes one exception: "Except under the direction of the aircraft owner
// or operator". directed.json in the private store is the place for marks whose owner has given
// that direction in writing. It is empty, nothing writes it yet, and even then such an aircraft
// is shown here only, never to anybody else.
//
// NOTHING GETS OUT OF HERE. What the rule takes out of a batch arrives on a channel of its own
// (subscribeWithheldFixes) and is kept in this module's memory, only while it may be shown. No
// store, cache, archive, export, API answer or link of the site reads it. The routes ask auth.ts
// for the owner's session each time (no API key, plane key or operator token is one), answer
// with no-store, and are never copied to the log (accountGuards.ts). Aircraft are named in the
// query and not in the path, because paths are logged.
import fs from "fs";
import path from "path";
import type { Express, Request, RequestHandler, Response } from "express";
import { subscribeWithheldFixes, type FixBatch } from "./aircraftFixBus";
import { encodeRow, ROW_FIELDS, toSnapRow, type SnapRow } from "./globalSnapshot";
import { cleanIdent, industryLadd, privateAircraftDir, writePrivate } from "./industryLadd";

/** The FAA's answer on the owner's own signed-in view: null = none yet, the switch is locked. */
export const FAA_ANSWER: "allowed" | null = null;
export const LOCKED_WHY = "Locked until the FAA has answered whether your own private view may show them.";

export const OWNER_LIVE_MS = 15 * 60_000;
export const OWNER_TRAIL_MS = 12 * 3600_000;
const TRAIL_STEP_MS = 10_000;
const MAX_PLANES = 3_000;

interface Kept { row: SnapRow; trail: Array<[t: number, lon: number, lat: number, altFt: number | null]> }

export class OwnerPlaneView {
  private planes = new Map<string, Kept>();
  private directed: { mark: string; marks: ReadonlySet<string> } = { mark: "", marks: new Set() };
  private on = false;

  constructor(private deps: { answer?: "allowed" | null; dir?: string; now?: () => number } = {}) {
    try { this.on = (JSON.parse(fs.readFileSync(this.file, "utf8")) as { on?: unknown }).on === true; } catch { /* never set: off */ }
  }
  private get dir(): string { return this.deps.dir ?? privateAircraftDir(); }
  private get file(): string { return path.join(this.dir, "owner_view.json"); }
  private get now(): number { return (this.deps.now ?? Date.now)(); }

  locked(): boolean { return (this.deps.answer === undefined ? FAA_ANSWER : this.deps.answer) !== "allowed"; }
  /** on = unlocked and switched on */
  shows(): boolean { return this.on && !this.locked(); }
  /** false when it is locked */
  set(on: boolean): boolean {
    if (on && this.locked()) return false;
    writePrivate(this.file, JSON.stringify({ on }));
    this.on = on;
    if (!on) this.prune();
    return true;
  }

  private directedMarks(): ReadonlySet<string> {
    const f = path.join(this.dir, "directed.json");
    let mark = "";
    try { const s = fs.statSync(f); mark = `${s.mtimeMs}|${s.size}`; } catch { /* none */ }
    if (mark !== this.directed.mark) {
      let marks = new Set<string>();
      if (mark) try {
        const d = JSON.parse(fs.readFileSync(f, "utf8")) as { marks?: Array<{ mark?: unknown; written?: unknown }> };
        // a mark counts only with the day of the written direction beside it
        marks = new Set((d.marks ?? []).filter((m) => typeof m.mark === "string" && /^\d{4}-\d{2}-\d{2}$/.test(String(m.written))).map((m) => cleanIdent(m.mark as string)));
      } catch { console.error("[owner-view] directed.json could not be read: none of its marks count"); }
      this.directed = { mark, marks };
    }
    return this.directed.marks;
  }
  private mayShow(r: Pick<SnapRow, "reg" | "callsign">, all: boolean, marks: ReadonlySet<string>): boolean {
    return all || (!!r.reg && marks.has(cleanIdent(r.reg)));
  }
  private prune(): void {
    const all = this.shows(), marks = this.directedMarks(), cut = this.now - OWNER_TRAIL_MS;
    this.planes.forEach((k, hex) => { if (k.row.seenAt < cut || !this.mayShow(k.row, all, marks)) this.planes.delete(hex); });
  }

  ingest(b: FixBatch): void {
    const all = this.shows(), marks = this.directedMarks();
    if (!all && !marks.size) return;
    for (const a of b.aircraft) {
      const row = toSnapRow(a, b);
      if (!row || !this.mayShow(row, all, marks)) continue;
      const k = this.planes.get(row.hex);
      if (!k) { if (this.planes.size < MAX_PLANES) this.planes.set(row.hex, { row, trail: [[row.seenAt, row.lon, row.lat, row.altFt]] }); continue; }
      if (row.seenAt < k.row.seenAt) continue;
      k.row = { ...row, reg: row.reg ?? k.row.reg };
      const last = k.trail[k.trail.length - 1];
      if (row.seenAt - last[0] >= TRAIL_STEP_MS) k.trail.push([row.seenAt, row.lon, row.lat, row.altFt]);
      const cut = row.seenAt - OWNER_TRAIL_MS;
      while (k.trail.length && k.trail[0][0] < cut) k.trail.shift();
    }
  }

  live(): SnapRow[] {
    this.prune();
    const cut = this.now - OWNER_LIVE_MS;
    return Array.from(this.planes.values()).map((k) => k.row).filter((r) => r.seenAt >= cut);
  }
  one(hex: string): Kept | null { this.prune(); return this.planes.get(hex.toLowerCase()) ?? null; }
  start(): () => void { return subscribeWithheldFixes((b) => this.ingest(b)); }

  state() {
    const l = industryLadd().state();
    return { locked: this.locked(), why: this.locked() ? LOCKED_WHY : null, on: this.shows(), list: { ready: l.ready, reason: l.reason, published: l.published, good_through: l.goodThrough } };
  }
}

export function registerOwnerPlaneRoutes(app: Express, requireOwner: RequestHandler, view: OwnerPlaneView): void {
  const at = "/api/account/private-planes";
  const own: RequestHandler = (_req, res, next) => { res.set({ "Cache-Control": "private, no-store", Vary: "Cookie" }); next(); };
  app.get(`${at}/state`, own, requireOwner, (_req, res) => { res.json(view.state()); });
  app.post(`${at}/state`, own, requireOwner, (req: Request, res: Response) => {
    const on = (req.body as { on?: unknown } | undefined)?.on;
    if (typeof on !== "boolean") return res.status(400).json({ error: "on must be true or false" });
    if (!view.set(on)) return res.status(423).json({ error: LOCKED_WHY });
    res.json(view.state());
  });
  app.get(at, own, requireOwner, (_req, res) => { res.json({ at: Date.now(), fields: ROW_FIELDS, rows: view.live().map(encodeRow) }); });
  app.get(`${at}/trail`, own, requireOwner, (req, res) => {
    const hex = String(req.query.hex ?? "").toLowerCase();
    if (!/^[0-9a-f]{6}$/.test(hex)) return res.status(400).json({ error: "hex must be 6 hex digits" });
    res.json({ hex, points: view.one(hex)?.trail ?? [] });
  });
  // The list itself. The body never reaches a log, and an error never quotes it.
  app.post(`${at}/list`, own, requireOwner, (req, res) => {
    const b = (req.body ?? {}) as { published?: unknown; list?: unknown; removals?: unknown; confirmSmaller?: unknown };
    if (typeof b.published !== "string" || typeof b.list !== "string") return res.status(400).json({ error: "The day the list is from and the list are both needed." });
    try {
      industryLadd().install({ published: b.published, list: b.list, removals: typeof b.removals === "string" ? b.removals : null, confirmSmaller: b.confirmSmaller === true });
      res.json(view.state());
    } catch (e: unknown) {
      // our own refusals are plain sentences; a disk error could name a path and is not passed on
      const ours = e instanceof Error && !("code" in e);
      res.status(ours ? 400 : 500).json({ error: ours ? (e as Error).message : "The list could not be stored." });
    }
  });
}
