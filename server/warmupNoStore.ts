// "Still warming up" must not be kept. Several data routes set a day-long
// Cache-Control before they know whether they have an answer, so a visitor
// who came in the first minutes after a restart kept the empty warm-up reply
// for 24 hours (site review 2026-12-27). One place rather than nine routes:
// any JSON answer that says warming_up is marked no-store as it is sent.
import type { Request, Response, NextFunction } from "express";

export function warmupNoStore(_req: Request, res: Response, next: NextFunction): void {
  const json = res.json.bind(res);
  res.json = (body?: unknown) => {
    if (body && typeof body === "object" && (body as { warming_up?: boolean }).warming_up === true) res.set("Cache-Control", "no-store");
    return json(body);
  };
  next();
}
