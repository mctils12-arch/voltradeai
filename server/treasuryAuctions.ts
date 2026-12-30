/**
 * treasuryAuctions.ts — US Treasury auction results (BUILD ORDER 2 #4,
 * 2026-07-05; access live-probed keyless the same day). TreasuryDirect
 * TA_WS: US government work, public domain.
 *
 * HYPOTHESIS (gate-locked in the build order — this stream is archive +
 * RAW display only): bid-to-cover deterioration and a rising dealer take
 * (dealers absorb what investors won't) precede rate-regime shifts the
 * bot's regime classifier consumes. The classic "tail vs when-issued"
 * stress metric needs a WI quote at 1pm ET, which is PAID data — the
 * free stress metrics here are bid-to-cover + bidder-class shares, and
 * the manifest says so.
 *
 * TA_WS serves every numeric as a STRING with '' for absent — bills
 * carry discount rates (highDiscountRate), notes/bonds carry yields
 * (highYield); whichever a record lacks stays null, never guessed.
 * Auction results are immutable once published — dedup by
 * cusip|auctionDate (reopenings share a cusip but auction on new dates).
 */

import fs from "fs";
import path from "path";
import zlib from "zlib";
import { gzipDayFile } from "./gzipDayFile";
import { archiveBaseDir } from "./datacoreArchive";
import { trackSet } from "./heapDiag";

const TA_WS_URL = "https://www.treasurydirect.gov/TA_WS/securities/auctioned?days=30&format=json";

export interface AuctionRec {
  cusip: string;
  auction_date: string;        // YYYY-MM-DD
  issue_date: string | null;
  maturity_date: string | null;
  type: string;                // Bill | Note | Bond | TIPS | FRN | CMB
  term: string | null;
  /** sold as an inflation-protected security (TIPS): high_yield is then a REAL
   *  yield. TA_WS files these under securityType Note or Bond. null = the
   *  source sent nothing that says either way. */
  inflation_indexed: boolean | null;
  floating_rate: boolean | null;
  reopening: boolean | null;
  bid_to_cover: number | null;
  high_yield: number | null;           // notes/bonds/TIPS
  high_discount_rate: number | null;
  /** floating rate notes only: paid on top of the 13-week bill's rate, in percent */
  high_discount_margin?: number | null;   // bills
  high_investment_rate: number | null; // bills, coupon-equivalent
  avg_median_yield: number | null;
  avg_median_discount_rate: number | null;
  total_accepted: number | null;
  competitive_tendered: number | null;
  competitive_accepted: number | null;
  primary_dealer_tendered: number | null;
  primary_dealer_accepted: number | null;
  direct_tendered: number | null;
  direct_accepted: number | null;
  indirect_tendered: number | null;
  indirect_accepted: number | null;
  /** DERIVED: primary_dealer_accepted / competitive_accepted — the "dealers
   *  ate it" share; null whenever either input is absent. */
  dealer_take: number | null;
  rt: string;                  // as-seen UTC date
}

const num = (v: any): number | null => {
  if (typeof v !== "string" || v.trim() === "") return null;
  const n = parseFloat(v);
  return Number.isFinite(n) ? n : null;
};

const day = (v: any): string | null =>
  typeof v === "string" && v.length >= 10 ? v.slice(0, 10) : null;

/** First non-empty value among `names` — TreasuryDirect renamed most TA_WS
 *  fields in Oct 2026 (see parseAuctions); the old names stay as fallbacks
 *  so archived fixtures and any reverted upstream still parse. */
const pick = (r: unknown, ...names: string[]): unknown => {
  for (const n of names) {
    const v = (r as Record<string, unknown> | null | undefined)?.[n];
    if (v !== undefined && v !== null && v !== "") return v;
  }
  return undefined;
};

const yesNo = (v: unknown): boolean | null => (v === "Yes" ? true : v === "No" ? false : null);

/** TIPS by any of the source's own marks: its flags, its `type`, or a filled
 *  reference CPI, which only an inflation-indexed security has. */
export function isInflationIndexed(r: unknown): boolean | null {
  const flags = [yesNo(pick(r, "inflationIndexSecurity")), yesNo(pick(r, "tips"))];
  if (flags.includes(true) || pick(r, "type") === "TIPS" || pick(r, "securityType") === "TIPS") return true;
  if (pick(r, "refCpiOnIssueDate", "refCpiOnDatedDate", "indexRatioOnIssueDate") !== undefined) return true;
  return flags.includes(false) ? false : null;
}

/** TA_WS array -> normalized records. Rows without a cusip + auction date
 *  (announced-but-unauctioned entries appear in the window) are dropped;
 *  rows with a date but no RESULTS yet keep null metrics and re-archive
 *  is prevented by the dedup key, so results-day rows append as fresh
 *  vintages only when the numbers differ is NOT needed — TA_WS rows are
 *  results-complete once bidToCoverRatio is set, and pre-result rows are
 *  skipped below.
 *
 *  SCHEMA DRIFT (found 2026-11-01, archive silent since ~2026-10-16):
 *  TA_WS dropped `auctionDate` and renamed the bidder/yield fields. Mapping
 *  verified against the live 2026-10-29 payload (35 results-complete rows):
 *   auctionDate            -> competitiveAuctionCloseDate
 *   highDiscountRate       -> highRate (bills; highYield stays for coupons)
 *   highInvestmentRate     -> investmentRate
 *   averageMedianYield     -> medianYield
 *   averageMedianDiscountRate -> medianRate
 *   totalAccepted          -> totalParAwardedInsideOfOfferingAmount
 *   competitive{Tendered,Accepted} -> subtotalCompetitivePar{Recognized,Awarded}InsideOfOfferingAmount
 *   {primaryDealer,direct,indirect}{Tendered,Accepted}
 *                          -> {primaryDealers,directBidders,indirectBidders}CompetitivePar{Recognized,Awarded}
 *  Cross-checks on the live bill: PD+direct+indirect awarded == competitive
 *  subtotal to the dollar, and (competitive+noncompetitive recognized) /
 *  total awarded == the published bidToCoverRatio (3.10). */
export function parseAuctions(json: any, rt: string): AuctionRec[] {
  const out: AuctionRec[] = [];
  for (const r of Array.isArray(json) ? json : []) {
    const cusip = r?.cusip;
    const ad = day(pick(r, "competitiveAuctionCloseDate", "auctionDate"));
    if (!cusip || !ad) continue;
    const b2c = num(r?.bidToCoverRatio);
    if (b2c == null) continue; // pre-results row — picked up on a later poll
    const pdAcc = num(pick(r, "primaryDealersCompetitiveParAwarded", "primaryDealerAccepted"));
    const compAcc = num(pick(r, "subtotalCompetitiveParAwardedInsideOfOfferingAmount", "competitiveAccepted"));
    out.push({
      cusip,
      auction_date: ad,
      issue_date: day(r?.issueDate),
      maturity_date: day(r?.maturityDate),
      type: r?.securityType || "Unknown",
      term: r?.securityTerm || null,
      inflation_indexed: isInflationIndexed(r),
      floating_rate: pick(r, "type") === "FRN" || pick(r, "securityType") === "FRN" ? true : yesNo(pick(r, "floatingRate")),
      reopening: r?.reopening === "Yes" ? true : r?.reopening === "No" ? false : null,
      bid_to_cover: b2c,
      high_yield: num(r?.highYield),
      high_discount_rate: num(pick(r, "highRate", "highDiscountRate")),
      high_discount_margin: num(pick(r, "highDiscountMargin")),
      high_investment_rate: num(pick(r, "investmentRate", "highInvestmentRate")),
      avg_median_yield: num(pick(r, "medianYield", "averageMedianYield")),
      avg_median_discount_rate: num(pick(r, "medianRate", "averageMedianDiscountRate")),
      total_accepted: num(pick(r, "totalParAwardedInsideOfOfferingAmount", "totalAccepted")),
      competitive_tendered: num(pick(r, "subtotalCompetitiveParRecognizedInsideOfOfferingAmount", "competitiveTendered")),
      competitive_accepted: compAcc,
      primary_dealer_tendered: num(pick(r, "primaryDealersCompetitiveParRecognized", "primaryDealerTendered")),
      primary_dealer_accepted: pdAcc,
      direct_tendered: num(pick(r, "directBiddersCompetitiveParRecognized", "directBidderTendered")),
      direct_accepted: num(pick(r, "directBiddersCompetitiveParAwarded", "directBidderAccepted")),
      indirect_tendered: num(pick(r, "indirectBiddersCompetitiveParRecognized", "indirectBidderTendered")),
      indirect_accepted: num(pick(r, "indirectBiddersCompetitiveParAwarded", "indirectBidderAccepted")),
      dealer_take: pdAcc != null && compAcc != null && compAcc > 0
        ? +(pdAcc / compAcc).toFixed(4) : null,
      rt,
    });
  }
  return out;
}

// ── Fetch ───────────────────────────────────────────────────────────────────

type FetchFn = (url: string, init?: any) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;

export async function fetchAuctions(fetchImpl: FetchFn = fetch as any, nowMs?: number): Promise<AuctionRec[]> {
  const rt = new Date(nowMs ?? Date.now()).toISOString().slice(0, 10);
  const r = await fetchImpl(TA_WS_URL, {
    headers: { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" },
    signal: AbortSignal.timeout(20000) as any,
  });
  if (!r.ok) throw new Error(`treasurydirect -> ${r.status}`);
  const json = JSON.parse(await r.text());
  const parsed = parseAuctions(json, rt);
  // Law V: silent degradation is how this stream went dark for 16 days.
  // A healthy 30-day window always holds results-complete rows; rows in but
  // none parsed means the upstream schema drifted again — say so loudly.
  if (Array.isArray(json) && json.length > 0 && parsed.length === 0
      && json.some((x: unknown) => num((x as Record<string, unknown> | null)?.bidToCoverRatio) != null)) {
    console.error(`[datacore] treasuryauctions SCHEMA DRIFT: ${json.length} rows with results, 0 parsed (cusip/auction-date field renamed?)`);
  }
  return parsed;
}

// ── Archive (dedup cusip|auction_date — results are immutable) ─────────────

const archivedKeys = new Set<string>();
trackSet("treasuryAuctions.archivedKeys", archivedKeys); // memory audit 2026-11-03 A0
let seeded = false;

function auctionsDir(baseDir?: string): string {
  return path.join(baseDir || archiveBaseDir(), "treasuryauctions");
}

const keyOf = (a: AuctionRec) => `${a.cusip}|${a.auction_date}`;

function seedSeen(dir: string, nowMs: number): void {
  // 30-day fetch window -> seed 35 days of files so restarts never re-archive
  for (let i = 0; i < 35; i++) {
    const d = new Date(nowMs - i * 86400_000).toISOString().slice(0, 10);
    for (const fp of [path.join(dir, `${d}.jsonl`), path.join(dir, `${d}.jsonl.gz`)]) {
      let text: string | null = null;
      try {
        text = fp.endsWith(".gz")
          ? zlib.gunzipSync(fs.readFileSync(fp)).toString("utf8")
          : fs.readFileSync(fp, "utf8");
      } catch { continue; }
      for (const line of text.split("\n")) {
        if (!line) continue;
        try { archivedKeys.add(keyOf(JSON.parse(line))); } catch {}
      }
    }
  }
}

export function archiveAuctions(recs: AuctionRec[], baseDir?: string, nowMs?: number): number {
  const dir = auctionsDir(baseDir);
  const now = nowMs ?? Date.now();
  if (!seeded) { seedSeen(dir, now); seeded = true; }
  const fresh = recs.filter((r) => !archivedKeys.has(keyOf(r)));
  if (!fresh.length) return 0;
  try {
    fs.mkdirSync(dir, { recursive: true });
    const fp = path.join(dir, `${new Date(now).toISOString().slice(0, 10)}.jsonl`);
    fs.appendFileSync(fp, fresh.map((r) => JSON.stringify(r)).join("\n") + "\n");
    fresh.forEach((r) => archivedKeys.add(keyOf(r)));
    return fresh.length;
  } catch (e: any) {
    console.error("[datacore] treasuryauctions archive:", e?.message || e);
    return 0;
  }
}

export function gzipOldAuctionDays(baseDir?: string, nowMs?: number): number {
  const dir = auctionsDir(baseDir);
  const now = nowMs ?? Date.now();
  let n = 0;
  try {
    for (const f of fs.readdirSync(dir)) {
      if (!f.endsWith(".jsonl")) continue;
      if (now - Date.parse(f.slice(0, 10)) < 2 * 86400_000) continue;
      const fp = path.join(dir, f);
      gzipDayFile(fp);
      n++;
    }
  } catch {}
  return n;
}

/** Cold-cache-no-disk-backfill fix (thread started 2026-09-10; see
 *  cbpBorderWait.ts/usgsWater.ts for the same shape). NOT retrofitted onto
 *  `resolveCacheItems` (cacheBackfill.ts) for the same reason usgsWater.ts
 *  isn't: `refreshAuctionCache`'s existing behavior already trusts a
 *  successful-but-empty poll as a real state (`if (auctions.length ||
 *  !cache)`) rather than treating it as ambiguous with a failed one —
 *  `resolveCacheItems` would silently change that. The gap this fix closes
 *  is narrower: only the THROW path (`fetchAuctions` rejects — bad HTTP
 *  status or a network error) currently leaves `cache` untouched forever on
 *  a cold boot, even though the on-disk `treasuryauctions/*.jsonl(.gz)`
 *  archive already holds real, immutable auction results. Dedup key matches
 *  the archive's own write-side key (cusip|auction_date); auction results
 *  never change once published, so "latest rt wins" is a tie-break for
 *  identical values, not a correctness requirement — kept for consistency
 *  with every other module in this thread. */
export function backfillAuctionsFromArchive(baseDir?: string, nowMs?: number, days = 30): AuctionRec[] {
  const dir = auctionsDir(baseDir);
  const now = nowMs ?? Date.now();
  const latest = new Map<string, AuctionRec>();
  for (let i = 0; i < days; i++) {
    const d = new Date(now - i * 86400_000).toISOString().slice(0, 10);
    for (const fp of [path.join(dir, `${d}.jsonl`), path.join(dir, `${d}.jsonl.gz`)]) {
      let text: string | null = null;
      try {
        text = fp.endsWith(".gz")
          ? zlib.gunzipSync(fs.readFileSync(fp)).toString("utf8")
          : fs.readFileSync(fp, "utf8");
      } catch { continue; }
      for (const line of text.split("\n")) {
        if (!line) continue;
        let a: AuctionRec;
        try { a = JSON.parse(line); } catch { continue; }
        if (!a || !a.cusip || !a.auction_date) continue;
        const identity = keyOf(a);
        const prev = latest.get(identity);
        if (!prev || (a.rt || "") > (prev.rt || "")) latest.set(identity, a);
      }
    }
  }
  return Array.from(latest.values());
}

// ── Cache + poll ────────────────────────────────────────────────────────────

let cache: { at: number; auctions: AuctionRec[] } | null = null;
let polling = false;

export function latestAuctions() {
  return cache;
}

export async function refreshAuctionCache(fetchImpl: FetchFn = fetch as any, nowMs?: number): Promise<void> {
  try {
    const auctions = await fetchAuctions(fetchImpl, nowMs);
    if (auctions.length || !cache) cache = { at: Date.now(), auctions };
    try { archiveAuctions(auctions, undefined, nowMs); } catch {}
    try { gzipOldAuctionDays(undefined, nowMs); } catch {}
  } catch (e: any) {
    console.error("[datacore] treasuryauctions refresh:", e?.message || e);
    // transport error (thrown by fetchAuctions) — keep the last snapshot, or
    // backfill from disk on a cold cache so a boot-time outage doesn't leave
    // /api/data/treasury-auctions warming_up forever despite a real archive
    // on disk.
    if (!cache) {
      const backfilled = backfillAuctionsFromArchive(undefined, nowMs);
      if (backfilled.length) cache = { at: Date.now(), auctions: backfilled };
    }
  }
}

/** Test-only reset — `cache`/`polling` are module-singleton state (same
 *  problem usgsWater.ts's `_resetGaugeCacheForTests` solves for its own
 *  module), so a test exercising the cold-cache backfill path must be able
 *  to force `cache` back to null rather than rely on file execution order. */
export function _resetAuctionCacheForTests(): void {
  cache = null;
  polling = false;
}

/** 6h poll — auctions settle ~1pm ET on auction days; the 30-day fetch
 *  window plus dedup makes cadence forgiving. Eager boot per KNOWN
 *  BROKEN #9. */
export function bootTreasuryPoll(intervalMs = 6 * 60 * 60_000): void {
  if (polling) return;
  polling = true;
  refreshAuctionCache();
  setInterval(() => { refreshAuctionCache(); }, intervalMs).unref?.();
}
