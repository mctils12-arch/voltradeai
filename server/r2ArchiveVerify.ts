// r2ArchiveVerify.ts — the `r2_archive` diag probe: an INDEPENDENT check that
// what the archive offload and the permanent tier say is in R2 really is.
//
// WHY (owner addendum 2026-12-06, "before changing storage rules, confirm
// uploads to voltrade-archive are actually landing"; GridVision overhaul
// workstream H). Every R2 figure the server reported before this came from the
// server's own ledgers (archive_offload_manifest.json and
// archive_permanent_manifest.json). Those are reconciled against a listing
// daily, but by the same code that writes them. A 12-hour read-back through
// the cold path on 2026-12-06 showed the objects load; it could not show that
// their bytes are the bytes the offload recorded. This probe does, read-only:
//
//   ?prefix=archive/aircraft/ (default archive/; must start archive/ or
//       permanent/)  LISTs the bucket, NOT the manifest. Per kind/stream:
//       object count, bytes, first and last key. Then a two-way diff
//       against the ledger: keys in R2 the ledger lacks, keys the ledger
//       claims that R2 lacks, and size disagreements.
//   ?key=k1,k2 (at most 5)  GETs each object, recomputes SHA-256 and the
//       gunzipped non-empty line count, and compares them with the ledger.
//       A sha is shown as its first 12 hex characters (the diag sanitizer
//       redacts long hex), with the full-length comparison done here.
//
// The bucket NAME (R2_ARCHIVE_BUCKET) is reported; never a key, the account
// id or any credential. Nothing is written, uploaded or deleted.
import type { R2Client } from "./r2Client";
import type { OffloadManifest } from "./archiveOffload";
import { gzipLineCount, sha256Of, type PermanentManifest } from "./archivePermanentTier";

export const R2_PROBE_PREFIXES = ["archive/", "permanent/"] as const;
export const R2_PROBE_MAX_KEYS = 5;
/** LIST pages (1,000 keys each): enough for both ledgers' whole window */
export const R2_PROBE_MAX_PAGES = 50;
/** one object's GET cap: an hour is single-digit MB, a permanent day tens */
export const R2_PROBE_MAX_GET_BYTES = 128 * 1024 * 1024;
/** keys listed per diff bucket (the counts are always whole) */
export const R2_PROBE_SAMPLE = 20;
export const SHA_SHOWN = 12;

export interface R2ProbeSource {
  client: R2Client;
  offloadManifest: () => OffloadManifest;
  permanentManifest: () => PermanentManifest;
  /** R2_ARCHIVE_BUCKET's name (null when unset) */
  bucket: string | null;
}

let source: R2ProbeSource | null = null;
/** Boot wiring: archiveOffload.registerArchiveOffloadRoutes. */
export function setR2ProbeSource(s: R2ProbeSource | null): void { source = s; }
export function getR2ProbeSource(): R2ProbeSource | null { return source; }

const KEY_RE = /^[a-z0-9_][a-z0-9_./-]*$/;
/** whitelisted, traversal-free object key or prefix, else null */
export function probePath(raw: unknown, allowPrefix: boolean): string | null {
  const s = String(raw ?? "").trim();
  if (!s || s.length > 200 || !KEY_RE.test(s) || s.includes("..") || s.includes("//")) return null;
  if (!R2_PROBE_PREFIXES.some((p) => s.startsWith(p) || (allowPrefix && `${s}/` === p))) return null;
  if (!allowPrefix && s.endsWith("/")) return null;
  return allowPrefix && !s.endsWith("/") ? `${s}/` : s;
}

interface LedgerEntry { bytes: number; sha256: string | null; lines: number | null }
/** the ledger's claim for one key: archive/ → the offload manifest, permanent/ → the permanent tier's */
function ledgerFor(src: R2ProbeSource, key: string): LedgerEntry | null {
  if (key.startsWith("permanent/")) {
    const e = src.permanentManifest().entries[key];
    return e ? { bytes: e.bytes, sha256: e.sha256 ?? null, lines: e.lines ?? null } : null;
  }
  const e = src.offloadManifest().entries[key];
  return e ? { bytes: e.bytes, sha256: e.sha256 ?? null, lines: null } : null;
}
function ledgerKeys(src: R2ProbeSource, prefix: string): string[] {
  const m = prefix.startsWith("permanent/") ? src.permanentManifest().entries : src.offloadManifest().entries;
  return Object.keys(m).filter((k) => k.startsWith(prefix));
}
const groupOf = (key: string): string => key.split("/")[1] || "(root)";
const shortSha = (s: string | null): string | null => (s ? s.slice(0, SHA_SHOWN) : null);

export interface ListReport {
  probe: "r2_archive"; mode: "list"; bucket: string | null; prefix: string;
  listing: { objects: number; bytes: number; truncated: boolean; pages: number };
  byGroup: Record<string, { objects: number; bytes: number; firstKey: string; lastKey: string }>;
  ledger: { name: string; entries: number };
  diff: {
    complete: boolean;
    inR2NotLedger: { count: number; keys: string[] };
    inLedgerNotR2: { count: number; keys: string[] };
    sizeMismatch: { count: number; items: Array<{ key: string; r2Bytes: number; ledgerBytes: number }> };
  };
  verdict: string;
}

export async function listReport(src: R2ProbeSource, prefix: string): Promise<ListReport | { probe: "r2_archive"; error: string }> {
  const r = await src.client.listObjects(prefix, { maxPages: R2_PROBE_MAX_PAGES });
  if (!r.ok) return { probe: "r2_archive", error: `R2 LIST ${prefix} failed: ${r.notConfigured ? "R2 not configured" : r.error || `HTTP ${r.status}`}` };
  const byGroup: ListReport["byGroup"] = {};
  const r2 = new Map<string, number>();
  let bytes = 0;
  for (const o of r.objects) {
    r2.set(o.key, o.size);
    bytes += o.size;
    const g = (byGroup[groupOf(o.key)] ??= { objects: 0, bytes: 0, firstKey: o.key, lastKey: o.key });
    g.objects++; g.bytes += o.size;
    if (o.key < g.firstKey) g.firstKey = o.key;
    if (o.key > g.lastKey) g.lastKey = o.key;
  }
  const led = ledgerKeys(src, prefix);
  const ledSet = new Set(led);
  const inR2NotLedger = Array.from(r2.keys()).filter((k) => !ledSet.has(k)).sort();
  const inLedgerNotR2 = led.filter((k) => !r2.has(k)).sort();
  const sizeMismatch = led.filter((k) => r2.has(k) && ledgerFor(src, k)!.bytes !== r2.get(k))
    .sort().map((k) => ({ key: k, r2Bytes: r2.get(k)!, ledgerBytes: ledgerFor(src, k)!.bytes }));
  const complete = !r.truncated;
  const clean = inR2NotLedger.length === 0 && inLedgerNotR2.length === 0 && sizeMismatch.length === 0;
  const verdict = !complete
    ? `listing truncated after ${r.pages} pages: the diff below is partial, narrow the prefix`
    : clean
      ? `R2 and the ledger agree: ${r.objects.length} objects, every key and size matches`
      : `R2 and the ledger DISAGREE: ${inLedgerNotR2.length} claimed but absent, ${inR2NotLedger.length} unrecorded, ${sizeMismatch.length} size mismatches`;
  return {
    probe: "r2_archive", mode: "list", bucket: src.bucket, prefix,
    listing: { objects: r.objects.length, bytes, truncated: r.truncated, pages: r.pages },
    byGroup,
    ledger: { name: prefix.startsWith("permanent/") ? "archive_permanent_manifest.json" : "archive_offload_manifest.json", entries: led.length },
    diff: {
      complete,
      inR2NotLedger: { count: inR2NotLedger.length, keys: inR2NotLedger.slice(0, R2_PROBE_SAMPLE) },
      inLedgerNotR2: { count: inLedgerNotR2.length, keys: inLedgerNotR2.slice(0, R2_PROBE_SAMPLE) },
      sizeMismatch: { count: sizeMismatch.length, items: sizeMismatch.slice(0, R2_PROBE_SAMPLE) },
    },
    verdict,
  };
}

export interface KeyCheck {
  key: string;
  present: boolean;
  error: string | null;
  bytes: number | null;
  ledgerBytes: number | null;
  bytesMatch: boolean | null;
  sha256: string | null;
  ledgerSha256: string | null;
  /** null when the ledger holds no sha for this key (an adopted object) */
  shaMatch: boolean | null;
  gunzipOk: boolean | null;
  lines: number | null;
  /** null for archive/ hours: the offload ledger records no line count */
  ledgerLines: number | null;
  linesMatch: boolean | null;
  inLedger: boolean;
}

export async function checkKey(src: R2ProbeSource, key: string): Promise<KeyCheck> {
  const led = ledgerFor(src, key);
  const base: KeyCheck = {
    key, present: false, error: null, bytes: null, ledgerBytes: led?.bytes ?? null, bytesMatch: null,
    sha256: null, ledgerSha256: shortSha(led?.sha256 ?? null), shaMatch: null, gunzipOk: null,
    lines: null, ledgerLines: led?.lines ?? null, linesMatch: null, inLedger: !!led,
  };
  const g = await src.client.getObject(key, { maxBytes: R2_PROBE_MAX_GET_BYTES });
  if (!g.ok || !g.body) {
    return { ...base, error: g.status === 404 ? "absent from R2 (404)" : `GET failed: ${g.notConfigured ? "R2 not configured" : g.error || `HTTP ${g.status}`}` };
  }
  const sha = sha256Of(g.body);
  const gz = await gzipLineCount(g.body);
  return {
    ...base,
    present: true,
    bytes: g.body.length,
    bytesMatch: led ? led.bytes === g.body.length : null,
    sha256: shortSha(sha),
    shaMatch: led?.sha256 ? led.sha256 === sha : null,
    gunzipOk: gz.ok,
    lines: gz.ok ? gz.lines : null,
    linesMatch: gz.ok && led?.lines != null ? led.lines === gz.lines : null,
    error: gz.ok ? null : `not a readable gzip: ${gz.error}`,
  };
}

/** The probe body for /api/diag/r2_archive (?prefix= or ?key=). */
export async function r2ArchiveProbe(q: { prefix?: unknown; key?: unknown }, src: R2ProbeSource | null = source): Promise<Record<string, unknown>> {
  if (!src) return { probe: "r2_archive", error: "the archive offload is not registered on this server" };
  if (!src.client.configured) return { probe: "r2_archive", bucket: src.bucket, error: "R2 not configured" };
  if (q.key !== undefined && q.key !== "") {
    const raw = String(q.key).split(",").map((s) => s.trim()).filter(Boolean);
    if (raw.length === 0 || raw.length > R2_PROBE_MAX_KEYS) return { probe: "r2_archive", error: `key: 1..${R2_PROBE_MAX_KEYS} comma-separated object keys` };
    const keys: string[] = [];
    for (const k of raw) {
      const p = probePath(k, false);
      if (!p) return { probe: "r2_archive", error: `key not allowed: must be an object key under ${R2_PROBE_PREFIXES.join(" or ")}` };
      keys.push(p);
    }
    const checks: KeyCheck[] = [];
    for (const k of keys) checks.push(await checkKey(src, k)); // one at a time: bounded memory
    const bad = checks.filter((c) => !c.present || c.gunzipOk === false || c.bytesMatch === false || c.shaMatch === false || c.linesMatch === false);
    return {
      probe: "r2_archive", mode: "keys", bucket: src.bucket, checks,
      verdict: bad.length === 0
        ? `${checks.length} of ${checks.length} present, readable and matching the ledger where it records a value`
        : `${bad.length} of ${checks.length} FAIL: ${bad.map((c) => c.key).join(", ")}`,
    };
  }
  const prefix = probePath(q.prefix ?? "archive/", true);
  if (!prefix) return { probe: "r2_archive", error: `prefix not allowed: must start with ${R2_PROBE_PREFIXES.join(" or ")}` };
  return await listReport(src, prefix) as unknown as Record<string, unknown>;
}
