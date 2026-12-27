// datasetFreshness.ts — the stale alarm for BUILT map datasets (/data map work
// order Part 2, piece 3). One judgement, used by the server's freshness table
// (server/datasetFreshness.ts -> /api/data/freshness and /api/health) and by
// each layer's status line on the map (client/src/lib/datasetAge.ts), so the
// two can never disagree.
//
// The inputs are the declaration (datacore/datasets.json: max_age_h,
// rebuild_every_h) and the served manifest (voltrade.dataset_manifest/1,
// scripts/dataset_manifest.py). The data's age runs from the manifest's
// source_date (the OLDEST stated source as_of): a file rebuilt yesterday from a
// register last published in March is as old as March. A manifest with no
// stated source date falls back to built_at, and says so.
//
//   fresh  age <= max_age_h (a rebuild may already be due: rebuild_every_h)
//   stale  age >  max_age_h
//   dead   no manifest at all (nothing says what is served)
// A SOURCE WITH ITS OWN LIMIT (2026-12-09; scripts/dataset_manifest.py): a source
// published on its own slow cadence (an annual report) does not move
// source_date; the manifest lists it under source_limits and it is judged
// against its own limit. The dataset is stale when its clock OR any such
// source is past its limit, and the sentence names which.
//   unjudged  max_age_h is null: a closed historical catalogue, a hand-curated
//          list or a rarely released reference; shown with its date, not aged
// A dataset with no builder (builder null) says so: it cannot be rebuilt.
// A stale dataset is still drawn: the alarm tells, it never hides. On the
// server it only DEGRADES (the freshness block never gates; healthGate.ts).

export interface DatasetDecl {
  id: string;
  label: string;
  layer: string;
  /** repo: bytes committed; bucket: bytes only in R2, manifest in the repo; r2: a tileset whose pointer holds its manifest */
  storage: "repo" | "bucket" | "r2";
  /** null: no build script in the repo (builder_note says what is known) */
  builder: string | null;
  builder_note?: string;
  /** null: never scheduled (no builder, or an input outside the repo) */
  rebuild_every_h: number | null;
  /** null: not aged (max_age_note says why) */
  max_age_h: number | null;
  max_age_note?: string;
}

/** the fields of a voltrade.dataset_manifest/1 this judgement reads */
export interface DatasetManifestLite {
  dataset_id: string;
  version: string;
  built_at: string;
  source_date: string | null;
  feature_count: number;
  /** what feature_count counts when it is not features (a raster archive counts tiles) */
  count_unit?: string;
  /** "header": a bucket archive read by its header and ETag only, not yet hashed */
  verification?: "header" | "sha256";
  /** sources judged against their own limit, not the dataset's clock */
  source_limits?: SourceLimit[];
}

export interface SourceLimit { id: string; as_of: string; max_age_h: number }
export interface SourceAge { id: string; as_of: string; age_h: number; max_age_h: number; stale: boolean }

export interface RefusedBuild { version: string; built_at: string; reason: string | null }

/** the cadence scheduler's last run (scripts/dataset_scheduler.py record_run) */
export interface LastRun { started_at: string; finished_at: string; outcome: "published" | "unchanged" | "refused" | "failed" | "timeout"; version: string | null; reason: string | null }

export type DatasetStatus = "fresh" | "stale" | "dead" | "unjudged";

export interface DatasetAge {
  status: DatasetStatus;
  /** hours since the age basis; null without a manifest */
  age_h: number | null;
  basis: "source_date" | "built_at" | null;
  /** the instant the age is measured from (ISO), null without a manifest */
  as_of: string | null;
  /** the rebuild cadence has passed (the scheduler's cue; not an alarm by itself) */
  rebuild_due: boolean;
  version: string | null;
  /** set with `sources`: the dataset's own clock is past max_age_h (status can also be stale through a source) */
  clock_stale?: boolean;
  /** the sources that carry their own limit, each judged against it */
  sources?: SourceAge[];
}

const H = 3_600_000;

/** ISO date or datetime -> ms; a bare date is its 00:00 UTC */
export function whenMs(s: string | null | undefined): number | null {
  if (!s) return null;
  const t = /^\d{4}-\d{2}-\d{2}$/.test(s) ? Date.parse(`${s}T00:00:00Z`) : Date.parse(s);
  return Number.isFinite(t) ? t : null;
}

export function datasetAge(decl: Pick<DatasetDecl, "max_age_h" | "rebuild_every_h">, m: DatasetManifestLite | null | undefined, nowMs: number): DatasetAge {
  if (!m) return { status: "dead", age_h: null, basis: null, as_of: null, rebuild_due: false, version: null };
  const src = whenMs(m.source_date);
  const built = whenMs(m.built_at);
  const basis = src != null ? "source_date" : built != null ? "built_at" : null;
  const t = src ?? built;
  if (t == null) return { status: "dead", age_h: null, basis: null, as_of: null, rebuild_due: false, version: m.version };
  const age = Math.max(0, Math.round(((nowMs - t) / H) * 10) / 10);
  const clockStale = decl.max_age_h != null && age > decl.max_age_h;
  const sources: SourceAge[] = [];
  for (const l of m.source_limits ?? []) {
    const lt = whenMs(l.as_of);
    if (lt == null || !(l.max_age_h > 0)) continue; // the manifest check refuses these; never judged from a guess
    const la = Math.max(0, Math.round(((nowMs - lt) / H) * 10) / 10);
    sources.push({ id: l.id, as_of: new Date(lt).toISOString(), age_h: la, max_age_h: l.max_age_h, stale: la > l.max_age_h });
  }
  const sourceStale = sources.some((x) => x.stale);
  return {
    status: clockStale || sourceStale ? "stale" : decl.max_age_h == null ? "unjudged" : "fresh",
    age_h: age,
    basis,
    as_of: new Date(t).toISOString(),
    rebuild_due: decl.rebuild_every_h != null && age > decl.rebuild_every_h,
    version: m.version,
    // only a manifest that lists such sources gets the two extra fields (every other result is as it was)
    ...(sources.length ? { clock_stale: clockStale, sources } : {}),
  };
}

function days(h: number): string {
  const d = h / 24;
  return d < 1 ? `${Math.max(1, Math.round(h))} h` : `${Math.round(d)} d`;
}

/** The sentence a freshness-table row and a layer status line both carry. */
export function datasetAgeSentence(decl: Pick<DatasetDecl, "max_age_h" | "rebuild_every_h"> & Partial<Pick<DatasetDecl, "builder" | "max_age_note">>, a: DatasetAge, refused?: RefusedBuild | null, lastRun?: LastRun | null,
  /** brief: a source inside its own limit is not listed (a layer's status line); a STALE source always is */
  opts?: { brief?: boolean }): string {
  if (a.status === "dead") return "no manifest recorded: what is served is not described (scripts/dataset_manifest.py)";
  const basis = a.basis === "built_at" ? "built" : "data as of";
  const parts = [
    `${basis} ${a.as_of!.slice(0, 10)}, ${days(a.age_h!)} old`,
    decl.max_age_h == null ? `not aged: ${decl.max_age_note ?? "no age limit declared"}`
      : (a.clock_stale ?? a.status === "stale") ? `STALE: past its ${days(decl.max_age_h)} limit` : `stale after ${days(decl.max_age_h)}`,
  ];
  for (const x of a.sources ?? []) {
    if (opts?.brief && !x.stale) continue;
    parts.push(x.stale
      ? `STALE source ${x.id}: as of ${x.as_of.slice(0, 10)}, past its own ${days(x.max_age_h)} limit`
      : `source ${x.id} as of ${x.as_of.slice(0, 10)} (its own limit ${days(x.max_age_h)})`);
  }
  if (a.rebuild_due) parts.push(`rebuild due (every ${days(decl.rebuild_every_h!)})`);
  if (decl.builder === null) parts.push("cannot be rebuilt: no build script in the repo");
  if (refused) parts.push(`last rebuild refused ${refused.built_at.slice(0, 10)}: ${refused.reason ?? "no reason recorded"}`);
  if (lastRun && lastRun.outcome !== "refused") {
    const why = (lastRun.outcome === "failed" || lastRun.outcome === "timeout") && lastRun.reason
      ? `: ${lastRun.reason.trim().split("\n").pop()!.slice(0, 120)}` : "";
    const what = lastRun.outcome === "timeout" ? "ran out of its time budget" : lastRun.outcome;
    parts.push(`last scheduled rebuild ${lastRun.finished_at.slice(0, 10)} ${what}${why}`);
  }
  return parts.join("; ");
}
