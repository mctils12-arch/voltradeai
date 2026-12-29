// skyNightJob.ts: the night step's own process (skyNight.ts starts it and says when).
//
// One run is one day: clear the bucket's day files older than NIGHT_KEEP_DAYS, stop if the
// bucket is near the free limit, make the newest missing day, store it, check it.
// skyNight.ts runs it again while days are missing, so the first nights fill the 30. It writes only sky/YYYY-MM-DD.sky and deletes only those names; the
// rest of the bucket (the site's archive) is counted and never touched.
import os from "node:os";
import { createR2Client, r2ConfigFromEnv, type R2Client } from "./r2Client";
import { buildDay } from "./skyBuild";

export const SKY_KEY = /^sky\/(\d{4}-\d{2}-\d{2})\.sky$/;
const SKY_DIR = "sky/";
export const NIGHT_KEEP_DAYS = 30;
/** missing days are made this far back; one more would be deleted the next night */
export const FILL_DAYS = NIGHT_KEEP_DAYS - 1;
/** R2's free storage is 10 GB for the whole account; the step stops short of it */
export const STOP_AT_BYTES = 9_500_000_000;
/** the account's other bucket (map tiles, about 1.35 GB), which this key does not list */
export const OTHER_BYTES = 1_500_000_000;
/** no day file has been bigger than 139 MB; asked for before the day is read */
export const ROOM_BYTES = 150_000_000;
/** pages of 1,000 names. The chart tiles alone put the bucket past 60,000 files (2026-12-29: a limit of 60 pages ended the first night) */
export const LIST_PAGES = 2_000;
const DAY = 86_400_000;
const dayAt = (ms: number): string => new Date(ms).toISOString().slice(0, 10);

export interface NightPlan { drop: string[]; make: string | null; more: boolean; stop: string | null; used: number }
const gb = (used: number): string => `${(used / 1e9).toFixed(1)} of 10 GB`;
const full = (used: number): string => `no day added: storage is at ${gb(used)}`;
/** Pure: what this run does with the day files the bucket holds; `rest` = bytes of everything else in it, `tried` = days this night has already been at */
export function planNight(days: ReadonlyArray<{ key: string; size: number }>, nowMs: number, tried: readonly string[] = [], rest = 0): NightPlan {
  const held = new Set<string>(tried), drop: string[] = [], missing: string[] = [], oldest = dayAt(nowMs - NIGHT_KEEP_DAYS * DAY);
  let used = OTHER_BYTES + rest;
  for (const o of days) {
    const day = SKY_KEY.exec(o.key)?.[1];
    if (day && day < oldest) { drop.push(o.key); continue; }
    used += o.size;
    if (day) held.add(day);
  }
  for (let k = 1; k <= FILL_DAYS; k++) { const d = dayAt(nowMs - k * DAY); if (!held.has(d)) missing.push(d); }
  return { drop, make: missing[0] ?? null, more: missing.length > 1, stop: missing.length && used + ROOM_BYTES > STOP_AT_BYTES ? full(used) : null, used };
}

/** everything in the bucket but the day files, counted to the last one; an error when it could not be */
async function countRest(client: R2Client): Promise<{ bytes: number; files: number } | string> {
  const all = await client.listObjects("", { maxPages: LIST_PAGES });
  if (!all.ok) return `the bucket could not be counted: ${all.error}`;
  if (all.truncated) return `the bucket holds more than ${all.objects.length} files and could not be counted to the end`;
  const rest = all.objects.filter((o) => !o.key.startsWith(SKY_DIR));
  return { files: rest.length, bytes: rest.reduce((s, o) => s + o.size, 0) };
}

/** `day` = the day this run was at; `more` = others are still missing; `rest` = what it counted beside the day files, for the night's next run */
export interface DayResult { status: "ok" | "skipped" | "error"; line: string; day?: string; stored?: boolean; more?: boolean; rest?: number }
export async function runDay(client: R2Client, o: { nowMs?: number; tried?: readonly string[]; rest?: number; build?: typeof buildDay } = {}): Promise<DayResult> {
  if (!client.configured) return { status: "skipped", line: "no storage bucket is set up" };
  const days = await client.listObjects(SKY_DIR);
  if (!days.ok || days.truncated) return { status: "error", line: `the stored days could not be listed: ${days.ok ? "too many files" : days.error}` };
  let rest = o.rest, gone = "";
  if (rest == null) {
    const c = await countRest(client);
    if (typeof c === "string") return { status: "error", line: c };
    rest = c.bytes;
    gone = `, ${c.files} other files hold ${(c.bytes / 1e9).toFixed(2)} GB`;
  }
  const p = planNight(days.objects, o.nowMs ?? Date.now(), o.tried, rest);
  if (p.drop.length) {
    const d = await client.deleteObjects(p.drop);
    gone += d.ok ? `, ${p.drop.length} older than ${NIGHT_KEEP_DAYS} days removed` : `, removing old days failed: ${d.error}`;
  }
  if (p.stop) return { status: "skipped", line: p.stop + gone };
  const day = p.make;
  if (!day) return { status: "ok", line: `every day is stored${gone}` };
  const at = { day, more: p.more, rest }, made = await (o.build ?? buildDay)(day, { workers: 1 });
  if (!made) return { ...at, status: "skipped", line: `${day} is not published${gone}` };
  if (p.used + made.bytes > STOP_AT_BYTES) return { status: "skipped", line: full(p.used) + gone };
  const key = `sky/${day}.sky`, put = await client.putObject(key, Buffer.concat(made.file.splice(0), made.bytes), "application/octet-stream");
  if (!put.ok) return { ...at, status: "error", line: `${day} was made but not stored: ${put.error}${gone}` };
  const head = await client.headObject(key);
  if (!head.ok || head.size !== made.bytes) {
    await client.deleteObject(key); // half a day would answer wrongly; the next night makes it again
    return { ...at, status: "error", line: `${day} did not arrive whole and was taken back${gone}` };
  }
  const s = made.summary;
  return { ...at, stored: true, status: "ok", line: `${day} stored (${s.file_mb} MB, ${s.seconds} s, ${s.peak_rss_mb} MB of memory${s.filled.length ? `, ${s.filled.join(" and ")} from the second copy` : ""}${s.still_thin.length ? `, thin at ${s.still_thin.join(" and ")}` : ""}, storage ${gb(p.used + made.bytes)})${gone}` };
}

if (process.env.SKY_NIGHT_CHILD === "1") {
  const end = (r: DayResult) => { if (process.send) process.send(r, undefined, undefined, () => process.exit(0)); else { console.log(r.line); process.exit(0); } };
  process.on("disconnect", () => process.exit(0)); // the server is gone: so is this
  if (os.getPriority() < 10) end({ status: "error", line: "not started at low priority; nothing was done" });
  else runDay(createR2Client(r2ConfigFromEnv(), { timeoutMs: 5 * 60_000, maxRetries: 1 }), { tried: (process.env.SKY_NIGHT_TRIED ?? "").split(",").filter(Boolean), rest: process.env.SKY_NIGHT_REST ? Number(process.env.SKY_NIGHT_REST) : undefined }).then(end, (e: unknown) => end({ status: "error", line: e instanceof Error ? e.message : String(e) }));
}
