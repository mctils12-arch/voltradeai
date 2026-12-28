// skyNightJob.ts: the night step's own process (skyNight.ts starts it and says when).
//
// One run: clear the bucket's day files older than NIGHT_KEEP_DAYS, stop if the bucket is
// near the free limit, make the newest missing day (and one more a missed night
// left behind), store it, check it, say so in one line. It writes only sky/YYYY-MM-DD.sky and deletes only those names; the
// rest of the bucket (the site's archive) is counted and never touched.
import os from "node:os";
import { createR2Client, r2ConfigFromEnv, type R2Client } from "./r2Client";
import { buildDay } from "./skyBuild";

export const SKY_KEY = /^sky\/(\d{4}-\d{2}-\d{2})\.sky$/;
export const NIGHT_KEEP_DAYS = 30;
/** a missed night is made up on the next ones: this far back, this many a night */
export const LOOK_BACK_DAYS = 3;
export const MAKE_A_NIGHT = 2;
/** R2's free storage is 10 GB for the whole account; the step stops short of it */
export const STOP_AT_BYTES = 9_500_000_000;
/** the account's other bucket (map tiles, about 1.35 GB), which this key does not list */
export const OTHER_BYTES = 1_500_000_000;
/** no day file has been bigger than 139 MB; asked for before the day is read */
export const ROOM_BYTES = 150_000_000;
const DAY = 86_400_000;
const dayAt = (ms: number): string => new Date(ms).toISOString().slice(0, 10);

export interface NightPlan { drop: string[]; make: string[]; stop: string | null; used: number }
const full = (used: number): string => `storage is at ${(used / 1e9).toFixed(1)} of 10 GB, so no new day was added`;
/** Pure: what this night does with what the bucket holds */
export function planNight(objects: ReadonlyArray<{ key: string; size: number }>, nowMs: number, whole = true): NightPlan {
  // a list that was cut short says neither how full the bucket is nor what is missing
  if (!whole) return { drop: [], make: [], stop: "the bucket's list was cut short", used: 0 };
  const held = new Set<string>(), drop: string[] = [], make: string[] = [], oldest = dayAt(nowMs - NIGHT_KEEP_DAYS * DAY);
  let used = OTHER_BYTES;
  for (const o of objects) {
    const day = SKY_KEY.exec(o.key)?.[1];
    if (day && day < oldest) { drop.push(o.key); continue; }
    used += o.size;
    if (day) held.add(day);
  }
  for (let k = 1; k <= LOOK_BACK_DAYS && make.length < MAKE_A_NIGHT; k++) { const d = dayAt(nowMs - k * DAY); if (!held.has(d)) make.push(d); }
  return { drop, make, stop: make.length && used + ROOM_BYTES > STOP_AT_BYTES ? full(used) : null, used };
}

export type NightResult = { status: "ok" | "skipped" | "error"; line: string };
export async function runNight(client: R2Client, o: { nowMs?: number; build?: typeof buildDay } = {}): Promise<NightResult> {
  if (!client.configured) return { status: "skipped", line: "no storage bucket is set up" };
  const list = await client.listObjects("", { maxPages: 60 });
  if (!list.ok) return { status: "error", line: `the bucket could not be listed: ${list.error}` };
  const p = planNight(list.objects, o.nowMs ?? Date.now(), !list.truncated), lines: string[] = [];
  const say = (status: NightResult["status"], line: string): NightResult => ({ status, line: [...lines, line].filter(Boolean).join("; ") });
  if (p.drop.length) {
    const d = await client.deleteObjects(p.drop);
    lines.push(d.ok ? `${p.drop.length} older than ${NIGHT_KEEP_DAYS} days removed` : `removing old days failed: ${d.error}`);
  }
  if (p.stop) return say("skipped", p.stop);
  if (!p.make.length) return say("ok", `the last ${LOOK_BACK_DAYS} days are all stored`);
  let used = p.used, stored = 0;
  for (const day of p.make) {
    if (used + ROOM_BYTES > STOP_AT_BYTES) { lines.push(full(used)); break; }
    const made = await (o.build ?? buildDay)(day, { workers: 1 });
    if (!made) { lines.push(`${day} is not published yet`); continue; }
    if (used + made.bytes > STOP_AT_BYTES) { lines.push(full(used)); break; }
    const key = `sky/${day}.sky`, put = await client.putObject(key, Buffer.concat(made.file.splice(0), made.bytes), "application/octet-stream");
    if (!put.ok) return say("error", `${day} was made but not stored: ${put.error}`);
    const head = await client.headObject(key);
    if (!head.ok || head.size !== made.bytes) {
      await client.deleteObject(key); // half a day would answer wrongly; the next try makes it again
      return say("error", `${day} did not arrive whole; taken back`);
    }
    used += made.bytes; stored++;
    const s = made.summary;
    lines.push(`${day} stored, ${s.file_mb} MB, ${s.aircraft} aircraft, ${s.seconds} s, ${s.peak_rss_mb} MB of memory${s.filled.length ? `, ${s.filled.join(" and ")} from the second copy` : ""}${s.still_thin.length ? `, thin at ${s.still_thin.join(" and ")}` : ""}`);
  }
  return say(stored ? "ok" : "skipped", stored ? `storage ${(used / 1e9).toFixed(1)} of 10 GB` : "");
}

if (process.env.SKY_NIGHT_CHILD === "1") {
  const end = (r: NightResult) => { if (process.send) process.send(r, undefined, undefined, () => process.exit(0)); else { console.log(r.line); process.exit(0); } };
  process.on("disconnect", () => process.exit(0)); // the server is gone: so is this
  if (os.getPriority() < 10) end({ status: "error", line: "not started at low priority; nothing was done" });
  else runNight(createR2Client(r2ConfigFromEnv(), { timeoutMs: 5 * 60_000, maxRetries: 1 })).then(end, (e: unknown) => end({ status: "error", line: e instanceof Error ? e.message : String(e) }));
}
