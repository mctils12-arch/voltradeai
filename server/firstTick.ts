/**
 * firstTick.ts — how soon after a restart the scheduled jobs look at their
 * window (2026-12-29, owner: "record in the background some how even with
 * updates"; research/open_questions.md jw-1).
 *
 * WHY. Fifteen weekly and nightly jobs looked for the first time one whole
 * interval (10 to 30 minutes) after a restart. Every release restarts the
 * server. Over 48 gaps between restarts on 2026-12-27..29 the median was 28
 * minutes, so a 30-minute job often never started that evening, and a run cut
 * by a release waited up to half an hour, past the end of a one-hour window.
 *
 * NOW each looks about two minutes after a restart, then every interval as
 * before. eventStudy.ts, lazyPricesBackfill.ts and imageryWeekly.ts have done
 * this since November and keep their own timers. The looks are a few seconds
 * apart. Three places in the order matter:
 *  - walkforward looks just before eventStudy (120 s): eventStudy waits for a
 *    panel reader that is running, walkforward waits for nobody;
 *  - the jobs of 00:00-03:00 ET look before the sky night does (180 s,
 *    server/skyNight.ts): it waits for them, they do not wait for it;
 *  - dtcc_trs_gate2 looks last: it waits for the jobs that share its evening.
 *
 * AFTER A CRASH the early look is left out and the job waits its interval, as
 * before. If a job is what ran the container out of memory, starting it two
 * minutes after every boot would restart the server every few minutes, and
 * Railway gives up after ten failures in a row. A release ends the old process
 * with SIGTERM, which the exit recorder writes down (server/exitRecorder.ts).
 *
 * A look is not a run: each job still decides by its window, its switch, and
 * whether this week's or night's result is already there.
 */
import { bootAfterCrash } from "./exitRecorder";

/** Seconds after boot of each job's first look, by heartbeat id. */
export const FIRST_TICK_S = {
  walkforward_weekly: 110,
  price_panel_build: 125,
  dtcc_trs_panel_daily: 134,
  nasr_refresh_nightly: 143,
  snapshot_refresh_nightly: 152,
  form4_completeness_nightly: 161,
  xbrl_frames_nightly: 170,
  edge_p2_weekly: 190,
  lazy_prices_weekly: 200,
  earnings_qoq_weekly: 210,
  github_gate2_weekly: 220,
  gtrends_archive_nightly: 230,
  filings13f_clusters_nightly: 240,
  filings13f_completeness_nightly: 250,
  small_stock_study_nightly: 255,
  dtcc_trs_gate2_weekly: 260,
} as const;
export type FirstTickJob = keyof typeof FIRST_TICK_S;

/** One look `FIRST_TICK_S[job]` after now, unref'd; none if the process before this one crashed. */
export function scheduleFirstTick(job: FirstTickJob, tick: () => void, afterCrash: () => boolean = bootAfterCrash): ReturnType<typeof setTimeout> {
  const t = setTimeout(() => {
    if (afterCrash()) {
      console.error(`[first-tick] ${job}: the previous process crashed; waiting the usual interval`);
      return;
    }
    tick();
  }, FIRST_TICK_S[job] * 1000);
  t.unref?.();
  return t;
}
