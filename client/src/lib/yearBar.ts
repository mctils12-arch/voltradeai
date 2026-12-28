// The year bar under the map (historical earthquakes, nuclear tests): its range and what it is called.
export const HIST_MIN_YEAR = 1900;
/** the last year on the bar is this one: a fixed 2026 would have stopped it at New Year */
export const histMaxYear = (nowMs: number = Date.now()): number => new Date(nowMs).getUTCFullYear();

/** what the years are of: the bar was announced as "nuclear tests" with only the earthquakes on */
export function yearBarName(on: { quakes: boolean; tests: boolean }): string {
  if (on.quakes && on.tests) return "Earthquakes and nuclear tests up to the year";
  return on.quakes ? "Earthquakes up to the year" : "Nuclear tests up to the year";
}
