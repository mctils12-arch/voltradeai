/**
 * visualFixtureClock.mjs — the visual harness's rules about time (2026-12-07).
 *
 * THE DEFECT THIS EXISTS FOR. A fixture that says "read 4 minutes ago" has to
 * be 4 minutes old when the PAGE reads it. Fixtures used to read the clock once,
 * while scripts/visual_check.mjs was starting, so by the time a page was reached
 * the "4 minutes" had grown by however long the run had taken so far. An
 * assertion that pinned "4 min ago" then passed on a quick run and failed on a
 * slow one. It was patched three times by widening the expected text
 * (`[45] min`, `2\d min`, `(9|10) min`); that is the symptom, not the cause.
 *
 * THE RULES, each enforced here rather than remembered:
 *   1. No fixture reads the clock while the harness starts. `sealClock()` makes
 *      `Date.now()` and `new Date()` throw during that span, so a fixture that
 *      needs "now" has to be a function, answered when the page asks.
 *   2. An assertion about an age is made against the fixture's own clock:
 *      `textsOver()` gives every text the page may truthfully show between the
 *      moment the fixture was served and the moment the text was read. On a
 *      prompt run that is one text, exactly; on a slow run it is the texts the
 *      elapsed time really allows, and never a number picked by hand.
 *   3. `skewClock` is the injected delay: a page whose clock runs S seconds
 *      ahead of the harness's sees what a page reached S seconds late sees,
 *      without anybody waiting (the harness runs under a lock shared by every
 *      agent on the machine; a real wait would hold it for nothing).
 *
 * The four `*Words` functions repeat the client's own age formatters, because
 * this file runs under plain node and the client is TypeScript. They are held
 * to the real ones by client/src/lib/harnessFixtureClock.test.ts, which CI runs.
 */

/**
 * Make reading the clock an error until the returned function is called.
 * `new Date(x)` with an argument, `Date.parse` and `Date.UTC` still work: only
 * asking what time it is NOW is refused.
 */
export function sealClock(what) {
  const Real = globalThis.Date;
  const refuse = () => {
    throw new Error(`${what}: the clock was read while the harness was starting. A fixture that needs "now" must be a function ` +
      "(answered when the page asks), or its ages are as old as the run is long. See scripts/visualFixtureClock.mjs.");
  };
  function Sealed(...a) {
    if (!new.target) refuse();
    if (a.length === 0) refuse();
    return Reflect.construct(Real, a, new.target);
  }
  Object.setPrototypeOf(Sealed, Real);
  Sealed.prototype = Real.prototype;
  Sealed.now = refuse;
  globalThis.Date = Sealed;
  return () => { globalThis.Date = Real; };
}

/**
 * Every text `say(lateMs)` gives as `lateMs` runs from `fromMs` to `toMs`, in
 * order, each once. `lateMs` is how long after the fixture was served the page
 * read its clock. The client's formatters round to whole seconds at the finest,
 * so stepping one second at a time cannot step over a text.
 */
export function textsOver(fromMs, toMs, say) {
  const out = [];
  const add = (ms) => { const t = say(ms); if (!out.includes(t)) out.push(t); };
  const from = Math.max(0, fromMs), to = Math.max(from, toMs);
  for (let ms = from; ms < to; ms += 1000) add(ms);
  add(to);
  return out;
}

/**
 * Runs in the page before any of its code (Playwright init script): the page's
 * clock reads `ms` later than the machine's. Timers, animation frames and
 * performance.now() are left alone; time still passes at its own rate.
 */
export const skewClock = (ms) => {
  const Real = Date;
  function Skewed(...a) {
    if (!new.target) return new Real(Real.now() + ms).toString();
    return a.length ? Reflect.construct(Real, a, new.target) : Reflect.construct(Real, [Real.now() + ms], new.target);
  }
  Object.setPrototypeOf(Skewed, Real);
  Skewed.prototype = Real.prototype;
  Skewed.now = () => Real.now() + ms;
  window.Date = Skewed;
};

const secs = (ms) => Math.max(0, Math.round(ms / 1000));

/** client/src/lib/jobsView.ts `ago`, for an age in ms */
export function jobAgoWords(ageMs) {
  const s = secs(ageMs);
  if (s < 90) return `${s} s ago`;
  const min = Math.round(s / 60);
  if (min < 90) return `${min} min ago`;
  const h = Math.round(min / 60);
  if (h < 48) return `${h} h ago`;
  return `${Math.round(h / 24)} d ago`;
}

/** client/src/lib/swimFeeds.ts `feedAge`, for an age in ms */
export function feedAgeWords(ageMs) {
  const s = secs(ageMs);
  if (s < 90) return `${s} s ago`;
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  return `${(s / 3600).toFixed(1)} h ago`;
}

/** client/src/lib/air/flightRestrictions.ts `agoWords`, for an age in ms */
export function restrictionAgoWords(ageMs) {
  const s = secs(ageMs);
  return s < 90 ? `${s} s ago` : s < 5400 ? `${Math.round(s / 60)} min ago` : `${Math.round(s / 3600)} h ago`;
}

/** client/src/lib/dataPanelsView.ts `ageLabel`, for an age in ms */
export function panelAgeWords(ageMs) {
  if (ageMs < 60000) return "under a minute ago";
  const min = Math.round(ageMs / 60000);
  if (min < 60) return `${min} min ago`;
  const h = Math.floor(min / 60);
  if (h < 48) return `${h} h ${min % 60} min ago`;
  return `${Math.floor(h / 24)} d ago`;
}

/** client/src/lib/dataPanelsView.ts `endsLabel`, for the time left until the end in ms (zero or less once it has passed) */
export function panelEndsWords(leftMs) {
  const span = (ms) => {
    const min = Math.round(ms / 60000);
    if (min < 60) return `${min} min`;
    const h = Math.floor(min / 60);
    if (h < 48) return `${h} h ${min % 60} min`;
    return `${Math.floor(h / 24)} d`;
  };
  return leftMs <= 0 ? `end time passed ${span(-leftMs)} ago` : `ends in ${span(leftMs)}`;
}
