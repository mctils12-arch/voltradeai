// Small things a page keeps for this browser tab, so a refresh or a visit to
// another page does not lose them: a look-up, the list of someone who is not
// signed in. The tab's own storage, gone when the tab is closed.

let warned = false;
function note(err: unknown): void {
  if (warned) return; // private mode, or storage switched off: the page works, it only forgets
  warned = true;
  console.debug("kept only until the page is reloaded", err);
}

/** What was kept under `key`, or null when there is nothing or `check` does not know it. */
export function readKept<T>(key: string, check: (v: unknown) => T | null): T | null {
  try {
    const raw = sessionStorage.getItem(key);
    return raw === null ? null : check(JSON.parse(raw));
  } catch (err) {
    note(err);
    return null;
  }
}

/** null forgets it. */
export function writeKept(key: string, value: unknown): void {
  try {
    if (value === null) sessionStorage.removeItem(key);
    else sessionStorage.setItem(key, JSON.stringify(value));
  } catch (err) {
    note(err);
  }
}

/** A look-up someone typed: a short line of text. */
export const asLookup = (v: unknown): string | null => (typeof v === "string" && v.trim() !== "" && v.length <= 80 ? v : null);

/** A list of symbols, without what is not text. */
export const asSymbols = (v: unknown): string[] | null =>
  (Array.isArray(v) ? v.filter((x): x is string => typeof x === "string" && /^[A-Z][A-Z0-9.\-]{0,9}$/.test(x)).slice(0, 200) : null);
