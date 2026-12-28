// The page is always the newest one when it opens. An app left open for days would
// not notice an update, so it looks again when it comes back to the front.
const LOOK_MS = 10 * 60_000;
export const scriptOf = (html: string): string | null => /assets\/index-[\w-]+\.js/.exec(html)?.[0] ?? null;

export function watchForUpdate(reload: () => void, now = () => Date.now()): void {
  const mine = scriptOf(document.documentElement.outerHTML);
  let last = now();
  if (!mine) return;
  document.addEventListener("visibilitychange", async () => {
    if (document.hidden || now() - last < LOOK_MS) return;
    last = now();
    try { const r = await fetch(location.pathname, { cache: "no-store" });
      if (r.status === 401) return reload(); // signed out since: the page itself goes to sign-in and comes back
      const theirs = r.ok ? scriptOf(await r.text()) : null; if (theirs && theirs !== mine) reload(); } catch (e) { console.warn("planes: couldn't look for a new version", e); }
  });
}
