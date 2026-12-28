// A page left open while the site is updated (owner 2026-12-27, on his phone:
// "I can go to space maxes out on the earth"). The files of the old version are
// gone from the server, so whatever the page had not loaded yet never arrives:
// zooming out stopped at the Earth, without a word.
//
// Now the page takes the new version by itself, when that costs nothing:
//  - coming back to the map after a minute away, with nothing open on it;
//  - at once when a file it needs is gone, and it goes on where it was.
// The map's view and layers are kept by the browser already (lib/mapViewMemory).

export const AWAY_MS = 60_000;
export const RELOAD_GAP_MS = 120_000;
const RELOADED = "vt-fresh-reload", RESUME = "vt-resume";
const ENTRY = /\/assets\/index-[\w-]+\.js/;

export const entryOf = (html: string): string | null => html.match(ENTRY)?.[0] ?? null;

/** Reload? Only for a version that is really another one, and never twice in a row. */
export function shouldReload(mine: string | null, latest: string | null, lastReloadAt: number, now: number): boolean {
  return !!mine && !!latest && mine !== latest && !(now - lastReloadAt < RELOAD_GAP_MS);
}

const mine = (): string | null => {
  for (const s of Array.from(document.scripts)) { const e = entryOf(s.src); if (e) return e; }
  return null;
};

/** True when the server has another version than this page. A server that can't be asked is no other version. */
export async function newVersionOut(): Promise<boolean> {
  try {
    const r = await fetch(location.pathname, { cache: "no-store" });
    return r.ok && shouldReload(mine(), entryOf(await r.text()), Number(sessionStorage.getItem(RELOADED)) || 0, Date.now());
  } catch { return false; } // offline, or storage is blocked: stay on this version
}

function reload(resume?: string): void {
  sessionStorage.setItem(RELOADED, String(Date.now()));
  if (resume) sessionStorage.setItem(RESUME, resume);
  location.reload();
}

/** A file this page needs did not arrive. Takes the new version if there is one; `resume` is read back after it. */
export async function reloadIfOutdated(resume: string): Promise<boolean> {
  if (!(await newVersionOut())) return false;
  reload(resume);
  return true;
}

export function takeResume(): string | null {
  try {
    const v = sessionStorage.getItem(RESUME);
    if (v) sessionStorage.removeItem(RESUME);
    return v;
  } catch { return null; } // storage is blocked: nothing was kept
}

/** Take a new version on the way back to the page. `busy`: something is open that a reload would lose. */
export function attachFreshVersion(busy: () => boolean): () => void {
  let leftAt = 0, broken = false;
  const onChunk = () => { broken = true; };
  const onVisible = () => {
    if (document.visibilityState === "hidden") { leftAt = Date.now(); return; }
    if (!leftAt || (!broken && Date.now() - leftAt < AWAY_MS) || busy()) return;
    void newVersionOut().then((out) => { if (out && !busy()) reload(); });
  };
  window.addEventListener("vite:preloadError", onChunk);
  document.addEventListener("visibilitychange", onVisible);
  return () => {
    window.removeEventListener("vite:preloadError", onChunk);
    document.removeEventListener("visibilitychange", onVisible);
  };
}
