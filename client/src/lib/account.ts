// ACCOUNTS, client side (2026-12-28): the server refuses data without an account
// (server/accountGate.ts); these are the addresses and small rules the pages share.

/** Same numbers as server/accountProfile.ts (account.test.ts holds them together). */
export const PASSWORD_MIN = 8;
export const NAME_MAX = 60;

/** The sign-in page, coming back to `next` afterwards. */
export function signInHref(next?: string, create = false): string {
  const q: string[] = [];
  if (create) q.push("new=1");
  if (next) q.push(`next=${encodeURIComponent(next)}`);
  return `/login${q.length ? `?${q.join("&")}` : ""}`;
}

/** Where to go after signing in: a page of this site, or the map page's default. */
export function safeNext(search: string, fallback = "/app"): string {
  const next = new URLSearchParams(search).get("next");
  return next && /^\/(?![/\\])/.test(next) ? next : fallback;
}

/** A file of its own (the Moon page), which the app's router can't open. */
export const isOwnPage = (href: string) => /\.html([?#]|$)/i.test(href);

export function newPasswordProblem(password: string, again: string): string | null {
  if (password.length < PASSWORD_MIN) return `Password must be at least ${PASSWORD_MIN} characters`;
  if (password !== again) return "Passwords do not match";
  return null;
}

/** One or two letters for the profile badge. */
export function initials(name: string | null | undefined, email: string): string {
  const words = (name ?? "").trim().split(/\s+/).filter(Boolean);
  const letters = words.length ? [words[0], words.length > 1 ? words[words.length - 1] : ""].map((w) => Array.from(w)[0] ?? "") : [email[0] ?? ""];
  return letters.join("").toUpperCase();
}

/** The map's settings a device keeps, which a profile can carry to another device. */
export const MAP_SETTING_KEYS = [
  "vt-units", "vt-time-display", "vt-map-view", "vt-map-preset", "vt-map-globe", "vt-terrain-exag",
  "vt-panel-layout-v1", "vt-line-color-by", "vt-region-picker-v1", "vt-3d-city", "vt-plane-watchlist",
] as const;

export type KeyStore = Pick<Storage, "getItem" | "setItem" | "removeItem">;
export function readMapSettings(store: KeyStore): Record<string, string> {
  const out: Record<string, string> = {};
  for (const k of MAP_SETTING_KEYS) { const v = store.getItem(k); if (v !== null) out[k] = v; }
  return out;
}
/** Makes this device's map settings the saved ones; a setting that wasn't saved goes back to its default. */
export function applyMapSettings(store: KeyStore, settings: Record<string, string>): void {
  for (const k of MAP_SETTING_KEYS) {
    if (typeof settings[k] === "string") store.setItem(k, settings[k]); else store.removeItem(k);
  }
}
