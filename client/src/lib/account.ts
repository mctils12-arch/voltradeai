// ACCOUNTS, client side (2026-12-28): the server refuses data without an account
// (server/accountGate.ts); these are the addresses and small rules the pages share.

import { MAP_SETTING_KEYS, NAME_MAX, PASSWORD_MIN } from "../../../shared/account";
export { NAME_MAX, PASSWORD_MIN };

/** The sign-in page, coming back to `next` afterwards. */
export function signInHref(next?: string, create = false, ended = false): string {
  const q: string[] = [];
  if (create) q.push("new=1");
  if (ended) q.push("ended=1");
  if (next) q.push(`next=${encodeURIComponent(next)}`);
  return `/login${q.length ? `?${q.join("&")}` : ""}`;
}

/** Where to go after signing in: a page of this site, or the map page's default. */
export function safeNext(search: string, fallback = "/app"): string {
  const next = new URLSearchParams(search).get("next");
  return next && /^\/(?![/\\])/.test(next) ? next : fallback;
}

/** A page of its own (the Moon page, the plane app), which the app's router can't open. */
export const isOwnPage = (href: string) => /(\.html|^\/planeapp\/?)([?#]|$)/i.test(href);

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
