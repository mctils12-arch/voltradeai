// CREDITS (Mike, 2026-12-15): one attributions registry
// (datacore/attributions.json) drives both the /credits page and what the
// /data map's compact attribution control (the small "i") still shows.
//
// Rule: a credit whose source terms want it visible on the map stays in the
// control, in its shortest compliant form; every other credit (public domain,
// CC0, CC BY 4.0 satisfied by a hyperlink to the Credits page) leaves the
// screen and lives on the Credits page, which the control links to.
// Fail-safe: an attribution string that matches NO registry entry is kept
// exactly as written — a credit is never dropped because it was not
// registered (credits.test.ts also fails the build on one).
import registry from "../../../datacore/attributions.json";

export interface CreditSource {
  id: string;
  name: string;
  credit: string;
  on_screen_text: string;
  license: string;
  url: string;
  commercial_ok: boolean | null;
  on_screen: "required" | "credits_page";
  reason: string;
  match: string[];
}

export interface SitePageCredit {
  id: string;
  name: string;
  where: string;
  license: string;
  url: string;
  commercial_ok: boolean | null;
  on_screen: "required" | "credits_page";
  reason: string;
}

export const CREDIT_SOURCES: readonly CreditSource[] = (registry as { sources: CreditSource[] }).sources;
export const SITE_PAGE_CREDITS: readonly SitePageCredit[] = (registry as { site_pages: SitePageCredit[] }).site_pages;
export const CREDITS_UPDATED: string = (registry as { updated: string }).updated;

/** The page every moved credit lives on. */
export const CREDITS_PATH = "/credits";

/** The one link the map's compact attribution control carries (HTML — MapLibre
 *  customAttribution takes markup). Opens in a new tab so the map keeps its
 *  view. */
export const CREDITS_LINK_HTML =
  `<a href="${CREDITS_PATH}" target="_blank" rel="noopener">Credits</a>`;

/** Registry entries an attribution string names (case-sensitive substrings —
 *  "EPA" must not match "separate"). */
export function creditsIn(attribution: string): CreditSource[] {
  return CREDIT_SOURCES.filter((s) => s.match.some((m) => attribution.includes(m)));
}

/** What the map control shows for one source's attribution string:
 *  - no registry match → the original string, untouched (fail-safe);
 *  - otherwise the short on-screen text of each matched entry that has one
 *    (the required credits, plus safety notices like NOT FOR NAVIGATION),
 *    joined with " · "; undefined when none remain (credit moved off screen). */
export function onScreenAttribution(attribution: string | undefined): string | undefined {
  if (!attribution) return attribution;
  const hits = creditsIn(attribution);
  if (hits.length === 0) return attribution;
  const texts: string[] = [];
  for (const h of hits) {
    const t = h.on_screen_text.trim();
    if (t && !texts.includes(t)) texts.push(t);
  }
  return texts.length ? texts.join(" · ") : undefined;
}

/** A source spec with its attribution reduced to the on-screen form. Pure —
 *  returns the same object when nothing changes. */
export function withOnScreenAttribution<T extends { attribution?: string }>(spec: T): T {
  if (!spec || typeof spec !== "object" || typeof spec.attribution !== "string") return spec;
  const next = onScreenAttribution(spec.attribution);
  if (next === spec.attribution) return spec;
  const out = { ...spec };
  if (next === undefined) delete out.attribution;
  else out.attribution = next;
  return out;
}

/** Wrap a MapLibre map's addSource so every source added from here on shows
 *  only its on-screen credit. One seam instead of ~60 call-site edits; the
 *  full credit for everything is on the Credits page. Returns an undo. */
/** The slice of a source spec this module reads; every other field passes
 *  through untouched. */
export type SourceSpecLike = { attribution?: string } & Record<string, unknown>;

export function installCreditFilter(map: { addSource: (id: string, spec: SourceSpecLike) => unknown }): () => void {
  const orig = map.addSource;
  map.addSource = function (this: unknown, id: string, spec: SourceSpecLike) {
    return orig.call(this ?? map, id, withOnScreenAttribution(spec));
  };
  return () => { map.addSource = orig; };
}

/** Items to remove or relicense before billing turns on (MONETIZATION
 *  TRIPWIRE): commercial_ok false or unverified. */
export function tripwireItems(): Array<{ id: string; name: string; license: string; commercial_ok: boolean | null }> {
  return [...CREDIT_SOURCES, ...SITE_PAGE_CREDITS]
    .filter((s) => s.commercial_ok !== true)
    .map((s) => ({ id: s.id, name: s.name, license: s.license, commercial_ok: s.commercial_ok }));
}

/** Shut the map's credits when it opens. MapLibre's own button keeps a class beside the browser's [open]; with only
 *  [open] taken away the first tap opened and shut the credits at once, and it took a second tap to read them. */
export function shutCredits(root: { querySelector(s: string): { removeAttribute(n: string): void; classList: { remove(c: string): void } } | null } | null | undefined): void {
  const el = root?.querySelector(".maplibregl-ctrl-attrib");
  el?.removeAttribute("open");
  el?.classList.remove("maplibregl-compact-show");
}
