// Every page had the same browser title, so tabs, history and bookmarks could
// not be told apart (site review 2026-12-27). Name first, then the site.
import { useEffect } from "react";
import { PAGES, SITE_NAME } from "../../../shared/pages";
import { DATA_PAGES, openShortLink } from "../../../shared/shortLinks";
import { getActiveTicker, subscribeActiveTicker } from "./activeTicker";

const TABS: Record<string, string> = {
  analyze: "Trade", scanner: "Screener", watchlist: "Watchlist", research: "Research", news: "News",
  planner: "Trade plan", taxes: "Tax estimator", bot: "Bot", dossier: "Dossier", forecast: "Forecast", brain: "Brain",
};

/** The page's name from its address, or null to leave the title alone
 *  (the front page, newsletter issues and popped-out panels name themselves). */
export function pageName(path: string, hash: string, ticker?: string | null): string | null {
  if (path === "/app" || path.startsWith("/app/")) {
    const [tab = "", id = ""] = hash.replace(/^#\/?/, "").split(/[/?]/);
    if (tab === "bot" && id === "pane") return null;
    if (tab === "data") {
      return id && Object.hasOwn(DATA_PAGES, id) ? DATA_PAGES[id].name : "Live map";
    }
    const name = TABS[tab || "analyze"];
    if (!name) return null;
    return name === "Trade" && ticker ? `${ticker} · Trade` : name;
  }
  const flat = path.replace(/\/$/, "");
  // the front page keeps its own title; an issue of the newsletter names itself
  if (!flat || flat.startsWith("/newsletter/")) return null;
  return PAGES[flat]?.name ?? openShortLink(flat)?.name ?? "Page not found";
}

export function pageTitle(path: string, hash: string, ticker?: string | null): string | null {
  const name = pageName(path, hash, ticker);
  return name ? `${name} | ${SITE_NAME}` : null;
}

/** Keeps the browser title in step with the address. Mounted once, in App.
 *  wouter announces pushState/replaceState as events of those names. */
export function usePageTitle(): void {
  useEffect(() => {
    const first = document.title;
    const apply = () => {
      const { pathname, hash } = window.location;
      const t = pageTitle(pathname, hash, getActiveTicker());
      if (t) document.title = t;
      else if (pathname === "/") document.title = first;
    };
    apply();
    const events = ["hashchange", "popstate", "pushState", "replaceState"];
    events.forEach((e) => window.addEventListener(e, apply));
    const off = subscribeActiveTicker(apply);
    return () => { events.forEach((e) => window.removeEventListener(e, apply)); off(); };
  }, []);
}
