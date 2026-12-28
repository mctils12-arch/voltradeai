// Every page had the same browser title, so tabs, history and bookmarks could
// not be told apart (site review 2026-12-27). Name first, then the site.
import { useEffect } from "react";
import { getActiveTicker, subscribeActiveTicker } from "./activeTicker";

export const SITE_NAME = "VolTradeAI";

const ROUTES: Record<string, string> = {
  "/login": "Sign in", "/reset": "Set a new password", "/pricing": "Pricing", "/about": "About",
  "/newsletter": "Newsletter", "/careers": "Careers", "/contact": "Contact", "/credits": "Credits",
  "/terms": "Terms", "/developers": "Developers", "/apikeys": "API keys", "/admin": "Admin",
  "/cameras": "Camera wall",
};

const TABS: Record<string, string> = {
  analyze: "Trade", scanner: "Screener", watchlist: "Watchlist", research: "Research", news: "News",
  planner: "Trade plan", taxes: "Tax estimator", bot: "Bot", dossier: "Dossier", forecast: "Forecast", brain: "Brain",
};

// Ids whose plain words are not just the id with spaces.
const DATA: Record<string, string> = {
  streams: "Data sources", graph: "Everything graph", "validated-signals": "Signals", quality: "Data quality",
  "pipeline-health": "Service status", attention: "Wikipedia attention", ftd: "Fails to deliver",
  "short-volume": "Short sale volume", "occ-volume": "Options volume", cot: "Futures positions", tff: "Financial futures positions",
  filings: "Insider trades", filings13f: "Fund holdings", midas: "Market microstructure", "vix-term-structure": "VIX term structure",
  "fred-macro": "US economic data", "eu-macro": "Europe economic data", "un-comtrade": "World trade",
  "treasury-dts": "Daily Treasury cash", contracts: "Government contracts", imports: "Port imports",
  "nrc-reactor-status": "Nuclear reactor status", "fmcsa-oos": "Truck companies out of service",
};
const CAPS = /\b(eu|un|us|fda|nrc|sec|dtcc|fmcsa|jodi|gnss|vix|xbrl|ats|api|occ)\b/gi;

/** The page's name from its address, or null to leave the title alone
 *  (the front page, newsletter issues and popped-out panels name themselves). */
export function pageName(path: string, hash: string, ticker?: string | null): string | null {
  if (path === "/app" || path.startsWith("/app/")) {
    const [tab = "", id = ""] = hash.replace(/^#\/?/, "").split(/[/?]/);
    if (tab === "bot" && id === "pane") return null;
    if (tab === "data") {
      if (!id) return "Live map";
      const words = DATA[id] ?? id.replace(/-/g, " ").replace(CAPS, (m) => m.toUpperCase());
      return words.charAt(0).toUpperCase() + words.slice(1);
    }
    const name = TABS[tab || "analyze"];
    if (!name) return null;
    return name === "Trade" && ticker ? `${ticker} · Trade` : name;
  }
  const flat = path.replace(/\/$/, "");
  // the front page keeps its own title; an issue of the newsletter names itself
  if (!flat || flat.startsWith("/newsletter/")) return null;
  return ROUTES[flat] ?? "Page not found";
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
