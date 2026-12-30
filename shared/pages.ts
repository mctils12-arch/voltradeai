// The site's own addresses, once: the browser title (client/src/lib/pageTitle.ts),
// and what a search result or a shared link says about the page (server/pageHead.ts).
export const SITE_NAME = "VolTradeAI";

export interface SitePage {
  name: string;
  /** One or two plain sentences, true of the page as it stands. Without one the site's own line is used. */
  about?: string;
  /** Pages for one person's account: opened by link as usual, but not offered to search engines. */
  personal?: true;
  /** Opens behind the sign-in: a shared link still says what it is, but a search engine would only see the sign-in page. */
  account?: true;
}

export const PAGES: Readonly<Record<string, SitePage>> = {
  "/pricing": { name: "Pricing", about: "What VolTradeAI costs. You need an account, and some features are free." },
  "/about": { name: "About", about: "An information platform for individual investors. It is not a broker and it does not recommend trades." },
  "/newsletter": { name: "Newsletter", about: "What moved the market and the math behind it. Every issue is free to read. Information, not advice." },
  "/developers": { name: "Developers", about: "The API behind the site: its endpoints, their answers and limits, with examples you can copy." },
  "/credits": { name: "Credits", about: "The data, imagery and models the site is built from, with each source's credit and licence." },
  "/contact": { name: "Contact", about: "Questions, feedback, partnerships or press: how to get in touch." },
  "/careers": { name: "Careers", about: "Open roles, and how to reach us when there are none." },
  "/cameras": { name: "Camera wall", about: "Public traffic and weather cameras you picked on the map, side by side.", account: true },
  "/terms": { name: "Terms" },
  "/planeapp": { name: "Plane tracker", personal: true },
  "/login": { name: "Sign in", personal: true },
  "/profile": { name: "Your profile", personal: true },
  "/reset": { name: "Set a new password", personal: true },
  "/apikeys": { name: "API keys", personal: true },
  "/admin": { name: "Admin", personal: true },
};
