// Each page's own title, description and preview picture, in the HTML itself.
// Until 2026-12-28 every address sent the front page's title, so a shared link
// to the developer page read "the whole world on one live 3D map", and an
// address that does not exist answered with a success code.
import type { Express, Request, Response } from "express";
import { PAGES, SITE_NAME } from "../shared/pages";
import { listedShortLinks, openShortLink } from "../shared/shortLinks";
import { siteOrigin } from "./accountGuards";
import { loadAllIssues } from "./newsletter";

export interface Issue { slug: string; title: string; date?: string; excerpt?: string; subtitle?: string }
export interface Head { status: 200 | 404; title?: string; description?: string; canonical?: string; noindex?: true }

const flat = (pathname: string) => pathname.replace(/\/+$/, "") || "/";

export function headFor(pathname: string, issues: () => readonly Issue[]): Head {
  const p = flat(pathname);
  if (p === "/") return { status: 200, canonical: "/" };
  if (p === "/app" || p.startsWith("/app/")) return { status: 200, canonical: "/app" };
  const own = p.startsWith("/planeapp/") ? "/planeapp" : p; // its lists have addresses of their own
  const page = Object.hasOwn(PAGES, own) ? PAGES[own] : undefined;
  if (page) {
    return { status: 200, title: `${page.name} | ${SITE_NAME}`, description: page.about, canonical: own, ...(page.personal ? { noindex: true as const } : {}) };
  }
  const slug = /^\/newsletter\/([^/]+)$/.exec(p)?.[1];
  if (slug) {
    const issue = issues().find((i) => encodeURIComponent(i.slug) === slug || i.slug === slug);
    if (issue) return { status: 200, title: issue.title.includes(SITE_NAME) ? issue.title : `${issue.title} | ${SITE_NAME}`, description: issue.excerpt || issue.subtitle, canonical: p };
  }
  // a symbol's page points search engines at the page itself: one entry, not one for every symbol
  const link = openShortLink(p);
  if (link) return { status: 200, title: `${link.name} | ${SITE_NAME}`, description: link.about, canonical: link.page };
  return { status: 404, title: `Page not found | ${SITE_NAME}`, noindex: true };
}

const attr = (s: string) => s.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

/** index.html with this page's head. A tag the file does not hold is left alone. */
export function withHead(html: string, head: Head, origin: string): string {
  // a function as the replacement: a "$" in a title is only a "$"
  const set = (s: string, re: RegExp, v: string | undefined) => (v ? s.replace(re, (_m, a: string, b: string) => a + attr(v) + b) : s);
  let out = set(html, /(<title>)[^<]*(<\/title>)/, head.title);
  out = set(out, /(<meta property="og:title" content=")[^"]*(")/, head.title);
  out = set(out, /(<meta name="description" content=")[^"]*(")/, head.description);
  out = set(out, /(<meta property="og:description" content=")[^"]*(")/, head.description);
  const own: string[] = [];
  if (head.noindex) own.push('<meta name="robots" content="noindex">');
  if (head.canonical) {
    const url = attr(origin + head.canonical);
    own.push(`<link rel="canonical" href="${url}">`, `<meta property="og:url" content="${url}">`);
  }
  own.push(
    `<meta property="og:site_name" content="${SITE_NAME}">`, '<meta property="og:type" content="website">',
    `<meta property="og:image" content="${attr(origin)}/share.jpg">`,
    '<meta property="og:image:width" content="1200">', '<meta property="og:image:height" content="630">',
    '<meta property="og:image:alt" content="Live satellites over the Earth on the VolTradeAI map">',
    '<meta name="twitter:card" content="summary_large_image">',
  );
  return out.replace("</head>", () => `${own.join("\n    ")}\n  </head>`);
}

export function sitemapXml(origin: string, issues: readonly Issue[]): string {
  const open = Object.entries(PAGES).filter(([, p]) => !p.personal).map(([path]) => path).concat(listedShortLinks()).map((path) => ({ path, day: undefined as string | undefined }));
  const all = [{ path: "/", day: undefined as string | undefined }, { path: "/app", day: undefined as string | undefined }, ...open,
    ...issues.map((i) => ({ path: `/newsletter/${encodeURIComponent(i.slug)}`, day: /^\d{4}-\d{2}-\d{2}$/.test(i.date ?? "") ? i.date : undefined }))];
  const rows = all.map((u) => `  <url><loc>${attr(origin + u.path)}</loc>${u.day ? `<lastmod>${u.day}</lastmod>` : ""}</url>`);
  return `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${rows.join("\n")}\n</urlset>\n`;
}

/** Issues for the head and the sitemap; the date as text whatever the file's front matter made of it. */
export const publishedIssues = (): Issue[] =>
  loadAllIssues().map((i) => {
    const d: unknown = i.date;
    return { slug: i.slug, title: i.title, excerpt: i.excerpt, subtitle: i.subtitle, date: d instanceof Date ? d.toISOString().slice(0, 10) : String(d ?? "") };
  });

export function registerSitemap(app: Express, issues: () => readonly Issue[] = publishedIssues): void {
  app.get("/sitemap.xml", (_req: Request, res: Response) => {
    res.setHeader("Cache-Control", "public, max-age=3600");
    res.type("application/xml").send(sitemapXml(siteOrigin(), issues()));
  });
}
