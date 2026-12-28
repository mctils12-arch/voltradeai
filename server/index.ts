import express, { type Request, Response, NextFunction } from "express";
import compression from "compression";
import { registerRoutes } from "./routes";
import { servingStatsMiddleware } from "./servingStats";
import { registerBillingRoutes } from "./billing";
import { registerNewsletterRoutes } from "./newsletter";
import { serveStatic } from "./static";
import { apiBadPath, apiNotFound } from "./apiNotFound";
import { createServer } from "http";
// ── W6 security-hardening middleware (2026-07-18) ──────────────────────────
// All mounted BELOW, BEFORE routes register. None edit auth.ts/billing.ts.
import { securityHeaders } from "./securityHeaders";
import { requestLog } from "./requestLog";
import { startVisitHistory } from "./visitHistory";
import { globalRateLimit, createStrictAuthLimiter } from "./rateLimit";
import { antiScraping, registerHoneypots } from "./antiScraping";
import { warmupNoStore } from "./warmupNoStore";
import { ownerAccess } from "./ownerAccess";
import { requireOwner } from "./auth";
import { registerRobots } from "./robots";
import { registerAdminStats } from "./adminStats";
import { registerTerms } from "./terms";
import { countLimiter, emailOf, failedSignInLimiter, ipOf, mayLogAnswer, ownSiteLinks } from "./accountGuards";
import { preloadLazyAssets, describePreload } from "./lazyAssets";
import { markBootStage } from "./exitRecorder";
import { reportRequestError, sentryRequestSpans, startSentryServer } from "./sentryServer";

const app = express();
app.set("trust proxy", true); // Bug 36: Railway runs behind a reverse proxy

// ── SECURITY HARDENING — mounted FIRST, before routes (W6, 2026-07-18) ──────
// Order matters: (1) headers on every response, (2) structured request log
// captures all traffic, (3) generous global rate limit, (4) anti-scraping
// scorer on the /api surface + honeypot traps, (5) robots.txt, admin stats,
// and ToS content served ahead of the SPA catch-all. The strict auth limiter
// is mounted on the real login/register paths (from routes.ts/auth.ts) without
// touching auth.ts. See server/compression.test.ts precedent + the mount-order
// pin in server/securityMiddleware.test.ts.
app.use(securityHeaders());
startVisitHistory(); // persisted daily visit ledger fed by requestLog (server/visitHistory.ts)
app.use(requestLog());
app.use(ownerAccess(requireOwner)); // the signed-in owner is not limited by the next two
app.use(globalRateLimit());
app.use(antiScraping());
const strictAuth = createStrictAuthLimiter();
app.use("/api/auth/login", strictAuth.middleware);
app.use("/api/auth/register", strictAuth.middleware);
// Request traces for Sentry (server/sentryServer.ts). Without SENTRY_DSN_SERVER
// this is one boolean test per request: the SDK is never loaded. It observes a
// request's route and status; it rewrites nothing.
app.use(sentryRequestSpans());
registerRobots(app);
registerHoneypots(app);
registerAdminStats(app);
registerTerms(app);
// [REPAIR 2026-07-05, /data load perf] Response compression. Railway's edge
// does NOT gzip for us — an aircraft snapshot was ~0.8MB raw (~120KB
// gzipped) and the powerplants static JSON 800KB (~200KB), refetched by
// every fresh visitor. The default filter skips already-compressed types
// (the wxtile PNG proxy stays untouched). Response-side only, so the
// Stripe webhook's raw-body parsing below is unaffected.
app.use(compression());
// Warm-up answers are never cached, whatever cache time a route set first.
app.use("/api", warmupNoStore);
const httpServer = createServer(app);

declare module "http" {
  interface IncomingMessage {
    rawBody: unknown;
  }
}

// CRITICAL: Stripe webhook is registered FIRST, before express.json(),
// because Stripe signature verification needs the raw request body.
// registerBillingRoutes registers the webhook with its own raw-body parser.
registerBillingRoutes(app);

app.use(
  express.json({ limit: "1mb" }), // Bug 27: body size limit
);

app.use(express.urlencoded({ extended: false }));

// Account guards (server/accountGuards.ts, 2026-12-27). After the body parsers, because
// two of them count per e-mail address. auth.ts itself is untouched.
const QUARTER_HOUR = 15 * 60_000;
app.use("/api/auth/login", failedSignInLimiter({ max: 8, windowMs: QUARTER_HOUR }));
app.use("/api/auth/reset", ownSiteLinks());
app.use("/api/auth/reset", countLimiter({ max: 6, windowMs: QUARTER_HOUR }, ipOf));
app.use("/api/auth/reset", countLimiter({ max: 3, windowMs: QUARTER_HOUR }, emailOf));
app.use("/api/auth/reset-confirm", countLimiter({ max: 10, windowMs: QUARTER_HOUR }, ipOf));
app.use("/api/waitlist", countLimiter({ max: 5, windowMs: QUARTER_HOUR }, ipOf));

// Newsletter archive routes (markdown-backed)
registerNewsletterRoutes(app);

export function log(message: string, source = "express") {
  const formattedTime = new Date().toLocaleTimeString("en-US", {
    hour: "numeric",
    minute: "2-digit",
    second: "2-digit",
    hour12: true,
  });

  console.log(`${formattedTime} [${source}] ${message}`);
}

app.use((req, res, next) => {
  const start = Date.now();
  const path = req.path;
  let capturedJsonResponse: string | undefined = undefined;

  const originalResJson = res.json;
  res.json = function (bodyJson, ...args) {
    // Only an error's text is logged, and never an account answer (accountGuards.ts
    // mayLogAnswer). Before 2026-12-27 every answer was turned into text a second time here.
    if (mayLogAnswer(path, res.statusCode)) capturedJsonResponse = (JSON.stringify(bodyJson) ?? "").slice(0, 500);
    return originalResJson.apply(res, [bodyJson, ...args]);
  };

  res.on("finish", () => {
    const duration = Date.now() - start;
    if (path.startsWith("/api")) {
      let logLine = `${req.method} ${path} ${res.statusCode} in ${duration}ms`;
      if (capturedJsonResponse) {
        logLine += ` :: ${capturedJsonResponse}${capturedJsonResponse.length >= 500 ? "..." : ""}`;
      }

      log(logLine);
    }
  });

  next();
});

// SERVING ROWS (2026-12-06): each /api/data/* route's 5xx share over the last
// hour for the freshness table (server/servingStats.ts). Counter only: it never
// changes a response or its status.
app.use(servingStatsMiddleware());

(async () => {
  // [A7 2026-11-03] Large datacore tables + sharp load on first use by
  // default (server/lazyAssets.ts). VOLTRADE_LAZY_ASSETS=0 preloads them all
  // right here, before any route registers — the pre-A7 boot/memory profile
  // as a rollback that needs no code change. Logged either way so a boot
  // log always says which mode this container is in.
  const assets = await preloadLazyAssets();
  log(describePreload(assets), "lazyAssets");

  await registerRoutes(httpServer, app);
  markBootStage("routes_registered");

  // Every route is registered: an /api address nobody answered is a JSON 404,
  // never the website's page (server/apiNotFound.ts). Before both page fallbacks below.
  app.use("/api", apiNotFound);
  app.use("/api", apiBadPath);

  app.use((err: any, req: Request, res: Response, next: NextFunction) => {
    const status = err.status || err.statusCode || 500;
    const message = err.message || "Internal Server Error";

    console.error("Internal Server Error:", err);
    reportRequestError(err, req, status); // a 5xx goes to Sentry when it is on; never throws

    if (res.headersSent) {
      return next(err);
    }

    return res.status(status).json({ message });
  });

  // importantly only setup vite in development and after
  // setting up all the other routes so the catch-all route
  // doesn't interfere with the other routes
  if (process.env.NODE_ENV === "production") {
    serveStatic(app);
  } else {
    const { setupVite } = await import("./vite");
    await setupVite(httpServer, app);
  }

  // ALWAYS serve the app on the port specified in the environment variable PORT
  // Other ports are firewalled. Default to 5000 if not specified.
  // this serves both the API and the client.
  // It is the only port that is not firewalled.
  const port = parseInt(process.env.PORT || "5000", 10);
  httpServer.listen(
    {
      port,
      host: "0.0.0.0",
    },
    () => {
      log(`serving on port ${port}`);
      markBootStage("listening");
      // AFTER the port is open, so loading the SDK can never delay the first
      // /api/health answer. Without SENTRY_DSN_SERVER nothing is loaded at all.
      void startSentryServer();
    },
  );
})();
