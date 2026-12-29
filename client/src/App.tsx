import { QueryClientProvider, useQuery } from "@tanstack/react-query";
import { Route, Switch, useLocation } from "wouter";
import { queryClient, apiRequest } from "@/lib/queryClient";
import { onSessionExpired } from "@/lib/authExpiry";
import { Toaster } from "@/components/ui/toaster";
import { toast } from "@/hooks/use-toast";
import { usePageTitle } from "@/lib/pageTitle";
import Home from "@/pages/home";
import LoginPage from "@/pages/login";
import LandingPage from "@/pages/landing";
import PricingPage from "@/pages/pricing";
import AboutPage from "@/pages/about";
import NewsletterPage from "@/pages/newsletter";
import NewsletterIssuePage from "@/pages/newsletter-issue";
import CareersPage from "@/pages/careers";
import ContactPage from "@/pages/contact";
import NotFoundPage from "@/pages/not-found";
import CreditsPage from "@/pages/credits";
import DevelopersPage from "@/pages/developers";
import ApiKeysPage from "@/pages/apikeys";
import AdminPage from "@/pages/admin";
import CameraWallPage from "@/pages/cameraWall";
import { openShortLink } from "../../shared/shortLinks";
import PlanesPage from "@/pages/planes";
import { Component, ReactNode, useState, useEffect, useLayoutEffect } from "react";

class ErrorBoundary extends Component<{ children: ReactNode }, { error: string | null }> {
  constructor(props: any) {
    super(props);
    this.state = { error: null };
  }
  static getDerivedStateFromError(error: any) {
    return { error: error?.message || "Unknown error" };
  }
  render() {
    if (this.state.error) {
      // Detect a stale-chunk error (post-deploy, browser cached old HTML)
      const isChunkError =
        this.state.error.includes("Failed to fetch dynamically imported module") ||
        this.state.error.includes("Importing a module script failed") ||
        this.state.error.includes("error loading dynamically imported module") ||
        this.state.error.includes("ChunkLoadError");

      return (
        <div style={{ padding: 32, color: '#ff5a6e', fontFamily: 'Geist Mono, monospace', background: '#050a13', minHeight: '100vh' }}>
          <h2 style={{ marginBottom: 16 }}>{isChunkError ? "App was updated." : "Something went wrong."}</h2>
          <p style={{ color: '#b3c2d8', fontFamily: 'Geist, sans-serif', fontSize: 14, marginBottom: 16 }}>
            {isChunkError
              ? "A new version is available. Reload to get the latest."
              : "An unexpected error occurred."}
          </p>
          <pre style={{ fontSize: 11, opacity: 0.5, whiteSpace: 'pre-wrap', maxWidth: 720 }}>{this.state.error}</pre>
          <button
            onClick={() => {
              if (isChunkError) {
                // Hard reload — bypasses cache, forces fresh HTML + JS
                sessionStorage.removeItem("__chunk_reloaded");
                window.location.reload();
              } else {
                this.setState({ error: null });
              }
            }}
            style={{ marginTop: 16, padding: '10px 20px', background: '#4d9fff', color: '#050a13', border: 'none', borderRadius: 6, cursor: 'pointer', fontWeight: 600, fontSize: 14 }}
          >
            {isChunkError ? "Reload now" : "Try Again"}
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

function useMobile(breakpoint = 768) {
  const [mobile, setMobile] = useState(() => window.innerWidth < breakpoint);
  useEffect(() => {
    const mql = window.matchMedia(`(max-width: ${breakpoint - 1}px)`);
    const handler = () => setMobile(window.innerWidth < breakpoint);
    mql.addEventListener("change", handler);
    return () => mql.removeEventListener("change", handler);
  }, [breakpoint]);
  return mobile;
}

/** The actual product: the tabbed dashboard. Lives at /app/* */
function AppDashboard() {
  const { data, isLoading } = useQuery({
    queryKey: ["/api/auth/me"],
    queryFn: async () => {
      const r = await apiRequest("GET", "/api/auth/me");
      return r.json();
    },
    staleTime: 60000,
    retry: false,
  });

  const authenticated = !isLoading && !!data?.authenticated;
  const isOwner = !isLoading && !!data?.isOwner;
  const isMobile = useMobile();

  // Handle Stripe checkout success — invalidate auth (so tier=pro picks up),
  // strip query params from URL so a refresh doesn't re-trigger.
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    if (params.get("checkout") === "success" || params.get("welcome") === "pro") {
      // Refresh auth so tier=pro is reflected immediately
      queryClient.invalidateQueries({ queryKey: ["/api/auth/me"] });
      // The visitor just paid: say it worked, on the page they came back to.
      toast({ title: "Thanks, your payment went through", description: "Your new plan can take a minute to show here." });
      // Strip the query params so the URL is clean on refresh
      window.history.replaceState({}, "", window.location.pathname + window.location.hash);
    }
  }, []);

  // Password reset flow — always show login page when token present
  const hasResetToken = window.location.search.includes("token=");
  if (hasResetToken) {
    return <LoginPage onLogin={() => {
      window.history.replaceState({}, "", window.location.pathname);
      queryClient.invalidateQueries({ queryKey: ["/api/auth/me"] });
    }} />;
  }

  return <Home authenticated={authenticated} authLoading={isLoading} isMobile={isMobile} isOwner={isOwner} />;
}

/**
 * Standalone login route. Honors `?next=<path>` so users coming from
 * /pricing get sent back to /pricing after login (where the upgrade flow
 * picks them up automatically). Defaults to /app.
 */
function LoginRoute() {
  const [, navigate] = useLocation();
  return <LoginPage onLogin={() => {
    queryClient.invalidateQueries({ queryKey: ["/api/auth/me"] });
    const params = new URLSearchParams(window.location.search);
    const next = params.get("next");
    // Only allow internal paths (defense against open-redirect)
    const safeNext = next && next.startsWith("/") && !next.startsWith("//") ? next : "/app";
    navigate(safeNext);
  }} />;
}

/** A short address (shared/shortLinks.ts) becomes the app's own before anything is drawn, and leaves no step for Back. */
function ShortLinkRoute() {
  const [path, navigate] = useLocation();
  const to = openShortLink(path)?.to;
  useLayoutEffect(() => { if (to) navigate(to, { replace: true }); }, [to, navigate]);
  return to ? null : <NotFoundPage />;
}

function AppShell() {
  return (
    <Switch>
      <Route path="/" component={LandingPage} />
      <Route path="/login" component={LoginRoute} />
      {/* the address in the password e-mail; without this route it fell through to the front page */}
      <Route path="/reset" component={LoginRoute} />
      <Route path="/pricing" component={PricingPage} />
      <Route path="/about" component={AboutPage} />
      <Route path="/newsletter/:slug" component={NewsletterIssuePage} />
      <Route path="/newsletter" component={NewsletterPage} />
      <Route path="/careers" component={CareersPage} />
      <Route path="/contact" component={ContactPage} />
      <Route path="/credits" component={CreditsPage} />
      <Route path="/developers" component={DevelopersPage} />
      <Route path="/apikeys" component={ApiKeysPage} />
      <Route path="/admin" component={AdminPage} />
      <Route path="/cameras" component={CameraWallPage} />
      <Route path="/map" component={ShortLinkRoute} />
      <Route path="/data/:id" component={ShortLinkRoute} />
      <Route path="/trade/:id" component={ShortLinkRoute} />
      <Route path="/trade/:id/:sym" component={ShortLinkRoute} />
      <Route path="/app" component={AppDashboard} />
      <Route path="/app/:rest*" component={AppDashboard} />
      <Route path="/planeapp" component={PlanesPage} />
      <Route path="/planeapp/:rest*" component={PlanesPage} />
      {/* Anything else says so; it used to show the front page with no word */}
      <Route component={NotFoundPage} />
    </Switch>
  );
}

function App() {
  usePageTitle();
  // Clear the chunk-error retry flag once the app loads successfully.
  // This lets future stale-chunk failures (after another deploy) trigger a
  // fresh reload instead of being suppressed.
  useEffect(() => {
    sessionStorage.removeItem("__chunk_reloaded");
  }, []);

  // Expired session (field bug 2026-10-28): an app API call answered 401
  // "Not authenticated"/"Session expired" — drop the cached signed-in state
  // so the header, tabs and gates re-read /api/auth/me instead of claiming a
  // session the server no longer has. Home opens the sign-in view itself.
  useEffect(() => onSessionExpired(() => {
    void queryClient.invalidateQueries({ queryKey: ["/api/auth/me"] });
  }), []);

  return (
    <QueryClientProvider client={queryClient}>
      <ErrorBoundary>
        <AppShell />
        <Toaster />
      </ErrorBoundary>
    </QueryClientProvider>
  );
}

export default App;
