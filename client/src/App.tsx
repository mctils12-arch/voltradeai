import { QueryClientProvider } from "@tanstack/react-query";
import { Route, Switch, useLocation } from "wouter";
import { queryClient } from "@/lib/queryClient";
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
import ProfilePage from "@/pages/profile";
import { RequireAccount, useMe, type Me } from "@/components/RequireAccount";
import { isOwnPage, safeNext } from "@/lib/account";
import "./account.css";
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
function AppDashboard({ me }: { me: Me }) {
  const authenticated = me.authenticated;
  const isOwner = authenticated && !!me.isOwner;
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

  return <Home authenticated={authenticated} authLoading={false} isMobile={isMobile} isOwner={isOwner} />;
}

/** Everything under /app needs an account; an old password-reset link still opens there. */
function AppRoute() {
  const [resetting, setResetting] = useState(() => window.location.search.includes("token="));
  if (resetting) {
    return <LoginPage onLogin={() => {
      window.history.replaceState({}, "", window.location.pathname);
      void queryClient.invalidateQueries({ queryKey: ["/api/auth/me"] });
      setResetting(false);
    }} />;
  }
  return <RequireAccount>{(me) => <AppDashboard me={me} />}</RequireAccount>;
}

/**
 * Standalone login route. Honors `?next=<path>` so users coming from
 * /pricing get sent back to /pricing after login (where the upgrade flow
 * picks them up automatically). Defaults to /app.
 */
function LoginRoute() {
  const [location, navigate] = useLocation();
  const [asked] = useState(() => new URLSearchParams(window.location.search));
  const [next] = useState(() => safeNext(window.location.search)); // internal pages only
  const { data: me } = useMe();
  const go = () => { if (isOwnPage(next)) window.location.assign(next); else navigate(next, { replace: true }); };
  // already signed in: nothing to do here (a password reset still goes ahead)
  const skip = location === "/login" && !asked.has("token") && !!me?.authenticated;
  useEffect(() => { if (skip) go(); }, [skip]);
  if (skip) return <div className="vt-acct-wait" />;
  return (
    <LoginPage
      create={asked.has("new")}
      intro={asked.has("ended") ? "Your sign-in ran out. Sign in again to go back to where you were." : asked.has("next") ? "You need an account for this page. Some features are free." : null}
      onLogin={async () => { await queryClient.invalidateQueries({ queryKey: ["/api/auth/me"] }); go(); }}
    />
  );
}

/** A short address (shared/shortLinks.ts) becomes the app's own before anything is drawn, and leaves no step for Back. */
function ShortLinkRoute() {
  const [path, navigate] = useLocation();
  const to = openShortLink(path)?.to;
  useLayoutEffect(() => { if (to) navigate(to, { replace: true }); }, [to, navigate]);
  return to ? null : <NotFoundPage />;
}

/** The plane page has no sign-in view of its own, so an ended session goes to the sign-in page and back. */
const PlanesRoute = () => <RequireAccount leave>{() => <PlanesPage />}</RequireAccount>;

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
      <Route path="/profile">{() => <RequireAccount>{(me) => <ProfilePage me={me} />}</RequireAccount>}</Route>
      <Route path="/cameras">{() => <RequireAccount leave>{() => <CameraWallPage />}</RequireAccount>}</Route>
      <Route path="/map" component={ShortLinkRoute} />
      <Route path="/data/:id" component={ShortLinkRoute} />
      <Route path="/trade/:id" component={ShortLinkRoute} />
      <Route path="/trade/:id/:sym" component={ShortLinkRoute} />
      <Route path="/app" component={AppRoute} />
      <Route path="/app/:rest*" component={AppRoute} />
      <Route path="/planeapp" component={PlanesRoute} />
      <Route path="/planeapp/:rest*" component={PlanesRoute} />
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
