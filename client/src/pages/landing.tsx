import { useEffect, useRef } from "react";
import { releaseGl } from "@/lib/glContexts";
import { useLocation } from "wouter";

// Vite supports importing files as raw strings with the ?raw suffix.
// This keeps the landing markup and styles in plain files (easy to edit)
// while bundling them into the React component.
import landingStyles from "./_landing_styles.css.txt?raw";
import landingBody from "./_landing_body.html.txt?raw";
import { withObjects } from "./landingObjects";
import { statViews, STAT_FETCH_TIMEOUT_MS, STAT_RETRY_MS, STAT_MAX_TRIES, type StatView } from "./landingStats";

const landingHtml = withObjects(landingBody);

export default function LandingPage() {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [, navigate] = useLocation();

  useEffect(() => {
    let cancelled = false;
    let cleanups: Array<() => void> = [];

    // [data-route] links go through wouter (no full page reload). Attached
    // straight away: nothing on this page waits for a third-party script.
    const root = rootRef.current;
    if (root) {
      const onClick = (e: MouseEvent) => {
        if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
        const route = (e.target as HTMLElement).closest("a[data-route]")?.getAttribute("data-route");
        if (!route) return;
        e.preventDefault();
        navigate(route);
      };
      root.addEventListener("click", onClick);
      cleanups.push(() => root.removeEventListener("click", onClick));
    }

    // Signed in already: the buttons say "Open the map" instead of "Log in", and the page says whose account it is.
    fetch("/api/auth/me", { credentials: "include" }).then((r) => r.json()).then((me: { authenticated?: boolean; email?: string }) => {
      if (cancelled || !root || !me?.authenticated) return;
      const put = (id: string, text: string) => { const el = document.getElementById(id); if (el) el.textContent = text; };
      put("me-email", me.email ?? "your account"); put("me-letter", (me.email ?? "").charAt(0));
      root.dataset.account = "in";
    }).catch(() => { /* no answer: the signed-out buttons work for everybody */ });
    const out = document.getElementById("me-out") as HTMLButtonElement | null;
    if (out) {
      const onOut = () => {
        out.disabled = true;
        fetch("/api/auth/logout", { method: "POST", credentials: "include" })
          .then((r) => { if (!r.ok) throw new Error(String(r.status)); window.location.assign("/"); }) // a fresh page, with Log in
          .catch(() => { out.disabled = false; out.textContent = "Try again"; });
      };
      out.addEventListener("click", onOut);
      cleanups.push(() => out.removeEventListener("click", onOut));
    }

    // ── DATA INTELLIGENCE section wiring (additive, directive 2026-07-04).
    // Live stats and the early-access form must work even if the globe
    // cannot start: content degrades to placeholders, never to a dead form.
    // Real self-updating counters (hero-refinements 2026-07-05): one
    // endpoint computed server-side from the registry + the archive —
    // never hardcoded, never a phantom field (the old code summed a
    // `samples` field prod never returned, which is why observations
    // showed a dash in production).
    // 2026-11-05 (landingStats.ts): every counter resolves to a designed
    // state within one timed-out request — a number, "counting…" while the
    // server's first count runs, "retrying…" / "unavailable" when the
    // request fails; the placeholder no longer reads as an accent-blue bar.
    // Bounded retries.
    const show = (id: string, v: StatView) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.textContent = v.text;
      el.dataset.state = v.state;
    };
    let statTries = 0;
    let statTimer = 0;
    let statCtl: AbortController | null = null;
    const loadStats = () => {
      statTries += 1;
      const ctl = new AbortController();
      statCtl = ctl;
      const abortTimer = window.setTimeout(() => ctl.abort(), STAT_FETCH_TIMEOUT_MS);
      fetch("/api/data/platform/stats", { signal: ctl.signal })
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => null)
        .then((d) => {
          window.clearTimeout(abortTimer);
          if (cancelled) return;
          const v = statViews(d, statTries < STAT_MAX_TRIES);
          show("di-layers", v.layers);
          show("di-streams", v.streams);
          show("di-samples", v.observations);
          if (v.retry) statTimer = window.setTimeout(loadStats, STAT_RETRY_MS);
        });
    };
    loadStats();
    cleanups.push(() => { window.clearTimeout(statTimer); statCtl?.abort(); });
    const form = document.getElementById("dataintel-waitlist");
    if (form) {
      const onSubmit = (e: Event) => {
        e.preventDefault();
        const input = document.getElementById("di-email") as HTMLInputElement | null;
        const msg = document.getElementById("di-waitlist-msg");
        const email = input?.value?.trim() || "";
        if (!email) { if (msg) msg.textContent = "Enter an email address."; return; }
        if (msg) msg.textContent = "Sending…";
        fetch("/api/waitlist", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email, source: "landing" }),
        }).then((r) => r.json()).then((d) => {
          if (!msg) return;
          if (d?.ok) {
            msg.textContent = d.status === "duplicate"
              ? "You're already on the list."
              : "You're on the list. We'll write when they open.";
            if (input) input.value = "";
          } else {
            msg.textContent = d?.error === "valid email required"
              ? "Check that email address and try again."
              : "That didn't go through. Try again.";
          }
        }).catch(() => { if (msg) msg.textContent = "No connection. Try again."; });
      };
      form.addEventListener("submit", onSubmit);
      cleanups.push(() => form.removeEventListener("submit", onSubmit));
    }

    // ── HERO GLOBE (directive 2026-07-05, #data-intel only): live rotating
    // globe as the section background — REAL aircraft/vessels/sites on a
    // land silhouette from OUR self-hosted boundaries (no external tiles).
    // Gated on: section approaching the viewport (no cost until scrolled
    // near), WebGL availability, and maplibre's lazy chunk loading. Any
    // failure leaves the styled dark backdrop — never a janky globe.
    // Rotation pauses off-screen, on hidden tabs, and under
    // prefers-reduced-motion. interactive:false + pointer-events:none —
    // the hero can never hijack scroll.
    (() => {
      const slot = document.getElementById("di-globe");
      if (!slot) return;
      const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
      let booted = false;
      let inView = false;
      let raf = 0;
      let refreshIv = 0;
      let globeMap: any = null;

      const webglOk = () => {
        try {
          const c = document.createElement("canvas");
          const gl = (c.getContext("webgl2") || c.getContext("webgl")) as WebGLRenderingContext | null;
          releaseGl(gl); // it was only a question
          return Boolean(gl);
        } catch { return false; }
      };

      const bootGlobe = async () => {
        if (booted || cancelled) return;
        booted = true;
        if (!webglOk()) return; // graceful: backdrop stays
        // Mission-control prominence (2026-07-05) with a graceful phone
        // density cap: fewer points and a slightly smaller sphere under
        // 640px so the frame rate never stutters — cap density, never
        // let it stutter (DESIGN.md budget).
        const phone = window.innerWidth < 640;
        const AIR_CAP = phone ? 500 : 1200;
        const SEA_CAP = phone ? 300 : 800;
        try {
          // Symbols come from the SAME shared icon registry the /data map
          // uses (lib/mapIcons SDF shapes + classifiers) — globe and map
          // can never diverge, and future icon improvements land here
          // automatically. Lazy-imported alongside maplibre so the landing
          // initial chunk stays lean.
          const [{ default: maplibregl }, icons] = await Promise.all([
            import("maplibre-gl"),
            import("../lib/mapIcons"),
          ]);
          if (cancelled) return;
          globeMap = new maplibregl.Map({
            container: slot,
            interactive: false,
            attributionControl: false,
            style: {
              version: 8,
              projection: { type: "globe" } as any,
              sources: {},
              layers: [{ id: "space", type: "background", paint: { "background-color": "#04070f" } }],
            } as any,
            center: [-50, 22],
            // 1200px and up the slot is only the right side of the section
            zoom: phone ? 1.15 : window.matchMedia("(min-width: 1200px)").matches ? 1.6 : 1.45,
          });
          globeMap.on("load", async () => {
            if (cancelled) return;
            const safeJson = (u: string) => fetch(u).then((r) => r.json()).catch(() => null);
            // the map's data needs an account (2026-12-28); this page gets a thinned copy (server/publicGlobe.ts)
            const [land, live] = await Promise.all([safeJson("/api/data/boundaries"), safeJson("/api/public/globe")]);
            const aircraft = live, vessels = live, sites = live;
            if (cancelled || !globeMap) return;
            if (land?.features) {
              globeMap.addSource("di-land", { type: "geojson", data: land });
              globeMap.addLayer({
                id: "di-land-fill", type: "fill", source: "di-land",
                paint: { "fill-color": "#1b3560", "fill-outline-color": "#3a67a6" },
              });
            }
            // graticule: 20° grid — the mission-control read
            const grat: any = { type: "FeatureCollection", features: [] as any[] };
            for (let lon = -180; lon <= 180; lon += 20) {
              const line = [];
              for (let la = -85; la <= 85; la += 5) line.push([lon, la]);
              grat.features.push({ type: "Feature", geometry: { type: "LineString", coordinates: line }, properties: {} });
            }
            for (let la = -60; la <= 60; la += 20) {
              const line = [];
              for (let lon = -180; lon <= 180; lon += 5) line.push([lon, la]);
              grat.features.push({ type: "Feature", geometry: { type: "LineString", coordinates: line }, properties: {} });
            }
            globeMap.addSource("di-grat", { type: "geojson", data: grat });
            globeMap.addLayer({ id: "di-grat-l", type: "line", source: "di-grat",
              paint: { "line-color": "#1a2f52", "line-width": 0.6, "line-opacity": 0.8 } });
            // Real vehicle symbols (directive 2026-07-05): registry SDF
            // silhouettes per class/type, heading-rotated where the feed
            // carries it. Where classification is missing, a varied default
            // (by place in the list) keeps the mix believable — real classification always wins
            // when the feed provides it (ADS-B type/category, AIS shiptype).
            icons.serveIcons(globeMap);
            const AIR_DEFAULTS = ["vt-jet", "vt-jet", "vt-jet", "vt-prop", "vt-plane"];
            const SEA_DEFAULTS = ["vt-cargo", "vt-tanker", "vt-cargo", "vt-boat"];
            const airFeatures = (rows: any[]) => ({
              type: "FeatureCollection",
              features: (rows || []).map((a: any, i: number) => {
                const cls = icons.classifyAircraft(a.type, a.category);
                return {
                  type: "Feature",
                  geometry: { type: "Point", coordinates: [a.lon, a.lat] },
                  properties: {
                    icon: cls === "unknown"
                      ? AIR_DEFAULTS[i % AIR_DEFAULTS.length]
                      : icons.AIRCRAFT_ICON[cls],
                    heading: a.heading ?? 0,
                  },
                };
              }),
            });
            const seaFeatures = (rows: any[]) => ({
              type: "FeatureCollection",
              features: (rows || []).map((v: any, i: number) => ({
                type: "Feature",
                geometry: { type: "Point", coordinates: [v.lon, v.lat] },
                properties: {
                  icon: v.shiptype == null
                    ? SEA_DEFAULTS[i % SEA_DEFAULTS.length]
                    : icons.VESSEL_ICON[icons.classifyVessel(v.shiptype)],
                  heading: v.cog ?? 0,
                },
              })),
            });
            // Symbol layers are the SDF path the /data map profiled (M4
            // 2026-07-03, fill-rate bound): small fixed icon-size at globe
            // zoom + the phone density caps above keep the frame budget —
            // simplify/cap, never stutter (DESIGN.md).
            if (aircraft?.aircraft?.length) {
              globeMap.addSource("di-air", { type: "geojson", data: airFeatures(aircraft.aircraft.slice(0, AIR_CAP)) });
              globeMap.addLayer({ id: "di-air-p", type: "symbol", source: "di-air",
                layout: {
                  "icon-image": ["get", "icon"],
                  "icon-size": phone ? 0.26 : 0.32,
                  "icon-rotate": ["get", "heading"],
                  "icon-rotation-alignment": "map",
                  "icon-allow-overlap": true,
                  "icon-ignore-placement": true,
                },
                paint: { "icon-color": "#5fb0ff", "icon-opacity": 0.95 } });
            }
            if (vessels?.vessels?.length) {
              globeMap.addSource("di-sea", { type: "geojson", data: seaFeatures(vessels.vessels.slice(0, SEA_CAP)) });
              globeMap.addLayer({ id: "di-sea-p", type: "symbol", source: "di-sea",
                layout: {
                  "icon-image": ["get", "icon"],
                  "icon-size": phone ? 0.24 : 0.3,
                  "icon-rotate": ["get", "heading"],
                  "icon-rotation-alignment": "map",
                  "icon-allow-overlap": true,
                  "icon-ignore-placement": true,
                },
                paint: { "icon-color": "#4ade80", "icon-opacity": 0.9 } });
            }
            if (sites?.sites?.length) {
              globeMap.addSource("di-sites", { type: "geojson", data: {
                type: "FeatureCollection",
                features: sites.sites.map((s: any) => ({
                  type: "Feature",
                  geometry: { type: "Point", coordinates: [s.lon, s.lat] },
                  properties: { icon: icons.SITE_ICON[s.category] || "vt-tank" },
                })),
              } });
              // category silhouettes (anchor/tank cluster/factory), upright —
              // sites never rotate; SDF halo keeps the amber glow read
              globeMap.addLayer({ id: "di-sites-p", type: "symbol", source: "di-sites",
                layout: {
                  "icon-image": ["get", "icon"],
                  "icon-size": phone ? 0.42 : 0.5,
                  "icon-allow-overlap": true,
                  "icon-ignore-placement": true,
                },
                paint: { "icon-color": "#fbb24c",
                         "icon-halo-color": "rgba(251,178,76,0.35)", "icon-halo-width": 1.3 } });
            }
            // live movement: refresh aircraft positions while the hero is on
            // screen (30s — one light request; the visual motion between
            // refreshes comes from the rotation)
            refreshIv = window.setInterval(async () => {
              if (!inView || document.hidden || cancelled || !globeMap) return;
              const d = await safeJson("/api/public/globe");
              const src: any = globeMap.getSource("di-air");
              if (d?.aircraft?.length && src) src.setData(airFeatures(d.aircraft.slice(0, AIR_CAP)));
            }, 30_000);
            // harness hook (mirrors /data's __vtMap): lets the visual
            // harness assert the globe's layers/symbols without reaching
            // into module scope
            (window as any).__vtGlobe = globeMap;
            if (!reduced) {
              const spin = () => {
                if (cancelled || !globeMap) return;
                if (inView && !document.hidden) {
                  const c = globeMap.getCenter();
                  globeMap.setCenter([c.lng + 0.02, c.lat]);
                }
                raf = requestAnimationFrame(spin);
              };
              raf = requestAnimationFrame(spin);
            }
          });
        } catch {
          /* graceful: styled backdrop stays */
        }
      };

      const io = new IntersectionObserver((entries) => {
        for (const e of entries) {
          inView = e.isIntersecting;
          if (e.isIntersecting) bootGlobe();
        }
      }, { rootMargin: "400px" });
      const section = document.getElementById("data-intel");
      if (section) io.observe(section);
      cleanups.push(() => {
        io.disconnect();
        if (raf) cancelAnimationFrame(raf);
        if (refreshIv) window.clearInterval(refreshIv);
        try { globeMap?.remove(); } catch {}
        globeMap = null;
        try { delete (window as any).__vtGlobe; } catch {}
      });
    })();

    // ── STOCKS section backdrop (2026-12-28, marketsEarth.ts): loaded when the
    // section is near. If it can't start, the plain dark section stays.
    const earth = document.getElementById("markets-earth") as HTMLCanvasElement | null;
    if (earth) {
      const near = new IntersectionObserver((entries) => {
        if (!entries.some((e) => e.isIntersecting)) return;
        near.disconnect();
        import("./marketsEarth")
          .then((m) => (cancelled ? undefined : m.startMarketsEarth(earth)))
          .then((stop) => { if (!stop) return; if (cancelled) stop(); else cleanups.push(stop); })
          .catch(() => { /* the plain dark section stays */ });
      }, { rootMargin: "500px" });
      near.observe(earth);
      cleanups.push(() => near.disconnect());
    }

    return () => {
      cancelled = true;
      cleanups.forEach((fn) => fn());
    };
  }, [navigate]);

  return (
    <div ref={rootRef} className="vt-landing-root">
      {/* Inline the page-specific styles. Scoping isn't needed because this
          page is rendered exclusively at the "/" route. */}
      <style dangerouslySetInnerHTML={{ __html: landingStyles }} />
      <div dangerouslySetInnerHTML={{ __html: landingHtml }} />
    </div>
  );
}
