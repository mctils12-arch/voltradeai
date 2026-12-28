// CAMERA VIEWER — floating, draggable, resizable panels over the map (item
// 22). Not a full-screen card and not a page: the globe stays visible and
// interactive behind it. Up to MAX_VIEWERS open at once, stacked; each
// remembers its box for the session; every box is refit to stay fully
// on-screen and clear of the layers panel on drag, resize, pinch, window
// resize and rotation (Standing UI Law). The still loads only when the
// viewer opens, refreshes at the source's own period, pauses off-screen /
// in a hidden tab, and stops on close (lib/cameras.ts StillRefresher).
// Phones get a smaller floating panel with finger-sized handles; "Expand"
// shows the full-screen card and "Restore" returns to the floating panel.

import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { createPortal } from "react-dom";
import { GripVertical, LayoutGrid, Maximize2, Minimize2, X } from "lucide-react";
import "./cameraViewer.css";
import type Hls from "hls.js";
import {
  type Box, type Camera, MAX_VIEWERS, StillRefresher, cameraById, allCameras, camerasAlongRoute, closeCameraViewer,
  defaultViewerSize, fitViewer, fmtAge, loadViewerBox, openCameraViewer, openCameraViewers, pinchResize, roadLabel,
  saveViewerBox, stackedOrigin, stillAge, subscribeCameraViewers, type CameraSource,
} from "@/lib/cameras";
import { addToWall, openWallWindow, readWall, writeWall } from "@/lib/cameraWall";
import { fmtCelsius, fmtMetersPerSec, fmtKm, fmtMeters, subscribeUnits } from "@/lib/units";

const ICON = { size: 16, strokeWidth: 1.75, "aria-hidden": true } as const;

// the layers panel and the map controls are never covered (Standing UI Law); other
// floating panels are the panel arbiter's job once PR #2000 lands
const AVOID_SELECTOR = ".vt-layer-panel, .vt-nav-cluster, .vt-nav-fab";
const ROUTE_LIST_CAP = 12;
let zTop = 0;

/** The map page's box (below the top bar, above a phone's bottom tab bar):
 *  a viewer never sits under the app chrome. Falls back to the window. */
function boundsBox(): Box {
  const page = document.querySelector<HTMLElement>("[data-vt-map]");
  const r = page?.getBoundingClientRect();
  if (r && r.width > 0 && r.height > 0) {
    const top = Math.max(0, r.top), bottom = Math.min(window.innerHeight, r.bottom);
    const left = Math.max(0, r.left), right = Math.min(window.innerWidth, r.right);
    if (right - left > 0 && bottom - top > 0) return { left, top, width: right - left, height: bottom - top };
  }
  return { left: 0, top: 0, width: window.innerWidth, height: window.innerHeight };
}
function avoidBoxes(): Box[] {
  return Array.from(document.querySelectorAll<HTMLElement>(AVOID_SELECTOR)).map((el) => {
    const r = el.getBoundingClientRect();
    return { left: r.left, top: r.top, width: r.width, height: r.height };
  }).filter((b) => b.width > 0 && b.height > 0);
}

function compass(deg: number): string {
  const pts = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  return pts[Math.round(deg / 45) % 8];
}

function sensorValue(v: number | string | null, unit: string | null): string {
  if (v == null) return "no data";
  if (typeof v === "number") {
    if (unit === "C") return fmtCelsius(v);
    if (unit === "m/s") return fmtMetersPerSec(v);
    if (unit === "km") return fmtKm(v, 1);
    if (unit === "m") return fmtMeters(v, 1); // wave height (NDBC buoy cameras)
    return `${v}${unit ? ` ${unit}` : ""}`;
  }
  return `${v}${unit ? ` ${unit}` : ""}`;
}

export function CameraViewers({ sources }: { sources: readonly CameraSource[] }) {
  const ids = useSyncExternalStore(subscribeCameraViewers, openCameraViewers, openCameraViewers);
  useSyncExternalStore(subscribeUnits, () => 0, () => 0);
  return (
    <>
      {ids.map((id, i) => {
        const cam = cameraById(id);
        if (!cam) return null;
        return <CameraViewer key={id} cam={cam} slot={i} source={sources.find((s) => s.id === cam.source)} />;
      })}
    </>
  );
}

/** One camera's still: loads on mount, refreshes at the source's period, pauses off-screen
 *  and in a hidden tab, stops on unmount. Shared by the floating viewer and the camera wall.
 *  `placement`: changes when the panel's element is replaced (full screen), so the new one is watched. */
export function useCameraStill(cam: Camera, ref: React.RefObject<HTMLElement | null>, placement: unknown = null) {
  const [img, setImg] = useState<{ url: string; ageMs: number | null; basis: string | null; stale: boolean; at: number } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const urlRef = useRef<string | null>(null);
  const onScreen = useRef(true);
  const syncRef = useRef<() => void>(() => {});
  // lazy still: loads on open, source-period refresh, pause off-screen, stop on close
  useEffect(() => {
    let alive = true;
    let ctrl: AbortController | null = null;
    const load = async () => {
      ctrl?.abort();
      ctrl = new AbortController();
      try {
        const r = await fetch(`/api/data/cameras/still/${encodeURIComponent(cam.id)}`, { signal: ctrl.signal });
        if (!alive) return;
        if (!r.ok) { setErr(r.status === 503 ? "Still unavailable right now" : `Still unavailable (${r.status})`); return; }
        const blob = await r.blob();
        if (!alive) return;
        const a = stillAge(r.headers, Date.now());
        const url = URL.createObjectURL(blob);
        if (urlRef.current) URL.revokeObjectURL(urlRef.current);
        urlRef.current = url;
        setErr(null);
        setImg({ url, ageMs: a.ageMs, basis: a.basis, stale: a.stale, at: Date.now() });
      } catch (e) {
        if (alive && !(e instanceof DOMException && e.name === "AbortError")) setErr("Still unavailable right now");
      }
    };
    const refresher = new StillRefresher(() => { void load(); }, cam.still_update_s);
    const sync = () => refresher.setVisible(onScreen.current && document.visibilityState !== "hidden");
    syncRef.current = sync;
    document.addEventListener("visibilitychange", sync);
    refresher.start();
    return () => {
      alive = false;
      refresher.stop();
      ctrl?.abort();
      document.removeEventListener("visibilitychange", sync);
      if (urlRef.current) { URL.revokeObjectURL(urlRef.current); urlRef.current = null; }
    };
  }, [cam.id, cam.still_update_s]);
  useEffect(() => {
    if (typeof IntersectionObserver === "undefined" || !ref.current) return;
    const io = new IntersectionObserver((es) => { onScreen.current = es[es.length - 1].isIntersecting; syncRef.current(); });
    io.observe(ref.current);
    return () => io.disconnect();
  }, [ref, placement]);
  return { img, err, setErr };
}

function CameraViewer({ cam, slot, source }: { cam: Camera; slot: number; source?: CameraSource }) {
  const ref = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState<Box>(() => {
    const b = boundsBox();
    const saved = loadViewerBox(slot);
    if (saved) return fitViewer(saved, b, avoidBoxes());
    const size = defaultViewerSize(b.width, b.height);
    const first = b.width < 768 ? { left: 8, top: Math.max(56, b.height - size.height - 96) } : { left: b.width - size.width - 72, top: 76 };
    // a phone holds two viewers: the second opens above the first, not on top of it
    const at = b.width < 768 ? { left: first.left, top: first.top - slot * (size.height + 8) } : stackedOrigin(slot, first);
    return fitViewer({ ...at, ...size }, b, avoidBoxes());
  });
  const [expanded, setExpanded] = useState(false);
  const wide = boundsBox().width >= 768;
  const [z, setZ] = useState(() => ++zTop);
  const { img, err, setErr } = useCameraStill(cam, ref, expanded);
  // live video first wherever the source publishes a stream (falls back to the still on error)
  const [live, setLive] = useState(() => !!cam.stream_url);
  const [now, setNow] = useState(() => Date.now());

  // remember per session
  useEffect(() => { saveViewerBox(slot, box); }, [slot, box]);

  // refit on window resize / rotation
  useEffect(() => {
    const refit = () => setBox((b) => fitViewer(b, boundsBox(), avoidBoxes()));
    window.addEventListener("resize", refit);
    window.addEventListener("orientationchange", refit);
    return () => { window.removeEventListener("resize", refit); window.removeEventListener("orientationchange", refit); };
  }, []);

  // the age label ticks while open (text only — no map work)
  useEffect(() => {
    const h = setInterval(() => setNow(Date.now()), 15_000);
    return () => clearInterval(h);
  }, []);

  // full screen: the phone's Back button and Escape return to the small viewer,
  // instead of leaving the map
  useEffect(() => {
    if (!expanded) return;
    window.history.pushState({ ...window.history.state, vtCam: cam.id }, "");
    const shrink = () => setExpanded(false);
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") shrink(); };
    window.addEventListener("popstate", shrink);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("popstate", shrink);
      window.removeEventListener("keydown", onKey);
      if (window.history.state?.vtCam === cam.id) window.history.back(); // closed by a button: drop the extra entry
    };
  }, [expanded, cam.id]);

  // drag (header) — pointer events, works with a finger too
  const drag = useRef<{ dx: number; dy: number } | null>(null);
  const onHeadDown = (e: React.PointerEvent) => {
    if (expanded || (e.target as Element).closest("button")) return;
    drag.current = { dx: e.clientX - box.left, dy: e.clientY - box.top };
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    e.preventDefault();
  };
  const onHeadMove = (e: React.PointerEvent) => {
    if (!drag.current) return;
    const d = drag.current;
    setBox((b) => fitViewer({ ...b, left: e.clientX - d.dx, top: e.clientY - d.dy }, boundsBox()));
  };
  const onHeadUp = () => {
    if (!drag.current) return;
    drag.current = null;
    setBox((b) => fitViewer(b, boundsBox(), avoidBoxes()));
  };

  // corner resize
  const rs = useRef<{ x: number; y: number; w: number; h: number } | null>(null);
  const onResizeDown = (e: React.PointerEvent) => {
    rs.current = { x: e.clientX, y: e.clientY, w: box.width, h: box.height };
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    e.preventDefault(); e.stopPropagation();
  };
  const onResizeMove = (e: React.PointerEvent) => {
    const r = rs.current;
    if (!r) return;
    setBox((b) => fitViewer({ ...b, width: r.w + e.clientX - r.x, height: r.h + e.clientY - r.y }, boundsBox()));
  };
  const onResizeUp = () => {
    if (!rs.current) return;
    rs.current = null;
    setBox((b) => fitViewer(b, boundsBox(), avoidBoxes()));
  };

  // pinch on the image resizes the viewer (mobile)
  const pts = useRef(new Map<number, { x: number; y: number }>());
  const pinch = useRef<{ d: number; w: number; h: number } | null>(null);
  const dist = () => { const [a, b] = Array.from(pts.current.values()); return a && b ? Math.hypot(a.x - b.x, a.y - b.y) : 0; };
  const onBodyDown = (e: React.PointerEvent) => {
    if (e.pointerType !== "touch") return;
    pts.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pts.current.size === 2) pinch.current = { d: dist(), w: box.width, h: box.height };
  };
  const onBodyMove = (e: React.PointerEvent) => {
    if (!pts.current.has(e.pointerId)) return;
    pts.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const p = pinch.current;
    if (p && pts.current.size === 2) {
      const size = pinchResize({ width: p.w, height: p.h }, p.d, dist(), boundsBox());
      setBox((b) => fitViewer({ ...b, ...size }, boundsBox()));
    }
  };
  const onBodyUp = (e: React.PointerEvent) => {
    pts.current.delete(e.pointerId);
    if (pts.current.size < 2 && pinch.current) { pinch.current = null; setBox((b) => fitViewer(b, boundsBox(), avoidBoxes())); }
  };

  const along = useMemo(() => camerasAlongRoute(allCameras(), cam.road?.ref), [cam.road?.ref]);
  // HLS plays natively only in Safari; everywhere else (Chrome on Android, desktop) hls.js plays it
  const canHls = useMemo(() => !!cam.stream_url && typeof document !== "undefined" && (nativeHls() || mseHls()), [cam.stream_url]);

  const ageMs = img?.ageMs == null ? null : img.ageMs + (now - img.at);
  const style: React.CSSProperties = expanded ? {} : { left: box.left, top: box.top, width: box.width, height: box.height, zIndex: 32 + Math.min(z, 60) };

  const panel = (
    <div
      ref={ref}
      className={`vt-cam-viewer${expanded ? " vt-cam-viewer--expanded" : ""}`}
      style={style}
      role="dialog"
      aria-label={`Camera: ${cam.name}`}
      data-vt-camera-viewer={cam.id}
      onPointerDown={() => setZ(++zTop) /* bring to front without reordering the DOM (keeps pointer capture) */}>
      <div className="vt-cam-head" onPointerDown={onHeadDown} onPointerMove={onHeadMove} onPointerUp={onHeadUp} onPointerCancel={onHeadUp}>
        <span className="vt-cam-grip" aria-hidden><GripVertical size={14} strokeWidth={1.75} /></span>
        <span className="vt-cam-title" title={cam.name}>{cam.name}</span>
        {wide && (
          <button type="button" className="vt-cam-btn" aria-label="Move to camera wall" title="Move to camera wall"
            onClick={() => { writeWall(addToWall(readWall(), cam)); closeCameraViewer(cam.id); openWallWindow(); }}><LayoutGrid {...ICON} /></button>
        )}
        <button type="button" className="vt-cam-btn" onClick={() => setExpanded((x) => !x)} aria-label={expanded ? "Restore floating viewer" : "Expand to full screen"}>
          {expanded ? <Minimize2 {...ICON} /> : <Maximize2 {...ICON} />}
        </button>
        <button type="button" className="vt-cam-btn" onClick={() => closeCameraViewer(cam.id)} aria-label="Close camera viewer"><X {...ICON} /></button>
      </div>
      <div className="vt-cam-body" onPointerDown={onBodyDown} onPointerMove={onBodyMove} onPointerUp={onBodyUp} onPointerCancel={onBodyUp}>
        <div className="vt-cam-img">
          {live && canHls ? (
            <LiveVideo src={cam.stream_url!} onFail={() => { setLive(false); setErr("Live video unavailable, showing the latest still"); }} />
          ) : img ? (
            <img src={img.url} alt={`Latest still from ${cam.name}`} draggable={false} />
          ) : (
            <div className="vt-cam-skel">{err ?? "Loading latest still…"}</div>
          )}
        </div>
        <div className="vt-cam-age" data-vt-camera-age>
          {live && canHls ? "Live stream (source-published)" : img ? (
            <>
              <b>Photo · {fmtAge(ageMs)}</b>
              {img.basis === "source" ? " · source time" : img.basis === "fetched" ? " · our fetch time" : ""}
              {img.stale ? " · source rate limit, last still shown" : ""}
            </>
          ) : null}
          {err && img ? <span className="vt-cam-err"> · {err}</span> : null}
          {canHls && (
            <button type="button" className="vt-cam-link" onClick={() => setLive((x) => !x)}>{live ? "Show still" : "Live video"}</button>
          )}
        </div>
        <dl className="vt-cam-facts">
          {!cam.stream_url && (<><dt>Live video</dt><dd>not shared by this source, so this is its newest photo</dd></>)}
          <dt>Camera direction</dt>
          <dd>{cam.heading_deg == null ? "not published by the source" : `faces ${Math.round(cam.heading_deg)}° (${compass(cam.heading_deg)})`}</dd>
          {cam.road && (cam.road.ref || cam.road.travel_direction) ? (<>
            <dt>Road</dt>
            <dd>{roadLabel(cam)}{cam.road.travel_direction ? " (direction of travel)" : ""}{cam.road.locality ? ` · near ${cam.road.locality}` : ""}</dd>
          </>) : null}
          <dt>Placement</dt>
          <dd>{cam.snapped ? `snapped ${cam.snap_m} m to the road it watches` : "where the source put it (not snapped)"}</dd>
          {!cam.in_service && (<><dt>Status</dt><dd>out of service per the source</dd></>)}
          {cam.sensors.map((s, i) => (
            <span key={i} style={{ display: "contents" }}>
              <dt>{s.label}</dt>
              <dd>{sensorValue(s.value, s.unit)}{s.observed_at ? ` · ${fmtAge(now - Date.parse(s.observed_at))}` : ""}</dd>
            </span>
          ))}
        </dl>
        {along.length > 1 && (
          <div className="vt-cam-route">
            <div className="vt-cam-route-head">{along.length} cameras on {cam.road!.ref}</div>
            <div className="vt-cam-route-list">
              {along.slice(0, ROUTE_LIST_CAP).map((c) => (
                <button type="button" key={c.id} className={`vt-cam-route-item${c.id === cam.id ? " is-current" : ""}`} onClick={() => openCameraViewer(c.id)}>
                  {c.name}
                </button>
              ))}
              {along.length > ROUTE_LIST_CAP && <span className="vt-cam-more">+ {along.length - ROUTE_LIST_CAP} more</span>}
            </div>
          </div>
        )}
        <div className="vt-cam-credit">
          {source ? <a href={source.terms_url} target="_blank" rel="noreferrer">{source.credit}</a> : cam.source}
          {" · published for public viewing · stills as published, unenhanced"}
        </div>
      </div>
      {!expanded && (
        <div className="vt-cam-resize" onPointerDown={onResizeDown} onPointerMove={onResizeMove} onPointerUp={onResizeUp} onPointerCancel={onResizeUp}
          role="separator" aria-label="Resize camera viewer" />
      )}
    </div>
  );
  // the map page is a stacking context below the site's top bar, so a full-screen
  // panel inside it had its own buttons covered: full screen is drawn on the body
  return expanded ? createPortal(panel, document.body) : panel;
}

export { MAX_VIEWERS };

/** Can this browser play a source's live stream? */
export const canPlayHls = () => nativeHls() || mseHls();
const nativeHls = () => document.createElement("video").canPlayType("application/vnd.apple.mpegurl") !== "";
const mseHls = () => typeof window !== "undefined" && typeof (window as any).MediaSource !== "undefined";

/** One HLS player: native where the browser has it, hls.js (loaded on first use) elsewhere.
 *  Torn down on close / toggle so no stream keeps downloading. */
export function LiveVideo({ src, onFail }: { src: string; onFail: () => void }) {
  const ref = useRef<HTMLVideoElement | null>(null);
  const failRef = useRef(onFail);
  failRef.current = onFail;
  useEffect(() => {
    const v = ref.current;
    if (!v) return;
    let hls: Hls | null = null;
    let dead = false;
    const fail = () => { if (!dead) failRef.current(); };
    if (nativeHls()) {
      v.src = src;
      v.addEventListener("error", fail);
    } else {
      void import("hls.js").then(({ default: H }) => {
        if (dead) return;
        if (!H.isSupported()) { fail(); return; }
        hls = new H({ lowLatencyMode: true, maxBufferLength: 10, backBufferLength: 0 });
        hls.on(H.Events.ERROR, (_e, d) => { if (d.fatal) fail(); });
        hls.loadSource(src);
        hls.attachMedia(v);
      }).catch(fail);
    }
    void v.play?.().catch(() => { /* autoplay muted; ignore a blocked play */ });
    return () => {
      dead = true;
      v.removeEventListener("error", fail);
      hls?.destroy();
      v.removeAttribute("src");
      v.load();
    };
  }, [src]);
  return <video ref={ref} autoPlay muted playsInline controls />;
}
