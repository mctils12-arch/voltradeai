// GOOGLE 3D: Google's Photorealistic 3D Tiles, full screen, opened from the map at the place it
// shows and closed back to the place it ends on. A view of its own, not a layer: Google's imagery
// is never mixed with another provider's map, and its logo text and data providers stay on screen.
// Owner only (the server's gate). lib/google3d holds the requests and their cost rules.
//
// Law I: one callback on the shared frame loop; the camera is the controls' own damped motion.
// Law IV: tile memory is capped below, and closing disposes the tiles, the decoder and the context.

import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { X } from "lucide-react";
import { MathUtils, Matrix4, PerspectiveCamera, Raycaster, Scene, Vector2, Vector3, WebGLRenderer, Color, type Mesh, type MeshBasicMaterial, type Object3D } from "three";
import { DRACOLoader } from "three/examples/jsm/loaders/DRACOLoader.js";
import { GlobeControls, TilesRenderer } from "3d-tiles-renderer/three";
import { GLTFExtensionsPlugin, TilesFadePlugin } from "3d-tiles-renderer/three/plugins";
import { Copyrights, GOOGLE_ROOT, GROUND_LOOK, GROUND_OFF, TOGETHER, LoadSteps, Pace, detailFor, FOV_DEG, endWay, google3dFetch, isPhone, rangeForZoom, zoomForRange } from "@/lib/google3d";
import { groundElevationSync } from "@/lib/elevation";
import { surfacePixelRatio } from "@/lib/deviceTier";
import { frameCore, PRIORITY } from "@/render/frameCore";
import { onEscapeFirst } from "@/lib/escOrder";
import "./google3dView.css";

export interface Place { lat: number; lng: number; zoom: number; bearing: number }

const NOT_LOADED = "Google 3D did not load. Check your connection and try again.";
const MB = 1024 * 1024;
const PITCH_DEG = 58; // from straight down: high enough to see roofs, low enough to see walls

export default function Google3dView({ start, onClose }: { start: Place; onClose: (p: Place | null) => void }) {
  const holder = useRef<HTMLDivElement>(null);
  const whereRef = useRef<() => Place | null>(() => null);
  const closeRef = useRef(onClose);
  closeRef.current = onClose;
  const [problem, setProblem] = useState<string | null>(null);
  const [ready, setReady] = useState(false);
  const [credits, setCredits] = useState("");

  useEffect(() => {
    const el = holder.current!;
    let renderer: WebGLRenderer;
    try { renderer = new WebGLRenderer({ antialias: surfacePixelRatio() < 2, powerPreference: "high-performance" }); }
    catch { setProblem("This device could not start 3D graphics."); return; }
    const small = renderer.capabilities.maxTextureSize < 8192 || isPhone(el.clientWidth, el.clientHeight, window.matchMedia("(pointer: coarse)").matches);
    const detail = detailFor(small, el.clientWidth, el.clientHeight);
    renderer.setPixelRatio(Math.min(surfacePixelRatio(), detail.pixelRatio));
    el.appendChild(renderer.domElement);

    const scene = new Scene();
    scene.background = new Color(0x9cc3e6);
    const camera = new PerspectiveCamera(FOV_DEG, 1, 1, 1e8);
    const tiles = new TilesRenderer(GOOGLE_ROOT);
    const steps = new LoadSteps(tiles, detail.errorTarget);
    tiles.lruCache.maxBytesSize = detail.maxMB * MB;
    tiles.lruCache.minBytesSize = detail.maxMB * 0.75 * MB;
    tiles.downloadQueue.maxJobsPerOrigin = TOGETHER;

    const draco = new DRACOLoader().setDecoderPath("/draco/").preload(); // while the list of pieces is still on its way
    const copyrights = new Copyrights();
    let creditsDirty = false;
    tiles.registerPlugin({ name: "VOLTRADE_GOOGLE_PROXY", fetchData: google3dFetch(fetch.bind(window), setProblem) });
    tiles.registerPlugin(new GLTFExtensionsPlugin({ dracoLoader: draco }));
    tiles.registerPlugin(new TilesFadePlugin({ fadeDuration: 200 }));
    // Choosing the pieces took 45 to 70 ms in the owner's Chrome, on every frame: it runs when the
    // camera moved or a piece arrived, for at most a quarter of the time.
    // Until the first picture is whole nothing else is drawn, so it runs on every frame then.
    const pace = { first: new Pace(0), after: new Pace(100, 4) };
    let choose = pace.first;
    // A still picture is drawn again only for what changed in it, at most ten times a second.
    const redraw = new Pace(100);
    let chose = false, whole = false, failed = false;
    tiles.registerPlugin({ name: "VOLTRADE_PACE", doTilesNeedUpdate: () => (chose = choose.take(performance.now())) });
    const on = (types: string[], fn: () => void) => { for (const t of types) tiles.addEventListener(t as "needs-update", fn); };
    on(["needs-update", "load-error"], () => { choose.dirty = true; });
    on(["needs-render", "load-model", "tile-visibility-change"], () => { redraw.dirty = true; });
    tiles.addEventListener("tile-visibility-change", (ev: unknown) => {
      const e = ev as { visible: boolean; tile?: { engineData?: { metadata?: { asset?: { copyright?: string } } } } };
      copyrights.change(e.tile?.engineData?.metadata?.asset?.copyright, e.visible ? 1 : -1);
      creditsDirty = true;
    });
    // walls and streets are seen at a slant: without this their photos smear into streaks
    const slant = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    tiles.addEventListener("load-model", (ev: unknown) => {
      (ev as { scene: Object3D }).scene.traverse((o) => {
        const map = ((o as Mesh).material as MeshBasicMaterial | undefined)?.map;
        if (map) map.anisotropy = slant;
      });
    });
    scene.add(tiles.group);

    const controls = new GlobeControls(scene, camera, renderer.domElement);
    controls.enableDamping = true;
    // The first pieces are whole states, whose flat faces lie kilometres above the city: the controls would
    // lift the camera over them, everything would load for that height, and then again for the real view.
    controls.adjustHeight = false;
    controls.setEllipsoid(tiles.ellipsoid, tiles.group);
    tiles.setCamera(camera);

    // the camera looks at the map's centre along the map's bearing
    const ell = tiles.ellipsoid;
    const east = new Vector3(), north = new Vector3(), up = new Vector3(), target = new Vector3(), dir = new Vector3();
    const far = rangeForZoom(start.zoom, start.lat, el.clientHeight);
    const place = (groundM: number) => {
      const lat = MathUtils.degToRad(start.lat), lon = MathUtils.degToRad(start.lng), brg = MathUtils.degToRad(start.bearing);
      const tilt = MathUtils.degToRad(PITCH_DEG);
      ell.getEastNorthUpAxes(lat, lon, east, north, up);
      ell.getCartographicToPosition(lat, lon, groundM, target);
      dir.copy(north).multiplyScalar(Math.cos(brg)).addScaledVector(east, Math.sin(brg));
      camera.position.copy(target).addScaledVector(up, far * Math.cos(tilt)).addScaledVector(dir, -far * Math.sin(tilt));
      camera.up.copy(up);
      camera.lookAt(target);
      camera.updateMatrixWorld();
    };
    // start on the map's own ground height, then settle once on Google's if that is well off
    const ground = groundElevationSync(start.lng, start.lat) ?? 0;
    place(ground);
    let settled = false;
    const onTouch = () => { if (steps.touched()) choose.dirty = true; };
    renderer.domElement.addEventListener("pointerdown", onTouch);
    renderer.domElement.addEventListener("wheel", onTouch, { passive: true });
    const ray = new Raycaster();
    const groundUnder = (lat: number, lon: number): number | null => {
      const from = new Vector3(), n = new Vector3();
      ell.getCartographicToPosition(lat, lon, 9000, from);
      ell.getCartographicToNormal(lat, lon, n);
      ray.set(from, n.negate());
      const hit = ray.intersectObject(tiles.group, true)[0];
      return hit ? 9000 - hit.distance : null;
    };
    /** Every piece of a step is here. The first time that is the first picture: false while it has to move once more. */
    const loaded = (): boolean => {
      choose.dirty = true;
      if (!whole && !settled) {
        // the lowest of five places close by: the middle of the map can be a tower's roof
        const lat = MathUtils.degToRad(start.lat), lon = MathUtils.degToRad(start.lng), step = far * GROUND_LOOK / ell.radius.x;
        const found = [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]].map(([n, e]) => groundUnder(lat + n * step, lon + e * step / Math.cos(lat)));
        const heights = found.filter((h): h is number => h != null), g = heights.length ? Math.min(...heights) : null;
        settled = g != null;
        if (g != null && Math.abs(g - ground) > far * GROUND_OFF) { place(g); return false; }
      }
      steps.loaded();
      return true;
    };
    tiles.addEventListener("tiles-load-end", () => { if (whole) loaded(); else choose.dirty = true; });
    tiles.addEventListener("load-error", (e: unknown) => { failed = true; if ((e as { tile?: unknown }).tile == null) setProblem((p) => p ?? NOT_LOADED); });

    whereRef.current = () => {
      const c = { lat: 0, lon: 0, height: 0 } as { lat: number; lon: number; height: number };
      ray.setFromCamera(new Vector2(0, 0), camera);
      const hit = ray.intersectObject(tiles.group, true)[0];
      if (!hit) return null;
      ell.getPositionToCartographic(hit.point, c);
      const lat = MathUtils.radToDeg(c.lat);
      ell.getEastNorthUpAxes(c.lat, c.lon, east, north, up);
      camera.getWorldDirection(dir);
      return { lat, lng: MathUtils.radToDeg(c.lon), zoom: zoomForRange(hit.distance, lat, el.clientHeight),
        bearing: MathUtils.radToDeg(Math.atan2(dir.dot(east), dir.dot(north))) };
    };

    const seen = new Matrix4(), seenLens = new Matrix4();
    let resized = true;
    const size = () => {
      const w = Math.max(1, el.clientWidth), h = Math.max(1, el.clientHeight);
      if (camera.userData.size && camera.userData.size !== `${w}x${h}`) steps.touched(); // a turned phone shows new ground, as a move does
      camera.userData.size = `${w}x${h}`;
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      tiles.setResolutionFromRenderer(camera, renderer);
      resized = true; // a new size clears the canvas
    };
    size();
    const ro = new ResizeObserver(size);
    ro.observe(el);

    let creditsAt = 0;
    const off = frameCore().register((dt, now) => {
      controls.update(Math.min(dt, 64) / 1000);
      camera.updateMatrixWorld();
      const moved = resized || !seen.equals(camera.matrixWorld) || !seenLens.equals(camera.projectionMatrix);
      if (moved) { seen.copy(camera.matrixWorld); seenLens.copy(camera.projectionMatrix); choose.dirty = true; resized = false; }
      const t0 = performance.now();
      chose = false;
      tiles.update();
      const loading = (tiles as unknown as { isLoading: boolean }).isLoading;
      if (chose) choose.ran(t0, performance.now());
      // a dropped request ends without an event: while anything loads, look again twice a second
      else if (loading && choose.since(t0) > 500) choose.dirty = true;
      // the first picture: chosen again, nothing more to fetch, and there is something to show
      const first = !whole && chose && !loading && tiles.visibleTiles.size > 0 && loaded();
      if (first) { whole = true; choose = pace.after; choose.dirty = true; controls.adjustHeight = true; }
      else if (!whole && chose && !loading && failed && !tiles.visibleTiles.size) setProblem((p) => p ?? NOT_LOADED);
      if (first || moved || redraw.take(now)) { redraw.ran(now, now); renderer.render(scene, camera); }
      if (first) setReady(true); // drawn: now the map can go
      if (creditsDirty && now - creditsAt > 500) { creditsAt = now; creditsDirty = false; setCredits(copyrights.toString()); }
    }, PRIORITY.RENDER, { label: "google3d" });

    return () => {
      off();
      endWay();
      ro.disconnect();
      whereRef.current = () => null;
      controls.dispose();
      tiles.dispose();
      draco.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    };
  }, [start]);

  // the phone's Back button and Escape close the view instead of leaving the map
  useEffect(() => {
    const close = () => closeRef.current(whereRef.current());
    window.history.pushState({ ...window.history.state, vtGoogle3d: true }, "");
    window.addEventListener("popstate", close);
    const offEscape = onEscapeFirst(close); // this view only: what is open on the map under it stays
    return () => {
      window.removeEventListener("popstate", close);
      offEscape();
      if (window.history.state?.vtGoogle3d) window.history.back();
    };
  }, []);

  return createPortal(
    <div className="vt-g3d" role="dialog" aria-label="Google 3D view" data-vt-google3d={problem ? "refused" : ready ? "ready" : "loading"}>
      <div className="vt-g3d-canvas" ref={holder} />
      <button type="button" className="vt-g3d-close" onClick={() => onClose(whereRef.current())} aria-label="Close 3D and go back to the map"><X size={16} aria-hidden /> Map</button>
      {problem ? (
        <div className="vt-g3d-msg" role="alert"><b>3D is not available</b><span>{problem}</span></div>
      ) : !ready ? (
        <div className="vt-g3d-load" role="status">Loading Google 3D…</div>
      ) : null}
      {ready && <div className="vt-g3d-credit"><b translate="no">Google Maps</b>{credits && <span>{credits}</span>}</div>}
    </div>,
    document.body,
  );
}
