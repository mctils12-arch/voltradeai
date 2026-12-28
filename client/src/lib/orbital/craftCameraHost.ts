// The satellite lock as the page holds it: takes the camera from MapLibre,
// keeps it for as long as the lock is on, and gives it back in one place.
// Everything that starts with a lock (the gesture
// binding, the raised centre) ends here too, whichever way the lock ends.

import { CraftCamera, type CraftFrame, type CraftMode } from "./craftCamera";
import { CraftCameraWriter, DOUBLE_TAP_MS, bindCraftGestures, insetsFrom, readPose, readView, type CameraMap } from "./craftCameraMap";
import type { Craft } from "./craftPose";
import { isGlobeCenterElevationActive } from "./globeCenterElevation";

export interface Box { left: number; top: number; right: number; bottom: number }

export interface HostOptions {
  now(): number;
  /** run something every frame until told to stop (only to finish a glide nothing else is driving) */
  addFrame(f: () => void): () => void;
  /** which lock is on; null = the camera is the ordinary map's again */
  onMode(mode: CraftMode | null): void;
  /** a tap off the craft let go of it: the ordinary map is coming back */
  onTapOff?(): void;
  /** the map's own box and the panels over it, viewport px */
  layout?(): { map: Box; panels: Box[]; loose?: Box[] };
}

/** how often the panels are measured, ms */
const LAYOUT_EVERY_MS = 400;

type Fly = (...a: unknown[]) => unknown;
type Flyable = { easeTo?: Fly; flyTo?: Fly; jumpTo?: Fly };

export class CraftCameraHost {
  readonly cam = new CraftCamera();
  private readonly writer: CraftCameraWriter;
  private undo: (() => void)[] = [];
  private lastLayout = -Infinity;
  private lastCraft: Craft | null = null;
  private tapWait: ReturnType<typeof setTimeout> | null = null;

  constructor(private readonly map: CameraMap, LngLat: new (lng: number, lat: number) => unknown, private readonly o: HostOptions) {
    this.writer = new CraftCameraWriter(map, LngLat);
  }

  /** the lock owns the camera (also while it eases back) */
  get active(): boolean { return this.undo.length > 0; }

  /** Lock on, or change the view of a lock that is on. `newTarget`: this is another craft than the one locked. */
  go(kind: "craft" | "ground" | "inspect" | "orbit" | "board", craft: Craft, newTarget = false): void {
    const now = this.o.now();
    this.forgetTap(); // that tap picked a view or another craft
    if (newTarget && this.cam.mode === "board") this.drop(); // its lens and centre are not the ordinary view's
    if (!this.cam.mode || newTarget) {
      const pose = readPose(this.map);
      // taken from another craft, or again while it was still easing back: the centre on screen is a raised one
      if (this.active && isGlobeCenterElevationActive()) pose.elevM = this.map.transform.elevation;
      const view = readView(this.map);
      this.hold(now);
      this.cam.engage(pose, craft, kind === "ground" ? "ground" : "craft", view, now);
      if (kind !== "craft" && kind !== "ground") this.cam.go(kind, craft, now);
    } else this.cam.go(kind, craft, now);
    this.lastCraft = craft;
    this.o.onMode(this.cam.mode);
  }

  /** The user lets go: the same picture, eased onto the ordinary map. */
  release(): void {
    if (!this.cam.mode) return;
    this.cam.release(this.o.now());
    this.o.onMode(null);
  }

  /** The card is closed: ease onto the ordinary map with nobody following any more. */
  leave(): void {
    if (!this.active) return;
    this.release();
    const off = this.o.addFrame(() => { if (this.cam.releasing) this.frame(null, this.o.now()); else off(); });
  }

  /** The lock is over NOW (layer off, another flight of the map, space). */
  drop(): void {
    if (!this.active) return;
    const now = this.o.now(), was = this.cam.mode;
    this.cam.releaseNow(now);
    const f = this.lastCraft && this.cam.frame(this.lastCraft, now);
    this.end();
    if (f) { try { this.writer.write(f, now); } catch (e) { console.debug("[sat camera] the map was gone before the last frame", e); } }
    if (was) this.o.onMode(null);
  }

  /** Once per frame. `craft` null = no honest position this instant: the view stays where it is, still in hand. */
  frame(craft: Craft | null, nowMs: number): CraftFrame | null {
    if (!this.active) return null;
    if (craft) this.lastCraft = craft;
    if (!this.lastCraft) return null;
    this.cam.setView(readView(this.map));
    if (this.o.layout && nowMs - this.lastLayout >= LAYOUT_EVERY_MS) {
      this.lastLayout = nowMs;
      const l = this.o.layout();
      this.cam.setInsets(insetsFrom(l.map, l.panels, l.loose));
    }
    const f = this.cam.frame(this.lastCraft, nowMs);
    if (!f) return null;
    if (f.released) this.end();
    this.writer.write(f, nowMs);
    return f;
  }

  private hold(nowMs: number): void {
    if (this.active) return;
    this.writer.ready();
    this.writer.hold(nowMs);
    this.lastLayout = -Infinity;
    this.undo.push(bindCraftGestures(this.map, this.cam, () => this.o.now(), { press: () => this.forgetTap(), tap: (x, y) => this.tap(x, y) }));
    this.undo.push(this.watchFlights());
  }
  /** A tap anywhere off the craft hands the ordinary map back, where the view is. It waits out a double tap, and
   *  the map's own click, which may pick another satellite: then the lock moves to that one instead. */
  private tap(clientX: number, clientY: number): void {
    const box = this.map.getCanvasContainer().getBoundingClientRect();
    if (!this.cam.mode || this.cam.covers(clientX - (box.left + box.right) / 2, clientY - (box.top + box.bottom) / 2, this.o.now())) return;
    this.tapWait = setTimeout(() => { this.tapWait = null; if (!this.cam.mode) return; this.release(); this.o.onTapOff?.(); }, DOUBLE_TAP_MS);
  }
  private forgetTap(): void { if (this.tapWait != null) { clearTimeout(this.tapWait); this.tapWait = null; } }
  private end(): void {
    this.forgetTap();
    const u = this.undo;
    this.undo = [];
    u.forEach((f) => f());
  }

  /** While locked there is one writer. Something else flying the map to a PLACE (a search hit, "show on map") is
   *  the user going elsewhere: the lock lets go first, then that flight runs. A bare tilt or turn (the terrain
   *  toggle eases one) would only fight the lock, so it is dropped.
   *  A jump counts too. The lock's centre hangs at the craft's height, also while a closed card is still easing back;
   *  a jump that kept it (the station: 420 km) put the camera 420 km over a street-level zoom, and the map went to load
   *  every tile from there to the horizon: 1.6 million of them. The page never answered again (live, 2026-12-28).
   *  A jump that names no place is the map's own housekeeping and passes. */
  private watchFlights(): () => void {
    const m = this.map as unknown as Flyable & Record<string, unknown>;
    const names = ["easeTo", "flyTo", "jumpTo"] as const;
    const own = names.map((n) => Object.prototype.hasOwnProperty.call(m, n));
    const old = names.map((n) => m[n]);
    names.forEach((n, i) => {
      const fly = old[i];
      if (!fly) return;
      m[n] = (...a: unknown[]) => {
        if ((a[0] as { center?: unknown } | undefined)?.center == null) return n === "jumpTo" ? fly.apply(this.map, a) : this.map;
        this.drop();
        return fly.apply(this.map, a);
      };
    });
    return () => names.forEach((n, i) => { if (!old[i]) return; if (own[i]) m[n] = old[i]; else delete m[n]; });
  }
}
