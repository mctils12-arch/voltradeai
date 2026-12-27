// CAMERA WALL (owner request 2026-12-25): a second window at /cameras with up
// to eight cameras side by side. The list lives in localStorage, so the map and
// the wall (two windows of one site) share it; the browser's own `storage`
// event tells the other window. While the wall is open, a camera clicked on the
// map goes to the wall. "Open" is a Web Lock the wall holds: the browser frees
// it when the window closes or crashes, so there is no heartbeat to miss.

import { openViewerList, openCameraViewer, cameraById, type Camera } from "./cameras";

export const WALL_MAX = 8;
export const WALL_KEY = "vt-camera-wall-v1";
export const WALL_LOCK = "vt-camera-wall";
export const WALL_PATH = "/cameras";

/** Saved cameras that still look like cameras, first WALL_MAX. Pure. */
export function parseWall(raw: string | null): Camera[] {
  try {
    const v: unknown = JSON.parse(raw || "[]");
    if (!Array.isArray(v)) return [];
    return (v as Camera[]).filter((c) => c && typeof c.id === "string" && typeof c.name === "string" && Array.isArray(c.sensors)).slice(0, WALL_MAX);
  } catch { return []; }
}

/** Add a camera: one already there keeps its square; past the cap the oldest leaves. Pure. */
export function addToWall(wall: readonly Camera[], cam: Camera, cap = WALL_MAX): Camera[] {
  if (wall.some((c) => c.id === cam.id)) return wall.map((c) => (c.id === cam.id ? cam : c));
  const ids = openViewerList(wall.map((c) => c.id), cam.id, cap);
  return [...wall, cam].filter((c) => ids.includes(c.id));
}

/** Columns for n squares in a window w by h. Pure. */
export function wallColumns(n: number, w: number, h: number): number {
  if (n <= 1 || w < 640) return 1;
  let best = 1, area = 0;
  for (let c = 1; c <= n; c++) {
    const cw = w / c, ch = h / Math.ceil(n / c);
    const iw = Math.min(cw, (ch * 4) / 3); // the 4:3 picture that fits the square
    if (iw * iw > area + 1) { area = iw * iw; best = c; }
  }
  return best;
}

let cache: { raw: string | null; wall: Camera[] } = { raw: null, wall: [] };
const listeners = new Set<() => void>();

export function readWall(): Camera[] {
  let raw: string | null = null;
  try { raw = window.localStorage.getItem(WALL_KEY); } catch { return cache.wall; }
  if (raw !== cache.raw) cache = { raw, wall: parseWall(raw) };
  return cache.wall;
}
export function writeWall(wall: readonly Camera[]): void {
  const raw = JSON.stringify(wall);
  cache = { raw, wall: [...wall] };
  try { window.localStorage.setItem(WALL_KEY, raw); }
  catch (e) { console.warn("[camera wall] storage blocked: the wall stays in this window only", e); }
  for (const f of listeners) f();
}
export function subscribeWall(fn: () => void): () => void {
  const onStorage = (e: StorageEvent) => { if (e.key === WALL_KEY || e.key === null) fn(); };
  listeners.add(fn);
  window.addEventListener("storage", onStorage);
  return () => { listeners.delete(fn); window.removeEventListener("storage", onStorage); };
}

/** Hold the "wall is open" lock until the returned function is called. */
export function holdWall(): () => void {
  let free = () => {};
  const done = new Promise<void>((r) => { free = r; });
  void navigator.locks?.request(WALL_LOCK, { mode: "shared" }, () => done).catch(() => undefined);
  return free;
}
export async function wallOpen(): Promise<boolean> {
  try { return !!(await navigator.locks.query()).held?.some((l) => l.name === WALL_LOCK); } catch { return false; }
}

/** A camera clicked on the map: to the wall when it is open, else a floating viewer. */
export async function pickCamera(id: string): Promise<void> {
  const cam = cameraById(id);
  if (cam && await wallOpen()) writeWall(addToWall(readWall(), cam));
  else openCameraViewer(id);
}
export function openWallWindow(): void {
  window.open(WALL_PATH, "vt-camera-wall", "popup,width=1280,height=760");
}
