// CAMERA WALL page (/cameras): up to eight cameras in one window, made to sit on
// a second monitor. Cameras are picked on the map (lib/cameraWall.ts); each
// square plays the source's live stream where it has one, else the latest still
// at the source's own refresh period. Nothing loads in a hidden window.

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { X } from "lucide-react";
import "@/components/cameraWall.css";
import { canPlayHls, LiveVideo, useCameraStill } from "@/components/CameraViewer";
import { fmtAge, viewerCap, MAX_VIEWERS, type Camera } from "@/lib/cameras";
import { holdWall, readWall, subscribeWall, wallColumns, writeWall, WALL_MAX } from "@/lib/cameraWall";

const size = () => ({ w: window.innerWidth, h: window.innerHeight });

export default function CameraWallPage() {
  const saved = useSyncExternalStore(subscribeWall, readWall, readWall);
  const [win, setWin] = useState(size);
  const [visible, setVisible] = useState(() => document.visibilityState !== "hidden");
  useEffect(() => holdWall(), []);
  useEffect(() => {
    document.title = "Camera wall · VolTrade";
    const onSize = () => setWin(size());
    const onVis = () => setVisible(document.visibilityState !== "hidden");
    window.addEventListener("resize", onSize);
    document.addEventListener("visibilitychange", onVis);
    return () => { window.removeEventListener("resize", onSize); document.removeEventListener("visibilitychange", onVis); };
  }, []);
  // a phone shows its two newest picks; the rest stay saved for a bigger screen
  const cap = viewerCap(win.w) < MAX_VIEWERS ? viewerCap(win.w) : WALL_MAX;
  const cams = saved.slice(-cap);
  const cols = wallColumns(cams.length, win.w, win.h - 52);
  return (
    <main className="vt-wall" data-vt-camera-wall>
      <header className="vt-wall-head">
        <h1>Camera wall</h1>
        <span>{cams.length} of {cap}</span>
        {saved.length > 0 && <button type="button" onClick={() => writeWall([])}>Clear all</button>}
      </header>
      {cams.length === 0 ? (
        <div className="vt-wall-empty">
          <p>Click a camera on the map and it shows up here.</p>
          <a href="/app#/data" target="_blank" rel="noreferrer">Open the map</a>
        </div>
      ) : (
        <div className="vt-wall-grid" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
          {cams.map((c) => <Tile key={c.id} cam={c} visible={visible} />)}
        </div>
      )}
    </main>
  );
}

function Tile({ cam, visible }: { cam: Camera; visible: boolean }) {
  const ref = useRef<HTMLDivElement>(null);
  const { img, err } = useCameraStill(cam, ref);
  const [live, setLive] = useState(() => !!cam.stream_url && canPlayHls());
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => { const h = setInterval(() => setNow(Date.now()), 15_000); return () => clearInterval(h); }, []);
  const age = img?.ageMs == null ? null : img.ageMs + (now - img.at);
  return (
    <section className="vt-wall-tile" ref={ref} aria-label={cam.name} data-vt-wall-tile={cam.id}>
      {live && visible && cam.stream_url ? <LiveVideo src={cam.stream_url} onFail={() => setLive(false)} />
        : img ? <img src={img.url} alt={`Latest still from ${cam.name}`} />
        : <div className="vt-wall-wait">{err ?? "Loading…"}</div>}
      <div className="vt-wall-cap">
        <span title={cam.name}>{cam.name}</span>
        <small>{live ? "Live" : img ? `Photo · ${fmtAge(age)}` : ""}</small>
        <button type="button" className="inline-flex items-center justify-center" aria-label={`Remove ${cam.name}`} onClick={() => writeWall(readWall().filter((c) => c.id !== cam.id))}><X size={16} strokeWidth={1.75} aria-hidden="true" /></button>
      </div>
    </section>
  );
}
