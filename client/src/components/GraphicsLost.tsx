// The card in the map's place when the browser can't draw in 3D (lib/graphicsState.ts says why and what brings it back).
import { useEffect, useState } from "react";
import { graphicsNow, graphicsWords, type Graphics } from "@/lib/graphicsState";

const ASK_MS = 10_000;

export function GraphicsLost() {
  const [g, setG] = useState<Graphics>(() => graphicsNow());
  const [first] = useState(g);
  useEffect(() => {
    // held back or off: ask again now and then, and draw the map as soon as the browser allows it
    if (first === "ok") return;
    const timer = window.setInterval(() => {
      const now = graphicsNow();
      if (now === "ok") { window.clearInterval(timer); window.location.reload(); } else setG(now);
    }, ASK_MS);
    return () => window.clearInterval(timer);
  }, [first]);
  const w = graphicsWords(g);
  return (
    <div className="vt-gl-lost-card" role="alert" data-testid="graphics-lost" data-vt-graphics={g}>
      <strong>{w.title}</strong>
      <p>{w.text}</p>
      {w.more && <p>{w.more}</p>}
      {w.reload && <button onClick={() => window.location.reload()}>Reload the map</button>}
    </div>
  );
}
