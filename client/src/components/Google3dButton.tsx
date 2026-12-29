// The way into Google 3D on the map: shown to the owner, over a city (zoom 13 and in), when the
// server has a Google key. The viewer (three.js and the tile renderer) is loaded once the button shows.
import { lazy, Suspense, useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import type maplibregl from "maplibre-gl";
import { apiRequest } from "@/lib/queryClient";
import { groundElevationSync } from "@/lib/elevation";
import { CITY3D_MIN_ZOOM, googleRoot, pauseMap } from "@/lib/google3d";
import type { Place } from "./Google3dView";
import "./google3dView.css";

const loadView = () => import("./Google3dView");
const Google3dView = lazy(loadView);

export default function Google3dButton({ map }: { map: maplibregl.Map }) {
  const me = useQuery({ queryKey: ["/api/auth/me"], queryFn: async () => (await apiRequest("GET", "/api/auth/me")).json(), staleTime: 60_000, retry: false });
  const isOwner = !!(me.data as { isOwner?: boolean } | undefined)?.isOwner;
  const status = useQuery({ queryKey: ["/api/data/3dtiles/status"], queryFn: async () => (await apiRequest("GET", "/api/data/3dtiles/status")).json(), enabled: isOwner, staleTime: 600_000, retry: false });
  const [close, setClose] = useState(() => map.getZoom() >= CITY3D_MIN_ZOOM);
  const [start, setStart] = useState<Place | null>(null);
  useEffect(() => {
    // a button's visibility, not map geometry: settled zoom is enough
    const read = () => setClose(map.getZoom() >= CITY3D_MIN_ZOOM);
    read();
    const h = setInterval(read, 400);
    return () => clearInterval(h);
  }, [map]);
  // the view covers the map: drawing under it took a quarter of the time the view needed to fill in
  const open = start !== null;
  useEffect(() => (open ? pauseMap(map) : undefined), [open, map]);

  const shown = isOwner && !!(status.data as { enabled?: boolean } | undefined)?.enabled;
  // the viewer's code and the ground height here are fetched once the button is on screen: a tap waits for neither
  useEffect(() => {
    if (!shown || !close) return;
    void loadView().catch(() => {});
    const c = map.getCenter();
    groundElevationSync(c.lng, c.lat);
  }, [shown, close, map]);

  if (!shown) return null;
  return (
    <>
      {close && !start && (
        <button type="button" className="vt-g3d-open" onClick={() => {
          // asked for together with the view; on a refusal the view asks again and shows the reason
          void googleRoot(fetch.bind(window), Date.now()).catch(() => {});
          const c = map.getCenter();
          setStart({ lat: c.lat, lng: c.lng, zoom: map.getZoom(), bearing: map.getBearing() });
        }}>See this in Google 3D</button>
      )}
      {start && (
        <Suspense fallback={<div className="vt-g3d"><div className="vt-g3d-load" role="status">Loading Google 3D…</div></div>}>
          <Google3dView start={start} onClose={(p) => {
            setStart(null);
            if (p) map.jumpTo({ center: [p.lng, p.lat], zoom: p.zoom, bearing: p.bearing });
          }} />
        </Suspense>
      )}
    </>
  );
}
