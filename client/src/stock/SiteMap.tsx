// SiteMap: a company's sites on the outline of the United States, framed to fit them (or whole). Colour is the
// reactor's power today; everything else stays pale. A tap picks a site.
import { useEffect, useMemo, useRef, useState } from "react";
import { LAND, STATE_LINES } from "./usOutline";
import { frameOf, MAP_H, MAP_W, placeLabels, project } from "./usMap";
import { toneOf, type Site } from "./facts";

const FILL = { full: "var(--sp-full)", low: "var(--sp-warm)", down: "var(--sp-down)", plain: "var(--sp-full)" } as const;

export default function SiteMap({ sites, picked, onPick, whole = false }: { whole?: boolean; sites: readonly Site[]; picked: string | null; onPick: (id: string) => void }) {
  const box = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(0);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(el.clientWidth));
    ro.observe(el); setW(el.clientWidth);
    return () => ro.disconnect();
  }, []);
  const aspect = whole ? MAP_W / MAP_H : w && w < 560 ? 1.15 : 1.75;
  const { dots, frame } = useMemo(() => {
    const dots = sites.flatMap((s) => { const p = project(s.lat, s.lon); return p ? [{ id: s.id, name: s.name, x: p[0], y: p[1], site: s, strong: s.units.length > 0 }] : []; });
    return { dots, frame: frameOf(whole ? [[0, 0], [MAP_W, MAP_H]] : dots.map((d) => [d.x, d.y] as const), aspect) };
  }, [sites, aspect, whole]);
  const k = w ? frame.w / w : 1;
  const labels = useMemo(() => {
    // reactors and warnings are named first, then the biggest
    const rank = (s: Site) => (s.id === picked ? 3 : 0) + (s.warning || toneOf(s) === "down" || toneOf(s) === "low" ? 2 : 0) + (s.units.length ? 1 : 0);
    return placeLabels([...dots].sort((a, b) => rank(b.site) - rank(a.site)), { x: frame.x + frame.w * 0.035, y: frame.y + frame.h * 0.05, w: frame.w * 0.93, h: frame.h * 0.9 }, k).slice(0, w < 560 ? 9 : 16);
  }, [dots, frame, k, w, picked]);
  return (
    <div className="sp-map" ref={box} style={{ aspectRatio: String(aspect) }}>
      {w > 0 && (
        <svg viewBox={`${frame.x} ${frame.y} ${frame.w} ${frame.h}`} role="group" aria-label={`Map of ${dots.length} sites`}>
          <path d={LAND} className="sp-land" /><path d={STATE_LINES} className="sp-states" />
          {[...dots].sort((a, b) => order(a.site) - order(b.site)).map((d) => (
            <g key={d.id} className="sp-pt" role="button" tabIndex={d.site.units.length || dots.length <= 24 ? 0 : -1} aria-pressed={picked === d.id} aria-label={d.name}
              onClick={() => onPick(d.id)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPick(d.id); } }}>
              <circle cx={d.x} cy={d.y} r={16 * k} fill="transparent" />
              {picked === d.id && <circle cx={d.x} cy={d.y} r={9 * k} className="sp-ring" strokeWidth={1.25 * k} />}
              <circle cx={d.x} cy={d.y} r={(d.site.units.length || dots.length < 40 ? 4.5 : 3.25) * k} fill={FILL[toneOf(d.site)]} className="sp-pip" strokeWidth={1.4 * k} />
            </g>
          ))}
          {labels.map((l) => <text key={l.id} x={l.x + l.dx} y={l.y + l.dy} textAnchor={l.anchor} fontSize={12.5 * k} strokeWidth={3 * k} className="sp-name">{dots.find((d) => d.id === l.id)?.name}</text>)}
        </svg>
      )}
    </div>
  );
}
const order = (s: Site) => ({ plain: 0, full: 1, low: 2, down: 3 })[toneOf(s)];
/** How many of these sites the outline can show (the rest are abroad or at sea). */
export const onOutline = (sites: readonly Site[]) => sites.filter((s) => project(s.lat, s.lon)).length;
