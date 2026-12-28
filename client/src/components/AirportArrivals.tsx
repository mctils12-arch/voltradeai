// AIRPORT ARRIVALS (2026-12-28, human request: "is there a way at airport to know where the
// terminals are and then show the eta ... just times and then have that plot"): the airport
// card's row for an airport whose landings are timed (Charlotte Douglas): the field with its
// runways, how long the taxi takes from each runway, and the latest
// landings. Data: GET /api/data/airport-arrivals/kclt (server/arrivalLog.ts).
//
// Shown beside AirportTraffic.tsx's row and built like it: one line and a toggle; the list opens
// inside the card. One abortable request at a time while the airport is selected; nothing runs
// otherwise. No map layer. Colours are theme tokens; one hue, because every bar is the same
// measure, and each bar carries its number in words.
import { useEffect, useRef, useState } from "react";
import { DIAGRAM_INK, warnDiagram } from "@/components/LandingRunway";
import { editionWords, loadDiagram, releaseDiagram, runwayInCrop, type Diagram, type DiagramPlace } from "@/lib/air/airportDiagram";
import { ARRIVALS_REFRESH_MS, ARRIVAL_AIRPORTS, byDirection, fieldFit, headline, niceMax, parseBoard, type ArrivalRow, type ArrivalsBoard } from "@/lib/air/airportArrivals";
import { agoWords } from "@/lib/air/landing";
import { useCardFull } from "@/lib/detailCard";
import { surfacePixelRatio } from "@/lib/deviceTier";
import { pollWhenVisible } from "@/lib/tabResume";
import { fmtClockDay } from "@/lib/timeDisplay";

const W = 324;
const isPhone = () => typeof window !== "undefined" && !!window.matchMedia?.("(max-width: 639px)").matches;
const min1 = (m: number) => (m < 10 ? (Math.round(m * 2) / 2).toString() : Math.round(m).toString());

export function AirportArrivals({ code }: { code: string }) {
  const on = ARRIVAL_AIRPORTS.has(code);
  const [b, setB] = useState<ArrivalsBoard | null>(null);
  const [failed, setFailed] = useState(false);
  const full = useCardFull();
  const [openState, setOpen] = useState(false);
  const [sel, setSel] = useState<string | null>(null);
  const open = openState || (full && !!b);
  useEffect(() => {
    if (!on) return;
    let stopped = false, ac: AbortController | null = null;
    const load = async () => {
      ac?.abort();
      const mine = (ac = new AbortController());
      try {
        const r = await fetch("/api/data/airport-arrivals/kclt", { signal: mine.signal });
        const v = r.ok ? parseBoard(await r.json()) : null;
        if (!stopped) { if (v) setB(v); setFailed(!v); }
      } catch (e) { if (!stopped && (e as Error)?.name !== "AbortError") setFailed(true); }
    };
    void load();
    const off = pollWhenVisible(load, ARRIVALS_REFRESH_MS);
    return () => { stopped = true; off(); ac?.abort(); };
  }, [on]);
  const now = Date.now();
  // nothing is shown until the feed has given a landing
  const first = b ? headline(b, now, agoWords) : failed ? "Landings not read just now" : null;
  if (!on || !first) return null;

  const sub = b ? `${b.taxiing.length ? `${b.taxiing.length} taxiing in. ` : ""}${b.landings_24h} ${b.landings_24h === 1 ? "landing" : "landings"} in 24 hours` : null;
  return (
    <div data-testid="airport-arrivals-row" data-open={open ? "true" : undefined} className="vt-arrivals">
      <div className="vt-arrivals-head">
        <button className={`vt-flight-follow${open ? " on" : ""}`} aria-expanded={open} disabled={!b} data-vt-arrivals-toggle
          style={{ margin: 0, flex: "0 0 auto", padding: "0 12px", minHeight: isPhone() ? 44 : 32 }}
          title="Which runway planes are landing on, and how long the taxi in takes from each" onClick={() => setOpen((o) => !o)}>
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" aria-hidden><path d="M3 20h18M4 6l14 7M4 6v5l14 2" /></svg>
          Landings
        </button>
        <div className="vt-arrivals-words"><div className="vt-arrivals-first">{first}</div>{sub ? <div>{sub}</div> : null}</div>
      </div>
      {open && b ? (
        <ArrivalsBody b={b} now={now} sel={sel} onSel={setSel} />
      ) : null}
    </div>
  );
}

export function ArrivalsBody({ b, now, sel, onSel }: { b: ArrivalsBoard; now: number; sel: string | null; onSel: (r: string | null) => void }) {
  return (
    <div className="vt-arrivals-body">
      <FieldPicture b={b} sel={sel} />
      <TaxiPlot b={b} sel={sel} onSel={onSel} />
      <Landings b={b} now={now} />
      <p className="vt-arrivals-note">{b.honesty}{b.private_hidden ? ` Counted but not listed: ${b.private_hidden} private, charter or company ${b.private_hidden === 1 ? "landing" : "landings"}.` : ""}</p>
    </div>
  );
}

/** The FAA airport diagram with the runways in use lit; the drawn field while it loads, and when it can't be placed. */
function FieldPicture({ b, sel }: { b: ArrivalsBoard; sel: string | null }) {
  const [d, setD] = useState<Diagram | null>(null);
  const [about, setAbout] = useState(false);
  const host = useRef<HTMLDivElement | null>(null), frame = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    const ac = new AbortController();
    let got: Diagram | null = null;
    const px = Math.ceil((frame.current?.clientWidth || W) * surfacePixelRatio());
    loadDiagram(b.airport, DIAGRAM_INK, ac.signal, px).then((x) => { if (ac.signal.aborted) { releaseDiagram(x); return; } got = x; setD(x); }, warnDiagram);
    return () => { ac.abort(); releaseDiagram(got); setD(null); };
  }, [b.airport]);
  useEffect(() => { if (d) host.current?.replaceChildren(d.canvas); }, [d]);
  if (!d) return <div ref={frame}><Field b={b} sel={sel} /></div>;
  const { crop } = d.place;
  return (
    <figure className="vt-arr-plate">
      <div className="vt-arr-plate-box" style={{ aspectRatio: `${crop.x1 - crop.x0} / ${crop.y1 - crop.y0}` }}>
        <div ref={host} className="vt-arr-plate-ink" role="img" aria-label={`${editionWords(d.place)}, ${b.name}`} />
        <DiagramRunways b={b} place={d.place} sel={sel} />
      </div>
      <figcaption>
        <span>{editionWords(d.place)}. Not for navigation.</span>
        <button type="button" className="vt-arr-i" aria-expanded={about} aria-label="About this chart" onClick={() => setAbout((v) => !v)}>i</button>
        {about ? <p>The FAA's own chart in this site's colours. Lit: runways landed on in the last hour. A new edition comes every 28 days. <a href={d.place.url} target="_blank" rel="noopener noreferrer">Open the FAA chart</a></p> : null}
      </figcaption>
    </figure>
  );
}
/** the lit runways over the chart, in the chart's own points */
export function DiagramRunways({ b, place, sel }: { b: ArrivalsBoard; place: DiagramPlace; sel: string | null }) {
  const busy = new Set(b.landing_now.map((x) => x.runway));
  const w = place.crop.x1 - place.crop.x0, h = place.crop.y1 - place.crop.y0;
  return (
    <svg className="vt-arr-plate-lit" viewBox={`0 0 ${w} ${h}`} aria-hidden>
      {b.strips.map((s) => {
        const at = runwayInCrop(place, s.ends);
        const hot = s.ends.some((e) => busy.has(e)), picked = sel != null && s.ends.includes(sel);
        return at && (hot || picked) ? <line key={s.key} className={picked ? "picked" : undefined} x1={at[0][0]} y1={at[0][1]} x2={at[1][0]} y2={at[1][1]} strokeWidth={Math.max(w, h) * 0.014} /> : null;
      })}
    </svg>
  );
}

/** The field, north up and to scale: runways, where the gates and hangars are. */
export function Field({ b, sel }: { b: ArrivalsBoard; sel: string | null }) {
  const f = fieldFit(b, W - 24, 36);
  const busy = new Set(b.landing_now.map((x) => x.runway));
  const label = (t: string, lat: number, lon: number) => { const [x, y] = f.at(lat, lon); return <text key={t} x={x} y={y} textAnchor="middle" className="vt-arr-place">{t}</text>; };
  return (
    <svg className="vt-arr-field" viewBox={`0 0 ${W} ${f.h}`} role="img" aria-label={`${b.name}: runways ${b.strips.map((s) => s.ends.join("/")).join(", ")}, terminal between the middle and east runways`}>
      {b.strips.map((s) => {
        const [p, q] = s.ends.map((e) => b.runways.find((r) => r.id === e));
        if (!p || !q) return null;
        const [x1, y1] = f.at(p.lat, p.lon), [x2, y2] = f.at(q.lat, q.lon);
        const hot = s.ends.some((e) => busy.has(e)), picked = sel != null && s.ends.includes(sel);
        return (
          <g key={s.key} className={`vt-arr-rwy${hot ? " hot" : ""}${picked ? " picked" : ""}`}>
            <title>{`Runway ${s.ends.join("/")}, ${s.name}`}</title>
            <line x1={x1} y1={y1} x2={x2} y2={y2} />
            <line className="mid" x1={x1} y1={y1} x2={x2} y2={y2} />
            {[[p, x1, y1], [q, x2, y2]].map(([r, x, y]) => {
              const e = r as typeof p, low = (y as number) > f.h / 2;
              return <text key={e.id} x={x as number} y={(y as number) + (low ? 17 : -9)} textAnchor="middle" className={busy.has(e.id) ? "now" : undefined}>{e.id}</text>;
            })}
          </g>
        );
      })}
      <TerminalShape at={f.at} />
      {label("Terminal", 35.2148, -80.9437)}
      {label("Hangars", 35.2150, -80.9291)}
      <text x={13} y={f.h / 2} transform={`rotate(-90 13 ${f.h / 2})`} textAnchor="middle" className="vt-arr-place">I-485</text>
    </svg>
  );
}
/** the five concourses as plain strokes, from the gates' own positions */
const CONCOURSES: Array<Array<[number, number]>> = [
  [[35.2203, -80.9462], [35.2202, -80.9486]], [[35.2226, -80.9468], [35.2226, -80.9482]], [[35.2250, -80.9470], [35.2250, -80.9483]],
  [[35.2203, -80.9449], [35.2178, -80.9454]], [[35.2203, -80.9429], [35.2178, -80.9422]], [[35.2206, -80.9419], [35.2206, -80.9393]],
  [[35.2207, -80.9462], [35.2207, -80.9419]], [[35.2203, -80.9462], [35.2250, -80.9470]],
  [[35.2216, -80.9414], [35.2230, -80.9405], [35.2231, -80.9391]], [[35.2230, -80.9405], [35.2255, -80.9406]],
];
function TerminalShape({ at }: { at: (lat: number, lon: number) => [number, number] }) {
  return <g className="vt-arr-term">{CONCOURSES.map((c, i) => <polyline key={i} points={c.map(([la, lo]) => at(la, lo).map((n) => n.toFixed(1)).join(",")).join(" ")} />)}</g>;
}

/** Minutes of taxi by runway: the dot is the middle landing, the bar 8 landings in 10. */
export function TaxiPlot({ b, sel, onSel }: { b: ArrivalsBoard; sel: string | null; onSel: (r: string | null) => void }) {
  const groups = byDirection(b);
  if (!groups.length) return <p className="vt-arrivals-note">No taxi times yet.</p>;
  const all = groups.flatMap((g) => g.rows);
  const max = niceMax(Math.max(...all.map((r) => r.s.p90)));
  const gate = all.every((r) => r.to === "gate");
  const pc = (m: number) => `${Math.min(100, (m / max) * 100)}%`;
  return (
    <div className="vt-arr-plot" role="table" aria-label="Taxi time by landing runway">
      <div className="vt-arr-title">{gate ? "Touchdown to the gate" : "Touchdown to the terminal side"}, minutes</div>
      {groups.map((g) => (
        <div key={g.words} role="rowgroup">
          <div className="vt-arr-dir">{g.words}</div>
          {g.rows.map(({ row, s, strip, to }) => (
            <button key={row.runway} role="row" type="button" className={`vt-arr-row${sel === row.runway ? " on" : ""}`}
              onClick={() => onSel(sel === row.runway ? null : row.runway)} onMouseEnter={() => onSel(row.runway)} onMouseLeave={() => onSel(null)}
              title={`${row.runway}, ${strip}: middle ${s.p50} min, 8 in 10 between ${s.p10} and ${s.p90}, ${s.n} landings${to === "side" && gate === false ? ", to the terminal side" : ""}`}>
              <span role="cell" className="vt-arr-id">{row.runway}</span>
              <span role="cell" className="vt-arr-track" aria-hidden>
                <i className="bar" style={{ left: pc(s.p10), width: `calc(${pc(s.p90)} - ${pc(s.p10)})` }} /><i className="dot" style={{ left: pc(s.p50) }} />
              </span>
              <span role="cell" className="vt-arr-val"><b>{min1(s.p50)}</b> min</span>
              <span role="cell" className="vt-arr-sub">{strip}, {s.n} landings{to !== (gate ? "gate" : "side") ? ", to the gate" : ""}</span>
            </button>
          ))}
        </div>
      ))}
      <div className="vt-arr-axis" aria-hidden><span>0</span><span>{max / 2}</span><span>{max} min</span></div>
      <p className="vt-arrivals-note">
        Dot: the middle landing. Bar: 8 in 10.{" "}
        {gate ? "Timed by this site." : b.prior ? `Estimate from recorded landings, ${b.prior.from} to ${b.prior.to} (${b.prior.source}). Gate times take over at ${b.min_own} timed landings a runway.` : ""}
      </p>
    </div>
  );
}

function Landings({ b, now }: { b: ArrivalsBoard; now: number }) {
  const who = (r: ArrivalRow) => r.callsign || r.reg || r.hex.toUpperCase();
  const clock = (ms: number) => fmtClockDay(ms, now);
  const rows = [...b.taxiing.map((r) => ({ r, live: true })), ...b.recent.map((r) => ({ r, live: false }))].slice(0, 8);
  if (!rows.length) return <p className="vt-arrivals-note">No landing recorded yet.</p>;
  return (
    <div className="vt-arr-list" role="list" aria-label="Latest landings">
      <div className="vt-arr-title">Latest landings</div>
      {rows.map(({ r, live }) => (
        <div key={`${r.hex}-${r.down_at}`} role="listitem" className="vt-arr-item">
          <span className="who">{who(r)}</span><span className="rwy">{r.runway}</span>
          <span className="when">{live ? (r.estimate ? (now > r.estimate.late ? "due any minute" : `due about ${clock(r.estimate.at)}`) : `down ${agoWords(now - r.down_at)}`)
            : r.place ? (r.taxi_min != null ? `${r.place}, ${min1(r.taxi_min)} min` : `${r.place}, down ${clock(r.down_at)}`) : `down ${clock(r.down_at)}`}</span>
        </div>
      ))}
    </div>
  );
}
