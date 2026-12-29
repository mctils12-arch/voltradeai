// The year bar (lib/yearBar.ts): one range input that drives a GPU filter on the history layers, so a drag is smooth.
// Styles: index.css ".vt-nuke-timebar"; its place among the other panels: lib/panelArbiter.ts.
import { Pause, Play } from "lucide-react";
import { HIST_MIN_YEAR, yearBarName } from "@/lib/yearBar";

export function YearBar({ quakes, tests, year, maxYear, playing, onPlay, onYear }: {
  quakes: boolean; tests: boolean; year: number; maxYear: number; playing: boolean; onPlay: () => void; onYear: (year: number) => void;
}) {
  const name = yearBarName({ quakes, tests });
  return (
    <div className="vt-nuke-timebar" role="group" aria-label={name}>
      <button className="vt-preset-pill" aria-label={playing ? "Pause" : "Play"} onClick={onPlay}>
        {playing ? <Pause size={14} aria-hidden /> : <Play size={14} aria-hidden />}
      </button>
      <input type="range" min={HIST_MIN_YEAR} max={maxYear} step={1} value={year} aria-label={name}
             onChange={(e) => onYear(Number(e.target.value))} />
      <span className="vt-nuke-year">{year}</span>
    </div>
  );
}
