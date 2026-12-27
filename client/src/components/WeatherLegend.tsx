// The legend of the wind and temperature layers: each ramp exactly as the
// map paints it (same stops, same strength), on a scale with real values.

import { useSyncExternalStore } from "react";
import { iconDataURL } from "@/lib/mapIcons";
import { fmtClock, getTimeMode, subscribeTimeMode } from "@/lib/timeDisplay";
import { fmtMeters, type UnitSystem } from "@/lib/units";
import { TEMP_STOPS, WIND_STOPS, type Stop } from "@/lib/weather/field";
import { TEMP_HEIGHT_M, WIND_HEIGHT_M, tempLabel } from "@/lib/weather/weatherCard";
import type { GfsStep } from "@/lib/weather/gfs";

function Ramp({ stops, ticks, label }: { stops: readonly Stop[]; ticks: ReadonlyArray<{ at: number; text: string }>; label: string }) {
  const lo = stops[0][0], span = stops[stops.length - 1][0] - lo;
  const pct = (v: number) => ((v - lo) / span) * 100;
  const css = stops.map(([v, r, g, b, a]) => `rgba(${r}, ${g}, ${b}, ${a}) ${pct(v).toFixed(1)}%`).join(", ");
  return (
    <div className="vt-wx-ramp" role="img" aria-label={`${label}: ${ticks.map((t) => t.text).join(", ")}`}>
      <div className="vt-wx-ramp-bar" style={{ background: `linear-gradient(90deg, ${css})` }} />
      <div className="vt-wx-ramp-ticks" aria-hidden>
        {ticks.map((t) => <span key={t.text} style={{ left: `${pct(t.at)}%` }}>{t.text}</span>)}
      </div>
    </div>
  );
}

const WIND_TICKS = [0, 10, 20, 30, 45, 60, 80].map((v) => ({ at: v, text: v === 0 ? "calm" : v === 80 ? "80+" : String(v) }));
const TEMP_TICKS: Record<UnitSystem, readonly number[]> = { imperial: [-40, -17.8, 0, 15.6, 32.2, 48.9], metric: [-40, -20, 0, 20, 40] };

export default function WeatherLegend({ wind, windArrows, temp, units, step }: {
  wind: boolean; windArrows: boolean; temp: boolean; units: UnitSystem; step: GfsStep | null;
}) {
  const mode = useSyncExternalStore(subscribeTimeMode, getTimeMode, getTimeMode);
  return (
    <div className="vt-legend-sec" data-testid="legend-weather">
      <div className="vt-legend-sec-head">Weather</div>
      {wind && (
        <div className="vt-wx-legend">
          <span className="vt-legend-item">Wind in knots, {fmtMeters(WIND_HEIGHT_M, 0, units)} up</span>
          <Ramp stops={WIND_STOPS} ticks={WIND_TICKS} label="Wind speed in knots" />
          {windArrows && (
            <span className="vt-legend-item" data-vt-icon="vt-wind-arrow">
              <img src={iconDataURL("vt-wind-arrow", "#eef3fb")} width={15} height={15} alt="" aria-hidden />
              Arrows point the way it blows
            </span>
          )}
        </div>
      )}
      {temp && (
        <div className="vt-wx-legend">
          <span className="vt-legend-item">Temperature, {fmtMeters(TEMP_HEIGHT_M, 0, units)} up</span>
          <Ramp stops={TEMP_STOPS} label="Air temperature" ticks={TEMP_TICKS[units].map((c) => ({ at: c, text: tempLabel(c, units) }))} />
          <span className="vt-legend-item"><i className="vt-wx-freeze" /> Freezing line ({tempLabel(0, units)})</span>
        </div>
      )}
      <span className="vt-legend-note">{step ? `NOAA forecast for ${fmtClock(step.validMs, { mode })}` : "getting NOAA's latest forecast"}</span>
    </div>
  );
}
