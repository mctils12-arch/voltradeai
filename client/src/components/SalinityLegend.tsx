// The legend of the ocean-salinity layer: the ramp exactly as the map paints it, on a scale with real values.
import type { SalinityHeader } from "../../../shared/salinityField";
import { salGradient, salinityDates, salTicks } from "@/lib/salinity/salinity";

export default function SalinityLegend({ header }: { header: SalinityHeader | null }) {
  return (
    <div className="vt-legend-sec" data-testid="legend-salinity">
      <div className="vt-legend-sec-head">Ocean salinity</div>
      <div className="vt-sal-legend">
        <span className="vt-legend-item">Grams of salt in a kilogram of seawater</span>
        <div className="vt-sal-ends" aria-hidden><span>fresher</span><span>saltier</span></div>
        <div role="img" aria-label={`Colour scale: ${salTicks().map((t) => t.label).join(", ")} grams per kilogram`}>
          <div className="vt-sal-bar" style={{ background: salGradient() }} />
          <div className="vt-sal-ticks" aria-hidden>{salTicks().map((t) => <span key={t.pct} style={{ left: `${t.pct}%` }}>{t.label.replace(" or less", "")}</span>)}</div>
        </div>
        <span className="vt-legend-note">The ocean averages about 35. {header ? `Estimates: ${salinityDates(header)}.` : "Loading the latest field."} Tap the water for its value.</span>
      </div>
    </div>
  );
}
