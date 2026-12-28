import { useState, useEffect, type CSSProperties, type ReactNode } from "react";
import { apiRequest } from "@/lib/queryClient";
import { noPriceLine, sectorChangePct } from "@/lib/sectorHeatmapGuards";
import { Button, Group, Notice } from "@/components/house";
import "@/house.market.css";

interface SectorData {
  name: string;
  etf: string;
  change: number;
  marketCap: number; // relative weight
}

const SECTOR_ETFS: { name: string; etf: string; weight: number }[] = [
  { name: "Technology", etf: "XLK", weight: 30 },
  { name: "Healthcare", etf: "XLV", weight: 13 },
  { name: "Financials", etf: "XLF", weight: 13 },
  { name: "Consumer discretionary", etf: "XLY", weight: 10 },
  { name: "Industrials", etf: "XLI", weight: 8 },
  { name: "Communications", etf: "XLC", weight: 9 },
  { name: "Consumer staples", etf: "XLP", weight: 6 },
  { name: "Energy", etf: "XLE", weight: 4 },
  { name: "Utilities", etf: "XLU", weight: 3 },
  { name: "Real estate", etf: "XLRE", weight: 2 },
  { name: "Materials", etf: "XLB", weight: 2 },
];

/** Strength of a cell's fill; the side (up or down) picks the colour. Same steps as before, muted. */
function heatStrength(change: number): string {
  const a = Math.abs(change);
  if (change >= 0) return a >= 3 ? "38%" : a >= 2 ? "29%" : a >= 1 ? "21%" : a >= 0.5 ? "13%" : "6%";
  return a <= 0.5 ? "6%" : a <= 1 ? "13%" : a <= 2 ? "21%" : a <= 3 ? "29%" : "38%";
}

const frame = (body: ReactNode) => <Group title="Sector heatmap" meta="S&P 500 sectors">{body}</Group>;

/** `reload` changes when the page around it is refreshed, and the sectors are read again with it. */
export default function SectorHeatmap({ reload = 0 }: { reload?: number }) {
  const [sectors, setSectors] = useState<SectorData[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const fetchSectors = async () => {
    setError(null);
    setLoading(true);
    try {
      const res = await apiRequest("GET", "/api/market/sectors");
      const data = await res.json();
      const results: SectorData[] = [];
      for (const s of SECTOR_ETFS) {
        const snap = data[s.etf];
        if (snap) {
          // Before this sector ETF's first trade of the session, dailyBar.c
          // can be missing while prevDailyBar.c still holds a real close —
          // sectorChangePct returns null there instead of a fabricated
          // -100%, and the sector is simply omitted (no data yet), not
          // shown as crashed.
          const change = sectorChangePct(snap.dailyBar, snap.prevDailyBar);
          if (change !== null) {
            results.push({ name: s.name, etf: s.etf, change, marketCap: s.weight });
          }
        }
      }
      setSectors(results);
    } catch (e) {
      console.error("[SectorHeatmap] Fetch error:", e);
      setError("The sector data could not be loaded");
    }
    setLoading(false);
  };

  useEffect(() => {
    fetchSectors();
  }, [reload]);

  const retry = <Button onClick={fetchSectors}>Try again</Button>;

  if (loading) return frame(<div role="status"><Notice>Loading sector data</Notice></div>);

  if (error) return frame(<Notice tone="bad" title={error} action={retry} />);

  // Zero rows without an error means the snapshots came back with no usable
  // bars (e.g. before the session's first bars) — a designed state, never a
  // silent empty box (2026-07-20 audit finding).
  if (sectors.length === 0) {
    return frame(<Notice title="No sector prices yet" action={retry}>This is usual before the first prices of the session.</Notice>);
  }

  // Treemap layout: the sectors above a tenth of the total in one row, the
  // rest in a second; a cell's width follows its weight (house.market.css
  // turns both rows into one grid of equal cells when the panel is narrow).
  const totalWeight = sectors.reduce((s, d) => s + d.marketCap, 0);
  const missing = noPriceLine(SECTOR_ETFS.filter((s) => !sectors.some((x) => x.etf === s.etf)).map((s) => s.name));
  const isLarge = (d: SectorData) => (d.marketCap / totalWeight) * 100 > 10;
  const rows = [
    { size: "large", cells: sectors.filter(isLarge) },
    { size: "small", cells: sectors.filter((d) => !isLarge(d)) },
  ].filter((r) => r.cells.length > 0);

  return frame(
    <div className="vt-h-sectors">
      <div>
        {rows.map((row) => (
          <div key={row.size} className="vt-h-heatrow" data-size={row.size}>
            {row.cells.map((sector) => (
              <div
                key={sector.etf}
                className="vt-h-heat"
                data-side={sector.change >= 0 ? "up" : "down"}
                style={{ "--heat": heatStrength(sector.change), "--weight": sector.marketCap } as CSSProperties}
              >
                <b>{sector.name}</b>
                <span>{sector.etf}</span>
                <span className="fig">{sector.change >= 0 ? "+" : ""}{sector.change.toFixed(2)}%</span>
              </div>
            ))}
          </div>
        ))}
      </div>
      {missing && <p className="vt-h-note">{missing}</p>}
    </div>
  );
}
