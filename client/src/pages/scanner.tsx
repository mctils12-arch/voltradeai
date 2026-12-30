import { useState, type CSSProperties } from "react";
import { useQuery } from "@tanstack/react-query";
import { apiRequest } from "@/lib/queryClient";
import { LIVE_SCANNER } from "@/lib/liveRefresh";
import { filterLine, passesFilter, scannerGapLine, type ScannerFilter, type ScannerGap } from "@/lib/scannerWords";
import { staleLine } from "@/lib/refreshWords";
import { Search, RefreshCw, ChevronUp, ChevronDown, ChevronsUpDown } from "lucide-react";
import SectorHeatmap from "@/components/SectorHeatmap";
import { Button, Figure, Group, Meter, Notice, Segmented } from "@/components/house";
import "@/house.market.css";
import { pressRow } from "@/lib/pressRow";
import { dayWords } from "@/lib/dayWords";

// Types

interface StockData {
  ticker: string;
  close: number;
  open: number;
  high: number;
  low: number;
  volume: number;
  /** null when the feed sent no close for the day before */
  change_pct: number | null;
  vwap: number;
}

// MarketTicker is an alias kept for compatibility
type MarketTicker = StockData;

interface MarketSnapshotResponse {
  results: StockData[];
  date: string;
  /** what the server could not read, so a short list never passes for the whole market */
  missing?: ScannerGap[];
  feed?: string; // which Alpaca feed served this (sip | delayed_sip | iex)
}

type SortKey = "ticker" | "close" | "change_pct" | "volume" | "vwap";
type SortDir = "asc" | "desc";
type FilterMode = ScannerFilter;
type ViewMode = "table" | "heatmap";

// Helpers

function fmtVol(n: number) {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`;
  return String(n);
}

function fmtPct(n: number | undefined | null) {
  if (n == null) return "n/a";
  return `${n >= 0 ? "+" : ""}${n.toFixed(2)}%`;
}

/** Strength of a cell's fill; the side (up or down) picks the colour. Same steps as before, muted. */
function heatStrength(change: number | null): string {
  if (change === null) return "6%";
  const a = Math.abs(change);
  if (change >= 0) return a >= 5 ? "38%" : a >= 3 ? "29%" : a >= 1.5 ? "21%" : a >= 0.5 ? "13%" : "6%";
  return a <= 0.5 ? "6%" : a <= 1.5 ? "13%" : a <= 3 ? "21%" : a <= 5 ? "29%" : "38%";
}

const FILTERS: { id: FilterMode; label: string }[] = [
  { id: "all", label: "All" },
  { id: "gainers", label: "Gainers" },
  { id: "losers", label: "Losers" },
  { id: "high_volume", label: "High volume" },
];

const VIEWS: { id: ViewMode; label: string }[] = [
  { id: "table", label: "Table" },
  { id: "heatmap", label: "Heatmap" },
];

const COLUMNS: { key: SortKey; label: string }[] = [
  { key: "ticker", label: "Ticker" },
  { key: "close", label: "Price" },
  { key: "change_pct", label: "Change" },
  { key: "volume", label: "Volume" },
  { key: "vwap", label: "VWAP" },
];

// Scanner Body
// 2026-10-29: everything below the page header is its own component so the
// cockpit can place it in a panel. The body owns the fetch, so the row count,
// data date, age and Refresh live in its status row; `compact` drops the
// sector heatmap block for a small panel.

export function ScannerBody({ onSelectTicker, compact }: { onSelectTicker: (ticker: string) => void; compact?: boolean }) {
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<FilterMode>("all");
  const [sortKey, setSortKey] = useState<SortKey>("volume");
  const [sortDir, setSortDir] = useState<SortDir>("desc");
  const [reload, setReload] = useState(0);
  const [viewMode, setViewMode] = useState<ViewMode>("table");

  const { data, isLoading, isError, refetch, isFetching, dataUpdatedAt } = useQuery<MarketSnapshotResponse>({
    queryKey: ["/api/market/scanner"],
    queryFn: async () => {
      const res = await apiRequest("GET", "/api/market/scanner");
      return res.json();
    },
    staleTime: 120000, // 2 minutes
    ...LIVE_SCANNER, // 2026-11-11: re-read while open, not only at page-open
  });

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDir(d => d === "asc" ? "desc" : "asc");
    } else {
      setSortKey(key);
      setSortDir("desc");
    }
  };

  const SortIcon = ({ col }: { col: SortKey }) => {
    // the narrow table has no room for five idle arrows; the sorted column keeps its own
    if (sortKey !== col) return compact ? null : <ChevronsUpDown size={14} strokeWidth={1.75} aria-hidden="true" />;
    const Icon = sortDir === "asc" ? ChevronUp : ChevronDown;
    return <Icon size={14} strokeWidth={1.75} aria-hidden="true" />;
  };

  const tickers = data?.results ?? [];
  const gap = tickers.length > 0 ? scannerGapLine(data?.missing) : null;
  const lastUpdate = dataUpdatedAt ? new Date(dataUpdatedAt).toLocaleTimeString() : null;

  // Apply filter
  const filtered = tickers.filter(t => {
    if (search && !t.ticker.toLowerCase().includes(search.toLowerCase())) return false;
    return passesFilter(filter, t);
  });

  // Apply sort
  const sorted = [...filtered].sort((a, b) => {
    let va = a[sortKey];
    let vb = b[sortKey];
    if (sortKey === "ticker") {
      va = a.ticker as any;
      vb = b.ticker as any;
      return sortDir === "asc"
        ? (va as string).localeCompare(vb as string)
        : (vb as string).localeCompare(va as string);
    }
    // a figure nobody sent goes last either way
    if (va === null || vb === null) return va === vb ? 0 : va === null ? 1 : -1;
    return sortDir === "asc"
      ? (va as number) - (vb as number)
      : (vb as number) - (va as number);
  });

  const status = [
    tickers.length > 0 ? `${tickers.length.toLocaleString()} stocks` : "",
    data?.date ? `trading day ${dayWords(data.date)}` : data ? "" : isError ? "not loaded" : "loading market data",
    lastUpdate ? `updated ${lastUpdate}` : "",
  ].filter(Boolean).join(", ");

  // Loading, failed and empty read the same in both views.
  const state = isLoading || (isFetching && tickers.length === 0) ? (
    <div role="status"><Notice title="Loading market data">The first load can take a few seconds.</Notice></div>
  ) : isError && tickers.length === 0 ? (
    <Notice tone="bad" title="The market data could not be loaded" action={<Button onClick={() => refetch()}>Try again</Button>} />
  ) : tickers.length === 0 ? (
    // No data AT ALL is a feed/state problem, not the user's filter —
    // saying "no tickers match filter" here blamed the user for a dead
    // feed (2026-07-20 audit finding).
    <Notice title="The screener feed returned no stocks" action={<Button onClick={() => refetch()}>Try again</Button>}>
      This is usual before the first prices of the session. Try again in a minute.
    </Notice>
  ) : sorted.length === 0 ? (
    <Notice title="No stock matches">{tickers.length} are loaded, but the search or the filter leaves none.</Notice>
  ) : null;

  return (
    <div className="vt-h-screen" data-compact={compact ? "true" : undefined}>
      <div className="vt-h-status">
        <p className="vt-h-note">{status.charAt(0).toUpperCase() + status.slice(1)}</p>
        <Button kind="bare" onClick={() => { setReload(n => n + 1); void refetch(); }} disabled={isFetching}>
          <RefreshCw size={14} strokeWidth={1.75} className={isFetching ? "animate-spin" : undefined} aria-hidden="true" />
          {isFetching ? "Refreshing" : "Refresh"}
        </Button>
      </div>

      {/* Sector heatmap: the one block a compact panel drops */}
      {!compact && (
        <SectorHeatmap reload={reload} />
      )}

      <Group>
        <div className="vt-h-bar">
          <label className="vt-h-search vt-h-grow">
            <Search size={14} strokeWidth={1.75} aria-hidden="true" />
            <input
              type="text"
              className="vt-h-input"
              value={search}
              onChange={e => setSearch(e.target.value.toUpperCase())}
              placeholder="Filter by ticker"
              aria-label="Filter by ticker"
            />
          </label>
          <Segmented value={viewMode} onChange={setViewMode} items={VIEWS} label="View" />
          <Segmented value={filter} onChange={setFilter} items={FILTERS} label="Filter" />
        </div>

        {filterLine(filter) && <p className="vt-h-note" style={{ marginBottom: 12 }}>{filterLine(filter)}</p>}
        {isError && tickers.length > 0 && <Notice tone="warn">{staleLine(dataUpdatedAt)}</Notice>}
        {state}
        {gap && <Notice tone="warn">{gap}</Notice>}

        {!state && viewMode === "heatmap" && (
          <>
            <header className="vt-h-head">
              <h3 className="vt-h-title">Stock heatmap</h3>
              <span className="vt-h-meta">{sorted.length > 200 ? `First 200 of ${sorted.length.toLocaleString()} stocks` : `${sorted.length} ${sorted.length === 1 ? "stock" : "stocks"}`}</span>
            </header>
            <div className="vt-h-heatgrid">
              {sorted.slice(0, 200).map(stock => (
                <div
                  key={stock.ticker}
                  role="button"
                  tabIndex={0}
                  className="vt-h-heat"
                  data-side={stock.change_pct === null ? undefined : stock.change_pct >= 0 ? "up" : "down"}
                  style={{ "--heat": heatStrength(stock.change_pct) } as CSSProperties}
                  onClick={() => onSelectTicker(stock.ticker)}
                  onKeyDown={e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelectTicker(stock.ticker); } }}
                >
                  <b>{stock.ticker}</b>
                  <span>{fmtPct(stock.change_pct)}</span>
                </div>
              ))}
            </div>
          </>
        )}

        {!state && viewMode === "table" && (
          <div className="vt-h-scroll">
            <table className="vt-h-table vt-h-tight vt-h-screen-t">
              <thead>
                <tr>
                  {COLUMNS.map(col => (
                    <th key={col.key} scope="col" aria-sort={sortKey === col.key ? (sortDir === "asc" ? "ascending" : "descending") : undefined}>
                      <button type="button" onClick={() => handleSort(col.key)}>
                        <span>{col.label}</span>
                        <SortIcon col={col.key} />
                      </button>
                    </th>
                  ))}
                  <th scope="col" className="vt-h-roomy" title="Size of the change; full at 5% or more">Size</th>
                </tr>
              </thead>
              <tbody>
                {sorted.slice(0, 500).map((row) => {
                  const tone = (row.change_pct ?? 0) > 0 ? "up" : (row.change_pct ?? 0) < 0 ? "down" : undefined;
                  return (
                    <tr key={row.ticker} data-press="" {...pressRow(() => onSelectTicker(row.ticker))}>
                      <td className="sym">{row.ticker}</td>
                      <td>${Number(row.close ?? 0).toFixed(2)}</td>
                      <td><Figure tone={tone}>{fmtPct(row.change_pct)}</Figure></td>
                      <td>{fmtVol(row.volume)}</td>
                      <td>${Number(row.vwap ?? 0).toFixed(2)}</td>
                      <td className="vt-h-roomy"><Meter pct={Math.min(Math.abs(row.change_pct ?? 0) / 5, 1) * 100} tone={tone} /></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        {!state && viewMode === "table" && sorted.length > 500 && (
          <p className="vt-h-note" style={{ marginTop: 10 }}>
            Showing the top 500 of {sorted.length.toLocaleString()} results. Search or filter to narrow them.
          </p>
        )}
      </Group>

      <p className="vt-h-legal">
        {/* Honesty: the served feed decides the freshness claim — never say
            "real-time" for the delayed consolidated feed (v1.0.444 repair). */}
        Data from Alpaca Markets: {data?.feed === "sip" ? "real-time" : data?.feed === "iex" ? "real-time, one-exchange (IEX)" : "15-minute delayed"} snapshots of the most traded stocks and the biggest movers. Select a stock to analyze it.
      </p>
    </div>
  );
}

// Scanner Page

export default function ScannerPage({ onSelectTicker }: { onSelectTicker: (ticker: string) => void }) {
  return (
    <div>
      <header className="vt-h-pagehead">
        <h1>Market scanner</h1>
        <p className="vt-h-note">
          The day's most traded US stocks and biggest movers, over $1 and 50,000 shares. Click a row to analyze it.
        </p>
      </header>
      <ScannerBody onSelectTicker={onSelectTicker} />
    </div>
  );
}
