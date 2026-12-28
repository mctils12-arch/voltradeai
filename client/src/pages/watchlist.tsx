import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { apiRequest } from "@/lib/queryClient";
import { LIVE_QUOTES } from "@/lib/liveRefresh";
import { normalizeTicker } from "@/lib/activeTicker";
import { extractErrorMessage } from "@/lib/errorText";
import { asSymbols, readKept, writeKept } from "@/lib/keptInSession";
import { watchQuote, type WatchQuote } from "@/lib/panelFigures";
import { Trash2, Search } from "lucide-react";
import { Button, Figure, Notice } from "@/components/house";
import "@/house.market.css";

const LIST_KEY = ["/api/watchlist"];
/** the list of a visitor who is not signed in, kept for this browser tab */
const VISITOR_LIST = "vt-visitor-watchlist";
const NO_TICKERS: string[] = [];

const NOT_AVAILABLE = <Figure tone="quiet">n/a</Figure>;
const LOADING = <Figure tone="quiet"><span role="img" aria-label="Loading">…</span></Figure>;

// Watchlist Row

function WatchlistRow({
  ticker,
  priceData,
  pricesLoading,
  onRemove,
  onAnalyze,
}: {
  ticker: string;
  priceData?: WatchQuote;
  pricesLoading: boolean;
  onRemove: () => void;
  onAnalyze: () => void;
}) {
  const price = priceData?.price ?? null;
  const change = priceData?.change ?? null;
  const waiting = pricesLoading && !priceData;

  return (
    <tr>
      <td className="sym">{ticker}</td>
      <td>{price !== null ? `$${price.toFixed(2)}` : waiting ? LOADING : NOT_AVAILABLE}</td>
      <td>
        {change !== null ? (
          <Figure tone={change > 0 ? "up" : change < 0 ? "down" : undefined}>{change >= 0 ? '+' : ''}{change.toFixed(2)}%</Figure>
        ) : waiting ? LOADING : NOT_AVAILABLE}
      </td>
      <td>
        <span className="vt-h-watch-act">
          <button type="button" className="vt-h-link" onClick={onAnalyze}>Analyze</button>
          <Button kind="bare" onClick={onRemove} aria-label={`Remove ${ticker}`} title={`Remove ${ticker}`}>
            <Trash2 size={14} strokeWidth={1.75} aria-hidden="true" />
          </Button>
        </span>
      </td>
    </tr>
  );
}

// Watchlist Body
// 2026-10-29: the list (add / remove / prices / jump to analysis) is its own
// component so the cockpit can place it in a panel; the page below is the
// header + this body. The body owns the data, so the ticker count lives in
// its footer line rather than the page subtitle.

export function WatchlistBody({ onSelectTicker, authenticated }: { onSelectTicker: (ticker: string) => void; authenticated?: boolean }) {
  const queryClient = useQueryClient();
  const [visitorList, setVisitorList] = useState<string[]>(() => readKept(VISITOR_LIST, asSymbols) ?? []);
  const [input, setInput] = useState("");
  const [saveError, setSaveError] = useState<string | null>(null);
  const isLoggedIn = !!authenticated;

  // Load watchlist from API (Bug 7: use parent auth, Bug 9: use useQuery)
  const { data: watchlistData, isLoading: watchlistLoading, isError: watchlistFailed, refetch: readWatchlist } = useQuery<{ tickers: string[] }>({
    queryKey: ["/api/watchlist"],
    queryFn: async () => {
      const r = await apiRequest("GET", "/api/watchlist");
      return r.json();
    },
    enabled: isLoggedIn,
    staleTime: 60_000,
    retry: 1,
  });

  // One list, read from where it lives: the account's cached answer, so that
  // coming back to this page shows what was changed here, or the visitor's own.
  const tickers = !isLoggedIn ? visitorList : Array.isArray(watchlistData?.tickers) ? watchlistData.tickers : NO_TICKERS;
  const changeList = (change: (list: string[]) => string[]) => {
    if (isLoggedIn) {
      queryClient.setQueryData<{ tickers: string[] }>(LIST_KEY, (old) => ({ tickers: change(old?.tickers ?? []) }));
      return;
    }
    const next = change(visitorList);
    setVisitorList(next);
    writeKept(VISITOR_LIST, next);
  };

  // Fetch prices using useQuery (Bug 8: error handling, Bug 9: use useQuery)
  const symbolsKey = tickers.join(",");
  const { data: priceData, isLoading: pricesLoading, isError: priceError } = useQuery<Record<string, WatchQuote>>({
    queryKey: ["/api/market/snapshots", symbolsKey],
    queryFn: async () => {
      const res = await apiRequest("GET", `/api/market/snapshots?symbols=${encodeURIComponent(symbolsKey)}`);
      const data = await res.json();
      const newPrices: Record<string, WatchQuote> = {};
      for (const [ticker, snap] of Object.entries(data)) newPrices[ticker] = watchQuote(snap);
      return newPrices;
    },
    enabled: tickers.length > 0,
    staleTime: 30_000,
    ...LIVE_QUOTES, // 2026-11-11: re-read while open (the Trade page keeps this panel mounted all day)
    retry: 2,
  });

  const prices = priceData ?? {};

  // A save that fails is undone in the list and said out loud, so the page
  // never shows a watchlist the account does not have.
  const saveTicker = async (t: string) => {
    if (tickers.includes(t)) return;
    setSaveError(null);
    const listWasRead = !!watchlistData;
    if (isLoggedIn) await queryClient.cancelQueries({ queryKey: LIST_KEY }); // a read under way would bring the old list back
    changeList(prev => prev.includes(t) ? prev : [...prev, t]);
    if (!isLoggedIn) return;
    try {
      await apiRequest("POST", "/api/watchlist/add", { ticker: t });
      if (!listWasRead) void readWatchlist(); // the saved names were never on the page: this one is not the whole list
    } catch (err) {
      if (listWasRead) changeList(prev => prev.filter(x => x !== t));
      else void queryClient.resetQueries({ queryKey: LIST_KEY });
      setSaveError(`${t} could not be saved to your watchlist. ${extractErrorMessage(err, "Try again in a moment.")}`);
    }
  };

  const addTicker = () => {
    if (!input.trim()) return;
    const t = normalizeTicker(input);
    if (!t) {
      setSaveError("That is not a symbol we can look up. Use a form like AAPL or BRK.B.");
      return;
    }
    setInput("");
    void saveTicker(t);
  };

  const removeTicker = async (t: string) => {
    const before = tickers;
    setSaveError(null);
    if (isLoggedIn) await queryClient.cancelQueries({ queryKey: LIST_KEY });
    changeList(prev => prev.filter(x => x !== t));
    if (!isLoggedIn) return;
    try {
      await apiRequest("POST", "/api/watchlist/remove", { ticker: t });
    } catch (err) {
      // Back where it was, without undoing anything else done meanwhile.
      changeList(prev => prev.includes(t) ? prev : [...prev.slice(0, before.indexOf(t)), t, ...prev.slice(before.indexOf(t))]);
      setSaveError(`${t} could not be removed from your watchlist. ${extractErrorMessage(err, "Try again in a moment.")}`);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter") addTicker();
  };

  return (
    <div>
      {!isLoggedIn && <Notice>Create a free account to save your watchlist across sessions.</Notice>}

      {/* Price error display (Bug 8) */}
      {priceError && (
        <Notice tone="bad" title="The prices could not be loaded">The page will try again by itself.</Notice>
      )}

      {/* A watchlist change that was not saved */}
      {saveError && <div role="alert"><Notice tone="warn">{saveError}</Notice></div>}

      <div className="vt-h-watch-add">
        <div className="vt-h-search">
          <Search size={14} strokeWidth={1.75} aria-hidden="true" />
          <input
            type="text"
            className="vt-h-input"
            value={input}
            onChange={e => setInput(e.target.value.toUpperCase())}
            onKeyDown={handleKeyDown}
            placeholder="Add a ticker, e.g. AAPL"
            aria-label="Add a ticker"
            maxLength={10}
          />
        </div>
        <Button onClick={addTicker} disabled={!input.trim()}>Add</Button>
      </div>

      {/* a list we could not read is never shown as an empty one */}
      {tickers.length === 0 && isLoggedIn && watchlistLoading ? (
        <div role="status"><Notice>Loading your watchlist…</Notice></div>
      ) : tickers.length === 0 && isLoggedIn && watchlistFailed ? (
        <Notice tone="bad" title="Your watchlist didn't load" action={<Button onClick={() => void readWatchlist()}>Try again</Button>}>
          Your saved tickers are not lost. It may be a short outage.
        </Notice>
      ) : tickers.length === 0 ? (
        <>
          <Notice title="Your watchlist is empty">Add tickers to follow their prices and open their analysis.</Notice>
          <p className="vt-h-note" style={{ marginBottom: 8 }}>Quick add</p>
          <div className="vt-h-quick">
            {["SPY", "QQQ", "AAPL", "TSLA", "NVDA", "AMZN", "MSFT", "META"].map(t => (
              <Button key={t} onClick={() => void saveTicker(t)}>{t}</Button>
            ))}
          </div>
        </>
      ) : (
        <div className="vt-h-scroll">
          <table className="vt-h-table vt-h-watch-t">
            <thead>
              <tr>
                <th scope="col">Ticker</th>
                <th scope="col">Last price</th>
                <th scope="col">Change</th>
                <th scope="col" aria-label="Actions" />
              </tr>
            </thead>
            <tbody>
              {tickers.map(t => (
                <WatchlistRow
                  key={t}
                  ticker={t}
                  priceData={prices[t]}
                  pricesLoading={pricesLoading}
                  onRemove={() => removeTicker(t)}
                  onAnalyze={() => onSelectTicker(t)}
                />
              ))}
            </tbody>
          </table>
        </div>
      )}

      <p className="vt-h-legal">
        {tickers.length > 0 ? `Tracking ${tickers.length} ticker${tickers.length !== 1 ? 's' : ''}. ` : ''}
        {isLoggedIn ? 'Your watchlist is saved to your account and stays there across sessions.' : 'Sign in to save your watchlist. Select Analyze to open the full analysis.'}
      </p>
    </div>
  );
}

// Watchlist Page

export default function WatchlistPage({ onSelectTicker, authenticated }: { onSelectTicker: (ticker: string) => void; authenticated?: boolean }) {
  const isLoggedIn = !!authenticated;
  return (
    <div>
      <header className="vt-h-pagehead">
        <h1>Watchlist</h1>
        <p className="vt-h-note">
          {`Prices and one-click analysis for the names you follow. ${isLoggedIn ? 'Saved to your account.' : 'Sign in to save.'}`}
        </p>
      </header>
      <WatchlistBody onSelectTicker={onSelectTicker} authenticated={authenticated} />
    </div>
  );
}
