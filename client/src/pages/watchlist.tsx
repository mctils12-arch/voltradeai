import { useState, useEffect } from "react";
import { useQuery } from "@tanstack/react-query";
import { apiRequest } from "@/lib/queryClient";
import { LIVE_QUOTES } from "@/lib/liveRefresh";
import { normalizeTicker } from "@/lib/activeTicker";
import { extractErrorMessage } from "@/lib/errorText";
import { watchQuote, type WatchQuote } from "@/lib/panelFigures";
import { Plus, Trash2, TrendingUp, TrendingDown, Search, RefreshCw } from "lucide-react";

const ERROR_BOX: React.CSSProperties = {
  padding: '10px 14px',
  marginBottom: '1rem',
  background: 'rgba(255, 69, 58, 0.07)',
  border: '1px solid rgba(255, 69, 58, 0.2)',
  borderRadius: 6,
  fontSize: '0.82rem',
  color: '#ff453a',
};

const NOT_AVAILABLE = <span style={{ fontSize: '0.78rem', color: 'var(--text-tertiary)' }}>n/a</span>;

// ── Watchlist Row ─────────────────────────────────────────────────────────────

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
  const isUp = change === null || change >= 0;

  return (
    <tr>
      <td>
        <div>
          <span style={{
            fontFamily: 'var(--font-mono)',
            fontWeight: 700,
            fontSize: '0.92rem',
            color: 'var(--text-primary)',
          }}>
            {ticker}
          </span>
        </div>
      </td>
      <td style={{ textAlign: 'right' }}>
        {pricesLoading && !priceData ? (
          <span style={{ fontSize: '0.78rem', color: 'var(--text-tertiary)' }}>
            <RefreshCw size={12} className="animate-spin" style={{ display: 'inline' }} />
          </span>
        ) : price !== null ? (
          <span style={{
            fontFamily: 'var(--font-mono)',
            fontWeight: 600,
            fontSize: '0.9rem',
            color: 'var(--text-primary)',
          }}>
            ${price.toFixed(2)}
          </span>
        ) : NOT_AVAILABLE}
      </td>
      <td style={{ textAlign: 'right' }}>
        {change !== null ? (
          <span style={{
            fontFamily: 'var(--font-mono)',
            fontWeight: 600,
            fontSize: '0.82rem',
            color: isUp ? '#30d158' : '#ff453a',
            display: 'inline-flex',
            alignItems: 'center',
            gap: '0.2rem',
          }}>
            {isUp ? <TrendingUp size={12} /> : <TrendingDown size={12} />}
            {isUp ? '+' : ''}{change.toFixed(2)}%
          </span>
        ) : NOT_AVAILABLE}
      </td>
      <td style={{ textAlign: 'right' }}>
        <div style={{ display: 'flex', gap: '0.5rem', justifyContent: 'flex-end', alignItems: 'center' }}>
          <button
            onClick={onAnalyze}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '0.3rem',
              padding: '0.3rem 0.7rem',
              background: 'rgba(10,132,255,0.1)',
              border: '1px solid rgba(10,132,255,0.2)',
              borderRadius: '6px',
              fontSize: '0.75rem',
              fontWeight: 600,
              color: '#60a5fa',
              transition: 'background 120ms',
            }}
            onMouseEnter={e => (e.currentTarget.style.background = 'rgba(10,132,255,0.18)')}
            onMouseLeave={e => (e.currentTarget.style.background = 'rgba(10,132,255,0.1)')}
          >
            <TrendingUp size={11} />
            Analyze
          </button>
          <button
            onClick={onRemove}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              padding: '0.3rem',
              background: 'transparent',
              border: '1px solid var(--border-subtle)',
              borderRadius: '6px',
              color: 'var(--text-tertiary)',
              transition: 'all 120ms',
            }}
            onMouseEnter={e => {
              (e.currentTarget.style.color) = '#ff453a';
              (e.currentTarget.style.borderColor) = 'rgba(255,69,58,0.3)';
            }}
            onMouseLeave={e => {
              (e.currentTarget.style.color) = 'var(--text-tertiary)';
              (e.currentTarget.style.borderColor) = 'var(--border-subtle)';
            }}
            aria-label={`Remove ${ticker}`}
          >
            <Trash2 size={13} />
          </button>
        </div>
      </td>
    </tr>
  );
}

// ── Watchlist Body ────────────────────────────────────────────────────────────
// 2026-10-29: the list (add / remove / prices / jump to analysis) is its own
// component so the cockpit can place it in a panel; the page below is the
// header + this body. The body owns the data, so the ticker count lives in
// its footer line rather than the page subtitle.

export function WatchlistBody({ onSelectTicker, authenticated }: { onSelectTicker: (ticker: string) => void; authenticated?: boolean }) {
  const [tickers, setTickers] = useState<string[]>([]);
  const [input, setInput] = useState("");
  const [saveError, setSaveError] = useState<string | null>(null);
  const isLoggedIn = !!authenticated;

  // Load watchlist from API (Bug 7: use parent auth, Bug 9: use useQuery)
  const { data: watchlistData, isLoading: watchlistLoading } = useQuery<{ tickers: string[] }>({
    queryKey: ["/api/watchlist"],
    queryFn: async () => {
      const r = await apiRequest("GET", "/api/watchlist");
      return r.json();
    },
    enabled: isLoggedIn,
    staleTime: 60_000,
    retry: 1,
  });

  useEffect(() => {
    if (watchlistData?.tickers && Array.isArray(watchlistData.tickers)) {
      setTickers(watchlistData.tickers);
    }
  }, [watchlistData]);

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
    setTickers(prev => [...prev, t]);
    if (!isLoggedIn) return;
    try {
      await apiRequest("POST", "/api/watchlist/add", { ticker: t });
    } catch (err) {
      setTickers(prev => prev.filter(x => x !== t));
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
    setTickers(prev => prev.filter(x => x !== t));
    if (!isLoggedIn) return;
    try {
      await apiRequest("POST", "/api/watchlist/remove", { ticker: t });
    } catch (err) {
      // Back where it was, without undoing anything else done meanwhile.
      setTickers(prev => prev.includes(t) ? prev : [...prev.slice(0, before.indexOf(t)), t, ...prev.slice(before.indexOf(t))]);
      setSaveError(`${t} could not be removed from your watchlist. ${extractErrorMessage(err, "Try again in a moment.")}`);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter") addTicker();
  };

  return (
    <div>
      {/* Sign up reminder */}
      {!isLoggedIn && (
        <div style={{
          padding: '12px 16px',
          marginBottom: '1rem',
          background: 'rgba(77, 159, 255, 0.06)',
          border: '1px solid rgba(77, 159, 255, 0.15)',
          borderRadius: 6,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '12px',
          flexWrap: 'wrap',
        }}>
          <span style={{ fontSize: 12, color: '#7a8ba0', fontFamily: "'JetBrains Mono', monospace" }}>
            🔒 Create a free account to save your watchlist across sessions
          </span>
        </div>
      )}

      {/* Price error display (Bug 8) */}
      {priceError && (
        <div style={ERROR_BOX}>
          The prices could not be loaded. The page will try again by itself.
        </div>
      )}

      {/* A watchlist change that was not saved */}
      {saveError && <div role="alert" style={ERROR_BOX}>{saveError}</div>}

      {/* Add ticker */}
      <div style={{
        display: 'flex',
        gap: '0.625rem',
        marginBottom: '1.5rem',
        maxWidth: '480px',
      }}>
        <div style={{ position: 'relative', flex: 1 }}>
          <Search
            size={15}
            style={{
              position: 'absolute',
              left: '0.75rem',
              top: '50%',
              transform: 'translateY(-50%)',
              color: 'var(--text-tertiary)',
              pointerEvents: 'none'
            }}
          />
          <input
            type="text"
            value={input}
            onChange={e => setInput(e.target.value.toUpperCase())}
            onKeyDown={handleKeyDown}
            placeholder="Add ticker (e.g. AAPL)…"
            maxLength={10}
            style={{
              width: '100%',
              height: '44px',
              padding: '0 0.875rem 0 2.25rem',
              background: 'var(--bg-card)',
              border: '1px solid var(--border)',
              borderRadius: '10px',
              color: 'var(--text-primary)',
              fontSize: '0.9rem',
              fontFamily: 'var(--font-mono)',
              letterSpacing: '0.05em',
            }}
          />
        </div>
        <button
          onClick={addTicker}
          disabled={!input.trim()}
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '0.4rem',
            padding: '0 1rem',
            height: '44px',
            background: input.trim() ? 'var(--accent-color)' : 'var(--bg-card)',
            border: '1px solid var(--border)',
            borderRadius: '10px',
            fontSize: '0.85rem',
            fontWeight: 600,
            color: input.trim() ? 'white' : 'var(--text-secondary)',
            flexShrink: 0,
            transition: 'all 150ms',
            cursor: input.trim() ? 'pointer' : 'not-allowed',
            opacity: input.trim() ? 1 : 0.5,
          }}
        >
          <Plus size={15} />
          Add
        </button>
      </div>

      {/* Quick adds */}
      {tickers.length === 0 && (
        <div style={{ marginBottom: '1.5rem' }}>
          <p style={{ fontSize: '0.75rem', color: 'var(--text-tertiary)', marginBottom: '0.5rem' }}>
            Quick add:
          </p>
          <div style={{ display: 'flex', gap: '0.375rem', flexWrap: 'wrap' }}>
            {["SPY", "QQQ", "AAPL", "TSLA", "NVDA", "AMZN", "MSFT", "META"].map(t => (
              <button
                key={t}
                onClick={() => void saveTicker(t)}
                className="chip"
              >
                {t}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Table */}
      {tickers.length === 0 ? (
        <div style={{
          padding: '3rem 1rem',
          textAlign: 'center',
          background: 'var(--bg-card)',
          border: '1px solid var(--border)',
          borderRadius: '16px',
          backdropFilter: 'blur(20px)',
        }}>
          <div style={{
            width: 48,
            height: 48,
            borderRadius: '50%',
            background: 'var(--bg-card-hover)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            margin: '0 auto 1rem',
          }}>
            <Search size={20} style={{ color: 'var(--text-tertiary)' }} />
          </div>
          <h3 style={{ fontSize: '1rem', fontWeight: 600, color: 'var(--text-primary)', marginBottom: '0.5rem' }}>
            Your watchlist is empty
          </h3>
          <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
            Add tickers to track their prices and quickly jump to analysis.
          </p>
        </div>
      ) : (
        <div style={{
          background: 'var(--bg-card)',
          border: '1px solid var(--border)',
          borderRadius: '16px',
          overflow: 'hidden',
          backdropFilter: 'blur(20px)',
        }}>
          <table className="watchlist-table" style={{ width: '100%' }}>
            <thead>
              <tr>
                <th>Ticker</th>
                <th style={{ textAlign: 'right' }}>Last Price</th>
                <th style={{ textAlign: 'right' }}>Change</th>
                <th style={{ textAlign: 'right' }}>Actions</th>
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

      <p style={{
        fontSize: '0.72rem',
        color: 'var(--text-tertiary)',
        marginTop: '1.25rem',
        textAlign: 'center',
      }}>
        {tickers.length > 0 ? `Tracking ${tickers.length} ticker${tickers.length !== 1 ? 's' : ''} · ` : ''}
        {isLoggedIn ? 'Watchlist saved to your account · Persists across sessions' : 'Sign in to save your watchlist · Click Analyze to open full analysis'}
      </p>
    </div>
  );
}

// ── Watchlist Page ────────────────────────────────────────────────────────────

export default function WatchlistPage({ onSelectTicker, authenticated }: { onSelectTicker: (ticker: string) => void; authenticated?: boolean }) {
  const isLoggedIn = !!authenticated;
  return (
    <div>
      {/* Page header */}
      <div style={{ marginBottom: '1.5rem' }}>
        <h1 style={{
          fontSize: '1.4rem',
          fontWeight: 700,
          letterSpacing: '-0.02em',
          color: 'var(--text-primary)',
          marginBottom: '0.25rem'
        }}>
          Watchlist
        </h1>
        <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
          {`Prices and one-click analysis for the names you follow · ${isLoggedIn ? 'Saved to your account' : 'Sign in to save'}`}
        </p>
      </div>
      <WatchlistBody onSelectTicker={onSelectTicker} authenticated={authenticated} />
    </div>
  );
}
