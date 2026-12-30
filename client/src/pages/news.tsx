import { useState, useEffect, useRef } from "react";
import { getActiveTicker } from "@/lib/activeTicker";
import { useQuery } from "@tanstack/react-query";
import { apiRequest, isTransientError } from "@/lib/queryClient";
import { extractErrorMessage } from "@/lib/errorText";
import { deriveSentiment, type SentimentLabel } from "@/lib/newsSentiment";
import { stripPictographs } from "@/lib/tradeWords";
import { Search, RefreshCw, ExternalLink, X } from "lucide-react";
import { Button, Figure, Notice, type Tone } from "@/components/house";
import "@/house.market.css";

// Types

interface NewsArticle {
  id: string;
  title: string;
  published_utc: string;
  article_url: string;
  image_url?: string;
  description?: string;
  publisher: {
    name: string;
    homepage_url?: string;
    logo_url?: string;
    favicon_url?: string;
  };
  tickers?: string[];
  keywords?: string[];
}

interface NewsResponse {
  results: NewsArticle[];
  count?: number;
  next_url?: string;
}

// Helpers

function timeAgo(utcString: string): string {
  const now = Date.now();
  const then = new Date(utcString).getTime();
  const diff = now - then;
  const mins = Math.floor(diff / 60000);
  if (mins < 60) return `${mins} min ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs} h ago`;
  const days = Math.floor(hrs / 24);
  return `${days} ${days === 1 ? "day" : "days"} ago`;
}

// News Body
// 2026-10-29: the list is its own component so the cockpit can place it in a
// panel. A `ticker` from the host is the filter (the cockpit's one look-up
// box owns the symbol); `showFilter` adds the typed, debounced filter the
// page always had, seeded from `ticker`. The body owns the fetch, so the
// story count, data age and Refresh live in its status row.

export function NewsBody({ ticker, onSelectTicker, showFilter }: {
  ticker: string | null;
  onSelectTicker: (ticker: string) => void;
  showFilter?: boolean;
}) {
  const [tickerFilter, setTickerFilter] = useState(ticker ?? "");
  const [debouncedTicker, setDebouncedTicker] = useState(ticker ?? "");
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // A new symbol from the host replaces whatever was typed here.
  useEffect(() => {
    setTickerFilter(ticker ?? "");
    setDebouncedTicker(ticker ?? "");
  }, [ticker]);

  // Debounce ticker input (only the typed filter needs it)
  useEffect(() => {
    if (!showFilter) return;
    if (debounceRef.current) clearTimeout(debounceRef.current);
    debounceRef.current = setTimeout(() => {
      setDebouncedTicker(tickerFilter.trim().toUpperCase());
    }, 600);
    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current);
    };
  }, [tickerFilter, showFilter]);

  const activeFilter = showFilter ? debouncedTicker : (ticker ?? "");

  const { data, isLoading, isError, error, refetch, isFetching, dataUpdatedAt } = useQuery<NewsResponse>({
    queryKey: ["/api/market/news", activeFilter],
    queryFn: async () => {
      const url = activeFilter
        ? `/api/market/news?ticker=${encodeURIComponent(activeFilter)}`
        : `/api/market/news`;
      const res = await apiRequest("GET", url);
      return res.json();
    },
    staleTime: 5 * 60 * 1000,
    refetchInterval: 5 * 60 * 1000,
    retry: (n, err) => n < 2 && isTransientError(err), // a refused symbol is an answer, not an outage
  });

  const articles = data?.results ?? [];
  const lastUpdate = dataUpdatedAt ? new Date(dataUpdatedAt).toLocaleTimeString() : null;

  return (
    <div>
      <div className="vt-h-status">
        <p className="vt-h-note">
          {isLoading ? 'Loading' : isError && articles.length === 0 ? 'News could not be loaded' : `${articles.length} ${articles.length === 1 ? "story" : "stories"}`}
          {lastUpdate && `, updated ${lastUpdate}`}
          {'. Refreshes every 5 minutes.'}
        </p>
        <Button kind="bare" onClick={() => refetch()} disabled={isFetching}>
          <RefreshCw size={14} strokeWidth={1.75} className={isFetching ? "animate-spin" : undefined} aria-hidden="true" />
          {isFetching ? "Refreshing" : "Refresh"}
        </Button>
      </div>

      {/* Ticker filter — only when this body owns the symbol */}
      {showFilter && (
        <div className="vt-h-search" style={{ maxWidth: 320, margin: "4px 0 8px" }}>
          <Search size={14} strokeWidth={1.75} aria-hidden="true" />
          <input
            type="text"
            className="vt-h-input"
            value={tickerFilter}
            onChange={e => setTickerFilter(e.target.value.toUpperCase())}
            placeholder="Filter by ticker, e.g. AAPL"
            aria-label="Filter by ticker"
          />
          {tickerFilter && (
            <Button kind="bare" onClick={() => setTickerFilter("")} aria-label="Clear the filter">
              <X size={14} strokeWidth={1.75} aria-hidden="true" />
            </Button>
          )}
        </div>
      )}

      {isLoading && <div role="status"><Notice>Loading market news</Notice></div>}

      {isError && !isLoading && (
        <Notice
          tone="bad"
          title={extractErrorMessage(error, "The news could not be loaded.")}
          action={<button type="button" className="vt-h-btn" data-kind="plain" onClick={() => refetch()}>Try again</button>}
        />
      )}

      {!isLoading && !isError && articles.length === 0 && (
        <Notice>{activeFilter ? `No news found for ${activeFilter}.` : 'No news is available right now.'}</Notice>
      )}

      {!isLoading && articles.length > 0 && (
        <ul className="vt-h-news">
          {articles.map((article) => (
            <NewsItem
              key={article.id}
              article={article}
              sentiment={deriveSentiment(article)}
              onSelectTicker={onSelectTicker}
            />
          ))}
        </ul>
      )}

      <p className="vt-h-legal">
        News from Alpaca Markets. Sentiment is derived from keywords. Not financial advice.
      </p>
    </div>
  );
}

// News Page

export default function NewsPage({ onSelectTicker }: { onSelectTicker: (ticker: string) => void }) {
  // One symbol across the Trade world (lib/activeTicker): the filter opens
  // on the name the user was just analyzing; clearing it shows the market.
  const [seed] = useState(() => getActiveTicker() ?? "");

  return (
    <div>
      <header className="vt-h-pagehead">
        <h1>Market news</h1>
        <p className="vt-h-note">
          Headlines across the market or for one symbol, with sentiment derived from keywords.
        </p>
      </header>
      <NewsBody ticker={seed || null} onSelectTicker={onSelectTicker} showFilter />
    </div>
  );
}

// One story

const SENTIMENT_TONE: Record<SentimentLabel, Tone> = { Bullish: "up", Bearish: "down", Neutral: "quiet" };

function NewsItem({
  article,
  sentiment,
  onSelectTicker,
}: {
  article: NewsArticle;
  sentiment: SentimentLabel;
  onSelectTicker: (ticker: string) => void;
}) {
  return (
    <li>
      <div className="vt-h-news-in">
        <div>
          <h3 className="vt-h-news-t">
            <a href={article.article_url} target="_blank" rel="noopener noreferrer">{stripPictographs(article.title)}</a>
          </h3>
          {article.description && <p className="vt-h-news-d">{stripPictographs(article.description)}</p>}
        </div>

        <div className="vt-h-news-m">
          {article.publisher.favicon_url && (
            <img
              src={article.publisher.favicon_url}
              alt=""
              onError={(e) => { (e.target as HTMLImageElement).style.display = 'none'; }}
            />
          )}
          <span>{article.publisher.name}</span>
          <span>{timeAgo(article.published_utc)}</span>
          <Figure tone={SENTIMENT_TONE[sentiment]}>{sentiment}</Figure>
          {article.tickers?.slice(0, 5).map(t => (
            <button key={t} type="button" className="vt-h-link" onClick={(e) => { e.stopPropagation(); onSelectTicker(t); }}>{t}</button>
          ))}
          <a className="vt-h-link" href={article.article_url} target="_blank" rel="noopener noreferrer">
            Read <ExternalLink size={14} strokeWidth={1.75} aria-hidden="true" />
          </a>
        </div>
      </div>
    </li>
  );
}
