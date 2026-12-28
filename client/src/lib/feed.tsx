// One way for a data page to load its feed and say what happened.
//
// Site review 2026-12-27: about 35 data pages called fetch() and read the
// body without looking at the status, so a 500 or a proxy page rendered as
// "nothing found", which reads as a fact about the data. Pages that did
// notice had no way to try again, and pages opened during a server restart
// said "warming up" until the visitor reloaded.
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";

/** GET a JSON feed. Anything but a 2xx answer with a JSON body throws, so an
 *  outage can never be shown as an empty result. */
export async function fetchJson<T = any>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) throw new Error(`${r.status}: ${url}`);
  return (await r.json()) as T;
}

export interface Feed<T> {
  data: T | null;
  /** The last try failed. `data` still holds the last good answer, if any. */
  error: boolean;
  /** No answer yet: say "loading", never "none". */
  loading: boolean;
  /** The server answered that its first read is still running. */
  warming: boolean;
  /** Set when this is the last saved answer, sent while the server reads the
   *  data again after a restart (server/keptAnswers.ts): when it was saved. */
  keptAt?: string | null;
  /** The page has stopped asking by itself (after WARMUP_MAX_RETRIES), so it
   *  no longer promises to update and offers the button instead. */
  stalled?: boolean;
  retry: () => void;
}

export const keptAtOf = (d: unknown): string | null => {
  const at = (d as { kept_at?: unknown } | null)?.kept_at;
  return typeof at === "string" && Number.isFinite(Date.parse(at)) ? at : null;
};

const count = (n: number, unit: string) => `${n} ${unit}${n === 1 ? "" : "s"} ago`;
/** "5 minutes ago", "3 hours ago", "2 days ago". */
export function savedAgo(iso: string, nowMs: number = Date.now()): string {
  const min = Math.max(0, (nowMs - Date.parse(iso)) / 60_000);
  if (min < 1) return "less than a minute ago";
  if (min < 59.5) return count(Math.round(min), "minute");
  if (min < 47.5 * 60) return count(Math.round(min / 60), "hour");
  return count(Math.round(min / 1440), "day");
}

/** Warm-up answers are asked again on their own; a page left open catches up. */
export const WARMUP_RETRY_MS = 30_000;
export const WARMUP_MAX_RETRIES = 20;

/** An answer that a newer one will replace: the first read after a restart is
 *  still running, or this is the last saved answer. */
export const isInterim = (d: unknown): boolean =>
  (d as { warming_up?: unknown } | null)?.warming_up === true || keptAtOf(d) !== null;

export function useFeed<T extends object>(url: string | null): Feed<T> {
  const [state, setState] = useState<{ url: string | null; data: T | null; error: boolean; loading: boolean }>(
    { url, data: null, error: false, loading: url != null },
  );
  const [tick, setTick] = useState(0);
  const warmTries = useRef(0);
  /** the answer on the page is a warm-up or a saved one, so a newer one is on its way */
  const held = useRef(false);
  const [stalled, setStalled] = useState(false);

  useEffect(() => {
    if (!url) { setState({ url, data: null, error: false, loading: false }); return; }
    let stop = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const askAgain = () => {
      if (!held.current) return;
      if (warmTries.current >= WARMUP_MAX_RETRIES) { setStalled(true); return; }
      warmTries.current += 1;
      timer = setTimeout(() => setTick((t) => t + 1), WARMUP_RETRY_MS);
    };
    // A new address starts clean; a retry of the same one keeps what it had.
    setState((s) => (s.url === url ? { ...s, loading: true } : { url, data: null, error: false, loading: true }));
    fetchJson<T>(url)
      .then((data) => {
        if (stop) return;
        setState({ url, data, error: false, loading: false });
        held.current = isInterim(data);
        askAgain();
      })
      .catch(() => {
        if (stop) return;
        setState((s) => ({ ...s, error: true, loading: false }));
        askAgain(); // one failed check must not end the checking
      });
    return () => { stop = true; if (timer) clearTimeout(timer); };
  }, [url, tick]);

  const retry = useCallback(() => { warmTries.current = 0; setStalled(false); setTick((t) => t + 1); }, []);
  return {
    data: state.data, error: state.error, loading: state.loading,
    warming: (state.data as { warming_up?: boolean } | null)?.warming_up === true,
    keptAt: keptAtOf(state.data), stalled, retry,
  };
}

/** What to show instead of the page body, or null when there is data to show.
 *  Pure, so the order (error, loading, warm-up, data) is tested. */
export function feedPhase(f: Pick<Feed<object>, "data" | "error" | "loading" | "warming">): "error" | "loading" | "warming" | "ready" {
  if (f.data && !f.warming) return "ready"; // a failed refresh keeps the last good answer
  if (f.error) return "error";
  if (f.warming) return "warming";
  return "loading";
}

/** Said above a saved answer, so old figures are never taken for new ones. */
export function KeptLine({ at, feed }: { at: string; feed?: Pick<Feed<object>, "stalled" | "loading" | "retry"> }) {
  return (
    <div className="vt-feed-kept" role="status">
      <strong>Saved {savedAgo(at)}.</strong>{" "}
      {feed?.stalled
        ? <>The site restarted, and the newest data has not arrived yet. <RetryButton feed={feed} /></>
        : "The site restarted and is reading the newest data now. This page updates by itself."}
    </div>
  );
}

function RetryButton({ feed }: { feed: Pick<Feed<object>, "loading" | "retry"> }) {
  return (
    <button type="button" className="vt-feed-retry" onClick={feed.retry} disabled={feed.loading}>
      {feed.loading ? "Trying…" : "Try again"}
    </button>
  );
}

/** Shows the loading, error or warm-up line; its children only once there is
 *  data. `warming` says what is being read when that takes minutes. */
export function FeedBody({ feed, warming, children }: { feed: Feed<any>; warming?: string; children: ReactNode }) {
  const phase = feedPhase(feed);
  if (phase === "ready") return <>{feed.keptAt && <KeptLine at={feed.keptAt} feed={feed} />}{children}</>;
  if (phase === "error") {
    return (
      <div className="vt-filings-state" role="alert">
        This data didn't load. It may be a short outage.{" "}
        <RetryButton feed={feed} />
      </div>
    );
  }
  if (phase === "warming" && feed.stalled) {
    return (
      <div className="vt-filings-state" role="status">
        This data isn't available right now. The server restarted, and its first read has not finished. <RetryButton feed={feed} />
      </div>
    );
  }
  if (phase === "warming") {
    return (
      <div className="vt-filings-state" role="status">
        {warming ?? "The server is reading this for the first time since it restarted."} This page updates by itself.
      </div>
    );
  }
  return <div className="vt-filings-state" role="status">Loading…</div>;
}
