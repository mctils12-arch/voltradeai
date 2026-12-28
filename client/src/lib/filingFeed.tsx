// The three filing pages (Form 4, 13F, earnings language) load through
// useFilingHistory, which reads the first answer's body whatever its status.
// A failed request answered with `{"error": …}` therefore looked like an
// archive with no filings. These helpers tell the two apart and give the
// pages the same loading, error and "Try again" line as every other data
// page (lib/feed.tsx).
import { useCallback, useEffect, useState, type ComponentType } from "react";
import { WARMUP_RETRY_MS, type Feed } from "./feed";

interface FirstPage { filings?: unknown; warming_up?: boolean }

/** An answer that lists no filings at all, not even an empty list, is a failure. */
export function filingLoadFailed(first: FirstPage | null, error: boolean): boolean {
  return error || (first !== null && first.warming_up !== true && !Array.isArray(first.filings));
}

/** The state of a filing page's first load, in the shape FeedBody reads. */
export function filingFeed(first: FirstPage | null, error: boolean, retry: () => void): Feed<object> {
  const failed = filingLoadFailed(first, error);
  return { data: failed ? null : first, error: failed, loading: first === null && !failed, warming: !failed && first?.warming_up === true, retry };
}

/** Gives a page a `retry` that starts its load over. The page holds nothing
 *  worth keeping when its first load failed, so it is simply mounted again. */
export function withFilingRetry<P extends object>(View: ComponentType<P & { retry: () => void }>): ComponentType<P> {
  return function RetryablePage(props: P) {
    const [attempt, setAttempt] = useState(0);
    const retry = useCallback(() => setAttempt((n) => n + 1), []);
    return <View key={attempt} {...props} retry={retry} />;
  };
}

/** While the server is still reading its archive, ask again on our own. */
export function useWarmRetry(warming: boolean, retry: () => void): void {
  useEffect(() => {
    if (!warming) return;
    const t = setTimeout(retry, WARMUP_RETRY_MS);
    return () => clearTimeout(t);
  }, [warming, retry]);
}
