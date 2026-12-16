// Preload for scripts/health_latency_smoke.mjs ONLY: the Alpaca account read
// never answers (it ends when the caller aborts it). Nothing else is changed.
// It makes the booted server see the broker the way a fresh container may see
// it at boot (KNOWN BROKEN #67, 2026-12-15): reachable in name, silent in fact.
const realFetch = globalThis.fetch;
globalThis.fetch = function stalledAccountFetch(url, opts) {
  if (String(url).startsWith("https://paper-api.alpaca.markets/v2/account")) {
    return new Promise((_resolve, reject) => {
      const signal = opts && opts.signal;
      if (signal) signal.addEventListener("abort", () => reject(Object.assign(new Error("This operation was aborted"), { name: "AbortError" })), { once: true });
    });
  }
  return realFetch.apply(this, arguments);
};
