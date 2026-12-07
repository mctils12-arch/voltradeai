// Monitoring starts here, and only AFTER the first paint (owner directive
// 2026-12-06: "lazy-load both SDKs after first paint").
//
// This file is the only monitoring code in the entry bundle, and it holds no
// SDK: it waits for the page to load and the main thread to go idle, asks the
// server which keys are configured, and only then imports the code that needs
// them. With no key configured nothing more is downloaded.
import { fetchClientConfig, type ClientConfig } from "./clientConfig";

interface IdleWindow {
  document: { readyState: string };
  addEventListener(type: "load", listener: () => void, options?: { once: boolean }): void;
  requestIdleCallback?: (cb: () => void, options?: { timeout: number }) => unknown;
  setTimeout(cb: () => void, ms: number): unknown;
}

/** How long an idle callback may be held back by a busy page (the map can keep
 *  the main thread occupied for seconds) before monitoring starts anyway. */
export const IDLE_TIMEOUT_MS = 5000;
/** Where there is no requestIdleCallback (Safari): this long after load. */
export const FALLBACK_DELAY_MS = 2000;

/** Runs `fn` once, after the load event and at the browser's next idle moment. */
export function afterFirstPaint(fn: () => void, w: IdleWindow): void {
  const whenIdle = (): void => {
    if (typeof w.requestIdleCallback === "function") w.requestIdleCallback(fn, { timeout: IDLE_TIMEOUT_MS });
    else w.setTimeout(fn, FALLBACK_DELAY_MS);
  };
  if (w.document.readyState === "complete") whenIdle();
  else w.addEventListener("load", whenIdle, { once: true });
}

export interface MonitoringDeps {
  config?: () => Promise<ClientConfig>;
  loadSentry?: () => Promise<{ startSentryBrowser(cfg: ClientConfig): Promise<boolean> }>;
}

/** Fetches the config and starts whatever is configured. Never rejects. */
export async function startConfiguredMonitoring(deps: MonitoringDeps = {}): Promise<{ sentry: boolean }> {
  const started = { sentry: false };
  try {
    const cfg = await (deps.config ?? fetchClientConfig)();
    if (cfg.sentry_dsn_web) {
      const m = await (deps.loadSentry ?? (() => import("./sentryBrowser")))();
      started.sentry = await m.startSentryBrowser(cfg);
    }
  } catch (e) {
    console.warn("[monitoring] not started:", e instanceof Error ? e.message : String(e));
  }
  return started;
}

/** Called once from the app shell (main.tsx). */
export function startMonitoring(): void {
  if (typeof window === "undefined") return;
  afterFirstPaint(() => { void startConfiguredMonitoring(); }, window as unknown as IdleWindow);
}
