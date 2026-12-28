// Cockpit clock — one re-render per period; the panels' ages and the
// held-since lines read it. 2026-10-29: lifted out of BotPage.tsx, unchanged.
import { useEffect, useState } from "react";

export function useNow(periodMs = 1000): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => { const id = setInterval(() => setNow(Date.now()), periodMs); return () => clearInterval(id); }, [periodMs]);
  return now;
}

/** The same clock for a page that shows it in one of its views only: it ticks
 *  while `on` and while the window can be seen, and not otherwise. */
export function useNowWhile(on: boolean, periodMs = 1000): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!on) return;
    let id: ReturnType<typeof setInterval> | null = null;
    const run = () => {
      if (id) { clearInterval(id); id = null; }
      if (document.hidden) return;
      setNow(Date.now());
      id = setInterval(() => setNow(Date.now()), periodMs);
    };
    run();
    document.addEventListener("visibilitychange", run);
    return () => { if (id) clearInterval(id); document.removeEventListener("visibilitychange", run); };
  }, [on, periodMs]);
  return now;
}
