// searchEntries.ts — the search sheet's standing entries for the two panels
// that left the rail (2026-12-16; owner's layout: "Features the owner no
// longer uses (the Analyst chat, the Time Machine as a standing button) leave
// the main view." The Time Machine is "reached from a plane's or ship's card
// … and from a 'Replay' entry in the search sheet"; the analyst's "Ask" mode
// inside the search bar is "later, if wanted", so here it is one entry that
// opens the existing pane).
//
// Both entries show in the sheet's RESTING state (field focused, nothing
// typed): with the rail buttons gone they are the standing way in, so they
// may never depend on what was typed. They also show for text that asks for
// them by name.
//
// Pure module: no React, no DOM, no fetch.

import { viewReplayAsk } from "./searchReplay";
import type { OpenReplayRequest, OpenReplayResult } from "../replay/openReplay";

/** "Ask the analyst" shows with nothing typed, for "ask" as a word ("ask",
 *  "ask the analyst", never "Alaska" or "ASKY"), and for 4 or more letters
 *  of "analyst" (3 would be "ana", All Nippon's code and a common search). */
export function isAnalystQuery(text: string): boolean {
  const q = text.trim().toLowerCase().replace(/\s+/g, " ");
  if (!q) return true;
  if (q === "ask" || q.startsWith("ask ")) return true;
  if (q.length < 4) return false;
  return "analyst".startsWith(q) || q.startsWith("analyst");
}

export type ViewReplayOpened =
  | { opened: "replay" }
  /** the range was refused, so the panel was opened as the rail button opened it */
  | { opened: "plain"; refused: string };

/** "Replay this view" ALWAYS opens the Time Machine. It asks for the view's
 *  last 6 hours (searchReplay.viewReplayAsk); if that range is refused
 *  (openReplay checks it: a clock that jumped), the
 *  panel opens plain — live, its own default window — exactly as the rail
 *  button used to open it. The entry is the standing way in, so a refusal
 *  must never leave the person with a note and no panel. */
export function openViewReplay(
  nowSec: number,
  deps: { openReplay: (ask: OpenReplayRequest) => OpenReplayResult; openPlain: () => void },
): ViewReplayOpened {
  const res = deps.openReplay(viewReplayAsk(nowSec));
  if (res.ok) return { opened: "replay" };
  deps.openPlain();
  return { opened: "plain", refused: res.error };
}
