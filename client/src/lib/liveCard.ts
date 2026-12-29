// liveCard: what an OPEN card says is worked out while it is open, not once at
// the click. A card that can change carries `refresh`, a function that writes
// its words again from what the page holds now (a ship's newest report, a
// satellite's position this second, the unit and time settings). This store
// calls it once a second and at once when a setting changes, and tells only the
// card's own small parts (components/LiveCard.tsx) when the words really
// differ. The page itself, the map and its sources are never touched.
//
// Free when nothing is open: the clock runs only while a part is on screen, and
// a card with no `refresh` is handed back as it is.
//
// Hermetic: `npx tsx --test client/src/lib/liveCard.test.ts`.

import { subscribeUnits } from "./units";
import { subscribeTimeMode } from "./timeDisplay";

export interface CardRow { label: string; value: string }
/** the words of a card that may change while it is open */
export interface CardFace {
  title: string;
  subtitle: string;
  body: string;
  stats?: CardRow[];
  facts?: CardRow[];
  /** figures for a reader who knows the field: under the card's own "Technical" part */
  technical?: CardRow[];
}
export interface LiveCardLike extends CardFace {
  /** the card's words now, or null when there is nothing newer to say */
  refresh?: () => Partial<CardFace> | null;
}

export const LIVE_CARD_MS = 1000;

export interface LiveCardClock {
  every: (fn: () => void, ms: number) => () => void;
  hidden: () => boolean;
  onSetting: (fn: () => void) => () => void;
}

const browserClock: LiveCardClock = {
  every: (fn, ms) => { const iv = setInterval(fn, ms); return () => clearInterval(iv); },
  hidden: () => typeof document !== "undefined" && document.hidden,
  onSetting: (fn) => { const a = subscribeUnits(fn), b = subscribeTimeMode(fn); return () => { a(); b(); }; },
};

export class LiveCards {
  private card: LiveCardLike | null = null;
  private shown: LiveCardLike | null = null;
  private said = "";
  private readonly subs = new Set<() => void>();
  private stop: (() => void) | null = null;

  constructor(private readonly clock: LiveCardClock = browserClock) {}

  /** The card as it reads now: the same object until its words change. */
  face<T extends LiveCardLike>(card: T): T {
    if (!card.refresh) { this.card = null; return card; }
    if (this.card !== card) this.write(card);
    return this.shown as T;
  }

  subscribe = (fn: () => void): (() => void) => {
    this.subs.add(fn);
    if (!this.stop) {
      const a = this.clock.every(() => this.tick(), LIVE_CARD_MS), b = this.clock.onSetting(() => this.tick(true));
      this.stop = () => { a(); b(); };
    }
    return () => {
      this.subs.delete(fn);
      if (this.subs.size) return;
      this.stop?.();
      this.stop = null;
      this.card = this.shown = null; // the next card starts from its own words
    };
  };

  /** Look again now. A hidden tab waits, unless a setting was changed. */
  tick(always = false): void {
    if (!this.card || (!always && this.clock.hidden())) return;
    if (this.write(this.card)) this.subs.forEach((fn) => fn());
  }

  /** true when the words changed */
  private write(card: LiveCardLike): boolean {
    let patch: Partial<CardFace> | null = null;
    try { patch = card.refresh?.() ?? null; } catch (e) { console.warn("[card] could not refresh", e); }
    const same = this.card === card, said = JSON.stringify(patch);
    if (same && (patch === null || said === this.said)) return false;
    this.card = card;
    this.said = said;
    this.shown = patch ? { ...card, ...patch } : card;
    return true;
  }
}

/** the page's one store: one card is open at a time */
export const liveCards = new LiveCards();
