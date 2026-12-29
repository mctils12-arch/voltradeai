// The analyst's chat for this browser tab: it outlives the pane (which is unmounted while closed) and a reload or a trip
// to the sign-in page (session storage). Signing out forgets it.

export interface ChatEntry<R> { id: number; question: string; resp: R | null }
type Store = Pick<Storage, "getItem" | "setItem" | "removeItem">;

export const CHAT_KEY = "vt-analyst-chat";
/** the newest questions kept over a reload */
export const CHAT_KEEP = 30;

const tabStore = (): Store | null => { try { return globalThis.sessionStorage ?? null; } catch { return null; /* storage is blocked */ } };

/** What was kept. A question whose answer never came gets `lost` in its place: it would show as "working" for good. */
export function readChat<R>(lost: R, store: Store | null = tabStore()): ChatEntry<R>[] {
  try {
    const raw: unknown = JSON.parse(store?.getItem(CHAT_KEY) ?? "[]");
    if (!Array.isArray(raw)) return [];
    return raw.filter((e): e is ChatEntry<R> => !!e && typeof e.id === "number" && typeof e.question === "string")
      .map((e) => ({ id: e.id, question: e.question, resp: e.resp ?? lost }));
  } catch (e) {
    console.warn("[analyst] the kept chat could not be read", e);
    return [];
  }
}

export function keepChat<R>(chat: readonly ChatEntry<R>[], store: Store | null = tabStore()): void {
  try { store?.setItem(CHAT_KEY, JSON.stringify(chat.slice(-CHAT_KEEP))); } catch (e) { console.warn("[analyst] the chat could not be kept", e); }
}

const forgetters = new Set<() => void>();
export const onForgetChat = (fn: () => void): (() => void) => { forgetters.add(fn); return () => { forgetters.delete(fn); }; };
export function forgetChat(store: Store | null = tabStore()): void {
  try { store?.removeItem(CHAT_KEY); } catch (e) { console.warn("[analyst] the chat could not be cleared", e); }
  for (const fn of [...forgetters]) fn();
}
