// The phone's back button in a browser or in another app's web view: each thing
// opened (search, a plane's card) is one step of the page's history, so back
// closes it and only then leaves the page. The Android app asks __back() itself.
export interface Steps { state: unknown; pushState(state: unknown, unused: string): void; go(delta: number): void }
const stepsIn = (state: unknown): number => {
  const n = state && typeof state === "object" ? (state as { planesOpen?: unknown }).planesOpen : 0;
  return typeof n === "number" && n > 0 ? n : 0;
};

/** depth: how many things are open. closeTop: close the last one opened. */
export function backSteps(h: Steps, depth: () => number, closeTop: () => void, later: (f: () => void) => void = queueMicrotask) {
  let held = stepsIn(h.state), going = false, asked = false;
  const settle = () => {
    asked = false;
    if (going) return; // the answer to go() settles the rest
    const want = depth();
    while (held < want) h.pushState({ planesOpen: ++held }, "");
    if (held > want) { going = true; h.go(want - held); }
  };
  /** something opened or closed on the page: a search that turns into a card counts once */
  const changed = () => { if (!asked) { asked = true; later(settle); } };
  const popped = (state: unknown) => {
    held = stepsIn(state);
    if (!going) for (let n = depth(); n > held; n--) closeTop();
    going = false; changed();
  };
  return { changed, popped, held: () => held };
}
