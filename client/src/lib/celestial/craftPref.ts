// craftPref: the switch for the craft far from Earth in the space view (the localStorage pattern of the other space
// toggles). Its own small file: the page needs it before the space view itself is loaded.
export const CRAFT_PREF_KEY = "vt-celestial-craft";
const read = (): boolean => { try { return globalThis.localStorage?.getItem(CRAFT_PREF_KEY) !== "0"; } catch { return true; } };
let on = read();
const told = new Set<() => void>();
export const getCraftPref = (): boolean => on;
export function setCraftPref(v: boolean): void {
  if (v === on) return;
  on = v;
  try { globalThis.localStorage?.setItem(CRAFT_PREF_KEY, v ? "1" : "0"); } catch { /* not kept */ }
  for (const f of Array.from(told)) { try { f(); } catch { /* its own */ } }
}
export function subscribeCraftPref(f: () => void): () => void { told.add(f); return () => { told.delete(f); }; }
