// craftPref: the switch for the craft far from Earth in the space view (the localStorage pattern of the other space
// toggles). Its own small file: the page needs it before the space view itself is loaded.
export const CRAFT_PREF_KEY = "vt-celestial-craft";
const read = (): boolean => { try { return globalThis.localStorage?.getItem(CRAFT_PREF_KEY) !== "0"; } catch { return true; } };
const keep = (v: boolean): boolean => { try { globalThis.localStorage?.setItem(CRAFT_PREF_KEY, v ? "1" : "0"); return true; } catch { return false; } };
let on = read();
const told = new Set<() => void>();
export const getCraftPref = (): boolean => on;
export function setCraftPref(v: boolean): void {
  if (v === on) return;
  on = v;
  keep(v);
  for (const f of Array.from(told)) f();
}
export function subscribeCraftPref(f: () => void): () => void { told.add(f); return () => { told.delete(f); }; }
