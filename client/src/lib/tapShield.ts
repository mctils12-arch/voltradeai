// A SECOND TAP ON AN X IS NOT FOR WHAT LIES UNDER IT (2026-12-29). A closed card leaves the map, or a map button that
// has just slid into its place, right under the finger. A clear patch stands where the X was for the time a double tap
// takes, and swallows what lands on it.

export const SHIELD_MS = 500;
/** at least a finger wide, however small the X was drawn */
const MIN_PX = 56;

export function shieldTap(from: Element, ms = SHIELD_MS): void {
  const b = from.getBoundingClientRect();
  if (!b.width) return;
  const w = Math.max(MIN_PX, b.width), h = Math.max(MIN_PX, b.height);
  const el = document.createElement("div");
  el.setAttribute("data-vt-tap-shield", "");
  el.style.cssText = `position:fixed;z-index:60;touch-action:none;left:${b.left + b.width / 2 - w / 2}px;top:${b.top + b.height / 2 - h / 2}px;width:${w}px;height:${h}px`;
  document.body.appendChild(el);
  window.setTimeout(() => el.remove(), ms);
}
