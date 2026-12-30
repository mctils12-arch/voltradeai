// THE DATA PAGES' LONG NOTES ON A PHONE (dataPhone.css). What a page is made of and what it does not claim can run to a
// whole screen above the figures. Upright on a phone a note shows its first lines and ends in dots; a tap opens it, a
// second closes it. The whole text is always in the page, so a reader or a search finds all of it.
export const FOLD_NOTES = ".vt-filings-page :is(.vt-shortvol-body, .vt-streams-body) > .vt-filings-sub";
export const FOLD_MEDIA = "(max-width: 639px)";

export function foldTap(target: Element | null, selected: string): boolean {
  if (!target || target.closest("a, button, input, select, label") || selected) return false; // the note's own links, and text being picked
  const note = target.closest(FOLD_NOTES);
  if (!note) return false;
  if (note.hasAttribute("data-open")) note.removeAttribute("data-open");
  else if (note.scrollHeight > note.clientHeight + 1) note.setAttribute("data-open", "");
  else return false;
  return true;
}

export function installNoteFold(doc: Document = document): void {
  doc.addEventListener("click", (e) => {
    if (window.matchMedia(FOLD_MEDIA).matches) foldTap(e.target as Element | null, String(window.getSelection() ?? ""));
  });
}
