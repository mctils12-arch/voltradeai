// Brings the details a click opened into view: on a long table they appear
// below the fold and the click looks as if it did nothing. No smooth motion
// for a reader who asked their device for less of it.
export function detailScrollOptions(reducedMotion: boolean, block: ScrollLogicalPosition = "start"): ScrollIntoViewOptions {
  // "instant", not "auto": the stylesheet sets scroll-behavior: smooth, and "auto" would follow it
  return { behavior: reducedMotion ? "instant" : "smooth", block };
}

export function scrollToDetails(el: Element | null | undefined, block: ScrollLogicalPosition = "start"): void {
  if (!el) return;
  const reduced = typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true;
  el.scrollIntoView(detailScrollOptions(reduced, block));
}
