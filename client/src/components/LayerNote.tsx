// LayerNote.tsx — a layer's status note in the layers panel, compact and
// expandable (Standing UI Law: compact, expandable; 2026-12-09).
//
// WHY: a status note says where a layer's data comes from, how old it is and
// what it does not cover. Those sentences are the honesty of the layer, and
// they have grown: the submarine cables note ran to fifteen lines of the
// panel, pushing every row below it out of view. The note now shows its first
// LAYER_NOTE_LINES lines; when there is more, it says so with a marker and
// opens on click, tap, Enter or Space. Nothing is removed: the full text is
// always in the page (assistive technology and the harness read all of it),
// only its box is clamped.
//
// A note that fits is plain text: no marker, no button role, no tab stop.
import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from "react";
import { legendNoteIsCut } from "@/lib/panelLayout";

/** lines a note shows before it must be opened (index.css .vt-layer-note clamps to the same number) */
export const LAYER_NOTE_LINES = 3;

export function layerNoteClass(open: boolean, cut: boolean): string {
  return `vt-layer-covnote vt-layer-note${open ? " vt-note-open" : cut ? " vt-note-long" : ""}`;
}

export function LayerNote({ text }: { text: string }) {
  const ref = useRef<HTMLSpanElement | null>(null);
  const [open, setOpen] = useState(false);
  const [cut, setCut] = useState(false);
  // measured while clamped: is the text taller than the lines it is given?
  const measure = () => {
    const n = ref.current;
    if (n) setCut(legendNoteIsCut(n.scrollHeight, n.clientHeight));
  };
  useLayoutEffect(() => { if (!open) measure(); }, [text, open]);
  // the panel's width follows the window, and with it where the text wraps
  useEffect(() => {
    if (open) return;
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, [open]);
  const can = cut || open;
  const toggle = () => setOpen((v) => !v);
  const onKeyDown = (e: KeyboardEvent<HTMLSpanElement>) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); }
  };
  return (
    <span ref={ref} className={layerNoteClass(open, cut)} data-vt-layer-note={open ? "open" : cut ? "cut" : "fits"}
          {...(can ? { role: "button", tabIndex: 0, "aria-expanded": open, title: open ? "Show less" : "Show all of this note", onClick: toggle, onKeyDown } : {})}>
      {text}
    </span>
  );
}
