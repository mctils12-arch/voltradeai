// SpaceCredits: the credit line of the space view and the Moon, in the corner where the map keeps its own. One short
// line stays on screen: the notice a source asks to have on its pictures, and "Not to scale" while the view squeezes
// the distances. The rest is in a popup: point at it, tab to it or tap it (owner, 2026-12-29: "Can you make it smaller
// like a hover and popup for the credits on the moon").
import React, { useEffect, useId, useRef, useState } from "react";
import { Info } from "lucide-react";
import { CREDITS_PATH } from "@/lib/credits";
import type { SpaceCaption } from "@/lib/celestial/spaceFrame";

export function SpaceCredits({ caption }: { caption: SpaceCaption }) {
  const [open, setOpen] = useState(false);
  const pinned = useRef(false); // opened by a tap: the mouse leaving does not close it
  const root = useRef<HTMLDivElement | null>(null);
  const id = useId();
  const close = (): void => { pinned.current = false; setOpen(false); };
  useEffect(() => {
    if (!open) return;
    const out = (e: Event): void => { if (!root.current?.contains(e.target as Node)) close(); };
    window.addEventListener("pointerdown", out, { capture: true });
    return () => window.removeEventListener("pointerdown", out, { capture: true });
  }, [open]);
  const notice = caption.credits.map((c) => c.short).filter(Boolean).join(" · ");
  return (
    <div ref={root} className="vt-space-credits" data-vt-space-credits data-open={open || undefined}
         onPointerEnter={(e) => { if (e.pointerType === "mouse") setOpen(true); }}
         onPointerLeave={(e) => { if (e.pointerType === "mouse" && !pinned.current) setOpen(false); }}
         onBlur={(e) => { if (!root.current?.contains(e.relatedTarget as Node | null)) close(); }}
         onKeyDown={(e) => { if (e.key === "Escape" && open) { e.preventDefault(); e.stopPropagation(); close(); } }}>
      {open && (
        <div id={id} className="vt-space-credits-pop" role="note">
          {!caption.trueScale && (
            <p><b>Not to scale.</b> Distances are squeezed by {caption.squeezePct}% and bodies drawn up to {caption.sizeTimes} times larger (the Sun {caption.sunCap}), so you can see them. The Earth and the Moon keep their true sizes, and every figure on a label is the real one. Celestial in the layers list has true scale.</p>
          )}
          {caption.trueScale && <p><b>True scale.</b> Real places and sizes. A ring marks what is too small to see.</p>}
          <ul>{caption.credits.map((c) => <li key={c.text}>{c.text}</li>)}</ul>
          <a href={CREDITS_PATH} target="_blank" rel="noopener">All credits and licenses</a>
        </div>
      )}
      <button type="button" className="vt-space-credits-line" aria-expanded={open} aria-controls={open ? id : undefined}
              aria-label="Credits and scale of this view"
              onFocus={(e) => { if (e.currentTarget.matches(":focus-visible")) setOpen(true); }}
              onClick={() => { if (open && pinned.current) close(); else { pinned.current = true; setOpen(true); } }}>
        {notice && <span>{notice}</span>}
        {!caption.trueScale && <span className="vt-space-credits-scale">Not to scale</span>}
        <Info size={13} aria-hidden />
      </button>
    </div>
  );
}
