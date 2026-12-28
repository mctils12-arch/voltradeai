// The one place the map says that it eased something to keep moving (owner
// 2026-12-27, of the box that announced it: "its too large should be small").
// A small mark in the lower left corner; pressing it says why, pressing
// anywhere else or Escape puts it back. It never opens by itself.
import { useEffect, useRef, useState } from "react";
import { Gauge, X } from "lucide-react";
import { type DeviceNote, deviceNoteLines } from "@/lib/deviceTier";

export function DeviceMark({ notes }: { notes: readonly DeviceNote[] }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => { if (!ref.current?.contains(e.target as Node)) setOpen(false); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    window.addEventListener("pointerdown", away, true);
    window.addEventListener("keydown", esc);
    return () => { window.removeEventListener("pointerdown", away, true); window.removeEventListener("keydown", esc); };
  }, [open]);
  const lines = deviceNoteLines(notes);
  if (!lines.length) return null;
  return (
    <div ref={ref} className="vt-device-notice" data-open={open || undefined}>
      <button type="button" className="vt-device-mark" aria-expanded={open} aria-label="Why the map looks or moves differently"
        title="Why the map looks or moves differently" onClick={() => setOpen((v) => !v)}>
        <Gauge size={14} aria-hidden="true" />
      </button>
      {open && (
        <>
          <div role="status">{lines.map((l) => <p key={l}>{l}</p>)}</div>
          <button type="button" className="vt-device-mark" aria-label="Dismiss" onClick={() => setOpen(false)}><X size={14} aria-hidden="true" /></button>
        </>
      )}
    </div>
  );
}
