// The layers panel's search box and what it finds (lib/layerFind.ts). It keeps its own text, so typing draws this box and
// not the whole map page; the rows it lists are the panel's own, switches and all. While it lists something the groups
// under it are not drawn (mapTidy.css). The map's one search field finds things ON the map; this one finds the layer.
import { useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { Search, X } from "lucide-react";
import { FIND_ROW_CAP, findLayers, type FindEntry } from "@/lib/layerFind";

export interface FindRow extends FindEntry { render: () => ReactNode }

export function LayerFinder({ entries }: { /** asked for only while something is typed */ entries: () => FindRow[] }) {
  const [q, setQ] = useState("");
  const input = useRef<HTMLInputElement | null>(null);
  const asked = q.trim() !== "";
  const found = asked ? findLayers(entries(), q) : [];
  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key !== "Escape" || !q) return;
    e.preventDefault();
    e.stopPropagation(); // the map's own Escape closes the card
    setQ("");
  };
  return (
    <>
      <div className="vt-layer-find" role="search">
        <Search size={15} aria-hidden />
        <input ref={input} type="text" value={q} placeholder="Find a layer" aria-label="Find a layer" autoComplete="off" spellCheck={false}
               data-vt-layer-find onChange={(e) => setQ(e.target.value)} onKeyDown={onKeyDown} />
        {q !== "" && (
          <button type="button" className="vt-icon-btn" aria-label="Clear" onClick={() => { setQ(""); input.current?.focus(); }}><X size={15} /></button>
        )}
      </div>
      {asked && (
        <section className="vt-layer-found" aria-label="Layers found">
          <div className="vt-layer-find-count" role="status">
            {found.length === 0 ? `No layer is called "${q.trim()}".` : found.length === 1 ? "1 layer" : `${found.length} layers`}
          </div>
          {found.slice(0, FIND_ROW_CAP).map((r) => <div key={r.id}>{r.render()}</div>)}
          {found.length > FIND_ROW_CAP && <div className="vt-layer-find-count">The first {FIND_ROW_CAP} are shown. Type a little more to narrow it down.</div>}
        </section>
      )}
    </>
  );
}
