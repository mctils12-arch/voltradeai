// "As reported" / "Our estimate" on a layer's row (lib/plainWords.ts).
import { LAYER_KIND_WORDS, KIND_TITLE, type LayerKind } from "@/lib/plainWords";

export function KindBadge({ kind = "raw" }: { kind?: LayerKind }) {
  return <span className={`vt-kind-badge ${kind}`} title={KIND_TITLE[kind]}>{LAYER_KIND_WORDS[kind]}</span>;
}
