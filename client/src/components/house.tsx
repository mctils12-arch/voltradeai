// The house pieces: one direction mark, one group, one row, one meter, one
// notice, one button. Every Trade body is drawn from these (2026-12-27, human:
// "everything need to feel premium on the site"). The rules they follow are in
// DESIGN.md, "House style"; the look is in client/src/house.css.
import { type ButtonHTMLAttributes, type CSSProperties, type ReactNode } from "react";
import { ArrowDownRight, ArrowUpRight, Minus } from "lucide-react";
import type { VerdictTone } from "@/lib/verdictTone";

/** good and bad are for figures that have a good end; up and down for direction. Same two colours. */
export type Tone = VerdictTone | "good" | "bad" | "warn" | "quiet";

const ARROW = { up: ArrowUpRight, down: ArrowDownRight, flat: Minus } as const;

/** A direction said three ways, so it never rests on colour alone: the arrow, the word, the colour. */
export function Direction({ tone, children, size = 14 }: { tone: VerdictTone; children: ReactNode; size?: number }) {
  const Icon = ARROW[tone];
  return (
    <span className="vt-h-dir" data-tone={tone}>
      <Icon size={size} strokeWidth={1.75} aria-hidden="true" />
      <span>{children}</span>
    </span>
  );
}

export function Figure({ tone, children }: { tone?: Tone; children: ReactNode }) {
  return <span className="vt-h-fig" data-tone={tone}>{children}</span>;
}

/** A titled part of a panel. Parts are told apart by a hairline and space, never by a box in a box. */
export function Group({ title, meta, children, "data-testid": testId, style }: { title?: ReactNode; meta?: ReactNode; children: ReactNode; "data-testid"?: string; style?: CSSProperties }) {
  return (
    <section className="vt-h-group" data-testid={testId} style={style}>
      {title || meta ? (
        <header className="vt-h-head">
          {title ? <h3 className="vt-h-title">{title}</h3> : null}
          {meta ? <span className="vt-h-meta">{meta}</span> : null}
        </header>
      ) : null}
      {children}
    </section>
  );
}

/** Label on the left, figure on the right, an optional line of plain words under both. */
export function Row({ label, value, tone, note }: { label: ReactNode; value: ReactNode; tone?: Tone; note?: ReactNode }) {
  return (
    <div className="vt-h-row">
      <span className="vt-h-k">{label}</span>
      <span className="vt-h-v" data-tone={tone}>{value}</span>
      {note ? <p className="vt-h-note">{note}</p> : null}
    </div>
  );
}

/** Label over figure, for a few numbers read side by side. */
export function Facts({ items }: { items: { label: ReactNode; value: ReactNode; tone?: Tone; sub?: ReactNode }[] }) {
  return (
    <dl className="vt-h-facts">
      {items.map((it, i) => (
        <div key={i}>
          <dt>{it.label}</dt>
          <dd data-tone={it.tone}>{it.value}</dd>
          {it.sub ? <dd className="vt-h-sub">{it.sub}</dd> : null}
        </div>
      ))}
    </dl>
  );
}

/** A thin bar for a share of a whole; pct is clamped to 0-100. */
export function Meter({ pct, tone, label }: { pct: number; tone?: Tone; label?: string }) {
  const w = Math.max(0, Math.min(100, Number.isFinite(pct) ? pct : 0));
  return <span className="vt-h-meter" data-tone={tone} role={label ? "img" : undefined} aria-label={label}><i style={{ width: `${w}%` }} /></span>;
}

/** Where a value sits between a low and a high. */
export function Range({ low, high, pct, label }: { low: ReactNode; high: ReactNode; pct: number; label: string }) {
  const at = Math.max(0, Math.min(100, Number.isFinite(pct) ? pct : 0));
  return (
    <div className="vt-h-range">
      <span className="vt-h-k">{label}</span>
      <span className="vt-h-range-in"><span>{low}</span><span className="vt-h-range-track"><i style={{ left: `${at}%` }} /></span><span>{high}</span></span>
    </div>
  );
}

/** Definitions a regular reader knows by heart: one tap away instead of a paragraph under every number. */
export function Explain({ children, label = "What these mean" }: { children: ReactNode; label?: string }) {
  return (
    <details className="vt-h-explain">
      <summary>{label}</summary>
      <div>{children}</div>
    </details>
  );
}

/** Loading, empty, failed and warning states share one quiet shape. */
export function Notice({ tone = "quiet", title, children, action }: { tone?: "quiet" | "warn" | "bad"; title?: ReactNode; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="vt-h-notice" data-tone={tone} role={tone === "bad" ? "alert" : undefined}>
      {title ? <strong>{title}</strong> : null}
      {children ? <div>{children}</div> : null}
      {action ? <div className="vt-h-notice-act">{action}</div> : null}
    </div>
  );
}

export function Button({ kind = "plain", className, type = "button", ...rest }: ButtonHTMLAttributes<HTMLButtonElement> & { kind?: "plain" | "primary" | "bare" }) {
  return <button type={type} className={`vt-h-btn${className ? ` ${className}` : ""}`} data-kind={kind} {...rest} />;
}

/** One choice out of a few, as one control. */
export function Segmented<T extends string>({ value, onChange, items, label }: { value: T; onChange: (v: T) => void; items: readonly { id: T; label: string }[]; label: string }) {
  return (
    <div className="vt-h-seg" role="group" aria-label={label}>
      {items.map((it) => <button key={it.id} type="button" aria-pressed={value === it.id} onClick={() => onChange(it.id)}>{it.label}</button>)}
    </div>
  );
}
