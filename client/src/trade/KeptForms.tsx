// The two forms of the Trade page. Once opened they stay on the page, hidden
// while something else is open, so what was typed is still there on the way
// back. Hidden means display: none: no focus, no screen reader, no layout.
import { useRef, type ComponentType } from "react";

type FormId = "plan" | "taxes";

export function KeptForms({ open, sym, plan: Plan, taxes: Taxes }: { open: FormId | null; sym: string | null; plan: ComponentType<{ ticker: string | null }>; taxes: ComponentType }) {
  const opened = useRef<Record<FormId, boolean>>({ plan: false, taxes: false });
  if (open) opened.current[open] = true;
  // a hidden plan does not follow the look-ups; it takes the open symbol when it is shown
  const planSym = useRef(sym);
  if (open === "plan") planSym.current = sym;
  const show = (id: FormId) => ({ display: open === id ? "contents" : "none" });
  return (
    <>
      {opened.current.plan ? <div style={show("plan")} data-form="plan"><Plan ticker={planSym.current} /></div> : null}
      {opened.current.taxes ? <div style={show("taxes")} data-form="taxes"><Taxes /></div> : null}
    </>
  );
}
