// Copies the address of the page that is open, in the form that shows its own
// name when it is sent to someone (shared/shortLinks.ts).
import { useEffect, useState } from "react";
import { Check, Link2 } from "lucide-react";
import { toast } from "@/hooks/use-toast";
import { shortLinkFor } from "../../../shared/shortLinks";

const LABEL = "Copy a link to this page";

export function CopyLink({ className = "vt-icon-btn" }: { className?: string }) {
  const [done, setDone] = useState(false);
  useEffect(() => {
    if (!done) return;
    const t = window.setTimeout(() => setDone(false), 1600);
    return () => window.clearTimeout(t);
  }, [done]);
  const copy = async () => {
    const { origin, hash, href } = window.location;
    const short = shortLinkFor(hash);
    const link = short ? origin + short : href;
    try {
      await navigator.clipboard.writeText(link);
      setDone(true);
    } catch (err) {
      // the browser said no: the address is shown, to be copied by hand
      console.debug("copy link:", err);
      toast({ title: "The link was not copied", description: link });
    }
  };
  return (
    <button type="button" className={`${className} vt-copylink`} aria-label={LABEL} title={LABEL} onClick={() => void copy()}>
      {done ? <Check size={16} strokeWidth={1.75} aria-hidden="true" /> : <Link2 size={16} strokeWidth={1.75} aria-hidden="true" />}
      <span className="sr-only" role="status">{done ? "Link copied" : ""}</span>
    </button>
  );
}
