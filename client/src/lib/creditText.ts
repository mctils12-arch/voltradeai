// The Credits page prints datacore/attributions.json. Its names and licence
// lines also carry our own working notes ("AWAITING KEY", "read 2026-12-16",
// "see wishlist 2026-12-07", catalogue item numbers). These functions leave
// the notes out and keep everything the licence says. The CREDIT line itself
// is never passed through here: licences set its wording.

/** Clauses inside a bracket that are notes to ourselves, not licence terms. */
const NOTE_CLAUSE = /^(?:see wishlist\b.*|read \d{4}-\d{2}-\d{2}|(?:ArcGIS )?item [0-9a-f]{16,}(?: licenseInfo)?|shared 511-platform API|key per registered account|access agreement accepted at key signup|not readable without an account)$/i;

function cleanBracket(inner: string): string {
  // keep each kept clause with the separator that stood in front of it
  const parts = inner.split(/([;,])/);
  let out = "";
  for (let i = 0; i < parts.length; i += 2) {
    const clause = parts[i].trim();
    if (!clause || NOTE_CLAUSE.test(clause)) continue;
    out += out ? `${parts[i - 1] ?? ","} ${clause}` : clause;
  }
  return out;
}

/** A licence line without our working notes. */
export function plainLicence(text: string): string {
  return text
    .replace(/^Not verified this session$/i, "Terms not confirmed")
    .replace(/not individually re-read/gi, "may also apply")
    .replace(/ ArcGIS item [0-9a-f]{16,} licenseInfo/gi, "")
    .replace(/\s*[a-z0-9.-]+ shows a privacy page only; no site terms page found\.?/gi, "")
    .replace(/\s*\(([^()]*)\)/g, (_all, inner: string) => {
      const kept = cleanBracket(inner);
      return kept ? ` (${kept})` : "";
    })
    .replace(/\s{2,}/g, " ")
    .trim()
    .replace(/(\))\.$/, "$1");
}

/** A source's name without our working notes; `off` when it still waits to be switched on. */
export function plainSourceName(name: string): { name: string; off: boolean } {
  const off = /\bAWAITING KEY\b/i.test(name);
  return { name: name.replace(/\s*—\s*AWAITING KEY\b/i, "").replace(/, owner only(?=\))/i, "").trim(), off };
}

/** "/app EU power page" -> "EU power page". */
export function plainWhere(where: string): string {
  const s = where.replace(/^\/app\s+/, "");
  return s.charAt(0).toUpperCase() + s.slice(1);
}
