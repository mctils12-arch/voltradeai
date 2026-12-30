// Calendar days the way people write them. The data comes as 2026-12-24;
// about thirty pages printed it like that (page review 2026-12-27).
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** ISO days anywhere in a line: 2026-11-05 becomes Nov 5; another year keeps
 *  its year. The day is the one written, never moved by a time zone. */
export function dayWords(text: string | null | undefined, year = new Date().getFullYear()): string {
  return String(text ?? "").replace(/\b(\d{4})-(\d{2})-(\d{2})\b/g, (all, y: string, m: string, d: string) => {
    const mon = MONTHS[Number(m) - 1];
    return mon ? `${mon} ${Number(d)}${Number(y) === year ? "" : `, ${y}`}` : all;
  });
}

/** "2026-10" becomes Oct 2026; anything else comes back as it was. */
export function monthWords(ym: string | null | undefined): string {
  const m = /^(\d{4})-(\d{2})$/.exec(String(ym ?? ""));
  const mon = m ? MONTHS[Number(m[2]) - 1] : undefined;
  return m && mon ? `${mon} ${m[1]}` : String(ym ?? "");
}
