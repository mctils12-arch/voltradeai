// A layer's description for the panel, without the working notes. datacore/layers.json is written for the people and
// the code that run the data (its gates, hypotheses, file names, key names); the reader gets what the layer shows,
// where it comes from and what it is not for.
//
// Hermetic. `npx tsx --test client/src/lib/layerText.test.ts` runs it over every layer in the registry.

/** Descriptions whose facts sit inside a working note, so they are written out here. */
const WRITTEN: Readonly<Record<string, string>> = {
  plant_operations: "How much of the quarter each power plant's units ran, from the hours the plants report to the EPA (Continuous Emissions Monitoring). Texas plants only for now. A quarter is added once it is over, so this is not live.",
  tank_fill: "Not available yet.",
};
const WORKING_NOTE = /\bhypothes[ie]s\b|\bgates?[- ]?\d|\bGATED?\b|\bgated\b|\bladder\b|\b(data-quality|key|curation) gated?\b|\w_KEY\b|\btripwire\b|\binference\b|\barchive root\b|\bv1\b|research\/|\w\.(md|json)\b|\bno code change\b|\bnot yet (surfaced as )?a signal|\bvalidated signal\b/i;
/** What the dropped notes said in their own way ("RAW, no predictive claim"); true of readings, counts and published forecasts alike. */
const NO_CLAIM = "We make no forecast from it.";
const upper = (s: string): string => s.charAt(0).toUpperCase() + s.slice(1);

export function layerDescription(id: string, text: string | null | undefined): string {
  if (WRITTEN[id]) return WRITTEN[id];
  const t = String(text ?? "")
    .replace(/[,;]\s*research\/[\w./-]+/g, "")
    .replace(/, compiled through the data-quality gate[^)]*/g, "")
    .replace(/; v1 scope is[^.]*/g, "")
    .replace(/\s*\([^()]*(?:research\/|\.md\b|\.ts\b|ladder|gate-?\s?\d|\/api\/)[^()]*\)/g, "");
  let claim = /ladder|hypothes|gate-?\s?\d/i.test(String(text ?? "")) && t !== String(text ?? "");
  const out: string[] = [];
  for (const s of t.split(/(?<=[.;])\s+(?=[A-Z(])/)) {
    // "RAW overlay, no predictive claim; not for flight planning." -> "Not for flight planning."
    if (/^(A )?RAW\b(?!:| overlay:)|^As-is display/.test(s) || WORKING_NOTE.test(s)) {
      claim ||= !/_KEY\b/.test(s);
      const not = /;\s*(not for [^.;]+)/.exec(s);
      if (not) out.push(`${upper(not[1])}.`);
      continue;
    }
    out.push(upper(s.replace(/^RAW( overlay)?:\s*/, "").replace(/\ba RAW\b/g, "a").replace(/\bRAW\b\s*/g, "")));
  }
  const body = out.join(" ").replace(/;$/, ".").trim();
  return claim ? `${body} ${NO_CLAIM}`.trim() : body;
}
/** The "Source:" line: the publisher, without the working notes behind it. */
export function layerSource(text: string | null | undefined): string {
  const s = String(text ?? "").replace(/[,;]\s*research\/[\w./-]+/g, "")
    .replace(/,? compiled by scripts\/\S+ into zoom-gated PMTiles/g, "").replace(/, \w+_API_KEY-gated|; free \w+_KEY\b/g, "").replace(/, curated through a quality gate/g, "").replace(/\s*\([^()]*(?:research\/|\.md\b|quality gate)[^()]*\)/g, "");
  return s.split(/(?<=[.;])\s+(?=[A-Z(])/).filter((x, i) => i === 0 || !WORKING_NOTE.test(x)).join(" ");
}
