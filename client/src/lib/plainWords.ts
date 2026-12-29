// The layers panel's own words, for a visitor who does not know ours (2026-12-28 audit: "RAW", "ladder gate 2",
// "(LOD)", "awaiting API key", "heavy load"). The house rule stands (CLAUDE.md, RAW OVERLAYS vs SIGNALS): every layer is
// labelled one or the other. Only the wording is everyday; the tooltip says what the label promises.

export type LayerKind = "raw" | "signal";

export const LAYER_KIND_WORDS: Record<LayerKind, string> = { raw: "As reported", signal: "Our estimate" };
export const KIND_TITLE: Record<LayerKind, string> = {
  raw: "Shown as its source reports it, with the source named. It does not claim to predict anything.",
  signal: "Worked out by us from the data. It is shown only once testing has found that it predicts something.",
};
/** a reading of ours that was tested and failed */
export const NOT_PROVEN = "Not proven to predict anything";

export type CostTier = "light" | "moderate" | "heavy";
export const COST_LABEL: Record<Exclude<CostTier, "light">, string> = { moderate: "busy map", heavy: "may be slow" };
export const COST_TITLE = "Several of the layers that are on take a lot of drawing. If the map stutters, turn a few off.";

export const AWAITING_ACCESS = "waiting for access to the source";
export const HIDDEN_FROM_HERE = "hidden from this far away: zoom in";

/** The registry's descriptions are also the API's and keep our shorthand; the panel says the same in plain words.
 *  Phrases first, single words last. Nothing is left out that limits what a layer claims. */
const PLAIN: readonly (readonly [RegExp, string])[] = [
  [/ ?\((?:research\/)?open_questions\.md\)/g, ""],
  [/\(open_questions\.md, gate-\d hypotheses, not claimed here\)/g, "(ideas we have not proven, not claimed here)"],
  [/ \((?:that would be a ladder-gated signal|datacore\/signal_ladder\.json[^)]*)\)/g, ""],
  [/GATE \d \(DATA\) passed ([\d-]+);/g, "Checked against its source on $1;"],
  [/\ban open gate-\d hypothesis\b/g, "an idea we have not proven"],
  [/\bopen gate-\d hypotheses\b/g, "ideas we have not proven"],
  [/\ban open gate-\d question\b/g, "a question we have not answered"],
  [/\ban open \[RESEARCH\] hypothesis \(gate-\d unattempted\)/g, "an idea we have not tested"],
  [/\ban open hypothesis: gate 1 \(data ground-truth ([^)]*)\) passed ([\d-]+) with a documented caveat;\s*gate 2 not yet attempted/g, "an idea we have not proven (the data itself was checked $1 on $2, with a noted limit)"],
  [/\ba future carbon\/timber\/land-use gate-\d hypothesis\b/g, "a future idea about carbon, timber and land use"],
  [/\bnot yet (?:surfaced as a signal|surfaced as signals|a signal|signals)\b/g, "not used to predict anything yet"],
  [/\bgated on trailing archive depth\b/g, "waiting for more history"],
  [/\bis gate-\d\(a\) only\b/g, "is in its first step only"],
  [/\bstays gate-\d-locked\b/g, "is not shown until it is proven"],
  [/\bare SIGNAL-class and stay gated until validated \(ladder gate \d\)/g, "are not made until testing bears them out"],
  [/\bThe dwell-anomaly SIGNAL \(([^)]*)\) stays gated at ladder gate \d vs/g, "The idea that $1 is not shown until it holds up against"],
  [/\bis SIGNAL-class and ladder-gated separately\b/g, "would be our own estimate, shown only once proven"],
  [/\bGATED: may not surface before ladder gate \d \(statistical validation/g, "Not shown until it is proven (tested statistically"],
  [/\bThe validated signal \(ladder gate \d\)/g, "The part that held up in testing"],
  [/\bRAW ingredient for CLAUDE\.md's FUSION HYPOTHESIS \(b\) /g, "Shown as reported; one part of an idea still to be tested "],
  [/\bthat gate 1 reconciliation has not run yet, pending accumulated archive depth/g, "that check has not run yet, for want of history"],
  [/\bthe ladder gate-1 truth source for the power vertical's satellite\/imagery inference roots\b/g, "what we check our own readings of power plants against"],
  [/\bthat lane failed gate 1\b/g, "that one failed our first check"],
  [/\bno ladder gating\b/g, "nothing is inferred from it"],
  [/\bzero GPS integrity containment \(NIC 0\)/g, "no GPS accuracy"],
  [/\bNIC 0 is what\b/g, "That is what"],
  [/\bRAW, as (received|published)\b/g, "Shown as $1"],
  [/\bRAW counts\b/g, "Counts as recorded"],
  [/\bA RAW data-quality overlay\b/g, "It shows how good the readings are"],
  [/\ba RAW numeric field\b/g, "a number"],
  [/\bRAW reference geography\b/g, "Shown as published"],
  [/\bRAW join with\b/g, "Records joined as published, with"],
  [/\bRAW(?: overlay| display only)?(?=[,:;.])/g, "Shown as reported"],
  [/\bAs-is display of\b/g, "Figures shown as reported:"],
  [/\bAs-is display\b/g, "Shown as reported"],
  [/\bGate-\d \(does language predict forward returns\) is an open research question\b/g, "Whether the language predicts returns is an open question"],
  [/\bGATE 1 cross-checked\b/g, "Cross-checked"],
  [/\bGATE \d \(([^)]*)\) PASSED\b/g, "Checked ($1), and right in"],
  [/\ban open \[RESEARCH\] hypothesis\b/g, "an idea we have not proven"],
  [/\bis the gated hypothesis this feeds\b/g, "is the idea this feeds"],
  [/\bGATE \d \(([^)]*)\) not attempted\b/g, "whether it predicts anything ($1) is not tested yet"],
  [/\bno predictive claim\b/g, "it predicts nothing"],
  // a new layer's words that no line above knows
  [/\b(?:GATE|[Gg]ate)[- ]?\d\b/g, "our testing"],
  [/\bladder[- ]gated\b/g, "unproven"],
  [/\bladder\b/g, "testing"],
  [/\bRAW\b/g, "as reported"],
];

export const plainText = (text: string): string => PLAIN.reduce((t, [from, to]) => t.replace(from, to), text)
  .replace(/(^|[.!?] )our testing/g, "$1Our testing");
