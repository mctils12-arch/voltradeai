// The keyword badge on a news card. Words are matched whole (2026-12-27): the
// old substring test read "against" as "gain" and "highway" as "high".

export type SentimentLabel = "Bullish" | "Bearish" | "Neutral";

const BULLISH_WORDS = [
  "surge", "rally", "soar", "gain", "jump", "rise", "beat", "record", "high",
  "profit", "growth", "buy", "bullish", "upgrade", "outperform", "exceed",
  "strong", "positive", "boost", "upside", "breakout", "milestone", "recover",
];
const BEARISH_WORDS = [
  "fall", "drop", "plunge", "decline", "loss", "miss", "cut", "lower",
  "bearish", "downgrade", "underperform", "concern", "risk", "warn", "sell",
  "crash", "collapse", "disappoint", "weak", "recession", "fear", "halt",
];

// Forms the simple endings below do not reach.
const OTHER_FORMS: Record<string, string[]> = {
  rise: ["rose"], fall: ["fell"], high: ["higher", "highest"], profit: ["profitable"],
  strong: ["stronger", "strongest"], weak: ["weaker", "weakest", "weakness"],
  recover: ["recovery"], risk: ["risky"], warn: ["warnings"],
  cut: ["cutting"], drop: ["dropped", "dropping"],
};

/** The word itself with -s, -es, -ed and -ing (rally: rallies, rallied; surge: surged, surging). */
function forms(word: string): string[] {
  const out = [word, `${word}s`, `${word}es`, `${word}ed`, `${word}ing`, ...(OTHER_FORMS[word] ?? [])];
  if (word.endsWith("e")) out.push(`${word}d`, `${word.slice(0, -1)}ing`);
  if (word.endsWith("y")) out.push(`${word.slice(0, -1)}ies`, `${word.slice(0, -1)}ied`);
  return out;
}

const BULLISH = BULLISH_WORDS.map(forms);
const BEARISH = BEARISH_WORDS.map(forms);

export function deriveSentiment(article: { title: string; description?: string; keywords?: string[] }): SentimentLabel {
  const text = `${article.title} ${article.description ?? ""} ${(article.keywords ?? []).join(" ")}`.toLowerCase();
  const words = new Set(text.match(/[a-z]+/g) ?? []);
  const hits = (list: string[][]) => list.filter((f) => f.some((w) => words.has(w))).length;
  const bull = hits(BULLISH);
  const bear = hits(BEARISH);
  if (bull > bear) return "Bullish";
  if (bear > bull) return "Bearish";
  return "Neutral";
}
