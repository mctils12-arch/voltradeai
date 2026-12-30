// probeCards: the card of a probe whose story we have (probes.ts): what it is, what it found, where it went and when, and
// the pages all that was read on. A mission that ended says so first; a place nobody measures any more says it is worked out.
import type { CardRow } from "../liveCard";
import { STATE_WORDS, craftFactsOf, type CraftState } from "./craftFacts";
import { ageWords, farWords, signalTime } from "./deepSpace";
import type { SpaceCard } from "./spaceCards";
import type { ProbeFacts, ProbeHome, ProbePath, legAt } from "./probes";
import type { CraftTrack } from "@shared/deepSpace";

const HOME: Record<ProbeHome, string> = { sun: "the Sun", mercury: "Mercury", jupiter: "Jupiter", saturn: "Saturn" };
const day = (iso: string | number): string => new Date(typeof iso === "number" ? iso : `${iso.slice(0, 10)}T12:00:00Z`).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });

export interface ProbeNow {
  leg: ReturnType<typeof legAt>; path: ProbePath | null; server: CraftTrack | null;
  fromEarthM: number; fromHomeM: number; timeMs: number; nowMs?: number;
}
export function probeCard(id: string, facts: ProbeFacts, n: ProbeNow): SpaceCard | null {
  const w = facts.probes[id], f = craftFactsOf(id);
  if (!w || !(f || w.name)) return null;
  const now = n.nowMs ?? Date.now(), real = Math.abs(n.timeMs - now) < 120_000, ended = !!w.end && n.timeMs >= Date.parse(`${w.end[0]}T00:00:00Z`);
  const state: CraftState = w.end ? "ended" : f!.state, km = n.fromEarthM / 1000, there = !!n.leg;
  const quiet = !w.end && (state === "silent" || state === "retired");
  const where = w.end ? (ended ? `Ended ${day(w.end[0])}` : `Until ${day(w.end[0])}`) : f!.where ?? (n.leg && n.leg.home !== "sun" ? `Around ${HOME[n.leg.home]}` : "On its own way round the Sun");
  const place = !there ? `Nobody has published its place for ${real ? "today" : "the time you have set"}, so it is not drawn.`
    : ended ? w.end![1]
    : quiet ? "Nobody hears from it any more. Its place is worked out by NASA from the last path it was measured on."
    : `Its place is NASA's own, worked out from its path for ${real ? "this moment" : "the time you have set"}.`;
  const rows: CardRow[] = [
    { label: "Run by", value: w.who ?? f!.who },
    { label: "Left Earth", value: day(w.launched ?? f!.launched) },
    ...w.visits.map(([d, what]) => ({ label: what.replace(/, .*$/, ""), value: Date.parse(d) > now && what.includes(", ") ? what.split(", ")[1] : day(d) })),
    ...(w.end ? [{ label: "Ended", value: day(w.end[0]) }] : f!.since ? [{ label: "Since then", value: f!.since }] : []),
  ];
  return {
    title: w.name ?? f!.name,
    subtitle: where,
    stats: [...(there ? [{ label: "From Earth", value: farWords(km) }, ...(ended || quiet ? [] : [{ label: "Signal takes", value: signalTime(km) }])] : []), { label: "State", value: STATE_WORDS[state] }],
    peek: ended ? `Ended ${day(w.end![0])}` : there ? `${farWords(km)} from Earth${quiet ? "" : ` · signal ${signalTime(km)}`}` : STATE_WORDS[state],
    facts: rows,
    body: `${w.what ?? f!.what}\n\nWhat it found: ${w.found}\n\n${place} The view may squeeze the distances to fit; these figures never are.`,
    technical: [
      ...(there && n.leg!.home !== "sun" ? [{ label: `From the middle of ${HOME[n.leg!.home]}`, value: farWords(n.fromHomeM / 1000) }] : there ? [{ label: "From the Sun", value: farWords(n.fromHomeM / 1000) }] : []),
      { label: "Positions", value: "NASA/JPL Horizons" },
      ...(n.server && n.leg?.kind === "server" ? [{ label: "Fetched", value: `${day(n.server.gotAt)}, ${ageWords(now - n.server.gotAt)}` }] : []),
      ...(n.path ? [{ label: "Its path fetched", value: day(n.path.asked) }] : []),
      { label: "Facts last checked", value: day(facts.checked) },
      { label: "3D shape", value: "From NASA's own models, or drawn by us from published figures" },
    ],
    links: w.src.map((k) => ({ label: `${facts.sources[k][1]}: ${facts.sources[k][0]}`, href: facts.sources[k][2] })),
  };
}
