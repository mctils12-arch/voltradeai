// The FDA page's advisory committee meetings, split the way a reader needs
// them: what is still to come first (soonest first), then notices whose text
// gave no date we could read, then the meetings already held (newest first).
// Before 2026-12-27 one list ran oldest first, so "what is coming" opened
// with meetings held months ago.
export interface MeetingLike {
  t: string;
  date: string | null;
  pub: string | null;
}

/** Today's date (YYYY-MM-DD) in Washington, where the FDA schedules its meetings. */
export function fdaToday(nowMs: number): string {
  return new Intl.DateTimeFormat("en-CA", { timeZone: "America/New_York", year: "numeric", month: "2-digit", day: "2-digit" }).format(new Date(nowMs));
}

/** A meeting dated today still counts as upcoming. */
export function splitMeetings<E extends MeetingLike>(events: readonly E[], today: string): { upcoming: E[]; undated: E[]; past: E[] } {
  const meetings = events.filter((e) => e.t === "adcom");
  const dated = meetings.filter((e): e is E & { date: string } => !!e.date);
  return {
    upcoming: dated.filter((e) => e.date >= today).sort((a, b) => a.date.localeCompare(b.date)),
    undated: meetings.filter((e) => !e.date).sort((a, b) => (b.pub || "").localeCompare(a.pub || "")),
    past: dated.filter((e) => e.date < today).sort((a, b) => b.date.localeCompare(a.date)),
  };
}
