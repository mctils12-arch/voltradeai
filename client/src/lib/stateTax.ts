// State income tax rates the tax estimator fills in (2026-12-28: the list was
// from 2025 while the page said 2026). Source: Tax Foundation, "2026 State
// Income Tax Rates and Brackets", top marginal rate, single filer. The
// estimator applies the rate to gains, so a state that does not tax gains as
// income (Missouri, Washington) is 0 here and says why.
export interface StateRate { code: string; name: string; rate: number }

export const STATE_RATES_AS_OF = "January 1, 2026";

export const STATES: readonly StateRate[] = [
  { code: "AL", name: "Alabama", rate: 5 }, { code: "AK", name: "Alaska", rate: 0 },
  { code: "AZ", name: "Arizona", rate: 2.5 }, { code: "AR", name: "Arkansas", rate: 3.9 },
  { code: "CA", name: "California", rate: 13.3 }, { code: "CO", name: "Colorado", rate: 4.4 },
  { code: "CT", name: "Connecticut", rate: 6.99 }, { code: "DE", name: "Delaware", rate: 6.6 },
  { code: "DC", name: "District of Columbia", rate: 10.75 }, { code: "FL", name: "Florida", rate: 0 },
  { code: "GA", name: "Georgia", rate: 5.19 }, { code: "HI", name: "Hawaii", rate: 11 },
  { code: "ID", name: "Idaho", rate: 5.3 }, { code: "IL", name: "Illinois", rate: 4.95 },
  { code: "IN", name: "Indiana", rate: 2.95 }, { code: "IA", name: "Iowa", rate: 3.8 },
  { code: "KS", name: "Kansas", rate: 5.58 }, { code: "KY", name: "Kentucky", rate: 3.5 },
  { code: "LA", name: "Louisiana", rate: 3 }, { code: "ME", name: "Maine", rate: 7.15 },
  { code: "MD", name: "Maryland", rate: 6.5 }, { code: "MA", name: "Massachusetts", rate: 9 },
  { code: "MI", name: "Michigan", rate: 4.25 }, { code: "MN", name: "Minnesota", rate: 9.85 },
  { code: "MS", name: "Mississippi", rate: 4 }, { code: "MO", name: "Missouri", rate: 0 },
  { code: "MT", name: "Montana", rate: 5.65 }, { code: "NE", name: "Nebraska", rate: 4.55 },
  { code: "NV", name: "Nevada", rate: 0 }, { code: "NH", name: "New Hampshire", rate: 0 },
  { code: "NJ", name: "New Jersey", rate: 10.75 }, { code: "NM", name: "New Mexico", rate: 5.9 },
  { code: "NY", name: "New York", rate: 10.9 }, { code: "NC", name: "North Carolina", rate: 3.99 },
  { code: "ND", name: "North Dakota", rate: 2.5 }, { code: "OH", name: "Ohio", rate: 2.75 },
  { code: "OK", name: "Oklahoma", rate: 4.5 }, { code: "OR", name: "Oregon", rate: 9.9 },
  { code: "PA", name: "Pennsylvania", rate: 3.07 }, { code: "RI", name: "Rhode Island", rate: 5.99 },
  { code: "SC", name: "South Carolina", rate: 6 }, { code: "SD", name: "South Dakota", rate: 0 },
  { code: "TN", name: "Tennessee", rate: 0 }, { code: "TX", name: "Texas", rate: 0 },
  { code: "UT", name: "Utah", rate: 4.5 }, { code: "VT", name: "Vermont", rate: 8.75 },
  { code: "VA", name: "Virginia", rate: 5.75 }, { code: "WA", name: "Washington", rate: 0 },
  { code: "WV", name: "West Virginia", rate: 4.82 }, { code: "WI", name: "Wisconsin", rate: 7.65 },
  { code: "WY", name: "Wyoming", rate: 0 },
];

const NOTES: Record<string, string> = {
  WA: "Washington taxes only large long-term gains: 7%, or 9% above $1 million a year. This estimate leaves that tax out.",
  MO: "Missouri does not tax capital gains, so the rate is 0.",
  MA: "Massachusetts reaches 9% only on income above about $1.08 million. Below that, the usual rate is 5%.",
  MD: "Maryland adds 2% on capital gains for income above $350,000. This estimate leaves that out.",
  MN: "Minnesota adds 1% on investment income above $1 million. This estimate leaves that out.",
  SC: "South Carolina's 6% was set for the first half of 2026.",
};

export const stateNote = (code: string): string | null => NOTES[code] ?? null;

/** The word beside a state in the list. "No tax" is said only where none is due on gains. */
export function stateListWord(s: StateRate): string {
  if (s.code === "WA") return "large gains only";
  if (s.code === "MO") return "no tax on gains";
  return s.rate === 0 ? "no tax" : `${s.rate}%`;
}
