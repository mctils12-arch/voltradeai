// What the tracked-planes box says when a change did not go through (2026-12-28 audit: a failed "remove" said nothing at
// all, and the plane was simply back after half a minute).
export interface TrackedProblem { text: string; /** the way out is to sign in */ signIn: boolean }

export function trackedProblem(what: "add" | "remove" | "read", reg: string | null, status: number | null, said?: unknown): TrackedProblem {
  const kept = what === "remove" ? `${reg} is still tracked.` : what === "add" ? `${reg} was not added.` : "";
  if (status === 401 || status === 403) return { text: `You are not signed in as the owner. ${kept}`.trim(), signIn: true };
  if (what === "read") return { text: "The list of tracked planes could not be read. Trying again in half a minute.", signIn: false };
  const why = status === null ? "No connection to the site." : typeof said === "string" && said ? `${said[0].toUpperCase()}${said.slice(1)}.` : "The site could not do it.";
  return { text: `${why} ${kept}`, signIn: false };
}
