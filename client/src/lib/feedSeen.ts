// feedSeen.ts - tells our server what the page got from a source that refuses the
// server itself (CelesTrak), so the data health list can judge that layer too.
// Sent only after the page has asked that source anyway (space junk: at most every
// 12 h), so the source gets no extra request. A feed's name, a date and yes or no;
// nothing about the visitor. (server/feedChecks.ts noteFromPage)

/** what to send: the newest record's time, or that nothing usable came */
export function feedSeenBody(id: string, records: ReadonlyArray<{ epoch: string | null }> | null): { id: string; ok: boolean; newest?: string } {
  let newest = 0;
  for (const r of records ?? []) {
    // CelesTrak's epochs are UTC and carry no zone
    const t = r.epoch ? Date.parse(/Z|[+-]\d\d:\d\d$/.test(r.epoch) ? r.epoch : `${r.epoch}Z`) : NaN;
    if (t > newest) newest = t;
  }
  return newest ? { id, ok: true, newest: new Date(newest).toISOString() } : { id, ok: false };
}

export function tellFeedSeen(id: string, records: ReadonlyArray<{ epoch: string | null }> | null, fetchFn: typeof fetch = fetch): void {
  fetchFn("/api/data/feed-seen", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(feedSeenBody(id, records)), keepalive: true })
    .catch(() => { /* the layer works without it; the next read tells again */ });
}
