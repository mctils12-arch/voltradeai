import { test } from "node:test";
import assert from "node:assert/strict";
import { feedSeenBody, tellFeedSeen } from "./feedSeen";

test("the page tells the newest record's time, read as UTC, or that nothing came", () => {
  assert.deepEqual(feedSeenBody("space_junk", [{ epoch: "2026-12-28T10:00:00.123456" }, { epoch: null }, { epoch: "2026-12-29T23:30:00.5" }, { epoch: "junk" }]),
    { id: "space_junk", ok: true, newest: "2026-12-29T23:30:00.500Z" });
  assert.deepEqual(feedSeenBody("space_junk", []), { id: "space_junk", ok: false });
  assert.deepEqual(feedSeenBody("space_junk", null), { id: "space_junk", ok: false });
});

test("telling never throws and carries nothing about the visitor", async () => {
  const sent: Array<[string, string]> = [];
  tellFeedSeen("space_junk", [{ epoch: "2026-12-29T00:00:00" }], (async (u: string, i: RequestInit) => { sent.push([u, String(i.body)]); throw new Error("offline"); }) as never);
  await new Promise((r) => setTimeout(r, 5));
  assert.deepEqual(sent, [["/api/data/feed-seen", '{"id":"space_junk","ok":true,"newest":"2026-12-29T00:00:00.000Z"}']]);
});
