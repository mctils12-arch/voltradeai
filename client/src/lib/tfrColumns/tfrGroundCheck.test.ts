// The DATA gate script for the ground under above-ground restriction limits
// (scripts/tfr_ground_check.ts, open_questions tc1): its truth matching and
// its pass rule, pinned so a re-run means the same thing.
import { test } from "node:test";
import assert from "node:assert/strict";
import { nearestField, summarize, NEAR_KM, PASS_M, type Airport, type Row } from "../../../../scripts/tfr_ground_check.ts";

const ap = (id: string, la: number, lo: number, el: number | null, ty = "M"): Airport => ({ id, n: id, la, lo, el, ty });

test("truth: the nearest field within 5 NM with a published elevation; heliports and unpublished fields never", () => {
  const list = [ap("HELI", 45.75, -111.15, 1500, "H"), ap("NOEL", 45.751, -111.15, null), ap("FAR", 45.75, -111.0, 1300), ap("NEAR", 45.76, -111.15, 1363)];
  const f = nearestField(list, -111.15, 45.75)!;
  assert.equal(f.id, "NEAR", "the heliport (a roof) and the unpublished field are skipped");
  assert.ok(f.km < 1.2);
  assert.equal(nearestField([ap("FAR", 45.75, -111.0, 1300)], -111.15, 45.75), null, "11.7 km is beyond 5 NM");
  assert.ok(Math.abs(NEAR_KM - 9.26) < 1e-9);
});

test("pass rule: >= 80% of compared areas within 50 m; areas with no field are not counted either way", () => {
  const row = (diffM: number | null): Row => ({ notice: "n", place: "p", area: "a", lon: 0, lat: 0, demM: 0, field: diffM == null ? null : "f", fieldKm: 1, fieldM: 0, diffM });
  assert.equal(PASS_M, 50);
  const s = summarize([row(-5), row(7), row(33), row(1), row(264), row(null)]);
  assert.deepEqual([s.areas, s.compared, s.within, s.share, s.medianAbsM, s.pass], [6, 5, 4, 0.8, 7, true]);
  assert.equal(summarize([row(60), row(1)]).pass, false);
  assert.equal(summarize([row(null)]).pass, null, "nothing compared is no verdict, not a pass");
  assert.equal(summarize([row(10), row(20)]).medianAbsM, 15);
});
