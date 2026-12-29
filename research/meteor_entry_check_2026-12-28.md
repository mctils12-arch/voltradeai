# Meteor entry angles: gate-1 data check (2026-12-28, nightly [PRODUCT] run)

Open question mb1 (open_questions.md, 2026-12-21). Before the map draws any
meteor's way in, check that the entry angles derived from NASA/JPL CNEOS's
published pre-entry velocity vectors look physical.

**Source.** `https://ssd-api.jpl.nasa.gov/fireball.api?vel-comp=true&req-loc=true`,
read 2026-12-28 19:25 ET: 888 located events, 363 with a velocity vector.

**Rule.** Entry angle below the horizon = asin(-v_up / |v|), with v_up the
vector's component along the local vertical at the event point (sphere).
Positive = descending. Same frame as the ground heading the layer already
derives (server/meteors.ts `groundHeading`, `entryAngle`).

**Expectation, stated before looking.** Meteoroids arriving from random
directions give a sin(2θ) spread of entry angles: few grazing, few vertical,
median 45°. A pile-up at 0° or 90°, or a large share of negative angles, would
mean a frame or sign error in our math, and nothing would be drawn.

**Result.**

| entry angle | events | share | random arrival directions |
|---|---|---|---|
| below 0° (vector points up) | 5 | 1.4% | 0% |
| 0-15° | 34 | 9.4% | 6.7% |
| 15-30° | 59 | 16.3% | 18.3% |
| 30-45° | 98 | 27.0% | 25.0% |
| 45-60° | 86 | 23.7% | 25.0% |
| 60-75° | 56 | 15.4% | 18.3% |
| 75-90° | 25 | 6.9% | 6.7% |

Median 43.2°. The shape matches the expectation, so the frame is right: PASS.

**Self-contradicting vectors.** For most events the vector's own speed agrees
with the published speed (median difference 0.03 km/s), but not for all. A
vector is refused (no path drawn, counted on the layer row, explained on the
card) when it points upward or level, or when its speed differs from the
published speed by more than 1 km/s. On this read 12 of 363 are refused
(3.3%). The 5 upward: 2022-12-13, 2020-07-20, 2020-05-09, 2019-05-26,
2018-04-30. The 7 speed mismatches over 1 km/s: 2026-10-04 (15.24 vs 13.8),
2026-08-14 (22.9 vs 12.2), 2023-06-21 (18.06 vs 16.5), 2018-12-18 Bering Sea
(31.97 vs 13.6), 2014-08-23 (17.61 vs 16.2), 2014-06-28 (16.32 vs 12.4),
2009-10-08 (22.09 vs 19.2). The 1 km/s line is a judgment call, written in
code (`ENTRY_SPEED_TOL_KMS`) and in the card's words. Three more events fall
between 0.5 and 1 km/s; they are drawn.

**Revisions happen.** The 2025-08-19 vector in server/meteors.test.ts (probed
2026-08-13) gives -80.9°, pointing up. NASA's current row for the same event
is (14.7, -13.0, 0.1), which is consistent. The store's merge lets a newer
poll replace the old row, and the poll now asks for the whole catalogue (no
`limit=500`), so a revision reaches every archived event.

**What is drawn.** For a placed burst with a consistent vector: a dashed
ribbon from the burst back along the reversed direction of travel, a straight
Earth-fixed line, up to 100 km. Dashed because it is approximate: the
direction is NASA's, the straight line through the burst is ours.
