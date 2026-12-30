# Oil tank levels at Cushing from free satellite pictures (2026-12-29)

Owner, 2026-12-29: "just work on it. Otherwise, get rid of it." / "It's got to be like actual data on that."
Question: can how full each tank is be measured from free data well enough to show it, with its error? If not, the row goes.

## Rules, written before scoring

- A. Roof height against the USGS 3DEP laser survey of 2022-12-31, from the picture of the day before, on the half of the tanks never used for tuning (split by a checksum of the tank's id): r at least 0.85, median error at most 1.5 m, bias within 1 m.
- B. The hub's total against EIA's weekly Cushing stocks from 2023 on, once, after everything was fixed on 2017 to 2022: r at least 0.8, mean error at most 4.0 million barrels, slope 0.7 to 1.3; changes over 28 to 42 days r at least 0.5 and the right way at least 65% of the time.
- Both pass: a real layer. Either fails: the row and its empty group go.

Rule A first allowed pictures within 21 days. It was narrowed to the one picture of 2022-12-30 before the held-out half was scored, because tanks move by metres within days.

## Why the earlier readers failed

They were scored on July 2024 to July 2026, when EIA's figure barely moved. They took every tank to be 14.6 m high (true: 9 to 22 m), read about 70 closed-roof tanks as if open, and were judged only on the change from week to week, which is smaller than the error of a single picture.

## The method

`cushing_tanks.py`. Width, wall height and place of 340 tanks from the laser survey. For each picture: the picture's own position from the tanks and the ground's texture; then every open-roof tank is drawn for each roof height with the sun where it stood and the camera's blur, and the best fit is the reading. The total is the oil under the readable roofs, the median of the last three pictures within 16 days, on a straight line fitted to EIA through 2022-12-30 (1.550 + 1.369 x). The line covers closed roofs and tanks outside the list.

## Results

| | rule | result |
|---|---|---|
| A, held-out tanks, n 117 | r 0.85, 1.5 m, 1 m | r 0.905, median error 0.82 m, bias 0.88 m: pass |
| B, 2023 to October 2026, research run, n 130 | r 0.8, 4.0 million barrels | r 0.892, mean error 1.95, slope 1.07; 28 to 42 day changes r 0.83, right way 85% (n 34): pass |
| B again, the code that ships, n 129 | same | r 0.926, mean error 2.10, median 1.69, 1 in 10 more than 4.1 off |

By year, the shipped code: 2023 r 0.97 and 2.3 off; 2024 0.98 and 1.7; 2025 0.67 and 2.7 (EIA moved only within a few million barrels); 2026 0.89 and 1.7. EIA ran from 19 to 43 over the test.

One tank's level, the shipped code, held-out tanks of 20 m radius and more, n 105: half within 4.9 points, 82% within 10, 10% more than 20 off, on average 5 points low. Tanks of 12 to 20 m: median 11 points off, so they count in the total and are shown without a number.

## What was changed after the test, and what it did

- Pictures of late January and February 2022 carry an offset of 1,000 in their values that the archive had not taken off. The shipped code takes it off. These are tuning pictures, so the line was fitted again on the same years by the same rule. With the older line the error over 2023 to 2026 would have been 1.87; the rule's own fit gives 2.10 and is the one that ships.
- A picture with dust or haze over everything (median blue above 1,200) is skipped. This rule was added after the test, because of the dust storm of 2025-03-14. With it the test's r goes from 0.892 to 0.893.

## Limits

- One laser survey, in winter. In summer the sun is high and the shadow short; single tanks are probably less exact then. The total's error in summer pictures is in the figures above.
- A tank rebuilt or added since December 2022 is not known to it.
- Nothing here tests whether the reading leads EIA's figure or any price. That is ladder gate 2 and has not been run. It is shown as a dated reading, not a signal.

## Sources

Copernicus Sentinel-2 L2A (AWS open data, no key), USGS 3DEP Oklahoma lidar 2022 (public domain), EIA weekly Cushing stocks (public domain), OpenStreetMap tank outlines (ODbL). The newest three EIA weeks in the shipped file (Nov 13, Dec 11, Dec 18, 2026) are from a news report quoting EIA; the job's first run replaces them with EIA's own file.
