# Can the Cushing tank readings be more accurate? (2026-12-30)

Owner, 2026-12-30: "how many site are we tracking and can we get the accuracy higher". Follows `cushing_tank_levels_2026-12-29.md`.

## Rule, written before scoring

Every choice is made on EIA through 2022-12-30 (each year left out in turn) and on the laser survey's tanks of half A. Then one look at half B and at EIA from 2023 on. Both had been scored once in aggregate for the first version; no choice rests on them. A change to the tanks is adopted if half B's median error and its share over 20 points off both improve.

## Adopted

**1. A steady offset.** On half A our roof heights are 0.66 m too low at every level (0 to 3 m: 0.65, 3 to 6 m: 0.76, 6 to 10 m: 0.63, above: 0.65). Floating roofs also stand on legs: the survey's lowest is about 1.6 m above the ground, while the first version read many below 1.4 m. So 0.66 m is added and no roof is read below 1.4 m.

| Held-out half B, 20 m radius and more, n 105 | first version | with the offset |
|---|---|---|
| typical error (median) | 4.9 points | 2.2 points |
| within 10 points | 82% | 87% |
| more than 20 off | 10% | 9% |
| average lean | 4.6 low | 0.3 low |

The offset comes from one survey day with the sun 29 degrees high. Letting it vary with the sun's height, from the usual low roofs of each season, made the total worse (tuning-years error 2.9 to 3.8 million barrels), so it is one number. No summer survey exists to check it.

Most of what is left is probably real: the picture is a day older than the survey, and pictures two days apart already differ by more than 20 points on 17% of tanks. Inferred, not proven.

**2. A combined total, shown beside the independent one.** The government's last PUBLISHED count (its Friday plus 5 days) plus 0.38 of the change in our own total since that week; 0.38 fitted through 2022.

| 2023 to October 2026, million barrels, n 129 | mean error | median | 1 in 10 worse than |
|---|---|---|---|
| pictures alone, no count after 2022 used | 2.0 | 1.6 | 4.0 |
| the last published count, left as it is | 1.0 | 0.7 | 2.0 |
| combined | 0.8 | 0.6 | 1.8 |

The gain over the count alone is small. The combined total leans on the count, so it is no check on it. It moved the right way from the last count in 81% of the cases where the count moved by more than 0.3 million. No trading claim: ladder gate 2 has not been run.

## Tried and dropped

- **Several days per tank** (a filter that allows for jumps): worse, typical error 4.2 to 6.8 points against 4.5. Tanks really move within days.
- **A finer position for each picture**, from every tank, from the closed roofs, tied to the ground: the methods agree within 0.1 to 0.25 m, and neither the tanks nor the total improved over the shipped position.
- **Each roof's own usual brightness** as a prior: no change.
- **Landsat 8** (15 m band, 52 clear pictures 2017 to 2021): 10 points from Sentinel-2 on the same day, total 4.4 million barrels off against 3.0 for Sentinel-2 in the same years.
- **Sentinel-1 radar** (free RTC archive to early 2021, 200 passes of one track, trained before 2020, tested after): typical error 14 points, 35% over 20; total r 0.93 and 4.4 to 4.9 off. It sees through clouds and comes every 6 days, so it could bridge a cloudy spell: on top of the last count its change cut the 2020 error from 1.6 to about 1.3, with a weight that was looked at on that same year. Not adopted.

## Paid pictures and other sites

List prices read 2026-12-29 and 30, nothing bought: 50 cm optical from $300 a picture (25 km2, which holds every tank we read), 30 cm optical about $812, 50 cm-class radar from $675 a 5 x 5 km scene. What they would do to the error has NOT been measured.

Only Cushing has a public weekly count of its own. Texas has the next best: form T-1 lists month-end barrels by tank number and location, with scans public since 2013 (no filled form has been opened here yet). Best next sites on that ground: Nederland, Corpus Christi with Ingleside, Houston. Free laser surveys of 2016 to 2018 cover all three.
