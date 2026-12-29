# The map's speed test

One test for every map change, before and after. It runs in a real Chrome with a real graphics chip, on the live page, and changes nothing that is saved there.

1. `bash scripts/speed-test/build-own.sh <checkout> <folder outside the repo>` makes one file of a branch's page.
2. Open `https://voltradeai.com/robots.txt` in a tab of its own, in front. Eval `speed-test.js`. `await VT.pc()` must say about 60 frames a second.
3. Before: `await VT.open('many')`, then `VT.all()` without waiting, then `await VT.say()` until it says ready. After: the same with `{ build: { js, css } }` in a fresh tab.
4. `VT.watch()`, do something, `VT.slow()`: which parts the slowest frames were made of.

Views: `normal`, `follow`, `airport`, `city`, `many` (43 layers), `every` (every layer).

## A new layer

Every layer adds to every frame, and there are 300. So a new one has a limit, on top of 43 others over Charlotte, on the owner's PC:

- at most **2 ms** more work a frame while the map moves
- no stop over **100 ms** when it is switched on

To measure it: `VT.open('many')`, `VT.base()`, then a fresh `robots.txt`, `VT.open('many', { extra: ['its_id'] })` and `await VT.layer('its_id')`. Put `frame_ms`, `stop_ms`, `on` (the date) and `version` into `scripts/speed-test/layer_times.json` under `layers`.

A layer may go live before it is measured: `"its_id": { "waits": "#1234" }`. At most ten may wait at a time. One that is over the limit is made lighter, or says why it is worth it: `"over": "a sentence"`. When a layer from before the limit is changed, measure it and move it from `before_the_limit` to `layers`; that list only gets shorter.
