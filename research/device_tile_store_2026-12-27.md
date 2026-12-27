# Keeping map files on the visitor's device (2026-12-27)

Question: make tiles and data load faster on phone and computer, and cost less to run.

## What production showed (read-only: Railway metrics and HTTP logs, /api/health; 2026-12-27)

- Cost: about 77% of this service's bill is memory, 17% processor, 5% data sent, 1% disk. Visitors
  downloaded 0.52 GB in seven days, a few cents. **Tile delivery is a speed problem, not a cost problem.**
- 5,254 partial map reads and 2,022 "not modified" round trips from one phone in seven days.
- Repo map files were sent `max-age=0` with a tag made from the file's date. A release re-dates every
  file, so every visitor downloaded unchanged files again after each release.
- The pmtiles library sets `cache: "no-store"` on Chrome for Windows (a Chrome bug it works around), so a
  Windows computer kept no vector tile at all.
- AWS terrain tiles carry a tag and no Cache-Control, so each is asked about again on every visit.
- Text files (the 2.8 MB main script, 1 to 5 MB layer files) were compressed again for every request.

## Options compared

| Option | What it gives | Cost | Decision |
|---|---|---|---|
| Versioned addresses, kept a year | no repeat requests or downloads for our own files, all browsers but Chrome on Windows | none | built |
| Compress once at build | smaller scripts, no per-request compression | ~15 s of build | built |
| Store on the device (service worker) | also covers Windows and terrain/Moon tiles from other hosts | up to a tenth of the browser's allowance, 512 MB at most | built, off until watched on real devices |
| Installable web app | icon and full screen; the same store underneath | none | built (manifest and icons) |
| Railway's CDN | nearer copies for first visits | included in the plan; a service setting | owner's decision |
| Bucket on our own domain | bucket tiles skip our server (about 55 ms to 10 to 20 ms a read) | none at this traffic; a DNS and bucket setting | owner's decision (wishlist) |
| Native app | nothing for speed beyond the store above | app-store accounts, a second code base | not now |

## Measured (scripts/map_delivery_bench.ts, 254 files a session, exact counts)

| | First visit | Next day | After a release |
|---|---|---|---|
| Phone, before | 254 requests, 23.1 MB | 251 requests, 0 MB | 251 requests, 14.3 MB |
| Phone, after | 254 requests, 22.1 MB | 80 requests, 0 MB | 80 requests, 0 MB |
| Phone, with saved maps on | 254 requests, 22.1 MB | 0 | 0 |
| Windows Chrome, before | 254 requests, 23.1 MB | 251 requests, 4.1 MB | 251 requests, 14.3 MB |
| Windows Chrome, after | 254 requests, 22.1 MB | 244 requests, 4.1 MB | 244 requests, 4.1 MB |
| Windows Chrome, with saved maps on | 254 requests, 22.1 MB | 0 | 0 |

Requests are what a phone feels: each waits one round trip even when nothing has changed.
The script models the browser's cache by the standard's rules; it does not time a real network.

## What is kept on the device, and what never is

`client/src/lib/deviceStore/rules.ts`. Kept: our versioned map files, content-named archives, 3D city
pieces, AWS terrain tiles, NASA Trek tiles of the Moon and planets. Never: anything under /api/, pages,
scripts, and the Esri satellite picture (its terms for stored copies are not cleared).
A new tile host needs one line there and one test.

## Not verified

Whether the bucket's live tag equals the manifest's for every archive (this machine cannot reach the
bucket). Where it differs, that archive keeps the old one-hour rule; nothing breaks.

No browser was available on the build machine, so the worker was run in Node against a real HTTP server
(`client/src/sw.test.ts`), not in Chrome or Safari, and the settings row has no screenshot. That is why
"Saved maps" starts off. To finish: turn it on in Map settings on a phone and on a Windows computer, view
3D terrain and two layers, reload, and see them open with no requests; then set
`DEVICE_STORE_DEFAULT_ON = true`. At that point scripts/visual_check.mjs contexts need
`serviceWorkers: "block"`, or the worker answers before the page mocks do.
