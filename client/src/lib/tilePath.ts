// Where a baked tile archive is served from. ONE rule for the whole client.
//
// Power-grid archives live in the R2 bucket and stream through the same-origin
// proxy (server/routes.ts /tiles-r2/): the 2026-07-31 migration took ~830 MB of
// them off the repo and the Docker image. The place-names archive followed on
// 2026-12-08 (61 MB; the bucket already held a byte-identical copy). What is
// still committed under client/public/tiles and served from /tiles/: seafloor
// and pipelines.
//
// WHY THIS IS A MODULE (2026-12-08): the rule lived as a private helper in
// datamap.tsx, and the three HIFLD grid layers never used it. Their sources
// kept the literal `/tiles/power_hifld*.pmtiles` after the migration removed
// those files from the repo, so for four months the app server answered each
// range request with the site's index.html (a missing static file falls
// through to the page) and the three layers drew nothing, with no error. The
// files were in the bucket the whole time. Every archive URL now goes through
// this function, and tilePath.test.ts fails the build on a literal that does
// not.
/** archives that are in the bucket and no longer in the repo, besides every `power*` one */
export const BUCKET_ONLY_TILES: ReadonlySet<string> = new Set(["places.pmtiles"]);

export function tilePath(file: string): string {
  return file.startsWith("power") || BUCKET_ONLY_TILES.has(file) ? `/tiles-r2/${file}` : `/tiles/${file}`;
}

/** true when `file` is served from the R2 bucket, not from the repo's static folder */
export function isBucketTile(file: string): boolean {
  return tilePath(file).startsWith("/tiles-r2/");
}
