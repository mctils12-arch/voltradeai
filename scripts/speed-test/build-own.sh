#!/usr/bin/env bash
# Makes one file of a branch's page for the speed test. Usage: build-own.sh <checkout of the branch> <out folder outside the repo>
set -euo pipefail
repo=$(cd "$1" && pwd); mkdir -p "$2"; out=$(cd "$2" && pwd)
cat > "$repo/vite.one.tmp.ts" <<EOF
import base from "./vite.config.ts";
const c: any = { ...(base as any) };
c.publicDir = false;
c.build = { outDir: "$out/page", emptyOutDir: true, cssCodeSplit: false, assetsInlineLimit: 0, copyPublicDir: false, rollupOptions: { output: { inlineDynamicImports: true } } };
export default c;
EOF
trap 'rm -f "$repo/vite.one.tmp.ts"' EXIT
(cd "$repo" && npx vite build --config vite.one.tmp.ts >/dev/null 2>&1)
gzip -9c "$out"/page/assets/index-*.js > "$out/app.js.gz"
gzip -9c "$out"/page/assets/style-*.css > "$out/app.css.gz"
ls -l "$out"/app.*.gz
