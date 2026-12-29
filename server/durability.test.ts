// Durability ratchet (audit 2026-07-05): every server module that WRITES to
// the filesystem must be classified here. The Railway volume mounts at
// /data; anything written elsewhere in the container is wiped on every
// redeploy — the volume-attach analysis showed ~5 days of position archive
// lost that way. A NEW module with fs writes that is not classified below
// fails this test: the author must either route paths through
// archiveBaseDir()/the /data convention (DURABLE) or add it to
// TMP_BY_DESIGN with a justification.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const SERVER = path.dirname(fileURLToPath(import.meta.url));

// Modules whose writes are all transient by design (justification required).
const TMP_BY_DESIGN: Record<string, string> = {
  "routes.ts": "CBOE universe cache at /tmp (regenerable); all archive writes route through archiveBaseDir()/DATA_DIR",
  "bot.ts": "/tmp scratch JSON handed to spawned python and removed immediately (IPC); state writes use /data/voltrade with /tmp local fallback",
  "glmLightning.ts": "satellite lightning granules downloaded into a fresh os.tmpdir() folder, handed to the python decoder and removed in the same poll (finally rmSync); the decoded flashes live in memory with a short window and refill from NOAA's bucket",
  "aeroCharts.ts": "FAA chart tile read-through cache: byte-capped LRU under os.tmpdir(), wiped at boot and refilled from the FAA service on demand (regenerable); deliberately NOT the nearly-full /data volume — the durable tier is R2 when configured",
  "pageRelease.ts": "the files of a newer page, under os.tmpdir(), wiped at boot and taken again from the page server at the first look (regenerable; each is checked against its hash). Without them the server shows the page it was built with",
};

// Modules that choose NO path of their own: they write only beside a file
// the caller names, so where the bytes land is the caller's classification.
// A module listed here may not name a directory (checked below).
const PATH_FROM_CALLER: Record<string, string> = {
  "gzipDayFile.ts": "compresses the day file it is handed to `<that file>.gz` (via `<that file>.gz.tmp`); every caller is an archive module classified above",
  "dtccCapMarks.ts": "appends `_cap_marks.jsonl` in the stream directory it is handed; its one caller is dtccSwaps.ts, which passes its own archiveBaseDir()-rooted directory (durable)",
};

// Known strays, wishlisted for the human. MUST shrink, never grow. EMPTY since
// 2026-12-06: the one entry, billing.ts (its own SQLite file at process.cwd()),
// was fixed under the owner's Workstream F authorization.
const WISHLISTED_STRAYS = new Set<string>([]);

const WRITE_RE = /fs\.(writeFileSync|appendFileSync|createWriteStream|mkdirSync)\s*\(|new Database\s*\(/;
const DURABLE_MARKERS = [
  "archiveBaseDir(",              // datacore streams
  '"/data',                       // explicit volume path
  "'/data",
  "DATA_DIR",                     // env-integrated /data/voltrade convention
];

test("every fs-writing server module is classified durable, tmp-by-design, or wishlisted", () => {
  const unclassified: string[] = [];
  for (const f of fs.readdirSync(SERVER)) {
    if (!f.endsWith(".ts") || f.endsWith(".test.ts")) continue;
    if (f === "vite.ts") continue; // build tooling, not runtime persistence
    const src = fs.readFileSync(path.join(SERVER, f), "utf8");
    if (!WRITE_RE.test(src)) continue;
    if (TMP_BY_DESIGN[f]) continue;
    if (WISHLISTED_STRAYS.has(f)) continue;
    if (PATH_FROM_CALLER[f]) {
      assert.ok(!/tmpdir\(|process\.cwd\(|["'`]\/(tmp|data|app|var)\b/.test(src),
        `${f} is classified as writing only where its caller says, but names a directory itself`);
      continue;
    }
    const durable = DURABLE_MARKERS.some((m) => src.includes(m));
    if (!durable) unclassified.push(f);
  }
  assert.deepEqual(unclassified, [],
    `modules write to disk without a durable-path marker and without a stated ` +
    `classification — route paths through archiveBaseDir()/the /data convention ` +
    `or classify in durability.test.ts with justification: ${unclassified.join(", ")}`);
});

test("archiveBaseDir resolves under /data when the volume exists (the mount contract)", async () => {
  const { archiveBaseDir } = await import("./datacoreArchive");
  // the contract is about the PRODUCTION resolution: the test gate gives every test process its own DATA_DIR
  // (scripts/testDataDir.mjs), so read the resolution with that variable out of the way, then put it back
  const saved = process.env.DATA_DIR;
  delete process.env.DATA_DIR;
  let base: string;
  try { base = archiveBaseDir(); } finally { if (saved !== undefined) process.env.DATA_DIR = saved; }
  if (fs.existsSync("/data")) {
    assert.ok(base.startsWith("/data/"), `volume present but archive base is ${base}`);
  } else {
    assert.ok(base.startsWith("/tmp") || process.env.DATA_DIR,
      `no volume: expected /tmp fallback or DATA_DIR override, got ${base}`);
  }
});

test("the wishlisted-stray set never grows silently", () => {
  // Until 2026-12-06 this test PINNED A DEFECT: it required billing.ts to be
  // the one accepted stray and to contain the line
  //   path.resolve(process.cwd(), "voltradeai.db")
  // so that fixing it would be noticed and the ratchet tightened, as its own
  // message asked. billing.ts now uses auth.ts's connection (the volume
  // database), so the set is empty and stays empty.
  assert.deepEqual(Array.from(WISHLISTED_STRAYS), []);
  const src = fs.readFileSync(path.join(SERVER, "billing.ts"), "utf8");
  assert.ok(!WRITE_RE.test(src),
    "billing.ts opens a database or writes a file of its own again: it must use the connection auth.ts exports");
  assert.ok(!src.includes("process.cwd()"), "billing.ts resolves a path from the working directory (wiped on every deploy)");
  assert.match(src, /import \{[^}]*\bdb\b[^}]*\} from "\.\/auth"/, "billing.ts must read and write auth's database");
  // and the database it shares is the durable one
  const auth = fs.readFileSync(path.join(SERVER, "auth.ts"), "utf8");
  assert.ok(auth.includes('fs.existsSync("/data") ? "/data" : process.cwd()') && auth.includes("export const db = new Database(DB_PATH)"),
    "auth.ts no longer opens its database on the /data volume: billing shares that connection");
});
