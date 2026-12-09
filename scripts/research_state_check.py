#!/usr/bin/env python3
"""
research_state_check.py — compile the MEMORY PROTOCOL's manual "read
open_questions.md's KNOWN BROKEN section, compute the thrash ratio, check
the AUDITS & DEBT register" step into a script (EDGE DOCTRINE #3: COMPILE
KNOWLEDGE INTO CODE — never reason the same diagnosis twice).

Every scheduled-routine session's own SESSION-START CHECKS narrative
re-derives the same three things by hand, verbatim in shape, from
research/open_questions.md (now ~11,000 lines / ~700KB) and
research/experiments.md (now ~58,000 lines): "walked every numbered KNOWN
BROKEN entry end to end", "loop-health ratio, last 10 tagged entries",
"AUDITS & DEBT register ... nothing overdue". That reasoning has been done
by hand, near-identically, across dozens of sessions (grep either file for
"Loop-health ratio" or "Walked every numbered KNOWN BROKEN entry" to see
the pattern repeat) — exactly EDGE DOCTRINE #3's "the second occurrence
becomes a script" case, and unlike scripts/session_health_check.py (which
checks LIVE production state), nothing before this covered the STATIC
research/ bookkeeping a session currently has to open two huge files and
read by eye to reconstruct.

This is READ-ONLY and LOCAL: it parses research/open_questions.md and
research/experiments.md from disk. No network call, no side effects, no
substitute for READ BEFORE WRITE — anything this script flags as OPEN or
NEEDS-REVIEW is a pointer to go read the source text, not a verdict. The
KNOWN BROKEN classifier in particular is a best-effort heuristic over
organically-evolved prose (~30 items, several different closing phrasings
used over weeks by different sessions) — it is deliberately biased toward
under-classifying (reporting NEEDS-REVIEW rather than guessing CLOSED),
since a false CLOSED risks silently skipping a still-open repair item
while a false NEEDS-REVIEW only costs a future session a few seconds of
re-confirming something that was already fine.

STARVATION SIGNAL (CLAUDE.md HEALTH OF THE LOOP ITSELF rule 6) was, until
this addition, the one rule in that section with no compiled check at all:
"if 10+ consecutive sessions log STARVED, flag in wishlist.md" requires
someone to grep every session's own `STARVED: yes/no` line and count a
streak by hand — exactly the EDGE DOCTRINE #3 shape (a diagnosis repeated
near-identically, session after session, that had never been turned into
code). A real streak of 13 consecutive STARVED sessions is visible in
research/experiments.md's own history (physically ~line 60573-61926,
during the MASTER PROGRAM Track 1 build) and nothing flagged it
mechanically at the time. This does not retroactively judge that episode —
it only makes the CURRENT streak (from the most recent session backwards)
checkable in one command going forward.

Usage:
  python3 scripts/research_state_check.py [--repo-root PATH] [--json]

Exit code: 0 = all clear, 1 = WARN present (non-blocking, log and move
on), 2 = ALARM present (thrash ratio at/above the Priority-1 trigger).
"""
import argparse
import json
import os
import re
import sys
from datetime import date, datetime, timezone

OK, WARN, ALARM = "OK", "WARN", "ALARM"
_SEVERITY_RANK = {OK: 0, WARN: 1, ALARM: 2}

VALID_TAGS = ("REPAIR", "RESEARCH", "RULE-REVIEW", "PIPELINE", "PRODUCT", "NO-ACTION")
THRASH_WINDOW = 10
THRASH_TRIGGER = 7
STARVATION_TRIGGER = 10
STARVATION_MAX_SCAN = 50

# Explicit closing phrasings actually used in research/open_questions.md's
# KNOWN BROKEN section as of 2026-08-20 (grepped, not guessed) — kept as a
# named tuple so a future session extending the convention only has to add
# a string here, not touch the classifier logic. Word-boundary-matched
# (see classify_known_broken) so "RESOLVED" cannot false-positive-match
# inside "UNRESOLVED", the same substring trap "FIXED" would hit inside
# "NOT FIXED" if it were ever added bare to this tuple.
_CLOSED_MARKERS = (
    "RESOLVED", "CLOSED", "ROOT CAUSE FOUND + FIXED", "FOUND + FIXED",
)
_CLOSED_MARKER_RES = [re.compile(r"\b" + re.escape(m) + r"\b") for m in _CLOSED_MARKERS]


def finding(severity, label, detail):
    return {"severity": severity, "label": label, "detail": detail}


# ── pure parsers/classifiers (no I/O) ─────────────────────────────────────

def extract_audits_register_section(experiments_md_text):
    """Return the text strictly between the '## AUDITS & DEBT REGISTER'
    heading and the next top-level '## ' heading. experiments.md is
    58,000+ lines and contains other unrelated 4-column pipe tables further
    down (e.g. GRID VISION GPU-training result tables) — without this
    scope, a generic table scan over the whole file picks those up too."""
    lines = experiments_md_text.splitlines()
    start = end = None
    for i, line in enumerate(lines):
        if start is None and line.strip().startswith("## AUDITS & DEBT REGISTER"):
            start = i + 1
            continue
        if start is not None and line.startswith("## "):
            end = i
            break
    if start is None:
        return ""
    return "\n".join(lines[start:end] if end is not None else lines[start:])


def parse_audits_register(experiments_md_text):
    """Parse the '| Audit | Cadence | Last run | Next due |' markdown table
    CLAUDE.md's AUDITS & DEBT section mandates at the top of
    research/experiments.md. Returns a list of
    {audit, cadence, last_run, next_due} dicts (next_due may be None for
    rows like CALENDAR YEAR-ADD's 'never yet run' last_run — next_due is
    still a real date there and is parsed independently)."""
    section = extract_audits_register_section(experiments_md_text)
    rows = []
    for line in section.splitlines():
        m = re.match(r"^\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*$", line)
        if not m:
            continue
        audit, cadence, last_run, next_due = (g.strip() for g in m.groups())
        if audit in ("Audit", "---") or set(audit) == {"-"}:
            continue
        due_match = re.match(r"^(\d{4}-\d{2}-\d{2})$", next_due)
        rows.append({
            "audit": audit,
            "cadence": cadence,
            "last_run": last_run,
            "next_due": due_match.group(1) if due_match else None,
        })
    return rows


def check_audits_overdue(register, today):
    """today: a date object. Any row whose next_due has passed is WARN —
    matches the AUDITS & DEBT rule's own framing (debt, not an emergency);
    LIVENESS/repair items carry their own ALARM path elsewhere."""
    if not register:
        return finding(WARN, "audits_register", "no AUDITS & DEBT register table found in experiments.md")
    overdue = []
    for row in register:
        if not row["next_due"]:
            continue
        due = datetime.strptime(row["next_due"], "%Y-%m-%d").date()
        if due < today:
            overdue.append(f"{row['audit']} (due {row['next_due']})")
    if overdue:
        return finding(WARN, "audits_register", f"overdue: {'; '.join(overdue)}")
    return finding(OK, "audits_register", f"none overdue ({len(register)} audits tracked)")


_SESSION_HEADER_RE = re.compile(r"^##\s+(\d{4}-\d{2}-\d{2})\b")
# An ADDENDUM to an entry is not a session (lh-1, 2026-12-09). It is recognised
# ONLY where the header says so in its own framing: the parenthetical right
# after the date ("(same session, ADDENDUM)", "(scheduled-routine session,
# same-day addendum after PR #1149 merged)"), a tag written "[NO-ACTION
# addendum, ...]", the word "ADDENDUM" right after the date ("## 2026-12-09
# ADDENDUM [REPAIR] ..."), or a title that starts with "ADDENDUM" right after
# the tag. A title that merely mentions an addendum elsewhere is an entry.
# Measured on research/experiments.md 2026-12-09: 19 of 1,795 headers.
_ADDENDUM_RE = re.compile(
    r"^##\s+\d{4}-\d{2}-\d{2}\s*(?:\([^)]*\baddendum\b[^)]*\)|ADDENDUM\b|\[[A-Z-]+ addendum\b)|\]\s*[\u2014-]+\s*ADDENDUM\b",
    re.IGNORECASE,
)


def is_addendum_header(header_line):
    return bool(_ADDENDUM_RE.search(header_line))
_TAG_RE = re.compile(r"\[(" + "|".join(re.escape(t) for t in VALID_TAGS) + r")\]")


def _sorted_session_blocks(experiments_md_text):
    """Shared split-and-sort step behind parse_session_tags and
    parse_starved_flags. research/experiments.md is append-only and its
    header says NEWEST AT TOP — but physical position cannot be trusted as
    a proxy for recency: KNOWN BROKEN #36 found a same-day block of a
    dozen sessions landing at the file's tail instead of its head, because
    the WORKSTREAM PARTITION MERGE-ORDER PROTOCOL resolves concurrent
    research/* conflicts by keeping both sides (append-only spirit), which
    can place a session's entry anywhere relative to other concurrent
    sessions' entries, not just at the head. What every header DOES
    reliably carry is an accurate `YYYY-MM-DD` date (sessions get the date
    right; only physical placement drifts under concurrent merges) — so
    this scans the WHOLE file, parses each header's date, and sorts
    newest-date-first regardless of physical position. Among headers
    sharing a calendar date, file position breaks the tie in the direction
    of the region the header sits in (see WRITE ORDER WITHIN A DATE below,
    lh-1): bottom-up in the appended region, top-down in the prepended one.

    Returns a list of (header_date, idx, header_line, block_text) sorted
    newest-first, where block_text spans from a session's own header line
    up to (not including) the next header — the same span convention
    parse_known_broken_items uses for KNOWN BROKEN items, so a STARVED:
    line anywhere in a session's own entry is captured, not just its
    header line."""
    lines = experiments_md_text.splitlines()
    starts = [i for i, line in enumerate(lines) if _SESSION_HEADER_RE.match(line)]
    entries = []
    for pos, i in enumerate(starts):
        j = starts[pos + 1] if pos + 1 < len(starts) else len(lines)
        header_line = lines[i]
        block_text = "\n".join(lines[i:j])
        m = _SESSION_HEADER_RE.match(header_line)
        try:
            header_date = datetime.strptime(m.group(1), "%Y-%m-%d").date()
        except ValueError:
            # The regex only checks digit-shape (\d{4}-\d{2}-\d{2}), not a
            # valid calendar date, so a typo like "2026-13-01" matches here
            # and fails here. Don't silently drop it (same "malformed entry
            # cannot hide" principle as the untagged-header case below) —
            # surface it and sort it as the oldest possible entry, so a
            # malformed date can fall out of a small window on its own
            # merits rather than vanishing unreported.
            print(f"[research_state_check] WARNING: unparseable date in header: {header_line!r}", file=sys.stderr)
            header_date = date.min
        entries.append((header_date, i, header_line, block_text))
    # WRITE ORDER WITHIN A DATE (lh-1, 2026-12-09). The file has two regions:
    # above its OLDEST entry, sessions PREPENDED (the header's "Newest at top":
    # newer is higher); from the oldest entry down, sessions APPENDED (newer is
    # lower; since July nearly every session appends). Measured 2026-12-09: the
    # oldest entry (2026-07-03) sits at header 808 of 1,795, with 2026-11-27
    # entries above it and 2026-12-09 at the end. Across dates the header date
    # still decides (it is what places a prepended 11-27 entry among appended
    # ones); within one date the region's own direction decides, appended
    # entries before prepended ones. The old tiebreak read every same-date tie
    # top-down, so on a day of twenty appended entries "the last ten" were the
    # ten written FIRST that day.
    dated = [e for e in entries if e[0] != date.min]
    boundary = min(dated, key=lambda e: (e[0], e[1]))[1] if dated else 0

    def recency(e):
        appended = e[1] >= boundary
        return (-e[0].toordinal(), 0 if appended else 1, -e[1] if appended else e[1])

    entries.sort(key=recency)
    return entries


def _session_blocks(experiments_md_text):
    """The sorted blocks without addenda: an addendum to an entry is not a session."""
    return [e for e in _sorted_session_blocks(experiments_md_text) if not is_addendum_header(e[2])]


def parse_session_tags(experiments_md_text, window=THRASH_WINDOW):
    """Returns the `window` most-recent [TAG]s, newest first; a header with
    no recognizable [TAG] on its own line is recorded as None (counted as
    "untagged", not silently dropped, so a malformed entry cannot hide
    from the ratio)."""
    blocks = _session_blocks(experiments_md_text)
    tags = []
    for _, _, header_line, _ in blocks[:window]:
        tag_m = _TAG_RE.search(header_line)
        tags.append(tag_m.group(1) if tag_m else None)
    return tags


_STARVED_RE = re.compile(r"^STARVED:\s*(yes|no)\b", re.IGNORECASE | re.MULTILINE)


def parse_starved_flags(experiments_md_text, max_scan=STARVATION_MAX_SCAN):
    """CLAUDE.md HEALTH OF THE LOOP ITSELF rule 6 (STARVATION SIGNAL): each
    session's own log entry ends with a `STARVED: yes/no — ...` line.
    Returns up to `max_scan` flags ("yes"/"no"/None), newest session
    first, using the same date-sorted (not physical-position) ordering as
    parse_session_tags. None means no STARVED: line was found in that
    session's block at all (an omission, not a "no" — counted separately
    so it cannot silently extend or hide a streak).

    Best-effort, like classify_known_broken: takes the FIRST STARVED:
    line found in a session's block, which is correct for the standard
    one-entry-per-header shape but could misfire if a session's prose
    quotes an earlier session's STARVED: line verbatim before its own —
    not observed in practice as of this writing, but a reason this stays
    advisory rather than a hard gate."""
    out = []
    for _, _, _, block_text in _session_blocks(experiments_md_text)[:max_scan]:
        m = _STARVED_RE.search(block_text)
        out.append(m.group(1).lower() if m else None)
    return out


def check_starvation_signal(flags, trigger=STARVATION_TRIGGER):
    """CLAUDE.md HEALTH OF THE LOOP ITSELF rule 6: 10+ CONSECUTIVE sessions
    (newest-first) logging STARVED: yes means continuous operation via the
    Agent SDK is now evidence-justified and must be flagged in
    wishlist.md. The streak is counted from the most recent session
    backwards and stops at the first non-"yes" (a "no" or a missing
    STARVED: line alike break it) — a stale ancient streak buried behind
    recent "no"s must not still read as active."""
    streak = 0
    for f in flags:
        if f != "yes":
            break
        streak += 1
    if streak >= trigger:
        return finding(
            WARN, "starvation_signal",
            f"{streak} consecutive STARVED sessions at the front (trigger {trigger}+) — "
            "CLAUDE.md HEALTH OF THE LOOP ITSELF rule 6: flag in wishlist.md that "
            "continuous operation via the Agent SDK is now evidence-justified, with a "
            "cost estimate, if not already flagged there",
        )
    return finding(OK, "starvation_signal", f"{streak} consecutive STARVED session(s) at the front — below the {trigger}+ trigger")


def check_thrash_ratio(tags, trigger=THRASH_TRIGGER, window=THRASH_WINDOW):
    """CLAUDE.md HEALTH OF THE LOOP ITSELF rule 2: 7+ of the last 10
    tagged entries being [REPAIR] means the meta-problem ('system
    generates breaks faster than fixes hold') becomes the Priority-1 item
    — ALARM, not WARN, since the rule calls it out by name as
    Priority-1."""
    if len(tags) < window:
        return finding(
            WARN, "thrash_ratio",
            f"only {len(tags)} tagged session(s) found (need {window}) — "
            "experiments.md may be shorter than expected or the header "
            "pattern didn't match; verify manually",
        )
    repair_count = sum(1 for t in tags if t == "REPAIR")
    untagged = sum(1 for t in tags if t is None)
    detail = f"{repair_count}/{window} REPAIR in the last {window} tagged sessions"
    if untagged:
        detail += f" ({untagged} untagged header(s) counted as non-REPAIR)"
    if repair_count >= trigger:
        return finding(
            ALARM, "thrash_ratio",
            f"{detail} — AT/ABOVE the {trigger}+ Priority-1 trigger "
            "(CLAUDE.md HEALTH OF THE LOOP ITSELF rule 2): stop normal "
            "work, diagnose the break-generator, not the next break",
        )
    return finding(OK, "thrash_ratio", f"{detail} — below the {trigger}+ thrash trigger")


_KNOWN_BROKEN_ITEM_RE = re.compile(r"^(\d+)\.\s+\*\*(.*)$")


def extract_known_broken_section(open_questions_md_text):
    """Return the text strictly between the '## KNOWN BROKEN' heading and
    the next top-level '## ' heading (RULE COST AUDIT today)."""
    lines = open_questions_md_text.splitlines()
    start = end = None
    for i, line in enumerate(lines):
        if start is None and line.strip().startswith("## KNOWN BROKEN"):
            start = i + 1
            continue
        if start is not None and line.startswith("## ") and not line.strip().startswith("## KNOWN BROKEN"):
            end = i
            break
    if start is None:
        return ""
    return "\n".join(lines[start:end] if end is not None else lines[start:])


def parse_known_broken_items(section_text):
    """Split the KNOWN BROKEN section into numbered items. Each item's
    'block' is everything from its own numbered header line up to (not
    including) the next numbered item, so multi-paragraph UPDATE notes
    stay attached to the item they amend. Returns a list of
    {number, header, block} in file order (ascending item number is the
    house convention, not enforced here)."""
    lines = section_text.splitlines()
    starts = [i for i, line in enumerate(lines) if _KNOWN_BROKEN_ITEM_RE.match(line)]
    items = []
    for idx, i in enumerate(starts):
        j = starts[idx + 1] if idx + 1 < len(starts) else len(lines)
        block = "\n".join(lines[i:j])
        num = _KNOWN_BROKEN_ITEM_RE.match(lines[i]).group(1)
        header = lines[i]
        items.append({"number": int(num), "header": header.strip(), "block": block})
    return items


def classify_known_broken(item):
    """Advisory-only, see module docstring. CLOSED requires an explicit
    marker string (RESOLVED/CLOSED/FIXED-with-a-root-cause) ANYWHERE in
    the item's block, since several items (e.g. #30) close via a later
    '**ITEM #N CLOSED.**' sentence rather than in their own opening
    bracket. Everything else is NEEDS-REVIEW, INCLUDING items that are
    deliberately, correctly left open pending RULE-REVIEW evidence (e.g.
    #20) — this function does not know the difference between 'still
    genuinely broken' and 'open by design awaiting evidence'; a session
    reading the flagged block is what tells them apart, same as today."""
    block_upper = item["block"].upper()
    if any(pat.search(block_upper) for pat in _CLOSED_MARKER_RES):
        return "CLOSED"
    return "NEEDS-REVIEW"


ARCHIVE_FRESHNESS_WARN_DAYS = 21  # ~3x sentinel2_tankfill.py's own stated weekly cadence

# EDGE DOCTRINE #3 / HEALTH OF THE LOOP: a session-run collector's own
# filed NEXT ("weekly runs continue via scripts/X.py") is not compiled
# knowledge — it is a sentence a session can forget to act on, and one did:
# found live 2026-09-24, the sentinel2 tank-fill archives (readings.jsonl /
# readings_v2.jsonl / readings_s1.jsonl) had gone ~12 weeks untouched with
# no mechanical flag anywhere. This manifest is deliberately generic (not
# sentinel2-specific in shape) so a future session adding another
# session-run collector (portdwell, etc.) only has to append an entry here,
# not write a new checker.
ARCHIVE_MANIFEST = [
    {
        "name": "sentinel2_tank_fill",
        "paths": (
            "datacore/sentinel2/readings.jsonl",
            "datacore/sentinel2/readings_v2.jsonl",
            "datacore/sentinel2/readings_s1.jsonl",
        ),
        "date_field": "date",
        "refresh_hint": (
            "ONE COMMAND: python3 scripts/sentinel2_refresh.py (runs all three below in order, "
            "picks an interpreter with numpy/xlrd/rasterio, derives --since from the archives). "
            "Manual form: scripts/sentinel2_tankfill.py --since <last_date> --compare (v1, keyless); "
            "scripts/cdse_chips.py + scripts/tankfill_estimator.py (v2, CDSE creds); "
            "scripts/cdse_s1_chips.py --redownload-missing + scripts/tankfill_s1_estimator.py "
            "(v3 — read both scripts' shrink-guard/rehydration docstrings first, a fresh "
            "session's sandbox never has the gitignored chip TIFFs a prior session pulled)"
        ),
    },
    {
        # Queued 2026-09-24 (v1.0.971 session's own NEXT(2)): the other
        # named "idempotent re-run-every-session" collector, extended into
        # this manifest exactly as that session's docstring anticipated —
        # a one-entry addition, no new checker. Stored as one JSON array
        # (not JSONL), so it uses the "json_array" format + _max_json_array_date
        # below rather than _max_jsonl_date.
        "name": "port_dwell_weekly",
        "paths": ("datacore/port_dwell_weekly.json",),
        "date_field": "captured_at",
        "format": "json_array",
        # 2026-12-05: the SERVER captures each completed week itself
        # (server/portDwellCapture.ts, Tier-3); this file is the committed cold
        # copy a session syncs. The check reads the served copy first (needs
        # DIAG_TOKEN) and alarms on IT, weekly cadence + 2 days; the cold copy
        # lagging alone is a note, not a WARN (it read "22d stale" on
        # 2026-12-05 while the server held every week).
        "served": {"path": "/api/diag/portdwell_weekly_captured", "list": "weeks",
                   "date_field": "captured_at", "warn_days": 9},
        "refresh_hint": (
            "scripts/portdwell_weekly_snapshot.ts (captures one completed week "
            "at a time into datacore/port_dwell_weekly.json — preferred path "
            "reads server/portDwellCapture.ts's Tier-3 in-process capture via "
            "the /api/diag/portdwell_weekly_captured probe; fallback calls "
            "/api/diag/portdwell_window per still-missing week — see the "
            "script's own docstring)"
        ),
    },
    # 2026-10-12: bundled whole-file snapshots whose refreshers were
    # "session-run" with no mechanical flag (eiaweekly sat 99d stale until a
    # streams audit surfaced it). One command refreshes all four.
    # 2026-11-25: the SERVER now refreshes its served copy of these four every
    # night (snapshot_refresh_job.py, job snapshot_refresh_nightly). This check
    # still reads the BUNDLED file, which is the cold-start copy only: before
    # refreshing it by hand, read the job's row on Pipeline health. If the job
    # is ok the served data is current and a stale bundled file costs nothing
    # until a volume is lost; the triggers below are to be retargeted at the
    # served copy once the job has a week of clean runs (open_questions.md).
    {
        "name": "bundled_eia_weekly", "paths": ("datacore/eia/weekly_series.json",),
        "date_field": "built", "format": "json_object", "warn_days": 21,
        "refresh_hint": "first read job snapshot_refresh_nightly on Pipeline health (the server refreshes its served copy nightly; this file is the cold-start copy); by hand: python3 scripts/snapshot_refresh.py",
    },
    {
        "name": "bundled_cpc_degree_days", "paths": ("datacore/cpc/degree_days.json",),
        "date_field": "built", "format": "json_object", "warn_days": 21,
        "refresh_hint": "first read job snapshot_refresh_nightly on Pipeline health (the server refreshes its served copy nightly; this file is the cold-start copy); by hand: python3 scripts/snapshot_refresh.py",
    },
    {
        "name": "bundled_rail_ep724", "paths": ("datacore/rail/ep724_carloads.json",),
        "date_field": "built", "format": "json_object", "warn_days": 21,
        "refresh_hint": "first read job snapshot_refresh_nightly on Pipeline health (the server refreshes its served copy nightly; this file is the cold-start copy); by hand: python3 scripts/snapshot_refresh.py",
    },
    # 2026-12-05: the aircraft entity spine (FAA registry x our observed hexes)
    # sat 151 days unrefreshed (built 2026-07-05; /api/data/streams read it
    # "stale" the whole time, but nothing a session runs flagged it). Its
    # manifest cadence is ~monthly; 45 days gives a monthly refresh slack.
    {
        "name": "bundled_aircraft_entity_spine", "paths": ("datacore/aircraft/entity_spine.json",),
        "date_field": "built", "format": "json_object", "warn_days": 45,
        "refresh_hint": "download https://registry.faa.gov/database/ReleasableAircraft.zip (browser User-Agent; the host 403s others), unzip MASTER.txt + ACFTREF.txt, then python3 scripts/build_entity_spine.py --faa-dir <dir> --hexes-url https://voltradeai.com/api/data/aircraft/hexes (carries every airframe the committed spine already identifies)",
    },
    {
        "name": "bundled_jodi_stocks", "paths": ("datacore/jodi/primary_stocks.json",),
        "date_field": "built_at", "format": "json_object", "warn_days": 45,  # monthly release
        "refresh_hint": "first read job snapshot_refresh_nightly on Pipeline health (the server refreshes its served copy nightly; this file is the cold-start copy); by hand: python3 scripts/snapshot_refresh.py",
    },
]


def _max_jsonl_date(path, date_field):
    """Thin I/O, not unit-tested directly (see local file I/O section below).
    Returns the max value of `date_field` across all lines of a JSONL file,
    or None if the file is missing/empty/has no parseable dates."""
    best = None
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            try:
                d = json.loads(line).get(date_field)
            except Exception as e:
                print(f"[research_state_check] malformed line in {path}: {e}", file=sys.stderr)
                continue
            if d and (best is None or d > best):
                best = d
    return best


def _max_json_array_date(path, date_field):
    """Thin I/O sibling of _max_jsonl_date, for an archive stored as one JSON
    array of objects rather than one object per line (e.g.
    datacore/port_dwell_weekly.json). Returns the max value of `date_field`,
    truncated to its leading YYYY-MM-DD (the field may carry a full ISO
    timestamp, e.g. that file's `captured_at`), or None if the file is
    missing/empty/unparseable."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            records = json.load(fh)
    except (OSError, json.JSONDecodeError) as e:
        print(f"[research_state_check] could not parse {path}: {e}", file=sys.stderr)
        return None
    best = None
    for rec in records:
        d = rec.get(date_field) if isinstance(rec, dict) else None
        if d:
            d = d[:10]
            if best is None or d > best:
                best = d
    return best


def _max_json_object_date(path, date_field):
    """Thin I/O sibling for a whole-file snapshot (one JSON object) that
    carries its own build stamp at top level (datacore/eia/weekly_series.json
    `built`, jodi `built_at`). Returns the stamp's leading YYYY-MM-DD or None."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, json.JSONDecodeError) as e:
        print(f"[research_state_check] could not parse {path}: {e}", file=sys.stderr)
        return None
    d = doc.get(date_field) if isinstance(doc, dict) else None
    return d[:10] if isinstance(d, str) and d else None


_ARCHIVE_DATE_EXTRACTORS = {
    "jsonl": _max_jsonl_date,
    "json_array": _max_json_array_date,
    "json_object": _max_json_object_date,
}


def gather_archive_freshness(repo_root, manifest=ARCHIVE_MANIFEST):
    """I/O: {name: newest_date_str_or_None} across each manifest entry's paths."""
    out = {}
    for root in manifest:
        extractor = _ARCHIVE_DATE_EXTRACTORS[root.get("format", "jsonl")]
        dates = [d for p in root["paths"]
                 if (d := extractor(os.path.join(repo_root, p), root["date_field"]))]
        out[root["name"]] = max(dates) if dates else None
    return out


def check_archive_freshness(name, newest_date, today, warn_days, refresh_hint):
    """Pure: given the newest ISO date already found for one archive, decide
    OK vs WARN. Kept separate from gather_archive_freshness's I/O so this
    logic is unit-testable without touching disk, matching this file's own
    check_*/gather() split."""
    if newest_date is None:
        return finding(WARN, f"archive_freshness:{name}",
                        "no dated records found — check the manifest paths/date_field")
    try:
        age_days = (today - date.fromisoformat(newest_date)).days
    except ValueError:
        return finding(WARN, f"archive_freshness:{name}",
                        f"newest date field '{newest_date}' is not ISO YYYY-MM-DD — check parsing")
    if age_days > warn_days:
        return finding(
            WARN, f"archive_freshness:{name}",
            f"{age_days}d stale (newest record {newest_date}, trigger {warn_days}d+) — "
            f"refresh via: {refresh_hint}",
        )
    return finding(OK, f"archive_freshness:{name}",
                    f"{age_days}d since newest record ({newest_date}) — below the {warn_days}d trigger")


def check_served_archive(name, served_newest, served_error, cold_newest, today, served_warn_days,
                         cold_warn_days, refresh_hint):
    """Pure: an archive the SERVER accumulates, with a committed cold copy.
    The served copy decides the severity; the cold copy only adds a note.
    Unreadable served copy (no token, network) -> the cold-copy check, saying so."""
    label = f"archive_freshness:{name}"
    if served_newest is None:
        f = check_archive_freshness(name, cold_newest, today, cold_warn_days, refresh_hint)
        return finding(f["severity"], label, f"served copy not read ({served_error or 'no date'}); committed copy: {f['detail']}")
    try:
        served_age = (today - date.fromisoformat(served_newest)).days
    except ValueError:
        return finding(WARN, label, f"served newest date '{served_newest}' is not ISO YYYY-MM-DD — check parsing")
    if served_age > served_warn_days:
        return finding(WARN, label, f"SERVED copy {served_age}d stale (newest {served_newest}, trigger {served_warn_days}d+): "
                                    f"the server stopped capturing — read its job, then sync via: {refresh_hint}")
    note = ""
    if cold_newest is None:
        note = "; committed copy has no dated record"
    else:
        try:
            cold_age = (today - date.fromisoformat(cold_newest)).days
            if cold_age > cold_warn_days:
                note = f"; committed copy {cold_age}d behind (newest {cold_newest}): sync when convenient via: {refresh_hint}"
        except ValueError:
            note = f"; committed copy date '{cold_newest}' unparseable"
    return finding(OK, label, f"served copy {served_age}d since newest capture ({served_newest}), below the {served_warn_days}d trigger{note}")


def check_nasr_cycle(committed, current, grace_days=7, today=None):
    """Pure: WARN when the committed NASR fix cycle is behind the current FAA
    28-day cycle by more than grace_days (FAA publishes a few days early/late).
    Cycle math lives in scripts/refresh_nasr.py; this only judges the ages."""
    today = today or date.today()
    if committed >= current:
        return finding(OK, "nasr_cycle", f"fix bundle current (cycle {committed})")
    behind = (today - current).days
    if behind <= grace_days:
        return finding(OK, "nasr_cycle",
                        f"cycle {current} began {behind}d ago, within {grace_days}d grace (committed {committed})")
    return finding(WARN, "nasr_cycle",
                    f"fix bundle {committed} is behind FAA cycle {current} by {behind}d — "
                    f"refresh via: python3 scripts/refresh_nasr.py")


def check_known_broken(items):
    if not items:
        return finding(WARN, "known_broken", "no numbered KNOWN BROKEN items found — parser or file may have drifted")
    open_items = [it for it in items if classify_known_broken(it) == "NEEDS-REVIEW"]
    if open_items:
        nums = ", ".join(f"#{it['number']}" for it in open_items)
        return finding(
            OK, "known_broken",
            f"{len(items)} items total, {len(open_items)} without an explicit close marker "
            f"({nums}) — advisory only, read each before treating it as a repair blocker",
        )
    return finding(OK, "known_broken", f"{len(items)} items total, all carry an explicit close marker")


def run_all_checks(register, tags, known_broken_items, today, starved_flags=None, archive_freshness=None,
                   served_freshness=None):
    checks = [
        check_audits_overdue(register, today),
        check_thrash_ratio(tags),
        check_known_broken(known_broken_items),
    ]
    if starved_flags is not None:
        checks.append(check_starvation_signal(starved_flags))
    if archive_freshness is not None:
        by_name = {root["name"]: root for root in ARCHIVE_MANIFEST}
        for name, newest_date in archive_freshness.items():
            root = by_name[name]
            warn_days = root.get("warn_days", ARCHIVE_FRESHNESS_WARN_DAYS)
            if root.get("served") and served_freshness is not None:
                served_newest, served_error = served_freshness.get(name, (None, "not asked"))
                checks.append(check_served_archive(
                    name, served_newest, served_error, newest_date, today, root["served"]["warn_days"],
                    warn_days, root["refresh_hint"]))
                continue
            checks.append(check_archive_freshness(
                name, newest_date, today, warn_days,
                root["refresh_hint"],
            ))
    return checks


def overall_exit_code(findings):
    worst = max((_SEVERITY_RANK[f["severity"]] for f in findings), default=0)
    return {0: 0, 1: 1, 2: 2}[worst]


# ── local file I/O (thin, not unit-tested directly) ───────────────────────

def _read(repo_root, relpath):
    path = os.path.join(repo_root, relpath)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except OSError as e:
        print(f"[research_state_check] could not read {relpath}: {e}", file=sys.stderr)
        return ""


def _http_json(url, token, timeout=30):
    import urllib.request
    req = urllib.request.Request(url, headers={"x-diag-token": token, "user-agent": "research_state_check"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def gather_served_freshness(manifest=ARCHIVE_MANIFEST, base_url=None, token=None, fetch=_http_json):
    """I/O: {name: (newest YYYY-MM-DD or None, error or None)} for each entry with a
    `served` copy. Never raises: an unreadable copy is reported, and the check
    falls back to the committed file."""
    base_url = (base_url or os.environ.get("VOLTRADE_BASE_URL") or "https://voltradeai.com").rstrip("/")
    token = token if token is not None else os.environ.get("DIAG_TOKEN", "")
    out = {}
    for root in manifest:
        sv = root.get("served")
        if not sv:
            continue
        if not token:
            out[root["name"]] = (None, "DIAG_TOKEN not set")
            continue
        try:
            doc = fetch(base_url + sv["path"], token)
            dates = [str(r.get(sv["date_field"]))[:10] for r in (doc.get(sv["list"]) or [])
                     if isinstance(r, dict) and r.get(sv["date_field"])]
            out[root["name"]] = (max(dates), None) if dates else (None, "served copy has no dated record")
        except Exception as e:  # advisory: never break the state check
            out[root["name"]] = (None, f"{type(e).__name__}: {e}"[:120])
    return out


def gather(repo_root):
    experiments = _read(repo_root, "research/experiments.md")
    open_questions = _read(repo_root, "research/open_questions.md")
    register = parse_audits_register(experiments)
    tags = parse_session_tags(experiments)
    starved_flags = parse_starved_flags(experiments)
    kb_section = extract_known_broken_section(open_questions)
    items = parse_known_broken_items(kb_section)
    archive_freshness = gather_archive_freshness(repo_root)
    return register, tags, items, starved_flags, archive_freshness


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument(
        "--repo-root",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."),
    )
    ap.add_argument("--json", action="store_true", help="emit findings as JSON instead of text")
    args = ap.parse_args()

    register, tags, items, starved_flags, archive_freshness = gather(os.path.abspath(args.repo_root))
    findings = run_all_checks(register, tags, items, date.today(), starved_flags, archive_freshness,
                              served_freshness=gather_served_freshness())
    try:
        import importlib.util
        here = os.path.dirname(os.path.abspath(__file__))
        spec = importlib.util.spec_from_file_location("refresh_nasr", os.path.join(here, "refresh_nasr.py"))
        rn = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rn)
        findings.append(check_nasr_cycle(rn.committed_cycle(), rn.current_cycle(date.today())))
    except Exception as e:  # advisory probe must never break the state check
        findings.append(finding(WARN, "nasr_cycle", f"could not evaluate: {e}"))

    if args.json:
        print(json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(), "findings": findings}, indent=2))
    else:
        for f in findings:
            print(f"[{f['severity']:5s}] {f['label']}: {f['detail']}")

    return overall_exit_code(findings)


if __name__ == "__main__":
    sys.exit(main())
