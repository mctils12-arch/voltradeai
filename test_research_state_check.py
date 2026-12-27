"""
test_research_state_check.py — pins the pure parsers/classifiers in
scripts/research_state_check.py against synthetic text fixtures shaped
like research/experiments.md and research/open_questions.md, including
the two real-file bugs found and fixed while building this script (the
AUDITS & DEBT register table needing section-scoping so an unrelated pipe
table elsewhere in the 58k-line file isn't picked up, and the KNOWN BROKEN
item pattern needing to match numbered items without a '[STATUS]' bracket,
e.g. item #4).
"""
import os
import sys
from datetime import date

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "scripts"))
import research_state_check as rsc  # noqa: E402


# ── extract_audits_register_section / parse_audits_register ───────────────

EXPERIMENTS_FIXTURE = """# Experiment Log

Append-only. Newest at top.

## AUDITS & DEBT REGISTER (live state)

| Audit | Cadence | Last run | Next due |
|---|---|---|---|
| STALENESS AUDIT | 30d | 2026-08-15 | 2026-09-14 |
| CONSTITUTIONAL AUDIT | 30d | 2026-08-16 | 2026-09-15 |
| CALENDAR YEAR-ADD | annual (December) | never yet run | 2026-12-01 |

## 2026-08-20 (scheduled-routine PRODUCT session) [PRODUCT] — first entry

body text here

## 2026-08-19 (5) (scheduled-routine PRODUCT session) [PRODUCT] — second

body text

## 2026-08-18 — [REPAIR] third entry

body

## 2026-08-17 — [REPAIR] fourth entry

body

## 2026-08-16 — [REPAIR] fifth entry

body

## 2026-08-15 — [REPAIR] sixth entry

body

## 2026-08-14 — [REPAIR] seventh entry

body

## 2026-08-13 — [PIPELINE] eighth entry

body

## 2026-08-12 — [RESEARCH] ninth entry

body

## 2026-08-11 — [RULE-REVIEW] tenth entry

body

## 2026-08-10 — [PRODUCT] eleventh entry (outside the 10-window)

body

## GRID VISION UNRELATED RESULTS TABLE (deliberately shaped like a
register table, further down the file, must NOT be picked up)

| held-out region | baseline (n, default, 1-region) | + strong aug (s) |
|---|---|---|
| AZ (desert) | 0.056 | 0.147 |
| KS (plains) | 0.059 | 0.107 |
"""


def test_extract_audits_register_section_stops_before_next_heading():
    section = rsc.extract_audits_register_section(EXPERIMENTS_FIXTURE)
    assert "STALENESS AUDIT" in section
    assert "GRID VISION" not in section
    assert "held-out region" not in section


def test_parse_audits_register_ignores_unrelated_tables_elsewhere_in_file():
    rows = rsc.parse_audits_register(EXPERIMENTS_FIXTURE)
    assert len(rows) == 3
    assert {r["audit"] for r in rows} == {"STALENESS AUDIT", "CONSTITUTIONAL AUDIT", "CALENDAR YEAR-ADD"}


def test_parse_audits_register_parses_next_due_dates():
    rows = rsc.parse_audits_register(EXPERIMENTS_FIXTURE)
    by_audit = {r["audit"]: r for r in rows}
    assert by_audit["STALENESS AUDIT"]["next_due"] == "2026-09-14"


def test_parse_audits_register_handles_never_yet_run_last_run():
    rows = rsc.parse_audits_register(EXPERIMENTS_FIXTURE)
    by_audit = {r["audit"]: r for r in rows}
    assert by_audit["CALENDAR YEAR-ADD"]["last_run"] == "never yet run"
    assert by_audit["CALENDAR YEAR-ADD"]["next_due"] == "2026-12-01"


def test_parse_audits_register_empty_when_no_section():
    assert rsc.parse_audits_register("no register here") == []


# ── check_audits_overdue ───────────────────────────────────────────────────

def test_check_audits_overdue_ok_when_all_future():
    register = [{"audit": "A", "cadence": "30d", "last_run": "x", "next_due": "2099-01-01"}]
    f = rsc.check_audits_overdue(register, date(2026, 8, 20))
    assert f["severity"] == rsc.OK


def test_check_audits_overdue_warn_when_past_due():
    register = [{"audit": "A", "cadence": "30d", "last_run": "x", "next_due": "2026-01-01"}]
    f = rsc.check_audits_overdue(register, date(2026, 8, 20))
    assert f["severity"] == rsc.WARN
    assert "A (due 2026-01-01)" in f["detail"]


def test_check_audits_overdue_warn_when_register_empty():
    f = rsc.check_audits_overdue([], date(2026, 8, 20))
    assert f["severity"] == rsc.WARN


def test_check_audits_overdue_ignores_rows_with_no_parsed_date():
    register = [{"audit": "A", "cadence": "annual", "last_run": "never", "next_due": None}]
    f = rsc.check_audits_overdue(register, date(2026, 8, 20))
    assert f["severity"] == rsc.OK


# ── parse_session_tags / check_thrash_ratio ────────────────────────────────

def test_parse_session_tags_reads_newest_first_up_to_window():
    tags = rsc.parse_session_tags(EXPERIMENTS_FIXTURE, window=10)
    assert tags == [
        "PRODUCT", "PRODUCT", "REPAIR", "REPAIR", "REPAIR",
        "REPAIR", "REPAIR", "PIPELINE", "RESEARCH", "RULE-REVIEW",
    ]
    # the 11th entry (outside the window) must not appear
    assert len(tags) == 10


def test_parse_session_tags_records_none_for_untagged_header():
    text = "## 2026-08-20 — an entry with no bracket tag at all\n\nbody\n"
    tags = rsc.parse_session_tags(text, window=1)
    assert tags == [None]


def test_parse_session_tags_keeps_header_with_unparseable_date_instead_of_dropping_it():
    # "2026-13-01" matches the header regex's digit-shape but is not a real
    # calendar date (month 13). It must still surface in the tag list (sorted
    # as oldest) rather than silently vanishing, per the same "malformed
    # entry cannot hide from the ratio" principle as the untagged case above.
    text = (
        "## 2026-08-20 — [PRODUCT] real entry\n\nbody\n\n"
        "## 2026-13-01 — [REPAIR] entry with a typo'd month\n\nbody\n"
    )
    tags = rsc.parse_session_tags(text, window=10)
    assert tags == ["PRODUCT", "REPAIR"]


# KNOWN BROKEN #36 regression: a same-or-later-dated block landed at the
# file's TAIL (not its head) — reproduces the real bug where a dozen
# sessions were merged in below older content instead of above it.
MISORDERED_FIXTURE = """# Experiment Log

Append-only. Newest at top.

## 2026-08-20 — [PRODUCT] correctly-placed newest entry at the top

body

## 2026-08-10 — [PIPELINE] an old entry, correctly near the top for its date

body

## 2026-08-19 — [REPAIR] a NEWER entry that landed below an older one

body

## 2026-08-18 — [REPAIR] another newer-than-08-10 entry, also misplaced

body

## 2026-07-03 — [RESEARCH] a genuinely ancient entry, correctly at the tail

body
"""


def test_parse_session_tags_sorts_by_date_not_physical_position():
    # Physical top-down order is: 08-20, 08-10, 08-19, 08-18, 07-03.
    # Chronological order must be: 08-20, 08-19, 08-18, 08-10, 07-03.
    tags = rsc.parse_session_tags(MISORDERED_FIXTURE, window=10)
    assert tags == ["PRODUCT", "REPAIR", "REPAIR", "PIPELINE", "RESEARCH"]


def test_parse_session_tags_same_date_ties_break_by_file_order():
    # lh-1 (2026-12-09): top-down order is the write order only ABOVE the
    # file's oldest entry (the prepended, "newest at top" region). The older
    # anchor entry below the pair puts them in that region, as in the
    # file's head; without it the pair would themselves be the oldest
    # entries and read bottom-up (the appended region). Assertion unchanged.
    text = (
        "## 2026-08-20 — [PRODUCT] first physically, same date\n\nbody\n\n"
        "## 2026-08-20 — [REPAIR] second physically, same date\n\nbody\n\n"
        "## 2026-07-03 — [PIPELINE] older anchor, the file's first entry\n\nbody\n"
    )
    tags = rsc.parse_session_tags(text, window=2)
    assert tags == ["PRODUCT", "REPAIR"]


def _old_order_tags(text, window=10):
    """The ordering before lh-1, kept only as the control: date
    descending, then file position top-down, addenda counted."""
    blocks = sorted(rsc._sorted_session_blocks(text), key=lambda e: (-e[0].toordinal(), e[1]))
    out = []
    for _, _, header, _ in blocks[:window]:
        m = rsc._TAG_RE.search(header)
        out.append(m.group(1) if m else None)
    return out


def _appended_day(n, day="2026-12-09"):
    """The shape of research/experiments.md's tail on 2026-12-09: an old
    first entry, then n same-dated entries appended below it in the order
    they were written. Entries 1..n/2 are [PRODUCT], the later half
    [REPAIR], so the first ten and the last ten differ."""
    parts = ["# Experiment Log\n\n## 2026-07-03 — [PIPELINE] the file's first entry\n\nbody\n"]
    for k in range(1, n + 1):
        tag = "PRODUCT" if k <= n // 2 else "REPAIR"
        parts.append(f"\n## {day} — [{tag}] entry {k:02d} written that day\n\nbody\n")
    return "".join(parts)


def test_last_ten_are_the_ten_written_last_on_a_busy_appended_day():
    text = _appended_day(20)
    blocks = rsc._session_blocks(text)
    titles = [b[2].split("entry ")[1][:2] for b in blocks[:10]]
    assert titles == [f"{k:02d}" for k in range(20, 10, -1)]
    assert rsc.parse_session_tags(text, window=10) == ["REPAIR"] * 10
    f = rsc.check_thrash_ratio(rsc.parse_session_tags(text, window=10))
    assert f["severity"] == rsc.ALARM


def test_control_the_old_ordering_reads_the_first_ten_written():
    # The control for the test above: the pre-lh-1 ordering on the same
    # text picks entries 01..10, all [PRODUCT], and misses a 10/10 run.
    text = _appended_day(20)
    assert _old_order_tags(text, window=10) == ["PRODUCT"] * 10
    assert rsc.check_thrash_ratio(_old_order_tags(text, window=10))["severity"] == rsc.OK


def test_a_back_dated_entry_written_last_counts_under_its_own_date():
    # A replayed entry appended at the very end, dated two days back, is
    # ordered by its date: today's entries stay ahead of it, and it sits
    # first among the entries of its own date (it was written after them).
    text = (
        "# Experiment Log\n\n## 2026-07-03 — [PIPELINE] first entry\n\nbody\n"
        "\n## 2026-12-07 — [RESEARCH] written 12-07\n\nbody\n"
        "\n## 2026-12-09 — [PRODUCT] written 12-09 morning\n\nbody\n"
        "\n## 2026-12-09 — [PIPELINE] written 12-09 noon\n\nbody\n"
        "\n## 2026-12-07 — [REPAIR] replay, dated 12-07, written 12-09 evening\n\nbody\n"
    )
    assert rsc.parse_session_tags(text, window=5) == ["PIPELINE", "PRODUCT", "REPAIR", "RESEARCH", "PIPELINE"]


def test_appended_entries_of_a_date_rank_before_prepended_ones():
    # A same-dated entry in the prepended head and two in the appended tail:
    # the tail is read bottom-up and ranks first; the head entry follows.
    text = (
        "# Experiment Log\n\n## 2026-12-09 — [RESEARCH] prepended at the head\n\nbody\n"
        "\n## 2026-07-03 — [PIPELINE] first entry\n\nbody\n"
        "\n## 2026-12-09 — [PRODUCT] appended first\n\nbody\n"
        "\n## 2026-12-09 — [REPAIR] appended second\n\nbody\n"
    )
    assert rsc.parse_session_tags(text, window=4) == ["REPAIR", "PRODUCT", "RESEARCH", "PIPELINE"]


def test_addendum_headers_are_not_sessions():
    assert rsc.is_addendum_header("## 2026-08-21 (same session, ADDENDUM) [NO-ACTION] — close-out")
    assert rsc.is_addendum_header(
        "## 2026-09-22 (scheduled-routine session, same-day addendum after PR #1149 merged) [RULE-REVIEW] — x")
    assert rsc.is_addendum_header("## 2026-07-13 [NO-ACTION addendum, folded into the entry above] — x")
    assert rsc.is_addendum_header("## 2026-10-20 (interactive session, ~21:50Z) [RESEARCH] — ADDENDUM: the residual")
    assert rsc.is_addendum_header("## 2026-12-09 ADDENDUM [REPAIR] — aircraft write cadence")
    # A title that only mentions an addendum is an entry.
    assert not rsc.is_addendum_header(
        "## 2026-09-19 (scheduled-routine [PRODUCT] session, session-start finding) [REPAIR] — the addendum check")
    assert not rsc.is_addendum_header("## 2026-12-09 — [REPAIR] an entry")
    text = (
        "# Experiment Log\n\n## 2026-07-03 — [PIPELINE] first entry\n\nbody\n"
        "\n## 2026-12-09 — [PRODUCT] the entry\n\nbody\n"
        "\n## 2026-12-09 ADDENDUM [REPAIR] — to the entry above\n\nbody\n"
    )
    assert rsc.parse_session_tags(text, window=10) == ["PRODUCT", "PIPELINE"]
    # The control counts it.
    assert _old_order_tags(text, window=10) == ["PRODUCT", "REPAIR", "PIPELINE"]


def test_the_starvation_scan_skips_addenda_too():
    text = (
        "# Experiment Log\n\n## 2026-07-03 — [PIPELINE] first entry\n\nbody\nSTARVED: no\n"
        "\n## 2026-12-09 — [PRODUCT] the entry\n\nbody\nSTARVED: yes\n"
        "\n## 2026-12-09 (same session, ADDENDUM) [NO-ACTION] — note\n\nbody\nSTARVED: no\n"
    )
    assert rsc.parse_starved_flags(text) == ["yes", "no"]


def test_check_thrash_ratio_reflects_misordered_dates_not_physical_position():
    # This is the actual #36 failure mode: truncating to a small window.
    # Physical top-down scan of the first 3 headers hits 08-20/08-10/08-19
    # (1 REPAIR — the 08-10 PIPELINE entry displaces a real REPAIR out of
    # the window). Chronological order is 08-20/08-19/08-18, both REPAIR —
    # a materially different, correct ratio.
    tags = rsc.parse_session_tags(MISORDERED_FIXTURE, window=3)
    assert tags == ["PRODUCT", "REPAIR", "REPAIR"]
    f = rsc.check_thrash_ratio(tags, trigger=2, window=3)
    assert f["severity"] == rsc.ALARM
    assert "2/3 REPAIR" in f["detail"]


def test_check_thrash_ratio_ok_below_trigger():
    tags = rsc.parse_session_tags(EXPERIMENTS_FIXTURE, window=10)
    f = rsc.check_thrash_ratio(tags)
    assert f["severity"] == rsc.OK
    assert "5/10 REPAIR" in f["detail"]


def test_check_thrash_ratio_alarm_at_trigger():
    tags = ["REPAIR"] * 7 + ["PRODUCT"] * 3
    f = rsc.check_thrash_ratio(tags)
    assert f["severity"] == rsc.ALARM
    assert "7/10 REPAIR" in f["detail"]
    assert "Priority-1" in f["detail"]


def test_check_thrash_ratio_warn_when_window_incomplete():
    f = rsc.check_thrash_ratio(["REPAIR", "PRODUCT"])
    assert f["severity"] == rsc.WARN


def test_check_thrash_ratio_counts_untagged_as_non_repair():
    tags = ["REPAIR"] * 6 + [None] * 4
    f = rsc.check_thrash_ratio(tags)
    assert f["severity"] == rsc.OK
    assert "6/10 REPAIR" in f["detail"]
    assert "4 untagged" in f["detail"]


# ── extract_known_broken_section / parse_known_broken_items ───────────────

OPEN_QUESTIONS_FIXTURE = """# Open Questions

## KNOWN BROKEN — fix these first (repair mandate)

1. **[RESOLVED 2026-07-03]** ~~First item.~~ closed cleanly.

2. **Human-reported: no bracket at all on this header.**
   Some unresolved prose describing a symptom, never given a status tag.

3. **[FOUND 2026-07-11, not fixed — design/threshold judgment call]**
   Deliberately left open pending RULE-REVIEW evidence, per this repo's
   own convention (this text must NOT match on a bare "FIXED" substring
   inside "not fixed").

   UPDATE 2026-08-01: still gated, no new evidence yet.

4. **[FOUND 2026-08-13, NOT PATCHED]** Third recurrence, structural fix
   proposed in wishlist.md, not shipped this session.

   STRUCTURAL FIX SHIPPED 2026-08-15: closes the gap this item diagnosed.

   LIVE VERIFICATION CONFIRMED 2026-08-16. **ITEM #4 CLOSED.**

## RULE COST AUDIT — after counterfactual logging exists

- some unrelated bullet, not part of KNOWN BROKEN
- 1. **[this looks like a numbered item but is NOT inside KNOWN BROKEN]**
"""


def test_extract_known_broken_section_stops_before_next_heading():
    section = rsc.extract_known_broken_section(OPEN_QUESTIONS_FIXTURE)
    assert "First item" in section
    assert "RULE COST AUDIT" not in section
    assert "not part of KNOWN BROKEN" not in section


def test_parse_known_broken_items_finds_all_four_including_bracketless():
    section = rsc.extract_known_broken_section(OPEN_QUESTIONS_FIXTURE)
    items = rsc.parse_known_broken_items(section)
    assert [it["number"] for it in items] == [1, 2, 3, 4]


def test_parse_known_broken_items_attaches_update_paragraphs_to_owning_item():
    section = rsc.extract_known_broken_section(OPEN_QUESTIONS_FIXTURE)
    items = rsc.parse_known_broken_items(section)
    item3 = next(it for it in items if it["number"] == 3)
    assert "still gated, no new evidence" in item3["block"]
    assert "Third recurrence" not in item3["block"]


# ── classify_known_broken / check_known_broken ─────────────────────────────

def test_classify_known_broken_closed_on_resolved_bracket():
    section = rsc.extract_known_broken_section(OPEN_QUESTIONS_FIXTURE)
    items = {it["number"]: it for it in rsc.parse_known_broken_items(section)}
    assert rsc.classify_known_broken(items[1]) == "CLOSED"


def test_classify_known_broken_needs_review_when_no_marker():
    section = rsc.extract_known_broken_section(OPEN_QUESTIONS_FIXTURE)
    items = {it["number"]: it for it in rsc.parse_known_broken_items(section)}
    assert rsc.classify_known_broken(items[2]) == "NEEDS-REVIEW"


def test_classify_known_broken_does_not_false_positive_on_not_fixed_substring():
    """The single most important negative case: an item whose header says
    "not fixed" must never read as closed just because "fixed" is a
    substring of "not fixed" — that would silently hide the most
    explicitly-still-open item shape this repo uses (see the real #20)."""
    section = rsc.extract_known_broken_section(OPEN_QUESTIONS_FIXTURE)
    items = {it["number"]: it for it in rsc.parse_known_broken_items(section)}
    assert rsc.classify_known_broken(items[3]) == "NEEDS-REVIEW"


def test_classify_known_broken_closed_via_later_item_closed_sentence():
    """Mirrors the real item #30 shape: opens as NOT PATCHED, closes via a
    later '**ITEM #N CLOSED.**' sentence rather than in its own bracket."""
    section = rsc.extract_known_broken_section(OPEN_QUESTIONS_FIXTURE)
    items = {it["number"]: it for it in rsc.parse_known_broken_items(section)}
    assert rsc.classify_known_broken(items[4]) == "CLOSED"


def test_check_known_broken_lists_open_item_numbers():
    section = rsc.extract_known_broken_section(OPEN_QUESTIONS_FIXTURE)
    items = rsc.parse_known_broken_items(section)
    f = rsc.check_known_broken(items)
    assert f["severity"] == rsc.OK
    assert "#2, #3" in f["detail"]
    assert "4 items total" in f["detail"]


def test_check_known_broken_warn_when_no_items_found():
    f = rsc.check_known_broken([])
    assert f["severity"] == rsc.WARN


# ── check_archive_freshness / gather_archive_freshness ─────────────────────

def test_check_archive_freshness_ok_when_recent():
    f = rsc.check_archive_freshness("x", "2026-09-20", date(2026, 9, 24), 21, "run x.py")
    assert f["severity"] == rsc.OK
    assert "4d since newest record" in f["detail"]


def test_check_archive_freshness_warn_when_stale():
    f = rsc.check_archive_freshness("sentinel2_tank_fill", "2026-06-27", date(2026, 9, 24), 21, "run x.py")
    assert f["severity"] == rsc.WARN
    assert "stale" in f["detail"]
    assert "run x.py" in f["detail"]


def test_check_archive_freshness_warn_when_no_dates_found():
    f = rsc.check_archive_freshness("x", None, date(2026, 9, 24), 21, "run x.py")
    assert f["severity"] == rsc.WARN
    assert "no dated records" in f["detail"]


def test_check_archive_freshness_warn_on_unparseable_date():
    f = rsc.check_archive_freshness("x", "not-a-date", date(2026, 9, 24), 21, "run x.py")
    assert f["severity"] == rsc.WARN
    assert "not ISO" in f["detail"]


def test_check_archive_freshness_boundary_exactly_at_trigger_is_ok():
    # 21 days old with a 21-day trigger: age_days > warn_days is strict, so
    # exactly-at-trigger stays OK (matches check_audits_overdue's own >
    # convention elsewhere in this file).
    f = rsc.check_archive_freshness("x", "2026-09-03", date(2026, 9, 24), 21, "run x.py")
    assert f["severity"] == rsc.OK


def test_max_jsonl_date_returns_max_across_lines(tmp_path):
    p = tmp_path / "readings.jsonl"
    p.write_text('{"date": "2026-06-01"}\n{"date": "2026-07-15"}\n{"date": "2026-06-20"}\n')
    assert rsc._max_jsonl_date(str(p), "date") == "2026-07-15"


def test_max_jsonl_date_missing_file_returns_none(tmp_path):
    assert rsc._max_jsonl_date(str(tmp_path / "nope.jsonl"), "date") is None


def test_max_jsonl_date_skips_malformed_lines(tmp_path):
    p = tmp_path / "readings.jsonl"
    p.write_text('not json\n{"date": "2026-08-01"}\n{"no_date_field": true}\n')
    assert rsc._max_jsonl_date(str(p), "date") == "2026-08-01"


def test_gather_archive_freshness_takes_max_across_multiple_paths(tmp_path):
    (tmp_path / "datacore" / "sentinel2").mkdir(parents=True)
    p1 = tmp_path / "datacore" / "sentinel2" / "readings.jsonl"
    p2 = tmp_path / "datacore" / "sentinel2" / "readings_v2.jsonl"
    p3 = tmp_path / "datacore" / "sentinel2" / "readings_s1.jsonl"
    p1.write_text('{"date": "2026-07-01"}\n')
    p2.write_text('{"date": "2026-09-10"}\n')
    p3.write_text("")  # empty/missing readings for this archive
    out = rsc.gather_archive_freshness(str(tmp_path))
    assert out["sentinel2_tank_fill"] == "2026-09-10"


def test_max_json_array_date_returns_max_truncated_to_date(tmp_path):
    p = tmp_path / "weekly.json"
    p.write_text(
        '[{"captured_at": "2026-09-03T13:30:13.648Z"}, '
        '{"captured_at": "2026-09-18T00:29:18.489Z"}, '
        '{"captured_at": "2026-09-11T00:27:46.285Z"}]'
    )
    assert rsc._max_json_array_date(str(p), "captured_at") == "2026-09-18"


def test_max_json_array_date_missing_file_returns_none(tmp_path):
    assert rsc._max_json_array_date(str(tmp_path / "nope.json"), "captured_at") is None


def test_max_json_array_date_skips_records_missing_the_field(tmp_path):
    p = tmp_path / "weekly.json"
    p.write_text('[{"other": true}, {"captured_at": "2026-08-01T00:00:00.000Z"}]')
    assert rsc._max_json_array_date(str(p), "captured_at") == "2026-08-01"


def test_max_json_array_date_malformed_json_returns_none(tmp_path):
    p = tmp_path / "weekly.json"
    p.write_text("not json")
    assert rsc._max_json_array_date(str(p), "captured_at") is None


def test_gather_archive_freshness_covers_port_dwell_weekly_via_json_array_format(tmp_path):
    (tmp_path / "datacore").mkdir(parents=True)
    p = tmp_path / "datacore" / "port_dwell_weekly.json"
    p.write_text('[{"captured_at": "2026-09-18T00:29:18.489Z"}]')
    out = rsc.gather_archive_freshness(str(tmp_path))
    assert out["port_dwell_weekly"] == "2026-09-18"


def test_run_all_checks_appends_one_finding_per_manifest_entry_when_freshness_given():
    freshness = {root["name"]: "2020-01-01" for root in rsc.ARCHIVE_MANIFEST}
    findings = rsc.run_all_checks([], [], [], date.today(), archive_freshness=freshness)
    labels = [f["label"] for f in findings]
    for root in rsc.ARCHIVE_MANIFEST:
        assert f"archive_freshness:{root['name']}" in labels


# ── overall_exit_code ───────────────────────────────────────────────────────

def test_overall_exit_code_worst_of_all_findings():
    findings = [rsc.finding(rsc.OK, "a", ""), rsc.finding(rsc.ALARM, "b", ""), rsc.finding(rsc.WARN, "c", "")]
    assert rsc.overall_exit_code(findings) == 2


def test_overall_exit_code_zero_when_all_ok():
    findings = [rsc.finding(rsc.OK, "a", ""), rsc.finding(rsc.OK, "b", "")]
    assert rsc.overall_exit_code(findings) == 0


# ── run against the real repo files (smoke test, not a behavior pin) ──────

def test_run_all_checks_against_real_repo_files_does_not_crash():
    repo_root = os.path.join(os.path.dirname(__file__))
    register, tags, items, starved_flags, archive_freshness = rsc.gather(repo_root)
    findings = rsc.run_all_checks(register, tags, items, date.today(), starved_flags, archive_freshness)
    assert len(findings) == 4 + len(rsc.ARCHIVE_MANIFEST)
    assert all(f["severity"] in (rsc.OK, rsc.WARN, rsc.ALARM) for f in findings)
    # the real register and KNOWN BROKEN section must both be non-empty —
    # an empty result here would mean the section-boundary parsing drifted
    # from the real files' current headings.
    assert len(register) >= 1
    assert len(items) >= 1
    # live-data smoke assertion, not a synthetic pin: the parser must be
    # ABLE to read a valid flag off real content (None = it missed the
    # STARVED line or mis-read the format). It must NOT pin which value —
    # 2026-09-18: the newest entries honestly log STARVED: yes (the leak
    # audit's queued NEXT items), and pinning "no" here made every Python
    # PR red for saying so.
    #
    # 2026-09-19 CORRECTION (this assertion's second failure, same root
    # cause as the 2026-09-18 one — an over-narrow guarantee production
    # code never made): it also must not require the SINGLE NEWEST entry
    # specifically to carry a flag. research/experiments.md legitimately
    # has two entry shapes — full session entries (always end with
    # STARVED: yes/no, per CLAUDE.md SESSION BUDGET) and lightweight
    # same-day addenda tagged e.g. [RULE-REVIEW]/"no code change" (the
    # auto-merge/market-hours-hold tally, 18 occurrences and counting as
    # of this fix) that never ran a session budget/fall-through cycle to
    # report on, so they carry no STARVED line by design. check_starvation_
    # signal already treats that None correctly (breaks the streak, same
    # as an explicit "no" — see its own docstring); this smoke test now
    # checks the same real invariant production code relies on — the
    # parser recently produced AT LEAST ONE valid flag — over a small
    # window, not the newest single entry, so a genuine regression (every
    # recent entry silently losing its flag) still fails loudly.
    window = starved_flags[:5]
    assert any(f in ("yes", "no") for f in window), starved_flags[:5]


def test_run_all_checks_without_starved_flags_stays_three_findings():
    """starved_flags is optional (defaults to None) so existing callers that
    predate this check keep their exact prior findings count/shape."""
    findings = rsc.run_all_checks([], [], [], date.today())
    assert len(findings) == 3


# ── _sorted_session_blocks / parse_session_tags (post-refactor) ──────────

def test_sorted_session_blocks_captures_full_block_not_just_header_line():
    text = (
        "## 2026-08-20 — [PRODUCT] entry\n\n"
        "body line one\n"
        "STARVED: no — queue empty\n\n"
        "## 2026-08-19 — [REPAIR] older entry\n\nbody\n"
    )
    blocks = rsc._sorted_session_blocks(text)
    assert len(blocks) == 2
    _, _, header0, block0 = blocks[0]
    assert header0 == "## 2026-08-20 — [PRODUCT] entry"
    assert "STARVED: no" in block0
    assert "older entry" not in block0


def test_parse_session_tags_unchanged_after_refactor():
    tags = rsc.parse_session_tags(EXPERIMENTS_FIXTURE, window=10)
    assert tags == [
        "PRODUCT", "PRODUCT", "REPAIR", "REPAIR", "REPAIR",
        "REPAIR", "REPAIR", "PIPELINE", "RESEARCH", "RULE-REVIEW",
    ]


# ── parse_starved_flags / check_starvation_signal ─────────────────────────

STARVED_FIXTURE = """# Experiment Log

## 2026-08-20 — [PRODUCT] newest, not starved

body text

STARVED: no — queue empty, nothing left to do this session.

## 2026-08-19 — [PRODUCT] second newest, starved

body text

STARVED: yes — 3 items queued and unclaimed.

## 2026-08-18 — [REPAIR] third, starved

STARVED: yes (Q2 through Q11 queued and unclaimed).

## 2026-08-17 — [REPAIR] fourth, no STARVED line at all

body text, this session predates the convention.

## 2026-08-16 — [RESEARCH] fifth, starved again

STARVED: yes — more queue.
"""


def test_parse_starved_flags_reads_newest_first():
    flags = rsc.parse_starved_flags(STARVED_FIXTURE, max_scan=10)
    assert flags == ["no", "yes", "yes", None, "yes"]


def test_parse_starved_flags_newest_entry_with_no_starved_line_is_none_not_a_crash():
    """Regression, 2026-09-19: research/experiments.md's real newest entry
    can legitimately be a lightweight same-day addendum with no STARVED
    line at all (e.g. a [RULE-REVIEW] "no code change" tally, like the
    auto-merge/market-hours-hold occurrence count) — it never ran a
    session budget/fall-through cycle to report on. The parser must
    report None for it rather than crash or silently skip to an older
    entry. STARVED_FIXTURE above only ever put the no-line case in the
    MIDDLE of the list; this pins the newest-entry case specifically,
    which is what broke test_run_all_checks_against_real_repo_files_
    does_not_crash's old starved_flags[0]-must-be-valid assertion against
    the real file that same day."""
    text = (
        "## 2026-09-19 — [RULE-REVIEW] tally, no code change\n\n"
        "no STARVED line — this entry never ran a session budget cycle.\n\n"
        "## 2026-09-18 — [PIPELINE] real session\n\n"
        "STARVED: no — queue clear.\n"
    )
    flags = rsc.parse_starved_flags(text, max_scan=10)
    assert flags == [None, "no"]


def test_check_starvation_signal_ok_when_broken_by_a_no():
    flags = rsc.parse_starved_flags(STARVED_FIXTURE, max_scan=10)
    f = rsc.check_starvation_signal(flags, trigger=2)
    # streak from the front is 0 — the newest session is "no", which
    # immediately breaks it, even though older "yes" runs exist further back.
    assert f["severity"] == rsc.OK
    assert "0 consecutive" in f["detail"]


def test_check_starvation_signal_counts_leading_yes_streak():
    flags = ["yes", "yes", "yes", "no", "yes"]
    f = rsc.check_starvation_signal(flags, trigger=3)
    assert f["severity"] == rsc.WARN
    assert "3 consecutive" in f["detail"]


def test_check_starvation_signal_missing_line_breaks_streak_like_a_no():
    flags = ["yes", "yes", None, "yes", "yes", "yes"]
    f = rsc.check_starvation_signal(flags, trigger=2)
    assert f["severity"] == rsc.WARN
    assert "2 consecutive" in f["detail"]


def test_check_starvation_signal_ok_below_trigger():
    f = rsc.check_starvation_signal(["yes"] * 9, trigger=10)
    assert f["severity"] == rsc.OK
    assert "9 consecutive" in f["detail"]


def test_check_starvation_signal_warn_at_trigger():
    f = rsc.check_starvation_signal(["yes"] * 10, trigger=10)
    assert f["severity"] == rsc.WARN
    assert "wishlist.md" in f["detail"]


def test_check_starvation_signal_empty_flags_is_ok():
    f = rsc.check_starvation_signal([])
    assert f["severity"] == rsc.OK
    assert "0 consecutive" in f["detail"]


def test_nasr_cycle_check_grace_and_stale():
    c, n = date(2026, 10, 1), date(2026, 10, 29)
    assert rsc.check_nasr_cycle(c, c, today=date(2026, 10, 10))["severity"] == rsc.OK
    assert rsc.check_nasr_cycle(c, n, today=date(2026, 11, 2))["severity"] == rsc.OK  # within grace
    f = rsc.check_nasr_cycle(c, n, today=date(2026, 11, 20))
    assert f["severity"] == rsc.WARN and "refresh_nasr.py" in f["detail"]


def test_the_aircraft_entity_spine_is_checked_for_staleness(tmp_path):
    # 2026-12-05: built 2026-07-05 and refreshed by no one for 151 days with no
    # flag in this check; the July build would have WARNed from 2026-08-19.
    (tmp_path / "datacore" / "aircraft").mkdir(parents=True)
    (tmp_path / "datacore" / "aircraft" / "entity_spine.json").write_text('{"built": "2026-07-05T08:28:13+00:00", "entities": {}}')
    newest = rsc.gather_archive_freshness(str(tmp_path))["bundled_aircraft_entity_spine"]
    assert newest == "2026-07-05"
    root = next(r for r in rsc.ARCHIVE_MANIFEST if r["name"] == "bundled_aircraft_entity_spine")
    f = rsc.check_archive_freshness("bundled_aircraft_entity_spine", newest, date(2026, 12, 5), root["warn_days"], root["refresh_hint"])
    assert f["severity"] == rsc.WARN
    ok = rsc.check_archive_freshness("bundled_aircraft_entity_spine", newest, date(2026, 8, 18), root["warn_days"], root["refresh_hint"])
    assert ok["severity"] == rsc.OK


# ── archives the server accumulates: the served copy decides (2026-12-05) ────
# port_dwell_weekly read "22d stale" on 2026-12-05 while the server's Tier-3
# capture held every week through 12-04; only the committed cold copy lagged.

def _pd():
    return next(r for r in rsc.ARCHIVE_MANIFEST if r["name"] == "port_dwell_weekly")


def test_port_dwell_names_its_served_copy():
    sv = _pd()["served"]
    assert sv["path"] == "/api/diag/portdwell_weekly_captured" and sv["list"] == "weeks"
    assert sv["date_field"] == "captured_at" and sv["warn_days"] == 9


def test_served_copy_current_and_cold_copy_behind_is_ok_with_a_note():
    f = rsc.check_served_archive("port_dwell_weekly", "2026-12-04", None, "2026-11-13", date(2026, 12, 5), 9, 21, "sync")
    assert f["severity"] == rsc.OK
    assert "served copy 1d" in f["detail"] and "committed copy 22d behind" in f["detail"]


def test_a_stale_served_copy_warns_even_when_the_cold_copy_is_fresh():
    f = rsc.check_served_archive("port_dwell_weekly", "2026-11-20", None, "2026-12-04", date(2026, 12, 5), 9, 21, "sync")
    assert f["severity"] == rsc.WARN and "SERVED copy 15d stale" in f["detail"]


def test_an_unreadable_served_copy_falls_back_to_the_cold_copy_and_says_so():
    f = rsc.check_served_archive("port_dwell_weekly", None, "DIAG_TOKEN not set", "2026-11-13", date(2026, 12, 5), 9, 21, "sync")
    assert f["severity"] == rsc.WARN
    assert f["detail"].startswith("served copy not read (DIAG_TOKEN not set)") and "22d stale" in f["detail"]
    ok = rsc.check_served_archive("port_dwell_weekly", None, "timeout", "2026-12-01", date(2026, 12, 5), 9, 21, "sync")
    assert ok["severity"] == rsc.OK


def test_gather_served_freshness_reads_the_newest_capture_and_never_raises():
    calls = []
    def fetch(url, token):
        calls.append((url, token))
        return {"weeks": [{"captured_at": "2026-11-27T00:15:01Z"}, {"captured_at": "2026-12-04T00:21:18Z"}, {"x": 1}]}
    out = rsc.gather_served_freshness(base_url="https://example.test/", token="t", fetch=fetch)
    assert out == {"port_dwell_weekly": ("2026-12-04", None)}
    assert calls == [("https://example.test/api/diag/portdwell_weekly_captured", "t")]
    def boom(url, token):
        raise OSError("down")
    name, err = "port_dwell_weekly", rsc.gather_served_freshness(token="t", fetch=boom)["port_dwell_weekly"][1]
    assert "OSError" in err
    assert rsc.gather_served_freshness(token="")["port_dwell_weekly"] == (None, "DIAG_TOKEN not set")


def test_run_all_checks_uses_the_served_copy_when_given():
    fresh = {r["name"]: "2026-12-01" for r in rsc.ARCHIVE_MANIFEST}
    fresh["port_dwell_weekly"] = "2026-11-13"
    served = {"port_dwell_weekly": ("2026-12-04", None)}
    findings = rsc.run_all_checks([], [], [], date(2026, 12, 5), archive_freshness=fresh, served_freshness=served)
    pd = next(f for f in findings if f["label"] == "archive_freshness:port_dwell_weekly")
    assert pd["severity"] == rsc.OK and "served copy" in pd["detail"]
    # without served dates the old cold-copy check applies unchanged
    findings = rsc.run_all_checks([], [], [], date(2026, 12, 5), archive_freshness=fresh)
    pd = next(f for f in findings if f["label"] == "archive_freshness:port_dwell_weekly")
    assert pd["severity"] == rsc.WARN and "22d stale" in pd["detail"]

