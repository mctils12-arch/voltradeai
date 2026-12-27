"""Q13 — the §4.2 counters must count CODE, not prose about code.

WHAT WENT WRONG. `empty_ts_catch` and `ts_any` were `grep` over raw file text,
so a comment describing the pattern counted as the pattern. Fifteen matches on
the 2026-08-14 tree were documentation, not code.

This is the sixth time in one session a source-scraping check has been defeated
by a comment naming what it looks for (L9, L11, L12, L15, and twice during
#833 — one of those produced a false PASS, the dangerous direction). These
tests exist so the seventh time fails a build instead of a session.

THE TWO CONSTRAINTS BELOW ARE THE POINT. Each has its own test because each
was discovered by implementing the naive version first and watching it produce
a wrong number:

  * `test_blanking_never_creates_a_match` — the counters must exclude by
    LOCATION, not by re-matching cleaned text. Cleaning first sends
    `empty_ts_catch` UP (495 -> 516 on this tree) by turning
    `catch { // why }` into `catch {        }`, which is exactly D4
    `commented_empty_catch`'s domain. That would silently merge two counters
    the program keeps disjoint on purpose.

  * `test_a_malformed_line_cannot_poison_the_next_one` — the scan is per line.
    A file-wide lexer desynced on the regex literal `/'/g` at
    server/billing.ts:83 and declared the following 30 lines non-code,
    excluding four REAL `catch (err: any)` annotations without a word.
"""
import os
import re
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))

from ts_code_only import (  # noqa: E402
    blank_noncode,
    blank_source,
    code_matches,
    read_text,
)

EMPTY_CATCH = re.compile(r"catch\s*(\([^)]*\))?\s*\{\s*\}")
TS_ANY = re.compile(r":\s*any\b")


def test_a_comment_about_the_pattern_is_not_the_pattern():
    """The defect itself. Fails against a raw `grep`, which counts both."""
    src = "// a bare `catch {}` swallows the error\ntry { go(); } catch {}\n"
    assert len(EMPTY_CATCH.findall(src)) == 2, "raw text really does match twice"
    assert len(code_matches(EMPTY_CATCH, src)) == 1


def test_prose_using_the_word_any_is_not_a_type_annotation():
    src = (
        "// Failure-safe: any IndexedDB error is treated as a miss\n"
        "/** default: any port */\n"
        " * deliberately: any CREDIBLE equity read counts\n"
        "function f(x: any) { return x; }\n"
    )
    assert len(TS_ANY.findall(src)) == 4
    assert len(code_matches(TS_ANY, src)) == 1


def test_a_string_asserting_on_source_text_is_not_code():
    """server/tier2DaemonTimeoutVisibility.test.ts:24 and three siblings."""
    src = 'const i = bot.indexOf("} catch (err: any) {", start);\n'
    assert len(TS_ANY.findall(src)) == 1
    assert code_matches(TS_ANY, src) == []


def test_blanking_never_creates_a_match():
    """CONSTRAINT 1 — the counters must not be able to merge.

    A comment-bodied catch belongs to D4 `commented_empty_catch`. If
    `empty_ts_catch` were computed by cleaning the text and re-matching, this
    would count in BOTH.
    """
    src = "try { go(); } catch {\n  // deliberate: readouts must never break\n}\n"
    assert EMPTY_CATCH.findall(src) == [], "not an empty catch to begin with"
    assert EMPTY_CATCH.findall(blank_source(src)), "cleaning DOES create one"
    assert code_matches(EMPTY_CATCH, src) == [], "location exclusion must not"


def test_blanking_preserves_length_exactly():
    """What makes location exclusion possible at all."""
    for line in (
        "const x: any = 1; // any old comment",
        '  bot.indexOf("} catch (err: any) {")',
        "   * a block comment interior",
        "const s = `template ${a.b} text`;",
        "const re = /'/g;",
        "",
    ):
        assert len(blank_noncode(line)) == len(line), repr(line)


def test_a_malformed_line_cannot_poison_the_next_one():
    """CONSTRAINT 2 — the billing.ts:83 regression, as a unit test.

    The apostrophe inside `/'/g` is unbalanced to any quote-counting scan. A
    file-wide lexer swallowed everything after it; a per-line scan may get THIS
    line wrong and must still get the next one right.
    """
    src = (
        "query: `email:'${email.replace(/'/g, \"\\\\'\")}'`,\n"
        "} catch (err: any) {\n"
    )
    assert len(code_matches(TS_ANY, src)) == 1


def test_ambiguity_resolves_toward_counting():
    """Under-exclusion keeps a non-increasing counter honestly high.

    Over-exclusion makes the tree look better than it is, and MEASUREMENT
    INTEGRITY treats a ruler change in the flattering direction as suspect. So
    the unresolvable cases — template literals, unterminated quotes — stay
    counted rather than being guessed away.
    """
    assert len(code_matches(TS_ANY, "const s = `x: any`;\n")) == 1
    assert len(code_matches(TS_ANY, "const s = 'unterminated: any\n")) == 1


def test_the_two_catch_counters_are_disjoint_on_the_real_tree():
    """D4's domain and `empty_ts_catch`'s must not overlap, tree-wide.

    Asserted on the actual repo, not a fixture: the merge risk is a property of
    the two definitions meeting real code, and a fixture cannot show that.
    """
    commented = re.compile(
        r"catch\s*(?:\([^)]*\))?\s*\{\s*(?://[^\n]*|/\*.*?\*/)\s*\}", re.S
    )
    files = [
        f
        for f in subprocess.run(
            ["git", "ls-files", "*.ts", "*.tsx"], capture_output=True, text=True
        ).stdout.split()
        if "/node_modules/" not in f
    ]
    for f in files:
        src = read_text(f)
        assert src is not None, f"{f} is tracked but unreadable — the counter would silently shrink"
        d4 = {(m.start(), m.end()) for m in commented.finditer(src)}
        mine = {(m.start(), m.end()) for m in code_matches(EMPTY_CATCH, src)}
        assert not (d4 & mine), f"{f}: a catch counted by BOTH counters"


@pytest.mark.parametrize(
    "counter,pattern,expected",
    [("empty_ts_catch", EMPTY_CATCH, 441), ("ts_any", TS_ANY, 1159)],  # 2026-12-31: empty_ts_catch 451 -> 441 and ts_any 1164 -> 1159 (the wind and temperature layers moved out of datamap.tsx and routes.ts into typed lib/weather/); 2026-12-29: 452 -> 451 (the space view has the map's own controls: its separate button wiring in datamap.tsx is gone); 2026-12-29: 454 -> 452 (a ship's or a train's line is taken off the map in one place that says what failed); 2026-12-28: ts_any 1166 -> 1164 (the fleet feed's rows are typed FleetRow in datamap.tsx); 2026-12-28: 455 -> 454 and 1167 -> 1166 (map cards read typed rows; the search box says what failed); 2026-12-28: empty_ts_catch 457 -> 455 and ts_any 1168 -> 1167 (the satellite ground spot moved out of datamap.tsx into the typed lib/orbital/groundMark.ts); 2026-12-28: empty_ts_catch 459 -> 457 and ts_any 1170 -> 1168 (one decision per tap in the typed lib/tapPick.ts; the old plane hover tip and its casts gone); 2026-12-28: empty_ts_catch 467 -> 459 (the satellite camera moved out of datamap.tsx into lib/orbital/craftCamera*.ts); 2026-12-28: 1171 -> 1170 (the tax page reads its error through lib/errorText.ts); 2026-12-27: empty_ts_catch 469 -> 467 (datamap.tsx reads a layer's opacity from the layer itself, without a silent catch); 2026-12-27: ts_any 1172 -> 1171 (the ships heading-line filter moved to the typed lib/vesselLine.ts); 2026-12-27: empty_ts_catch 470 -> 469 (the camera rig in MapNavCluster.tsx writes only what changed, without a silent catch); 2026-12-27: 473 -> 470 and 1173 -> 1172 (airQuality.ts lost its archive code); 2026-12-27: 474 -> 473 and 1175 -> 1173 with the twelve map layers (the river gauges wiring moved out of datamap.tsx); 2026-12-17: empty_ts_catch 475 -> 474 and ts_any 1177 -> 1175 (the spaceweather layer moved to lib/auroraShell/ with a typed payload: the old effect's empty catch and two `any` casts gone); 2026-12-16: ts_any 1178 -> 1177 (layer status_note/status_basis typed in datamap.tsx: runtime layer status); 2026-12-16: ts_any 1179 -> 1178 (server/layerFreshness.ts and its untyped chip join removed: one freshness ruler); 2026-12-15: ts_any 1182 -> 1179 (the detail card's flight log reads typed rows through lib/detailCard.ts flightsOf instead of three `(t: any)` filter lambdas in datamap.tsx); empty_ts_catch 478 -> 477: the submarine-cables layer teardown moved out of datamap.tsx into lib/submarineCables.ts with one non-empty catch (2026-12-07); ts_any 1187 -> 1185: the imagery capture-date picker moved from two `(x: any)` lambdas in datamap.tsx into the typed lib/baseImagery.ts (2026-12-05); empty_ts_catch 480 -> 478 and ts_any 1191 -> 1187: the three legacy monitoring routes removed on the owner's instruction (2026-11-25); ts_any 1195 -> 1191: the unimported client modules removed by the 2026-11-18 STALENESS AUDIT; empty_ts_catch 486 -> 480: the three EDGAR writers' private two-day seed loops replaced by filingSeen.ts (2026-11-16); ts_any 1220 -> 1212: runUpgradeCandidates rewrite; -> 1206: the dead Tier-0 stream queue removed (2026-11-06); -> 1205: analyze.tsx's never-rendered MarketScanner removed (2026-11-06); -> 1203: the insider/history route's two `(f: any)` lambdas replaced by the typed form4HistoryPage reader (2026-11-12); -> 1195: the unreachable overnight research engine removed (2026-11-12); ts_any 1185 -> 1183 (2026-12-09): the cold-scan warm-up removed two per-route cached scanners from aircraftEntities.ts and fleetUtilization.ts; 2026-12-10: empty_ts_catch 477 -> 475 and ts_any 1183 -> 1182 (the GDELT poller rewrite: failures are logged with their reason)
)
def test_the_pinned_values_are_what_the_module_measures(counter, pattern, expected):
    """Ties the module to ci/counter_baseline.txt.

    Not a duplicate of scripts/counter_ratchet.sh: that compares the SCRIPT's
    output to the pin, this compares the MODULE's output to the pin. If
    program_status.sh ever stops calling this module, the ratchet keeps passing
    and only this test notices.
    """
    pins = {}
    for line in open("ci/counter_baseline.txt"):
        parts = line.split("#")[0].split()
        if len(parts) == 3:
            pins[parts[0]] = int(parts[1])
    assert pins[counter] == expected, "pin moved without updating this test"

    files = [
        f
        for f in subprocess.run(
            ["git", "ls-files", "*.ts", "*.tsx"], capture_output=True, text=True
        ).stdout.split()
        if "/node_modules/" not in f
    ]
    total = 0
    for f in files:
        src = read_text(f)
        assert src is not None, f"{f} is tracked but unreadable"
        total += len(code_matches(pattern, src))
    assert total == expected


def test_program_status_actually_uses_this_module():
    """The wiring, so the module cannot become decoration.

    L15's lesson applied: assert on the CONSTRUCT (an import that runs), not on
    a string that a comment could satisfy. Comments are stripped first.
    """
    code = "\n".join(
        l for l in open("scripts/program_status.sh") if not re.match(r"\s*#", l)
    )
    assert "from ts_code_only import" in code
    assert "grep -hoE ':\\s*any" not in code, "the raw grep is back"
