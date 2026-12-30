"""
AlphaDesk — catalyst detection + merger-arbitrage framing.

Pure functions (no network). `detect_deal` scans recent news for a pending cash
acquisition and extracts the deal price + status; `build_view` turns that into
the merger-arb framing the engine surfaces: spread to the deal, an estimated
downside on a break, the market-implied close probability, and a plain-language
"should I buy" assessment.

This is what lets the engine see special situations (e.g. a $35 cash buyout)
that fundamentals alone miss. Education only — it states the odds the *market*
implies and the payoff scenarios; it does not predict the outcome.
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence

from .models import NewsItem, Catalyst, CatalystView

# Default assumed drop from the current price if the deal breaks, used to back
# out a market-implied close probability. Deliberately conservative and stated
# in the output so the user can judge it.
_DEFAULT_BREAK_DROP = 0.30

# A price outside this range of the current one is another figure, or an offer long gone.
_DEAL_RANGE = (0.5, 3.0)

# Per-share deal prices in real-world phrasing: "$35.00 per share", "$35 a share",
# "$35/share", "$37.50 bid", "$35 offer", "bid of $37.50", "per share ... $35.00".
# A negative lookahead after the number rejects deal *sizes* like "$4.5B" /
# "$4.2 billion" / "$500M" so we never read total consideration as a share price.
_NUM = r"(\d{1,4}(?:\.\d{1,2})?)(?![\d.])(?![bBmMkK])(?!\s*(?:billion|million|bn|mn))"
_PRICE_PATTERNS = (
    re.compile(r"\$\s?" + _NUM + r"[\s-]*(?:per|/|a)[\s-]*share", re.I),
    re.compile(r"\$\s?" + _NUM + r"\s*(?:bid|offer|(?:in\s+|all-)?cash)\b", re.I),
    re.compile(r"\b(?:bid|offer|acquire[a-z]*|deal|takeover)\s+(?:of|at|for)?\s*\$\s?" + _NUM, re.I),
    re.compile(r"\bper\s*share[^$]{0,30}\$\s?" + _NUM, re.I),
)
# Words that say what a dollar figure is, when it is not the price of a deal.
_OTHER_FIGURE = re.compile(
    r"\b(?:par value|earned|earnings|eps|net income|net loss|loss of|profits?|revenue|dividends?|distributions?|"
    r"guidance|book value|(?:exercise|conversion|strike|target|closing|offering) price|price target|"
    r"clos(?:ed|es|ing) at|trad(?:ed|es|ing) at|termination fee)\b", re.I)
_OTHER_AFTER = re.compile(
    r"\s*(?:per|/|a)?[\s-]*(?:share)?\s*(?:of|in)?\s*(?:adjusted|diluted|quarterly|annual|special|cash)?\s*"
    r"(?:par value|earnings|eps|profit|dividend|distribution)", re.I)
_DEAL_WORD = re.compile(
    r"\b(?:acquir\w*|acquisition|merger|takeover|buyout|bids?|offers?|tender|buy|bought|purchased?|right to receive|will receive)\b", re.I)


def _prices(sentence: str) -> List[float]:
    """Per-share prices in one sentence, without earnings, dividends or par value."""
    out: List[float] = []
    for pat in _PRICE_PATTERNS:
        for m in pat.finditer(sentence):
            before = re.split(r"[$;]", sentence[max(0, m.start(1) - 90):m.start(1)].rstrip("$ "))[-1]
            # The nearer of the two kinds of word says what the figure is.
            other = max((w.end() for w in _OTHER_FIGURE.finditer(before)), default=-1)
            deal = max((w.end() for w in _DEAL_WORD.finditer(before)), default=-1)
            if other > deal or _OTHER_AFTER.match(sentence[m.end(1):]):
                continue
            out.append(float(m.group(1)))
    return out


# --------------------------------------------------------------------------- #
# Who is buying whom. The company the report is about is written "\u00a7" once found.
# --------------------------------------------------------------------------- #
_US = "\u00a7"
_FILING_SOURCE = "SEC EDGAR"
_LEGAL = {"inc", "incorporated", "corp", "corporation", "co", "company", "companies", "ltd", "limited", "plc", "llc",
          "lp", "nv", "sa", "ag", "se", "ab", "asa", "holdings", "holding", "group", "trust", "the", "class", "common",
          "stock", "ordinary", "shares", "ads", "adr"}
# A first word many companies share says too little on its own.
_SHARED_FIRST = {"american", "united", "general", "first", "national", "new", "international", "global", "bank", "southern",
                 "northern", "western", "eastern", "capital", "applied", "advanced", "digital", "universal", "standard",
                 "royal", "golden", "great", "green", "blue", "red", "home", "public", "energy", "health", "city",
                 "pacific", "atlantic", "air", "data", "power", "gold", "silver", "us", "u.s", "north", "south", "west",
                 "east", "texas", "california", "china", "canadian", "federal", "liberty", "summit", "premier", "select"}


def _name_pattern(names: Sequence[str]) -> Optional["re.Pattern[str]"]:
    """The names the press uses for a company, from its legal name:
    "ZIM Integrated Shipping Services Ltd." is also "ZIM"."""
    found = set()
    for name in names:
        words = [w.strip(",.()") for w in re.split(r"\s+", name or "")]
        while words and words[0].lower() == "the":
            words.pop(0)
        while words and words[-1].lower().replace(".", "") in _LEGAL:
            words.pop()
        if not words:
            continue
        found.add(tuple(words))
        short = words[:2] if words[0].lower() in _SHARED_FIRST else words[:1]
        if len("".join(short)) >= 3 and (len(short) == 1 or len(words) >= 2):
            found.add(tuple(short))
        # "ZIM Integrated Shipping": cut short anywhere, but not after "of" or "and".
        for n in range(2, len(words)):
            if words[n - 1][:1].isupper():
                found.add(tuple(words[:n]))
    found = {w for w in found if not (len(w) == 1 and w[0].lower() in _SHARED_FIRST)}
    if not found:
        return None
    # Case counts: "Target" is a company, "target" is a word.
    forms = {f for ws in found for f in (" ".join(ws), " ".join(ws).upper(), " ".join(w[:1].upper() + w[1:].lower() for w in ws))}
    return re.compile(r"(?<![\w&-])(?:" + "|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True)) + r")(?![\w&])")


_ABBREV = re.compile(r"\b(?:Inc|Corp|Co|Cos|Ltd|No|Mr|Ms|Dr|St|vs|U\.S|L\.P|N\.V|S\.A)\.$")


def _sentences(text: str) -> List[str]:
    out: List[str] = []
    for part in re.split(r"(?<=[.!?])\s+(?=[\"\u201c(\[$A-Z0-9])", text or ""):
        if out and _ABBREV.search(out[-1]):
            out[-1] += " " + part
        elif part.strip():
            out.append(part.strip())
    return out


_PASSIVE = (r"(?:(?:be|being|been|is|was|are|gets?)\s+(?:acquired|bought|purchased|taken\s+(?:over|private))\b"
            r"|(?:acquired|bought(?:\s+out)?|purchased|taken\s+(?:over|private))\s+by\b)")
_OFFER = r"(?:bids?|offers?|proposals?|takeover|buyout|take-private|acquisition\s+(?:interest|talks|offer|proposal)|merger\s+agreement)"
# "bid for Widget", "acquisition of Widget": another company is the one being bought.
_FOR_ANOTHER = (r"\s+(?:for|of|to\s+(?:acquire|buy|purchase))\s+(?:all\s+(?:of\s+)?)?(?:the\s+)?(?:outstanding\s+)?(?:rival\s+)?"
                r"(?!All\b|The\b|Each\b|Its\b|Cash\b|Rival\b)[A-Z]")
_CORP = r"(?:\s*(?:,\s*)?(?:Inc|Corp|Corporation|Co|Company|Ltd|Limited|plc|PLC|Holdings|Group|N\.V|S\.A)\b\.?,?)*"
_QUIET = {"agrees", "agreed", "agree", "to", "has", "have", "will", "says", "said", "in", "talks", "set", "nears", "near", "deal",
          "enters", "entered", "into", "signs", "signed", "definitive", "merger", "agreement", "shares", "stock", "the", "a",
          "all", "of", "outstanding", "common", "ordinary", "issued", "and", "rival", "smaller", "remaining", "rest", "each",
          "share", "stake", "control", "for", "announces", "announced", "is", "it", "that", "under", "which", "its", "out",
          "class", "par", "value", "jumps", "soars", "surges", "rises", "climbs", "gains", "falls", "after", "on"}
_TURN = {"as", "after", "from", "with", "while", "against", "than", "but", "amid", "despite", "following", "by", "supplier",
         "peer", "partner", "unit", "subsidiary", "division", "competitor", "customer", "arm", "brand", "segment", "assets",
         "rejects", "rejected", "receives", "received"}


def _joined(gap: str, limit: int, stop: frozenset = frozenset(_TURN)) -> bool:
    """Do the words between two phrases leave them about the same company? Not
    when one of them is another name, or a word in `stop`."""
    words = re.findall(r"(?<![\w$.])[A-Za-z][\w&'\u2019-]*", gap)
    return len(words) <= limit and all(w.lower() not in stop and (w[0].islower() or w.lower() in _QUIET) for w in words)


def _follows(sentence: str, first: str, second: str, limit: int, stop: frozenset = frozenset(_TURN)) -> bool:
    for a in re.finditer(first, sentence, re.I):
        for b in re.finditer(second, sentence[a.end():], re.I):
            if _joined(sentence[a.end():a.end() + b.start()], limit, stop):
                return True
    return False


_OURS = _US + r"(?:['\u2019]s?)?" + _CORP
_BUY = r"\b(?:acquires?|acquiring|buys?|buying|to\s+purchase|acquired|bought|purchased|take\s+over)\b(?!\s+(?:by|back)\b)"


def _role(sentence: str) -> str:
    """What the company marked in this sentence is doing: "target", "buyer" or ""."""
    if _US not in sentence:
        return ""
    by_us = re.search(r"\bby\s+(?:an?\s+\w+\s+of\s+)?" + _US, sentence) and re.search(r"\b" + _PASSIVE, sentence, re.I)
    raised = re.search(_OURS + r"\s+(?:\w+\s+){0,2}(?:launch|rais|mak|made|submit|sweeten|boost|increas|extend|withdr|drop|bids?|offers?\b)\w*"
                       r"[^.]{0,60}?(?:\bbid|\boffer|\$)", sentence, re.I)
    for_another = re.search(_US + r".{0,120}?\b(?i:bids?|offers?|acquisition|takeover|purchase|buyout)" + _FOR_ANOTHER, sentence)
    if by_us or raised or for_another or _follows(sentence, _OURS, _BUY, 12, frozenset(_TURN | {"be"})):
        return "buyer"
    if re.search(r"\b(?:repurchas\w*|buy(?:s|ing)?[\s-]?backs?|own shares)\b", sentence, re.I):
        return ""  # an offer for its own shares
    if _follows(sentence, _OURS, r"\b" + _PASSIVE, 14):
        return "target"
    if _follows(sentence, _BUY + r"|\b(?:acquisition|takeover|buyout|purchase|bids?|offers?|proposal|merger)\s+(?:of|for|to)\b"
                          r"|\bvalu(?:es|ing|ed)\b", _US, 10):
        return "target"
    if _follows(sentence, _OURS, r"\b(?:receiv|gets?\b|got\b|reject|rebuff|spurn|weigh|consider|review|evaluat|confirm|accept|"
                r"attract|field|back|mull)\w*(?=.{0,100}?\b" + _OFFER + r"\b)", 4):
        return "target"
    if re.search(_OURS + r"(?:\s+common)?\s+(?:share|stock|unit)?holders\b.{0,80}?\breceive\b", sentence, re.I) or \
            (re.search(r"\b(?:right to receive|will receive|converted into)\b", sentence, re.I)
             and _follows(sentence, r"\b(?:each|holders\s+of)\b", _US, 20, frozenset(_TURN | {"other", "owned", "held"}))):
        return "target"
    if _follows(sentence, _OURS, r"\b(?:takeover|buyout|rival|tender|acquisition|all-cash|merger)\s+(?:bid|offer|proposal|interest|talks|deal)\b",
                8, frozenset(_TURN - {"after"})):
        return "target"
    return ""


def _unnamed_role(sentence: str) -> str:
    """Without the company's name: only wording a company uses of itself being bought."""
    if re.search(r"\b(?:agree[sd]?\s+to|to|will)\s+(?:acquire|buy)\b", sentence, re.I):
        return ""
    return "target" if re.search(r"\b(?:" + _PASSIVE + "|" + _OFFER + r"|going private|go private)\b|\bper share in cash\b",
                                 sentence, re.I) else ""


# A deal that is done, not one that is "expected to be completed".
_CLOSED = re.compile(
    r"\b(?:complet(?:ed|es)|clos(?:ed|es)|consummated|finali[sz]e[sd])\b(?:\s+[\w.,'\u2019&\u00a7-]+){0,6}?\s+"
    r"(?:acquisition|merger|takeover|buyout|tender offer|deal|transaction)\b"
    r"|\b(?:acquisition|merger|takeover|buyout|tender offer|deal|transaction)\b(?:\s+[\w.,'\u2019&\u00a7-]+){0,6}?\s+"
    r"(?:(?:was|is|been|now)\s+(?:complete|completed|closed|consummated)|(?:has\s+)?(?:closed|completed))\b", re.I)
_NOT_YET = re.compile(r"\b(?:expect\w*|will|would|until|upon|once|when|if|after|subject to|prior to|before|to be|may|not|"
                      r"anticipat\w*|assum\w*|should|closed (?:up|down|higher|lower|at))\b", re.I)


def _is_closed(sentence: str) -> bool:
    return any(not _NOT_YET.search(sentence[max(0, m.start() - 60):m.end()]) for m in _CLOSED.finditer(sentence))


# Talk-y language that means an early/uncertain stage rather than a signed deal.
_TALKS_TERMS = ("talks", "interest", "rumor", "rumour", "exploring", "considering",
                "approached", "weighing", "in play", "rival bid", "rival offer")


# These say no deal is signed, even beside "to be acquired".
_BEFORE_A_DEAL = ("in talks", "advanced talks", "early talks", "exploring", "considering", "weighing", "rumor", "rumour")


def _status(text: str) -> str:
    t = re.sub(r"\bwithout interest\b", "", text.lower())

    def has(*terms: str) -> bool:
        return re.search(r"\b(?:" + "|".join(re.escape(k) for k in terms) + r")\b", t) is not None

    if has("shareholders approve", "stockholders approve", "shareholders approved", "stockholders approved", "approve the",
           "approved the", "voted in favor", "back the takeover", "backs", "received shareholder approval",
           "obtained shareholder approval", "received stockholder approval", "obtained stockholder approval"):
        return "shareholder_approved"
    if has(*_BEFORE_A_DEAL):
        return "in_talks"
    if has("regulatory", "antitrust", "awaiting approval", "pending approval",
           "closing conditions", "regulatory approval", "subject to approval", "shareholder approval",
           "stockholder approval"):
        return "regulatory_pending"
    if has("definitive agreement", "merger agreement", "to be acquired",
           "agreed to acquire", "tender offer"):
        return "announced"
    if has(*_TALKS_TERMS):
        return "in_talks"
    return "announced"


# "Shareholders will receive", but not "BigCo shareholders will receive".
_OWN_HOLDERS = re.compile(r"(?:^|(?<=[,;:]\s))(?:[Ii]ts\s+)?((?:[Ss]hare|[Ss]tock)holders\b)")


def detect_deal(news: List[NewsItem], current_price: Optional[float] = None,
                names: Optional[Sequence[str]] = None, ticker: str = "") -> Catalyst:
    """Scan recent news and filings for a pending cash acquisition of this company.

    A deal needs, in one sentence, wording that this company is the one being
    bought and a per-share price that is not another figure and lies within 0.5x
    to 3x of `current_price`. With the company's legal `names` a buyer's own news
    never shows the buyer as the target; an empty list means that no name could be
    found, and then only the ticker or the company's own filing names it. A deal
    that has closed is not pending. Returns a `none` catalyst otherwise."""
    ours = _name_pattern(names) if names is not None else None
    best: Optional[Catalyst] = None
    stages: List[str] = []
    for n in news:
        filing, parent = n.source == _FILING_SOURCE, False
        lines: List[str] = []
        for part in (n.headline, n.summary):
            text = part or ""
            if names is not None:
                if ticker:
                    text = re.sub(r"\((?:[A-Za-z ]+:\s*)?" + re.escape(ticker) + r"\)", _US, text)
                if ours:
                    text = ours.sub(_US, text)
                # Where the filer is "Parent", "the Company" is the one it is buying.
                parent = parent or re.search(_US + r"[^()]{0,60}\([^()]{0,12}?\b(?:Parent|Buyer|Purchaser|Acquiror|Acquirer)\b", text) is not None
                # "Acme (Acme)" and "Acme's (NYSE: ACM)" are one name; other asides say nothing.
                text = re.sub(r"\s*\([^()$]{0,60}\)", "", text)
                text = re.sub(_US + r"(" + _CORP + r")\s*" + _US, _US + r"\1", text)
                if filing and not parent:
                    text = re.sub(r"\b(?:[Tt]he\s+)?(?:Company|Registrant)\b", _US, text)
                    text = re.sub(r"\b[Ww]e\b", _US, text)
            lines.extend(_sentences(text))
        if names is None:
            roles = [_unnamed_role(s) for s in lines]
            about = any(roles)
        else:
            roles = [_role(s) for s in lines]
            if not filing and "buyer" not in roles and any(_US in s for s in lines):
                # Within an item about this company, "the company" and "shareholders" are its own.
                lines = [_OWN_HOLDERS.sub(_US + r" \1", re.sub(r"\b[Tt]he\s+company\b", _US, s)) for s in lines]
                roles = [_role(s) for s in lines]
            about = "target" in roles
        if any(_is_closed(s) and r != "buyer" and (names is None or _US in s) for s, r in zip(lines, roles)):
            return Catalyst(kind="none")
        if not about:
            continue
        # A filing says "approved" and "completed" of many things: read its deal sentences only.
        text = " ".join(s for s, r in zip(lines, roles) if r == "target") if filing else f"{n.headline} {n.summary}"
        stages.append(_status(text))
        for s, r in zip(lines, roles):
            if r != "target":
                continue
            for price in _prices(s):
                if current_price and not _DEAL_RANGE[0] <= price / current_price <= _DEAL_RANGE[1]:
                    continue
                # Prefer the highest stated per-share price (the headline deal number).
                if best is None or price > (best.deal_price or 0):
                    best = Catalyst(kind="pending_acquisition", headline=n.headline, url=n.url, deal_price=price,
                                    cash="cash" in text.lower(), status=stages[-1])
    if best is None:
        return Catalyst(kind="none")
    # Upgrade status if any related headline shows a later stage.
    order = {"in_talks": 0, "announced": 1, "regulatory_pending": 2, "shareholder_approved": 3}
    best.status = max(stages, key=lambda s: order.get(s, 0))
    return best


def implied_probability(current: float, deal: float, downside: float) -> Optional[float]:
    """Market-implied probability the deal closes, from current = p*deal +
    (1-p)*downside. None if the inputs are degenerate; clamped to [0,1]."""
    if deal is None or current is None or downside is None or deal <= downside:
        return None
    p = (current - downside) / (deal - downside)
    return round(max(0.0, min(1.0, p)), 3)


def build_view(catalyst: Catalyst, current_price: Optional[float],
               news: Optional[List[NewsItem]] = None,
               break_drop: float = _DEFAULT_BREAK_DROP) -> CatalystView:
    """Turn a detected deal + current price into the merger-arb overlay."""
    news = news or []
    if catalyst.status == "closed":
        catalyst = Catalyst(kind="none")  # done is not pending
    if catalyst.kind != "pending_acquisition" or not catalyst.deal_price or not current_price:
        return CatalystView(catalyst=catalyst, current_price=current_price, news=news[:5])

    deal = catalyst.deal_price
    downside = round(current_price * (1 - break_drop), 2)
    upside = round(deal / current_price - 1, 4)
    down = round(downside / current_price - 1, 4)
    p = implied_probability(current_price, deal, downside)

    status_note = {
        "shareholder_approved": "Shareholders have approved; regulatory/closing approval is the main remaining risk.",
        "regulatory_pending": "Awaiting regulatory/closing approval — the key remaining risk.",
        "announced": "A definitive agreement is reported — deal-completion risk applies.",
        "in_talks": "Early stage — takeover interest/bid reported but not a signed deal, so treat the price as indicative and the odds as lower.",
        "none": "",
    }.get(catalyst.status, "")

    cash = "cash " if catalyst.cash else ""
    parts = [
        f"Special situation: pending {cash}acquisition at ${deal:.2f}/share "
        f"({upside:+.0%} vs current ${current_price:.2f}; ~{down:+.0%} to an estimated "
        f"${downside:.2f} break price)."
    ]
    if status_note:
        parts.append(status_note)
    if p is not None:
        parts.append(
            f"At today's price the market implies ~{p:.0%} odds the deal closes — "
            f"a buy if you believe approval is more likely than that, a pass if less. "
            f"This merger-arb setup, not the fundamentals, should drive the decision."
        )
    return CatalystView(
        catalyst=catalyst,
        current_price=current_price,
        upside_pct=upside,
        downside_pct=down,
        downside_price=downside,
        implied_close_prob=p,
        assessment=" ".join(parts),
        news=news[:5],
    )
