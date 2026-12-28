"""
AlphaDesk — standalone tax estimator (capital gains + income aware).

A real, account-aware estimate of the US tax on a year's realized trades, given
the user's filing status, state, and ordinary income (W-2 / 1099). It replaces
the old inline "after-tax horizon" toy with a proper engine:

  - Ordinary income (W-2 + 1099 + other) sets the federal bracket, after the
    standard deduction.
  - Short-term gains (held a year or less) stack on top of ordinary income and are
    taxed at ordinary rates; long-term gains (held more than a year) get the preferential
    0 / 15 / 20% rate, stacked above ordinary income.
  - NIIT (3.8%) applies to net investment income above the MAGI threshold.
  - A flat state rate is applied to taxable-account gains (states generally
    don't distinguish ST vs LT).
  - Account type decides whether a gain is taxed at all: taxable accounts are;
    Traditional IRA/401k are tax-DEFERRED (no tax on realization); Roth and HSA
    are tax-FREE. So a winner inside a Roth costs $0 today.
  - Wash sales: a loss in a taxable account with the same symbol bought within
    30 days either way moves into the cost of the new shares, or is lost when
    those are in an IRA, 401(k) or HSA.
  - Only sales in the tax year count, and what the standard deduction has left
    after ordinary income comes off the gains.

Checked 2026-12-28 against Rev. Proc. 2025-32 (2026 brackets, capital gain
limits, standard deduction), Pub. 550 and 26 CFR 1.1091-1 (wash sales),
Rev. Rul. 2008-5 (a rebuy in an IRA) and SSA's 2026 wage base.

IMPORTANT — accuracy + honesty:
Bracket/threshold tables below are TAX YEAR 2026 values (Rev. Proc.
2025-32). Verify against IRS guidance for your filing year. This is an
ESTIMATE for planning/education, not tax advice or a filed return. Self-employment
tax on 1099 income is estimated separately and flagged as approximate.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import List, Optional, Tuple

TAX_YEAR = 2026

# ---- 2026 federal ordinary-income brackets (taxable income, marginal) ------ #
# (lower_bound, rate); each rate applies to income above its bound up to the next.
_ORDINARY = {
    "single": [(0, .10), (12400, .12), (50400, .22), (105700, .24),
               (201775, .32), (256225, .35), (640600, .37)],
    "mfj":    [(0, .10), (24800, .12), (100800, .22), (211400, .24),
               (403550, .32), (512450, .35), (768700, .37)],
    "hoh":    [(0, .10), (17700, .12), (67450, .22), (105700, .24),
               (201750, .32), (256200, .35), (640600, .37)],
    "mfs":    [(0, .10), (12400, .12), (50400, .22), (105700, .24),
               (201775, .32), (256225, .35), (384350, .37)],
}

# ---- 2026 long-term cap-gains thresholds (0% up to a, 15% up to b, else 20%) #
_LTCG = {
    "single": (49450, 545500),
    "mfj":    (98900, 613700),
    "hoh":    (66200, 579600),
    "mfs":    (49450, 306850),
}

# ---- 2026 standard deduction ---------------------------------------------- #
_STD_DEDUCTION = {"single": 16100, "mfj": 32200, "hoh": 24150, "mfs": 16100}

# ---- Net capital loss deductible against other income in one year --------- #
_LOSS_LIMIT = {"single": 3000, "mfj": 3000, "hoh": 3000, "mfs": 1500}

# ---- NIIT (3.8% surtax) MAGI thresholds ----------------------------------- #
_NIIT_THRESHOLD = {"single": 200000, "hoh": 200000, "mfj": 250000, "mfs": 125000}
_NIIT_RATE = 0.038

# ---- Self-employment tax (rough) ------------------------------------------ #
_SS_WAGE_BASE = 184500      # 2026 Social Security wage base
_SE_RATE_SS = 0.124         # 12.4% OASDI
_SE_RATE_MED = 0.029        # 2.9% Medicare
_SE_NET_FACTOR = 0.9235     # net earnings adjustment
_SE_MINIMUM = 400           # net earnings below this owe no self-employment tax

# Account types that shelter gains from current tax.
_DEFERRED = {"traditional_ira", "traditional_401k", "sep_ira", "simple_ira"}
_TAXFREE = {"roth_ira", "roth_401k", "hsa"}
TAXABLE = "taxable"


def normalize_status(s: str) -> str:
    s = (s or "").strip().lower().replace(" ", "_")
    aliases = {
        "married": "mfj", "married_joint": "mfj", "married_filing_jointly": "mfj",
        "joint": "mfj", "married_separate": "mfs", "married_filing_separately": "mfs",
        "head_of_household": "hoh", "head": "hoh",
    }
    s = aliases.get(s, s)
    return s if s in _ORDINARY else "single"


@dataclass
class Trade:
    symbol: str
    proceeds: float                 # total sale proceeds
    cost_basis: float               # total cost basis
    buy_date: str = ""              # ISO yyyy-mm-dd
    sell_date: str = ""             # ISO yyyy-mm-dd; blank = still open (ignored)
    account: str = TAXABLE          # taxable / roth_ira / traditional_401k / hsa ...

    @property
    def gain(self) -> float:
        return round(self.proceeds - self.cost_basis, 2)

    @property
    def holding_days(self) -> Optional[int]:
        if not self.buy_date or not self.sell_date:
            return None
        try:
            b = date.fromisoformat(self.buy_date)
            s = date.fromisoformat(self.sell_date)
            return (s - b).days
        except ValueError:
            return None

    @property
    def is_long_term(self) -> bool:
        """Held more than one year. The count starts the day after the purchase, so a
        leap day makes it 366 days, not 365."""
        if self.holding_days is None:
            return False
        first = date.fromisoformat(self.buy_date) + timedelta(days=1)
        try:
            from_day = first.replace(year=first.year + 1)
        except ValueError:  # Feb 29 has no anniversary next year
            from_day = date(first.year + 1, 3, 1)
        return date.fromisoformat(self.sell_date) >= from_day


@dataclass
class TaxProfile:
    filing_status: str = "single"
    w2_income: float = 0.0
    income_1099: float = 0.0        # self-employment / contractor income
    other_income: float = 0.0       # interest, non-qualified dividends, etc.
    state_rate: float = 0.0         # flat effective state rate on gains, 0..1
    state: str = ""                 # label only


@dataclass
class TaxResult:
    tax_year: int
    filing_status: str
    # income
    ordinary_income: float
    taxable_ordinary_income: float
    marginal_rate: float
    # realized gains (taxable accounts only)
    short_term_gain: float
    long_term_gain: float
    sheltered_gain: float           # gains inside IRA/Roth/HSA (untaxed now)
    wash_sale_disallowed: float
    # tax line items
    federal_st_tax: float           # incremental fed tax on ST gains
    federal_lt_tax: float           # fed tax on LT gains (0/15/20 stacked)
    niit: float
    state_tax: float
    se_tax: float
    total_tax: float                # tax attributable to the trades (ST+LT+NIIT+state)
    effective_rate_on_gains: float  # total_tax / net taxable gain
    after_tax_gain: float
    notes: List[str] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)


def _progressive_tax(income: float, status: str) -> float:
    """Federal ordinary income tax on `income` using the bracket table."""
    if income <= 0:
        return 0.0
    brackets = _ORDINARY[status]
    tax = 0.0
    for i, (lo, rate) in enumerate(brackets):
        hi = brackets[i + 1][0] if i + 1 < len(brackets) else float("inf")
        if income > lo:
            tax += (min(income, hi) - lo) * rate
        else:
            break
    return round(tax, 2)


def marginal_rate(income: float, status: str) -> float:
    if income <= 0:
        return _ORDINARY[status][0][1]
    brackets = _ORDINARY[status]
    rate = brackets[0][1]
    for lo, r in brackets:
        if income > lo:
            rate = r
    return rate


def _ltcg_tax(ordinary_taxable: float, lt_gain: float, status: str) -> float:
    """LT gains stacked on top of ordinary taxable income, taxed 0/15/20%."""
    if lt_gain <= 0:
        return 0.0
    a, b = _LTCG[status]
    lo = max(ordinary_taxable, 0.0)
    hi = lo + lt_gain
    tax = 0.0
    # 0% band
    band0 = max(0.0, min(hi, a) - lo)
    # 15% band
    band15 = max(0.0, min(hi, b) - max(lo, a))
    # 20% band
    band20 = max(0.0, hi - max(lo, b))
    tax = band15 * 0.15 + band20 * 0.20
    return round(tax, 2)


def _day(iso: str) -> Optional[date]:
    try:
        return date.fromisoformat(iso) if iso else None
    except ValueError:
        return None


def _same_stock(a: Trade, b: Trade) -> bool:
    """A trade with no symbol is never matched: two blanks are not one stock."""
    x, y = a.symbol.strip().upper(), b.symbol.strip().upper()
    return bool(x) and x not in {"-", "\u2014"} and x == y


def _replacement_for(i: int, trades: List[Trade], taken: set) -> Optional[int]:
    """The purchase that makes trade i's loss a wash sale, or None.

    26 CFR 1.1091-1: the same stock bought from 30 days before to 30 days after
    the sale, earliest purchase first, and one purchase answers for one loss
    only. Shares bought together with the ones sold are the rest of that
    position (Rev. Rul. 56-602), and shares already sold by then are gone, so
    neither is a replacement. Trades carry no share counts, so one purchase is
    taken to replace the whole lot.
    """
    t = trades[i]
    sold = _day(t.sell_date)
    if sold is None:
        return None
    found = []
    for j, u in enumerate(trades):
        bought = _day(u.buy_date)
        if j == i or j in taken or bought is None or not _same_stock(t, u):
            continue
        if abs((bought - sold).days) > 30:
            continue
        if u.buy_date == t.buy_date and u.account == t.account:
            continue
        gone = _day(u.sell_date)
        if bought <= sold and gone is not None and gone <= sold:
            continue
        found.append((bought, j))
    return min(found)[1] if found else None


def apply_wash_sales(trades: List[Trade]) -> Tuple[List[Trade], List[Tuple[int, int, float]]]:
    """Trades with every wash-sale loss moved, and what moved: (loser, replacement, loss).

    The loser's loss becomes 0. In a taxable account the loss is added to the
    replacement's cost and the time held is added to its time held (Pub. 550);
    in an IRA, 401(k) or HSA it is lost (Rev. Rul. 2008-5). Losses are taken in
    the order they were sold, so a loss can move on through a chain of rebuys.
    """
    out = [replace(t) for t in trades]
    moved: List[Tuple[int, int, float]] = []
    taken: set = set()
    order = sorted((i for i, t in enumerate(out) if _day(t.sell_date)),
                   key=lambda i: (out[i].sell_date, out[i].buy_date))
    for i in order:
        t = out[i]
        if t.account != TAXABLE or t.gain >= 0:
            continue
        j = _replacement_for(i, trades, taken)
        if j is None:
            continue
        taken.add(j)
        loss = -t.gain
        moved.append((i, j, loss))
        if out[j].account == TAXABLE:
            held = t.holding_days or 0
            out[j] = replace(out[j], cost_basis=round(out[j].cost_basis + loss, 2),
                             buy_date=(_day(out[j].buy_date) - timedelta(days=held)).isoformat())
        out[i] = replace(t, cost_basis=t.proceeds)
    return out, moved


def detect_wash_sales(trades: List[Trade]) -> List[int]:
    """Indices of the trades whose loss is a wash sale."""
    return sorted(i for i, _j, _loss in apply_wash_sales(trades)[1])


def _wash_words(moved: List[Tuple[int, int, float]], trades: List[Trade]) -> str:
    """What happened to the wash-sale losses, in plain words."""
    lost = sum(x for _i, j, x in moved if trades[j].account != TAXABLE)
    held = sum(x for _i, j, x in moved if trades[j].account == TAXABLE and not trades[j].sell_date)
    later = sum(x for _i, j, x in moved if trades[j].account == TAXABLE and trades[j].sell_date)
    total = lost + held + later
    n = len(moved)
    out = [f"{n} possible wash sale{'' if n == 1 else 's'}: ${total:,.0f} of losses did not count when sold,"
           " because the same stock was bought within 30 days."]
    if later:
        out.append(f"${later:,.0f} was added to the cost of the shares bought in their place, so it counts when those were sold.")
    if held:
        out.append(f"${held:,.0f} is added to the cost of the shares you still hold, so it counts when you sell them.")
    if lost:
        out.append(f"${lost:,.0f} is lost for good, because the new shares are in a retirement or health account.")
    out.append("This takes each rebuy to replace the whole lot sold.")
    return " ".join(out)


def estimate(profile: TaxProfile, trades: List[Trade],
             disallow_wash_sales: bool = True) -> TaxResult:
    status = normalize_status(profile.filing_status)

    # 1) Ordinary income -> taxable ordinary income (after standard deduction).
    #    What the deduction has left over comes off the gains below.
    ordinary_income = round(profile.w2_income + profile.income_1099 + profile.other_income, 2)
    taxable_ordinary = max(0.0, ordinary_income - _STD_DEDUCTION[status])
    deduction_left = max(0.0, _STD_DEDUCTION[status] - max(0.0, ordinary_income))

    # 2) Realized gains by treatment, for sales in the tax year only. A wash
    #    sale can reach across years, so losses are moved before the year is cut.
    settled, moved = apply_wash_sales(trades) if disallow_wash_sales else (list(trades), [])
    st = lt = sheltered = 0.0
    other_years: List[str] = []
    for t in settled:
        if not t.sell_date:
            continue
        if t.sell_date[:4] != str(TAX_YEAR):
            other_years.append(t.sell_date[:4])
            continue
        g = t.gain
        if t.account != TAXABLE:
            sheltered += g
        elif t.is_long_term:
            lt += g
        else:
            st += g
    st, lt, sheltered = round(st, 2), round(lt, 2), round(sheltered, 2)
    this_year = [(i, j, loss) for i, j, loss in moved if trades[i].sell_date[:4] == str(TAX_YEAR)]
    wash_disallowed = -sum(loss for _i, _j, loss in this_year)

    # A loss in one term offsets a gain in the other before anything is taxed
    # (Schedule D). st/lt stay as each term's own result for the breakdown;
    # st_net/lt_net are what is left to tax.
    st_net, lt_net = st, lt
    if st_net < 0 < lt_net:
        lt_net, st_net = max(0.0, round(lt_net + st_net, 2)), min(0.0, round(lt_net + st_net, 2))
    elif lt_net < 0 < st_net:
        st_net, lt_net = max(0.0, round(st_net + lt_net, 2)), min(0.0, round(st_net + lt_net, 2))

    # What is left of the standard deduction comes off short-term gains first,
    # then long-term gains.
    st_taxed = max(0.0, max(st_net, 0.0) - deduction_left)
    lt_taxed = max(0.0, max(lt_net, 0.0) - max(0.0, deduction_left - max(st_net, 0.0)))

    # 3) Federal tax on ST gains = incremental ordinary tax of stacking ST on top.
    #    (ST gains taxed as ordinary income.)
    fed_base = _progressive_tax(taxable_ordinary, status)
    fed_with_st = _progressive_tax(taxable_ordinary + st_taxed, status)
    federal_st_tax = round(max(0.0, fed_with_st - fed_base), 2)

    # 4) Federal tax on LT gains (0/15/20 stacked above ordinary + ST).
    federal_lt_tax = _ltcg_tax(taxable_ordinary + st_taxed, lt_taxed, status)

    # 5) NIIT — 3.8% on lesser of net investment income and MAGI over threshold.
    net_inv_income = max(0.0, st_net) + max(0.0, lt_net)
    magi = ordinary_income + net_inv_income
    over = max(0.0, magi - _NIIT_THRESHOLD[status])
    niit = round(_NIIT_RATE * min(net_inv_income, over), 2)

    # 6) State — flat rate on net taxable gains (ST + LT), not below zero.
    net_taxable_gain = round(st + lt, 2)
    state_tax = round(profile.state_rate * max(0.0, net_taxable_gain), 2)

    # 7) Self-employment tax on 1099 income (rough, flagged). Wages use up the
    #    Social Security base first, and under $400 of net earnings owes nothing.
    se_tax = 0.0
    net_se = profile.income_1099 * _SE_NET_FACTOR
    if net_se >= _SE_MINIMUM:
        ss = min(net_se, max(0.0, _SS_WAGE_BASE - max(0.0, profile.w2_income))) * _SE_RATE_SS
        med = net_se * _SE_RATE_MED
        se_tax = round(ss + med, 2)

    total_tax = round(federal_st_tax + federal_lt_tax + niit + state_tax, 2)
    eff = round(total_tax / net_taxable_gain, 4) if net_taxable_gain > 0 else 0.0
    after_tax_gain = round(net_taxable_gain - total_tax, 2)

    notes = [
        f"Uses {TAX_YEAR} federal brackets. Check them for the year you file.",
        "Estimate for planning/education, not tax advice or a filed return.",
    ]
    if sheltered:
        notes.append(f"${sheltered:,.0f} of gains were inside tax-advantaged accounts (no tax now).")
    if min(st, lt) < 0 < max(st, lt):
        notes.append("Losses in one term were taken off gains in the other before tax.")
    if net_taxable_gain < 0:
        used = min(-net_taxable_gain, _LOSS_LIMIT[status])
        carried = -net_taxable_gain - used
        notes.append(f"Net loss: up to ${used:,.0f} can lower your other income this year"
                     + (f", and ${carried:,.0f} carries over to later years." if carried > 0 else ".")
                     + " That saving is not in the figures above.")
    if profile.state_rate > 0:
        notes.append("State tax uses the one rate you entered on the whole gain. Your own rate may be lower.")
    if deduction_left and (st_net > 0 or lt_net > 0):
        used = min(deduction_left, max(st_net, 0.0) + max(lt_net, 0.0))
        notes.append(f"${used:,.0f} of these gains fell under the standard deduction, so no federal tax was counted on it."
                     + (" No income was entered. Add yours if you had any, because it changes the answer." if ordinary_income <= 0 else ""))
    flags = []
    if other_years:
        n = len(other_years)
        years = " and ".join(sorted(set(other_years)))
        flags.append(f"{n} sale{'' if n == 1 else 's'} from {years} {'is' if n == 1 else 'are'} not in this {TAX_YEAR} estimate.")
    if this_year:
        flags.append(_wash_words(this_year, trades))
    if se_tax:
        flags.append(f"~${se_tax:,.0f} self-employment tax on 1099 income (rough estimate, not in the gains total).")

    return TaxResult(
        tax_year=TAX_YEAR, filing_status=status,
        ordinary_income=ordinary_income, taxable_ordinary_income=round(taxable_ordinary, 2),
        marginal_rate=marginal_rate(taxable_ordinary + st_taxed, status),
        short_term_gain=st, long_term_gain=lt, sheltered_gain=sheltered,
        wash_sale_disallowed=round(wash_disallowed, 2),
        federal_st_tax=federal_st_tax, federal_lt_tax=federal_lt_tax,
        niit=niit, state_tax=state_tax, se_tax=se_tax,
        total_tax=total_tax, effective_rate_on_gains=eff, after_tax_gain=after_tax_gain,
        notes=notes, flags=flags,
    )


# ---- (de)serialization helpers for the CLI/API bridge --------------------- #
def result_to_dict(r: TaxResult) -> dict:
    return {
        "tax_year": r.tax_year, "filing_status": r.filing_status,
        "ordinary_income": r.ordinary_income,
        "taxable_ordinary_income": r.taxable_ordinary_income,
        "marginal_rate": r.marginal_rate,
        "short_term_gain": r.short_term_gain, "long_term_gain": r.long_term_gain,
        "sheltered_gain": r.sheltered_gain, "wash_sale_disallowed": r.wash_sale_disallowed,
        "federal_st_tax": r.federal_st_tax, "federal_lt_tax": r.federal_lt_tax,
        "niit": r.niit, "state_tax": r.state_tax, "se_tax": r.se_tax,
        "total_tax": r.total_tax, "effective_rate_on_gains": r.effective_rate_on_gains,
        "after_tax_gain": r.after_tax_gain, "notes": r.notes, "flags": r.flags,
    }


def estimate_from_payload(payload: dict) -> dict:
    """payload = {profile: {...}, trades: [{...}], disallow_wash_sales?: bool}"""
    p = payload.get("profile", {}) or {}
    profile = TaxProfile(
        filing_status=p.get("filing_status", "single"),
        w2_income=float(p.get("w2_income", 0) or 0),
        income_1099=float(p.get("income_1099", 0) or 0),
        other_income=float(p.get("other_income", 0) or 0),
        state_rate=float(p.get("state_rate", 0) or 0),
        state=p.get("state", ""),
    )
    trades = []
    for t in payload.get("trades", []) or []:
        try:
            trades.append(Trade(
                symbol=str(t.get("symbol", "")).upper(),
                proceeds=float(t.get("proceeds", 0) or 0),
                cost_basis=float(t.get("cost_basis", 0) or 0),
                buy_date=str(t.get("buy_date", "") or ""),
                sell_date=str(t.get("sell_date", "") or ""),
                account=str(t.get("account", TAXABLE) or TAXABLE),
            ))
        except (TypeError, ValueError):
            continue
    disallow = bool(payload.get("disallow_wash_sales", True))
    return result_to_dict(estimate(profile, trades, disallow_wash_sales=disallow))
