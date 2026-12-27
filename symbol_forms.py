"""How each price source spells a share class (2026-12-27).

People write Berkshire's B shares as BRK-B or BRK.B. The price feed and the
filings feeds know BRK.B; Yahoo knows only BRK-B. The site's look-ups pass the
dotted form to Python (server/marketSymbols.ts toProviderSymbol), so a page's
Yahoo reads for such a name came back empty.

page_yahoo_symbols() is called only by the command-line page reads (the
__main__ blocks of analyze.py and insights.py). The bot's scan
(`--mode=scan`) and the daemon never call it, so what the bot reads is unchanged.
"""
import re

_CLASS = re.compile(r"^([A-Z]+)\.([A-Z])$")


def yahoo_symbol(symbol):
    """BRK.B to BRK-B. Anything but one class letter after the dot is left alone."""
    return _CLASS.sub(r"\1-\2", symbol) if isinstance(symbol, str) else symbol


def page_yahoo_symbols(yf):
    """Make this process's yf.Ticker spell share classes Yahoo's way."""
    ticker = yf.Ticker
    if getattr(ticker, "_share_classes", False):
        return

    def spelled(symbol, *args, **kwargs):
        return ticker(yahoo_symbol(symbol), *args, **kwargs)

    spelled._share_classes = True
    yf.Ticker = spelled
