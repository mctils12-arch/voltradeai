// Addresses a person can send: /data/treasury-auctions, /trade/options/AAPL,
// /map. The app itself lives behind "/app#…", and a server never sees what
// follows the "#", so every one of its pages shared the same title and preview
// (site review 2026-12-28). These addresses name the page to the server and to
// search engines, and open the same page of the app.

export interface LinkedPage { name: string; about: string }

/** The /data pages, by the id in their address. The name is the page's own heading. */
export const DATA_PAGES: Readonly<Record<string, LinkedPage>> = {
  filings: { name: "Insider trades (SEC Form 4)", about: "Trades that company insiders reported to the SEC, shown as filed." },
  filings13f: { name: "What big investors hold (SEC 13F)", about: "Holdings that large investment managers reported to the SEC, shown as filed." },
  earnings: { name: "Company earnings releases (SEC 8-K, Item 2.02)", about: "Earnings releases that companies filed with the SEC, shown as filed." },
  "xbrl-fundamentals": { name: "Company fundamentals, as filed with the SEC", about: "What companies reported in their own quarterly and annual filings." },
  "short-volume": { name: "Short-sale volume (FINRA)", about: "The share of each day's volume that was sold short. This is not short interest." },
  "short-interest": { name: "Short interest and late deliveries (FINRA)", about: "How many shares of each stock are sold short, counted twice a month, and stocks whose sales keep failing to settle." },
  ftd: { name: "Fails to deliver (SEC)", about: "Shares that were sold but not delivered on time." },
  "ats-summary": { name: "Off-exchange trading volume (FINRA)", about: "Which stocks traded most away from the exchanges, and which venues handled the most large trades." },
  midas: { name: "How small stocks trade (SEC MIDAS)", about: "Cancelled, hidden and odd-lot trading by stock. The SEC releases one file a quarter, several months late." },
  "occ-volume": { name: "Options volume by who traded (OCC)", about: "Contracts cleared in one trading day, published the night after." },
  "dtcc-swaps": { name: "Equity swap reports (DTCC)", about: "Privately traded swaps on US stocks and funds, as reported to regulators." },
  "vix-term-structure": { name: "Expected volatility by time frame (Cboe)", about: "How large a swing options prices expect in the S&P 500, from one day to six months ahead." },
  cot: { name: "Futures positions by trader type (CFTC)", about: "Who holds futures contracts, from the CFTC's weekly Commitments of Traders report." },
  tff: { name: "Financial futures: who holds what (CFTC)", about: "Positions of dealers and leveraged funds in stock index, interest rate and currency futures." },
  "treasury-auctions": { name: "US Treasury auctions", about: "How much demand each sale of government debt drew, and who bought it." },
  "treasury-dts": { name: "Treasury daily statement", about: "Money in and out of the US government's cash account." },
  "fred-macro": { name: "US economy: key figures (FRED)", about: "Interest rates, jobs, inflation, activity, money and oil, from the Federal Reserve Bank of St. Louis." },
  "eu-macro": { name: "European economy: key figures", about: "The euro against the dollar, the overnight interest rate, the central bank's balance sheet, factory output and the German 10-year bond yield." },
  "bank-failures": { name: "US bank failures", about: "The most recent US banks to fail or need FDIC help, newest first." },
  contracts: { name: "Federal contract awards", about: "Contracts and changes to contracts of $25,000 or more." },
  attention: { name: "Company attention on Wikipedia", about: "How many people read each company's Wikipedia article each day." },
  "wiki-attention-signal": { name: "Wikipedia attention and trading volume", about: "Companies that suddenly many more people read about on Wikipedia." },
  "github-activity": { name: "GitHub activity of software companies", about: "Code changes published each week by listed software companies." },
  "appstore-rankings": { name: "App Store rankings for well-known consumer apps", about: "Daily US chart position and star rating for the apps of listed companies." },
  "fda-events": { name: "FDA meetings and drug approvals", about: "Upcoming meetings where outside experts advise the FDA on a drug or device, and approvals from the last 30 days." },
  "clinical-trials": { name: "Clinical trial date changes", about: "Company drug trials whose expected finish date or status changed in the last 14 days." },
  "vehicle-complaints": { name: "Vehicle complaints", about: "Safety complaints that drivers filed with the US regulator, NHTSA." },
  "fmcsa-oos": { name: "Truck and bus companies ordered off the road (FMCSA)", about: "Out-of-service orders issued in the last 45 days. Such an order bars a company from operating." },
  "crop-conditions": { name: "Crop conditions (USDA)", about: "How US corn and soybean fields are rated each week during the growing season." },
  drought: { name: "Drought severity (U.S. Drought Monitor)", about: "How much of the lower 48 states and eight farm states is in drought, updated weekly." },
  imports: { name: "US port imports by month", about: "What each port brought in, by value and by container weight." },
  "un-comtrade": { name: "US goods trade by partner (UN Comtrade)", about: "Monthly US imports and exports with major partners." },
  "port-dwell": { name: "Port calls and how long ships stay", about: "Which ports ships called at and how long they stayed, from the position signals that ships send." },
  "rail-traffic": { name: "Rail carloads by week, large US railroads", about: "Carloads as the railroads report them to their regulator." },
  "fleet-utilization": { name: "How much company aircraft fly", about: "Flights and hours in the air for company fleets, from saved aircraft positions and the FAA registry." },
  "grid-demand": { name: "Electric grid demand (EIA)", about: "Hourly electricity demand by grid operator, published by the EIA one to two hours later." },
  "grid-generation": { name: "Electric grid generation by fuel (EIA)", about: "Hourly electricity generated from each fuel, as the EIA publishes it." },
  "grid-stress": { name: "Grid stress, Texas (ERCOT)", about: "How busy the Texas grid is for the time of year." },
  "eu-power": { name: "Power in Europe", about: "How much power eight countries use and what makes it, and the price set a day ahead in 17 price areas." },
  "plant-operations": { name: "Power plant output, Texas (EPA)", about: "Electricity each plant generated in one quarter, as its owner reports it to the EPA." },
  "nrc-reactor-status": { name: "Nuclear reactor status (NRC daily report)", about: "How close to full power each US nuclear plant is running." },
  "jodi-oil-stocks": { name: "World oil stocks by country (JODI)", about: "Oil in storage at the end of the month, in thousand barrels, as countries report it." },
  "methane-hotspots": { name: "Methane hotspots: plumes seen near each site", about: "Methane plumes seen by satellite, grouped by the nearest known mine or oil and gas site." },
  "fires-near-facilities": { name: "Facilities near active fires (NASA FIRMS)", about: "Which of the sites we track have a fire seen by satellite nearby." },
  "plants-under-alerts": { name: "Power plants under weather warnings", about: "US power plants inside an active warning area of the National Weather Service." },
  "facility-events": { name: "Media events near tracked facilities", about: "News articles from the last 48 hours that mention protests, strikes or violence in the area around the sites we track." },
  "air-quality": { name: "Air quality at strategic sites", about: "Recent air readings at the ports, hubs and mills we track." },
  "gnss-integrity": { name: "GPS interference over the Baltic Sea", about: "Aircraft that lost GPS accuracy near Gdańsk and Gotland, from the signals they send." },
  graph: { name: "Everything Graph", about: "How companies, their insiders, power plants, ports and ships are connected." },
  "validated-signals": { name: "Signals", about: "Patterns that held up when we tested them on past data. None of them is a trading rule." },
  signals: { name: "Signal strength", about: "What we tested, how it came out, and what failed." },
  streams: { name: "Data sources", about: "Every data source we record, and how fresh it is." },
  quality: { name: "Data quality", about: "How fresh our data is, how much of it we have checked, and how much we hold." },
  "pipeline-health": { name: "Service status", about: "How well our server, its data feeds and its scheduled jobs have been running." },
};

export interface TradePageLink extends LinkedPage { /** where the app keeps it, after "#/" */ at: string; /** shows nothing without a symbol */ needsSymbol?: true }

/** The sections of the Trade page, by the word in their address. */
export const TRADE_PAGES: Readonly<Record<string, TradePageLink>> = {
  options: { name: "Options", at: "analyze/options", needsSymbol: true, about: "Implied and realized volatility, option positioning and ranked spreads for one stock. Information, not advice." },
  fundamentals: { name: "Fundamentals", at: "analyze/fundamentals", needsSymbol: true, about: "Price, valuation and the reported figures of one company." },
  earnings: { name: "Earnings", at: "analyze/earnings", needsSymbol: true, about: "Past earnings, how the stock moved after them, and how the news reads." },
  research: { name: "Research", at: "research", needsSymbol: true, about: "One company read in six weighted parts, with the filings behind it. Information, not advice." },
  "smart-money": { name: "Smart money", at: "analyze/smart-money", needsSymbol: true, about: "Insiders, institutions and options flow for one stock." },
  structure: { name: "Structure", at: "analyze/structure", needsSymbol: true, about: "Float, short interest, support and resistance for one stock." },
  etf: { name: "ETF builder", at: "analyze/etf-builder", needsSymbol: true, about: "What a fund holds, what it costs, and what holding its stocks yourself would take." },
  news: { name: "Market news", at: "news", about: "Market headlines, or those of one company." },
  plan: { name: "Trade plan", at: "planner", about: "Work out the size, the stop and the target of a trade before you place it. Information, not advice." },
  taxes: { name: "Tax estimator", at: "taxes", about: "What a sale would add to a US federal and state tax bill, with the holding period and wash sales counted. An estimate, not tax advice." },
  screener: { name: "Screener", at: "scanner", about: "The market's stocks, sorted and filtered." },
  watchlist: { name: "Watchlist", at: "watchlist", about: "The stocks you follow, with their latest prices." },
};

export const MAP_PAGE: LinkedPage = { name: "Live map", about: "The world on one live 3D map: aircraft, ships, satellites, power, weather and more. You need an account, and some features are free." };

// the same shape lib/activeTicker.ts accepts
const SYMBOL = /^[A-Z][A-Z0-9.\-]{0,9}$/;
const symbolOf = (s: string): string | null => {
  let t = s;
  try { t = decodeURIComponent(s); } catch (err) { if (!(err instanceof URIError)) throw err; return null; } // a broken escape is no symbol
  t = t.trim().toUpperCase();
  return SYMBOL.test(t) ? t : null;
};

export interface Opened extends LinkedPage { /** the app's own address */ to: string; /** the short address, written one way */ short: string; /** the page itself, whatever its symbol */ page: string; sym: string | null }

/** What a short address opens; null when it is none. */
export function openShortLink(pathname: string): Opened | null {
  const [root = "", id = "", s, more] = pathname.replace(/^\/+|\/+$/g, "").split("/");
  if (more !== undefined) return null;
  if (root === "map" && !id) return { ...MAP_PAGE, to: "/app#/data", short: "/map", page: "/map", sym: null };
  if (root === "data" && s === undefined && Object.hasOwn(DATA_PAGES, id)) {
    return { ...DATA_PAGES[id], to: `/app#/data/${id}`, short: `/data/${id}`, page: `/data/${id}`, sym: null };
  }
  if (root !== "trade" || !Object.hasOwn(TRADE_PAGES, id)) return null;
  const p = TRADE_PAGES[id], page = `/trade/${id}`;
  if (s === undefined) return { name: p.name, about: p.about, to: `/app#/${p.at}`, short: page, page, sym: null };
  const sym = symbolOf(s);
  return sym ? { name: `${sym} · ${p.name}`, about: p.about, to: `/app#/${p.at}/${sym}`, short: `${page}/${sym}`, page, sym } : null;
}

/** The short address of what the app has open ("#/data/drought", "#/research/AAPL"); null for a page that has none. */
export function shortLinkFor(hash: string): string | null {
  const at = hash.replace(/^#?\/?/, "").replace(/\/+$/, "");
  if (at === "data") return "/map";
  const data = /^data\/([^/?]+)$/.exec(at)?.[1];
  if (data) return Object.hasOwn(DATA_PAGES, data) ? `/data/${data}` : null;
  for (const [id, p] of Object.entries(TRADE_PAGES)) {
    if (at === p.at) return `/trade/${id}`;
    if (at.startsWith(`${p.at}/`)) {
      const sym = symbolOf(at.slice(p.at.length + 1));
      return sym ? `/trade/${id}/${sym}` : null;
    }
  }
  return null;
}

/** Every short address whose page shows something as it opens. They need an account, so the site map leaves them out. */
export const listedShortLinks = (): string[] => [
  "/map",
  ...Object.keys(DATA_PAGES).map((id) => `/data/${id}`),
  ...Object.entries(TRADE_PAGES).filter(([id, p]) => !p.needsSymbol && id !== "watchlist").map(([id]) => `/trade/${id}`),
];
