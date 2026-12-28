// What each API address returns, in a sentence or two (2026-12-28). The
// server's own description is a working note: field rules a developer needs,
// mixed with test names, file paths and dates of internal decisions. The page
// leads with these and keeps the server's full text one press away.
// endpointWords.test.ts reads the real list, so a new address needs a line.
import { stripPictographs } from "./tradeWords";

const WORDS: Record<string, string> = {
  "tracks/:kind/:id": "The recent track of one aircraft, ship or train, from positions we recorded ourselves since July 3, 2026.",
  "stats/portdwell": "How long ships stay at nine ports we check: finished visits, ships in port now, typical stays and unusually long ones.",
  "stats/shadow": "Counts of ships that stopped sending their position, changed identity, or waited where ships often swap cargo at sea.",
  "stats/archive": "How much we have recorded: number of sources, samples and days.",
  "replay/window": "What we hold for a stretch of time and an area: the links to each layer's data, the hours we have, and the gaps.",
  "disruptions": "Unusual events in our own records: GPS trouble, a drop in ships through a strait, and FAA ground stops and delay programs. It says what happened, not why.",
  "graph": "How companies, insiders, ships, ports and facilities are linked, from filings and port calls. Ask for one entity to see what is around it.",
  "stats/plant-operations": "Power made and hours run at each Texas power plant, from the EPA's own quarterly reports.",
  "stats/secftd": "The largest failed stock deliveries on the newest date the SEC has published. The SEC publishes these about three to four weeks late.",
  "stats/midas": "How each stock trades: hidden orders, odd lots and cancelled orders. The SEC publishes this by quarter, several months late.",
  "stats/occ-volume": "Options traded each day in the most active stocks and funds, split into calls and puts for customers and market makers.",
  "data/earnings-language": "The newest earnings press releases filed with the SEC, with the full text, the ticker and the filing time.",
  "data/earnings-language-history": "Earnings press releases filed since July 4, 2026, in pages of whole days.",
  "data/appstore-rankings": "App Store chart positions and rating counts for 16 consumer apps in the US, the UK and Canada, every day.",
  "data/appstore-rankings-history": "The App Store positions we have saved, day by day, for all the apps or for one ticker.",
  "data/github-activity": "Weekly software activity on GitHub at 15 companies: merged changes, commits and how many people took part.",
  "data/github-activity-history": "The GitHub activity we have saved, week by week, for all the companies or for one ticker.",
  "data/crop-conditions": "This week's US corn and soybean condition ratings from the USDA, during the growing season.",
  "data/crop-conditions-history": "The corn and soybean ratings we have saved, week by week.",
  "stats/vix-term-structure": "Cboe's volatility indexes from one day to six months, with the last 30 days and two ratios between them.",
  "stats/nrc-reactor-status": "How much power each US nuclear reactor runs at, as a share of its full power, every day.",
  "data/13f-holdings": "The newest holdings reports from large investors. Managers with more than 250 positions come as a summary only.",
  "data/13f-holdings-history": "Holdings reports we have saved since July 5, 2026, by the day we saved them or the day they were filed.",
  "stats/eu-macro": "Five European figures: the euro against the dollar, the overnight rate, the central bank's balance sheet, industrial output and the German 10-year yield.",
  "stats/fred-macro": "Twenty-eight US figures from the Federal Reserve and the government, such as interest rates, jobless claims, inflation and money supply.",
  "data/bank-failures": "The newest US bank failures from the FDIC, with the bank's size and the expected cost.",
  "data/clinical-trials": "What changed in company drug trials in the last 14 days: finish dates that moved, new statuses and new trials.",
  "data/fda-events": "Newly approved drugs and announced FDA advisory meetings. Decision dates for pending drugs are not public, so they are not here.",
  "data/treasury-auctions": "Results of US Treasury auctions in the last 30 days: rate, demand and who bought.",
  "data/gnss-integrity-signal": "How often aircraft over the southern Baltic lose a reliable GPS position, compared with a normal area. It is one of our two tested signals, and it is not a trading rule.",
  "data/dtcc-swaps": "The largest reported equity swaps on US stocks and funds on the newest published day.",
  "data/fleet-utilization": "Flights and hours flown each week by company-owned aircraft, by registered owner. Hours are a minimum, because we don't see every flight.",
  "data/insider": "The newest trades by company insiders, as filed with the SEC.",
  "data/insider-history": "Insider trades we have saved since July 4, 2026, by the day we saved them or the day they were filed.",
  "data/attention": "Daily Wikipedia page views for 23 companies.",
  "data/attention-history": "The Wikipedia page views we have saved, day by day, for all the companies or for one ticker.",
  "data/wiki-attention-signal": "Companies whose Wikipedia page is being read far more than usual. In our test, more trading volume followed for smaller companies, but no price direction. It is one of our two tested signals, and it is not a trading rule.",
  "data/border-waits": "Waiting times at US land borders for trucks and cars, updated every hour.",
  "data/fmcsa-oos": "Trucking companies ordered off the road in the last 45 days, with the order's status.",
  "data/rail-traffic": "Weekly carloads at the largest North American railroads, by type of cargo, against the week before.",
  "data/dts": "Money into and out of the US Treasury on the newest business day, by category.",
  "data/tff": "Who holds which side of financial futures, by type of trader. The CFTC publishes it every Friday, as of Tuesday.",
  "data/cot": "Who holds which side of commodity futures, by type of trader. The CFTC publishes it every Friday, as of Tuesday.",
  "data/cot-history": "The commodity futures reports we have saved, week by week. Search for a market or ask for one by its code.",
  "data/contracts": "The newest US government contract awards of $25,000 and up, with the winner's ticker when the match is certain.",
  "data/short-volume": "The share of each day's trading that was sold short, for all trades reported to FINRA and for the stocks with the highest share. It is not short interest.",
  "data/short-volume-history": "The daily short-sale share we have saved, for the market or for one ticker.",
  "data/short-interest": "Shares sold short and not yet bought back, published twice a month, and stocks with lasting delivery failures.",
  "data/ats-summary": "Trading in private venues, also called dark pools: weekly and monthly volume by stock, and the largest venues.",
  "data/methane-plumes": "Methane clouds seen from satellites, with the nearest oil, gas or coal site we know of. Near a site does not mean the site caused it.",
  "data/coal-terminals": "521 coal ports worldwide, with status, capacity and owner.",
  "data/coal-mine-features": "Mapped coal mine boundaries, vents and other mine structures, with the mine's owner.",
  "data/iron-ore-mines": "949 iron ore mines worldwide, with status, production, capacity and owner.",
  "data/chemicals": "868 chemical plants worldwide, with what they make, what they make it from and who owns them.",
  "data/iron-steel-plants": "1,293 iron and steel plants worldwide, with their furnaces, capacity, dates and owner.",
  "data/lng-shipyards": "The 32 shipyards that built the world's liquefied gas carriers, with how many each built. These are the yards, not where the ships are now.",
  "data/steel-raw-materials": "Each country's mining and use of steelmaking coal and iron ore.",
  "data/jodi-oil-stocks": "Each country's crude oil in storage, from its latest report, and the change since the one before.",
  "data/un-comtrade": "US trade in goods with six partners: imports, exports and the balance.",
  "data/flight-restrictions-history": "Temporary US flight restrictions that appeared on or left the FAA's list since November 22, 2026. Not for flight planning.",
  "signals": "The signals that passed our statistical test, what each one measures and its newest reading. None of them is a trading rule.",
  "meta": "This list, as data.",
};

/** Words that only the working notes use. */
export const WORKING_WORDS = /\bgate|ladder|killed|\bRAW\b|pre-?registered|bonferroni|research\/|datacore|scripts\/|server\/|\.(md|ts|py|json)\b|\broot\b|resell|posture|poll\b|cache|_key\b/i;

const key = (path: string): string => path.replace(/^\/api\/v1\//, "");

/** The plain line for an address; an address nobody described yet shows the server's first sentence. */
export function endpointLine(path: string, serverText: string): string {
  return WORDS[key(path)] ?? `${stripPictographs(serverText).split(/\.\s/)[0].replace(/\.$/, "")}.`;
}

/** The address has a line written for it. */
export const isDescribed = (path: string): boolean => key(path) in WORDS;

/** True when the server's text says more than the line above it. */
export const hasFullNotes = (path: string, serverText: string): boolean => isDescribed(path) && serverText.length > 60;

/** "tank-fill readings (… internal reasons …)" as a visitor reads it. */
export function comingLine(text: string): string {
  const name = stripPictographs(text).replace(/\s*\([^)]*\)/g, "").trim();
  return name ? `${name.charAt(0).toUpperCase()}${name.slice(1)}. Still being tested.` : "";
}
