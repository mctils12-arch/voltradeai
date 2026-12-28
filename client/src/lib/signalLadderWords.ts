// Plain words for the test record (server/signalLadder.ts, read from
// datacore/signal_ladder.json). That file is the working log: its notes carry
// script names, dates of runs and statistics. A visitor needs the idea and
// what came of it, so each entry is said here in a sentence or two, failures
// included. An entry that has no words here still shows, with a sentence made
// from its status, so nothing on the list is hidden.
//
// When a result in the log changes, change its sentence here. The test beside
// this file fails when an entry has no words, or when a failed test is not
// said to have failed.

export interface Stage { gate: number; name: string; means: string }

/** The five stages, each explained once on the page. */
export const STAGES: readonly Stage[] = [
  { gate: 0, name: "Not tested", means: "The data is collected and shown. We make no claim about it." },
  { gate: 1, name: "Data checked", means: "We compare our copy with a second, independent source to see that it is right." },
  { gate: 2, name: "Pattern tested", means: "We test on past data whether it says something about what happens next. Most ideas end here." },
  { gate: 3, name: "Rule tested", means: "We test whether buying and selling on the pattern makes money after costs." },
  { gate: 4, name: "Size tested", means: "We test how much to buy each time." },
  { gate: 5, name: "Used in trading", means: "We compare the prices we get with the prices we expected." },
];

export interface StatusWords { label: string; cls: "raw" | "pending" | "pass" | "fail" | "killed" }

export const STATUS_WORDS: Record<string, StatusWords> = {
  raw_only: { label: "data only", cls: "raw" },
  gate1_pending: { label: "data check pending", cls: "pending" },
  gate1_pass: { label: "data checked", cls: "pass" },
  gate1_fail: { label: "data check failed", cls: "fail" },
  gate2_pending: { label: "pattern test pending", cls: "pending" },
  gate2_pass: { label: "pattern found", cls: "pass" },
  gate2_fail: { label: "no pattern found", cls: "fail" },
  gate3_pass: { label: "trading rule passed", cls: "pass" },
  gate4_pass: { label: "position size passed", cls: "pass" },
  gate5_pass: { label: "used in trading", cls: "pass" },
  killed: { label: "tested and dropped", cls: "killed" },
};
export const statusWords = (status: string): StatusWords => STATUS_WORDS[status] ?? { label: "status unknown", cls: "pending" };

const STATUS_SENTENCE: Record<string, string> = {
  raw_only: "We show the data as it is. We have not tested whether it predicts anything.",
  gate1_pending: "We are still checking the data against a second source.",
  gate1_pass: "The data matched a second source. We have not finished testing whether it predicts anything.",
  gate1_fail: "The data did not match a second source, so we went no further.",
  gate2_pending: "The data is checked. The test of whether it predicts anything is not finished.",
  gate2_pass: "The pattern held up on past data. That is not a trading rule.",
  gate2_fail: "We tested whether it predicts anything. It did not.",
  gate3_pass: "A trading rule on this pattern held up on past data.",
  gate4_pass: "A trading rule and its position size held up on past data.",
  gate5_pass: "It is used in trading.",
  killed: "We tested the idea and dropped it. It did not hold up.",
};

export interface EntryWords { name: string; result: string }

export const ENTRY_WORDS: Record<string, EntryWords> = {
  grid_vision_tower_detector: { name: "Finding power towers in satellite pictures", result: "Our image model did not find towers well enough in places it had not seen. We use the government's own map of the grid instead." },
  hifld_power_grid_vector: { name: "US power lines, substations and plants", result: "Official government map data, shown as it is. We make no forecast from it." },
  sec_form4_insider_clustering: { name: "Company insiders buying or selling together", result: "We tested both directions. Stocks did not move the way the idea said, and over 60 days they moved the other way." },
  sec_form4_bulk_archive: { name: "Record of insider trades (SEC Form 4)", result: "Our reading of the filings was checked and is right. This is the record only. The idea of trading on it was tested apart and failed." },
  sec_edgar_13f_institutional_clustering: { name: "Several large funds opening the same position", result: "Our reading of the filings was checked and is right. The test of what the stocks do next needs three quarters of filings, so there is no result yet." },
  usaspending_contracts: { name: "Small companies that win large federal contracts", result: "We tested whether a contract that is large for the company's size leads to better returns. It did not." },
  cftc_cot_positioning: { name: "Extreme positions in futures (CFTC)", result: "Six of seven markets showed nothing. Oil showed a weak pattern that is not strong enough to use, and no new case has come up to test it on." },
  cftc_tff_positioning: { name: "Extreme positions of hedge funds in financial futures", result: "The idea was that extreme positions reverse. As a general rule they did not. Long-term Treasury bonds kept going the same way instead." },
  finra_short_volume: { name: "Stocks with a high share of short selling", result: "The numbers match FINRA's own. We tested twice whether a high share predicts returns. Neither test passed." },
  sec_midas: { name: "Small stocks with many cancelled or hidden orders", result: "The idea was that these stocks do worse. We tested two quarters and found no difference." },
  sec_8k_earnings_language: { name: "Tone of earnings press releases", result: "A change in tone was followed by better returns for one day, but over 3 and 5 days the result did not hold in every month. By the rule we had set beforehand, that is a fail." },
  ats_job_postings: { name: "Company job postings", result: "We could not match postings to the right companies by name. None of 25 test companies matched, so we stopped." },
  sentinel_tank_fill_cushing: { name: "Oil in storage tanks, read from satellite pictures", result: "We tried pictures and radar. Neither followed the official oil stocks, so the reading failed its data check." },
  google_trends_pytrends: { name: "Google searches for a company's products", result: "Searches follow company sales to some degree, but they did not predict the stock after earnings. We are still checking that the data can be collected reliably." },
  wikimedia_pageviews_attention: { name: "Sudden interest on Wikipedia", result: "When many more people than usual read about a small or mid-size company, its trading volume tends to be higher for the next five days, also without company news. It does not say whether the price goes up or down. Two attempts at a trading rule failed." },
  fleet_utilization_aircraft: { name: "How much companies fly their aircraft", result: "We matched aircraft to owners correctly in 20 of 20 checks. We have not tested whether more flying says anything about the company." },
  entity_map_operator_ticker: { name: "Which listed company runs which plant", result: "We confirmed 44 of 69 operators against company filings. The other 25 are left blank and not guessed." },
  gem_methane_plume_proximity: { name: "Methane plumes near mines and oil and gas sites", result: "The idea was that the owners' stocks do worse. They did not. The sample was small, only 8 companies, so this is not final." },
  epa_pfas_ucmr5: { name: "PFAS found in drinking water", result: "The EPA's own test results, shown as they are. A detection is not by itself a health finding." },
  usgs_earthquakes: { name: "Earthquakes worldwide", result: "The US Geological Survey's own list, shown as it is. We make no forecast from it." },
  ndbc_buoys: { name: "Weather and wave buoys", result: "Readings from US government buoys, shown as they are. We have not tested whether they predict anything." },
  nasa_gibs_nightlights: { name: "Lights at night from space", result: "NASA's own pictures, shown as they are. We make no forecast from them." },
  nasa_firms_active_fires: { name: "Active fires from space", result: "NASA's own detections, shown as they are. We make no forecast from them." },
  fred_macro_series: { name: "US economic figures (FRED)", result: "Our copy matched the source in 10 of 10 checks. We use the figures as background and never trade on them alone." },
  eu_macro_ecb_eurostat_bundesbank: { name: "European economic figures", result: "All five series matched their sources. We use them as background and have not tested them as a signal." },
  jodi_oil_stocks: { name: "World oil stocks", result: "The data matches the US government's figures. We tested whether rising stocks in oil-exporting countries predict oil prices. They did not." },
  eia930_grid_demand: { name: "Hourly electricity demand", result: "The data was checked and is stable. We tested whether unusual demand predicts industrial stocks. It did not." },
  nrc_outage_reports: { name: "Nuclear plant status and outages", result: "All 95 reactors matched our list of plants. We have not tested whether an outage moves the operator's stock." },
  space_weather_swpc: { name: "Solar storms and power outages", result: "We are collecting the data. The check needs a strong solar storm, and there has not been one since we started." },
  shadow_fleet_maritime: { name: "Ships that go dark", result: "We compared ships whose signal disappears with ships under US sanctions. Sanctioned ships did not disappear more often, so the data check failed." },
  port_dwell_maritime_transit: { name: "How long ships stay in port", result: "Our record of port visits was checked. We are collecting more weeks before we test whether long stays predict anything." },
  crop_conditions_usda_nass: { name: "Weekly crop conditions", result: "The data matches the USDA's own report. We tested whether changes in condition predict grain prices and found nothing we could rely on. The record was only 14 weeks long, so we may test it again." },
  faa_airport_status: { name: "Airport delays and closures", result: "The FAA's own notices, shown as they are. We make no forecast from them." },
  cbp_border_wait_times: { name: "Waiting times at land borders", result: "The border agency's own figures, shown as they are. We make no forecast from them." },
  occ_options_volume: { name: "Customers buying more calls than puts", result: "The totals match the clearing house. The idea was that these stocks do better. They did worse, on a small sample, so we use it in neither direction." },
  wri_power_plant_registry: { name: "Power plants worldwide", result: "A public list of plants and their size, shown as it is. We make no forecast from it." },
  usgs_water_gauges: { name: "River and lake levels", result: "US Geological Survey readings, shown as they are. We have not tested whether they predict anything." },
  app_store_rank_review_velocity: { name: "App Store ranks of 16 apps", result: "We collect ranks and rating counts every day. We have not tested yet whether they follow the companies' own user numbers." },
  github_org_engineering_momentum: { name: "Software companies' activity on GitHub", result: "We tested whether more coding activity leads to better returns for 15 companies. It did not." },
  gnss_integrity_adsb: { name: "GPS interference over the Baltic Sea", result: "Aircraft cruising near Gdańsk, Bornholm and Gotland lose GPS accuracy far more often than aircraft near New York and Paris. The effect held when we tested again with more days. A Danish radio station confirms interference in the area, though not day by day." },
  fdic_bank_failures: { name: "Bank failures and bank stocks", result: "The figures match the regulator's. We tested whether a failure is followed by weaker regional bank stocks. With 13 failures there was no clear effect, so it failed." },
  dtcc_sbsdr_equity_swaps: { name: "Large stock swaps", result: "The data passed its check. The test of whether large new swaps predict a stock's return is not finished." },
  gas_flare_candidates: { name: "Gas flares from space", result: "Our count of flares by country did not match the World Bank's ranking, so the data check failed." },
  treasury_daily_statement: { name: "Payroll taxes and jobs", result: "The daily figures match the Treasury's monthly ones. We tested whether withheld taxes follow growth in payrolls. Over 31 months there was no clear link." },
  nhtsa_vehicle_complaints: { name: "Jumps in vehicle complaints", result: "Complaints did rise before three known recalls. We tested whether a jump predicts the carmaker's stock. It did not." },
  un_comtrade_bilateral_trade: { name: "US trade with its largest partners", result: "Imports from all six partners matched Census Bureau figures, with the difference that freight explains. We have not tested whether they predict anything." },
  grid_generation_fuel_mix: { name: "Electricity by fuel", result: "The EIA's own hourly figures, shown as they are. We have not tested whether they predict anything." },
  epa_camd_cems: { name: "Output of Texas power plants", result: "The EPA's own quarterly figures, shown as they are. We make no forecast from them." },
  usgs_volcano_alerts: { name: "Volcano alerts", result: "Official alert levels, shown as they are. We make no forecast from them." },
  cboe_vix_term_structure: { name: "Expected volatility by time frame", result: "Closing values matched a second source on the days we checked. We have not tested whether they predict anything." },
  so2_column_gibs: { name: "Sulfur dioxide in the air from space", result: "NASA's own measurements, shown as they are. We make no forecast from them." },
  sec_ftd: { name: "Shares sold but not delivered", result: "The SEC's own list, shown as it is. We have not tested it on its own. It is part of the settlement test on this list." },
  settlement_stress_composite: { name: "Stocks with settlement trouble", result: "This joins undelivered shares, short selling and the official list of stocks with settlement problems. There has been one US case so far and the test needs 20, so there is no result." },
  fda_calendar: { name: "Drug approvals and FDA meetings", result: "Dates from the FDA, shown as they are. We make no forecast from them." },
  entsoe_eu_power: { name: "European electricity", result: "Demand, generation and next-day prices as the grid operators publish them. We have not tested whether they predict anything." },
  global_energy_monitor: { name: "Mines, pipelines and energy projects worldwide", result: "A public register from Global Energy Monitor, shown as it is. We make no forecast from it." },
  rail_ep724_carload_traffic: { name: "Weekly rail freight", result: "The data moves in step with the national figures. We tested whether unusual growth predicts transport stocks. It did not." },
  fmcsa_oos_orders: { name: "Truck companies ordered off the road", result: "The regulator's own orders, shown as they are. We make no forecast from them." },
  clinicaltrials_catalyst_drift: { name: "Clinical trials that move their end date", result: "We record when a drug company changes the expected end of a trial. We have not tested what the stock does next." },
  squeeze_gex_dealer_gamma: { name: "How dealers' options positions calm or stir the market", result: "The pattern was strong on past data, but the figures come from another company's model and we have not been able to check them ourselves. Until we can, it does not count as passed." },
  sec_xbrl_fundamentals: { name: "Company accounts as filed", result: "Numbers from company filings, recorded every night, with later changes. We make no forecast from them." },
};

/** Words for one entry. An entry without its own words keeps the log's name
 *  and gets the sentence of its status. */
export function entryWords(e: { id: string; name: string; status: string }): EntryWords {
  return ENTRY_WORDS[e.id] ?? { name: e.name, result: STATUS_SENTENCE[e.status] ?? "The state of this test is not recorded." };
}

export const CATEGORY_WORDS: Record<string, string> = {
  power_grid: "Power grid", maritime: "Ships and ports", insider_trading: "Insiders and large funds",
  options_flow: "Options and trading", options_positioning: "Options positions", space_weather: "Space weather",
  environmental: "Environment", government_spending: "Government spending", labor: "Jobs", commodities: "Commodities",
  macro: "Economy", credit_markets: "Swaps and credit", industrials: "Industry and transport", healthcare: "Healthcare",
  geopolitical_intelligence: "World events", other: "Other",
};
export const categoryWords = (c: string): string => CATEGORY_WORDS[c] ?? (c.charAt(0).toUpperCase() + c.slice(1)).replace(/_/g, " ");

/** The newest date any entry carries: when the list last changed. The file's
 *  own "compiled" stamp stayed at an early date while entries were updated. */
export function lastUpdated(entries: ReadonlyArray<{ last_update_date: string }>, compiled?: string): string | null {
  const days = entries.map((e) => e.last_update_date).concat(compiled ?? []).filter((d) => /^\d{4}-\d{2}-\d{2}$/.test(d)).sort();
  return days.length ? days[days.length - 1] : null;
}

/** How the list came out, counted from the entries themselves. */
export function ladderSummaryLine(entries: ReadonlyArray<{ status: string }>): string {
  const count = (...s: string[]) => entries.filter((e) => s.includes(e.status)).length;
  const passed = entries.filter((e) => /^gate[2-5]_pass$/.test(e.status)).length;
  const failed = count("gate1_fail", "gate2_fail", "killed");
  const raw = count("raw_only");
  const open = entries.length - passed - failed - raw;
  return `${entries.length} data sources and ideas. ${passed} showed a pattern, ${failed} failed, ${open} ${open === 1 ? "is" : "are"} still open, and ${raw} ${raw === 1 ? "is" : "are"} data that we only show.`;
}
