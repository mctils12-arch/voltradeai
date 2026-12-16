/**
 * State 511 sites on the shared 511-platform camera API (./ibi511.ts). One
 * entry per state; each is key-gated (developer key in the named env var)
 * and commercial_ok false until that state's access agreement — accepted at
 * key signup — has been read. 511WI is deliberately ABSENT: its published
 * agreement requires WisDOT's written consent for any third-party public use.
 */
import { makeIbi511Adapter, type Ibi511Config } from "./ibi511";

export const GA511: Ibi511Config = {
  id: "ga511",
  label: "511GA (Georgia DOT)",
  credit: "Georgia Department of Transportation — 511GA",
  host: "511ga.org",
  stillHosts: ["511ga.org"],
  videoHostSuffixes: ["511ga.org", "dot.ga.gov"],
  envVars: ["GA511_API_KEY"],
  terms_url: "https://511ga.org/developers/doc",
};

export const ga511Adapter = makeIbi511Adapter(GA511);
