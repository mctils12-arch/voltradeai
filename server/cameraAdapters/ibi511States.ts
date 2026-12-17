/**
 * State 511 sites on the shared 511-platform camera API (./ibi511.ts). One
 * entry per state; each is key-gated (developer key in the named env var)
 * and commercial_ok false until that state's access agreement — accepted at
 * key signup — has been read. 511WI is deliberately ABSENT: its published
 * agreement requires WisDOT's written consent for any third-party public use.
 */
import { cameraKeyEnv } from "../cameraKeys";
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

export const ga511Adapter = makeIbi511Adapter(GA511, cameraKeyEnv);

export const AZ511: Ibi511Config = {
  id: "az511",
  label: "AZ511 (Arizona DOT)",
  credit: "Arizona Department of Transportation \u2014 AZ511",
  host: "az511.com",
  stillHosts: ["az511.com", "www.az511.com"],
  videoHostSuffixes: ["az511.com", "azdot.gov", "az.gov"],
  envVars: ["AZ511_API_KEY"],
  terms_url: "https://az511.com/developers/doc",
};

export const az511Adapter = makeIbi511Adapter(AZ511, cameraKeyEnv);

export const NV511: Ibi511Config = {
  id: "nv511",
  label: "Nevada 511 (NDOT)",
  credit: "Nevada Department of Transportation \u2014 Nevada 511 (nvroads.com)",
  host: "www.nvroads.com",
  stillHosts: ["www.nvroads.com", "nvroads.com"],
  videoHostSuffixes: ["nv.gov", "nvroads.com"],
  envVars: ["NV511_API_KEY"],
  terms_url: "https://www.nvroads.com/developers/doc",
};

export const nv511Adapter = makeIbi511Adapter(NV511, cameraKeyEnv);

export const ID511: Ibi511Config = {
  id: "id511",
  label: "Idaho 511 (ITD)",
  credit: "Idaho Transportation Department \u2014 Idaho 511",
  host: "511.idaho.gov",
  stillHosts: ["511.idaho.gov"],
  videoHostSuffixes: ["idaho.gov"],
  envVars: ["ID511_API_KEY"],
  terms_url: "https://511.idaho.gov/developers/doc",
};

export const id511Adapter = makeIbi511Adapter(ID511, cameraKeyEnv);

export const UDOT511: Ibi511Config = {
  id: "udot511",
  label: "UDOT Traffic (Utah DOT)",
  credit: "Utah Department of Transportation \u2014 UDOT Traffic",
  host: "www.udottraffic.utah.gov",
  stillHosts: ["www.udottraffic.utah.gov", "udottraffic.utah.gov"],
  videoHostSuffixes: ["utah.gov"],
  envVars: ["UDOT_TRAFFIC_API_KEY"],
  terms_url: "https://www.udottraffic.utah.gov/developers/doc",
};

export const udot511Adapter = makeIbi511Adapter(UDOT511, cameraKeyEnv);
