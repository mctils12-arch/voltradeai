// Whose data the map is made of. Some of it may be used only if it is named where
// the map is: a short line on opening, and this list behind the "i" from then on.
export const CREDIT_LINE = "Powered by Esri. Planes: adsb.fi, adsb.lol";
export const CREDITS: readonly { what: string; who: string; url: string }[] = [
  { what: "Satellite picture", who: "Powered by Esri. Source: Esri, Maxar, Earthstar Geographics, and the GIS User Community", url: "https://www.esri.com" },
  { what: "Live planes", who: "adsb.fi", url: "https://adsb.fi" },
  { what: "Live planes", who: "adsb.lol, ODbL", url: "https://adsb.lol" },
  { what: "Time zones", who: "timezone-boundary-builder, © OpenStreetMap contributors, ODbL", url: "https://www.openstreetmap.org/copyright" },
  { what: "Place names", who: "GeoNames, CC BY 4.0", url: "https://www.geonames.org" },
];
export const PUBLIC = "Also from public sources: Natural Earth, the FAA, FHWA and OurAirports.";
