// marsCraft: which lander, rover or helicopter stands where on Mars, how it faces and how big it is. The Moon's twin is
// moonCraft.ts, whose sums and drawing (moonLanders.ts) it shares; the shapes come from scripts/models/marslanders.mjs and
// nasa.mjs.
//
// PLACES are marsMissions.ts's own published ones. Where a rover's last place was never published (Zhurong, Sojourner) it
// stands where it landed and the card says so. What crashed or was never found is not drawn, and neither is the Tianwen-1
// lander, whose size no source gives: those keep their symbol.
import type { CraftSet, MoonCraftSpot } from "./moonCraft.ts";
import { MARS_SITES } from "./marsMissions.ts";
import { MARS_RADIUS_M } from "./marsTiles.ts";

const at = (model: string, siteId: string, face?: number): MoonCraftSpot => {
  const s = MARS_SITES.find((x) => x.id === siteId);
  if (!s) throw new Error(`marsCraft: no place for ${siteId}`);
  return { site: siteId, model, lat: s.lat, lon: s.lon, face: face ?? 0, faceKnown: face !== undefined };
};
export const MARS_SET: CraftSet = {
  radiusM: MARS_RADIUS_M,
  spots: [
    at("nasa_perseverance", "perseverance", 349.41), at("nasa_curiosity", "curiosity", 138.99),      // the yaw NASA publishes with each place
    at("nasa_ingenuity", "ingenuity", 80), at("nasa_insight", "insight", 180),
    at("nasa_viking", "viking1", 141.91), at("nasa_viking", "viking2", 29.13),
    at("nasa_mer", "spirit"), at("nasa_mer", "opportunity"),
    at("mars_phoenix", "phoenix", 0), at("mars_pathfinder", "pathfinder", 294),
    at("mars_zhurong", "zhurong"), at("mars_beagle2", "beagle2"),
  ],
  // longest side and height as built, metres (checked against MODELS.json by the test)
  sizes: {
    nasa_perseverance: [4.08, 2.22], nasa_curiosity: [3.95, 2.21], nasa_ingenuity: [1.11, 0.56], nasa_insight: [6, 2.01], nasa_viking: [3.92, 2.1], nasa_mer: [2.26, 1.59],
    mars_phoenix: [5.44, 2.2], mars_pathfinder: [2.85, 1.54], mars_zhurong: [2.99, 1.86], mars_beagle2: [1.88, 0.2],
  },
};

/** What only one of them needs said. */
const SAY: Record<string, string> = {
  zhurong: "The rover is shown where it landed, because its exact last place is not published. Its lander is not drawn: no source gives its size.",
  pathfinder: "Sojourner is shown on the lander, as before it drove off, because where it stopped is not published. Which way they face is worked out by us from the lander's own measurements.",
  beagle2: "One panel is drawn shut, as the pictures from orbit suggest.",
  phoenix: "Its arm side faces north. The poleward winter has probably broken its panels since; it is shown as it worked.",
  ingenuity: "It is shown whole, as it flew. Its blades broke on the last landing.",
};
/** What the card says about the model, or null where only the symbol stands. */
export function marsCraftNote(siteId: string): string | null {
  const c = MARS_SET.spots.find((x) => x.site === siteId);
  if (!c) return null;
  return [
    c.model.startsWith("nasa_") ? "The 3D model is NASA's own, at its real size." : "The 3D model is drawn by us from its published size and photos.",
    SAY[siteId],
    c.faceKnown ? null : "Which way it faces is not known.",
    "Very close up the sand and stones are drawn, not photographed.",
  ].filter(Boolean).join(" ");
}
