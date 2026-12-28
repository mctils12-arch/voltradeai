// A picture of the plane's type for the cards and lists, drawn from the site's own
// 3D models (client/public/models, VolTradeAI's own work) by scripts/planeapp_pictures.ts.
// A type without a model of its own or of a close variant gets the plain outline.
import { airModelFor } from "@/lib/models/airTypes";

export const pictureOf = (type: string | null | undefined): string | null => { const m = airModelFor(type); return m ? `/planeapp/craft/${m.model}.webp` : null; };
/** a parked plane sends no type code: the registry's model name gives it for these */
export function typeOfModel(model: unknown): string {
  const m = String(model ?? "").toUpperCase();
  return /FALCON 7X/.test(m) ? "FA7X" : /G600/.test(m) ? "GA6C" : /PC-?12/.test(m) ? "PC12" : /^(150|172|182)[A-Z]*$/.test(m) ? `C${m.slice(0, 3)}` : "";
}
