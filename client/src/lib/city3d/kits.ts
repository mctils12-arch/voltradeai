// WALL TYPES. Each is a picture of 4 bays by 4 floors made by scripts/city3d/facades.py (a path tracer: real window
// reveals, sills, blinds, rooms) and laid on the walls at its true size. Which building gets which is a guess from its
// height, colour and city, unless the source names a material: nobody publishes that per building.
export interface Kit { id: string; bay: number; floor: number; glass: number; base: number }
/** order = layer in client/public/city3d/looks/walls-*.webp; bay and floor in metres; glass: how much it mirrors; base: ground floor kit, -1 none */
const K = (id: string, bay: number, floor: number, glass: number, base = -1): Kit => ({ id, bay, floor, glass, base });
const SHOP = 11;
export const KITS: readonly Kit[] = [
  K("brick_red", 2.9, 3.4, 0.10, SHOP), K("brick_tan", 3.1, 3.4, 0.10, SHOP), K("brick_white", 3.6, 3.0, 0.12, SHOP), K("limestone", 3.0, 3.8, 0.16, SHOP), K("loft", 3.4, 4.1, 0.12, SHOP),
  K("concrete_grid", 1.8, 3.7, 0.16, SHOP), K("ribbon", 1.6, 3.8, 0.22, SHOP), K("glass_blue", 1.5, 3.9, 0.36), K("glass_dark", 1.45, 3.8, 0.26), K("glass_silver", 1.5, 4.0, 0.32),
  K("glass_home", 1.7, 3.3, 0.30, SHOP), K("shop", 3.6, 5.0, 0.12), K("stock_brick", 2.7, 3.2, 0.10), K("portland", 3.1, 3.8, 0.12, SHOP), K("mansion_red", 2.8, 3.3, 0.10, SHOP), K("council", 3.3, 2.8, 0.10),
  K("new_brick", 2.6, 3.1, 0.18, SHOP), K("blank_brick", 3.0, 3.4, 0), K("shed", 3.0, 3.4, 0),
  // one building each, named by the tile file
  K("empire", 5.9, 3.66, 0.14, -1), K("steel_mast", 2.4, 4.0, 0.30, -1), K("empire_base", 5.9, 5.6, 0.14, -1), K("ribs", 3.0, 4.4, 0.02, -1), K("pale_bands", 1.5, 4.8, 0.40, -1), K("bronze_fins", 1.5, 5.4, 0.30, -1), K("cathedral", 6.2, 14, 0.08, -1), K("gothic", 3.4, 7.2, 0.10, -1),
];
export const kitAt = (id: string): number => KITS.findIndex((k) => k.id === id);
const [RED, TAN, WHITE, LIME, LOFT, GRID, RIBBON, BLUE, DARK, SILVER, HOME, , STOCK, PORTLAND, MANSION, COUNCIL, NEW, BLANK, SHED] = KITS.map((_, i) => i);

/** what the source says a wall is made of (byte 5 of a part that carries it) */
export const enum Made { Unknown, Brick, Glass, Concrete, Metal, Stone, Plaster }

export type City = "ny" | "london" | "";
const pick = (a: readonly number[], seed: number): number => a[seed % a.length];

/** The wall type of a part whose material the source names; -1: it does not say. */
export function kitFor(made: number, h: number, seed: number, r: number, g: number, b: number): number {
  const l = 0.3 * r + 0.59 * g + 0.11 * b, red = r > g * 1.25;
  switch (made) {
    case Made.Brick: return red && l < 150 ? (h > 20 && seed % 4 === 0 ? LOFT : RED) : l > 165 ? WHITE : r > b * 1.25 ? TAN : seed % 2 ? WHITE : NEW;
    case Made.Glass: return h < 45 && seed % 3 === 0 ? HOME : l < 85 ? DARK : l > 165 ? SILVER : BLUE;
    case Made.Concrete: return pick([GRID, RIBBON, GRID, LIME], seed);
    case Made.Metal: return l < 110 ? DARK : pick([RIBBON, SILVER], seed);
    case Made.Stone: return LIME;
    case Made.Plaster: return WHITE;
    default: return -1;
  }
}

/** The wall type of one part: `era` 0 house or old, 1 plain block, 2 modern, 3 big shed; `share` glass share 0..1; `h` its building's height in metres. */
export function kitOf(city: City, era: number, share: number, h: number, seed: number, r: number, g: number, b: number): number {
  if (era === 3 || !share) return h > 12 ? BLANK : SHED;
  const red = r > g * 1.32, pale = Math.min(r, g, b) > 165, cool = b >= r;
  if (city === "london") {
    if (era === 0) return red ? pick([MANSION, RED, MANSION], seed) : pale ? PORTLAND : h > 14 ? pick([COUNCIL, STOCK, NEW, PORTLAND], seed) : STOCK;
    if (era === 1) return red ? pick([MANSION, NEW], seed) : cool ? pick([BLUE, SILVER], seed) : pick([PORTLAND, RIBBON, NEW, GRID, COUNCIL, HOME], seed);
    return share > 0.6 ? pick([BLUE, SILVER, HOME, BLUE], seed) : pick([GRID, RIBBON, HOME], seed);
  }
  if (era === 0) return red ? RED : pale ? WHITE : h > 15 && seed % 4 === 0 ? LOFT : TAN;
  if (era === 1) return red ? pick([RED, LOFT, RED], seed) : cool ? pick([BLUE, DARK, RIBBON], seed) : pick([TAN, LIME, WHITE, LOFT, LIME, GRID, TAN, RIBBON], seed);
  return share > 0.6 ? pick([BLUE, SILVER, DARK, BLUE, HOME], seed) : pick([LIME, GRID, LIME, RIBBON, TAN], seed);
}
