// Every body worldGlobe.ts draws: a body's own file, or a few lines in ground.ts, says the rest.
import * as ground from "./ground.ts";
import { JUPITER } from "./jupiter.ts";
import { NEPTUNE } from "./neptune.ts";
import { SATURN } from "./saturn.ts";
import { URANUS } from "./uranus.ts";
import { VENUS } from "./venus.ts";
import type { World } from "./world.ts";

const solid = Object.values(ground).filter((v): v is World => typeof v === "object");
export const WORLDS: Readonly<Record<string, World>> = Object.fromEntries([JUPITER, SATURN, URANUS, NEPTUNE, VENUS, ...solid].map((w) => [w.id, w]));
