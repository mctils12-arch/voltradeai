// Every body worldGlobe.ts draws. One line each: the body's own file says the rest.
import { JUPITER } from "./jupiter.ts";
import { NEPTUNE } from "./neptune.ts";
import { SATURN } from "./saturn.ts";
import { URANUS } from "./uranus.ts";
import type { World } from "./world.ts";

export const WORLDS: Readonly<Record<string, World>> = Object.fromEntries([JUPITER, SATURN, URANUS, NEPTUNE].map((w) => [w.id, w]));
