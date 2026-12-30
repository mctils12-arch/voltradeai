// shapesWorker — cuts the map tiles of leanShapes.ts away from the page.
import { CameraCones } from "./cameraCones.ts";
import { helperSide, LeanShapes, type LeanParts, type ToHelper } from "./leanShapes.ts";

const me = self as unknown as { postMessage(m: unknown, move: ArrayBuffer[]): void; onmessage: ((e: MessageEvent<ToHelper>) => void) | null };
const take = helperSide((m, move) => me.postMessage(m, move),
  (parts) => ("cones" in parts ? new CameraCones(parts.cones as Float64Array) : LeanShapes.from(parts as LeanParts)));
me.onmessage = (e) => take(e.data);
