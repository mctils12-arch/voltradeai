// shapesWorker — cuts the map tiles of leanShapes.ts away from the page.
import { helperSide, type ToHelper } from "./leanShapes.ts";

const me = self as unknown as { postMessage(m: unknown, move: ArrayBuffer[]): void; onmessage: ((e: MessageEvent<ToHelper>) => void) | null };
const take = helperSide((m, move) => me.postMessage(m, move));
me.onmessage = (e) => take(e.data);
