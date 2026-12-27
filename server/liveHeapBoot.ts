// First import of server/index.ts, so the profiler is on before any other
// module allocates (server/liveHeap.ts). The built server only: tests and the
// dev server import index.ts's modules without it.
import { startLiveHeap } from "./liveHeap";

if (process.env.NODE_ENV === "production") startLiveHeap();
