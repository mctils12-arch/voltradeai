// skyReader.ts: the helper process that reads the recorded sky (skyHelper.ts starts
// it and says why). One question in, one gzipped JSON answer out. It writes nothing,
// and ends with the server: a closed channel is its end.
import zlib from "zlib";
import { PastSky, answerPast, type PastAsk } from "./pastSky";
import type { HelperReply } from "./skyHelper";

const past = new PastSky();
const reply = (m: HelperReply): void => { process.send?.(m); };
process.on("message", (m: { id: number; q: PastAsk }) => {
  answerPast(past, m.q)
    .then((a) => reply({ id: m.id, gz: zlib.gzipSync(JSON.stringify(a), { level: 5 }) }))
    .catch((e: unknown) => reply({ id: m.id, error: e instanceof Error ? e.message : String(e) }));
});
process.on("disconnect", () => process.exit(0));
