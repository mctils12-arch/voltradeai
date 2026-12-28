// moonReliefWorker — fetch, decode and unpack the Moon's maps and elevation off the page's own thread (Law II.5).
// { id, url, form } (a base map) or { id, url, spec } (elevation) in; { id, data } with every buffer transferred, or
// { id, error }, out.
import { fetchPixels, reliefFromPixels, type MapForm, type MapPixels, type ReliefSpec } from "./moonRelief";

type Req = { id: number; url: string; form: MapForm } | { id: number; url: string; spec: ReliefSpec };

const buffers = (m: MapPixels): ArrayBuffer[] => [m.data, ...m.mips].map((b) => b.buffer as ArrayBuffer);

self.onmessage = async (ev: MessageEvent<Req>) => {
  const job = ev.data;
  const post = (self as unknown as Worker).postMessage.bind(self);
  try {
    if ("form" in job) {
      const data = await fetchPixels(job.url, job.form);
      post({ id: job.id, data }, buffers(data));
      return;
    }
    const m = await fetchPixels(job.url, "rgba", false);
    if (m.w !== job.spec.w || m.h !== job.spec.h) throw new Error(`${m.w}x${m.h}, expected ${job.spec.w}x${job.spec.h}`);
    const data = reliefFromPixels(m.data, job.spec);
    post({ id: job.id, data }, [data.grid.buffer, ...data.levels.map((l) => l.d.buffer), ...(data.slope ? buffers(data.slope) : []),
      ...(data.ranges ?? []).flatMap((q) => [q.lo.buffer, q.hi.buffer])]);
  } catch (e) {
    post({ id: job.id, error: String((e as Error)?.message || e) });
  }
};
