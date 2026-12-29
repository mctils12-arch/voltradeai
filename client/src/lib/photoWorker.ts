// photoWorker — fetches a satellite photo tile and unpacks it away from the page (lib/photoLoader.ts).
// In: { id, url } to load, { id } alone to give up. Out: { id, image } (transferred) or { id, status, error }.
interface Ask { id: number; url?: string }

const running = new Map<number, AbortController>();
const post = (m: unknown, give: Transferable[] = []) => (self as unknown as Worker).postMessage(m, give);

self.onmessage = async (ev: MessageEvent<Ask>) => {
  const { id, url } = ev.data;
  if (!url) { running.get(id)?.abort(); running.delete(id); return; }
  const stop = new AbortController();
  running.set(id, stop);
  let status = 0;
  try {
    const r = await fetch(url, { signal: stop.signal, headers: { accept: "image/webp,*/*" } });
    status = r.status;
    if (!r.ok) throw new Error(`HTTP ${status}`);
    const image = await createImageBitmap(await r.blob());
    if (stop.signal.aborted) { image.close(); return; }
    post({ id, image }, [image]);
  } catch (e) {
    if (!stop.signal.aborted) post({ id, status, error: String((e as Error)?.message ?? e) });
  } finally { running.delete(id); }
};
