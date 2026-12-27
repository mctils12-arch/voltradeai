/**
 * gunzipStream.ts — read a (possibly gzipped) file or stream through zlib
 * without letting a failure become an uncaught exception (2026-12-09 REPAIR,
 * research/open_questions.md gz-1).
 *
 * A bare .pipe() of a source into gunzip leaves the SOURCE with no 'error' listener
 * of ours: a read failing part-way (a disk error, a file removed under the
 * reader) is an uncaught exception, and on this server that restarts the
 * container, the trading loop with it. Thirteen readers had that shape; the
 * vessel_history reader showed it with a source that fails after 100 bytes.
 *
 * Every function here joins the source and the zlib stream with
 * stream.pipeline, which listens on both and, when either fails, destroys
 * both: the failure reaches the consumer as an 'error' on the stream it
 * reads (a for-await over it rejects; an existing stream.on("error")
 * handler runs). On the happy path the bytes, their order and the
 * back-pressure are those of .pipe(): pipeline uses it inside.
 *
 * What the consumer does with the error stays the consumer's: the archive
 * scans resolve with what they read (their existing handlers), the DTCC
 * index reads reject to their caller's catch. A readline Interface over the
 * returned stream does NOT reliably end when its input errors on Node 20, so
 * a line consumer keeps its own input.on("error") (all of them already do).
 *
 * Same convention as server/streamSafety.ts (pipeWebBody, a fetch body into a
 * writable); this is its twin for a node stream through a zlib transform.
 */
import fs from "node:fs";
import zlib from "node:zlib";
import { pipeline, type Duplex, type Readable } from "node:stream";

/** `src` through `through`, joined by stream.pipeline: read from the returned stream.
 *  `onDone` hears the end of the pipe: null on success, else the first failure. */
export function pipeThrough<T extends Duplex>(src: Readable, through: T, onDone: (err: Error | null) => void = () => {}): T {
  pipeline(src, through, (err) => onDone(err ?? null));
  return through;
}

/** `src` gunzipped; a failure of either stream is an 'error' on the returned one. */
export function gunzipStream(src: Readable, onDone?: (err: Error | null) => void): zlib.Gunzip {
  return pipeThrough(src, zlib.createGunzip(), onDone);
}

/** `src` gzipped (an upload body built from a plain file); same error contract. */
export function gzipStream(src: Readable, onDone?: (err: Error | null) => void): zlib.Gzip {
  return pipeThrough(src, zlib.createGzip(), onDone);
}

/** A file's bytes, gunzipped when `gunzip` (default: the name ends in .gz). The returned stream
 *  is the one to listen on: a read error and a corrupt gzip both arrive there as 'error'.
 *  fs.createReadStream opens lazily, so a missing file is an 'error' too, never a throw here. */
export function openFileStream(fp: string, gunzip = fp.endsWith(".gz")): Readable {
  const src = fs.createReadStream(fp);
  return gunzip ? gunzipStream(src) : src;
}
