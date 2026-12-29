// skyHelper.ts: runs the recorded-sky reader (skyReader.ts) as a process of its own.
//
// WHY. Opening a past flight reads and unpacks a few MB. Measured in-process on
// 2026-12-28: about 150 MB more memory held afterwards and pauses of up to 55 ms in
// the loop that also runs the bot. A helper keeps both away from it: it starts at
// the first question, answers one at a time, and ends IDLE_MS after the last, giving
// every byte back. It is given only the settings it reads, not the server's keys.
import { fork, type ChildProcess } from "child_process";
import fs from "fs";
import path from "path";
import type { PastAsk } from "./pastSky";

export const HELPER_IDLE_MS = 60_000;
export const HELPER_TIMEOUT_MS = 25_000;
export const HELPER_QUEUE_MAX = 12;
export const HELPER_HEAP_MB = 192;
export const HELPER_ENV = ["PATH", "HOME", "NODE_ENV", "DATA_DIR", "SKY_DAY_DIR", "R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_ARCHIVE_BUCKET",
  "HTTPS_PROXY", "NO_PROXY", "NODE_USE_ENV_PROXY", "NODE_EXTRA_CA_CERTS"] as const;

export class SkyBusy extends Error {}
export interface HelperReply { id: number; gz?: Uint8Array; error?: string }
interface Job { id: number; q: PastAsk; ok: (b: Buffer) => void; no: (e: Error) => void; timer?: NodeJS.Timeout }

/** the bundled helper beside the server's own bundle; the source file in dev and tests */
export function helperFile(dir: string = typeof __dirname === "string" ? __dirname : ""): string {
  const built = path.join(dir || path.resolve("dist"), "sky-reader.cjs");
  return dir && fs.existsSync(built) ? built : path.resolve("server/skyReader.ts");
}

export class SkyHelper {
  private child: ChildProcess | null = null;
  private queue: Job[] = [];
  private now: Job | null = null;
  private idle: NodeJS.Timeout | null = null;
  private next = 1;
  private readonly o: { file: string; idleMs: number; timeoutMs: number };
  constructor(o: Partial<{ file: string; idleMs: number; timeoutMs: number }> = {}) {
    this.o = { file: o.file ?? helperFile(), idleMs: o.idleMs ?? HELPER_IDLE_MS, timeoutMs: o.timeoutMs ?? HELPER_TIMEOUT_MS };
  }
  running(): boolean { return this.child != null; }
  waiting(): number { return this.queue.length + (this.now ? 1 : 0); }

  ask(q: PastAsk): Promise<Buffer> {
    if (this.waiting() >= HELPER_QUEUE_MAX) return Promise.reject(new SkyBusy("busy"));
    return new Promise((ok, no) => { this.queue.push({ id: this.next++, q, ok, no }); this.turn(); });
  }

  private start(): ChildProcess {
    const env: NodeJS.ProcessEnv = {};
    for (const k of HELPER_ENV) if (process.env[k] !== undefined) env[k] = process.env[k];
    const ts = this.o.file.endsWith(".ts");
    const c = fork(this.o.file, [], { env, serialization: "advanced", stdio: ["ignore", "inherit", "inherit", "ipc"], execArgv: [`--max-old-space-size=${HELPER_HEAP_MB}`, ...(ts ? ["--import", "tsx"] : [])] });
    c.on("message", (m: HelperReply) => {
      const j = this.now;
      if (!j || j.id !== m.id) return;
      this.finish(j, m.gz ? null : new Error(m.error || "no answer"), m.gz);
    });
    const gone = (why: string) => {
      if (this.child !== c) return;
      this.child = null;
      if (this.now) this.finish(this.now, new Error(why));
    };
    c.on("exit", (code, sig) => gone(`helper ended (${sig ?? code})`));
    c.on("error", (e) => gone(e.message));
    return c;
  }
  private finish(j: Job, e: Error | null, gz?: Uint8Array): void {
    clearTimeout(j.timer);
    this.now = null;
    if (e) j.no(e); else j.ok(Buffer.from(gz as Uint8Array));
    this.turn();
  }
  private turn(): void {
    if (this.now) return;
    const j = this.queue.shift();
    if (!j) {
      if (this.idle) clearTimeout(this.idle);
      this.idle = setTimeout(() => this.stop(), this.o.idleMs);
      this.idle.unref();
      return;
    }
    if (this.idle) { clearTimeout(this.idle); this.idle = null; }
    this.now = j;
    j.timer = setTimeout(() => { this.stop(); if (this.now === j) this.finish(j, new Error("the helper took too long")); }, this.o.timeoutMs);
    j.timer.unref();
    const c = this.child ?? (this.child = this.start());
    c.send({ id: j.id, q: j.q }, (e) => { if (e && this.now === j) this.finish(j, e); });
  }
  stop(): void {
    const c = this.child;
    this.child = null;
    c?.kill("SIGKILL"); // it only reads: there is nothing to put away
  }
}
