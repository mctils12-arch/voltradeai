// THE TIME MACHINE'S SINGLE-MOMENT LAYERS (trains, fires, alerts, gauges): one read at a time, the latest wins.
// 2026-12-28 audit: a layer picked while another was loading was ignored, so the list said "Fires" over the trains'
// dots; and the slider ran the other way round there, "now" at its left end.

/** One read under way. Starting the next one calls the last one off, and a read that was called off writes nothing. */
export class LatestRead {
  private ac: AbortController | null = null;
  get busy(): boolean { return this.ac !== null; }
  start(): AbortSignal {
    this.stop();
    this.ac = new AbortController();
    return this.ac.signal;
  }
  /** true when this read is still the wanted one: only then may its answer be shown */
  wanted(signal: AbortSignal): boolean { return !signal.aborted; }
  end(signal: AbortSignal): void { if (this.ac?.signal === signal) this.ac = null; }
  stop(): void { this.ac?.abort(); this.ac = null; }
}

/** The slider's place for a moment `hoursBack` ago: now is at the right end, as it is for planes and ships. Its own inverse. */
export const sliderAt = (hoursBack: number, maxHours: number): number => Math.min(maxHours, Math.max(0, maxHours - hoursBack));
