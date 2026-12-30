// line - who goes first on the internet line. On a home connection the whole
// sky is some 20 MB and takes many seconds; what is seen first, and where one
// looks, should not stand in line behind the far side of the Earth. Pure
// except for the fetch that is passed in.

import type { FetchLike } from "./bytes.ts";

/** Lower goes first; asked again whenever there is room, so a job that waits can move up. */
export type Turn = () => number;
interface Job { turn: Turn; still?: () => boolean; go: () => void; drop: (e: Error) => void }

/** a request nobody waits for any more */
export const GONE = "no longer wanted";

export class Line {
  /** all requests under way at once; past so many, none less urgent than another under way is begun beside it */
  static readonly WIDTH = 8;
  static readonly BESIDE = 4;
  private readonly net: FetchLike;
  private waiting: Job[] = [];
  private under: number[] = [];
  constructor(net: FetchLike) { this.net = net; }

  /** A fetch with a place in the line. Its answer comes whole: until its last byte is here it takes up the line. */
  at(turn: Turn, still?: () => boolean): FetchLike {
    return (url, init) => new Promise<Response>((done, fail) => {
      this.waiting.push({
        turn, still, drop: fail,
        go: () => {
          const mine = turn();
          this.under.push(mine);
          void this.whole(url, init).then(done, fail).finally(() => { this.under.splice(this.under.indexOf(mine), 1); this.next(); });
        },
      });
      this.next();
    });
  }

  private async whole(url: string, init: Parameters<FetchLike>[1]): Promise<Response> {
    const r = await this.net(url, init);
    // an error's text, or a whole file where a part was asked for, is left to who asked: it isn't read here
    if (!r.ok || (init?.headers?.Range && r.status !== 206)) return r;
    return new Response(await r.arrayBuffer(), { status: r.status, headers: r.headers });
  }

  private next(): void {
    for (const j of this.waiting.filter((w) => w.still && !w.still())) { this.waiting.splice(this.waiting.indexOf(j), 1); j.drop(new Error(GONE)); }
    while (this.waiting.length && this.under.length < Line.WIDTH) {
      let best = 0, turn = Infinity;
      this.waiting.forEach((w, i) => { const t = w.turn(); if (t < turn) { turn = t; best = i; } }); // first come, first served among equals
      if (this.under.length >= Line.BESIDE && turn > Math.min(...this.under)) return;
      this.waiting.splice(best, 1)[0].go();
    }
  }
}
