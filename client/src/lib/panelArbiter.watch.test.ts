// watchPanels against a counting fake DOM (lead's review of #2000,
// 2026-12-08): the map page changes every frame while the camera moves; the
// arbiter must not read a single box on such a frame, and must run exactly
// one pass for each real panel change.
import { test } from "node:test";
import assert from "node:assert/strict";
import { watchPanels, type ArbitratedPanel, type WatchEnv } from "./panelArbiter.ts";

let layoutReads = 0;
type Listener = (e: { target: unknown }) => void;

class FakeEl {
  nodeType = 1;
  children: FakeEl[] = [];
  parent: FakeEl | null = null;
  attrs = new Map<string, string>();
  listeners = new Map<string, Listener[]>();
  constructor(public classes: string[] = []) {}
  matches(sel: string): boolean {
    return sel.split(",").map((s) => s.trim()).some((s) => s.startsWith(".") && this.classes.includes(s.slice(1)));
  }
  querySelectorAll(sel: string): FakeEl[] {
    const out: FakeEl[] = [];
    const walk = (n: FakeEl) => { for (const c of n.children) { if (c.matches(sel)) out.push(c); walk(c); } };
    walk(this);
    return out;
  }
  querySelector(sel: string): FakeEl | null { return this.querySelectorAll(sel)[0] ?? null; }
  append(c: FakeEl): FakeEl { c.parent = this; this.children.push(c); return c; }
  remove(): void { if (this.parent) this.parent.children = this.parent.children.filter((c) => c !== this); this.parent = null; }
  contains(o: FakeEl | null): boolean { for (let n = o; n; n = n.parent) if (n === this) return true; return false; }
  closest(): null { return null; }
  getAttribute(k: string): string | null { return this.attrs.get(k) ?? null; }
  hasAttribute(k: string): boolean { return this.attrs.has(k); }
  removeAttribute(k: string): void { this.attrs.delete(k); }
  setAttribute(k: string, v: string): void { this.attrs.set(k, v); }
  addEventListener(t: string, l: Listener): void { this.listeners.set(t, [...(this.listeners.get(t) ?? []), l]); }
  removeEventListener(t: string, l: Listener): void { this.listeners.set(t, (this.listeners.get(t) ?? []).filter((x) => x !== l)); }
  dispatch(t: string, target: unknown = this): void { for (const l of this.listeners.get(t) ?? []) l({ target }); }
  // every layout read counts
  getBoundingClientRect() { layoutReads++; return { left: 0, top: 0, width: 10, height: 10, right: 10, bottom: 10 }; }
  get offsetWidth() { layoutReads++; return 10; }
  get offsetHeight() { layoutReads++; return 10; }
  get scrollHeight() { layoutReads++; return 10; }
}

interface Obs { target: FakeEl; opts: MutationObserverInit }
const mos: FakeMO[] = [];
class FakeMO {
  obs: Obs[] = [];
  pending: MutationRecord[] = [];
  constructor(public cb: (recs: MutationRecord[]) => void) { mos.push(this); }
  observe(target: FakeEl, opts: MutationObserverInit) { this.obs.push({ target, opts }); }
  disconnect() { this.obs = []; }
  takeRecords() { const r = this.pending; this.pending = []; return r; }
}
const ros: FakeRO[] = [];
class FakeRO {
  els = new Set<FakeEl>();
  constructor(public cb: () => void) { ros.push(this); }
  observe(el: FakeEl) { this.els.add(el); }
  unobserve(el: FakeEl) { this.els.delete(el); }
  disconnect() { this.els.clear(); }
}

/** the browser delivering a mutation to every observer that watches it */
function childList(target: FakeEl, added: FakeEl[], removed: FakeEl[]) {
  for (const mo of mos) {
    const hit = mo.obs.some((o) => o.opts.childList && (o.target === target || (o.opts.subtree && o.target.contains(target))));
    if (hit) mo.cb([{ type: "childList", target, addedNodes: added, removedNodes: removed } as unknown as MutationRecord]);
  }
}
function attribute(target: FakeEl, name: string) {
  for (const mo of mos) {
    const hit = mo.obs.some((o) => o.opts.attributes && (o.target === target || (o.opts.subtree && o.target.contains(target))) &&
      (!o.opts.attributeFilter || o.opts.attributeFilter.includes(name)));
    if (hit) mo.cb([{ type: "attributes", target, attributeName: name, addedNodes: [], removedNodes: [] } as unknown as MutationRecord]);
  }
}
function resized(el: FakeEl) { for (const ro of ros) if (ro.els.has(el)) ro.cb(); }

function setup() {
  mos.length = 0; ros.length = 0; layoutReads = 0;
  const root = new FakeEl(["page"]);
  const legend = root.append(new FakeEl(["legend"]));
  const nav = root.append(new FakeEl(["nav"]));
  const navPart = nav.append(new FakeEl(["part"]));
  const labels = root.append(new FakeEl(["labels"]));
  const panels: ArbitratedPanel[] = [
    { selector: ".card" }, { selector: ".legend", move: true }, { selector: ".nav", move: true, partsSelector: ".part" },
  ];
  let frames: FrameRequestCallback[] = [];
  let passes = 0;
  const win = new FakeEl();
  const env: WatchEnv = {
    MO: FakeMO as unknown as typeof MutationObserver,
    RO: FakeRO as unknown as typeof ResizeObserver,
    raf: (cb) => { frames.push(cb); return frames.length; },
    caf: () => { frames = []; },
    win: win as unknown as WatchEnv["win"],
    arbitrate: () => { passes++; },
  };
  const stop = watchPanels(root as unknown as HTMLElement, panels, env);
  const frame = () => { const f = frames; frames = []; f.forEach((cb) => cb(0)); };
  return { root, legend, nav, navPart, labels, win, frame, stop, passes: () => passes, reset: () => { passes = 0; layoutReads = 0; } };
}

test("watchPanels: 120 frames of label and attribute churn elsewhere on the page — zero passes, zero layout reads", () => {
  const t = setup();
  t.frame(); // the first pass
  assert.equal(t.passes(), 1);
  t.reset();
  for (let i = 0; i < 120; i++) {
    const label = t.labels.append(new FakeEl(["label"]));
    childList(t.labels, [label], []);
    attribute(label, "style");
    attribute(t.labels, "class");
    const gone = t.labels.children[0];
    gone.remove();
    childList(t.labels, [], [gone]);
    // the compass needle inside the nav cluster turns (style on a child, not a part)
    const needle = t.navPart.append(new FakeEl(["needle"]));
    attribute(needle, "style");
    t.frame();
  }
  assert.equal(t.passes(), 0, "no pass");
  assert.equal(layoutReads, 0, "no layout read");
  t.stop();
});

test("watchPanels: each real panel change is exactly one pass", () => {
  const t = setup();
  t.frame();
  const one = (what: string, act: () => void) => {
    t.reset();
    act();
    t.frame();
    t.frame(); // nothing left over
    assert.equal(t.passes(), 1, what);
  };
  one("a panel resized", () => resized(t.legend));
  one("a panel's part resized", () => resized(t.navPart));
  one("a panel added", () => { const card = t.root.append(new FakeEl(["card"])); childList(t.root, [card], []); });
  const card = t.root.querySelector(".card")!;
  one("the added panel is now watched (it resizes)", () => resized(card));
  one("a panel removed", () => { card.remove(); childList(t.root, [], [card]); });
  one("a class change on a panel", () => attribute(t.legend, "class"));
  one("its inline position changed (a saved spot restored)", () => attribute(t.legend, "style"));
  one("the page's docking flags changed", () => attribute(t.root, "data-vt-timescrub-open"));
  one("the window resized", () => t.win.dispatch("resize"));
  one("a drag ended", () => t.win.dispatch("pointerup"));
  one("a panel finished sliding in", () => t.root.dispatch("transitionend", t.legend));
  // several changes in one frame: still one pass
  one("three changes in one frame", () => { resized(t.legend); attribute(t.legend, "class"); t.win.dispatch("resize"); });
  // a removed panel is no longer watched
  t.reset();
  resized(card);
  t.root.dispatch("transitionend", card);
  t.frame();
  assert.equal(t.passes(), 0, "a gone panel's resize is not news");
  t.stop();
  // after teardown nothing runs
  resized(t.legend);
  t.win.dispatch("resize");
  t.frame();
  assert.equal(t.passes(), 0);
});
