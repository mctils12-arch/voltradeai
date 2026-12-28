// A refresh that fails must not take the figures off the screen: the page keeps
// the last good answer and says when it is from.
import { dayWords } from "./dayWords";

export interface Kept<T> { key: string; data: T; at: number }

/** The newest good answer for `key`: the one that just came, or the one before
 *  it when this one is missing or is an error in a normal answer's clothes. */
export function keepGood<T extends object>(kept: Kept<T> | null, key: string | null, answer: T | undefined, at: number): Kept<T> | null {
  if (!key) return null;
  if (answer && !(answer as { error?: unknown }).error) return kept?.key === key && kept.data === answer && kept.at === at ? kept : { key, data: answer, at };
  return kept?.key === key ? kept : null;
}

const two = (n: number) => String(n).padStart(2, "0");

/** "These figures are from 3:58 PM. The refresh failed." The day is named when it is not today. */
export function staleLine(at: number, now: number = Date.now()): string {
  const d = new Date(at), t = new Date(now);
  const time = d.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" });
  const day = d.toDateString() === t.toDateString() ? "" : `${dayWords(`${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())}`, t.getFullYear())}, `;
  return `These figures are from ${day}${time}. The refresh failed.`;
}
