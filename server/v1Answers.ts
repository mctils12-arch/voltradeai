// Small pieces of /api/v1 answers that the open /api/data copies share (2026-12-28).
import { largestContracts } from "./usaSpending";

/** ?top= as a row count: 1..max, `fallback` when nothing readable was sent. */
export function topCount(raw: unknown, fallback: number, max: number): number {
  const n = Number.parseInt(String(raw ?? ""), 10);
  return Number.isFinite(n) ? Math.min(max, Math.max(1, n)) : fallback;
}

/** The archive's growth figures without the folder they sit in. */
export function publicArchiveStats<T extends { base?: unknown }>(stats: T): Omit<T, "base"> {
  const { base: _folder, ...rest } = stats;
  return rest;
}

export const V1_CONTRACTS_CAP = 500;

/** The largest contract actions by size, as the open page lists them, with how many are held and how many are here. */
export function contractsPart<T extends { amt: number }>(txns: readonly T[]): { total: number; returned: number; contracts: T[] } {
  const contracts = largestContracts(txns, V1_CONTRACTS_CAP);
  return { total: txns.length, returned: contracts.length, contracts };
}
