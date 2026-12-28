// The period codes in two SEC file names, in words.

const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

/** Fails-to-deliver half-month files: "202607b" -> "second half of July 2026". */
export function halfMonthLabel(period: string): string {
  const m = /^(\d{4})(0[1-9]|1[0-2])([ab])$/.exec(period);
  return m ? `${m[3] === "a" ? "first" : "second"} half of ${MONTHS[Number(m[2]) - 1]} ${m[1]}` : period;
}

/** Market structure quarter files: "2026q1" or "2026Q1" -> "the first quarter of 2026". */
export function quarterFileLabel(period: string): string {
  const m = /^(\d{4})[-_ ]?q([1-4])$/i.exec(period);
  return m ? `the ${["first", "second", "third", "fourth"][Number(m[2]) - 1]} quarter of ${m[1]}` : period;
}
