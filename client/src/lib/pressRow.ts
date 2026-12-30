// A table row that opens something on a click must open it from the keyboard
// too: Tab reaches it, Enter or Space presses it. Three tables only took a
// mouse or a finger (page review 2026-12-27).
export interface RowKey { key: string; target: unknown; currentTarget: unknown; preventDefault: () => void }

export function pressRow(press: () => void) {
  return {
    tabIndex: 0,
    onClick: press,
    onKeyDown: (e: RowKey) => {
      if (e.target !== e.currentTarget) return; // a button or link inside the row keeps its own keys
      if (e.key !== "Enter" && e.key !== " ") return;
      e.preventDefault();
      press();
    },
  };
}
