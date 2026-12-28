// THE TOP MENUS (Trade, Data): which one is open and what opened it (2026-12-28 audit: a click on "Data" closed the menu
// the pointer had just opened by resting on it, so a click seemed to do nothing). A press always leaves its menu open,
// unless a press had opened it: then it closes. On a touch screen the browser sends the "pointer is over it" first and
// the press right after, so a first tap opens too.
export interface OpenMenu<Id extends string> { id: Id; by: "hover" | "press" }

export const menuOnHover = <Id extends string>(cur: OpenMenu<Id> | null, id: Id): OpenMenu<Id> =>
  cur?.id === id ? cur : { id, by: "hover" };

export const menuOnPress = <Id extends string>(cur: OpenMenu<Id> | null, id: Id): OpenMenu<Id> | null =>
  cur?.id === id && cur.by === "press" ? null : { id, by: "press" };
