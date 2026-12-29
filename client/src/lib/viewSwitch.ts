// THE 2D / 3D VIEW SWITCH (owner's layout 2026-12-16: "Navigation cluster,
// bottom right: the existing pan/tilt/zoom/compass controls, unchanged in
// behavior, plus the 2D/3D switch folded into it." and "The rail button
// becomes a single "2D / 3D" view switch (keep it, the owner likes it).")
//
// What the switch says for a given projection state. Pure, so the wording and
// the state it shows are tested without a browser; components/MapNavCluster
// draws it (in the cluster, and beside the north-lock button wherever the
// cluster folds to that button), pages/datamap owns the state.
//
// The behaviour is the rail button's, unchanged: pressed = the globe is
// drawn; disabled, with the reason in its title, when the runtime cannot draw
// a globe (the map stays flat, never broken). New: both views are written on
// the control and the one the map is drawn in is lit, so the state reads at a
// glance (the rail button showed one icon, the action).

export type GlobeSupport = "unknown" | "ok" | "unavailable";

export interface ViewSwitchState {
  /** the saved preference: draw the globe */
  globeOn: boolean;
  /** whether the loaded map runtime can draw one */
  support: GlobeSupport;
  /** the view is out in space: the Earth there is a globe whatever is saved */
  inSpace?: boolean;
}

export const VIEW_2D = "2D";
export const VIEW_3D = "3D";
export type ViewName = typeof VIEW_2D | typeof VIEW_3D;
/** the two labels, in the order they are written on the control */
export const VIEW_SWITCH_OPTIONS: readonly ViewName[] = [VIEW_2D, VIEW_3D];

export const VIEW_SWITCH_UNAVAILABLE_TITLE =
  "3D globe unavailable on this device (the map runtime lacks globe projection support) — flat map shown";

export const VIEW_SWITCH_SPACE_TITLE = "In the space view the Earth is always a globe. Fly home to choose 2D or 3D.";

export interface ViewSwitchView {
  /** the view the map is drawn in: the lit label */
  view: ViewName;
  /** aria-pressed: the globe is drawn */
  pressed: boolean;
  disabled: boolean;
  /** the accessible name: what a press does */
  ariaLabel: string;
  title: string;
}

export function viewSwitchView(s: ViewSwitchState): ViewSwitchView {
  if (s.inSpace) return { view: VIEW_3D, pressed: true, disabled: true, ariaLabel: "2D or 3D map", title: VIEW_SWITCH_SPACE_TITLE };
  const unavailable = s.support === "unavailable";
  const globe = s.globeOn && !unavailable;
  return {
    view: globe ? VIEW_3D : VIEW_2D,
    pressed: globe,
    disabled: unavailable,
    ariaLabel: globe ? "Switch to flat map projection" : "Switch to 3D globe projection",
    title: unavailable ? VIEW_SWITCH_UNAVAILABLE_TITLE : globe ? "Switch to flat map" : "Switch to 3D globe",
  };
}
