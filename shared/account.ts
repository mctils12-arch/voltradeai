// The account rules the server enforces and the pages show, in one place.

/** Longest display name. */
export const NAME_MAX = 60;
/** Shortest NEW password; an older, shorter one still signs in. */
export const PASSWORD_MIN = 8;

/** The map's own settings on a device (localStorage), which a profile can carry to another device. */
export const MAP_SETTING_KEYS = [
  "vt-units", "vt-time-display", "vt-map-view", "vt-map-preset", "vt-map-globe", "vt-terrain-exag",
  "vt-panel-layout-v1", "vt-line-color-by", "vt-region-picker-v1", "vt-3d-city", "vt-plane-watchlist",
] as const;
