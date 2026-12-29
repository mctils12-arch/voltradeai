/** AIS counts speed to 102.2 kt, where 102.2 means "or more", and sends 102.3
 *  for "not available". Neither is a measured speed, so neither draws a line. */
export const SOG_OFF_SCALE = 102.2;

/** Whether a ship gets the line that shows where it is heading: only when it
 *  reports both a course and a real speed, and is moving. */
export function vesselDrawsHeadingLine(v: { sog?: number | null; cog?: number | null }): boolean {
  return v.cog != null && v.cog < 360 && v.sog != null && v.sog > 0.5 && v.sog < SOG_OFF_SCALE;
}
