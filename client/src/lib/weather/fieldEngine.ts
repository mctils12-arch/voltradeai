// fieldEngine — holds the decoded grids and answers the map's questions.
// Lives in fieldWorker.ts; split out so node tests drive it without a Worker.

import { decodeGrib2 } from "./grib2.ts";
import { FIELD_IDX, type FieldId, type GfsStep } from "./gfs.ts";
import {
  FieldGrid, M_S_TO_KT, NI, NJ, TEMP_STOPS, WIND_STOPS, buildLut, flowTile, freezingLine, latticePoints,
  renderTile, smoothGrid, speedGrid, windFromDeg, type Clearing, type FlowTile, type Lattice,
} from "./field.ts";

export type TileKind = "wind" | "temp";

export interface PointReading {
  lon: number;
  lat: number;
  /** m/s, and degrees the wind comes from; null when wind is not loaded */
  windMs: number | null;
  windFrom: number | null;
  /** °C; null when temperature is not loaded */
  tempC: number | null;
}

/** Decode a message and refuse it unless it is exactly the field and hour we asked for. */
export function readField(id: FieldId, bytes: ArrayBuffer, step: GfsStep): FieldGrid {
  const f = decodeGrib2(bytes), want = FIELD_IDX[id];
  if (f.ni !== NI || f.nj !== NJ || f.lat0 !== 90 || f.lon0 !== 0 || !f.northFirst) throw new Error("unexpected GFS grid");
  if (f.discipline !== 0 || f.category !== want.category || f.parameter !== want.parameter) throw new Error(`GFS sent a different field than ${want.param}`);
  if (f.refTimeMs !== step.runMs) throw new Error("GFS sent a different model run");
  if (id === "t2") for (let i = 0; i < f.values.length; i++) f.values[i] -= 273.15;
  return new FieldGrid(f.values);
}

export class FieldEngine {
  private u: FieldGrid | null = null;
  private v: FieldGrid | null = null;
  private speed: FieldGrid | null = null;
  private temp: FieldGrid | null = null;
  private tempSmooth: FieldGrid | null = null;
  private readonly windLut = buildLut(WIND_STOPS);
  private readonly tempLut = buildLut(TEMP_STOPS);

  setWind(u: FieldGrid, v: FieldGrid): void { this.u = u; this.v = v; this.speed = speedGrid(u, v); }
  setTemp(t: FieldGrid): void { this.temp = t; this.tempSmooth = smoothGrid(t); }
  drop(kind: TileKind): void {
    if (kind === "wind") this.u = this.v = this.speed = null;
    else this.temp = this.tempSmooth = null;
  }

  tile(kind: TileKind, z: number, x: number, y: number, size: number): Uint8ClampedArray | null {
    if (kind === "wind") return this.speed ? renderTile(this.speed, z, x, y, size, this.windLut, M_S_TO_KT) : null;
    if (!this.temp || !this.tempSmooth) return null;
    const contours = freezingLine(z);
    return renderTile(this.temp, z, x, y, size, this.tempLut, 1, contours ? { grid: this.tempSmooth, contours } : null);
  }

  flow(z: number, x: number, y: number, perSide: number, clear: readonly Clearing[] = []): FlowTile | null {
    return this.u && this.v ? flowTile(this.u, this.v, z, x, y, perSide, clear) : null;
  }

  at(lon: number, lat: number): PointReading {
    const a = this.u?.at(lon, lat), b = this.v?.at(lon, lat);
    const wind = a !== undefined && b !== undefined;
    return {
      lon, lat,
      windMs: wind ? Math.hypot(a, b) : null,
      windFrom: wind ? windFromDeg(a, b) : null,
      tempC: this.temp ? this.temp.at(lon, lat) : null,
    };
  }

  labels(l: Lattice): PointReading[] { return latticePoints(l).map(([lon, lat]) => this.at(lon, lat)); }
}
