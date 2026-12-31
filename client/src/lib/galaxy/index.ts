// galaxy: the way in for the space view, loaded only once the camera has left the Earth and the Moon behind.
import { mountDeepSky, type DeepSky } from "./deepSky";
import { milkyWay } from "./milkyWay";

export const mountGalaxy = (onUpdate: () => void): DeepSky | null => mountDeepSky(onUpdate, milkyWay, []);
