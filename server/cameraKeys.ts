/**
 * The camera sources that need a (free) API key, read in one place so the
 * layer registry's `requiresEnv` gate is checkable (layerRuntimeStatus ratchet):
 * each getter reads the live process env, so a key set in Railway takes effect
 * on the adapter's next catalog read. Unset -> that adapter serves no cameras
 * and /api/data/layers reports the layer awaiting_key.
 */
export const cameraKeyEnv: NodeJS.ProcessEnv = {
  get OHGO_API_KEY() { return process.env.OHGO_API_KEY; },
  get GA511_API_KEY() { return process.env.GA511_API_KEY; },
  get AZ511_API_KEY() { return process.env.AZ511_API_KEY; },
  get NV511_API_KEY() { return process.env.NV511_API_KEY; },
  get ID511_API_KEY() { return process.env.ID511_API_KEY; },
  get UDOT_TRAFFIC_API_KEY() { return process.env.UDOT_TRAFFIC_API_KEY; },
};
