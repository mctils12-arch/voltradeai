// DeviceStoreRow.tsx — Map settings > Saved maps: how much the on-device map
// store holds, a button that empties it, and the switch (lib/deviceStore).
// Reads the size when the popover opens and after each press, never on a timer.
import { useEffect, useState } from "react";
import { clearDeviceStore, deviceStoreEnabled, deviceStoreStats, deviceStoreSupported, fmtStoreMB, setDeviceStoreEnabled } from "@/lib/deviceStore/client";

export function DeviceStoreRow() {
  const [on, setOn] = useState(deviceStoreEnabled);
  const [bytes, setBytes] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const supported = deviceStoreSupported();
  useEffect(() => {
    let live = true;
    if (supported && on) void deviceStoreStats().then((s) => { if (live) setBytes(s ? s.bytes : null); });
    return () => { live = false; };
  }, [supported, on]);

  const toggle = async () => {
    const next = !on;
    setBusy(true); setOn(next); setBytes(null);
    await setDeviceStoreEnabled(next);
    setBusy(false);
  };
  const clear = async () => {
    setBusy(true);
    const s = await clearDeviceStore();
    if (s) setBytes(s.bytes);
    setBusy(false);
  };

  return (
    <div className="vt-map-settings-row vt-map-settings-row-stack" data-vt-setting="saved-maps">
      <div className="vt-map-settings-inline">
        <span className="vt-map-settings-label">Saved maps</span>
        {on && !!bytes && (
          <button type="button" className="vt-preset-pill" disabled={busy} onClick={() => void clear()} data-vt-saved-maps-clear>Clear</button>
        )}
        <button type="button" className={`vt-preset-pill${on && supported ? " vt-preset-pill-on" : ""}`} aria-pressed={on && supported}
                aria-label="Keep maps on this device" disabled={busy || !supported} onClick={() => void toggle()}>
          {on && supported ? "On" : "Off"}
        </button>
      </div>
      <span className="vt-map-settings-note" role="note" data-vt-saved-maps-note>
        {!supported ? "This browser does not let sites save maps."
          : !on ? "Turn on to keep terrain, Moon and map layers you view on this device, so they open faster next time."
          : `Terrain, Moon and map layers you have viewed open from this device.${bytes == null ? "" : ` Using ${fmtStoreMB(bytes)}.`}`}
      </span>
    </div>
  );
}
