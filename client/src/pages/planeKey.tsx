// The Plane Tracker app's key, on the API keys page (server/planeKey.ts). Shown only to
// the site's owner: anyone else gets a refusal here and sees nothing.
import { useEffect, useState } from "react";
import { apiRequest } from "@/lib/queryClient";

interface PlaneKey { createdAt: number; lastUsedAt: number | null }
interface Answer { key: PlaneKey | null; raw?: string }
const URL = "/api/account/plane-key";
const day = (ms: number) => new Date(ms).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });

export function PlaneKeyPanel() {
  const [state, setState] = useState<Answer | null>(null), [busy, setBusy] = useState(false), [note, setNote] = useState("");
  const ask = async (method: string) => {
    setBusy(true); setNote("");
    try { setState(await (await apiRequest(method, URL)).json() as Answer); }
    catch (e) { console.warn("plane key:", e); if (method !== "GET") setNote("That didn't work. Try again."); }
    finally { setBusy(false); }
  };
  useEffect(() => { void ask("GET"); }, []);
  if (!state) return null;
  const { key, raw } = state;
  const copy = () => navigator.clipboard.writeText(raw ?? "").then(() => setNote("Copied"), () => setNote("Press and hold the key to copy it"));
  return (
    <section className="vt-dev-section">
      <h2>Plane Tracker app</h2>
      <p className="vt-dev-caption">A key for the app on your phone. It can only read the planes on the map: not your saved planes, your account or the bot.</p>
      {raw ? (
        <div className="vt-keys-reveal">
          <p className="vt-keys-reveal-warn">Paste this key into the app now. It won't be shown again.</p>
          <div className="vt-dev-code-row">
            <pre className="vt-dev-code vt-dev-code-inline">{raw}</pre>
            <button type="button" className="vt-dev-copy-btn" onClick={copy}>Copy</button>
          </div>
        </div>
      ) : key ? <p className="vt-dev-caption">Made {day(key.createdAt)}. {key.lastUsedAt ? `Last used ${day(key.lastUsedAt)}.` : "Not used yet."}</p> : null}
      <div className="vt-keys-create">
        <button type="button" disabled={busy} onClick={() => void ask("POST")}>{key ? "Make a new key" : "Make a key"}</button>
      </div>
      {key && <p><button type="button" className="vt-keys-revoke-btn" disabled={busy} onClick={() => void ask("DELETE")}>Turn the key off</button></p>}
      {key && !raw && <p className="vt-dev-caption">A new key turns the old one off.</p>}
      <p className="vt-dev-caption" role="status">{note}</p>
    </section>
  );
}
