import { Fragment, useEffect, useState } from "react";
import { Link } from "wouter";
import { apiRequest } from "@/lib/queryClient";
import { extractErrorMessage } from "@/lib/errorText";
import { Button, Figure, Notice } from "@/components/house";
import "../house.account.css";
import { dayWords } from "@/lib/dayWords";
import { PlaneKeyPanel } from "./planeKey";

/**
 * /account/api-keys — self-serve preview API key management (PLATFORM
 * INTEGRATION P3, research/platform_program.md). Every key issued here is
 * the fixed "dev" preview tier — free, instant, bound to the logged-in
 * account. No billing, no checkout, no pricing enablement: this replaces
 * "join the waitlist and wait for an email" with an instant preview key at
 * the SAME limits, nothing more. Full docs live on /developers.
 */

interface AuthMe { authenticated: boolean; email?: string; isOwner?: boolean }
interface ApiKeySummary {
  id: number;
  label: string;
  keyPreview: string;
  createdAt: number;
  lastUsedAt: number | null;
  revokedAt: number | null;
  usageToday: number;
}
interface KeysResponse {
  keys: ApiKeySummary[];
  max_keys: number;
  tier: string;
  limits: { perMinute: number; perDay: number };
}
interface UsageHistory {
  label: string;
  keyPreview: string;
  days: number;
  history: { date: string; count: number }[];
  total: number;
}

function fmtDate(ms: number | null): string {
  if (!ms) return "never";
  return new Date(ms).toLocaleString();
}

export default function ApiKeysPage() {
  const [me, setMe] = useState<AuthMe | null>(null);
  const [meFailed, setMeFailed] = useState(false);
  const [data, setData] = useState<KeysResponse | null>(null);
  const [loadErr, setLoadErr] = useState<string | null>(null);
  const [label, setLabel] = useState("");
  const [creating, setCreating] = useState(false);
  const [createErr, setCreateErr] = useState<string | null>(null);
  const [justCreated, setJustCreated] = useState<{ key: string; label: string } | null>(null);
  const [copied, setCopied] = useState(false);
  const [revokingId, setRevokingId] = useState<number | null>(null);
  const [confirmId, setConfirmId] = useState<number | null>(null);
  const [openUsageId, setOpenUsageId] = useState<number | null>(null);
  const [usage, setUsage] = useState<Record<number, UsageHistory | "loading" | "error">>({});

  const loadKeys = () => {
    apiRequest("GET", "/api/account/api-keys")
      .then((r) => r.json())
      .then((d) => { setData(d); setLoadErr(null); })
      .catch(() => setLoadErr("Couldn't load your keys. Try refreshing the page."));
  };

  const readAccount = () => {
    setMeFailed(false);
    apiRequest("GET", "/api/auth/me")
      .then((r) => r.json())
      .then((d) => { setMe(d); if (d.authenticated) loadKeys(); })
      .catch(() => setMeFailed(true)); // not "signed out": we could not ask
  };
  useEffect(readAccount, []);

  const createKey = async (e: React.FormEvent) => {
    e.preventDefault();
    setCreating(true);
    setCreateErr(null);
    try {
      const r = await apiRequest("POST", "/api/account/api-keys", { label });
      const d = await r.json();
      setJustCreated({ key: d.key, label: d.label });
      setLabel("");
      loadKeys();
    } catch (err) {
      setCreateErr(extractErrorMessage(err, "Couldn't create a key. Try again."));
    } finally {
      setCreating(false);
    }
  };

  const revoke = async (id: number) => {
    setConfirmId(null);
    setRevokingId(id);
    try {
      await apiRequest("DELETE", `/api/account/api-keys/${id}`);
      loadKeys();
    } catch {
      setLoadErr("Couldn't revoke that key. Try again.");
    } finally {
      setRevokingId(null);
    }
  };

  const toggleUsage = (id: number) => {
    if (openUsageId === id) { setOpenUsageId(null); return; }
    setOpenUsageId(id);
    if (usage[id] && usage[id] !== "error") return;
    setUsage((prev) => ({ ...prev, [id]: "loading" }));
    apiRequest("GET", `/api/account/api-keys/${id}/usage?days=14`)
      .then((r) => r.json())
      .then((d: UsageHistory) => setUsage((prev) => ({ ...prev, [id]: d })))
      .catch(() => setUsage((prev) => ({ ...prev, [id]: "error" })));
  };

  const copyKey = (key: string) => {
    navigator.clipboard?.writeText(key).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    }).catch(() => {});
  };

  if (!me) {
    return (
      <div className="vt-dev-page vt-h-acct">
        {meFailed
          ? <Notice tone="bad" title="Your account didn't load" action={<Button onClick={readAccount}>Try again</Button>}>It may be a short outage.</Notice>
          : <Notice>Loading your account…</Notice>}
      </div>
    );
  }

  if (!me.authenticated) {
    return (
      <div className="vt-dev-page vt-h-acct">
        <header className="vt-h-acct-head">
          <h1>My API keys</h1>
          <p>Log in to make preview API keys for your account. They are free during the preview.</p>
          <Link href="/login?next=/apikeys" className="vt-h-btn" data-kind="primary">Log in</Link>
        </header>
      </div>
    );
  }

  const activeCount = data ? data.keys.filter((k) => !k.revokedAt).length : 0;

  return (
    <div className="vt-dev-page vt-h-acct">
      <header className="vt-h-acct-head">
        <h1>My API keys</h1>
        <p>
          Preview keys for the /api/v1 data product. They are free, work right away, and are capped at{" "}
          {data ? `${data.limits.perMinute.toLocaleString()} requests a minute and ${data.limits.perDay.toLocaleString()} in a rolling 24 hours` : "the preview limits"}.
          The full endpoint reference and examples are on the <Link href="/developers">developers page</Link>.
        </p>
      </header>

      <section className="vt-h-acct-sec">
        <header><h2>Generate a new key</h2><span>Preview, free</span></header>
        {data && activeCount >= data.max_keys ? (
          <Notice>You've reached the preview limit of {data.max_keys} active keys. Revoke one below to make room.</Notice>
        ) : (
          <form className="vt-h-acct-form" onSubmit={createKey}>
            <label className="vt-h-field">
              Label
              <input
                type="text" placeholder='For example "local dev"' value={label}
                className="vt-h-input" maxLength={60} aria-label="Key label"
                onChange={(e) => setLabel(e.target.value)}
              />
            </label>
            <Button type="submit" kind="primary" disabled={creating}>{creating ? "Generating…" : "Generate key"}</Button>
          </form>
        )}
        {createErr && <Notice tone="bad">{createErr}</Notice>}

        {justCreated && (
          <div className="vt-h-acct-reveal">
            <p role="status">Save this key now. It will not be shown again.</p>
            <div className="vt-h-acct-code">
              <pre className="vt-dev-code">{justCreated.key}</pre>
              <Button onClick={() => copyKey(justCreated.key)}>{copied ? "Copied" : "Copy"}</Button>
            </div>
          </div>
        )}
      </section>

      <section className="vt-h-acct-sec">
        <header><h2>Your keys</h2></header>
        {loadErr && <Notice tone="bad">{loadErr}</Notice>}
        {!data && !loadErr && <Notice>Loading your keys…</Notice>}
        {data && data.keys.length === 0 && (
          <Notice>No keys yet. Generate one above to start calling /api/v1.</Notice>
        )}
        {data && data.keys.length > 0 && (
          <div className="vt-h-scroll">
            <table className="vt-h-table vt-h-acct-table vt-h-stack">
              <thead>
                <tr>
                  <th>Label</th><th>Key</th><th>Created</th><th>Last used</th><th data-n>Requests today</th><th>Status</th><th aria-label="Actions" />
                </tr>
              </thead>
              <tbody>
                {data.keys.map((k) => (
                  <Fragment key={k.id}>
                    <tr>
                      <td>{k.label}</td>
                      <td data-l="Key"><code>{k.keyPreview}</code></td>
                      <td data-l="Created">{fmtDate(k.createdAt)}</td>
                      <td data-l="Last used">{fmtDate(k.lastUsedAt)}</td>
                      <td data-n data-l="Requests today">{k.usageToday.toLocaleString()}</td>
                      <td data-l="Status">{k.revokedAt ? <Figure tone="quiet">Revoked</Figure> : <Figure tone="good">Active</Figure>}</td>
                      <td data-wide="">
                        <span className="vt-h-acct-actions">
                          <Button kind="bare" aria-expanded={openUsageId === k.id} onClick={() => toggleUsage(k.id)}>
                            {openUsageId === k.id ? "Hide usage" : "Usage"}
                          </Button>
                          {!k.revokedAt && (
                            <Button disabled={revokingId === k.id || confirmId === k.id} onClick={() => setConfirmId(k.id)}>
                              {revokingId === k.id ? "Revoking…" : "Revoke"}
                            </Button>
                          )}
                        </span>
                      </td>
                    </tr>
                    {confirmId === k.id && !k.revokedAt && (
                      <tr className="vt-h-acct-usage">
                        <td colSpan={7}>
                          <div>
                            <Notice
                              tone="warn" title={`Revoke ${k.label}?`}
                              action={
                                <span className="vt-h-acct-actions">
                                  <Button onClick={() => revoke(k.id)}>Yes, revoke it</Button>
                                  <Button kind="bare" onClick={() => setConfirmId(null)}>Keep it</Button>
                                </span>
                              }
                            >
                              Anything that uses this key stops working right away, and a revoked key can&apos;t be brought back.
                            </Notice>
                          </div>
                        </td>
                      </tr>
                    )}
                    {openUsageId === k.id && (
                      <tr className="vt-h-acct-usage">
                        <td colSpan={7}>
                          <div><UsageHistoryPanel state={usage[k.id]} /></div>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {data && data.keys.length > 0 && (
          <p className="vt-h-note">
            Requests today counts one UTC day, from midnight UTC, and includes refused requests.
            {data.keys.some((k) => k.keyPreview.startsWith("ID ")) ? " An older key shows an ID instead of its last four characters. The ID is not part of the key." : null}
          </p>
        )}
      </section>

      {me.isOwner && <PlaneKeyPanel />}

      <section className="vt-h-acct-sec">
        <header><h2>Billing</h2></header>
        <div className="vt-h-acct-text">
          <p>
            API keys are free. There is no charge for the keys on this page, so
            there are no invoices to show here.
          </p>
        </div>
      </section>
    </div>
  );
}

function UsageHistoryPanel({ state }: { state: UsageHistory | "loading" | "error" | undefined }) {
  if (!state || state === "loading") return <Notice>Loading usage history…</Notice>;
  if (state === "error") return <Notice tone="bad">Couldn't load usage history. Try again.</Notice>;
  const max = Math.max(1, ...state.history.map((d) => d.count));
  return (
    <>
      <p className="vt-h-note">
        Last {state.days} days: {state.total.toLocaleString()} requests in total.
      </p>
      <div className="vt-h-acct-bars">
        <div>
          {state.history.map((d) => (
            <div key={d.date} className="vt-h-acct-bar" title={`${dayWords(d.date)}: ${d.count.toLocaleString()} requests`}>
              <b>{d.count.toLocaleString()}</b>
              <i><u style={{ height: `${Math.max(2, (d.count / max) * 100)}%` }} /></i>
              <span>{dayWords(d.date)}</span>
            </div>
          ))}
        </div>
      </div>
    </>
  );
}
