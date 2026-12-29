// PROFILE (owner, 2026-12-28: "and a user profile"): /profile, one person's own page.
// Data: server/accountProfile.ts; API keys: server/apiKeyAccounts.ts.
import { useState, type FormEvent, type ReactNode } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { useLocation } from "wouter";
import { apiRequest, queryClient } from "@/lib/queryClient";
import { applyMapSettings, initials, NAME_MAX, newPasswordProblem, PASSWORD_MIN, readMapSettings } from "@/lib/account";
import type { Me } from "@/components/RequireAccount";

interface Profile {
  email: string; name: string | null; joinedAt: string; plan: string; subscriptionStatus: string | null;
  activeApiKeys: number; keptDevices: number; mapSavedAt: number | null; canDelete: boolean;
}
interface ApiKey { id: number; label: string; keyPreview: string; createdAt: number; lastUsedAt: number | null; revokedAt: number | null }
interface Keys { keys: ApiKey[]; max_keys: number; limits: { perMinute: number; perDay: number } }
type Said = { ok: boolean; text: string } | null;

const PROFILE = ["/api/account/profile"], KEYS = ["/api/account/api-keys"];
const day = (t: string | number) => new Date(t).toLocaleDateString("en-US", { year: "numeric", month: "long", day: "numeric" });
const PLAN: Record<string, string> = { free: "Free", owner: "Site owner", pro: "Pro" };

/** apiRequest throws "<status>: <body>"; the body's own words are what a person can use. */
function why(e: unknown): string {
  const m = e instanceof Error ? e.message : "";
  try { return (JSON.parse(m.slice(m.indexOf(":") + 1)) as { error?: string }).error || "That didn't work. Try again."; }
  catch { return "No answer from the site. Try again."; }
}
async function call<T>(method: string, url: string, body?: unknown): Promise<T> {
  return (await apiRequest(method, url, body)).json() as Promise<T>;
}

function Row({ title, note, children }: { title: string; note?: ReactNode; children: ReactNode }) {
  return <section className="vt-acct-row"><div><h2>{title}</h2>{note && <p>{note}</p>}</div><div>{children}</div></section>;
}
const Said = ({ said }: { said: Said }) => (said ? <p role="status" className={said.ok ? "vt-acct-ok" : "vt-acct-bad"}>{said.text}</p> : null);

function Details({ p }: { p: Profile }) {
  const [name, setName] = useState(p.name ?? "");
  const [said, setSaid] = useState<Said>(null);
  const save = useMutation({
    mutationFn: () => call<Profile>("PATCH", "/api/account/profile", { name }),
    onSuccess: (d) => { queryClient.setQueryData(PROFILE, d); setName(d.name ?? ""); setSaid({ ok: true, text: "Saved." }); },
    onError: (e) => setSaid({ ok: false, text: why(e) }),
  });
  return (
    <form className="vt-acct-form" onSubmit={(e) => { e.preventDefault(); save.mutate(); }}>
      <label>Name<input value={name} maxLength={NAME_MAX} autoComplete="name" onChange={(e) => { setName(e.target.value); setSaid(null); }} /></label>
      <label>Email<input value={p.email} readOnly type="email" /></label>
      <div className="vt-acct-actions">
        <button className="vt-acct-btn vt-acct-btn-main" disabled={save.isPending || name.trim() === (p.name ?? "")}>{save.isPending ? "Saving…" : "Save name"}</button>
        <Said said={said} />
      </div>
    </form>
  );
}

function Password({ email }: { email: string }) {
  const [now, setNow] = useState(""), [next, setNext] = useState(""), [again, setAgain] = useState("");
  const [said, setSaid] = useState<Said>(null);
  const change = useMutation({
    mutationFn: () => call("POST", "/api/account/password", { currentPassword: now, newPassword: next }),
    onSuccess: () => { setNow(""); setNext(""); setAgain(""); setSaid({ ok: true, text: "Password changed. Your other devices are signed out." }); void queryClient.invalidateQueries({ queryKey: PROFILE }); },
    onError: (e) => setSaid({ ok: false, text: why(e) }),
  });
  const submit = (e: FormEvent) => {
    e.preventDefault();
    const bad = newPasswordProblem(next, again);
    if (bad) setSaid({ ok: false, text: bad }); else change.mutate();
  };
  return (
    <form className="vt-acct-form" onSubmit={submit}>
      <input type="email" value={email} readOnly hidden autoComplete="username" />
      <label>Current password<input type="password" required autoComplete="current-password" value={now} onChange={(e) => setNow(e.target.value)} /></label>
      <label>New password<input type="password" required minLength={PASSWORD_MIN} autoComplete="new-password" value={next} onChange={(e) => setNext(e.target.value)} /></label>
      <label>New password again<input type="password" required autoComplete="new-password" value={again} onChange={(e) => setAgain(e.target.value)} /></label>
      <div className="vt-acct-actions">
        <button className="vt-acct-btn" disabled={change.isPending || !now || !next}>{change.isPending ? "Changing…" : "Change password"}</button>
        <Said said={said} />
      </div>
    </form>
  );
}

function Devices() {
  const [said, setSaid] = useState<Said>(null);
  const end = useMutation({
    mutationFn: () => call<{ ended: number }>("POST", "/api/account/sign-out-others"),
    onSuccess: () => { setSaid({ ok: true, text: "Every other device is signed out." }); void queryClient.invalidateQueries({ queryKey: PROFILE }); },
    onError: (e) => setSaid({ ok: false, text: why(e) }),
  });
  return (
    <div className="vt-acct-actions">
      <button className="vt-acct-btn" disabled={end.isPending} onClick={() => end.mutate()}>Sign out my other devices</button>
      <Said said={said} />
    </div>
  );
}

function MapSettings({ savedAt }: { savedAt: number | null }) {
  const [said, setSaid] = useState<Said>(null);
  const save = useMutation({
    mutationFn: () => call("PUT", "/api/account/map-settings", { settings: readMapSettings(window.localStorage) }),
    onSuccess: () => { setSaid({ ok: true, text: "Saved to your account." }); void queryClient.invalidateQueries({ queryKey: PROFILE }); },
    onError: (e) => setSaid({ ok: false, text: why(e) }),
  });
  const use = useMutation({
    mutationFn: () => call<{ settings: Record<string, string> | null }>("GET", "/api/account/map-settings"),
    onSuccess: (d) => { if (d.settings) { applyMapSettings(window.localStorage, d.settings); setSaid({ ok: true, text: "This device now uses your saved map." }); } },
    onError: (e) => setSaid({ ok: false, text: why(e) }),
  });
  return (
    <div className="vt-acct-form">
      <p className="vt-acct-note">{savedAt ? `Last saved ${day(savedAt)}.` : "Nothing saved yet."}</p>
      <div className="vt-acct-actions">
        <button className="vt-acct-btn" disabled={save.isPending} onClick={() => save.mutate()}>Save this device&rsquo;s map</button>
        {savedAt !== null && <button className="vt-acct-btn" disabled={use.isPending} onClick={() => use.mutate()}>Use my saved map here</button>}
      </div>
      <Said said={said} />
    </div>
  );
}

function ApiKeys() {
  const { data, isError, refetch } = useQuery<Keys>({ queryKey: KEYS });
  const [label, setLabel] = useState("");
  const [fresh, setFresh] = useState<string | null>(null);
  const [said, setSaid] = useState<Said>(null);
  const done = () => { void queryClient.invalidateQueries({ queryKey: KEYS }); };
  const create = useMutation({
    mutationFn: () => call<{ key: string }>("POST", "/api/account/api-keys", { label }),
    onSuccess: (d) => { setFresh(d.key); setLabel(""); setSaid(null); done(); },
    onError: (e) => setSaid({ ok: false, text: why(e) }),
  });
  const revoke = useMutation({
    mutationFn: (id: number) => call("DELETE", `/api/account/api-keys/${id}`),
    onSuccess: () => { setSaid({ ok: true, text: "Key turned off." }); done(); },
    onError: (e) => setSaid({ ok: false, text: why(e) }),
  });
  const copy = (key: string) => {
    navigator.clipboard?.writeText(key).then(() => setSaid({ ok: true, text: "Copied." }), () => setSaid({ ok: false, text: "Select the key and copy it by hand." }));
  };
  if (isError) return <div className="vt-acct-actions"><p className="vt-acct-bad">Your keys didn&rsquo;t load.</p><button className="vt-acct-btn" onClick={() => void refetch()}>Try again</button></div>;
  if (!data) return <p className="vt-acct-note">Loading your keys…</p>;
  const active = data.keys.filter((k) => !k.revokedAt);
  return (
    <>
      {fresh && (
        <div className="vt-acct-newkey">
          <p className="vt-acct-ok">Your new key. Copy it now, it&rsquo;s shown only once.</p>
          <code>{fresh}</code>
          <div className="vt-acct-actions"><button className="vt-acct-btn" onClick={() => copy(fresh)}>Copy key</button><button className="vt-acct-btn vt-acct-btn-quiet" onClick={() => { setFresh(null); setSaid(null); }}>I&rsquo;ve saved it</button></div>
        </div>
      )}
      {active.length > 0 && (
        <ul className="vt-acct-keys">
          {active.map((k) => (
            <li key={k.id}>
              <div><b>{k.label}</b><span>Made {day(k.createdAt)}, {k.lastUsedAt ? `last used ${day(k.lastUsedAt)}` : "never used"}</span></div>
              <button className="vt-acct-btn vt-acct-btn-danger" disabled={revoke.isPending} aria-label={`Turn off the key ${k.label}`} onClick={() => revoke.mutate(k.id)}>Turn off</button>
            </li>
          ))}
        </ul>
      )}
      {active.length >= data.max_keys ? <p className="vt-acct-note">You have {data.max_keys} keys, the most an account can have. Turn one off to make another.</p> : (
        <form className="vt-acct-form" onSubmit={(e) => { e.preventDefault(); create.mutate(); }}>
          <label>What is the key for?<input value={label} maxLength={60} required placeholder="For example, my laptop" onChange={(e) => setLabel(e.target.value)} /></label>
          <div className="vt-acct-actions"><button className="vt-acct-btn" disabled={create.isPending || !label.trim()}>{create.isPending ? "Making it…" : "Make a key"}</button></div>
        </form>
      )}
      <div style={{ marginTop: 16 }}><Said said={said} /></div>
    </>
  );
}

interface PrivatePlanes { locked: boolean; why: string | null; on: boolean; list: { ready: boolean; reason: string | null; published: string | null; good_through: string | null } }
const PRIVATE = ["/api/account/private-planes/state"];
/** The site owner only: planes on the FAA's private list, and the weekly file that names them. */
function PrivatePlanesRow() {
  const { data, isError } = useQuery<PrivatePlanes>({ queryKey: PRIVATE });
  const [said, setSaid] = useState<Said>(null);
  const [published, setPublished] = useState(""), [list, setList] = useState<File | null>(null), [removals, setRemovals] = useState<File | null>(null), [smaller, setSmaller] = useState(false);
  const flip = useMutation({
    mutationFn: (on: boolean) => call<PrivatePlanes>("POST", PRIVATE[0], { on }),
    onSuccess: (d) => { queryClient.setQueryData(PRIVATE, d); setSaid(null); },
    onError: (e) => setSaid({ ok: false, text: why(e) }),
  });
  const upload = useMutation({
    mutationFn: async () => call<PrivatePlanes>("POST", "/api/account/private-planes/list", { published, list: await (list as File).text(), removals: removals ? await removals.text() : null, confirmSmaller: smaller }),
    onSuccess: (d) => { queryClient.setQueryData(PRIVATE, d); setList(null); setRemovals(null); setSmaller(false); setSaid({ ok: true, text: "The list is in use." }); },
    onError: (e) => setSaid({ ok: false, text: why(e) }),
  });
  if (isError) return <p className="vt-acct-bad">This part didn&rsquo;t load.</p>;
  if (!data) return <p className="vt-acct-note">Loading…</p>;
  return (
    <div className="vt-acct-form">
      <label className="vt-acct-check"><input type="checkbox" checked={data.on} disabled={data.locked || flip.isPending} onChange={(e) => flip.mutate(e.target.checked)} /> Show their flight plans on my account</label>
      {data.why && <p className="vt-acct-note">{data.why}</p>}
      <p className="vt-acct-note">{data.list.ready ? `The list from ${data.list.published} is in use, good through ${data.list.good_through}.` : `Not ready: ${data.list.reason ?? "no list yet"}.`}</p>
      <form className="vt-acct-form" onSubmit={(e) => { e.preventDefault(); upload.mutate(); }}>
        <label>Date of the new list<input type="date" required value={published} onChange={(e) => setPublished(e.target.value)} /></label>
        <label>List file<input type="file" required accept=".txt,.csv,text/plain,text/csv" onChange={(e) => setList(e.target.files?.[0] ?? null)} /></label>
        <label>Removals file, if there is one<input type="file" accept=".txt,.csv,text/plain,text/csv" onChange={(e) => setRemovals(e.target.files?.[0] ?? null)} /></label>
        <label className="vt-acct-check"><input type="checkbox" checked={smaller} onChange={(e) => setSmaller(e.target.checked)} /> This list is meant to be much shorter than the last one</label>
        <div className="vt-acct-actions"><button className="vt-acct-btn" disabled={upload.isPending || !list || !published}>{upload.isPending ? "Checking…" : "Use this list"}</button><Said said={said} /></div>
      </form>
    </div>
  );
}

function DeleteAccount({ allowed }: { allowed: boolean }) {
  const [open, setOpen] = useState(false);
  const [password, setPassword] = useState("");
  const [said, setSaid] = useState<Said>(null);
  const gone = useMutation({
    mutationFn: () => call("DELETE", "/api/account", { password }),
    onSuccess: () => window.location.assign("/"),
    onError: (e) => setSaid({ ok: false, text: why(e) }),
  });
  if (!allowed) return <p className="vt-acct-note">This is the site owner&rsquo;s account, so it can&rsquo;t be deleted here.</p>;
  if (!open) return <button className="vt-acct-btn vt-acct-btn-danger" onClick={() => setOpen(true)}>Delete my account</button>;
  return (
    <form className="vt-acct-form" onSubmit={(e) => { e.preventDefault(); gone.mutate(); }}>
      <label>Your password, to confirm<input type="password" required autoFocus autoComplete="current-password" value={password} onChange={(e) => { setPassword(e.target.value); setSaid(null); }} /></label>
      <div className="vt-acct-actions">
        <button className="vt-acct-btn vt-acct-btn-danger" disabled={gone.isPending || !password}>{gone.isPending ? "Deleting…" : "Delete for good"}</button>
        <button type="button" className="vt-acct-btn vt-acct-btn-quiet" onClick={() => { setOpen(false); setPassword(""); setSaid(null); }}>Keep my account</button>
      </div>
      <Said said={said} />
    </form>
  );
}

export default function ProfilePage({ me }: { me: Me }) {
  const [, navigate] = useLocation();
  const { data: p, isError, refetch } = useQuery<Profile | null>({ queryKey: PROFILE });
  const limits = useQuery<Keys>({ queryKey: KEYS }).data?.limits;
  const signOut = async () => { await apiRequest("POST", "/api/auth/logout"); window.location.assign("/"); };
  const go = (to: string) => (e: React.MouseEvent) => { if (e.metaKey || e.ctrlKey || e.shiftKey) return; e.preventDefault(); navigate(to); };
  const email = p?.email ?? me.email ?? "";
  return (
    <div className="vt-acct">
      <nav className="vt-acct-nav" aria-label="Main">
        <div>
          <a href="/" onClick={go("/")} className="vt-acct-logo" aria-label="VolTradeAI home"><span>vol</span><span>trade</span><span>/AI</span></a>
          <div className="vt-acct-nav-links">
            <button className="vt-acct-btn vt-acct-btn-quiet" onClick={() => void signOut()}>Sign out</button>
            <a href="/app#/data" onClick={go("/app#/data")} className="vt-acct-btn vt-acct-btn-main">Open the map</a>
          </div>
        </div>
      </nav>
      <main className="vt-acct-main">
        <header className="vt-acct-head">
          <div className="vt-acct-badge" aria-hidden="true">{initials(p?.name, email)}</div>
          <div><h1>{p?.name || "Your profile"}</h1><p>{email}</p></div>
        </header>
        {!p && (isError
          ? <div className="vt-acct-actions"><p className="vt-acct-bad">Your profile didn&rsquo;t load.</p><button className="vt-acct-btn" onClick={() => void refetch()}>Try again</button></div>
          : <p className="vt-acct-note">Loading your profile…</p>)}
        {p && (
          <>
            <Row title="About you" note="Your name is only shown to you."><Details p={p} /></Row>
            <Row title="Plan" note="Some features are free. Paid tools aren't on sale yet.">
              <dl className="vt-acct-facts">
                <div><dt>Plan</dt><dd>{PLAN[p.plan] ?? p.plan}</dd></div>
                <div><dt>Member since</dt><dd>{day(p.joinedAt)}</dd></div>
              </dl>
            </Row>
            <Row title="Password" note="Changing it signs out your other devices."><Password email={p.email} /></Row>
            <Row title="Devices" note={p.keptDevices ? `${p.keptDevices} ${p.keptDevices === 1 ? "device stays" : "devices stay"} signed in for up to 30 days.` : "No device is set to stay signed in."}><Devices /></Row>
            <Row title="Map settings" note="Your view, units and watched planes, to carry from one device to another."><MapSettings savedAt={p.mapSavedAt} /></Row>
            <Row title="API keys" note={<>Use the data in your own software{limits ? <>, up to {limits.perMinute} requests a minute and {limits.perDay.toLocaleString("en-US")} a day</> : null}. <a href="/developers" onClick={go("/developers")}>How it works</a></>}><ApiKeys /></Row>
            {p.plan === "owner" && <Row title="Private planes" note="Planes whose owners asked to keep their flights private. Everyone sees them where public receivers hear them. Their flight plans are hidden."><PrivatePlanesRow /></Row>}
            <Row title="Delete account" note="Removes your account, name, watchlist, saved map and API keys. It can&rsquo;t be undone."><DeleteAccount allowed={p.canDelete} /></Row>
            <footer className="vt-acct-foot"><a href="/contact" onClick={go("/contact")}>Contact</a><a href="/terms">Terms</a></footer>
          </>
        )}
      </main>
    </div>
  );
}
